// SPDX-License-Identifier: MPL-2.0
//! Zero-Uncompressed-VRAM Compressed Compute SW Rasterizer & Deferred PBR / Sky / MegaLights
//! Visibility Buffer Resolve (`MPL-2.0`, zero `unsafe`, zero `todo!()`).
//!
//! Fuses [`crate::nanite_cluster_codec`] (`PackedClusterPool`: `12 B/vert` `11-11-10` or
//! `16 B/vert` `16-16-16` quantized vertices + `3 B/tri` 8-bit local indices) directly into:
//!
//! 1. **Zero-Uncompressed-VRAM Compressed Compute SW Rasterizer (`cs_compressed_sw_raster`):**
//!    - Pulls triangle indices (`3 B/tri`) and quantized positions (`4 B/vert` or `6 B/vert`)
//!      directly from `PackedClusterPool` GPU buffers with **zero 48-byte `GpuVisBufVertex`
//!      buffer allocated in VRAM**.
//!    - Supports Houdini GA-inspired constant-page attribute overrides (`const_attr_mask`:
//!      [`CONST_NORMAL_BIT`], [`CONST_MATERIAL_BIT`]) in [`GpuCompressedClusterWorkItem`].
//!    - Executes the portable 256× subpixel top-left integer edge rasterizer + 32-bit `atomicMax`
//!      reverse-Z + 2-pass `atomicStore` payload write (with hardware fallback queue for large
//!      or near-plane triangles).
//!
//! 2. **Compressed-In-VRAM Deferred PBR + Atmospheric Sky + MegaLights + ACES Tonemap Resolve
//!    (`cs_compressed_visbuf_shade`):**
//!    - Reads the 32-bit reverse-Z + packed payload `(instance_id[14] | meshlet_id[12] | prim_id[6])`
//!      and the separate depth-resolved 32-bit **work-item index** buffer added by the G3f
//!      work-item-cap slice (the payload's 12-bit slot only holds the low bits of the tri slot
//!      once a work list has more than 2,048 entries).
//!    - Unpacks the winning triangle's 3 vertices directly from `PackedClusterPool` (quantized
//!      positions, octahedral normals, tiled UVs), computes analytic perspective-correct
//!      barycentrics, and shades:
//!      - Rayleigh/Mie atmospheric sky gradient + sun disk for background (`depth == 0u`).
//!      - Cook-Torrance GGX PBR sun + sky-hemisphere ambient + aerial perspective haze.
//!      - Material-ID-driven procedural shading (skyscraper glass curtain-wall with lit dusk
//!        window grids, wet asphalt with lane markings, concrete sidewalks, botanical bark,
//!        botanical foliage with backlit subsurface scattering, waterfront ripples).
//!      - Dynamic MegaLights point/streetlight loop ([`GpuCityLight`], up to [`MAX_CITY_LIGHTS`]).
//!      - ACES filmic tonemapping + sRGB gamma into a packed `RGBA8` `u32` framebuffer.

use std::mem::{align_of, size_of};

use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::arbor_nanite_gpu::SoftwareOmm64;
use crate::gpu_visbuf_3dgs_sr::{GpuVisBufInstance, VISBUF_CLEAR_PAYLOAD};
use crate::nanite_cluster_codec::{
    CLUSTER_FLAG_COMPACT_ATTRS_8B, CLUSTER_FLAG_GLOBAL_GRID_SNAP, CLUSTER_FLAG_HAS_NORMAL,
    CLUSTER_FLAG_HAS_UV, CLUSTER_FLAG_POS_16_16_16, PackedClusterPool, QuantizedClusterHeader,
};
use crate::nanite_sw_raster::{
    GpuHwIndirectArgs, GpuSwDeformParams, GpuSwHwRoutingCounters, GpuSwRoutingHeader,
    SW_RASTER_MAX_CLUSTER_TRIS, SW_RASTER_WORKGROUP_SIZE, SwRasterConfig,
};
use crate::{RenderHardwareError, WgpuRenderDevice};

// ============================================================================
// Constants & Material / Attribute Override IDs
// ============================================================================

/// Houdini GA-inspired constant-page flag: override per-vertex normals with
/// `GpuCompressedClusterWorkItem::const_normal_oct`.
pub const CONST_NORMAL_BIT: u32 = 1 << 0;

/// Houdini GA-inspired constant-page flag: override `GpuVisBufInstance::material_params[1]` with
/// `GpuCompressedClusterWorkItem::const_material_id`.
pub const CONST_MATERIAL_BIT: u32 = 1 << 1;

/// Constant-page flag enabling per-cluster [`SoftwareOmm64`] 64-micro-triangle opacity pre-rejection
/// packed inside `GpuCompressedClusterWorkItem::_pad0` and `_pad1`.
pub const CONST_SOFTWARE_OMM_BIT: u32 = 1 << 2;

/// Maximum dynamic point / street lights evaluated in the MegaLights resolve loop.
pub const MAX_CITY_LIGHTS: usize = 64;

/// Legacy 12-bit payload field capacity: `meshlet_id` holds `(work_item_idx << 1) | tri_half`,
/// so the packed payload alone can name 2,048 work items (`2048 * 2 = 4096` tri slots).
///
/// This is a **payload-field width**, not a renderer limit. Since the G3f work-item-cap slice
/// the authoritative work-item index lives in a separate depth-resolved `u32` buffer
/// ([`CompressedVisBufFrameOutput::work_item_indices`]); the payload keeps its old bit layout
/// (its low bit still selects the 64-triangle half) and matches the item index only below this
/// boundary.
pub const LEGACY_COMPRESSED_WORK_ITEMS_PER_PAYLOAD: usize = 2048;

/// Legacy alias of [`LEGACY_COMPRESSED_WORK_ITEMS_PER_PAYLOAD`], kept for source compatibility.
///
/// It is **no longer a limit enforced by the compressed VisBuf renderer**: caller-sized work lists
/// above 2,048 entries are supported (up to [`MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE`]) through a
/// dynamic work-item buffer and a depth-resolved per-pixel work-item index buffer.
pub const MAX_COMPRESSED_WORK_ITEMS: usize = LEGACY_COMPRESSED_WORK_ITEMS_PER_PAYLOAD;

/// Absolute capacity of one raster dispatch: `65535 × 65535` workgroups (one work item per
/// workgroup, `max(dispatch_x)` is 65,535 per dispatch and Y tiles the remainder). Work lists
/// above this are rejected, never truncated.
pub const MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE: usize =
    (MAX_DISPATCH_DIM_X as usize) * (MAX_DISPATCH_DIM_X as usize);

/// Largest work-item list this device can bind: the dispatch-grid capacity, further bounded by
/// the 32 B `work_items` storage binding, the `4 B × items + 48 B` routing binding, and the
/// device buffer-size limit.
///
/// This is the same bound [`HardwareCompressedVisBufRenderer::new`] and
/// [`HardwareCompressedVisBufPipeline::execute`] enforce (they reject a longer list, never
/// truncate it). Callers that build their own work-item list before they have a renderer — for
/// example an editor scene builder — can call this to fail closed at the adapter capacity instead
/// of a fixed legacy constant. On a device with a 1 GiB storage-binding limit this is 33,554,432
/// items, far above the 2,048-item width of the packed payload field.
/// Combined byte size of the routing header (`GpuSwRoutingHeader`, 48 B) plus the inline
/// `hw_queue_counters` (`CompressedVisBufHwQueueCounters`, 32 B) stored ahead of
/// `hw_cluster_queue` inside `GpuCompressedRoutingBuffer`.
const COMPRESSED_ROUTING_HEADER_BYTES: usize =
    size_of::<GpuSwRoutingHeader>() + size_of::<CompressedVisBufHwQueueCounters>();

/// Number of interleaved `u32` words per pixel inside the packed visibility buffer
/// (`[depth_bits, payload, work_item_idx]`). Packing all three per-pixel streams into one storage
/// buffer keeps both `COMPRESSED_SW_RASTER_WGSL` (8 storage buffers) and
/// `COMPRESSED_VISBUF_SHADE_WGSL` (7 storage buffers) within WebGPU's core limit of 8 storage
/// buffers per shader stage.
const VISBUF_WORDS_PER_PIXEL: usize = 3;

pub fn max_work_items_for_device(device: &wgpu::Device) -> usize {
    let limits = device.limits();
    let binding = limits.max_storage_buffer_binding_size as usize;
    MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE
        .min(binding / size_of::<GpuCompressedClusterWorkItem>())
        .min(binding.saturating_sub(COMPRESSED_ROUTING_HEADER_BYTES) / size_of::<u32>())
        .min(limits.max_buffer_size as usize / size_of::<GpuCompressedClusterWorkItem>())
}

/// De-interleave the packed `[depth_bits, payload, work_item_idx]` per-pixel visibility buffer
/// readback into the three public output vectors.
fn unpack_interleaved_visbuf(words: &[u32]) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let pixels = words.len() / VISBUF_WORDS_PER_PIXEL;
    let mut depth_bits = Vec::with_capacity(pixels);
    let mut payloads = Vec::with_capacity(pixels);
    let mut work_item_indices = Vec::with_capacity(pixels);
    for chunk in words.chunks_exact(VISBUF_WORDS_PER_PIXEL) {
        depth_bits.push(chunk[0]);
        payloads.push(chunk[1]);
        work_item_indices.push(chunk[2]);
    }
    (depth_bits, payloads, work_item_indices)
}

/// Built-in default PBR material (uses `GpuVisBufInstance` albedo/roughness/emissive/metallic).
pub const MAT_DEFAULT: u32 = 0;
/// Skyscraper curtain-wall glass with lit interior dusk window grids.
pub const MAT_SKYSCRAPER_GLASS: u32 = 1;
/// Wet asphalt road surface with procedural lane markings and puddle specular variation.
pub const MAT_WET_ASPHALT: u32 = 2;
/// Concrete sidewalk slabs with expansion-joint seams.
pub const MAT_CONCRETE_SIDEWALK: u32 = 3;
/// Botanical tree trunk / branch bark.
pub const MAT_BOTANICAL_BARK: u32 = 4;
/// Botanical foliage with backlit subsurface scattering.
pub const MAT_BOTANICAL_FOLIAGE: u32 = 5;
/// Waterfront surface with procedural ripple normals and Fresnel sky reflection.
pub const MAT_WATERFRONT: u32 = 6;

/// WebGPU maximum workgroups per dispatch X dimension.
const MAX_DISPATCH_DIM_X: u32 = 65_535;

/// Shade pass 2D compute workgroup dimension (`8 × 8 = 64` threads).
const SHADE_WORKGROUP_DIM: u32 = 8;

/// Workgroup size of `cs_hierarchy_selection_to_visbuf_work_items` (one workgroup per 64
/// capacity work-item slots).
pub const VISBUF_WORK_ITEM_PRODUCE_WORKGROUP_SIZE: u32 = 64;

// ============================================================================
// GPU-Shared ABI Structs (Strictly Aligned & Verified)
// ============================================================================

/// 32-byte per-cluster work item fed directly to `cs_compressed_sw_raster` and
/// `cs_compressed_visbuf_shade` (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuCompressedClusterWorkItem {
    /// Index into `GpuVisBufInstance` array (encoded in top 14 bits of VisBuffer payload).
    pub instance_id: u32,
    /// Cluster index into `PackedClusterPool::headers`.
    pub cluster_id: u32,
    /// Houdini GA-inspired constant-page attribute override bitmask
    /// (`CONST_NORMAL_BIT | CONST_MATERIAL_BIT`).
    pub const_attr_mask: u32,
    /// Constant octahedral `snorm16x2` normal applied when [`CONST_NORMAL_BIT`] is set.
    pub const_normal_oct: u32,
    /// Constant material ID applied when [`CONST_MATERIAL_BIT`] is set.
    pub const_material_id: u32,
    /// Optional cluster flags (reserved for LOD/visibility flags).
    pub cluster_flags: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
}

impl GpuCompressedClusterWorkItem {
    /// Create a standard compressed cluster work item with no constant-page overrides.
    #[inline]
    #[must_use]
    pub const fn new(instance_id: u32, cluster_id: u32) -> Self {
        Self {
            instance_id,
            cluster_id,
            const_attr_mask: 0,
            const_normal_oct: 0,
            const_material_id: 0,
            cluster_flags: 0,
            _pad0: 0,
            _pad1: 0,
        }
    }

    /// Enable constant-page normal override using an octahedral `snorm16x2` encoded normal.
    #[inline]
    #[must_use]
    pub const fn with_const_normal(mut self, normal_oct_snorm16x2: u32) -> Self {
        self.const_attr_mask |= CONST_NORMAL_BIT;
        self.const_normal_oct = normal_oct_snorm16x2;
        self
    }

    /// Enable constant-page material ID override.
    #[inline]
    #[must_use]
    pub const fn with_const_material(mut self, material_id: u32) -> Self {
        self.const_attr_mask |= CONST_MATERIAL_BIT;
        self.const_material_id = material_id;
        self
    }

    /// Enable 64-micro-triangle `Software-OMM` bitmask pre-rejection inside compressed SW rasterization.
    #[inline]
    #[must_use]
    pub const fn with_software_omm(mut self, omm: SoftwareOmm64) -> Self {
        self.const_attr_mask |= CONST_SOFTWARE_OMM_BIT;
        self._pad0 = omm.words[0];
        self._pad1 = omm.words[1];
        self
    }
}

/// Read-only GPU selection buffers owned by
/// [`crate::nanite_cluster_gpu::NaniteClusterHierarchyCullerGpu`] that a GPU-driven compressed
/// VisBuf renderer consumes directly.
///
/// No CPU selection is uploaded for this source: the renderer allocates its work-item buffer
/// zeroed at capacity, and every frame `cs_hierarchy_selection_to_visbuf_work_items` reads the
/// GPU-selected count from `cull_state` and the `GpuVisibleClusterDraw` records from
/// `visible_draws`, writes the visbuf work items, and writes the indirect raster dispatch args.
///
/// Requirements on the bound geometry:
/// * `PackedClusterPool::headers[cluster_index]` must be the encoded form of the culler's DAG
///   cluster `cluster_index` (the caller builds one identity-indexed pool for the whole mesh;
///   that is a static geometry asset, not a selection).
/// * the visbuf `instances` array must be ordered by the culler's `GpuClusterInstance` index.
#[derive(Clone, Copy, Debug)]
pub struct GpuHierarchyVisBufSource<'a> {
    /// `NaniteClusterHierarchyCullerGpu::visible_draws_buffer()`: `GpuVisibleClusterDraw` array.
    pub visible_draws: &'a wgpu::Buffer,
    /// `NaniteClusterHierarchyCullerGpu::state_buffer()`: atomic state, word 0 = selected count,
    /// word 1 = overflow count.
    pub cull_state: &'a wgpu::Buffer,
    /// `NaniteClusterHierarchyCullerGpu::max_selected_draws()`: both the draw capacity and the
    /// visbuf work-item capacity.
    pub max_selected_draws: u32,
}

/// 16-byte uniform block for `cs_hierarchy_selection_to_visbuf_work_items`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
struct GpuVisBufWorkItemProduceUniforms {
    /// `max_selected_draws`: work-item output capacity (also the produce grid bound).
    capacity: u32,
    /// X dimension limit of one raster dispatch (`65535`). GPU-driven raster is 1-D.
    max_dispatch_x: u32,
    /// Reserved.
    reserved0: u32,
    /// Reserved.
    reserved1: u32,
}

/// Verification-only readback of one GPU-driven work-item production pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuDrivenWorkItemReadback {
    /// Indirect raster dispatch args consumed by `dispatch_workgroups_indirect`
    /// (`[selected_count, 1, 1]`).
    pub raster_dispatch: [u32; 3],
    /// Work items written this frame by the produce pass.
    pub produced_count: u32,
    /// GPU culler selected count (`cull_state[0]`).
    pub selected_count: u32,
    /// GPU culler overflow count (`cull_state[1]`).
    pub overflow: u32,
    /// Full-capacity work-item array (`capacity = renderer.work_item_count()`). Only the first
    /// `produced_count` entries are live.
    pub work_items: Vec<GpuCompressedClusterWorkItem>,
}

const _: () = assert!(size_of::<GpuVisBufWorkItemProduceUniforms>() == 16);

/// 32-byte dynamic point / streetlight entry for the MegaLights resolve loop (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuCityLight {
    /// `xyz` = world-space position (meters), `w` = effective attenuation radius (meters).
    pub pos_radius: [f32; 4],
    /// `xyz` = linear RGB color, `w` = luminous intensity.
    pub color_intensity: [f32; 4],
}

impl GpuCityLight {
    /// Construct a dynamic point / streetlight for MegaLights shading.
    #[inline]
    #[must_use]
    pub const fn new(position: [f32; 3], radius: f32, color: [f32; 3], intensity: f32) -> Self {
        Self {
            pos_radius: [position[0], position[1], position[2], radius],
            color_intensity: [color[0], color[1], color[2], intensity],
        }
    }
}

/// 128-byte uniform block bound to `cs_clear`, `cs_compressed_sw_raster`, and
/// `cs_finalize_hw_args`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuCompressedRasterUniforms {
    view_proj: [[f32; 4]; 4],
    viewport_params: [f32; 4],
    counts_flags: [u32; 4],
    deform: GpuSwDeformParams,
}

/// 224-byte uniform block bound to `cs_compressed_visbuf_shade`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuCompressedShadeUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    camera_pos_exposure: [f32; 4],
    sun_dir_intensity: [f32; 4],
    sun_color_haze: [f32; 4],
    sky_zenith_time: [f32; 4],
    sky_horizon_fog: [f32; 4],
    viewport_light_counts: [u32; 4],
}

/// Fixed-capacity uniform block carrying up to [`MAX_CITY_LIGHTS`] (`64`) MegaLights (`2048 B`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct GpuCityLightUniformBlock {
    lights: [GpuCityLight; MAX_CITY_LIGHTS],
}

impl Default for GpuCityLightUniformBlock {
    fn default() -> Self {
        Self {
            lights: [GpuCityLight::default(); MAX_CITY_LIGHTS],
        }
    }
}

const _: () = assert!(size_of::<GpuCompressedClusterWorkItem>() == 32);
const _: () = assert!(align_of::<GpuCompressedClusterWorkItem>() == 16);
const _: () = assert!(size_of::<GpuCityLight>() == 32);
const _: () = assert!(align_of::<GpuCityLight>() == 16);
const _: () = assert!(size_of::<GpuCompressedRasterUniforms>() == 128);
const _: () = assert!(size_of::<GpuCompressedShadeUniforms>() == 224);
const _: () = assert!(size_of::<GpuCityLightUniformBlock>() == 2048);

// ============================================================================
// Configuration, VRAM Accounting & Frame Output
// ============================================================================

/// Shading, atmosphere, and MegaLights configuration for `cs_compressed_visbuf_shade`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompressedVisBufShadeConfig {
    /// Camera world-space position.
    pub camera_pos: Vec3,
    /// Post-process exposure multiplier applied before ACES filmic tonemapping.
    pub exposure: f32,
    /// Normalized direction *toward* the sun.
    pub sun_dir: Vec3,
    /// Linear RGB sun radiance color.
    pub sun_color: Vec3,
    /// Sun intensity multiplier.
    pub sun_intensity: f32,
    /// Exponential aerial perspective haze density (`1 / meters`).
    pub haze_density: f32,
    /// Linear RGB zenith sky color.
    pub sky_zenith: Vec3,
    /// Linear RGB horizon sky color.
    pub sky_horizon: Vec3,
    /// Elapsed time in seconds (drives waterfront ripples and subtle city animation).
    pub time_sec: f32,
}

impl Default for CompressedVisBufShadeConfig {
    fn default() -> Self {
        Self {
            camera_pos: Vec3::new(0.0, 4.0, 12.0),
            exposure: 1.15,
            sun_dir: Vec3::new(0.45, 0.32, -0.83).normalize(),
            sun_color: Vec3::new(1.0, 0.82, 0.62),
            sun_intensity: 4.5,
            haze_density: 0.0045,
            sky_zenith: Vec3::new(0.08, 0.22, 0.56),
            sky_horizon: Vec3::new(0.68, 0.48, 0.36),
            time_sec: 0.0,
        }
    }
}

/// Exact VRAM geometry accounting proving zero uncompressed `48 B` vertex buffer allocation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompressedVisBufVramStats {
    /// Always `0` — no 48-byte `GpuVisBufVertex` buffer is allocated in VRAM.
    pub uncompressed_vertex_buffer_bytes: usize,
    /// Actual GPU geometry bytes uploaded (`headers + packed_vertex_words + packed_index_words`).
    pub compressed_geometry_bytes: usize,
    /// Equivalent uncompressed geometry bytes (`verts * 48 + tris * 12`).
    pub equivalent_uncompressed_bytes: usize,
    /// Overall VRAM compression ratio (`equivalent_uncompressed_bytes / compressed_geometry_bytes`).
    pub compression_ratio: f64,
}

/// Complete output from [`HardwareCompressedVisBufPipeline::execute`].
#[derive(Clone, Debug, PartialEq)]
pub struct CompressedVisBufFrameOutput {
    /// Viewport width in pixels.
    pub width: u32,
    /// Viewport height in pixels.
    pub height: u32,
    /// Final ACES-tonemapped sRGB `RGBA8` pixels packed as `R | (G << 8) | (B << 16) | (A << 24)`.
    pub rgba8: Vec<u32>,
    /// Portable 32-bit reverse-Z depth buffer (`0u` = background sky; larger `u32` = closer).
    pub depth_bits: Vec<u32>,
    /// Packed 32-bit VisBuffer payloads (`instance_id[14] | meshlet_id[12] | prim_id[6]`).
    pub payloads: Vec<u32>,
    /// Depth-resolved 32-bit **work-item index** per pixel (`u32::MAX` = background).
    ///
    /// This is the authoritative work-item index for work lists of any size. The payload's
    /// 12-bit `meshlet_id` field only retains the low bits of `(work_item_idx << 1) | tri_half`
    /// (its low bit is still the 64-triangle half), so for a work item index `>= 2,048` decode
    /// the item from this buffer instead of from the payload.
    pub work_item_indices: Vec<u32>,
    /// Atomic SW/HW routing & rasterization telemetry counters.
    pub routing_counters: GpuSwHwRoutingCounters,
    /// Sorted list of work-item indices routed to the hardware rasterizer queue.
    pub hw_cluster_queue: Vec<u32>,
    /// Hardware `DrawIndirectArgs` ready for vertex-pulling HW fallback.
    pub hw_indirect_args: GpuHwIndirectArgs,
    /// Counters written by the mode-2 hardware-queue fallback consumer
    /// (`cs_compressed_hw_queue_fallback`), a separate pass from the SW routing rasterizer.
    pub hw_queue_counters: CompressedVisBufHwQueueCounters,
    /// Indirect compute workgroup grid (`[x, y, z]`) the mode-2 fallback actually dispatched,
    /// read back from the GPU dispatch-args buffer. `[0, 0, 0]` means the queue was empty.
    pub hw_fallback_dispatch: [u32; 3],
    /// Which mode-2 hardware-queue consumer produced this frame (G3j compute fallback or G3p
    /// graphics `RenderPass`).
    pub hw_consumer: HwQueueConsumerMode,
    /// Exact compressed vs uncompressed VRAM accounting.
    pub vram_stats: CompressedVisBufVramStats,
    /// Always `true` when executed on live `wgpu::Device` hardware.
    pub used_hardware_gpu: bool,
}

/// Counters written by `cs_compressed_hw_queue_fallback`, the compute fallback consumer for
/// clusters that `cs_compressed_sw_raster` routed to `hw_cluster_queue` (near-plane crossing,
/// clip `z < 0`, or screen extent above `SwRasterConfig::max_sw_raster_extent_px`).
///
/// These are 32 bytes of `atomic<u32>` storage in the raster bind group, zeroed per frame. They
/// are intentionally separate from [`crate::nanite_sw_raster::GpuSwHwRoutingCounters`] because
/// the routing counters are produced during the SW pass and already define the fixed ABI shared
/// with the `nanite_sw_raster` module.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CompressedVisBufHwQueueCounters {
    /// Queue slots actually consumed this frame
    /// (`min(hw_clusters_count, hw_queue_capacity)`).
    pub clusters_consumed: u32,
    /// Triangles visited inside consumed clusters (all triangles of a routed cluster, not only
    /// the triangle that triggered the mode-2 vote).
    pub triangles_considered: u32,
    /// Triangles that survived near/clip clipping, screen-space orientation and viewport bounds.
    pub triangles_rasterized: u32,
    /// Pixels whose depth was advanced by the fallback (phase-0 `atomicMax` wins).
    pub pixels_written: u32,
    /// Depth wins that beat an already covered pixel (contested, not initial coverage).
    pub pixel_contests: u32,
    /// Alignment padding (buffer is a fixed 32-byte `array<atomic<u32>>`).
    pub _pad: [u32; 3],
}

const _: () = assert!(size_of::<CompressedVisBufHwQueueCounters>() == 32);
const _: () = assert!(align_of::<CompressedVisBufHwQueueCounters>() == 4);

/// Which consumer rasterizes clusters that `cs_compressed_sw_raster` routed to
/// `hw_cluster_queue` (near-plane crossing, clip `z < 0`, or screen extent over the SW limit).
///
/// Both consumers read the GPU-built queue, clip in homogeneous clip space and write the same
/// depth / payload / work-item layout, so the shade pass and every downstream readback are
/// unchanged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HwQueueConsumerMode {
    /// `cs_compressed_hw_queue_fallback` (G3j): a per-pixel ray/triangle test dispatched
    /// indirectly from the GPU queue count. Kept as the selectable oracle.
    #[default]
    ComputeFallback,
    /// G3p: a real graphics `RenderPass` driven by `draw_indirect` from the GPU-built
    /// `hw_indirect_args`, with a vertex shader that pulls each cluster vertex from the
    /// compressed `PackedClusterPool` storage buffers. Fragment output is merged into the shared
    /// VisBuffer depth / payload / work-item buffers by a small compute pass.
    RenderPass,
}

impl CompressedVisBufFrameOutput {
    /// Unpack pixel `(x, y)` as `[R, G, B, A]` `u8` channels.
    #[inline]
    #[must_use]
    pub fn pixel_rgba(&self, x: u32, y: u32) -> [u8; 4] {
        let idx = (y as usize) * (self.width as usize) + (x as usize);
        let p = self.rgba8[idx];
        [
            (p & 0xFF) as u8,
            ((p >> 8) & 0xFF) as u8,
            ((p >> 16) & 0xFF) as u8,
            ((p >> 24) & 0xFF) as u8,
        ]
    }

    /// Count covered geometry pixels (`depth_bits != 0`).
    #[must_use]
    pub fn covered_pixel_count(&self) -> usize {
        self.depth_bits.iter().filter(|&&d| d != 0).count()
    }

    /// Count background sky pixels (`depth_bits == 0`).
    #[must_use]
    pub fn sky_pixel_count(&self) -> usize {
        self.depth_bits.iter().filter(|&&d| d == 0).count()
    }

    /// Convert packed `u32` `RGBA8` framebuffer into contiguous `[R, G, B, A, ...]` bytes.
    #[must_use]
    pub fn to_rgba8_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.rgba8.len() * 4);
        for &p in &self.rgba8 {
            bytes.push((p & 0xFF) as u8);
            bytes.push(((p >> 8) & 0xFF) as u8);
            bytes.push(((p >> 16) & 0xFF) as u8);
            bytes.push(((p >> 24) & 0xFF) as u8);
        }
        bytes
    }
}

// ============================================================================
// WGSL Shaders (Zero-Uncompressed-VRAM Rasterizer & Deferred PBR/Sky/MegaLights Resolve)
// ============================================================================

/// Portable WGSL compute module for `cs_clear`, `cs_compressed_sw_raster`, and
/// `cs_finalize_hw_args`.
///
/// Uses exactly 8 storage buffers + 1 uniform buffer (portable across all WebGPU / Metal /
/// Vulkan / DX12 adapters) and zero uncompressed vertex buffers.
pub const COMPRESSED_SW_RASTER_WGSL: &str = r#"
const SUBPIXEL_SCALE: i32 = 256;
const SUBPIXEL_HALF: i32 = 128;
const SUBPIXEL_SCALE_F: f32 = 256.0;
const SUBPIXEL_HALF_F: f32 = 128.0;
const VISBUF_CLEAR_PAYLOAD: u32 = 0xFFFFFFFFu;

const CLUSTER_FLAG_POS_16_16_16: u32 = 1u << 0u;
const CLUSTER_FLAG_GLOBAL_GRID_SNAP: u32 = 1u << 4u;
const CONST_SOFTWARE_OMM_BIT: u32 = 1u << 2u;

struct GpuSwDeformParams {
    wind_dir_amp: vec4<f32>,
    time_freq_phase: vec4<f32>,
};

struct GpuCompressedRasterUniforms {
    view_proj: mat4x4<f32>,
    viewport_params: vec4<f32>,
    counts_flags: vec4<u32>,
    deform: GpuSwDeformParams,
};

struct GpuCompressedClusterWorkItem {
    instance_id: u32,
    cluster_id: u32,
    const_attr_mask: u32,
    const_normal_oct: u32,
    const_material_id: u32,
    cluster_flags: u32,
    _pad0: u32,
    _pad1: u32,
};

struct QuantizedClusterHeader {
    aabb_min_uv_min_x: vec4<f32>,
    aabb_extent_uv_min_y: vec4<f32>,
    uv_extent_grid: vec4<f32>,
    stream_info: vec4<u32>,
};

struct GpuVisBufInstance {
    model: mat4x4<f32>,
    albedo_roughness: vec4<f32>,
    emissive_metallic: vec4<f32>,
    material_params: vec4<u32>,
};

struct GpuCompressedRoutingBuffer {
    hw_vertex_count: u32,
    hw_instance_count: atomic<u32>,
    hw_first_vertex: u32,
    hw_first_instance: u32,
    sw_clusters_count: atomic<u32>,
    hw_clusters_count: atomic<u32>,
    sw_triangles_count: atomic<u32>,
    hw_triangles_count: atomic<u32>,
    sw_pixels_written: atomic<u32>,
    culled_triangles_count: atomic<u32>,
    contested_pixels_count: atomic<u32>,
    hw_queue_overflow_count: atomic<u32>,
    hw_queue_counters: array<atomic<u32>, 8>,
    hw_cluster_queue: array<u32>,
};

struct TriSetup {
    mode: u32,
    v0: vec2<i32>,
    v1: vec2<i32>,
    v2: vec2<i32>,
    area: i32,
    start_x: i32,
    start_y: i32,
    end_x: i32,
    end_y: i32,
    z0: f32,
    z1: f32,
    z2: f32,
    payload: u32,
    omm_enabled: u32,
    omm_mask_lo: u32,
    omm_mask_hi: u32,
    inv_area: f32,
};

@group(0) @binding(0) var<uniform> uniforms: GpuCompressedRasterUniforms;
@group(0) @binding(1) var<storage, read> work_items: array<GpuCompressedClusterWorkItem>;
@group(0) @binding(2) var<storage, read> cluster_headers: array<QuantizedClusterHeader>;
@group(0) @binding(3) var<storage, read> packed_vertex_words: array<u32>;
@group(0) @binding(4) var<storage, read> packed_index_words: array<u32>;
@group(0) @binding(5) var<storage, read> instances: array<GpuVisBufInstance>;
@group(0) @binding(6) var<storage, read_write> screen_visbuf_atomic: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> routing_buf: GpuCompressedRoutingBuffer;
@group(0) @binding(8) var<storage, read_write> hw_dispatch_args: array<u32>;

var<workgroup> wg_hw_cluster_flag: atomic<u32>;

fn pack_visbuf_payload_wgsl(instance_id: u32, meshlet_slot: u32, prim_id: u32) -> u32 {
    return ((instance_id & 0x3FFFu) << 18u)
        | ((meshlet_slot & 0x0FFFu) << 6u)
        | (prim_id & 0x3Fu);
}

fn edge_fn_f32(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> f32 {
    return (b.y - a.y) * (c.x - a.x) - (b.x - a.x) * (c.y - a.y);
}

fn edge_fn_i32(a: vec2<i32>, b: vec2<i32>, c: vec2<i32>) -> i32 {
    return (b.y - a.y) * (c.x - a.x) - (b.x - a.x) * (c.y - a.y);
}

fn unpack_index_byte(index_word_offset: u32, byte_idx: u32) -> u32 {
    let word = packed_index_words[index_word_offset + (byte_idx >> 2u)];
    let shift = (byte_idx & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn unpack_cluster_triangle_indices(header: QuantizedClusterHeader, tri_idx: u32) -> vec3<u32> {
    let base_word = header.stream_info.y;
    let b0 = tri_idx * 3u;
    let i0 = unpack_index_byte(base_word, b0);
    let i1 = unpack_index_byte(base_word, b0 + 1u);
    let i2 = unpack_index_byte(base_word, b0 + 2u);
    return vec3<u32>(i0, i1, i2);
}

fn unpack_cluster_position(header: QuantizedClusterHeader, local_vert_idx: u32) -> vec3<f32> {
    let flags = header.stream_info.w & 0xFFFFu;
    let stride = (header.stream_info.w >> 16u) & 0xFFFFu;
    let base = header.stream_info.x + local_vert_idx * stride;

    let aabb_min = header.aabb_min_uv_min_x.xyz;
    let aabb_extent = header.aabb_extent_uv_min_y.xyz;
    let grid_step = header.uv_extent_grid.z;
    let use_grid = (flags & CLUSTER_FLAG_GLOBAL_GRID_SNAP) != 0u;
    let use_16 = (flags & CLUSTER_FLAG_POS_16_16_16) != 0u;

    if (use_16) {
        let w0 = packed_vertex_words[base];
        let w1 = packed_vertex_words[base + 1u];
        let q = vec3<f32>(
            f32(w0 & 0xFFFFu),
            f32((w0 >> 16u) & 0xFFFFu),
            f32(w1 & 0xFFFFu),
        );
        if (use_grid) {
            return (aabb_min + q) * grid_step;
        }
        return aabb_min + (q * (1.0 / 65535.0)) * aabb_extent;
    }

    let w0 = packed_vertex_words[base];
    let q = vec3<f32>(
        f32(w0 & 0x7FFu),
        f32((w0 >> 11u) & 0x7FFu),
        f32((w0 >> 22u) & 0x3FFu),
    );
    if (use_grid) {
        return (aabb_min + q) * grid_step;
    }
    return aabb_min + (q * vec3<f32>(1.0 / 2047.0, 1.0 / 2047.0, 1.0 / 1023.0)) * aabb_extent;
}

fn bary_to_microtri_index(bary: vec3<f32>) -> u32 {
    let u = clamp(bary.y, 0.0, 1.0);
    let v = clamp(bary.z, 0.0, 1.0);
    let su = u * 8.0;
    let sv = v * 8.0;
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

fn eval_tree_wind_offset_wgsl(
    local_pos: vec3<f32>,
    branch_pivot: vec3<f32>,
    stiffness: f32,
    phase_offset: f32,
    leaf_flutter: f32,
) -> vec3<f32> {
    let amp = uniforms.deform.wind_dir_amp.w;
    if (uniforms.deform.time_freq_phase.w <= 0.5 || abs(amp) < 1e-6) {
        return local_pos;
    }
    let dir_raw = uniforms.deform.wind_dir_amp.xyz;
    let dir_len2 = dot(dir_raw, dir_raw);
    if (dir_len2 < 1e-12) {
        return local_pos;
    }
    let dir = dir_raw / sqrt(dir_len2);
    let lever = length(local_pos - branch_pivot);
    let flexibility = clamp(1.0 - stiffness, 0.0, 1.0);
    let t_freq = uniforms.deform.time_freq_phase.x * uniforms.deform.time_freq_phase.y;
    let primary_wave = sin(t_freq + phase_offset);
    let primary = dir * (amp * flexibility * (0.25 + 0.18 * lever) * primary_wave);

    let side_raw = cross(dir, vec3<f32>(0.0, 1.0, 0.0));
    let side_len2 = dot(side_raw, side_raw);
    let side = select(vec3<f32>(0.0), side_raw / sqrt(max(side_len2, 1e-12)), side_len2 > 1e-12);
    let flutter_wave = sin(t_freq * 4.3 + phase_offset * 2.7);
    let flutter = (side * 0.7 + vec3<f32>(0.0, 0.3, 0.0)) * (amp * 0.22 * leaf_flutter * flutter_wave);
    return local_pos + primary + flutter;
}

fn eval_deform_pos(local_pos: vec3<f32>, cluster_flags: u32) -> vec3<f32> {
    let amp = uniforms.deform.wind_dir_amp.w;
    if (uniforms.deform.time_freq_phase.w <= 0.5 || abs(amp) < 1e-6) {
        return local_pos;
    }
    let pivot_y = uniforms.deform.time_freq_phase.z;
    let pivot = vec3<f32>(0.0, pivot_y, 0.0);
    let phase_offset = local_pos.x * 1.7 + local_pos.z * 1.3;
    var stiffness = clamp(1.0 - max(local_pos.y - pivot_y, 0.0) * 0.15, 0.0, 1.0);
    var leaf_flutter = clamp(max(local_pos.y - pivot_y, 0.0) * 0.05, 0.0, 1.0);
    if ((cluster_flags & 0x80000000u) != 0u) {
        let order = (cluster_flags >> 16u) & 3u;
        let order_scale = f32(order) * 0.15;
        stiffness = clamp(f32((cluster_flags >> 8u) & 0xFFu) / 255.0 - order_scale * 0.1, 0.0, 1.0);
        leaf_flutter = f32(cluster_flags & 0xFFu) / 255.0;
    }
    return eval_tree_wind_offset_wgsl(local_pos, pivot, stiffness, phase_offset, leaf_flutter);
}

fn setup_compressed_triangle(
    work_item_idx: u32,
    item: GpuCompressedClusterWorkItem,
    header: QuantizedClusterHeader,
    tri_local: u32,
    mvp: mat4x4<f32>,
) -> TriSetup {
    var out_tri: TriSetup;
    out_tri.mode = 0u;
    out_tri.v0 = vec2<i32>(0, 0);
    out_tri.v1 = vec2<i32>(0, 0);
    out_tri.v2 = vec2<i32>(0, 0);
    out_tri.area = 0;
    out_tri.start_x = 0;
    out_tri.start_y = 0;
    out_tri.end_x = -1;
    out_tri.end_y = -1;
    out_tri.z0 = 0.0;
    out_tri.z1 = 0.0;
    out_tri.z2 = 0.0;
    out_tri.omm_enabled = select(0u, 1u, (item.const_attr_mask & CONST_SOFTWARE_OMM_BIT) != 0u);
    out_tri.omm_mask_lo = item._pad0;
    out_tri.omm_mask_hi = item._pad1;
    out_tri.inv_area = 0.0;

    if (out_tri.omm_enabled != 0u && item._pad0 == 0u && item._pad1 == 0u) {
        return out_tri;
    }

    let meshlet_slot = (work_item_idx << 1u) | (tri_local >> 6u);
    let sub_prim = tri_local & 63u;
    out_tri.payload = pack_visbuf_payload_wgsl(item.instance_id, meshlet_slot, sub_prim);

    let tri_idx = unpack_cluster_triangle_indices(header, tri_local);
    let lp0 = eval_deform_pos(unpack_cluster_position(header, tri_idx.x), item.cluster_flags);
    let lp1 = eval_deform_pos(unpack_cluster_position(header, tri_idx.y), item.cluster_flags);
    let lp2 = eval_deform_pos(unpack_cluster_position(header, tri_idx.z), item.cluster_flags);

    let p0 = mvp * vec4<f32>(lp0, 1.0);
    let p1 = mvp * vec4<f32>(lp1, 1.0);
    let p2 = mvp * vec4<f32>(lp2, 1.0);

    let near_eps = uniforms.viewport_params.w;
    let b0 = p0.w <= near_eps;
    let b1 = p1.w <= near_eps;
    let b2 = p2.w <= near_eps;

    if (b0 && b1 && b2) {
        return out_tri;
    }
    if (b0 || b1 || b2) {
        out_tri.mode = 2u;
        return out_tri;
    }

    let n0 = p0.z < 0.0;
    let n1 = p1.z < 0.0;
    let n2 = p2.z < 0.0;
    if (n0 && n1 && n2) {
        return out_tri;
    }
    if (n0 || n1 || n2) {
        out_tri.mode = 2u;
        return out_tri;
    }

    let ndc0 = p0.xyz / p0.w;
    let ndc1 = p1.xyz / p1.w;
    let ndc2 = p2.xyz / p2.w;

    if (ndc0.z > 1.0 && ndc1.z > 1.0 && ndc2.z > 1.0) {
        return out_tri;
    }

    let w_f = uniforms.viewport_params.x;
    let h_f = uniforms.viewport_params.y;

    let s0 = vec2<f32>((ndc0.x * 0.5 + 0.5) * w_f, (0.5 - ndc0.y * 0.5) * h_f);
    let s1 = vec2<f32>((ndc1.x * 0.5 + 0.5) * w_f, (0.5 - ndc1.y * 0.5) * h_f);
    let s2 = vec2<f32>((ndc2.x * 0.5 + 0.5) * w_f, (0.5 - ndc2.y * 0.5) * h_f);

    if (edge_fn_f32(s0, s1, s2) <= 0.0) {
        return out_tri;
    }

    let s_min = min(s0, min(s1, s2));
    let s_max = max(s0, max(s1, s2));

    if (s_max.x < 0.0 || s_min.x >= w_f || s_max.y < 0.0 || s_min.y >= h_f) {
        return out_tri;
    }

    let extent = max(s_max.x - s_min.x, s_max.y - s_min.y);
    if (extent > uniforms.viewport_params.z) {
        out_tri.mode = 2u;
        return out_tri;
    }

    let f0 = floor(s0 * SUBPIXEL_SCALE_F + 0.5);
    let f1 = floor(s1 * SUBPIXEL_SCALE_F + 0.5);
    let f2 = floor(s2 * SUBPIXEL_SCALE_F + 0.5);

    let v0 = vec2<i32>(i32(f0.x), i32(f0.y));
    let v1 = vec2<i32>(i32(f1.x), i32(f1.y));
    let v2 = vec2<i32>(i32(f2.x), i32(f2.y));
    let area = edge_fn_i32(v0, v1, v2);
    if (area <= 0) {
        return out_tri;
    }

    let min_f = min(f0, min(f1, f2));
    let max_f = max(f0, max(f1, f2));

    let first_x = max(0, i32(ceil((min_f.x - SUBPIXEL_HALF_F) / SUBPIXEL_SCALE_F)));
    let first_y = max(0, i32(ceil((min_f.y - SUBPIXEL_HALF_F) / SUBPIXEL_SCALE_F)));
    let last_x = min(i32(w_f) - 1, i32(floor((max_f.x - SUBPIXEL_HALF_F) / SUBPIXEL_SCALE_F)));
    let last_y = min(i32(h_f) - 1, i32(floor((max_f.y - SUBPIXEL_HALF_F) / SUBPIXEL_SCALE_F)));

    if (first_x > last_x || first_y > last_y) {
        return out_tri;
    }

    let inv_area = 1.0 / f32(area);
    out_tri.mode = 1u;
    out_tri.v0 = v0;
    out_tri.v1 = v1;
    out_tri.v2 = v2;
    out_tri.area = area;
    out_tri.start_x = first_x;
    out_tri.start_y = first_y;
    out_tri.end_x = last_x;
    out_tri.end_y = last_y;
    out_tri.z0 = (1.0 - ndc0.z) * inv_area;
    out_tri.z1 = (1.0 - ndc1.z) * inv_area;
    out_tri.z2 = (1.0 - ndc2.z) * inv_area;
    out_tri.inv_area = inv_area;
    return out_tri;
}

@compute @workgroup_size(64, 1, 1)
fn cs_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(uniforms.viewport_params.x);
    let h = u32(uniforms.viewport_params.y);
    let total = w * h;
    let idx = gid.x;
    if (idx < total) {
        let vbase = idx * 3u;
        atomicStore(&screen_visbuf_atomic[vbase], 0u);
        atomicStore(&screen_visbuf_atomic[vbase + 1u], VISBUF_CLEAR_PAYLOAD);
        atomicStore(&screen_visbuf_atomic[vbase + 2u], 0xFFFFFFFFu);
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_compressed_sw_raster(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_vec: vec3<u32>,
) {
    let lid = lid_vec.x;
    let dispatch_x = max(uniforms.counts_flags.w, 1u);
    let work_item_idx = wg_id.y * dispatch_x + wg_id.x;
    let work_item_count = uniforms.counts_flags.x;
    let valid_cluster = work_item_idx < work_item_count;

    if (lid == 0u) {
        atomicStore(&wg_hw_cluster_flag, 0u);
    }
    workgroupBarrier();

    var setups: array<TriSetup, 2>;
    var tri_active: array<bool, 2>;
    tri_active[0] = false;
    tri_active[1] = false;

    var clamped_tris: u32 = 0u;
    if (valid_cluster) {
        let item = work_items[work_item_idx];
        let header = cluster_headers[item.cluster_id];
        let inst = instances[item.instance_id];
        let mvp = uniforms.view_proj * inst.model;
        let hdr_tris = (header.stream_info.z >> 16u) & 0xFFFFu;
        clamped_tris = min(hdr_tris, uniforms.counts_flags.z);

        for (var p: u32 = 0u; p < 2u; p = p + 1u) {
            let tri_local = lid + p * 64u;
            if (tri_local < clamped_tris) {
                tri_active[p] = true;
                let st = setup_compressed_triangle(work_item_idx, item, header, tri_local, mvp);
                setups[p] = st;
                if (st.mode == 2u) {
                    atomicStore(&wg_hw_cluster_flag, 1u);
                }
            }
        }
    }

    workgroupBarrier();

    let is_hw = atomicLoad(&wg_hw_cluster_flag) != 0u;

    if (valid_cluster && lid == 0u) {
        if (is_hw) {
            let slot = atomicAdd(&routing_buf.hw_clusters_count, 1u);
            atomicAdd(&routing_buf.hw_triangles_count, clamped_tris);
            if (slot < uniforms.counts_flags.y) {
                routing_buf.hw_cluster_queue[slot] = work_item_idx;
            } else {
                atomicAdd(&routing_buf.hw_queue_overflow_count, 1u);
            }
        } else {
            atomicAdd(&routing_buf.sw_clusters_count, 1u);
            atomicAdd(&routing_buf.sw_triangles_count, clamped_tris);
        }
    }

    let w_u = u32(uniforms.viewport_params.x);

    for (var pass_idx: u32 = 0u; pass_idx < 2u; pass_idx = pass_idx + 1u) {
        var do_sw = valid_cluster && !is_hw && tri_active[pass_idx] && (setups[pass_idx].mode == 1u);
        if (valid_cluster && !is_hw && tri_active[pass_idx] && setups[pass_idx].mode == 0u) {
            atomicAdd(&routing_buf.culled_triangles_count, 1u);
        }

        let st = setups[pass_idx];
        var cur_start_x = st.start_x;
        var cur_start_y = st.start_y;
        var cur_end_x = st.end_x;
        var cur_end_y = st.end_y;

        var written_min = vec2<i32>(65536, 65536);
        var written_max = vec2<i32>(-1, -1);

        let step_x_w0 = (st.v2.y - st.v1.y) * SUBPIXEL_SCALE;
        let step_y_w0 = (st.v1.x - st.v2.x) * SUBPIXEL_SCALE;
        let step_x_w1 = (st.v0.y - st.v2.y) * SUBPIXEL_SCALE;
        let step_y_w1 = (st.v2.x - st.v0.x) * SUBPIXEL_SCALE;
        let step_x_w2 = (st.v1.y - st.v0.y) * SUBPIXEL_SCALE;
        let step_y_w2 = (st.v0.x - st.v1.x) * SUBPIXEL_SCALE;

        let min0 = select(1, 0, (step_x_w0 > 0) || (step_x_w0 == 0 && step_y_w0 > 0));
        let min1 = select(1, 0, (step_x_w1 > 0) || (step_x_w1 == 0 && step_y_w1 > 0));
        let min2 = select(1, 0, (step_x_w2 > 0) || (step_x_w2 == 0 && step_y_w2 > 0));

        for (var phase: u32 = 0u; phase < 2u; phase = phase + 1u) {
            if (do_sw) {
                let p_start = vec2<i32>(cur_start_x, cur_start_y) * SUBPIXEL_SCALE
                    + vec2<i32>(SUBPIXEL_HALF, SUBPIXEL_HALF);
                var row_w0 = edge_fn_i32(st.v1, st.v2, p_start);
                var row_w1 = edge_fn_i32(st.v2, st.v0, p_start);
                var row_w2 = edge_fn_i32(st.v0, st.v1, p_start);

                for (var y: i32 = cur_start_y; y <= cur_end_y; y = y + 1) {
                    var w0 = row_w0;
                    var w1 = row_w1;
                    var w2 = row_w2;

                    for (var x: i32 = cur_start_x; x <= cur_end_x; x = x + 1) {
                        if (w0 >= min0 && w1 >= min1 && w2 >= min2) {
                            var omm_pass = true;
                            if (st.omm_enabled != 0u) {
                                let bary = vec3<f32>(f32(w0), f32(w1), f32(w2)) * st.inv_area;
                                omm_pass = eval_software_omm(vec2<u32>(st.omm_mask_lo, st.omm_mask_hi), bary) != 0u;
                            }
                            if (omm_pass) {
                                let z = f32(w0) * st.z0 + f32(w1) * st.z1 + f32(w2) * st.z2;
                                if (z > 0.0 && z <= 1.0) {
                                    let depth_u32 = bitcast<u32>(z);
                                    let pixel_idx = u32(y) * w_u + u32(x);
                                    let vbase = pixel_idx * 3u;
                                    let prev = atomicMax(&screen_visbuf_atomic[vbase], depth_u32);

                                    if (phase == 0u) {
                                        if (prev == 0u) {
                                            atomicStore(&screen_visbuf_atomic[vbase + 1u], st.payload);
                                            atomicStore(&screen_visbuf_atomic[vbase + 2u], work_item_idx);
                                            atomicAdd(&routing_buf.sw_pixels_written, 1u);
                                        } else if (prev < depth_u32) {
                                            written_min = min(written_min, vec2<i32>(x, y));
                                            written_max = max(written_max, vec2<i32>(x, y));
                                            atomicAdd(&routing_buf.sw_pixels_written, 1u);
                                            atomicAdd(&routing_buf.contested_pixels_count, 1u);
                                        }
                                    } else if (prev == depth_u32) {
                                        atomicStore(&screen_visbuf_atomic[vbase + 1u], st.payload);
                                        atomicStore(&screen_visbuf_atomic[vbase + 2u], work_item_idx);
                                    }
                                }
                            }
                        }

                        w0 = w0 + step_x_w0;
                        w1 = w1 + step_x_w1;
                        w2 = w2 + step_x_w2;
                    }

                    row_w0 = row_w0 + step_y_w0;
                    row_w1 = row_w1 + step_y_w1;
                    row_w2 = row_w2 + step_y_w2;
                }
            }

            workgroupBarrier();

            do_sw = do_sw && (written_max.x >= 0);
            cur_start_x = written_min.x;
            cur_start_y = written_min.y;
            cur_end_x = written_max.x;
            cur_end_y = written_max.y;
        }
    }
}

@compute @workgroup_size(1, 1, 1)
fn cs_finalize_hw_args() {
    let hw_cnt = atomicLoad(&routing_buf.hw_clusters_count);
    let cap = uniforms.counts_flags.y;
    let hw_active = min(hw_cnt, cap);
    routing_buf.hw_vertex_count = uniforms.counts_flags.z * 3u;
    atomicStore(&routing_buf.hw_instance_count, hw_active);
    routing_buf.hw_first_vertex = 0u;
    routing_buf.hw_first_instance = 0u;
    // GPU-computed indirect compute grid for the mode-2 fallback consumer: one workgroup
    // (64 threads = 2 triangles/thread) per queued cluster slot.
    hw_dispatch_args[0] = min(hw_active, 65535u);
    hw_dispatch_args[1] = (hw_active + 65534u) / 65535u;
    hw_dispatch_args[2] = 1u;
}

// ----------------------------------------------------------------------------
// Mode-2 hardware-queue fallback consumer (`cs_compressed_hw_queue_fallback`)
//
// `cs_compressed_sw_raster` routes a whole cluster to `hw_cluster_queue` when any triangle
// crosses the near plane / clip z or exceeds the SW extent limit, and then writes no pixels for
// any triangle in that cluster. This pass walks the queue slots the GPU produced, clips each
// triangle in homogeneous clip space (w >= near_eps, z >= 0, z <= w), and covers pixels by
// ray-casting from the near-plane point through each pixel centre (Moller-Trumbore). This is the
// compute fallback that consumes the queue; it is not a hardware raster draw.
// ----------------------------------------------------------------------------

struct HwClipPoly {
    v: array<vec4<f32>, 8>,
    n: u32,
};

// WGSL has no `inverse` builtin. Cofactor inverse of a 4x4 column-major matrix (gl-matrix
// layout, `m[col][row]`); a singular matrix returns the input unchanged.
fn hw_mat4_inverse(m: mat4x4<f32>) -> mat4x4<f32> {
    let a00 = m[0][0];
    let a01 = m[0][1];
    let a02 = m[0][2];
    let a03 = m[0][3];
    let a10 = m[1][0];
    let a11 = m[1][1];
    let a12 = m[1][2];
    let a13 = m[1][3];
    let a20 = m[2][0];
    let a21 = m[2][1];
    let a22 = m[2][2];
    let a23 = m[2][3];
    let a30 = m[3][0];
    let a31 = m[3][1];
    let a32 = m[3][2];
    let a33 = m[3][3];

    let b00 = a00 * a11 - a01 * a10;
    let b01 = a00 * a12 - a02 * a10;
    let b02 = a00 * a13 - a03 * a10;
    let b03 = a01 * a12 - a02 * a11;
    let b04 = a01 * a13 - a03 * a11;
    let b05 = a02 * a13 - a03 * a12;
    let b06 = a20 * a31 - a21 * a30;
    let b07 = a20 * a32 - a22 * a30;
    let b08 = a20 * a33 - a23 * a30;
    let b09 = a21 * a32 - a22 * a31;
    let b10 = a21 * a33 - a23 * a31;
    let b11 = a22 * a33 - a23 * a32;
    let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (abs(det) < 1e-30) {
        return m;
    }
    let inv_det = 1.0 / det;
    var out: mat4x4<f32>;
    out[0][0] = (a11 * b11 - a12 * b10 + a13 * b09) * inv_det;
    out[0][1] = (-a01 * b11 + a02 * b10 - a03 * b09) * inv_det;
    out[0][2] = (a31 * b05 - a32 * b04 + a33 * b03) * inv_det;
    out[0][3] = (-a21 * b05 + a22 * b04 - a23 * b03) * inv_det;
    out[1][0] = (-a10 * b11 + a12 * b08 - a13 * b07) * inv_det;
    out[1][1] = (a00 * b11 - a02 * b08 + a03 * b07) * inv_det;
    out[1][2] = (-a30 * b05 + a32 * b02 - a33 * b01) * inv_det;
    out[1][3] = (a20 * b05 - a22 * b02 + a23 * b01) * inv_det;
    out[2][0] = (a10 * b10 - a11 * b08 + a13 * b06) * inv_det;
    out[2][1] = (-a00 * b10 + a01 * b08 - a03 * b06) * inv_det;
    out[2][2] = (a30 * b04 - a31 * b02 + a33 * b00) * inv_det;
    out[2][3] = (-a20 * b04 + a21 * b02 - a23 * b00) * inv_det;
    out[3][0] = (-a10 * b09 + a11 * b07 - a12 * b06) * inv_det;
    out[3][1] = (a00 * b09 - a01 * b07 + a02 * b06) * inv_det;
    out[3][2] = (-a30 * b03 + a31 * b01 - a32 * b00) * inv_det;
    out[3][3] = (a20 * b03 - a21 * b01 + a22 * b00) * inv_det;
    return out;
}

fn hw_clip_distance(p: vec4<f32>, plane: u32, near_eps: f32) -> f32 {
    if (plane == 0u) {
        return p.w - near_eps;
    }
    if (plane == 1u) {
        return p.z;
    }
    return p.w - p.z;
}

fn hw_clip_poly(poly: HwClipPoly, plane: u32, near_eps: f32) -> HwClipPoly {
    var out: HwClipPoly;
    out.n = 0u;
    let count = poly.n;
    if (count == 0u) {
        return out;
    }
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let a = poly.v[i];
        let b = poly.v[(i + 1u) % count];
        let da = hw_clip_distance(a, plane, near_eps);
        let db = hw_clip_distance(b, plane, near_eps);
        let a_in = da >= 0.0;
        let b_in = db >= 0.0;
        if (a_in) {
            if (out.n < 8u) {
                out.v[out.n] = a;
                out.n = out.n + 1u;
            }
        }
        if (a_in != b_in) {
            let t = da / (da - db);
            let p = mix(a, b, t);
            if (out.n < 8u) {
                out.v[out.n] = p;
                out.n = out.n + 1u;
            }
        }
    }
    return out;
}

fn hw_screen_point(p: vec4<f32>, w_f: f32, h_f: f32) -> vec2<f32> {
    let ndc = p.xyz / p.w;
    return vec2<f32>((ndc.x * 0.5 + 0.5) * w_f, (0.5 - ndc.y * 0.5) * h_f);
}

// Returns (t, bary0, bary1, bary2); `t < 0` is a miss.
fn hw_ray_triangle(
    ro: vec3<f32>,
    rd: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
) -> vec4<f32> {
    let e1 = b - a;
    let e2 = c - a;
    let pv = cross(rd, e2);
    let det = dot(e1, pv);
    if (abs(det) < 1e-20) {
        return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
    }
    let inv_det = 1.0 / det;
    let tv = ro - a;
    let u = dot(tv, pv) * inv_det;
    if (u < 0.0 || u > 1.0) {
        return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
    }
    let qv = cross(tv, e1);
    let v = dot(rd, qv) * inv_det;
    if (v < 0.0 || u + v > 1.0) {
        return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
    }
    let t = dot(e2, qv) * inv_det;
    return vec4<f32>(t, 1.0 - u - v, u, v);
}

fn hw_rasterize_ray_triangle(
    wp0: vec3<f32>,
    wp1: vec3<f32>,
    wp2: vec3<f32>,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    inv_vp: mat4x4<f32>,
    w_f: f32,
    h_f: f32,
    payload: u32,
    work_item_idx: u32,
    omm_enabled: bool,
    omm_lo: u32,
    omm_hi: u32,
) {
    // Two phases mirror cs_compressed_sw_raster: phase 0 advances depth and writes the payload,
    // phase 1 re-stores the payload where the depth buffer still holds this triangle's depth.
    for (var phase: u32 = 0u; phase < 2u; phase = phase + 1u) {
        for (var py: i32 = y0; py <= y1; py = py + 1i) {
            for (var px: i32 = x0; px <= x1; px = px + 1i) {
                let ndc_x = (f32(px) + 0.5) / w_f * 2.0 - 1.0;
                let ndc_y = 1.0 - (f32(py) + 0.5) / h_f * 2.0;
                let nh = inv_vp * vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
                let fh = inv_vp * vec4<f32>(ndc_x, ndc_y, 1.0, 1.0);
                let ro = nh.xyz / nh.w;
                let rd = fh.xyz / fh.w - ro;
                let hit = hw_ray_triangle(ro, rd, wp0, wp1, wp2);
                if (hit.x > 0.0) {
                    var pass_pixel = true;
                    if (omm_enabled) {
                        pass_pixel = eval_software_omm(vec2<u32>(omm_lo, omm_hi), hit.yzw) != 0u;
                    }
                    if (pass_pixel) {
                        let hit_world = ro + rd * hit.x;
                        let hc = uniforms.view_proj * vec4<f32>(hit_world, 1.0);
                        if (hc.w > 0.0) {
                            let nz = hc.z / hc.w;
                            if (nz >= 0.0 && nz <= 1.0) {
                                let z = 1.0 - nz;
                                let pixel_idx = u32(py) * u32(w_f) + u32(px);
                                let vbase = pixel_idx * 3u;
                                if (phase == 0u) {
                                    let depth_u32 = bitcast<u32>(z);
                                    let prev = atomicMax(&screen_visbuf_atomic[vbase], depth_u32);
                                    if (prev < depth_u32) {
                                        atomicStore(&screen_visbuf_atomic[vbase + 1u], payload);
                                        atomicStore(&screen_visbuf_atomic[vbase + 2u], work_item_idx);
                                        atomicAdd(&routing_buf.hw_queue_counters[3], 1u);
                                        if (prev != 0u) {
                                            atomicAdd(&routing_buf.hw_queue_counters[4], 1u);
                                        }
                                    }
                                } else if (atomicLoad(&screen_visbuf_atomic[vbase]) == bitcast<u32>(z)) {
                                    atomicStore(&screen_visbuf_atomic[vbase + 1u], payload);
                                    atomicStore(&screen_visbuf_atomic[vbase + 2u], work_item_idx);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_compressed_hw_queue_fallback(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_vec: vec3<u32>,
) {
    let lid = lid_vec.x;
    let slot = wg_id.y * 65535u + wg_id.x;
    let cap = uniforms.counts_flags.y;
    let hw_active = min(atomicLoad(&routing_buf.hw_clusters_count), cap);
    if (slot >= hw_active) {
        return;
    }
    if (lid == 0u) {
        atomicAdd(&routing_buf.hw_queue_counters[0], 1u);
    }

    let work_item_idx = routing_buf.hw_cluster_queue[slot];
    let item = work_items[work_item_idx];
    let header = cluster_headers[item.cluster_id];
    let inst = instances[item.instance_id];
    let hdr_tris = (header.stream_info.z >> 16u) & 0xFFFFu;
    let tri_count = min(hdr_tris, uniforms.counts_flags.z);
    let w_f = uniforms.viewport_params.x;
    let h_f = uniforms.viewport_params.y;
    let near_eps = uniforms.viewport_params.w;
    let inv_vp = hw_mat4_inverse(uniforms.view_proj);
    let omm_enabled = (item.const_attr_mask & CONST_SOFTWARE_OMM_BIT) != 0u;
    let omm_empty = omm_enabled && item._pad0 == 0u && item._pad1 == 0u;

    for (var pass_idx: u32 = 0u; pass_idx < 2u; pass_idx = pass_idx + 1u) {
        let tri_local = lid + pass_idx * 64u;
        if (tri_local < tri_count && !omm_empty) {
            atomicAdd(&routing_buf.hw_queue_counters[1], 1u);
            let tri_idx = unpack_cluster_triangle_indices(header, tri_local);
            let lp0 = eval_deform_pos(unpack_cluster_position(header, tri_idx.x), item.cluster_flags);
            let lp1 = eval_deform_pos(unpack_cluster_position(header, tri_idx.y), item.cluster_flags);
            let lp2 = eval_deform_pos(unpack_cluster_position(header, tri_idx.z), item.cluster_flags);
            let wp0 = (inst.model * vec4<f32>(lp0, 1.0)).xyz;
            let wp1 = (inst.model * vec4<f32>(lp1, 1.0)).xyz;
            let wp2 = (inst.model * vec4<f32>(lp2, 1.0)).xyz;
            let c0 = uniforms.view_proj * vec4<f32>(wp0, 1.0);
            let c1 = uniforms.view_proj * vec4<f32>(wp1, 1.0);
            let c2 = uniforms.view_proj * vec4<f32>(wp2, 1.0);

            var poly: HwClipPoly;
            poly.v[0] = c0;
            poly.v[1] = c1;
            poly.v[2] = c2;
            poly.n = 3u;
            poly = hw_clip_poly(poly, 0u, near_eps);
            poly = hw_clip_poly(poly, 1u, near_eps);
            poly = hw_clip_poly(poly, 2u, near_eps);

            if (poly.n >= 3u) {
                let first_s = hw_screen_point(poly.v[0], w_f, h_f);
                var min_s = first_s;
                var max_s = first_s;
                var prev_s = first_s;
                var area = 0.0;
                for (var vi: u32 = 1u; vi < poly.n; vi = vi + 1u) {
                    let cur_s = hw_screen_point(poly.v[vi], w_f, h_f);
                    min_s = min(min_s, cur_s);
                    max_s = max(max_s, cur_s);
                    if (vi >= 2u) {
                        area = area + edge_fn_f32(first_s, prev_s, cur_s);
                    }
                    prev_s = cur_s;
                }
                if (area > 0.0) {
                    let x0 = max(i32(floor(min_s.x)), 0);
                    let y0 = max(i32(floor(min_s.y)), 0);
                    let x1 = min(i32(ceil(max_s.x)), i32(w_f) - 1);
                    let y1 = min(i32(ceil(max_s.y)), i32(h_f) - 1);
                    if (x0 <= x1 && y0 <= y1) {
                        atomicAdd(&routing_buf.hw_queue_counters[2], 1u);
                        let payload = pack_visbuf_payload_wgsl(
                            item.instance_id,
                            (work_item_idx << 1u) | (tri_local >> 6u),
                            tri_local & 63u,
                        );
                        hw_rasterize_ray_triangle(
                            wp0,
                            wp1,
                            wp2,
                            x0,
                            y0,
                            x1,
                            y1,
                            inv_vp,
                            w_f,
                            h_f,
                            payload,
                            work_item_idx,
                            omm_enabled,
                            item._pad0,
                            item._pad1,
                        );
                    }
                }
            }
        }
    }
}
"#;

/// G3p hardware `RenderPass` consumer for `hw_cluster_queue` (mode-2 near / oversized clusters).
///
/// This string is appended to [`COMPRESSED_SW_RASTER_WGSL`] at pipeline-build time, so the vertex
/// shader below reuses that module's exact compressed header / vertex-word / index-byte decode,
/// wind deformation, OMM predicate and VisBuffer payload packing. It declares:
///
/// * `vs_compressed_hw_cluster` — vertex pulling with `@builtin(vertex_index)` / `@builtin(instance_index)`:
///   instance `slot` is one `routing_buf.hw_cluster_queue[slot]` entry, vertex index is
///   `tri_local * 3 + corner` (the GPU `DrawIndirectArgs.vertex_count` is `max_cluster_tris * 3`).
///   The clip-space z is flipped to reverse-Z (`w - z`) so hardware depth compare `Greater`
///   matches the SW rasterizer's `1 - ndc.z` convention.
/// * `fs_compressed_hw_cluster` — writes `R32Uint` `depth_bits`, `payload`, `work_item` attachments
///   (the same values the SW compute rasterizer would have stored) and applies software OMM.
/// * `cs_compressed_hw_render_pass_merge` — per-pixel merge of the hardware depth/payload/work-item
///   attachments into the shared `screen_depth_atomic` / `screen_payload_atomic` /
///   `screen_work_item_atomic` storage buffers (larger reverse-Z wins; a tie keeps the SW value),
///   and fills the hardware-queue counters.
pub const COMPRESSED_HW_RENDER_PASS_WGSL: &str = r#"

struct HwRenderVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) payload: u32,
    @location(1) @interpolate(flat) work_item: u32,
    @location(2) @interpolate(linear) bary: vec3<f32>,
    @location(3) @interpolate(flat) omm: vec3<u32>,
};

struct HwRenderFragmentOutput {
    @location(0) depth_bits: u32,
    @location(1) payload: u32,
    @location(2) work_item: u32,
};

// Read-only view of the routing header + `hw_cluster_queue` (same bytes as
// `GpuCompressedRoutingBuffer`, but without atomics so the vertex stage needs no
// VERTEX_WRITABLE_STORAGE feature). Bound at group(1) binding 0 for the RenderPass pipeline.
struct HwQueueReadView {
    hw_vertex_count: u32,
    hw_instance_count: u32,
    hw_first_vertex: u32,
    hw_first_instance: u32,
    sw_clusters_count: u32,
    hw_clusters_count: u32,
    sw_triangles_count: u32,
    hw_triangles_count: u32,
    sw_pixels_written: u32,
    culled_triangles_count: u32,
    contested_pixels_count: u32,
    hw_queue_overflow_count: u32,
    hw_queue_counters: array<u32, 8>,
    hw_cluster_queue: array<u32>,
};
@group(1) @binding(0) var<storage, read> hw_queue: HwQueueReadView;

// Hardware coverage attachments (merge compute pass, group(1) bindings 1..3): depth bits,
// VisBuffer payload, work-item index.
@group(1) @binding(1) var hw_render_depth_tex: texture_2d<u32>;
@group(1) @binding(2) var hw_render_payload_tex: texture_2d<u32>;
@group(1) @binding(3) var hw_render_work_item_tex: texture_2d<u32>;

@vertex
fn vs_compressed_hw_cluster(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) slot: u32,
) -> HwRenderVertexOutput {
    var out: HwRenderVertexOutput;
    // Degenerate (zero-area) default for tails / software-OMM pre-rejected clusters.
    out.position = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    out.payload = 0u;
    out.work_item = 0u;
    out.bary = vec3<f32>(0.0);
    out.omm = vec3<u32>(0u);

    // DrawIndirectArgs.instance_count is min(hw_clusters_count, capacity): one instance = one
    // queued cluster slot. DrawIndirectArgs.vertex_count is max_cluster_tris * 3.
    let work_item_idx = hw_queue.hw_cluster_queue[slot];
    let item = work_items[work_item_idx];
    let header = cluster_headers[item.cluster_id];
    let tri_local = vertex_index / 3u;
    let corner = vertex_index % 3u;
    let hdr_tris = (header.stream_info.z >> 16u) & 0xFFFFu;
    let tri_count = min(hdr_tris, uniforms.counts_flags.z);
    let omm_enabled = (item.const_attr_mask & CONST_SOFTWARE_OMM_BIT) != 0u;
    let omm_empty = omm_enabled && item._pad0 == 0u && item._pad1 == 0u;
    if (tri_local >= tri_count || omm_empty) {
        return out;
    }

    let tri_idx = unpack_cluster_triangle_indices(header, tri_local);
    var corner_idx = tri_idx.x;
    if (corner == 1u) {
        corner_idx = tri_idx.y;
    } else if (corner == 2u) {
        corner_idx = tri_idx.z;
    }

    let local_pos = eval_deform_pos(
        unpack_cluster_position(header, corner_idx),
        item.cluster_flags,
    );
    let world = (instances[item.instance_id].model * vec4<f32>(local_pos, 1.0)).xyz;
    let clip = uniforms.view_proj * vec4<f32>(world, 1.0);

    // Reverse-Z: clip.z' = w - z gives ndc.z' = 1 - ndc.z, identical to the SW rasterizer's
    // `1 - ndc.z` write. The clip volume is unchanged (z' in [0, w] <=> z in [0, w]), so hardware
    // near/far clipping does the same homogeneous clipping the compute fallback did by hand.
    out.position = vec4<f32>(clip.x, clip.y, clip.w - clip.z, clip.w);
    out.payload = pack_visbuf_payload_wgsl(
        item.instance_id,
        (work_item_idx << 1u) | (tri_local >> 6u),
        tri_local & 63u,
    );
    out.work_item = work_item_idx;
    out.bary = vec3<f32>(
        select(0.0, 1.0, corner == 0u),
        select(0.0, 1.0, corner == 1u),
        select(0.0, 1.0, corner == 2u),
    );
    out.omm = vec3<u32>(select(0u, 1u, omm_enabled), item._pad0, item._pad1);
    return out;
}

@fragment
fn fs_compressed_hw_cluster(in: HwRenderVertexOutput) -> HwRenderFragmentOutput {
    var out: HwRenderFragmentOutput;
    if (in.omm.x != 0u) {
        if (eval_software_omm(vec2<u32>(in.omm.y, in.omm.z), in.bary) == 0u) {
            discard;
        }
    }
    // @builtin(position).z is the hardware-interpolated depth in [0, 1] for this wgpu viewport
    // (ndc.z' = 1 - ndc.z), which is the exact u32 the SW rasterizer stores via bitcast.
    let depth = in.position.z;
    if (depth <= 0.0 || depth > 1.0) {
        discard;
    }
    out.depth_bits = bitcast<u32>(depth);
    out.payload = in.payload;
    out.work_item = in.work_item;
    return out;
}

@compute @workgroup_size(64, 1, 1)
fn cs_compressed_hw_render_pass_merge(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w_u = u32(uniforms.viewport_params.x);
    let h_u = u32(uniforms.viewport_params.y);
    let total = w_u * h_u;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    if (idx == 0u) {
        let hw_active = min(
            atomicLoad(&routing_buf.hw_clusters_count),
            uniforms.counts_flags.y,
        );
        atomicStore(&routing_buf.hw_queue_counters[0], hw_active);
        atomicStore(&routing_buf.hw_queue_counters[1], atomicLoad(&routing_buf.hw_triangles_count));
        // RenderPass: triangles submitted to the vertex shader / hardware rasterizer (the
        // compute fallback's "rasterized" count instead counts triangles surviving clipping).
        atomicStore(&routing_buf.hw_queue_counters[2], atomicLoad(&routing_buf.hw_triangles_count));
    }
    let coord = vec2<i32>(i32(idx % w_u), i32(idx / w_u));
    let hw_depth = textureLoad(hw_render_depth_tex, coord, 0).x;
    if (hw_depth == 0u) {
        return;
    }
    let vbase = idx * 3u;
    let sw_depth = atomicLoad(&screen_visbuf_atomic[vbase]);
    if (hw_depth > sw_depth) {
        atomicStore(&screen_visbuf_atomic[vbase], hw_depth);
        atomicStore(
            &screen_visbuf_atomic[vbase + 1u],
            textureLoad(hw_render_payload_tex, coord, 0).x,
        );
        atomicStore(
            &screen_visbuf_atomic[vbase + 2u],
            textureLoad(hw_render_work_item_tex, coord, 0).x,
        );
        atomicAdd(&routing_buf.hw_queue_counters[3], 1u);
        if (sw_depth != 0u) {
            atomicAdd(&routing_buf.hw_queue_counters[4], 1u);
        }
    }
}
"#;

/// Portable WGSL compute module for `cs_hierarchy_selection_to_visbuf_work_items`: the GPU
/// hierarchy culler's selected cut → compressed VisBuf work items + indirect raster dispatch
/// args, with no CPU readback in the path.
///
/// One workgroup (64 threads) handles 64 selected `(instance, cluster)` records. Thread 0 writes
/// the six-word produce/dispatch block: `[dispatch_x, dispatch_y, dispatch_z, produced_count,
/// selected_count, overflow]`. Only the first `min(selected, capacity)` work items are written;
/// the raster pass is then dispatched with `dispatch_workgroups_indirect` from the same block.
pub const NANITE_VISBUF_WORK_ITEM_PRODUCE_WGSL: &str = r#"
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

struct GpuCompressedClusterWorkItem {
    instance_id: u32,
    cluster_id: u32,
    const_attr_mask: u32,
    const_normal_oct: u32,
    const_material_id: u32,
    cluster_flags: u32,
    pad0: u32,
    pad1: u32,
};

struct GpuVisBufWorkItemProduceUniforms {
    capacity: u32,
    max_dispatch_x: u32,
    reserved0: u32,
    reserved1: u32,
};

@group(0) @binding(0) var<storage, read> visible_draws: array<GpuVisibleClusterDraw>;
@group(0) @binding(1) var<storage, read> cull_state: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> work_items_out: array<GpuCompressedClusterWorkItem>;
@group(0) @binding(3) var<storage, read_write> raster_dispatch_args: array<u32>;
@group(0) @binding(4) var<uniform> produce_params: GpuVisBufWorkItemProduceUniforms;

@compute @workgroup_size(64, 1, 1)
fn cs_hierarchy_selection_to_visbuf_work_items(@builtin(global_invocation_id) gid: vec3<u32>) {
    let selected_count = atomicLoad(&cull_state[0]);
    let overflow = atomicLoad(&cull_state[1]);
    let capacity = produce_params.capacity;
    let count = min(selected_count, capacity);
    if (gid.x == 0u) {
        // [dispatch_x, dispatch_y, dispatch_z, produced_count, selected_count, overflow]
        raster_dispatch_args[0] = min(count, produce_params.max_dispatch_x);
        raster_dispatch_args[1] = 1u;
        raster_dispatch_args[2] = 1u;
        raster_dispatch_args[3] = count;
        raster_dispatch_args[4] = selected_count;
        raster_dispatch_args[5] = overflow;
    }
    let idx = gid.x;
    if (idx >= count) {
        return;
    }
    let draw = visible_draws[idx];
    // Identity pool: pool header `cluster_index` is the DAG cluster index. The visbuf instance
    // array is ordered by culler instance index.
    work_items_out[idx] = GpuCompressedClusterWorkItem(
        draw.instance_index,
        draw.cluster_index,
        0u, 0u, 0u, 0u, 0u, 0u,
    );
}
"#;

/// Portable WGSL compute module for `cs_compressed_visbuf_shade`:
/// compressed-in-VRAM vertex unpacking, perspective-correct barycentrics, Rayleigh/Mie sky,
/// Cook-Torrance GGX PBR, material-ID procedural shaders, 64-light MegaLights loop,
/// aerial perspective haze, and ACES filmic tonemap to packed `RGBA8`.
pub const COMPRESSED_VISBUF_SHADE_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const CLUSTER_FLAG_POS_16_16_16: u32 = 1u << 0u;
const CLUSTER_FLAG_HAS_NORMAL: u32 = 1u << 1u;
const CLUSTER_FLAG_HAS_UV: u32 = 1u << 2u;
const CLUSTER_FLAG_COMPACT_ATTRS_8B: u32 = 1u << 3u;
const CLUSTER_FLAG_GLOBAL_GRID_SNAP: u32 = 1u << 4u;

const CONST_NORMAL_BIT: u32 = 1u << 0u;
const CONST_MATERIAL_BIT: u32 = 1u << 1u;

const MAT_SKYSCRAPER_GLASS: u32 = 1u;
const MAT_WET_ASPHALT: u32 = 2u;
const MAT_CONCRETE_SIDEWALK: u32 = 3u;
const MAT_BOTANICAL_BARK: u32 = 4u;
const MAT_BOTANICAL_FOLIAGE: u32 = 5u;
const MAT_WATERFRONT: u32 = 6u;

struct GpuCompressedShadeUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos_exposure: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_haze: vec4<f32>,
    sky_zenith_time: vec4<f32>,
    sky_horizon_fog: vec4<f32>,
    viewport_light_counts: vec4<u32>,
};

struct GpuCityLight {
    pos_radius: vec4<f32>,
    color_intensity: vec4<f32>,
};

struct GpuCityLightUniformBlock {
    lights: array<GpuCityLight, 64>,
};

struct GpuCompressedClusterWorkItem {
    instance_id: u32,
    cluster_id: u32,
    const_attr_mask: u32,
    const_normal_oct: u32,
    const_material_id: u32,
    cluster_flags: u32,
    _pad0: u32,
    _pad1: u32,
};

struct QuantizedClusterHeader {
    aabb_min_uv_min_x: vec4<f32>,
    aabb_extent_uv_min_y: vec4<f32>,
    uv_extent_grid: vec4<f32>,
    stream_info: vec4<u32>,
};

struct GpuVisBufInstance {
    model: mat4x4<f32>,
    albedo_roughness: vec4<f32>,
    emissive_metallic: vec4<f32>,
    material_params: vec4<u32>,
};

struct UnpackedVert {
    position: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
};

struct SurfaceParams {
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    emissive: vec3<f32>,
    normal: vec3<f32>,
    sss_strength: f32,
};

@group(0) @binding(0) var<uniform> shade_cfg: GpuCompressedShadeUniforms;
@group(0) @binding(1) var<uniform> city_lights: GpuCityLightUniformBlock;
@group(0) @binding(2) var<storage, read> work_items: array<GpuCompressedClusterWorkItem>;
@group(0) @binding(3) var<storage, read> cluster_headers: array<QuantizedClusterHeader>;
@group(0) @binding(4) var<storage, read> packed_vertex_words: array<u32>;
@group(0) @binding(5) var<storage, read> packed_index_words: array<u32>;
@group(0) @binding(6) var<storage, read> instances: array<GpuVisBufInstance>;
@group(0) @binding(7) var<storage, read> screen_visbuf_ro: array<u32>;
@group(0) @binding(8) var<storage, read_write> output_rgba8: array<u32>;

fn decode_octahedral_coords(f: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    let len = length(n);
    return select(vec3<f32>(0.0, 0.0, 1.0), n / len, len > 0.0);
}

fn decode_octahedral_normal(packed: u32) -> vec3<f32> {
    let sx = bitcast<i32>(packed << 16u) >> 16u;
    let sy = bitcast<i32>(packed) >> 16u;
    let f = clamp(vec2<f32>(f32(sx), f32(sy)) * (1.0 / 32767.0), vec2<f32>(-1.0), vec2<f32>(1.0));
    return decode_octahedral_coords(f);
}

fn decode_octahedral_normal_8b(packed_16: u32) -> vec3<f32> {
    let sx = bitcast<i32>(packed_16 << 24u) >> 24u;
    let sy = bitcast<i32>(packed_16 << 16u) >> 24u;
    let f = clamp(vec2<f32>(f32(sx), f32(sy)) * (1.0 / 127.0), vec2<f32>(-1.0), vec2<f32>(1.0));
    return decode_octahedral_coords(f);
}

fn decode_uv_unorm16x2(packed: u32, uv_min: vec2<f32>, uv_extent: vec2<f32>) -> vec2<f32> {
    let qu = f32(packed & 0xFFFFu) * (1.0 / 65535.0);
    let qv = f32((packed >> 16u) & 0xFFFFu) * (1.0 / 65535.0);
    return uv_min + vec2<f32>(qu, qv) * uv_extent;
}

fn decode_uv_unorm8x2(packed_16: u32, uv_min: vec2<f32>, uv_extent: vec2<f32>) -> vec2<f32> {
    let qu = f32(packed_16 & 0xFFu) * (1.0 / 255.0);
    let qv = f32((packed_16 >> 8u) & 0xFFu) * (1.0 / 255.0);
    return uv_min + vec2<f32>(qu, qv) * uv_extent;
}

fn unpack_index_byte(index_word_offset: u32, byte_idx: u32) -> u32 {
    let word = packed_index_words[index_word_offset + (byte_idx >> 2u)];
    let shift = (byte_idx & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn unpack_cluster_triangle_indices(header: QuantizedClusterHeader, tri_idx: u32) -> vec3<u32> {
    let base_word = header.stream_info.y;
    let b0 = tri_idx * 3u;
    return vec3<u32>(
        unpack_index_byte(base_word, b0),
        unpack_index_byte(base_word, b0 + 1u),
        unpack_index_byte(base_word, b0 + 2u),
    );
}

fn unpack_cluster_vertex(header: QuantizedClusterHeader, local_vert_idx: u32) -> UnpackedVert {
    let flags = header.stream_info.w & 0xFFFFu;
    let stride = (header.stream_info.w >> 16u) & 0xFFFFu;
    let base = header.stream_info.x + local_vert_idx * stride;

    let aabb_min = header.aabb_min_uv_min_x.xyz;
    let aabb_extent = header.aabb_extent_uv_min_y.xyz;
    let uv_min = vec2<f32>(header.aabb_min_uv_min_x.w, header.aabb_extent_uv_min_y.w);
    let uv_extent = header.uv_extent_grid.xy;
    let grid_step = header.uv_extent_grid.z;

    let use_grid = (flags & CLUSTER_FLAG_GLOBAL_GRID_SNAP) != 0u;
    let use_16 = (flags & CLUSTER_FLAG_POS_16_16_16) != 0u;

    var pos: vec3<f32>;
    var attr_word_offset: u32;

    if (use_16) {
        let w0 = packed_vertex_words[base];
        let w1 = packed_vertex_words[base + 1u];
        let q = vec3<f32>(
            f32(w0 & 0xFFFFu),
            f32((w0 >> 16u) & 0xFFFFu),
            f32(w1 & 0xFFFFu),
        );
        if (use_grid) {
            pos = (aabb_min + q) * grid_step;
        } else {
            pos = aabb_min + (q * (1.0 / 65535.0)) * aabb_extent;
        }
        attr_word_offset = base + 2u;
    } else {
        let w0 = packed_vertex_words[base];
        let q = vec3<f32>(
            f32(w0 & 0x7FFu),
            f32((w0 >> 11u) & 0x7FFu),
            f32((w0 >> 22u) & 0x3FFu),
        );
        if (use_grid) {
            pos = (aabb_min + q) * grid_step;
        } else {
            pos = aabb_min + (q * vec3<f32>(1.0 / 2047.0, 1.0 / 2047.0, 1.0 / 1023.0)) * aabb_extent;
        }
        attr_word_offset = base + 1u;
    }

    let has_normal = (flags & CLUSTER_FLAG_HAS_NORMAL) != 0u;
    let has_uv = (flags & CLUSTER_FLAG_HAS_UV) != 0u;
    let compact_8b = (flags & CLUSTER_FLAG_COMPACT_ATTRS_8B) != 0u;

    var normal = vec3<f32>(0.0, 0.0, 1.0);
    var uv = vec2<f32>(0.0, 0.0);

    if (compact_8b) {
        let packed_attr = packed_vertex_words[attr_word_offset];
        normal = decode_octahedral_normal_8b(packed_attr & 0xFFFFu);
        uv = decode_uv_unorm8x2((packed_attr >> 16u) & 0xFFFFu, uv_min, uv_extent);
    } else {
        if (has_normal) {
            normal = decode_octahedral_normal(packed_vertex_words[attr_word_offset]);
        }
        if (has_uv) {
            let uv_word_idx = attr_word_offset + select(0u, 1u, has_normal);
            uv = decode_uv_unorm16x2(packed_vertex_words[uv_word_idx], uv_min, uv_extent);
        }
    }

    var out_v: UnpackedVert;
    out_v.position = pos;
    out_v.normal = normal;
    out_v.uv = uv;
    return out_v;
}

fn edge_fn_f32(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> f32 {
    return (b.y - a.y) * (c.x - a.x) - (b.x - a.x) * (c.y - a.y);
}

// Ray-triangle intersection for triangles whose three vertices do not all sit in front of the
// near plane. The raster fallback clips them and covers pixels with the same ray test; the
// ordinary screen-barycentric reconstruction below is invalid once any clip.w <= 0.
// Returns (t, bary0, bary1, bary2); `t < 0` is a miss.
fn shade_ray_triangle(
    ro: vec3<f32>,
    rd: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
) -> vec4<f32> {
    let e1 = b - a;
    let e2 = c - a;
    let pv = cross(rd, e2);
    let det = dot(e1, pv);
    if (abs(det) < 1e-20) {
        return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
    }
    let inv_det = 1.0 / det;
    let tv = ro - a;
    let u = dot(tv, pv) * inv_det;
    if (u < 0.0 || u > 1.0) {
        return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
    }
    let qv = cross(tv, e1);
    let v = dot(rd, qv) * inv_det;
    if (v < 0.0 || u + v > 1.0) {
        return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
    }
    let t = dot(e2, qv) * inv_det;
    return vec4<f32>(t, 1.0 - u - v, u, v);
}

fn hash21(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453123);
}

// Rayleigh + Mie Henyey-Greenstein sky dome + sun disk.
fn eval_sky_radiance(ray_dir: vec3<f32>) -> vec3<f32> {
    let sun_dir = normalize(shade_cfg.sun_dir_intensity.xyz);
    let sun_color = shade_cfg.sun_color_haze.xyz;
    let zenith = shade_cfg.sky_zenith_time.xyz;
    let horizon = shade_cfg.sky_horizon_fog.xyz;

    let up_t = clamp(ray_dir.y, 0.0, 1.0);
    let rayleigh_t = pow(up_t, 0.55);
    var sky = mix(horizon, zenith, rayleigh_t);

    let cos_theta = clamp(dot(ray_dir, sun_dir), -1.0, 1.0);
    let rayleigh_phase = 0.75 * (1.0 + cos_theta * cos_theta);
    sky = sky * (0.78 + 0.22 * rayleigh_phase);

    // Henyey-Greenstein Mie forward scatter halo (g = 0.78).
    let g = 0.78;
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.001);
    let mie = (1.0 - g2) / (4.0 * PI * pow(denom, 1.5));
    sky = sky + sun_color * mie * 0.42;

    // Crisp solar disk.
    let sun_disk = smoothstep(0.9985, 0.9996, cos_theta);
    sky = sky + sun_color * shade_cfg.sun_dir_intensity.w * sun_disk * 3.5;

    // Ground hemisphere reflection tint below horizon.
    if (ray_dir.y < 0.0) {
        let ground_t = clamp(-ray_dir.y * 3.0, 0.0, 1.0);
        sky = mix(horizon * 0.65, vec3<f32>(0.04, 0.05, 0.07), ground_t);
    }

    return max(sky, vec3<f32>(0.0));
}

// Cook-Torrance GGX PBR microfacet BRDF.
fn eval_ggx_brdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_v = max(dot(n, v), 0.001);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }

    let h = normalize(v + l);
    let n_dot_h = max(dot(n, h), 0.0);
    let h_dot_v = max(dot(h, v), 0.0);

    let r = clamp(roughness, 0.045, 1.0);
    let a = r * r;
    let a2 = a * a;

    // GGX Normal Distribution Function.
    let d_denom = (n_dot_h * n_dot_h) * (a2 - 1.0) + 1.0;
    let ndf = a2 / max(PI * d_denom * d_denom, 1e-5);

    // Smith-Schlick GGX Geometry term.
    let k = ((r + 1.0) * (r + 1.0)) * 0.125;
    let g_v = n_dot_v / (n_dot_v * (1.0 - k) + k);
    let g_l = n_dot_l / (n_dot_l * (1.0 - k) + k);
    let geom = g_v * g_l;

    // Schlick Fresnel.
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - h_dot_v, 0.0, 1.0), 5.0);

    let spec = (ndf * geom * fresnel) / max(4.0 * n_dot_v * n_dot_l, 0.001);
    let kd = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
    let diff = kd * albedo * (1.0 / PI);
    return (diff + spec) * n_dot_l;
}

fn eval_material_surface(
    mat_id: u32,
    inst: GpuVisBufInstance,
    world_pos: vec3<f32>,
    world_n: vec3<f32>,
    uv: vec2<f32>,
) -> SurfaceParams {
    var surf: SurfaceParams;
    surf.albedo = inst.albedo_roughness.xyz;
    surf.roughness = clamp(inst.albedo_roughness.w, 0.05, 1.0);
    surf.metallic = clamp(inst.emissive_metallic.w, 0.0, 1.0);
    surf.emissive = inst.emissive_metallic.xyz;
    surf.normal = world_n;
    surf.sss_strength = 0.0;

    if (mat_id == MAT_SKYSCRAPER_GLASS) {
        let grid_uv = uv * vec2<f32>(8.0, 14.0);
        let cell_id = floor(grid_uv);
        let cell_f = fract(grid_uv);
        let mullion = step(0.08, cell_f.x) * step(cell_f.x, 0.92)
            * step(0.10, cell_f.y) * step(cell_f.y, 0.90);
        let lit_hash = hash21(cell_id + vec2<f32>(floor(world_pos.x * 0.25), floor(world_pos.z * 0.25)));
        let is_lit = select(0.0, 1.0, lit_hash > 0.42) * mullion;
        let warm_tint = mix(vec3<f32>(1.0, 0.72, 0.34), vec3<f32>(0.68, 0.86, 1.0), fract(lit_hash * 13.7));
        surf.albedo = mix(vec3<f32>(0.10, 0.12, 0.15), vec3<f32>(0.08, 0.14, 0.22), mullion);
        surf.roughness = mix(0.42, 0.08, mullion);
        surf.metallic = mix(0.75, 0.15, mullion);
        surf.emissive = surf.emissive + warm_tint * is_lit * 1.45;
    } else if (mat_id == MAT_WET_ASPHALT) {
        let lane_u = fract(uv.x);
        let dash = step(0.30, fract(uv.y * 4.0));
        let center_stripe = (1.0 - smoothstep(0.015, 0.03, abs(lane_u - 0.5))) * dash;
        let edge_stripe = (1.0 - smoothstep(0.015, 0.025, abs(lane_u - 0.08)))
            + (1.0 - smoothstep(0.015, 0.025, abs(lane_u - 0.92)));
        let puddle = smoothstep(0.35, 0.75, 0.5 + 0.5 * sin(world_pos.x * 0.65) * cos(world_pos.z * 0.55));
        let asphalt_col = mix(vec3<f32>(0.055, 0.058, 0.064), vec3<f32>(0.032, 0.035, 0.040), puddle);
        surf.albedo = mix(asphalt_col, vec3<f32>(0.85, 0.76, 0.35), clamp(center_stripe, 0.0, 1.0));
        surf.albedo = mix(surf.albedo, vec3<f32>(0.82, 0.84, 0.86), clamp(edge_stripe, 0.0, 1.0));
        surf.roughness = mix(0.48, 0.09, puddle);
        surf.metallic = 0.02;
    } else if (mat_id == MAT_CONCRETE_SIDEWALK) {
        let slab = fract(uv * vec2<f32>(4.0, 4.0));
        let seam = 1.0 - step(0.03, slab.x) * step(0.03, slab.y);
        let grain = 0.92 + 0.16 * hash21(floor(uv * 64.0));
        surf.albedo = mix(vec3<f32>(0.42, 0.41, 0.39) * grain, vec3<f32>(0.16, 0.16, 0.15), seam);
        surf.roughness = 0.84;
        surf.metallic = 0.0;
    } else if (mat_id == MAT_BOTANICAL_BARK) {
        let furrow = 0.5 + 0.5 * sin(uv.x * 48.0 + sin(uv.y * 12.0) * 1.5);
        let base_bark = select(
            vec3<f32>(0.18, 0.12, 0.075),
            inst.albedo_roughness.xyz,
            dot(inst.albedo_roughness.xyz, vec3<f32>(1.0)) > 0.02,
        );
        surf.albedo = base_bark * mix(0.68, 1.32, furrow);
        surf.roughness = 0.88;
        surf.metallic = 0.0;
    } else if (mat_id == MAT_BOTANICAL_FOLIAGE) {
        let vein = 0.5 + 0.5 * sin(uv.x * 22.0 + uv.y * 18.0);
        let base_leaf = select(
            vec3<f32>(0.14, 0.34, 0.09),
            inst.albedo_roughness.xyz,
            dot(inst.albedo_roughness.xyz, vec3<f32>(1.0)) > 0.02,
        );
        surf.albedo = base_leaf * mix(0.72, 1.32, vein);
        surf.roughness = 0.52;
        surf.metallic = 0.0;
        surf.sss_strength = 0.65;
    } else if (mat_id == MAT_WATERFRONT) {
        let t = shade_cfg.sky_zenith_time.w;
        let wx = sin(world_pos.x * 2.4 + t * 1.7) * cos(world_pos.z * 1.9 - t * 1.3);
        let wz = cos(world_pos.x * 1.7 - t * 1.1) * sin(world_pos.z * 2.8 + t * 1.9);
        surf.normal = normalize(world_n + vec3<f32>(wx * 0.09, 0.0, wz * 0.09));
        surf.albedo = vec3<f32>(0.02, 0.07, 0.11);
        surf.roughness = 0.06;
        surf.metallic = 0.04;
    }

    return surf;
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb_ch(c: f32) -> f32 {
    let cl = clamp(c, 0.0, 1.0);
    if (cl <= 0.0031308) {
        return cl * 12.92;
    }
    return 1.055 * pow(cl, 1.0 / 2.4) - 0.055;
}

fn pack_rgba8(rgb_linear: vec3<f32>) -> u32 {
    let exposed = max(rgb_linear, vec3<f32>(0.0)) * shade_cfg.camera_pos_exposure.w;
    let mapped = aces_filmic(exposed);
    let r = u32(clamp(round(linear_to_srgb_ch(mapped.x) * 255.0), 0.0, 255.0));
    let g = u32(clamp(round(linear_to_srgb_ch(mapped.y) * 255.0), 0.0, 255.0));
    let b = u32(clamp(round(linear_to_srgb_ch(mapped.z) * 255.0), 0.0, 255.0));
    return r | (g << 8u) | (b << 16u) | (255u << 24u);
}

@compute @workgroup_size(8, 8, 1)
fn cs_compressed_visbuf_shade(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = shade_cfg.viewport_light_counts.x;
    let height = shade_cfg.viewport_light_counts.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let pixel_idx = gid.y * width + gid.x;
    let vbase = pixel_idx * 3u;
    let depth_u32 = screen_visbuf_ro[vbase];
    let w_f = f32(width);
    let h_f = f32(height);
    let px = f32(gid.x) + 0.5;
    let py = f32(gid.y) + 0.5;

    // Reconstruct world-space view ray for sky / aerial perspective.
    let ndc_x = (px / w_f) * 2.0 - 1.0;
    let ndc_y = 1.0 - (py / h_f) * 2.0;
    let far_clip = shade_cfg.inv_view_proj * vec4<f32>(ndc_x, ndc_y, 1.0, 1.0);
    let far_world = far_clip.xyz / max(abs(far_clip.w), 1e-6) * sign(far_clip.w);
    let cam_pos = shade_cfg.camera_pos_exposure.xyz;
    let ray_dir = normalize(far_world - cam_pos);

    if (depth_u32 == 0u) {
        let sky_rad = eval_sky_radiance(ray_dir);
        output_rgba8[pixel_idx] = pack_rgba8(sky_rad);
        return;
    }

    let payload = screen_visbuf_ro[vbase + 1u];
    let instance_id = (payload >> 18u) & 0x3FFFu;
    let meshlet_slot = (payload >> 6u) & 0x0FFFu;
    let prim_id = payload & 0x3Fu;
    // The 12-bit payload slot only holds the low bits of `(work_item_idx << 1) | tri_half`;
    // the exact work-item index comes from the interleaved depth-resolved u32 triple.
    let work_item_idx = screen_visbuf_ro[vbase + 2u];
    let tri_idx = ((meshlet_slot & 1u) << 6u) | prim_id;

    let item = work_items[work_item_idx];
    let header = cluster_headers[item.cluster_id];
    let inst = instances[instance_id];

    let tri = unpack_cluster_triangle_indices(header, tri_idx);
    var v0 = unpack_cluster_vertex(header, tri.x);
    var v1 = unpack_cluster_vertex(header, tri.y);
    var v2 = unpack_cluster_vertex(header, tri.z);

    // Houdini GA-inspired constant-page normal override.
    if ((item.const_attr_mask & CONST_NORMAL_BIT) != 0u) {
        let cn = decode_octahedral_normal(item.const_normal_oct);
        v0.normal = cn;
        v1.normal = cn;
        v2.normal = cn;
    }

    let wp0 = (inst.model * vec4<f32>(v0.position, 1.0)).xyz;
    let wp1 = (inst.model * vec4<f32>(v1.position, 1.0)).xyz;
    let wp2 = (inst.model * vec4<f32>(v2.position, 1.0)).xyz;

    let cp0 = shade_cfg.view_proj * vec4<f32>(wp0, 1.0);
    let cp1 = shade_cfg.view_proj * vec4<f32>(wp1, 1.0);
    let cp2 = shade_cfg.view_proj * vec4<f32>(wp2, 1.0);

    let ndc0 = cp0.xyz / max(cp0.w, 1e-6);
    let ndc1 = cp1.xyz / max(cp1.w, 1e-6);
    let ndc2 = cp2.xyz / max(cp2.w, 1e-6);

    let s0 = vec2<f32>((ndc0.x * 0.5 + 0.5) * w_f, (0.5 - ndc0.y * 0.5) * h_f);
    let s1 = vec2<f32>((ndc1.x * 0.5 + 0.5) * w_f, (0.5 - ndc1.y * 0.5) * h_f);
    let s2 = vec2<f32>((ndc2.x * 0.5 + 0.5) * w_f, (0.5 - ndc2.y * 0.5) * h_f);

    let p_screen = vec2<f32>(px, py);
    let w0 = max(edge_fn_f32(s1, s2, p_screen), 0.0);
    let w1 = max(edge_fn_f32(s2, s0, p_screen), 0.0);
    let w2 = max(edge_fn_f32(s0, s1, p_screen), 0.0);

    let pw0 = w0 / max(cp0.w, 1e-6);
    let pw1 = w1 / max(cp1.w, 1e-6);
    let pw2 = w2 / max(cp2.w, 1e-6);
    let pw_sum = max(pw0 + pw1 + pw2, 1e-12);
    var bc = vec3<f32>(pw0, pw1, pw2) / pw_sum;

    // A triangle that crossed the near plane / clip z < 0 was clipped and covered by the
    // hardware-queue fallback. Its screen-space projection is not affine in the original
    // vertices, so recover the barycentrics from the actual view ray instead.
    let near_eps_f = bitcast<f32>(shade_cfg.viewport_light_counts.w);
    let near_cross =
        min(min(cp0.w, cp1.w), cp2.w) <= near_eps_f
        || min(min(cp0.z, cp1.z), cp2.z) < 0.0;
    if (near_cross) {
        let hit = shade_ray_triangle(cam_pos, ray_dir, wp0, wp1, wp2);
        if (hit.x > 0.0) {
            bc = vec3<f32>(hit.y, hit.z, hit.w);
        }
    }

    let world_pos = wp0 * bc.x + wp1 * bc.y + wp2 * bc.z;
    let local_n = normalize(v0.normal * bc.x + v1.normal * bc.y + v2.normal * bc.z);
    let world_n_raw = (inst.model * vec4<f32>(local_n, 0.0)).xyz;
    let world_n = normalize(select(vec3<f32>(0.0, 1.0, 0.0), world_n_raw, length(world_n_raw) > 1e-5));
    let uv = v0.uv * bc.x + v1.uv * bc.y + v2.uv * bc.z;

    let mat_id = select(
        inst.material_params.y,
        item.const_material_id,
        (item.const_attr_mask & CONST_MATERIAL_BIT) != 0u,
    );

    let surf = eval_material_surface(mat_id, inst, world_pos, world_n, uv);
    let view_vec = cam_pos - world_pos;
    let view_dist = length(view_vec);
    let v_dir = view_vec / max(view_dist, 1e-5);
    let sun_dir = normalize(shade_cfg.sun_dir_intensity.xyz);
    let sun_rad = shade_cfg.sun_color_haze.xyz * shade_cfg.sun_dir_intensity.w;

    // 1. Direct Sun Cook-Torrance GGX PBR.
    var color = eval_ggx_brdf(surf.normal, v_dir, sun_dir, surf.albedo, surf.roughness, surf.metallic) * sun_rad;

    // Backlit subsurface scattering for botanical foliage.
    if (surf.sss_strength > 0.0) {
        let back_dir = normalize(-sun_dir + surf.normal * 0.35);
        let sss_term = pow(clamp(dot(v_dir, back_dir), 0.0, 1.0), 3.0);
        color = color + surf.albedo * sun_rad * sss_term * surf.sss_strength * 0.85;
    }

    // 2. Sky-hemisphere ambient + specular Fresnel reflection.
    let hemi_t = surf.normal.y * 0.5 + 0.5;
    let ground_ambient = vec3<f32>(0.05, 0.05, 0.06);
    let sky_ambient = mix(shade_cfg.sky_horizon_fog.xyz * 0.45, shade_cfg.sky_zenith_time.xyz * 0.65, hemi_t);
    let ambient_irrad = mix(ground_ambient, sky_ambient, hemi_t);
    color = color + surf.albedo * (1.0 - surf.metallic) * ambient_irrad * 0.55;

    let refl_dir = reflect(-v_dir, surf.normal);
    let refl_sky = eval_sky_radiance(refl_dir);
    let f0 = mix(vec3<f32>(0.04), surf.albedo, surf.metallic);
    let fresnel_v = f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - max(dot(surf.normal, v_dir), 0.0), 0.0, 1.0), 5.0);
    color = color + refl_sky * fresnel_v * (1.0 - surf.roughness * 0.85) * 0.45;

    // 3. Dynamic MegaLights point / streetlight loop (up to 64 active lights).
    let light_count = min(shade_cfg.viewport_light_counts.z, 64u);
    for (var li: u32 = 0u; li < light_count; li = li + 1u) {
        let light = city_lights.lights[li];
        let to_light = light.pos_radius.xyz - world_pos;
        let dist_sq = dot(to_light, to_light);
        let radius = max(light.pos_radius.w, 0.001);
        let radius_sq = radius * radius;
        if (dist_sq < radius_sq) {
            let dist = sqrt(max(dist_sq, 1e-6));
            let l_dir = to_light / dist;
            let ratio = dist / radius;
            let r2 = ratio * ratio;
            let win = clamp(1.0 - r2 * r2, 0.0, 1.0);
            let atten = (win * win) / (dist_sq + 1.0);
            let light_rad = light.color_intensity.xyz * light.color_intensity.w * atten;
            color = color + eval_ggx_brdf(surf.normal, v_dir, l_dir, surf.albedo, surf.roughness, surf.metallic) * light_rad;
        }
    }

    // 4. Emissive contribution (dusk skyscraper windows, neon accents).
    color = color + surf.emissive;

    // 5. Aerial perspective atmospheric haze.
    let haze_density = max(shade_cfg.sun_color_haze.w, 0.0);
    let haze_factor = 1.0 - exp(-view_dist * haze_density);
    let haze_col = mix(shade_cfg.sky_horizon_fog.xyz, shade_cfg.sun_color_haze.xyz * 0.8, 0.25);
    color = mix(color, haze_col, clamp(haze_factor, 0.0, 0.85));

    output_rgba8[pixel_idx] = pack_rgba8(color);
}
"#;

// ============================================================================
// Live Hardware `wgpu 30` Zero-Uncompressed-VRAM Pipeline
// ============================================================================

/// Build the 128-byte raster uniform block used by the clear / SW raster / HW-finalize dispatches.
#[allow(clippy::too_many_arguments)]
fn build_raster_uniforms(
    width: u32,
    height: u32,
    view_proj: Mat4,
    raster_config: &SwRasterConfig,
    work_item_count: u32,
) -> GpuCompressedRasterUniforms {
    let hw_capacity = work_item_count.max(1);
    let dispatch_x = work_item_count.clamp(1, MAX_DISPATCH_DIM_X);
    GpuCompressedRasterUniforms {
        view_proj: view_proj.to_cols_array_2d(),
        viewport_params: [
            width as f32,
            height as f32,
            raster_config.clamped_max_extent_px(),
            raster_config.near_eps,
        ],
        counts_flags: [
            work_item_count,
            hw_capacity,
            raster_config
                .clamped_max_cluster_tris()
                .min(SW_RASTER_MAX_CLUSTER_TRIS),
            dispatch_x,
        ],
        deform: raster_config.deform,
    }
}

/// Build the 224-byte shade uniform block from the camera, atmosphere and light count.
fn build_shade_uniforms(
    width: u32,
    height: u32,
    view_proj: Mat4,
    shade_config: &CompressedVisBufShadeConfig,
    active_lights: u32,
    near_eps: f32,
) -> GpuCompressedShadeUniforms {
    let inv_view_proj = view_proj.inverse();
    GpuCompressedShadeUniforms {
        view_proj: view_proj.to_cols_array_2d(),
        inv_view_proj: inv_view_proj.to_cols_array_2d(),
        camera_pos_exposure: [
            shade_config.camera_pos.x,
            shade_config.camera_pos.y,
            shade_config.camera_pos.z,
            shade_config.exposure,
        ],
        sun_dir_intensity: [
            shade_config.sun_dir.x,
            shade_config.sun_dir.y,
            shade_config.sun_dir.z,
            shade_config.sun_intensity,
        ],
        sun_color_haze: [
            shade_config.sun_color.x,
            shade_config.sun_color.y,
            shade_config.sun_color.z,
            shade_config.haze_density,
        ],
        sky_zenith_time: [
            shade_config.sky_zenith.x,
            shade_config.sky_zenith.y,
            shade_config.sky_zenith.z,
            shade_config.time_sec,
        ],
        sky_horizon_fog: [
            shade_config.sky_horizon.x,
            shade_config.sky_horizon.y,
            shade_config.sky_horizon.z,
            0.0,
        ],
        // `.w` carries the rasterizer's near-plane epsilon (bit-cast to u32) so the shade pass
        // can detect a triangle that crossed the near plane and needs ray-triangle barycentrics.
        viewport_light_counts: [width, height, active_lights, near_eps.to_bits()],
    }
}

/// Compiled `wgpu 30` compute pipeline fusing `PackedClusterPool` directly into SW rasterization
/// and deferred PBR/Sky/MegaLights VisBuffer resolve with zero uncompressed vertex buffers in VRAM.
#[derive(Debug)]
pub struct HardwareCompressedVisBufPipeline {
    raster_bgl: wgpu::BindGroupLayout,
    shade_bgl: wgpu::BindGroupLayout,
    clear_pipeline: wgpu::ComputePipeline,
    raster_pipeline: wgpu::ComputePipeline,
    finalize_hw_args_pipeline: wgpu::ComputePipeline,
    hw_queue_fallback_pipeline: wgpu::ComputePipeline,
    shade_pipeline: wgpu::ComputePipeline,
}

impl HardwareCompressedVisBufPipeline {
    /// Compile all four compute pipelines (`cs_clear`, `cs_compressed_sw_raster`,
    /// `cs_finalize_hw_args`, `cs_compressed_visbuf_shade`) on a live `wgpu::Device`.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let raster_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_compressed_sw_raster_wgsl"),
            source: wgpu::ShaderSource::Wgsl(COMPRESSED_SW_RASTER_WGSL.into()),
        });
        let shade_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_compressed_visbuf_shade_wgsl"),
            source: wgpu::ShaderSource::Wgsl(COMPRESSED_VISBUF_SHADE_WGSL.into()),
        });

        let uniform_entry = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_ro = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_rw = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        // Compute-only visibility. The G3p vertex-pulling RenderPass uses its own read-only
        // `hw_render_bgl` (a read-write storage entry visible to VERTEX would require the
        // VERTEX_WRITABLE_STORAGE feature; the G3j fallback and the merge pass are compute).
        // Total storage buffers: 5 read-only + 3 read-write = 8 (WebGPU core limit).
        let all_stages = wgpu::ShaderStages::COMPUTE;
        let raster_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_compressed_raster_bgl"),
            entries: &[
                uniform_entry(0, all_stages),
                storage_ro(1, all_stages),
                storage_ro(2, all_stages),
                storage_ro(3, all_stages),
                storage_ro(4, all_stages),
                storage_ro(5, all_stages),
                storage_rw(6, all_stages),
                storage_rw(7, all_stages),
                storage_rw(8, all_stages),
            ],
        });

        // Total storage buffers: 6 read-only + 1 read-write = 7 (<= 8 WebGPU core limit).
        let shade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_compressed_shade_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_ro(2, wgpu::ShaderStages::COMPUTE),
                storage_ro(3, wgpu::ShaderStages::COMPUTE),
                storage_ro(4, wgpu::ShaderStages::COMPUTE),
                storage_ro(5, wgpu::ShaderStages::COMPUTE),
                storage_ro(6, wgpu::ShaderStages::COMPUTE),
                storage_ro(7, wgpu::ShaderStages::COMPUTE),
                storage_rw(8, wgpu::ShaderStages::COMPUTE),
            ],
        });

        let raster_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_compressed_raster_pl"),
            bind_group_layouts: &[Some(&raster_bgl)],
            immediate_size: 0,
        });
        let shade_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_compressed_shade_pl"),
            bind_group_layouts: &[Some(&shade_bgl)],
            immediate_size: 0,
        });

        let make_cp = |label: &str,
                       layout: &wgpu::PipelineLayout,
                       module: &wgpu::ShaderModule,
                       entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        Self {
            raster_bgl,
            shade_bgl,
            clear_pipeline: make_cp(
                "nanite_compressed_clear",
                &raster_pl,
                &raster_shader,
                "cs_clear",
            ),
            raster_pipeline: make_cp(
                "nanite_compressed_sw_raster",
                &raster_pl,
                &raster_shader,
                "cs_compressed_sw_raster",
            ),
            finalize_hw_args_pipeline: make_cp(
                "nanite_compressed_finalize_hw_args",
                &raster_pl,
                &raster_shader,
                "cs_finalize_hw_args",
            ),
            hw_queue_fallback_pipeline: make_cp(
                "nanite_compressed_hw_queue_fallback",
                &raster_pl,
                &raster_shader,
                "cs_compressed_hw_queue_fallback",
            ),
            shade_pipeline: make_cp(
                "nanite_compressed_visbuf_shade",
                &shade_pl,
                &shade_shader,
                "cs_compressed_visbuf_shade",
            ),
        }
    }

    /// Execute `cs_clear` → `cs_compressed_sw_raster` → `cs_finalize_hw_args` →
    /// `cs_compressed_visbuf_shade` on a live `wgpu::Device` with **zero uncompressed vertex
    /// buffer allocated in VRAM**. The mode-2 hardware queue is consumed by the G3j compute
    /// fallback; use [`Self::execute_with_hw_consumer`] to select the G3p hardware `RenderPass`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        view_proj: Mat4,
        raster_config: &SwRasterConfig,
        shade_config: &CompressedVisBufShadeConfig,
        pool: &PackedClusterPool,
        work_items: &[GpuCompressedClusterWorkItem],
        instances: &[GpuVisBufInstance],
        city_lights: &[GpuCityLight],
    ) -> Result<CompressedVisBufFrameOutput, RenderHardwareError> {
        self.execute_inner(
            device,
            queue,
            width,
            height,
            view_proj,
            raster_config,
            shade_config,
            pool,
            work_items,
            instances,
            city_lights,
            HwQueueConsumerMode::ComputeFallback,
        )
    }

    /// [`Self::execute`] with an explicit mode-2 hardware-queue consumer. `RenderPass` issues one
    /// graphics `RenderPass` (`draw_indirect` from the GPU-built `hw_indirect_args`, vertex
    /// pulling from the compressed storage buffers) plus the merge compute pass; the compute
    /// fallback is not dispatched.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_with_hw_consumer(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        view_proj: Mat4,
        raster_config: &SwRasterConfig,
        shade_config: &CompressedVisBufShadeConfig,
        pool: &PackedClusterPool,
        work_items: &[GpuCompressedClusterWorkItem],
        instances: &[GpuVisBufInstance],
        city_lights: &[GpuCityLight],
        hw_consumer: HwQueueConsumerMode,
    ) -> Result<CompressedVisBufFrameOutput, RenderHardwareError> {
        self.execute_inner(
            device,
            queue,
            width,
            height,
            view_proj,
            raster_config,
            shade_config,
            pool,
            work_items,
            instances,
            city_lights,
            hw_consumer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_inner(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        view_proj: Mat4,
        raster_config: &SwRasterConfig,
        shade_config: &CompressedVisBufShadeConfig,
        pool: &PackedClusterPool,
        work_items: &[GpuCompressedClusterWorkItem],
        instances: &[GpuVisBufInstance],
        city_lights: &[GpuCityLight],
        hw_consumer: HwQueueConsumerMode,
    ) -> Result<CompressedVisBufFrameOutput, RenderHardwareError> {
        if width == 0 || height == 0 {
            return Err(RenderHardwareError::InvalidDimensions(width, height));
        }
        let max_work_items = max_work_items_for_device(device);
        if work_items.len() > max_work_items {
            return Err(RenderHardwareError::Execution(format!(
                "work_items len {} exceeds this adapter's compressed VisBuf capacity ({max_work_items}: 65535x65535 dispatch grid / 32 B work-item binding / routing binding / buffer size)",
                work_items.len(),
            )));
        }

        let total_pixels = (width as usize) * (height as usize);
        let work_item_count = work_items.len() as u32;
        let hw_capacity = work_item_count.max(1);
        let dispatch_x = work_item_count.clamp(1, MAX_DISPATCH_DIM_X);
        let dispatch_y = if work_item_count == 0 {
            0
        } else {
            work_item_count.div_ceil(dispatch_x)
        };

        let raster_uniforms =
            build_raster_uniforms(width, height, view_proj, raster_config, work_item_count);

        let active_lights = city_lights.len().min(MAX_CITY_LIGHTS);
        let shade_uniforms =
            build_shade_uniforms(
                width,
                height,
                view_proj,
                shade_config,
                active_lights as u32,
                raster_config.near_eps,
            );

        let mut light_block = GpuCityLightUniformBlock::default();
        light_block.lights[..active_lights].copy_from_slice(&city_lights[..active_lights]);

        // Ensure non-empty dummy slices for WebGPU binding validation when inputs are empty.
        let dummy_item = [GpuCompressedClusterWorkItem::default()];
        let dummy_hdr = [QuantizedClusterHeader::default()];
        let dummy_words = [0u32; 4];
        let dummy_inst = [GpuVisBufInstance::default()];

        let items_slice = if work_items.is_empty() {
            &dummy_item[..]
        } else {
            work_items
        };
        let hdrs_slice = if pool.headers.is_empty() {
            &dummy_hdr[..]
        } else {
            &pool.headers[..]
        };
        let vwords_slice = if pool.vertex_words.is_empty() {
            &dummy_words[..]
        } else {
            &pool.vertex_words[..]
        };
        let iwords_slice = if pool.index_words.is_empty() {
            &dummy_words[..]
        } else {
            &pool.index_words[..]
        };
        let insts_slice = if instances.is_empty() {
            &dummy_inst[..]
        } else {
            instances
        };

        // Upload ONLY compressed `PackedClusterPool` buffers — ZERO 48 B `GpuVisBufVertex` buffer!
        let raster_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_raster_uniforms"),
            contents: bytemuck::bytes_of(&raster_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let shade_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_shade_uniforms"),
            contents: bytemuck::bytes_of(&shade_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let lights_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_city_lights"),
            contents: bytemuck::bytes_of(&light_block),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let items_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_work_items"),
            contents: bytemuck::cast_slice(items_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let headers_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_cluster_headers"),
            contents: bytemuck::cast_slice(hdrs_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let packed_verts_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_vertex_words"),
            contents: bytemuck::cast_slice(vwords_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let packed_idxs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_index_words"),
            contents: bytemuck::cast_slice(iwords_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let insts_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_instances"),
            contents: bytemuck::cast_slice(insts_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let pixel_bytes = (total_pixels * size_of::<u32>()) as u64;
        let visbuf_bytes = pixel_bytes
            .checked_mul(VISBUF_WORDS_PER_PIXEL as u64)
            .ok_or_else(|| RenderHardwareError::InvalidDimensions(width, height))?;
        let screen_visbuf_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_compressed_screen_visbuf_atomic"),
            size: visbuf_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rgba8_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_compressed_rgba8_output"),
            size: pixel_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let routing_header_bytes = size_of::<GpuSwRoutingHeader>();
        let routing_total_bytes =
            (COMPRESSED_ROUTING_HEADER_BYTES + (hw_capacity as usize) * size_of::<u32>()) as u64;
        let routing_init = vec![0u8; routing_total_bytes as usize];
        let routing_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_routing_and_hw_queue"),
            contents: &routing_init,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
        });
        let hw_dispatch_init = [0u32; 4];
        let hw_dispatch_args_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_hw_fallback_dispatch_args"),
            contents: bytemuck::cast_slice(&hw_dispatch_init),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
        });
        // The fallback dispatch reads these args as INDIRECT, which cannot share a usage scope
        // with the read-write storage binding that `cs_finalize_hw_args` writes. Copy the
        // finalized grid into this separate args-only buffer (see the compute-encoder copy).
        let hw_dispatch_indirect_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_hw_fallback_dispatch_args_indirect"),
            contents: bytemuck::cast_slice(&hw_dispatch_init),
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });

        let raster_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_compressed_raster_bg"),
            layout: &self.raster_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: raster_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: items_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: headers_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: packed_verts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: packed_idxs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: insts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: screen_visbuf_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: routing_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: hw_dispatch_args_buf.as_entire_binding(),
                },
            ],
        });

        let shade_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_compressed_shade_bg"),
            layout: &self.shade_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: shade_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lights_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: items_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: headers_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: packed_verts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: packed_idxs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: insts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: screen_visbuf_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: rgba8_buf.as_entire_binding(),
                },
            ],
        });

        let hw_render_pass = match hw_consumer {
            HwQueueConsumerMode::ComputeFallback => None,
            HwQueueConsumerMode::RenderPass => Some(HwRenderPassState::new(
                device,
                width,
                height,
                &self.raster_bgl,
                &raster_uniform_buf,
                [
                    &items_buf,
                    &headers_buf,
                    &packed_verts_buf,
                    &packed_idxs_buf,
                    &insts_buf,
                ],
                &routing_buf,
            )),
        };

        let staging_rgba8 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_compressed_staging_rgba8"),
            size: pixel_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_visbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_compressed_staging_visbuf"),
            size: visbuf_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_routing = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_compressed_staging_routing"),
            size: routing_total_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_hw_dispatch = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_compressed_staging_hw_dispatch"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_compressed_visbuf_encoder"),
        });

        // Pass 1: Clear depth + payload buffers.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_compressed_clear_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.clear_pipeline);
            pass.set_bind_group(0, &raster_bg, &[]);
            let clear_groups = (total_pixels as u32).div_ceil(SW_RASTER_WORKGROUP_SIZE);
            pass.dispatch_workgroups(clear_groups, 1, 1);
        }

        // Pass 2: Zero-uncompressed-VRAM compressed SW rasterization.
        if work_item_count > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_compressed_sw_raster_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.raster_pipeline);
            pass.set_bind_group(0, &raster_bg, &[]);
            pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
        }

        // Pass 3: Finalize HW fallback indirect draw args.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_compressed_finalize_hw_args_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.finalize_hw_args_pipeline);
            pass.set_bind_group(0, &raster_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        // Pass 3b: Consume the GPU-built mode-2 queue.
        if let Some(hw_render_pass) = &hw_render_pass {
            // G3p: graphics RenderPass with draw_indirect + a vertex-pulling vertex shader,
            // then a compute merge of the attachments into the shared VisBuffer buffers.
            hw_render_pass.encode(&mut encoder, &raster_bg, &routing_buf);
        } else {
            // G3j compute fallback: the dispatch grid is read from the `hw_dispatch_args` buffer
            // `cs_finalize_hw_args` just wrote (zero when nothing queued).
            encoder.copy_buffer_to_buffer(&hw_dispatch_args_buf, 0, &hw_dispatch_indirect_buf, 0, 16);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("nanite_compressed_hw_queue_fallback_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.hw_queue_fallback_pipeline);
                pass.set_bind_group(0, &raster_bg, &[]);
                pass.dispatch_workgroups_indirect(&hw_dispatch_indirect_buf, 0);
            }
        }

        // Pass 4: Compressed-in-VRAM Deferred PBR + Sky + MegaLights + ACES Tonemap resolve.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_compressed_visbuf_shade_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.shade_pipeline);
            pass.set_bind_group(0, &shade_bg, &[]);
            pass.dispatch_workgroups(
                width.div_ceil(SHADE_WORKGROUP_DIM),
                height.div_ceil(SHADE_WORKGROUP_DIM),
                1,
            );
        }

        encoder.copy_buffer_to_buffer(&rgba8_buf, 0, &staging_rgba8, 0, pixel_bytes);
        encoder.copy_buffer_to_buffer(&screen_visbuf_buf, 0, &staging_visbuf, 0, visbuf_bytes);
        encoder.copy_buffer_to_buffer(&routing_buf, 0, &staging_routing, 0, routing_total_bytes);
        encoder.copy_buffer_to_buffer(&hw_dispatch_indirect_buf, 0, &staging_hw_dispatch, 0, 16);

        queue.submit(Some(encoder.finish()));

        let rgba8_raw = read_staging_bytes(device, &staging_rgba8)?;
        let visbuf_raw = read_staging_bytes(device, &staging_visbuf)?;
        let routing_raw = read_staging_bytes(device, &staging_routing)?;
        let hw_dispatch_raw = read_staging_bytes(device, &staging_hw_dispatch)?;

        let rgba8: Vec<u32> = bytemuck::cast_slice(&rgba8_raw).to_vec();
        let (depth_bits, payloads, work_item_indices) =
            unpack_interleaved_visbuf(bytemuck::cast_slice(&visbuf_raw));
        let header: GpuSwRoutingHeader =
            *bytemuck::from_bytes(&routing_raw[..routing_header_bytes]);
        let hw_queue_counters: CompressedVisBufHwQueueCounters = *bytemuck::from_bytes(
            &routing_raw[routing_header_bytes..COMPRESSED_ROUTING_HEADER_BYTES],
        );
        let hw_all: &[u32] = bytemuck::cast_slice(&routing_raw[COMPRESSED_ROUTING_HEADER_BYTES..]);
        let hw_len = (header.hw_indirect_args.instance_count as usize).min(hw_all.len());
        let mut hw_cluster_queue = hw_all[..hw_len].to_vec();
        hw_cluster_queue.sort_unstable();
        let hw_dispatch_words: &[u32] = bytemuck::cast_slice(&hw_dispatch_raw);
        let hw_fallback_dispatch = [hw_dispatch_words[0], hw_dispatch_words[1], hw_dispatch_words[2]];

        let codec_stats = pool.compression_stats();
        let vram_stats = CompressedVisBufVramStats {
            uncompressed_vertex_buffer_bytes: 0,
            compressed_geometry_bytes: codec_stats.packed_total_bytes(),
            equivalent_uncompressed_bytes: codec_stats.uncompressed_total_bytes(),
            compression_ratio: codec_stats.compression_ratio(),
        };

        Ok(CompressedVisBufFrameOutput {
            width,
            height,
            rgba8,
            depth_bits,
            payloads,
            work_item_indices,
            routing_counters: header.counters,
            hw_cluster_queue,
            hw_indirect_args: header.hw_indirect_args,
            hw_queue_counters,
            hw_fallback_dispatch,
            hw_consumer,
            vram_stats,
            used_hardware_gpu: true,
        })
    }

    /// Execute on a [`WgpuRenderDevice`] wrapper, returning an error if no hardware GPU is available.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_on_device(
        device_wrap: &WgpuRenderDevice,
        width: u32,
        height: u32,
        view_proj: Mat4,
        raster_config: &SwRasterConfig,
        shade_config: &CompressedVisBufShadeConfig,
        pool: &PackedClusterPool,
        work_items: &[GpuCompressedClusterWorkItem],
        instances: &[GpuVisBufInstance],
        city_lights: &[GpuCityLight],
    ) -> Result<CompressedVisBufFrameOutput, RenderHardwareError> {
        let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue()) else {
            return Err(RenderHardwareError::Execution(
                "no live wgpu hardware device available".into(),
            ));
        };
        let pipeline = Self::new(device);
        pipeline.execute(
            device,
            queue,
            width,
            height,
            view_proj,
            raster_config,
            shade_config,
            pool,
            work_items,
            instances,
            city_lights,
        )
    }
}

/// Owned steady-state GPU resources for the G3p hardware `RenderPass` consumer of the mode-2
/// `hw_cluster_queue`: one graphics render pipeline (vertex pulling from compressed storage),
/// one merge compute pipeline, three `R32Uint` coverage attachments (`depth_bits`, `payload`,
/// `work_item`), a `Depth32Float` depth attachment and the 16-byte `draw_indirect` args buffer.
///
/// Everything here is built once when [`HardwareCompressedVisBufRenderer::enable_hw_render_pass`]
/// (or the one-shot [`HardwareCompressedVisBufPipeline::execute_with_hw_consumer`]) runs; the
/// per-frame `render`/`encode_frame` path only records the render pass, the merge dispatch and
/// the 16-byte copy of the GPU-built `hw_indirect_args` into the indirect buffer.
#[derive(Debug)]
struct HwRenderPassState {
    render_pipeline: wgpu::RenderPipeline,
    merge_pipeline: wgpu::ComputePipeline,
    hw_render_bg: wgpu::BindGroup,
    hw_queue_bg: wgpu::BindGroup,
    merge_texture_bg: wgpu::BindGroup,
    _depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    _color_textures: [wgpu::Texture; 3],
    color_views: [wgpu::TextureView; 3],
    draw_indirect_buf: wgpu::Buffer,
    merge_workgroups: u32,
}

impl HwRenderPassState {
    fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        raster_bgl: &wgpu::BindGroupLayout,
        raster_uniform_buf: &wgpu::Buffer,
        raster_bindings_1_to_5: [&wgpu::Buffer; 5],
        routing_buf: &wgpu::Buffer,
    ) -> Self {
        // Reuse the whole SW raster WGSL module (bindings, compressed decode helpers, deform,
        // OMM, payload packing) and append the vertex-pulling / merge entry points.
        let hw_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_compressed_hw_render_pass_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{COMPRESSED_SW_RASTER_WGSL}\n{COMPRESSED_HW_RENDER_PASS_WGSL}").into(),
            ),
        });

        // The vertex-pulling RenderPass reads the same buffers as the compute rasterizer but
        // only through read-only storage / uniform bindings. Using the compute raster BGL
        // directly would make its read-write entries visible to VERTEX, which requires the
        // VERTEX_WRITABLE_STORAGE feature; a dedicated read-only layout needs no feature.
        let vertex_only = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let hw_render_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_compressed_hw_render_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: vertex_only,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: vertex_only,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: vertex_only,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: vertex_only,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: vertex_only,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: vertex_only,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let hw_queue_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_compressed_hw_render_queue_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let hw_render_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_compressed_hw_render_bg"),
            layout: &hw_render_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: raster_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: raster_bindings_1_to_5[0].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: raster_bindings_1_to_5[1].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: raster_bindings_1_to_5[2].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: raster_bindings_1_to_5[3].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: raster_bindings_1_to_5[4].as_entire_binding(),
                },
            ],
        });
        let hw_queue_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_compressed_hw_render_queue_bg"),
            layout: &hw_queue_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: routing_buf.as_entire_binding(),
            }],
        });

        let render_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_compressed_hw_render_pass_pl"),
            bind_group_layouts: &[Some(&hw_render_bgl), Some(&hw_queue_bgl)],
            immediate_size: 0,
        });
        let color_target = || {
            Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::R32Uint,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("nanite_compressed_hw_render_pass_pipeline"),
            layout: Some(&render_pl),
            vertex: wgpu::VertexState {
                module: &hw_shader,
                entry_point: Some("vs_compressed_hw_cluster"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &hw_shader,
                entry_point: Some("fs_compressed_hw_cluster"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[color_target(), color_target(), color_target()],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                // The SW rasterizer keeps positive-y edge area triangles (CCW in NDC with
                // wgpu's front-face convention) and skips the rest; hardware culls the same
                // back faces.
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                // Reverse-Z: the vertex shader writes 1 - ndc.z, so larger = nearer.
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nanite_compressed_hw_render_depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let make_color = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Uint,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let color_textures = [
            make_color("nanite_compressed_hw_render_depth_bits"),
            make_color("nanite_compressed_hw_render_payload"),
            make_color("nanite_compressed_hw_render_work_item"),
        ];
        let color_views: [wgpu::TextureView; 3] = std::array::from_fn(|i| {
            color_textures[i].create_view(&wgpu::TextureViewDescriptor::default())
        });

        let merge_texture_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_compressed_hw_render_merge_texture_bgl"),
            // Bindings 1..3: binding 0 of group(1) is the vertex-stage read-only routing view.
            entries: &[1u32, 2, 3].map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }),
        });
        let merge_texture_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_compressed_hw_render_merge_texture_bg"),
            layout: &merge_texture_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&color_views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&color_views[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&color_views[2]),
                },
            ],
        });
        let merge_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_compressed_hw_render_merge_pl"),
            bind_group_layouts: &[Some(raster_bgl), Some(&merge_texture_bgl)],
            immediate_size: 0,
        });
        let merge_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("nanite_compressed_hw_render_pass_merge"),
            layout: Some(&merge_pl),
            module: &hw_shader,
            entry_point: Some("cs_compressed_hw_render_pass_merge"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let draw_indirect_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_hw_render_pass_draw_indirect"),
            contents: bytemuck::cast_slice(&[0u32; 4]),
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        Self {
            render_pipeline,
            merge_pipeline,
            hw_render_bg,
            hw_queue_bg,
            merge_texture_bg,
            _depth_texture: depth_texture,
            depth_view,
            _color_textures: color_textures,
            color_views,
            draw_indirect_buf,
            merge_workgroups: (width * height).div_ceil(SW_RASTER_WORKGROUP_SIZE),
        }
    }

    /// Record the hardware `RenderPass` (indirect vertex-pulling draw) followed by the merge
    /// compute pass that folds the attachments into the shared depth / payload / work-item
    /// storage buffers. `routing_buf` starts with `GpuSwRoutingHeader::hw_indirect_args`
    /// (`vertex_count`, `instance_count`, `first_vertex`, `first_instance`) built by
    /// `cs_finalize_hw_args`; the 16 bytes are copied to a separate INDIRECT-only buffer because
    /// one buffer cannot be both an indirect argument source and a storage binding in one pass.
    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        raster_bg: &wgpu::BindGroup,
        routing_buf: &wgpu::Buffer,
    ) {
        encoder.copy_buffer_to_buffer(routing_buf, 0, &self.draw_indirect_buf, 0, 16);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("nanite_compressed_hw_render_pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.color_views[0],
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.0,
                                g: 0.0,
                                b: 0.0,
                                a: 0.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.color_views[1],
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.0,
                                g: 0.0,
                                b: 0.0,
                                a: 0.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.color_views[2],
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.0,
                                g: 0.0,
                                b: 0.0,
                                a: 0.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.render_pipeline);
            pass.set_bind_group(0, &self.hw_render_bg, &[]);
            pass.set_bind_group(1, &self.hw_queue_bg, &[]);
            pass.draw_indirect(&self.draw_indirect_buf, 0);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_compressed_hw_render_pass_merge_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.merge_pipeline);
            pass.set_bind_group(0, raster_bg, &[]);
            pass.set_bind_group(1, &self.merge_texture_bg, &[]);
            pass.dispatch_workgroups(self.merge_workgroups, 1, 1);
        }
    }
}

fn read_staging_bytes(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
) -> Result<Vec<u8>, RenderHardwareError> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()
        .map_err(|e| RenderHardwareError::Execution(format!("buffer map channel closed: {e}")))??;
    let data = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("buffer map range failed: {e}")))?
        .to_vec();
    buffer.unmap();
    Ok(data)
}

// ============================================================================
// GPU-Resident Texture Output Path (Tessera T-A blocking slice)
// ============================================================================

/// Fullscreen composite WGSL used by [`HardwareCompressedVisBufRenderer`] to sample the
/// resolved visibility texture into a caller-provided view.
///
/// The shade pass already writes sRGB-encoded 8-bit values, so the sampler is `Nearest` and the
/// fragment stage copies texels unchanged. The composite target format must therefore be a
/// **non-sRGB** format (`Rgba8Unorm`, `Bgra8Unorm`, ...) or the values would be encoded twice.
/// The texel order is row-0 = top of the image, matching the visbuf rasterizer's screen mapping.
pub const COMPRESSED_VISBUF_COMPOSITE_WGSL: &str = r#"
struct CompositeVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> CompositeVertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, 3.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, -1.0),
    );
    let p = positions[vertex_index];
    var out: CompositeVertexOutput;
    out.clip_position = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@group(0) @binding(0) var visbuf_texture: texture_2d<f32>;
@group(0) @binding(1) var visbuf_sampler: sampler;

@fragment
fn fs_main(in: CompositeVertexOutput) -> @location(0) vec4<f32> {
    return textureSample(visbuf_texture, visbuf_sampler, in.uv);
}
"#;

/// Dispatch counts actually issued by [`HardwareCompressedVisBufRenderer::render`] /
/// [`HardwareCompressedVisBufRenderer::render_and_composite`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HardwareCompressedVisBufDispatchCounts {
    /// `cs_clear` workgroup grid.
    pub clear_workgroups: [u32; 3],
    /// `cs_compressed_sw_raster` workgroup grid (`[0, 0, 0]` when there are no work items).
    pub raster_workgroups: [u32; 3],
    /// `cs_finalize_hw_args` workgroup grid (always `[1, 1, 1]`).
    pub finalize_workgroups: [u32; 3],
    /// `true`: the mode-2 hardware-queue consumer (`cs_compressed_hw_queue_fallback`) is issued
    /// with `dispatch_workgroups_indirect`; its actual grid comes from the GPU queue count and is
    /// reported in `CompressedVisBufFrameOutput::hw_fallback_dispatch` after a readback.
    pub hw_fallback_indirect: bool,
    /// `true`: the G3p hardware `RenderPass` consumer is selected for the mode-2 queue: one
    /// `RenderPass` with three `R32Uint` coverage attachments and a `draw_indirect` from the
    /// GPU-built `hw_indirect_args`, followed by the merge compute pass.
    pub hw_render_pass_indirect: bool,
    /// Number of `draw_indirect` calls issued per frame by the G3p `RenderPass` consumer
    /// (`1` when selected, `0` for the compute fallback). The actual `DrawIndirectArgs` are
    /// GPU-built and become visible through `CompressedVisBufFrameOutput::hw_indirect_args`.
    pub hw_render_pass_draw_indirect_calls: u32,
    /// `true`: the `cs_compressed_sw_raster` pass is issued with `dispatch_workgroups_indirect`
    /// from GPU-produced selection args ([`HardwareCompressedVisBufRenderer::new_gpu_driven`]).
    /// The actual grid comes from the GPU selected count and is read back separately through
    /// [`HardwareCompressedVisBufRenderer::read_back_gpu_driven_work_items`].
    pub raster_indirect: bool,
    /// `cs_compressed_visbuf_shade` workgroup grid.
    pub shade_workgroups: [u32; 3],
    /// Vertices drawn by the fullscreen composite triangle (`3`), zero when not compositing.
    pub composite_vertices: u32,
    /// Instances drawn by the composite (`1`), zero when not compositing.
    pub composite_instances: u32,
}

/// GPU work-item production state for renderers built with
/// [`HardwareCompressedVisBufRenderer::new_gpu_driven`].
#[derive(Debug)]
struct GpuDrivenVisBufState {
    produce_pipeline: wgpu::ComputePipeline,
    produce_bind_group: wgpu::BindGroup,
    #[allow(dead_code)] // kept alive for the bind group's uniform binding
    produce_uniform_buffer: wgpu::Buffer,
    /// Six `u32` words: `[dispatch_x, dispatch_y, dispatch_z, produced_count, selected_count,
    /// overflow]`. Written by the produce pass; the first three words are the raster indirect
    /// dispatch args.
    produce_dispatch_buffer: wgpu::Buffer,
}

/// Work-item source for [`HardwareCompressedVisBufRenderer`] construction.
enum VisBufWorkItemInput<'a> {
    /// Legacy path: explicit per-view work items uploaded by the CPU.
    Uploaded(&'a [GpuCompressedClusterWorkItem]),
    /// GPU-driven path: the culler's visible-record/state buffers only; the work list is produced
    /// on the GPU after every hierarchical cull.
    GpuHierarchy(GpuHierarchyVisBufSource<'a>),
}

/// Steady-state, GPU-resident owner of one compressed-visibility scene.
///
/// Everything is built exactly once by [`Self::new`] / [`Self::new_with_composite_format`]:
///
/// * the four compiled compute pipelines,
/// * all static scene buffers (work items, compressed `PackedClusterPool` headers / vertex words /
///   index words, instances),
/// * all uniform buffers, the depth / payload / shading storage buffers, the routing buffer,
/// * all bind groups, the resolved `Rgba8Unorm` output texture, and the fullscreen composite
///   pipeline.
///
/// [`Self::render`] then only calls `queue.write_buffer` for the three uniform blocks and records
/// the existing compute passes plus a GPU `copy_buffer_to_texture` into the output texture. It
/// creates **no** buffer, bind group, pipeline, staging allocation or render target, and it
/// performs **no CPU readback**. [`Self::composite_into_view`] samples that texture into any
/// non-sRGB `Rgba8Unorm` / `Bgra8Unorm` view, e.g. the editor's
/// `ZeroCopyViewportBridge::texture_view()`.
///
/// The verification-only [`Self::read_back_frame`] is deliberately separate: it copies the
/// already-resolved targets back to CPU and is never part of the draw path.
#[derive(Debug)]
pub struct HardwareCompressedVisBufRenderer {
    pipeline: HardwareCompressedVisBufPipeline,
    width: u32,
    height: u32,
    work_item_count: u32,
    dispatch_x: u32,
    dispatch_y: u32,
    vram_stats: CompressedVisBufVramStats,

    raster_uniform_buf: wgpu::Buffer,
    shade_uniform_buf: wgpu::Buffer,
    lights_uniform_buf: wgpu::Buffer,
    // Geometry / instance buffers are held to keep the bind groups' resources alive.
    #[allow(dead_code)]
    items_buf: wgpu::Buffer,
    #[allow(dead_code)]
    headers_buf: wgpu::Buffer,
    #[allow(dead_code)]
    packed_verts_buf: wgpu::Buffer,
    #[allow(dead_code)]
    packed_idxs_buf: wgpu::Buffer,
    #[allow(dead_code)]
    insts_buf: wgpu::Buffer,
    screen_visbuf_buf: wgpu::Buffer,
    rgba8_buf: wgpu::Buffer,
    routing_buf: wgpu::Buffer,
    routing_bytes: u64,
    hw_dispatch_args_buf: wgpu::Buffer,
    hw_dispatch_indirect_buf: wgpu::Buffer,
    raster_bg: wgpu::BindGroup,
    shade_bg: wgpu::BindGroup,

    output_texture: wgpu::Texture,
    output_view: wgpu::TextureView,
    composite_pipeline: wgpu::RenderPipeline,
    composite_bind_group: wgpu::BindGroup,
    composite_format: wgpu::TextureFormat,
    /// `Some` for [`Self::new_gpu_driven`]: per-frame produce pass + indirect raster dispatch.
    gpu_driven: Option<GpuDrivenVisBufState>,
    /// `Some` after [`Self::enable_hw_render_pass`]: the G3p graphics `RenderPass` consumer for
    /// mode-2 `hw_cluster_queue` clusters. `None` keeps the G3j compute fallback.
    hw_render_pass: Option<HwRenderPassState>,
}

impl HardwareCompressedVisBufRenderer {
    /// Create the persistent GPU-resident scene with an `Rgba8Unorm` composite target (the
    /// format of [`crate::ZeroCopyViewportBridge`]'s texture view, and a legal non-sRGB surface
    /// format on every backend that reports it).
    ///
    /// `width` must satisfy `width * 4 % COPY_BYTES_PER_ROW_ALIGNMENT == 0` (i.e. be a multiple
    /// of 64 pixels) because the resolved RGBA buffer is copied to/from the output texture with a
    /// row-aligned `copy_buffer_to_texture`.
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        pool: &PackedClusterPool,
        work_items: &[GpuCompressedClusterWorkItem],
        instances: &[GpuVisBufInstance],
    ) -> Result<Self, RenderHardwareError> {
        Self::new_with_composite_format(
            device,
            width,
            height,
            pool,
            work_items,
            instances,
            wgpu::TextureFormat::Rgba8Unorm,
        )
    }

    /// Create the persistent GPU-resident scene and composite pipeline for one explicit
    /// non-sRGB target format (for example a `Bgra8Unorm` window surface).
    pub fn new_with_composite_format(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        pool: &PackedClusterPool,
        work_items: &[GpuCompressedClusterWorkItem],
        instances: &[GpuVisBufInstance],
        composite_format: wgpu::TextureFormat,
    ) -> Result<Self, RenderHardwareError> {
        Self::new_inner(
            device,
            width,
            height,
            pool,
            VisBufWorkItemInput::Uploaded(work_items),
            instances,
            composite_format,
        )
    }

    /// Create the persistent GPU-resident scene driven by a GPU hierarchy selection **without a
    /// CPU-selected work-item upload**.
    ///
    /// `pool` must be the identity-indexed encoded pool for the culler's mesh (header `i` is the
    /// encoded DAG cluster `i`; build it once with
    /// `TesseraDagVisBufSelection::from_dag_selection_with_options(&mesh, &[(0, 0), (1, 0), ..], ..)`
    /// rather than from a view selection), and `instances` must be ordered by the culler's
    /// `GpuClusterInstance` index. The work-item buffer is allocated zeroed at
    /// `source.max_selected_draws` capacity. Each frame the renderer records
    /// `cs_hierarchy_selection_to_visbuf_work_items` (reads the GPU culler's visible records and
    /// state, writes work items and the indirect raster dispatch args) followed by the regular
    /// clear/raster/finalize/HW-fallback/shade passes. `cs_compressed_sw_raster` is dispatched
    /// with `dispatch_workgroups_indirect`, so the actual grid is the GPU-selected count.
    ///
    /// The hierarchy cull must be encoded earlier in the same `CommandEncoder` (or submitted
    /// before [`Self::render_gpu_driven`]).
    pub fn new_gpu_driven(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        pool: &PackedClusterPool,
        instances: &[GpuVisBufInstance],
        source: GpuHierarchyVisBufSource<'_>,
    ) -> Result<Self, RenderHardwareError> {
        Self::new_gpu_driven_with_composite_format(
            device,
            width,
            height,
            pool,
            instances,
            source,
            wgpu::TextureFormat::Rgba8Unorm,
        )
    }

    /// [`Self::new_gpu_driven`] with an explicit non-sRGB composite target format.
    pub fn new_gpu_driven_with_composite_format(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        pool: &PackedClusterPool,
        instances: &[GpuVisBufInstance],
        source: GpuHierarchyVisBufSource<'_>,
        composite_format: wgpu::TextureFormat,
    ) -> Result<Self, RenderHardwareError> {
        Self::new_inner(
            device,
            width,
            height,
            pool,
            VisBufWorkItemInput::GpuHierarchy(source),
            instances,
            composite_format,
        )
    }

    fn new_inner(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        pool: &PackedClusterPool,
        work_item_input: VisBufWorkItemInput<'_>,
        instances: &[GpuVisBufInstance],
        composite_format: wgpu::TextureFormat,
    ) -> Result<Self, RenderHardwareError> {
        if width == 0 || height == 0 {
            return Err(RenderHardwareError::InvalidDimensions(width, height));
        }
        let max_work_items = max_work_items_for_device(device);
        let (work_item_capacity, uploaded_items, selection_source) = match work_item_input {
            VisBufWorkItemInput::Uploaded(items) => {
                if items.len() > max_work_items {
                    return Err(RenderHardwareError::Execution(format!(
                        "work_items len {} exceeds this adapter's compressed VisBuf capacity ({max_work_items}: 65535x65535 dispatch grid / 32 B work-item binding / routing binding / buffer size)",
                        items.len(),
                    )));
                }
                (items.len() as u32, Some(items), None)
            }
            VisBufWorkItemInput::GpuHierarchy(source) => {
                let capacity = source.max_selected_draws;
                if capacity == 0 {
                    return Err(RenderHardwareError::Execution(
                        "GPU-driven VisBuf renderer needs a positive max_selected_draws".into(),
                    ));
                }
                if capacity as usize > max_work_items {
                    return Err(RenderHardwareError::Execution(format!(
                        "GPU-selection capacity {capacity} exceeds this adapter's compressed VisBuf capacity ({max_work_items})"
                    )));
                }
                if capacity > MAX_DISPATCH_DIM_X {
                    return Err(RenderHardwareError::Execution(format!(
                        "GPU-driven VisBuf raster dispatch is one-dimensional: max_selected_draws {capacity} exceeds {MAX_DISPATCH_DIM_X}"
                    )));
                }
                (capacity, None, Some(source))
            }
        };
        if (width as u64 * 4) % u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) != 0 {
            return Err(RenderHardwareError::Execution(format!(
                "GPU texture output requires width * 4 to be {}-byte row aligned; width {width} is not a multiple of 64",
                wgpu::COPY_BYTES_PER_ROW_ALIGNMENT
            )));
        }
        if composite_format.is_srgb() {
            return Err(RenderHardwareError::Execution(format!(
                "composite target {composite_format:?} is sRGB; the visbuf shade pass is already sRGB-encoded and would be encoded twice"
            )));
        }

        let total_pixels = (width as usize) * (height as usize);
        let pixel_bytes = (total_pixels * size_of::<u32>()) as u64;
        let work_item_count = work_item_capacity;
        let hw_capacity = work_item_count.max(1);
        let dispatch_x = work_item_count.clamp(1, MAX_DISPATCH_DIM_X);
        let dispatch_y = if work_item_count == 0 {
            0
        } else {
            work_item_count.div_ceil(dispatch_x)
        };

        let pipeline = HardwareCompressedVisBufPipeline::new(device);

        // Non-empty dummy slices for WebGPU binding validation when inputs are empty.
        let dummy_hdr = [QuantizedClusterHeader::default()];
        let dummy_words = [0u32; 4];
        let dummy_inst = [GpuVisBufInstance::default()];
        let hdrs_slice = if pool.headers.is_empty() {
            &dummy_hdr[..]
        } else {
            &pool.headers[..]
        };
        let vwords_slice = if pool.vertex_words.is_empty() {
            &dummy_words[..]
        } else {
            &pool.vertex_words[..]
        };
        let iwords_slice = if pool.index_words.is_empty() {
            &dummy_words[..]
        } else {
            &pool.index_words[..]
        };
        let insts_slice = if instances.is_empty() {
            &dummy_inst[..]
        } else {
            instances
        };

        let raster_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_gpu_raster_uniforms"),
            contents: bytemuck::bytes_of(&GpuCompressedRasterUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let shade_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_gpu_shade_uniforms"),
            contents: bytemuck::bytes_of(&GpuCompressedShadeUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let lights_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_gpu_city_lights"),
            contents: bytemuck::bytes_of(&GpuCityLightUniformBlock::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let items_buf = if let Some(items) = uploaded_items {
            let dummy_item = [GpuCompressedClusterWorkItem::default()];
            let items_slice = if items.is_empty() {
                &dummy_item[..]
            } else {
                items
            };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("nanite_compressed_gpu_work_items"),
                contents: bytemuck::cast_slice(items_slice),
                usage: wgpu::BufferUsages::STORAGE,
            })
        } else {
            // GPU-driven: a zeroed capacity buffer carries no CPU selection. The produce pass
            // overwrites the live prefix after each hierarchical cull.
            let zero_items =
                vec![GpuCompressedClusterWorkItem::default(); work_item_count as usize];
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("nanite_compressed_gpu_work_items_gpu_driven"),
                contents: bytemuck::cast_slice(&zero_items),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            })
        };
        let headers_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_gpu_cluster_headers"),
            contents: bytemuck::cast_slice(hdrs_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let packed_verts_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_gpu_vertex_words"),
            contents: bytemuck::cast_slice(vwords_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let packed_idxs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_gpu_index_words"),
            contents: bytemuck::cast_slice(iwords_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let insts_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_gpu_instances"),
            contents: bytemuck::cast_slice(insts_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let visbuf_bytes = pixel_bytes
            .checked_mul(VISBUF_WORDS_PER_PIXEL as u64)
            .ok_or_else(|| RenderHardwareError::InvalidDimensions(width, height))?;
        let screen_visbuf_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_compressed_gpu_screen_visbuf_atomic"),
            size: visbuf_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rgba8_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_compressed_gpu_rgba8_output"),
            size: pixel_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let routing_bytes =
            (COMPRESSED_ROUTING_HEADER_BYTES + (hw_capacity as usize) * size_of::<u32>()) as u64;
        let routing_init = vec![0u8; routing_bytes as usize];
        let routing_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_gpu_routing_and_hw_queue"),
            contents: &routing_init,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let hw_dispatch_args_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_gpu_hw_fallback_dispatch_args"),
            contents: bytemuck::cast_slice(&[0u32; 4]),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
        });
        let hw_dispatch_indirect_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_compressed_gpu_hw_fallback_dispatch_args_indirect"),
            contents: bytemuck::cast_slice(&[0u32; 4]),
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });

        let raster_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_compressed_gpu_raster_bg"),
            layout: &pipeline.raster_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: raster_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: items_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: headers_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: packed_verts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: packed_idxs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: insts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: screen_visbuf_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: routing_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: hw_dispatch_args_buf.as_entire_binding(),
                },
            ],
        });

        let output_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nanite_compressed_gpu_output_texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let output_view = output_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let shade_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_compressed_gpu_shade_bg"),
            layout: &pipeline.shade_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: shade_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lights_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: items_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: headers_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: packed_verts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: packed_idxs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: insts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: screen_visbuf_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: rgba8_buf.as_entire_binding(),
                },
            ],
        });

        let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_compressed_visbuf_composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(COMPRESSED_VISBUF_COMPOSITE_WGSL.into()),
        });
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_compressed_visbuf_composite_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let composite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_compressed_visbuf_composite_pl"),
            bind_group_layouts: &[Some(&composite_bgl)],
            immediate_size: 0,
        });
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("nanite_compressed_visbuf_composite_pipeline"),
            layout: Some(&composite_pl),
            vertex: wgpu::VertexState {
                module: &composite_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &composite_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: composite_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let composite_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nanite_compressed_visbuf_composite_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let composite_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_compressed_visbuf_composite_bg"),
            layout: &composite_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&output_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&composite_sampler),
                },
            ],
        });

        let gpu_driven = if let Some(source) = selection_source {
            let produce_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("nanite_visbuf_work_item_produce_wgsl"),
                source: wgpu::ShaderSource::Wgsl(NANITE_VISBUF_WORK_ITEM_PRODUCE_WGSL.into()),
            });
            let uniform_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            let storage_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            let produce_bgl =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("nanite_visbuf_work_item_produce_bgl"),
                    entries: &[
                        storage_entry(0, true),
                        storage_entry(1, true),
                        storage_entry(2, false),
                        storage_entry(3, false),
                        uniform_entry(4),
                    ],
                });
            let produce_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("nanite_visbuf_work_item_produce_pl"),
                bind_group_layouts: &[Some(&produce_bgl)],
                immediate_size: 0,
            });
            let produce_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("cs_hierarchy_selection_to_visbuf_work_items"),
                    layout: Some(&produce_pl),
                    module: &produce_shader,
                    entry_point: Some("cs_hierarchy_selection_to_visbuf_work_items"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });
            let produce_uniform_buffer =
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("nanite_visbuf_work_item_produce_uniforms"),
                    contents: bytemuck::bytes_of(&GpuVisBufWorkItemProduceUniforms {
                        capacity: work_item_count,
                        max_dispatch_x: MAX_DISPATCH_DIM_X,
                        ..Default::default()
                    }),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let produce_dispatch_buffer =
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("nanite_visbuf_work_item_produce_dispatch"),
                    contents: bytemuck::cast_slice(&[0u32; 6]),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                });
            let produce_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("nanite_visbuf_work_item_produce_bg"),
                layout: &produce_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: source.visible_draws.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: source.cull_state.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: items_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: produce_dispatch_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: produce_uniform_buffer.as_entire_binding(),
                    },
                ],
            });
            Some(GpuDrivenVisBufState {
                produce_pipeline,
                produce_bind_group,
                produce_uniform_buffer,
                produce_dispatch_buffer,
            })
        } else {
            None
        };

        let codec_stats = pool.compression_stats();
        let vram_stats = CompressedVisBufVramStats {
            uncompressed_vertex_buffer_bytes: 0,
            compressed_geometry_bytes: codec_stats.packed_total_bytes(),
            equivalent_uncompressed_bytes: codec_stats.uncompressed_total_bytes(),
            compression_ratio: codec_stats.compression_ratio(),
        };

        Ok(Self {
            pipeline,
            width,
            height,
            work_item_count,
            dispatch_x,
            dispatch_y,
            vram_stats,
            raster_uniform_buf,
            shade_uniform_buf,
            lights_uniform_buf,
            items_buf,
            headers_buf,
            packed_verts_buf,
            packed_idxs_buf,
            insts_buf,
            screen_visbuf_buf,
            rgba8_buf,
            routing_buf,
            routing_bytes,
            hw_dispatch_args_buf,
            hw_dispatch_indirect_buf,
            raster_bg,
            shade_bg,
            output_texture,
            output_view,
            composite_pipeline,
            composite_bind_group,
            composite_format,
            gpu_driven,
            hw_render_pass: None,
        })
    }

    /// Viewport width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Viewport height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Number of work-item slots: uploaded work items for [`Self::new`], or the GPU-selection
    /// capacity (`max_selected_draws`) for [`Self::new_gpu_driven`] (the live prefix is written on
    /// the GPU every frame; it is not a CPU selection).
    #[must_use]
    pub fn work_item_count(&self) -> u32 {
        self.work_item_count
    }

    /// `true` when built with [`Self::new_gpu_driven`]: the work list is produced on the GPU from
    /// the hierarchy culler's visible records and `cs_compressed_sw_raster` is dispatched
    /// indirectly with the GPU-selected count.
    #[must_use]
    pub fn is_gpu_driven(&self) -> bool {
        self.gpu_driven.is_some()
    }

    /// Exact compressed vs uncompressed VRAM accounting for the uploaded geometry.
    #[must_use]
    pub fn vram_stats(&self) -> &CompressedVisBufVramStats {
        &self.vram_stats
    }

    /// Non-sRGB composite target format this renderer's pipeline was built for.
    #[must_use]
    pub fn composite_format(&self) -> wgpu::TextureFormat {
        self.composite_format
    }

    /// The resolved GPU output texture (`Rgba8Unorm`, sRGB-encoded 8-bit values, row 0 = top).
    #[must_use]
    pub fn output_texture(&self) -> &wgpu::Texture {
        &self.output_texture
    }

    /// The default texture view of [`Self::output_texture`], for an external compositor.
    #[must_use]
    pub fn output_view(&self) -> &wgpu::TextureView {
        &self.output_view
    }

    /// Counts of the dispatches / draws that [`Self::render`] / [`Self::render_and_composite`]
    /// actually issue for the current fixed scene and viewport.
    #[must_use]
    pub fn dispatch_counts(&self) -> HardwareCompressedVisBufDispatchCounts {
        HardwareCompressedVisBufDispatchCounts {
            clear_workgroups: [
                ((self.width as usize * self.height as usize) as u32)
                    .div_ceil(SW_RASTER_WORKGROUP_SIZE),
                1,
                1,
            ],
            raster_workgroups: if self.work_item_count == 0 {
                [0, 0, 0]
            } else {
                [self.dispatch_x, self.dispatch_y, 1]
            },
            finalize_workgroups: [1, 1, 1],
            hw_fallback_indirect: self.hw_render_pass.is_none(),
            hw_render_pass_indirect: self.hw_render_pass.is_some(),
            hw_render_pass_draw_indirect_calls: if self.hw_render_pass.is_some() { 1 } else { 0 },
            raster_indirect: self.gpu_driven.is_some(),
            shade_workgroups: [
                self.width.div_ceil(SHADE_WORKGROUP_DIM),
                self.height.div_ceil(SHADE_WORKGROUP_DIM),
                1,
            ],
            composite_vertices: 3,
            composite_instances: 1,
        }
    }

    /// Select the G3p hardware `RenderPass` consumer for mode-2 `hw_cluster_queue` clusters
    /// (replacing the G3j compute fallback) and build its steady-state GPU resources once:
    /// the vertex-pulling render pipeline, the merge compute pipeline, the `R32Uint` coverage
    /// attachments, the `Depth32Float` depth attachment and the 16-byte `draw_indirect` buffer.
    ///
    /// Call this **before** steady-state rendering: it allocates GPU resources. After it,
    /// [`Self::render`] / [`Self::render_and_composite`] / [`Self::encode_gpu_driven_frame`]
    /// issue one `draw_indirect` draw (GPU-built args) plus the merge dispatch and perform no
    /// per-frame allocation. The G3j compute fallback remains reachable via
    /// [`Self::disable_hw_render_pass`] (or by never calling this), which is how the proof
    /// compares the two consumers.
    pub fn enable_hw_render_pass(&mut self, device: &wgpu::Device) {
        if self.hw_render_pass.is_none() {
            self.hw_render_pass = Some(HwRenderPassState::new(
                device,
                self.width,
                self.height,
                &self.pipeline.raster_bgl,
                &self.raster_uniform_buf,
                [
                    &self.items_buf,
                    &self.headers_buf,
                    &self.packed_verts_buf,
                    &self.packed_idxs_buf,
                    &self.insts_buf,
                ],
                &self.routing_buf,
            ));
        }
    }

    /// Switch back to the G3j compute fallback consumer (its pipeline and buffers are always
    /// present). The render-pass resources stay allocated and can be re-enabled without
    /// recreating them.
    pub fn disable_hw_render_pass(&mut self) {
        self.hw_render_pass = None;
    }

    /// Currently selected mode-2 hardware-queue consumer.
    #[must_use]
    pub fn hw_queue_consumer(&self) -> HwQueueConsumerMode {
        if self.hw_render_pass.is_some() {
            HwQueueConsumerMode::RenderPass
        } else {
            HwQueueConsumerMode::ComputeFallback
        }
    }

    /// Upload this frame's camera / atmosphere / light uniforms with `queue.write_buffer`.
    fn write_frame_uniforms(
        &self,
        queue: &wgpu::Queue,
        view_proj: Mat4,
        raster_config: &SwRasterConfig,
        shade_config: &CompressedVisBufShadeConfig,
        city_lights: &[GpuCityLight],
    ) {
        // The routing header + inline HW-queue counters (80 B) are zeroed per frame: `execute()`
        // gets this for free because it allocates the routing buffer from a zero vector on every
        // call. The counters and HW indirect args must be per-frame, not cumulative.
        queue.write_buffer(&self.routing_buf, 0, &[0u8; COMPRESSED_ROUTING_HEADER_BYTES]);
        if self.hw_render_pass.is_some() {
            // The compute-fallback dispatch grid is not used in RenderPass mode; keep the
            // readback value zero rather than a stale previous-frame grid.
            queue.write_buffer(
                &self.hw_dispatch_indirect_buf,
                0,
                bytemuck::cast_slice(&[0u32; 4]),
            );
        }
        let raster_uniforms = build_raster_uniforms(
            self.width,
            self.height,
            view_proj,
            raster_config,
            self.work_item_count,
        );
        queue.write_buffer(
            &self.raster_uniform_buf,
            0,
            bytemuck::bytes_of(&raster_uniforms),
        );
        let active_lights = city_lights.len().min(MAX_CITY_LIGHTS);
        let shade_uniforms = build_shade_uniforms(
            self.width,
            self.height,
            view_proj,
            shade_config,
            active_lights as u32,
            raster_config.near_eps,
        );
        queue.write_buffer(
            &self.shade_uniform_buf,
            0,
            bytemuck::bytes_of(&shade_uniforms),
        );
        let mut light_block = GpuCityLightUniformBlock::default();
        light_block.lights[..active_lights].copy_from_slice(&city_lights[..active_lights]);
        queue.write_buffer(
            &self.lights_uniform_buf,
            0,
            bytemuck::bytes_of(&light_block),
        );
    }

    /// Record the compute passes and the GPU-side copy into the output texture.
    ///
    /// For GPU-driven renderers this begins with the work-item produce pass (reads the culler's
    /// visible records + state, writes the work items and the indirect raster dispatch args) and
    /// then issues `cs_compressed_sw_raster` with `dispatch_workgroups_indirect`.
    fn encode_frame(&self, encoder: &mut wgpu::CommandEncoder) {
        let total_pixels = (self.width as usize) * (self.height as usize);
        if let Some(gpu_driven) = &self.gpu_driven {
            // Static produce grid over the selection capacity; each thread early-outs beyond the
            // GPU selected count. Thread 0 always writes the dispatch block (including zero).
            let produce_groups =
                self.work_item_count.div_ceil(VISBUF_WORK_ITEM_PRODUCE_WORKGROUP_SIZE);
            if produce_groups > 0 {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("nanite_visbuf_work_item_produce_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&gpu_driven.produce_pipeline);
                pass.set_bind_group(0, &gpu_driven.produce_bind_group, &[]);
                pass.dispatch_workgroups(produce_groups, 1, 1);
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_compressed_gpu_clear_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline.clear_pipeline);
            pass.set_bind_group(0, &self.raster_bg, &[]);
            let clear_groups = (total_pixels as u32).div_ceil(SW_RASTER_WORKGROUP_SIZE);
            pass.dispatch_workgroups(clear_groups, 1, 1);
        }
        if self.work_item_count > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_compressed_gpu_sw_raster_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline.raster_pipeline);
            pass.set_bind_group(0, &self.raster_bg, &[]);
            if let Some(gpu_driven) = &self.gpu_driven {
                pass.dispatch_workgroups_indirect(&gpu_driven.produce_dispatch_buffer, 0);
            } else {
                pass.dispatch_workgroups(self.dispatch_x, self.dispatch_y, 1);
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_compressed_gpu_finalize_hw_args_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline.finalize_hw_args_pipeline);
            pass.set_bind_group(0, &self.raster_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        if let Some(hw_render_pass) = &self.hw_render_pass {
            // G3p: graphics RenderPass, draw_indirect from the GPU-built hw_indirect_args, then
            // the merge compute pass into the shared VisBuffer storage buffers.
            hw_render_pass.encode(encoder, &self.raster_bg, &self.routing_buf);
        } else {
            encoder.copy_buffer_to_buffer(&self.hw_dispatch_args_buf, 0, &self.hw_dispatch_indirect_buf, 0, 16);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("nanite_compressed_gpu_hw_queue_fallback_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline.hw_queue_fallback_pipeline);
                pass.set_bind_group(0, &self.raster_bg, &[]);
                pass.dispatch_workgroups_indirect(&self.hw_dispatch_indirect_buf, 0);
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_compressed_gpu_visbuf_shade_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline.shade_pipeline);
            pass.set_bind_group(0, &self.shade_bg, &[]);
            pass.dispatch_workgroups(
                self.width.div_ceil(SHADE_WORKGROUP_DIM),
                self.height.div_ceil(SHADE_WORKGROUP_DIM),
                1,
            );
        }
        // GPU-only hand-off: the packed RGBA8 storage buffer becomes the sampleable output
        // texture. No staging buffer and no map_async.
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &self.rgba8_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.width * size_of::<u32>() as u32),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.output_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Composite the resolved output texture into `target_view` by recording a fullscreen
    /// triangle into the supplied encoder. `target_view`'s format must equal
    /// [`Self::composite_format`] (non-sRGB).
    pub fn composite_into_view(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("nanite_compressed_gpu_composite_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.composite_pipeline);
        pass.set_bind_group(0, &self.composite_bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Record one complete GPU-only frame into a new command encoder and submit it.
    ///
    /// This is the draw path: uniform `queue.write_buffer` updates plus the four compute passes
    /// and the GPU copy into the output texture. No buffer, bind group, pipeline or staging
    /// allocation is created and nothing is mapped to the CPU.
    pub fn render(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view_proj: Mat4,
        raster_config: &SwRasterConfig,
        shade_config: &CompressedVisBufShadeConfig,
        city_lights: &[GpuCityLight],
    ) {
        self.write_frame_uniforms(queue, view_proj, raster_config, shade_config, city_lights);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_compressed_gpu_render_encoder"),
        });
        self.encode_frame(&mut encoder);
        queue.submit(Some(encoder.finish()));
    }

    /// Write this frame's uniforms and record the GPU-driven frame — work-item produce pass →
    /// clear → indirect raster → finalize → HW fallback → shade — into `encoder`.
    ///
    /// The hierarchy cull must already be recorded earlier in the same encoder (for example with
    /// `NaniteClusterHierarchyCullerGpu::encode_cull`) so the produce pass sees this frame's
    /// visible records and state. Returns an error when this renderer was not built with
    /// [`Self::new_gpu_driven`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gpu_driven_frame(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view_proj: Mat4,
        raster_config: &SwRasterConfig,
        shade_config: &CompressedVisBufShadeConfig,
        city_lights: &[GpuCityLight],
    ) -> Result<(), RenderHardwareError> {
        if self.gpu_driven.is_none() {
            return Err(RenderHardwareError::Execution(
                "encode_gpu_driven_frame requires a renderer built with new_gpu_driven".into(),
            ));
        }
        self.write_frame_uniforms(queue, view_proj, raster_config, shade_config, city_lights);
        self.encode_frame(encoder);
        Ok(())
    }

    /// Submit one GPU-driven frame in a fresh command encoder.
    ///
    /// The hierarchy cull for this view must already have been submitted through the same queue
    /// (or use [`Self::encode_gpu_driven_frame`] to record cull + render into one encoder).
    /// GPU-only draw path: no CPU selection upload, no readback, no per-frame allocation.
    pub fn render_gpu_driven(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view_proj: Mat4,
        raster_config: &SwRasterConfig,
        shade_config: &CompressedVisBufShadeConfig,
        city_lights: &[GpuCityLight],
    ) -> Result<(), RenderHardwareError> {
        if self.gpu_driven.is_none() {
            return Err(RenderHardwareError::Execution(
                "render_gpu_driven requires a renderer built with new_gpu_driven".into(),
            ));
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_compressed_gpu_driven_render_encoder"),
        });
        self.encode_gpu_driven_frame(
            queue,
            &mut encoder,
            view_proj,
            raster_config,
            shade_config,
            city_lights,
        )?;
        queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// One submission that renders the compressed visibility frame and composites the resolved
    /// texture into `target_view` (for example the editor's zero-copy `Rgba8Unorm` viewport).
    /// Still GPU-only: no readback and no per-frame resource creation.
    #[allow(clippy::too_many_arguments)]
    pub fn render_and_composite(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        view_proj: Mat4,
        raster_config: &SwRasterConfig,
        shade_config: &CompressedVisBufShadeConfig,
        city_lights: &[GpuCityLight],
    ) {
        self.write_frame_uniforms(queue, view_proj, raster_config, shade_config, city_lights);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_compressed_gpu_render_composite_encoder"),
        });
        self.encode_frame(&mut encoder);
        self.composite_into_view(&mut encoder, target_view);
        queue.submit(Some(encoder.finish()));
    }

    /// **Verification-only** CPU snapshot of the GPU-resident targets after the last `render`.
    ///
    /// Allocates staging buffers, copies the output texture plus the depth / payload / routing
    /// buffers to CPU and maps them. This is intentionally NOT on the draw path; callers that
    /// only present a frame should use [`Self::render`] / [`Self::render_and_composite`] and
    /// never call this.
    pub fn read_back_frame(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<CompressedVisBufFrameOutput, RenderHardwareError> {
        let pixel_bytes = (self.width as usize * self.height as usize * size_of::<u32>()) as u64;
        let visbuf_bytes = pixel_bytes
            .checked_mul(VISBUF_WORDS_PER_PIXEL as u64)
            .ok_or_else(|| RenderHardwareError::InvalidDimensions(self.width, self.height))?;
        let staging_rgba8 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_compressed_gpu_staging_rgba8"),
            size: pixel_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_visbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_compressed_gpu_staging_visbuf"),
            size: visbuf_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_routing = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_compressed_gpu_staging_routing"),
            size: self.routing_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_hw_dispatch = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_compressed_gpu_staging_hw_dispatch"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_compressed_gpu_readback_encoder"),
        });
        // Read the resolved texture (after the GPU copy) to prove the texture, not just the
        // storage buffer, carries the shaded frame.
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.output_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging_rgba8,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.width * size_of::<u32>() as u32),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        encoder.copy_buffer_to_buffer(
            &self.screen_visbuf_buf,
            0,
            &staging_visbuf,
            0,
            visbuf_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.routing_buf,
            0,
            &staging_routing,
            0,
            self.routing_bytes,
        );
        encoder.copy_buffer_to_buffer(&self.hw_dispatch_indirect_buf, 0, &staging_hw_dispatch, 0, 16);
        queue.submit(Some(encoder.finish()));

        let rgba8_raw = read_staging_bytes(device, &staging_rgba8)?;
        let visbuf_raw = read_staging_bytes(device, &staging_visbuf)?;
        let routing_raw = read_staging_bytes(device, &staging_routing)?;
        let hw_dispatch_raw = read_staging_bytes(device, &staging_hw_dispatch)?;

        let rgba8: Vec<u32> = bytemuck::cast_slice(&rgba8_raw).to_vec();
        let (depth_bits, payloads, work_item_indices) =
            unpack_interleaved_visbuf(bytemuck::cast_slice(&visbuf_raw));
        let routing_header_bytes = size_of::<GpuSwRoutingHeader>();
        let header: GpuSwRoutingHeader =
            *bytemuck::from_bytes(&routing_raw[..routing_header_bytes]);
        let hw_queue_counters: CompressedVisBufHwQueueCounters = *bytemuck::from_bytes(
            &routing_raw[routing_header_bytes..COMPRESSED_ROUTING_HEADER_BYTES],
        );
        let hw_all: &[u32] = bytemuck::cast_slice(&routing_raw[COMPRESSED_ROUTING_HEADER_BYTES..]);
        let hw_len = (header.hw_indirect_args.instance_count as usize).min(hw_all.len());
        let mut hw_cluster_queue = hw_all[..hw_len].to_vec();
        hw_cluster_queue.sort_unstable();
        let hw_dispatch_words: &[u32] = bytemuck::cast_slice(&hw_dispatch_raw);
        let hw_fallback_dispatch = [hw_dispatch_words[0], hw_dispatch_words[1], hw_dispatch_words[2]];

        Ok(CompressedVisBufFrameOutput {
            width: self.width,
            height: self.height,
            rgba8,
            depth_bits,
            payloads,
            work_item_indices,
            routing_counters: header.counters,
            hw_cluster_queue,
            hw_indirect_args: header.hw_indirect_args,
            hw_queue_counters,
            hw_fallback_dispatch,
            hw_consumer: self.hw_queue_consumer(),
            vram_stats: self.vram_stats,
            used_hardware_gpu: true,
        })
    }

    /// **Verification-only** readback of the GPU-produced work list and its indirect raster
    /// dispatch args after the last GPU-driven frame.
    ///
    /// Allocates a staging buffer for the full work-item capacity plus the six-word produce
    /// dispatch block. Never use this on the draw path: it is what proves, after the fact, that
    /// the GPU-produced work list equals the culler's visible selection.
    pub fn read_back_gpu_driven_work_items(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<GpuDrivenWorkItemReadback, RenderHardwareError> {
        let gpu_driven = self.gpu_driven.as_ref().ok_or_else(|| {
            RenderHardwareError::Execution(
                "read_back_gpu_driven_work_items requires a renderer built with new_gpu_driven"
                    .into(),
            )
        })?;
        let items_bytes =
            (self.work_item_count as usize) * size_of::<GpuCompressedClusterWorkItem>();
        let staging_items = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_visbuf_gpu_driven_work_items_readback"),
            size: items_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_dispatch = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_visbuf_gpu_driven_dispatch_readback"),
            size: 24,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_visbuf_gpu_driven_readback_encoder"),
        });
        encoder.copy_buffer_to_buffer(&self.items_buf, 0, &staging_items, 0, items_bytes as u64);
        encoder.copy_buffer_to_buffer(
            &gpu_driven.produce_dispatch_buffer,
            0,
            &staging_dispatch,
            0,
            24,
        );
        queue.submit(Some(encoder.finish()));
        let items_raw = read_staging_bytes(device, &staging_items)?;
        let dispatch_raw = read_staging_bytes(device, &staging_dispatch)?;
        let dispatch_words: &[u32] = bytemuck::cast_slice(&dispatch_raw);
        let work_items: Vec<GpuCompressedClusterWorkItem> =
            bytemuck::cast_slice(&items_raw).to_vec();
        Ok(GpuDrivenWorkItemReadback {
            raster_dispatch: [dispatch_words[0], dispatch_words[1], dispatch_words[2]],
            produced_count: dispatch_words[3],
            selected_count: dispatch_words[4],
            overflow: dispatch_words[5],
            work_items,
        })
    }
}

// Re-export the codec flag constants used by callers inspecting headers alongside this module.
#[allow(dead_code)]
const _CODEC_FLAG_PARITY: [u32; 5] = [
    CLUSTER_FLAG_POS_16_16_16,
    CLUSTER_FLAG_HAS_NORMAL,
    CLUSTER_FLAG_HAS_UV,
    CLUSTER_FLAG_COMPACT_ATTRS_8B,
    CLUSTER_FLAG_GLOBAL_GRID_SNAP,
];
#[allow(dead_code)]
const _CLEAR_PAYLOAD_PARITY: u32 = VISBUF_CLEAR_PAYLOAD;

// ============================================================================
// Live Apple Metal `wgpu 30` Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_visbuf_3dgs_sr::GpuVisBufVertex;
    use crate::nanite_cluster_codec::{
        ClusterEncodeOptions, ClusterVertexProfile, encode_octahedral_normal,
    };

    /// Build a subdivided quad patch (up to `nx * ny * 2 <= 128` triangles) with CCW front-facing
    /// winding toward `+Z` (or `+Y` when `horizontal == true`).
    fn build_patch_cluster(
        pool: &mut PackedClusterPool,
        nx: usize,
        ny: usize,
        width: f32,
        height: f32,
        horizontal: bool,
        profile: ClusterVertexProfile,
    ) -> usize {
        let mut verts = Vec::with_capacity((nx + 1) * (ny + 1));
        for j in 0..=ny {
            let v = (j as f32) / (ny as f32);
            for i in 0..=nx {
                let u = (i as f32) / (nx as f32);
                let x = (u - 0.5) * width;
                let y_or_z = (v - 0.5) * height;
                let (pos, normal) = if horizontal {
                    ([x, 0.0, -y_or_z], [0.0, 1.0, 0.0])
                } else {
                    ([x, y_or_z, 0.0], [0.0, 0.0, 1.0])
                };
                verts.push(GpuVisBufVertex::new(pos, normal, [u, v]));
            }
        }
        let mut tris = Vec::with_capacity(nx * ny * 2);
        let stride = nx + 1;
        for j in 0..ny {
            for i in 0..nx {
                let i00 = (j * stride + i) as u8;
                let i10 = (j * stride + i + 1) as u8;
                let i01 = ((j + 1) * stride + i) as u8;
                let i11 = ((j + 1) * stride + i + 1) as u8;
                // CCW winding when viewed from +Z (vertical) or +Y (horizontal).
                tris.push([i00, i10, i11]);
                tris.push([i00, i11, i01]);
            }
        }
        pool.push_cluster(
            &verts,
            &tris,
            ClusterEncodeOptions {
                profile,
                global_grid_snap: None,
            },
        )
        .expect("cluster must pack cleanly")
    }

    #[test]
    fn compressed_visbuf_wgsl_validates_on_metal() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let Some(device) = gpu.device() else {
            eprintln!("skipping Metal WGSL validation: no hardware wgpu adapter available");
            return;
        };

        // Compiling all four compute pipelines validates both WGSL modules end-to-end on Metal.
        let _pipeline = HardwareCompressedVisBufPipeline::new(device);
    }

    #[test]
    fn compressed_visbuf_raster_and_shade_live_metal_zero_uncompressed_vram() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            eprintln!("skipping live Metal test: no hardware wgpu adapter available");
            return;
        };

        // Pack 6 rich 8x8 (= 128-triangle, 81-vertex) multi-material clusters at 12 B/vert + 3 B/tri.
        // Each cluster has 81*48 + 128*12 = 5424 B uncompressed vs 64 + 81*12 + 384 = 1420 B packed
        // (~3.82x compression including headers, > 3.8x!).
        let mut pool = PackedClusterPool::new();
        let c_skyscraper = build_patch_cluster(
            &mut pool,
            8,
            8,
            3.6,
            5.2,
            false,
            ClusterVertexProfile::Full12B,
        );
        let c_asphalt = build_patch_cluster(
            &mut pool,
            8,
            8,
            9.0,
            9.0,
            true,
            ClusterVertexProfile::Full12B,
        );
        let c_sidewalk = build_patch_cluster(
            &mut pool,
            8,
            8,
            3.2,
            4.5,
            true,
            ClusterVertexProfile::Full12B,
        );
        let c_bark = build_patch_cluster(
            &mut pool,
            8,
            8,
            1.4,
            3.4,
            false,
            ClusterVertexProfile::Full12B,
        );
        let c_foliage = build_patch_cluster(
            &mut pool,
            8,
            8,
            2.8,
            2.6,
            false,
            ClusterVertexProfile::Full12B,
        );
        let c_water = build_patch_cluster(
            &mut pool,
            8,
            8,
            6.0,
            5.0,
            true,
            ClusterVertexProfile::Full12B,
        );

        let stats = pool.compression_stats();
        assert!(
            stats.compression_ratio() >= 3.8,
            "expected >= 3.8x compression ratio, got {:.3}x (uncompressed={} B, packed={} B)",
            stats.compression_ratio(),
            stats.uncompressed_total_bytes(),
            stats.packed_total_bytes()
        );
        assert!(
            stats.packed_total_bytes() * 3 < stats.uncompressed_total_bytes(),
            "compressed_bytes * 3 ({}) must be < uncompressed_bytes ({})",
            stats.packed_total_bytes() * 3,
            stats.uncompressed_total_bytes()
        );

        let instances = vec![
            GpuVisBufInstance {
                model: Mat4::from_translation(Vec3::new(-2.4, 2.6, -2.0)).to_cols_array_2d(),
                albedo_roughness: [0.2, 0.25, 0.35, 0.12],
                emissive_metallic: [0.0, 0.0, 0.0, 0.3],
                material_params: [0, MAT_SKYSCRAPER_GLASS, 0, 0],
            },
            GpuVisBufInstance {
                model: Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0)).to_cols_array_2d(),
                albedo_roughness: [0.08, 0.08, 0.09, 0.25],
                emissive_metallic: [0.0, 0.0, 0.0, 0.0],
                material_params: [0, MAT_WET_ASPHALT, 0, 0],
            },
            GpuVisBufInstance {
                model: Mat4::from_translation(Vec3::new(-4.5, 0.05, 0.5)).to_cols_array_2d(),
                albedo_roughness: [0.45, 0.44, 0.42, 0.85],
                emissive_metallic: [0.0, 0.0, 0.0, 0.0],
                material_params: [0, MAT_DEFAULT, 0, 0], // overridden via CONST_MATERIAL_BIT
            },
            GpuVisBufInstance {
                model: Mat4::from_translation(Vec3::new(2.2, 1.7, -1.5)).to_cols_array_2d(),
                albedo_roughness: [0.2, 0.14, 0.09, 0.88],
                emissive_metallic: [0.0, 0.0, 0.0, 0.0],
                material_params: [0, MAT_BOTANICAL_BARK, 0, 0],
            },
            GpuVisBufInstance {
                model: Mat4::from_translation(Vec3::new(2.3, 3.3, -1.2)).to_cols_array_2d(),
                albedo_roughness: [0.15, 0.38, 0.10, 0.50],
                emissive_metallic: [0.0, 0.0, 0.0, 0.0],
                material_params: [0, MAT_BOTANICAL_FOLIAGE, 0, 0],
            },
            GpuVisBufInstance {
                model: Mat4::from_translation(Vec3::new(4.2, -0.05, 0.2)).to_cols_array_2d(),
                albedo_roughness: [0.03, 0.09, 0.14, 0.06],
                emissive_metallic: [0.0, 0.0, 0.0, 0.04],
                material_params: [0, MAT_WATERFRONT, 0, 0],
            },
        ];

        // Exercise Houdini GA constant-page overrides on the sidewalk cluster.
        let const_up_oct = encode_octahedral_normal([0.0, 1.0, 0.0]);
        let work_items = vec![
            GpuCompressedClusterWorkItem::new(0, c_skyscraper as u32),
            GpuCompressedClusterWorkItem::new(1, c_asphalt as u32),
            GpuCompressedClusterWorkItem::new(2, c_sidewalk as u32)
                .with_const_normal(const_up_oct)
                .with_const_material(MAT_CONCRETE_SIDEWALK),
            GpuCompressedClusterWorkItem::new(3, c_bark as u32),
            GpuCompressedClusterWorkItem::new(4, c_foliage as u32),
            GpuCompressedClusterWorkItem::new(5, c_water as u32),
        ];

        let width = 160u32;
        let height = 120u32;
        let eye = Vec3::new(0.0, 3.2, 10.5);
        let look_target = Vec3::new(0.0, 1.8, -1.0);
        let forward = (look_target - eye).normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        let view = Mat4::from_cols(
            bevy_math::Vec4::new(right.x, up.x, -forward.x, 0.0),
            bevy_math::Vec4::new(right.y, up.y, -forward.y, 0.0),
            bevy_math::Vec4::new(right.z, up.z, -forward.z, 0.0),
            bevy_math::Vec4::new(-right.dot(eye), -up.dot(eye), forward.dot(eye), 1.0),
        );
        let fov_y = 52.0_f32.to_radians();
        let aspect = width as f32 / height as f32;
        let near = 0.2_f32;
        let far = 200.0_f32;
        let f = 1.0 / (fov_y * 0.5).tan();
        let proj = Mat4::from_cols(
            bevy_math::Vec4::new(f / aspect, 0.0, 0.0, 0.0),
            bevy_math::Vec4::new(0.0, f, 0.0, 0.0),
            bevy_math::Vec4::new(0.0, 0.0, far / (near - far), -1.0),
            bevy_math::Vec4::new(0.0, 0.0, (far * near) / (near - far), 0.0),
        );
        let view_proj = proj * view;

        let raster_cfg = SwRasterConfig {
            max_sw_raster_extent_px: 100.0,
            ..SwRasterConfig::default()
        };
        let shade_cfg = CompressedVisBufShadeConfig {
            camera_pos: eye,
            exposure: 1.2,
            sun_dir: Vec3::new(0.35, 0.28, -0.89).normalize(),
            sun_color: Vec3::new(1.0, 0.78, 0.55),
            sun_intensity: 4.0,
            haze_density: 0.004,
            sky_zenith: Vec3::new(0.07, 0.20, 0.52),
            sky_horizon: Vec3::new(0.72, 0.45, 0.30),
            time_sec: 1.5,
        };

        let pipeline = HardwareCompressedVisBufPipeline::new(device);

        // Pass A: Without MegaLights.
        let out_no_lights = pipeline
            .execute(
                device,
                queue,
                width,
                height,
                view_proj,
                &raster_cfg,
                &shade_cfg,
                &pool,
                &work_items,
                &instances,
                &[],
            )
            .expect("live Metal compressed visbuf execution without lights must succeed");

        // Pass B: With vibrant city streetlights / MegaLights illuminating the wet asphalt & facades.
        let city_lights = vec![
            GpuCityLight::new([-0.5, 1.4, 0.8], 8.5, [1.0, 0.55, 0.15], 28.0),
            GpuCityLight::new([2.0, 2.2, 0.2], 7.5, [0.25, 0.75, 1.0], 24.0),
            GpuCityLight::new([-2.2, 2.8, -0.8], 7.0, [1.0, 0.30, 0.75], 22.0),
        ];
        let out_with_lights = pipeline
            .execute(
                device,
                queue,
                width,
                height,
                view_proj,
                &raster_cfg,
                &shade_cfg,
                &pool,
                &work_items,
                &instances,
                &city_lights,
            )
            .expect("live Metal compressed visbuf execution with MegaLights must succeed");

        // 1. Zero uncompressed vertex buffer allocated in VRAM + exact >3x savings.
        assert!(out_with_lights.used_hardware_gpu);
        assert_eq!(
            out_with_lights.vram_stats.uncompressed_vertex_buffer_bytes,
            0
        );
        assert!(
            out_with_lights.vram_stats.compressed_geometry_bytes * 3
                < out_with_lights.vram_stats.equivalent_uncompressed_bytes
        );
        assert!(out_with_lights.vram_stats.compression_ratio >= 3.8);

        // 2. Verify SW rasterized geometry + sky both present and non-zero shaded.
        let covered = out_with_lights.covered_pixel_count();
        let sky = out_with_lights.sky_pixel_count();
        assert!(
            covered > 1_500,
            "expected substantial SW-rasterized geometry coverage, got {covered} pixels (hw_clusters={})",
            out_with_lights.routing_counters.hw_clusters_count
        );
        assert!(
            sky > 1_500,
            "expected visible atmospheric sky dome, got {sky} pixels"
        );
        assert_eq!(
            out_with_lights.routing_counters.sw_clusters_count, 6,
            "all 6 subdivided clusters should stay on the SW compute path"
        );

        let mut non_black_geom = 0usize;
        let mut non_black_sky = 0usize;
        let mut geom_luma_no_lights = 0u64;
        let mut geom_luma_with_lights = 0u64;

        for idx in 0..(width as usize * height as usize) {
            let p_lit = out_with_lights.rgba8[idx];
            let p_unlit = out_no_lights.rgba8[idx];
            let r = (p_lit & 0xFF) as u64;
            let g = ((p_lit >> 8) & 0xFF) as u64;
            let b = ((p_lit >> 16) & 0xFF) as u64;
            let luma_lit = r + g + b;

            if out_with_lights.depth_bits[idx] != 0 {
                if luma_lit > 12 {
                    non_black_geom += 1;
                }
                let ru = (p_unlit & 0xFF) as u64;
                let gu = ((p_unlit >> 8) & 0xFF) as u64;
                let bu = ((p_unlit >> 16) & 0xFF) as u64;
                geom_luma_no_lights += ru + gu + bu;
                geom_luma_with_lights += luma_lit;
            } else if luma_lit > 20 {
                non_black_sky += 1;
            }
        }

        assert!(
            non_black_geom > covered / 2,
            "expected >50% of geometry pixels to be visibly shaded, got {non_black_geom}/{covered}"
        );
        assert!(
            non_black_sky > sky / 2,
            "expected >50% of sky pixels to have Rayleigh/Mie radiance, got {non_black_sky}/{sky}"
        );
        assert!(
            geom_luma_with_lights > geom_luma_no_lights + 5_000,
            "expected MegaLights to measurably brighten shaded geometry (no_lights={geom_luma_no_lights}, with_lights={geom_luma_with_lights})"
        );

        println!(
            "[Zero-Uncompressed-VRAM VisBuf Metal] {}x{} | covered={} px | sky={} px | \
             compressed={} B vs uncompressed={} B ({:.2}x) | MegaLights delta=+{} luma",
            width,
            height,
            covered,
            sky,
            out_with_lights.vram_stats.compressed_geometry_bytes,
            out_with_lights.vram_stats.equivalent_uncompressed_bytes,
            out_with_lights.vram_stats.compression_ratio,
            geom_luma_with_lights - geom_luma_no_lights,
        );
    }

    #[test]
    fn compressed_visbuf_software_omm_pre_rejection_reduces_covered_pixels() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            return;
        };

        let mut pool = PackedClusterPool::new();
        let c_patch = build_patch_cluster(
            &mut pool,
            4,
            4,
            4.0,
            4.0,
            false,
            ClusterVertexProfile::Full12B,
        );
        let instances = vec![GpuVisBufInstance {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            albedo_roughness: [0.2, 0.6, 0.15, 0.5],
            emissive_metallic: [0.0, 0.0, 0.0, 0.0],
            material_params: [0, MAT_BOTANICAL_FOLIAGE, 0, 0],
        }];

        let width = 64u32;
        let height = 64u32;
        let eye = Vec3::new(0.0, 0.0, 8.0);
        let mut cam = crate::PerspectiveCamera3D::new(eye, 50.0, 1.0);
        cam.near = 0.2;
        cam.far = 100.0;
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let view_proj = cam.view_projection_matrix();
        let raster_cfg = SwRasterConfig {
            max_sw_raster_extent_px: 100.0,
            ..SwRasterConfig::default()
        };
        let shade_cfg = CompressedVisBufShadeConfig {
            camera_pos: eye,
            ..CompressedVisBufShadeConfig::default()
        };
        let pipeline = HardwareCompressedVisBufPipeline::new(device);

        let full_out = pipeline
            .execute(
                device,
                queue,
                width,
                height,
                view_proj,
                &raster_cfg,
                &shade_cfg,
                &pool,
                &[GpuCompressedClusterWorkItem::new(0, c_patch as u32)
                    .with_software_omm(SoftwareOmm64::all_opaque())],
                &instances,
                &[],
            )
            .expect("full opaque SoftwareOmm64 execute");

        // Half-masked OMM (every odd micro-triangle transparent)
        let half_omm = SoftwareOmm64::from_u64(0x5555_5555_5555_5555);
        let half_out =
            pipeline
                .execute(
                    device,
                    queue,
                    width,
                    height,
                    view_proj,
                    &raster_cfg,
                    &shade_cfg,
                    &pool,
                    &[GpuCompressedClusterWorkItem::new(0, c_patch as u32)
                        .with_software_omm(half_omm)],
                    &instances,
                    &[],
                )
                .expect("half masked SoftwareOmm64 execute");

        let empty_out = pipeline
            .execute(
                device,
                queue,
                width,
                height,
                view_proj,
                &raster_cfg,
                &shade_cfg,
                &pool,
                &[GpuCompressedClusterWorkItem::new(0, c_patch as u32)
                    .with_software_omm(SoftwareOmm64::all_transparent())],
                &instances,
                &[],
            )
            .expect("all transparent SoftwareOmm64 execute");

        assert!(full_out.covered_pixel_count() > 200);
        assert!(
            half_out.covered_pixel_count() < full_out.covered_pixel_count(),
            "SoftwareOmm64 must pre-reject transparent micro-triangles: full={}, half={}",
            full_out.covered_pixel_count(),
            half_out.covered_pixel_count()
        );
        assert_eq!(empty_out.covered_pixel_count(), 0);
    }

    fn read_texture_rgba8(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let bytes_per_row = width * 4;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_compressed_test_composite_staging"),
            size: (bytes_per_row as u64) * (height as u64),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_compressed_test_composite_readback"),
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
        read_staging_bytes(device, &staging).expect("composite staging readback")
    }

    #[test]
    fn compressed_visbuf_gpu_resident_texture_output_matches_execute_and_composites() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            eprintln!("skipping GPU-resident texture test: no hardware wgpu adapter available");
            return;
        };

        let mut pool = PackedClusterPool::new();
        let c_patch = build_patch_cluster(
            &mut pool,
            8,
            8,
            3.4,
            3.4,
            false,
            ClusterVertexProfile::Full12B,
        );
        let c_floor = build_patch_cluster(
            &mut pool,
            8,
            8,
            8.0,
            8.0,
            true,
            ClusterVertexProfile::Full12B,
        );
        let instances = vec![
            GpuVisBufInstance {
                model: Mat4::from_translation(Vec3::new(0.0, 1.8, 0.0)).to_cols_array_2d(),
                albedo_roughness: [0.30, 0.42, 0.20, 0.70],
                emissive_metallic: [0.0; 4],
                material_params: [0, MAT_DEFAULT, 0, 0],
            },
            GpuVisBufInstance {
                model: Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0)).to_cols_array_2d(),
                albedo_roughness: [0.25, 0.25, 0.28, 0.80],
                emissive_metallic: [0.0; 4],
                material_params: [0, MAT_CONCRETE_SIDEWALK, 0, 0],
            },
        ];
        let work_items = vec![
            GpuCompressedClusterWorkItem::new(0, c_patch as u32),
            GpuCompressedClusterWorkItem::new(1, c_floor as u32),
        ];

        // width * 4 must be 256-byte row aligned: 192 * 4 = 768.
        let width = 192u32;
        let height = 128u32;
        let eye = Vec3::new(0.0, 2.4, 7.0);
        let mut cam = crate::PerspectiveCamera3D::new(eye, 50.0, width as f32 / height as f32);
        cam.near = 0.2;
        cam.far = 100.0;
        cam.look_at(Vec3::new(0.0, 1.2, 0.0), Vec3::Y);
        let view_proj = cam.view_projection_matrix();
        let raster_cfg = SwRasterConfig {
            max_sw_raster_extent_px: 120.0,
            ..SwRasterConfig::default()
        };
        let shade_cfg = CompressedVisBufShadeConfig {
            camera_pos: eye,
            ..CompressedVisBufShadeConfig::default()
        };
        let lights = vec![GpuCityLight::new(
            [-1.5, 2.8, 1.5],
            7.0,
            [1.0, 0.8, 0.5],
            14.0,
        )];

        // Existing CPU-vector path: the value oracle for this equivalence check.
        let legacy = HardwareCompressedVisBufPipeline::new(device)
            .execute(
                device,
                queue,
                width,
                height,
                view_proj,
                &raster_cfg,
                &shade_cfg,
                &pool,
                &work_items,
                &instances,
                &lights,
            )
            .expect("legacy CPU-vector compressed visbuf execute");
        assert!(
            legacy.covered_pixel_count() > 200,
            "expected a non-trivial covered frame, got {}",
            legacy.covered_pixel_count()
        );

        let renderer = HardwareCompressedVisBufRenderer::new(
            device,
            width,
            height,
            &pool,
            &work_items,
            &instances,
        )
        .expect("persistent GPU-resident compressed visbuf renderer");
        assert_eq!(renderer.work_item_count(), 2);
        let counts = renderer.dispatch_counts();
        assert_eq!(counts.raster_workgroups, [2, 1, 1]);
        assert_eq!(counts.clear_workgroups, [384, 1, 1]);
        assert_eq!(counts.shade_workgroups, [24, 16, 1]);
        assert_eq!(counts.composite_vertices, 3);

        // GPU-only draw: no staging buffers, no map_async, no CPU geometry readback.
        renderer.render(device, queue, view_proj, &raster_cfg, &shade_cfg, &lights);
        let first = renderer
            .read_back_frame(device, queue)
            .expect("verification readback of GPU-resident frame");
        assert_eq!(
            first.rgba8, legacy.rgba8,
            "texture path rgba8 differs from execute()"
        );
        assert_eq!(
            first.depth_bits, legacy.depth_bits,
            "depth differs from execute()"
        );
        assert_eq!(
            first.payloads, legacy.payloads,
            "payload differs from execute()"
        );
        assert_eq!(first.routing_counters, legacy.routing_counters);
        assert_eq!(first.hw_cluster_queue, legacy.hw_cluster_queue);

        // Second render on the same persistent resources must be bit-identical for a static scene.
        renderer.render(device, queue, view_proj, &raster_cfg, &shade_cfg, &lights);
        let second = renderer
            .read_back_frame(device, queue)
            .expect("second verification readback");
        assert_eq!(second.rgba8, first.rgba8);
        assert_eq!(
            second.routing_counters, first.routing_counters,
            "per-frame routing counters must not accumulate on the persistent buffer"
        );

        // Composite the resolved texture into an explicit non-sRGB view and read that view back.
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nanite_compressed_test_composite_target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        renderer.render_and_composite(
            device,
            queue,
            &target_view,
            view_proj,
            &raster_cfg,
            &shade_cfg,
            &lights,
        );
        let composited = read_texture_rgba8(device, queue, &target, width, height);
        let expected = renderer
            .read_back_frame(device, queue)
            .expect("post-composite verification readback")
            .to_rgba8_bytes();
        assert_eq!(
            composited, expected,
            "composited view must equal the visibility output texture"
        );
        println!(
            "[GPU-resident visbuf texture] {width}x{height} covered={} px dispatch={:?}",
            first.covered_pixel_count(),
            counts
        );
    }

    /// G3n: a renderer built with `new_gpu_driven` owns only a zeroed capacity work-item buffer
    /// and reads the hierarchy culler's visible records/state on the GPU. The produce pass writes
    /// the work items + the indirect raster dispatch args; the frame must equal the CPU-uploaded
    /// oracle built from the same selection.
    #[test]
    fn compressed_visbuf_gpu_driven_selection_produces_work_items_and_matches_oracle() {
        use crate::nanite_cluster_gpu::GpuVisibleClusterDraw;

        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            eprintln!("skipping GPU-driven visbuf test: no hardware wgpu adapter available");
            return;
        };

        let mut pool = PackedClusterPool::new();
        let c_patch = build_patch_cluster(
            &mut pool,
            8,
            8,
            3.4,
            3.4,
            false,
            ClusterVertexProfile::Full12B,
        );
        let c_floor = build_patch_cluster(
            &mut pool,
            8,
            8,
            8.0,
            8.0,
            true,
            ClusterVertexProfile::Full12B,
        );
        let instances = vec![
            GpuVisBufInstance {
                model: Mat4::from_translation(Vec3::new(0.0, 1.8, 0.0)).to_cols_array_2d(),
                albedo_roughness: [0.30, 0.42, 0.20, 0.70],
                emissive_metallic: [0.0; 4],
                material_params: [0, MAT_DEFAULT, 0, 0],
            },
            GpuVisBufInstance {
                model: Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0)).to_cols_array_2d(),
                albedo_roughness: [0.25, 0.25, 0.28, 0.80],
                emissive_metallic: [0.0; 4],
                material_params: [0, MAT_CONCRETE_SIDEWALK, 0, 0],
            },
        ];
        let width = 192u32;
        let height = 128u32;
        let eye = Vec3::new(0.0, 2.4, 7.0);
        let mut cam = crate::PerspectiveCamera3D::new(eye, 50.0, width as f32 / height as f32);
        cam.near = 0.2;
        cam.far = 100.0;
        cam.look_at(Vec3::new(0.0, 1.2, 0.0), Vec3::Y);
        let view_proj = cam.view_projection_matrix();
        let raster_cfg = SwRasterConfig {
            max_sw_raster_extent_px: 120.0,
            ..SwRasterConfig::default()
        };
        let shade_cfg = CompressedVisBufShadeConfig {
            camera_pos: eye,
            ..CompressedVisBufShadeConfig::default()
        };
        let lights = vec![GpuCityLight::new(
            [-1.5, 2.8, 1.5],
            7.0,
            [1.0, 0.8, 0.5],
            14.0,
        )];

        // Stand-in for the hierarchy culler's GPU output buffers: the same
        // `GpuVisibleClusterDraw` record array and atomic state (`word 0 = selected count`).
        let draws = vec![
            GpuVisibleClusterDraw {
                instance_index: 0,
                cluster_index: c_patch as u32,
                lod_level: 0,
                first_index: 0,
                index_count: pool.headers[c_patch].triangle_count() as u32 * 3,
                base_vertex: 0,
                draw_flags: 0,
                reserved: 0,
            },
            GpuVisibleClusterDraw {
                instance_index: 1,
                cluster_index: c_floor as u32,
                lod_level: 0,
                first_index: 0,
                index_count: pool.headers[c_floor].triangle_count() as u32 * 3,
                base_vertex: 0,
                draw_flags: 0,
                reserved: 0,
            },
        ];
        let capacity = 4u32;
        let visible_draws_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_visible_draws"),
            contents: bytemuck::cast_slice(&draws),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let cull_state_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_cull_state"),
            contents: bytemuck::cast_slice(&[2u32, 0u32]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let gpu_renderer = HardwareCompressedVisBufRenderer::new_gpu_driven(
            device,
            width,
            height,
            &pool,
            &instances,
            GpuHierarchyVisBufSource {
                visible_draws: &visible_draws_buf,
                cull_state: &cull_state_buf,
                max_selected_draws: capacity,
            },
        )
        .expect("GPU-driven compressed visbuf renderer");
        assert!(gpu_renderer.is_gpu_driven());
        assert_eq!(gpu_renderer.work_item_count(), capacity);
        assert!(gpu_renderer.dispatch_counts().raster_indirect);

        let expected_items = vec![
            GpuCompressedClusterWorkItem::new(0, c_patch as u32),
            GpuCompressedClusterWorkItem::new(1, c_floor as u32),
        ];
        let oracle = HardwareCompressedVisBufRenderer::new(
            device,
            width,
            height,
            &pool,
            &expected_items,
            &instances,
        )
        .expect("CPU-uploaded oracle renderer");
        oracle.render(device, queue, view_proj, &raster_cfg, &shade_cfg, &lights);
        let oracle_frame = oracle
            .read_back_frame(device, queue)
            .expect("oracle frame readback");
        assert!(oracle_frame.covered_pixel_count() > 200);

        // No CPU selection was uploaded: before the first GPU frame the capacity buffer is zero.
        let before = gpu_renderer
            .read_back_gpu_driven_work_items(device, queue)
            .expect("initial GPU-driven work-item readback");
        assert_eq!(before.produced_count, 0);
        assert!(
            before
                .work_items
                .iter()
                .all(|w| *w == GpuCompressedClusterWorkItem::default()),
            "the GPU-driven work-item buffer must start zeroed (no CPU selection upload)"
        );

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test_gpu_driven_frame_encoder"),
        });
        gpu_renderer
            .encode_gpu_driven_frame(
                queue,
                &mut encoder,
                view_proj,
                &raster_cfg,
                &shade_cfg,
                &lights,
            )
            .expect("encode GPU-driven frame");
        queue.submit(Some(encoder.finish()));

        let produced = gpu_renderer
            .read_back_gpu_driven_work_items(device, queue)
            .expect("GPU-driven work-item readback");
        assert_eq!(produced.produced_count, 2);
        assert_eq!(produced.selected_count, 2);
        assert_eq!(produced.overflow, 0);
        assert_eq!(produced.raster_dispatch, [2, 1, 1]);
        assert_eq!(&produced.work_items[..2], &expected_items[..]);
        assert!(
            produced.work_items[2..]
                .iter()
                .all(|w| *w == GpuCompressedClusterWorkItem::default()),
            "work items beyond the GPU-selected count must stay zero"
        );

        let gpu_frame = gpu_renderer
            .read_back_frame(device, queue)
            .expect("GPU-driven frame readback");
        assert_eq!(gpu_frame.depth_bits, oracle_frame.depth_bits);
        assert_eq!(gpu_frame.payloads, oracle_frame.payloads);
        assert_eq!(gpu_frame.work_item_indices, oracle_frame.work_item_indices);
        assert_eq!(gpu_frame.rgba8, oracle_frame.rgba8);
        assert_eq!(gpu_frame.routing_counters, oracle_frame.routing_counters);
        println!(
            "[GPU-driven visbuf] covered={} px produced={} dispatch={:?}",
            gpu_frame.covered_pixel_count(),
            produced.produced_count,
            produced.raster_dispatch
        );

        // Empty GPU selection: the produce pass must still write `[0, 1, 1]` indirect args and the
        // indirect raster dispatch must leave the frame entirely background.
        queue.write_buffer(&cull_state_buf, 0, bytemuck::cast_slice(&[0u32, 0u32]));
        let mut empty_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test_gpu_driven_empty_selection_encoder"),
        });
        gpu_renderer
            .encode_gpu_driven_frame(
                queue,
                &mut empty_encoder,
                view_proj,
                &raster_cfg,
                &shade_cfg,
                &lights,
            )
            .expect("encode GPU-driven empty-selection frame");
        queue.submit(Some(empty_encoder.finish()));
        let empty_produced = gpu_renderer
            .read_back_gpu_driven_work_items(device, queue)
            .expect("empty-selection work-item readback");
        assert_eq!(empty_produced.selected_count, 0);
        assert_eq!(empty_produced.produced_count, 0);
        assert_eq!(empty_produced.raster_dispatch, [0, 1, 1]);
        let empty_frame = gpu_renderer
            .read_back_frame(device, queue)
            .expect("empty-selection frame readback");
        assert_eq!(empty_frame.covered_pixel_count(), 0);
        assert!(
            empty_frame
                .work_item_indices
                .iter()
                .all(|&index| index == u32::MAX),
            "zero GPU selection must dispatch zero raster workgroups and leave the frame background"
        );
    }

    /// G3f work-item-cap slice: a 64 × 48 = 3,072-item cut is above the legacy 2,048 legacy
    /// payload width and must still dispatch (`[3072, 1, 1]`) and render through both the
    /// persistent renderer and the one-shot `execute()` path, with the depth-resolved
    /// `work_item_indices` buffer naming the right grid cell for every covered pixel.
    #[test]
    fn compressed_visbuf_work_items_above_legacy_2048_cap_render_and_resolve() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            eprintln!("skipping >2048 work-item test: no hardware wgpu adapter available");
            return;
        };

        const COLS: usize = 64;
        const ROWS: usize = 48;
        const ITEMS: usize = COLS * ROWS; // 3,072
        assert!(ITEMS > MAX_COMPRESSED_WORK_ITEMS);
        const WIDTH: u32 = 512;
        const HEIGHT: u32 = 288;
        const HALF_H: f32 = 9.0;
        let aspect = WIDTH as f32 / HEIGHT as f32;
        let half_w = HALF_H * aspect;
        let fov_deg = 50.0_f32;
        let camera_z = HALF_H / (fov_deg.to_radians() * 0.5).tan();
        let cell_w = 2.0 * half_w / COLS as f32;
        let cell_h = 2.0 * HALF_H / ROWS as f32;

        let mut pool = PackedClusterPool::new();
        for row in 0..ROWS {
            let y_top = HALF_H - row as f32 * cell_h;
            let y_bot = y_top - cell_h;
            for col in 0..COLS {
                let x_left = -half_w + col as f32 * cell_w;
                let x_right = x_left + cell_w;
                let verts = [
                    GpuVisBufVertex::new([x_left, y_bot, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
                    GpuVisBufVertex::new([x_right, y_bot, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
                    GpuVisBufVertex::new([x_right, y_top, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0]),
                    GpuVisBufVertex::new([x_left, y_top, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]),
                ];
                pool.push_cluster(
                    &verts,
                    &[[0u8, 1, 2], [0, 2, 3]],
                    ClusterEncodeOptions {
                        profile: ClusterVertexProfile::Full12B,
                        global_grid_snap: None,
                    },
                )
                .expect("tiny grid quad must pack cleanly");
            }
        }
        let instances = vec![GpuVisBufInstance {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            albedo_roughness: [0.42, 0.36, 0.30, 0.78],
            emissive_metallic: [0.0; 4],
            material_params: [0, MAT_DEFAULT, 0, 0],
        }];
        let work_items: Vec<GpuCompressedClusterWorkItem> = (0..ITEMS)
            .map(|i| GpuCompressedClusterWorkItem::new(0, i as u32))
            .collect();

        let mut cam = crate::PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, camera_z), fov_deg, aspect);
        cam.near = 0.1;
        cam.far = 100.0;
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let view_proj = cam.view_projection_matrix();
        let raster_cfg = SwRasterConfig {
            max_sw_raster_extent_px: 80.0,
            ..SwRasterConfig::default()
        };
        let shade_cfg = CompressedVisBufShadeConfig {
            camera_pos: Vec3::new(0.0, 0.0, camera_z),
            ..CompressedVisBufShadeConfig::default()
        };

        let renderer = HardwareCompressedVisBufRenderer::new(
            device,
            WIDTH,
            HEIGHT,
            &pool,
            &work_items,
            &instances,
        )
        .expect(">2048-item renderer must build (cap is gone)");
        assert_eq!(renderer.work_item_count() as usize, ITEMS);
        assert_eq!(renderer.dispatch_counts().raster_workgroups, [ITEMS as u32, 1, 1]);

        renderer.render(device, queue, view_proj, &raster_cfg, &shade_cfg, &[]);
        let snap = renderer
            .read_back_frame(device, queue)
            .expect("verification readback of >2048 frame");
        let covered = snap.covered_pixel_count();
        let total = (WIDTH * HEIGHT) as usize;
        assert!(
            covered * 4 > total * 3,
            "expected the grid to cover most of the viewport, got {covered}/{total}"
        );
        let mut ge_2048 = 0usize;
        let mut invalid = 0usize;
        let mut mismatches = 0usize;
        for i in 0..total {
            if snap.depth_bits[i] == 0 {
                assert_eq!(snap.work_item_indices[i], u32::MAX);
                continue;
            }
            let wi = snap.work_item_indices[i] as usize;
            if wi >= ITEMS {
                invalid += 1;
                continue;
            }
            if wi >= MAX_COMPRESSED_WORK_ITEMS {
                ge_2048 += 1;
            }
            let x = i % WIDTH as usize;
            let y = i / WIDTH as usize;
            let col = ((2 * x + 1) * COLS) / (2 * WIDTH as usize);
            let row = ((2 * y + 1) * ROWS) / (2 * HEIGHT as usize);
            if wi != row * COLS + col {
                mismatches += 1;
            }
            // The legacy payload field still aliases by 2,048 items; the separate index buffer
            // is the authoritative (global) work-item index.
            let (instance_id, meshlet_slot, _prim) =
                crate::gpu_visbuf_3dgs_sr::unpack_visbuf_payload(snap.payloads[i]);
            assert_eq!(instance_id, 0);
            assert_eq!((meshlet_slot >> 1) as usize, wi & 0x7FF);
        }
        assert_eq!(invalid, 0, "every covered pixel must resolve to an in-range work item");
        assert_eq!(mismatches, 0, "work_item_indices must name the pixel's own grid cell");
        assert!(
            ge_2048 > 0,
            "expected covered pixels owned by work items >= 2048"
        );
        assert_eq!(snap.routing_counters.sw_clusters_count as usize, ITEMS);
        assert_eq!(snap.routing_counters.hw_clusters_count, 0);
        assert_eq!(snap.routing_counters.sw_triangles_count as usize, ITEMS * 2);

        // Persistent renderer is deterministic including the new index buffer.
        renderer.render(device, queue, view_proj, &raster_cfg, &shade_cfg, &[]);
        let snap_b = renderer.read_back_frame(device, queue).expect("second snapshot");
        assert_eq!(snap_b.rgba8, snap.rgba8);
        assert_eq!(snap_b.depth_bits, snap.depth_bits);
        assert_eq!(snap_b.payloads, snap.payloads);
        assert_eq!(snap_b.work_item_indices, snap.work_item_indices);

        // One-shot pipeline path supports the same caller-sized list and agrees bit-for-bit.
        let exec = HardwareCompressedVisBufPipeline::new(device)
            .execute(
                device,
                queue,
                WIDTH,
                HEIGHT,
                view_proj,
                &raster_cfg,
                &shade_cfg,
                &pool,
                &work_items,
                &instances,
                &[],
            )
            .expect("execute() must accept a >2048-item work list");
        assert_eq!(exec.rgba8, snap.rgba8);
        assert_eq!(exec.depth_bits, snap.depth_bits);
        assert_eq!(exec.payloads, snap.payloads);
        assert_eq!(exec.work_item_indices, snap.work_item_indices);
        println!(
            "[>2048 visbuf work items] {ITEMS} items, {covered}/{total} covered, {ge_2048} px from work items >= 2048"
        );
    }

    fn push_raw_cluster(
        pool: &mut PackedClusterPool,
        vertices: &[([f32; 3], [f32; 3])],
        tris: &[[u8; 3]],
    ) -> usize {
        let verts: Vec<GpuVisBufVertex> = vertices
            .iter()
            .map(|(p, n)| GpuVisBufVertex::new(*p, *n, [0.5, 0.5]))
            .collect();
        pool.push_cluster(
            &verts,
            tris,
            ClusterEncodeOptions {
                profile: ClusterVertexProfile::Full12B,
                global_grid_snap: None,
            },
        )
        .expect("raw cluster must encode")
    }

    #[test]
    fn compressed_visbuf_hw_queue_fallback_rasterizes_mode2_clusters() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            eprintln!("skipping hw-queue fallback test: no hardware wgpu adapter");
            return;
        };
        let width = 256u32;
        let height = 192u32;
        let eye = Vec3::new(0.0, 0.0, 4.0);
        let mut cam = crate::PerspectiveCamera3D::new(eye, 55.0, width as f32 / height as f32);
        cam.near = 0.1;
        cam.far = 100.0;
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let view_proj = cam.view_projection_matrix();

        let mut pool = PackedClusterPool::new();
        // Left half: a very large quad -> both triangles exceed the 64 px SW extent limit.
        let large = push_raw_cluster(
            &mut pool,
            &[
                ([-4.0, -3.0, -1.0], [0.0, 0.0, 1.0]),
                ([0.0, -3.0, -1.0], [0.0, 0.0, 1.0]),
                ([0.0, 3.0, -1.0], [0.0, 0.0, 1.0]),
                ([-4.0, 3.0, -1.0], [0.0, 0.0, 1.0]),
            ],
            &[[0, 1, 2], [0, 2, 3]],
        );
        // Small control quad: stays on the SW compute path.
        let small = push_raw_cluster(
            &mut pool,
            &[
                ([0.7, -1.1, -1.0], [0.0, 0.0, 1.0]),
                ([1.5, -1.1, -1.0], [0.0, 0.0, 1.0]),
                ([1.5, -0.3, -1.0], [0.0, 0.0, 1.0]),
                ([0.7, -0.3, -1.0], [0.0, 0.0, 1.0]),
            ],
            &[[0, 1, 2], [0, 2, 3]],
        );
        // Right half: one vertex behind the camera -> near-plane crossing mode 2.
        let near = push_raw_cluster(
            &mut pool,
            &[
                ([0.05, -1.5, 2.0], [0.0, 0.0, 1.0]),
                ([2.6, -1.5, 2.0], [0.0, 0.0, 1.0]),
                ([1.3, 1.5, 4.6], [0.0, 0.0, 1.0]),
            ],
            &[[0, 1, 2]],
        );
        let work_items = vec![
            GpuCompressedClusterWorkItem::new(0, large as u32),
            GpuCompressedClusterWorkItem::new(0, small as u32),
            GpuCompressedClusterWorkItem::new(0, near as u32),
        ];
        let instances = vec![GpuVisBufInstance::default()];
        let raster_cfg = SwRasterConfig::default();
        let shade_cfg = CompressedVisBufShadeConfig {
            camera_pos: eye,
            ..Default::default()
        };
        let out = HardwareCompressedVisBufPipeline::new(device)
            .execute(
                device,
                queue,
                width,
                height,
                view_proj,
                &raster_cfg,
                &shade_cfg,
                &pool,
                &work_items,
                &instances,
                &[],
            )
            .expect("hw queue fallback execution");

        println!("routing: {:?}", out.routing_counters);
        println!(
            "queue: {:?} args {:?} dispatch {:?}",
            out.hw_cluster_queue, out.hw_indirect_args, out.hw_fallback_dispatch
        );
        println!("hw counters: {:?}", out.hw_queue_counters);
        println!(
            "covered {} / {}",
            out.covered_pixel_count(),
            (width * height) as usize
        );

        let mut hw_pixels = 0usize;
        let mut sw_pixels = 0usize;
        for (i, &d) in out.depth_bits.iter().enumerate() {
            if d == 0 {
                continue;
            }
            if out.hw_cluster_queue.contains(&out.work_item_indices[i]) {
                hw_pixels += 1;
            } else {
                sw_pixels += 1;
            }
        }
        println!("hw_pixels={hw_pixels} sw_pixels={sw_pixels}");

        assert!(out.routing_counters.hw_clusters_count >= 2);
        assert_eq!(out.hw_queue_counters.clusters_consumed as usize, out.hw_cluster_queue.len());
        assert_eq!(out.hw_fallback_dispatch, [out.hw_cluster_queue.len() as u32, 1, 1]);
        assert!(hw_pixels > 0, "mode-2 fallback produced no pixels");
        assert!(out.hw_queue_counters.pixels_written > 0);
    }

    #[test]
    fn compressed_visbuf_hw_render_pass_rasterizes_mode2_clusters() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            eprintln!("skipping hw render pass test: no hardware wgpu adapter");
            return;
        };
        let width = 256u32;
        let height = 192u32;
        let eye = Vec3::new(0.0, 0.0, 4.0);
        let mut cam = crate::PerspectiveCamera3D::new(eye, 55.0, width as f32 / height as f32);
        cam.near = 0.1;
        cam.far = 100.0;
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let view_proj = cam.view_projection_matrix();

        let mut pool = PackedClusterPool::new();
        let large = push_raw_cluster(
            &mut pool,
            &[
                ([-4.0, -3.0, -1.0], [0.0, 0.0, 1.0]),
                ([0.0, -3.0, -1.0], [0.0, 0.0, 1.0]),
                ([0.0, 3.0, -1.0], [0.0, 0.0, 1.0]),
                ([-4.0, 3.0, -1.0], [0.0, 0.0, 1.0]),
            ],
            &[[0, 1, 2], [0, 2, 3]],
        );
        let small = push_raw_cluster(
            &mut pool,
            &[
                ([0.7, -1.1, -1.0], [0.0, 0.0, 1.0]),
                ([1.5, -1.1, -1.0], [0.0, 0.0, 1.0]),
                ([1.5, -0.3, -1.0], [0.0, 0.0, 1.0]),
                ([0.7, -0.3, -1.0], [0.0, 0.0, 1.0]),
            ],
            &[[0, 1, 2], [0, 2, 3]],
        );
        let near = push_raw_cluster(
            &mut pool,
            &[
                ([0.05, -1.5, 2.0], [0.0, 0.0, 1.0]),
                ([2.6, -1.5, 2.0], [0.0, 0.0, 1.0]),
                ([1.3, 1.5, 4.6], [0.0, 0.0, 1.0]),
            ],
            &[[0, 1, 2]],
        );
        let work_items = vec![
            GpuCompressedClusterWorkItem::new(0, large as u32),
            GpuCompressedClusterWorkItem::new(0, small as u32),
            GpuCompressedClusterWorkItem::new(0, near as u32),
        ];
        let instances = vec![GpuVisBufInstance::default()];
        let raster_cfg = SwRasterConfig::default();
        let shade_cfg = CompressedVisBufShadeConfig {
            camera_pos: eye,
            ..Default::default()
        };
        let pipeline = HardwareCompressedVisBufPipeline::new(device);
        let fallback = pipeline
            .execute(
                device,
                queue,
                width,
                height,
                view_proj,
                &raster_cfg,
                &shade_cfg,
                &pool,
                &work_items,
                &instances,
                &[],
            )
            .expect("hw fallback execution");
        let hw = pipeline
            .execute_with_hw_consumer(
                device,
                queue,
                width,
                height,
                view_proj,
                &raster_cfg,
                &shade_cfg,
                &pool,
                &work_items,
                &instances,
                &[],
                HwQueueConsumerMode::RenderPass,
            )
            .expect("hw render pass execution");
        println!("render pass: routing {:?} counters {:?}", hw.routing_counters, hw.hw_queue_counters);
        println!(
            "fallback: covered {} hw {} | render pass: covered {} hw {}",
            fallback.covered_pixel_count(),
            fallback.hw_queue_counters.pixels_written,
            hw.covered_pixel_count(),
            hw.hw_queue_counters.pixels_written,
        );

        assert_eq!(hw.hw_consumer, HwQueueConsumerMode::RenderPass);
        assert_eq!(fallback.hw_consumer, HwQueueConsumerMode::ComputeFallback);
        assert_eq!(hw.hw_cluster_queue, fallback.hw_cluster_queue);
        assert_eq!(hw.routing_counters, fallback.routing_counters);
        assert_eq!(hw.hw_indirect_args, fallback.hw_indirect_args);
        assert_eq!(
            hw.hw_queue_counters.clusters_consumed as usize,
            hw.hw_cluster_queue.len()
        );
        assert_eq!(
            hw.hw_queue_counters.triangles_considered,
            hw.routing_counters.hw_triangles_count
        );
        assert!(hw.hw_queue_counters.pixels_written > 0);
        assert!(hw.covered_pixel_count() > 0);

        // The RenderPass consumer must cover the same mode-2 clusters as the ray-cast fallback
        // (tiny edge-policy differences are allowed, not a different set of triangles).
        let total = (width * height) as usize;
        let mut both = 0usize;
        let mut only_hw = 0usize;
        let mut only_fallback = 0usize;
        let mut payload_equal = 0usize;
        let mut payload_diff = 0usize;
        let mut work_item_diff = 0usize;
        let mut depth_abs_sum = 0.0f64;
        let mut depth_max = 0.0f32;
        for i in 0..total {
            let hw_cov = hw.depth_bits[i] != 0;
            let fb_cov = fallback.depth_bits[i] != 0;
            match (hw_cov, fb_cov) {
                (true, true) => {
                    both += 1;
                    if hw.payloads[i] == fallback.payloads[i] {
                        payload_equal += 1;
                    } else {
                        payload_diff += 1;
                    }
                    if hw.work_item_indices[i] != fallback.work_item_indices[i] {
                        work_item_diff += 1;
                    }
                    let d = (f32::from_bits(hw.depth_bits[i]) - f32::from_bits(fallback.depth_bits[i])).abs();
                    depth_abs_sum += d as f64;
                    depth_max = depth_max.max(d);
                }
                (true, false) => only_hw += 1,
                (false, true) => only_fallback += 1,
                _ => {}
            }
        }
        let union = both + only_hw + only_fallback;
        let iou = both as f64 / union.max(1) as f64;
        let depth_mean = depth_abs_sum / both.max(1) as f64;
        println!(
            "hw render pass vs compute fallback: both {both} only_hw {only_hw} only_fb {only_fallback} IoU {iou:.6} depth_mean {depth_mean:.3e} payload_equal {payload_equal}/{both}"
        );
        assert!(
            iou > 0.999,
            "RenderPass vs compute-fallback mask IoU {iou} too low (both {both}, only_hw {only_hw}, only_fallback {only_fallback})"
        );
        assert!(
            depth_mean < 1.0e-4,
            "RenderPass vs compute-fallback depth mean abs {depth_mean} too high"
        );
        assert_eq!(
            payload_diff, 0,
            "RenderPass and compute fallback disagree on VisBuffer payloads"
        );
        assert_eq!(
            work_item_diff, 0,
            "RenderPass and compute fallback disagree on the covered pixels' work-item index"
        );
    }

    #[test]
    fn compressed_visbuf_pipelines_validate_under_webgpu_default_8_storage_limit() {
        // Static WGSL storage-binding budget check: every compressed VisBuf module must stay
        // within WebGPU's core limit (`max_storage_buffers_per_shader_stage == 8`).
        let count_storage_decls = |wgsl: &str| wgsl.matches("var<storage").count();
        assert_eq!(
            count_storage_decls(COMPRESSED_SW_RASTER_WGSL),
            8,
            "COMPRESSED_SW_RASTER_WGSL must stay <= 8 storage buffers"
        );
        assert_eq!(
            count_storage_decls(COMPRESSED_VISBUF_SHADE_WGSL),
            7,
            "COMPRESSED_VISBUF_SHADE_WGSL must stay <= 8 storage buffers"
        );
        assert!(
            count_storage_decls(NANITE_VISBUF_WORK_ITEM_PRODUCE_WGSL) <= 8,
            "NANITE_VISBUF_WORK_ITEM_PRODUCE_WGSL must stay <= 8 storage buffers"
        );
        // The G3p RenderPass vertex stage uses 5 read-only buffers in group(0) + 1 read-only
        // `hw_queue` in group(1) = 6 <= 8; the merge compute pass uses the 8-storage `raster_bgl`
        // + 3 sampled/loadable `texture_2d<u32>` bindings (0 storage buffers) = 8 <= 8.
        assert_eq!(
            count_storage_decls(COMPRESSED_HW_RENDER_PASS_WGSL),
            1,
            "COMPRESSED_HW_RENDER_PASS_WGSL should only add the single read-only hw_queue storage binding"
        );

        // Live GPU validation on a strict `wgpu::Limits::default()` device where
        // `max_storage_buffers_per_shader_stage == 8` (no native limit elevation).
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })) else {
            return;
        };
        let strict_limits = wgpu::Limits::default();
        assert_eq!(
            strict_limits.max_storage_buffers_per_shader_stage, 8,
            "WebGPU core default limit must be 8 storage buffers per shader stage"
        );
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("nanite_compressed_visbuf_strict_webgpu_limits"),
            required_features: wgpu::Features::empty(),
            required_limits: strict_limits,
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .expect("strict wgpu::Limits::default() device creation should succeed");
        assert_eq!(device.limits().max_storage_buffers_per_shader_stage, 8);

        // Build a minimal compressed cluster scene with both a small SW quad and a large HW quad
        // so SW raster, HW compute fallback, HW RenderPass + merge, and shade all execute.
        let width = 128u32;
        let height = 128u32;
        let eye = Vec3::new(0.0, 0.0, 4.0);
        let mut cam = crate::PerspectiveCamera3D::new(eye, 55.0, width as f32 / height as f32);
        cam.near = 0.1;
        cam.far = 100.0;
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let view_proj = cam.view_projection_matrix();

        let mut pool = PackedClusterPool::new();
        let large_id = push_raw_cluster(
            &mut pool,
            &[
                ([-3.5, -2.5, -1.0], [0.0, 0.0, 1.0]),
                ([0.0, -2.5, -1.0], [0.0, 0.0, 1.0]),
                ([0.0, 2.5, -1.0], [0.0, 0.0, 1.0]),
                ([-3.5, 2.5, -1.0], [0.0, 0.0, 1.0]),
            ],
            &[[0, 1, 2], [0, 2, 3]],
        );
        let small_id = push_raw_cluster(
            &mut pool,
            &[
                ([0.7, -0.9, -1.0], [0.0, 0.0, 1.0]),
                ([1.3, -0.9, -1.0], [0.0, 0.0, 1.0]),
                ([1.3, -0.3, -1.0], [0.0, 0.0, 1.0]),
                ([0.7, -0.3, -1.0], [0.0, 0.0, 1.0]),
            ],
            &[[0, 1, 2], [0, 2, 3]],
        );
        let work_items = vec![
            GpuCompressedClusterWorkItem::new(0, small_id as u32),
            GpuCompressedClusterWorkItem::new(0, large_id as u32),
        ];
        let instances = vec![GpuVisBufInstance::default()];
        let raster_cfg = SwRasterConfig {
            max_sw_raster_extent_px: 32.0,
            ..SwRasterConfig::default()
        };
        let shade_cfg = CompressedVisBufShadeConfig {
            camera_pos: eye,
            ..Default::default()
        };

        // 1. Validate one-shot pipeline in both ComputeFallback and RenderPass modes.
        let pipeline = HardwareCompressedVisBufPipeline::new(&device);
        let out_fb = pipeline
            .execute(
                &device,
                &queue,
                width,
                height,
                view_proj,
                &raster_cfg,
                &shade_cfg,
                &pool,
                &work_items,
                &instances,
                &[],
            )
            .expect("ComputeFallback execution under strict 8-storage limit");
        let out_rp = pipeline
            .execute_with_hw_consumer(
                &device,
                &queue,
                width,
                height,
                view_proj,
                &raster_cfg,
                &shade_cfg,
                &pool,
                &work_items,
                &instances,
                &[],
                HwQueueConsumerMode::RenderPass,
            )
            .expect("RenderPass execution under strict 8-storage limit");

        assert!(out_fb.routing_counters.hw_clusters_count >= 1);
        assert!(out_fb.routing_counters.sw_clusters_count >= 1);
        assert!(out_fb.hw_queue_counters.pixels_written > 0);
        assert!(out_rp.hw_queue_counters.pixels_written > 0);
        assert!(out_fb.depth_bits.iter().any(|&d| d != 0));
        assert!(out_rp.depth_bits.iter().any(|&d| d != 0));
        assert_eq!(out_fb.rgba8.len(), (width * height) as usize);
        assert_eq!(out_rp.rgba8.len(), (width * height) as usize);

        // 2. Validate persistent HardwareCompressedVisBufRenderer + enable_hw_render_pass.
        let mut renderer = HardwareCompressedVisBufRenderer::new(
            &device,
            width,
            height,
            &pool,
            &work_items,
            &instances,
        )
        .expect("persistent renderer creation under strict 8-storage limit");
        renderer.enable_hw_render_pass(&device);
        renderer.render(&device, &queue, view_proj, &raster_cfg, &shade_cfg, &[]);
        let rendered = renderer
            .read_back_frame(&device, &queue)
            .expect("persistent renderer readback under strict 8-storage limit");
        assert_eq!(rendered.depth_bits, out_rp.depth_bits);
        assert_eq!(rendered.payloads, out_rp.payloads);
        assert_eq!(rendered.work_item_indices, out_rp.work_item_indices);
        assert_eq!(rendered.rgba8, out_rp.rgba8);
    }
}
