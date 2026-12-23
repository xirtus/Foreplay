// SPDX-License-Identifier: MPL-2.0
//! Nanite Hybrid SW/HW Compute Rasterizer & Portable 32-Bit Atomic Visibility Buffer (`MPL-2.0`).
//!
//! Clean-room Rust + `wgpu 30` WGSL compute rasterizer inspired by Three.js PR #35191
//! (`VisibilityBufferDrawingPipeline.js`, MIT) and designed to integrate seamlessly with
//! [`crate::gpu_visbuf_3dgs_sr`] and [`crate::nanite_cluster_gpu`]:
//!
//! 1. **Workgroup-Per-Cluster Hybrid SW/HW Split (`cs_nanite_sw_raster`):**
//!    - Dispatches one `@workgroup_size(64, 1, 1)` workgroup per meshlet cluster (supporting up to
//!      `128` triangles via a uniform 2-pass stride and 2D workgroup dispatch for `> 65,535` clusters).
//!    - Evaluates optional per-corner vertex displacement / wind-sway (`GpuSwDeformParams`) prior to
//!      clip-space projection.
//!    - Performs screen-space backface culling and frustum/bounds rejection.
//!    - Atomically votes at workgroup scope (`var<workgroup> hw_cluster_flag: atomic<u32>`) to route
//!      any cluster containing a triangle that **crosses the near plane** (`clip.w <= near_eps` or
//!      `clip.z < 0.0`) OR **exceeds `max_sw_raster_extent_px`** (default `64 px`) into the hardware
//!      indirect draw queue (`hw_cluster_queue` + [`GpuHwIndirectArgs`]) without splitting clusters.
//!
//! 2. **256× Subpixel Fixed-Point Integer Edge Functions + Top-Left Fill Rule:**
//!    - Snaps screen-space corners to `SUBPIXEL_SCALE = 256` (`8`-bit fractional subpixels) matching
//!      hardware rasterizers so SW and HW clusters share watertight edges with zero cracks or
//!      double-hits.
//!
//! 3. **Portable 32-Bit Atomic Depth + Two-Pass Payload Write (Zero 64-Bit Atomics Required):**
//!    - Encodes reverse-Z (`1.0 - ndc_z`) as a positive `f32` bit-cast to `u32` so closer triangles
//!      always hold a strictly larger `u32` key (`0u` = empty background).
//!    - **Phase 0:** `atomicMax` on `screen_depth_atomic`; uncontested pixels (`prev == 0u`) write
//!      their packed `u32` payload immediately; contested winners record a tight `[written_min,
//!      written_max]` sub-box.
//!    - **Workgroup Barrier + Phase 1:** contested winners re-check `atomicMax == depth` over their
//!      tight sub-box and write the packed `gpu_visbuf_3dgs_sr`-compatible `u32` payload
//!      (`instance_id[14] | meshlet_id[12] | prim_id[6]`).
//!
//! 4. **Per-Material / Per-Object Bounding-Box Resolve Planner ([`build_material_resolve_boxes`]):**
//!    - Projects visible object AABBs (with optional deformation margin) to clamped 2D screen rects,
//!      grouping per material so material resolve passes shade only covered pixels instead of
//!      fullscreen quads per material, with automatic fullscreen fallback when box overhead exceeds
//!      the viewport.

use std::collections::BTreeMap;
use std::mem::{align_of, size_of};

use bevy_math::{Mat4, Vec2, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::gpu_visbuf_3dgs_sr::{
    GpuVisBufInstance, GpuVisBufVertex, GpuVisBufferTexel, VISBUF_CLEAR_DEPTH_BITS,
    VISBUF_CLEAR_PAYLOAD, pack_visbuf_payload,
};
use crate::{RenderHardwareError, WgpuRenderDevice};
use foreplay_core::pcg_botanical_tree::TreeWindVertexAttrib;

// ============================================================================
// Constants & Shared ABI Limits
// ============================================================================

/// Subpixel fixed-point precision matching hardware rasterizers (`256 = 1 << 8`).
pub const SW_RASTER_SUBPIXEL_SCALE: i32 = 256;

/// Half-pixel offset in subpixel coordinates (`128` = pixel center `0.5`).
pub const SW_RASTER_SUBPIXEL_HALF: i32 = SW_RASTER_SUBPIXEL_SCALE / 2;

/// Compute shader workgroup size (`64` threads per cluster workgroup).
pub const SW_RASTER_WORKGROUP_SIZE: u32 = 64;

/// Maximum triangles per cluster handled by the 2-pass `64`-thread workgroup (`64 * 2 = 128`).
pub const SW_RASTER_MAX_CLUSTER_TRIS: u32 = 128;

/// Default maximum screen-space triangle bbox extent (pixels) kept on the SW compute path.
pub const DEFAULT_MAX_SW_RASTER_EXTENT_PX: f32 = 64.0;

/// Maximum safe SW raster extent in pixels that guarantees zero signed `i32` edge overflow
/// at `256x` subpixel precision (`120 * 256 = 30_720`, `2 * 30_720^2 < i32::MAX`).
pub const MAX_SAFE_SW_RASTER_EXTENT_PX: f32 = 120.0;

/// Default clip-space `w` near-plane epsilon.
pub const DEFAULT_NEAR_CLIP_EPS: f32 = 1.0e-4;

/// WebGPU maximum workgroups per dispatch dimension.
const MAX_DISPATCH_DIM_X: u32 = 65_535;

/// Default ratio of summed object resolve box area to viewport area above which a material batch
/// falls back to a single fullscreen resolve rect.
pub const DEFAULT_FULLSCREEN_FALLBACK_RATIO: f32 = 0.85;

// ============================================================================
// GPU-Shared ABI Structs (Strictly Aligned & Verified)
// ============================================================================

/// Flag bit in `GpuSwClusterWorkItem::flags` / `GpuCompressedClusterWorkItem::cluster_flags`
/// enabling unpacked hierarchical `TreeWindVertexAttrib` pivot/order/stiffness/flutter parameters.
pub const TREE_WIND_HIERARCHICAL_FLAG: u32 = 1 << 31;

/// Pack `TreeWindVertexAttrib` `(hierarchy_order, stiffness, leaf_flutter)` into cluster flags.
#[inline]
#[must_use]
pub fn pack_tree_wind_cluster_flags(hierarchy_order: u8, stiffness: f32, leaf_flutter: f32) -> u32 {
    let order_bits = (u32::from(hierarchy_order) & 0x3) << 16;
    let stiff_q8 = ((stiffness.clamp(0.0, 1.0) * 255.0).round() as u32) << 8;
    let flutter_q8 = (leaf_flutter.clamp(0.0, 1.0) * 255.0).round() as u32;
    TREE_WIND_HIERARCHICAL_FLAG | order_bits | stiff_q8 | flutter_q8
}

/// GPU-aligned mirror of [`TreeWindVertexAttrib`] (`32` bytes, `align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuTreeWindAttrib {
    pub branch_pivot_pos: [f32; 3],
    pub hierarchy_order: u32,
    pub stiffness: f32,
    pub phase_offset: f32,
    pub leaf_flutter: f32,
    pub _pad: u32,
}

const _: () = assert!(size_of::<GpuTreeWindAttrib>() == 32);

impl From<TreeWindVertexAttrib> for GpuTreeWindAttrib {
    #[inline]
    fn from(v: TreeWindVertexAttrib) -> Self {
        Self {
            branch_pivot_pos: v.branch_pivot_pos,
            hierarchy_order: u32::from(v.hierarchy_order),
            stiffness: v.stiffness,
            phase_offset: v.phase_offset,
            leaf_flutter: v.leaf_flutter,
            _pad: 0,
        }
    }
}

/// Optional per-corner vertex displacement / wind-sway parameters (32 bytes, `align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuSwDeformParams {
    /// `xyz` = normalized wind direction, `w` = sway amplitude in meters (`0.0` disables deform).
    pub wind_dir_amp: [f32; 4],
    /// `x` = time (seconds), `y` = frequency (rad/s), `z` = height pivot `y`, `w` = enabled (`> 0.5`).
    pub time_freq_phase: [f32; 4],
}

impl GpuSwDeformParams {
    /// Disabled deformation (identity local positions).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            wind_dir_amp: [0.0, 0.0, 0.0, 0.0],
            time_freq_phase: [0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Construct an active wind-sway deformation hook.
    #[inline]
    #[must_use]
    pub fn wind_sway(
        direction: Vec3,
        amplitude: f32,
        time_sec: f32,
        frequency: f32,
        height_pivot_y: f32,
    ) -> Self {
        let dir = direction.normalize_or_zero();
        Self {
            wind_dir_amp: [dir.x, dir.y, dir.z, amplitude],
            time_freq_phase: [time_sec, frequency, height_pivot_y, 1.0],
        }
    }
}

/// 128-byte uniform block bound to `cs_clear_visbuf`, `cs_nanite_sw_raster`, and `cs_finalize_hw_args`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuSwRasterUniforms {
    /// Combined camera `projection * view` matrix (column-major).
    pub view_proj: [[f32; 4]; 4],
    /// `[viewport_width, viewport_height, max_sw_raster_extent_px, near_eps]`.
    pub viewport_params: [f32; 4],
    /// `[cluster_count, hw_queue_capacity, max_cluster_tris, dispatch_x]`.
    pub counts_flags: [u32; 4],
    /// Per-corner wind-sway / displacement parameters.
    pub deform: GpuSwDeformParams,
}

/// 32-byte per-cluster work item fed to the hybrid SW/HW compute rasterizer.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuSwClusterWorkItem {
    /// Index into `GpuVisBufInstance` array (and lower 14 bits of VisBuffer payload).
    pub instance_id: u32,
    /// Meshlet / cluster ID encoded in bits `6..18` of VisBuffer payload.
    pub meshlet_id: u32,
    /// First index in the global `u32` index buffer (`tri * 3`).
    pub first_index: u32,
    /// Number of triangles in this cluster (`1..=128`).
    pub tri_count: u32,
    /// Signed base vertex offset added to each vertex index.
    pub base_vertex: i32,
    /// Material bucket ID (for resolve planning / diagnostics).
    pub material_id: u32,
    /// Optional cluster flags (reserved for future material/LOD bits).
    pub flags: u32,
    /// Alignment padding.
    pub _pad: u32,
}

/// 16-byte hardware `DrawIndirectArgs` ABI struct for vertex-pulling hardware rasterization of
/// clusters routed out of software compute.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuHwIndirectArgs {
    /// Vertices per hardware cluster (`max_cluster_tris * 3`).
    pub vertex_count: u32,
    /// Number of clusters routed to hardware (`min(hw_clusters_count, hw_queue_capacity)`).
    pub instance_count: u32,
    /// Always `0`.
    pub first_vertex: u32,
    /// Always `0`.
    pub first_instance: u32,
}

/// 32-byte atomic routing & rasterization telemetry counters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuSwHwRoutingCounters {
    /// Clusters kept on the software compute rasterizer path.
    pub sw_clusters_count: u32,
    /// Clusters routed to the hardware indirect queue (large extent or near-plane crossing).
    pub hw_clusters_count: u32,
    /// Total triangles belonging to software-rasterized clusters.
    pub sw_triangles_count: u32,
    /// Total triangles belonging to hardware-routed clusters.
    pub hw_triangles_count: u32,
    /// Pixels that passed depth test and wrote depth in software compute.
    pub sw_pixels_written: u32,
    /// Triangles rejected by frustum, backface, zero-area, or between-pixel-centers checks.
    pub culled_triangles_count: u32,
    /// Contested pixel updates (a closer triangle beat an already-occupied pixel in Phase 0).
    pub contested_pixels_count: u32,
    /// Hardware clusters dropped because `hw_cluster_queue` capacity was exceeded.
    pub hw_queue_overflow_count: u32,
}

/// Combined 48-byte GPU routing header: `GpuHwIndirectArgs` at byte offset `0` (usable directly
/// with `RenderPass::draw_indirect`) followed by `GpuSwHwRoutingCounters` at byte offset `16`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuSwRoutingHeader {
    pub hw_indirect_args: GpuHwIndirectArgs,
    pub counters: GpuSwHwRoutingCounters,
}

const _: () = assert!(size_of::<GpuSwDeformParams>() == 32);
const _: () = assert!(align_of::<GpuSwDeformParams>() == 16);
const _: () = assert!(size_of::<GpuSwRasterUniforms>() == 128);
const _: () = assert!(align_of::<GpuSwRasterUniforms>() == 16);
const _: () = assert!(size_of::<GpuSwClusterWorkItem>() == 32);
const _: () = assert!(size_of::<GpuHwIndirectArgs>() == 16);
const _: () = assert!(size_of::<GpuSwHwRoutingCounters>() == 32);
const _: () = assert!(size_of::<GpuSwRoutingHeader>() == 48);

// ============================================================================
// Configuration & Output Types
// ============================================================================

/// Configuration for the hybrid SW/HW compute rasterizer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwRasterConfig {
    /// Maximum screen-space bounding-box extent (in pixels) rasterized in compute.
    /// Clamped to `[1.0, MAX_SAFE_SW_RASTER_EXTENT_PX]` to guarantee zero `i32` overflow.
    pub max_sw_raster_extent_px: f32,
    /// Clip-space `w` epsilon for near-plane crossing detection.
    pub near_eps: f32,
    /// Maximum triangles per cluster (`64` or `128`, clamped to `1..=128`).
    pub max_cluster_tris: u32,
    /// Optional per-corner vertex displacement / wind-sway parameters.
    pub deform: GpuSwDeformParams,
}

impl Default for SwRasterConfig {
    fn default() -> Self {
        Self {
            max_sw_raster_extent_px: DEFAULT_MAX_SW_RASTER_EXTENT_PX,
            near_eps: DEFAULT_NEAR_CLIP_EPS,
            max_cluster_tris: SW_RASTER_MAX_CLUSTER_TRIS,
            deform: GpuSwDeformParams::disabled(),
        }
    }
}

impl SwRasterConfig {
    /// Clamped SW extent threshold safe for 256× fixed-point `i32` arithmetic.
    #[inline]
    #[must_use]
    pub fn clamped_max_extent_px(&self) -> f32 {
        self.max_sw_raster_extent_px
            .clamp(1.0, MAX_SAFE_SW_RASTER_EXTENT_PX)
    }

    /// Clamped max triangles per cluster (`1..=128`).
    #[inline]
    #[must_use]
    pub fn clamped_max_cluster_tris(&self) -> u32 {
        self.max_cluster_tris.clamp(1, SW_RASTER_MAX_CLUSTER_TRIS)
    }
}

/// Output produced by [`SwRasterCpuReference`] or [`HardwareNaniteSwRasterizer`].
#[derive(Clone, Debug, PartialEq)]
pub struct SwRasterFrameOutput {
    /// Viewport width in pixels.
    pub width: u32,
    /// Viewport height in pixels.
    pub height: u32,
    /// Portable 32-bit reverse-Z depth buffer (`0u` = empty; larger `u32` = closer).
    pub depth_bits: Vec<u32>,
    /// Packed 32-bit VisBuffer payload (`instance_id[14] | meshlet_id[12] | prim_id[6]`).
    pub payloads: Vec<u32>,
    /// Atomic SW/HW routing and rasterization counters.
    pub counters: GpuSwHwRoutingCounters,
    /// Indices into the input `work_items` slice routed to the hardware rasterizer.
    pub hw_cluster_queue: Vec<u32>,
    /// Hardware `DrawIndirectArgs` ready for 1-draw vertex-pulling HW rasterization.
    pub hw_indirect_args: GpuHwIndirectArgs,
    /// `true` when executed on live `wgpu::Device` hardware, `false` for CPU reference.
    pub used_hardware_gpu: bool,
}

impl SwRasterFrameOutput {
    /// Query pixel `(x, y)` returning `Some((reverse_z, payload))` if covered, or `None` if empty.
    #[inline]
    #[must_use]
    pub fn pixel_at(&self, x: u32, y: u32) -> Option<(f32, u32)> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let idx = (y as usize) * (self.width as usize) + (x as usize);
        let d = self.depth_bits[idx];
        if d == 0 {
            None
        } else {
            Some((f32::from_bits(d), self.payloads[idx]))
        }
    }

    /// Count total covered (non-empty) pixels in the visibility buffer.
    #[must_use]
    pub fn covered_pixel_count(&self) -> usize {
        self.depth_bits.iter().filter(|&&d| d != 0).count()
    }

    /// Convert portable `(depth_bits, payloads)` into `gpu_visbuf_3dgs_sr`-compatible
    /// [`GpuVisBufferTexel`]s (standard `[0, 1]` depth where `0` = near, `1` = far).
    #[must_use]
    pub fn to_visbuf_texels(&self) -> Vec<GpuVisBufferTexel> {
        self.depth_bits
            .iter()
            .zip(&self.payloads)
            .map(|(&rev_bits, &payload)| {
                if rev_bits == 0 {
                    GpuVisBufferTexel {
                        depth_bits: VISBUF_CLEAR_DEPTH_BITS,
                        payload: VISBUF_CLEAR_PAYLOAD,
                    }
                } else {
                    let std_depth = (1.0 - f32::from_bits(rev_bits)).clamp(0.0, 1.0);
                    GpuVisBufferTexel {
                        depth_bits: std_depth.to_bits(),
                        payload,
                    }
                }
            })
            .collect()
    }
}

// ============================================================================
// WGSL Compute Shaders (Portable WebGPU / Metal / Vulkan / DX12 — Zero 64-Bit Atomics)
// ============================================================================

/// Portable WGSL module implementing:
/// - `cs_clear_visbuf`: clears portable 32-bit atomic depth & payload buffers.
/// - `cs_nanite_sw_raster`: 1-workgroup-per-cluster hybrid SW/HW split, 256× subpixel integer
///   edge functions with top-left fill rule, optional per-corner wind-sway deformation, and
///   two-pass 32-bit `atomicMax` depth + payload write (zero 64-bit atomics).
/// - `cs_finalize_hw_args`: writes hardware `DrawIndirectArgs` for queued HW clusters.
pub const NANITE_SW_RASTER_WGSL: &str = r#"
const SUBPIXEL_SCALE: i32 = 256;
const SUBPIXEL_HALF: i32 = 128;
const SUBPIXEL_SCALE_F: f32 = 256.0;
const SUBPIXEL_HALF_F: f32 = 128.0;
const VISBUF_CLEAR_PAYLOAD: u32 = 0xFFFFFFFFu;

struct GpuSwDeformParams {
    wind_dir_amp: vec4<f32>,
    time_freq_phase: vec4<f32>,
};

struct GpuSwRasterUniforms {
    view_proj: mat4x4<f32>,
    viewport_params: vec4<f32>, // width, height, max_sw_extent_px, near_eps
    counts_flags: vec4<u32>,    // cluster_count, hw_queue_capacity, max_cluster_tris, dispatch_x
    deform: GpuSwDeformParams,
};

struct GpuSwClusterWorkItem {
    instance_id: u32,
    meshlet_id: u32,
    first_index: u32,
    tri_count: u32,
    base_vertex: i32,
    material_id: u32,
    flags: u32,
    _pad: u32,
};

struct GpuVisBufVertex {
    position: vec3<f32>,
    _pad0: f32,
    normal: vec3<f32>,
    _pad1: f32,
    uv: vec2<f32>,
    _pad2: vec2<f32>,
};

struct GpuVisBufInstance {
    model: mat4x4<f32>,
    albedo_roughness: vec4<f32>,
    emissive_metallic: vec4<f32>,
    material_params: vec4<u32>,
};

struct GpuSwRoutingHeader {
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
};

struct TriSetup {
    mode: u32, // 0 = culled, 1 = SW raster, 2 = HW route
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
};

@group(0) @binding(0) var<uniform> uniforms: GpuSwRasterUniforms;
@group(0) @binding(1) var<storage, read> work_items: array<GpuSwClusterWorkItem>;
@group(0) @binding(2) var<storage, read> vertices: array<GpuVisBufVertex>;
@group(0) @binding(3) var<storage, read> indices: array<u32>;
@group(0) @binding(4) var<storage, read> instances: array<GpuVisBufInstance>;
@group(0) @binding(5) var<storage, read_write> screen_depth_atomic: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> screen_payload_atomic: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> hw_cluster_queue: array<u32>;
@group(0) @binding(8) var<storage, read_write> routing: GpuSwRoutingHeader;

var<workgroup> wg_hw_cluster_flag: atomic<u32>;

fn pack_visbuf_payload_wgsl(instance_id: u32, meshlet_id: u32, prim_id: u32) -> u32 {
    return ((instance_id & 0x3FFFu) << 18u)
        | ((meshlet_id & 0x0FFFu) << 6u)
        | (prim_id & 0x3Fu);
}

fn edge_fn_f32(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> f32 {
    return (b.y - a.y) * (c.x - a.x) - (b.x - a.x) * (c.y - a.y);
}

fn edge_fn_i32(a: vec2<i32>, b: vec2<i32>, c: vec2<i32>) -> i32 {
    return (b.y - a.y) * (c.x - a.x) - (b.x - a.x) * (c.y - a.y);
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

fn eval_deform_pos(local_pos: vec3<f32>, item_flags: u32) -> vec3<f32> {
    let amp = uniforms.deform.wind_dir_amp.w;
    if (uniforms.deform.time_freq_phase.w <= 0.5 || abs(amp) < 1e-6) {
        return local_pos;
    }
    let pivot_y = uniforms.deform.time_freq_phase.z;
    let pivot = vec3<f32>(0.0, pivot_y, 0.0);
    let phase_offset = local_pos.x * 1.7 + local_pos.z * 1.3;
    var stiffness = clamp(1.0 - max(local_pos.y - pivot_y, 0.0) * 0.15, 0.0, 1.0);
    var leaf_flutter = clamp(max(local_pos.y - pivot_y, 0.0) * 0.05, 0.0, 1.0);
    if ((item_flags & 0x80000000u) != 0u) {
        let order = (item_flags >> 16u) & 3u;
        let order_scale = f32(order) * 0.15;
        stiffness = clamp(f32((item_flags >> 8u) & 0xFFu) / 255.0 - order_scale * 0.1, 0.0, 1.0);
        leaf_flutter = f32(item_flags & 0xFFu) / 255.0;
    }
    return eval_tree_wind_offset_wgsl(local_pos, pivot, stiffness, phase_offset, leaf_flutter);
}

fn setup_triangle(item: GpuSwClusterWorkItem, tri_local: u32, mvp: mat4x4<f32>) -> TriSetup {
    var out: TriSetup;
    out.mode = 0u;
    out.v0 = vec2<i32>(0, 0);
    out.v1 = vec2<i32>(0, 0);
    out.v2 = vec2<i32>(0, 0);
    out.area = 0;
    out.start_x = 0;
    out.start_y = 0;
    out.end_x = -1;
    out.end_y = -1;
    out.z0 = 0.0;
    out.z1 = 0.0;
    out.z2 = 0.0;

    let sub_meshlet = item.meshlet_id + (tri_local >> 6u);
    let sub_prim = tri_local & 63u;
    out.payload = pack_visbuf_payload_wgsl(item.instance_id, sub_meshlet, sub_prim);

    let idx_base = item.first_index + tri_local * 3u;
    let i0 = u32(i32(indices[idx_base + 0u]) + item.base_vertex);
    let i1 = u32(i32(indices[idx_base + 1u]) + item.base_vertex);
    let i2 = u32(i32(indices[idx_base + 2u]) + item.base_vertex);

    let lp0 = eval_deform_pos(vertices[i0].position, item.flags);
    let lp1 = eval_deform_pos(vertices[i1].position, item.flags);
    let lp2 = eval_deform_pos(vertices[i2].position, item.flags);

    let p0 = mvp * vec4<f32>(lp0, 1.0);
    let p1 = mvp * vec4<f32>(lp1, 1.0);
    let p2 = mvp * vec4<f32>(lp2, 1.0);

    let near_eps = uniforms.viewport_params.w;
    let b0 = p0.w <= near_eps;
    let b1 = p1.w <= near_eps;
    let b2 = p2.w <= near_eps;

    // Completely behind camera -> cull.
    if (b0 && b1 && b2) {
        return out;
    }

    // Any vertex with w <= near_eps -> crosses near plane -> route to hardware.
    if (b0 || b1 || b2) {
        out.mode = 2u;
        return out;
    }

    // Clip-space z < 0.0 check (WebGPU [0, 1] near plane).
    let n0 = p0.z < 0.0;
    let n1 = p1.z < 0.0;
    let n2 = p2.z < 0.0;
    if (n0 && n1 && n2) {
        // Entire triangle strictly in front of near plane -> cull.
        return out;
    }
    if (n0 || n1 || n2) {
        // Crosses near plane -> hardware clipping required.
        out.mode = 2u;
        return out;
    }

    let ndc0 = p0.xyz / p0.w;
    let ndc1 = p1.xyz / p1.w;
    let ndc2 = p2.xyz / p2.w;

    // Completely beyond far plane -> cull.
    if (ndc0.z > 1.0 && ndc1.z > 1.0 && ndc2.z > 1.0) {
        return out;
    }

    let w_f = uniforms.viewport_params.x;
    let h_f = uniforms.viewport_params.y;

    // Top-down screen coordinates matching wgpu / gpu_visbuf_3dgs_sr.
    let s0 = vec2<f32>((ndc0.x * 0.5 + 0.5) * w_f, (0.5 - ndc0.y * 0.5) * h_f);
    let s1 = vec2<f32>((ndc1.x * 0.5 + 0.5) * w_f, (0.5 - ndc1.y * 0.5) * h_f);
    let s2 = vec2<f32>((ndc2.x * 0.5 + 0.5) * w_f, (0.5 - ndc2.y * 0.5) * h_f);

    // Backface cull (front-facing CCW in NDC => positive area in top-down edge_fn_f32).
    if (edge_fn_f32(s0, s1, s2) <= 0.0) {
        return out;
    }

    let s_min = min(s0, min(s1, s2));
    let s_max = max(s0, max(s1, s2));

    // Screen bounds rejection.
    if (s_max.x < 0.0 || s_min.x >= w_f || s_max.y < 0.0 || s_min.y >= h_f) {
        return out;
    }

    // Route large triangles to hardware rasterizer.
    let extent = max(s_max.x - s_min.x, s_max.y - s_min.y);
    if (extent > uniforms.viewport_params.z) {
        out.mode = 2u;
        return out;
    }

    // 256x subpixel fixed-point snapping.
    let f0 = floor(s0 * SUBPIXEL_SCALE_F + 0.5);
    let f1 = floor(s1 * SUBPIXEL_SCALE_F + 0.5);
    let f2 = floor(s2 * SUBPIXEL_SCALE_F + 0.5);

    let v0 = vec2<i32>(i32(f0.x), i32(f0.y));
    let v1 = vec2<i32>(i32(f1.x), i32(f1.y));
    let v2 = vec2<i32>(i32(f2.x), i32(f2.y));
    let area = edge_fn_i32(v0, v1, v2);
    if (area <= 0) {
        return out;
    }

    let min_f = min(f0, min(f1, f2));
    let max_f = max(f0, max(f1, f2));

    let first_x = max(0, i32(ceil((min_f.x - SUBPIXEL_HALF_F) / SUBPIXEL_SCALE_F)));
    let first_y = max(0, i32(ceil((min_f.y - SUBPIXEL_HALF_F) / SUBPIXEL_SCALE_F)));
    let last_x = min(i32(w_f) - 1, i32(floor((max_f.x - SUBPIXEL_HALF_F) / SUBPIXEL_SCALE_F)));
    let last_y = min(i32(h_f) - 1, i32(floor((max_f.y - SUBPIXEL_HALF_F) / SUBPIXEL_SCALE_F)));

    if (first_x > last_x || first_y > last_y) {
        return out;
    }

    // Reverse-Z key: 1.0 - ndc.z in (0, 1], strictly larger for closer triangles.
    let inv_area = 1.0 / f32(area);
    out.mode = 1u;
    out.v0 = v0;
    out.v1 = v1;
    out.v2 = v2;
    out.area = area;
    out.start_x = first_x;
    out.start_y = first_y;
    out.end_x = last_x;
    out.end_y = last_y;
    out.z0 = (1.0 - ndc0.z) * inv_area;
    out.z1 = (1.0 - ndc1.z) * inv_area;
    out.z2 = (1.0 - ndc2.z) * inv_area;
    return out;
}

@compute @workgroup_size(64, 1, 1)
fn cs_clear_visbuf(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(uniforms.viewport_params.x);
    let h = u32(uniforms.viewport_params.y);
    let total = w * h;
    let idx = gid.x;
    if (idx < total) {
        atomicStore(&screen_depth_atomic[idx], 0u);
        atomicStore(&screen_payload_atomic[idx], VISBUF_CLEAR_PAYLOAD);
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_nanite_sw_raster(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_vec: vec3<u32>,
) {
    let lid = lid_vec.x;
    let dispatch_x = max(uniforms.counts_flags.w, 1u);
    let cluster_idx = wg_id.y * dispatch_x + wg_id.x;
    let cluster_count = uniforms.counts_flags.x;
    let valid_cluster = cluster_idx < cluster_count;

    if (lid == 0u) {
        atomicStore(&wg_hw_cluster_flag, 0u);
    }
    workgroupBarrier();

    var setups: array<TriSetup, 2>;
    var tri_active: array<bool, 2>;
    tri_active[0] = false;
    tri_active[1] = false;

    var item: GpuSwClusterWorkItem;
    if (valid_cluster) {
        item = work_items[cluster_idx];
        let inst = instances[item.instance_id];
        let mvp = uniforms.view_proj * inst.model;
        let clamped_tris = min(item.tri_count, uniforms.counts_flags.z);

        for (var p: u32 = 0u; p < 2u; p = p + 1u) {
            let tri_local = lid + p * 64u;
            if (tri_local < clamped_tris) {
                tri_active[p] = true;
                let st = setup_triangle(item, tri_local, mvp);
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
        let clamped_tris = min(item.tri_count, uniforms.counts_flags.z);
        if (is_hw) {
            let slot = atomicAdd(&routing.hw_clusters_count, 1u);
            atomicAdd(&routing.hw_triangles_count, clamped_tris);
            if (slot < uniforms.counts_flags.y) {
                hw_cluster_queue[slot] = cluster_idx;
            } else {
                atomicAdd(&routing.hw_queue_overflow_count, 1u);
            }
        } else {
            atomicAdd(&routing.sw_clusters_count, 1u);
            atomicAdd(&routing.sw_triangles_count, clamped_tris);
        }
    }

    let w_u = u32(uniforms.viewport_params.x);

    // Uniform 2-pass stride (0..63, then 64..127) with 2-phase portable 32-bit atomic depth/payload.
    for (var pass_idx: u32 = 0u; pass_idx < 2u; pass_idx = pass_idx + 1u) {
        var do_sw = valid_cluster && !is_hw && tri_active[pass_idx] && (setups[pass_idx].mode == 1u);
        if (valid_cluster && !is_hw && tri_active[pass_idx] && setups[pass_idx].mode == 0u) {
            atomicAdd(&routing.culled_triangles_count, 1u);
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

        // Top-left fill rule in top-down screen space (+X right, +Y down):
        // Left edge => step_x > 0; Top horizontal edge => step_x == 0 && step_y > 0.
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
                            let z = f32(w0) * st.z0 + f32(w1) * st.z1 + f32(w2) * st.z2;
                            if (z > 0.0 && z <= 1.0) {
                                let depth_u32 = bitcast<u32>(z);
                                let pixel_idx = u32(y) * w_u + u32(x);
                                let prev = atomicMax(&screen_depth_atomic[pixel_idx], depth_u32);

                                if (phase == 0u) {
                                    if (prev == 0u) {
                                        atomicStore(&screen_payload_atomic[pixel_idx], st.payload);
                                        atomicAdd(&routing.sw_pixels_written, 1u);
                                    } else if (prev < depth_u32) {
                                        written_min = min(written_min, vec2<i32>(x, y));
                                        written_max = max(written_max, vec2<i32>(x, y));
                                        atomicAdd(&routing.sw_pixels_written, 1u);
                                        atomicAdd(&routing.contested_pixels_count, 1u);
                                    }
                                } else if (prev == depth_u32) {
                                    atomicStore(&screen_payload_atomic[pixel_idx], st.payload);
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

            // Uniform barrier across all 64 threads before contested payload pass.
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
    let hw_cnt = atomicLoad(&routing.hw_clusters_count);
    let cap = uniforms.counts_flags.y;
    routing.hw_vertex_count = uniforms.counts_flags.z * 3u;
    atomicStore(&routing.hw_instance_count, min(hw_cnt, cap));
    routing.hw_first_vertex = 0u;
    routing.hw_first_instance = 0u;
}
"#;

// ============================================================================
// Deterministic CPU Reference Mirror
// ============================================================================

#[inline]
fn edge_fn_f32_cpu(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    (b.y - a.y) * (c.x - a.x) - (b.x - a.x) * (c.y - a.y)
}

#[inline]
fn edge_fn_i32_cpu(a: [i32; 2], b: [i32; 2], c: [i32; 2]) -> i32 {
    (b[1] - a[1]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[1] - a[1])
}

/// Unified CPU reference matching `TreeWindVertexAttrib::evaluate_wind_offset` and WGSL `eval_tree_wind_offset_wgsl`.
#[inline]
#[must_use]
pub fn eval_tree_wind_deform_cpu(
    local_pos: Vec3,
    attrib: &TreeWindVertexAttrib,
    deform: &GpuSwDeformParams,
) -> Vec3 {
    let amp = deform.wind_dir_amp[3];
    if deform.time_freq_phase[3] <= 0.5 || amp.abs() < 1e-6 {
        return local_pos;
    }
    let dir = Vec3::new(
        deform.wind_dir_amp[0],
        deform.wind_dir_amp[1],
        deform.wind_dir_amp[2],
    );
    local_pos
        + attrib.evaluate_wind_offset(
            local_pos,
            dir,
            amp,
            deform.time_freq_phase[0],
            deform.time_freq_phase[1],
        )
}

#[inline]
fn eval_deform_pos_cpu(local_pos: Vec3, deform: &GpuSwDeformParams, item_flags: u32) -> Vec3 {
    let amp = deform.wind_dir_amp[3];
    if deform.time_freq_phase[3] <= 0.5 || amp.abs() < 1e-6 {
        return local_pos;
    }
    let pivot_y = deform.time_freq_phase[2];
    let height_w = (local_pos.y - pivot_y).max(0.0);
    let mut stiffness = (1.0 - height_w * 0.15).clamp(0.0, 1.0);
    let mut leaf_flutter = (height_w * 0.05).clamp(0.0, 1.0);
    let mut hierarchy_order = 0u8;
    if (item_flags & TREE_WIND_HIERARCHICAL_FLAG) != 0 {
        hierarchy_order = ((item_flags >> 16) & 0x3) as u8;
        let order_scale = f32::from(hierarchy_order) * 0.15;
        stiffness =
            ((((item_flags >> 8) & 0xFF) as f32) / 255.0 - order_scale * 0.1).clamp(0.0, 1.0);
        leaf_flutter = ((item_flags & 0xFF) as f32) / 255.0;
    }
    let attrib = TreeWindVertexAttrib {
        branch_pivot_pos: [0.0, pivot_y, 0.0],
        hierarchy_order,
        stiffness,
        phase_offset: local_pos.x * 1.7 + local_pos.z * 1.3,
        leaf_flutter,
    };
    eval_tree_wind_deform_cpu(local_pos, &attrib, deform)
}

#[derive(Clone, Copy, Debug)]
struct CpuTriSetup {
    mode: u32,
    v0: [i32; 2],
    v1: [i32; 2],
    v2: [i32; 2],
    start_x: i32,
    start_y: i32,
    end_x: i32,
    end_y: i32,
    z0: f32,
    z1: f32,
    z2: f32,
    payload: u32,
}

impl Default for CpuTriSetup {
    fn default() -> Self {
        Self {
            mode: 0,
            v0: [0, 0],
            v1: [0, 0],
            v2: [0, 0],
            start_x: 0,
            start_y: 0,
            end_x: -1,
            end_y: -1,
            z0: 0.0,
            z1: 0.0,
            z2: 0.0,
            payload: VISBUF_CLEAR_PAYLOAD,
        }
    }
}

/// Deterministic CPU software mirror matching `NANITE_SW_RASTER_WGSL` bit-for-bit on
/// 256× subpixel edge functions, top-left fill rule, SW/HW routing, and 2-pass depth/payload.
#[derive(Clone, Copy, Debug, Default)]
pub struct SwRasterCpuReference;

impl SwRasterCpuReference {
    /// Execute the hybrid SW/HW compute rasterizer on CPU.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn rasterize(
        width: u32,
        height: u32,
        view_proj: Mat4,
        config: &SwRasterConfig,
        work_items: &[GpuSwClusterWorkItem],
        vertices: &[GpuVisBufVertex],
        indices: &[u32],
        instances: &[GpuVisBufInstance],
    ) -> SwRasterFrameOutput {
        let w = width.max(1);
        let h = height.max(1);
        let total_pixels = (w as usize) * (h as usize);
        let mut depth_bits = vec![0u32; total_pixels];
        let mut payloads = vec![VISBUF_CLEAR_PAYLOAD; total_pixels];
        let mut counters = GpuSwHwRoutingCounters::default();
        let hw_capacity = work_items.len();
        let mut hw_cluster_queue = Vec::new();

        let max_extent = config.clamped_max_extent_px();
        let max_tris = config.clamped_max_cluster_tris();
        let w_f = w as f32;
        let h_f = h as f32;

        for (cluster_idx, item) in work_items.iter().enumerate() {
            let inst = &instances[item.instance_id as usize];
            let model = Mat4::from_cols_array_2d(&inst.model);
            let mvp = view_proj * model;
            let clamped_tris = item.tri_count.min(max_tris);

            let mut tri_setups = Vec::with_capacity(clamped_tris as usize);
            let mut is_hw = false;

            for tri_local in 0..clamped_tris {
                let st = Self::setup_triangle(
                    item,
                    tri_local,
                    mvp,
                    w_f,
                    h_f,
                    max_extent,
                    config.near_eps,
                    &config.deform,
                    vertices,
                    indices,
                );
                if st.mode == 2 {
                    is_hw = true;
                }
                tri_setups.push(st);
            }

            if is_hw {
                counters.hw_clusters_count += 1;
                counters.hw_triangles_count += clamped_tris;
                if hw_cluster_queue.len() < hw_capacity {
                    hw_cluster_queue.push(cluster_idx as u32);
                } else {
                    counters.hw_queue_overflow_count += 1;
                }
                continue;
            }

            counters.sw_clusters_count += 1;
            counters.sw_triangles_count += clamped_tris;

            // Mirror the 2-pass stride (0..64, then 64..128) and 2-phase atomicMax depth/payload.
            for pass_chunk in tri_setups.chunks(SW_RASTER_WORKGROUP_SIZE as usize) {
                let mut contested_boxes: Vec<(usize, [i32; 2], [i32; 2])> = Vec::new();

                // Phase 0: depth write + uncontested payload write.
                for (local_i, st) in pass_chunk.iter().enumerate() {
                    if st.mode == 0 {
                        counters.culled_triangles_count += 1;
                        continue;
                    }
                    if st.mode != 1 {
                        continue;
                    }

                    let mut written_min = [65_536i32; 2];
                    let mut written_max = [-1i32; 2];
                    Self::raster_tri_phase(
                        st,
                        w,
                        0,
                        st.start_x,
                        st.start_y,
                        st.end_x,
                        st.end_y,
                        &mut depth_bits,
                        &mut payloads,
                        &mut counters,
                        &mut written_min,
                        &mut written_max,
                    );

                    if written_max[0] >= 0 {
                        contested_boxes.push((local_i, written_min, written_max));
                    }
                }

                // Phase 1: contested payload write (after simulated workgroupBarrier).
                for (local_i, wmin, wmax) in contested_boxes {
                    let st = &pass_chunk[local_i];
                    let mut dummy_min = [0i32; 2];
                    let mut dummy_max = [0i32; 2];
                    Self::raster_tri_phase(
                        st,
                        w,
                        1,
                        wmin[0],
                        wmin[1],
                        wmax[0],
                        wmax[1],
                        &mut depth_bits,
                        &mut payloads,
                        &mut counters,
                        &mut dummy_min,
                        &mut dummy_max,
                    );
                }
            }
        }

        let hw_indirect_args = GpuHwIndirectArgs {
            vertex_count: max_tris * 3,
            instance_count: (counters.hw_clusters_count).min(hw_capacity as u32),
            first_vertex: 0,
            first_instance: 0,
        };

        SwRasterFrameOutput {
            width: w,
            height: h,
            depth_bits,
            payloads,
            counters,
            hw_cluster_queue,
            hw_indirect_args,
            used_hardware_gpu: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn setup_triangle(
        item: &GpuSwClusterWorkItem,
        tri_local: u32,
        mvp: Mat4,
        w_f: f32,
        h_f: f32,
        max_extent: f32,
        near_eps: f32,
        deform: &GpuSwDeformParams,
        vertices: &[GpuVisBufVertex],
        indices: &[u32],
    ) -> CpuTriSetup {
        let mut out = CpuTriSetup {
            payload: pack_visbuf_payload(
                item.instance_id,
                item.meshlet_id + (tri_local >> 6),
                tri_local & 63,
            ),
            ..Default::default()
        };

        let idx_base = (item.first_index + tri_local * 3) as usize;
        let i0 = (indices[idx_base] as i32 + item.base_vertex) as usize;
        let i1 = (indices[idx_base + 1] as i32 + item.base_vertex) as usize;
        let i2 = (indices[idx_base + 2] as i32 + item.base_vertex) as usize;

        let lp0 = eval_deform_pos_cpu(Vec3::from_array(vertices[i0].position), deform, item.flags);
        let lp1 = eval_deform_pos_cpu(Vec3::from_array(vertices[i1].position), deform, item.flags);
        let lp2 = eval_deform_pos_cpu(Vec3::from_array(vertices[i2].position), deform, item.flags);

        let p0 = mvp * Vec4::new(lp0.x, lp0.y, lp0.z, 1.0);
        let p1 = mvp * Vec4::new(lp1.x, lp1.y, lp1.z, 1.0);
        let p2 = mvp * Vec4::new(lp2.x, lp2.y, lp2.z, 1.0);

        let b0 = p0.w <= near_eps;
        let b1 = p1.w <= near_eps;
        let b2 = p2.w <= near_eps;
        if b0 && b1 && b2 {
            return out;
        }
        if b0 || b1 || b2 {
            out.mode = 2;
            return out;
        }

        let n0 = p0.z < 0.0;
        let n1 = p1.z < 0.0;
        let n2 = p2.z < 0.0;
        if n0 && n1 && n2 {
            return out;
        }
        if n0 || n1 || n2 {
            out.mode = 2;
            return out;
        }

        let ndc0 = p0.truncate() / p0.w;
        let ndc1 = p1.truncate() / p1.w;
        let ndc2 = p2.truncate() / p2.w;

        if ndc0.z > 1.0 && ndc1.z > 1.0 && ndc2.z > 1.0 {
            return out;
        }

        let s0 = Vec2::new((ndc0.x * 0.5 + 0.5) * w_f, (0.5 - ndc0.y * 0.5) * h_f);
        let s1 = Vec2::new((ndc1.x * 0.5 + 0.5) * w_f, (0.5 - ndc1.y * 0.5) * h_f);
        let s2 = Vec2::new((ndc2.x * 0.5 + 0.5) * w_f, (0.5 - ndc2.y * 0.5) * h_f);

        if edge_fn_f32_cpu(s0, s1, s2) <= 0.0 {
            return out;
        }

        let s_min = s0.min(s1.min(s2));
        let s_max = s0.max(s1.max(s2));
        if s_max.x < 0.0 || s_min.x >= w_f || s_max.y < 0.0 || s_min.y >= h_f {
            return out;
        }

        let extent = (s_max.x - s_min.x).max(s_max.y - s_min.y);
        if extent > max_extent {
            out.mode = 2;
            return out;
        }

        let scale_f = SW_RASTER_SUBPIXEL_SCALE as f32;
        let half_f = SW_RASTER_SUBPIXEL_HALF as f32;
        let f0 = (s0 * scale_f + Vec2::splat(0.5)).floor();
        let f1 = (s1 * scale_f + Vec2::splat(0.5)).floor();
        let f2 = (s2 * scale_f + Vec2::splat(0.5)).floor();

        let v0 = [f0.x as i32, f0.y as i32];
        let v1 = [f1.x as i32, f1.y as i32];
        let v2 = [f2.x as i32, f2.y as i32];
        let area = edge_fn_i32_cpu(v0, v1, v2);
        if area <= 0 {
            return out;
        }

        let min_f = f0.min(f1.min(f2));
        let max_f = f0.max(f1.max(f2));

        let first_x = (((min_f.x - half_f) / scale_f).ceil() as i32).max(0);
        let first_y = (((min_f.y - half_f) / scale_f).ceil() as i32).max(0);
        let last_x = (((max_f.x - half_f) / scale_f).floor() as i32).min(w_f as i32 - 1);
        let last_y = (((max_f.y - half_f) / scale_f).floor() as i32).min(h_f as i32 - 1);

        if first_x > last_x || first_y > last_y {
            return out;
        }

        let inv_area = 1.0 / (area as f32);
        out.mode = 1;
        out.v0 = v0;
        out.v1 = v1;
        out.v2 = v2;
        out.start_x = first_x;
        out.start_y = first_y;
        out.end_x = last_x;
        out.end_y = last_y;
        out.z0 = (1.0 - ndc0.z) * inv_area;
        out.z1 = (1.0 - ndc1.z) * inv_area;
        out.z2 = (1.0 - ndc2.z) * inv_area;
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn raster_tri_phase(
        st: &CpuTriSetup,
        width: u32,
        phase: u32,
        start_x: i32,
        start_y: i32,
        end_x: i32,
        end_y: i32,
        depth_bits: &mut [u32],
        payloads: &mut [u32],
        counters: &mut GpuSwHwRoutingCounters,
        written_min: &mut [i32; 2],
        written_max: &mut [i32; 2],
    ) {
        let step_x_w0 = (st.v2[1] - st.v1[1]) * SW_RASTER_SUBPIXEL_SCALE;
        let step_y_w0 = (st.v1[0] - st.v2[0]) * SW_RASTER_SUBPIXEL_SCALE;
        let step_x_w1 = (st.v0[1] - st.v2[1]) * SW_RASTER_SUBPIXEL_SCALE;
        let step_y_w1 = (st.v2[0] - st.v0[0]) * SW_RASTER_SUBPIXEL_SCALE;
        let step_x_w2 = (st.v1[1] - st.v0[1]) * SW_RASTER_SUBPIXEL_SCALE;
        let step_y_w2 = (st.v0[0] - st.v1[0]) * SW_RASTER_SUBPIXEL_SCALE;

        let min0 = if step_x_w0 > 0 || (step_x_w0 == 0 && step_y_w0 > 0) {
            0
        } else {
            1
        };
        let min1 = if step_x_w1 > 0 || (step_x_w1 == 0 && step_y_w1 > 0) {
            0
        } else {
            1
        };
        let min2 = if step_x_w2 > 0 || (step_x_w2 == 0 && step_y_w2 > 0) {
            0
        } else {
            1
        };

        let p_start = [
            start_x * SW_RASTER_SUBPIXEL_SCALE + SW_RASTER_SUBPIXEL_HALF,
            start_y * SW_RASTER_SUBPIXEL_SCALE + SW_RASTER_SUBPIXEL_HALF,
        ];
        let mut row_w0 = edge_fn_i32_cpu(st.v1, st.v2, p_start);
        let mut row_w1 = edge_fn_i32_cpu(st.v2, st.v0, p_start);
        let mut row_w2 = edge_fn_i32_cpu(st.v0, st.v1, p_start);

        for y in start_y..=end_y {
            let mut w0 = row_w0;
            let mut w1 = row_w1;
            let mut w2 = row_w2;

            for x in start_x..=end_x {
                if w0 >= min0 && w1 >= min1 && w2 >= min2 {
                    let z = (w0 as f32) * st.z0 + (w1 as f32) * st.z1 + (w2 as f32) * st.z2;
                    if z > 0.0 && z <= 1.0 {
                        let depth_u32 = z.to_bits();
                        let pixel_idx = (y as usize) * (width as usize) + (x as usize);
                        let prev = depth_bits[pixel_idx];
                        if depth_u32 > prev {
                            depth_bits[pixel_idx] = depth_u32;
                        }

                        if phase == 0 {
                            if prev == 0 {
                                payloads[pixel_idx] = st.payload;
                                counters.sw_pixels_written += 1;
                            } else if prev < depth_u32 {
                                written_min[0] = written_min[0].min(x);
                                written_min[1] = written_min[1].min(y);
                                written_max[0] = written_max[0].max(x);
                                written_max[1] = written_max[1].max(y);
                                counters.sw_pixels_written += 1;
                                counters.contested_pixels_count += 1;
                            }
                        } else if prev == depth_u32 {
                            payloads[pixel_idx] = st.payload;
                        }
                    }
                }

                w0 += step_x_w0;
                w1 += step_x_w1;
                w2 += step_x_w2;
            }

            row_w0 += step_y_w0;
            row_w1 += step_y_w1;
            row_w2 += step_y_w2;
        }
    }
}

// ============================================================================
// Live Hardware wgpu 30 Compute Rasterizer
// ============================================================================

/// Compiled `wgpu 30` compute pipelines for [`NANITE_SW_RASTER_WGSL`].
#[derive(Debug)]
pub struct HardwareNaniteSwRasterizer {
    bind_group_layout: wgpu::BindGroupLayout,
    clear_pipeline: wgpu::ComputePipeline,
    raster_pipeline: wgpu::ComputePipeline,
    finalize_hw_args_pipeline: wgpu::ComputePipeline,
}

impl HardwareNaniteSwRasterizer {
    /// Compile all three compute pipelines (`cs_clear_visbuf`, `cs_nanite_sw_raster`,
    /// `cs_finalize_hw_args`) on a live `wgpu::Device`.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_sw_raster_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_SW_RASTER_WGSL.into()),
        });

        let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_sw_raster_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_ro(1),
                storage_ro(2),
                storage_ro(3),
                storage_ro(4),
                storage_rw(5),
                storage_rw(6),
                storage_rw(7),
                storage_rw(8),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_sw_raster_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let make_cp = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        Self {
            bind_group_layout,
            clear_pipeline: make_cp("nanite_sw_clear_visbuf", "cs_clear_visbuf"),
            raster_pipeline: make_cp("nanite_sw_raster_clusters", "cs_nanite_sw_raster"),
            finalize_hw_args_pipeline: make_cp("nanite_sw_finalize_hw_args", "cs_finalize_hw_args"),
        }
    }

    /// Execute clear -> hybrid SW/HW raster -> finalize HW args on a live `wgpu::Device`,
    /// reading back the visibility buffer, routing counters, and HW cluster queue.
    #[allow(clippy::too_many_arguments)]
    pub fn execute(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        view_proj: Mat4,
        config: &SwRasterConfig,
        work_items: &[GpuSwClusterWorkItem],
        vertices: &[GpuVisBufVertex],
        indices: &[u32],
        instances: &[GpuVisBufInstance],
    ) -> Result<SwRasterFrameOutput, RenderHardwareError> {
        if width == 0 || height == 0 {
            return Err(RenderHardwareError::InvalidDimensions(width, height));
        }

        let total_pixels = (width as usize) * (height as usize);
        let cluster_count = work_items.len() as u32;
        let hw_capacity = cluster_count.max(1);
        let dispatch_x = cluster_count.clamp(1, MAX_DISPATCH_DIM_X);
        let dispatch_y = if cluster_count == 0 {
            0
        } else {
            cluster_count.div_ceil(dispatch_x)
        };

        let uniforms = GpuSwRasterUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            viewport_params: [
                width as f32,
                height as f32,
                config.clamped_max_extent_px(),
                config.near_eps,
            ],
            counts_flags: [
                cluster_count,
                hw_capacity,
                config.clamped_max_cluster_tris(),
                dispatch_x,
            ],
            deform: config.deform,
        };

        // Ensure non-empty dummy buffers when input slices are empty so WebGPU binding validation succeeds.
        let dummy_item = [GpuSwClusterWorkItem::default()];
        let dummy_vert = [GpuVisBufVertex::default()];
        let dummy_idx = [0u32; 3];
        let dummy_inst = [GpuVisBufInstance::default()];

        let items_slice = if work_items.is_empty() {
            &dummy_item[..]
        } else {
            work_items
        };
        let verts_slice = if vertices.is_empty() {
            &dummy_vert[..]
        } else {
            vertices
        };
        let idxs_slice = if indices.is_empty() {
            &dummy_idx[..]
        } else {
            indices
        };
        let insts_slice = if instances.is_empty() {
            &dummy_inst[..]
        } else {
            instances
        };

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_sw_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let items_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_sw_work_items"),
            contents: bytemuck::cast_slice(items_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let verts_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_sw_vertices"),
            contents: bytemuck::cast_slice(verts_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let idxs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_sw_indices"),
            contents: bytemuck::cast_slice(idxs_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let insts_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_sw_instances"),
            contents: bytemuck::cast_slice(insts_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let pixel_bytes = (total_pixels * size_of::<u32>()) as u64;
        let depth_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_sw_depth_atomic"),
            size: pixel_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let payload_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_sw_payload_atomic"),
            size: pixel_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let hw_queue_bytes = ((hw_capacity as usize) * size_of::<u32>()) as u64;
        let hw_queue_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_sw_hw_cluster_queue"),
            size: hw_queue_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let init_header = GpuSwRoutingHeader::default();
        let routing_bytes = size_of::<GpuSwRoutingHeader>() as u64;
        let routing_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_sw_routing_header"),
            contents: bytemuck::bytes_of(&init_header),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_sw_raster_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: items_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: verts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: idxs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: insts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: depth_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: payload_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: hw_queue_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: routing_buf.as_entire_binding(),
                },
            ],
        });

        let staging_depth = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_sw_staging_depth"),
            size: pixel_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_payload = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_sw_staging_payload"),
            size: pixel_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_hw_queue = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_sw_staging_hw_queue"),
            size: hw_queue_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_routing = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_sw_staging_routing"),
            size: routing_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_sw_raster_encoder"),
        });

        // Pass 1: Clear portable 32-bit atomic depth + payload buffers.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_sw_clear_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.clear_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let clear_groups = (total_pixels as u32).div_ceil(SW_RASTER_WORKGROUP_SIZE);
            pass.dispatch_workgroups(clear_groups, 1, 1);
        }

        // Pass 2: Hybrid SW/HW compute rasterization (1 workgroup per cluster).
        if cluster_count > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_sw_raster_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.raster_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
        }

        // Pass 3: Finalize hardware indirect draw args.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_sw_finalize_hw_args_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.finalize_hw_args_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        encoder.copy_buffer_to_buffer(&depth_buf, 0, &staging_depth, 0, pixel_bytes);
        encoder.copy_buffer_to_buffer(&payload_buf, 0, &staging_payload, 0, pixel_bytes);
        encoder.copy_buffer_to_buffer(&hw_queue_buf, 0, &staging_hw_queue, 0, hw_queue_bytes);
        encoder.copy_buffer_to_buffer(&routing_buf, 0, &staging_routing, 0, routing_bytes);

        queue.submit(Some(encoder.finish()));

        let depth_raw = read_staging_bytes(device, &staging_depth)?;
        let payload_raw = read_staging_bytes(device, &staging_payload)?;
        let hw_queue_raw = read_staging_bytes(device, &staging_hw_queue)?;
        let routing_raw = read_staging_bytes(device, &staging_routing)?;

        let header: GpuSwRoutingHeader = *bytemuck::from_bytes(&routing_raw);
        let depth_bits: Vec<u32> = bytemuck::cast_slice(&depth_raw).to_vec();
        let payloads: Vec<u32> = bytemuck::cast_slice(&payload_raw).to_vec();
        let hw_all: &[u32] = bytemuck::cast_slice(&hw_queue_raw);
        let hw_len = (header.hw_indirect_args.instance_count as usize).min(hw_all.len());
        let mut hw_cluster_queue = hw_all[..hw_len].to_vec();
        hw_cluster_queue.sort_unstable();

        Ok(SwRasterFrameOutput {
            width,
            height,
            depth_bits,
            payloads,
            counters: header.counters,
            hw_cluster_queue,
            hw_indirect_args: header.hw_indirect_args,
            used_hardware_gpu: true,
        })
    }

    /// Execute on hardware `WgpuRenderDevice` when available, or fall back seamlessly to
    /// [`SwRasterCpuReference`].
    #[allow(clippy::too_many_arguments)]
    pub fn execute_or_fallback(
        device_wrap: &WgpuRenderDevice,
        width: u32,
        height: u32,
        view_proj: Mat4,
        config: &SwRasterConfig,
        work_items: &[GpuSwClusterWorkItem],
        vertices: &[GpuVisBufVertex],
        indices: &[u32],
        instances: &[GpuVisBufInstance],
    ) -> Result<SwRasterFrameOutput, RenderHardwareError> {
        if let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue()) {
            let rasterizer = Self::new(device);
            rasterizer.execute(
                device, queue, width, height, view_proj, config, work_items, vertices, indices,
                instances,
            )
        } else {
            Ok(SwRasterCpuReference::rasterize(
                width, height, view_proj, config, work_items, vertices, indices, instances,
            ))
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
        .map_err(|e| RenderHardwareError::Execution(format!("get_mapped_range failed: {e}")))?
        .to_vec();
    buffer.unmap();
    Ok(data)
}

// ============================================================================
// Per-Material / Per-Object Bounding-Box Resolve Planner
// ============================================================================

/// Input world-space object bounds for per-material VisBuffer resolve planning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolveObjectBounds {
    /// Instance ID matching `GpuVisBufInstance` / VisBuffer payload.
    pub instance_id: u32,
    /// Material bucket ID.
    pub material_id: u32,
    /// World-space AABB minimum corner.
    pub world_min: [f32; 3],
    /// World-space AABB maximum corner.
    pub world_max: [f32; 3],
    /// Optional conservative margin added on all sides for vertex deformation / wind sway.
    pub deform_margin: f32,
    /// Whether this object survived culling and is visible this frame.
    pub visible: bool,
}

/// Screen-clamped 2D/3D resolve bounding box for a single visible object.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisBufResolveBox {
    /// Instance ID.
    pub instance_id: u32,
    /// Material bucket ID.
    pub material_id: u32,
    /// Expanded world-space AABB minimum corner.
    pub world_min: [f32; 3],
    /// Expanded world-space AABB maximum corner.
    pub world_max: [f32; 3],
    /// Clamped inclusive screen-space minimum X pixel coordinate.
    pub min_x: u32,
    /// Clamped inclusive screen-space minimum Y pixel coordinate.
    pub min_y: u32,
    /// Clamped inclusive screen-space maximum X pixel coordinate.
    pub max_x: u32,
    /// Clamped inclusive screen-space maximum Y pixel coordinate.
    pub max_y: u32,
    /// Clamped 2D pixel area `(max_x - min_x + 1) * (max_y - min_y + 1)`.
    pub pixel_area: u64,
    /// `true` when the box crosses the camera near plane or encloses the camera (clamped to viewport).
    pub camera_inside: bool,
}

/// Grouped per-material resolve plan containing tight object bounding boxes and fullscreen fallback.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialResolveBatch {
    /// Material bucket ID.
    pub material_id: u32,
    /// Screen-clamped resolve boxes for visible objects using this material.
    pub boxes: Vec<VisBufResolveBox>,
    /// Union screen-space minimum X across all boxes in this material batch.
    pub union_min_x: u32,
    /// Union screen-space minimum Y across all boxes in this material batch.
    pub union_min_y: u32,
    /// Union screen-space maximum X across all boxes in this material batch.
    pub union_max_x: u32,
    /// Union screen-space maximum Y across all boxes in this material batch.
    pub union_max_y: u32,
    /// Estimated pixels shaded by this material pass (sum of boxes, or fullscreen if fallback).
    pub shaded_pixels: u64,
    /// Baseline fullscreen pixels (`width * height`) a naive per-material fullscreen pass would shade.
    pub fullscreen_pixels: u64,
    /// `true` when box coverage exceeded the fallback threshold and a single fullscreen rect is cheaper.
    pub use_fullscreen_fallback: bool,
}

/// Complete frame resolve plan across all visible materials.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialResolvePlan {
    /// Viewport width in pixels.
    pub width: u32,
    /// Viewport height in pixels.
    pub height: u32,
    /// Per-material resolve batches sorted by `material_id`.
    pub batches: Vec<MaterialResolveBatch>,
    /// Total shaded pixel invocations across all material batches.
    pub total_shaded_pixels: u64,
    /// Total pixel invocations naive fullscreen passes (`batches.len() * width * height`) would cost.
    pub total_fullscreen_pixels: u64,
}

impl MaterialResolvePlan {
    /// Fraction of fullscreen shading work eliminated by bounding-box resolve (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn pixel_savings_ratio(&self) -> f32 {
        if self.total_fullscreen_pixels == 0 {
            return 0.0;
        }
        let saved = self
            .total_fullscreen_pixels
            .saturating_sub(self.total_shaded_pixels);
        (saved as f64 / self.total_fullscreen_pixels as f64) as f32
    }
}

/// Project visible objects' 3D world AABBs into clamped screen-space [`VisBufResolveBox`] records
/// grouped by `material_id`, with automatic fullscreen fallback when box coverage approaches the
/// full viewport.
#[must_use]
pub fn build_material_resolve_boxes(
    objects: &[ResolveObjectBounds],
    view_proj: Mat4,
    width: u32,
    height: u32,
) -> MaterialResolvePlan {
    let w = width.max(1);
    let h = height.max(1);
    let fullscreen_pixels = (w as u64) * (h as u64);
    let mut grouped: BTreeMap<u32, Vec<VisBufResolveBox>> = BTreeMap::new();

    let w_f = w as f32;
    let h_f = h as f32;

    for obj in objects {
        if !obj.visible {
            continue;
        }
        let margin = obj.deform_margin.max(0.0);
        let bmin = [
            obj.world_min[0] - margin,
            obj.world_min[1] - margin,
            obj.world_min[2] - margin,
        ];
        let bmax = [
            obj.world_max[0] + margin,
            obj.world_max[1] + margin,
            obj.world_max[2] + margin,
        ];

        let mut any_behind_near = false;
        let mut all_behind_near = true;
        let mut all_beyond_far = true;
        let mut sx_min = f32::INFINITY;
        let mut sy_min = f32::INFINITY;
        let mut sx_max = f32::NEG_INFINITY;
        let mut sy_max = f32::NEG_INFINITY;

        for corner_mask in 0..8u32 {
            let cx = if (corner_mask & 1) == 0 {
                bmin[0]
            } else {
                bmax[0]
            };
            let cy = if (corner_mask & 2) == 0 {
                bmin[1]
            } else {
                bmax[1]
            };
            let cz = if (corner_mask & 4) == 0 {
                bmin[2]
            } else {
                bmax[2]
            };

            let clip = view_proj * Vec4::new(cx, cy, cz, 1.0);
            if clip.w <= DEFAULT_NEAR_CLIP_EPS || clip.z < 0.0 {
                any_behind_near = true;
            } else {
                all_behind_near = false;
                let ndc = clip.truncate() / clip.w;
                if ndc.z <= 1.0 {
                    all_beyond_far = false;
                }
                let sx = (ndc.x * 0.5 + 0.5) * w_f;
                let sy = (0.5 - ndc.y * 0.5) * h_f;
                sx_min = sx_min.min(sx);
                sy_min = sy_min.min(sy);
                sx_max = sx_max.max(sx);
                sy_max = sy_max.max(sy);
            }
        }

        if all_behind_near || (!any_behind_near && all_beyond_far) {
            continue;
        }

        let (min_x, min_y, max_x, max_y, camera_inside) = if any_behind_near {
            // Conservative full-viewport coverage when the object box straddles the near plane.
            (0u32, 0u32, w - 1, h - 1, true)
        } else {
            if sx_max < 0.0 || sx_min >= w_f || sy_max < 0.0 || sy_min >= h_f {
                continue;
            }
            let x0 = (sx_min.floor() as i32).clamp(0, w as i32 - 1) as u32;
            let y0 = (sy_min.floor() as i32).clamp(0, h as i32 - 1) as u32;
            let x1 = (sx_max.ceil() as i32).clamp(0, w as i32 - 1) as u32;
            let y1 = (sy_max.ceil() as i32).clamp(0, h as i32 - 1) as u32;
            (x0, y0, x1.max(x0), y1.max(y0), false)
        };

        let pixel_area = ((max_x - min_x + 1) as u64) * ((max_y - min_y + 1) as u64);
        grouped
            .entry(obj.material_id)
            .or_default()
            .push(VisBufResolveBox {
                instance_id: obj.instance_id,
                material_id: obj.material_id,
                world_min: bmin,
                world_max: bmax,
                min_x,
                min_y,
                max_x,
                max_y,
                pixel_area,
                camera_inside,
            });
    }

    let mut batches = Vec::with_capacity(grouped.len());
    let mut total_shaded_pixels = 0u64;
    let mut total_fullscreen_pixels = 0u64;

    for (material_id, boxes) in grouped {
        let mut u_min_x = w - 1;
        let mut u_min_y = h - 1;
        let mut u_max_x = 0u32;
        let mut u_max_y = 0u32;
        let mut summed_area = 0u64;

        for b in &boxes {
            u_min_x = u_min_x.min(b.min_x);
            u_min_y = u_min_y.min(b.min_y);
            u_max_x = u_max_x.max(b.max_x);
            u_max_y = u_max_y.max(b.max_y);
            summed_area = summed_area.saturating_add(b.pixel_area);
        }

        let fallback_threshold =
            ((fullscreen_pixels as f64) * (DEFAULT_FULLSCREEN_FALLBACK_RATIO as f64)) as u64;
        let use_fullscreen_fallback = summed_area >= fallback_threshold;
        let shaded_pixels = if use_fullscreen_fallback {
            u_min_x = 0;
            u_min_y = 0;
            u_max_x = w - 1;
            u_max_y = h - 1;
            fullscreen_pixels
        } else {
            summed_area
        };

        total_shaded_pixels = total_shaded_pixels.saturating_add(shaded_pixels);
        total_fullscreen_pixels = total_fullscreen_pixels.saturating_add(fullscreen_pixels);

        batches.push(MaterialResolveBatch {
            material_id,
            boxes,
            union_min_x: u_min_x,
            union_min_y: u_min_y,
            union_max_x: u_max_x,
            union_max_y: u_max_y,
            shaded_pixels,
            fullscreen_pixels,
            use_fullscreen_fallback,
        });
    }

    MaterialResolvePlan {
        width: w,
        height: h,
        batches,
        total_shaded_pixels,
        total_fullscreen_pixels,
    }
}

// ============================================================================
// Unit & Live Hardware Metal GPU Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PerspectiveCamera3D;
    use crate::gpu_visbuf_3dgs_sr::unpack_visbuf_payload;

    fn make_ortho_ndc_camera() -> Mat4 {
        // Maps x in [-1, 1], y in [-1, 1], z in [0, 1] directly to WebGPU clip space (w = 1).
        Mat4::IDENTITY
    }

    fn make_perspective_cam(eye: Vec3, target: Vec3, aspect: f32) -> Mat4 {
        let mut cam = PerspectiveCamera3D::new(eye, 60.0, aspect);
        cam.look_at(target, Vec3::Y);
        cam.view_projection_matrix()
    }

    fn push_tri(
        verts: &mut Vec<GpuVisBufVertex>,
        indices: &mut Vec<u32>,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
    ) {
        let base = verts.len() as u32;
        verts.push(GpuVisBufVertex::new(p0, [0.0, 0.0, 1.0], [0.0, 0.0]));
        verts.push(GpuVisBufVertex::new(p1, [0.0, 0.0, 1.0], [1.0, 0.0]));
        verts.push(GpuVisBufVertex::new(p2, [0.0, 0.0, 1.0], [0.5, 1.0]));
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    }

    #[test]
    fn nanite_sw_raster_wgsl_validates_on_wgpu_device() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            return;
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _rasterizer = HardwareNaniteSwRasterizer::new(device);
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "WGSL validation error on Metal/wgpu: {err:?}"
        );
    }

    #[test]
    fn nanite_sw_raster_small_clusters_match_cpu_reference_pixel_for_pixel() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let width = 64u32;
        let height = 64u32;
        let view_proj = make_perspective_cam(Vec3::new(0.0, 0.0, 6.0), Vec3::ZERO, 1.0);

        // Build two small clusters well under the 64px SW extent threshold (including a >64-tri
        // micro-meshlet cluster to exercise the 2-pass 64-thread workgroup stride up to 128 tris).
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        let mut items = Vec::new();

        // Cluster 0: 80 small non-overlapping grid triangles (exercises pass 0 [0..64] + pass 1 [64..80]).
        let first_idx_0 = indices.len() as u32;
        for i in 0..80u32 {
            let gx = (i % 10) as f32;
            let gy = (i / 10) as f32;
            let x0 = -1.6 + gx * 0.32;
            let y0 = -1.2 + gy * 0.30;
            let s = 0.24;
            push_tri(
                &mut verts,
                &mut indices,
                [x0, y0, 0.0],
                [x0 + s, y0, 0.0],
                [x0 + s * 0.5, y0 + s, 0.0],
            );
        }
        items.push(GpuSwClusterWorkItem {
            instance_id: 3,
            meshlet_id: 10,
            first_index: first_idx_0,
            tri_count: 80,
            base_vertex: 0,
            material_id: 1,
            flags: 0,
            _pad: 0,
        });

        // Cluster 1: 1 small front-facing triangle + 1 back-facing triangle.
        let first_idx_1 = indices.len() as u32;
        push_tri(
            &mut verts,
            &mut indices,
            [-0.2, -0.2, 1.2],
            [0.2, -0.2, 1.2],
            [0.0, 0.2, 1.2],
        );
        // Backfacing (CW in NDC) -> culled.
        push_tri(
            &mut verts,
            &mut indices,
            [-0.2, -0.2, 1.5],
            [0.0, 0.2, 1.5],
            [0.2, -0.2, 1.5],
        );
        items.push(GpuSwClusterWorkItem {
            instance_id: 7,
            meshlet_id: 42,
            first_index: first_idx_1,
            tri_count: 2,
            base_vertex: 0,
            material_id: 2,
            flags: 0,
            _pad: 0,
        });

        let instances = vec![GpuVisBufInstance::default(); 8];
        let config = SwRasterConfig {
            max_sw_raster_extent_px: 32.0,
            deform: GpuSwDeformParams::wind_sway(Vec3::X, 0.02, 1.25, 2.0, -2.0),
            ..Default::default()
        };

        let cpu_out = SwRasterCpuReference::rasterize(
            width, height, view_proj, &config, &items, &verts, &indices, &instances,
        );
        let gpu_out = HardwareNaniteSwRasterizer::execute_or_fallback(
            &device_wrap,
            width,
            height,
            view_proj,
            &config,
            &items,
            &verts,
            &indices,
            &instances,
        )
        .expect("GPU SW rasterizer executes cleanly");

        if cfg!(target_os = "macos") {
            assert!(
                gpu_out.used_hardware_gpu,
                "macOS Metal GPU must execute live compute rasterizer"
            );
        }

        assert_eq!(cpu_out.counters.sw_clusters_count, 2);
        assert_eq!(cpu_out.counters.hw_clusters_count, 0);
        assert_eq!(cpu_out.counters.culled_triangles_count, 1);
        assert_eq!(
            gpu_out.counters.sw_clusters_count,
            cpu_out.counters.sw_clusters_count
        );
        assert_eq!(
            gpu_out.counters.hw_clusters_count,
            cpu_out.counters.hw_clusters_count
        );
        assert_eq!(
            gpu_out.counters.culled_triangles_count,
            cpu_out.counters.culled_triangles_count
        );
        assert_eq!(gpu_out.hw_cluster_queue, cpu_out.hw_cluster_queue);
        assert_eq!(gpu_out.hw_indirect_args, cpu_out.hw_indirect_args);
        assert!(gpu_out.covered_pixel_count() > 80);

        // Pixel-for-pixel verification of depth + payload between Metal GPU and CPU reference.
        let mut depth_mismatches = 0usize;
        let mut payload_mismatches = 0usize;
        for idx in 0..(width * height) as usize {
            if gpu_out.depth_bits[idx] != cpu_out.depth_bits[idx] {
                // Allow tiny trig/FMA tolerance on Metal fast-math while ensuring exact coverage.
                let gd = gpu_out.depth_bits[idx];
                let cd = cpu_out.depth_bits[idx];
                if (gd == 0) != (cd == 0) || (f32::from_bits(gd) - f32::from_bits(cd)).abs() > 1e-5
                {
                    depth_mismatches += 1;
                }
            }
            if gpu_out.payloads[idx] != cpu_out.payloads[idx] {
                payload_mismatches += 1;
            }
        }
        assert_eq!(depth_mismatches, 0, "GPU vs CPU depth mismatch");
        assert_eq!(payload_mismatches, 0, "GPU vs CPU payload mismatch");

        // Verify VisBuffer texel conversion compatibility with gpu_visbuf_3dgs_sr.
        let texels = gpu_out.to_visbuf_texels();
        assert_eq!(texels.len(), (width * height) as usize);
        let non_empty = texels.iter().filter(|t| !t.is_empty()).count();
        assert_eq!(non_empty, gpu_out.covered_pixel_count());
    }

    #[test]
    fn nanite_sw_raster_routes_large_and_near_plane_clusters_to_hardware_queue() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let width = 128u32;
        let height = 128u32;
        let view_proj = make_perspective_cam(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, 1.0);

        let mut verts = Vec::new();
        let mut indices = Vec::new();
        let mut items = Vec::new();

        // Cluster 0: Small triangle (~12 px) -> stays in SW compute.
        let i0 = indices.len() as u32;
        push_tri(
            &mut verts,
            &mut indices,
            [-0.25, -0.25, 0.0],
            [0.25, -0.25, 0.0],
            [0.0, 0.25, 0.0],
        );
        items.push(GpuSwClusterWorkItem {
            instance_id: 1,
            meshlet_id: 0,
            first_index: i0,
            tri_count: 1,
            ..Default::default()
        });

        // Cluster 1: Large triangle (> 80 px) -> routed to HW queue (zero SW writes).
        let i1 = indices.len() as u32;
        push_tri(
            &mut verts,
            &mut indices,
            [-3.0, -3.0, 0.0],
            [3.0, -3.0, 0.0],
            [0.0, 3.0, 0.0],
        );
        items.push(GpuSwClusterWorkItem {
            instance_id: 2,
            meshlet_id: 1,
            first_index: i1,
            tri_count: 1,
            ..Default::default()
        });

        // Cluster 2: Triangle crossing the camera near plane (camera at z = 5.0, near ~ 0.1) -> HW queue.
        let i2 = indices.len() as u32;
        push_tri(
            &mut verts,
            &mut indices,
            [-0.5, -0.5, 4.0],
            [0.5, -0.5, 4.0],
            [0.0, 0.5, 5.5], // behind eye -> clip.w < 0
        );
        items.push(GpuSwClusterWorkItem {
            instance_id: 3,
            meshlet_id: 2,
            first_index: i2,
            tri_count: 1,
            ..Default::default()
        });

        let instances = vec![GpuVisBufInstance::default(); 4];
        let config = SwRasterConfig {
            max_sw_raster_extent_px: 32.0,
            ..Default::default()
        };

        let cpu_out = SwRasterCpuReference::rasterize(
            width, height, view_proj, &config, &items, &verts, &indices, &instances,
        );
        let gpu_out = HardwareNaniteSwRasterizer::execute_or_fallback(
            &device_wrap,
            width,
            height,
            view_proj,
            &config,
            &items,
            &verts,
            &indices,
            &instances,
        )
        .expect("HW routing test executes cleanly");

        assert_eq!(cpu_out.counters.sw_clusters_count, 1);
        assert_eq!(cpu_out.counters.hw_clusters_count, 2);
        assert_eq!(cpu_out.hw_cluster_queue, vec![1, 2]);
        assert_eq!(cpu_out.hw_indirect_args.instance_count, 2);
        assert_eq!(
            cpu_out.hw_indirect_args.vertex_count,
            SW_RASTER_MAX_CLUSTER_TRIS * 3
        );

        assert_eq!(gpu_out.counters.sw_clusters_count, 1);
        assert_eq!(gpu_out.counters.hw_clusters_count, 2);
        assert_eq!(gpu_out.hw_cluster_queue, vec![1, 2]);
        assert_eq!(gpu_out.hw_indirect_args, cpu_out.hw_indirect_args);

        // Verify zero SW pixels belong to hardware-routed instances 2 or 3.
        for (&d, &p) in gpu_out.depth_bits.iter().zip(&gpu_out.payloads) {
            if d != 0 {
                let (inst_id, _, _) = unpack_visbuf_payload(p);
                assert_eq!(
                    inst_id, 1,
                    "only SW cluster (instance 1) may write to SW VisBuffer"
                );
            }
        }
    }

    #[test]
    fn nanite_sw_raster_shared_edge_watertight_top_left_rule() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let width = 32u32;
        let height = 32u32;
        let view_proj = make_ortho_ndc_camera();

        // Construct a 10x10 pixel square at screen coords [10..20, 10..20] split along the exact
        // diagonal passing through pixel centers (10.5, 10.5) .. (19.5, 19.5).
        // NDC mapping: sx = (ndc_x * 0.5 + 0.5) * 32 => ndc_x = sx / 16 - 1
        //              sy = (0.5 - ndc_y * 0.5) * 32 => ndc_y = 1 - sy / 16
        let to_ndc = |sx: f32, sy: f32, z: f32| [sx / 16.0 - 1.0, 1.0 - sy / 16.0, z];

        let mut verts = Vec::new();
        let mut indices = Vec::new();

        // Tri A (lower-left half of square): (10, 20) -> (20, 20) -> (10, 10)
        // Wait: in top-down screen space, (10,20) is bottom-left, (20,20) is bottom-right, (10,10) is top-left.
        // In NDC (+Y up): (-0.375, -0.25) -> (0.25, -0.25) -> (-0.375, 0.375) is CCW (front-facing).
        push_tri(
            &mut verts,
            &mut indices,
            to_ndc(10.0, 20.0, 0.5),
            to_ndc(20.0, 20.0, 0.5),
            to_ndc(10.0, 10.0, 0.5),
        );
        // Tri B (upper-right half sharing diagonal (20,20) <-> (10,10)):
        // (20, 20) -> (20, 10) -> (10, 10) is CCW in NDC (front-facing).
        push_tri(
            &mut verts,
            &mut indices,
            to_ndc(20.0, 20.0, 0.5),
            to_ndc(20.0, 10.0, 0.5),
            to_ndc(10.0, 10.0, 0.5),
        );

        let items = [GpuSwClusterWorkItem {
            instance_id: 5,
            meshlet_id: 1,
            first_index: 0,
            tri_count: 2,
            ..Default::default()
        }];
        let instances = vec![GpuVisBufInstance::default(); 6];
        let config = SwRasterConfig {
            max_sw_raster_extent_px: 32.0,
            ..Default::default()
        };

        let cpu_out = SwRasterCpuReference::rasterize(
            width, height, view_proj, &config, &items, &verts, &indices, &instances,
        );
        let gpu_out = HardwareNaniteSwRasterizer::execute_or_fallback(
            &device_wrap,
            width,
            height,
            view_proj,
            &config,
            &items,
            &verts,
            &indices,
            &instances,
        )
        .expect("watertight shared-edge test executes cleanly");

        // Every pixel inside [10..20, 10..20] = 100 pixels must be covered with ZERO cracks
        // AND ZERO double-hits on the diagonal (sw_pixels_written == 100, contested == 0).
        assert_eq!(cpu_out.covered_pixel_count(), 100);
        assert_eq!(cpu_out.counters.sw_pixels_written, 100);
        assert_eq!(cpu_out.counters.contested_pixels_count, 0);

        assert_eq!(gpu_out.covered_pixel_count(), 100);
        assert_eq!(gpu_out.counters.sw_pixels_written, 100);
        assert_eq!(gpu_out.counters.contested_pixels_count, 0);

        // Verify exact ownership on diagonal pixel centers (x == y in 10..20).
        for k in 10..20u32 {
            let (_, payload) = gpu_out
                .pixel_at(k, k)
                .expect("diagonal pixel must be covered");
            let (_, _, prim_id) = unpack_visbuf_payload(payload);
            let (_, cpu_payload) = cpu_out.pixel_at(k, k).expect("cpu diagonal covered");
            assert_eq!(payload, cpu_payload);
            assert!(prim_id == 0 || prim_id == 1);
        }
    }

    #[test]
    fn nanite_sw_raster_overlapping_depth_ordering_closer_always_wins() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let width = 32u32;
        let height = 32u32;
        let view_proj = make_ortho_ndc_camera();
        let to_ndc = |sx: f32, sy: f32, z: f32| [sx / 16.0 - 1.0, 1.0 - sy / 16.0, z];

        let mut verts = Vec::new();
        let mut indices = Vec::new();

        // Farther triangle (z = 0.8, rev_z = 0.2) written first -> prim_id 0.
        push_tri(
            &mut verts,
            &mut indices,
            to_ndc(8.0, 24.0, 0.8),
            to_ndc(24.0, 24.0, 0.8),
            to_ndc(16.0, 8.0, 0.8),
        );
        // Middle triangle (z = 0.5, rev_z = 0.5) -> prim_id 1.
        push_tri(
            &mut verts,
            &mut indices,
            to_ndc(10.0, 22.0, 0.5),
            to_ndc(22.0, 22.0, 0.5),
            to_ndc(16.0, 10.0, 0.5),
        );
        // Closest triangle (z = 0.2, rev_z = 0.8) -> prim_id 2.
        push_tri(
            &mut verts,
            &mut indices,
            to_ndc(12.0, 20.0, 0.2),
            to_ndc(20.0, 20.0, 0.2),
            to_ndc(16.0, 12.0, 0.2),
        );

        let items = [GpuSwClusterWorkItem {
            instance_id: 9,
            meshlet_id: 3,
            first_index: 0,
            tri_count: 3,
            ..Default::default()
        }];
        let instances = vec![GpuVisBufInstance::default(); 10];
        let config = SwRasterConfig::default();

        let cpu_out = SwRasterCpuReference::rasterize(
            width, height, view_proj, &config, &items, &verts, &indices, &instances,
        );
        let gpu_out = HardwareNaniteSwRasterizer::execute_or_fallback(
            &device_wrap,
            width,
            height,
            view_proj,
            &config,
            &items,
            &verts,
            &indices,
            &instances,
        )
        .expect("overlapping depth test executes cleanly");

        // Center pixel (16, 17) is covered by all 3 triangles -> closest (prim_id 2, rev_z = 0.8) MUST win.
        let (gpu_rev_z, gpu_payload) = gpu_out.pixel_at(16, 17).expect("center covered");
        let (cpu_rev_z, cpu_payload) = cpu_out.pixel_at(16, 17).expect("cpu center covered");
        assert!(
            (gpu_rev_z - 0.8).abs() < 1e-4,
            "expected rev_z ~0.8, got {gpu_rev_z}"
        );
        assert!((cpu_rev_z - 0.8).abs() < 1e-4);
        assert_eq!(unpack_visbuf_payload(gpu_payload), (9, 3, 2));
        assert_eq!(gpu_payload, cpu_payload);
        // Also verify deterministic Phase-1 contested payload overwrite across the workgroupBarrier:
        // pass 0 (tri 0) writes z = 0.8, and pass 1 (tri 64, strictly after pass 0's barrier)
        // writes closer z = 0.2 over the exact same pixels, forcing contested_pixels_count > 0 on GPU.
        assert!(cpu_out.counters.contested_pixels_count > 0);
        assert_eq!(gpu_out.payloads, cpu_out.payloads);
        for (&gd, &cd) in gpu_out.depth_bits.iter().zip(&cpu_out.depth_bits) {
            assert_eq!(gd == 0, cd == 0, "exact coverage mismatch");
            assert!(
                gd.abs_diff(cd) <= 2,
                "depth ULP diff too large: {gd} vs {cd}"
            );
        }

        let mut verts2 = Vec::new();
        let mut indices2 = Vec::new();
        // 64 far triangles (only tri 0 covers [12..20, 12..20], tris 1..64 are degenerate/culled).
        push_tri(
            &mut verts2,
            &mut indices2,
            to_ndc(12.0, 20.0, 0.8),
            to_ndc(20.0, 20.0, 0.8),
            to_ndc(16.0, 12.0, 0.8),
        );
        for _ in 1..64u32 {
            push_tri(
                &mut verts2,
                &mut indices2,
                [0.0, 0.0, 2.0],
                [0.0, 0.0, 2.0],
                [0.0, 0.0, 2.0],
            );
        }
        // Tri 64 (pass 1): closer triangle at z = 0.2 overlapping tri 0.
        push_tri(
            &mut verts2,
            &mut indices2,
            to_ndc(12.0, 20.0, 0.2),
            to_ndc(20.0, 20.0, 0.2),
            to_ndc(16.0, 12.0, 0.2),
        );
        let items2 = [GpuSwClusterWorkItem {
            instance_id: 4,
            meshlet_id: 2,
            first_index: 0,
            tri_count: 65,
            ..Default::default()
        }];
        let gpu_out2 = HardwareNaniteSwRasterizer::execute_or_fallback(
            &device_wrap,
            width,
            height,
            view_proj,
            &config,
            &items2,
            &verts2,
            &indices2,
            &instances,
        )
        .expect("2-pass contested depth test executes cleanly");
        let (rev_z2, payload2) = gpu_out2.pixel_at(16, 17).expect("center covered");
        assert!((rev_z2 - 0.8).abs() < 1e-4);
        // Tri 64 encodes meshlet_id = 2 + (64 >> 6) = 3, prim_id = 64 & 63 = 0.
        assert_eq!(unpack_visbuf_payload(payload2), (4, 3, 0));
        assert!(
            gpu_out2.counters.contested_pixels_count > 0,
            "pass 1 closer triangle must trigger Phase-1 contested payload path on GPU"
        );
    }

    #[test]
    fn nanite_sw_raster_material_resolve_boxes_shrink_shaded_footprint() {
        let view_proj = make_perspective_cam(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, 16.0 / 9.0);
        let width = 1280u32;
        let height = 720u32;

        let objects = [
            // Material 0: small object on left
            ResolveObjectBounds {
                instance_id: 0,
                material_id: 0,
                world_min: [-4.0, -0.5, -0.5],
                world_max: [-3.0, 0.5, 0.5],
                deform_margin: 0.05,
                visible: true,
            },
            // Material 1: small object on right
            ResolveObjectBounds {
                instance_id: 1,
                material_id: 1,
                world_min: [3.0, -0.5, -0.5],
                world_max: [4.0, 0.5, 0.5],
                deform_margin: 0.0,
                visible: true,
            },
            // Culled object -> ignored
            ResolveObjectBounds {
                instance_id: 2,
                material_id: 2,
                world_min: [-1.0, -1.0, -1.0],
                world_max: [1.0, 1.0, 1.0],
                deform_margin: 0.0,
                visible: false,
            },
            // Offscreen object behind camera -> ignored
            ResolveObjectBounds {
                instance_id: 3,
                material_id: 3,
                world_min: [-1.0, -1.0, 20.0],
                world_max: [1.0, 1.0, 22.0],
                deform_margin: 0.0,
                visible: true,
            },
        ];

        let plan = build_material_resolve_boxes(&objects, view_proj, width, height);
        assert_eq!(
            plan.batches.len(),
            2,
            "only 2 visible on-screen material batches"
        );
        assert!(!plan.batches[0].use_fullscreen_fallback);
        assert!(!plan.batches[1].use_fullscreen_fallback);
        assert!(
            plan.total_shaded_pixels < plan.total_fullscreen_pixels / 10,
            "bounding-box resolve must shrink shaded pixels dramatically: {} vs {}",
            plan.total_shaded_pixels,
            plan.total_fullscreen_pixels
        );
        assert!(plan.pixel_savings_ratio() > 0.90);

        // Verify camera-inside-AABB triggers conservative fullscreen fallback for that object.
        let inside_obj = [ResolveObjectBounds {
            instance_id: 10,
            material_id: 9,
            world_min: [-2.0, -2.0, 8.0],
            world_max: [2.0, 2.0, 12.0], // encloses camera at (0, 0, 10)
            deform_margin: 0.0,
            visible: true,
        }];
        let inside_plan = build_material_resolve_boxes(&inside_obj, view_proj, width, height);
        assert_eq!(inside_plan.batches.len(), 1);
        assert!(inside_plan.batches[0].boxes[0].camera_inside);
        assert!(inside_plan.batches[0].use_fullscreen_fallback);
        assert_eq!(
            inside_plan.batches[0].shaded_pixels,
            (width as u64) * (height as u64)
        );
    }

    #[test]
    fn nanite_sw_raster_unified_tree_wind_attrib_matches_gpu_and_cpu() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let width = 48u32;
        let height = 48u32;
        let view_proj = make_perspective_cam(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO, 1.0);

        let mut verts = Vec::new();
        let mut indices = Vec::new();
        push_tri(
            &mut verts,
            &mut indices,
            [-0.25, -0.25, 0.0],
            [0.25, -0.25, 0.0],
            [0.0, 0.25, 0.0],
        );
        let items = [GpuSwClusterWorkItem {
            instance_id: 0,
            meshlet_id: 1,
            first_index: 0,
            tri_count: 1,
            base_vertex: 0,
            material_id: 0,
            flags: pack_tree_wind_cluster_flags(3, 0.35, 0.8),
            _pad: 0,
        }];
        let instances = [GpuVisBufInstance::default()];
        let config = SwRasterConfig {
            max_sw_raster_extent_px: 32.0,
            deform: GpuSwDeformParams::wind_sway(Vec3::X, 0.05, 0.9, 1.5, -1.0),
            ..Default::default()
        };

        let cpu_out = SwRasterCpuReference::rasterize(
            width, height, view_proj, &config, &items, &verts, &indices, &instances,
        );
        let gpu_out = HardwareNaniteSwRasterizer::execute_or_fallback(
            &device_wrap,
            width,
            height,
            view_proj,
            &config,
            &items,
            &verts,
            &indices,
            &instances,
        )
        .expect("hierarchical tree wind SW raster executes cleanly");

        assert!(gpu_out.covered_pixel_count() > 0);
        assert_eq!(gpu_out.payloads, cpu_out.payloads);
    }
}
