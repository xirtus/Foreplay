// SPDX-License-Identifier: MPL-2.0
//! V2 Hardware GPU Visibility Buffer, Hybrid 3D Gaussian Splatting (3DGS),
//! and Portable Vendor-Free WGSL Super-Resolution (`ForeplaySR`).
//!
//! Covers Roadmap Waves 21 & 22 (`#166–#178`, `#253–#262`, `#313`) in clean-room,
//! zero-`unsafe`, deterministic Rust + `wgpu 30` WGSL compute/render pipelines:
//!
//! 1. **Hardware Two-Phase Meshlet Culler + 64-Bit `VisBuffer` & Inline `.fntc` Resolve (`#166–#172`):**
//!    - [`GPU_VISBUF_CULL_RESOLVE_WGSL`] & [`GPU_VISBUF_RASTER_WGSL`]:
//!      - `cs_cull_meshlets_hiz`: GPU-driven frustum sphere, normal-cone backface, and
//!        previous-frame Hi-Z mip pyramid occlusion culling with atomic indirect compaction
//!        into [`GpuIndirectDrawIndexedArgs`] and [`GpuDispatchIndirectArgs`].
//!      - Single-draw indirect hardware rasterizer (`vs_visbuf_raster` / `fs_visbuf_raster`)
//!        writing packed 64-bit `(depth_bits, instance_id[14] | meshlet_id[12] | prim_id[6])`
//!        visibility texels.
//!      - `cs_resolve_visbuffer_pbr`: Zero-overdraw material resolve (1 invocation per
//!        visible pixel) computing analytic perspective-correct barycentrics and partial UV
//!        derivatives (`ddx`/`ddy`), staging 12.28 KiB `.fntc` FP16 MLP weights into
//!        `var<workgroup>`, and writing HDR linear lighting.
//!    - [`HardwareVisBufferDispatcher`]: executes on real `wgpu::Device` (Metal/Vulkan/DX12)
//!      with bit-accurate CPU software mirror when no GPU adapter is available.
//!
//! 2. **Hybrid 3D Gaussian Splatting (3DGS) + `VisBuffer` Depth-Accurate Compositor (`#253–#260`):**
//!    - [`GaussianSplat3D`], [`ProjectedSplat2D`], [`eval_sh_deg3_rgb`],
//!      [`radix_sort_splat_depth_keys`], [`project_and_sort_3dgs_splats`],
//!      [`composite_3dgs_over_visbuffer`], and [`HYBRID_3DGS_COMPOSITE_WGSL`].
//!    - Reconstructs 3D covariance $\Sigma = R(q) \operatorname{diag}(s^2) R(q)^T$, projects
//!      via perspective Jacobian $\Sigma_{2D} = J W \Sigma W^T J^T + 0.3 I$, evaluates
//!      Degree 0..=3 Spherical Harmonics (`16` RGB coefficients), sorts front-to-back in
//!      $O(N)$ linear time via 32-bit IEEE float-to-sortable-uint radix sort, and composites
//!      alpha-transmittance depth-tested against the opaque `VisBuffer` with early termination
//!      at $T < 1/255$.
//!
//! 3. **Portable Vendor-Free WGSL Spatial-Temporal Super-Resolution (`ForeplaySR` — `#313`):**
//!    - [`ForeplaySrConfig`], [`ForeplaySrHistoryBuffer`], [`ForeplaySrUpscaler`],
//!      [`halton_jitter_2_3`], and [`FOREPLAY_SR_WGSL`].
//!    - Combines Halton `(2, 3)` camera sub-pixel jitter, motion-vector reprojection, YCoCg
//!      3×3 neighborhood variance AABB clipping, sub-pixel Lanczos-2 upsampling, and RCAS
//!      contrast-adaptive sharpening on `wgpu::Device` and CPU.

use std::f32::consts::PI;

use bevy_math::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use wgpu::util::DeviceExt;

use crate::gpu_scratch::{GpuAllocMetrics, GpuBufferPool, Texture2DKey, bgl_texture};
use crate::meshlet::{HiZPyramid, build_meshlets};
use crate::ntc::{
    CH_AO, CH_DIFFUSE_B, CH_DIFFUSE_G, CH_DIFFUSE_R, CH_METALNESS, CH_NORMAL_X, CH_NORMAL_Y,
    CH_NORMAL_Z, CH_ROUGHNESS, FNTC_MLP_PACKED_U32_LEN, FntcMlpWeights, MLP_IN_DIM, evaluate_mlp,
};
use crate::pipeline::Frustum;
use crate::rays_house::RaysHouseSurface;
use crate::{PerspectiveCamera3D, RenderHardwareError, WgpuRenderDevice};

// ============================================================================
// 1. Hardware GPU VisBuffer Cull & Resolve (`#166–#172`)
// ============================================================================

/// Maximum triangles per VisBuffer micro-meshlet so `prim_id` fits losslessly in 6 bits (`0..=63`).
pub const MAX_VISBUF_MESHLET_TRIS: usize = 64;

/// Bit width of `instance_id` inside packed 32-bit VisBuffer payload (`0..=16_383`).
pub const VISBUF_INSTANCE_BITS: u32 = 14;
/// Bit width of `meshlet_id` inside packed 32-bit VisBuffer payload (`0..=4_095`).
pub const VISBUF_MESHLET_BITS: u32 = 12;
/// Bit width of `prim_id` inside packed 32-bit VisBuffer payload (`0..=63`).
pub const VISBUF_PRIM_BITS: u32 = 6;

const VISBUF_INSTANCE_MASK: u32 = (1 << VISBUF_INSTANCE_BITS) - 1;
const VISBUF_MESHLET_MASK: u32 = (1 << VISBUF_MESHLET_BITS) - 1;
const VISBUF_PRIM_MASK: u32 = (1 << VISBUF_PRIM_BITS) - 1;

/// IEEE-754 bit pattern for cleared normalized depth (`1.0_f32`).
pub const VISBUF_CLEAR_DEPTH_BITS: u32 = 0x3F80_0000;
/// Sentinel 32-bit payload indicating an untouched/sky VisBuffer texel.
pub const VISBUF_CLEAR_PAYLOAD: u32 = u32::MAX;

/// Pack `(instance_id[14] | meshlet_id[12] | prim_id[6])` into a 32-bit VisBuffer payload.
#[inline]
#[must_use]
pub const fn pack_visbuf_payload(instance_id: u32, meshlet_id: u32, prim_id: u32) -> u32 {
    ((instance_id & VISBUF_INSTANCE_MASK) << 18)
        | ((meshlet_id & VISBUF_MESHLET_MASK) << 6)
        | (prim_id & VISBUF_PRIM_MASK)
}

/// Unpack a 32-bit VisBuffer payload into `(instance_id, meshlet_id, prim_id)`.
#[inline]
#[must_use]
pub const fn unpack_visbuf_payload(payload: u32) -> (u32, u32, u32) {
    let instance_id = (payload >> 18) & VISBUF_INSTANCE_MASK;
    let meshlet_id = (payload >> 6) & VISBUF_MESHLET_MASK;
    let prim_id = payload & VISBUF_PRIM_MASK;
    (instance_id, meshlet_id, prim_id)
}

/// Packed 64-bit Visibility Buffer texel: `(u32 depth_bits, u32 payload)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuVisBufferTexel {
    pub depth_bits: u32,
    pub payload: u32,
}

impl Default for GpuVisBufferTexel {
    fn default() -> Self {
        Self {
            depth_bits: VISBUF_CLEAR_DEPTH_BITS,
            payload: VISBUF_CLEAR_PAYLOAD,
        }
    }
}

impl GpuVisBufferTexel {
    /// Construct a populated VisBuffer texel from normalized `[0.0, 1.0]` depth and visibility IDs.
    #[inline]
    #[must_use]
    pub fn from_depth_ids(depth: f32, instance_id: u32, meshlet_id: u32, prim_id: u32) -> Self {
        Self {
            depth_bits: depth.clamp(0.0, 1.0).to_bits(),
            payload: pack_visbuf_payload(instance_id, meshlet_id, prim_id),
        }
    }

    /// Returns `true` when this texel contains no geometry hit.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.depth_bits >= VISBUF_CLEAR_DEPTH_BITS
    }

    /// Decode normalized `[0.0, 1.0]` depth.
    #[inline]
    #[must_use]
    pub fn depth(self) -> f32 {
        f32::from_bits(self.depth_bits)
    }

    /// Decode `(instance_id, meshlet_id, prim_id)` if non-empty.
    #[inline]
    #[must_use]
    pub const fn decode_ids(self) -> Option<(u32, u32, u32)> {
        if self.is_empty() {
            None
        } else {
            Some(unpack_visbuf_payload(self.payload))
        }
    }
}

/// GPU-packed meshlet culling + indirect draw descriptor (96 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuMeshletCullDesc {
    /// `xyz` = bounding sphere center in world space, `w` = radius.
    pub sphere: [f32; 4],
    /// `xyz` = unit normal-cone axis in world space, `w` = cone cutoff (`<= 0.0` disables backface cull).
    pub cone: [f32; 4],
    /// `xyz` = world-space AABB min corner, `w` = padding.
    pub bounds_min: [f32; 4],
    /// `xyz` = world-space AABB max corner, `w` = padding.
    pub bounds_max: [f32; 4],
    /// `[index_count, first_index, base_vertex_bits, instance_id]`.
    pub draw_info: [u32; 4],
    /// `[meshlet_id, material_id, tri_count, first_instance]`.
    pub meshlet_info: [u32; 4],
}

/// Hardware `DrawIndexedIndirectArgs` layout (20 bytes, matches `wgpu` / Vulkan / Metal / DX12).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuIndirectDrawIndexedArgs {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}

/// Hardware `DispatchIndirectArgs` layout (12 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuDispatchIndirectArgs {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

/// Atomic culling telemetry produced on GPU by `cs_cull_meshlets_hiz`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuVisBufCullStats {
    pub surviving_count: u32,
    pub culled_frustum_count: u32,
    pub culled_backface_count: u32,
    pub culled_hiz_count: u32,
}

/// Combined indirect command + atomic stats header written by `cs_cull_meshlets_hiz` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuCullIndirectHeader {
    /// Hardware `DrawIndirectArgs` at byte offset `0`.
    draw_vertex_count: u32,
    draw_instance_count: u32,
    draw_first_vertex: u32,
    draw_first_instance: u32,
    /// Hardware `DispatchIndirectArgs` at byte offset `16`.
    dispatch_x: u32,
    dispatch_y: u32,
    dispatch_z: u32,
    _pad0: u32,
    /// Telemetry counters at byte offset `32`.
    stats: GpuVisBufCullStats,
}

impl Default for GpuCullIndirectHeader {
    fn default() -> Self {
        Self {
            draw_vertex_count: (MAX_VISBUF_MESHLET_TRIS as u32) * 3,
            draw_instance_count: 0,
            draw_first_vertex: 0,
            draw_first_instance: 0,
            dispatch_x: 0,
            dispatch_y: 1,
            dispatch_z: 1,
            _pad0: 0,
            stats: GpuVisBufCullStats::default(),
        }
    }
}

/// Vertex layout pulled by VisBuffer rasterization and `cs_resolve_visbuffer_pbr` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuVisBufVertex {
    pub position: [f32; 3],
    pub _pad0: f32,
    pub normal: [f32; 3],
    pub _pad1: f32,
    pub uv: [f32; 2],
    pub _pad2: [f32; 2],
}

impl GpuVisBufVertex {
    /// Construct a VisBuffer vertex.
    #[inline]
    #[must_use]
    pub const fn new(position: [f32; 3], normal: [f32; 3], uv: [f32; 2]) -> Self {
        Self {
            position,
            _pad0: 0.0,
            normal,
            _pad1: 0.0,
            uv,
            _pad2: [0.0, 0.0],
        }
    }
}

/// Per-instance transform and inline PBR / `.fntc` parameters (112 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuVisBufInstance {
    pub model: [[f32; 4]; 4],
    pub albedo_roughness: [f32; 4],
    pub emissive_metallic: [f32; 4],
    /// `[use_fntc (0|1), material_id, 0, 0]`.
    pub material_params: [u32; 4],
}

impl Default for GpuVisBufInstance {
    fn default() -> Self {
        Self {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            albedo_roughness: [0.8, 0.8, 0.8, 0.4],
            emissive_metallic: [0.0, 0.0, 0.0, 0.0],
            material_params: [0, 0, 0, 0],
        }
    }
}

/// Uniform buffer layout for `cs_cull_meshlets_hiz` (448 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuVisBufCullUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub planes: [[f32; 4]; 6],
    pub camera_pos_count: [f32; 4],
    pub viewport_hiz: [u32; 4],
    pub hiz_mip_descs: [[u32; 4]; 16],
}

/// Uniform buffer layout for `cs_resolve_visbuffer_pbr` (144 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuVisBufResolveUniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos_exposure: [f32; 4],
    light_dir_energy: [f32; 4],
    light_color_pad: [f32; 4],
    /// `[width, height, vis_row_stride_texels, force_procedural]`.
    viewport_params: [u32; 4],
}

/// Atomic resolve counters emitted by `cs_resolve_visbuffer_pbr`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuVisBufResolveStats {
    pub pixels_shaded: u32,
    pub background_pixels: u32,
    pub fntc_pixels: u32,
    pub procedural_pixels: u32,
}

/// Output produced by [`HardwareVisBufferDispatcher`].
#[derive(Clone, Debug, PartialEq)]
pub struct GpuVisBufFrameOutput {
    pub width: u32,
    pub height: u32,
    pub cull_stats: GpuVisBufCullStats,
    pub resolve_stats: GpuVisBufResolveStats,
    pub indirect_draws: Vec<GpuIndirectDrawIndexedArgs>,
    pub dispatch_indirect: GpuDispatchIndirectArgs,
    pub visbuf_texels: Vec<GpuVisBufferTexel>,
    pub hdr_rgba: Vec<[f32; 4]>,
    pub overdraw_waste_ratio: f32,
    pub used_hardware_gpu: bool,
}

/// Flattened Hi-Z mip pyramid payload suitable for GPU storage upload.
#[derive(Clone, Debug, Default)]
struct FlatHiZPayload {
    data: Vec<f32>,
    mip_count: u32,
    descs: [[u32; 4]; 16],
}

impl FlatHiZPayload {
    fn from_pyramid(hiz: &HiZPyramid) -> Self {
        let mut data = Vec::new();
        let mut descs = [[0u32; 4]; 16];
        let count = hiz.mip_count().min(16);
        for (lvl, desc) in descs.iter_mut().enumerate().take(count) {
            let (mw, mh) = hiz.mip_dimensions(lvl).unwrap_or((1, 1));
            let offset = data.len() as u32;
            *desc = [mw, mh, offset, 0];
            for y in 0..mh {
                for x in 0..mw {
                    data.push(hiz.sample_mip(lvl, x, y));
                }
            }
        }
        if data.is_empty() {
            data.push(1.0);
        }
        Self {
            data,
            mip_count: count.max(1) as u32,
            descs,
        }
    }
}

/// Build `<= 64`-triangle hardware VisBuffer meshlet descriptors from indexed geometry
/// and an instance transform.
#[must_use]
pub fn build_visbuf_meshlets(
    vertices: &[GpuVisBufVertex],
    indices: &[u32],
    instance_id: u32,
    material_id: u32,
    model_matrix: Mat4,
) -> (Vec<GpuMeshletCullDesc>, Vec<u32>) {
    if vertices.is_empty() || indices.len() < 3 {
        return (Vec::new(), Vec::new());
    }

    let world_positions: Vec<[f32; 3]> = vertices
        .iter()
        .map(|v| {
            model_matrix
                .transform_point3(Vec3::from_array(v.position))
                .to_array()
        })
        .collect();

    // Use `meshlet.rs::build_meshlets` first for spatial clustering, then split any cluster
    // exceeding 64 triangles so 6-bit `prim_id` (`0..=63`) addresses every triangle losslessly.
    let base_meshlets = build_meshlets(&world_positions, indices);
    let chunk_count = base_meshlets
        .iter()
        .map(|m| m.triangles.len().div_ceil(MAX_VISBUF_MESHLET_TRIS))
        .sum();
    let mut descs = Vec::with_capacity(chunk_count);
    let mut flat_indices = Vec::with_capacity(indices.len());
    let mut face_normals = [Vec3::ZERO; MAX_VISBUF_MESHLET_TRIS];
    let mut meshlet_counter = 0u32;

    for bm in &base_meshlets {
        for chunk in bm.triangles.chunks(MAX_VISBUF_MESHLET_TRIS) {
            let first_index = flat_indices.len() as u32;
            let mut bmin = Vec3::splat(f32::INFINITY);
            let mut bmax = Vec3::splat(f32::NEG_INFINITY);
            let mut center = Vec3::ZERO;
            let mut vert_count = 0u32;
            let mut avg_n = Vec3::ZERO;
            let mut face_count = 0;

            for tri in chunk {
                let g0 = bm.vertices[tri[0] as usize];
                let g1 = bm.vertices[tri[1] as usize];
                let g2 = bm.vertices[tri[2] as usize];
                flat_indices.extend_from_slice(&[g0, g1, g2]);

                let p0 = Vec3::from_array(world_positions[g0 as usize]);
                let p1 = Vec3::from_array(world_positions[g1 as usize]);
                let p2 = Vec3::from_array(world_positions[g2 as usize]);
                for p in [p0, p1, p2] {
                    bmin = bmin.min(p);
                    bmax = bmax.max(p);
                    center += p;
                    vert_count += 1;
                }
                let fn_vec = (p1 - p0).cross(p2 - p0).normalize_or_zero();
                if fn_vec.length_squared() > 1e-8 {
                    avg_n += fn_vec;
                    face_normals[face_count] = fn_vec;
                    face_count += 1;
                }
            }

            if vert_count > 0 {
                center /= vert_count as f32;
            }
            let mut r_sq = 0.0_f32;
            for &gi in &flat_indices[first_index as usize..] {
                let p = Vec3::from_array(world_positions[gi as usize]);
                r_sq = r_sq.max(center.distance_squared(p));
            }
            let radius = r_sq.sqrt().max(1e-4);

            let (axis, cutoff) = if avg_n.length_squared() > 1e-8 {
                let ax = avg_n.normalize();
                let mut min_dot = 1.0_f32;
                for fn_vec in &face_normals[..face_count] {
                    min_dot = min_dot.min(ax.dot(*fn_vec));
                }
                (ax, min_dot.clamp(-1.0, 1.0))
            } else {
                (Vec3::Y, -1.0)
            };

            let tri_count = chunk.len() as u32;
            let index_count = tri_count * 3;
            descs.push(GpuMeshletCullDesc {
                sphere: [center.x, center.y, center.z, radius],
                cone: [axis.x, axis.y, axis.z, cutoff],
                bounds_min: [bmin.x, bmin.y, bmin.z, 0.0],
                bounds_max: [bmax.x, bmax.y, bmax.z, 0.0],
                draw_info: [index_count, first_index, 0, instance_id],
                meshlet_info: [meshlet_counter, material_id, tri_count, 0],
            });
            meshlet_counter = meshlet_counter.saturating_add(1);
        }
    }

    (descs, flat_indices)
}

/// Maximum storage buffers bound by any single shader module or compute/render stage in
/// `gpu_visbuf_3dgs_sr` (WebGPU core limit is `8`).
pub const GPU_VISBUF_3DGS_MAX_STORAGE_BUFFERS_PER_STAGE: u32 = 7;

const _: () = assert!(GPU_VISBUF_3DGS_MAX_STORAGE_BUFFERS_PER_STAGE <= 8);

/// WGSL compute shader implementing Two-Phase GPU Meshlet Culling (`cs_cull_meshlets_hiz`,
/// 5 storage buffers <= 8 WebGPU core limit).
pub const GPU_VISBUF_CULL_WGSL: &str = r#"
struct GpuMeshletCullDesc {
    sphere: vec4<f32>,
    cone: vec4<f32>,
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
    draw_info: vec4<u32>,
    meshlet_info: vec4<u32>,
};

struct GpuIndirectDrawIndexedArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct GpuCullIndirectHeader {
    draw_vertex_count: u32,
    draw_instance_count: atomic<u32>,
    draw_first_vertex: u32,
    draw_first_instance: u32,
    dispatch_x: atomic<u32>,
    dispatch_y: u32,
    dispatch_z: u32,
    _pad0: u32,
    surviving_count: atomic<u32>,
    culled_frustum_count: atomic<u32>,
    culled_backface_count: atomic<u32>,
    culled_hiz_count: atomic<u32>,
};

struct CullUniforms {
    view_proj: mat4x4<f32>,
    planes: array<vec4<f32>, 6>,
    camera_pos_count: vec4<f32>,
    viewport_hiz: vec4<u32>,
    hiz_mip_descs: array<vec4<u32>, 16>,
};

@group(0) @binding(0) var<uniform> u_cull: CullUniforms;
@group(0) @binding(1) var<storage, read> in_meshlets: array<GpuMeshletCullDesc>;
@group(0) @binding(2) var<storage, read> in_hiz_mips: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_indirect_draws: array<GpuIndirectDrawIndexedArgs>;
@group(0) @binding(4) var<storage, read_write> out_surviving_ids: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_header: GpuCullIndirectHeader;

fn sample_hiz_mip_texel(mip: u32, x: u32, y: u32) -> f32 {
    let desc = u_cull.hiz_mip_descs[mip];
    let mw = max(desc.x, 1u);
    let mh = max(desc.y, 1u);
    let offset = desc.z;
    let cx = min(x, mw - 1u);
    let cy = min(y, mh - 1u);
    return in_hiz_mips[offset + cy * mw + cx];
}

fn is_aabb_hiz_occluded(bmin: vec3<f32>, bmax: vec3<f32>) -> bool {
    let mip_count = max(u_cull.viewport_hiz.w, 1u);
    let base_w = max(u_cull.viewport_hiz.x, 1u);
    let base_h = max(u_cull.viewport_hiz.y, 1u);

    var ndc_min_x = 1e9;
    var ndc_max_x = -1e9;
    var ndc_min_y = 1e9;
    var ndc_max_y = -1e9;
    var min_z = 1e9;

    for (var i = 0u; i < 8u; i += 1u) {
        let cx = select(bmin.x, bmax.x, (i & 1u) != 0u);
        let cy = select(bmin.y, bmax.y, (i & 2u) != 0u);
        let cz = select(bmin.z, bmax.z, (i & 4u) != 0u);
        let clip = u_cull.view_proj * vec4<f32>(cx, cy, cz, 1.0);
        if (clip.w <= 1e-6) {
            return false;
        }
        let ndc = clip.xyz / clip.w;
        if (ndc.z <= 0.0) {
            return false;
        }
        ndc_min_x = min(ndc_min_x, ndc.x);
        ndc_max_x = max(ndc_max_x, ndc.x);
        ndc_min_y = min(ndc_min_y, ndc.y);
        ndc_max_y = max(ndc_max_y, ndc.y);
        min_z = min(min_z, ndc.z);
    }

    if (ndc_max_x < -1.0 || ndc_min_x > 1.0 || ndc_max_y < -1.0 || ndc_min_y > 1.0 || min_z > 1.0) {
        return true;
    }

    let w_f = f32(base_w);
    let h_f = f32(base_h);
    let sx0 = u32(floor((clamp(ndc_min_x, -1.0, 1.0) * 0.5 + 0.5) * w_f));
    let sx1 = u32(ceil((clamp(ndc_max_x, -1.0, 1.0) * 0.5 + 0.5) * w_f));
    let sy0 = u32(floor((1.0 - (clamp(ndc_max_y, -1.0, 1.0) * 0.5 + 0.5)) * h_f));
    let sy1 = u32(ceil((1.0 - (clamp(ndc_min_y, -1.0, 1.0) * 0.5 + 0.5)) * h_f));

    let min_px = min(sx0, base_w - 1u);
    let max_px = clamp(sx1, min_px, base_w - 1u);
    let min_py = min(sy0, base_h - 1u);
    let max_py = clamp(sy1, min_py, base_h - 1u);

    let span = max(max_px - min_px + 1u, max_py - min_py + 1u);
    var mip: u32 = 0u;
    while ((1u << mip) < span && mip + 1u < mip_count) {
        mip += 1u;
    }
    mip = min(mip, mip_count - 1u);

    let desc = u_cull.hiz_mip_descs[mip];
    let mw = max(desc.x, 1u);
    let mh = max(desc.y, 1u);
    let mx0 = min(min_px >> mip, mw - 1u);
    let my0 = min(min_py >> mip, mh - 1u);
    let mx1 = min(max_px >> mip, mw - 1u);
    let my1 = min(max_py >> mip, mh - 1u);

    var hiz_max = 0.0;
    for (var my = my0; my <= my1; my += 1u) {
        for (var mx = mx0; mx <= mx1; mx += 1u) {
            hiz_max = max(hiz_max, sample_hiz_mip_texel(mip, mx, my));
        }
    }

    return min_z > hiz_max + 1e-5;
}

@compute @workgroup_size(64, 1, 1)
fn cs_cull_meshlets_hiz(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u_cull.viewport_hiz.z) {
        return;
    }

    let m = in_meshlets[idx];
    let center = m.sphere.xyz;
    let radius = m.sphere.w;

    // 1. Frustum bounding-sphere test across all 6 clip planes.
    for (var p = 0u; p < 6u; p += 1u) {
        let plane = u_cull.planes[p];
        if (dot(plane.xyz, center) + plane.w < -radius) {
            atomicAdd(&out_header.culled_frustum_count, 1u);
            return;
        }
    }

    // 2. Normal-cone backface cluster culling.
    let cutoff = m.cone.w;
    if (cutoff > 0.0) {
        let to_cam = u_cull.camera_pos_count.xyz - center;
        let sin_cutoff = sqrt(max(1.0 - cutoff * cutoff, 0.0));
        let threshold = -(sin_cutoff + 0.001) * length(to_cam) - radius;
        if (dot(to_cam, m.cone.xyz) < threshold) {
            atomicAdd(&out_header.culled_backface_count, 1u);
            return;
        }
    }

    // 3. Previous-frame Hi-Z occlusion test.
    if (is_aabb_hiz_occluded(m.bounds_min.xyz, m.bounds_max.xyz)) {
        atomicAdd(&out_header.culled_hiz_count, 1u);
        return;
    }

    // 4. Compact surviving meshlet into indirect command buffers.
    let slot = atomicAdd(&out_header.surviving_count, 1u);
    atomicAdd(&out_header.draw_instance_count, 1u);
    atomicAdd(&out_header.dispatch_x, 1u);

    out_surviving_ids[slot] = idx;
    out_indirect_draws[slot] = GpuIndirectDrawIndexedArgs(
        m.draw_info.x,
        1u,
        m.draw_info.y,
        bitcast<i32>(m.draw_info.z),
        m.meshlet_info.w,
    );
}
"#;

/// WGSL compute shader implementing Zero-Overdraw 64-Bit `VisBuffer` + Inline `.fntc` Material
/// Resolve (`cs_resolve_visbuffer_pbr`, 7 storage buffers <= 8 WebGPU core limit).
pub const GPU_VISBUF_RESOLVE_WGSL: &str = r#"
struct GpuMeshletCullDesc {
    sphere: vec4<f32>,
    cone: vec4<f32>,
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
    draw_info: vec4<u32>,
    meshlet_info: vec4<u32>,
};

struct GpuVisBufVertex {
    position: vec4<f32>,
    normal: vec4<f32>,
    uv_pad: vec4<f32>,
};

struct GpuVisBufInstance {
    model: mat4x4<f32>,
    albedo_roughness: vec4<f32>,
    emissive_metallic: vec4<f32>,
    material_params: vec4<u32>,
};

struct ResolveUniforms {
    view_proj: mat4x4<f32>,
    camera_pos_exposure: vec4<f32>,
    light_dir_energy: vec4<f32>,
    light_color_pad: vec4<f32>,
    viewport_params: vec4<u32>,
};

struct ResolveStatsAtomic {
    pixels_shaded: atomic<u32>,
    background_pixels: atomic<u32>,
    fntc_pixels: atomic<u32>,
    procedural_pixels: atomic<u32>,
};

@group(0) @binding(0) var<uniform> u_resolve: ResolveUniforms;
@group(0) @binding(1) var visbuf_tex: texture_2d<u32>;
@group(0) @binding(2) var<storage, read> resolve_vertices: array<GpuVisBufVertex>;
@group(0) @binding(3) var<storage, read> resolve_indices: array<u32>;
@group(0) @binding(4) var<storage, read> resolve_meshlets: array<GpuMeshletCullDesc>;
@group(0) @binding(5) var<storage, read> resolve_instances: array<GpuVisBufInstance>;
@group(0) @binding(6) var<storage, read> fntc_mlp_packed: array<u32, 3144>;
@group(0) @binding(7) var<storage, read_write> out_hdr_pixels: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> out_resolve_stats: ResolveStatsAtomic;

var<workgroup> wg_w0: array<u32, 512>;
var<workgroup> wg_b0: array<u32, 32>;
var<workgroup> wg_w1: array<u32, 2048>;
var<workgroup> wg_b1: array<u32, 32>;
var<workgroup> wg_w2: array<u32, 512>;
var<workgroup> wg_b2: array<u32, 8>;

const VIS_CLEAR_DEPTH_BITS: u32 = 0x3F800000u;
const VIS_CLEAR_PAYLOAD: u32 = 0xFFFFFFFFu;
const PI_F: f32 = 3.14159265359;

fn eval_fntc_mlp_workgroup(latent: array<f32, 16>) -> array<f32, 16> {
    var h0: array<f32, 64>;
    for (var o = 0u; o < 64u; o += 1u) {
        let b_pair = unpack2x16float(wg_b0[o >> 1u]);
        var acc = select(b_pair.x, b_pair.y, (o & 1u) != 0u);
        let row_word = o * 8u;
        for (var k = 0u; k < 8u; k += 1u) {
            let w_pair = unpack2x16float(wg_w0[row_word + k]);
            let i0 = k * 2u;
            acc += w_pair.x * latent[i0] + w_pair.y * latent[i0 + 1u];
        }
        h0[o] = max(acc, 0.0);
    }

    var h1: array<f32, 64>;
    for (var o = 0u; o < 64u; o += 1u) {
        let b_pair = unpack2x16float(wg_b1[o >> 1u]);
        var acc = select(b_pair.x, b_pair.y, (o & 1u) != 0u);
        let row_word = o * 32u;
        for (var k = 0u; k < 32u; k += 1u) {
            let w_pair = unpack2x16float(wg_w1[row_word + k]);
            let i0 = k * 2u;
            acc += w_pair.x * h0[i0] + w_pair.y * h0[i0 + 1u];
        }
        h1[o] = max(acc, 0.0);
    }

    var out_ch: array<f32, 16>;
    for (var o = 0u; o < 16u; o += 1u) {
        let b_pair = unpack2x16float(wg_b2[o >> 1u]);
        var acc = select(b_pair.x, b_pair.y, (o & 1u) != 0u);
        let row_word = o * 32u;
        for (var k = 0u; k < 32u; k += 1u) {
            let w_pair = unpack2x16float(wg_w2[row_word + k]);
            let i0 = k * 2u;
            acc += w_pair.x * h1[i0] + w_pair.y * h1[i0 + 1u];
        }
        out_ch[o] = acc;
    }
    return out_ch;
}

@compute @workgroup_size(8, 8, 1)
fn cs_resolve_visbuffer_pbr(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // Cooperatively load all 12,576 B FP16 .fntc MLP weights into var<workgroup> before returning.
    let tid = lid.y * 8u + lid.x;
    for (var i = tid; i < 512u; i += 64u) {
        wg_w0[i] = fntc_mlp_packed[i];
    }
    if (tid < 32u) {
        wg_b0[tid] = fntc_mlp_packed[512u + tid];
    }
    for (var i = tid; i < 2048u; i += 64u) {
        wg_w1[i] = fntc_mlp_packed[544u + i];
    }
    if (tid < 32u) {
        wg_b1[tid] = fntc_mlp_packed[2592u + tid];
    }
    for (var i = tid; i < 512u; i += 64u) {
        wg_w2[i] = fntc_mlp_packed[2624u + i];
    }
    if (tid < 8u) {
        wg_b2[tid] = fntc_mlp_packed[3136u + tid];
    }

    workgroupBarrier();

    let width = u_resolve.viewport_params.x;
    let height = u_resolve.viewport_params.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let out_idx = gid.y * width + gid.x;
    let raw_texel = textureLoad(visbuf_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0);
    let depth_bits = raw_texel.x;
    let payload = raw_texel.y;

    if (depth_bits >= VIS_CLEAR_DEPTH_BITS) {
        atomicAdd(&out_resolve_stats.background_pixels, 1u);
        out_hdr_pixels[out_idx] = vec4<f32>(0.02, 0.03, 0.05, 1.0);
        return;
    }

    let instance_id = (payload >> 18u) & 0x3FFFu;
    let meshlet_id = (payload >> 6u) & 0x0FFFu;
    let prim_id = payload & 0x3Fu;

    let meshlet_count = arrayLength(&resolve_meshlets);
    let inst_count = arrayLength(&resolve_instances);
    if (meshlet_id >= meshlet_count || instance_id >= inst_count) {
        out_hdr_pixels[out_idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }

    let m = resolve_meshlets[meshlet_id];
    let inst = resolve_instances[instance_id];
    let tri_base = m.draw_info.y + prim_id * 3u;
    let base_v = m.draw_info.z;

    let i0 = base_v + resolve_indices[tri_base];
    let i1 = base_v + resolve_indices[tri_base + 1u];
    let i2 = base_v + resolve_indices[tri_base + 2u];

    let v0 = resolve_vertices[i0];
    let v1 = resolve_vertices[i1];
    let v2 = resolve_vertices[i2];

    let wp0 = (inst.model * vec4<f32>(v0.position.xyz, 1.0)).xyz;
    let wp1 = (inst.model * vec4<f32>(v1.position.xyz, 1.0)).xyz;
    let wp2 = (inst.model * vec4<f32>(v2.position.xyz, 1.0)).xyz;

    let c0 = u_resolve.view_proj * vec4<f32>(wp0, 1.0);
    let c1 = u_resolve.view_proj * vec4<f32>(wp1, 1.0);
    let c2 = u_resolve.view_proj * vec4<f32>(wp2, 1.0);

    let inv_w0 = 1.0 / select(1e-5, c0.w, abs(c0.w) > 1e-5);
    let inv_w1 = 1.0 / select(1e-5, c1.w, abs(c1.w) > 1e-5);
    let inv_w2 = 1.0 / select(1e-5, c2.w, abs(c2.w) > 1e-5);

    let p0 = c0.xy * inv_w0;
    let p1 = c1.xy * inv_w1;
    let p2 = c2.xy * inv_w2;

    let w_f = f32(width);
    let h_f = f32(height);
    let ndc_x = ((f32(gid.x) + 0.5) / w_f) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f32(gid.y) + 0.5) / h_f) * 2.0;

    let det = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
    let inv_det = select(0.0, 1.0 / det, abs(det) > 1e-12);

    var ls0 = ((p1.x - ndc_x) * (p2.y - ndc_y) - (p1.y - ndc_y) * (p2.x - ndc_x)) * inv_det;
    var ls1 = ((p2.x - ndc_x) * (p0.y - ndc_y) - (p2.y - ndc_y) * (p0.x - ndc_x)) * inv_det;
    var ls2 = 1.0 - ls0 - ls1;
    if (abs(det) <= 1e-12) {
        ls0 = 1.0 / 3.0;
        ls1 = 1.0 / 3.0;
        ls2 = 1.0 / 3.0;
    }

    // Analytic screen-space NDC gradients -> pixel derivatives (ddx / ddy).
    let d_ndc_dx = 2.0 / w_f;
    let d_ndc_dy = -2.0 / h_f;
    let dls0_dx = ((p1.y - p2.y) * inv_det) * d_ndc_dx;
    let dls1_dx = ((p2.y - p0.y) * inv_det) * d_ndc_dx;
    let dls2_dx = ((p0.y - p1.y) * inv_det) * d_ndc_dx;
    let dls0_dy = ((p2.x - p1.x) * inv_det) * d_ndc_dy;
    let dls1_dy = ((p0.x - p2.x) * inv_det) * d_ndc_dy;
    let dls2_dy = ((p1.x - p0.x) * inv_det) * d_ndc_dy;

    let q = ls0 * inv_w0 + ls1 * inv_w1 + ls2 * inv_w2;
    let w_interp = select(1.0, 1.0 / q, abs(q) > 1e-12);

    let b0 = ls0 * inv_w0 * w_interp;
    let b1 = ls1 * inv_w1 * w_interp;
    let b2 = ls2 * inv_w2 * w_interp;

    let world_pos = wp0 * b0 + wp1 * b1 + wp2 * b2;
    let interp_n = normalize((inst.model * vec4<f32>(
        v0.normal.xyz * b0 + v1.normal.xyz * b1 + v2.normal.xyz * b2, 0.0
    )).xyz + vec3<f32>(0.0, 1e-6, 0.0));

    let uv0 = v0.uv_pad.xy;
    let uv1 = v1.uv_pad.xy;
    let uv2 = v2.uv_pad.xy;
    let uv = uv0 * b0 + uv1 * b1 + uv2 * b2;

    let dq_dx = dls0_dx * inv_w0 + dls1_dx * inv_w1 + dls2_dx * inv_w2;
    let dq_dy = dls0_dy * inv_w0 + dls1_dy * inv_w1 + dls2_dy * inv_w2;
    let df_dx = uv0 * (dls0_dx * inv_w0) + uv1 * (dls1_dx * inv_w1) + uv2 * (dls2_dx * inv_w2);
    let df_dy = uv0 * (dls0_dy * inv_w0) + uv1 * (dls1_dy * inv_w1) + uv2 * (dls2_dy * inv_w2);
    let ddx_uv = (df_dx - uv * dq_dx) * w_interp;
    let ddy_uv = (df_dy - uv * dq_dy) * w_interp;

    var albedo = inst.albedo_roughness.rgb;
    var roughness = clamp(inst.albedo_roughness.a, 0.04, 1.0);
    var metallic = clamp(inst.emissive_metallic.a, 0.0, 1.0);
    var ao = 1.0;
    var n = interp_n;

    if (inst.material_params.x != 0u && u_resolve.viewport_params.w == 0u) {
        var latent: array<f32, 16>;
        latent[0] = uv.x;
        latent[1] = uv.y;
        latent[2] = ddx_uv.x;
        latent[3] = ddy_uv.y;
        latent[4] = f32(instance_id & 255u) / 255.0;
        latent[5] = f32(meshlet_id & 255u) / 255.0;
        latent[6] = f32(prim_id) / 63.0;
        latent[7] = fract(uv.x * 4.0);
        latent[8] = fract(uv.y * 4.0);
        latent[9] = clamp(interp_n.x * 0.5 + 0.5, 0.0, 1.0);
        latent[10] = clamp(interp_n.y * 0.5 + 0.5, 0.0, 1.0);
        latent[11] = clamp(interp_n.z * 0.5 + 0.5, 0.0, 1.0);
        latent[12] = 0.5;
        latent[13] = 0.0;
        latent[14] = 0.0;
        latent[15] = 0.0;

        let fntc_out = eval_fntc_mlp_workgroup(latent);
        ao = clamp(fntc_out[0], 0.0, 1.0);
        albedo = clamp(vec3<f32>(fntc_out[1], fntc_out[2], fntc_out[3]), vec3<f32>(0.0), vec3<f32>(1.0));
        metallic = clamp(fntc_out[7], 0.0, 1.0);
        roughness = clamp(fntc_out[11], 0.04, 1.0);
        let n_pert = normalize(vec3<f32>(fntc_out[8], fntc_out[9], max(fntc_out[10], 1e-4)));
        n = normalize(mix(interp_n, n_pert, 0.35));
        atomicAdd(&out_resolve_stats.fntc_pixels, 1u);
    } else {
        // Anisotropic UV-derivative filtered procedural micro-checkerboard modulation.
        let fw = max(max(abs(ddx_uv.x) + abs(ddy_uv.x), abs(ddx_uv.y) + abs(ddy_uv.y)), 1e-4);
        let filter_fade = clamp(1.0 - fw * 6.0, 0.0, 1.0);
        let cell = floor(uv * 8.0);
        let checker = ((i32(cell.x) + i32(cell.y)) & 1) == 0;
        let mod_val = mix(1.0, select(0.78, 1.08, checker), filter_fade * 0.35);
        albedo = clamp(albedo * mod_val, vec3<f32>(0.0), vec3<f32>(1.0));
        atomicAdd(&out_resolve_stats.procedural_pixels, 1u);
    }

    // Cook-Torrance GGX direct + hemisphere ambient lighting (zero pixel overdraw).
    let view_dir = normalize(u_resolve.camera_pos_exposure.xyz - world_pos);
    let light_dir = normalize(-u_resolve.light_dir_energy.xyz);
    let half_vec = normalize(view_dir + light_dir);

    let ndotl = max(dot(n, light_dir), 0.0);
    let ndotv = max(dot(n, view_dir), 1e-4);
    let ndoth = max(dot(n, half_vec), 0.0);
    let hdotv = max(dot(half_vec, view_dir), 0.0);

    let alpha = roughness * roughness;
    let a2 = alpha * alpha;
    let d_denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let ndf = a2 / max(PI_F * d_denom * d_denom, 1e-6);

    let k = ((roughness + 1.0) * (roughness + 1.0)) * 0.125;
    let gv = ndotv / (ndotv * (1.0 - k) + k);
    let gl = ndotl / max(ndotl * (1.0 - k) + k, 1e-4);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - hdotv, 5.0);

    let specular = (ndf * gv * gl * fresnel) / max(4.0 * ndotv * ndotl, 1e-4);
    let kd = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
    let diffuse = kd * albedo / PI_F;

    let light_rad = u_resolve.light_color_pad.rgb * u_resolve.light_dir_energy.w;
    let ambient = albedo * (0.14 + 0.08 * (n.y * 0.5 + 0.5)) * ao;
    let hdr_rgb = (diffuse + specular) * light_rad * ndotl + ambient + inst.emissive_metallic.rgb;

    atomicAdd(&out_resolve_stats.pixels_shaded, 1u);
    out_hdr_pixels[out_idx] = vec4<f32>(max(hdr_rgb, vec3<f32>(0.0)), 1.0);
}
"#;

/// Companion WGSL vertex/fragment VisBuffer rasterization shader driven by 1 single
/// `draw_indirect` command emitted by `cs_cull_meshlets_hiz`.
pub const GPU_VISBUF_RASTER_WGSL: &str = r#"
struct GpuMeshletCullDesc {
    sphere: vec4<f32>,
    cone: vec4<f32>,
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
    draw_info: vec4<u32>,
    meshlet_info: vec4<u32>,
};

struct GpuVisBufVertex {
    position: vec4<f32>,
    normal: vec4<f32>,
    uv_pad: vec4<f32>,
};

struct GpuVisBufInstance {
    model: mat4x4<f32>,
    albedo_roughness: vec4<f32>,
    emissive_metallic: vec4<f32>,
    material_params: vec4<u32>,
};

struct RasterUniforms {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> u_raster: RasterUniforms;
@group(0) @binding(1) var<storage, read> surviving_ids: array<u32>;
@group(0) @binding(2) var<storage, read> meshlets: array<GpuMeshletCullDesc>;
@group(0) @binding(3) var<storage, read> instances: array<GpuVisBufInstance>;
@group(0) @binding(4) var<storage, read> vertices: array<GpuVisBufVertex>;
@group(0) @binding(5) var<storage, read> indices: array<u32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) payload: u32,
};

@vertex
fn vs_visbuf_raster(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOut {
    let meshlet_idx = surviving_ids[iid];
    let m = meshlets[meshlet_idx];
    let prim_id = vid / 3u;
    let corner = vid % 3u;

    if (prim_id >= m.meshlet_info.z) {
        return VsOut(vec4<f32>(0.0, 0.0, 2.0, 1.0), 0xFFFFFFFFu);
    }

    let idx = m.draw_info.z + indices[m.draw_info.y + prim_id * 3u + corner];
    let v = vertices[idx];
    let instance_id = m.draw_info.w;
    let inst = instances[instance_id];
    let world_pos = inst.model * vec4<f32>(v.position.xyz, 1.0);
    let clip_pos = u_raster.view_proj * world_pos;

    let payload = ((instance_id & 0x3FFFu) << 18u)
        | ((meshlet_idx & 0x0FFFu) << 6u)
        | (prim_id & 0x3Fu);

    return VsOut(clip_pos, payload);
}

@fragment
fn fs_visbuf_raster(in: VsOut) -> @location(0) vec2<u32> {
    return vec2<u32>(bitcast<u32>(in.clip_pos.z), in.payload);
}
"#;

/// Uniform buffer layout for `WGSL_VISBUF_TO_RAYSHOUSE_SURFACE`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct VisBufToRaysHouseUniforms {
    view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    camera_pos_near: [f32; 4],
    camera_fwd_far: [f32; 4],
    /// `[width, height, vis_row_stride_texels, surface_flags_mask]`
    viewport_params: [u32; 4],
    /// `[has_prev_models, 0, 0, 0]`
    bridge_flags: [u32; 4],
}

/// Zero-readback GPU compute bridge extracting canonical 64-byte [`RaysHouseSurface`]
/// (`pos_depth`, `normal_roughness`, `albedo_metallic`, `motion_flags_id`) directly from
/// the 64-bit `VisBuffer` on the GPU without CPU round-trips.
pub const WGSL_VISBUF_TO_RAYSHOUSE_SURFACE: &str = r#"
struct VisBufToRaysHouseUniforms {
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    camera_pos_near: vec4<f32>,
    camera_fwd_far: vec4<f32>,
    viewport_params: vec4<u32>,
    bridge_flags: vec4<u32>,
};

struct GpuVisBufVertex {
    position: vec4<f32>,
    normal: vec4<f32>,
    uv_pad: vec4<f32>,
};

struct GpuMeshletCullDesc {
    sphere: vec4<f32>,
    cone: vec4<f32>,
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
    draw_info: vec4<u32>,
    meshlet_info: vec4<u32>,
};

struct GpuVisBufInstance {
    model: mat4x4<f32>,
    albedo_roughness: vec4<f32>,
    emissive_metallic: vec4<f32>,
    material_params: vec4<u32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_bridge: VisBufToRaysHouseUniforms;
@group(0) @binding(1) var visbuf_tex: texture_2d<u32>;
@group(0) @binding(2) var<storage, read> bridge_vertices: array<GpuVisBufVertex>;
@group(0) @binding(3) var<storage, read> bridge_indices: array<u32>;
@group(0) @binding(4) var<storage, read> bridge_meshlets: array<GpuMeshletCullDesc>;
@group(0) @binding(5) var<storage, read> bridge_instances: array<GpuVisBufInstance>;
@group(0) @binding(6) var<storage, read> prev_instance_models: array<mat4x4<f32>>;
@group(0) @binding(7) var<storage, read_write> out_surfaces: array<RaysHouseSurface>;

const VIS_CLEAR_DEPTH_BITS: u32 = 0x3F800000u;

@compute @workgroup_size(8, 8, 1)
fn cs_visbuf_to_rayshouse_surface(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u_bridge.viewport_params.x;
    let height = u_bridge.viewport_params.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let out_idx = gid.y * width + gid.x;
    let raw_texel = textureLoad(visbuf_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0);
    let depth_bits = raw_texel.x;
    let payload = raw_texel.y;

    if (depth_bits >= VIS_CLEAR_DEPTH_BITS) {
        out_surfaces[out_idx] = RaysHouseSurface(
            vec4<f32>(0.0, 0.0, 0.0, -1.0),
            vec4<f32>(0.0, 1.0, 0.0, 1.0),
            vec4<f32>(0.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, -1.0),
        );
        return;
    }

    let instance_id = (payload >> 18u) & 0x3FFFu;
    let meshlet_id = (payload >> 6u) & 0x0FFFu;
    let prim_id = payload & 0x3Fu;

    let meshlet_count = arrayLength(&bridge_meshlets);
    let inst_count = arrayLength(&bridge_instances);
    if (meshlet_id >= meshlet_count || instance_id >= inst_count) {
        out_surfaces[out_idx] = RaysHouseSurface(
            vec4<f32>(0.0, 0.0, 0.0, -1.0),
            vec4<f32>(0.0, 1.0, 0.0, 1.0),
            vec4<f32>(0.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, -1.0),
        );
        return;
    }

    let m = bridge_meshlets[meshlet_id];
    let inst = bridge_instances[instance_id];
    let tri_base = m.draw_info.y + prim_id * 3u;
    let base_v = m.draw_info.z;

    let i0 = base_v + bridge_indices[tri_base];
    let i1 = base_v + bridge_indices[tri_base + 1u];
    let i2 = base_v + bridge_indices[tri_base + 2u];

    let v0 = bridge_vertices[i0];
    let v1 = bridge_vertices[i1];
    let v2 = bridge_vertices[i2];

    let wp0 = (inst.model * vec4<f32>(v0.position.xyz, 1.0)).xyz;
    let wp1 = (inst.model * vec4<f32>(v1.position.xyz, 1.0)).xyz;
    let wp2 = (inst.model * vec4<f32>(v2.position.xyz, 1.0)).xyz;

    let c0 = u_bridge.view_proj * vec4<f32>(wp0, 1.0);
    let c1 = u_bridge.view_proj * vec4<f32>(wp1, 1.0);
    let c2 = u_bridge.view_proj * vec4<f32>(wp2, 1.0);

    let inv_w0 = 1.0 / select(1e-5, c0.w, abs(c0.w) > 1e-5);
    let inv_w1 = 1.0 / select(1e-5, c1.w, abs(c1.w) > 1e-5);
    let inv_w2 = 1.0 / select(1e-5, c2.w, abs(c2.w) > 1e-5);

    let p0 = c0.xy * inv_w0;
    let p1 = c1.xy * inv_w1;
    let p2 = c2.xy * inv_w2;

    let w_f = f32(width);
    let h_f = f32(height);
    let ndc_x = ((f32(gid.x) + 0.5) / w_f) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f32(gid.y) + 0.5) / h_f) * 2.0;

    let det = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
    let inv_det = select(0.0, 1.0 / det, abs(det) > 1e-12);

    var ls0 = ((p1.x - ndc_x) * (p2.y - ndc_y) - (p1.y - ndc_y) * (p2.x - ndc_x)) * inv_det;
    var ls1 = ((p2.x - ndc_x) * (p0.y - ndc_y) - (p2.y - ndc_y) * (p0.x - ndc_x)) * inv_det;
    var ls2 = 1.0 - ls0 - ls1;
    if (abs(det) <= 1e-12) {
        ls0 = 1.0 / 3.0;
        ls1 = 1.0 / 3.0;
        ls2 = 1.0 / 3.0;
    }

    let q = ls0 * inv_w0 + ls1 * inv_w1 + ls2 * inv_w2;
    let w_interp = select(1.0, 1.0 / q, abs(q) > 1e-12);
    let b0 = ls0 * inv_w0 * w_interp;
    let b1 = ls1 * inv_w1 * w_interp;
    let b2 = ls2 * inv_w2 * w_interp;

    let world_pos = wp0 * b0 + wp1 * b1 + wp2 * b2;
    let local_pos = v0.position.xyz * b0 + v1.position.xyz * b1 + v2.position.xyz * b2;
    let fwd = normalize(u_bridge.camera_fwd_far.xyz);
    let linear_depth = max(dot(world_pos - u_bridge.camera_pos_near.xyz, fwd), u_bridge.camera_pos_near.w);

    let interp_n = normalize((inst.model * vec4<f32>(
        v0.normal.xyz * b0 + v1.normal.xyz * b1 + v2.normal.xyz * b2, 0.0
    )).xyz + vec3<f32>(0.0, 1e-6, 0.0));

    let roughness = clamp(inst.albedo_roughness.a, 0.02, 1.0);
    let albedo = clamp(inst.albedo_roughness.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let metallic = clamp(inst.emissive_metallic.a, 0.0, 1.0);

    var prev_model = inst.model;
    if (u_bridge.bridge_flags.x != 0u && instance_id < arrayLength(&prev_instance_models)) {
        prev_model = prev_instance_models[instance_id];
    }
    let prev_wp = (prev_model * vec4<f32>(local_pos, 1.0)).xyz;
    let prev_clip = u_bridge.prev_view_proj * vec4<f32>(prev_wp, 1.0);
    let prev_inv_w = 1.0 / select(1e-5, prev_clip.w, abs(prev_clip.w) > 1e-5);
    let prev_ndc = prev_clip.xy * prev_inv_w;
    let cur_px = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);
    let prev_px = vec2<f32>(
        (prev_ndc.x * 0.5 + 0.5) * w_f,
        (1.0 - (prev_ndc.y * 0.5 + 0.5)) * h_f,
    );
    let motion_px = prev_px - cur_px;
    let flags = f32(inst.material_params.y | u_bridge.viewport_params.w);

    out_surfaces[out_idx] = RaysHouseSurface(
        vec4<f32>(world_pos, linear_depth),
        vec4<f32>(interp_n, roughness),
        vec4<f32>(albedo, metallic),
        vec4<f32>(motion_px, flags, f32(instance_id)),
    );
}
"#;

/// Borrowed GPU-resident handles produced by [`HardwareVisBufferDispatcher::render_visbuf_resident`]
/// without CPU readback round-trips.
#[derive(Debug)]
pub struct VisBufferResidentFrame<'a> {
    pub width: u32,
    pub height: u32,
    pub vis_row_stride_texels: u32,
    pub meshlet_count: u32,
    pub vis_texture: &'a wgpu::Texture,
    pub vis_view: &'a wgpu::TextureView,
    pub depth_texture: &'a wgpu::Texture,
    pub depth_view: &'a wgpu::TextureView,
    pub hdr_buffer: &'a wgpu::Buffer,
    pub rays_surface_buffer: Option<&'a wgpu::Buffer>,
    pub indirect_header_buffer: &'a wgpu::Buffer,
    pub indirect_draws_buffer: &'a wgpu::Buffer,
    pub resolve_stats_buffer: &'a wgpu::Buffer,
    pub meshlets_buffer: &'a wgpu::Buffer,
    pub vertices_buffer: &'a wgpu::Buffer,
    pub indices_buffer: &'a wgpu::Buffer,
    pub instances_buffer: &'a wgpu::Buffer,
}

#[derive(Clone, Copy, Debug)]
struct VisBufResidentMeta {
    width: u32,
    height: u32,
    vis_row_stride_texels: u32,
    meshlet_count: u32,
    has_rays_surfaces: bool,
}

/// Hardware `wgpu 30` Two-Phase Meshlet Culler + 64-Bit `VisBuffer` + Inline `.fntc` Material
/// Resolve dispatcher, with deterministic CPU software parity fallback.
#[derive(Debug)]
pub struct HardwareVisBufferDispatcher {
    cull_pipeline: Option<wgpu::ComputePipeline>,
    raster_pipeline: Option<wgpu::RenderPipeline>,
    resolve_pipeline: Option<wgpu::ComputePipeline>,
    bridge_pipeline: Option<wgpu::ComputePipeline>,
    raster_bgl: Option<wgpu::BindGroupLayout>,
    cull_bgl: Option<wgpu::BindGroupLayout>,
    resolve_bgl: Option<wgpu::BindGroupLayout>,
    bridge_bgl: Option<wgpu::BindGroupLayout>,
    pool: GpuBufferPool,
    resident_meta: Option<VisBufResidentMeta>,
    fntc_generation: u64,
    fntc_weights: FntcMlpWeights,
    fntc_packed: Vec<u32>,
}

impl Default for HardwareVisBufferDispatcher {
    fn default() -> Self {
        Self::new(FntcMlpWeights::zeros())
    }
}

impl HardwareVisBufferDispatcher {
    /// Create a new VisBuffer dispatcher seeded with `.fntc` FP16 MLP weights (`12,576 B`).
    #[must_use]
    pub fn new(fntc_weights: FntcMlpWeights) -> Self {
        let fntc_packed = fntc_weights.pack_fp16_u32();
        Self {
            cull_pipeline: None,
            raster_pipeline: None,
            resolve_pipeline: None,
            bridge_pipeline: None,
            raster_bgl: None,
            cull_bgl: None,
            resolve_bgl: None,
            bridge_bgl: None,
            pool: GpuBufferPool::new(),
            resident_meta: None,
            fntc_generation: 1,
            fntc_weights,
            fntc_packed,
        }
    }

    /// Replace `.fntc` FP16 MLP weights used by inline `cs_resolve_visbuffer_pbr`.
    pub fn set_fntc_weights(&mut self, weights: FntcMlpWeights) {
        self.fntc_packed = weights.pack_fp16_u32();
        self.fntc_weights = weights;
        self.fntc_generation = self.fntc_generation.wrapping_add(1);
    }

    /// Cumulative GPU texture/buffer/bind-group allocation & reuse metrics for this dispatcher.
    #[inline]
    #[must_use]
    pub const fn gpu_alloc_metrics(&self) -> GpuAllocMetrics {
        self.pool.metrics()
    }

    /// Borrow GPU-resident handles from the most recent [`Self::render_visbuf_resident`] dispatch.
    #[must_use]
    pub fn resident_frame(&self) -> Option<VisBufferResidentFrame<'_>> {
        let meta = self.resident_meta?;
        let vis_tex = self.pool.texture("visbuf_rg32uint");
        let depth_tex = self.pool.texture("visbuf_depth32f");
        Some(VisBufferResidentFrame {
            width: meta.width,
            height: meta.height,
            vis_row_stride_texels: meta.vis_row_stride_texels,
            meshlet_count: meta.meshlet_count,
            vis_texture: &vis_tex.texture,
            vis_view: &vis_tex.view,
            depth_texture: &depth_tex.texture,
            depth_view: &depth_tex.view,
            hdr_buffer: self.pool.buffer("visbuf_out_hdr"),
            rays_surface_buffer: meta
                .has_rays_surfaces
                .then(|| self.pool.buffer("visbuf_rays_surfaces")),
            indirect_header_buffer: self.pool.buffer("visbuf_indirect_header"),
            indirect_draws_buffer: self.pool.buffer("visbuf_indirect_draws"),
            resolve_stats_buffer: self.pool.buffer("visbuf_out_resolve_stats"),
            meshlets_buffer: self.pool.buffer("visbuf_meshlets"),
            vertices_buffer: self.pool.buffer("visbuf_vertices"),
            indices_buffer: self.pool.buffer("visbuf_indices"),
            instances_buffer: self.pool.buffer("visbuf_instances"),
        })
    }

    fn ensure_gpu_pipelines(&mut self, device: &wgpu::Device) {
        if self.cull_pipeline.is_some()
            && self.raster_pipeline.is_some()
            && self.resolve_pipeline.is_some()
            && self.bridge_pipeline.is_some()
        {
            return;
        }

        let cull_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_visbuf_cull_wgsl"),
            source: wgpu::ShaderSource::Wgsl(GPU_VISBUF_CULL_WGSL.into()),
        });
        let resolve_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_visbuf_resolve_wgsl"),
            source: wgpu::ShaderSource::Wgsl(GPU_VISBUF_RESOLVE_WGSL.into()),
        });
        let raster_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_visbuf_raster_wgsl"),
            source: wgpu::ShaderSource::Wgsl(GPU_VISBUF_RASTER_WGSL.into()),
        });
        let bridge_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wgsl_visbuf_to_rayshouse_surface"),
            source: wgpu::ShaderSource::Wgsl(WGSL_VISBUF_TO_RAYSHOUSE_SURFACE.into()),
        });

        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("visbuf_cull_bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::COMPUTE),
                bgl_storage(1, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(2, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(3, wgpu::ShaderStages::COMPUTE, false),
                bgl_storage(4, wgpu::ShaderStages::COMPUTE, false),
                bgl_storage(5, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let cull_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("visbuf_cull_layout"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_cull_meshlets_hiz"),
            layout: Some(&cull_layout),
            module: &cull_sm,
            entry_point: Some("cs_cull_meshlets_hiz"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let raster_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("visbuf_raster_bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::VERTEX),
                bgl_storage(1, wgpu::ShaderStages::VERTEX, true),
                bgl_storage(2, wgpu::ShaderStages::VERTEX, true),
                bgl_storage(3, wgpu::ShaderStages::VERTEX, true),
                bgl_storage(4, wgpu::ShaderStages::VERTEX, true),
                bgl_storage(5, wgpu::ShaderStages::VERTEX, true),
            ],
        });
        let raster_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("visbuf_raster_layout"),
            bind_group_layouts: &[Some(&raster_bgl)],
            immediate_size: 0,
        });
        let raster_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("visbuf_raster_pipeline"),
            layout: Some(&raster_layout),
            vertex: wgpu::VertexState {
                module: &raster_sm,
                entry_point: Some("vs_visbuf_raster"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &raster_sm,
                entry_point: Some("fs_visbuf_raster"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rg32Uint,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("visbuf_resolve_bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::COMPUTE),
                bgl_texture(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::TextureSampleType::Uint,
                    wgpu::TextureViewDimension::D2,
                ),
                bgl_storage(2, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(3, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(4, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(5, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(6, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(7, wgpu::ShaderStages::COMPUTE, false),
                bgl_storage(8, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let resolve_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("visbuf_resolve_layout"),
            bind_group_layouts: &[Some(&resolve_bgl)],
            immediate_size: 0,
        });
        let resolve_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_resolve_visbuffer_pbr"),
            layout: Some(&resolve_layout),
            module: &resolve_sm,
            entry_point: Some("cs_resolve_visbuffer_pbr"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let bridge_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("visbuf_rays_bridge_bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::COMPUTE),
                bgl_texture(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::TextureSampleType::Uint,
                    wgpu::TextureViewDimension::D2,
                ),
                bgl_storage(2, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(3, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(4, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(5, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(6, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(7, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let bridge_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("visbuf_rays_bridge_layout"),
            bind_group_layouts: &[Some(&bridge_bgl)],
            immediate_size: 0,
        });
        let bridge_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_visbuf_to_rayshouse_surface"),
            layout: Some(&bridge_layout),
            module: &bridge_sm,
            entry_point: Some("cs_visbuf_to_rayshouse_surface"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        self.cull_bgl = Some(cull_bgl);
        self.cull_pipeline = Some(cull_pipeline);
        self.raster_bgl = Some(raster_bgl);
        self.raster_pipeline = Some(raster_pipeline);
        self.resolve_bgl = Some(resolve_bgl);
        self.resolve_pipeline = Some(resolve_pipeline);
        self.bridge_bgl = Some(bridge_bgl);
        self.bridge_pipeline = Some(bridge_pipeline);
    }

    /// Execute Pass 1 (GPU Hi-Z/cone/frustum cull) -> Single-Draw Indirect Hardware VisBuffer
    /// Rasterizer -> Pass 2 (Zero-overdraw PBR + `.fntc` material resolve) on `wgpu::Device`
    /// with optional CPU readback (`readback_output = false` keeps all results GPU-resident).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_visbuf_frame_with_readback(
        &mut self,
        device_wrap: &WgpuRenderDevice,
        width: u32,
        height: u32,
        camera: &PerspectiveCamera3D,
        prev_hiz: &HiZPyramid,
        meshlets: &[GpuMeshletCullDesc],
        vertices: &[GpuVisBufVertex],
        indices: &[u32],
        instances: &[GpuVisBufInstance],
        light_dir: Vec3,
        light_color: [f32; 3],
        light_energy: f32,
        readback_output: bool,
    ) -> Result<Option<GpuVisBufFrameOutput>, RenderHardwareError> {
        let w = width.max(1);
        let h = height.max(1);
        if meshlets.is_empty() || vertices.is_empty() || indices.len() < 3 || instances.is_empty() {
            if !readback_output {
                return Ok(None);
            }
            let total = (w as usize) * (h as usize);
            return Ok(Some(GpuVisBufFrameOutput {
                width: w,
                height: h,
                cull_stats: GpuVisBufCullStats::default(),
                resolve_stats: GpuVisBufResolveStats {
                    background_pixels: total as u32,
                    ..Default::default()
                },
                indirect_draws: Vec::new(),
                dispatch_indirect: GpuDispatchIndirectArgs::default(),
                visbuf_texels: vec![GpuVisBufferTexel::default(); total],
                hdr_rgba: vec![[0.02, 0.03, 0.05, 1.0]; total],
                overdraw_waste_ratio: 0.0,
                used_hardware_gpu: device_wrap.is_hardware_accelerated(),
            }));
        }

        if let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue()) {
            let _ = self.render_visbuf_resident(
                device,
                queue,
                w,
                h,
                camera,
                prev_hiz,
                meshlets,
                vertices,
                indices,
                instances,
                light_dir,
                light_color,
                light_energy,
            )?;
            if readback_output {
                return self.readback_resident_frame(device, queue).map(Some);
            }
            return Ok(None);
        }

        if !readback_output {
            return Ok(None);
        }
        Ok(Some(self.execute_cpu(
            w,
            h,
            camera,
            prev_hiz,
            meshlets,
            vertices,
            indices,
            instances,
            light_dir,
            light_color,
            light_energy,
        )))
    }

    /// Execute Pass 1 (GPU Hi-Z/cone/frustum cull) -> Single-Draw Indirect Hardware VisBuffer
    /// Rasterizer -> Pass 2 (Zero-overdraw PBR + `.fntc` material resolve) on `wgpu::Device`,
    /// returning CPU readback output (or deterministic CPU software execution when no GPU adapter
    /// is present). For zero-readback frame loops, prefer [`Self::render_visbuf_resident`].
    #[allow(clippy::too_many_arguments)]
    pub fn execute_visbuf_frame(
        &mut self,
        device_wrap: &WgpuRenderDevice,
        width: u32,
        height: u32,
        camera: &PerspectiveCamera3D,
        prev_hiz: &HiZPyramid,
        meshlets: &[GpuMeshletCullDesc],
        vertices: &[GpuVisBufVertex],
        indices: &[u32],
        instances: &[GpuVisBufInstance],
        light_dir: Vec3,
        light_color: [f32; 3],
        light_energy: f32,
    ) -> Result<GpuVisBufFrameOutput, RenderHardwareError> {
        Ok(self
            .execute_visbuf_frame_with_readback(
                device_wrap,
                width,
                height,
                camera,
                prev_hiz,
                meshlets,
                vertices,
                indices,
                instances,
                light_dir,
                light_color,
                light_energy,
                true,
            )?
            .expect("readback_output=true always yields GpuVisBufFrameOutput"))
    }

    /// Dispatch Cull + Hardware VisBuffer Raster + `.fntc`/PBR Resolve keeping ALL textures,
    /// storage buffers, and bind groups GPU-resident with **zero** CPU readbacks.
    #[allow(clippy::too_many_arguments)]
    pub fn render_visbuf_resident(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        camera: &PerspectiveCamera3D,
        prev_hiz: &HiZPyramid,
        meshlets: &[GpuMeshletCullDesc],
        vertices: &[GpuVisBufVertex],
        indices: &[u32],
        instances: &[GpuVisBufInstance],
        light_dir: Vec3,
        light_color: [f32; 3],
        light_energy: f32,
    ) -> Result<VisBufferResidentFrame<'_>, RenderHardwareError> {
        let width = width.max(1);
        let height = height.max(1);
        self.ensure_gpu_pipelines(device);

        let mut active_cam = *camera;
        active_cam.aspect_ratio = (width as f32) / (height as f32);
        let view_proj = active_cam.view_projection_matrix();
        let frustum = Frustum::from_view_projection(&view_proj);
        let mut planes = [[0.0_f32; 4]; 6];
        for (i, p) in frustum.planes.iter().enumerate() {
            planes[i] = [p.normal.x, p.normal.y, p.normal.z, p.distance];
        }

        let flat_hiz = FlatHiZPayload::from_pyramid(prev_hiz);
        let cull_uniforms = GpuVisBufCullUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            planes,
            camera_pos_count: [
                active_cam.position.x,
                active_cam.position.y,
                active_cam.position.z,
                meshlets.len() as f32,
            ],
            viewport_hiz: [width, height, meshlets.len() as u32, flat_hiz.mip_count],
            hiz_mip_descs: flat_hiz.descs,
        };

        let indirect_draws_bytes =
            (meshlets.len() * std::mem::size_of::<GpuIndirectDrawIndexedArgs>()) as u64;
        let surviving_ids_bytes = ((meshlets.len() * 4) as u64).max(16);

        self.pool.write_pod(
            device,
            queue,
            "visbuf_cull_uniforms",
            &cull_uniforms,
            wgpu::BufferUsages::UNIFORM,
        );
        self.pool.write_slice(
            device,
            queue,
            "visbuf_meshlets",
            meshlets,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "visbuf_hiz_mips",
            &flat_hiz.data,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.ensure_storage(
            device,
            "visbuf_indirect_draws",
            indirect_draws_bytes.max(32),
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool.ensure_storage(
            device,
            "visbuf_surviving_ids",
            surviving_ids_bytes,
            wgpu::BufferUsages::empty(),
        );
        self.pool.write_pod(
            device,
            queue,
            "visbuf_indirect_header",
            &GpuCullIndirectHeader::default(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
        );

        self.pool.write_slice(
            device,
            queue,
            "visbuf_vertices",
            vertices,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "visbuf_indices",
            indices,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "visbuf_instances",
            instances,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "visbuf_fntc_mlp",
            &self.fntc_packed,
            wgpu::BufferUsages::STORAGE,
        );

        self.pool.ensure_texture(
            device,
            "visbuf_rg32uint",
            Texture2DKey {
                width,
                height,
                layers: 1,
                mip_levels: 1,
                format: wgpu::TextureFormat::Rg32Uint,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_dim: wgpu::TextureViewDimension::D2,
                per_layer_views: false,
            },
        );
        self.pool.ensure_texture(
            device,
            "visbuf_depth32f",
            Texture2DKey {
                width,
                height,
                layers: 1,
                mip_levels: 1,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_dim: wgpu::TextureViewDimension::D2,
                per_layer_views: false,
            },
        );

        let unpadded_row = width * 8;
        let padded_row = unpadded_row.div_ceil(256) * 256;
        let vis_row_stride_texels = padded_row / 8;

        self.pool.write_slice(
            device,
            queue,
            "visbuf_raster_uniforms",
            &view_proj.to_cols_array(),
            wgpu::BufferUsages::UNIFORM,
        );
        let resolve_uniforms = GpuVisBufResolveUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos_exposure: [
                active_cam.position.x,
                active_cam.position.y,
                active_cam.position.z,
                1.0,
            ],
            light_dir_energy: [light_dir.x, light_dir.y, light_dir.z, light_energy],
            light_color_pad: [light_color[0], light_color[1], light_color[2], 1.0],
            viewport_params: [width, height, vis_row_stride_texels, 0],
        };
        self.pool.write_pod(
            device,
            queue,
            "visbuf_resolve_uniforms",
            &resolve_uniforms,
            wgpu::BufferUsages::UNIFORM,
        );

        let total_pixels = (width as usize) * (height as usize);
        let hdr_bytes = (total_pixels * std::mem::size_of::<[f32; 4]>()) as u64;
        self.pool.ensure_storage(
            device,
            "visbuf_out_hdr",
            hdr_bytes.max(16),
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool.write_pod(
            device,
            queue,
            "visbuf_out_resolve_stats",
            &GpuVisBufResolveStats::default(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );

        let cull_bgl = self.cull_bgl.as_ref().expect("cull_bgl");
        let _ = self.pool.ensure_buffer_bind_group(
            device,
            "visbuf_cull_bg",
            cull_bgl,
            &[
                "visbuf_cull_uniforms",
                "visbuf_meshlets",
                "visbuf_hiz_mips",
                "visbuf_indirect_draws",
                "visbuf_surviving_ids",
                "visbuf_indirect_header",
            ],
        );

        let raster_bgl = self.raster_bgl.as_ref().expect("raster_bgl");
        let _ = self.pool.ensure_buffer_bind_group(
            device,
            "visbuf_raster_bg",
            raster_bgl,
            &[
                "visbuf_raster_uniforms",
                "visbuf_surviving_ids",
                "visbuf_meshlets",
                "visbuf_instances",
                "visbuf_vertices",
                "visbuf_indices",
            ],
        );

        let resolve_bgl = self.resolve_bgl.as_ref().expect("resolve_bgl");
        let resolve_gen = self.pool.generation_hash(
            &[
                "visbuf_resolve_uniforms",
                "visbuf_vertices",
                "visbuf_indices",
                "visbuf_meshlets",
                "visbuf_instances",
                "visbuf_fntc_mlp",
                "visbuf_out_hdr",
                "visbuf_out_resolve_stats",
            ],
            &["visbuf_rg32uint"],
            &[],
        );
        let _ = self
            .pool
            .ensure_bind_group_with("visbuf_resolve_bg", resolve_gen, |v| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("visbuf_resolve_bg"),
                    layout: resolve_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: v.buf("visbuf_resolve_uniforms").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(
                                v.tex_view("visbuf_rg32uint"),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: v.buf("visbuf_vertices").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: v.buf("visbuf_indices").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: v.buf("visbuf_meshlets").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: v.buf("visbuf_instances").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: v.buf("visbuf_fntc_mlp").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: v.buf("visbuf_out_hdr").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: v.buf("visbuf_out_resolve_stats").as_entire_binding(),
                        },
                    ],
                })
            });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("visbuf_resident_encoder"),
        });

        // Pass 1: GPU-driven frustum + normal cone + Hi-Z culling
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass1_cull_meshlets_hiz"),
                timestamp_writes: None,
            });
            pass.set_pipeline(self.cull_pipeline.as_ref().expect("cull_pipeline"));
            pass.set_bind_group(0, self.pool.bind_group("visbuf_cull_bg"), &[]);
            pass.dispatch_workgroups((meshlets.len() as u32).div_ceil(64), 1, 1);
        }

        // Hardware single-draw-indirect VisBuffer rasterization
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pass1b_visbuf_raster"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.pool.texture("visbuf_rg32uint").view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: f64::from(VISBUF_CLEAR_DEPTH_BITS),
                            g: f64::from(VISBUF_CLEAR_PAYLOAD),
                            b: 0.0,
                            a: 0.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.pool.texture("visbuf_depth32f").view,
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
            rpass.set_pipeline(self.raster_pipeline.as_ref().expect("raster_pipeline"));
            rpass.set_bind_group(0, self.pool.bind_group("visbuf_raster_bg"), &[]);
            rpass.draw_indirect(self.pool.buffer("visbuf_indirect_header"), 0);
        }

        // Pass 2: Zero-overdraw VisBuffer -> inline .fntc / procedural PBR HDR resolve
        // (reads Rg32Uint visibility texture directly via textureLoad — zero copy_texture_to_buffer!)
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass2_resolve_visbuffer_pbr"),
                timestamp_writes: None,
            });
            pass.set_pipeline(self.resolve_pipeline.as_ref().expect("resolve_pipeline"));
            pass.set_bind_group(0, self.pool.bind_group("visbuf_resolve_bg"), &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }

        queue.submit(Some(encoder.finish()));

        let had_rays = self.resident_meta.is_some_and(|m| m.has_rays_surfaces);
        self.resident_meta = Some(VisBufResidentMeta {
            width,
            height,
            vis_row_stride_texels,
            meshlet_count: meshlets.len() as u32,
            has_rays_surfaces: had_rays,
        });
        Ok(self.resident_frame().expect("resident_meta just populated"))
    }

    /// Execute [`WGSL_VISBUF_TO_RAYSHOUSE_SURFACE`] directly against the GPU-resident 64-bit
    /// VisBuffer from [`Self::render_visbuf_resident`], emitting canonical 64-byte
    /// [`RaysHouseSurface`] records (`pos_depth`, `normal_roughness`, `albedo_metallic`,
    /// `motion_flags_id`) with **zero** CPU round-trips.
    pub fn bridge_to_rayshouse_surfaces_resident(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &PerspectiveCamera3D,
        prev_camera: Option<&PerspectiveCamera3D>,
        prev_instance_models: Option<&[[[f32; 4]; 4]]>,
        surface_flags_mask: u32,
    ) -> Result<&wgpu::Buffer, RenderHardwareError> {
        let meta = self.resident_meta.ok_or_else(|| {
            RenderHardwareError::Execution(
                "bridge_to_rayshouse_surfaces_resident called before render_visbuf_resident".into(),
            )
        })?;
        self.ensure_gpu_pipelines(device);

        let mut active_cam = *camera;
        active_cam.aspect_ratio = (meta.width as f32) / (meta.height as f32);
        let view_proj = active_cam.view_projection_matrix();

        let mut prev_cam = *prev_camera.unwrap_or(camera);
        prev_cam.aspect_ratio = (meta.width as f32) / (meta.height as f32);
        let prev_view_proj = prev_cam.view_projection_matrix();

        let has_prev_models = u32::from(prev_instance_models.is_some_and(|m| !m.is_empty()));
        let fallback_model = [Mat4::IDENTITY.to_cols_array_2d()];
        let prev_models_slice = prev_instance_models
            .filter(|m| !m.is_empty())
            .unwrap_or(&fallback_model);

        let cam_fwd = (active_cam.rotation * Vec3::NEG_Z).normalize_or_zero();
        let bridge_u = VisBufToRaysHouseUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            prev_view_proj: prev_view_proj.to_cols_array_2d(),
            camera_pos_near: [
                active_cam.position.x,
                active_cam.position.y,
                active_cam.position.z,
                active_cam.near,
            ],
            camera_fwd_far: [cam_fwd.x, cam_fwd.y, cam_fwd.z, active_cam.far],
            viewport_params: [
                meta.width,
                meta.height,
                meta.vis_row_stride_texels,
                surface_flags_mask,
            ],
            bridge_flags: [has_prev_models, 0, 0, 0],
        };

        let pixel_count = (meta.width as usize) * (meta.height as usize);
        let surf_bytes = (pixel_count * std::mem::size_of::<RaysHouseSurface>()).max(64) as u64;
        self.pool.write_pod(
            device,
            queue,
            "visbuf_bridge_u",
            &bridge_u,
            wgpu::BufferUsages::UNIFORM,
        );
        self.pool.write_slice(
            device,
            queue,
            "visbuf_prev_models",
            prev_models_slice,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.ensure_storage(
            device,
            "visbuf_rays_surfaces",
            surf_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );

        let bridge_bgl = self.bridge_bgl.as_ref().expect("bridge_bgl");
        let bridge_gen = self.pool.generation_hash(
            &[
                "visbuf_bridge_u",
                "visbuf_vertices",
                "visbuf_indices",
                "visbuf_meshlets",
                "visbuf_instances",
                "visbuf_prev_models",
                "visbuf_rays_surfaces",
            ],
            &["visbuf_rg32uint"],
            &[],
        );
        let _ = self
            .pool
            .ensure_bind_group_with("visbuf_bridge_bg", bridge_gen, |v| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("visbuf_bridge_bg"),
                    layout: bridge_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: v.buf("visbuf_bridge_u").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(
                                v.tex_view("visbuf_rg32uint"),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: v.buf("visbuf_vertices").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: v.buf("visbuf_indices").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: v.buf("visbuf_meshlets").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: v.buf("visbuf_instances").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: v.buf("visbuf_prev_models").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: v.buf("visbuf_rays_surfaces").as_entire_binding(),
                        },
                    ],
                })
            });

        #[cfg(debug_assertions)]
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("visbuf_to_rayshouse_bridge_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_visbuf_to_rayshouse_surface"),
                timestamp_writes: None,
            });
            pass.set_pipeline(self.bridge_pipeline.as_ref().expect("bridge_pipeline"));
            pass.set_bind_group(0, self.pool.bind_group("visbuf_bridge_bg"), &[]);
            pass.dispatch_workgroups(meta.width.div_ceil(8), meta.height.div_ceil(8), 1);
        }
        queue.submit(Some(encoder.finish()));
        #[cfg(debug_assertions)]
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(RenderHardwareError::Execution(format!(
                "VisBuffer -> RaysHouseSurface bridge validation error: {err}"
            )));
        }

        self.resident_meta = Some(VisBufResidentMeta {
            has_rays_surfaces: true,
            ..meta
        });
        Ok(self.pool.buffer("visbuf_rays_surfaces"))
    }

    /// Explicit opt-in synchronous CPU readback of the latest GPU-resident [`RaysHouseSurface`] buffer.
    pub fn readback_rays_surfaces(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<RaysHouseSurface>, RenderHardwareError> {
        let meta =
            self.resident_meta
                .filter(|m| m.has_rays_surfaces)
                .ok_or_else(|| {
                    RenderHardwareError::Execution(
                "readback_rays_surfaces called before bridge_to_rayshouse_surfaces_resident".into(),
            )
                })?;
        let pixel_count = (meta.width as usize) * (meta.height as usize);
        let byte_len = pixel_count * std::mem::size_of::<RaysHouseSurface>();
        self.pool
            .ensure_readback(device, "visbuf_staging_rays_surfaces", byte_len as u64);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("visbuf_readback_rays_surfaces"),
        });
        enc.copy_buffer_to_buffer(
            self.pool.buffer("visbuf_rays_surfaces"),
            0,
            self.pool.buffer("visbuf_staging_rays_surfaces"),
            0,
            byte_len as u64,
        );
        queue.submit(Some(enc.finish()));
        let raw = read_mapped_bytes(
            device,
            self.pool.buffer("visbuf_staging_rays_surfaces"),
            byte_len,
        )?;
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }

    /// Explicit opt-in synchronous CPU readback of the latest GPU-resident VisBuffer frame
    /// (intended for parity tests and captures, never per-frame hot loops).
    pub fn readback_resident_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<GpuVisBufFrameOutput, RenderHardwareError> {
        let meta = self.resident_meta.ok_or_else(|| {
            RenderHardwareError::Execution(
                "readback_resident_frame called before render_visbuf_resident".into(),
            )
        })?;
        let (width, height) = (meta.width, meta.height);
        let total_pixels = (width as usize) * (height as usize);
        let indirect_draws_bytes =
            meta.meshlet_count as u64 * std::mem::size_of::<GpuIndirectDrawIndexedArgs>() as u64;
        let vis_buf_bytes = u64::from(meta.vis_row_stride_texels * 8) * u64::from(height);
        let hdr_bytes = (total_pixels * std::mem::size_of::<[f32; 4]>()) as u64;
        let header_bytes = std::mem::size_of::<GpuCullIndirectHeader>() as u64;
        let rstats_bytes = std::mem::size_of::<GpuVisBufResolveStats>() as u64;

        let staging_header = create_readback_buf(device, "visbuf_staging_header", header_bytes);
        let staging_draws =
            create_readback_buf(device, "visbuf_staging_draws", indirect_draws_bytes.max(32));
        let staging_vis = create_readback_buf(device, "visbuf_staging_vis", vis_buf_bytes.max(64));
        let staging_hdr = create_readback_buf(device, "visbuf_staging_hdr", hdr_bytes.max(16));
        let staging_rstats = create_readback_buf(device, "visbuf_staging_rstats", rstats_bytes);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("visbuf_opt_in_readback_encoder"),
        });
        encoder.copy_buffer_to_buffer(
            self.pool.buffer("visbuf_indirect_header"),
            0,
            &staging_header,
            0,
            header_bytes,
        );
        if indirect_draws_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                self.pool.buffer("visbuf_indirect_draws"),
                0,
                &staging_draws,
                0,
                indirect_draws_bytes,
            );
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.pool.texture("visbuf_rg32uint").texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging_vis,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(meta.vis_row_stride_texels * 8),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        encoder.copy_buffer_to_buffer(
            self.pool.buffer("visbuf_out_hdr"),
            0,
            &staging_hdr,
            0,
            hdr_bytes,
        );
        encoder.copy_buffer_to_buffer(
            self.pool.buffer("visbuf_out_resolve_stats"),
            0,
            &staging_rstats,
            0,
            rstats_bytes,
        );
        queue.submit(Some(encoder.finish()));

        let header: GpuCullIndirectHeader = *bytemuck::from_bytes(&read_mapped_bytes(
            device,
            &staging_header,
            header_bytes as usize,
        )?);
        let draw_count = (header.stats.surviving_count as usize).min(meta.meshlet_count as usize);
        let indirect_draws = if indirect_draws_bytes > 0 && draw_count > 0 {
            let all_draws_raw =
                read_mapped_bytes(device, &staging_draws, indirect_draws_bytes as usize)?;
            let all_draws: &[GpuIndirectDrawIndexedArgs] = bytemuck::cast_slice(&all_draws_raw);
            all_draws[..draw_count].to_vec()
        } else {
            Vec::new()
        };

        let raw_vis = read_mapped_bytes(device, &staging_vis, vis_buf_bytes as usize)?;
        let vis_padded: &[GpuVisBufferTexel] = bytemuck::cast_slice(&raw_vis);
        let mut visbuf_texels = Vec::with_capacity(total_pixels);
        for y in 0..(height as usize) {
            let row_start = y * (meta.vis_row_stride_texels as usize);
            visbuf_texels.extend_from_slice(&vis_padded[row_start..row_start + (width as usize)]);
        }

        let raw_hdr = read_mapped_bytes(device, &staging_hdr, hdr_bytes as usize)?;
        let hdr_rgba: Vec<[f32; 4]> = bytemuck::cast_slice(&raw_hdr).to_vec();

        let resolve_stats: GpuVisBufResolveStats = *bytemuck::from_bytes(&read_mapped_bytes(
            device,
            &staging_rstats,
            rstats_bytes as usize,
        )?);

        Ok(GpuVisBufFrameOutput {
            width,
            height,
            cull_stats: header.stats,
            resolve_stats,
            indirect_draws,
            dispatch_indirect: GpuDispatchIndirectArgs {
                x: header.dispatch_x,
                y: header.dispatch_y,
                z: header.dispatch_z,
            },
            visbuf_texels,
            hdr_rgba,
            overdraw_waste_ratio: 0.0,
            used_hardware_gpu: true,
        })
    }

    /// Deterministic CPU software mirror matching `GPU_VISBUF_CULL_RESOLVE_WGSL` + rasterization.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn execute_cpu(
        &self,
        width: u32,
        height: u32,
        camera: &PerspectiveCamera3D,
        prev_hiz: &HiZPyramid,
        meshlets: &[GpuMeshletCullDesc],
        vertices: &[GpuVisBufVertex],
        indices: &[u32],
        instances: &[GpuVisBufInstance],
        light_dir: Vec3,
        light_color: [f32; 3],
        light_energy: f32,
    ) -> GpuVisBufFrameOutput {
        let w = width.max(1);
        let h = height.max(1);
        let mut active_cam = *camera;
        active_cam.aspect_ratio = (w as f32) / (h as f32);
        let view_proj = active_cam.view_projection_matrix();
        let frustum = Frustum::from_view_projection(&view_proj);

        // Pass 1 CPU mirror: frustum + normal cone + Hi-Z
        let mut cull_stats = GpuVisBufCullStats::default();
        let mut surviving_ids = Vec::new();
        let mut indirect_draws = Vec::new();

        for (idx, m) in meshlets.iter().enumerate() {
            let center = Vec3::new(m.sphere[0], m.sphere[1], m.sphere[2]);
            let radius = m.sphere[3];
            let mut in_frustum = true;
            for p in &frustum.planes {
                if p.distance_to(center) < -radius {
                    in_frustum = false;
                    break;
                }
            }
            if !in_frustum {
                cull_stats.culled_frustum_count += 1;
                continue;
            }

            let axis = Vec3::new(m.cone[0], m.cone[1], m.cone[2]);
            if crate::meshlet::cone_backfacing(
                active_cam.position - center,
                radius,
                axis,
                m.cone[3],
            ) {
                cull_stats.culled_backface_count += 1;
                continue;
            }

            let bmin = Vec3::new(m.bounds_min[0], m.bounds_min[1], m.bounds_min[2]);
            let bmax = Vec3::new(m.bounds_max[0], m.bounds_max[1], m.bounds_max[2]);
            if prev_hiz.is_aabb_occluded(bmin, bmax, view_proj) {
                cull_stats.culled_hiz_count += 1;
                continue;
            }

            cull_stats.surviving_count += 1;
            surviving_ids.push(idx as u32);
            indirect_draws.push(GpuIndirectDrawIndexedArgs {
                index_count: m.draw_info[0],
                instance_count: 1,
                first_index: m.draw_info[1],
                base_vertex: m.draw_info[2] as i32,
                first_instance: m.meshlet_info[3],
            });
        }

        // Software VisBuffer rasterization for surviving meshlets
        let total_pixels = (w as usize) * (h as usize);
        let mut visbuf_texels = vec![GpuVisBufferTexel::default(); total_pixels];

        for &meshlet_idx in &surviving_ids {
            let m = &meshlets[meshlet_idx as usize];
            let instance_id = m.draw_info[3];
            let Some(inst) = instances.get(instance_id as usize) else {
                continue;
            };
            let model = Mat4::from_cols_array_2d(&inst.model);
            let tri_count = m.meshlet_info[2] as usize;
            let first_idx = m.draw_info[1] as usize;
            let base_v = m.draw_info[2] as usize;

            for prim_id in 0..tri_count {
                let i0 = base_v + indices[first_idx + prim_id * 3] as usize;
                let i1 = base_v + indices[first_idx + prim_id * 3 + 1] as usize;
                let i2 = base_v + indices[first_idx + prim_id * 3 + 2] as usize;

                let wp0 = model.transform_point3(Vec3::from_array(vertices[i0].position));
                let wp1 = model.transform_point3(Vec3::from_array(vertices[i1].position));
                let wp2 = model.transform_point3(Vec3::from_array(vertices[i2].position));

                let c0 = view_proj * Vec4::new(wp0.x, wp0.y, wp0.z, 1.0);
                let c1 = view_proj * Vec4::new(wp1.x, wp1.y, wp1.z, 1.0);
                let c2 = view_proj * Vec4::new(wp2.x, wp2.y, wp2.z, 1.0);
                if c0.w <= 1e-5 || c1.w <= 1e-5 || c2.w <= 1e-5 {
                    continue;
                }
                let ndc0 = c0.truncate() / c0.w;
                let ndc1 = c1.truncate() / c1.w;
                let ndc2 = c2.truncate() / c2.w;

                let s0 = Vec2::new(
                    (ndc0.x * 0.5 + 0.5) * w as f32,
                    (1.0 - (ndc0.y * 0.5 + 0.5)) * h as f32,
                );
                let s1 = Vec2::new(
                    (ndc1.x * 0.5 + 0.5) * w as f32,
                    (1.0 - (ndc1.y * 0.5 + 0.5)) * h as f32,
                );
                let s2 = Vec2::new(
                    (ndc2.x * 0.5 + 0.5) * w as f32,
                    (1.0 - (ndc2.y * 0.5 + 0.5)) * h as f32,
                );

                let area = (s1.x - s0.x) * (s2.y - s0.y) - (s1.y - s0.y) * (s2.x - s0.x);
                if area.abs() < 1e-6 {
                    continue;
                }

                let min_x = s0.x.min(s1.x).min(s2.x).floor().max(0.0) as u32;
                let max_x = s0.x.max(s1.x).max(s2.x).ceil().min((w - 1) as f32) as u32;
                let min_y = s0.y.min(s1.y).min(s2.y).floor().max(0.0) as u32;
                let max_y = s0.y.max(s1.y).max(s2.y).ceil().min((h - 1) as f32) as u32;

                for py in min_y..=max_y {
                    for px in min_x..=max_x {
                        let p = Vec2::new(px as f32 + 0.5, py as f32 + 0.5);
                        let e0 = (s2.x - s1.x) * (p.y - s1.y) - (s2.y - s1.y) * (p.x - s1.x);
                        let e1 = (s0.x - s2.x) * (p.y - s2.y) - (s0.y - s2.y) * (p.x - s2.x);
                        let e2 = (s1.x - s0.x) * (p.y - s0.y) - (s1.y - s0.y) * (p.x - s0.x);
                        let inside = if area > 0.0 {
                            e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0
                        } else {
                            e0 <= 0.0 && e1 <= 0.0 && e2 <= 0.0
                        };
                        if !inside {
                            continue;
                        }
                        let inv_a = 1.0 / area;
                        let b0 = e0 * inv_a;
                        let b1 = e1 * inv_a;
                        let b2 = e2 * inv_a;
                        let z = (ndc0.z * b0 + ndc1.z * b1 + ndc2.z * b2).clamp(0.0, 1.0);
                        if !(0.0..=1.0).contains(&z) {
                            continue;
                        }
                        let z_bits = z.to_bits();
                        let pidx = (py as usize) * (w as usize) + (px as usize);
                        if z_bits < visbuf_texels[pidx].depth_bits {
                            visbuf_texels[pidx] = GpuVisBufferTexel {
                                depth_bits: z_bits,
                                payload: pack_visbuf_payload(
                                    instance_id,
                                    meshlet_idx,
                                    prim_id as u32,
                                ),
                            };
                        }
                    }
                }
            }
        }

        // Pass 2 CPU mirror: zero-overdraw material resolve
        let (hdr_rgba, resolve_stats) = self.resolve_visbuffer_cpu(
            w,
            h,
            &visbuf_texels,
            &active_cam,
            meshlets,
            vertices,
            indices,
            instances,
            light_dir,
            light_color,
            light_energy,
        );

        GpuVisBufFrameOutput {
            width: w,
            height: h,
            cull_stats,
            resolve_stats,
            indirect_draws,
            dispatch_indirect: GpuDispatchIndirectArgs {
                x: surviving_ids.len() as u32,
                y: 1,
                z: 1,
            },
            visbuf_texels,
            hdr_rgba,
            overdraw_waste_ratio: 0.0,
            used_hardware_gpu: false,
        }
    }

    /// Pass 2 CPU reference material resolve directly from packed 64-bit `GpuVisBufferTexel` slice.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn resolve_visbuffer_cpu(
        &self,
        width: u32,
        height: u32,
        visbuf_texels: &[GpuVisBufferTexel],
        camera: &PerspectiveCamera3D,
        meshlets: &[GpuMeshletCullDesc],
        vertices: &[GpuVisBufVertex],
        indices: &[u32],
        instances: &[GpuVisBufInstance],
        light_dir: Vec3,
        light_color: [f32; 3],
        light_energy: f32,
    ) -> (Vec<[f32; 4]>, GpuVisBufResolveStats) {
        let w = width.max(1);
        let h = height.max(1);
        let total = (w as usize) * (h as usize);
        let mut active_cam = *camera;
        active_cam.aspect_ratio = (w as f32) / (h as f32);
        let view_proj = active_cam.view_projection_matrix();

        let mut hdr = vec![[0.02_f32, 0.03, 0.05, 1.0]; total];
        let mut stats = GpuVisBufResolveStats::default();
        let l_dir = (-light_dir).normalize_or(Vec3::Y);
        let l_rad = Vec3::from_array(light_color) * light_energy;

        for py in 0..h {
            for px in 0..w {
                let idx = (py as usize) * (w as usize) + (px as usize);
                let Some(texel) = visbuf_texels.get(idx).copied() else {
                    continue;
                };
                let Some((instance_id, meshlet_id, prim_id)) = texel.decode_ids() else {
                    stats.background_pixels += 1;
                    continue;
                };
                let (Some(m), Some(inst)) = (
                    meshlets.get(meshlet_id as usize),
                    instances.get(instance_id as usize),
                ) else {
                    hdr[idx] = [0.0, 0.0, 0.0, 1.0];
                    continue;
                };

                let model = Mat4::from_cols_array_2d(&inst.model);
                let tri_base = m.draw_info[1] as usize + (prim_id as usize) * 3;
                let base_v = m.draw_info[2] as usize;
                let i0 = base_v + indices[tri_base] as usize;
                let i1 = base_v + indices[tri_base + 1] as usize;
                let i2 = base_v + indices[tri_base + 2] as usize;

                let v0 = &vertices[i0];
                let v1 = &vertices[i1];
                let v2 = &vertices[i2];

                let wp0 = model.transform_point3(Vec3::from_array(v0.position));
                let wp1 = model.transform_point3(Vec3::from_array(v1.position));
                let wp2 = model.transform_point3(Vec3::from_array(v2.position));

                let c0 = view_proj * Vec4::new(wp0.x, wp0.y, wp0.z, 1.0);
                let c1 = view_proj * Vec4::new(wp1.x, wp1.y, wp1.z, 1.0);
                let c2 = view_proj * Vec4::new(wp2.x, wp2.y, wp2.z, 1.0);

                let inv_w0 = 1.0 / if c0.w.abs() > 1e-5 { c0.w } else { 1e-5 };
                let inv_w1 = 1.0 / if c1.w.abs() > 1e-5 { c1.w } else { 1e-5 };
                let inv_w2 = 1.0 / if c2.w.abs() > 1e-5 { c2.w } else { 1e-5 };

                let p0 = c0.truncate().truncate() * inv_w0;
                let p1 = c1.truncate().truncate() * inv_w1;
                let p2 = c2.truncate().truncate() * inv_w2;

                let ndc_x = ((px as f32 + 0.5) / w as f32) * 2.0 - 1.0;
                let ndc_y = 1.0 - ((py as f32 + 0.5) / h as f32) * 2.0;

                let det = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
                let inv_det = if det.abs() > 1e-12 { 1.0 / det } else { 0.0 };

                let (ls0, ls1, ls2) = if det.abs() > 1e-12 {
                    let s0 = ((p1.x - ndc_x) * (p2.y - ndc_y) - (p1.y - ndc_y) * (p2.x - ndc_x))
                        * inv_det;
                    let s1 = ((p2.x - ndc_x) * (p0.y - ndc_y) - (p2.y - ndc_y) * (p0.x - ndc_x))
                        * inv_det;
                    (s0, s1, 1.0 - s0 - s1)
                } else {
                    (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
                };

                let d_ndc_dx = 2.0 / w as f32;
                let d_ndc_dy = -2.0 / h as f32;
                let dls0_dx = ((p1.y - p2.y) * inv_det) * d_ndc_dx;
                let dls1_dx = ((p2.y - p0.y) * inv_det) * d_ndc_dx;
                let dls2_dx = ((p0.y - p1.y) * inv_det) * d_ndc_dx;
                let dls0_dy = ((p2.x - p1.x) * inv_det) * d_ndc_dy;
                let dls1_dy = ((p0.x - p2.x) * inv_det) * d_ndc_dy;
                let dls2_dy = ((p1.x - p0.x) * inv_det) * d_ndc_dy;

                let q = ls0 * inv_w0 + ls1 * inv_w1 + ls2 * inv_w2;
                let w_interp = if q.abs() > 1e-12 { 1.0 / q } else { 1.0 };

                let b0 = ls0 * inv_w0 * w_interp;
                let b1 = ls1 * inv_w1 * w_interp;
                let b2 = ls2 * inv_w2 * w_interp;

                let world_pos = wp0 * b0 + wp1 * b1 + wp2 * b2;
                let interp_n = (model
                    * Vec4::from((
                        Vec3::from_array(v0.normal) * b0
                            + Vec3::from_array(v1.normal) * b1
                            + Vec3::from_array(v2.normal) * b2,
                        0.0,
                    )))
                .truncate()
                .normalize_or(Vec3::Y);

                let uv0 = Vec2::from_array(v0.uv);
                let uv1 = Vec2::from_array(v1.uv);
                let uv2 = Vec2::from_array(v2.uv);
                let uv = uv0 * b0 + uv1 * b1 + uv2 * b2;

                let dq_dx = dls0_dx * inv_w0 + dls1_dx * inv_w1 + dls2_dx * inv_w2;
                let dq_dy = dls0_dy * inv_w0 + dls1_dy * inv_w1 + dls2_dy * inv_w2;
                let df_dx =
                    uv0 * (dls0_dx * inv_w0) + uv1 * (dls1_dx * inv_w1) + uv2 * (dls2_dx * inv_w2);
                let df_dy =
                    uv0 * (dls0_dy * inv_w0) + uv1 * (dls1_dy * inv_w1) + uv2 * (dls2_dy * inv_w2);
                let ddx_uv = (df_dx - uv * dq_dx) * w_interp;
                let ddy_uv = (df_dy - uv * dq_dy) * w_interp;

                let mut albedo = Vec3::new(
                    inst.albedo_roughness[0],
                    inst.albedo_roughness[1],
                    inst.albedo_roughness[2],
                );
                let mut roughness = inst.albedo_roughness[3].clamp(0.04, 1.0);
                let mut metallic = inst.emissive_metallic[3].clamp(0.0, 1.0);
                let mut ao = 1.0_f32;
                let mut n = interp_n;

                if inst.material_params[0] != 0 {
                    let latent: [f32; MLP_IN_DIM] = [
                        uv.x,
                        uv.y,
                        ddx_uv.x,
                        ddy_uv.y,
                        ((instance_id & 255) as f32) / 255.0,
                        ((meshlet_id & 255) as f32) / 255.0,
                        (prim_id as f32) / 63.0,
                        (uv.x * 4.0).fract(),
                        (uv.y * 4.0).fract(),
                        (interp_n.x * 0.5 + 0.5).clamp(0.0, 1.0),
                        (interp_n.y * 0.5 + 0.5).clamp(0.0, 1.0),
                        (interp_n.z * 0.5 + 0.5).clamp(0.0, 1.0),
                        0.5,
                        0.0,
                        0.0,
                        0.0,
                    ];
                    let out = evaluate_mlp(&self.fntc_weights, latent);
                    ao = out[CH_AO].clamp(0.0, 1.0);
                    albedo = Vec3::new(
                        out[CH_DIFFUSE_R].clamp(0.0, 1.0),
                        out[CH_DIFFUSE_G].clamp(0.0, 1.0),
                        out[CH_DIFFUSE_B].clamp(0.0, 1.0),
                    );
                    metallic = out[CH_METALNESS].clamp(0.0, 1.0);
                    roughness = out[CH_ROUGHNESS].clamp(0.04, 1.0);
                    let n_pert = Vec3::new(
                        out[CH_NORMAL_X],
                        out[CH_NORMAL_Y],
                        out[CH_NORMAL_Z].max(1e-4),
                    )
                    .normalize_or(Vec3::Z);
                    n = interp_n.lerp(n_pert, 0.35).normalize_or(Vec3::Y);
                    stats.fntc_pixels += 1;
                } else {
                    let fw = (ddx_uv.x.abs() + ddy_uv.x.abs())
                        .max(ddx_uv.y.abs() + ddy_uv.y.abs())
                        .max(1e-4);
                    let fade = (1.0 - fw * 6.0).clamp(0.0, 1.0);
                    let cx = (uv.x * 8.0).floor() as i32;
                    let cy = (uv.y * 8.0).floor() as i32;
                    let checker = ((cx + cy) & 1) == 0;
                    let target = if checker { 1.08 } else { 0.78 };
                    let mod_val = 1.0 + (target - 1.0) * (fade * 0.35);
                    albedo = (albedo * mod_val).clamp(Vec3::ZERO, Vec3::ONE);
                    stats.procedural_pixels += 1;
                }

                let view_dir = (active_cam.position - world_pos).normalize_or(Vec3::Z);
                let half_vec = (view_dir + l_dir).normalize_or(Vec3::Y);
                let ndotl = n.dot(l_dir).max(0.0);
                let ndotv = n.dot(view_dir).max(1e-4);
                let ndoth = n.dot(half_vec).max(0.0);
                let hdotv = half_vec.dot(view_dir).max(0.0);

                let alpha = roughness * roughness;
                let a2 = alpha * alpha;
                let d_denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
                let ndf = a2 / (PI * d_denom * d_denom).max(1e-6);

                let k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
                let gv = ndotv / (ndotv * (1.0 - k) + k);
                let gl = ndotl / (ndotl * (1.0 - k) + k).max(1e-4);
                let f0 = Vec3::splat(0.04).lerp(albedo, metallic);
                let fresnel = f0 + (Vec3::ONE - f0) * (1.0 - hdotv).powi(5);

                let specular = (ndf * gv * gl * fresnel) / (4.0 * ndotv * ndotl).max(1e-4);
                let kd = (Vec3::ONE - fresnel) * (1.0 - metallic);
                let diffuse = kd * albedo / PI;
                let ambient = albedo * (0.14 + 0.08 * (n.y * 0.5 + 0.5)) * ao;
                let emissive = Vec3::new(
                    inst.emissive_metallic[0],
                    inst.emissive_metallic[1],
                    inst.emissive_metallic[2],
                );
                let rgb =
                    ((diffuse + specular) * l_rad * ndotl + ambient + emissive).max(Vec3::ZERO);

                stats.pixels_shaded += 1;
                hdr[idx] = [rgb.x, rgb.y, rgb.z, 1.0];
            }
        }

        (hdr, stats)
    }

    /// Borrow the active `.fntc` MLP weights.
    #[must_use]
    pub const fn fntc_weights(&self) -> &FntcMlpWeights {
        &self.fntc_weights
    }

    /// Packed `.fntc` FP16 weights length (`3,144` u32 words = `12,576` B).
    #[must_use]
    pub fn fntc_packed_len(&self) -> usize {
        self.fntc_packed.len().min(FNTC_MLP_PACKED_U32_LEN)
    }
}

// ============================================================================
// 2. Hybrid 3D Gaussian Splatting (3DGS) + VisBuffer Compositor (`#253–#260`)
// ============================================================================

/// 3D Gaussian Splat primitive (Kerbl et al. 2023) with Degree 0..=3 Spherical Harmonics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianSplat3D {
    /// World-space center `(x, y, z)`.
    pub position: [f32; 3],
    /// Opacity in `[0.0, 1.0]`.
    pub opacity: f32,
    /// Linear positive axis scales `(sx, sy, sz)`.
    pub scale: [f32; 3],
    /// Unit quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
    /// Degree 0..=3 Spherical Harmonics (`16` RGB coefficients).
    pub sh_coeffs: [[f32; 3]; 16],
}

impl Default for GaussianSplat3D {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            opacity: 1.0,
            scale: [0.25, 0.25, 0.25],
            rotation: [0.0, 0.0, 0.0, 1.0],
            sh_coeffs: [[0.0; 3]; 16],
        }
    }
}

impl GaussianSplat3D {
    /// Construct a splat from `.ply`-style log-scales and inverse-sigmoid opacity logit.
    #[must_use]
    pub fn from_log_scales(
        position: [f32; 3],
        log_scale: [f32; 3],
        rotation: [f32; 4],
        opacity_logit: f32,
        sh_coeffs: [[f32; 3]; 16],
    ) -> Self {
        let scale = [
            log_scale[0].clamp(-12.0, 6.0).exp(),
            log_scale[1].clamp(-12.0, 6.0).exp(),
            log_scale[2].clamp(-12.0, 6.0).exp(),
        ];
        let opacity = (1.0 / (1.0 + (-opacity_logit).exp())).clamp(0.0, 1.0);
        Self {
            position,
            opacity,
            scale,
            rotation,
            sh_coeffs,
        }
    }

    /// Set constant Degree-0 DC RGB color (stored via `0.28209479` basis offset around `0.5`).
    #[must_use]
    pub fn with_dc_color(mut self, rgb: [f32; 3]) -> Self {
        const SH_C0: f32 = 0.282_094_79;
        self.sh_coeffs[0] = [
            (rgb[0] - 0.5) / SH_C0,
            (rgb[1] - 0.5) / SH_C0,
            (rgb[2] - 0.5) / SH_C0,
        ];
        self
    }

    /// Reconstruct the symmetric 3×3 world-space 3D covariance matrix
    /// $\Sigma = R(q) \cdot \operatorname{diag}(s_x^2, s_y^2, s_z^2) \cdot R(q)^T$.
    #[must_use]
    pub fn covariance_3d(&self) -> Mat3 {
        let q = Quat::from_xyzw(
            self.rotation[0],
            self.rotation[1],
            self.rotation[2],
            self.rotation[3],
        )
        .normalize();
        let rot = Mat3::from_quat(q);
        let sx = self.scale[0].abs().max(1e-6);
        let sy = self.scale[1].abs().max(1e-6);
        let sz = self.scale[2].abs().max(1e-6);
        let m = Mat3::from_cols(rot.x_axis * sx, rot.y_axis * sy, rot.z_axis * sz);
        m * m.transpose()
    }

    /// Convert to 16-byte-aligned [`GpuGaussianSplat3D`] for WGSL upload.
    #[must_use]
    pub fn to_gpu(&self) -> GpuGaussianSplat3D {
        let mut sh_packed = [[0.0_f32; 4]; 16];
        for (dst, src) in sh_packed.iter_mut().zip(&self.sh_coeffs) {
            *dst = [src[0], src[1], src[2], 0.0];
        }
        GpuGaussianSplat3D {
            pos_opacity: [
                self.position[0],
                self.position[1],
                self.position[2],
                self.opacity,
            ],
            scale_pad: [self.scale[0], self.scale[1], self.scale[2], 0.0],
            rotation: self.rotation,
            sh_coeffs: sh_packed,
        }
    }
}

/// GPU-aligned 3D Gaussian Splat struct matching `HYBRID_3DGS_COMPOSITE_WGSL` (304 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuGaussianSplat3D {
    pub pos_opacity: [f32; 4],
    pub scale_pad: [f32; 4],
    pub rotation: [f32; 4],
    pub sh_coeffs: [[f32; 4]; 16],
}

/// Projected 2D screen-space Gaussian splat with EWA conic inverse and 3σ bounds.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ProjectedSplat2D {
    /// Screen-space center `(x, y)` in pixel coordinates, plus `z = depth_view`, `w = ndc_z`.
    pub center_depth: [f32; 4],
    /// Conic inverse `(a, b, c)` of $\Sigma_{2D}^{-1}$ and `w = radius_px` ($3\sigma$ bound).
    pub conic_radius: [f32; 4],
    /// Evaluated Degree-3 SH linear RGB color and `w = opacity`.
    pub color_opacity: [f32; 4],
    /// Symmetric 2D covariance `[cov_xx, cov_xy, cov_yy]` (with `+ 0.3 I` filter) and `source_index`.
    pub sigma2d_and_id: [f32; 4],
}

impl ProjectedSplat2D {
    /// Screen-space center `[x, y]` in pixels.
    #[inline]
    #[must_use]
    pub const fn center_px(&self) -> [f32; 2] {
        [self.center_depth[0], self.center_depth[1]]
    }

    /// Positive view-space distance from camera.
    #[inline]
    #[must_use]
    pub const fn depth_view(&self) -> f32 {
        self.center_depth[2]
    }

    /// Normalized `[0.0, 1.0]` VisBuffer-compatible depth.
    #[inline]
    #[must_use]
    pub const fn ndc_z(&self) -> f32 {
        self.center_depth[3]
    }

    /// Conic inverse `[a, b, c]` of $\Sigma_{2D}^{-1}$.
    #[inline]
    #[must_use]
    pub const fn conic(&self) -> [f32; 3] {
        [
            self.conic_radius[0],
            self.conic_radius[1],
            self.conic_radius[2],
        ]
    }

    /// $3\sigma$ screen bounding radius in pixels.
    #[inline]
    #[must_use]
    pub const fn radius_px(&self) -> f32 {
        self.conic_radius[3]
    }

    /// Determinant $\det(\Sigma_{2D}) = \sigma_{xx}\sigma_{yy} - \sigma_{xy}^2$.
    #[inline]
    #[must_use]
    pub fn sigma_2d_determinant(&self) -> f32 {
        self.sigma2d_and_id[0] * self.sigma2d_and_id[2]
            - self.sigma2d_and_id[1] * self.sigma2d_and_id[1]
    }
}

/// Evaluate view-dependent Degree 0..=3 Spherical Harmonics (`16` RGB coefficients),
/// clamped non-negative (`max(0.0)`).
#[must_use]
pub fn eval_sh_deg3_rgb(sh_coeffs: &[[f32; 3]; 16], view_dir: Vec3) -> [f32; 3] {
    const SH_C0: f32 = 0.282_094_79;
    const SH_C1: f32 = 0.488_602_51;
    const SH_C2: [f32; 5] = [
        1.092_548_4,
        -1.092_548_4,
        0.315_391_57,
        -1.092_548_4,
        0.546_274_2,
    ];
    const SH_C3: [f32; 7] = [
        -0.590_043_6,
        2.890_611_4,
        -0.457_045_8,
        0.373_176_33,
        -0.457_045_8,
        1.445_305_7,
        -0.590_043_6,
    ];

    let d = view_dir.normalize_or(Vec3::NEG_Z);
    let (x, y, z) = (d.x, d.y, d.z);
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let yz = y * z;
    let xz = x * z;

    let mut acc = Vec3::from_array(sh_coeffs[0]) * SH_C0;
    acc += Vec3::from_array(sh_coeffs[1]) * (-SH_C1 * y);
    acc += Vec3::from_array(sh_coeffs[2]) * (SH_C1 * z);
    acc += Vec3::from_array(sh_coeffs[3]) * (-SH_C1 * x);

    acc += Vec3::from_array(sh_coeffs[4]) * (SH_C2[0] * xy);
    acc += Vec3::from_array(sh_coeffs[5]) * (SH_C2[1] * yz);
    acc += Vec3::from_array(sh_coeffs[6]) * (SH_C2[2] * (2.0 * zz - xx - yy));
    acc += Vec3::from_array(sh_coeffs[7]) * (SH_C2[3] * xz);
    acc += Vec3::from_array(sh_coeffs[8]) * (SH_C2[4] * (xx - yy));

    acc += Vec3::from_array(sh_coeffs[9]) * (SH_C3[0] * y * (3.0 * xx - yy));
    acc += Vec3::from_array(sh_coeffs[10]) * (SH_C3[1] * xy * z);
    acc += Vec3::from_array(sh_coeffs[11]) * (SH_C3[2] * y * (4.0 * zz - xx - yy));
    acc += Vec3::from_array(sh_coeffs[12]) * (SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy));
    acc += Vec3::from_array(sh_coeffs[13]) * (SH_C3[4] * x * (4.0 * zz - xx - yy));
    acc += Vec3::from_array(sh_coeffs[14]) * (SH_C3[5] * z * (xx - yy));
    acc += Vec3::from_array(sh_coeffs[15]) * (SH_C3[6] * x * (xx - 3.0 * yy));

    let res = (acc + Vec3::splat(0.5)).max(Vec3::ZERO);
    [res.x, res.y, res.z]
}

/// Convert an IEEE-754 `f32` into an order-preserving sortable `u32` key.
#[inline]
#[must_use]
pub const fn float_to_sortable_u32(v: f32) -> u32 {
    let bits = v.to_bits();
    let mask = if (bits & 0x8000_0000) != 0 {
        0xFFFF_FFFF
    } else {
        0x8000_0000
    };
    bits ^ mask
}

/// $O(N)$ linear-time 4-pass 8-bit LSD radix sort over `(sortable_depth_key, payload_index)`.
///
/// Sorts strictly ascending (front-to-back) with zero `partial_cmp` calls.
pub fn radix_sort_splat_depth_keys(items: &mut [(u32, u32)]) {
    if items.len() <= 1 {
        return;
    }
    let mut scratch = vec![(0u32, 0u32); items.len()];
    let mut counts = [0usize; 256];

    for pass in 0..4u32 {
        let shift = pass * 8;
        counts.fill(0);
        for &(key, _) in items.iter() {
            let bucket = ((key >> shift) & 0xFF) as usize;
            counts[bucket] += 1;
        }
        let mut offset = 0usize;
        for c in &mut counts {
            let count = *c;
            *c = offset;
            offset += count;
        }
        for &item in items.iter() {
            let bucket = ((item.0 >> shift) & 0xFF) as usize;
            let dst = counts[bucket];
            counts[bucket] = dst + 1;
            scratch[dst] = item;
        }
        items.copy_from_slice(&scratch);
    }
}

/// Project 3D Gaussian splats onto the 2D image plane with EWA Jacobian covariance
/// $\Sigma_{2D} = J W \Sigma W^T J^T + 0.3 I$, evaluate Degree-3 SH RGB, and sort front-to-back
/// using $O(N)$ radix sort.
#[must_use]
pub fn project_and_sort_3dgs_splats(
    splats: &[GaussianSplat3D],
    camera: &PerspectiveCamera3D,
    viewport_width: u32,
    viewport_height: u32,
) -> Vec<ProjectedSplat2D> {
    if splats.is_empty() {
        return Vec::new();
    }
    let w = viewport_width.max(1) as f32;
    let h = viewport_height.max(1) as f32;

    let mut active_cam = *camera;
    active_cam.aspect_ratio = w / h;
    let view = active_cam.view_matrix();
    let proj = active_cam.projection_matrix();
    let view_proj = proj * view;

    let tan_half_y = (active_cam.fov_y_radians * 0.5).tan().max(1e-4);
    let tan_half_x = (tan_half_y * active_cam.aspect_ratio).max(1e-4);
    let focal_y = h * 0.5 / tan_half_y;
    let focal_x = w * 0.5 / tan_half_x;

    let w_rot = Mat3::from_mat4(view);
    let lim_x = 1.3 * tan_half_x;
    let lim_y = 1.3 * tan_half_y;

    let mut projected = Vec::with_capacity(splats.len());
    let mut sort_pairs = Vec::with_capacity(splats.len());

    for (idx, splat) in splats.iter().enumerate() {
        if splat.opacity <= (1.0 / 255.0) {
            continue;
        }
        let world_pos = Vec3::from_array(splat.position);
        let t_view = view.transform_point3(world_pos);
        // Camera looks down -Z in view space; visible depth = -t_view.z
        let depth_view = -t_view.z;
        if depth_view <= active_cam.near {
            continue;
        }

        let clip = view_proj * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
        if clip.w <= 1e-6 {
            continue;
        }
        let ndc_z = clip.z / clip.w;
        if !(0.0..=1.0).contains(&ndc_z) {
            continue;
        }

        let center_x = (clip.x / clip.w * 0.5 + 0.5) * w;
        let center_y = (1.0 - (clip.y / clip.w * 0.5 + 0.5)) * h;

        // Perspective projection Jacobian J (2x3) with Kerbl et al. frustum tangent clamp
        let tx = (t_view.x / depth_view).clamp(-lim_x, lim_x) * depth_view;
        let ty = (t_view.y / depth_view).clamp(-lim_y, lim_y) * depth_view;
        let inv_z = 1.0 / depth_view;
        let inv_z2 = inv_z * inv_z;

        let j_row0 = Vec3::new(focal_x * inv_z, 0.0, focal_x * tx * inv_z2);
        let j_row1 = Vec3::new(0.0, -focal_y * inv_z, -focal_y * ty * inv_z2);

        let t0 = w_rot.transpose() * j_row0;
        let t1 = w_rot.transpose() * j_row1;

        let sigma3d = splat.covariance_3d();
        let s_t0 = sigma3d * t0;
        let s_t1 = sigma3d * t1;

        // Low-pass dilation filter (+ 0.3 I) prevents sub-pixel popping and ensures det > 0
        let cov_xx = t0.dot(s_t0) + 0.3;
        let cov_xy = t0.dot(s_t1);
        let cov_yy = t1.dot(s_t1) + 0.3;

        let det = cov_xx * cov_yy - cov_xy * cov_xy;
        if det <= 1e-8 {
            continue;
        }
        let inv_det = 1.0 / det;
        let conic_a = cov_yy * inv_det;
        let conic_b = -cov_xy * inv_det;
        let conic_c = cov_xx * inv_det;

        let mid = 0.5 * (cov_xx + cov_yy);
        let disc = (mid * mid - det).max(0.0).sqrt();
        let lambda_max = (mid + disc).max(0.0);
        let radius_px = (3.0 * lambda_max.sqrt()).ceil().max(1.0);

        if center_x + radius_px < 0.0
            || center_x - radius_px > w
            || center_y + radius_px < 0.0
            || center_y - radius_px > h
        {
            continue;
        }

        let view_dir = (world_pos - active_cam.position).normalize_or(Vec3::NEG_Z);
        let color_rgb = eval_sh_deg3_rgb(&splat.sh_coeffs, view_dir);

        let proj_slot = projected.len() as u32;
        projected.push(ProjectedSplat2D {
            center_depth: [center_x, center_y, depth_view, ndc_z],
            conic_radius: [conic_a, conic_b, conic_c, radius_px],
            color_opacity: [color_rgb[0], color_rgb[1], color_rgb[2], splat.opacity],
            sigma2d_and_id: [cov_xx, cov_xy, cov_yy, idx as f32],
        });
        sort_pairs.push((float_to_sortable_u32(depth_view), proj_slot));
    }

    radix_sort_splat_depth_keys(&mut sort_pairs);
    sort_pairs
        .into_iter()
        .map(|(_, slot)| projected[slot as usize])
        .collect()
}

/// Output produced by depth-accurate 3DGS + `VisBuffer` compositing.
#[derive(Clone, Debug, PartialEq)]
pub struct Composite3dgsOutput {
    pub width: u32,
    pub height: u32,
    pub hdr_rgba: Vec<[f32; 4]>,
    pub early_terminated_pixels: u64,
    pub visbuf_occluded_splat_tests: u64,
    pub blended_splat_evals: u64,
}

/// Composite front-to-back sorted 3D Gaussian splats over an opaque `VisBuffer` HDR color &
/// normalized `[0.0, 1.0]` depth buffer, depth-testing against solid meshlets and stopping
/// early when transmittance $T < 1/255$.
#[must_use]
pub fn composite_3dgs_over_visbuffer(
    sorted_splats: &[ProjectedSplat2D],
    vis_depth: &[f32],
    vis_hdr_rgba: &[[f32; 4]],
    width: u32,
    height: u32,
) -> Composite3dgsOutput {
    let w = width.max(1);
    let h = height.max(1);
    let total = (w as usize) * (h as usize);

    let mut transmittance = vec![1.0_f32; total];
    let mut terminated = vec![false; total];
    let mut accum_rgb = vec![[0.0_f32; 3]; total];
    let mut early_terminated_pixels = 0u64;
    let mut visbuf_occluded_splat_tests = 0u64;
    let mut blended_splat_evals = 0u64;

    const ALPHA_EPS: f32 = 1.0 / 255.0;

    for splat in sorted_splats {
        let [cx, cy] = splat.center_px();
        let rad = splat.radius_px();
        let min_x = (cx - rad).floor().max(0.0) as u32;
        let max_x = (cx + rad).ceil().min((w - 1) as f32) as u32;
        let min_y = (cy - rad).floor().max(0.0) as u32;
        let max_y = (cy + rad).ceil().min((h - 1) as f32) as u32;
        if min_x > max_x || min_y > max_y {
            continue;
        }

        let [a, b, c] = splat.conic();
        let splat_z = splat.ndc_z();
        let splat_opacity = splat.color_opacity[3];

        for py in min_y..=max_y {
            let dy = (py as f32 + 0.5) - cy;
            let row = (py as usize) * (w as usize);
            for px in min_x..=max_x {
                let idx = row + (px as usize);
                if terminated[idx] {
                    continue;
                }
                let t_cur = transmittance[idx];
                if t_cur < ALPHA_EPS {
                    terminated[idx] = true;
                    early_terminated_pixels += 1;
                    continue;
                }

                let solid_depth = vis_depth.get(idx).copied().unwrap_or(1.0);
                if splat_z > solid_depth {
                    visbuf_occluded_splat_tests += 1;
                    continue;
                }

                let dx = (px as f32 + 0.5) - cx;
                let power = -0.5 * (a * dx * dx + 2.0 * b * dx * dy + c * dy * dy);
                if power > 0.0 {
                    continue;
                }
                let alpha = (splat_opacity * power.exp()).min(0.99);
                if alpha < ALPHA_EPS {
                    continue;
                }

                let weight = t_cur * alpha;
                accum_rgb[idx][0] += weight * splat.color_opacity[0];
                accum_rgb[idx][1] += weight * splat.color_opacity[1];
                accum_rgb[idx][2] += weight * splat.color_opacity[2];
                let t_next = t_cur * (1.0 - alpha);
                transmittance[idx] = t_next;
                blended_splat_evals += 1;

                if t_next < ALPHA_EPS {
                    terminated[idx] = true;
                    early_terminated_pixels += 1;
                }
            }
        }
    }

    let mut hdr_rgba = Vec::with_capacity(total);
    for idx in 0..total {
        let bg = vis_hdr_rgba
            .get(idx)
            .copied()
            .unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let t = transmittance[idx];
        hdr_rgba.push([
            accum_rgb[idx][0] + t * bg[0],
            accum_rgb[idx][1] + t * bg[1],
            accum_rgb[idx][2] + t * bg[2],
            1.0,
        ]);
    }

    Composite3dgsOutput {
        width: w,
        height: h,
        hdr_rgba,
        early_terminated_pixels,
        visbuf_occluded_splat_tests,
        blended_splat_evals,
    }
}

/// Backwards-compatible alias for [`GPU_VISBUF_RESOLVE_WGSL`] (the cull pass now lives in its
/// own [`GPU_VISBUF_CULL_WGSL`] module so every module stays within WebGPU's 8-storage-buffer
/// limit).
pub const GPU_VISBUF_CULL_RESOLVE_WGSL: &str = GPU_VISBUF_RESOLVE_WGSL;

/// WGSL compute shader implementing 3D Gaussian Splatting EWA projection (`cs_project_3dgs_splats`,
/// 4 storage buffers <= 8 WebGPU core limit).
pub const HYBRID_3DGS_PROJECT_WGSL: &str = r#"
struct GpuGaussianSplat3D {
    pos_opacity: vec4<f32>,
    scale_pad: vec4<f32>,
    rotation: vec4<f32>,
    sh_coeffs: array<vec4<f32>, 16>,
};

struct ProjectedSplat2D {
    center_depth: vec4<f32>,
    conic_radius: vec4<f32>,
    color_opacity: vec4<f32>,
    sigma2d_and_id: vec4<f32>,
};

struct SplatProjUniforms {
    view: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    camera_pos_near: vec4<f32>,
    viewport_focal: vec4<f32>,
    counts: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_splat_proj: SplatProjUniforms;
@group(0) @binding(1) var<storage, read> in_splats: array<GpuGaussianSplat3D>;
@group(0) @binding(2) var<storage, read_write> out_projected: array<ProjectedSplat2D>;
@group(0) @binding(3) var<storage, read_write> out_sort_keys: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> out_proj_count: atomic<u32>;

fn quat_to_mat3(q_raw: vec4<f32>) -> mat3x3<f32> {
    let q = normalize(q_raw);
    let x = q.x;
    let y = q.y;
    let z = q.z;
    let w = q.w;
    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;
    let xx = x * x2;
    let xy = x * y2;
    let xz = x * z2;
    let yy = y * y2;
    let yz = y * z2;
    let zz = z * z2;
    let wx = w * x2;
    let wy = w * y2;
    let wz = w * z2;
    return mat3x3<f32>(
        vec3<f32>(1.0 - (yy + zz), xy + wz, xz - wy),
        vec3<f32>(xy - wz, 1.0 - (xx + zz), yz + wx),
        vec3<f32>(xz + wy, yz - wx, 1.0 - (xx + yy)),
    );
}

fn eval_sh_deg3_wgsl(sh: array<vec4<f32>, 16>, dir_raw: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir_raw);
    let x = d.x;
    let y = d.y;
    let z = d.z;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let yz = y * z;
    let xz = x * z;

    var acc = sh[0].xyz * 0.28209479;
    acc += sh[1].xyz * (-0.48860251 * y);
    acc += sh[2].xyz * (0.48860251 * z);
    acc += sh[3].xyz * (-0.48860251 * x);

    acc += sh[4].xyz * (1.0925484 * xy);
    acc += sh[5].xyz * (-1.0925484 * yz);
    acc += sh[6].xyz * (0.31539157 * (2.0 * zz - xx - yy));
    acc += sh[7].xyz * (-1.0925484 * xz);
    acc += sh[8].xyz * (0.5462742 * (xx - yy));

    acc += sh[9].xyz * (-0.5900436 * y * (3.0 * xx - yy));
    acc += sh[10].xyz * (2.8906114 * xy * z);
    acc += sh[11].xyz * (-0.4570458 * y * (4.0 * zz - xx - yy));
    acc += sh[12].xyz * (0.37317633 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy));
    acc += sh[13].xyz * (-0.4570458 * x * (4.0 * zz - xx - yy));
    acc += sh[14].xyz * (1.4453057 * z * (xx - yy));
    acc += sh[15].xyz * (-0.5900436 * x * (xx - 3.0 * yy));

    return max(acc + vec3<f32>(0.5), vec3<f32>(0.0));
}

fn float_to_sortable_u32_wgsl(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    let mask = select(0x80000000u, 0xFFFFFFFFu, (bits & 0x80000000u) != 0u);
    return bits ^ mask;
}

@compute @workgroup_size(64, 1, 1)
fn cs_project_3dgs_splats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u_splat_proj.counts.x) {
        return;
    }

    let splat = in_splats[idx];
    let opacity = splat.pos_opacity.w;
    if (opacity <= (1.0 / 255.0)) {
        return;
    }

    let world_pos = splat.pos_opacity.xyz;
    let t_view = (u_splat_proj.view * vec4<f32>(world_pos, 1.0)).xyz;
    let depth_view = -t_view.z;
    if (depth_view <= u_splat_proj.camera_pos_near.w) {
        return;
    }

    let clip = u_splat_proj.view_proj * vec4<f32>(world_pos, 1.0);
    if (clip.w <= 1e-6) {
        return;
    }
    let ndc_z = clip.z / clip.w;
    if (ndc_z < 0.0 || ndc_z > 1.0) {
        return;
    }

    let w = u_splat_proj.viewport_focal.x;
    let h = u_splat_proj.viewport_focal.y;
    let focal_x = u_splat_proj.viewport_focal.z;
    let focal_y = u_splat_proj.viewport_focal.w;

    let center_x = (clip.x / clip.w * 0.5 + 0.5) * w;
    let center_y = (1.0 - (clip.y / clip.w * 0.5 + 0.5)) * h;

    let rot = quat_to_mat3(splat.rotation);
    let sx = max(abs(splat.scale_pad.x), 1e-6);
    let sy = max(abs(splat.scale_pad.y), 1e-6);
    let sz = max(abs(splat.scale_pad.z), 1e-6);
    let m = mat3x3<f32>(rot[0] * sx, rot[1] * sy, rot[2] * sz);
    let sigma3d = m * transpose(m);

    let w_rot = mat3x3<f32>(
        u_splat_proj.view[0].xyz,
        u_splat_proj.view[1].xyz,
        u_splat_proj.view[2].xyz,
    );
    let wt = transpose(w_rot);
    let inv_z = 1.0 / depth_view;
    let inv_z2 = inv_z * inv_z;

    let j_row0 = vec3<f32>(focal_x * inv_z, 0.0, focal_x * t_view.x * inv_z2);
    let j_row1 = vec3<f32>(0.0, -focal_y * inv_z, -focal_y * t_view.y * inv_z2);
    let t0 = wt * j_row0;
    let t1 = wt * j_row1;

    let s_t0 = sigma3d * t0;
    let s_t1 = sigma3d * t1;
    let cov_xx = dot(t0, s_t0) + 0.3;
    let cov_xy = dot(t0, s_t1);
    let cov_yy = dot(t1, s_t1) + 0.3;
    let det = cov_xx * cov_yy - cov_xy * cov_xy;
    if (det <= 1e-8) {
        return;
    }

    let inv_det = 1.0 / det;
    let conic_a = cov_yy * inv_det;
    let conic_b = -cov_xy * inv_det;
    let conic_c = cov_xx * inv_det;

    let mid = 0.5 * (cov_xx + cov_yy);
    let disc = sqrt(max(mid * mid - det, 0.0));
    let radius_px = max(ceil(3.0 * sqrt(max(mid + disc, 0.0))), 1.0);

    let color_rgb = eval_sh_deg3_wgsl(splat.sh_coeffs, world_pos - u_splat_proj.camera_pos_near.xyz);
    let slot = atomicAdd(&out_proj_count, 1u);
    out_projected[slot] = ProjectedSplat2D(
        vec4<f32>(center_x, center_y, depth_view, ndc_z),
        vec4<f32>(conic_a, conic_b, conic_c, radius_px),
        vec4<f32>(color_rgb, opacity),
        vec4<f32>(cov_xx, cov_xy, cov_yy, f32(idx)),
    );
    out_sort_keys[slot] = vec2<u32>(float_to_sortable_u32_wgsl(depth_view), slot);
}
"#;

/// WGSL compute shader implementing depth-accurate `VisBuffer` alpha-transmittance compositing
/// (`cs_composite_3dgs_visbuf`, 5 storage buffers <= 8 WebGPU core limit).
pub const HYBRID_3DGS_COMPOSITE_WGSL: &str = r#"
struct ProjectedSplat2D {
    center_depth: vec4<f32>,
    conic_radius: vec4<f32>,
    color_opacity: vec4<f32>,
    sigma2d_and_id: vec4<f32>,
};

struct SplatCompUniforms {
    viewport_splats: vec4<u32>,
};

struct SplatCompStatsAtomic {
    early_terminated_pixels: atomic<u32>,
    occluded_tests: atomic<u32>,
    blended_evals: atomic<u32>,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> u_splat_comp: SplatCompUniforms;
@group(0) @binding(1) var<storage, read> sorted_splats: array<ProjectedSplat2D>;
@group(0) @binding(2) var<storage, read> vis_depth_in: array<f32>;
@group(0) @binding(3) var<storage, read> vis_hdr_in: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_comp_hdr: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_comp_stats: SplatCompStatsAtomic;

@compute @workgroup_size(8, 8, 1)
fn cs_composite_3dgs_visbuf(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u_splat_comp.viewport_splats.x;
    let height = u_splat_comp.viewport_splats.y;
    let splat_count = u_splat_comp.viewport_splats.z;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let pidx = gid.y * width + gid.x;
    let px_c = f32(gid.x) + 0.5;
    let py_c = f32(gid.y) + 0.5;
    let solid_depth = vis_depth_in[pidx];
    let bg = vis_hdr_in[pidx];

    var t: f32 = 1.0;
    var accum = vec3<f32>(0.0);
    let alpha_eps: f32 = 1.0 / 255.0;

    for (var i = 0u; i < splat_count; i += 1u) {
        let s = sorted_splats[i];
        let dx = px_c - s.center_depth.x;
        let dy = py_c - s.center_depth.y;
        let rad = s.conic_radius.w;
        if (abs(dx) > rad || abs(dy) > rad) {
            continue;
        }
        if (s.center_depth.w > solid_depth) {
            atomicAdd(&out_comp_stats.occluded_tests, 1u);
            continue;
        }
        let power = -0.5 * (
            s.conic_radius.x * dx * dx
            + 2.0 * s.conic_radius.y * dx * dy
            + s.conic_radius.z * dy * dy
        );
        if (power > 0.0) {
            continue;
        }
        let alpha = min(s.color_opacity.w * exp(power), 0.99);
        if (alpha < alpha_eps) {
            continue;
        }
        accum += (t * alpha) * s.color_opacity.rgb;
        t *= (1.0 - alpha);
        atomicAdd(&out_comp_stats.blended_evals, 1u);
        if (t < alpha_eps) {
            atomicAdd(&out_comp_stats.early_terminated_pixels, 1u);
            break;
        }
    }

    out_comp_hdr[pidx] = vec4<f32>(accum + t * bg.rgb, 1.0);
}
"#;

/// Dispatch `cs_composite_3dgs_visbuf` on hardware `wgpu::Device` over pre-sorted splats and
/// VisBuffer depth/color buffers.
pub fn composite_3dgs_over_visbuffer_gpu(
    device_wrap: &WgpuRenderDevice,
    sorted_splats: &[ProjectedSplat2D],
    vis_depth: &[f32],
    vis_hdr_rgba: &[[f32; 4]],
    width: u32,
    height: u32,
) -> Result<(Composite3dgsOutput, bool), RenderHardwareError> {
    let w = width.max(1);
    let h = height.max(1);
    let total = (w as usize) * (h as usize);

    let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue()) else {
        return Ok((
            composite_3dgs_over_visbuffer(sorted_splats, vis_depth, vis_hdr_rgba, w, h),
            false,
        ));
    };

    let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("hybrid_3dgs_composite_wgsl"),
        source: wgpu::ShaderSource::Wgsl(HYBRID_3DGS_COMPOSITE_WGSL.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("3dgs_comp_bgl"),
        entries: &[
            bgl_uniform(0, wgpu::ShaderStages::COMPUTE),
            bgl_storage(1, wgpu::ShaderStages::COMPUTE, true),
            bgl_storage(2, wgpu::ShaderStages::COMPUTE, true),
            bgl_storage(3, wgpu::ShaderStages::COMPUTE, true),
            bgl_storage(4, wgpu::ShaderStages::COMPUTE, false),
            bgl_storage(5, wgpu::ShaderStages::COMPUTE, false),
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("3dgs_comp_layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cs_composite_3dgs_visbuf"),
        layout: Some(&layout),
        module: &sm,
        entry_point: Some("cs_composite_3dgs_visbuf"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct SplatCompUniforms {
        viewport_splats: [u32; 4],
    }
    #[repr(C)]
    #[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
    struct SplatCompStats {
        early_terminated_pixels: u32,
        occluded_tests: u32,
        blended_evals: u32,
        _pad0: u32,
    }

    let u_comp = SplatCompUniforms {
        viewport_splats: [w, h, sorted_splats.len() as u32, 0],
    };
    let dummy_splat = ProjectedSplat2D::default();
    let splat_slice = if sorted_splats.is_empty() {
        std::slice::from_ref(&dummy_splat)
    } else {
        sorted_splats
    };
    let mut padded_depth = vec![1.0_f32; total];
    let d_copy = vis_depth.len().min(total);
    padded_depth[..d_copy].copy_from_slice(&vis_depth[..d_copy]);
    let mut padded_hdr = vec![[0.0_f32, 0.0, 0.0, 1.0]; total];
    let h_copy = vis_hdr_rgba.len().min(total);
    padded_hdr[..h_copy].copy_from_slice(&vis_hdr_rgba[..h_copy]);

    let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("3dgs_comp_u"),
        contents: bytemuck::bytes_of(&u_comp),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let splat_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("3dgs_comp_splats"),
        contents: bytemuck::cast_slice(splat_slice),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let depth_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("3dgs_comp_depth"),
        contents: bytemuck::cast_slice(&padded_depth),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let bg_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("3dgs_comp_bg"),
        contents: bytemuck::cast_slice(&padded_hdr),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let hdr_bytes = (total * std::mem::size_of::<[f32; 4]>()) as u64;
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("3dgs_comp_out"),
        size: hdr_bytes.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let stats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("3dgs_comp_stats"),
        contents: bytemuck::bytes_of(&SplatCompStats::default()),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });

    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("3dgs_comp_bg_desc"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: u_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: splat_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: depth_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: bg_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: out_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: stats_buf.as_entire_binding(),
            },
        ],
    });

    let staging_out = create_readback_buf(device, "3dgs_staging_out", hdr_bytes.max(16));
    let staging_stats = create_readback_buf(
        device,
        "3dgs_staging_stats",
        std::mem::size_of::<SplatCompStats>() as u64,
    );

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("3dgs_comp_encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("3dgs_comp_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
    }
    encoder.copy_buffer_to_buffer(&out_buf, 0, &staging_out, 0, hdr_bytes);
    encoder.copy_buffer_to_buffer(
        &stats_buf,
        0,
        &staging_stats,
        0,
        std::mem::size_of::<SplatCompStats>() as u64,
    );
    queue.submit(Some(encoder.finish()));

    let out_bytes = read_mapped_bytes(device, &staging_out, hdr_bytes as usize)?;
    let hdr_rgba: Vec<[f32; 4]> = bytemuck::cast_slice(&out_bytes).to_vec();
    let stats: SplatCompStats = *bytemuck::from_bytes(&read_mapped_bytes(
        device,
        &staging_stats,
        std::mem::size_of::<SplatCompStats>(),
    )?);

    Ok((
        Composite3dgsOutput {
            width: w,
            height: h,
            hdr_rgba,
            early_terminated_pixels: u64::from(stats.early_terminated_pixels),
            visbuf_occluded_splat_tests: u64::from(stats.occluded_tests),
            blended_splat_evals: u64::from(stats.blended_evals),
        },
        true,
    ))
}

// ============================================================================
// 3. Portable Vendor-Free WGSL Super-Resolution (`ForeplaySR` — `#313`)
// ============================================================================

/// Compute low-discrepancy Halton `(2, 3)` sub-pixel jitter in `(-0.5, +0.5)` pixel offsets.
#[must_use]
pub fn halton_jitter_2_3(frame_idx: u32) -> [f32; 2] {
    fn radical_inverse(mut index: u32, base: u32) -> f32 {
        let mut f = 1.0_f32;
        let mut r = 0.0_f32;
        let inv_base = 1.0 / (base as f32);
        while index > 0 {
            f *= inv_base;
            r += f * ((index % base) as f32);
            index /= base;
        }
        r
    }

    let idx = (frame_idx % 16) + 1;
    [radical_inverse(idx, 2) - 0.5, radical_inverse(idx, 3) - 0.5]
}

/// Convert linear RGB to reversible Karis YCoCg color space.
#[inline]
#[must_use]
pub fn rgb_to_ycocg(rgb: [f32; 3]) -> [f32; 3] {
    let r = rgb[0];
    let g = rgb[1];
    let b = rgb[2];
    let y = 0.25 * r + 0.5 * g + 0.25 * b;
    let co = 0.5 * r - 0.5 * b;
    let cg = -0.25 * r + 0.5 * g - 0.25 * b;
    [y, co, cg]
}

/// Convert YCoCg back to linear RGB.
#[inline]
#[must_use]
pub fn ycocg_to_rgb(ycocg: [f32; 3]) -> [f32; 3] {
    let y = ycocg[0];
    let co = ycocg[1];
    let cg = ycocg[2];
    [y + co - cg, y + cg, y - co - cg]
}

/// Configuration for [`ForeplaySrUpscaler`] (`50%..75%` render resolution -> `100%` output).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForeplaySrConfig {
    pub render_width: u32,
    pub render_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    /// YCoCg 3×3 neighborhood variance clipping tightness (`gamma`, typically `1.0..1.5`).
    pub variance_clip_gamma: f32,
    /// Temporal blend weight toward current frame (`0.08..0.20`).
    pub current_frame_weight: f32,
    /// RCAS edge-adaptive sharpening strength in `[0.0, 1.0]`.
    pub rcas_sharpness: f32,
}

impl ForeplaySrConfig {
    /// Construct a `ForeplaySR` upscaler configuration from target output dimensions and
    /// `render_scale` clamped to `[0.50, 1.0]`.
    #[must_use]
    pub fn new(output_width: u32, output_height: u32, render_scale: f32) -> Self {
        let ow = output_width.max(1);
        let oh = output_height.max(1);
        let scale = render_scale.clamp(0.5, 1.0);
        let rw = ((ow as f32) * scale).round().max(1.0) as u32;
        let rh = ((oh as f32) * scale).round().max(1.0) as u32;
        Self {
            render_width: rw,
            render_height: rh,
            output_width: ow,
            output_height: oh,
            variance_clip_gamma: 1.25,
            current_frame_weight: 0.12,
            rcas_sharpness: 0.65,
        }
    }
}

impl Default for ForeplaySrConfig {
    fn default() -> Self {
        Self::new(1920, 1080, 0.67)
    }
}

/// Persistent temporal history buffer storing pre-RCAS upscaled HDR frames.
#[derive(Clone, Debug, PartialEq)]
pub struct ForeplaySrHistoryBuffer {
    pub width: u32,
    pub height: u32,
    pub color_hdr: Vec<[f32; 4]>,
    pub frame_index: u32,
    pub valid: bool,
}

impl ForeplaySrHistoryBuffer {
    /// Allocate an empty history buffer at full output resolution.
    #[must_use]
    pub fn new(output_width: u32, output_height: u32) -> Self {
        let w = output_width.max(1);
        let h = output_height.max(1);
        Self {
            width: w,
            height: h,
            color_hdr: vec![[0.0, 0.0, 0.0, 1.0]; (w as usize) * (h as usize)],
            frame_index: 0,
            valid: false,
        }
    }

    /// Clear temporal history (e.g., on camera cut or scene teleport).
    pub fn reset(&mut self) {
        self.color_hdr.fill([0.0, 0.0, 0.0, 1.0]);
        self.frame_index = 0;
        self.valid = false;
    }
}

/// Output produced by [`ForeplaySrUpscaler::upscale`].
#[derive(Clone, Debug, PartialEq)]
pub struct ForeplaySrOutput {
    pub width: u32,
    pub height: u32,
    pub hdr_rgba: Vec<[f32; 4]>,
    pub jitter_px: [f32; 2],
    pub disocclusion_clamped_pixels: u64,
    pub used_hardware_gpu: bool,
}

/// WGSL compute kernels for vendor-free `ForeplaySR` spatial-temporal super-resolution:
/// 1. `cs_foreplay_sr_taau`: Lanczos-2 sub-pixel upsample + motion-vector reprojection +
///    YCoCg 3×3 neighborhood variance AABB clipping.
/// 2. `cs_foreplay_sr_rcas`: Contrast-adaptive RCAS sharpening pass.
pub const FOREPLAY_SR_WGSL: &str = r#"
struct ForeplaySrUniforms {
    dims: vec4<u32>,
    params: vec4<f32>,
};

struct SrStatsAtomic {
    clamped_pixels: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u_sr: ForeplaySrUniforms;
@group(0) @binding(1) var<storage, read> in_lowres_hdr: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> in_motion_px: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> in_history_hdr: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_taau_hdr: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_sr_stats: SrStatsAtomic;

const SR_PI: f32 = 3.14159265359;

fn luma_rec709(c: vec3<f32>) -> f32 {
    return max(dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
}

fn karis_tonemap(c: vec3<f32>) -> vec3<f32> {
    let pos = max(c, vec3<f32>(0.0));
    return pos / (1.0 + luma_rec709(pos));
}

fn karis_untonemap(c: vec3<f32>) -> vec3<f32> {
    let pos = max(c, vec3<f32>(0.0));
    let l = min(luma_rec709(pos), 0.9995);
    return pos / (1.0 - l);
}

fn rgb_to_ycocg_wgsl(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
        0.5 * c.r - 0.5 * c.b,
        -0.25 * c.r + 0.5 * c.g - 0.25 * c.b,
    );
}

fn ycocg_to_rgb_wgsl(ycc: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        ycc.x + ycc.y - ycc.z,
        ycc.x + ycc.z,
        ycc.x - ycc.y - ycc.z,
    );
}

fn lanczos2_weight(x: f32) -> f32 {
    let ax = abs(x);
    if (ax < 1e-4) {
        return 1.0;
    }
    if (ax >= 2.0) {
        return 0.0;
    }
    let px = SR_PI * ax;
    let hpx = 0.5 * px;
    return (sin(px) * sin(hpx)) / (px * hpx);
}

fn sample_lowres(ix: i32, iy: i32, rw: u32, rh: u32) -> vec3<f32> {
    let cx = u32(clamp(ix, 0, i32(rw) - 1));
    let cy = u32(clamp(iy, 0, i32(rh) - 1));
    return max(in_lowres_hdr[cy * rw + cx].rgb, vec3<f32>(0.0));
}

fn sample_history_bilinear(hx: f32, hy: f32, ow: u32, oh: u32) -> vec3<f32> {
    let fx = clamp(hx, 0.0, f32(ow - 1u));
    let fy = clamp(hy, 0.0, f32(oh - 1u));
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let x1 = min(x0 + 1, i32(ow) - 1);
    let y1 = min(y0 + 1, i32(oh) - 1);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);

    let c00 = in_history_hdr[u32(y0) * ow + u32(x0)].rgb;
    let c10 = in_history_hdr[u32(y0) * ow + u32(x1)].rgb;
    let c01 = in_history_hdr[u32(y1) * ow + u32(x0)].rgb;
    let c11 = in_history_hdr[u32(y1) * ow + u32(x1)].rgb;
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

fn clip_aabb_ycocg(bmin: vec3<f32>, bmax: vec3<f32>, center: vec3<f32>, hist: vec3<f32>) -> vec3<f32> {
    let ext = 0.5 * (bmax - bmin);
    let box_center = 0.5 * (bmax + bmin);
    let v_clip = hist - box_center;
    let v_unit = v_clip / max(ext, vec3<f32>(1e-5));
    let max_unit = max(abs(v_unit.x), max(abs(v_unit.y), abs(v_unit.z)));
    if (max_unit > 1.0) {
        return box_center + v_clip / max_unit;
    }
    return clamp(hist, bmin, bmax);
}

@compute @workgroup_size(8, 8, 1)
fn cs_foreplay_sr_taau(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rw = u_sr.dims.x;
    let rh = u_sr.dims.y;
    let ow = u_sr.dims.z;
    let oh = u_sr.dims.w;
    if (gid.x >= ow || gid.y >= oh) {
        return;
    }

    let rx = ((f32(gid.x) + 0.5) * f32(rw) / f32(ow)) - 0.5 - u_sr.params.x;
    let ry = ((f32(gid.y) + 0.5) * f32(rh) / f32(oh)) - 0.5 - u_sr.params.y;
    let cx = i32(floor(rx));
    let cy = i32(floor(ry));

    // Sub-pixel Lanczos-2 4x4 reconstruction with neighborhood min/max anti-ringing clamp.
    var sum_rgb = vec3<f32>(0.0);
    var sum_w: f32 = 0.0;
    var local_min = vec3<f32>(1e9);
    var local_max = vec3<f32>(-1e9);

    for (var dy = -1; dy <= 2; dy += 1) {
        let wy = lanczos2_weight(ry - f32(cy + dy));
        for (var dx = -1; dx <= 2; dx += 1) {
            let wx = lanczos2_weight(rx - f32(cx + dx));
            let w = wx * wy;
            let tap = karis_tonemap(sample_lowres(cx + dx, cy + dy, rw, rh));
            sum_rgb += tap * w;
            sum_w += w;
            if (dx >= 0 && dx <= 1 && dy >= 0 && dy <= 1) {
                local_min = min(local_min, tap);
                local_max = max(local_max, tap);
            }
        }
    }
    let upsampled_tm = clamp(sum_rgb / max(sum_w, 1e-5), local_min, local_max);

    // 3x3 YCoCg neighborhood variance statistics for anti-ghosting AABB clipping.
    let ncx = i32(round(rx));
    let ncy = i32(round(ry));
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var aabb_min = vec3<f32>(1e9);
    var aabb_max = vec3<f32>(-1e9);

    for (var dy = -1; dy <= 1; dy += 1) {
        for (var dx = -1; dx <= 1; dx += 1) {
            let tap_ycc = rgb_to_ycocg_wgsl(karis_tonemap(sample_lowres(ncx + dx, ncy + dy, rw, rh)));
            m1 += tap_ycc;
            m2 += tap_ycc * tap_ycc;
            aabb_min = min(aabb_min, tap_ycc);
            aabb_max = max(aabb_max, tap_ycc);
        }
    }
    m1 /= 9.0;
    m2 /= 9.0;
    let sigma = sqrt(max(m2 - m1 * m1, vec3<f32>(0.0)));
    let gamma = u_sr.params.z;
    let clip_min = max(aabb_min, m1 - gamma * sigma);
    let clip_max = min(aabb_max, m1 + gamma * sigma);

    let out_idx = gid.y * ow + gid.x;
    let history_valid = u_sr.params.w > 0.5;
    if (!history_valid) {
        out_taau_hdr[out_idx] = vec4<f32>(karis_untonemap(upsampled_tm), 1.0);
        return;
    }

    let mv_rx = u32(clamp(ncx, 0, i32(rw) - 1));
    let mv_ry = u32(clamp(ncy, 0, i32(rh) - 1));
    let mv_low = in_motion_px[mv_ry * rw + mv_rx];
    let scale_x = f32(ow) / f32(rw);
    let scale_y = f32(oh) / f32(rh);
    let prev_x = f32(gid.x) - mv_low.x * scale_x;
    let prev_y = f32(gid.y) - mv_low.y * scale_y;

    if (prev_x < 0.0 || prev_y < 0.0 || prev_x > f32(ow - 1u) || prev_y > f32(oh - 1u)) {
        atomicAdd(&out_sr_stats.clamped_pixels, 1u);
        out_taau_hdr[out_idx] = vec4<f32>(karis_untonemap(upsampled_tm), 1.0);
        return;
    }

    let hist_tm = karis_tonemap(sample_history_bilinear(prev_x, prev_y, ow, oh));
    let hist_ycc = rgb_to_ycocg_wgsl(hist_tm);
    let clipped_ycc = clamp(clip_aabb_ycocg(clip_min, clip_max, m1, hist_ycc), clip_min, clip_max);
    if (length(clipped_ycc - hist_ycc) > 1e-4) {
        atomicAdd(&out_sr_stats.clamped_pixels, 1u);
    }

    let clipped_tm = clamp(ycocg_to_rgb_wgsl(clipped_ycc), vec3<f32>(0.0), vec3<f32>(0.999));
    let alpha = clamp(0.12 + min(length(mv_low) * 0.02, 0.25), 0.08, 0.45);
    let accum_tm = mix(clipped_tm, upsampled_tm, alpha);
    out_taau_hdr[out_idx] = vec4<f32>(karis_untonemap(accum_tm), 1.0);
}

// ============================================================================
// Pass 2: Robust Contrast-Adaptive Sharpening (RCAS)
// ============================================================================

@group(0) @binding(10) var<uniform> u_rcas: ForeplaySrUniforms;
@group(0) @binding(11) var<storage, read> in_taau_hdr: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read_write> out_final_hdr: array<vec4<f32>>;

fn load_taau(x: i32, y: i32, ow: u32, oh: u32) -> vec3<f32> {
    let cx = u32(clamp(x, 0, i32(ow) - 1));
    let cy = u32(clamp(y, 0, i32(oh) - 1));
    return max(in_taau_hdr[cy * ow + cx].rgb, vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_foreplay_sr_rcas(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ow = u_rcas.dims.z;
    let oh = u_rcas.dims.w;
    if (gid.x >= ow || gid.y >= oh) {
        return;
    }

    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let c = load_taau(ix, iy, ow, oh);
    let n = load_taau(ix, iy - 1, ow, oh);
    let s = load_taau(ix, iy + 1, ow, oh);
    let w_tap = load_taau(ix - 1, iy, ow, oh);
    let e = load_taau(ix + 1, iy, ow, oh);

    let lc = luma_rec709(c);
    let ln = luma_rec709(n);
    let ls = luma_rec709(s);
    let lw = luma_rec709(w_tap);
    let le = luma_rec709(e);

    let mn = min(lc, min(min(ln, ls), min(lw, le)));
    let mx = max(lc, max(max(ln, ls), max(lw, le)));
    let contrast = (mx - mn) / (mx + 1e-4);
    let adaptive = clamp(1.0 - contrast, 0.0, 1.0);
    let lobe = -0.1875 * clamp(u_rcas.params.x, 0.0, 1.0) * adaptive;
    let sharpened = max((c + lobe * (n + s + w_tap + e)) / (1.0 + 4.0 * lobe), vec3<f32>(0.0));

    out_final_hdr[gid.y * ow + gid.x] = vec4<f32>(sharpened, 1.0);
}
"#;

/// Borrowed GPU-resident handles produced by [`ForeplaySrUpscaler::upscale_resident`]
/// without CPU readbacks.
#[derive(Debug)]
pub struct ForeplaySrResidentOutput<'a> {
    pub width: u32,
    pub height: u32,
    pub final_hdr_buf: &'a wgpu::Buffer,
    pub history_hdr_buf: &'a wgpu::Buffer,
    pub stats_buf: &'a wgpu::Buffer,
    pub jitter_px: [f32; 2],
}

#[derive(Clone, Copy, Debug)]
struct ForeplaySrResidentMeta {
    width: u32,
    height: u32,
    jitter_px: [f32; 2],
    last_taau_key: &'static str,
}

/// Prepared dispatch metadata returned by [`ForeplaySrUpscaler::prepare_resident_buffers`]
/// so callers can fuse `ForeplaySR` TAAU + RCAS into a shared `ComputePass` with zero extra
/// `CommandEncoder`s or `queue.submit()`s.
#[derive(Clone, Copy, Debug)]
pub struct ForeplaySrPreparedDispatch {
    taau_bg_key: &'static str,
    rcas_bg_key: &'static str,
    output_width: u32,
    output_height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SrUniforms {
    dims: [u32; 4],
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct SrStats {
    clamped_pixels: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

/// Portable vendor-free spatial-temporal super-resolution upscaler (`ForeplaySR`).
#[derive(Debug)]
pub struct ForeplaySrUpscaler {
    config: ForeplaySrConfig,
    history: ForeplaySrHistoryBuffer,
    taau_pipeline: Option<wgpu::ComputePipeline>,
    rcas_pipeline: Option<wgpu::ComputePipeline>,
    taau_bgl: Option<wgpu::BindGroupLayout>,
    rcas_bgl: Option<wgpu::BindGroupLayout>,
    pool: GpuBufferPool,
    has_gpu_history: bool,
    resident_meta: Option<ForeplaySrResidentMeta>,
}

impl ForeplaySrUpscaler {
    /// Construct a new `ForeplaySrUpscaler` with pre-allocated history buffer.
    #[must_use]
    pub fn new(config: ForeplaySrConfig) -> Self {
        let history = ForeplaySrHistoryBuffer::new(config.output_width, config.output_height);
        Self {
            config,
            history,
            taau_pipeline: None,
            rcas_pipeline: None,
            taau_bgl: None,
            rcas_bgl: None,
            pool: GpuBufferPool::new(),
            has_gpu_history: false,
            resident_meta: None,
        }
    }

    /// Borrow active configuration.
    #[must_use]
    pub const fn config(&self) -> &ForeplaySrConfig {
        &self.config
    }

    /// Borrow temporal history buffer.
    #[must_use]
    pub const fn history(&self) -> &ForeplaySrHistoryBuffer {
        &self.history
    }

    /// Cumulative GPU buffer/bind-group allocation & reuse metrics for this upscaler.
    #[inline]
    #[must_use]
    pub const fn gpu_alloc_metrics(&self) -> GpuAllocMetrics {
        self.pool.metrics()
    }

    /// Borrow GPU-resident output & ping-pong history buffers from the most recent
    /// [`Self::upscale_resident`] or [`Self::upscale_resident_buffers`] dispatch.
    #[must_use]
    pub fn resident_output(&self) -> Option<ForeplaySrResidentOutput<'_>> {
        let meta = self.resident_meta?;
        Some(ForeplaySrResidentOutput {
            width: meta.width,
            height: meta.height,
            final_hdr_buf: self.pool.buffer("sr_final_out"),
            history_hdr_buf: self.pool.buffer(meta.last_taau_key),
            stats_buf: self.pool.buffer("sr_stats"),
            jitter_px: meta.jitter_px,
        })
    }

    /// Return the Halton `(2, 3)` sub-pixel jitter offset to apply for the upcoming frame.
    #[must_use]
    pub fn next_jitter(&self) -> [f32; 2] {
        halton_jitter_2_3(self.history.frame_index)
    }

    /// Reset temporal history (e.g., on camera cut).
    pub fn reset_history(&mut self) {
        self.history.reset();
        self.has_gpu_history = false;
        self.resident_meta = None;
    }

    fn ensure_gpu_pipelines(&mut self, device: &wgpu::Device) {
        if self.taau_pipeline.is_some() && self.rcas_pipeline.is_some() {
            return;
        }
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("foreplay_sr_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FOREPLAY_SR_WGSL.into()),
        });
        let taau_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("foreplay_sr_taau_bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::COMPUTE),
                bgl_storage(1, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(2, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(3, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(4, wgpu::ShaderStages::COMPUTE, false),
                bgl_storage(5, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let taau_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("foreplay_sr_taau_layout"),
            bind_group_layouts: &[Some(&taau_bgl)],
            immediate_size: 0,
        });
        let taau_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_foreplay_sr_taau"),
            layout: Some(&taau_layout),
            module: &sm,
            entry_point: Some("cs_foreplay_sr_taau"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let rcas_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("foreplay_sr_rcas_bgl"),
            entries: &[
                bgl_uniform(10, wgpu::ShaderStages::COMPUTE),
                bgl_storage(11, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(12, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let rcas_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("foreplay_sr_rcas_layout"),
            bind_group_layouts: &[Some(&rcas_bgl)],
            immediate_size: 0,
        });
        let rcas_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_foreplay_sr_rcas"),
            layout: Some(&rcas_layout),
            module: &sm,
            entry_point: Some("cs_foreplay_sr_rcas"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        self.taau_bgl = Some(taau_bgl);
        self.taau_pipeline = Some(taau_pipeline);
        self.rcas_bgl = Some(rcas_bgl);
        self.rcas_pipeline = Some(rcas_pipeline);
    }

    /// Upscale `lowres_hdr` (`render_width x render_height`) + render-space `motion_vectors_px`
    /// to full `output_width x output_height` HDR RGBA using hardware `wgpu::Device` when
    /// available, or deterministic CPU fallback.
    pub fn upscale(
        &mut self,
        device_opt: Option<&WgpuRenderDevice>,
        lowres_hdr: &[[f32; 4]],
        motion_vectors_px: &[[f32; 2]],
    ) -> Result<ForeplaySrOutput, RenderHardwareError> {
        if let Some(wrap) = device_opt
            && let (Some(device), Some(queue)) = (wrap.device(), wrap.queue())
        {
            return self.upscale_gpu(device, queue, lowres_hdr, motion_vectors_px);
        }
        Ok(self.upscale_cpu(lowres_hdr, motion_vectors_px))
    }

    /// Execute `FOREPLAY_SR_WGSL` (`cs_foreplay_sr_taau` + `cs_foreplay_sr_rcas`) on `wgpu::Device`
    /// with optional CPU readback (`readback_output = false` keeps all outputs & history GPU-resident).
    pub fn upscale_gpu_with_readback(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lowres_hdr: &[[f32; 4]],
        motion_vectors_px: &[[f32; 2]],
        readback_output: bool,
    ) -> Result<Option<ForeplaySrOutput>, RenderHardwareError> {
        let _ = self.upscale_resident(device, queue, lowres_hdr, motion_vectors_px)?;
        if readback_output {
            self.readback_resident_output(device, queue).map(Some)
        } else {
            Ok(None)
        }
    }

    /// Execute `FOREPLAY_SR_WGSL` (`cs_foreplay_sr_taau` + `cs_foreplay_sr_rcas`) on `wgpu::Device`
    /// and perform explicit CPU readback (for parity tests and diagnostics). For zero-readback
    /// frame loops, use [`Self::upscale_resident`] or [`Self::upscale_resident_buffers`].
    pub fn upscale_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lowres_hdr: &[[f32; 4]],
        motion_vectors_px: &[[f32; 2]],
    ) -> Result<ForeplaySrOutput, RenderHardwareError> {
        let _ = self.upscale_resident(device, queue, lowres_hdr, motion_vectors_px)?;
        self.readback_resident_output(device, queue)
    }

    /// Upload `lowres_hdr` and `motion_vectors_px` into pooled GPU storage buffers and execute
    /// `ForeplaySR` TAAU + RCAS with ping-pong GPU-resident history and **zero** CPU readbacks.
    pub fn upscale_resident(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lowres_hdr: &[[f32; 4]],
        motion_vectors_px: &[[f32; 2]],
    ) -> Result<ForeplaySrResidentOutput<'_>, RenderHardwareError> {
        let rw = self.config.render_width;
        let rh = self.config.render_height;
        let low_len = (rw as usize) * (rh as usize);

        let mut padded_low = vec![[0.0_f32, 0.0, 0.0, 1.0]; low_len];
        let copy_low = lowres_hdr.len().min(low_len);
        padded_low[..copy_low].copy_from_slice(&lowres_hdr[..copy_low]);

        let mut padded_mv = vec![[0.0_f32, 0.0]; low_len];
        let copy_mv = motion_vectors_px.len().min(low_len);
        padded_mv[..copy_mv].copy_from_slice(&motion_vectors_px[..copy_mv]);

        self.pool.write_slice(
            device,
            queue,
            "sr_low_hdr",
            &padded_low,
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "sr_mv",
            &padded_mv,
            wgpu::BufferUsages::STORAGE,
        );
        self.upscale_resident_impl(device, queue, None)
    }

    /// Prepare uniforms, resident buffers, and bind groups for `ForeplaySR` TAAU + RCAS from
    /// caller-owned GPU-resident buffers so the caller can clear [`Self::stats_buffer`] on its
    /// own `CommandEncoder` and fuse both dispatches into a shared `ComputePass` via
    /// [`Self::encode_prepared_into_pass`].
    pub fn prepare_resident_buffers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lowres_hdr_buf: &wgpu::Buffer,
        motion_vectors_buf: &wgpu::Buffer,
        inputs_tag: u64,
    ) -> ForeplaySrPreparedDispatch {
        self.prepare_resident_impl(
            device,
            queue,
            Some((lowres_hdr_buf, motion_vectors_buf, inputs_tag)),
        )
    }

    /// Borrow the resident `sr_stats` storage buffer (valid after [`Self::prepare_resident_buffers`])
    /// so callers can hoist `encoder.clear_buffer(sr.stats_buffer(), 0, None)` before opening a
    /// fused `ComputePass`.
    #[inline]
    #[must_use]
    pub fn stats_buffer(&self) -> &wgpu::Buffer {
        self.pool.buffer("sr_stats")
    }

    /// Borrow the resident `sr_final_out` HDR storage buffer (valid after
    /// [`Self::prepare_resident_buffers`]).
    #[inline]
    #[must_use]
    pub fn final_hdr_buffer(&self) -> &wgpu::Buffer {
        self.pool.buffer("sr_final_out")
    }

    /// Encode prepared `ForeplaySR` TAAU + RCAS dispatches into an already-open `ComputePass`.
    ///
    /// Callers MUST clear [`Self::stats_buffer`] via `encoder.clear_buffer(..., 0, None)` before
    /// opening `pass`.
    pub fn encode_prepared_into_pass(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        prepared: ForeplaySrPreparedDispatch,
    ) {
        let wx = prepared.output_width.div_ceil(8);
        let wy = prepared.output_height.div_ceil(8);
        pass.set_pipeline(self.taau_pipeline.as_ref().expect("taau_pipeline"));
        pass.set_bind_group(0, self.pool.bind_group(prepared.taau_bg_key), &[]);
        pass.dispatch_workgroups(wx, wy, 1);

        pass.set_pipeline(self.rcas_pipeline.as_ref().expect("rcas_pipeline"));
        pass.set_bind_group(0, self.pool.bind_group(prepared.rcas_bg_key), &[]);
        pass.dispatch_workgroups(wx, wy, 1);
    }

    /// Execute `ForeplaySR` TAAU + RCAS directly from caller-owned GPU-resident `lowres_hdr_buf`
    /// and `motion_vectors_buf` with ping-pong GPU-resident history and **zero** CPU readbacks.
    pub fn upscale_resident_buffers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lowres_hdr_buf: &wgpu::Buffer,
        motion_vectors_buf: &wgpu::Buffer,
        inputs_tag: u64,
    ) -> Result<ForeplaySrResidentOutput<'_>, RenderHardwareError> {
        self.upscale_resident_impl(
            device,
            queue,
            Some((lowres_hdr_buf, motion_vectors_buf, inputs_tag)),
        )
    }

    fn prepare_resident_impl(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ext_inputs: Option<(&wgpu::Buffer, &wgpu::Buffer, u64)>,
    ) -> ForeplaySrPreparedDispatch {
        self.ensure_gpu_pipelines(device);

        let rw = self.config.render_width;
        let rh = self.config.render_height;
        let ow = self.config.output_width;
        let oh = self.config.output_height;
        let out_len = (ow as usize) * (oh as usize);
        let out_bytes = (out_len * std::mem::size_of::<[f32; 4]>()) as u64;
        let jitter = self.next_jitter();

        let u_taau = SrUniforms {
            dims: [rw, rh, ow, oh],
            params: [
                jitter[0],
                jitter[1],
                self.config.variance_clip_gamma,
                if self.history.valid { 1.0 } else { 0.0 },
            ],
        };
        let u_rcas = SrUniforms {
            dims: [rw, rh, ow, oh],
            params: [self.config.rcas_sharpness, 0.0, 0.0, 0.0],
        };

        let even = self.history.frame_index % 2 == 0;
        let hist_read_key = if even { "sr_hist_a" } else { "sr_hist_b" };
        let hist_write_key = if even { "sr_hist_b" } else { "sr_hist_a" };
        let taau_bg_key = if even {
            "sr_taau_bg_a2b"
        } else {
            "sr_taau_bg_b2a"
        };
        let rcas_bg_key = if even { "sr_rcas_bg_b" } else { "sr_rcas_bg_a" };

        self.pool.write_pod(
            device,
            queue,
            "sr_u_taau",
            &u_taau,
            wgpu::BufferUsages::UNIFORM,
        );
        self.pool.write_pod(
            device,
            queue,
            "sr_u_rcas",
            &u_rcas,
            wgpu::BufferUsages::UNIFORM,
        );
        self.pool.ensure_storage(
            device,
            "sr_hist_a",
            out_bytes.max(16),
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        self.pool.ensure_storage(
            device,
            "sr_hist_b",
            out_bytes.max(16),
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        if !self.has_gpu_history || !self.history.valid {
            self.pool.write_slice(
                device,
                queue,
                hist_read_key,
                &self.history.color_hdr,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            );
        }
        self.pool.ensure_storage(
            device,
            "sr_final_out",
            out_bytes.max(16),
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool.ensure_storage(
            device,
            "sr_stats",
            std::mem::size_of::<SrStats>() as u64,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );

        let taau_bgl = self.taau_bgl.as_ref().expect("taau_bgl");
        let rcas_bgl = self.rcas_bgl.as_ref().expect("rcas_bgl");

        let taau_gen = match ext_inputs {
            Some((low_b, mv_b, tag)) => self.pool.generation_hash(
                &["sr_u_taau", hist_read_key, hist_write_key, "sr_stats"],
                &[],
                &[tag, low_b.size(), mv_b.size()],
            ),
            None => self.pool.generation_hash(
                &[
                    "sr_u_taau",
                    "sr_low_hdr",
                    "sr_mv",
                    hist_read_key,
                    hist_write_key,
                    "sr_stats",
                ],
                &[],
                &[],
            ),
        };
        let _ = self
            .pool
            .ensure_bind_group_with(taau_bg_key, taau_gen, |v| {
                let (low_res, mv_res) = match ext_inputs {
                    Some((low_b, mv_b, _)) => (low_b.as_entire_binding(), mv_b.as_entire_binding()),
                    None => (
                        v.buf("sr_low_hdr").as_entire_binding(),
                        v.buf("sr_mv").as_entire_binding(),
                    ),
                };
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(taau_bg_key),
                    layout: taau_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: v.buf("sr_u_taau").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: low_res,
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: mv_res,
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: v.buf(hist_read_key).as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: v.buf(hist_write_key).as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: v.buf("sr_stats").as_entire_binding(),
                        },
                    ],
                })
            });

        let rcas_gen =
            self.pool
                .generation_hash(&["sr_u_rcas", hist_write_key, "sr_final_out"], &[], &[]);
        let _ = self
            .pool
            .ensure_bind_group_with(rcas_bg_key, rcas_gen, |v| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(rcas_bg_key),
                    layout: rcas_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: v.buf("sr_u_rcas").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 11,
                            resource: v.buf(hist_write_key).as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 12,
                            resource: v.buf("sr_final_out").as_entire_binding(),
                        },
                    ],
                })
            });

        self.has_gpu_history = true;
        self.history.valid = true;
        self.history.frame_index = self.history.frame_index.wrapping_add(1);
        self.resident_meta = Some(ForeplaySrResidentMeta {
            width: ow,
            height: oh,
            jitter_px: jitter,
            last_taau_key: hist_write_key,
        });

        ForeplaySrPreparedDispatch {
            taau_bg_key,
            rcas_bg_key,
            output_width: ow,
            output_height: oh,
        }
    }

    fn upscale_resident_impl(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ext_inputs: Option<(&wgpu::Buffer, &wgpu::Buffer, u64)>,
    ) -> Result<ForeplaySrResidentOutput<'_>, RenderHardwareError> {
        let prepared = self.prepare_resident_impl(device, queue, ext_inputs);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("foreplay_sr_resident_encoder"),
        });
        encoder.clear_buffer(self.stats_buffer(), 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sr_taau_rcas_fused_pass"),
                timestamp_writes: None,
            });
            self.encode_prepared_into_pass(&mut pass, prepared);
        }
        queue.submit(Some(encoder.finish()));

        Ok(self
            .resident_output()
            .expect("resident_meta just populated"))
    }

    /// Explicit opt-in synchronous CPU readback of the latest GPU-resident `ForeplaySR` frame
    /// (intended for parity tests and captures, never per-frame hot loops).
    pub fn readback_resident_output(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<ForeplaySrOutput, RenderHardwareError> {
        let meta = self.resident_meta.ok_or_else(|| {
            RenderHardwareError::Execution(
                "readback_resident_output called before upscale_resident".into(),
            )
        })?;
        let out_len = (meta.width as usize) * (meta.height as usize);
        let out_bytes = (out_len * std::mem::size_of::<[f32; 4]>()) as u64;
        let stats_bytes = std::mem::size_of::<SrStats>() as u64;

        let staging_taau = create_readback_buf(device, "sr_staging_taau", out_bytes.max(16));
        let staging_final = create_readback_buf(device, "sr_staging_final", out_bytes.max(16));
        let staging_stats = create_readback_buf(device, "sr_staging_stats", stats_bytes);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("foreplay_sr_opt_in_readback"),
        });
        encoder.copy_buffer_to_buffer(
            self.pool.buffer(meta.last_taau_key),
            0,
            &staging_taau,
            0,
            out_bytes,
        );
        encoder.copy_buffer_to_buffer(
            self.pool.buffer("sr_final_out"),
            0,
            &staging_final,
            0,
            out_bytes,
        );
        encoder.copy_buffer_to_buffer(
            self.pool.buffer("sr_stats"),
            0,
            &staging_stats,
            0,
            stats_bytes,
        );
        queue.submit(Some(encoder.finish()));

        let taau_raw = read_mapped_bytes(device, &staging_taau, out_bytes as usize)?;
        self.history.color_hdr = bytemuck::cast_slice(&taau_raw).to_vec();

        let final_raw = read_mapped_bytes(device, &staging_final, out_bytes as usize)?;
        let hdr_rgba: Vec<[f32; 4]> = bytemuck::cast_slice(&final_raw).to_vec();
        let stats: SrStats = *bytemuck::from_bytes(&read_mapped_bytes(
            device,
            &staging_stats,
            stats_bytes as usize,
        )?);

        Ok(ForeplaySrOutput {
            width: meta.width,
            height: meta.height,
            hdr_rgba,
            jitter_px: meta.jitter_px,
            disocclusion_clamped_pixels: u64::from(stats.clamped_pixels),
            used_hardware_gpu: true,
        })
    }

    /// Deterministic CPU software mirror matching `FOREPLAY_SR_WGSL`.
    pub fn upscale_cpu(
        &mut self,
        lowres_hdr: &[[f32; 4]],
        motion_vectors_px: &[[f32; 2]],
    ) -> ForeplaySrOutput {
        let rw = self.config.render_width;
        let rh = self.config.render_height;
        let ow = self.config.output_width;
        let oh = self.config.output_height;
        let low_len = (rw as usize) * (rh as usize);
        let out_len = (ow as usize) * (oh as usize);
        let jitter = self.next_jitter();

        let sample_low = |ix: i32, iy: i32| -> Vec3 {
            let cx = ix.clamp(0, rw as i32 - 1) as usize;
            let cy = iy.clamp(0, rh as i32 - 1) as usize;
            let idx = cy * (rw as usize) + cx;
            let p = lowres_hdr.get(idx).copied().unwrap_or([0.0, 0.0, 0.0, 1.0]);
            Vec3::new(p[0].max(0.0), p[1].max(0.0), p[2].max(0.0))
        };

        let sample_hist = |hx: f32, hy: f32| -> Vec3 {
            let fx = hx.clamp(0.0, (ow - 1) as f32);
            let fy = hy.clamp(0.0, (oh - 1) as f32);
            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let x1 = (x0 + 1).min((ow - 1) as usize);
            let y1 = (y0 + 1).min((oh - 1) as usize);
            let tx = fx - x0 as f32;
            let ty = fy - y0 as f32;
            let load = |x: usize, y: usize| -> Vec3 {
                let p = self.history.color_hdr[y * (ow as usize) + x];
                Vec3::new(p[0], p[1], p[2])
            };
            let top = load(x0, y0).lerp(load(x1, y0), tx);
            let bot = load(x0, y1).lerp(load(x1, y1), tx);
            top.lerp(bot, ty)
        };

        let mut taau_hdr = vec![[0.0_f32, 0.0, 0.0, 1.0]; out_len];
        let mut disocclusion_clamped_pixels = 0u64;
        let scale_x = (ow as f32) / (rw as f32);
        let scale_y = (oh as f32) / (rh as f32);

        for oy in 0..oh {
            for ox in 0..ow {
                let rx = ((ox as f32 + 0.5) * (rw as f32) / (ow as f32)) - 0.5 - jitter[0];
                let ry = ((oy as f32 + 0.5) * (rh as f32) / (oh as f32)) - 0.5 - jitter[1];
                let cx = rx.floor() as i32;
                let cy = ry.floor() as i32;

                let mut sum_rgb = Vec3::ZERO;
                let mut sum_w = 0.0_f32;
                let mut local_min = Vec3::splat(f32::INFINITY);
                let mut local_max = Vec3::splat(f32::NEG_INFINITY);

                for dy in -1..=2 {
                    let wy = lanczos2(ry - (cy + dy) as f32);
                    for dx in -1..=2 {
                        let wx = lanczos2(rx - (cx + dx) as f32);
                        let w = wx * wy;
                        let tap = karis_tonemap_vec3(sample_low(cx + dx, cy + dy));
                        sum_rgb += tap * w;
                        sum_w += w;
                        if (0..=1).contains(&dx) && (0..=1).contains(&dy) {
                            local_min = local_min.min(tap);
                            local_max = local_max.max(tap);
                        }
                    }
                }
                let upsampled_tm = (sum_rgb / sum_w.max(1e-5)).clamp(local_min, local_max);

                let ncx = rx.round_ties_even() as i32;
                let ncy = ry.round_ties_even() as i32;
                let mut m1 = Vec3::ZERO;
                let mut m2 = Vec3::ZERO;
                let mut aabb_min = Vec3::splat(f32::INFINITY);
                let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);

                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let tm = karis_tonemap_vec3(sample_low(ncx + dx, ncy + dy));
                        let ycc = Vec3::from_array(rgb_to_ycocg(tm.to_array()));
                        m1 += ycc;
                        m2 += ycc * ycc;
                        aabb_min = aabb_min.min(ycc);
                        aabb_max = aabb_max.max(ycc);
                    }
                }
                m1 /= 9.0;
                m2 /= 9.0;
                let sigma = (m2 - m1 * m1).max(Vec3::ZERO).sqrt();
                let gamma = self.config.variance_clip_gamma;
                let clip_min = aabb_min.max(m1 - sigma * gamma);
                let clip_max = aabb_max.min(m1 + sigma * gamma);

                let out_idx = (oy as usize) * (ow as usize) + (ox as usize);
                if !self.history.valid {
                    let res = karis_untonemap_vec3(upsampled_tm);
                    taau_hdr[out_idx] = [res.x, res.y, res.z, 1.0];
                    continue;
                }

                let mv_rx = ncx.clamp(0, rw as i32 - 1) as usize;
                let mv_ry = ncy.clamp(0, rh as i32 - 1) as usize;
                let mv_idx = mv_ry * (rw as usize) + mv_rx;
                let mv_low = if mv_idx < low_len {
                    motion_vectors_px.get(mv_idx).copied().unwrap_or([0.0, 0.0])
                } else {
                    [0.0, 0.0]
                };

                let prev_x = (ox as f32) - mv_low[0] * scale_x;
                let prev_y = (oy as f32) - mv_low[1] * scale_y;
                if prev_x < 0.0
                    || prev_y < 0.0
                    || prev_x > (ow - 1) as f32
                    || prev_y > (oh - 1) as f32
                {
                    disocclusion_clamped_pixels += 1;
                    let res = karis_untonemap_vec3(upsampled_tm);
                    taau_hdr[out_idx] = [res.x, res.y, res.z, 1.0];
                    continue;
                }

                let hist_tm = karis_tonemap_vec3(sample_hist(prev_x, prev_y));
                let hist_ycc = Vec3::from_array(rgb_to_ycocg(hist_tm.to_array()));
                let clipped_ycc =
                    clip_aabb_vec3(clip_min, clip_max, hist_ycc).clamp(clip_min, clip_max);
                if clipped_ycc.distance(hist_ycc) > 1e-4 {
                    disocclusion_clamped_pixels += 1;
                }

                let clipped_tm = Vec3::from_array(ycocg_to_rgb(clipped_ycc.to_array()))
                    .clamp(Vec3::ZERO, Vec3::splat(0.999));
                let mv_mag = (mv_low[0] * mv_low[0] + mv_low[1] * mv_low[1]).sqrt();
                let alpha = (self.config.current_frame_weight + (mv_mag * 0.02).min(0.25))
                    .clamp(0.08, 0.45);
                let accum_tm = clipped_tm.lerp(upsampled_tm, alpha);
                let res = karis_untonemap_vec3(accum_tm);
                taau_hdr[out_idx] = [res.x, res.y, res.z, 1.0];
            }
        }

        // Persist unsharpened TAAU accumulation into history so RCAS never feedback-rings
        self.history.color_hdr = taau_hdr.clone();
        self.history.valid = true;
        self.history.frame_index = self.history.frame_index.wrapping_add(1);

        // Pass 2: RCAS contrast-adaptive sharpening
        let load_taau = |ix: i32, iy: i32| -> Vec3 {
            let cx = ix.clamp(0, ow as i32 - 1) as usize;
            let cy = iy.clamp(0, oh as i32 - 1) as usize;
            let p = taau_hdr[cy * (ow as usize) + cx];
            Vec3::new(p[0].max(0.0), p[1].max(0.0), p[2].max(0.0))
        };

        let mut final_hdr = vec![[0.0_f32, 0.0, 0.0, 1.0]; out_len];
        let sharp = self.config.rcas_sharpness.clamp(0.0, 1.0);
        for oy in 0..oh {
            for ox in 0..ow {
                let ix = ox as i32;
                let iy = oy as i32;
                let c = load_taau(ix, iy);
                let n = load_taau(ix, iy - 1);
                let s = load_taau(ix, iy + 1);
                let w_tap = load_taau(ix - 1, iy);
                let e = load_taau(ix + 1, iy);

                let lc = rec709_luma(c);
                let ln = rec709_luma(n);
                let ls = rec709_luma(s);
                let lw = rec709_luma(w_tap);
                let le = rec709_luma(e);

                let mn = lc.min(ln.min(ls.min(lw.min(le))));
                let mx = lc.max(ln.max(ls.max(lw.max(le))));
                let contrast = (mx - mn) / (mx + 1e-4);
                let adaptive = (1.0 - contrast).clamp(0.0, 1.0);
                let lobe = -0.1875 * sharp * adaptive;
                let sharpened =
                    ((c + (n + s + w_tap + e) * lobe) / (1.0 + 4.0 * lobe)).max(Vec3::ZERO);
                final_hdr[(oy as usize) * (ow as usize) + (ox as usize)] =
                    [sharpened.x, sharpened.y, sharpened.z, 1.0];
            }
        }

        ForeplaySrOutput {
            width: ow,
            height: oh,
            hdr_rgba: final_hdr,
            jitter_px: jitter,
            disocclusion_clamped_pixels,
            used_hardware_gpu: false,
        }
    }
}

// ============================================================================
// Internal Math & wgpu Helpers
// ============================================================================

#[inline]
fn lanczos2(x: f32) -> f32 {
    let ax = x.abs();
    if ax < 1e-4 {
        return 1.0;
    }
    if ax >= 2.0 {
        return 0.0;
    }
    let px = PI * ax;
    let hpx = 0.5 * px;
    (px.sin() * hpx.sin()) / (px * hpx)
}

#[inline]
fn rec709_luma(c: Vec3) -> f32 {
    c.max(Vec3::ZERO)
        .dot(Vec3::new(0.2126, 0.7152, 0.0722))
        .max(0.0)
}

#[inline]
fn karis_tonemap_vec3(c: Vec3) -> Vec3 {
    let pos = c.max(Vec3::ZERO);
    pos / (1.0 + rec709_luma(pos))
}

#[inline]
fn karis_untonemap_vec3(c: Vec3) -> Vec3 {
    let pos = c.max(Vec3::ZERO);
    let l = rec709_luma(pos).min(0.9995);
    pos / (1.0 - l)
}

#[inline]
fn clip_aabb_vec3(bmin: Vec3, bmax: Vec3, hist: Vec3) -> Vec3 {
    let ext = (bmax - bmin) * 0.5;
    let center = (bmax + bmin) * 0.5;
    let v_clip = hist - center;
    let v_unit = v_clip / ext.max(Vec3::splat(1e-5));
    let max_unit = v_unit.x.abs().max(v_unit.y.abs()).max(v_unit.z.abs());
    if max_unit > 1.0 {
        center + v_clip / max_unit
    } else {
        hist.clamp(bmin, bmax)
    }
}

fn bgl_uniform(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn create_readback_buf(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn read_mapped_bytes(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    byte_len: usize,
) -> Result<Vec<u8>, RenderHardwareError> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()
        .map_err(|_| RenderHardwareError::Execution("GPU readback channel closed".into()))??;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("GPU buffer map failed: {e}")))?;
    let out = mapped[..byte_len.min(mapped.len())].to_vec();
    drop(mapped);
    buffer.unmap();
    Ok(out)
}

// ============================================================================
// 4. Unit & Live Hardware Metal GPU Tests (>= 15 Tests)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_quad_mesh(z: f32, half_extent: f32) -> (Vec<GpuVisBufVertex>, Vec<u32>) {
        let h = half_extent;
        let verts = vec![
            GpuVisBufVertex::new([-h, -h, z], [0.0, 0.0, 1.0], [0.0, 0.0]),
            GpuVisBufVertex::new([h, -h, z], [0.0, 0.0, 1.0], [1.0, 0.0]),
            GpuVisBufVertex::new([h, h, z], [0.0, 0.0, 1.0], [1.0, 1.0]),
            GpuVisBufVertex::new([-h, h, z], [0.0, 0.0, 1.0], [0.0, 1.0]),
        ];
        let indices = vec![0, 1, 2, 0, 2, 3];
        (verts, indices)
    }

    fn make_test_fntc_weights() -> FntcMlpWeights {
        let mut weights = FntcMlpWeights::zeros();
        weights.b2[CH_AO] = 0.92;
        weights.b2[CH_DIFFUSE_R] = 0.72;
        weights.b2[CH_DIFFUSE_G] = 0.36;
        weights.b2[CH_DIFFUSE_B] = 0.18;
        weights.b2[CH_METALNESS] = 0.25;
        weights.b2[CH_NORMAL_X] = 0.0;
        weights.b2[CH_NORMAL_Y] = 0.0;
        weights.b2[CH_NORMAL_Z] = 1.0;
        weights.b2[CH_ROUGHNESS] = 0.35;
        weights.w0[0] = 0.5;
        weights.w1[0] = 0.5;
        weights.w2[CH_DIFFUSE_R * 64] = 0.125;
        weights
    }

    #[test]
    fn visbuf_64bit_payload_pack_unpack_roundtrip() {
        let cases = [
            (0u32, 0u32, 0u32),
            (16_383, 4_095, 63),
            (1234, 567, 42),
            (1, 0, 63),
        ];
        for (inst, meshlet, prim) in cases {
            let packed = pack_visbuf_payload(inst, meshlet, prim);
            assert_eq!(unpack_visbuf_payload(packed), (inst, meshlet, prim));
            let texel = GpuVisBufferTexel::from_depth_ids(0.375, inst, meshlet, prim);
            assert!(!texel.is_empty());
            assert_eq!(texel.decode_ids(), Some((inst, meshlet, prim)));
            assert!((texel.depth() - 0.375).abs() < 1e-6);
        }
        assert!(GpuVisBufferTexel::default().is_empty());
    }

    #[test]
    fn gpu_visbuf_shader_modules_validate_on_wgpu_device() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            return;
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let cull_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_visbuf_cull"),
            source: wgpu::ShaderSource::Wgsl(GPU_VISBUF_CULL_WGSL.into()),
        });
        let resolve_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_visbuf_resolve"),
            source: wgpu::ShaderSource::Wgsl(GPU_VISBUF_RESOLVE_WGSL.into()),
        });
        let raster_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_visbuf_raster"),
            source: wgpu::ShaderSource::Wgsl(GPU_VISBUF_RASTER_WGSL.into()),
        });
        let bridge_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_visbuf_rayshouse_bridge"),
            source: wgpu::ShaderSource::Wgsl(WGSL_VISBUF_TO_RAYSHOUSE_SURFACE.into()),
        });
        let _cull = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("validate_cs_cull"),
            layout: None,
            module: &cull_sm,
            entry_point: Some("cs_cull_meshlets_hiz"),
            compilation_options: Default::default(),
            cache: None,
        });
        let _resolve = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("validate_cs_resolve"),
            layout: None,
            module: &resolve_sm,
            entry_point: Some("cs_resolve_visbuffer_pbr"),
            compilation_options: Default::default(),
            cache: None,
        });
        let _bridge = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("validate_cs_visbuf_bridge"),
            layout: None,
            module: &bridge_sm,
            entry_point: Some("cs_visbuf_to_rayshouse_surface"),
            compilation_options: Default::default(),
            cache: None,
        });
        let _vs_sm = raster_sm;
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "WGSL validation error: {err:?}");
    }

    #[test]
    fn gpu_visbuf_wgsl_validates_in_naga_and_binds_texture2d_u32_zero_copy() {
        for (name, src) in [
            ("GPU_VISBUF_CULL_WGSL", GPU_VISBUF_CULL_WGSL),
            ("GPU_VISBUF_RESOLVE_WGSL", GPU_VISBUF_RESOLVE_WGSL),
            ("GPU_VISBUF_RASTER_WGSL", GPU_VISBUF_RASTER_WGSL),
            (
                "WGSL_VISBUF_TO_RAYSHOUSE_SURFACE",
                WGSL_VISBUF_TO_RAYSHOUSE_SURFACE,
            ),
        ] {
            let parsed = wgpu::naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{name} must parse cleanly: {e}"));
            let _ = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            )
            .validate(&parsed)
            .unwrap_or_else(|e| {
                panic!(
                    "{name} must pass strict Naga validation:\n{}",
                    e.emit_to_string(src)
                )
            });
        }
        assert!(
            GPU_VISBUF_CULL_RESOLVE_WGSL
                .contains("@group(0) @binding(1) var visbuf_tex: texture_2d<u32>;")
        );
        assert!(
            WGSL_VISBUF_TO_RAYSHOUSE_SURFACE
                .contains("@group(0) @binding(1) var visbuf_tex: texture_2d<u32>;")
        );
        assert!(GPU_VISBUF_CULL_RESOLVE_WGSL.contains("textureLoad(visbuf_tex,"));
        assert!(WGSL_VISBUF_TO_RAYSHOUSE_SURFACE.contains("textureLoad(visbuf_tex,"));
        assert!(!GPU_VISBUF_CULL_RESOLVE_WGSL.contains("var<storage, read> visbuf_texels"));
        assert!(!WGSL_VISBUF_TO_RAYSHOUSE_SURFACE.contains("var<storage, read> visbuf_texels"));
    }

    #[test]
    fn grazing_fold_keeps_the_front_face_in_both_cullers() {
        use crate::meshlet::{GpuMeshletCuller, cull_meshlets};

        // Normals (+X + Z) and (-X + Z) average to +Z. From this position
        // the first triangle faces the camera even though the average does not.
        let positions = [
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, -1.0],
            [-1.0, 0.0, -1.0],
        ];
        let indices = [1, 0, 2, 0, 1, 3];
        let mut cam = PerspectiveCamera3D::new(Vec3::new(12.0, 0.0, -4.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());
        let meshlets = build_meshlets(&positions, &indices);
        assert_eq!(cull_meshlets(&meshlets, &frustum, cam.position), [0]);

        let device = WgpuRenderDevice::new_or_fallback();
        let (draws, hw) =
            GpuMeshletCuller::cull_to_indirect_draws(&device, &meshlets, &frustum, cam.position);
        assert_eq!(draws.len(), 1);
        assert_eq!(hw, device.is_hardware_accelerated());

        let vertices = positions.map(|p| GpuVisBufVertex::new(p, [0.0, 0.0, 1.0], [0.0; 2]));
        let (descs, flat) = build_visbuf_meshlets(&vertices, &indices, 0, 0, Mat4::IDENTITY);
        let instances = [GpuVisBufInstance::default()];
        let hiz = HiZPyramid::build_from_depth(&[1.0; 64 * 64], 64, 64);
        let mut dispatcher = HardwareVisBufferDispatcher::new(make_test_fntc_weights());
        let cpu = dispatcher.execute_cpu(
            64,
            64,
            &cam,
            &hiz,
            &descs,
            &vertices,
            &flat,
            &instances,
            Vec3::Y,
            [1.0; 3],
            1.0,
        );
        assert_eq!(cpu.cull_stats.surviving_count, 1);
        let gpu = dispatcher
            .execute_visbuf_frame(
                &device,
                64,
                64,
                &cam,
                &hiz,
                &descs,
                &vertices,
                &flat,
                &instances,
                Vec3::Y,
                [1.0; 3],
                1.0,
            )
            .expect("grazing visbuffer dispatch");
        assert_eq!(gpu.used_hardware_gpu, device.is_hardware_accelerated());
        assert_eq!(cpu.cull_stats, gpu.cull_stats);
    }

    #[test]
    fn live_hardware_metal_visbuf_cull_and_zero_overdraw_resolve_matches_cpu() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 5.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        // Meshlet 0: front-facing quad at z = 0 (visible)
        // Meshlet 1: overlapping back quad at z = -3 (behind meshlet 0 -> tests depth/zero overdraw)
        // Meshlet 2: occluded quad behind Hi-Z wall at z = -15
        // Meshlet 3: backfacing quad at z = 1 facing -Z
        let (v_front, i_front) = make_quad_mesh(0.0, 1.2);
        let (v_mid, i_mid) = make_quad_mesh(-3.0, 3.0);
        let (v_occ, i_occ) = make_quad_mesh(-15.0, 0.5);
        let v_back = vec![
            GpuVisBufVertex::new([-1.0, -1.0, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0]),
            GpuVisBufVertex::new([-1.0, 1.0, 1.0], [0.0, 0.0, -1.0], [0.0, 1.0]),
            GpuVisBufVertex::new([1.0, 1.0, 1.0], [0.0, 0.0, -1.0], [1.0, 1.0]),
        ];
        let i_back = vec![0, 1, 2];

        let mut all_verts = Vec::new();
        let mut all_indices = Vec::new();
        let mut all_meshlets = Vec::new();

        for (inst_id, (verts, idxs)) in [
            (0u32, (&v_front, &i_front)),
            (1u32, (&v_mid, &i_mid)),
            (2u32, (&v_occ, &i_occ)),
            (3u32, (&v_back, &i_back)),
        ] {
            let v_off = all_verts.len() as u32;
            let i_off = all_indices.len() as u32;
            all_verts.extend_from_slice(verts);
            all_indices.extend(idxs.iter().map(|&idx| idx + v_off));
            let (mut descs, local_idxs) =
                build_visbuf_meshlets(verts, idxs, inst_id, inst_id, Mat4::IDENTITY);
            // Remap to unified vertex/index buffers
            let remap_base = all_indices.len() as u32;
            all_indices.truncate(i_off as usize);
            all_indices.extend(local_idxs.iter().map(|&idx| idx + v_off));
            for (k, d) in descs.iter_mut().enumerate() {
                d.draw_info[1] += remap_base - (idxs.len() as u32);
                d.meshlet_info[0] = (all_meshlets.len() + k) as u32;
            }
            all_meshlets.extend(descs);
        }

        let inst0 = GpuVisBufInstance {
            albedo_roughness: [0.9, 0.2, 0.2, 0.3],
            material_params: [1, 0, 0, 0], // exercise inline .fntc MLP in var<workgroup>
            ..Default::default()
        };
        let inst1 = GpuVisBufInstance {
            albedo_roughness: [0.2, 0.8, 0.3, 0.5],
            ..Default::default()
        };
        let inst2 = GpuVisBufInstance::default();
        let inst3 = GpuVisBufInstance::default();
        let instances = [inst0, inst1, inst2, inst3];

        // Build previous-frame Hi-Z pyramid with an occluder wall at z = -6 (ndc_z for z = -6)
        let vp = cam.view_projection_matrix();
        let wall_clip = vp * Vec4::new(0.0, 0.0, -6.0, 1.0);
        let wall_ndc_z = wall_clip.z / wall_clip.w;
        let prev_hiz = HiZPyramid::build_from_depth(&vec![wall_ndc_z; 64 * 64], 64, 64);

        let mut dispatcher = HardwareVisBufferDispatcher::new(make_test_fntc_weights());
        let light_dir = Vec3::new(-0.3, -0.6, -0.7).normalize();
        let gpu_out = dispatcher
            .execute_visbuf_frame(
                &device_wrap,
                64,
                64,
                &cam,
                &prev_hiz,
                &all_meshlets,
                &all_verts,
                &all_indices,
                &instances,
                light_dir,
                [1.0, 0.98, 0.92],
                2.5,
            )
            .expect("visbuf dispatch succeeds");

        let cpu_out = dispatcher.execute_cpu(
            64,
            64,
            &cam,
            &prev_hiz,
            &all_meshlets,
            &all_verts,
            &all_indices,
            &instances,
            light_dir,
            [1.0, 0.98, 0.92],
            2.5,
        );

        if cfg!(target_os = "macos") {
            assert!(
                gpu_out.used_hardware_gpu,
                "macOS Metal GPU must execute live VisBuffer pass"
            );
        }
        assert_eq!(gpu_out.cull_stats.surviving_count, 2);
        assert_eq!(gpu_out.cull_stats.culled_backface_count, 1);
        assert_eq!(gpu_out.cull_stats.culled_hiz_count, 1);
        assert_eq!(gpu_out.cull_stats, cpu_out.cull_stats);
        assert_eq!(gpu_out.overdraw_waste_ratio, 0.0);

        let visible_visbuf_count = gpu_out
            .visbuf_texels
            .iter()
            .filter(|t| !t.is_empty())
            .count();
        assert!(visible_visbuf_count > 100);
        assert_eq!(
            gpu_out.resolve_stats.pixels_shaded as usize, visible_visbuf_count,
            "strictly 1 shade invocation per visible pixel (zero overdraw)"
        );
        assert!(gpu_out.resolve_stats.fntc_pixels > 0);
        assert!(gpu_out.resolve_stats.procedural_pixels > 0);

        // Compare HDR pixels against CPU software mirror (finite and close across Metal/CPU)
        let mut max_diff = 0.0_f32;
        for (g, c) in gpu_out.hdr_rgba.iter().zip(&cpu_out.hdr_rgba) {
            for ch in 0..3 {
                assert!(g[ch].is_finite() && g[ch] >= 0.0);
                max_diff = max_diff.max((g[ch] - c[ch]).abs());
            }
        }
        // Center pixel should show front quad (inst0) and closely match CPU reference
        let center_idx = 32 * 64 + 32;
        let center_ids = gpu_out.visbuf_texels[center_idx]
            .decode_ids()
            .expect("center hit");
        assert_eq!(
            center_ids.0, 0,
            "front quad instance 0 must occlude behind quad"
        );
        assert!(
            max_diff < 0.35,
            "GPU vs CPU HDR resolve parity max diff too large: {max_diff}"
        );
    }

    #[test]
    fn visbuf_empty_frustum_culls_all_and_shades_zero_pixels() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let (verts, indices) = make_quad_mesh(0.0, 1.0);
        let (meshlets, flat_idx) = build_visbuf_meshlets(&verts, &indices, 0, 0, Mat4::IDENTITY);
        let instances = [GpuVisBufInstance::default()];

        // Camera looking away (+Z) from mesh at z=0
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 5.0), 60.0, 1.0);
        cam.look_at(Vec3::new(0.0, 0.0, 20.0), Vec3::Y);
        let prev_hiz = HiZPyramid::build_from_depth(&[1.0; 32 * 32], 32, 32);

        let mut dispatcher = HardwareVisBufferDispatcher::default();
        let out = dispatcher
            .execute_visbuf_frame(
                &device_wrap,
                32,
                32,
                &cam,
                &prev_hiz,
                &meshlets,
                &verts,
                &flat_idx,
                &instances,
                Vec3::NEG_Y,
                [1.0, 1.0, 1.0],
                1.0,
            )
            .expect("empty frustum visbuf succeeds");

        assert_eq!(out.cull_stats.surviving_count, 0);
        assert_eq!(out.cull_stats.culled_frustum_count, 1);
        assert_eq!(out.resolve_stats.pixels_shaded, 0);
        assert_eq!(out.resolve_stats.background_pixels, 32 * 32);
    }

    #[test]
    fn gs3d_covariance_3d_and_2d_positive_definite() {
        let splat = GaussianSplat3D {
            position: [0.2, -0.1, 0.0],
            opacity: 0.9,
            scale: [0.0001, 0.5, 0.25],
            rotation: Quat::from_euler(bevy_math::EulerRot::XYZ, 0.4, -0.7, 1.1).to_array(),
            sh_coeffs: [[0.0; 3]; 16],
        }
        .with_dc_color([0.8, 0.4, 0.2]);

        let cov3 = splat.covariance_3d();
        // Symmetric and positive trace
        assert!((cov3.x_axis.y - cov3.y_axis.x).abs() < 1e-6);
        assert!((cov3.x_axis.z - cov3.z_axis.x).abs() < 1e-6);
        assert!((cov3.y_axis.z - cov3.z_axis.y).abs() < 1e-6);
        assert!(cov3.x_axis.x > 0.0 && cov3.y_axis.y > 0.0 && cov3.z_axis.z > 0.0);

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 4.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let proj = project_and_sort_3dgs_splats(&[splat], &cam, 128, 128);
        assert_eq!(proj.len(), 1);
        assert!(
            proj[0].sigma_2d_determinant() > 0.0,
            "2D covariance determinant with +0.3I filter must be strictly positive"
        );
        assert!(proj[0].radius_px() >= 1.0);
    }

    #[test]
    fn gs3d_log_scale_and_opacity_logit_conversion() {
        let splat = GaussianSplat3D::from_log_scales(
            [1.0, 2.0, 3.0],
            [0.0, -1.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            0.0, // sigmoid(0) = 0.5
            [[0.0; 3]; 16],
        );
        assert!((splat.scale[0] - 1.0).abs() < 1e-5);
        assert!((splat.scale[1] - (-1.0_f32).exp()).abs() < 1e-5);
        assert!((splat.scale[2] - 1.0_f32.exp()).abs() < 1e-5);
        assert!((splat.opacity - 0.5).abs() < 1e-6);
    }

    #[test]
    fn gs3d_sh_degree_3_directional_shift_and_non_negative() {
        let mut sh = [[0.0_f32; 3]; 16];
        sh[0] = [0.2, 0.2, 0.2];
        // Degree 1 + Degree 2 + Degree 3 directional anisotropy
        sh[3] = [0.6, -0.3, 0.1]; // X-axis
        sh[8] = [0.4, 0.0, -0.4]; // x^2 - y^2
        sh[15] = [0.8, -0.5, 0.3]; // degree-3 lobe

        let rgb_pos_x = eval_sh_deg3_rgb(&sh, Vec3::X);
        let rgb_neg_x = eval_sh_deg3_rgb(&sh, Vec3::NEG_X);
        let rgb_pos_y = eval_sh_deg3_rgb(&sh, Vec3::Y);

        assert_ne!(rgb_pos_x, rgb_neg_x);
        assert_ne!(rgb_pos_x, rgb_pos_y);
        for rgb in [rgb_pos_x, rgb_neg_x, rgb_pos_y] {
            for c in rgb {
                assert!(c >= 0.0 && c.is_finite());
            }
        }
    }

    #[test]
    fn gs3d_radix_sort_exactness_linear_order() {
        let depths = [12.5_f32, 0.25, 100.0, 3.125, 0.25, 7.75, 1.0, 42.0];
        let mut items: Vec<(u32, u32)> = depths
            .iter()
            .enumerate()
            .map(|(i, &d)| (float_to_sortable_u32(d), i as u32))
            .collect();
        radix_sort_splat_depth_keys(&mut items);

        let sorted_depths: Vec<f32> = items.iter().map(|&(_, idx)| depths[idx as usize]).collect();
        assert_eq!(
            sorted_depths,
            vec![0.25, 0.25, 1.0, 3.125, 7.75, 12.5, 42.0, 100.0]
        );
        // Verify stability for equal keys (index 1 before index 4)
        assert_eq!(items[0].1, 1);
        assert_eq!(items[1].1, 4);
    }

    #[test]
    fn gs3d_composite_visbuffer_occlusion_front_blend_and_early_termination() {
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 5.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        // Solid VisBuffer wall at z = 0.0 (ndc_z ~ 0.980)
        let wall_clip = cam.view_projection_matrix() * Vec4::new(0.0, 0.0, 0.0, 1.0);
        let wall_ndc_z = wall_clip.z / wall_clip.w;
        let vis_depth = vec![wall_ndc_z; 64 * 64];
        let vis_hdr = vec![[0.1_f32, 0.2, 0.8, 1.0]; 64 * 64]; // Blue solid wall

        // Splat A: behind the wall at z = -2.0 (bright red -> must be occluded!)
        let splat_behind = GaussianSplat3D {
            position: [0.0, 0.0, -2.0],
            opacity: 1.0,
            scale: [0.5, 0.5, 0.2],
            ..Default::default()
        }
        .with_dc_color([1.0, 0.0, 0.0]);

        // Splat B: translucent green in front of wall at x = +1.5, z = +1.5 (isolated from center)
        let splat_front = GaussianSplat3D {
            position: [1.5, 0.0, 1.5],
            opacity: 0.5,
            scale: [0.22, 0.22, 0.1],
            ..Default::default()
        }
        .with_dc_color([0.0, 1.0, 0.0]);

        // Stack of 10 opaque white splats at (-1.5, 0, 1.5) to trigger early transmittance cutoff T < 1/255
        let mut splats = vec![splat_behind, splat_front];
        for k in 0..10 {
            splats.push(
                GaussianSplat3D {
                    position: [-1.5, 0.0, 1.6 - (k as f32) * 0.02],
                    opacity: 0.95,
                    scale: [0.22, 0.22, 0.1],
                    ..Default::default()
                }
                .with_dc_color([1.0, 1.0, 1.0]),
            );
        }

        let sorted = project_and_sort_3dgs_splats(&splats, &cam, 64, 64);
        assert_eq!(sorted.len(), 12);

        let comp = composite_3dgs_over_visbuffer(&sorted, &vis_depth, &vis_hdr, 64, 64);
        assert!(
            comp.visbuf_occluded_splat_tests > 0,
            "behind-wall splat must be occluded"
        );
        assert!(
            comp.early_terminated_pixels > 0,
            "dense opaque stack must trigger early T < 1/255"
        );

        // Center pixel (32, 32) only covered by behind-wall red splat -> stays pure blue wall!
        let center = comp.hdr_rgba[32 * 64 + 32];
        assert!((center[0] - 0.1).abs() < 1e-4 && (center[2] - 0.8).abs() < 1e-4);

        // Right pixel covered by translucent green splat in front of wall -> blends green + blue
        let right_px = cam
            .project_point(Vec3::new(1.5, 0.0, 1.5), 64.0, 64.0)
            .unwrap();
        let rp = comp.hdr_rgba[(right_px.y as usize) * 64 + (right_px.x as usize)];
        assert!(
            rp[1] > 0.4 && rp[2] > 0.2,
            "translucent front splat must blend over wall: {rp:?}"
        );
    }

    #[test]
    fn live_hardware_metal_hybrid_3dgs_composite_parity() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 5.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let wall_clip = cam.view_projection_matrix() * Vec4::new(0.0, 0.0, 0.0, 1.0);
        let wall_ndc_z = wall_clip.z / wall_clip.w;
        let vis_depth = vec![wall_ndc_z; 32 * 32];
        let vis_hdr = vec![[0.15_f32, 0.25, 0.65, 1.0]; 32 * 32];

        let splats = vec![
            GaussianSplat3D {
                position: [0.0, 0.0, 2.0],
                opacity: 0.75,
                scale: [0.6, 0.6, 0.2],
                ..Default::default()
            }
            .with_dc_color([0.95, 0.55, 0.1]),
            GaussianSplat3D {
                position: [0.0, 0.0, -3.0],
                opacity: 0.9,
                scale: [0.9, 0.9, 0.2],
                ..Default::default()
            }
            .with_dc_color([0.9, 0.0, 0.9]),
        ];
        let sorted = project_and_sort_3dgs_splats(&splats, &cam, 32, 32);

        let cpu_comp = composite_3dgs_over_visbuffer(&sorted, &vis_depth, &vis_hdr, 32, 32);
        let (gpu_comp, used_hw) =
            composite_3dgs_over_visbuffer_gpu(&device_wrap, &sorted, &vis_depth, &vis_hdr, 32, 32)
                .expect("3DGS composite GPU execution succeeds");

        if cfg!(target_os = "macos") {
            assert!(
                used_hw,
                "macOS Metal must execute HYBRID_3DGS_COMPOSITE_WGSL"
            );
        }
        let mut max_diff = 0.0_f32;
        for (g, c) in gpu_comp.hdr_rgba.iter().zip(&cpu_comp.hdr_rgba) {
            for ch in 0..3 {
                max_diff = max_diff.max((g[ch] - c[ch]).abs());
            }
        }
        assert!(
            max_diff < 1e-4,
            "GPU vs CPU 3DGS composite mismatch: {max_diff}"
        );
    }

    #[test]
    fn hybrid_3dgs_shader_validates_on_wgpu_device() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            return;
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let proj_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_hybrid_3dgs_project_wgsl"),
            source: wgpu::ShaderSource::Wgsl(HYBRID_3DGS_PROJECT_WGSL.into()),
        });
        let comp_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_hybrid_3dgs_composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(HYBRID_3DGS_COMPOSITE_WGSL.into()),
        });
        let _proj_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("validate_cs_project_3dgs"),
            layout: None,
            module: &proj_sm,
            entry_point: Some("cs_project_3dgs_splats"),
            compilation_options: Default::default(),
            cache: None,
        });
        let _comp_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("validate_cs_composite_3dgs"),
            layout: None,
            module: &comp_sm,
            entry_point: Some("cs_composite_3dgs_visbuf"),
            compilation_options: Default::default(),
            cache: None,
        });
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "HYBRID_3DGS_COMPOSITE_WGSL validation error: {err:?}"
        );
    }

    #[test]
    fn foreplaysr_halton_jitter_bounds_and_ycocg_bijection() {
        for idx in 0..32 {
            let j = halton_jitter_2_3(idx);
            assert!(j[0] > -0.5 && j[0] < 0.5);
            assert!(j[1] > -0.5 && j[1] < 0.5);
        }
        let rgb = [0.73, 0.41, 0.19];
        let roundtrip = ycocg_to_rgb(rgb_to_ycocg(rgb));
        for ch in 0..3 {
            assert!((rgb[ch] - roundtrip[ch]).abs() < 1e-6);
        }
    }

    #[test]
    fn foreplaysr_ycocg_disocclusion_anti_ghosting_clamp() {
        let cfg = ForeplaySrConfig::new(32, 32, 0.5); // 16x16 render -> 32x32 output
        let mut upscaler = ForeplaySrUpscaler::new(cfg);

        // Frame 0: bright white square at center of 16x16 low-res frame
        let mut low0 = vec![[0.08_f32, 0.08, 0.1, 1.0]; 16 * 16];
        for y in 6..10 {
            for x in 6..10 {
                low0[y * 16 + x] = [8.0, 8.0, 8.0, 1.0];
            }
        }
        let mv_zero = vec![[0.0_f32, 0.0]; 16 * 16];
        let _out0 = upscaler.upscale_cpu(&low0, &mv_zero);

        // Frame 1: bright square vanishes completely (pure dark background everywhere), mv stays 0
        // Disocclusion YCoCg 3x3 clamp MUST clamp away the white ghost in history!
        let low1 = vec![[0.08_f32, 0.08, 0.1, 1.0]; 16 * 16];
        let out1 = upscaler.upscale_cpu(&low1, &mv_zero);

        assert!(out1.disocclusion_clamped_pixels > 0);
        let center = out1.hdr_rgba[16 * 32 + 16];
        assert!(
            center[0] < 0.15 && center[1] < 0.15 && center[2] < 0.15,
            "YCoCg 3x3 AABB variance clamp must prevent ghosting: {center:?}"
        );
    }

    #[test]
    fn live_hardware_metal_foreplaysr_taau_rcas_parity() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let cfg = ForeplaySrConfig::new(64, 64, 0.75); // 48x48 -> 64x64
        let rw = cfg.render_width as usize;
        let rh = cfg.render_height as usize;

        let mut low0 = vec![[0.15_f32, 0.25, 0.4, 1.0]; rw * rh];
        for y in 16..32 {
            for x in 16..32 {
                low0[y * rw + x] = [1.4, 0.8, 0.2, 1.0];
            }
        }
        let mv0 = vec![[0.0_f32, 0.0]; rw * rh];

        // Frame 1 shifted by +1 low-res pixel in X
        let mut low1 = vec![[0.15_f32, 0.25, 0.4, 1.0]; rw * rh];
        for y in 16..32 {
            for x in 17..33 {
                low1[y * rw + x] = [1.4, 0.8, 0.2, 1.0];
            }
        }
        let mv1 = vec![[1.0_f32, 0.0]; rw * rh];

        let mut gpu_sr = ForeplaySrUpscaler::new(cfg);
        let mut cpu_sr = ForeplaySrUpscaler::new(cfg);

        let _g0 = gpu_sr
            .upscale(Some(&device_wrap), &low0, &mv0)
            .expect("frame 0 SR succeeds");
        let _c0 = cpu_sr.upscale_cpu(&low0, &mv0);

        let g1 = gpu_sr
            .upscale(Some(&device_wrap), &low1, &mv1)
            .expect("frame 1 SR succeeds");
        let c1 = cpu_sr.upscale_cpu(&low1, &mv1);

        if cfg!(target_os = "macos") {
            assert!(
                g1.used_hardware_gpu,
                "macOS Metal must execute FOREPLAY_SR_WGSL"
            );
        }
        assert_eq!(g1.hdr_rgba.len(), 64 * 64);

        let mut max_diff = 0.0_f32;
        for (gp, cp) in g1.hdr_rgba.iter().zip(&c1.hdr_rgba) {
            for ch in 0..3 {
                assert!(gp[ch].is_finite() && gp[ch] >= 0.0);
                max_diff = max_diff.max((gp[ch] - cp[ch]).abs());
            }
        }
        assert!(
            max_diff < 1e-3,
            "ForeplaySR GPU vs CPU parity max diff too large: {max_diff}"
        );
    }

    #[test]
    fn foreplaysr_shader_validates_on_wgpu_device() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            return;
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_foreplay_sr_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FOREPLAY_SR_WGSL.into()),
        });
        let _taau = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("validate_cs_foreplay_sr_taau"),
            layout: None,
            module: &sm,
            entry_point: Some("cs_foreplay_sr_taau"),
            compilation_options: Default::default(),
            cache: None,
        });
        let _rcas = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("validate_cs_foreplay_sr_rcas"),
            layout: None,
            module: &sm,
            entry_point: Some("cs_foreplay_sr_rcas"),
            compilation_options: Default::default(),
            cache: None,
        });
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "FOREPLAY_SR_WGSL validation error: {err:?}");
    }

    #[test]
    fn foreplaysr_rcas_sharpens_contrast_without_overshoot() {
        let cfg = ForeplaySrConfig::new(16, 16, 0.5);
        let mut sr = ForeplaySrUpscaler::new(cfg);

        let mut low = vec![[0.2_f32, 0.2, 0.2, 1.0]; 8 * 8];
        low[4 * 8 + 4] = [0.6, 0.6, 0.6, 1.0];
        let mv = vec![[0.0_f32, 0.0]; 8 * 8];

        let mut sharp_cfg = cfg;
        sharp_cfg.rcas_sharpness = 1.0;
        let mut sr_sharp = ForeplaySrUpscaler::new(sharp_cfg);

        let mut flat_cfg = cfg;
        flat_cfg.rcas_sharpness = 0.0;
        let mut sr_flat = ForeplaySrUpscaler::new(flat_cfg);

        let out_sharp = sr_sharp.upscale_cpu(&low, &mv);
        let out_flat = sr_flat.upscale_cpu(&low, &mv);

        let peak_sharp = out_sharp
            .hdr_rgba
            .iter()
            .map(|p| p[0])
            .fold(0.0_f32, f32::max);
        let peak_flat = out_flat
            .hdr_rgba
            .iter()
            .map(|p| p[0])
            .fold(0.0_f32, f32::max);
        assert!(
            peak_sharp >= peak_flat,
            "RCAS must boost edge/feature peak contrast: sharp={peak_sharp}, flat={peak_flat}"
        );
        for p in &out_sharp.hdr_rgba {
            assert!(p[0] >= 0.0 && p[0].is_finite());
        }
        sr.reset_history();
        assert!(!sr.history().valid);
    }

    #[test]
    fn visbuf_meshlet_builder_chunks_over_64_tris_cleanly() {
        // 10x10 grid = 162 triangles -> must split into <= 64-tri meshlets so 6-bit prim_id fits
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        for y in 0..10 {
            for x in 0..10 {
                verts.push(GpuVisBufVertex::new(
                    [x as f32 * 0.2, y as f32 * 0.2, 0.0],
                    [0.0, 0.0, 1.0],
                    [x as f32 / 9.0, y as f32 / 9.0],
                ));
            }
        }
        for y in 0..9 {
            for x in 0..9 {
                let tl = (y * 10 + x) as u32;
                let tr = tl + 1;
                let bl = ((y + 1) * 10 + x) as u32;
                let br = bl + 1;
                indices.extend_from_slice(&[tl, tr, bl, tr, br, bl]);
            }
        }
        let (descs, flat_indices) = build_visbuf_meshlets(&verts, &indices, 7, 3, Mat4::IDENTITY);
        assert!(descs.len() >= 3);
        let total_tris: u32 = descs.iter().map(|d| d.meshlet_info[2]).sum();
        assert_eq!(total_tris, 162);
        assert_eq!(flat_indices.len(), 162 * 3);
        for d in &descs {
            assert!(d.meshlet_info[2] <= MAX_VISBUF_MESHLET_TRIS as u32);
            assert_eq!(d.draw_info[3], 7);
            assert_eq!(d.meshlet_info[1], 3);
        }
    }

    #[test]
    fn live_hardware_metal_3dgs_projection_execution() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            return;
        };
        let queue = device_wrap.queue().expect("queue");

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.5, 5.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let view = cam.view_matrix();
        let view_proj = cam.view_projection_matrix();
        let tan_half_y = (cam.fov_y_radians * 0.5).tan();
        let focal_y = 64.0 / tan_half_y;

        let splats = vec![
            GaussianSplat3D {
                position: [0.3, -0.2, 1.0],
                opacity: 0.85,
                scale: [0.3, 0.5, 0.2],
                rotation: Quat::from_rotation_z(0.5).to_array(),
                ..Default::default()
            }
            .with_dc_color([0.9, 0.3, 0.1]),
            GaussianSplat3D {
                position: [-0.4, 0.1, -1.5],
                opacity: 0.65,
                scale: [0.4, 0.25, 0.35],
                ..Default::default()
            }
            .with_dc_color([0.1, 0.8, 0.6]),
        ];
        let gpu_splats: Vec<GpuGaussianSplat3D> =
            splats.iter().map(GaussianSplat3D::to_gpu).collect();
        let cpu_proj = project_and_sort_3dgs_splats(&splats, &cam, 128, 128);
        assert_eq!(cpu_proj.len(), 2);

        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct SplatProjUniforms {
            view: [[f32; 4]; 4],
            view_proj: [[f32; 4]; 4],
            camera_pos_near: [f32; 4],
            viewport_focal: [f32; 4],
            counts: [u32; 4],
        }
        let u_proj = SplatProjUniforms {
            view: view.to_cols_array_2d(),
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos_near: [cam.position.x, cam.position.y, cam.position.z, cam.near],
            viewport_focal: [128.0, 128.0, focal_y, focal_y],
            counts: [gpu_splats.len() as u32, 0, 0, 0],
        };

        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("exec_proj_3dgs"),
            source: wgpu::ShaderSource::Wgsl(HYBRID_3DGS_PROJECT_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("exec_proj_3dgs_bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::COMPUTE),
                bgl_storage(1, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(2, wgpu::ShaderStages::COMPUTE, false),
                bgl_storage(3, wgpu::ShaderStages::COMPUTE, false),
                bgl_storage(4, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("exec_proj_3dgs_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("exec_cs_project_3dgs"),
            layout: Some(&layout),
            module: &sm,
            entry_point: Some("cs_project_3dgs_splats"),
            compilation_options: Default::default(),
            cache: None,
        });

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("p_u"),
            contents: bytemuck::bytes_of(&u_proj),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let in_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("p_in"),
            contents: bytemuck::cast_slice(&gpu_splats),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_bytes = (gpu_splats.len() * std::mem::size_of::<ProjectedSplat2D>()) as u64;
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("p_out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let key_bytes = (gpu_splats.len() * 8) as u64;
        let key_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("p_keys"),
            size: key_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let cnt_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("p_cnt"),
            contents: bytemuck::bytes_of(&0u32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("p_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: in_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: key_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: cnt_buf.as_entire_binding(),
                },
            ],
        });

        let st_out = create_readback_buf(device, "st_p_out", out_bytes);
        let st_key = create_readback_buf(device, "st_p_key", key_bytes);
        let st_cnt = create_readback_buf(device, "st_p_cnt", 16);

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &st_out, 0, out_bytes);
        enc.copy_buffer_to_buffer(&key_buf, 0, &st_key, 0, key_bytes);
        enc.copy_buffer_to_buffer(&cnt_buf, 0, &st_cnt, 0, 4);
        queue.submit(Some(enc.finish()));

        let cnt: u32 = *bytemuck::from_bytes(&read_mapped_bytes(device, &st_cnt, 4).unwrap());
        assert_eq!(cnt, 2);
        let gpu_proj_raw = read_mapped_bytes(device, &st_out, out_bytes as usize).unwrap();
        let gpu_proj: &[ProjectedSplat2D] = bytemuck::cast_slice(&gpu_proj_raw);
        let key_raw = read_mapped_bytes(device, &st_key, key_bytes as usize).unwrap();
        let mut keys: Vec<(u32, u32)> = bytemuck::cast_slice::<u8, [u32; 2]>(&key_raw)
            .iter()
            .map(|&[k, idx]| (k, idx))
            .collect();
        radix_sort_splat_depth_keys(&mut keys);
        let gpu_sorted: Vec<ProjectedSplat2D> = keys
            .into_iter()
            .map(|(_, s)| gpu_proj[s as usize])
            .collect();

        for (g, c) in gpu_sorted.iter().zip(&cpu_proj) {
            assert!((g.center_depth[0] - c.center_depth[0]).abs() < 1e-3);
            assert!((g.center_depth[1] - c.center_depth[1]).abs() < 1e-3);
            assert!((g.conic_radius[3] - c.conic_radius[3]).abs() <= 1.0);
            assert!((g.color_opacity[0] - c.color_opacity[0]).abs() < 1e-4);
            assert!(g.sigma_2d_determinant() > 0.0);
        }
    }

    #[test]
    fn end_to_end_visbuf_plus_3dgs_plus_foreplaysr_metal_pipeline() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 5.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        // 1. Hardware VisBuffer Pass (32x32 render resolution = 50% of 64x64 target)
        let (verts, indices) = make_quad_mesh(0.0, 1.5);
        let (meshlets, flat_indices) =
            build_visbuf_meshlets(&verts, &indices, 0, 0, Mat4::IDENTITY);
        let instances = [GpuVisBufInstance {
            albedo_roughness: [0.3, 0.5, 0.85, 0.35],
            material_params: [1, 0, 0, 0],
            ..Default::default()
        }];
        let prev_hiz = HiZPyramid::build_from_depth(&[1.0; 32 * 32], 32, 32);

        let mut dispatcher = HardwareVisBufferDispatcher::new(make_test_fntc_weights());
        let vis_out = dispatcher
            .execute_visbuf_frame(
                &device_wrap,
                32,
                32,
                &cam,
                &prev_hiz,
                &meshlets,
                &verts,
                &flat_indices,
                &instances,
                Vec3::new(-0.3, -0.5, -0.8).normalize(),
                [1.0, 0.96, 0.9],
                2.0,
            )
            .expect("VisBuffer 32x32 succeeds");

        // 2. Hybrid 3DGS + VisBuffer depth-accurate compositing at 32x32
        let vis_depth: Vec<f32> = vis_out.visbuf_texels.iter().map(|t| t.depth()).collect();
        let splats = vec![
            GaussianSplat3D {
                position: [0.5, 0.0, 1.8],
                opacity: 0.65,
                scale: [0.3, 0.3, 0.15],
                ..Default::default()
            }
            .with_dc_color([0.95, 0.45, 0.1]),
            GaussianSplat3D {
                position: [-0.5, 0.0, -2.5], // behind solid meshlet -> occluded!
                opacity: 0.9,
                scale: [0.4, 0.4, 0.15],
                ..Default::default()
            }
            .with_dc_color([0.1, 0.95, 0.2]),
        ];
        let sorted_splats = project_and_sort_3dgs_splats(&splats, &cam, 32, 32);
        let (comp_out, comp_hw) = composite_3dgs_over_visbuffer_gpu(
            &device_wrap,
            &sorted_splats,
            &vis_depth,
            &vis_out.hdr_rgba,
            32,
            32,
        )
        .expect("3DGS composite succeeds");

        // 3. ForeplaySR 2x upscale (32x32 -> 64x64) on GPU
        let mut sr = ForeplaySrUpscaler::new(ForeplaySrConfig::new(64, 64, 0.5));
        let mv = vec![[0.0_f32, 0.0]; 32 * 32];
        let sr_out = sr
            .upscale(Some(&device_wrap), &comp_out.hdr_rgba, &mv)
            .expect("ForeplaySR 2x upscale succeeds");

        assert_eq!(sr_out.width, 64);
        assert_eq!(sr_out.height, 64);
        assert_eq!(sr_out.hdr_rgba.len(), 64 * 64);
        if cfg!(target_os = "macos") {
            assert!(vis_out.used_hardware_gpu && comp_hw && sr_out.used_hardware_gpu);
        }
        assert!(comp_out.visbuf_occluded_splat_tests > 0);
        for px in &sr_out.hdr_rgba {
            assert!(px[0].is_finite() && px[1].is_finite() && px[2].is_finite());
        }
    }

    #[test]
    fn visbuf_resident_and_rayshouse_bridge_zero_alloc_metal() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            return;
        };

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 4.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let mut prev_cam = PerspectiveCamera3D::new(Vec3::new(0.5, 0.0, 4.0), 60.0, 1.0);
        prev_cam.look_at(Vec3::new(0.5, 0.0, 0.0), Vec3::Y);

        let (verts, indices) = make_quad_mesh(0.0, 1.2);
        let (meshlets, flat_indices) =
            build_visbuf_meshlets(&verts, &indices, 0, 0, Mat4::IDENTITY);
        let instances = [GpuVisBufInstance {
            albedo_roughness: [0.25, 0.65, 0.9, 0.3],
            emissive_metallic: [0.0, 0.0, 0.0, 0.2],
            material_params: [0, 3, 0, 0],
            ..Default::default()
        }];
        let prev_hiz = HiZPyramid::build_from_depth(&[1.0; 32 * 32], 32, 32);

        let mut dispatcher = HardwareVisBufferDispatcher::new(make_test_fntc_weights());
        // Frame 1: GPU-resident VisBuffer + VisBuffer -> RaysHouseSurface bridge (zero readback)
        {
            let res = dispatcher
                .render_visbuf_resident(
                    device,
                    queue,
                    32,
                    32,
                    &cam,
                    &prev_hiz,
                    &meshlets,
                    &verts,
                    &flat_indices,
                    &instances,
                    Vec3::new(-0.3, -0.5, -0.8).normalize(),
                    [1.0, 0.96, 0.9],
                    2.0,
                )
                .expect("resident visbuf frame 1");
            assert_eq!((res.width, res.height), (32, 32));
        }
        let _ = dispatcher
            .bridge_to_rayshouse_surfaces_resident(device, queue, &cam, Some(&prev_cam), None, 4)
            .expect("visbuf -> RaysHouseSurface bridge frame 1");

        // Frames 2..=3: zero GPU allocations in steady state
        let after_f1 = dispatcher.gpu_alloc_metrics();
        for _ in 2..=3 {
            let _ = dispatcher
                .render_visbuf_resident(
                    device,
                    queue,
                    32,
                    32,
                    &cam,
                    &prev_hiz,
                    &meshlets,
                    &verts,
                    &flat_indices,
                    &instances,
                    Vec3::new(-0.3, -0.5, -0.8).normalize(),
                    [1.0, 0.96, 0.9],
                    2.0,
                )
                .expect("resident visbuf steady frame");
            let _ = dispatcher
                .bridge_to_rayshouse_surfaces_resident(
                    device,
                    queue,
                    &cam,
                    Some(&prev_cam),
                    None,
                    4,
                )
                .expect("visbuf -> RaysHouseSurface bridge steady frame");
        }
        let delta = dispatcher.gpu_alloc_metrics().delta_since(after_f1);
        assert_eq!(
            (
                delta.textures_created,
                delta.buffers_created,
                delta.bind_groups_created,
                delta.buffer_bytes_allocated,
            ),
            (0, 0, 0, 0),
            "Resident VisBuffer + RaysHouseSurface bridge steady frames must allocate 0 GPU resources: {delta:?}"
        );

        // Opt-in test readback of RaysHouseSurface buffer
        let surfaces = dispatcher
            .readback_rays_surfaces(device, queue)
            .expect("readback rays surfaces");
        assert_eq!(surfaces.len(), 32 * 32);
        let center = surfaces[16 * 32 + 16];
        let sky = surfaces[0];
        assert!(
            center.pos_depth[3] > 3.5 && (center.normal_roughness[2] - 1.0).abs() < 1e-3,
            "Center VisBuffer surface must have valid depth and +Z normal: {center:?}"
        );
        assert!(
            (center.normal_roughness[3] - 0.3).abs() < 1e-3
                && (center.albedo_metallic[0] - 0.25).abs() < 1e-3
                && (center.albedo_metallic[3] - 0.2).abs() < 1e-3,
            "Center surface roughness/albedo/metallic mismatch: {center:?}"
        );
        assert!(
            center.motion_flags_id[0].abs() > 0.5 && center.motion_flags_id[2] == 7.0,
            "Bridge must compute non-zero motion vector and merged flags (3|4=7): {center:?}"
        );
        assert!(
            sky.pos_depth[3] < 0.0,
            "Sky corner must carry negative depth: {sky:?}"
        );
    }

    #[test]
    fn foreplaysr_resident_pingpong_zero_alloc_and_parity_metal() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            return;
        };

        let cfg = ForeplaySrConfig::new(64, 64, 0.5); // 32x32 -> 64x64
        let rw = cfg.render_width as usize;
        let rh = cfg.render_height as usize;

        let mut low = vec![[0.15_f32, 0.2, 0.3, 1.0]; rw * rh];
        for y in 8..24 {
            for x in 8..24 {
                low[y * rw + x] = [1.5, 0.7, 0.2, 1.0];
            }
        }
        let mv = vec![[0.25_f32, 0.0]; rw * rh];

        let mut gpu_sr = ForeplaySrUpscaler::new(cfg);
        let mut cpu_sr = ForeplaySrUpscaler::new(cfg);

        // Frame 1 (even -> writes sr_hist_b) + Frame 2 (odd -> writes sr_hist_a)
        let _ = gpu_sr
            .upscale_resident(device, queue, &low, &mv)
            .expect("sr resident f0");
        let _ = cpu_sr.upscale_cpu(&low, &mv);
        let _ = gpu_sr
            .upscale_resident(device, queue, &low, &mv)
            .expect("sr resident f1");
        let _ = cpu_sr.upscale_cpu(&low, &mv);

        // Frames 3..=4 (both even & odd ping-pong bind groups now cached!) -> 0 GPU allocs
        let after_warm = gpu_sr.gpu_alloc_metrics();
        for _ in 0..2 {
            let _ = gpu_sr
                .upscale_resident(device, queue, &low, &mv)
                .expect("sr resident steady");
            let _ = cpu_sr.upscale_cpu(&low, &mv);
        }
        let delta = gpu_sr.gpu_alloc_metrics().delta_since(after_warm);
        assert_eq!(
            (
                delta.textures_created,
                delta.buffers_created,
                delta.bind_groups_created,
                delta.buffer_bytes_allocated,
            ),
            (0, 0, 0, 0),
            "Resident ForeplaySR ping-pong steady frames must allocate 0 GPU resources: {delta:?}"
        );

        let gpu_out = gpu_sr
            .readback_resident_output(device, queue)
            .expect("opt-in readback");
        let cpu_out = cpu_sr.upscale_cpu(&low, &mv);
        let _ = gpu_out;
        let gpu_next = gpu_sr
            .upscale_gpu(device, queue, &low, &mv)
            .expect("upscale_gpu f4");
        let max_diff = gpu_next
            .hdr_rgba
            .iter()
            .zip(&cpu_out.hdr_rgba)
            .flat_map(|(a, b)| (0..3).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "Resident ForeplaySR ping-pong parity drifted: {max_diff}"
        );
    }

    #[test]
    fn gpu_visbuf_and_3dgs_validate_and_execute_under_strict_webgpu_default_limits() {
        // 1. Static WGSL budget check across every shader module in `gpu_visbuf_3dgs_sr`.
        for (name, src, expected) in [
            ("GPU_VISBUF_CULL_WGSL", GPU_VISBUF_CULL_WGSL, 5usize),
            ("GPU_VISBUF_RESOLVE_WGSL", GPU_VISBUF_RESOLVE_WGSL, 7usize),
            (
                "GPU_VISBUF_CULL_RESOLVE_WGSL",
                GPU_VISBUF_CULL_RESOLVE_WGSL,
                7usize,
            ),
            ("GPU_VISBUF_RASTER_WGSL", GPU_VISBUF_RASTER_WGSL, 5usize),
            (
                "WGSL_VISBUF_TO_RAYSHOUSE_SURFACE",
                WGSL_VISBUF_TO_RAYSHOUSE_SURFACE,
                6usize,
            ),
            ("HYBRID_3DGS_PROJECT_WGSL", HYBRID_3DGS_PROJECT_WGSL, 4usize),
            (
                "HYBRID_3DGS_COMPOSITE_WGSL",
                HYBRID_3DGS_COMPOSITE_WGSL,
                5usize,
            ),
            ("FOREPLAY_SR_WGSL", FOREPLAY_SR_WGSL, 7usize),
        ] {
            let storage_decls = src.matches("var<storage").count();
            assert_eq!(
                storage_decls, expected,
                "{name} storage buffer count drifted ({storage_decls} != {expected})"
            );
            assert!(
                storage_decls <= GPU_VISBUF_3DGS_MAX_STORAGE_BUFFERS_PER_STAGE as usize,
                "{name} exceeds WebGPU core storage buffer limit ({storage_decls} > {GPU_VISBUF_3DGS_MAX_STORAGE_BUFFERS_PER_STAGE})"
            );
        }

        // 2. Request a strict `wgpu::Limits::default()` device (`Features::empty()`,
        //    `max_storage_buffers_per_shader_stage == 8`).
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
        assert_eq!(strict_limits.max_storage_buffers_per_shader_stage, 8);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("gpu_visbuf_3dgs_strict_webgpu_limits"),
            required_features: wgpu::Features::empty(),
            required_limits: strict_limits,
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .expect("strict wgpu::Limits::default() device creation should succeed");
        assert_eq!(device.limits().max_storage_buffers_per_shader_stage, 8);

        // 3. Validate all VisBuf + 3DGS + ForeplaySR pipelines with auto-layout and explicit
        //    layouts under `ErrorFilter::Validation`.
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        for (label, src, entry) in [
            ("strict_cull", GPU_VISBUF_CULL_WGSL, "cs_cull_meshlets_hiz"),
            (
                "strict_resolve",
                GPU_VISBUF_RESOLVE_WGSL,
                "cs_resolve_visbuffer_pbr",
            ),
            (
                "strict_bridge",
                WGSL_VISBUF_TO_RAYSHOUSE_SURFACE,
                "cs_visbuf_to_rayshouse_surface",
            ),
            (
                "strict_3dgs_project",
                HYBRID_3DGS_PROJECT_WGSL,
                "cs_project_3dgs_splats",
            ),
            (
                "strict_3dgs_composite",
                HYBRID_3DGS_COMPOSITE_WGSL,
                "cs_composite_3dgs_visbuf",
            ),
            ("strict_sr_taau", FOREPLAY_SR_WGSL, "cs_foreplay_sr_taau"),
            ("strict_sr_rcas", FOREPLAY_SR_WGSL, "cs_foreplay_sr_rcas"),
        ] {
            let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &sm,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
        }

        // 4. Live execution of Cull + Hardware VisBuffer Raster + PBR/.fntc Resolve under strict
        //    `wgpu::Limits::default()`.
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 4.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let (verts, indices) = make_quad_mesh(0.0, 1.2);
        let (meshlets, flat_indices) =
            build_visbuf_meshlets(&verts, &indices, 0, 0, Mat4::IDENTITY);
        let instances = [GpuVisBufInstance {
            albedo_roughness: [0.25, 0.65, 0.9, 0.3],
            emissive_metallic: [0.0, 0.0, 0.0, 0.2],
            material_params: [0, 3, 0, 0],
            ..Default::default()
        }];
        let prev_hiz = HiZPyramid::build_from_depth(&[1.0; 32 * 32], 32, 32);
        let light_dir = Vec3::new(-0.3, -0.5, -0.8).normalize();
        let mut dispatcher = HardwareVisBufferDispatcher::new(make_test_fntc_weights());
        let _ = dispatcher
            .render_visbuf_resident(
                &device,
                &queue,
                32,
                32,
                &cam,
                &prev_hiz,
                &meshlets,
                &verts,
                &flat_indices,
                &instances,
                light_dir,
                [1.0, 0.96, 0.9],
                2.5,
            )
            .expect("resident visbuf execution under strict 8-storage limit");
        let vis_out = dispatcher
            .readback_resident_frame(&device, &queue)
            .expect("resident visbuf readback under strict 8-storage limit");
        assert!(vis_out.resolve_stats.pixels_shaded > 0);
        assert!(
            vis_out
                .hdr_rgba
                .iter()
                .all(|p| p.iter().all(|c| c.is_finite())),
            "VisBuf resolve produced non-finite HDR pixel under strict limits"
        );
        let vis_depths: Vec<f32> = vis_out.visbuf_texels.iter().map(|t| t.depth()).collect();

        // 5. Live execution of 3DGS composite pass on the strict `wgpu::Limits::default()` device.
        let splat = ProjectedSplat2D {
            center_depth: [16.0, 16.0, 0.5, 0.25],
            conic_radius: [0.16, 0.0, 0.16, 10.0],
            color_opacity: [0.9, 0.3, 0.1, 0.75],
            sigma2d_and_id: [6.25, 0.0, 6.25, 0.0],
        };
        let cpu_comp = composite_3dgs_over_visbuffer(
            &[splat],
            &vis_depths,
            &vis_out.hdr_rgba,
            32,
            32,
        );
        let comp_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("strict_3dgs_comp_exec"),
            source: wgpu::ShaderSource::Wgsl(HYBRID_3DGS_COMPOSITE_WGSL.into()),
        });
        let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("strict_3dgs_comp_bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::COMPUTE),
                bgl_storage(1, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(2, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(3, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(4, wgpu::ShaderStages::COMPUTE, false),
                bgl_storage(5, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("strict_3dgs_comp_pl"),
            bind_group_layouts: &[Some(&comp_bgl)],
            immediate_size: 0,
        });
        let comp_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("strict_3dgs_comp_pipe"),
            layout: Some(&comp_pl),
            module: &comp_sm,
            entry_point: Some("cs_composite_3dgs_visbuf"),
            compilation_options: Default::default(),
            cache: None,
        });
        let u_comp_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strict_3dgs_u"),
            contents: bytemuck::cast_slice(&[32u32, 32, 1, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let splat_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strict_3dgs_splats"),
            contents: bytemuck::bytes_of(&splat),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let depth_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strict_3dgs_depth"),
            contents: bytemuck::cast_slice(&vis_depths),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bg_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strict_3dgs_bg"),
            contents: bytemuck::cast_slice(&vis_out.hdr_rgba),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hdr_bytes = (32 * 32 * std::mem::size_of::<[f32; 4]>()) as u64;
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strict_3dgs_out"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strict_3dgs_stats"),
            contents: bytemuck::cast_slice(&[0u32; 4]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let comp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("strict_3dgs_bg_bind"),
            layout: &comp_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_comp_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: splat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: depth_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bg_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: stats_buf.as_entire_binding(),
                },
            ],
        });
        let staging_out = create_readback_buf(&device, "strict_3dgs_staging", hdr_bytes);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("strict_3dgs_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("strict_3dgs_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&comp_pipe);
            pass.set_bind_group(0, &comp_bg, &[]);
            pass.dispatch_workgroups(4, 4, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging_out, 0, hdr_bytes);
        queue.submit(Some(enc.finish()));
        let raw = read_mapped_bytes(&device, &staging_out, hdr_bytes as usize)
            .expect("3dgs composite readback");
        let gpu_hdr: &[[f32; 4]] = bytemuck::cast_slice(&raw);
        let mut max_diff = 0.0_f32;
        for (g, c) in gpu_hdr.iter().zip(&cpu_comp.hdr_rgba) {
            assert!(g.iter().all(|v| v.is_finite()));
            for ch in 0..3 {
                max_diff = max_diff.max((g[ch] - c[ch]).abs());
            }
        }
        assert!(
            max_diff < 1e-4,
            "Strict-limits 3DGS GPU vs CPU composite mismatch: {max_diff}"
        );

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "Strict wgpu::Limits::default() validation error: {err:?}"
        );
    }
}
