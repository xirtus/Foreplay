// SPDX-License-Identifier: MPL-2.0
//! Nanite Breakthroughs #2–#4:
//!
//! 1. **Breakthrough #2 — 10,000+ Dynamic Metropolis Lights via 8×8 Tile Light Binning + `.fntc`
//!    Workgroup Resolve** (`cs_bin_10k_lights_8x8` + `cs_resolve_tiled_megalights_fntc`):
//!    Bins up to `16,384` dynamic [`GpuMegaLight`] sources (`32 B`) into 8×8 screen tiles using
//!    shared-memory AABB reduction and a compact per-tile light-index list
//!    (`MAX_LIGHTS_PER_TILE = 64`), then shades VisBuffer pixels per tile while staging a
//!    `var<workgroup>` `.fntc` MLP weight block (`unpack2x16float`) in shared memory.
//! 2. **Breakthrough #3 — Coupled Real-Time Destruction + Flooding Water + Incremental VSM
//!    Invalidation** ([`CoupledDestructionWaterVsmStep`]):
//!    Unifies [`crate::nanite_vsm_sparse_sdf::SparseSdfCarverGpu`] (`cs_sparse_sdf_carve`),
//!    [`crate::destructible_meshlet::DestructibleWorldMutator::apply_brick_deltas`],
//!    [`crate::fluid_houdini_upgrade::HoudiniFluidUpgradePipelines::run_reseed_narrow_band`]
//!    (water flooding into newly carved crater bricks), and
//!    [`crate::nanite_vsm_sparse_sdf::VsmDirtyShadowClusterCuller`] (invalidating ONLY VSM pages
//!    overlapping the blast AABB and skipping `>= 80%` of unaffected static city shadow clusters).
//! 3. **Breakthrough #4 — `< 1 MB` Infinite GPU-Driven Seed World Scatter**
//!    (`cs_gpu_seed_world_scatter` + [`scatter_seed_world_cpu`]):
//!    Generates [`crate::nanite_frame_graph::GpuPackedInstance`] (`64 B`) directly on the GPU
//!    within a streaming radius around the camera from a `< 1 KB` [`GpuSeedWorldConfig`],
//!    streaming a 100 km × 100 km world from a single seed with deterministic CPU/GPU parity.

use std::fmt;
use std::mem::size_of;
use std::sync::mpsc;

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::destructible_meshlet::{
    DestructibleBrickInput, DestructibleWorldMutator, MutationReceipt,
};
use crate::fluid_houdini_upgrade::{
    GpuHoudiniParticle, GpuReseedStats, HoudiniFluidUpgradePipelines, NarrowBandReseedConfig,
};
use crate::lumen_vsm_hair_volumes::VsmPageCacheManager;
use crate::nanite_cluster_gpu::{GpuClusterBounds, GpuClusterDrawDesc, GpuClusterInstance};
use crate::nanite_frame_graph::{GpuPackedInstance, MATERIAL_OVERRIDE_NONE};
use crate::nanite_vsm_sparse_sdf::{
    GpuSparseSdfCarveStats, GpuSparseSdfCarveUniforms, GpuSparseSdfTree, SparseSdfCarveKind,
    SparseSdfCarverGpu, VSM_CULL_FLAG_ZERO_FIRST_INSTANCE, VsmDirtyCullOutput,
    VsmDirtyShadowClusterCuller, VsmSparseSdfError,
};
use crate::ntc::{f16_bits_to_f32, f32_to_f16_bits};
use crate::wgpu_backend::RenderHardwareError;

/// Tile edge size in pixels for 8×8 tiled MegaLights binning and `.fntc` resolve.
pub const MEGALIGHT_TILE_SIZE: u32 = 8;

/// Maximum dynamic MegaLights supported in a single dispatch (`16,384` × `32 B` = `512 KiB`).
pub const MAX_MEGALIGHTS: usize = 16_384;

/// Maximum light indices stored per 8×8 tile.
pub const MAX_LIGHTS_PER_TILE: u32 = 64;

/// Workgroup size for `cs_gpu_seed_world_scatter`.
pub const SEED_SCATTER_WORKGROUP_SIZE: u32 = 64;

/// Error type for Nanite Breakthroughs #2–#4 GPU/CPU pipelines.
#[derive(Debug)]
pub enum NaniteBreakthroughError {
    /// Invalid input dimensions, counts, or parameters.
    InvalidInput(String),
    /// GPU readback or buffer mapping failure.
    ReadbackFailed(String),
    /// Propagated error from `nanite_vsm_sparse_sdf`.
    VsmSparseSdf(VsmSparseSdfError),
    /// Propagated error from `fluid_houdini_upgrade` / `wgpu_backend`.
    RenderHardware(RenderHardwareError),
}

impl fmt::Display for NaniteBreakthroughError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::ReadbackFailed(msg) => write!(f, "GPU readback failed: {msg}"),
            Self::VsmSparseSdf(err) => write!(f, "VSM/sparse SDF error: {err}"),
            Self::RenderHardware(err) => write!(f, "render hardware error: {err:?}"),
        }
    }
}

impl std::error::Error for NaniteBreakthroughError {}

impl From<VsmSparseSdfError> for NaniteBreakthroughError {
    fn from(value: VsmSparseSdfError) -> Self {
        Self::VsmSparseSdf(value)
    }
}

impl From<RenderHardwareError> for NaniteBreakthroughError {
    fn from(value: RenderHardwareError) -> Self {
        Self::RenderHardware(value)
    }
}

fn bgl_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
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

fn bg_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn readback_bytes(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
) -> Result<Vec<u8>, NaniteBreakthroughError> {
    let slice = staging.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .map_err(|e| NaniteBreakthroughError::ReadbackFailed(format!("channel recv: {e}")))?
        .map_err(|e| NaniteBreakthroughError::ReadbackFailed(format!("map_async: {e:?}")))?;
    let data = slice
        .get_mapped_range()
        .map_err(|e| NaniteBreakthroughError::ReadbackFailed(format!("get_mapped_range: {e:?}")))?
        .to_vec();
    staging.unmap();
    Ok(data)
}

// ============================================================================
// Breakthrough #2: 10,000+ Dynamic Metropolis Lights + .fntc Workgroup Resolve
// ============================================================================

/// Compact 32-byte dynamic MegaLight (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuMegaLight {
    /// `xyz` = world-space position (meters), `w` = influence radius (meters).
    pub pos_radius: [f32; 4],
    /// `rgb` = linear RGB color, `w` = luminous intensity.
    pub color_intensity: [f32; 4],
}

/// 48-byte VisBuffer surface pixel record (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuVisBufferPixel {
    /// `xyz` = world-space surface position, `w` = `1.0` if valid hit else `0.0`.
    pub world_pos_valid: [f32; 4],
    /// `xyz` = unit world-space normal, `w` = metallic `[0, 1]`.
    pub normal_metallic: [f32; 4],
    /// `[uv.x, uv.y, material_id_norm, roughness_bias]`.
    pub uv_mat_rough: [f32; 4],
}

/// 304-byte `.fntc` neural material MLP block (`4 -> 16 -> 4`, FP16 packed, `align(16)`).
///
/// Decodes `(uv.x, uv.y, material_id_norm, roughness_bias)` into `(albedo.rgb, roughness)`
/// inside `var<workgroup>` shared memory using WGSL `unpack2x16float`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuFntcMlpBlock {
    /// Layer 0 weights (`16 × 4 = 64` FP16 values packed into `32` `u32` words).
    pub w0_packed: [u32; 32],
    /// Layer 0 biases (`16` FP16 values packed into `8` `u32` words).
    pub b0_packed: [u32; 8],
    /// Layer 1 weights (`4 × 16 = 64` FP16 values packed into `32` `u32` words).
    pub w1_packed: [u32; 32],
    /// Layer 1 biases (`4` FP16 values packed into `2` `u32` words + `2` padding words).
    pub b1_packed: [u32; 4],
}

impl Default for GpuFntcMlpBlock {
    fn default() -> Self {
        Self::procedural_urban_material()
    }
}

fn pack_f16_pair(even: f32, odd: f32) -> u32 {
    let lo = u32::from(f32_to_f16_bits(even));
    let hi = u32::from(f32_to_f16_bits(odd));
    lo | (hi << 16)
}

fn unpack_f16_pair(word: u32) -> [f32; 2] {
    [
        f16_bits_to_f32((word & 0xFFFF) as u16),
        f16_bits_to_f32((word >> 16) as u16),
    ]
}

impl GpuFntcMlpBlock {
    /// Construct a packed `.fntc` MLP block from `f32` weights and biases.
    #[must_use]
    pub fn from_weights(w0: &[f32; 64], b0: &[f32; 16], w1: &[f32; 64], b1: &[f32; 4]) -> Self {
        let mut w0_packed = [0u32; 32];
        for i in 0..32 {
            w0_packed[i] = pack_f16_pair(w0[i * 2], w0[i * 2 + 1]);
        }
        let mut b0_packed = [0u32; 8];
        for i in 0..8 {
            b0_packed[i] = pack_f16_pair(b0[i * 2], b0[i * 2 + 1]);
        }
        let mut w1_packed = [0u32; 32];
        for i in 0..32 {
            w1_packed[i] = pack_f16_pair(w1[i * 2], w1[i * 2 + 1]);
        }
        let b1_packed = [
            pack_f16_pair(b1[0], b1[1]),
            pack_f16_pair(b1[2], b1[3]),
            0,
            0,
        ];
        Self {
            w0_packed,
            b0_packed,
            w1_packed,
            b1_packed,
        }
    }

    /// Built-in deterministic urban asphalt/concrete/neon `.fntc` material MLP.
    #[must_use]
    pub fn procedural_urban_material() -> Self {
        let mut w0 = [0.0f32; 64];
        let mut b0 = [0.0f32; 16];
        let mut w1 = [0.0f32; 64];
        let b1 = [0.22, 0.24, 0.27, 0.35];

        for o in 0..16 {
            b0[o] = 0.05 * ((o as f32) * 0.37).sin();
            for i in 0..4 {
                let phase = ((o * 4 + i) as f32) * 0.53;
                w0[o * 4 + i] = 0.35 * phase.cos();
            }
        }
        for o in 0..4 {
            for i in 0..16 {
                let phase = ((o * 16 + i) as f32) * 0.41;
                w1[o * 16 + i] = 0.14 * phase.sin();
            }
        }
        Self::from_weights(&w0, &b0, &w1, &b1)
    }

    /// Evaluate the `.fntc` MLP on CPU using the exact FP16-quantized weights.
    #[must_use]
    pub fn eval_cpu(&self, input: [f32; 4]) -> [f32; 4] {
        let mut hidden = [0.0f32; 16];
        for o in 0..16 {
            let b_pair = unpack_f16_pair(self.b0_packed[o >> 1]);
            let mut acc = b_pair[o & 1];
            let row_word = o * 2;
            let p0 = unpack_f16_pair(self.w0_packed[row_word]);
            let p1 = unpack_f16_pair(self.w0_packed[row_word + 1]);
            acc += p0[0] * input[0] + p0[1] * input[1] + p1[0] * input[2] + p1[1] * input[3];
            hidden[o] = acc.max(0.0);
        }

        let mut out = [0.0f32; 4];
        for o in 0..4 {
            let b_pair = unpack_f16_pair(self.b1_packed[o >> 1]);
            let mut acc = b_pair[o & 1];
            let row_word = o * 8;
            for k in 0..8 {
                let p = unpack_f16_pair(self.w1_packed[row_word + k]);
                acc += p[0] * hidden[k * 2] + p[1] * hidden[k * 2 + 1];
            }
            // Sigmoid-like clamp to valid [0.04, 1.0] PBR range.
            out[o] = (1.0 / (1.0 + (-acc).exp())).clamp(0.04, 1.0);
        }
        out
    }
}

/// 32-byte uniform buffer for tiled MegaLights binning & `.fntc` resolve (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuTileLightUniforms {
    /// `[width, height, tiles_x, tiles_y]`.
    pub screen_dims: [u32; 4],
    /// `[light_count, max_lights_per_tile, _pad0, _pad1]`.
    pub light_params: [u32; 4],
    /// `xyz` = camera world position, `w` = ambient sky factor.
    pub camera_pos_amb: [f32; 4],
}

/// Output of [`TiledMegaLightsGpu::bin_and_resolve`] and [`bin_and_resolve_megalights_cpu`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TiledMegaLightsOutput {
    /// Number of binned lights per 8×8 tile (`tiles_x * tiles_y`).
    pub tile_light_counts: Vec<u32>,
    /// Resolved linear HDR radiance per VisBuffer pixel (`width * height`).
    pub resolved_pixels: Vec<[f32; 4]>,
}

#[inline]
fn dist_sq_point_aabb(p: [f32; 3], min_b: [f32; 3], max_b: [f32; 3]) -> f32 {
    let mut d2 = 0.0f32;
    for i in 0..3 {
        let v = p[i];
        if v < min_b[i] {
            let d = min_b[i] - v;
            d2 += d * d;
        } else if v > max_b[i] {
            let d = v - max_b[i];
            d2 += d * d;
        }
    }
    d2
}

#[inline]
fn shade_megalight_contribution(
    world_pos: [f32; 3],
    normal: [f32; 3],
    albedo: [f32; 3],
    roughness: f32,
    metallic: f32,
    view_dir: [f32; 3],
    light: &GpuMegaLight,
) -> [f32; 3] {
    let lx = light.pos_radius[0] - world_pos[0];
    let ly = light.pos_radius[1] - world_pos[1];
    let lz = light.pos_radius[2] - world_pos[2];
    let dist_sq = lx * lx + ly * ly + lz * lz;
    let radius = light.pos_radius[3].max(1e-4);
    if dist_sq >= radius * radius {
        return [0.0, 0.0, 0.0];
    }
    let dist = dist_sq.sqrt().max(1e-4);
    let inv_d = 1.0 / dist;
    let l_dir = [lx * inv_d, ly * inv_d, lz * inv_d];
    let n_dot_l = (normal[0] * l_dir[0] + normal[1] * l_dir[1] + normal[2] * l_dir[2]).max(0.0);
    if n_dot_l <= 0.0 {
        return [0.0, 0.0, 0.0];
    }

    let ratio = (dist / radius).min(1.0);
    let win = 1.0 - ratio;
    let atten = (win * win) / (1.0 + dist_sq * 0.25);

    let hx = l_dir[0] + view_dir[0];
    let hy = l_dir[1] + view_dir[1];
    let hz = l_dir[2] + view_dir[2];
    let h_len = (hx * hx + hy * hy + hz * hz).sqrt().max(1e-5);
    let n_dot_h = ((normal[0] * hx + normal[1] * hy + normal[2] * hz) / h_len).max(0.0);
    let shininess = 2.0 + (1.0 - roughness) * 62.0;
    let spec_pow = n_dot_h.powf(shininess) * (0.04 + 0.96 * metallic);

    let scale = n_dot_l * atten * light.color_intensity[3];
    let diff_weight = 1.0 - 0.5 * metallic;
    [
        (albedo[0] * diff_weight + spec_pow) * light.color_intensity[0] * scale,
        (albedo[1] * diff_weight + spec_pow) * light.color_intensity[1] * scale,
        (albedo[2] * diff_weight + spec_pow) * light.color_intensity[2] * scale,
    ]
}

/// Deterministic CPU reference matching `cs_bin_10k_lights_8x8` + `cs_resolve_tiled_megalights_fntc`.
#[must_use]
pub fn bin_and_resolve_megalights_cpu(
    uniforms: &GpuTileLightUniforms,
    lights: &[GpuMegaLight],
    visbuf: &[GpuVisBufferPixel],
    fntc_mlp: &GpuFntcMlpBlock,
) -> TiledMegaLightsOutput {
    let width = uniforms.screen_dims[0];
    let height = uniforms.screen_dims[1];
    let tiles_x = uniforms.screen_dims[2];
    let tiles_y = uniforms.screen_dims[3];
    let light_count = (uniforms.light_params[0] as usize).min(lights.len());
    let max_per_tile = uniforms.light_params[1].min(MAX_LIGHTS_PER_TILE) as usize;

    let tile_count_total = (tiles_x as usize) * (tiles_y as usize);
    let mut tile_light_counts = vec![0u32; tile_count_total];
    let mut resolved_pixels = vec![[0.0f32; 4]; (width as usize) * (height as usize)];

    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let tile_idx = (ty * tiles_x + tx) as usize;
            let mut min_b = [f32::INFINITY; 3];
            let mut max_b = [f32::NEG_INFINITY; 3];
            let mut has_valid = false;

            for ly in 0..MEGALIGHT_TILE_SIZE {
                for lx in 0..MEGALIGHT_TILE_SIZE {
                    let px = tx * MEGALIGHT_TILE_SIZE + lx;
                    let py = ty * MEGALIGHT_TILE_SIZE + ly;
                    if px < width && py < height {
                        let pidx = (py * width + px) as usize;
                        let pix = &visbuf[pidx];
                        if pix.world_pos_valid[3] > 0.5 {
                            has_valid = true;
                            for c in 0..3 {
                                min_b[c] = min_b[c].min(pix.world_pos_valid[c]);
                                max_b[c] = max_b[c].max(pix.world_pos_valid[c]);
                            }
                        }
                    }
                }
            }

            if !has_valid {
                continue;
            }

            let mut binned = Vec::with_capacity(max_per_tile);
            for (li, light) in lights.iter().take(light_count).enumerate() {
                let r = light.pos_radius[3].max(0.0);
                let p = [
                    light.pos_radius[0],
                    light.pos_radius[1],
                    light.pos_radius[2],
                ];
                if dist_sq_point_aabb(p, min_b, max_b) <= r * r {
                    if binned.len() < max_per_tile {
                        binned.push(li);
                    } else {
                        break;
                    }
                }
            }
            tile_light_counts[tile_idx] = binned.len() as u32;

            for ly in 0..MEGALIGHT_TILE_SIZE {
                for lx in 0..MEGALIGHT_TILE_SIZE {
                    let px = tx * MEGALIGHT_TILE_SIZE + lx;
                    let py = ty * MEGALIGHT_TILE_SIZE + ly;
                    if px >= width || py >= height {
                        continue;
                    }
                    let pidx = (py * width + px) as usize;
                    let pix = &visbuf[pidx];
                    if pix.world_pos_valid[3] <= 0.5 {
                        continue;
                    }

                    let mat_out = fntc_mlp.eval_cpu(pix.uv_mat_rough);
                    let albedo = [mat_out[0], mat_out[1], mat_out[2]];
                    let roughness = mat_out[3];
                    let metallic = pix.normal_metallic[3].clamp(0.0, 1.0);
                    let n_len = (pix.normal_metallic[0] * pix.normal_metallic[0]
                        + pix.normal_metallic[1] * pix.normal_metallic[1]
                        + pix.normal_metallic[2] * pix.normal_metallic[2])
                        .sqrt()
                        .max(1e-5);
                    let normal = [
                        pix.normal_metallic[0] / n_len,
                        pix.normal_metallic[1] / n_len,
                        pix.normal_metallic[2] / n_len,
                    ];

                    let vx = uniforms.camera_pos_amb[0] - pix.world_pos_valid[0];
                    let vy = uniforms.camera_pos_amb[1] - pix.world_pos_valid[1];
                    let vz = uniforms.camera_pos_amb[2] - pix.world_pos_valid[2];
                    let v_len = (vx * vx + vy * vy + vz * vz).sqrt().max(1e-5);
                    let view_dir = [vx / v_len, vy / v_len, vz / v_len];

                    let amb = uniforms.camera_pos_amb[3];
                    let mut rgb = [albedo[0] * amb, albedo[1] * amb, albedo[2] * amb];
                    let wpos = [
                        pix.world_pos_valid[0],
                        pix.world_pos_valid[1],
                        pix.world_pos_valid[2],
                    ];

                    for &li in &binned {
                        let contrib = shade_megalight_contribution(
                            wpos,
                            normal,
                            albedo,
                            roughness,
                            metallic,
                            view_dir,
                            &lights[li],
                        );
                        rgb[0] += contrib[0];
                        rgb[1] += contrib[1];
                        rgb[2] += contrib[2];
                    }
                    resolved_pixels[pidx] = [rgb[0], rgb[1], rgb[2], 1.0];
                }
            }
        }
    }

    TiledMegaLightsOutput {
        tile_light_counts,
        resolved_pixels,
    }
}

/// WGSL compute shaders for Breakthrough #2 (`cs_bin_10k_lights_8x8` + `cs_resolve_tiled_megalights_fntc`).
pub const TILED_MEGALIGHTS_FNTC_WGSL: &str = r#"
struct GpuTileLightUniforms {
    screen_dims: vec4<u32>,
    light_params: vec4<u32>,
    camera_pos_amb: vec4<f32>,
};

struct GpuMegaLight {
    pos_radius: vec4<f32>,
    color_intensity: vec4<f32>,
};

struct GpuVisBufferPixel {
    world_pos_valid: vec4<f32>,
    normal_metallic: vec4<f32>,
    uv_mat_rough: vec4<f32>,
};

struct GpuFntcMlpBlock {
    w0_packed: array<u32, 32>,
    b0_packed: array<u32, 8>,
    w1_packed: array<u32, 32>,
    b1_packed: array<u32, 4>,
};

@group(0) @binding(0) var<uniform> u_tile: GpuTileLightUniforms;
@group(0) @binding(1) var<storage, read> lights: array<GpuMegaLight>;
@group(0) @binding(2) var<storage, read> visbuf: array<GpuVisBufferPixel>;
@group(0) @binding(3) var<storage, read> fntc_blocks: array<GpuFntcMlpBlock>;
@group(0) @binding(4) var<storage, read_write> tile_counts: array<u32>;
@group(0) @binding(5) var<storage, read_write> tile_light_indices: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_color: array<vec4<f32>>;

var<workgroup> wg_min: array<vec3<f32>, 64>;
var<workgroup> wg_max: array<vec3<f32>, 64>;
var<workgroup> wg_valid: array<u32, 64>;
var<workgroup> wg_light_count: atomic<u32>;
var<workgroup> wg_light_list: array<u32, 64>;

var<workgroup> wg_w0: array<u32, 32>;
var<workgroup> wg_b0: array<u32, 8>;
var<workgroup> wg_w1: array<u32, 32>;
var<workgroup> wg_b1: array<u32, 4>;

fn dist_sq_aabb(p: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> f32 {
    let clamped = clamp(p, bmin, bmax);
    let d = p - clamped;
    return dot(d, d);
}

@compute @workgroup_size(8, 8, 1)
fn cs_bin_10k_lights_8x8(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let width = u_tile.screen_dims.x;
    let height = u_tile.screen_dims.y;
    let tiles_x = u_tile.screen_dims.z;
    let tiles_y = u_tile.screen_dims.w;
    if (wg_id.x >= tiles_x || wg_id.y >= tiles_y) {
        return;
    }

    if (lidx == 0u) {
        atomicStore(&wg_light_count, 0u);
    }
    wg_light_list[lidx] = 0u;

    let px = wg_id.x * 8u + lid.x;
    let py = wg_id.y * 8u + lid.y;
    var pmin = vec3<f32>(1e30, 1e30, 1e30);
    var pmax = vec3<f32>(-1e30, -1e30, -1e30);
    var is_valid = 0u;
    if (px < width && py < height) {
        let pix = visbuf[py * width + px];
        if (pix.world_pos_valid.w > 0.5) {
            pmin = pix.world_pos_valid.xyz;
            pmax = pix.world_pos_valid.xyz;
            is_valid = 1u;
        }
    }
    wg_min[lidx] = pmin;
    wg_max[lidx] = pmax;
    wg_valid[lidx] = is_valid;
    workgroupBarrier();

    var stride = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lidx < stride) {
            let other_valid = wg_valid[lidx + stride];
            if (other_valid != 0u) {
                if (wg_valid[lidx] == 0u) {
                    wg_min[lidx] = wg_min[lidx + stride];
                    wg_max[lidx] = wg_max[lidx + stride];
                    wg_valid[lidx] = 1u;
                } else {
                    wg_min[lidx] = min(wg_min[lidx], wg_min[lidx + stride]);
                    wg_max[lidx] = max(wg_max[lidx], wg_max[lidx + stride]);
                }
            }
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    let tile_idx = wg_id.y * tiles_x + wg_id.x;
    let max_per_tile = min(u_tile.light_params.y, 64u);
    if (wg_valid[0] == 0u) {
        if (lidx == 0u) {
            tile_counts[tile_idx] = 0u;
        }
        return;
    }

    let tile_bmin = wg_min[0];
    let tile_bmax = wg_max[0];
    let light_count = u_tile.light_params.x;

    var i = lidx;
    loop {
        if (i >= light_count) {
            break;
        }
        let light = lights[i];
        let r = max(light.pos_radius.w, 0.0);
        if (dist_sq_aabb(light.pos_radius.xyz, tile_bmin, tile_bmax) <= r * r) {
            let slot = atomicAdd(&wg_light_count, 1u);
            if (slot < max_per_tile) {
                wg_light_list[slot] = i;
            }
        }
        i = i + 64u;
    }
    workgroupBarrier();

    let clamped_count = min(atomicLoad(&wg_light_count), max_per_tile);
    if (lidx == 0u) {
        tile_counts[tile_idx] = clamped_count;
    }
    if (lidx < clamped_count) {
        tile_light_indices[tile_idx * 64u + lidx] = wg_light_list[lidx];
    }
}

fn eval_fntc_wg(inp: vec4<f32>) -> vec4<f32> {
    var hidden: array<f32, 16>;
    for (var o = 0u; o < 16u; o = o + 1u) {
        let b_pair = unpack2x16float(wg_b0[o >> 1u]);
        var acc = select(b_pair.x, b_pair.y, (o & 1u) != 0u);
        let row_word = o * 2u;
        let p0 = unpack2x16float(wg_w0[row_word]);
        let p1 = unpack2x16float(wg_w0[row_word + 1u]);
        acc = acc + p0.x * inp.x + p0.y * inp.y + p1.x * inp.z + p1.y * inp.w;
        hidden[o] = max(acc, 0.0);
    }

    var res = vec4<f32>(0.0);
    for (var o = 0u; o < 4u; o = o + 1u) {
        let b_pair = unpack2x16float(wg_b1[o >> 1u]);
        var acc = select(b_pair.x, b_pair.y, (o & 1u) != 0u);
        let row_word = o * 8u;
        for (var k = 0u; k < 8u; k = k + 1u) {
            let p = unpack2x16float(wg_w1[row_word + k]);
            acc = acc + p.x * hidden[k * 2u] + p.y * hidden[k * 2u + 1u];
        }
        let sig = clamp(1.0 / (1.0 + exp(-acc)), 0.04, 1.0);
        res[o] = sig;
    }
    return res;
}

@compute @workgroup_size(8, 8, 1)
fn cs_resolve_tiled_megalights_fntc(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let width = u_tile.screen_dims.x;
    let height = u_tile.screen_dims.y;
    let tiles_x = u_tile.screen_dims.z;
    let tiles_y = u_tile.screen_dims.w;
    if (wg_id.x >= tiles_x || wg_id.y >= tiles_y) {
        return;
    }

    if (lidx < 32u) {
        wg_w0[lidx] = fntc_blocks[0].w0_packed[lidx];
        wg_w1[lidx] = fntc_blocks[0].w1_packed[lidx];
    }
    if (lidx < 8u) {
        wg_b0[lidx] = fntc_blocks[0].b0_packed[lidx];
    }
    if (lidx < 4u) {
        wg_b1[lidx] = fntc_blocks[0].b1_packed[lidx];
    }
    workgroupBarrier();

    let px = wg_id.x * 8u + lid.x;
    let py = wg_id.y * 8u + lid.y;
    if (px >= width || py >= height) {
        return;
    }

    let pidx = py * width + px;
    let pix = visbuf[pidx];
    if (pix.world_pos_valid.w <= 0.5) {
        out_color[pidx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    let mat_out = eval_fntc_wg(pix.uv_mat_rough);
    let albedo = mat_out.xyz;
    let roughness = mat_out.w;
    let metallic = clamp(pix.normal_metallic.w, 0.0, 1.0);
    let normal = normalize(pix.normal_metallic.xyz);
    let view_dir = normalize(u_tile.camera_pos_amb.xyz - pix.world_pos_valid.xyz);

    var rgb = albedo * u_tile.camera_pos_amb.w;
    let tile_idx = wg_id.y * tiles_x + wg_id.x;
    let count = tile_counts[tile_idx];
    let tile_base = tile_idx * 64u;

    for (var i = 0u; i < count; i = i + 1u) {
        let light = lights[tile_light_indices[tile_base + i]];
        let l_vec = light.pos_radius.xyz - pix.world_pos_valid.xyz;
        let dist_sq = dot(l_vec, l_vec);
        let radius = max(light.pos_radius.w, 1e-4);
        if (dist_sq < radius * radius) {
            let dist = max(sqrt(dist_sq), 1e-4);
            let l_dir = l_vec / dist;
            let n_dot_l = max(dot(normal, l_dir), 0.0);
            if (n_dot_l > 0.0) {
                let ratio = min(dist / radius, 1.0);
                let win = 1.0 - ratio;
                let atten = (win * win) / (1.0 + dist_sq * 0.25);
                let half_v = normalize(l_dir + view_dir);
                let n_dot_h = max(dot(normal, half_v), 0.0);
                let shininess = 2.0 + (1.0 - roughness) * 62.0;
                let spec_pow = pow(n_dot_h, shininess) * (0.04 + 0.96 * metallic);
                let scale = n_dot_l * atten * light.color_intensity.w;
                let diff_weight = 1.0 - 0.5 * metallic;
                rgb = rgb + (albedo * diff_weight + vec3<f32>(spec_pow)) * light.color_intensity.xyz * scale;
            }
        }
    }

    out_color[pidx] = vec4<f32>(rgb, 1.0);
}
"#;

/// Hardware `wgpu 30` compute pipeline for Breakthrough #2 (10,000+ Tiled MegaLights + `.fntc`).
#[derive(Debug)]
pub struct TiledMegaLightsGpu {
    bind_group_layout: wgpu::BindGroupLayout,
    bin_pipeline: wgpu::ComputePipeline,
    resolve_pipeline: wgpu::ComputePipeline,
}

impl TiledMegaLightsGpu {
    /// Compile [`TILED_MEGALIGHTS_FNTC_WGSL`] and create both compute pipelines.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tiled_megalights_fntc_wgsl"),
            source: wgpu::ShaderSource::Wgsl(TILED_MEGALIGHTS_FNTC_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tiled_megalights_bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tiled_megalights_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let bin_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_bin_10k_lights_8x8"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_bin_10k_lights_8x8"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let resolve_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_resolve_tiled_megalights_fntc"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_resolve_tiled_megalights_fntc"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            bind_group_layout,
            bin_pipeline,
            resolve_pipeline,
        }
    }

    /// Execute `cs_bin_10k_lights_8x8` followed by `cs_resolve_tiled_megalights_fntc` on GPU.
    pub fn bin_and_resolve(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &GpuTileLightUniforms,
        lights: &[GpuMegaLight],
        visbuf: &[GpuVisBufferPixel],
        fntc_mlp: &GpuFntcMlpBlock,
    ) -> Result<TiledMegaLightsOutput, NaniteBreakthroughError> {
        let width = uniforms.screen_dims[0];
        let height = uniforms.screen_dims[1];
        let tiles_x = uniforms.screen_dims[2];
        let tiles_y = uniforms.screen_dims[3];
        if width == 0 || height == 0 || tiles_x == 0 || tiles_y == 0 {
            return Err(NaniteBreakthroughError::InvalidInput(
                "screen and tile dimensions must be non-zero".to_string(),
            ));
        }
        let pixel_count = (width as usize) * (height as usize);
        if visbuf.len() < pixel_count {
            return Err(NaniteBreakthroughError::InvalidInput(format!(
                "visbuf len {} < pixel_count {pixel_count}",
                visbuf.len()
            )));
        }
        if lights.len() > MAX_MEGALIGHTS {
            return Err(NaniteBreakthroughError::InvalidInput(format!(
                "light count {} exceeds MAX_MEGALIGHTS {MAX_MEGALIGHTS}",
                lights.len()
            )));
        }

        let tile_total = (tiles_x as usize) * (tiles_y as usize);
        let dummy_light = [GpuMegaLight::default()];
        let light_slice = if lights.is_empty() {
            &dummy_light[..]
        } else {
            lights
        };

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tiled_megalights_u_buf"),
            contents: bytemuck::bytes_of(uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let lights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tiled_megalights_lights_buf"),
            contents: bytemuck::cast_slice(light_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let vis_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tiled_megalights_vis_buf"),
            contents: bytemuck::cast_slice(&visbuf[..pixel_count]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let fntc_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tiled_megalights_fntc_buf"),
            contents: bytemuck::bytes_of(fntc_mlp),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let counts_bytes = (tile_total * size_of::<u32>()) as u64;
        let indices_bytes = (tile_total * (MAX_LIGHTS_PER_TILE as usize) * size_of::<u32>()) as u64;
        let color_bytes = (pixel_count * size_of::<[f32; 4]>()) as u64;

        let counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tiled_megalights_counts_buf"),
            size: counts_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let indices_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tiled_megalights_indices_buf"),
            size: indices_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let color_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tiled_megalights_color_buf"),
            size: color_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let stg_counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tiled_megalights_stg_counts"),
            size: counts_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stg_color = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tiled_megalights_stg_color"),
            size: color_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tiled_megalights_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                bg_entry(0, &u_buf),
                bg_entry(1, &lights_buf),
                bg_entry(2, &vis_buf),
                bg_entry(3, &fntc_buf),
                bg_entry(4, &counts_buf),
                bg_entry(5, &indices_buf),
                bg_entry(6, &color_buf),
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tiled_megalights_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_bin_10k_lights_8x8_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.bin_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(tiles_x, tiles_y, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_resolve_tiled_megalights_fntc_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.resolve_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(tiles_x, tiles_y, 1);
        }
        encoder.copy_buffer_to_buffer(&counts_buf, 0, &stg_counts, 0, counts_bytes);
        encoder.copy_buffer_to_buffer(&color_buf, 0, &stg_color, 0, color_bytes);
        queue.submit(Some(encoder.finish()));

        let counts_raw = readback_bytes(device, &stg_counts)?;
        let color_raw = readback_bytes(device, &stg_color)?;

        let tile_light_counts: Vec<u32> = bytemuck::cast_slice(&counts_raw).to_vec();
        let resolved_pixels: Vec<[f32; 4]> = bytemuck::cast_slice(&color_raw).to_vec();
        Ok(TiledMegaLightsOutput {
            tile_light_counts,
            resolved_pixels,
        })
    }
}

// ============================================================================
// Breakthrough #3: Coupled Destruction + Flooding Water + VSM Invalidation
// ============================================================================

/// Receipt returned by [`CoupledDestructionWaterVsmStep::execute_blast_crater`].
#[derive(Clone, Debug)]
pub struct CoupledBlastCraterReceipt {
    /// Sparse SDF GPU carve stats (`cs_sparse_sdf_carve`).
    pub sdf_carve_stats: GpuSparseSdfCarveStats,
    /// Brick keys dirtied by the GPU SDF blast crater.
    pub dirty_brick_keys: Vec<[i32; 3]>,
    /// Destructible meshlet page-pool mutation receipt (`pcie_full_reuploads == 0`).
    pub meshlet_mutation: MutationReceipt,
    /// Fluid narrow-band reseeding stats inside the carved crater.
    pub water_reseed_stats: GpuReseedStats,
    /// Active flooding water particles spawned inside the carved crater.
    pub active_water_particles: usize,
    /// Number of VSM shadow pages invalidated for the blast AABB.
    pub vsm_pages_invalidated: usize,
    /// VSM dirty-page shadow cluster cull output (`cache_hit_ratio >= 0.80`).
    pub vsm_cull_output: VsmDirtyCullOutput,
}

/// Unified GPU coordinator for Breakthrough #3:
/// 1. GPU sparse SDF crater carving (`SparseSdfCarverGpu`),
/// 2. Incremental destructible meshlet brick page-swap (`DestructibleWorldMutator`),
/// 3. Narrow-band water reseeding flooding the carved crater (`HoudiniFluidUpgradePipelines`),
/// 4. Incremental VSM dirty-page shadow cluster culling (`VsmDirtyShadowClusterCuller`).
#[derive(Debug)]
pub struct CoupledDestructionWaterVsmStep {
    /// GPU sparse SDF carver (`cs_sparse_sdf_carve`).
    pub sdf_carver: SparseSdfCarverGpu,
    /// GPU Houdini-grade fluid narrow-band reseeder.
    pub fluid_pipelines: HoudiniFluidUpgradePipelines,
    /// GPU VSM dirty-page shadow cluster culler (`cs_cull_vsm_dirty_clusters`).
    pub vsm_culler: VsmDirtyShadowClusterCuller,
}

impl CoupledDestructionWaterVsmStep {
    /// Compile and initialize all three coupled GPU compute subsystems.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            sdf_carver: SparseSdfCarverGpu::new(device),
            fluid_pipelines: HoudiniFluidUpgradePipelines::new(device),
            vsm_culler: VsmDirtyShadowClusterCuller::new(device),
        }
    }

    /// Execute one coupled blast-crater step on live GPU:
    /// 1. Carve sphere crater into `sdf_tree` via `cs_sparse_sdf_carve`.
    /// 2. Extract updated surface quads for dirty bricks and mutate `mutator` (`apply_brick_deltas`).
    /// 3. Flood water into the newly carved crater below `water_level_y` via `run_reseed_narrow_band`.
    /// 4. Invalidate ONLY VSM pages overlapping the blast AABB and cull static city shadow clusters.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_blast_crater(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sdf_tree: &mut GpuSparseSdfTree,
        mutator: &mut DestructibleWorldMutator,
        vsm: &mut VsmPageCacheManager,
        city_bounds: &[GpuClusterBounds],
        city_instances: &[GpuClusterInstance],
        city_descs: &[GpuClusterDrawDesc],
        blast_center: Vec3,
        blast_radius: f32,
        water_level_y: f32,
    ) -> Result<CoupledBlastCraterReceipt, NaniteBreakthroughError> {
        // 1. Carve sparse SDF crater on GPU.
        sdf_tree.clear_dirty_flags();
        let carve_uniforms = GpuSparseSdfCarveUniforms::sphere(
            sdf_tree,
            SparseSdfCarveKind::SubtractSphere,
            blast_center.to_array(),
            blast_radius,
        );
        let sdf_carve_stats =
            self.sdf_carver
                .carve_on_gpu(device, queue, sdf_tree, &carve_uniforms)?;
        let dirty_brick_keys = sdf_tree.dirty_brick_keys();

        // 2. Build incremental mesh deltas for dirty bricks and swap meshlet pages.
        let brick_world_size = sdf_tree.brick_world_size();
        let deltas: Vec<DestructibleBrickInput> = dirty_brick_keys
            .iter()
            .map(|&bkey| {
                let origin = [
                    sdf_tree.root_origin_world[0] + (bkey[0] as f32) * brick_world_size,
                    sdf_tree.root_origin_world[1] + (bkey[1] as f32) * brick_world_size,
                    sdf_tree.root_origin_world[2] + (bkey[2] as f32) * brick_world_size,
                ];
                build_crater_brick_mesh(bkey, origin, brick_world_size, blast_center, blast_radius)
            })
            .collect();
        let meshlet_mutation = mutator.apply_brick_deltas(&deltas);

        // 3. Populate narrow-band water phi grid around the crater and reseed on GPU.
        let fluid_dims = [16u32, 16u32, 16u32];
        let fluid_extent = (blast_radius * 2.5).max(4.0);
        let fluid_voxel = fluid_extent / (fluid_dims[0] as f32);
        let fluid_origin = [
            blast_center.x - fluid_extent * 0.5,
            blast_center.y - fluid_extent * 0.5,
            blast_center.z - fluid_extent * 0.5,
        ];
        let fluid_cfg = NarrowBandReseedConfig {
            dims: fluid_dims,
            grid_origin: fluid_origin,
            voxel_size: fluid_voxel,
            narrow_band_width_cells: 2.5,
            min_particles_per_cell: 2,
            max_particles_per_cell: 4,
            frame_seed: 42,
            default_temp_k: 293.15,
        };
        let n_cells = fluid_cfg.cell_count();
        let mut phi_grid = vec![10.0f32; n_cells];
        for iz in 0..fluid_dims[2] {
            for iy in 0..fluid_dims[1] {
                for ix in 0..fluid_dims[0] {
                    let wx = fluid_origin[0] + (ix as f32 + 0.5) * fluid_voxel;
                    let wy = fluid_origin[1] + (iy as f32 + 0.5) * fluid_voxel;
                    let wz = fluid_origin[2] + (iz as f32 + 0.5) * fluid_voxel;
                    let wpos = Vec3::new(wx, wy, wz);
                    // Water fills the carved air region (sdf > 0) below `water_level_y`.
                    let terrain_sdf = sdf_tree.sample_sdf_world(wpos);
                    let water_surface_phi = wy - water_level_y;
                    let idx = ((iz * fluid_dims[1] + iy) * fluid_dims[0] + ix) as usize;
                    // Inside fluid when water_surface_phi < 0 AND terrain_sdf > 0.
                    phi_grid[idx] = water_surface_phi.max(-terrain_sdf);
                }
            }
        }
        let mac_vel_grid = vec![[0.0f32, -0.5, 0.0, 0.0]; n_cells];
        let initial_particles: Vec<GpuHoudiniParticle> =
            (0..2048).map(GpuHoudiniParticle::inactive).collect();
        let (water_reseed_stats, out_particles, _cell_types) =
            self.fluid_pipelines.run_reseed_narrow_band(
                device,
                queue,
                &fluid_cfg,
                &phi_grid,
                &mac_vel_grid,
                &initial_particles,
            )?;
        let active_water_particles = out_particles.iter().filter(|p| p.is_active()).count();

        // 4. Invalidate ONLY VSM pages overlapping the blast AABB and cull static city clusters.
        let r_pad = Vec3::splat(blast_radius.max(0.5));
        let vsm_pages_invalidated =
            vsm.invalidate_dynamic_caster_aabb(blast_center - r_pad, blast_center + r_pad);
        let vsm_cull_output = self.vsm_culler.cull_from_vsm_manager(
            device,
            queue,
            vsm,
            0,
            city_bounds,
            city_instances,
            city_descs,
            VSM_CULL_FLAG_ZERO_FIRST_INSTANCE,
        )?;

        Ok(CoupledBlastCraterReceipt {
            sdf_carve_stats,
            dirty_brick_keys,
            meshlet_mutation,
            water_reseed_stats,
            active_water_particles,
            vsm_pages_invalidated,
            vsm_cull_output,
        })
    }
}

fn build_crater_brick_mesh(
    brick_key: [i32; 3],
    origin: [f32; 3],
    brick_size: f32,
    blast_center: Vec3,
    blast_radius: f32,
) -> DestructibleBrickInput {
    let cx = origin[0] + brick_size * 0.5;
    let cy = origin[1] + brick_size * 0.5;
    let cz = origin[2] + brick_size * 0.5;
    let dir = Vec3::new(cx, cy, cz) - blast_center;
    let dist = dir.length().max(1e-4);
    let wall_y = if dist < blast_radius {
        blast_center.y
            - (blast_radius * blast_radius - dist * dist * 0.25)
                .max(0.0)
                .sqrt()
    } else {
        cy
    };

    let x0 = origin[0];
    let x1 = origin[0] + brick_size;
    let z0 = origin[2];
    let z1 = origin[2] + brick_size;
    let positions = vec![
        [x0, wall_y, z0],
        [x1, wall_y, z0],
        [x1, wall_y, z1],
        [x0, wall_y, z1],
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    DestructibleBrickInput::new(brick_key, positions, indices)
}

// ============================================================================
// Breakthrough #4: < 1 MB Infinite GPU-Driven Seed World Scatter
// ============================================================================

/// Compact 80-byte (`< 1 KB`) seed configuration for streaming a 100 km × 100 km world (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuSeedWorldConfig {
    /// `[world_seed, prototype_count, max_instances, dirty_epoch]`.
    pub seed_proto_max_epoch: [u32; 4],
    /// `[camera_x, camera_y, camera_z, streaming_radius_m]`.
    pub camera_and_radius: [f32; 4],
    /// `[cell_size_m, world_half_extent_m, density_threshold, min_scale]`.
    pub scatter_params: [f32; 4],
    /// `[max_scale, 0.0, 0.0, 0.0]`.
    pub scale_pad: [f32; 4],
    /// `[grid_origin_cell_x, grid_origin_cell_z, grid_dim_x, grid_dim_z]`.
    pub grid_window: [i32; 4],
}

impl GpuSeedWorldConfig {
    /// Build a `< 1 KB` streaming scatter config centered on `camera_pos`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn for_camera(
        world_seed: u32,
        prototype_count: u32,
        camera_pos: Vec3,
        streaming_radius_m: f32,
        cell_size_m: f32,
        world_half_extent_m: f32,
        density_threshold: f32,
        min_scale: f32,
        max_scale: f32,
        max_instances: u32,
        dirty_epoch: u32,
    ) -> Self {
        let cell = cell_size_m.max(0.5);
        let radius = streaming_radius_m.max(cell);
        let min_cx = ((camera_pos.x - radius) / cell).floor() as i32;
        let max_cx = ((camera_pos.x + radius) / cell).ceil() as i32;
        let min_cz = ((camera_pos.z - radius) / cell).floor() as i32;
        let max_cz = ((camera_pos.z + radius) / cell).ceil() as i32;
        let dim_x = (max_cx - min_cx + 1).max(1);
        let dim_z = (max_cz - min_cz + 1).max(1);

        Self {
            seed_proto_max_epoch: [
                world_seed,
                prototype_count.max(1),
                max_instances,
                dirty_epoch,
            ],
            camera_and_radius: [camera_pos.x, camera_pos.y, camera_pos.z, radius],
            scatter_params: [
                cell,
                world_half_extent_m.max(radius),
                density_threshold.clamp(0.0, 1.0),
                min_scale.max(0.05),
            ],
            scale_pad: [max_scale.max(min_scale.max(0.05)), 0.0, 0.0, 0.0],
            grid_window: [min_cx, min_cz, dim_x, dim_z],
        }
    }

    /// Total candidate cells in the active streaming window.
    #[inline]
    #[must_use]
    pub const fn candidate_cell_count(&self) -> u32 {
        (self.grid_window[2] as u32).saturating_mul(self.grid_window[3] as u32)
    }
}

/// 16-byte telemetry counters emitted by `cs_gpu_seed_world_scatter` (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuSeedScatterStats {
    /// Total candidate cells evaluated.
    pub cells_evaluated: u32,
    /// Number of [`GpuPackedInstance`]s emitted into the output buffer.
    pub emitted_count: u32,
    /// Number of candidate cells skipped due to streaming radius / world bounds / density.
    pub skipped_count: u32,
    /// Overflow count if `emitted_count > max_instances`.
    pub overflow_count: u32,
}

/// Output of [`SeedWorldScatterGpu::scatter_on_gpu`] and [`scatter_seed_world_cpu`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SeedWorldScatterOutput {
    /// Scatter telemetry counters.
    pub stats: GpuSeedScatterStats,
    /// Generated 64-byte [`GpuPackedInstance`] records.
    pub instances: Vec<GpuPackedInstance>,
}

#[inline]
const fn pcg_hash_u32(v: u32) -> u32 {
    let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28).wrapping_add(4))) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

#[inline]
const fn hash_cell_2d(cx: i32, cz: i32, seed: u32, salt: u32) -> u32 {
    let hx = (cx as u32).wrapping_mul(0x9E37_79B9);
    let hz = (cz as u32).wrapping_mul(0x85EB_CA6B);
    pcg_hash_u32(hx ^ hz ^ seed.wrapping_mul(0xC2B2_AE35) ^ salt)
}

#[inline]
fn u32_to_unit_f32(h: u32) -> f32 {
    ((h >> 8) as f32) * (1.0 / 16_777_216.0)
}

#[inline]
fn procedural_world_height(wx: f32, wz: f32, seed: u32) -> f32 {
    let phase = ((seed & 0xFF) as f32) * 0.031_25;
    2.5 * (wx * 0.015 + phase).sin() * (wz * 0.015 - phase).cos() + 0.75 * (wx * 0.05).cos()
}

/// Deterministic CPU reference matching `cs_gpu_seed_world_scatter`.
#[must_use]
pub fn scatter_seed_world_cpu(config: &GpuSeedWorldConfig) -> SeedWorldScatterOutput {
    let seed = config.seed_proto_max_epoch[0];
    let proto_count = config.seed_proto_max_epoch[1].max(1);
    let max_instances = config.seed_proto_max_epoch[2] as usize;
    let dirty_epoch = config.seed_proto_max_epoch[3];

    let cam_x = config.camera_and_radius[0];
    let cam_z = config.camera_and_radius[2];
    let radius = config.camera_and_radius[3];
    let radius_sq = radius * radius;

    let cell_size = config.scatter_params[0];
    let half_extent = config.scatter_params[1];
    let density_thresh = config.scatter_params[2];
    let min_scale = config.scatter_params[3];
    let max_scale = config.scale_pad[0];

    let min_cx = config.grid_window[0];
    let min_cz = config.grid_window[1];
    let dim_x = config.grid_window[2].max(0) as u32;
    let dim_z = config.grid_window[3].max(0) as u32;
    let total_cells = dim_x * dim_z;

    let mut stats = GpuSeedScatterStats::default();
    let mut instances = Vec::new();

    for cell_linear in 0..total_cells {
        stats.cells_evaluated += 1;
        let cx = min_cx + (cell_linear % dim_x) as i32;
        let cz = min_cz + (cell_linear / dim_x) as i32;

        let h0 = hash_cell_2d(cx, cz, seed, 1);
        let density = u32_to_unit_f32(h0);
        if density <= density_thresh {
            stats.skipped_count += 1;
            continue;
        }

        let h1 = hash_cell_2d(cx, cz, seed, 2);
        let h2 = hash_cell_2d(cx, cz, seed, 3);
        let wx = ((cx as f32) + u32_to_unit_f32(h1)) * cell_size;
        let wz = ((cz as f32) + u32_to_unit_f32(h2)) * cell_size;

        if wx.abs() > half_extent || wz.abs() > half_extent {
            stats.skipped_count += 1;
            continue;
        }

        let dx = wx - cam_x;
        let dz = wz - cam_z;
        if dx * dx + dz * dz > radius_sq {
            stats.skipped_count += 1;
            continue;
        }

        if instances.len() >= max_instances {
            stats.overflow_count += 1;
            continue;
        }

        let h3 = hash_cell_2d(cx, cz, seed, 4);
        let h4 = hash_cell_2d(cx, cz, seed, 5);
        let h5 = hash_cell_2d(cx, cz, seed, 6);

        let wy = procedural_world_height(wx, wz, seed);
        let yaw = u32_to_unit_f32(h3) * std::f32::consts::TAU;
        let scale = min_scale + (max_scale - min_scale) * u32_to_unit_f32(h4);
        let proto_id = h5 % proto_count;

        let c = yaw.cos() * scale;
        let s = yaw.sin() * scale;

        instances.push(GpuPackedInstance {
            row0: [c, 0.0, s, wx],
            row1: [0.0, scale, 0.0, wy],
            row2: [-s, 0.0, c, wz],
            meta: [proto_id, MATERIAL_OVERRIDE_NONE, 1, dirty_epoch],
        });
        stats.emitted_count += 1;
    }

    SeedWorldScatterOutput { stats, instances }
}

/// WGSL compute shader for Breakthrough #4 (`cs_gpu_seed_world_scatter`).
pub const GPU_SEED_WORLD_SCATTER_WGSL: &str = r#"
struct GpuSeedWorldConfig {
    seed_proto_max_epoch: vec4<u32>,
    camera_and_radius: vec4<f32>,
    scatter_params: vec4<f32>,
    scale_pad: vec4<f32>,
    grid_window: vec4<i32>,
};

struct GpuPackedInstance {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    meta_words: vec4<u32>,
};

struct GpuSeedScatterStats {
    cells_evaluated: atomic<u32>,
    emitted_count: atomic<u32>,
    skipped_count: atomic<u32>,
    overflow_count: atomic<u32>,
};

@group(0) @binding(0) var<uniform> u_seed: GpuSeedWorldConfig;
@group(0) @binding(1) var<storage, read_write> out_instances: array<GpuPackedInstance>;
@group(0) @binding(2) var<storage, read_write> stats: GpuSeedScatterStats;

fn pcg_hash_u32(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn hash_cell_2d(cx: i32, cz: i32, seed: u32, salt: u32) -> u32 {
    let hx = bitcast<u32>(cx) * 0x9E3779B9u;
    let hz = bitcast<u32>(cz) * 0x85EBCA6Bu;
    return pcg_hash_u32(hx ^ hz ^ (seed * 0xC2B2AE35u) ^ salt);
}

fn u32_to_unit_f32(h: u32) -> f32 {
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

fn procedural_world_height(wx: f32, wz: f32, seed: u32) -> f32 {
    let phase = f32(seed & 0xFFu) * 0.03125;
    return 2.5 * sin(wx * 0.015 + phase) * cos(wz * 0.015 - phase) + 0.75 * cos(wx * 0.05);
}

@compute @workgroup_size(64, 1, 1)
fn cs_gpu_seed_world_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dim_x = u32(max(u_seed.grid_window.z, 0));
    let dim_z = u32(max(u_seed.grid_window.w, 0));
    let total_cells = dim_x * dim_z;
    let cell_linear = gid.x;
    if (cell_linear >= total_cells) {
        return;
    }

    atomicAdd(&stats.cells_evaluated, 1u);

    let seed = u_seed.seed_proto_max_epoch.x;
    let proto_count = max(u_seed.seed_proto_max_epoch.y, 1u);
    let max_instances = u_seed.seed_proto_max_epoch.z;
    let dirty_epoch = u_seed.seed_proto_max_epoch.w;

    let min_cx = u_seed.grid_window.x;
    let min_cz = u_seed.grid_window.y;
    let cx = min_cx + i32(cell_linear % dim_x);
    let cz = min_cz + i32(cell_linear / dim_x);

    let h0 = hash_cell_2d(cx, cz, seed, 1u);
    let density = u32_to_unit_f32(h0);
    if (density <= u_seed.scatter_params.z) {
        atomicAdd(&stats.skipped_count, 1u);
        return;
    }

    let h1 = hash_cell_2d(cx, cz, seed, 2u);
    let h2 = hash_cell_2d(cx, cz, seed, 3u);
    let cell_size = u_seed.scatter_params.x;
    let wx = (f32(cx) + u32_to_unit_f32(h1)) * cell_size;
    let wz = (f32(cz) + u32_to_unit_f32(h2)) * cell_size;

    let half_extent = u_seed.scatter_params.y;
    if (abs(wx) > half_extent || abs(wz) > half_extent) {
        atomicAdd(&stats.skipped_count, 1u);
        return;
    }

    let dx = wx - u_seed.camera_and_radius.x;
    let dz = wz - u_seed.camera_and_radius.z;
    let radius = u_seed.camera_and_radius.w;
    if (dx * dx + dz * dz > radius * radius) {
        atomicAdd(&stats.skipped_count, 1u);
        return;
    }

    let slot = atomicAdd(&stats.emitted_count, 1u);
    if (slot >= max_instances) {
        atomicAdd(&stats.overflow_count, 1u);
        return;
    }

    let h3 = hash_cell_2d(cx, cz, seed, 4u);
    let h4 = hash_cell_2d(cx, cz, seed, 5u);
    let h5 = hash_cell_2d(cx, cz, seed, 6u);

    let wy = procedural_world_height(wx, wz, seed);
    let yaw = u32_to_unit_f32(h3) * 6.283185307;
    let min_scale = u_seed.scatter_params.w;
    let max_scale = u_seed.scale_pad.x;
    let scale = min_scale + (max_scale - min_scale) * u32_to_unit_f32(h4);
    let proto_id = h5 % proto_count;

    let c = cos(yaw) * scale;
    let s = sin(yaw) * scale;

    out_instances[slot] = GpuPackedInstance(
        vec4<f32>(c, 0.0, s, wx),
        vec4<f32>(0.0, scale, 0.0, wy),
        vec4<f32>(-s, 0.0, c, wz),
        vec4<u32>(proto_id, 0xFFFFFFFFu, 1u, dirty_epoch)
    );
}
"#;

/// Hardware `wgpu 30` compute pipeline for Breakthrough #4 (`cs_gpu_seed_world_scatter`).
#[derive(Debug)]
pub struct SeedWorldScatterGpu {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl SeedWorldScatterGpu {
    /// Compile [`GPU_SEED_WORLD_SCATTER_WGSL`] and create `cs_gpu_seed_world_scatter`.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_seed_world_scatter_wgsl"),
            source: wgpu::ShaderSource::Wgsl(GPU_SEED_WORLD_SCATTER_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_seed_world_scatter_bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_seed_world_scatter_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_gpu_seed_world_scatter"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_gpu_seed_world_scatter"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            bind_group_layout,
            pipeline,
        }
    }

    /// Dispatch `cs_gpu_seed_world_scatter` on GPU and read back compacted [`GpuPackedInstance`]s.
    pub fn scatter_on_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: &GpuSeedWorldConfig,
    ) -> Result<SeedWorldScatterOutput, NaniteBreakthroughError> {
        let total_cells = config.candidate_cell_count();
        let max_instances = config.seed_proto_max_epoch[2].max(1);
        if total_cells == 0 {
            return Ok(SeedWorldScatterOutput::default());
        }

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("seed_scatter_u_buf"),
            contents: bytemuck::bytes_of(config),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let inst_bytes = ((max_instances as usize) * size_of::<GpuPackedInstance>()) as u64;
        let stats_bytes = size_of::<GpuSeedScatterStats>() as u64;

        let inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("seed_scatter_inst_buf"),
            size: inst_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("seed_scatter_stats_buf"),
            contents: bytemuck::bytes_of(&GpuSeedScatterStats::default()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let stg_inst = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("seed_scatter_stg_inst"),
            size: inst_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stg_stats = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("seed_scatter_stg_stats"),
            size: stats_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("seed_scatter_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                bg_entry(0, &u_buf),
                bg_entry(1, &inst_buf),
                bg_entry(2, &stats_buf),
            ],
        });

        let wg_count = total_cells.div_ceil(SEED_SCATTER_WORKGROUP_SIZE);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("seed_scatter_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_gpu_seed_world_scatter_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_count, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&inst_buf, 0, &stg_inst, 0, inst_bytes);
        encoder.copy_buffer_to_buffer(&stats_buf, 0, &stg_stats, 0, stats_bytes);
        queue.submit(Some(encoder.finish()));

        let stats_raw = readback_bytes(device, &stg_stats)?;
        let mut stats: GpuSeedScatterStats = *bytemuck::from_bytes(&stats_raw);
        let emitted = stats.emitted_count.min(max_instances) as usize;
        stats.emitted_count = emitted as u32;

        let inst_raw = readback_bytes(device, &stg_inst)?;
        let all_instances: &[GpuPackedInstance] = bytemuck::cast_slice(&inst_raw);
        let instances = all_instances[..emitted].to_vec();

        Ok(SeedWorldScatterOutput { stats, instances })
    }
}

// ============================================================================
// Tests (Live Apple Metal GPU + CPU Parity)
// ============================================================================

#[cfg(test)]
mod tests {
    use std::mem::{align_of, size_of};

    use bevy_math::Mat4;

    use super::*;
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
            label: Some("nanite_breakthroughs_test_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
            trace: Default::default(),
            experimental_features: Default::default(),
        }))
        .ok()
    }

    #[test]
    fn gpu_struct_abi_sizes_and_alignment() {
        assert_eq!(size_of::<GpuMegaLight>(), 32);
        assert_eq!(align_of::<GpuMegaLight>(), 16);
        assert_eq!(size_of::<GpuVisBufferPixel>(), 48);
        assert_eq!(align_of::<GpuVisBufferPixel>(), 16);
        assert_eq!(size_of::<GpuFntcMlpBlock>(), 304);
        assert_eq!(align_of::<GpuFntcMlpBlock>(), 16);
        assert_eq!(size_of::<GpuTileLightUniforms>(), 48);
        assert_eq!(align_of::<GpuTileLightUniforms>(), 16);

        assert_eq!(size_of::<GpuSeedWorldConfig>(), 80);
        assert_eq!(align_of::<GpuSeedWorldConfig>(), 16);
        assert!(size_of::<GpuSeedWorldConfig>() < 1024);
        assert_eq!(size_of::<GpuSeedScatterStats>(), 16);
        assert_eq!(align_of::<GpuSeedScatterStats>(), 16);
    }

    #[test]
    fn breakthrough2_10k_tiled_megalights_fntc_live_metal_parity() {
        let Some((device, queue)) = request_hardware_device() else {
            eprintln!("skipping GPU test: no hardware wgpu adapter available");
            return;
        };

        let width = 32u32;
        let height = 32u32;
        let tiles_x = width.div_ceil(MEGALIGHT_TILE_SIZE);
        let tiles_y = height.div_ceil(MEGALIGHT_TILE_SIZE);

        // Build a 32x32 VisBuffer city street patch spanning [-32, +32]m.
        let mut visbuf = Vec::with_capacity((width * height) as usize);
        for py in 0..height {
            for px in 0..width {
                let wx = (px as f32 - 16.0) * 2.0;
                let wz = (py as f32 - 16.0) * 2.0;
                visbuf.push(GpuVisBufferPixel {
                    world_pos_valid: [wx, 0.0, wz, 1.0],
                    normal_metallic: [0.0, 1.0, 0.0, 0.25],
                    uv_mat_rough: [
                        (px as f32) / (width as f32),
                        (py as f32) / (height as f32),
                        0.5,
                        0.3,
                    ],
                });
            }
        }

        // Scatter 10,000 dynamic MegaLights across a 400m x 400m metropolis.
        let mut lights = Vec::with_capacity(10_000);
        for i in 0..10_000u32 {
            let gx = (i % 100) as f32;
            let gz = (i / 100) as f32;
            let wx = (gx - 50.0) * 4.0 + 0.5;
            let wz = (gz - 50.0) * 4.0 + 0.5;
            let r = 0.4 + 0.6 * ((i % 7) as f32 / 6.0);
            let g = 0.4 + 0.6 * (((i + 3) % 11) as f32 / 10.0);
            let b = 0.4 + 0.6 * (((i + 5) % 13) as f32 / 12.0);
            lights.push(GpuMegaLight {
                pos_radius: [wx, 2.2, wz, 4.0],
                color_intensity: [r, g, b, 3.0],
            });
        }

        let uniforms = GpuTileLightUniforms {
            screen_dims: [width, height, tiles_x, tiles_y],
            light_params: [lights.len() as u32, MAX_LIGHTS_PER_TILE, 0, 0],
            camera_pos_amb: [0.0, 12.0, -25.0, 0.05],
        };
        let fntc_mlp = GpuFntcMlpBlock::procedural_urban_material();

        let gpu = TiledMegaLightsGpu::new(&device);
        let gpu_out = gpu
            .bin_and_resolve(&device, &queue, &uniforms, &lights, &visbuf, &fntc_mlp)
            .expect("GPU 10k MegaLights bin + resolve should succeed");
        let cpu_out = bin_and_resolve_megalights_cpu(&uniforms, &lights, &visbuf, &fntc_mlp);

        assert_eq!(gpu_out.tile_light_counts, cpu_out.tile_light_counts);
        assert!(
            gpu_out
                .tile_light_counts
                .iter()
                .all(|&c| c > 0 && c <= MAX_LIGHTS_PER_TILE),
            "every 8x8 tile should bin a compact subset of the 10,000 lights"
        );

        let mut max_err = 0.0f32;
        for (g, c) in gpu_out
            .resolved_pixels
            .iter()
            .zip(cpu_out.resolved_pixels.iter())
        {
            for k in 0..4 {
                max_err = max_err.max((g[k] - c[k]).abs());
            }
        }
        assert!(
            max_err < 1e-3,
            "10k MegaLights GPU/CPU parity max_err={max_err} exceeded 1e-3"
        );
    }

    #[test]
    fn breakthrough3_coupled_destruction_water_vsm_live_metal() {
        let Some((device, queue)) = request_hardware_device() else {
            eprintln!("skipping GPU test: no hardware wgpu adapter available");
            return;
        };

        // 1. Build sparse SDF terrain (solid below y = 0.0).
        let mut sdf_tree = GpuSparseSdfTree::new([-16.0, -8.0, -16.0], [4, 2, 4], 1.0, 4.0);
        let allocated = sdf_tree.populate_from_analytical_sdf(|p| -p.y);
        assert!(allocated > 0);

        // 2. Build 128m x 128m static city VSM with 1,024 clean building clusters.
        let mut vsm = VsmPageCacheManager::new(2, 4.0, 32, 2048, Vec3::new(0.0, -1.0, 0.0));
        let mut receivers = Vec::with_capacity(32 * 32);
        for gy in -16..16 {
            for gx in -16..16 {
                receivers.push(Vec3::new(
                    (gx as f32 + 0.5) * 4.0,
                    0.0,
                    (gy as f32 + 0.5) * 4.0,
                ));
            }
        }
        let _ = vsm.mark_receiver_footprint(&receivers);
        let committed = vsm.commit_rendered_dirty_pages();
        assert!(committed >= 512);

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

        let mut mutator = DestructibleWorldMutator::new(1024);
        let step = CoupledDestructionWaterVsmStep::new(&device);

        // 3. Trigger a blast crater at (2.0, 0.0, 2.0) with radius 4.5m and water level -0.5m.
        let receipt = step
            .execute_blast_crater(
                &device,
                &queue,
                &mut sdf_tree,
                &mut mutator,
                &mut vsm,
                &bounds,
                &instances,
                &descs,
                Vec3::new(2.0, 0.0, 2.0),
                4.5,
                -0.5,
            )
            .expect("coupled blast crater step should succeed");

        assert!(
            !receipt.dirty_brick_keys.is_empty(),
            "GPU sparse SDF carve should dirty crater bricks"
        );
        assert_eq!(mutator.pcie_full_reuploads, 0);
        assert!(
            receipt.meshlet_mutation.triangles_updated > 0,
            "destructible meshlet page pool should update crater brick triangles"
        );
        assert!(
            receipt.active_water_particles > 0,
            "flooding water should spawn active particles inside the newly carved crater"
        );
        assert!(
            receipt.vsm_pages_invalidated > 0 && receipt.vsm_pages_invalidated <= 32,
            "only VSM pages overlapping the blast AABB should be invalidated, got {}",
            receipt.vsm_pages_invalidated
        );
        let hit_ratio = receipt.vsm_cull_output.stats.cache_hit_ratio();
        assert!(
            hit_ratio >= 0.80,
            "VSM dirty-page culler should skip >= 80% of static city clusters, got {hit_ratio:.3}"
        );
    }

    #[test]
    fn breakthrough4_gpu_seed_world_scatter_live_metal_parity() {
        let Some((device, queue)) = request_hardware_device() else {
            eprintln!("skipping GPU test: no hardware wgpu adapter available");
            return;
        };

        let gpu = SeedWorldScatterGpu::new(&device);

        // Camera 1 in a 100 km x 100 km world (world_half_extent = 50,000m).
        let cfg1 = GpuSeedWorldConfig::for_camera(
            0xDEADBEEF,
            16,
            Vec3::new(120.0, 10.0, -340.0),
            128.0,
            8.0,
            50_000.0,
            0.55,
            0.75,
            1.75,
            4096,
            1,
        );
        let gpu_out1 = gpu
            .scatter_on_gpu(&device, &queue, &cfg1)
            .expect("GPU seed world scatter should succeed");
        let cpu_out1 = scatter_seed_world_cpu(&cfg1);

        assert_eq!(gpu_out1.stats, cpu_out1.stats);
        assert!(gpu_out1.stats.emitted_count > 100);

        let mut g_sorted = gpu_out1.instances.clone();
        let mut c_sorted = cpu_out1.instances.clone();
        let key = |inst: &GpuPackedInstance| (inst.row0[3].to_bits(), inst.row2[3].to_bits());
        g_sorted.sort_by_key(key);
        c_sorted.sort_by_key(key);
        assert_eq!(g_sorted.len(), c_sorted.len());
        for (g, c) in g_sorted.iter().zip(c_sorted.iter()) {
            for k in 0..4 {
                assert!((g.row0[k] - c.row0[k]).abs() < 1e-4);
                assert!((g.row1[k] - c.row1[k]).abs() < 1e-4);
                assert!((g.row2[k] - c.row2[k]).abs() < 1e-4);
            }
            assert_eq!(g.meta, c.meta);
        }

        // Camera 2 shifts 25 km across the 100 km x 100 km world from the exact same < 1 KB seed.
        let cfg2 = GpuSeedWorldConfig::for_camera(
            0xDEADBEEF,
            16,
            Vec3::new(25_120.0, 10.0, 14_660.0),
            128.0,
            8.0,
            50_000.0,
            0.55,
            0.75,
            1.75,
            4096,
            2,
        );
        let gpu_out2 = gpu
            .scatter_on_gpu(&device, &queue, &cfg2)
            .expect("GPU seed world scatter at 25 km offset should succeed");
        let cpu_out2 = scatter_seed_world_cpu(&cfg2);
        assert_eq!(gpu_out2.stats, cpu_out2.stats);
        assert!(gpu_out2.stats.emitted_count > 100);
        assert_ne!(gpu_out1.instances[0].row0[3], gpu_out2.instances[0].row0[3]);
    }
}
