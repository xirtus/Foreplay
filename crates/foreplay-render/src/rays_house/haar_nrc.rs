// SPDX-License-Identifier: MPL-2.0
//! `Haar-NRC` — Online Neural Radiance Cache + `PathSpaceFilter` (`wgpu 30`, zero `unsafe`).
//!
//! ## Architecture
//! 1. **Multi-Resolution World-Space Spatial Hash (`ShRadianceHashGrid`)**:
//!    4-level hierarchical hash cascade (`[0.25, 0.75, 2.25, 6.75]` m) storing [`ShRadianceCellGpu`]
//!    entries updated online from sparse 1-spp ReSTIR PT path tails.
//! 2. **Workgroup-Resident `16 -> 32 -> 32 -> 3` FP16 Micro-MLP (`WGSL_HAAR_NRC_TRAIN_COMPUTE`)**:
//!    Trained **online every frame on the GPU** via backpropagation + relative L2 loss + SGD/EMA
//!    directly inside `var<workgroup>` (`13.3 KiB <= 16 KiB` limit), with weights packed in `f16x2`.
//! 3. **`PathSpaceFilter` + `WaveletShCoeff16` + `PenumbraHologramSolver` Cold-Region Fallback**:
//!    Unseen/cold regions smoothly fall back to sparse 3D Haar-SH (`WaveletShCoeff16` / `eval_haar_1d`)
//!    and Sannikov dyadic radiance cascades (`PenumbraHologramSolver`), blending smoothly to
//!    high-frequency `Haar-NRC` predictions as online path samples accumulate.

use std::time::Instant;

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::WgpuRenderDevice;
use crate::arbor_nanite_gpu::{
    ShRadianceCellGpu, ShRadianceHashGrid, f16_bits_to_f32, f32_to_f16_bits, pack_f16x2,
    unpack_f16x2,
};
use crate::gen2_moonshots::{
    HolographicCascadeConfig, PenumbraHologramResult, PenumbraHologramSolver, SdfOccluderEmitter,
};
use crate::neural_wavelet_gi::{ShL1Probe, SparseWaveletGiVolume, WaveletShCoeff16};

/// MLP layer dimensions (`16 -> 32 -> 32 -> 3`).
pub const NRC_INPUT_DIM: usize = 16;
pub const NRC_H1_DIM: usize = 32;
pub const NRC_H2_DIM: usize = 32;
pub const NRC_OUT_DIM: usize = 3;

pub const NRC_W1_OFFSET: usize = 0;
pub const NRC_B1_OFFSET: usize = NRC_W1_OFFSET + NRC_INPUT_DIM * NRC_H1_DIM; // 512
pub const NRC_W2_OFFSET: usize = NRC_B1_OFFSET + NRC_H1_DIM; // 544
pub const NRC_B2_OFFSET: usize = NRC_W2_OFFSET + NRC_H1_DIM * NRC_H2_DIM; // 1568
pub const NRC_W3_OFFSET: usize = NRC_B2_OFFSET + NRC_H2_DIM; // 1600
pub const NRC_B3_OFFSET: usize = NRC_W3_OFFSET + NRC_H2_DIM * NRC_OUT_DIM; // 1696
pub const NRC_TOTAL_PARAMS: usize = NRC_B3_OFFSET + NRC_OUT_DIM; // 1699
/// Packed `f16x2` (`u32`) words required for `1,699` parameters (`850 * 4 = 3,400 B`).
pub const NRC_PACKED_FP16_WORDS: usize = NRC_TOTAL_PARAMS.div_ceil(2);

/// Multi-resolution spatial hash level count (`4` levels).
pub const NRC_HASH_LEVELS: usize = 4;
/// Hash capacity per cascade level (power of two).
pub const NRC_LEVEL_CAPACITY: usize = 4096;
/// Multi-resolution world-space cell sizes (meters).
pub const NRC_LEVEL_CELL_SIZES_M: [f32; NRC_HASH_LEVELS] = [0.25, 0.75, 2.25, 6.75];

/// Sparse 1-spp ReSTIR PT path-tail training sample (`48 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct NrcTrainingSample {
    /// `xyz` = world position of path vertex, `w` = sample confidence/weight.
    pub pos_weight: [f32; 4],
    /// `xyz` = shading normal, `w` = surface roughness `[0.02, 1.0]`.
    pub normal_roughness: [f32; 4],
    /// `rgb` = linear HDR target suffix radiance, `a` = sky/fallback flag.
    pub target_radiance: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<NrcTrainingSample>() == 48);

/// Query vertex for `Haar-NRC` + `PathSpaceFilter` inference (`32 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct NrcQueryVertex {
    /// `xyz` = world position, `w` = linear hit depth (`< 0.0` on miss).
    pub pos_depth: [f32; 4],
    /// `xyz` = shading normal, `w` = roughness.
    pub normal_roughness: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<NrcQueryVertex>() == 32);

/// 64-byte uniform buffer for `Haar-NRC` online training & inference.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct HaarNrcUniforms {
    /// `x` = sample_count (train) or query_count (infer), `y` = level_capacity, `z` = wavelet_coeff_count, `w` = frame_index
    pub counts: [u32; 4],
    /// `x` = learning_rate, `y` = ema_alpha, `z` = cold_confidence_samples, `w` = l2_reg
    pub train_params: [f32; 4],
    /// `xyz` = wavelet world_min, `w` = wavelet_nx
    pub wavelet_min_nx: [f32; 4],
    /// `xyz` = wavelet inv_extent, `w` = wavelet_ny_nz packed
    pub wavelet_inv_ext: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<HaarNrcUniforms>() == 64);

/// Multi-resolution spatial hash grid built atop [`ShRadianceHashGrid`].
#[derive(Clone, Debug)]
pub struct MultiResRadianceHash {
    pub levels: Vec<ShRadianceHashGrid>,
}

impl Default for MultiResRadianceHash {
    fn default() -> Self {
        Self::new(NRC_LEVEL_CAPACITY)
    }
}

impl MultiResRadianceHash {
    #[must_use]
    pub fn new(capacity_per_level: usize) -> Self {
        let cap = capacity_per_level.max(64).next_power_of_two();
        let levels = NRC_LEVEL_CELL_SIZES_M
            .iter()
            .map(|&s| ShRadianceHashGrid::new(s, cap))
            .collect();
        Self { levels }
    }

    /// Encode a world-space point + normal + roughness into a `16`-element MLP input vector,
    /// returning `(features, fine_level_age)`.
    #[must_use]
    pub fn encode_features(
        &self,
        pos: Vec3,
        normal: Vec3,
        roughness: f32,
    ) -> ([f32; NRC_INPUT_DIM], f32) {
        let mut feat = [0.0_f32; NRC_INPUT_DIM];
        let mut fine_age = 0.0_f32;
        for (lvl_i, grid) in self.levels.iter().enumerate().take(NRC_HASH_LEVELS) {
            let idx = grid.hash_world_pos(pos);
            let cell = grid.cells[idx];
            feat[lvl_i * 3] = cell.sh_dc_rgb_age[0];
            feat[lvl_i * 3 + 1] = cell.sh_dc_rgb_age[1];
            feat[lvl_i * 3 + 2] = cell.sh_dc_rgb_age[2];
            if lvl_i == 0 {
                fine_age += cell.sh_dc_rgb_age[3] * 0.6;
            } else if lvl_i == 1 {
                fine_age += cell.sh_dc_rgb_age[3] * 0.4;
            }
        }
        let n = normal.normalize_or_zero();
        feat[12] = n.x;
        feat[13] = n.y;
        feat[14] = n.z;
        feat[15] = roughness.clamp(0.02, 1.0);
        (feat, fine_age)
    }

    /// Flatten all 4 levels into one contiguous `Vec<ShRadianceCellGpu>` for GPU upload.
    #[must_use]
    pub fn flatten_cells(&self) -> Vec<ShRadianceCellGpu> {
        let mut out = Vec::with_capacity(self.levels.len() * self.levels[0].cells.len());
        for lvl in &self.levels {
            out.extend_from_slice(&lvl.cells);
        }
        out
    }

    /// Restore flattened GPU cells back into CPU multi-resolution tables.
    pub fn load_flattened(&mut self, flat: &[ShRadianceCellGpu]) {
        let cap = self.levels[0].cells.len();
        for (i, lvl) in self.levels.iter_mut().enumerate() {
            let start = i * cap;
            if start + cap <= flat.len() {
                lvl.cells.copy_from_slice(&flat[start..start + cap]);
            }
        }
    }

    /// Update all 4 spatial hash levels via surprise-accelerated EMA from a sparse path-tail sample.
    ///
    /// When `rel_residual = |tgt_luma - prev_luma| / (prev_luma + 0.05) > 0.6`, that cell's blend
    /// weight snaps to `1.0` so sudden indirect GI jumps converge in 1–2 frames instead of 9–16.
    pub fn deposit_sample(&mut self, pos: Vec3, normal: Vec3, rgb: Vec3, ema_alpha: f32) {
        let base_a = ema_alpha.clamp(0.02, 0.5);
        let n = normal.normalize_or_zero();
        let tgt_luma = 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
        for grid in &mut self.levels {
            let idx = grid.hash_world_pos(pos);
            let cell = &mut grid.cells[idx];
            let prev_luma = 0.2126 * cell.sh_dc_rgb_age[0]
                + 0.7152 * cell.sh_dc_rgb_age[1]
                + 0.0722 * cell.sh_dc_rgb_age[2];
            let rel_residual = (tgt_luma - prev_luma).abs() / (prev_luma + 0.05);
            let a = if rel_residual > 0.6 { 1.0 } else { base_a };
            cell.sh_dc_rgb_age[0] = cell.sh_dc_rgb_age[0] * (1.0 - a) + rgb.x * a;
            cell.sh_dc_rgb_age[1] = cell.sh_dc_rgb_age[1] * (1.0 - a) + rgb.y * a;
            cell.sh_dc_rgb_age[2] = cell.sh_dc_rgb_age[2] * (1.0 - a) + rgb.z * a;
            cell.sh_dc_rgb_age[3] = (cell.sh_dc_rgb_age[3] + 1.0).min(64.0);
            cell.sh_l1_x_y_z_lum[0] = cell.sh_l1_x_y_z_lum[0] * (1.0 - a) + n.x * tgt_luma * a;
            cell.sh_l1_x_y_z_lum[1] = cell.sh_l1_x_y_z_lum[1] * (1.0 - a) + n.y * tgt_luma * a;
            cell.sh_l1_x_y_z_lum[2] = cell.sh_l1_x_y_z_lum[2] * (1.0 - a) + n.z * tgt_luma * a;
            cell.sh_l1_x_y_z_lum[3] = cell.sh_l1_x_y_z_lum[3] * (1.0 - a) + tgt_luma * a;
        }
    }
}

/// `PathSpaceFilter` — Spatial-directional vertex filtering using [`ShRadianceHashGrid`]
/// with normal-cone gating (`dot(n_query, n_cell) > 0.7`).
#[derive(Clone, Debug)]
pub struct PathSpaceFilter {
    pub grid: ShRadianceHashGrid,
    pub normal_cone_cos: f32,
}

impl Default for PathSpaceFilter {
    fn default() -> Self {
        Self {
            grid: ShRadianceHashGrid::new(0.5, 2048),
            normal_cone_cos: 0.70,
        }
    }
}

impl PathSpaceFilter {
    /// Accumulate a filtered path vertex sample into the path-space hash cell.
    pub fn insert(&mut self, pos: Vec3, normal: Vec3, radiance: Vec3) {
        let idx = self.grid.hash_world_pos(pos);
        let cell = &mut self.grid.cells[idx];
        let count = cell.sh_dc_rgb_age[3] + 1.0;
        let alpha = (1.0 / count.min(32.0)).max(0.05);
        let n = normal.normalize_or_zero();
        cell.sh_dc_rgb_age[0] = cell.sh_dc_rgb_age[0] * (1.0 - alpha) + radiance.x * alpha;
        cell.sh_dc_rgb_age[1] = cell.sh_dc_rgb_age[1] * (1.0 - alpha) + radiance.y * alpha;
        cell.sh_dc_rgb_age[2] = cell.sh_dc_rgb_age[2] * (1.0 - alpha) + radiance.z * alpha;
        cell.sh_dc_rgb_age[3] = count.min(256.0);
        cell.sh_l1_x_y_z_lum[0] = cell.sh_l1_x_y_z_lum[0] * (1.0 - alpha) + n.x * alpha;
        cell.sh_l1_x_y_z_lum[1] = cell.sh_l1_x_y_z_lum[1] * (1.0 - alpha) + n.y * alpha;
        cell.sh_l1_x_y_z_lum[2] = cell.sh_l1_x_y_z_lum[2] * (1.0 - alpha) + n.z * alpha;
        cell.sh_l1_x_y_z_lum[3] = 0.2126 * cell.sh_dc_rgb_age[0]
            + 0.7152 * cell.sh_dc_rgb_age[1]
            + 0.0722 * cell.sh_dc_rgb_age[2];
    }

    /// Query path-space filtered radiance + sample confidence `[0, 1]` with normal-cone check.
    #[must_use]
    pub fn query(&self, pos: Vec3, normal: Vec3) -> (Vec3, f32) {
        let idx = self.grid.hash_world_pos(pos);
        let cell = self.grid.cells[idx];
        let count = cell.sh_dc_rgb_age[3];
        if count < 1.0 {
            return (Vec3::ZERO, 0.0);
        }
        let cell_n = Vec3::new(
            cell.sh_l1_x_y_z_lum[0],
            cell.sh_l1_x_y_z_lum[1],
            cell.sh_l1_x_y_z_lum[2],
        )
        .normalize_or_zero();
        if cell_n.length_squared() > 0.1
            && cell_n.dot(normal.normalize_or_zero()) < self.normal_cone_cos
        {
            return (Vec3::ZERO, 0.0);
        }
        let rad = Vec3::new(
            cell.sh_dc_rgb_age[0],
            cell.sh_dc_rgb_age[1],
            cell.sh_dc_rgb_age[2],
        )
        .max(Vec3::ZERO);
        (rad, (count / 8.0).clamp(0.0, 1.0))
    }
}

/// Pack `f32` MLP parameters into `u32` `f16x2` words.
#[must_use]
pub fn pack_mlp_fp16(params: &[f32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(params.len().div_ceil(2));
    let mut i = 0;
    while i < params.len() {
        let a = params[i];
        let b = params.get(i + 1).copied().unwrap_or(0.0);
        out.push(pack_f16x2(a, b));
        i += 2;
    }
    out
}

/// Unpack `u32` `f16x2` words back into `f32` MLP parameters.
#[must_use]
pub fn unpack_mlp_fp16(words: &[u32], len: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for &w in words {
        let [a, b] = unpack_f16x2(w);
        if out.len() < len {
            out.push(a);
        }
        if out.len() < len {
            out.push(b);
        }
    }
    out
}

/// Online `Haar-NRC` `16 -> 32 -> 32 -> 3` FP16 Micro-MLP WGSL training compute shader (`var<workgroup>`, SGD + EMA).
pub const WGSL_HAAR_NRC_TRAIN_COMPUTE: &str = r#"
struct HaarNrcUniforms {
    counts: vec4<u32>,
    train_params: vec4<f32>,
    wavelet_min_nx: vec4<f32>,
    wavelet_inv_ext: vec4<f32>,
};

struct NrcTrainingSample {
    pos_weight: vec4<f32>,
    normal_roughness: vec4<f32>,
    target_radiance: vec4<f32>,
};

struct ShRadianceCellGpu {
    sh_dc_rgb_age: vec4<f32>,
    sh_l1_x_y_z_lum: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: HaarNrcUniforms;
@group(0) @binding(1) var<storage, read> samples: array<NrcTrainingSample>;
@group(0) @binding(2) var<storage, read_write> hash_cells: array<ShRadianceCellGpu>;
@group(0) @binding(3) var<storage, read_write> weights_sgd_fp16: array<u32>;
@group(0) @binding(4) var<storage, read_write> weights_ema_fp16: array<u32>;

// 1699 * 4 B = 6,796 B each + 64 * 4 B (256 B) + 64 * 16 B (1,024 B) = 14,872 B <= 16,384 B workgroup limit
var<workgroup> wg_w: array<f32, 1699>;
var<workgroup> wg_grad_q16: array<atomic<i32>, 1699>;
var<workgroup> wg_cidx: array<u32, 64>;
var<workgroup> wg_tgt: array<vec4<f32>, 64>;

const W1_OFF: u32 = 0u;
const B1_OFF: u32 = 512u;
const W2_OFF: u32 = 544u;
const B2_OFF: u32 = 1568u;
const W3_OFF: u32 = 1600u;
const B3_OFF: u32 = 1696u;
const TOTAL_PARAMS: u32 = 1699u;
const LEAKY: f32 = 0.05;

fn hash_cell_idx(pos: vec3<f32>, cell_size: f32, lvl: u32, cap: u32) -> u32 {
    let ix = bitcast<u32>(i32(floor(pos.x / cell_size)));
    let iy = bitcast<u32>(i32(floor(pos.y / cell_size)));
    let iz = bitcast<u32>(i32(floor(pos.z / cell_size)));
    var h = ix * 73856093u ^ iy * 19349663u ^ iz * 83492791u;
    h = h ^ (h >> 16u);
    h = h * 0x7feb352du;
    h = h ^ (h >> 15u);
    return lvl * cap + (h & (cap - 1u));
}

fn read_w_fp16(idx: u32) -> f32 {
    let pair = unpack2x16float(weights_sgd_fp16[idx >> 1u]);
    return select(pair.x, pair.y, (idx & 1u) != 0u);
}

fn quantize_grad_i32(g: f32) -> i32 {
    return i32(clamp(g * 4096.0, -1.0e6, 1.0e6));
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    for (var i: u32 = tid; i < TOTAL_PARAMS; i = i + 64u) {
        wg_w[i] = read_w_fp16(i);
        atomicStore(&wg_grad_q16[i], 0);
    }
    workgroupBarrier();

    let sample_count = u.counts.x;
    let cap = max(u.counts.y, 64u);
    let ema_a = clamp(u.train_params.y, 0.01, 0.5);
    var cell_sizes = array<f32, 4>(0.25, 0.75, 2.25, 6.75);

    // Phase 1: Parallel 64-thread multi-resolution spatial hash update with
    // zero-race lowest-index cell ownership and surprise-accelerated per-cell EMA snapping.
    // All 64 threads load/hash strided batches (s = base + tid) in lockstep;
    // when multiple threads in a batch collide on the same cell, the lowest-index
    // owner applies their updates sequentially in deterministic sample order.
    let luma_w = vec3<f32>(0.2126, 0.7152, 0.0722);
    for (var base: u32 = 0u; base < sample_count; base = base + 64u) {
        let s = base + tid;
        var valid = false;
        var p = vec3<f32>(0.0);
        var tgt = vec3<f32>(0.0);
        if (s < sample_count) {
            let samp = samples[s];
            if (samp.pos_weight.w > 0.0) {
                valid = true;
                p = samp.pos_weight.xyz;
                tgt = clamp(samp.target_radiance.xyz, vec3<f32>(0.0), vec3<f32>(32.0));
            }
        }
        wg_tgt[tid] = vec4<f32>(tgt, select(0.0, 1.0, valid));
        for (var lvl: u32 = 0u; lvl < 4u; lvl = lvl + 1u) {
            let my_cidx = select(0xffffffffu, hash_cell_idx(p, cell_sizes[lvl], lvl, cap), valid);
            wg_cidx[tid] = my_cidx;
            workgroupBarrier();
            if (valid) {
                var is_owner = true;
                for (var k: u32 = 0u; k < tid; k = k + 1u) {
                    if (wg_cidx[k] == my_cidx) {
                        is_owner = false;
                        break;
                    }
                }
                if (is_owner) {
                    var prev = hash_cells[my_cidx].sh_dc_rgb_age;
                    for (var m: u32 = tid; m < 64u; m = m + 1u) {
                        if (wg_cidx[m] == my_cidx) {
                            let t_val = wg_tgt[m].xyz;
                            let t_luma = dot(t_val, luma_w);
                            let p_luma = dot(prev.xyz, luma_w);
                            let rel_residual = abs(t_luma - p_luma) / (p_luma + 0.05);
                            let cell_ema = select(ema_a, 1.0, rel_residual > 0.6);
                            let n_age = min(prev.w + 1.0, 64.0);
                            prev = vec4<f32>(mix(prev.xyz, t_val, cell_ema), n_age);
                        }
                    }
                    hash_cells[my_cidx].sh_dc_rgb_age = prev;
                }
            }
            workgroupBarrier();
        }
    }
    workgroupBarrier();

    // Phase 2: Online SGD backpropagation on 16 -> 32 -> 32 -> 3 micro-MLP
    for (var s: u32 = tid; s < sample_count; s = s + 64u) {
        let samp = samples[s];
        if (samp.pos_weight.w <= 0.0) {
            continue;
        }
        let p = samp.pos_weight.xyz;
        var x: array<f32, 16>;
        for (var lvl: u32 = 0u; lvl < 4u; lvl = lvl + 1u) {
            let cidx = hash_cell_idx(p, cell_sizes[lvl], lvl, cap);
            let dc = hash_cells[cidx].sh_dc_rgb_age.xyz;
            x[lvl * 3u] = dc.x;
            x[lvl * 3u + 1u] = dc.y;
            x[lvl * 3u + 2u] = dc.z;
        }
        let nn = normalize(samp.normal_roughness.xyz);
        x[12] = nn.x;
        x[13] = nn.y;
        x[14] = nn.z;
        x[15] = clamp(samp.normal_roughness.w, 0.02, 1.0);

        // Forward Layer 1 (16 -> 32)
        var h1: array<f32, 32>;
        var z1: array<f32, 32>;
        for (var j: u32 = 0u; j < 32u; j = j + 1u) {
            var acc = wg_w[B1_OFF + j];
            for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                acc = acc + x[i] * wg_w[W1_OFF + j * 16u + i];
            }
            z1[j] = acc;
            h1[j] = select(acc * LEAKY, acc, acc >= 0.0);
        }

        // Forward Layer 2 (32 -> 32)
        var h2: array<f32, 32>;
        var z2: array<f32, 32>;
        for (var j: u32 = 0u; j < 32u; j = j + 1u) {
            var acc = wg_w[B2_OFF + j];
            for (var i: u32 = 0u; i < 32u; i = i + 1u) {
                acc = acc + h1[i] * wg_w[W2_OFF + j * 32u + i];
            }
            z2[j] = acc;
            h2[j] = select(acc * LEAKY, acc, acc >= 0.0);
        }

        // Forward Layer 3 (32 -> 3)
        var out_y: vec3<f32>;
        for (var k: u32 = 0u; k < 3u; k = k + 1u) {
            var acc = wg_w[B3_OFF + k];
            for (var i: u32 = 0u; i < 32u; i = i + 1u) {
                acc = acc + h2[i] * wg_w[W3_OFF + k * 32u + i];
            }
            out_y[k] = max(acc, 0.0);
        }

        let tgt = clamp(samp.target_radiance.xyz, vec3<f32>(0.0), vec3<f32>(32.0));
        let denom = max(dot(out_y, out_y), 0.0) + 0.05;
        let d_out = clamp((out_y - tgt) * (2.0 / denom), vec3<f32>(-2.5), vec3<f32>(2.5));

        // Backprop Layer 3
        var d_h2: array<f32, 32>;
        for (var i: u32 = 0u; i < 32u; i = i + 1u) {
            d_h2[i] = 0.0;
        }
        for (var k: u32 = 0u; k < 3u; k = k + 1u) {
            let dk = d_out[k];
            atomicAdd(&wg_grad_q16[B3_OFF + k], quantize_grad_i32(dk));
            for (var i: u32 = 0u; i < 32u; i = i + 1u) {
                let wi = W3_OFF + k * 32u + i;
                atomicAdd(&wg_grad_q16[wi], quantize_grad_i32(dk * h2[i]));
                d_h2[i] = d_h2[i] + dk * wg_w[wi];
            }
        }

        // Backprop Layer 2
        var d_h1: array<f32, 32>;
        for (var i: u32 = 0u; i < 32u; i = i + 1u) {
            d_h1[i] = 0.0;
        }
        for (var j: u32 = 0u; j < 32u; j = j + 1u) {
            let dz2 = d_h2[j] * select(LEAKY, 1.0, z2[j] >= 0.0);
            atomicAdd(&wg_grad_q16[B2_OFF + j], quantize_grad_i32(dz2));
            for (var i: u32 = 0u; i < 32u; i = i + 1u) {
                let wi = W2_OFF + j * 32u + i;
                atomicAdd(&wg_grad_q16[wi], quantize_grad_i32(dz2 * h1[i]));
                d_h1[i] = d_h1[i] + dz2 * wg_w[wi];
            }
        }

        // Backprop Layer 1
        for (var j: u32 = 0u; j < 32u; j = j + 1u) {
            let dz1 = d_h1[j] * select(LEAKY, 1.0, z1[j] >= 0.0);
            atomicAdd(&wg_grad_q16[B1_OFF + j], quantize_grad_i32(dz1));
            for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                let wi = W1_OFF + j * 16u + i;
                atomicAdd(&wg_grad_q16[wi], quantize_grad_i32(dz1 * x[i]));
            }
        }
    }
    workgroupBarrier();

    // Phase 3: SGD step + EMA weight update packed into FP16 storage
    let lr = u.train_params.x / max(f32(sample_count), 1.0);
    let reg = u.train_params.w;
    for (var i: u32 = tid; i < TOTAL_PARAMS; i = i + 64u) {
        let g = f32(atomicLoad(&wg_grad_q16[i])) / 4096.0;
        let w_new = clamp(wg_w[i] - lr * (g + reg * wg_w[i]), -6.0, 6.0);
        wg_w[i] = w_new;
    }
    workgroupBarrier();

    // Pack pairs into f16x2 words cleanly (even indices write both lanes)
    for (var widx: u32 = tid; widx < 850u; widx = widx + 64u) {
        let i0 = widx * 2u;
        let i1 = i0 + 1u;
        let s0 = wg_w[i0];
        let s1 = select(0.0, wg_w[i1], i1 < TOTAL_PARAMS);
        weights_sgd_fp16[widx] = pack2x16float(vec2<f32>(s0, s1));

        let old_ema = unpack2x16float(weights_ema_fp16[widx]);
        let ema0 = mix(old_ema.x, s0, ema_a);
        let ema1 = mix(old_ema.y, s1, ema_a);
        weights_ema_fp16[widx] = pack2x16float(vec2<f32>(ema0, ema1));
    }
}
"#;

/// Workgroup-resident `Haar-NRC` `16 -> 32 -> 32 -> 3` Inference + `WaveletShCoeff16` Cold-Fallback Shader (`<= 5` storage bufs).
pub const WGSL_HAAR_NRC_INFER_COMPUTE: &str = r#"
struct HaarNrcUniforms {
    counts: vec4<u32>,
    train_params: vec4<f32>,
    wavelet_min_nx: vec4<f32>,
    wavelet_inv_ext: vec4<f32>,
};

struct NrcQueryVertex {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
};

struct ShRadianceCellGpu {
    sh_dc_rgb_age: vec4<f32>,
    sh_l1_x_y_z_lum: vec4<f32>,
};

struct WaveletShCoeff16 {
    packed_coord_band: u32,
    rgb_r: f32,
    rgb_g: f32,
    rgb_b: f32,
};

@group(0) @binding(0) var<uniform> u: HaarNrcUniforms;
@group(0) @binding(1) var<storage, read> queries: array<NrcQueryVertex>;
@group(0) @binding(2) var<storage, read> hash_cells: array<ShRadianceCellGpu>;
@group(0) @binding(3) var<storage, read> weights_ema_fp16: array<u32>;
@group(0) @binding(4) var<storage, read> wavelet_coeffs: array<WaveletShCoeff16>;
@group(0) @binding(5) var<storage, read_write> out_radiance: array<vec4<f32>>;

var<workgroup> wg_ema_w: array<f32, 1699>;

const W1_OFF: u32 = 0u;
const B1_OFF: u32 = 512u;
const W2_OFF: u32 = 544u;
const B2_OFF: u32 = 1568u;
const W3_OFF: u32 = 1600u;
const B3_OFF: u32 = 1696u;
const TOTAL_PARAMS: u32 = 1699u;
const LEAKY: f32 = 0.05;

fn hash_cell_idx(pos: vec3<f32>, cell_size: f32, lvl: u32, cap: u32) -> u32 {
    let ix = bitcast<u32>(i32(floor(pos.x / cell_size)));
    let iy = bitcast<u32>(i32(floor(pos.y / cell_size)));
    let iz = bitcast<u32>(i32(floor(pos.z / cell_size)));
    var h = ix * 73856093u ^ iy * 19349663u ^ iz * 83492791u;
    h = h ^ (h >> 16u);
    h = h * 0x7feb352du;
    h = h ^ (h >> 15u);
    return lvl * cap + (h & (cap - 1u));
}

fn eval_haar_1d_wgsl(k: u32, pos: u32, n: u32) -> f32 {
    if (k == 0u) {
        return 1.0 / sqrt(f32(n));
    }
    let s = 31u - countLeadingZeros(k);
    let level_start = 1u << s;
    let m = k - level_start;
    let span = n >> s;
    let half_span = span >> 1u;
    let x0 = m * span;
    if (pos < x0 || pos >= x0 + span) {
        return 0.0;
    }
    let inv_sqrt = 1.0 / sqrt(f32(span));
    return select(-inv_sqrt, inv_sqrt, pos < x0 + half_span);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    for (var i: u32 = tid; i < TOTAL_PARAMS; i = i + 64u) {
        let pair = unpack2x16float(weights_ema_fp16[i >> 1u]);
        wg_ema_w[i] = select(pair.x, pair.y, (i & 1u) != 0u);
    }
    workgroupBarrier();

    let wg_linear = wg_id.y * num_wg.x + wg_id.x;
    let idx = wg_linear * 64u + tid;
    if (idx >= u.counts.x) {
        return;
    }

    let q = queries[idx];
    if (q.pos_depth.w < 0.0) {
        out_radiance[idx] = vec4<f32>(0.0);
        return;
    }

    let cap = max(u.counts.y, 64u);
    var cell_sizes = array<f32, 4>(0.25, 0.75, 2.25, 6.75);
    var x: array<f32, 16>;
    var fine_age = 0.0;
    for (var lvl: u32 = 0u; lvl < 4u; lvl = lvl + 1u) {
        let cidx = hash_cell_idx(q.pos_depth.xyz, cell_sizes[lvl], lvl, cap);
        let cell = hash_cells[cidx].sh_dc_rgb_age;
        x[lvl * 3u] = cell.x;
        x[lvl * 3u + 1u] = cell.y;
        x[lvl * 3u + 2u] = cell.z;
        if (lvl == 0u) {
            fine_age = fine_age + cell.w * 0.6;
        } else if (lvl == 1u) {
            fine_age = fine_age + cell.w * 0.4;
        }
    }
    let nn = normalize(q.normal_roughness.xyz);
    x[12] = nn.x;
    x[13] = nn.y;
    x[14] = nn.z;
    x[15] = clamp(q.normal_roughness.w, 0.02, 1.0);

    var h1: array<f32, 32>;
    for (var j: u32 = 0u; j < 32u; j = j + 1u) {
        var acc = wg_ema_w[B1_OFF + j];
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            acc = acc + x[i] * wg_ema_w[W1_OFF + j * 16u + i];
        }
        h1[j] = select(acc * LEAKY, acc, acc >= 0.0);
    }

    var h2: array<f32, 32>;
    for (var j: u32 = 0u; j < 32u; j = j + 1u) {
        var acc = wg_ema_w[B2_OFF + j];
        for (var i: u32 = 0u; i < 32u; i = i + 1u) {
            acc = acc + h1[i] * wg_ema_w[W2_OFF + j * 32u + i];
        }
        h2[j] = select(acc * LEAKY, acc, acc >= 0.0);
    }

    var pred = vec3<f32>(0.0);
    for (var k: u32 = 0u; k < 3u; k = k + 1u) {
        var acc = wg_ema_w[B3_OFF + k];
        for (var i: u32 = 0u; i < 32u; i = i + 1u) {
            acc = acc + h2[i] * wg_ema_w[W3_OFF + k * 32u + i];
        }
        pred[k] = max(acc, 0.0);
    }

    // Cold/unseen fallback from sparse WaveletShCoeff16 L1 SH irradiance
    let nx = max(u32(u.wavelet_min_nx.w), 1u);
    let ny_nz = bitcast<u32>(u.wavelet_inv_ext.w);
    let ny = max(ny_nz & 0xFFFFu, 1u);
    let nz = max(ny_nz >> 16u, 1u);
    let uvw = clamp((q.pos_depth.xyz - u.wavelet_min_nx.xyz) * u.wavelet_inv_ext.xyz, vec3<f32>(0.0), vec3<f32>(0.99999));
    let gx = u32(uvw.x * f32(nx));
    let gy = u32(uvw.y * f32(ny));
    let gz = u32(uvw.z * f32(nz));

    var sh0 = vec3<f32>(0.0);
    var sh1_y = vec3<f32>(0.0);
    var sh1_z = vec3<f32>(0.0);
    var sh1_x = vec3<f32>(0.0);
    let c_count = min(u.counts.z, arrayLength(&wavelet_coeffs));
    for (var ci: u32 = 0u; ci < c_count; ci = ci + 1u) {
        let c = wavelet_coeffs[ci];
        let kx = c.packed_coord_band & 0xFFu;
        let ky = (c.packed_coord_band >> 8u) & 0xFFu;
        let kz = (c.packed_coord_band >> 16u) & 0xFFu;
        let band = (c.packed_coord_band >> 24u) & 0x3u;
        let w = eval_haar_1d_wgsl(kx, gx, nx) * eval_haar_1d_wgsl(ky, gy, ny) * eval_haar_1d_wgsl(kz, gz, nz);
        if (w != 0.0) {
            let rgb = vec3<f32>(c.rgb_r, c.rgb_g, c.rgb_b) * w;
            if (band == 0u) { sh0 = sh0 + rgb; }
            else if (band == 1u) { sh1_y = sh1_y + rgb; }
            else if (band == 2u) { sh1_z = sh1_z + rgb; }
            else { sh1_x = sh1_x + rgb; }
        }
    }
    let fallback = max(
        sh0 * 0.8862269 + (sh1_y * nn.y + sh1_z * nn.z + sh1_x * nn.x) * 1.0233267,
        vec3<f32>(0.0)
    );

    let confidence = clamp(fine_age / max(u.train_params.z, 1.0), 0.0, 1.0);
    let blended = mix(fallback, pred, confidence);
    out_radiance[idx] = vec4<f32>(blended, confidence);
}
"#;

/// Configuration for [`HaarNrcEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HaarNrcConfig {
    pub learning_rate: f32,
    pub ema_alpha: f32,
    pub cold_confidence_samples: f32,
    pub l2_reg: f32,
}

impl Default for HaarNrcConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.06,
            ema_alpha: 0.25,
            cold_confidence_samples: 8.0,
            l2_reg: 1e-4,
        }
    }
}

/// Telemetry from one online training + inference step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HaarNrcStepReceipt {
    pub frame_index: u32,
    pub samples_trained: usize,
    pub train_rmse: f32,
    pub hardware_gpu: bool,
    pub elapsed_ms: f64,
}

/// `Haar-NRC` Online Neural Radiance Cache + `PathSpaceFilter` + Wavelet/Penumbra Cold Fallback.
#[derive(Clone, Debug)]
pub struct HaarNrcEngine {
    pub config: HaarNrcConfig,
    pub frame_index: u32,
    pub hash_grid: MultiResRadianceHash,
    pub path_filter: PathSpaceFilter,
    pub weights_sgd: Vec<f32>,
    pub weights_ema: Vec<f32>,
    pub wavelet_fallback: SparseWaveletGiVolume,
    pub penumbra_fallback: PenumbraHologramResult,
}

impl HaarNrcEngine {
    /// Construct `HaarNrcEngine` with deterministic Xavier/Kaiming micro-MLP weights,
    /// multi-resolution `ShRadianceHashGrid`, `PathSpaceFilter`, sparse [`WaveletShCoeff16`]
    /// irradiance fallback, and [`PenumbraHologramSolver`] cascade fallback.
    #[must_use]
    pub fn new(
        config: HaarNrcConfig,
        wavelet_fallback: SparseWaveletGiVolume,
        penumbra_scene: &[SdfOccluderEmitter],
    ) -> Self {
        let mut weights_sgd = vec![0.0_f32; NRC_TOTAL_PARAMS];
        let mut rng = 0x9E37_79B9_u32;
        let mut next_u = || -> f32 {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((rng >> 8) as f32) / 16_777_216.0 * 2.0 - 1.0
        };
        for w in &mut weights_sgd[NRC_W1_OFFSET..NRC_B1_OFFSET] {
            *w = next_u() * (2.0 / NRC_INPUT_DIM as f32).sqrt() * 0.5;
        }
        for w in &mut weights_sgd[NRC_W2_OFFSET..NRC_B2_OFFSET] {
            *w = next_u() * (2.0 / NRC_H1_DIM as f32).sqrt() * 0.5;
        }
        for w in &mut weights_sgd[NRC_W3_OFFSET..NRC_B3_OFFSET] {
            *w = next_u() * (2.0 / NRC_H2_DIM as f32).sqrt() * 0.5;
        }
        // Small positive output bias so initial MLP predicts mild warm ambient
        for b in &mut weights_sgd[NRC_B3_OFFSET..NRC_TOTAL_PARAMS] {
            *b = 0.05;
        }
        let weights_ema = weights_sgd.clone();
        let penumbra_fallback = PenumbraHologramSolver::new(HolographicCascadeConfig::default())
            .solve_single_frame(penumbra_scene);

        Self {
            config,
            frame_index: 0,
            hash_grid: MultiResRadianceHash::new(NRC_LEVEL_CAPACITY),
            path_filter: PathSpaceFilter::default(),
            weights_sgd,
            weights_ema,
            wavelet_fallback,
            penumbra_fallback,
        }
    }

    /// Construct a default `HaarNrcEngine` with a smooth uniform `WaveletShCoeff16` ambient field.
    #[must_use]
    pub fn default_with_ambient(ambient_rgb: [f32; 3]) -> Self {
        let probe = ShL1Probe {
            bands: [ambient_rgb, [0.0; 3], [0.0; 3], [0.0; 3]],
        };
        let dense = vec![probe; 4 * 4 * 4];
        let wavelet = SparseWaveletGiVolume::encode_dense(
            &dense,
            [4, 4, 4],
            [-16.0, -4.0, -16.0],
            [16.0, 12.0, 16.0],
            32,
            1e-6,
        );
        Self::new(HaarNrcConfig::default(), wavelet, &[])
    }

    /// Evaluate smooth cold-region fallback combining `WaveletShCoeff16` (`eval_haar_1d`) and
    /// `PenumbraHologramSolver` irradiance.
    #[must_use]
    pub fn eval_cold_fallback(&self, world_pos: Vec3, normal: Vec3) -> Vec3 {
        let sh_probe = self.wavelet_fallback.sample_world(world_pos);
        let wavelet_rad = sh_probe.evaluate_irradiance(normal);
        let pen_rgb = self
            .penumbra_fallback
            .sample_irradiance_xz(world_pos.x, world_pos.z);
        let pen_rad = Vec3::from_array(pen_rgb);
        wavelet_rad * 0.7 + pen_rad * 0.3
    }

    /// Evaluate the `16 -> 32 -> 32 -> 3` micro-MLP on CPU (using `weights_ema`, quantized via FP16 parity).
    #[must_use]
    pub fn eval_mlp_cpu(&self, x: &[f32; NRC_INPUT_DIM]) -> Vec3 {
        let w = &self.weights_ema;
        let mut h1 = [0.0_f32; NRC_H1_DIM];
        for (j, slot) in h1.iter_mut().enumerate() {
            let mut acc = w[NRC_B1_OFFSET + j];
            for (i, &xi) in x.iter().enumerate() {
                acc += xi * w[NRC_W1_OFFSET + j * NRC_INPUT_DIM + i];
            }
            *slot = if acc >= 0.0 { acc } else { acc * 0.05 };
        }
        let mut h2 = [0.0_f32; NRC_H2_DIM];
        for (j, slot) in h2.iter_mut().enumerate() {
            let mut acc = w[NRC_B2_OFFSET + j];
            for (i, &hi) in h1.iter().enumerate() {
                acc += hi * w[NRC_W2_OFFSET + j * NRC_H1_DIM + i];
            }
            *slot = if acc >= 0.0 { acc } else { acc * 0.05 };
        }
        let mut out = [0.0_f32; NRC_OUT_DIM];
        for (k, slot) in out.iter_mut().enumerate() {
            let mut acc = w[NRC_B3_OFFSET + k];
            for (i, &hi) in h2.iter().enumerate() {
                acc += hi * w[NRC_W3_OFFSET + k * NRC_H2_DIM + i];
            }
            *slot = acc.max(0.0);
        }
        Vec3::from_array(out)
    }

    /// Query `Haar-NRC` + `PathSpaceFilter` + smooth cold fallback at a vertex `(pos, normal, roughness)`.
    #[must_use]
    pub fn query_radiance(&self, pos: Vec3, normal: Vec3, roughness: f32) -> (Vec3, f32) {
        let (x, total_age) = self.hash_grid.encode_features(pos, normal, roughness);
        let mlp_pred = self.eval_mlp_cpu(&x);
        let (psf_rad, psf_conf) = self.path_filter.query(pos, normal);
        let cold = self.eval_cold_fallback(pos, normal);

        let nrc_conf = (total_age / self.config.cold_confidence_samples.max(1.0)).clamp(0.0, 1.0);
        let combined_conf = (nrc_conf * 0.75 + psf_conf * 0.25).clamp(0.0, 1.0);
        let nrc_or_psf = mlp_pred.lerp(psf_rad, 0.2 * psf_conf);
        (cold.lerp(nrc_or_psf, combined_conf), combined_conf)
    }

    /// Compute current RMSE over a batch of sparse path-tail samples.
    #[must_use]
    pub fn compute_rmse(&self, samples: &[NrcTrainingSample]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let mut se = 0.0_f64;
        for s in samples {
            let pos = Vec3::from_slice(&s.pos_weight[..3]);
            let norm = Vec3::from_slice(&s.normal_roughness[..3]);
            let (pred, _) = self.query_radiance(pos, norm, s.normal_roughness[3]);
            let tgt = Vec3::from_slice(&s.target_radiance[..3]);
            let diff = pred - tgt;
            se += f64::from(diff.length_squared()) / 3.0;
        }
        (se / samples.len() as f64).sqrt() as f32
    }

    /// Train `Haar-NRC` online for one frame from sparse 1-spp ReSTIR PT path tails
    /// on the Metal/Vulkan/DX12 GPU via `WGSL_HAAR_NRC_TRAIN_COMPUTE` (or deterministic CPU fallback).
    pub fn train_online_frame(
        &mut self,
        device_wrap: &WgpuRenderDevice,
        samples: &[NrcTrainingSample],
    ) -> HaarNrcStepReceipt {
        let t0 = Instant::now();
        if samples.is_empty() {
            return HaarNrcStepReceipt {
                frame_index: self.frame_index,
                samples_trained: 0,
                train_rmse: 0.0,
                hardware_gpu: false,
                elapsed_ms: 0.0,
            };
        }

        // Keep PathSpaceFilter synchronized on CPU
        for s in samples {
            if s.pos_weight[3] > 0.0 {
                self.path_filter.insert(
                    Vec3::from_slice(&s.pos_weight[..3]),
                    Vec3::from_slice(&s.normal_roughness[..3]),
                    Vec3::from_slice(&s.target_radiance[..3]),
                );
            }
        }

        if let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue())
            && self.dispatch_wgpu_train(device, queue, samples)
        {
            let rmse = self.compute_rmse(samples);
            self.frame_index = self.frame_index.wrapping_add(1);
            return HaarNrcStepReceipt {
                frame_index: self.frame_index - 1,
                samples_trained: samples.len(),
                train_rmse: rmse,
                hardware_gpu: true,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }

        self.train_cpu_fallback(samples);
        let rmse = self.compute_rmse(samples);
        self.frame_index = self.frame_index.wrapping_add(1);
        HaarNrcStepReceipt {
            frame_index: self.frame_index - 1,
            samples_trained: samples.len(),
            train_rmse: rmse,
            hardware_gpu: false,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }

    fn build_uniforms(&self, count: u32) -> HaarNrcUniforms {
        let [nx, ny, nz] = self.wavelet_fallback.tile.grid_dims;
        let min = Vec3::from_array(self.wavelet_fallback.tile.world_min);
        let max = Vec3::from_array(self.wavelet_fallback.tile.world_max);
        let ext = (max - min).max(Vec3::splat(1e-4));
        let ny_nz = (ny & 0xFFFF) | ((nz & 0xFFFF) << 16);
        HaarNrcUniforms {
            counts: [
                count,
                NRC_LEVEL_CAPACITY as u32,
                self.wavelet_fallback.tile.coeffs.len() as u32,
                self.frame_index,
            ],
            train_params: [
                self.config.learning_rate,
                self.config.ema_alpha,
                self.config.cold_confidence_samples,
                self.config.l2_reg,
            ],
            wavelet_min_nx: [min.x, min.y, min.z, nx as f32],
            wavelet_inv_ext: [1.0 / ext.x, 1.0 / ext.y, 1.0 / ext.z, f32::from_bits(ny_nz)],
        }
    }

    fn dispatch_wgpu_train(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        samples: &[NrcTrainingSample],
    ) -> bool {
        let uniforms = self.build_uniforms(samples.len() as u32);
        let flat_cells = self.hash_grid.flatten_cells();
        let sgd_fp16 = pack_mlp_fp16(&self.weights_sgd);
        let ema_fp16 = pack_mlp_fp16(&self.weights_ema);

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nrc_train_u"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let samp_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nrc_samples"),
            contents: bytemuck::cast_slice(samples),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let cell_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nrc_hash_cells"),
            contents: bytemuck::cast_slice(&flat_cells),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let sgd_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nrc_w_sgd"),
            contents: bytemuck::cast_slice(&sgd_fp16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let ema_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nrc_w_ema"),
            contents: bytemuck::cast_slice(&ema_fp16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nrc_train_mod"),
            source: wgpu::ShaderSource::Wgsl(WGSL_HAAR_NRC_TRAIN_COMPUTE.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("nrc_train_pipe"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_nrc_train"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: samp_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cell_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: sgd_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ema_buf.as_entire_binding(),
                },
            ],
        });

        let cell_bytes = (flat_cells.len() * std::mem::size_of::<ShRadianceCellGpu>()) as u64;
        let w_bytes = (NRC_PACKED_FP16_WORDS * 4) as u64;
        let stg_cell = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stg_nrc_cells"),
            size: cell_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stg_sgd = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stg_nrc_sgd"),
            size: w_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stg_ema = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stg_nrc_ema"),
            size: w_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nrc_train_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nrc_train_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&cell_buf, 0, &stg_cell, 0, cell_bytes);
        enc.copy_buffer_to_buffer(&sgd_buf, 0, &stg_sgd, 0, w_bytes);
        enc.copy_buffer_to_buffer(&ema_buf, 0, &stg_ema, 0, w_bytes);
        queue.submit(Some(enc.finish()));

        let read_vec = |buf: &wgpu::Buffer| -> Option<Vec<u8>> {
            let s = buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            s.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv().ok()?.ok()?;
            let out = s.get_mapped_range().ok()?.to_vec();
            buf.unmap();
            Some(out)
        };

        let Some(c_bytes) = read_vec(&stg_cell) else {
            return false;
        };
        let Some(s_bytes) = read_vec(&stg_sgd) else {
            return false;
        };
        let Some(e_bytes) = read_vec(&stg_ema) else {
            return false;
        };

        self.hash_grid
            .load_flattened(bytemuck::cast_slice(&c_bytes));
        self.weights_sgd = unpack_mlp_fp16(bytemuck::cast_slice(&s_bytes), NRC_TOTAL_PARAMS);
        self.weights_ema = unpack_mlp_fp16(bytemuck::cast_slice(&e_bytes), NRC_TOTAL_PARAMS);
        true
    }

    /// Run `WGSL_HAAR_NRC_INFER_COMPUTE` on hardware GPU (or CPU parity fallback) for a batch of query vertices.
    #[must_use]
    pub fn infer_batch(
        &self,
        device_wrap: &WgpuRenderDevice,
        queries: &[NrcQueryVertex],
    ) -> Vec<[f32; 4]> {
        if queries.is_empty() {
            return Vec::new();
        }
        if let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue())
            && let Some(res) = self.dispatch_wgpu_infer(device, queue, queries)
        {
            return res;
        }
        queries
            .iter()
            .map(|q| {
                if q.pos_depth[3] < 0.0 {
                    [0.0; 4]
                } else {
                    let (rgb, conf) = self.query_radiance(
                        Vec3::from_slice(&q.pos_depth[..3]),
                        Vec3::from_slice(&q.normal_roughness[..3]),
                        q.normal_roughness[3],
                    );
                    [rgb.x, rgb.y, rgb.z, conf]
                }
            })
            .collect()
    }

    fn dispatch_wgpu_infer(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        queries: &[NrcQueryVertex],
    ) -> Option<Vec<[f32; 4]>> {
        let uniforms = self.build_uniforms(queries.len() as u32);
        let flat_cells = self.hash_grid.flatten_cells();
        let ema_fp16 = pack_mlp_fp16(&self.weights_ema);
        let dummy_coeff = [WaveletShCoeff16::default()];
        let coeffs = if self.wavelet_fallback.tile.coeffs.is_empty() {
            &dummy_coeff[..]
        } else {
            &self.wavelet_fallback.tile.coeffs[..]
        };

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nrc_inf_u"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let q_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nrc_inf_q"),
            contents: bytemuck::cast_slice(queries),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let cell_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nrc_inf_cells"),
            contents: bytemuck::cast_slice(&flat_cells),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ema_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nrc_inf_ema"),
            contents: bytemuck::cast_slice(&ema_fp16),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let wav_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nrc_inf_wav"),
            contents: bytemuck::cast_slice(coeffs),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_bytes = (queries.len() * 16) as u64;
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nrc_inf_out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stg_out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stg_nrc_inf"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nrc_inf_mod"),
            source: wgpu::ShaderSource::Wgsl(WGSL_HAAR_NRC_INFER_COMPUTE.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("nrc_inf_pipe"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_nrc_inf"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: q_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cell_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ema_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wav_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let total_wg = (queries.len() as u32).div_ceil(64);
        let gx = total_wg.min(256);
        let gy = total_wg.div_ceil(256);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nrc_inf_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nrc_inf_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &stg_out, 0, out_bytes);
        queue.submit(Some(enc.finish()));

        let s = stg_out.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        s.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok()?.ok()?;
        let bytes = s.get_mapped_range().ok()?.to_vec();
        stg_out.unmap();
        Some(bytemuck::cast_slice(&bytes).to_vec())
    }

    fn train_cpu_fallback(&mut self, samples: &[NrcTrainingSample]) {
        for s in samples {
            if s.pos_weight[3] > 0.0 {
                self.hash_grid.deposit_sample(
                    Vec3::from_slice(&s.pos_weight[..3]),
                    Vec3::from_slice(&s.normal_roughness[..3]),
                    Vec3::from_slice(&s.target_radiance[..3]),
                    self.config.ema_alpha,
                );
            }
        }
        let mut grads = vec![0.0_f32; NRC_TOTAL_PARAMS];
        for s in samples {
            if s.pos_weight[3] <= 0.0 {
                continue;
            }
            let pos = Vec3::from_slice(&s.pos_weight[..3]);
            let norm = Vec3::from_slice(&s.normal_roughness[..3]);
            let (x, _) = self
                .hash_grid
                .encode_features(pos, norm, s.normal_roughness[3]);
            let w = &self.weights_sgd;

            let mut z1 = [0.0_f32; NRC_H1_DIM];
            let mut h1 = [0.0_f32; NRC_H1_DIM];
            for j in 0..NRC_H1_DIM {
                let mut acc = w[NRC_B1_OFFSET + j];
                for i in 0..NRC_INPUT_DIM {
                    acc += x[i] * w[NRC_W1_OFFSET + j * NRC_INPUT_DIM + i];
                }
                z1[j] = acc;
                h1[j] = if acc >= 0.0 { acc } else { acc * 0.05 };
            }

            let mut z2 = [0.0_f32; NRC_H2_DIM];
            let mut h2 = [0.0_f32; NRC_H2_DIM];
            for j in 0..NRC_H2_DIM {
                let mut acc = w[NRC_B2_OFFSET + j];
                for i in 0..NRC_H1_DIM {
                    acc += h1[i] * w[NRC_W2_OFFSET + j * NRC_H1_DIM + i];
                }
                z2[j] = acc;
                h2[j] = if acc >= 0.0 { acc } else { acc * 0.05 };
            }

            let mut out = Vec3::ZERO;
            for k in 0..NRC_OUT_DIM {
                let mut acc = w[NRC_B3_OFFSET + k];
                for i in 0..NRC_H2_DIM {
                    acc += h2[i] * w[NRC_W3_OFFSET + k * NRC_H2_DIM + i];
                }
                out[k] = acc.max(0.0);
            }

            let tgt =
                Vec3::from_slice(&s.target_radiance[..3]).clamp(Vec3::ZERO, Vec3::splat(32.0));
            let denom = out.length_squared() + 0.05;
            let d_out = ((out - tgt) * (2.0 / denom)).clamp(Vec3::splat(-2.5), Vec3::splat(2.5));

            let mut d_h2 = [0.0_f32; NRC_H2_DIM];
            for k in 0..NRC_OUT_DIM {
                let dk = d_out[k];
                grads[NRC_B3_OFFSET + k] += dk;
                for i in 0..NRC_H2_DIM {
                    let wi = NRC_W3_OFFSET + k * NRC_H2_DIM + i;
                    grads[wi] += dk * h2[i];
                    d_h2[i] += dk * w[wi];
                }
            }

            let mut d_h1 = [0.0_f32; NRC_H1_DIM];
            for j in 0..NRC_H2_DIM {
                let dz2 = d_h2[j] * if z2[j] >= 0.0 { 1.0 } else { 0.05 };
                grads[NRC_B2_OFFSET + j] += dz2;
                for i in 0..NRC_H1_DIM {
                    let wi = NRC_W2_OFFSET + j * NRC_H1_DIM + i;
                    grads[wi] += dz2 * h1[i];
                    d_h1[i] += dz2 * w[wi];
                }
            }

            for j in 0..NRC_H1_DIM {
                let dz1 = d_h1[j] * if z1[j] >= 0.0 { 1.0 } else { 0.05 };
                grads[NRC_B1_OFFSET + j] += dz1;
                for i in 0..NRC_INPUT_DIM {
                    grads[NRC_W1_OFFSET + j * NRC_INPUT_DIM + i] += dz1 * x[i];
                }
            }
        }

        let lr = self.config.learning_rate / (samples.len().max(1) as f32);
        let ema_a = self.config.ema_alpha.clamp(0.01, 0.5);
        for i in 0..NRC_TOTAL_PARAMS {
            let w_next = (self.weights_sgd[i]
                - lr * (grads[i] + self.config.l2_reg * self.weights_sgd[i]))
                .clamp(-6.0, 6.0);
            let q16 = f16_bits_to_f32(f32_to_f16_bits(w_next));
            self.weights_sgd[i] = q16;
            self.weights_ema[i] = self.weights_ema[i] * (1.0 - ema_a) + q16 * ema_a;
        }
    }
}

/// Output of the Zero-Variance Control-Variate (ZVCV) residual estimator:
/// $\hat{L} = I_H + \frac{1}{N} \sum_{i=1}^{N} (L_i - H_i)$.
///
/// When the analytic/cached control variate $H$ (whose exact integral $I_H = \int H$ is known)
/// captures most of the Monte Carlo integrand $L$, the estimator remains mathematically
/// unbiased ($\mathbb{E}[\hat{L}] = \mathbb{E}[L]$) while collapsing variance to the residual
/// variance $\mathrm{Var}(L - H)$.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ZvcvEstimate {
    /// Raw Monte Carlo sample mean $\bar{L} = \frac{1}{N}\sum L_i$.
    pub raw_mc_mean: f32,
    /// Unbiased ZVCV estimate $\hat{L} = I_H + \frac{1}{N}\sum (L_i - H_i)$.
    pub zvcv_mean: f32,
    /// Mean residual $\frac{1}{N}\sum (L_i - H_i)$.
    pub residual_mean: f32,
    /// Sample variance of raw MC samples $L_i$ (Bessel-corrected for `N > 1`).
    pub raw_mc_variance: f32,
    /// Sample variance of residuals $(L_i - H_i)$ (Bessel-corrected for `N > 1`).
    pub zvcv_variance: f32,
    /// Ratio `raw_mc_variance / zvcv_variance` (`f32::INFINITY` if residual variance is 0 and raw > 0).
    pub variance_reduction_factor: f32,
    /// Number of paired samples evaluated (`mc_samples.len().min(control_samples.len())`).
    pub sample_count: usize,
}

/// Evaluate the mathematically unbiased Zero-Variance Control-Variate (ZVCV) residual estimator:
/// $$\hat{L} = I_H + \frac{1}{N} \sum_{i=1}^{N} (L_i - H_i)$$
///
/// Accumulates means and sample variances in `f64` for numerical stability. When `N == 0`,
/// returns `zvcv_mean = analytic_control_integral` and `variance_reduction_factor = 1.0`.
#[must_use]
pub fn eval_zvcv_residual_estimator(
    analytic_control_integral: f32,
    mc_samples: &[f32],
    control_samples: &[f32],
) -> ZvcvEstimate {
    let n = mc_samples.len().min(control_samples.len());
    if n == 0 {
        return ZvcvEstimate {
            zvcv_mean: analytic_control_integral,
            variance_reduction_factor: 1.0,
            ..Default::default()
        };
    }

    let n_f = n as f64;
    let mut sum_l = 0.0_f64;
    let mut sum_r = 0.0_f64;
    for i in 0..n {
        let l = f64::from(mc_samples[i]);
        let h = f64::from(control_samples[i]);
        sum_l += l;
        sum_r += l - h;
    }
    let mean_l = sum_l / n_f;
    let mean_r = sum_r / n_f;
    let zvcv_mean = f64::from(analytic_control_integral) + mean_r;

    let (raw_var, zvcv_var) = if n > 1 {
        let mut s2_l = 0.0_f64;
        let mut s2_r = 0.0_f64;
        for i in 0..n {
            let l = f64::from(mc_samples[i]);
            let r = l - f64::from(control_samples[i]);
            let dl = l - mean_l;
            let dr = r - mean_r;
            s2_l += dl * dl;
            s2_r += dr * dr;
        }
        let denom = (n - 1) as f64;
        (s2_l / denom, s2_r / denom)
    } else {
        (0.0, 0.0)
    };

    let variance_reduction_factor = if zvcv_var <= 0.0 {
        if raw_var > 0.0 { f64::INFINITY } else { 1.0 }
    } else {
        raw_var / zvcv_var
    };

    ZvcvEstimate {
        raw_mc_mean: mean_l as f32,
        zvcv_mean: zvcv_mean as f32,
        residual_mean: mean_r as f32,
        raw_mc_variance: raw_var as f32,
        zvcv_variance: zvcv_var as f32,
        variance_reduction_factor: variance_reduction_factor as f32,
        sample_count: n,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn haar_nrc_online_training_reduces_rmse() {
        let mut engine = HaarNrcEngine::default_with_ambient([0.15, 0.2, 0.28]);
        let dev = WgpuRenderDevice::new_or_fallback();

        // Cold/unseen query far from any training sample uses WaveletShCoeff16 + PenumbraHologram fallback
        let (cold_rad, cold_conf) = engine.query_radiance(Vec3::new(9.0, 1.0, 9.0), Vec3::Y, 0.6);
        assert_eq!(cold_conf, 0.0);
        assert!(
            cold_rad.length() > 0.05,
            "Cold unseen regions must use smooth Wavelet/Penumbra fallback: {cold_rad:?}"
        );

        // Generate sparse 1-spp ReSTIR PT path tails in a warm sunlit room region
        let samples: Vec<NrcTrainingSample> = (0..64)
            .map(|i| {
                let x = ((i % 8) as f32 - 3.5) * 0.4;
                let z = ((i / 8) as f32 - 3.5) * 0.4;
                NrcTrainingSample {
                    pos_weight: [x, 0.5, z, 1.0],
                    normal_roughness: [0.0, 1.0, 0.0, 0.55],
                    target_radiance: [1.4 + 0.1 * x.abs(), 0.9, 0.45, 1.0],
                }
            })
            .collect();

        let rmse_before = engine.compute_rmse(&samples);
        let mut last_receipt = None;
        for _ in 0..24 {
            last_receipt = Some(engine.train_online_frame(&dev, &samples));
        }
        let rmse_after = last_receipt.unwrap().train_rmse;
        assert!(
            rmse_after < rmse_before * 0.5,
            "Online Haar-NRC training must substantially reduce RMSE: before={rmse_before}, after={rmse_after}"
        );

        // Verify live GPU WGSL inference matches trained radiance and PathSpaceFilter
        let queries = vec![
            NrcQueryVertex {
                pos_depth: [0.0, 0.5, 0.0, 3.0],
                normal_roughness: [0.0, 1.0, 0.0, 0.55],
            },
            NrcQueryVertex {
                pos_depth: [9.0, 1.0, 9.0, 12.0], // unseen cold region
                normal_roughness: [0.0, 1.0, 0.0, 0.55],
            },
        ];
        let inf = engine.infer_batch(&dev, &queries);
        assert_eq!(inf.len(), 2);
        assert!(
            inf[0][3] > 0.8 && inf[0][0] > 0.9,
            "Trained region inference: {:?}",
            inf[0]
        );
        assert!(
            inf[1][3] < 0.05 && inf[1][2] > 0.05,
            "Unseen region smooth fallback: {:?}",
            inf[1]
        );
    }

    #[test]
    fn haar_nrc_surprise_ema_snaps_step_change_in_two_frames() {
        let mut engine = HaarNrcEngine::default_with_ambient([0.1, 0.1, 0.1]);
        let dev = WgpuRenderDevice::new_or_fallback();
        let pos = Vec3::new(1.0, 0.5, -1.0);
        let dark = NrcTrainingSample {
            pos_weight: [pos.x, pos.y, pos.z, 1.0],
            normal_roughness: [0.0, 1.0, 0.0, 0.6],
            target_radiance: [0.2, 0.2, 0.2, 1.0],
        };
        let bright = NrcTrainingSample {
            pos_weight: [pos.x, pos.y, pos.z, 1.0],
            normal_roughness: [0.0, 1.0, 0.0, 0.6],
            target_radiance: [4.0, 3.6, 3.2, 1.0],
        };

        // Prime cell at low steady state
        for _ in 0..4 {
            let _ = engine.train_online_frame(&dev, &[dark]);
        }
        // Sudden GI step change (> 0.6 rel_residual) must snap cell EMA in <= 2 frames
        let _ = engine.train_online_frame(&dev, &[bright]);
        let _ = engine.train_online_frame(&dev, &[bright]);

        for (lvl_i, grid) in engine.hash_grid.levels.iter().enumerate() {
            let idx = grid.hash_world_pos(pos);
            let dc = grid.cells[idx].sh_dc_rgb_age;
            assert!(
                (dc[0] - 4.0).abs() < 0.05 && (dc[1] - 3.6).abs() < 0.05,
                "Level {lvl_i} hash cell did not snap within 2 frames: {dc:?}"
            );
        }

        // Also verify small jitter stays on slow base ema_alpha (no spurious snap)
        let mut grid = MultiResRadianceHash::new(128);
        grid.deposit_sample(pos, Vec3::Y, Vec3::splat(1.0), 0.25);
        grid.deposit_sample(pos, Vec3::Y, Vec3::splat(1.2), 0.25);
        let idx = grid.levels[0].hash_world_pos(pos);
        let smoothed = grid.levels[0].cells[idx].sh_dc_rgb_age[0];
        assert!(
            (smoothed - 1.05).abs() < 1e-4,
            "Sub-threshold delta must use base EMA 0.25 (expected 1.05, got {smoothed})"
        );
    }

    #[test]
    fn zvcv_residual_estimator_collapses_variance_and_stays_unbiased() {
        // Control variate H(x) has known exact analytic integral I_H = 2.0,
        // and captures ~95% of the GI integrand L(x) = H(x) + b + eps(x), where b = 0.35
        // is a deterministic unmodeled indirect bounce and eps is small zero-mean residual noise.
        let n = 256usize;
        let analytic_control_integral = 2.0_f32;
        let true_residual_bias = 0.35_f32;
        let expected_true_integral = analytic_control_integral + true_residual_bias;

        let mut control_samples = Vec::with_capacity(n);
        let mut mc_samples = Vec::with_capacity(n);
        // Zero-mean paired symmetric oscillations so sample mean of H == I_H and sample mean of eps == 0.
        for i in 0..n {
            let phase = ((i as f32 + 0.5) / n as f32) * std::f32::consts::TAU;
            let h_dev = 1.4 * phase.sin() + 0.6 * (3.0 * phase).cos();
            let h_i = analytic_control_integral + h_dev;
            let eps_i = 0.08 * (5.0 * phase).sin();
            let l_i = h_i + true_residual_bias + eps_i;
            control_samples.push(h_i);
            mc_samples.push(l_i);
        }

        let est =
            eval_zvcv_residual_estimator(analytic_control_integral, &mc_samples, &control_samples);

        assert_eq!(est.sample_count, n);
        assert!(
            (est.zvcv_mean - expected_true_integral).abs() < 1e-5,
            "ZVCV estimate must be unbiased (expected {expected_true_integral}, got {})",
            est.zvcv_mean
        );
        assert!(
            (est.zvcv_mean - est.raw_mc_mean).abs() < 1e-5,
            "with exact control mean, ZVCV mean ({}) must match raw MC mean ({})",
            est.zvcv_mean,
            est.raw_mc_mean
        );
        assert!(
            (est.residual_mean - true_residual_bias).abs() < 1e-5,
            "residual mean must recover unmodeled bias (expected {true_residual_bias}, got {})",
            est.residual_mean
        );
        assert!(
            est.zvcv_variance < est.raw_mc_variance,
            "ZVCV variance ({}) must be strictly smaller than raw MC variance ({})",
            est.zvcv_variance,
            est.raw_mc_variance
        );
        assert!(
            est.variance_reduction_factor >= 5.0,
            "expected >= 5x variance reduction, got {:.2}x (raw_var={:.5}, zvcv_var={:.5})",
            est.variance_reduction_factor,
            est.raw_mc_variance,
            est.zvcv_variance
        );
    }
}
