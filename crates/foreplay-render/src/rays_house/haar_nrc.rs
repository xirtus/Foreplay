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
use crate::gpu_scratch::{ComputeBinding, create_compute_bgl};
use crate::neural_wavelet_gi::{ShL1Probe, SparseWaveletGiVolume, WaveletShCoeff16, eval_haar_1d};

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

/// Strict WebGPU `Limits::default()` storage-buffer counts (`<= 8` per shader stage).
pub const HAAR_NRC_TRAIN_STORAGE_BUFFERS: u32 = 5;
pub const HAAR_NRC_INFER_STORAGE_BUFFERS: u32 = 5;
const _: () = assert!(HAAR_NRC_TRAIN_STORAGE_BUFFERS <= 8);
const _: () = assert!(HAAR_NRC_INFER_STORAGE_BUFFERS <= 8);

/// Typed GPU synchronization and readback errors for `Haar-NRC` compute dispatches.
#[derive(Debug)]
pub enum HaarNrcGpuError {
    /// `device.poll(wgpu::PollType::wait_indefinitely())` returned an error.
    DevicePoll(wgpu::PollError),
    /// `BufferSlice::map_async` failed.
    MapAsync(wgpu::BufferAsyncError),
    /// The internal `map_async` completion channel closed before delivering a result.
    ChannelClosed,
    /// `BufferSlice::get_mapped_range` failed after mapping completed.
    MappedRange(wgpu::MapRangeError),
    /// Mapped buffer size did not match expected element count.
    InvalidReadbackLayout,
}

impl std::fmt::Display for HaarNrcGpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DevicePoll(err) => write!(f, "haar_nrc device poll failed: {err}"),
            Self::MapAsync(err) => write!(f, "haar_nrc map_async failed: {err}"),
            Self::ChannelClosed => f.write_str("haar_nrc map_async completion channel closed"),
            Self::MappedRange(err) => write!(f, "haar_nrc get_mapped_range failed: {err}"),
            Self::InvalidReadbackLayout => f.write_str("haar_nrc readback buffer layout mismatch"),
        }
    }
}

impl std::error::Error for HaarNrcGpuError {}

/// Complete a `map_async` read with a wgpu-30 Idle-safe unmap guard:
/// skips `unmap()` when `recv_res` is `Ok(Err(_))` or `Err(_)` (already `Idle` in wgpu 30),
/// and always calls `unmap()` on `DevicePoll` error or after `Ok(Ok(()))`.
fn complete_mapped_read<T, M>(
    poll_res: Result<wgpu::PollStatus, wgpu::PollError>,
    recv_res: Result<Result<(), wgpu::BufferAsyncError>, std::sync::mpsc::RecvError>,
    get_range: impl FnOnce() -> Result<M, wgpu::MapRangeError>,
    read_fn: impl FnOnce(&M) -> Result<T, HaarNrcGpuError>,
    unmap: impl FnOnce(),
) -> Result<T, HaarNrcGpuError> {
    if let Err(err) = poll_res {
        unmap();
        return Err(HaarNrcGpuError::DevicePoll(err));
    }
    match recv_res {
        Ok(Ok(())) => {}
        Ok(Err(err)) => return Err(HaarNrcGpuError::MapAsync(err)),
        Err(_) => return Err(HaarNrcGpuError::ChannelClosed),
    }
    let result = match get_range() {
        Ok(data) => read_fn(&data),
        Err(err) => Err(HaarNrcGpuError::MappedRange(err)),
    };
    unmap();
    result
}

fn map_buffer_read_pod_checked<T: Pod>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    expected_len: usize,
) -> Result<Vec<T>, HaarNrcGpuError> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let poll_res = device.poll(wgpu::PollType::wait_indefinitely());
    let recv_res = if poll_res.is_ok() {
        rx.recv()
    } else {
        rx.try_recv().map_err(|_| std::sync::mpsc::RecvError)
    };
    let expected_bytes = expected_len * std::mem::size_of::<T>();
    complete_mapped_read(
        poll_res,
        recv_res,
        || slice.get_mapped_range(),
        |view| {
            if view.len() < expected_bytes {
                return Err(HaarNrcGpuError::InvalidReadbackLayout);
            }
            let mut out = vec![T::zeroed(); expected_len];
            bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(&view[..expected_bytes]);
            Ok(out)
        },
        || buffer.unmap(),
    )
}

#[inline]
fn sanitize_finite_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn sanitize_nonneg_f32(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    Vec3::new(
        sanitize_finite_f32(v.x),
        sanitize_finite_f32(v.y),
        sanitize_finite_f32(v.z),
    )
}

#[inline]
fn sanitize_nonneg_vec3(v: Vec3) -> Vec3 {
    Vec3::new(
        sanitize_nonneg_f32(v.x),
        sanitize_nonneg_f32(v.y),
        sanitize_nonneg_f32(v.z),
    )
}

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
        let safe_pos = sanitize_vec3(pos);
        for (lvl_i, grid) in self.levels.iter().enumerate().take(NRC_HASH_LEVELS) {
            let idx = grid.hash_world_pos(safe_pos);
            let cell = grid.cells[idx];
            feat[lvl_i * 3] = sanitize_nonneg_f32(cell.sh_dc_rgb_age[0]);
            feat[lvl_i * 3 + 1] = sanitize_nonneg_f32(cell.sh_dc_rgb_age[1]);
            feat[lvl_i * 3 + 2] = sanitize_nonneg_f32(cell.sh_dc_rgb_age[2]);
            let age = sanitize_nonneg_f32(cell.sh_dc_rgb_age[3]);
            if lvl_i == 0 {
                fine_age += age * 0.6;
            } else if lvl_i == 1 {
                fine_age += age * 0.4;
            }
        }
        let n_clean = sanitize_vec3(normal);
        let n = if n_clean.length_squared() > 1e-12 {
            n_clean.normalize()
        } else {
            Vec3::Y
        };
        feat[12] = n.x;
        feat[13] = n.y;
        feat[14] = n.z;
        feat[15] = if roughness.is_finite() {
            roughness.clamp(0.02, 1.0)
        } else {
            0.5
        };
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

    /// Update all 4 spatial hash levels via EMA from a sparse path-tail sample.
    pub fn deposit_sample(&mut self, pos: Vec3, normal: Vec3, rgb: Vec3, ema_alpha: f32) {
        let a = ema_alpha.clamp(0.02, 0.5);
        let n = normal.normalize_or_zero();
        let luma = 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
        for grid in &mut self.levels {
            let idx = grid.hash_world_pos(pos);
            let cell = &mut grid.cells[idx];
            cell.sh_dc_rgb_age[0] = cell.sh_dc_rgb_age[0] * (1.0 - a) + rgb.x * a;
            cell.sh_dc_rgb_age[1] = cell.sh_dc_rgb_age[1] * (1.0 - a) + rgb.y * a;
            cell.sh_dc_rgb_age[2] = cell.sh_dc_rgb_age[2] * (1.0 - a) + rgb.z * a;
            cell.sh_dc_rgb_age[3] = (cell.sh_dc_rgb_age[3] + 1.0).min(64.0);
            cell.sh_l1_x_y_z_lum[0] = cell.sh_l1_x_y_z_lum[0] * (1.0 - a) + n.x * luma * a;
            cell.sh_l1_x_y_z_lum[1] = cell.sh_l1_x_y_z_lum[1] * (1.0 - a) + n.y * luma * a;
            cell.sh_l1_x_y_z_lum[2] = cell.sh_l1_x_y_z_lum[2] * (1.0 - a) + n.z * luma * a;
            cell.sh_l1_x_y_z_lum[3] = cell.sh_l1_x_y_z_lum[3] * (1.0 - a) + luma * a;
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

// 1699 * 4 B = 6,796 B each -> 13,592 B <= 16,384 B workgroup limit
var<workgroup> wg_w: array<f32, 1699>;
var<workgroup> wg_grad_q16: array<atomic<i32>, 1699>;

const W1_OFF: u32 = 0u;
const B1_OFF: u32 = 512u;
const W2_OFF: u32 = 544u;
const B2_OFF: u32 = 1568u;
const W3_OFF: u32 = 1600u;
const B3_OFF: u32 = 1696u;
const TOTAL_PARAMS: u32 = 1699u;
const LEAKY: f32 = 0.05;

fn nrc_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn nrc_is_finite_vec3(v: vec3<f32>) -> bool {
    return nrc_is_finite(v.x) && nrc_is_finite(v.y) && nrc_is_finite(v.z);
}

fn nrc_sanitize_nonneg(v: f32) -> f32 {
    return select(0.0, max(v, 0.0), nrc_is_finite(v));
}

fn nrc_sanitize_nonneg3(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        nrc_sanitize_nonneg(v.x),
        nrc_sanitize_nonneg(v.y),
        nrc_sanitize_nonneg(v.z),
    );
}

fn nrc_safe_normal(n_raw: vec3<f32>) -> vec3<f32> {
    if (!nrc_is_finite_vec3(n_raw)) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    let l2 = dot(n_raw, n_raw);
    return select(vec3<f32>(0.0, 1.0, 0.0), n_raw * inverseSqrt(l2), nrc_is_finite(l2) && l2 > 1e-12);
}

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

fn grad_to_q16(val: f32) -> i32 {
    // Clamp scaled fixed-point gradient terms before i32 conversion so extreme HDR spikes
    // cannot wrap signed accumulators (up to 32,767 saturated samples fit in i32).
    return i32(clamp(val * 4096.0, -65536.0, 65536.0));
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

    // Phase 1: Online SGD backpropagation on 16 -> 32 -> 32 -> 3 micro-MLP.
    // Reads frozen pre-frame hash_cells so the current target cannot leak into inputs.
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
        var z3: vec3<f32>;
        var out_y: vec3<f32>;
        for (var k: u32 = 0u; k < 3u; k = k + 1u) {
            var acc = wg_w[B3_OFF + k];
            for (var i: u32 = 0u; i < 32u; i = i + 1u) {
                acc = acc + h2[i] * wg_w[W3_OFF + k * 32u + i];
            }
            z3[k] = acc;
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
            let d_relu_out = select(LEAKY, 1.0, z3[k] >= 0.0);
            let dk = d_out[k] * d_relu_out;
            atomicAdd(&wg_grad_q16[B3_OFF + k], grad_to_q16(dk));
            for (var i: u32 = 0u; i < 32u; i = i + 1u) {
                let wi = W3_OFF + k * 32u + i;
                atomicAdd(&wg_grad_q16[wi], grad_to_q16(dk * h2[i]));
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
            atomicAdd(&wg_grad_q16[B2_OFF + j], grad_to_q16(dz2));
            for (var i: u32 = 0u; i < 32u; i = i + 1u) {
                let wi = W2_OFF + j * 32u + i;
                atomicAdd(&wg_grad_q16[wi], grad_to_q16(dz2 * h1[i]));
                d_h1[i] = d_h1[i] + dz2 * wg_w[wi];
            }
        }

        // Backprop Layer 1
        for (var j: u32 = 0u; j < 32u; j = j + 1u) {
            let dz1 = d_h1[j] * select(LEAKY, 1.0, z1[j] >= 0.0);
            atomicAdd(&wg_grad_q16[B1_OFF + j], grad_to_q16(dz1));
            for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                let wi = W1_OFF + j * 16u + i;
                atomicAdd(&wg_grad_q16[wi], grad_to_q16(dz1 * x[i]));
            }
        }
    }
    storageBarrier();
    workgroupBarrier();

    // Phase 2: Update multi-resolution spatial hash cells after backprop (no target leak).
    for (var s: u32 = tid; s < sample_count; s = s + 64u) {
        let samp = samples[s];
        if (samp.pos_weight.w > 0.0) {
            let p = samp.pos_weight.xyz;
            let tgt = clamp(samp.target_radiance.xyz, vec3<f32>(0.0), vec3<f32>(32.0));
            for (var lvl: u32 = 0u; lvl < 4u; lvl = lvl + 1u) {
                let cidx = hash_cell_idx(p, cell_sizes[lvl], lvl, cap);
                let prev = hash_cells[cidx].sh_dc_rgb_age;
                let n_age = min(prev.w + 1.0, 64.0);
                let mixed = mix(prev.xyz, tgt, ema_a);
                hash_cells[cidx].sh_dc_rgb_age = vec4<f32>(mixed, n_age);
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

/// Multi-workgroup, register-resident `Haar-NRC` `16 -> 32 -> 32 -> 3` FP16 Micro-MLP WGSL
/// online training compute module (3 entry points sharing 1 bind group layout, `5` storage buffers
/// `<= 8`, `13,596 B <= 16,384 B` SRAM, **zero** dynamic local arrays):
/// 1. `cs_grad_accum`: dispatched across `sample_count.div_ceil(64)` workgroups; reads frozen
///    pre-frame `hash_cells` (zero target leak), runs vec4-unrolled forward + backprop in
///    registers (`Vec16` / `Vec32` structs + 2 `u32` LeakyReLU masks), reduces inside
///    `wg_grad_q16`, and flushes once per parameter per workgroup to `global_grad_q16`.
/// 2. `cs_hash_update`: dispatched across `sample_count.div_ceil(64)` workgroups after
///    `cs_grad_accum`; deposits targets into 4-level spatial `hash_cells`.
/// 3. `cs_sgd_pack`: dispatched across `NRC_PACKED_FP16_WORDS.div_ceil(64)` workgroups (`14` WGs);
///    consumes & atomically resets `global_grad_q16` via `atomicExchange(..., 0)`, updates
///    `weights_sgd_fp16` and `weights_ema_fp16` in parallel.
pub const WGSL_HAAR_NRC_TRAIN_PARALLEL_COMPUTE: &str = r#"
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

struct Vec16 {
    v0: vec4<f32>,
    v1: vec4<f32>,
    v2: vec4<f32>,
    v3: vec4<f32>,
};

struct Vec32 {
    v0: vec4<f32>,
    v1: vec4<f32>,
    v2: vec4<f32>,
    v3: vec4<f32>,
    v4: vec4<f32>,
    v5: vec4<f32>,
    v6: vec4<f32>,
    v7: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: HaarNrcUniforms;
@group(0) @binding(1) var<storage, read> samples: array<NrcTrainingSample>;
@group(0) @binding(2) var<storage, read_write> hash_cells: array<ShRadianceCellGpu>;
@group(0) @binding(3) var<storage, read_write> weights_sgd_fp16: array<u32>;
@group(0) @binding(4) var<storage, read_write> weights_ema_fp16: array<u32>;
@group(0) @binding(5) var<storage, read_write> global_grad_q16: array<atomic<i32>>;

// 425 * 16 B (6,800 B) + 1699 * 4 B (6,796 B) = 13,596 B <= 16,384 B workgroup SRAM limit
var<workgroup> wg_w4: array<vec4<f32>, 425>;
var<workgroup> wg_grad_q16: array<atomic<i32>, 1699>;

const W1_OFF: u32 = 0u;
const B1_OFF: u32 = 512u;
const W2_OFF: u32 = 544u;
const B2_OFF: u32 = 1568u;
const W3_OFF: u32 = 1600u;
const B3_OFF: u32 = 1696u;
const W1_V4: u32 = 0u;
const B1_V4: u32 = 128u;
const W2_V4: u32 = 136u;
const B2_V4: u32 = 392u;
const W3_V4: u32 = 400u;
const B3_V4: u32 = 424u;
const TOTAL_PARAMS: u32 = 1699u;
const TOTAL_WORDS: u32 = 850u;
const LEAKY: f32 = 0.05;

fn nrc_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn nrc_is_finite_vec3(v: vec3<f32>) -> bool {
    return nrc_is_finite(v.x) && nrc_is_finite(v.y) && nrc_is_finite(v.z);
}

fn nrc_sanitize_nonneg(v: f32) -> f32 {
    return select(0.0, max(v, 0.0), nrc_is_finite(v));
}

fn nrc_sanitize_nonneg3(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        nrc_sanitize_nonneg(v.x),
        nrc_sanitize_nonneg(v.y),
        nrc_sanitize_nonneg(v.z),
    );
}

fn nrc_safe_normal(n_raw: vec3<f32>) -> vec3<f32> {
    if (!nrc_is_finite_vec3(n_raw)) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    let l2 = dot(n_raw, n_raw);
    return select(vec3<f32>(0.0, 1.0, 0.0), n_raw * inverseSqrt(l2), nrc_is_finite(l2) && l2 > 1e-12);
}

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

fn grad_to_q16(val: f32) -> i32 {
    return i32(clamp(val * 4096.0, -65536.0, 65536.0));
}

fn add_grad1(idx: u32, g: f32) {
    let q = grad_to_q16(g);
    if (q != 0) {
        atomicAdd(&wg_grad_q16[idx], q);
    }
}

fn add_grad4(base: u32, g: vec4<f32>) {
    add_grad1(base, g.x);
    add_grad1(base + 1u, g.y);
    add_grad1(base + 2u, g.z);
    add_grad1(base + 3u, g.w);
}

fn add_grad16(base: u32, scale: f32, a: Vec16) {
    add_grad4(base, a.v0 * scale);
    add_grad4(base + 4u, a.v1 * scale);
    add_grad4(base + 8u, a.v2 * scale);
    add_grad4(base + 12u, a.v3 * scale);
}

fn add_grad32(base: u32, scale: f32, a: Vec32) {
    add_grad4(base, a.v0 * scale);
    add_grad4(base + 4u, a.v1 * scale);
    add_grad4(base + 8u, a.v2 * scale);
    add_grad4(base + 12u, a.v3 * scale);
    add_grad4(base + 16u, a.v4 * scale);
    add_grad4(base + 20u, a.v5 * scale);
    add_grad4(base + 24u, a.v6 * scale);
    add_grad4(base + 28u, a.v7 * scale);
}

fn zero32() -> Vec32 {
    let z = vec4<f32>(0.0);
    return Vec32(z, z, z, z, z, z, z, z);
}

fn dot16(a: Vec16, w4_base: u32) -> f32 {
    return dot(a.v0, wg_w4[w4_base])
        + dot(a.v1, wg_w4[w4_base + 1u])
        + dot(a.v2, wg_w4[w4_base + 2u])
        + dot(a.v3, wg_w4[w4_base + 3u]);
}

fn dot32(a: Vec32, w4_base: u32) -> f32 {
    return dot(a.v0, wg_w4[w4_base])
        + dot(a.v1, wg_w4[w4_base + 1u])
        + dot(a.v2, wg_w4[w4_base + 2u])
        + dot(a.v3, wg_w4[w4_base + 3u])
        + dot(a.v4, wg_w4[w4_base + 4u])
        + dot(a.v5, wg_w4[w4_base + 5u])
        + dot(a.v6, wg_w4[w4_base + 6u])
        + dot(a.v7, wg_w4[w4_base + 7u]);
}

fn fma32_w(acc: Vec32, scale: f32, w4_base: u32) -> Vec32 {
    return Vec32(
        acc.v0 + scale * wg_w4[w4_base],
        acc.v1 + scale * wg_w4[w4_base + 1u],
        acc.v2 + scale * wg_w4[w4_base + 2u],
        acc.v3 + scale * wg_w4[w4_base + 3u],
        acc.v4 + scale * wg_w4[w4_base + 4u],
        acc.v5 + scale * wg_w4[w4_base + 5u],
        acc.v6 + scale * wg_w4[w4_base + 6u],
        acc.v7 + scale * wg_w4[w4_base + 7u],
    );
}

fn eval_l1_group4(x: Vec16, g: u32, mask_bits: ptr<function, u32>) -> vec4<f32> {
    let b = wg_w4[B1_V4 + g];
    let j0 = g * 4u;
    let r0 = W1_V4 + j0 * 4u;
    let z0 = b.x + dot16(x, r0);
    let z1 = b.y + dot16(x, r0 + 4u);
    let z2 = b.z + dot16(x, r0 + 8u);
    let z3 = b.w + dot16(x, r0 + 12u);
    var bits = *mask_bits;
    bits = bits | select(0u, 1u << j0, z0 >= 0.0);
    bits = bits | select(0u, 1u << (j0 + 1u), z1 >= 0.0);
    bits = bits | select(0u, 1u << (j0 + 2u), z2 >= 0.0);
    bits = bits | select(0u, 1u << (j0 + 3u), z3 >= 0.0);
    *mask_bits = bits;
    return vec4<f32>(
        select(z0 * LEAKY, z0, z0 >= 0.0),
        select(z1 * LEAKY, z1, z1 >= 0.0),
        select(z2 * LEAKY, z2, z2 >= 0.0),
        select(z3 * LEAKY, z3, z3 >= 0.0),
    );
}

fn eval_l2_group4(h1: Vec32, g: u32, mask_bits: ptr<function, u32>) -> vec4<f32> {
    let b = wg_w4[B2_V4 + g];
    let j0 = g * 4u;
    let r0 = W2_V4 + j0 * 8u;
    let z0 = b.x + dot32(h1, r0);
    let z1 = b.y + dot32(h1, r0 + 8u);
    let z2 = b.z + dot32(h1, r0 + 16u);
    let z3 = b.w + dot32(h1, r0 + 24u);
    var bits = *mask_bits;
    bits = bits | select(0u, 1u << j0, z0 >= 0.0);
    bits = bits | select(0u, 1u << (j0 + 1u), z1 >= 0.0);
    bits = bits | select(0u, 1u << (j0 + 2u), z2 >= 0.0);
    bits = bits | select(0u, 1u << (j0 + 3u), z3 >= 0.0);
    *mask_bits = bits;
    return vec4<f32>(
        select(z0 * LEAKY, z0, z0 >= 0.0),
        select(z1 * LEAKY, z1, z1 >= 0.0),
        select(z2 * LEAKY, z2, z2 >= 0.0),
        select(z3 * LEAKY, z3, z3 >= 0.0),
    );
}

fn backprop_l2_group4(g: u32, dh2_v: vec4<f32>, m2_bits: u32, h1: Vec32, dh1_in: Vec32) -> Vec32 {
    let j0 = g * 4u;
    let dz0 = dh2_v.x * select(LEAKY, 1.0, (m2_bits & (1u << j0)) != 0u);
    let dz1 = dh2_v.y * select(LEAKY, 1.0, (m2_bits & (1u << (j0 + 1u))) != 0u);
    let dz2 = dh2_v.z * select(LEAKY, 1.0, (m2_bits & (1u << (j0 + 2u))) != 0u);
    let dz3 = dh2_v.w * select(LEAKY, 1.0, (m2_bits & (1u << (j0 + 3u))) != 0u);
    add_grad4(B2_OFF + j0, vec4<f32>(dz0, dz1, dz2, dz3));
    let w_base = W2_OFF + j0 * 32u;
    add_grad32(w_base, dz0, h1);
    add_grad32(w_base + 32u, dz1, h1);
    add_grad32(w_base + 64u, dz2, h1);
    add_grad32(w_base + 96u, dz3, h1);
    let v_base = W2_V4 + j0 * 8u;
    var dh1 = fma32_w(dh1_in, dz0, v_base);
    dh1 = fma32_w(dh1, dz1, v_base + 8u);
    dh1 = fma32_w(dh1, dz2, v_base + 16u);
    dh1 = fma32_w(dh1, dz3, v_base + 24u);
    return dh1;
}

fn backprop_l1_group4(g: u32, dh1_v: vec4<f32>, m1_bits: u32, x: Vec16) {
    let j0 = g * 4u;
    let dz0 = dh1_v.x * select(LEAKY, 1.0, (m1_bits & (1u << j0)) != 0u);
    let dz1 = dh1_v.y * select(LEAKY, 1.0, (m1_bits & (1u << (j0 + 1u))) != 0u);
    let dz2 = dh1_v.z * select(LEAKY, 1.0, (m1_bits & (1u << (j0 + 2u))) != 0u);
    let dz3 = dh1_v.w * select(LEAKY, 1.0, (m1_bits & (1u << (j0 + 3u))) != 0u);
    add_grad4(B1_OFF + j0, vec4<f32>(dz0, dz1, dz2, dz3));
    let w_base = W1_OFF + j0 * 16u;
    add_grad16(w_base, dz0, x);
    add_grad16(w_base + 16u, dz1, x);
    add_grad16(w_base + 32u, dz2, x);
    add_grad16(w_base + 48u, dz3, x);
}

@compute @workgroup_size(64, 1, 1)
fn cs_grad_accum(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let last_word = arrayLength(&weights_sgd_fp16) - 1u;
    for (var v: u32 = tid; v < 425u; v = v + 64u) {
        let lo = unpack2x16float(weights_sgd_fp16[min(v * 2u, last_word)]);
        let hi = unpack2x16float(weights_sgd_fp16[min(v * 2u + 1u, last_word)]);
        wg_w4[v] = vec4<f32>(lo, hi);
    }
    for (var i: u32 = tid; i < TOTAL_PARAMS; i = i + 64u) {
        atomicStore(&wg_grad_q16[i], 0);
    }
    workgroupBarrier();

    let s = wg_id.x * 64u + tid;
    if (s < u.counts.x) {
        let samp = samples[s];
        if (nrc_is_finite(samp.pos_weight.w)
            && samp.pos_weight.w > 0.0
            && nrc_is_finite_vec3(samp.pos_weight.xyz)) {
            let cap = max(u.counts.y, 64u);
            let p = samp.pos_weight.xyz;
            let c0 = nrc_sanitize_nonneg3(hash_cells[hash_cell_idx(p, 0.25, 0u, cap)].sh_dc_rgb_age.xyz);
            let c1 = nrc_sanitize_nonneg3(hash_cells[hash_cell_idx(p, 0.75, 1u, cap)].sh_dc_rgb_age.xyz);
            let c2 = nrc_sanitize_nonneg3(hash_cells[hash_cell_idx(p, 2.25, 2u, cap)].sh_dc_rgb_age.xyz);
            let c3 = nrc_sanitize_nonneg3(hash_cells[hash_cell_idx(p, 6.75, 3u, cap)].sh_dc_rgb_age.xyz);
            let nn = nrc_safe_normal(samp.normal_roughness.xyz);
            let rough = select(0.5, clamp(samp.normal_roughness.w, 0.02, 1.0), nrc_is_finite(samp.normal_roughness.w));
            let x = Vec16(
                vec4<f32>(c0.x, c0.y, c0.z, c1.x),
                vec4<f32>(c1.y, c1.z, c2.x, c2.y),
                vec4<f32>(c2.z, c3.x, c3.y, c3.z),
                vec4<f32>(nn.x, nn.y, nn.z, rough),
            );

            // Forward Layer 1 (16 -> 32)
            var m1_bits: u32 = 0u;
            let h1 = Vec32(
                eval_l1_group4(x, 0u, &m1_bits),
                eval_l1_group4(x, 1u, &m1_bits),
                eval_l1_group4(x, 2u, &m1_bits),
                eval_l1_group4(x, 3u, &m1_bits),
                eval_l1_group4(x, 4u, &m1_bits),
                eval_l1_group4(x, 5u, &m1_bits),
                eval_l1_group4(x, 6u, &m1_bits),
                eval_l1_group4(x, 7u, &m1_bits),
            );

            // Forward Layer 2 (32 -> 32)
            var m2_bits: u32 = 0u;
            let h2 = Vec32(
                eval_l2_group4(h1, 0u, &m2_bits),
                eval_l2_group4(h1, 1u, &m2_bits),
                eval_l2_group4(h1, 2u, &m2_bits),
                eval_l2_group4(h1, 3u, &m2_bits),
                eval_l2_group4(h1, 4u, &m2_bits),
                eval_l2_group4(h1, 5u, &m2_bits),
                eval_l2_group4(h1, 6u, &m2_bits),
                eval_l2_group4(h1, 7u, &m2_bits),
            );

            // Forward Layer 3 (32 -> 3)
            let b3 = wg_w4[B3_V4];
            let z3 = vec3<f32>(
                b3.x + dot32(h2, W3_V4),
                b3.y + dot32(h2, W3_V4 + 8u),
                b3.z + dot32(h2, W3_V4 + 16u),
            );
            let out_y = max(z3, vec3<f32>(0.0));

            let tgt = clamp(samp.target_radiance.xyz, vec3<f32>(0.0), vec3<f32>(32.0));
            let denom = max(dot(out_y, out_y), 0.0) + 0.05;
            let d_out = clamp((out_y - tgt) * (2.0 / denom), vec3<f32>(-2.5), vec3<f32>(2.5));

            // Backprop Layer 3
            let dk0 = d_out.x * select(LEAKY, 1.0, z3.x >= 0.0);
            let dk1 = d_out.y * select(LEAKY, 1.0, z3.y >= 0.0);
            let dk2 = d_out.z * select(LEAKY, 1.0, z3.z >= 0.0);
            add_grad1(B3_OFF, dk0);
            add_grad1(B3_OFF + 1u, dk1);
            add_grad1(B3_OFF + 2u, dk2);
            add_grad32(W3_OFF, dk0, h2);
            add_grad32(W3_OFF + 32u, dk1, h2);
            add_grad32(W3_OFF + 64u, dk2, h2);

            var dh2 = zero32();
            dh2 = fma32_w(dh2, dk0, W3_V4);
            dh2 = fma32_w(dh2, dk1, W3_V4 + 8u);
            dh2 = fma32_w(dh2, dk2, W3_V4 + 16u);

            // Backprop Layer 2
            var dh1 = zero32();
            dh1 = backprop_l2_group4(0u, dh2.v0, m2_bits, h1, dh1);
            dh1 = backprop_l2_group4(1u, dh2.v1, m2_bits, h1, dh1);
            dh1 = backprop_l2_group4(2u, dh2.v2, m2_bits, h1, dh1);
            dh1 = backprop_l2_group4(3u, dh2.v3, m2_bits, h1, dh1);
            dh1 = backprop_l2_group4(4u, dh2.v4, m2_bits, h1, dh1);
            dh1 = backprop_l2_group4(5u, dh2.v5, m2_bits, h1, dh1);
            dh1 = backprop_l2_group4(6u, dh2.v6, m2_bits, h1, dh1);
            dh1 = backprop_l2_group4(7u, dh2.v7, m2_bits, h1, dh1);

            // Backprop Layer 1
            backprop_l1_group4(0u, dh1.v0, m1_bits, x);
            backprop_l1_group4(1u, dh1.v1, m1_bits, x);
            backprop_l1_group4(2u, dh1.v2, m1_bits, x);
            backprop_l1_group4(3u, dh1.v3, m1_bits, x);
            backprop_l1_group4(4u, dh1.v4, m1_bits, x);
            backprop_l1_group4(5u, dh1.v5, m1_bits, x);
            backprop_l1_group4(6u, dh1.v6, m1_bits, x);
            backprop_l1_group4(7u, dh1.v7, m1_bits, x);
        }
    }
    workgroupBarrier();

    // Flush workgroup-reduced fixed-point gradients once per parameter into global storage.
    for (var i: u32 = tid; i < TOTAL_PARAMS; i = i + 64u) {
        let q = atomicLoad(&wg_grad_q16[i]);
        if (q != 0) {
            atomicAdd(&global_grad_q16[i], q);
        }
    }
}

@compute @workgroup_size(16, 1, 1)
fn cs_hash_update(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // Race-free 4x16 cascade/bucket-sharded hash EMA update:
    // each workgroup owns one cascade level (0..4) and each lane owns buckets where (c & 15u) == shard,
    // iterating samples in ascending order for deterministic, zero-race EMA updates.
    let lvl = wg_id.x;
    if (lvl >= 4u) {
        return;
    }
    let shard = lid.x;
    let sample_count = u.counts.x;
    let cap = max(u.counts.y, 64u);
    let ema_a = clamp(u.train_params.y, 0.01, 0.5);
    var res = 0.25;
    if (lvl == 1u) {
        res = 0.75;
    } else if (lvl == 2u) {
        res = 2.25;
    } else if (lvl == 3u) {
        res = 6.75;
    }
    for (var s: u32 = 0u; s < sample_count; s = s + 1u) {
        let samp = samples[s];
        if (!nrc_is_finite(samp.pos_weight.w)
            || samp.pos_weight.w <= 0.0
            || !nrc_is_finite_vec3(samp.pos_weight.xyz)) {
            continue;
        }
        let p = samp.pos_weight.xyz;
        let c = hash_cell_idx(p, res, lvl, cap);
        if ((c & 15u) != shard) {
            continue;
        }
        let tgt = clamp(nrc_sanitize_nonneg3(samp.target_radiance.xyz), vec3<f32>(0.0), vec3<f32>(32.0));
        let prev = hash_cells[c].sh_dc_rgb_age;
        hash_cells[c].sh_dc_rgb_age = vec4<f32>(mix(nrc_sanitize_nonneg3(prev.xyz), tgt, ema_a), min(nrc_sanitize_nonneg(prev.w) + 1.0, 64.0));
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_sgd_pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let widx = gid.x;
    if (widx >= TOTAL_WORDS) {
        return;
    }
    let sample_count = u.counts.x;
    if (sample_count == 0u) {
        return;
    }
    let lr = u.train_params.x / max(f32(sample_count), 1.0);
    let ema_a = clamp(u.train_params.y, 0.01, 0.5);
    let reg = u.train_params.w;

    let i0 = widx * 2u;
    let i1 = i0 + 1u;
    let old_sgd = unpack2x16float(weights_sgd_fp16[widx]);

    let g0 = f32(atomicExchange(&global_grad_q16[i0], 0)) / 4096.0;
    let s0 = clamp(old_sgd.x - lr * (g0 + reg * old_sgd.x), -6.0, 6.0);

    var s1 = 0.0;
    if (i1 < TOTAL_PARAMS) {
        let g1 = f32(atomicExchange(&global_grad_q16[i1], 0)) / 4096.0;
        s1 = clamp(old_sgd.y - lr * (g1 + reg * old_sgd.y), -6.0, 6.0);
    }

    weights_sgd_fp16[widx] = pack2x16float(vec2<f32>(s0, s1));

    let old_ema = unpack2x16float(weights_ema_fp16[widx]);
    let ema0 = mix(old_ema.x, s0, ema_a);
    let ema1 = mix(old_ema.y, s1, ema_a);
    weights_ema_fp16[widx] = pack2x16float(vec2<f32>(ema0, ema1));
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

fn nrc_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn nrc_is_finite_vec3(v: vec3<f32>) -> bool {
    return nrc_is_finite(v.x) && nrc_is_finite(v.y) && nrc_is_finite(v.z);
}

fn nrc_sanitize_nonneg(v: f32) -> f32 {
    return select(0.0, max(v, 0.0), nrc_is_finite(v));
}

fn nrc_sanitize_nonneg3(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        nrc_sanitize_nonneg(v.x),
        nrc_sanitize_nonneg(v.y),
        nrc_sanitize_nonneg(v.z),
    );
}

fn nrc_safe_normal(n_raw: vec3<f32>) -> vec3<f32> {
    if (!nrc_is_finite_vec3(n_raw)) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    let l2 = dot(n_raw, n_raw);
    return select(vec3<f32>(0.0, 1.0, 0.0), n_raw * inverseSqrt(l2), nrc_is_finite(l2) && l2 > 1e-12);
}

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
    if (!nrc_is_finite(q.pos_depth.w) || q.pos_depth.w < 0.0 || !nrc_is_finite_vec3(q.pos_depth.xyz)) {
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
        let dc = nrc_sanitize_nonneg3(cell.xyz);
        let age = nrc_sanitize_nonneg(cell.w);
        x[lvl * 3u] = dc.x;
        x[lvl * 3u + 1u] = dc.y;
        x[lvl * 3u + 2u] = dc.z;
        if (lvl == 0u) {
            fine_age = fine_age + age * 0.6;
        } else if (lvl == 1u) {
            fine_age = fine_age + age * 0.4;
        }
    }
    let nn = nrc_safe_normal(q.normal_roughness.xyz);
    x[12] = nn.x;
    x[13] = nn.y;
    x[14] = nn.z;
    x[15] = select(0.5, clamp(q.normal_roughness.w, 0.02, 1.0), nrc_is_finite(q.normal_roughness.w));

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

    let confidence = clamp(nrc_sanitize_nonneg(fine_age) / max(u.train_params.z, 1.0), 0.0, 1.0);
    let blended = nrc_sanitize_nonneg3(mix(nrc_sanitize_nonneg3(fallback), nrc_sanitize_nonneg3(pred), confidence));
    out_radiance[idx] = vec4<f32>(blended, confidence);
}
"#;

/// [`WGSL_HAAR_NRC_INFER_COMPUTE`] with the micro-MLP written out without arrays.
///
/// The arrayed shader indexes per-thread arrays (`x`, `h1`, `h2`) in loops; a compiler that
/// doesn't unroll those loops keeps the arrays in slow local memory. On the x17 (RTX 3070,
/// NVK) the Haar-NRC stage took 16.3 ms of a 29.7 ms 1080p frame. This version names every
/// value, so they can stay in registers. The arithmetic and its order are the same: each
/// sum starts at the bias and adds the inputs in index order (lavapipe: bit-identical
/// image, inference about 8x faster).
#[must_use]
pub fn haar_nrc_infer_wgsl_unrolled() -> String {
    haar_nrc_infer_wgsl_generated(false, false)
}

/// [`haar_nrc_infer_wgsl_unrolled`] with the weights held as `vec4`s in workgroup memory and
/// each layer summed four inputs at a time (`dot`), so a thread does a quarter of the
/// workgroup-memory reads. The sums are grouped differently, so results differ from the
/// arrayed shader by float rounding only.
#[must_use]
pub fn haar_nrc_infer_wgsl_vec4() -> String {
    haar_nrc_infer_wgsl_generated(true, false)
}

/// [`haar_nrc_infer_wgsl_vec4`] with native `enable f16;` hardware FP16 weight storage &
/// workgroup SRAM (`array<vec2<f16>>` -> `var<workgroup> wg_w4: array<vec4<f16>, 425>`,
/// `3,400 B` vs `6,800 B` SRAM, zero `unpack2x16float` instructions) while keeping all MLP
/// dot-product accumulations and blending strictly in `f32` (`non_finite == 0`, overflow-proof
/// for HDR `> 65,504`).
///
/// Compile ONLY when `device.features().contains(wgpu::Features::SHADER_F16)`.
#[must_use]
pub fn haar_nrc_infer_wgsl_f16() -> String {
    haar_nrc_infer_wgsl_generated(true, true)
}

fn haar_nrc_infer_wgsl_generated(vec4: bool, native_f16: bool) -> String {
    use std::fmt::Write as _;
    let src = WGSL_HAAR_NRC_INFER_COMPUTE;
    let x_start = src
        .find("    var x: array<f32, 16>;")
        .expect("infer shader input block");
    let mlp_start = src
        .find("    var h1: array<f32, 32>;")
        .expect("infer shader MLP block");
    let mlp_end = src
        .find("    // Cold/unseen fallback")
        .expect("infer shader fallback block");
    debug_assert!(x_start < mlp_start && mlp_start < mlp_end);
    const C: [&str; 4] = ["x", "y", "z", "w"];
    let w4_scalar = |f: usize| {
        if native_f16 {
            format!("f32(wg_w4[{}u].{})", f / 4, C[f % 4])
        } else {
            format!("wg_w4[{}u].{}", f / 4, C[f % 4])
        }
    };
    let w4_vec = |idx: usize| {
        if native_f16 {
            format!("vec4<f32>(wg_w4[{idx}u])")
        } else {
            format!("wg_w4[{idx}u]")
        }
    };
    let mut mid = String::new();
    // Inputs: hash-grid levels (x0..x11), normal (x12..x14), roughness (x15).
    let _ = writeln!(mid, "    var fine_age = 0.0;");
    for lvl in 0..4 {
        let size = ["0.25", "0.75", "2.25", "6.75"][lvl];
        let _ = writeln!(
            mid,
            "    let cell{lvl} = hash_cells[hash_cell_idx(q.pos_depth.xyz, {size}, {lvl}u, cap)].sh_dc_rgb_age;"
        );
        let _ = writeln!(
            mid,
            "    let dc{lvl} = nrc_sanitize_nonneg3(cell{lvl}.xyz);"
        );
        let _ = writeln!(
            mid,
            "    let x{a} = dc{lvl}.x;\n    let x{b} = dc{lvl}.y;\n    let x{c} = dc{lvl}.z;",
            a = lvl * 3,
            b = lvl * 3 + 1,
            c = lvl * 3 + 2
        );
        if lvl == 0 {
            let _ = writeln!(mid, "    fine_age = fine_age + nrc_sanitize_nonneg(cell0.w) * 0.6;");
        } else if lvl == 1 {
            let _ = writeln!(mid, "    fine_age = fine_age + nrc_sanitize_nonneg(cell1.w) * 0.4;");
        }
    }
    let _ = writeln!(mid, "    let nn = nrc_safe_normal(q.normal_roughness.xyz);");
    let _ = writeln!(mid, "    let x12 = nn.x;\n    let x13 = nn.y;\n    let x14 = nn.z;");
    let _ = writeln!(
        mid,
        "    let x15 = select(0.5, clamp(q.normal_roughness.w, 0.02, 1.0), nrc_is_finite(q.normal_roughness.w));"
    );
    if vec4 {
        for k in 0..4 {
            let _ = writeln!(
                mid,
                "    let xv{k} = vec4<f32>(x{}, x{}, x{}, x{});",
                4 * k,
                4 * k + 1,
                4 * k + 2,
                4 * k + 3
            );
        }
    }
    let layer = |mid: &mut String, name: &str, act: &str, n_out: usize, n_in: usize, w_off: usize, b_off: usize, inp: &str, inp_v: &str| {
        for j in 0..n_out {
            let e = if vec4 {
                let mut e = w4_scalar(b_off + j);
                for k in 0..n_in / 4 {
                    e = format!("{e} + dot({inp_v}{k}, {})", w4_vec((w_off + j * n_in) / 4 + k));
                }
                e
            } else {
                let mut e = format!("wg_ema_w[{}u]", b_off + j);
                for i in 0..n_in {
                    e = format!("{e} + {inp}{i} * wg_ema_w[{}u]", w_off + j * n_in + i);
                }
                e
            };
            let _ = writeln!(mid, "    let {name}{j} = {e};");
            if !act.is_empty() {
                let _ = writeln!(mid, "    let {act}{j} = select({name}{j} * LEAKY, {name}{j}, {name}{j} >= 0.0);");
            }
        }
    };
    // Layer 1: 16 -> 32
    layer(&mut mid, "a1_", "h1_", 32, 16, 0, 512, "x", "xv");
    if vec4 {
        for k in 0..8 {
            let _ = writeln!(
                mid,
                "    let hv1_{k} = vec4<f32>(h1_{}, h1_{}, h1_{}, h1_{});",
                4 * k,
                4 * k + 1,
                4 * k + 2,
                4 * k + 3
            );
        }
    }
    // Layer 2: 32 -> 32
    layer(&mut mid, "a2_", "h2_", 32, 32, 544, 1568, "h1_", "hv1_");
    if vec4 {
        for k in 0..8 {
            let _ = writeln!(
                mid,
                "    let hv2_{k} = vec4<f32>(h2_{}, h2_{}, h2_{}, h2_{});",
                4 * k,
                4 * k + 1,
                4 * k + 2,
                4 * k + 3
            );
        }
    }
    // Layer 3: 32 -> 3
    layer(&mut mid, "a3_", "", 3, 32, 1600, 1696, "h2_", "hv2_");
    let _ = writeln!(
        mid,
        "    let pred = vec3<f32>(max(a3_0, 0.0), max(a3_1, 0.0), max(a3_2, 0.0));"
    );
    let head = &src[..x_start];
    let out = format!("{head}{mid}\n{}", &src[mlp_end..])
        .replace("    var cell_sizes = array<f32, 4>(0.25, 0.75, 2.25, 6.75);\n", "");
    if !vec4 {
        return out;
    }
    let load_old = "    for (var i: u32 = tid; i < TOTAL_PARAMS; i = i + 64u) {\n        let pair = unpack2x16float(weights_ema_fp16[i >> 1u]);\n        wg_ema_w[i] = select(pair.x, pair.y, (i & 1u) != 0u);\n    }\n";
    assert!(out.contains(load_old), "infer shader weight load");
    if native_f16 {
        let load_new = "    let last_word = arrayLength(&weights_ema_fp16) - 1u;\n    for (var v: u32 = tid; v < 425u; v = v + 64u) {\n        let lo = weights_ema_fp16[min(v * 2u, last_word)];\n        let hi = weights_ema_fp16[min(v * 2u + 1u, last_word)];\n        wg_w4[v] = vec4<f16>(lo, hi);\n    }\n";
        format!(
            "enable f16;\n{}",
            out.replace(
                "@group(0) @binding(3) var<storage, read> weights_ema_fp16: array<u32>;",
                "@group(0) @binding(3) var<storage, read> weights_ema_fp16: array<vec2<f16>>;"
            )
            .replace(load_old, load_new)
            .replace(
                "var<workgroup> wg_ema_w: array<f32, 1699>;",
                "var<workgroup> wg_w4: array<vec4<f16>, 425>;",
            )
        )
    } else {
        let load_new = "    let last_word = arrayLength(&weights_ema_fp16) - 1u;\n    for (var v: u32 = tid; v < 425u; v = v + 64u) {\n        let lo = unpack2x16float(weights_ema_fp16[min(v * 2u, last_word)]);\n        let hi = unpack2x16float(weights_ema_fp16[min(v * 2u + 1u, last_word)]);\n        wg_w4[v] = vec4<f32>(lo, hi);\n    }\n";
        out.replace(load_old, load_new).replace(
            "var<workgroup> wg_ema_w: array<f32, 1699>;",
            "var<workgroup> wg_w4: array<vec4<f32>, 425>;",
        )
    }
}

/// Persistent GPU inference runner for `Haar-NRC` supporting dual-path core `vec4<f32>` and
/// opt-in native `enable f16;` weight I/O + `f32` accumulation (`<= 5` storage buffers per stage,
/// strict `wgpu::Limits::default()` compliant).
pub struct HaarNrcInferGpuRunner {
    bgl: wgpu::BindGroupLayout,
    pipeline_f32: wgpu::ComputePipeline,
    pipeline_f16: Option<wgpu::ComputePipeline>,
    use_f16: bool,
    timing_queries: Option<wgpu::QuerySet>,
    timing_resolve: Option<wgpu::Buffer>,
    timing_staging: Option<wgpu::Buffer>,
}

impl std::fmt::Debug for HaarNrcInferGpuRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HaarNrcInferGpuRunner")
            .field("has_native_f16", &self.has_native_f16())
            .field("is_f16_enabled", &self.is_f16_enabled())
            .field("has_timestamp_queries", &self.timing_queries.is_some())
            .finish()
    }
}

impl HaarNrcInferGpuRunner {
    /// Compile the core `vec4<f32>` inference pipeline and auto-enable the native `enable f16;`
    /// dual-path (`2.36×` measured M5 Metal speedup, bit-exact `0.000000` parity) whenever
    /// `device` exposes `Features::SHADER_F16`. Falls back cleanly to core `vec4<f32>` when
    /// `SHADER_F16` is absent (e.g. Linux lavapipe / WebGPU core).
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        Self::new_with_f16(device, true)
    }

    /// Compile the core inference pipeline and opt into the native `enable f16;` dual-path when
    /// `prefer_f16` is `true` and `device.features().contains(wgpu::Features::SHADER_F16)`.
    #[must_use]
    pub fn new_with_f16(device: &wgpu::Device, prefer_f16: bool) -> Self {
        let bgl = create_compute_bgl(
            device,
            "haar_nrc_infer_bgl",
            &[
                ComputeBinding::Uniform,
                ComputeBinding::StorageRo,
                ComputeBinding::StorageRo,
                ComputeBinding::StorageRo,
                ComputeBinding::StorageRo,
                ComputeBinding::StorageRw,
            ],
        );
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("haar_nrc_infer_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let src_f32 = haar_nrc_infer_wgsl_vec4();
        let mod_f32 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("haar_nrc_infer_vec4_wgsl"),
            source: wgpu::ShaderSource::Wgsl(src_f32.into()),
        });
        let pipeline_f32 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("haar_nrc_infer_vec4_pipe"),
            layout: Some(&pl),
            module: &mod_f32,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pipeline_f16 = if device.features().contains(wgpu::Features::SHADER_F16) {
            let src_f16 = haar_nrc_infer_wgsl_f16();
            let mod_f16 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("haar_nrc_infer_f16_wgsl"),
                source: wgpu::ShaderSource::Wgsl(src_f16.into()),
            });
            Some(
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("haar_nrc_infer_f16_pipe"),
                    layout: Some(&pl),
                    module: &mod_f16,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                }),
            )
        } else {
            None
        };
        let (timing_queries, timing_resolve, timing_staging) =
            if device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
                let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("haar_nrc_infer_ts_queries"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                });
                let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("haar_nrc_infer_ts_resolve"),
                    size: 256,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let staging = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("haar_nrc_infer_ts_staging"),
                    size: 16,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                (Some(qs), Some(resolve), Some(staging))
            } else {
                (None, None, None)
            };
        let use_f16 = prefer_f16 && pipeline_f16.is_some();
        Self {
            bgl,
            pipeline_f32,
            pipeline_f16,
            use_f16,
            timing_queries,
            timing_resolve,
            timing_staging,
        }
    }

    #[must_use]
    pub fn has_native_f16(&self) -> bool {
        self.pipeline_f16.is_some()
    }

    #[must_use]
    pub fn is_f16_enabled(&self) -> bool {
        self.use_f16 && self.pipeline_f16.is_some()
    }

    /// Toggle the native `enable f16;` dual-path in O(1) with zero allocations.
    pub fn set_f16_enabled(&mut self, enabled: bool) -> bool {
        self.use_f16 = enabled && self.pipeline_f16.is_some();
        self.use_f16
    }

    /// Create a bind group for external GPU buffers (`u`, `queries`, `hash_cells`,
    /// `weights_ema_fp16`, `wavelet_coeffs`, `out_radiance`).
    #[must_use]
    pub fn create_bind_group(
        &self,
        device: &wgpu::Device,
        u_buf: &wgpu::Buffer,
        q_buf: &wgpu::Buffer,
        cell_buf: &wgpu::Buffer,
        ema_buf: &wgpu::Buffer,
        wav_buf: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("haar_nrc_infer_bg"),
            layout: &self.bgl,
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
        })
    }

    /// Record one inference compute pass into `encoder` using the currently selected pipeline.
    pub fn encode_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bg: &wgpu::BindGroup,
        query_count: u32,
        timed: bool,
    ) {
        if query_count == 0 {
            return;
        }
        let total_wg = query_count.div_ceil(64);
        let gx = total_wg.min(256);
        let gy = total_wg.div_ceil(256);
        let qs = if timed {
            self.timing_queries.as_ref()
        } else {
            None
        };
        let timestamp_writes = qs.map(|query_set| wgpu::ComputePassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("haar_nrc_infer_pass"),
                timestamp_writes,
            });
            let pipe = if self.use_f16 {
                self.pipeline_f16.as_ref().unwrap_or(&self.pipeline_f32)
            } else {
                &self.pipeline_f32
            };
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        if let (Some(query_set), Some(resolve), Some(staging)) = (
            qs,
            self.timing_resolve.as_ref(),
            self.timing_staging.as_ref(),
        ) {
            encoder.resolve_query_set(query_set, 0..2, resolve, 0);
            encoder.copy_buffer_to_buffer(resolve, 0, staging, 0, 16);
        }
    }

    /// Submit one timed inference pass and return hardware GPU pass time in ms (when available).
    pub fn dispatch_timed(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bg: &wgpu::BindGroup,
        query_count: u32,
    ) -> Result<Option<f64>, HaarNrcGpuError> {
        if query_count == 0 {
            return Ok(Some(0.0));
        }
        let timed = self.timing_queries.is_some();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("haar_nrc_infer_timed_enc"),
        });
        self.encode_pass(&mut enc, bg, query_count, timed);
        queue.submit(Some(enc.finish()));
        if !timed {
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(HaarNrcGpuError::DevicePoll)?;
            return Ok(None);
        }
        let Some(staging) = self.timing_staging.as_ref() else {
            return Ok(None);
        };
        let ticks: Vec<u64> = map_buffer_read_pod_checked(device, staging, 2)?;
        let elapsed_ticks = ticks[1].saturating_sub(ticks[0]);
        let period_ns = f64::from(queue.get_timestamp_period());
        Ok(Some((elapsed_ticks as f64) * period_ns * 1e-6))
    }
}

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

        let grad_init = vec![0_i32; NRC_TOTAL_PARAMS];
        let grad_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nrc_global_grad_q16"),
            contents: bytemuck::cast_slice(&grad_init),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let bgl = create_compute_bgl(
            device,
            "nrc_train_parallel_bgl",
            &[
                ComputeBinding::Uniform,
                ComputeBinding::StorageRo,
                ComputeBinding::StorageRw,
                ComputeBinding::StorageRw,
                ComputeBinding::StorageRw,
                ComputeBinding::StorageRw,
            ],
        );
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nrc_train_parallel_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nrc_train_parallel_mod"),
            source: wgpu::ShaderSource::Wgsl(WGSL_HAAR_NRC_TRAIN_PARALLEL_COMPUTE.into()),
        });
        let make_p = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let grad_pipe = make_p("nrc_train_grad_pipe", "cs_grad_accum");
        let hash_pipe = make_p("nrc_train_hash_pipe", "cs_hash_update");
        let sgd_pipe = make_p("nrc_train_sgd_pipe", "cs_sgd_pack");
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_nrc_train_parallel"),
            layout: &bgl,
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
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: grad_buf.as_entire_binding(),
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

        let samp_wg = (samples.len() as u32).div_ceil(64).max(1);
        let pack_wg = (NRC_PACKED_FP16_WORDS as u32).div_ceil(64);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nrc_train_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nrc_train_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&grad_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(samp_wg, 1, 1);

            pass.set_pipeline(&hash_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(4, 1, 1);

            pass.set_pipeline(&sgd_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(pack_wg, 1, 1);
        }
        enc.copy_buffer_to_buffer(&cell_buf, 0, &stg_cell, 0, cell_bytes);
        enc.copy_buffer_to_buffer(&sgd_buf, 0, &stg_sgd, 0, w_bytes);
        enc.copy_buffer_to_buffer(&ema_buf, 0, &stg_ema, 0, w_bytes);
        queue.submit(Some(enc.finish()));

        let Ok(c_cells) =
            map_buffer_read_pod_checked::<ShRadianceCellGpu>(device, &stg_cell, flat_cells.len())
        else {
            return false;
        };
        let Ok(s_words) =
            map_buffer_read_pod_checked::<u32>(device, &stg_sgd, NRC_PACKED_FP16_WORDS)
        else {
            return false;
        };
        let Ok(e_words) =
            map_buffer_read_pod_checked::<u32>(device, &stg_ema, NRC_PACKED_FP16_WORDS)
        else {
            return false;
        };

        self.hash_grid.load_flattened(&c_cells);
        self.weights_sgd = unpack_mlp_fp16(&s_words, NRC_TOTAL_PARAMS);
        self.weights_ema = unpack_mlp_fp16(&e_words, NRC_TOTAL_PARAMS);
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
                let pos = Vec3::from_slice(&q.pos_depth[..3]);
                if !q.pos_depth[3].is_finite() || q.pos_depth[3] < 0.0 || !pos.is_finite() {
                    [0.0; 4]
                } else {
                    let (rgb, conf) = self.query_radiance(
                        pos,
                        Vec3::from_slice(&q.normal_roughness[..3]),
                        q.normal_roughness[3],
                    );
                    let safe_rgb = sanitize_nonneg_vec3(rgb);
                    let safe_conf = sanitize_nonneg_f32(conf).clamp(0.0, 1.0);
                    [safe_rgb.x, safe_rgb.y, safe_rgb.z, safe_conf]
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

        map_buffer_read_pod_checked::<[f32; 4]>(device, &stg_out, queries.len()).ok()
    }

    fn train_cpu_fallback(&mut self, samples: &[NrcTrainingSample]) {
        let clamp_g = |v: f32| v.clamp(-16.0, 16.0);
        let mut grads = vec![0.0_f32; NRC_TOTAL_PARAMS];
        // Read frozen pre-frame hash_grid during backprop so targets cannot leak into inputs.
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

            let mut z3 = Vec3::ZERO;
            let mut out = Vec3::ZERO;
            for k in 0..NRC_OUT_DIM {
                let mut acc = w[NRC_B3_OFFSET + k];
                for i in 0..NRC_H2_DIM {
                    acc += h2[i] * w[NRC_W3_OFFSET + k * NRC_H2_DIM + i];
                }
                z3[k] = acc;
                out[k] = acc.max(0.0);
            }

            let tgt =
                Vec3::from_slice(&s.target_radiance[..3]).clamp(Vec3::ZERO, Vec3::splat(32.0));
            let denom = out.length_squared() + 0.05;
            let d_out = ((out - tgt) * (2.0 / denom)).clamp(Vec3::splat(-2.5), Vec3::splat(2.5));

            let mut d_h2 = [0.0_f32; NRC_H2_DIM];
            for k in 0..NRC_OUT_DIM {
                let d_relu_out = if z3[k] >= 0.0 { 1.0 } else { 0.05 };
                let dk = d_out[k] * d_relu_out;
                grads[NRC_B3_OFFSET + k] += clamp_g(dk);
                for i in 0..NRC_H2_DIM {
                    let wi = NRC_W3_OFFSET + k * NRC_H2_DIM + i;
                    grads[wi] += clamp_g(dk * h2[i]);
                    d_h2[i] += dk * w[wi];
                }
            }

            let mut d_h1 = [0.0_f32; NRC_H1_DIM];
            for j in 0..NRC_H2_DIM {
                let dz2 = d_h2[j] * if z2[j] >= 0.0 { 1.0 } else { 0.05 };
                grads[NRC_B2_OFFSET + j] += clamp_g(dz2);
                for i in 0..NRC_H1_DIM {
                    let wi = NRC_W2_OFFSET + j * NRC_H1_DIM + i;
                    grads[wi] += clamp_g(dz2 * h1[i]);
                    d_h1[i] += dz2 * w[wi];
                }
            }

            for j in 0..NRC_H1_DIM {
                let dz1 = d_h1[j] * if z1[j] >= 0.0 { 1.0 } else { 0.05 };
                grads[NRC_B1_OFFSET + j] += clamp_g(dz1);
                for i in 0..NRC_INPUT_DIM {
                    grads[NRC_W1_OFFSET + j * NRC_INPUT_DIM + i] += clamp_g(dz1 * x[i]);
                }
            }
        }

        // Update multi-resolution spatial hash cells after backprop (mirrors GPU Phase 2).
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

#[allow(dead_code)]
fn _keep_haar_helper_imported() -> f32 {
    eval_haar_1d(0, 0, 4)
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
    fn haar_nrc_train_wgsl_kintsugi_regressions() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        let module = wgpu::naga::front::wgsl::parse_str(WGSL_HAAR_NRC_TRAIN_COMPUTE)
            .expect("WGSL_HAAR_NRC_TRAIN_COMPUTE must parse");
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .expect("WGSL_HAAR_NRC_TRAIN_COMPUTE must pass strict naga validation");

        let par_module = wgpu::naga::front::wgsl::parse_str(WGSL_HAAR_NRC_TRAIN_PARALLEL_COMPUTE)
            .expect("WGSL_HAAR_NRC_TRAIN_PARALLEL_COMPUTE must parse");
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&par_module)
            .expect("WGSL_HAAR_NRC_TRAIN_PARALLEL_COMPUTE must pass strict naga validation");

        let backprop_pos = WGSL_HAAR_NRC_TRAIN_COMPUTE
            .find("// Backprop Layer 1")
            .expect("backprop marker");
        let barrier_pos = WGSL_HAAR_NRC_TRAIN_COMPUTE
            .find("storageBarrier();")
            .expect("storageBarrier between backprop and hash update");
        let hash_write_pos = WGSL_HAAR_NRC_TRAIN_COMPUTE
            .find("hash_cells[cidx].sh_dc_rgb_age =")
            .expect("hash_cells write");
        assert!(
            backprop_pos < barrier_pos && barrier_pos < hash_write_pos,
            "Phase 2 hash_cells write must execute after Phase 1 backprop across storageBarrier"
        );

        let dev = WgpuRenderDevice::new_or_fallback();

        // 1. Pre-frame hash isolation: with empty hash_cells and zero l2_reg, W1 columns 0..12
        //    must receive zero gradient on frame 1 (no target leak from same-frame hash write).
        let mut engine = HaarNrcEngine::default_with_ambient([0.1, 0.1, 0.1]);
        engine.config.l2_reg = 0.0;
        engine.weights_sgd = unpack_mlp_fp16(&pack_mlp_fp16(&engine.weights_sgd), NRC_TOTAL_PARAMS);
        engine.weights_ema = engine.weights_sgd.clone();
        let w1_before = engine.weights_sgd[NRC_W1_OFFSET..NRC_B1_OFFSET].to_vec();
        let extreme_sample = vec![NrcTrainingSample {
            pos_weight: [1.0, 0.5, 1.0, 1.0],
            normal_roughness: [0.0, 1.0, 0.0, 0.5],
            target_radiance: [32.0, 32.0, 32.0, 1.0],
        }];
        let _ = engine.train_online_frame(&dev, &extreme_sample);
        for j in 0..NRC_H1_DIM {
            for i in 0..12 {
                let idx = j * NRC_INPUT_DIM + i;
                assert_eq!(
                    engine.weights_sgd[NRC_W1_OFFSET + idx],
                    w1_before[idx],
                    "Hash cell target leaked into W1[{j},{i}] on frame 1"
                );
            }
        }
        assert!(
            engine
                .weights_sgd
                .iter()
                .chain(engine.weights_ema.iter())
                .all(|w| w.is_finite()),
            "Extreme HDR target 32.0 must keep all weights finite"
        );

        // 2. Dead-negative output neuron recovery + no q16 sign-wrap under extreme HDR 32.0.
        let mut dead = HaarNrcEngine::default_with_ambient([0.0, 0.0, 0.0]);
        dead.config.learning_rate = 0.5;
        dead.config.l2_reg = 0.0;
        for b in &mut dead.weights_sgd[NRC_B3_OFFSET..NRC_TOTAL_PARAMS] {
            *b = -0.2;
        }
        dead.weights_ema = dead.weights_sgd.clone();
        // Pre-seed large hash features (32.0) to stress fixed-point q16 gradient clamping.
        dead.hash_grid.deposit_sample(
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::Y,
            Vec3::splat(32.0),
            0.5,
        );
        let b3_start = dead.weights_sgd[NRC_B3_OFFSET];
        let stress_samples = vec![
            NrcTrainingSample {
                pos_weight: [0.0, 0.5, 0.0, 1.0],
                normal_roughness: [0.0, 1.0, 0.0, 0.5],
                target_radiance: [32.0, 32.0, 32.0, 1.0],
            };
            16
        ];
        for _ in 0..8 {
            let _ = dead.train_online_frame(&dev, &stress_samples);
        }
        assert!(
            dead.weights_sgd
                .iter()
                .chain(dead.weights_ema.iter())
                .all(|w| w.is_finite()),
            "Saturated q16 gradients must remain finite under HDR 32.0 inputs and targets"
        );
        for k in 0..NRC_OUT_DIM {
            assert!(
                dead.weights_sgd[NRC_B3_OFFSET + k] > b3_start,
                "Dead-negative output bias b3[{k}] must recover upward toward positive target: start={b3_start}, now={}",
                dead.weights_sgd[NRC_B3_OFFSET + k]
            );
        }
    }

    #[test]
    fn haar_nrc_complete_mapped_read_idle_safe_unmap_guard() {
        let mut unmaps = 0usize;
        let ok = complete_mapped_read(
            Ok(wgpu::PollStatus::QueueEmpty),
            Ok(Ok(())),
            || Ok::<&[u8], wgpu::MapRangeError>(&[1u8, 2, 3, 4]),
            |b| Ok(b.len()),
            || unmaps += 1,
        );
        assert_eq!(ok.unwrap(), 4);
        assert_eq!(unmaps, 1);

        // MapAsync failure: buffer is already Idle in wgpu 30 -> skip unmap().
        let mut unmaps = 0usize;
        let map_err = complete_mapped_read(
            Ok(wgpu::PollStatus::QueueEmpty),
            Ok(Err(wgpu::BufferAsyncError)),
            || Ok::<&[u8], wgpu::MapRangeError>(&[]),
            |_| Ok(()),
            || unmaps += 1,
        );
        assert!(matches!(map_err, Err(HaarNrcGpuError::MapAsync(_))));
        assert_eq!(unmaps, 0);

        // ChannelClosed: buffer is already Idle -> skip unmap().
        let mut unmaps = 0usize;
        let ch_err = complete_mapped_read(
            Ok(wgpu::PollStatus::QueueEmpty),
            Err(std::sync::mpsc::RecvError),
            || Ok::<&[u8], wgpu::MapRangeError>(&[]),
            |_| Ok(()),
            || unmaps += 1,
        );
        assert!(matches!(ch_err, Err(HaarNrcGpuError::ChannelClosed)));
        assert_eq!(unmaps, 0);

        // DevicePoll failure: cancels pending map by calling unmap() once.
        let mut unmaps = 0usize;
        let poll_err = complete_mapped_read(
            Err(wgpu::PollError::Timeout),
            Err(std::sync::mpsc::RecvError),
            || Ok::<&[u8], wgpu::MapRangeError>(&[]),
            |_| Ok(()),
            || unmaps += 1,
        );
        assert!(matches!(poll_err, Err(HaarNrcGpuError::DevicePoll(_))));
        assert_eq!(unmaps, 1);

        // Read callback error after map succeeded: MUST still unmap() once.
        let mut unmaps = 0usize;
        let layout_err = complete_mapped_read(
            Ok(wgpu::PollStatus::QueueEmpty),
            Ok(Ok(())),
            || Ok::<&[u8], wgpu::MapRangeError>(&[0u8; 2]),
            |_| Err::<(), _>(HaarNrcGpuError::InvalidReadbackLayout),
            || unmaps += 1,
        );
        assert!(matches!(
            layout_err,
            Err(HaarNrcGpuError::InvalidReadbackLayout)
        ));
        assert_eq!(unmaps, 1);
    }

    #[test]
    fn haar_nrc_wgsl_strict_webgpu_limits_and_f16_naga_validation() {
        use wgpu::naga::{
            front::wgsl::parse_str,
            valid::{Capabilities, ValidationFlags, Validator},
        };

        // 1. Core shaders (using standard WebGPU pack2x16float/unpack2x16float) MUST validate
        //    strictly under Capabilities::SHADER_FLOAT16_IN_FLOAT32 (zero SHADER_F16 required).
        let unrolled = haar_nrc_infer_wgsl_unrolled();
        let vec4 = haar_nrc_infer_wgsl_vec4();
        for (name, src) in [
            ("WGSL_HAAR_NRC_TRAIN_COMPUTE", WGSL_HAAR_NRC_TRAIN_COMPUTE),
            (
                "WGSL_HAAR_NRC_TRAIN_PARALLEL_COMPUTE",
                WGSL_HAAR_NRC_TRAIN_PARALLEL_COMPUTE,
            ),
            ("WGSL_HAAR_NRC_INFER_COMPUTE", WGSL_HAAR_NRC_INFER_COMPUTE),
            ("haar_nrc_infer_wgsl_unrolled", unrolled.as_str()),
            ("haar_nrc_infer_wgsl_vec4", vec4.as_str()),
        ] {
            let m = parse_str(src).unwrap_or_else(|e| panic!("{name} parse failed: {e}"));
            Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16_IN_FLOAT32)
                .validate(&m)
                .unwrap_or_else(|e| {
                    panic!("{name} failed Capabilities::SHADER_FLOAT16_IN_FLOAT32: {e:?}")
                });
        }

        // 2. Native f16 shader MUST fail Capabilities::SHADER_FLOAT16_IN_FLOAT32 and pass SHADER_FLOAT16.
        let f16_src = haar_nrc_infer_wgsl_f16();
        let m_f16 = parse_str(&f16_src).expect("haar_nrc_infer_wgsl_f16 must parse");
        assert!(
            Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16_IN_FLOAT32)
                .validate(&m_f16)
                .is_err(),
            "haar_nrc_infer_wgsl_f16 must require Capabilities::SHADER_FLOAT16"
        );
        Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16)
            .validate(&m_f16)
            .expect("haar_nrc_infer_wgsl_f16 must pass ValidationFlags::all() under SHADER_FLOAT16");

        // 3. Live strict wgpu::Limits::default() (<= 8 storage buffers/stage) pipeline creation.
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        })) else {
            return;
        };
        let Ok((device, _queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("w9_haar_nrc_strict_limits_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        })) else {
            return;
        };
        assert_eq!(device.limits().max_storage_buffers_per_shader_stage, 8);
        let runner = HaarNrcInferGpuRunner::new(&device);
        assert!(!runner.has_native_f16());
        assert!(!runner.is_f16_enabled());
    }

    #[test]
    fn haar_nrc_native_f16_parity_non_finite_and_metal_bench() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        })) else {
            eprintln!("SKIP haar_nrc_native_f16: no GPU adapter");
            return;
        };
        let is_cpu_adapter = adapter.get_info().device_type == wgpu::DeviceType::Cpu;
        if !adapter.features().contains(wgpu::Features::SHADER_F16) {
            eprintln!("SKIP haar_nrc_native_f16: adapter lacks SHADER_F16");
            return;
        }
        let mut required_features = wgpu::Features::SHADER_F16;
        if adapter
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("w9_haar_nrc_f16_device"),
            required_features,
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        })) else {
            eprintln!("SKIP haar_nrc_native_f16: request_device failed");
            return;
        };

        // Train a realistic engine state on CPU so hash cells & EMA weights are non-trivial.
        let mut engine = HaarNrcEngine::default_with_ambient([0.15, 0.2, 0.28]);
        let train_samples: Vec<NrcTrainingSample> = (0..64)
            .map(|i| {
                let x = ((i % 8) as f32 - 3.5) * 0.4;
                let z = ((i / 8) as f32 - 3.5) * 0.4;
                NrcTrainingSample {
                    pos_weight: [x, 0.5, z, 1.0],
                    normal_roughness: [0.0, 1.0, 0.0, 0.55],
                    target_radiance: [1.6 + 0.2 * x.abs(), 1.1, 0.55, 1.0],
                }
            })
            .collect();
        for _ in 0..8 {
            engine.train_cpu_fallback(&train_samples);
        }

        // Build query batch with trained hits, cold regions, misses, zero normals, and NaN/Inf inputs.
        let mut queries: Vec<NrcQueryVertex> = (0..256)
            .map(|i| {
                let u = (i % 16) as f32 * 0.2 - 1.5;
                let v = (i / 16) as f32 * 0.2 - 1.5;
                NrcQueryVertex {
                    pos_depth: [u, 0.5, v, 3.0],
                    normal_roughness: [0.1, 0.95, 0.2, 0.45],
                }
            })
            .collect();
        queries[0] = NrcQueryVertex {
            pos_depth: [f32::NAN, 0.5, 0.0, 3.0],
            normal_roughness: [0.0, 1.0, 0.0, 0.5],
        };
        queries[1] = NrcQueryVertex {
            pos_depth: [0.0, 0.5, 0.0, f32::NAN],
            normal_roughness: [0.0, 1.0, 0.0, 0.5],
        };
        queries[2] = NrcQueryVertex {
            pos_depth: [0.0, 0.5, 0.0, 3.0],
            normal_roughness: [0.0, 0.0, 0.0, f32::NAN],
        };
        queries[3] = NrcQueryVertex {
            pos_depth: [0.0, 0.5, 0.0, 3.0],
            normal_roughness: [f32::INFINITY, f32::NAN, 0.0, f32::INFINITY],
        };

        let uniforms = engine.build_uniforms(queries.len() as u32);
        let flat_cells = engine.hash_grid.flatten_cells();
        let ema_fp16 = pack_mlp_fp16(&engine.weights_ema);
        let dummy_coeff = [WaveletShCoeff16::default()];
        let coeffs = if engine.wavelet_fallback.tile.coeffs.is_empty() {
            &dummy_coeff[..]
        } else {
            &engine.wavelet_fallback.tile.coeffs[..]
        };

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w9_nrc_u"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let q_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w9_nrc_q"),
            contents: bytemuck::cast_slice(&queries),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let cell_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w9_nrc_cells"),
            contents: bytemuck::cast_slice(&flat_cells),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ema_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w9_nrc_ema"),
            contents: bytemuck::cast_slice(&ema_fp16),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let wav_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w9_nrc_wav"),
            contents: bytemuck::cast_slice(coeffs),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_bytes = (queries.len() * 16) as u64;
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w9_nrc_out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stg_out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w9_nrc_stg"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut runner = HaarNrcInferGpuRunner::new_with_f16(&device, false);
        assert!(runner.has_native_f16());
        let bg = runner.create_bind_group(&device, &u_buf, &q_buf, &cell_buf, &ema_buf, &wav_buf, &out_buf);

        let run_readback = |runner: &mut HaarNrcInferGpuRunner, use_f16: bool| -> Vec<[f32; 4]> {
            assert_eq!(runner.set_f16_enabled(use_f16), use_f16);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            runner.encode_pass(&mut enc, &bg, queries.len() as u32, false);
            enc.copy_buffer_to_buffer(&out_buf, 0, &stg_out, 0, out_bytes);
            queue.submit(Some(enc.finish()));
            map_buffer_read_pod_checked::<[f32; 4]>(&device, &stg_out, queries.len())
                .expect("haar_nrc readback")
        };

        let out_f32 = run_readback(&mut runner, false);
        let out_f16 = run_readback(&mut runner, true);

        let non_finite_f32 = out_f32.iter().flat_map(|p| p.iter()).filter(|v| !v.is_finite()).count();
        let non_finite_f16 = out_f16.iter().flat_map(|p| p.iter()).filter(|v| !v.is_finite()).count();
        assert_eq!(non_finite_f32, 0, "core f32 infer produced non-finite output");
        assert_eq!(non_finite_f16, 0, "native f16 infer produced non-finite output");
        assert_eq!(out_f32[0], [0.0; 4], "NaN pos must output zero");
        assert_eq!(out_f16[0], [0.0; 4], "NaN pos must output zero on f16");
        assert_eq!(out_f32[1], [0.0; 4], "NaN depth must output zero");
        assert_eq!(out_f16[1], [0.0; 4], "NaN depth must output zero on f16");

        let mut max_abs_err = 0.0_f32;
        for (a, b) in out_f32.iter().zip(&out_f16) {
            for c in 0..4 {
                max_abs_err = max_abs_err.max((a[c] - b[c]).abs());
            }
        }
        assert!(
            max_abs_err < 1e-4,
            "native f16 weight I/O + f32 accum must match vec4<f32> closely: max_abs_err={max_abs_err:.6}"
        );
        eprintln!(
            "haar_nrc native f16 parity: max_abs_err={max_abs_err:.6} non_finite=0"
        );

        // 2. Real Apple M5 Metal 256x256 (65,536 queries) p50 benchmark (skip on CPU/lavapipe CI).
        if is_cpu_adapter {
            eprintln!("SKIP haar_nrc 65536-query Metal bench on software CPU adapter");
            return;
        }
        const BENCH_Q: usize = 256 * 256;
        let b_queries: Vec<NrcQueryVertex> = (0..BENCH_Q)
            .map(|i| {
                let u = ((i % 256) as f32 / 256.0 - 0.5) * 3.0;
                let v = ((i / 256) as f32 / 256.0 - 0.5) * 3.0;
                NrcQueryVertex {
                    pos_depth: [u, 0.5, v, 4.0],
                    normal_roughness: [0.0, 1.0, 0.0, 0.5],
                }
            })
            .collect();
        let bu = engine.build_uniforms(BENCH_Q as u32);
        let bu_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w9_nrc_bu"),
            contents: bytemuck::bytes_of(&bu),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bq_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w9_nrc_bq"),
            contents: bytemuck::cast_slice(&b_queries),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bo_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w9_nrc_bo"),
            size: (BENCH_Q * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let b_bg = runner.create_bind_group(&device, &bu_buf, &bq_buf, &cell_buf, &ema_buf, &wav_buf, &bo_buf);

        let bench_mode = |runner: &mut HaarNrcInferGpuRunner, use_f16: bool| -> Option<f64> {
            runner.set_f16_enabled(use_f16);
            for _ in 0..4 {
                let _ = runner.dispatch_timed(&device, &queue, &b_bg, BENCH_Q as u32).ok()?;
            }
            let mut samples = Vec::with_capacity(16);
            for _ in 0..16 {
                if let Some(ms) = runner.dispatch_timed(&device, &queue, &b_bg, BENCH_Q as u32).ok()? {
                    if ms > 0.0 {
                        samples.push(ms);
                    }
                }
            }
            if samples.is_empty() {
                return None;
            }
            samples.sort_by(f64::total_cmp);
            Some(samples[samples.len() / 2])
        };

        if let (Some(p50_f32), Some(p50_f16)) = (bench_mode(&mut runner, false), bench_mode(&mut runner, true)) {
            eprintln!(
                "haar_nrc 256x256 (65536 queries) Metal p50: f32={p50_f32:.3} ms | f16_io_f32_accum={p50_f16:.3} ms | speedup={:.2}x",
                p50_f32 / p50_f16.max(1e-6)
            );
        }
    }
}
