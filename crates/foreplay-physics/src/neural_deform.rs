// SPDX-License-Identifier: MPL-2.0

//! Pure-Rust CPU reference implementation of the **Tiny-NeDO v3** 3-level V-cycle
//! neural optimizer, deterministic 64-bit fixed-point gradient accumulation,
//! Planar-DAT separating-plane self-collision safety, anisotropic cloth membrane
//! with live tearing & elastoplastic yield, Cosserat elastic rods, tetrahedral
//! Stable Neo-Hookean elasticity, two-way rigid-deformable coupling, solid-angle
//! winding-number mesh-to-SDF baking, and coarse-to-fine cage upsampling.
//!
//! Clean-room Rust implementation inspired by:
//! - `tinyNeDO` (MIT / Apache-2.0) WGSL compute shaders (`tiny_nedo_v2_f16_subgroups.wgsl`,
//!   `tiny_nedo_v3_super.wgsl`, `planar_dat.wgsl`, `physics_grad.wgsl`, `rod_grad.wgsl`,
//!   `tear_plastic.wgsl`, `tet_grad.wgsl`, `mesh_to_sdf.wgsl`, `rigid_couple.wgsl`,
//!   `upsample_cage.wgsl`) and `tiny_nedo_v3_w32.manifest.json`.
//! - `NeDO` separating-plane & DAT contact safety (`collision/separators.py`,
//!   `collision/dat.py`, Apache-2.0, The Newton Developers).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use bevy_math::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Latent feature width of Tiny-NeDO v3 (`W = 32`).
pub const NEDO_WIDTH: usize = 32;
/// MLP expansion hidden width (`W * mlp_mult = 64`).
pub const NEDO_HIDDEN: usize = 64;
/// Total scalar parameters in `tiny_nedo_v3_w32`.
pub const NEDO_TOTAL_WEIGHTS: usize = 13_384;
/// Packed IEEE-754 half-precision (`f16`) weight table size in bytes (~26.8 KB).
pub const NEDO_F16_BYTES: usize = NEDO_TOTAL_WEIGHTS * 2;
/// Unpacked IEEE-754 single-precision (`f32`) weight table size in bytes.
pub const NEDO_F32_BYTES: usize = NEDO_TOTAL_WEIGHTS * 4;
/// Fixed-point pooling scale for deterministic cluster / global reductions.
pub const NEDO_POOL_SCALE: f32 = 4096.0;
/// LayerNorm variance epsilon.
pub const NEDO_NORM_EPS: f32 = 1.0e-5;
/// Minimum clamped log step-scale.
pub const NEDO_MIN_LOG_SCALE: f32 = -11.5;
/// Maximum clamped log step-scale.
pub const NEDO_MAX_LOG_SCALE: f32 = 0.5;
/// Default initial optimizer step scale (`exp(log_scale) = 1e-4`).
pub const NEDO_INITIAL_SCALE: f32 = 1.0e-4;
/// Magnitude ceiling for 64-bit fixed-point gradient accumulation (`2^24`).
pub const GRAD_FIX_LIMIT: f32 = 16_777_216.0;

// Exact tensor offsets from `tiny_nedo_v3_w32.manifest.json`.
const OFF_W1: usize = 0;
const OFF_B1: usize = 384;
const OFF_W2: usize = 416;
const OFF_B2: usize = 1440;
const OFF_GAMMA1: usize = 1472;
const OFF_BETA1: usize = 1504;
const OFF_PROJ_W: usize = 1536;
const OFF_PROJ_B: usize = 2560;
const OFF_W3: usize = 2592;
const OFF_B3: usize = 4640;
const OFF_W4: usize = 4704;
const OFF_B4: usize = 6752;
const OFF_D1_W: usize = 6784;
const OFF_D1_B: usize = 7808;
const OFF_D2_W: usize = 7840;
const OFF_D2_B: usize = 7968;
const OFF_S1_W: usize = 7972;
const OFF_S1_B: usize = 8996;
const OFF_S2_W: usize = 9028;
const OFF_S2_B: usize = 9156;
const OFF_WC1_W: usize = 9160;
const OFF_WC1_B: usize = 10184;
const OFF_WC2_W: usize = 10216;
const OFF_WC2_B: usize = 11240;
const OFF_WS1_W: usize = 11272;
const OFF_WS1_B: usize = 12296;
const OFF_WS2_W: usize = 12328;
const OFF_WS2_B: usize = 13352;

const TINY_F32: f32 = f32::MIN_POSITIVE;
const RIGID_FORCE_SCALE: f32 = 1024.0;

/// Errors returned by Tiny-NeDO weight decoding or mesh/hierarchy construction.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum NeuralDeformError {
    /// Binary weight payload did not match expected byte size.
    #[error("invalid weight buffer length: expected {expected} bytes, got {actual}")]
    InvalidWeightByteLength { expected: usize, actual: usize },
}

/// Converts a single IEEE-754 `f32` value into IEEE-754 binary16 (`f16`) bits
/// using round-to-nearest-even semantics.
#[must_use]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 13) as u16);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }

    if unbiased >= -14 {
        let mut h_exp = ((unbiased + 15) as u16) << 10;
        let mut h_mant = (mant >> 13) as u16;
        let round_bit = mant & 0x1000;
        let sticky = mant & 0x0FFF;
        if round_bit != 0 && (sticky != 0 || (h_mant & 1) != 0) {
            h_mant += 1;
            if h_mant >= 0x0400 {
                h_mant = 0;
                h_exp += 0x0400;
                if h_exp >= 0x7C00 {
                    return sign | 0x7C00;
                }
            }
        }
        return sign | h_exp | h_mant;
    }

    if unbiased >= -24 {
        let shift = (-14 - unbiased) as u32;
        let total_shift = 13 + shift;
        let sig = 0x0080_0000 | mant;
        let mut h_mant = (sig >> total_shift) as u16;
        let half = 1_u32 << (total_shift - 1);
        let rem = sig & ((1_u32 << total_shift) - 1);
        if rem > half || (rem == half && (h_mant & 1) != 0) {
            h_mant += 1;
        }
        return sign | h_mant;
    }

    sign
}

/// Converts IEEE-754 binary16 (`f16`) bits into an `f32` value.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mut mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut f32_exp: u32 = 127 - 14;
        while (mant & 0x0400) == 0 {
            mant <<= 1;
            f32_exp -= 1;
        }
        mant &= 0x03FF;
        return f32::from_bits(sign | (f32_exp << 23) | (mant << 13));
    }

    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }

    let f32_exp = (exp + 127 - 15) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

#[inline]
fn safe_tanh(x: f32) -> f32 {
    x.clamp(-15.0, 15.0).tanh()
}

#[inline]
fn soft_clip(x: f32) -> f32 {
    10.0 * safe_tanh(x * 0.1)
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

#[inline]
fn approx_erf(x: f32) -> f32 {
    let s = if x >= 0.0 { 1.0 } else { -1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = (((((1.061_405_4 * t - 1.453_152) * t) + 1.421_413_7) * t - 0.284_496_74) * t
        + 0.254_829_6)
        * t;
    s * (1.0 - poly * (-ax * ax).exp())
}

#[inline]
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + approx_erf(x * 0.707_106_77))
}

/// 26.8 KB (`13,384` `f16` / `53,536` `f32`) Tiny-NeDO v3 3-level V-cycle weight table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TinyNedoV3Weights {
    /// Flat row-major parameter storage matching `tiny_nedo_v3_w32.manifest.json`.
    pub data: Vec<f32>,
    /// Initial step log-scale baseline.
    pub initial_scale: f32,
    /// LayerNorm epsilon.
    pub norm_eps: f32,
}

impl Default for TinyNedoV3Weights {
    fn default() -> Self {
        Self::procedural_default(0x5EED_CAFE_B007)
    }
}

impl TinyNedoV3Weights {
    /// Builds a deterministic analytically-preconditioned 3-level V-cycle descent weight
    /// table (`silu(x) - silu(-x) == x`) matching `NeuralClothWeights::default_descent`
    /// (and can be overwritten by loading trained `tiny_nedo_v3_w32.{f16,f32}.bin` tables).
    #[must_use]
    pub fn procedural_default(_seed: u64) -> Self {
        let mut data = vec![0.0_f32; NEDO_TOTAL_WEIGHTS];

        // Encoder stage 1: extract (+f0..2, -f0..2) via silu(x) - silu(-x) = x.
        for c in 0..3 {
            data[OFF_W1 + c * NEDO_WIDTH + c] = 1.0;
            data[OFF_W1 + c * NEDO_WIDTH + (c + 3)] = -1.0;
            data[OFF_W2 + c * NEDO_WIDTH + c] = 1.0;
            data[OFF_W2 + (c + 3) * NEDO_WIDTH + c] = -1.0;
            data[OFF_W2 + c * NEDO_WIDTH + (c + 3)] = -1.0;
            data[OFF_W2 + (c + 3) * NEDO_WIDTH + (c + 3)] = 1.0;
        }
        for i in 0..NEDO_WIDTH {
            data[OFF_GAMMA1 + i] = 1.0;
            data[OFF_BETA1 + i] = 0.0;
        }

        // 1-ring fine message passing residual.
        for c in 0..6 {
            data[OFF_PROJ_W + c * NEDO_WIDTH + c] = 0.25;
        }

        // L1 Coarse V-cycle (silu(+x) - silu(-x) = x).
        for c in 0..3 {
            data[OFF_WC1_W + c * NEDO_WIDTH + c] = 1.0;
            data[OFF_WC1_W + (c + 3) * NEDO_WIDTH + (c + 3)] = 1.0;
            data[OFF_WC2_W + c * NEDO_WIDTH + c] = 0.15;
            data[OFF_WC2_W + (c + 3) * NEDO_WIDTH + c] = -0.15;
            data[OFF_WC2_W + c * NEDO_WIDTH + (c + 3)] = -0.15;
            data[OFF_WC2_W + (c + 3) * NEDO_WIDTH + (c + 3)] = 0.15;
        }

        // L2 Super-cluster V-cycle.
        for c in 0..3 {
            data[OFF_WS1_W + c * NEDO_WIDTH + c] = 1.0;
            data[OFF_WS1_W + (c + 3) * NEDO_WIDTH + (c + 3)] = 1.0;
            data[OFF_WS2_W + c * NEDO_WIDTH + c] = 0.10;
            data[OFF_WS2_W + (c + 3) * NEDO_WIDTH + c] = -0.10;
            data[OFF_WS2_W + c * NEDO_WIDTH + (c + 3)] = -0.10;
            data[OFF_WS2_W + (c + 3) * NEDO_WIDTH + (c + 3)] = 0.10;
        }

        // Decoder head: dir = tanh(-gain * r_ln).
        let gain = 2.0_f32;
        for c in 0..3 {
            data[OFF_D1_W + c * NEDO_WIDTH + c] = 1.0;
            data[OFF_D1_W + (c + 3) * NEDO_WIDTH + (c + 3)] = 1.0;
            data[OFF_D2_W + c * 4 + c] = -gain;
            data[OFF_D2_W + (c + 3) * 4 + c] = gain;
        }

        // Scale controller: 2 * tanh(z * 0.5) - 1 = 0 => steady step scale.
        let z_neutral = 1.098_612_3_f32;
        data[OFF_S2_B] = z_neutral;
        data[OFF_S2_B + 1] = z_neutral;
        data[OFF_S2_B + 2] = z_neutral;

        Self {
            data,
            initial_scale: NEDO_INITIAL_SCALE,
            norm_eps: NEDO_NORM_EPS,
        }
    }

    /// Decodes a little-endian packed `f16` weight blob (`26,768` bytes).
    pub fn from_f16_bytes(bytes: &[u8]) -> Result<Self, NeuralDeformError> {
        if bytes.len() != NEDO_F16_BYTES {
            return Err(NeuralDeformError::InvalidWeightByteLength {
                expected: NEDO_F16_BYTES,
                actual: bytes.len(),
            });
        }
        let mut data = Vec::with_capacity(NEDO_TOTAL_WEIGHTS);
        for chunk in bytes.chunks_exact(2) {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            data.push(f16_to_f32(bits));
        }
        Ok(Self {
            data,
            initial_scale: NEDO_INITIAL_SCALE,
            norm_eps: NEDO_NORM_EPS,
        })
    }

    /// Encodes weights as little-endian packed `f16` bytes (`26,768` bytes).
    #[must_use]
    pub fn to_f16_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(NEDO_F16_BYTES);
        for &val in self.data.iter().take(NEDO_TOTAL_WEIGHTS) {
            out.extend_from_slice(&f32_to_f16(val).to_le_bytes());
        }
        out
    }

    /// Decodes a little-endian `f32` weight blob (`53,536` bytes).
    pub fn from_f32_bytes(bytes: &[u8]) -> Result<Self, NeuralDeformError> {
        if bytes.len() != NEDO_F32_BYTES {
            return Err(NeuralDeformError::InvalidWeightByteLength {
                expected: NEDO_F32_BYTES,
                actual: bytes.len(),
            });
        }
        let mut data = Vec::with_capacity(NEDO_TOTAL_WEIGHTS);
        for chunk in bytes.chunks_exact(4) {
            data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(Self {
            data,
            initial_scale: NEDO_INITIAL_SCALE,
            norm_eps: NEDO_NORM_EPS,
        })
    }

    /// Encodes weights as little-endian `f32` bytes (`53,536` bytes).
    #[must_use]
    pub fn to_f32_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(NEDO_F32_BYTES);
        for &val in self.data.iter().take(NEDO_TOTAL_WEIGHTS) {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    /// Quantizes all weights through `f16` and back to `f32` (matching GPU `shader-f16` SRAM).
    #[must_use]
    pub fn quantized_f16(&self) -> Self {
        let bytes = self.to_f16_bytes();
        Self::from_f16_bytes(&bytes).unwrap_or_else(|_| self.clone())
    }

    /// Loads the embedded pre-trained Tiny-NeDO v3 3-level V-cycle FP16 weight table
    /// (`26,768` bytes / `13,384` scalar parameters).
    #[must_use]
    pub fn trained_v3() -> Self {
        const EMBEDDED_F16: &[u8] = include_bytes!("../assets/tiny_nedo_v3_w32.f16.bin");
        Self::from_f16_bytes(EMBEDDED_F16)
            .expect("embedded tiny_nedo_v3_w32.f16.bin is valid 26,768-byte FP16 table")
    }
}

/// 3-level V-cycle graph hierarchy (`Fine -> Cluster -> Super-Cluster`) in CSR format,
/// supporting deterministic `i32` fixed-point restriction (`POOL_SCALE = 4096.0`) and
/// prolongation matching `tiny_nedo_v2_f16_subgroups.wgsl` and `tiny_nedo_v3_super.wgsl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VcycleClusterHierarchy {
    pub num_verts: usize,
    pub csr_row_ptr: Vec<u32>,
    pub csr_neighbors: Vec<u32>,
    pub num_clusters: usize,
    pub cluster_id: Vec<u32>,
    pub cluster_inv_size: Vec<f32>,
    pub coarse_row_ptr: Vec<u32>,
    pub coarse_neighbors: Vec<u32>,
    pub num_supers: usize,
    pub super_id: Vec<u32>,
    pub super_inv_size: Vec<f32>,
    pub super_row_ptr: Vec<u32>,
    pub super_neighbors: Vec<u32>,
}

impl VcycleClusterHierarchy {
    /// Builds a deterministic 3-level CSR hierarchy from mesh edges via BFS graph coarsening.
    #[must_use]
    pub fn from_mesh_edges(
        num_verts: usize,
        edges: &[[u32; 2]],
        cluster_target_size: usize,
        super_target_size: usize,
    ) -> Self {
        let (csr_row_ptr, csr_neighbors) = build_csr_from_edges(num_verts, edges, true);
        let (cluster_id, num_clusters, cluster_inv_size) = coarsen_bfs(
            num_verts,
            &csr_row_ptr,
            &csr_neighbors,
            cluster_target_size.max(2),
        );

        let mut coarse_edges = Vec::new();
        for &[a, b] in edges {
            let ca = cluster_id[a as usize];
            let cb = cluster_id[b as usize];
            if ca != cb {
                coarse_edges.push([ca, cb]);
            }
        }
        let (coarse_row_ptr, coarse_neighbors) =
            build_csr_from_edges(num_clusters, &coarse_edges, true);

        let (super_id, num_supers, super_inv_size) = coarsen_bfs(
            num_clusters,
            &coarse_row_ptr,
            &coarse_neighbors,
            super_target_size.max(2),
        );

        let mut super_edges = Vec::new();
        for c in 0..num_clusters {
            let sa = super_id[c];
            let start = coarse_row_ptr[c] as usize;
            let end = coarse_row_ptr[c + 1] as usize;
            for &nb in &coarse_neighbors[start..end] {
                let sb = super_id[nb as usize];
                if sa != sb {
                    super_edges.push([sa, sb]);
                }
            }
        }
        let (super_row_ptr, super_neighbors) = build_csr_from_edges(num_supers, &super_edges, true);

        Self {
            num_verts,
            csr_row_ptr,
            csr_neighbors,
            num_clusters,
            cluster_id,
            cluster_inv_size,
            coarse_row_ptr,
            coarse_neighbors,
            num_supers,
            super_id,
            super_inv_size,
            super_row_ptr,
            super_neighbors,
        }
    }

    /// Deterministically pools fine per-vertex features (`[num_verts * W]`) into cluster
    /// fixed-point `i32` accumulators (`[num_clusters * W]`) using `POOL_SCALE = 4096.0`.
    #[must_use]
    pub fn restrict_fine_to_coarse_fixed(&self, v_buf: &[f32]) -> Vec<i32> {
        let mut coarse_acc = Vec::with_capacity(self.num_clusters * NEDO_WIDTH);
        self.restrict_fine_to_coarse_fixed_into(v_buf, &mut coarse_acc);
        coarse_acc
    }

    fn restrict_fine_to_coarse_fixed_into(&self, v_buf: &[f32], coarse_acc: &mut Vec<i32>) {
        coarse_acc.clear();
        coarse_acc.resize(self.num_clusters * NEDO_WIDTH, 0);
        for i in 0..self.num_verts {
            let cid = self.cluster_id[i] as usize;
            let v_base = i * NEDO_WIDTH;
            let c_base = cid * NEDO_WIDTH;
            for o in 0..NEDO_WIDTH {
                let q = (v_buf[v_base + o] * NEDO_POOL_SCALE).round() as i32;
                coarse_acc[c_base + o] = coarse_acc[c_base + o].wrapping_add(q);
            }
        }
    }

    /// Deterministically pools cluster features (`[num_clusters * W]`) into super-cluster
    /// fixed-point `i32` accumulators (`[num_supers * W]`) using `POOL_SCALE = 4096.0`.
    #[must_use]
    pub fn restrict_coarse_to_super_fixed(&self, coarse_h: &[f32]) -> Vec<i32> {
        let mut super_acc = Vec::with_capacity(self.num_supers * NEDO_WIDTH);
        self.restrict_coarse_to_super_fixed_into(coarse_h, &mut super_acc);
        super_acc
    }

    fn restrict_coarse_to_super_fixed_into(&self, coarse_h: &[f32], super_acc: &mut Vec<i32>) {
        super_acc.clear();
        super_acc.resize(self.num_supers * NEDO_WIDTH, 0);
        for c in 0..self.num_clusters {
            let sid = self.super_id[c] as usize;
            let c_base = c * NEDO_WIDTH;
            let s_base = sid * NEDO_WIDTH;
            for o in 0..NEDO_WIDTH {
                let q = (coarse_h[c_base + o] * NEDO_POOL_SCALE).round() as i32;
                super_acc[s_base + o] = super_acc[s_base + o].wrapping_add(q);
            }
        }
    }
}

fn build_csr_from_edges(
    num_nodes: usize,
    edges: &[[u32; 2]],
    include_self: bool,
) -> (Vec<u32>, Vec<u32>) {
    let mut adj: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); num_nodes];
    if include_self {
        for (i, set) in adj.iter_mut().enumerate() {
            set.insert(i as u32);
        }
    }
    for &[a, b] in edges {
        let ia = a as usize;
        let ib = b as usize;
        if ia < num_nodes && ib < num_nodes {
            adj[ia].insert(b);
            adj[ib].insert(a);
        }
    }
    let mut row_ptr = Vec::with_capacity(num_nodes + 1);
    let mut neighbors = Vec::new();
    row_ptr.push(0);
    for set in adj {
        neighbors.extend(set);
        row_ptr.push(neighbors.len() as u32);
    }
    (row_ptr, neighbors)
}

fn coarsen_bfs(
    num_nodes: usize,
    row_ptr: &[u32],
    neighbors: &[u32],
    target_size: usize,
) -> (Vec<u32>, usize, Vec<f32>) {
    if num_nodes == 0 {
        return (Vec::new(), 0, Vec::new());
    }
    let mut cluster_id = vec![u32::MAX; num_nodes];
    let mut counts = Vec::new();
    let mut queue = VecDeque::new();

    for seed in 0..num_nodes {
        if cluster_id[seed] != u32::MAX {
            continue;
        }
        let cid = counts.len() as u32;
        cluster_id[seed] = cid;
        let mut count = 1_usize;
        queue.clear();
        queue.push_back(seed);

        while let Some(u) = queue.pop_front() {
            if count >= target_size {
                break;
            }
            let start = row_ptr[u] as usize;
            let end = row_ptr[u + 1] as usize;
            for &nb in &neighbors[start..end] {
                let nb_idx = nb as usize;
                if cluster_id[nb_idx] == u32::MAX {
                    cluster_id[nb_idx] = cid;
                    count += 1;
                    queue.push_back(nb_idx);
                    if count >= target_size {
                        break;
                    }
                }
            }
        }
        counts.push(1.0 / (count as f32));
    }
    let num_clusters = counts.len();
    (cluster_id, num_clusters, counts)
}

/// Exact 64-bit `(hi: u32, lo: u32)` two's-complement fixed-point scalar accumulator
/// matching `grad_fix_add` and `grad_fix_to_f32` in `physics_grad.wgsl`.
///
/// Integer addition modulo $2^{64}$ is strictly associative and commutative, so the
/// accumulated gradient is bit-identical regardless of constraint/pair iteration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DeterministicFixedPointGrad64 {
    pub hi: u32,
    pub lo: u32,
    pub overflow_or_nan: bool,
}

impl DeterministicFixedPointGrad64 {
    /// Zero-initialized accumulator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            hi: 0,
            lo: 0,
            overflow_or_nan: false,
        }
    }

    /// Resets the accumulator to zero.
    pub fn clear(&mut self) {
        self.hi = 0;
        self.lo = 0;
        self.overflow_or_nan = false;
    }

    /// Adds `round(c * 2^32)` in 64-bit two's complement fixed point.
    pub fn add(&mut self, c: f32) {
        if c == 0.0 {
            return;
        }
        let m = c.abs();
        if !m.is_finite() || m >= GRAD_FIX_LIMIT {
            self.overflow_or_nan = true;
            return;
        }
        let hm = m.floor();
        let frac_scaled = (f64::from(m - hm) * 4_294_967_296.0).round() as u64;
        let mut hi = (hm as u32).wrapping_add((frac_scaled >> 32) as u32);
        let mut lo = frac_scaled as u32;
        if c < 0.0 {
            hi = (!hi).wrapping_add(u32::from(lo == 0));
            lo = 0_u32.wrapping_sub(lo);
        }
        let (new_lo, carry) = self.lo.overflowing_add(lo);
        self.lo = new_lo;
        self.hi = self.hi.wrapping_add(hi).wrapping_add(u32::from(carry));
    }

    /// Converts the 64-bit fixed-point value `(hi, lo)` in units of $2^{-32}$ back to `f32`.
    #[must_use]
    pub fn to_f32(self) -> f32 {
        if self.overflow_or_nan {
            return f32::NAN;
        }
        let neg = (self.hi & 0x8000_0000) != 0;
        let (h, l) = if neg {
            (
                (!self.hi).wrapping_add(u32::from(self.lo == 0)),
                0_u32.wrapping_sub(self.lo),
            )
        } else {
            (self.hi, self.lo)
        };
        let r = (h as f32) + (l as f32) * (1.0 / 4_294_967_296.0);
        if neg { -r } else { r }
    }
}

/// 3D vector accumulator backed by three [`DeterministicFixedPointGrad64`] components.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Vec3GradAcc64 {
    pub x: DeterministicFixedPointGrad64,
    pub y: DeterministicFixedPointGrad64,
    pub z: DeterministicFixedPointGrad64,
}

impl Vec3GradAcc64 {
    /// Clears all three component accumulators.
    pub fn clear(&mut self) {
        self.x.clear();
        self.y.clear();
        self.z.clear();
    }

    /// Adds a 3D gradient contribution deterministically.
    pub fn add_vec3(&mut self, g: Vec3) {
        self.x.add(g.x);
        self.y.add(g.y);
        self.z.add(g.z);
    }

    /// Resolves the accumulated 3D gradient to `Vec3`.
    #[must_use]
    pub fn to_vec3(self) -> Vec3 {
        Vec3::new(self.x.to_f32(), self.y.to_f32(), self.z.to_f32())
    }
}

/// Separating plane certificate between two primitive simplices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeparatingPlane {
    pub normal: Vec3,
    pub gap: f32,
    pub support: Vec3,
}

impl Default for SeparatingPlane {
    fn default() -> Self {
        Self {
            normal: Vec3::ZERO,
            gap: 0.0,
            support: Vec3::ZERO,
        }
    }
}

/// Broadphase VT and EE pair index lists returned by [`PlanarDatSolver::find_broadphase_pairs`].
pub type BroadphasePairLists = (Vec<(u32, u32)>, Vec<(u32, u32)>);

#[derive(Clone, Copy, Debug)]
struct SapVertex {
    p: Vec3,
    idx: u32,
}

#[derive(Clone, Copy, Debug)]
struct SapFace {
    lo: Vec3,
    hi: Vec3,
    face_idx: u32,
    a: u32,
    b: u32,
    c: u32,
}

#[derive(Clone, Copy, Debug)]
struct SapEdge {
    lo: Vec3,
    hi: Vec3,
    edge_idx: u32,
    v0: u32,
    v1: u32,
}

#[derive(Debug, Clone, Default)]
struct PlanarDatBroadphaseScratch {
    sap_verts: Vec<SapVertex>,
    nonfinite_verts: Vec<SapVertex>,
    sap_faces: Vec<SapFace>,
    nonfinite_faces: Vec<SapFace>,
    sap_edges: Vec<SapEdge>,
    nonfinite_edges: Vec<SapEdge>,
}

/// Planar-DAT (Divide-and-Truncate) Vertex-Triangle + Edge-Edge separating-plane solver
/// guaranteeing zero self-intersection when stepping candidate vertex displacements.
///
/// Adapted from `planar_dat.wgsl` and NeDO `collision/separators.py` & `collision/dat.py` (Apache-2.0).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlanarDatSolver {
    /// Safety margin factor `gamma in (0, 1]` (default `0.9`).
    pub gamma: f32,
    /// Per-substep motion radius clamp (0 disables clamp).
    pub safe_radius: f32,
}

impl Default for PlanarDatSolver {
    fn default() -> Self {
        Self {
            gamma: 0.9,
            safe_radius: 0.1,
        }
    }
}

impl PlanarDatSolver {
    /// Creates a Planar-DAT solver with given truncation gamma and motion budget radius.
    #[must_use]
    pub const fn new(gamma: f32, safe_radius: f32) -> Self {
        Self { gamma, safe_radius }
    }

    /// Certifies a candidate separating axis between segment `(a, b)` and triangle `(c, d, e)`.
    #[must_use]
    pub fn certify(
        best: SeparatingPlane,
        axis: Vec3,
        a: Vec3,
        b: Vec3,
        c: Vec3,
        d: Vec3,
        e: Vec3,
    ) -> SeparatingPlane {
        let len = axis.length();
        if len <= 1.0e-9 {
            return best;
        }
        let n = axis / len;
        let pa = n.dot(a - c);
        let pb = n.dot(b - c);
        let pd = n.dot(d - c);
        let pe = n.dot(e - c);
        let gap = pa.min(pb) - 0.0_f32.max(pd.max(pe));
        if gap > best.gap {
            let peak = if pe > pd { e } else { d };
            let sup = if pd.max(pe) > 0.0 { peak } else { c };
            return SeparatingPlane {
                normal: n,
                gap,
                support: sup,
            };
        }
        let reverse = 0.0_f32.min(pd.min(pe)) - pa.max(pb);
        if reverse > best.gap {
            let low = if pe < pd { e } else { d };
            let sup = if pd.min(pe) < 0.0 { low } else { c };
            return SeparatingPlane {
                normal: -n,
                gap: reverse,
                support: sup,
            };
        }
        best
    }

    /// Truncates proposed per-vertex displacements `deltas` in-place so every VT and EE
    /// pair remains separated by its certified dividing plane (`t in [0, 1]`).
    ///
    /// Returns the per-vertex truncation fractions `t_i in [0, 1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn truncate_displacements(
        &self,
        candidate: &[Vec3],
        deltas: &mut [Vec3],
        faces: &[[u32; 3]],
        vt_pairs: &[(u32, u32)],
        edges: &[[u32; 2]],
        ee_pairs: &[(u32, u32)],
        blocked: Option<&[bool]>,
    ) -> Vec<f32> {
        let mut frac = Vec::with_capacity(candidate.len());
        self.truncate_displacements_into(
            candidate, deltas, faces, vt_pairs, edges, ee_pairs, blocked, &mut frac,
        );
        frac
    }

    #[allow(clippy::too_many_arguments)]
    fn truncate_displacements_into(
        &self,
        candidate: &[Vec3],
        deltas: &mut [Vec3],
        faces: &[[u32; 3]],
        vt_pairs: &[(u32, u32)],
        edges: &[[u32; 2]],
        ee_pairs: &[(u32, u32)],
        blocked: Option<&[bool]>,
        frac: &mut Vec<f32>,
    ) {
        let n = candidate.len();
        frac.clear();
        frac.resize(n, 1.0_f32);
        if let Some(blk) = blocked {
            for (i, &is_blocked) in blk.iter().enumerate().take(n) {
                if is_blocked {
                    frac[i] = 0.0;
                }
            }
        }

        // 1. Vertex-Triangle (VT) separation truncation
        for &(v_u32, f_u32) in vt_pairs {
            let v = v_u32 as usize;
            let [fa, fb, fc] = faces[f_u32 as usize];
            let (ia, ib, ic) = (fa as usize, fb as usize, fc as usize);
            let p = candidate[v];
            let a = candidate[ia];
            let b = candidate[ib];
            let c = candidate[ic];
            let eps = pair_eps(p, a, b, c);
            let closest = closest_point_on_triangle(p, a, b, c);
            let mut sep = Self::certify(SeparatingPlane::default(), p - closest, p, p, a, b, c);
            if sep.gap < 2.0 * eps {
                let face_n = (b - a).cross(c - a);
                sep = Self::certify(sep, face_n, p, p, a, b, c);
                sep = Self::certify(sep, segment_delta(p, a, b), p, p, a, b, c);
                sep = Self::certify(sep, segment_delta(p, b, c), p, p, a, b, c);
                sep = Self::certify(sep, segment_delta(p, c, a), p, p, a, b, c);
            }
            if sep.gap <= 0.0 {
                continue;
            }
            let normal = sep.normal;
            let dv = deltas[v];
            let da = deltas[ia];
            let db = deltas[ib];
            let dc = deltas[ic];
            let pos = (-normal.dot(dv)).max(0.0);
            let neg = normal
                .dot(da)
                .max(normal.dot(db))
                .max(normal.dot(dc))
                .max(0.0);
            let plane = division_plane(sep, pos, neg, eps);

            frac[v] = frac[v].min(plane_truncation_t(p, dv, normal, plane, self.gamma, eps));
            frac[ia] = frac[ia].min(plane_truncation_t(a, da, -normal, plane, self.gamma, eps));
            frac[ib] = frac[ib].min(plane_truncation_t(b, db, -normal, plane, self.gamma, eps));
            frac[ic] = frac[ic].min(plane_truncation_t(c, dc, -normal, plane, self.gamma, eps));
        }

        // 2. Edge-Edge (EE) separation truncation
        for &(e0_u32, e1_u32) in ee_pairs {
            let ea = edges[e0_u32 as usize];
            let eb = edges[e1_u32 as usize];
            let (ia, ib, ic, id) = (
                ea[0] as usize,
                ea[1] as usize,
                eb[0] as usize,
                eb[1] as usize,
            );
            let a = candidate[ia];
            let b = candidate[ib];
            let c = candidate[ic];
            let d = candidate[id];
            let (s, t) = seg_seg_st(a, b, c, d);
            let axis = a.lerp(b, s) - c.lerp(d, t);
            let eps = pair_eps(a, b, c, d);
            let mut sep = Self::certify(SeparatingPlane::default(), axis, a, b, c, d, d);
            if sep.gap < 2.0 * eps {
                sep = Self::certify(sep, (b - a).cross(d - c), a, b, c, d, d);
                sep = Self::certify(sep, segment_delta(a, c, d), a, b, c, d, d);
                sep = Self::certify(sep, segment_delta(b, c, d), a, b, c, d, d);
                sep = Self::certify(sep, segment_delta(c, a, b), a, b, c, d, d);
                sep = Self::certify(sep, segment_delta(d, a, b), a, b, c, d, d);
            }
            if sep.gap <= 0.0 {
                continue;
            }
            let normal = sep.normal;
            let da = deltas[ia];
            let db = deltas[ib];
            let dc = deltas[ic];
            let dd = deltas[id];
            let pos = (-normal.dot(da)).max(-normal.dot(db)).max(0.0);
            let neg = normal.dot(dc).max(normal.dot(dd)).max(0.0);
            let plane = division_plane(sep, pos, neg, eps);

            frac[ia] = frac[ia].min(plane_truncation_t(a, da, normal, plane, self.gamma, eps));
            frac[ib] = frac[ib].min(plane_truncation_t(b, db, normal, plane, self.gamma, eps));
            frac[ic] = frac[ic].min(plane_truncation_t(c, dc, -normal, plane, self.gamma, eps));
            frac[id] = frac[id].min(plane_truncation_t(d, dd, -normal, plane, self.gamma, eps));
        }

        for i in 0..n {
            let mut d = deltas[i] * frac[i];
            if self.safe_radius > 0.0 {
                let len = d.length();
                if len > self.safe_radius {
                    d *= self.safe_radius / len;
                }
            }
            deltas[i] = d;
        }
    }

    /// Finds candidate non-adjacent VT and EE pairs within `query_radius` using 1D X-axis
    /// Sweep-and-Prune (SAP) broadphase, returning exact deterministic sorted pair lists.
    #[must_use]
    pub fn find_broadphase_pairs(
        positions: &[Vec3],
        faces: &[[u32; 3]],
        face_torn: &[bool],
        edges: &[[u32; 2]],
        query_radius: f32,
    ) -> BroadphasePairLists {
        let mut scratch = PlanarDatBroadphaseScratch::default();
        let mut vt_pairs = Vec::new();
        let mut ee_pairs = Vec::new();
        Self::find_broadphase_pairs_into(
            positions,
            faces,
            face_torn,
            edges,
            query_radius,
            &mut scratch,
            &mut vt_pairs,
            &mut ee_pairs,
        );
        (vt_pairs, ee_pairs)
    }

    #[allow(clippy::too_many_arguments)]
    fn find_broadphase_pairs_into(
        positions: &[Vec3],
        faces: &[[u32; 3]],
        face_torn: &[bool],
        edges: &[[u32; 2]],
        query_radius: f32,
        scratch: &mut PlanarDatBroadphaseScratch,
        vt_pairs: &mut Vec<(u32, u32)>,
        ee_pairs: &mut Vec<(u32, u32)>,
    ) {
        vt_pairs.clear();
        ee_pairs.clear();
        if !query_radius.is_finite() || query_radius < 0.0 {
            return;
        }
        let r2 = query_radius * query_radius;
        let r_pad = Vec3::splat(query_radius);

        // 1. Vertex-Triangle (VT) 1D X-axis SAP
        let sap_verts = &mut scratch.sap_verts;
        let nonfinite_verts = &mut scratch.nonfinite_verts;
        sap_verts.clear();
        nonfinite_verts.clear();
        if sap_verts.capacity() < positions.len() {
            sap_verts.reserve(positions.len());
        }
        for (v_idx, &p) in positions.iter().enumerate() {
            let entry = SapVertex {
                p,
                idx: v_idx as u32,
            };
            if p.is_finite() {
                sap_verts.push(entry);
            } else {
                nonfinite_verts.push(entry);
            }
        }
        sap_verts.sort_unstable_by(|u, v| u.p.x.total_cmp(&v.p.x).then_with(|| u.idx.cmp(&v.idx)));

        let sap_faces = &mut scratch.sap_faces;
        let nonfinite_faces = &mut scratch.nonfinite_faces;
        sap_faces.clear();
        nonfinite_faces.clear();
        if sap_faces.capacity() < faces.len() {
            sap_faces.reserve(faces.len());
        }
        for (f_idx, &[a, b, c]) in faces.iter().enumerate() {
            if face_torn.get(f_idx).copied().unwrap_or(false) {
                continue;
            }
            let pa = positions[a as usize];
            let pb = positions[b as usize];
            let pc = positions[c as usize];
            let lo = pa.min(pb).min(pc) - r_pad;
            let hi = pa.max(pb).max(pc) + r_pad;
            let entry = SapFace {
                lo,
                hi,
                face_idx: f_idx as u32,
                a,
                b,
                c,
            };
            if lo.is_finite() && hi.is_finite() {
                sap_faces.push(entry);
            } else {
                nonfinite_faces.push(entry);
            }
        }
        sap_faces.sort_unstable_by(|u, v| {
            u.lo.x
                .total_cmp(&v.lo.x)
                .then_with(|| u.face_idx.cmp(&v.face_idx))
        });

        // Vertices are 0-width points in X, so `face.lo.x <= v.x <= face.hi.x` needs one cursor.
        let mut v_start = 0_usize;
        for f in sap_faces.iter() {
            while v_start < sap_verts.len() && sap_verts[v_start].p.x < f.lo.x {
                v_start += 1;
            }
            let pa = positions[f.a as usize];
            let pb = positions[f.b as usize];
            let pc = positions[f.c as usize];
            for v in &sap_verts[v_start..] {
                if v.p.x > f.hi.x {
                    break;
                }
                if v.p.y < f.lo.y || v.p.y > f.hi.y || v.p.z < f.lo.z || v.p.z > f.hi.z {
                    continue;
                }
                if v.idx == f.a || v.idx == f.b || v.idx == f.c {
                    continue;
                }
                let q = closest_point_on_triangle(v.p, pa, pb, pc);
                if v.p.distance_squared(q) <= r2 {
                    vt_pairs.push((v.idx, f.face_idx));
                }
            }
        }

        // Safe fallback for any non-finite vertex or face AABB (zero cost in normal runs).
        if !nonfinite_verts.is_empty() || !nonfinite_faces.is_empty() {
            let mut test_vt = |v: SapVertex, f: &SapFace| {
                if v.idx == f.a || v.idx == f.b || v.idx == f.c {
                    return;
                }
                if v.p.cmplt(f.lo).any() || v.p.cmpgt(f.hi).any() {
                    return;
                }
                let pa = positions[f.a as usize];
                let pb = positions[f.b as usize];
                let pc = positions[f.c as usize];
                let q = closest_point_on_triangle(v.p, pa, pb, pc);
                if v.p.distance_squared(q) <= r2 {
                    vt_pairs.push((v.idx, f.face_idx));
                }
            };
            for &v in nonfinite_verts.iter() {
                for f in sap_faces.iter().chain(nonfinite_faces.iter()) {
                    test_vt(v, f);
                }
            }
            for f in nonfinite_faces.iter() {
                for &v in sap_verts.iter() {
                    test_vt(v, f);
                }
            }
        }
        vt_pairs.sort_unstable();

        // 2. Edge-Edge (EE) 1D X-axis SAP
        // Sorting by un-expanded `lo.x` guarantees that for j > i, `e_j.lo.x >= e_i.lo.x`,
        // so X-overlap reduces to `e_j.lo.x <= e_i.hi.x + query_radius`.
        let sap_edges = &mut scratch.sap_edges;
        let nonfinite_edges = &mut scratch.nonfinite_edges;
        sap_edges.clear();
        nonfinite_edges.clear();
        if sap_edges.capacity() < edges.len() {
            sap_edges.reserve(edges.len());
        }
        for (e_idx, &[v0, v1]) in edges.iter().enumerate() {
            let p0 = positions[v0 as usize];
            let q0 = positions[v1 as usize];
            let lo = p0.min(q0);
            let hi = p0.max(q0);
            let entry = SapEdge {
                lo,
                hi,
                edge_idx: e_idx as u32,
                v0,
                v1,
            };
            if lo.is_finite() && hi.is_finite() {
                sap_edges.push(entry);
            } else {
                nonfinite_edges.push(entry);
            }
        }
        sap_edges.sort_unstable_by(|u, v| {
            u.lo.x
                .total_cmp(&v.lo.x)
                .then_with(|| u.edge_idx.cmp(&v.edge_idx))
        });

        for i in 0..sap_edges.len() {
            let e0 = sap_edges[i];
            let lo0_pad = e0.lo - r_pad;
            let hi0_pad = e0.hi + r_pad;
            let p0 = positions[e0.v0 as usize];
            let q0 = positions[e0.v1 as usize];
            for &e1 in &sap_edges[(i + 1)..] {
                if e1.lo.x > hi0_pad.x {
                    break;
                }
                if e0.v0 == e1.v0 || e0.v0 == e1.v1 || e0.v1 == e1.v0 || e0.v1 == e1.v1 {
                    continue;
                }
                if hi0_pad.y < e1.lo.y
                    || e1.hi.y < lo0_pad.y
                    || hi0_pad.z < e1.lo.z
                    || e1.hi.z < lo0_pad.z
                {
                    continue;
                }
                let p1 = positions[e1.v0 as usize];
                let q1 = positions[e1.v1 as usize];
                let (a, b, pa, qa, pb, qb) = if e0.edge_idx < e1.edge_idx {
                    (e0.edge_idx, e1.edge_idx, p0, q0, p1, q1)
                } else {
                    (e1.edge_idx, e0.edge_idx, p1, q1, p0, q0)
                };
                let (s, t) = seg_seg_st(pa, qa, pb, qb);
                if pa.lerp(qa, s).distance_squared(pb.lerp(qb, t)) <= r2 {
                    ee_pairs.push((a, b));
                }
            }
        }

        if !nonfinite_edges.is_empty() {
            let mut test_ee = |e0: SapEdge, e1: SapEdge| {
                if e0.v0 == e1.v0 || e0.v0 == e1.v1 || e0.v1 == e1.v0 || e0.v1 == e1.v1 {
                    return;
                }
                let lo0_pad = e0.lo - r_pad;
                let hi0_pad = e0.hi + r_pad;
                if hi0_pad.cmplt(e1.lo).any() || e1.hi.cmplt(lo0_pad).any() {
                    return;
                }
                let p0 = positions[e0.v0 as usize];
                let q0 = positions[e0.v1 as usize];
                let p1 = positions[e1.v0 as usize];
                let q1 = positions[e1.v1 as usize];
                let (a, b, pa, qa, pb, qb) = if e0.edge_idx < e1.edge_idx {
                    (e0.edge_idx, e1.edge_idx, p0, q0, p1, q1)
                } else {
                    (e1.edge_idx, e0.edge_idx, p1, q1, p0, q0)
                };
                let (s, t) = seg_seg_st(pa, qa, pb, qb);
                if pa.lerp(qa, s).distance_squared(pb.lerp(qb, t)) <= r2 {
                    ee_pairs.push((a, b));
                }
            };
            for (idx, &nf) in nonfinite_edges.iter().enumerate() {
                for &f in sap_edges.iter() {
                    test_ee(nf, f);
                }
                for &nf2 in &nonfinite_edges[(idx + 1)..] {
                    test_ee(nf, nf2);
                }
            }
        }
        ee_pairs.sort_unstable();
    }
}

fn plane_truncation_t(v: Vec3, dv: Vec3, n: Vec3, plane: Vec3, gamma: f32, eps: f32) -> f32 {
    let s0 = n.dot(v - plane) - eps;
    let s1 = s0 + n.dot(dv);
    if s0 < 0.0 {
        return if s1 >= s0 { 1.0 } else { 0.0 };
    }
    if s1 >= 0.0 {
        return 1.0;
    }
    ((s0 / (s0 - s1).max(1.0e-20)) * gamma).clamp(0.0, 1.0)
}

fn pair_eps(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> f32 {
    let scale = a.abs().max(b.abs()).max(c.abs()).max(d.abs());
    (4.768_371_6e-7 * scale.max_element()).max(1.0e-6)
}

fn division_plane(s: SeparatingPlane, pos: f32, neg: f32, eps: f32) -> Vec3 {
    let mut ratio = 0.5_f32;
    if s.gap >= 2.0 * eps && pos + neg > 0.0 {
        let lo = (eps / s.gap).max(0.05);
        ratio = (neg / (pos + neg)).clamp(lo, 1.0 - lo);
    }
    s.support + (ratio * s.gap) * s.normal
}

fn segment_delta(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.dot(ab).max(1.0e-18)).clamp(0.0, 1.0);
    p - a - ab * t
}

fn seg_seg_st(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (f32, f32) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);
    let mut s = 0.0_f32;
    let mut t = 0.0_f32;
    if a <= 1.0e-12 && e <= 1.0e-12 {
        return (0.0, 0.0);
    }
    if a <= 1.0e-12 {
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = d1.dot(r);
        if e <= 1.0e-12 {
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            if denom > 1.0e-12 {
                s = ((b * f - c * e) / denom).clamp(0.0, 1.0);
            }
            t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
        }
    }
    (s, t)
}

/// Outcome from [`AnisotropicClothMembrane::apply_plastic_and_tear`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TearPlasticReport {
    pub newly_torn_faces: usize,
    pub plastic_relaxed_faces: usize,
    pub severed_hinges: usize,
}

/// Anisotropic Neo-Hookean cloth membrane with warp/weft stiffness, dihedral hinge
/// bending, quadratic aerodynamic drag/lift, elastoplastic `Dm^-1` yield, and live tearing.
///
/// Mirrors `physics_grad.wgsl` and `tear_plastic.wgsl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnisotropicClothMembrane {
    pub faces: Vec<[u32; 3]>,
    pub face_torn: Vec<bool>,
    /// Packed 2x2 rest inverse edge matrix `Dm^-1 = [m00, m01, m10, m11]`.
    pub face_dm_inv: Vec<[f32; 4]>,
    pub face_area: Vec<f32>,
    /// Dihedral bending hinges `(opp_a, opp_b, edge_v0, edge_v1)`.
    pub hinges: Vec<[u32; 4]>,
    pub hinge_weight: Vec<f32>,
    /// Unique mesh edges `(v0, v1)`.
    pub edges: Vec<[u32; 2]>,
    pub mu: f32,
    pub bulk: f32,
    pub stretch_slope: f32,
    pub warp_scale: f32,
    pub weft_scale: f32,
    pub wind_vel: Vec3,
    pub aero_drag: f32,
    pub aero_lift: f32,
    pub enable_tear: bool,
    pub enable_plastic: bool,
    pub yield_thresh: f32,
    pub yield_rate: f32,
    pub tear_thresh: f32,
    pub min_dm_scale: f32,
}

impl AnisotropicClothMembrane {
    /// Builds an anisotropic cloth membrane from rest vertex positions and triangles.
    #[must_use]
    pub fn from_rest_mesh(
        rest_positions: &[Vec3],
        faces: Vec<[u32; 3]>,
        mu: f32,
        bulk: f32,
    ) -> Self {
        let mut face_dm_inv = Vec::with_capacity(faces.len());
        let mut face_area = Vec::with_capacity(faces.len());
        let mut edge_to_opps: std::collections::BTreeMap<(u32, u32), Vec<u32>> =
            std::collections::BTreeMap::new();

        for &[i0, i1, i2] in &faces {
            let x0 = rest_positions[i0 as usize];
            let x1 = rest_positions[i1 as usize];
            let x2 = rest_positions[i2 as usize];
            let e1 = x1 - x0;
            let e2 = x2 - x0;
            let area = 0.5 * e1.cross(e2).length();
            face_area.push(area);

            // Orthonormal local 2D rest basis (u_axis, v_axis) in triangle plane
            let u_axis = e1.normalize_or_zero();
            let normal = e1.cross(e2).normalize_or_zero();
            let v_axis = normal.cross(u_axis).normalize_or_zero();

            let dm00 = e1.dot(u_axis);
            let dm10 = e1.dot(v_axis);
            let dm01 = e2.dot(u_axis);
            let dm11 = e2.dot(v_axis);
            let det = dm00 * dm11 - dm01 * dm10;
            let inv = if det.abs() > 1.0e-12 {
                let id = 1.0 / det;
                [dm11 * id, -dm01 * id, -dm10 * id, dm00 * id]
            } else {
                [1.0, 0.0, 0.0, 1.0]
            };
            face_dm_inv.push(inv);

            for (u, v, opp) in [(i0, i1, i2), (i1, i2, i0), (i2, i0, i1)] {
                let key = if u < v { (u, v) } else { (v, u) };
                edge_to_opps.entry(key).or_default().push(opp);
            }
        }

        let mut edges = Vec::with_capacity(edge_to_opps.len());
        let mut hinges = Vec::new();
        let mut hinge_weight = Vec::new();
        for ((e0, e1), opps) in edge_to_opps {
            edges.push([e0, e1]);
            if opps.len() == 2 {
                let edge_len = rest_positions[e0 as usize]
                    .distance(rest_positions[e1 as usize])
                    .max(1.0e-4);
                hinges.push([opps[0], opps[1], e0, e1]);
                hinge_weight.push(0.05 * edge_len);
            }
        }

        Self {
            face_torn: vec![false; faces.len()],
            faces,
            face_dm_inv,
            face_area,
            hinges,
            hinge_weight,
            edges,
            mu,
            bulk,
            stretch_slope: 1.0,
            warp_scale: 1.0,
            weft_scale: 1.0,
            wind_vel: Vec3::ZERO,
            aero_drag: 0.0,
            aero_lift: 0.0,
            enable_tear: false,
            enable_plastic: false,
            yield_thresh: 1.15,
            yield_rate: 0.35,
            tear_thresh: 1.8,
            min_dm_scale: 0.25,
        }
    }

    /// Evaluates elastic membrane, warp/weft fiber, aerodynamic, and dihedral bending
    /// gradients into deterministic 64-bit fixed-point vertex accumulators.
    pub fn accumulate_gradients(
        &self,
        candidate: &[Vec3],
        vel_curr: &[Vec3],
        grad_acc: &mut [Vec3GradAcc64],
    ) {
        let warp_s = if self.warp_scale > 0.0 {
            self.warp_scale
        } else {
            1.0
        };
        let weft_s = if self.weft_scale > 0.0 {
            self.weft_scale
        } else {
            1.0
        };
        let base_s = warp_s.min(weft_s);
        let mu_eff = self.mu * base_s;
        let bulk_eff = self.bulk * base_s;
        let ku = self.mu * (warp_s - base_s).max(0.0);
        let kv = self.mu * (weft_s - base_s).max(0.0);

        for (fi, &f) in self.faces.iter().enumerate() {
            let area = self.face_area[fi];
            if area <= 0.0 || self.face_torn[fi] {
                continue;
            }
            let x0 = candidate[f[0] as usize];
            let a = candidate[f[1] as usize] - x0;
            let b = candidate[f[2] as usize] - x0;
            let dm = self.face_dm_inv[fi];

            let f0 = a * dm[0] + b * dm[1];
            let f1 = a * dm[2] + b * dm[3];
            let cr = f0.cross(f1);
            let det = cr.dot(cr);
            let ratio = det.max(1.0e-20).sqrt();
            let deriv = if det < 1.0e-20 {
                self.stretch_slope * base_s
            } else {
                (bulk_eff * (ratio - 1.0) - mu_eff) / (2.0 * ratio)
            };

            let mut p0 = area * (mu_eff * f0 + (2.0 * deriv) * f1.cross(cr));
            let mut p1 = area * (mu_eff * f1 + (2.0 * deriv) * cr.cross(f0));

            if ku > 0.0 {
                let l0 = f0.length().max(1.0e-6);
                p0 += (area * ku * (1.0 - 1.0 / l0)) * f0;
            }
            if kv > 0.0 {
                let l1 = f1.length().max(1.0e-6);
                p1 += (area * kv * (1.0 - 1.0 / l1)) * f1;
            }

            let g1 = p0 * dm[0] + p1 * dm[2];
            let g2 = p0 * dm[1] + p1 * dm[3];

            let mut g_aero = Vec3::ZERO;
            if self.aero_drag > 0.0 {
                let n_raw = a.cross(b);
                let n_len = n_raw.length();
                if n_len > 1.0e-7 {
                    let n_hat = n_raw / n_len;
                    let cur_area = 0.5 * n_len;
                    let v_face = (vel_curr[f[0] as usize]
                        + vel_curr[f[1] as usize]
                        + vel_curr[f[2] as usize])
                        * (1.0 / 3.0);
                    let mut v_rel = self.wind_vel - v_face;
                    let v_mag = v_rel.length();
                    if v_mag > 25.0 {
                        v_rel *= 25.0 / v_mag;
                    }
                    let vn = v_rel.dot(n_hat);
                    let v_tan = v_rel - vn * n_hat;
                    let f_drag = (self.aero_drag * cur_area * vn.abs() * vn) * n_hat;
                    let f_lift = (self.aero_lift * cur_area * v_mag.min(25.0)) * v_tan;
                    g_aero = -(1.0 / 3.0) * (f_drag + f_lift);
                }
            }

            grad_acc[f[0] as usize].add_vec3(-g1 - g2 + g_aero);
            grad_acc[f[1] as usize].add_vec3(g1 + g_aero);
            grad_acc[f[2] as usize].add_vec3(g2 + g_aero);
        }

        for (hi, &h) in self.hinges.iter().enumerate() {
            let hw = self.hinge_weight[hi];
            if hw <= 0.0 {
                continue;
            }
            let x0 = candidate[h[0] as usize];
            let x1 = candidate[h[1] as usize];
            let x2 = candidate[h[2] as usize];
            let x3 = candidate[h[3] as usize];
            let a = x2 - x0;
            let b = x3 - x0;
            let c = x3 - x1;
            let d = x2 - x1;
            let first = a.cross(b);
            let second = c.cross(d);
            let edge = x3 - x2;
            let al = first.length();
            let bl = second.length();
            let el = edge.length();
            if al >= 1.0e-6 && bl >= 1.0e-6 && el >= 1.0e-6 {
                let n1 = first / al;
                let n2 = second / bl;
                let t = edge / el;
                let cr = n1.cross(n2);
                let ca = n1.dot(n2);
                let sa = t.dot(cr);
                let angle = sa.atan2(ca);
                let sc = hw * angle / (ca * ca + sa * sa).max(1.0e-12);
                let dc = -sa * sc;
                let ds = ca * sc;
                let g1 = normal_deriv(n1, al, dc * n2 + ds * n2.cross(t));
                let g2 = normal_deriv(n2, bl, dc * n1 + ds * t.cross(n1));
                let ge = normal_deriv(t, el, ds * cr);
                let ga = b.cross(g1);
                let gb = g1.cross(a);
                let gc = d.cross(g2);
                let gd = g2.cross(c);
                grad_acc[h[0] as usize].add_vec3(-ga - gb);
                grad_acc[h[1] as usize].add_vec3(-gc - gd);
                grad_acc[h[2] as usize].add_vec3(ga + gd - ge);
                grad_acc[h[3] as usize].add_vec3(gb + gc + ge);
            }
        }
    }

    /// Evaluates per-triangle fiber stretch for live tearing and elastoplastic `Dm^-1` yield.
    pub fn apply_plastic_and_tear(&mut self, pos_curr: &[Vec3]) -> TearPlasticReport {
        let mut report = TearPlasticReport::default();

        for (fi, &f) in self.faces.iter().enumerate() {
            if self.face_area[fi] <= 0.0 || self.face_torn[fi] {
                continue;
            }
            let x0 = pos_curr[f[0] as usize];
            let a = pos_curr[f[1] as usize] - x0;
            let b = pos_curr[f[2] as usize] - x0;
            let dm = self.face_dm_inv[fi];
            let f0 = a * dm[0] + b * dm[1];
            let f1 = a * dm[2] + b * dm[3];
            let max_stretch = f0.length().max(f1.length());

            if self.enable_tear && max_stretch > self.tear_thresh {
                self.face_area[fi] = 0.0;
                self.face_torn[fi] = true;
                report.newly_torn_faces += 1;
                continue;
            }

            if self.enable_plastic && max_stretch > self.yield_thresh {
                let excess = max_stretch - self.yield_thresh;
                let relax = 1.0 / (1.0 + self.yield_rate * excess);
                let next = [dm[0] * relax, dm[1] * relax, dm[2] * relax, dm[3] * relax];
                let n0 = (next[0] * next[0] + next[1] * next[1]).sqrt();
                let n1 = (next[2] * next[2] + next[3] * next[3]).sqrt();
                if n0 > self.min_dm_scale && n1 > self.min_dm_scale {
                    self.face_dm_inv[fi] = next;
                    report.plastic_relaxed_faces += 1;
                }
            }
        }

        if self.enable_tear {
            for (hi, &h) in self.hinges.iter().enumerate() {
                if self.hinge_weight[hi] <= 0.0 {
                    continue;
                }
                let e_len = pos_curr[h[3] as usize].distance(pos_curr[h[2] as usize]);
                let opp_len = pos_curr[h[1] as usize].distance(pos_curr[h[0] as usize]);
                if opp_len > e_len * 2.8 {
                    self.hinge_weight[hi] = 0.0;
                    report.severed_hinges += 1;
                }
            }
        }

        report
    }
}

#[inline]
fn normal_deriv(n: Vec3, len: f32, g: Vec3) -> Vec3 {
    (g - n * n.dot(g)) / len
}

/// Cosserat / discrete elastic rod model with axial stretch, discrete curvature bending,
/// and normal-to-strand cross-wind aerodynamic flutter (`rod_grad.wgsl`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CosseratElasticRod {
    pub segments: Vec<[u32; 2]>,
    /// `(rest_len, k_stretch)` per segment.
    pub segment_meta: Vec<[f32; 2]>,
    /// Triplets `(v0, v1, v2)` along strand.
    pub bends: Vec<[u32; 3]>,
    /// `(k_bend, l0, l1)` per bend triplet.
    pub bend_meta: Vec<[f32; 3]>,
    pub wind_vel: Vec3,
    pub wind_drag_coeff: f32,
}

impl CosseratElasticRod {
    /// Constructs a Cosserat elastic rod from chains of vertex indices.
    #[must_use]
    pub fn from_chains(
        rest_positions: &[Vec3],
        chains: &[Vec<u32>],
        k_stretch: f32,
        k_bend: f32,
    ) -> Self {
        let mut segments = Vec::new();
        let mut segment_meta = Vec::new();
        let mut bends = Vec::new();
        let mut bend_meta = Vec::new();

        for chain in chains {
            for win in chain.windows(2) {
                let a = win[0];
                let b = win[1];
                let len = rest_positions[a as usize]
                    .distance(rest_positions[b as usize])
                    .max(1.0e-5);
                segments.push([a, b]);
                segment_meta.push([len, k_stretch]);
            }
            for win in chain.windows(3) {
                let v0 = win[0];
                let v1 = win[1];
                let v2 = win[2];
                let l0 = rest_positions[v0 as usize]
                    .distance(rest_positions[v1 as usize])
                    .max(1.0e-5);
                let l1 = rest_positions[v1 as usize]
                    .distance(rest_positions[v2 as usize])
                    .max(1.0e-5);
                bends.push([v0, v1, v2]);
                bend_meta.push([k_bend, l0, l1]);
            }
        }

        Self {
            segments,
            segment_meta,
            bends,
            bend_meta,
            wind_vel: Vec3::ZERO,
            wind_drag_coeff: 0.0,
        }
    }

    /// Accumulates axial stretch, cross-wind drag, and discrete curvature bending gradients.
    pub fn accumulate_gradients(
        &self,
        candidate: &[Vec3],
        vel_curr: &[Vec3],
        grad_acc: &mut [Vec3GradAcc64],
    ) {
        for (idx, &[v0, v1]) in self.segments.iter().enumerate() {
            let [rest_len, k_stretch] = self.segment_meta[idx];
            let x0 = candidate[v0 as usize];
            let x1 = candidate[v1 as usize];
            let e = x1 - x0;
            let len = e.length();
            if len > 1.0e-7 {
                let dir = e / len;
                let f_s = k_stretch * (len - rest_len) * dir;
                let mut g_aero = Vec3::ZERO;
                if self.wind_drag_coeff > 0.0 {
                    let vm = 0.5 * (vel_curr[v0 as usize] + vel_curr[v1 as usize]);
                    let mut v_rel = self.wind_vel - vm;
                    let vm_len = v_rel.length();
                    if vm_len > 20.0 {
                        v_rel *= 20.0 / vm_len;
                    }
                    let v_perp = v_rel - v_rel.dot(dir) * dir;
                    let f_w = (self.wind_drag_coeff * rest_len)
                        * (v_perp * v_perp.length() + 0.25 * v_rel);
                    g_aero = -0.5 * f_w;
                }
                grad_acc[v0 as usize].add_vec3(-f_s + g_aero);
                grad_acc[v1 as usize].add_vec3(f_s + g_aero);
            }
        }

        for (idx, &[v0, v1, v2]) in self.bends.iter().enumerate() {
            let [kb, l0, l1] = self.bend_meta[idx];
            let x0 = candidate[v0 as usize];
            let x1 = candidate[v1 as usize];
            let x2 = candidate[v2 as usize];
            let inv0 = 1.0 / l0.max(1.0e-5);
            let inv1 = 1.0 / l1.max(1.0e-5);
            let t0 = (x1 - x0) * inv0;
            let t1 = (x2 - x1) * inv1;
            let kappa = t1 - t0;
            let g0 = (kb * inv0) * kappa;
            let g2 = (kb * inv1) * kappa;
            let g1 = -g0 - g2;
            grad_acc[v0 as usize].add_vec3(g0);
            grad_acc[v1 as usize].add_vec3(g1);
            grad_acc[v2 as usize].add_vec3(g2);
        }
    }
}

/// Volumetric Smith et al. (2018) Stable Neo-Hookean tetrahedral elasticity (`tet_grad.wgsl`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VolumetricTetElasticity {
    pub tets: Vec<[u32; 4]>,
    /// 3 rows of `Dm^-1` per tetrahedron.
    pub tet_dm_inv: Vec<[Vec3; 3]>,
    /// `(rest_volume, mu, lambda)` per tetrahedron.
    pub tet_mat: Vec<[f32; 3]>,
}

impl VolumetricTetElasticity {
    /// Builds tetrahedral elasticity data from rest positions and index quadruples.
    #[must_use]
    pub fn from_rest_tets(rest_positions: &[Vec3], tets: Vec<[u32; 4]>, mu: f32, lam: f32) -> Self {
        let mut tet_dm_inv = Vec::with_capacity(tets.len());
        let mut tet_mat = Vec::with_capacity(tets.len());

        for &[i0, i1, i2, i3] in &tets {
            let x0 = rest_positions[i0 as usize];
            let d1 = rest_positions[i1 as usize] - x0;
            let d2 = rest_positions[i2 as usize] - x0;
            let d3 = rest_positions[i3 as usize] - x0;

            let det = d1.dot(d2.cross(d3));
            let vol = (det.abs() / 6.0).max(1.0e-8);
            let inv_det = if det.abs() > 1.0e-12 { 1.0 / det } else { 0.0 };
            // Columns of Dm = [d1, d2, d3]; rows of Dm^-1 are cross products / det
            let r0 = d2.cross(d3) * inv_det;
            let r1 = d3.cross(d1) * inv_det;
            let r2 = d1.cross(d2) * inv_det;
            tet_dm_inv.push([r0, r1, r2]);
            tet_mat.push([vol, mu, lam]);
        }

        Self {
            tets,
            tet_dm_inv,
            tet_mat,
        }
    }

    /// Accumulates Stable Neo-Hookean tetrahedral nodal gradients.
    pub fn accumulate_gradients(&self, candidate: &[Vec3], grad_acc: &mut [Vec3GradAcc64]) {
        for (ti, &t) in self.tets.iter().enumerate() {
            let x0 = candidate[t[0] as usize];
            let d1 = candidate[t[1] as usize] - x0;
            let d2 = candidate[t[2] as usize] - x0;
            let d3 = candidate[t[3] as usize] - x0;
            let [r0, r1, r2] = self.tet_dm_inv[ti];

            let f0 = d1 * r0.x + d2 * r1.x + d3 * r2.x;
            let f1 = d1 * r0.y + d2 * r1.y + d3 * r2.y;
            let f2 = d1 * r0.z + d2 * r1.z + d3 * r2.z;

            let c0 = f1.cross(f2);
            let c1 = f2.cross(f0);
            let c2 = f0.cross(f1);
            let j_det = f0.dot(c0);

            let [vol, mu, lam] = self.tet_mat[ti];
            let scale_j = lam * (j_det - 1.0 - mu / lam.max(1.0e-6));

            let p0 = vol * (mu * f0 + scale_j * c0);
            let p1 = vol * (mu * f1 + scale_j * c1);
            let p2 = vol * (mu * f2 + scale_j * c2);

            let g1 = p0 * r0.x + p1 * r0.y + p2 * r0.z;
            let g2 = p0 * r1.x + p1 * r1.y + p2 * r1.z;
            let g3 = p0 * r2.x + p1 * r2.y + p2 * r2.z;

            grad_acc[t[0] as usize].add_vec3(-g1 - g2 - g3);
            grad_acc[t[1] as usize].add_vec3(g1);
            grad_acc[t[2] as usize].add_vec3(g2);
            grad_acc[t[3] as usize].add_vec3(g3);
        }
    }
}

/// Rigid collider primitive supported by [`TwoWayRigidCoupling`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RigidColliderKind {
    Off,
    Sphere,
    OrientedBox,
}

/// Rigid body coupled two-way with deformable vertices (`rigid_couple.wgsl`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CoupledRigidBody {
    pub position: Vec3,
    pub inv_mass: f32,
    pub velocity: Vec3,
    pub radius: f32,
    pub orientation: Quat,
    pub angular_velocity: Vec3,
    pub inv_inertia: f32,
    pub box_half_extents: Vec3,
    pub kind: RigidColliderKind,
}

impl CoupledRigidBody {
    /// Evaluates `(outward_normal, signed_distance)` at world point `p`.
    #[must_use]
    pub fn eval_sdf(&self, p: Vec3) -> (Vec3, f32) {
        let rel = p - self.position;
        if self.kind != RigidColliderKind::OrientedBox {
            let d = rel.length().max(1.0e-6);
            return (rel / d, d - self.radius);
        }
        let lp = self.orientation.conjugate() * rel;
        let q = lp.abs() - self.box_half_extents;
        let sgn = Vec3::new(
            if lp.x >= 0.0 { 1.0 } else { -1.0 },
            if lp.y >= 0.0 { 1.0 } else { -1.0 },
            if lp.z >= 0.0 { 1.0 } else { -1.0 },
        );
        let out_v = q.max(Vec3::ZERO);
        let out_d = out_v.length();
        let (dist, ln) = if out_d > 1.0e-7 {
            (out_d, sgn * (out_v / out_d))
        } else if q.x >= q.y && q.x >= q.z {
            (q.x, Vec3::new(sgn.x, 0.0, 0.0))
        } else if q.y >= q.z {
            (q.y, Vec3::new(0.0, sgn.y, 0.0))
        } else {
            (q.z, Vec3::new(0.0, 0.0, sgn.z))
        };
        let wn = (self.orientation * ln).normalize_or_zero();
        (wn, dist)
    }
}

/// Two-way rigid-deformable contact coupling using Newton's 3rd-law reaction forces (`+F`)
/// and contact lever-arm torques (`r x F`) (`rigid_couple.wgsl`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TwoWayRigidCoupling {
    pub bodies: Vec<CoupledRigidBody>,
    /// Fixed-point force/torque accumulators per body (`[fx, fy, fz, tx, ty, tz]`).
    pub rigid_acc_fixed: Vec<[i32; 6]>,
    pub contact_r: f32,
    pub sdf_k: f32,
    pub friction: f32,
    pub impulse_gain: f32,
    pub floor_y: f32,
    pub restitution: f32,
    pub lin_damp: f32,
    pub ang_damp: f32,
}

impl TwoWayRigidCoupling {
    /// Creates a two-way coupling container for the given rigid bodies.
    #[must_use]
    pub fn new(bodies: Vec<CoupledRigidBody>) -> Self {
        let n = bodies.len();
        Self {
            bodies,
            rigid_acc_fixed: vec![[0; 6]; n],
            contact_r: 0.02,
            sdf_k: 5000.0,
            friction: 0.3,
            impulse_gain: 1.0,
            floor_y: 0.0,
            restitution: 0.25,
            lin_damp: 0.2,
            ang_damp: 0.2,
        }
    }

    /// Clears accumulated per-body forces and torques.
    pub fn clear_forces(&mut self) {
        for acc in &mut self.rigid_acc_fixed {
            *acc = [0; 6];
        }
    }

    /// Evaluates contact gradients on deformable vertices and accumulates equal-and-opposite
    /// reaction forces (`+F`) and torques (`r x F`) onto dynamic rigid bodies.
    pub fn accumulate_contact_forces(
        &mut self,
        candidate: &[Vec3],
        pos_curr: &[Vec3],
        dt: f32,
        grad_acc: &mut [Vec3GradAcc64],
    ) {
        let eps = (0.01 * dt).max(1.0e-6);
        for i in 0..candidate.len() {
            let x = candidate[i];
            let xp = pos_curr[i];
            for (bi, b) in self.bodies.iter().enumerate() {
                if b.kind == RigidColliderKind::Off {
                    continue;
                }
                let (n, dist) = b.eval_sdf(x);
                let pen = (self.contact_r - dist).max(0.0);
                if pen <= 0.0 {
                    continue;
                }
                let r_arm = x - b.position;
                let surf_v = b.velocity + b.angular_velocity.cross(r_arm);
                let rel_u = (x - xp) - dt * surf_v;

                let load = 3.0 * self.sdf_k * pen * pen;
                let mut g_col = -load * n;
                let u_t = rel_u - rel_u.dot(n) * n;
                let s = u_t.length();
                if s > 1.0e-8 && self.friction > 0.0 {
                    let dpsi = if s < eps {
                        (2.0 * s) / eps - (s * s) / (eps * eps)
                    } else {
                        1.0
                    };
                    g_col += (self.friction * load * dpsi / s) * u_t;
                }

                grad_acc[i].add_vec3(g_col);

                if b.inv_mass > 0.0 {
                    let f_rb =
                        (g_col * self.impulse_gain).clamp(Vec3::splat(-400.0), Vec3::splat(400.0));
                    let tau_rb = r_arm
                        .cross(f_rb)
                        .clamp(Vec3::splat(-200.0), Vec3::splat(200.0));
                    let acc = &mut self.rigid_acc_fixed[bi];
                    acc[0] += (f_rb.x * RIGID_FORCE_SCALE).round() as i32;
                    acc[1] += (f_rb.y * RIGID_FORCE_SCALE).round() as i32;
                    acc[2] += (f_rb.z * RIGID_FORCE_SCALE).round() as i32;
                    acc[3] += (tau_rb.x * RIGID_FORCE_SCALE).round() as i32;
                    acc[4] += (tau_rb.y * RIGID_FORCE_SCALE).round() as i32;
                    acc[5] += (tau_rb.z * RIGID_FORCE_SCALE).round() as i32;
                }
            }
        }
    }

    /// Integrates all dynamic rigid bodies via symplectic Euler with floor contact.
    pub fn integrate_bodies(&mut self, dt: f32, gravity: f32) {
        let inv_s = 1.0 / RIGID_FORCE_SCALE;
        let damp_l = (-self.lin_damp * dt).exp();
        let damp_a = (-self.ang_damp * dt).exp();

        for (bi, b) in self.bodies.iter_mut().enumerate() {
            if b.kind == RigidColliderKind::Off || b.inv_mass <= 0.0 {
                continue;
            }
            let acc = self.rigid_acc_fixed[bi];
            let f_ext = Vec3::new(acc[0] as f32, acc[1] as f32, acc[2] as f32) * inv_s;
            let tau_ext = Vec3::new(acc[3] as f32, acc[4] as f32, acc[5] as f32) * inv_s;

            let mut v =
                b.velocity * damp_l + dt * (f_ext * b.inv_mass + Vec3::new(0.0, -gravity, 0.0));
            let mut w = b.angular_velocity * damp_a + dt * (tau_ext * b.inv_inertia);
            v = v.clamp(Vec3::splat(-8.0), Vec3::splat(8.0));
            w = w.clamp(Vec3::splat(-10.0), Vec3::splat(10.0));

            let mut pos = b.position + dt * v;
            let min_y = if b.kind == RigidColliderKind::OrientedBox {
                b.box_half_extents.length() * 0.65
            } else {
                b.radius
            };
            if pos.y < self.floor_y + min_y {
                pos.y = self.floor_y + min_y;
                if v.y < 0.0 {
                    v.y = -v.y * self.restitution;
                }
                v.x *= 0.92;
                v.z *= 0.92;
                w *= 0.94;
            }

            let q = b.orientation;
            let dq = Quat::from_xyzw(
                0.5 * dt * (w.x * q.w + w.y * q.z - w.z * q.y),
                0.5 * dt * (-w.x * q.z + w.y * q.w + w.z * q.x),
                0.5 * dt * (w.x * q.y - w.y * q.x + w.z * q.w),
                0.5 * dt * (-w.x * q.x - w.y * q.y - w.z * q.z),
            );
            b.orientation =
                Quat::from_xyzw(q.x + dq.x, q.y + dq.y, q.z + dq.z, q.w + dq.w).normalize();
            b.position = pos;
            b.velocity = v;
            b.angular_velocity = w;
        }
    }
}

/// Result of querying a triangle mesh signed-distance field via solid-angle winding number.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MeshSdfSample {
    pub normal: Vec3,
    pub signed_distance: f32,
    pub winding_number: f32,
    pub closest_point: Vec3,
}

/// Baked 3D voxel SDF grid produced by [`SolidAngleMeshSdfBaker`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoxelSdfGrid {
    pub bmin: Vec3,
    pub bmax: Vec3,
    pub res: [usize; 3],
    /// Stored as `(nx, ny, nz, signed_distance)` per voxel in `z * res_y * res_x + y * res_x + x`.
    pub voxels: Vec<[f32; 4]>,
}

impl VoxelSdfGrid {
    /// Trilinearly interpolates `(normal, signed_distance)` inside the baked grid.
    #[must_use]
    pub fn sample_trilinear(&self, pos: Vec3) -> (Vec3, f32) {
        let size = (self.bmax - self.bmin).max(Vec3::splat(1.0e-6));
        let uvw = ((pos - self.bmin) / size).clamp(Vec3::ZERO, Vec3::ONE);
        let gx = (uvw.x * (self.res[0] as f32) - 0.5).clamp(0.0, (self.res[0] - 1) as f32);
        let gy = (uvw.y * (self.res[1] as f32) - 0.5).clamp(0.0, (self.res[1] - 1) as f32);
        let gz = (uvw.z * (self.res[2] as f32) - 0.5).clamp(0.0, (self.res[2] - 1) as f32);

        let x0 = gx.floor() as usize;
        let y0 = gy.floor() as usize;
        let z0 = gz.floor() as usize;
        let x1 = (x0 + 1).min(self.res[0] - 1);
        let y1 = (y0 + 1).min(self.res[1] - 1);
        let z1 = (z0 + 1).min(self.res[2] - 1);
        let tx = gx - (x0 as f32);
        let ty = gy - (y0 as f32);
        let tz = gz - (z0 as f32);

        let fetch = |x: usize, y: usize, z: usize| -> [f32; 4] {
            self.voxels[(z * self.res[1] + y) * self.res[0] + x]
        };
        let lerp4 = |a: [f32; 4], b: [f32; 4], t: f32| -> [f32; 4] {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
                a[3] + (b[3] - a[3]) * t,
            ]
        };

        let c00 = lerp4(fetch(x0, y0, z0), fetch(x1, y0, z0), tx);
        let c10 = lerp4(fetch(x0, y1, z0), fetch(x1, y1, z0), tx);
        let c01 = lerp4(fetch(x0, y0, z1), fetch(x1, y0, z1), tx);
        let c11 = lerp4(fetch(x0, y1, z1), fetch(x1, y1, z1), tx);
        let c0 = lerp4(c00, c10, ty);
        let c1 = lerp4(c01, c11, ty);
        let c = lerp4(c0, c1, tz);

        let n = Vec3::new(c[0], c[1], c[2]).normalize_or_zero();
        (n, c[3])
    }
}

/// Exact generalized winding-number (`|w| > 0.5`) and closest-point mesh-to-SDF baker
/// (`mesh_to_sdf.wgsl`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SolidAngleMeshSdfBaker;

impl SolidAngleMeshSdfBaker {
    /// Exact closest point on triangle `(a, b, c)` to query point `p` (Ericson RTCD).
    #[must_use]
    pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
        closest_point_on_triangle(p, a, b, c)
    }

    /// Signed solid angle of triangle `(a, b, c)` viewed from `p` (Van Oosterom & Strackee).
    #[must_use]
    pub fn triangle_solid_angle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
        let va = a - p;
        let vb = b - p;
        let vc = c - p;
        let la = va.length();
        let lb = vb.length();
        let lc = vc.length();
        let num = va.dot(vb.cross(vc));
        let den = la * lb * lc + va.dot(vb) * lc + vb.dot(vc) * la + vc.dot(va) * lb;
        2.0 * num.atan2(den)
    }

    /// Evaluates exact signed distance and generalized winding number (`|w| > 0.5 => inside`)
    /// at point `p` against a closed (or near-closed) triangle soup.
    #[must_use]
    pub fn query_point(p: Vec3, triangles: &[[Vec3; 3]]) -> MeshSdfSample {
        let mut best_d2 = f32::MAX;
        let mut best_q = Vec3::ZERO;
        let mut best_fn = Vec3::Y;
        let mut solid_sum = 0.0_f32;

        for &[a, b, c] in triangles {
            let q = closest_point_on_triangle(p, a, b, c);
            let d2 = p.distance_squared(q);
            if d2 < best_d2 {
                best_d2 = d2;
                best_q = q;
                let cr = (b - a).cross(c - a);
                let cl = cr.length();
                if cl > 1.0e-10 {
                    best_fn = cr / cl;
                }
            }
            solid_sum += Self::triangle_solid_angle(p, a, b, c);
        }

        let winding = solid_sum / (4.0 * std::f32::consts::PI);
        let inside = winding.abs() > 0.5;
        let dist = best_d2.max(0.0).sqrt();
        let signed_distance = if inside { -dist } else { dist };

        let normal = if dist > 1.0e-5 {
            let dir = (p - best_q) / dist;
            if inside { -dir } else { dir }
        } else {
            best_fn
        };

        MeshSdfSample {
            normal,
            signed_distance,
            winding_number: winding,
            closest_point: best_q,
        }
    }

    /// Bakes a 3D voxel SDF grid over `[bmin, bmax]` at resolution `res`.
    #[must_use]
    pub fn bake_voxel_grid(
        triangles: &[[Vec3; 3]],
        bmin: Vec3,
        bmax: Vec3,
        res: [usize; 3],
    ) -> VoxelSdfGrid {
        let rx = res[0].max(1);
        let ry = res[1].max(1);
        let rz = res[2].max(1);
        let voxel_sz = (bmax - bmin) / Vec3::new(rx as f32, ry as f32, rz as f32);
        let mut voxels = Vec::with_capacity(rx * ry * rz);

        for z in 0..rz {
            for y in 0..ry {
                for x in 0..rx {
                    let p = bmin
                        + (Vec3::new(x as f32, y as f32, z as f32) + Vec3::splat(0.5)) * voxel_sz;
                    let sample = Self::query_point(p, triangles);
                    voxels.push([
                        sample.normal.x,
                        sample.normal.y,
                        sample.normal.z,
                        sample.signed_distance,
                    ]);
                }
            }
        }

        VoxelSdfGrid {
            bmin,
            bmax,
            res: [rx, ry, rz],
            voxels,
        }
    }
}

fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1.0e-12);
        return a + v * ab;
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1.0e-12);
        return a + w * ac;
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1.0e-12);
        return b + w * (c - b);
    }

    let denom = 1.0 / (va + vb + vc).max(1.0e-12);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

/// Barycentric / stencil binding from a coarse simulation cage to a fine render vertex
/// (`upsample_cage.wgsl`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CageBinding {
    pub indices: [u32; 4],
    pub weights: [f32; 4],
    pub local_offset: Vec3,
}

/// Coarse-to-fine local orthonormal frame cage upsampler (`upsample_cage.wgsl`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CoarseToFineCageUpsampler {
    pub bindings: Vec<CageBinding>,
}

impl CoarseToFineCageUpsampler {
    /// Binds fine vertices onto the nearest coarse cage triangle with local `(t1, t2, n)` offsets.
    #[must_use]
    pub fn bind_to_coarse_triangles(
        fine_rest: &[Vec3],
        coarse_rest: &[Vec3],
        coarse_tris: &[[u32; 3]],
    ) -> Self {
        let mut bindings = Vec::with_capacity(fine_rest.len());

        for &fp in fine_rest {
            let mut best_d2 = f32::MAX;
            let mut best_tri = [0_u32; 3];
            let mut best_bary = [1.0_f32, 0.0, 0.0];
            let mut best_q = coarse_rest.first().copied().unwrap_or(Vec3::ZERO);

            for &tri in coarse_tris {
                let p0 = coarse_rest[tri[0] as usize];
                let p1 = coarse_rest[tri[1] as usize];
                let p2 = coarse_rest[tri[2] as usize];
                let q = closest_point_on_triangle(fp, p0, p1, p2);
                let d2 = fp.distance_squared(q);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_tri = tri;
                    best_q = q;
                    best_bary = barycentric_on_triangle(q, p0, p1, p2);
                }
            }

            let p0 = coarse_rest[best_tri[0] as usize];
            let p1 = coarse_rest[best_tri[1] as usize];
            let p2 = coarse_rest[best_tri[2] as usize];
            let (t1, t2, n) = local_tri_frame(p0, p1, p2);
            let rel = fp - best_q;
            let local_offset = Vec3::new(rel.dot(t1), rel.dot(t2), rel.dot(n));

            bindings.push(CageBinding {
                indices: [best_tri[0], best_tri[1], best_tri[2], best_tri[0]],
                weights: [best_bary[0], best_bary[1], best_bary[2], 0.0],
                local_offset,
            });
        }

        Self { bindings }
    }

    /// Evaluates skinned fine positions and normals from deformed coarse cage positions.
    pub fn upsample(&self, coarse_pos: &[Vec3], out_pos: &mut [Vec3], out_normal: &mut [Vec3]) {
        for (i, b) in self.bindings.iter().enumerate() {
            let p0 = coarse_pos[b.indices[0] as usize];
            let p1 = coarse_pos[b.indices[1] as usize];
            let p2 = coarse_pos[b.indices[2] as usize];
            let p3 = coarse_pos[b.indices[3] as usize];

            let (t1, t2, n) = local_tri_frame(p0, p1, p2);
            let base_p =
                b.weights[0] * p0 + b.weights[1] * p1 + b.weights[2] * p2 + b.weights[3] * p3;
            out_pos[i] =
                base_p + b.local_offset.x * t1 + b.local_offset.y * t2 + b.local_offset.z * n;
            out_normal[i] = n;
        }
    }
}

fn local_tri_frame(p0: Vec3, p1: Vec3, p2: Vec3) -> (Vec3, Vec3, Vec3) {
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let t1 = (e1 + Vec3::new(1.0e-8, 0.0, 0.0)).normalize();
    let n = (e1.cross(e2) + Vec3::new(0.0, 1.0e-8, 0.0)).normalize();
    let t2 = n.cross(t1);
    (t1, t2, n)
}

fn barycentric_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> [f32; 3] {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;
    let d00 = v0.dot(v0);
    let d01 = v0.dot(v1);
    let d11 = v1.dot(v1);
    let d20 = v2.dot(v0);
    let d21 = v2.dot(v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() <= 1.0e-12 {
        return [1.0, 0.0, 0.0];
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    let u = 1.0 - v - w;
    [u, v, w]
}

/// Summary telemetry emitted by [`TinyNedoDeformSolver::step`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct TinyNedoStepReport {
    pub iterations: u32,
    pub max_grad_norm: f32,
    pub min_dat_fraction: f32,
    pub tear_plastic: TearPlasticReport,
}

#[derive(Debug, Clone, Default)]
struct VcycleScratch {
    h0_buf: Vec<f32>,
    v_buf: Vec<f32>,
    coarse_acc: Vec<i32>,
    coarse_h: Vec<f32>,
    super_acc: Vec<i32>,
    super_h: Vec<f32>,
    super_out: Vec<f32>,
    coarse_out: Vec<f32>,
    deltas: Vec<Vec3>,
}

/// Reusable per-step / per-iteration scratch buffers for [`TinyNedoDeformSolver`]
/// (zero steady-state heap allocations inside [`TinyNedoDeformSolver::step`]).
#[derive(Debug, Clone, Default)]
pub struct TinyNedoScratch {
    inertial: Vec<Vec3>,
    candidate: Vec<Vec3>,
    grad_acc: Vec<Vec3GradAcc64>,
    grad: Vec<Vec3>,
    dat_frac: Vec<f32>,
    vt_pairs: Vec<(u32, u32)>,
    ee_pairs: Vec<(u32, u32)>,
    broadphase: PlanarDatBroadphaseScratch,
    vcycle: VcycleScratch,
}

impl PartialEq for TinyNedoScratch {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// Pure-Rust CPU reference solver stepping cloth, Cosserat rods, volumetric tets, and
/// two-way coupled rigid bodies deterministically via the Tiny-NeDO v3 3-level V-cycle
/// neural optimizer and Planar-DAT separating-plane safety.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TinyNedoDeformSolver {
    pub weights: TinyNedoV3Weights,
    pub hierarchy: VcycleClusterHierarchy,
    pub pos_curr: Vec<Vec3>,
    pub vel_curr: Vec<Vec3>,
    pub mass: Vec<f32>,
    pub pinned: Vec<bool>,
    pub last_grad: Vec<Vec3>,
    pub last_update: Vec<Vec3>,
    pub log_scale: Vec3,
    pub gravity: f32,
    pub damping: f32,
    pub floor_y: Option<f32>,
    pub planar_dat: PlanarDatSolver,
    pub broadphase_radius: f32,
    pub cloth: Option<AnisotropicClothMembrane>,
    pub rods: Option<CosseratElasticRod>,
    pub tets: Option<VolumetricTetElasticity>,
    pub rigid_coupling: Option<TwoWayRigidCoupling>,
    #[serde(skip)]
    scratch: TinyNedoScratch,
}

impl TinyNedoDeformSolver {
    /// Creates a new solver for `rest_positions` and topology `edges`.
    #[must_use]
    pub fn new(rest_positions: Vec<Vec3>, edges: &[[u32; 2]], weights: TinyNedoV3Weights) -> Self {
        let n = rest_positions.len();
        let hierarchy = VcycleClusterHierarchy::from_mesh_edges(n, edges, 6, 4);
        let init_ls = weights.initial_scale.max(TINY_F32).ln();
        Self {
            weights,
            hierarchy,
            pos_curr: rest_positions,
            vel_curr: vec![Vec3::ZERO; n],
            mass: vec![0.02; n],
            pinned: vec![false; n],
            last_grad: vec![Vec3::ZERO; n],
            last_update: vec![Vec3::ZERO; n],
            log_scale: Vec3::splat(init_ls),
            gravity: 9.81,
            damping: 2.0,
            floor_y: Some(0.0),
            planar_dat: PlanarDatSolver::default(),
            broadphase_radius: 0.04,
            cloth: None,
            rods: None,
            tets: None,
            rigid_coupling: None,
            scratch: TinyNedoScratch::default(),
        }
    }

    /// Pins a vertex at its current position.
    pub fn pin_vertex(&mut self, index: usize) {
        if index < self.pinned.len() {
            self.pinned[index] = true;
            self.vel_curr[index] = Vec3::ZERO;
        }
    }

    /// Advances the coupled deformable + rigid simulation by `dt` seconds using
    /// `iterations` Tiny-NeDO V-cycle optimization steps with Planar-DAT safety.
    pub fn step(&mut self, dt: f32, iterations: u32) -> TinyNedoStepReport {
        if !dt.is_finite() || dt <= 0.0 || self.pos_curr.is_empty() {
            return TinyNedoStepReport::default();
        }
        let Self {
            weights,
            hierarchy,
            pos_curr,
            vel_curr,
            mass,
            pinned,
            last_grad,
            last_update,
            log_scale,
            gravity,
            damping,
            floor_y,
            planar_dat,
            broadphase_radius,
            cloth,
            rods,
            tets,
            rigid_coupling,
            scratch,
        } = self;

        let n = pos_curr.len();
        let iters = iterations.max(1);
        let damp = (-*damping * dt).exp();
        let inv_dt2 = 1.0 / (dt * dt);

        // 1. Inertial target & initial candidate
        scratch.inertial.resize(n, Vec3::ZERO);
        scratch.candidate.clear();
        scratch.candidate.extend_from_slice(pos_curr);
        for (i, slot) in scratch.inertial.iter_mut().enumerate() {
            if pinned[i] {
                *slot = pos_curr[i];
            } else {
                *slot = pos_curr[i] + (dt * damp) * vel_curr[i];
            }
        }

        scratch.grad_acc.resize(n, Vec3GradAcc64::default());
        scratch.grad.resize(n, Vec3::ZERO);
        let mut max_grad_norm = 0.0_f32;
        let mut min_dat_fraction = 1.0_f32;

        // Broadphase VT + EE pairs for Planar-DAT self-collision safety
        if let Some(cloth_ref) = cloth.as_ref() {
            PlanarDatSolver::find_broadphase_pairs_into(
                &scratch.candidate,
                &cloth_ref.faces,
                &cloth_ref.face_torn,
                &cloth_ref.edges,
                *broadphase_radius,
                &mut scratch.broadphase,
                &mut scratch.vt_pairs,
                &mut scratch.ee_pairs,
            );
        } else {
            scratch.vt_pairs.clear();
            scratch.ee_pairs.clear();
        }

        for _ in 0..iters {
            for acc in &mut scratch.grad_acc {
                acc.clear();
            }

            if let Some(rc) = rigid_coupling.as_mut() {
                rc.clear_forces();
            }

            if let Some(cloth_ref) = cloth.as_ref() {
                cloth_ref.accumulate_gradients(&scratch.candidate, vel_curr, &mut scratch.grad_acc);
            }
            if let Some(rods_ref) = rods.as_ref() {
                rods_ref.accumulate_gradients(&scratch.candidate, vel_curr, &mut scratch.grad_acc);
            }
            if let Some(tets_ref) = tets.as_ref() {
                tets_ref.accumulate_gradients(&scratch.candidate, &mut scratch.grad_acc);
            }
            if let Some(rc) = rigid_coupling.as_mut() {
                rc.accumulate_contact_forces(&scratch.candidate, pos_curr, dt, &mut scratch.grad_acc);
            }

            for i in 0..n {
                if pinned[i] {
                    scratch.grad[i] = Vec3::ZERO;
                    continue;
                }
                let mut g = (mass[i] * inv_dt2) * (scratch.candidate[i] - scratch.inertial[i]);
                g.y += *gravity * mass[i];

                // Soft floor penalty
                if let Some(fy) = *floor_y {
                    let gap = scratch.candidate[i].y - fy;
                    let pen = (0.005 - gap).max(0.0);
                    if pen > 0.0 {
                        g.y -= 3.0 * 5000.0 * pen * pen;
                    }
                }

                g += scratch.grad_acc[i].to_vec3();
                scratch.grad[i] = g;
                max_grad_norm = max_grad_norm.max(g.length());
            }

            // 2. Tiny-NeDO v3 3-level V-cycle inference -> candidate delta
            let next_log_scale = eval_vcycle_into(
                weights,
                hierarchy,
                pinned,
                last_grad,
                last_update,
                *log_scale,
                &scratch.grad,
                &mut scratch.vcycle,
            );

            // 3. Planar-DAT VT + EE truncation + floor clamp
            if !scratch.vt_pairs.is_empty() || !scratch.ee_pairs.is_empty() {
                let (cloth_faces, cloth_edges) = cloth
                    .as_ref()
                    .map_or((&[][..], &[][..]), |c| (c.faces.as_slice(), c.edges.as_slice()));
                planar_dat.truncate_displacements_into(
                    &scratch.candidate,
                    &mut scratch.vcycle.deltas,
                    cloth_faces,
                    &scratch.vt_pairs,
                    cloth_edges,
                    &scratch.ee_pairs,
                    Some(pinned),
                    &mut scratch.dat_frac,
                );
                for &f in &scratch.dat_frac {
                    min_dat_fraction = min_dat_fraction.min(f);
                }
            }

            for i in 0..n {
                if pinned[i] {
                    last_grad[i] = Vec3::ZERO;
                    last_update[i] = Vec3::ZERO;
                    continue;
                }
                let mut next_p = scratch.candidate[i] + scratch.vcycle.deltas[i];
                if let Some(fy) = *floor_y
                    && next_p.y < fy
                {
                    next_p.y = fy;
                }
                let actual_delta = next_p - scratch.candidate[i];
                scratch.candidate[i] = next_p;
                last_grad[i] = scratch.grad[i];
                last_update[i] = actual_delta;
            }
            *log_scale = next_log_scale;
        }

        // 4. Finish substep: commit velocity & position, plastic/tear, rigid integration
        for (i, &cand_p) in scratch.candidate.iter().enumerate() {
            if pinned[i] {
                vel_curr[i] = Vec3::ZERO;
            } else {
                vel_curr[i] = (cand_p - pos_curr[i]) / dt;
                pos_curr[i] = cand_p;
            }
        }

        let tear_plastic = if let Some(cloth_mut) = cloth.as_mut() {
            cloth_mut.apply_plastic_and_tear(pos_curr)
        } else {
            TearPlasticReport::default()
        };

        if let Some(rc) = rigid_coupling.as_mut() {
            rc.integrate_bodies(dt, *gravity);
        }

        TinyNedoStepReport {
            iterations: iters,
            max_grad_norm,
            min_dat_fraction,
            tear_plastic,
        }
    }

    /// Runs the 3-level V-cycle Tiny-NeDO v3 forward pass matching `tiny_nedo_v2_f16_subgroups.wgsl`
    /// and `tiny_nedo_v3_super.wgsl`.
    #[must_use]
    pub fn eval_vcycle(&self, grad: &[Vec3]) -> (Vec<Vec3>, Vec3) {
        let mut scratch = VcycleScratch::default();
        let next_ls = eval_vcycle_into(
            &self.weights,
            &self.hierarchy,
            &self.pinned,
            &self.last_grad,
            &self.last_update,
            self.log_scale,
            grad,
            &mut scratch,
        );
        (scratch.deltas, next_ls)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_vcycle_into(
    weights: &TinyNedoV3Weights,
    hierarchy: &VcycleClusterHierarchy,
    pinned: &[bool],
    last_grad: &[Vec3],
    last_update: &[Vec3],
    log_scale: Vec3,
    grad: &[Vec3],
    scratch: &mut VcycleScratch,
) -> Vec3 {
    let n = grad.len();
    let w = &weights.data;
    if n == 0 {
        scratch.deltas.clear();
        return log_scale;
    }

    // Stage 1: reduce peak & RMS
    let mut g_peak = 0.0_f32;
    let mut free_count = 0.0_f32;
    for (i, &g) in grad.iter().enumerate() {
        if !pinned[i] {
            let ag = g.abs();
            g_peak = g_peak.max(ag.x).max(ag.y).max(ag.z);
            free_count += 1.0;
        }
    }
    let inv_gp = if g_peak > 0.0 { 1.0 / g_peak } else { 1.0 };
    let mut sq_sum = 0.0_f32;
    for (i, &g) in grad.iter().enumerate() {
        if !pinned[i] {
            let gs = g * inv_gp;
            sq_sum += gs.dot(gs);
        }
    }
    let mean_sq = sq_sum / (3.0 * free_count).max(1.0);
    let rms = (g_peak * mean_sq.max(TINY_F32).sqrt()).max(TINY_F32);
    let inv_rms = 1.0 / rms;
    let inv_scale = Vec3::ONE / log_scale.exp().max(Vec3::splat(TINY_F32));

    // Stage 2: nedo_encode
    scratch.h0_buf.resize(n * NEDO_WIDTH, 0.0);
    scratch.v_buf.resize(n * NEDO_WIDTH, 0.0);
    let h0_buf = &mut scratch.h0_buf;
    let v_buf = &mut scratch.v_buf;

    for (i, &grad_i) in grad.iter().enumerate() {
        let is_free = !pinned[i];
        let rg = if is_free { grad_i } else { Vec3::ZERO };
        let lg = if is_free { last_grad[i] } else { Vec3::ZERO };
        let lu = if is_free { last_update[i] } else { Vec3::ZERO };

        let f = [
            soft_clip(rg.x * inv_rms),
            soft_clip(rg.y * inv_rms),
            soft_clip(rg.z * inv_rms),
            soft_clip(lg.x * inv_rms),
            soft_clip(lg.y * inv_rms),
            soft_clip(lg.z * inv_rms),
            soft_clip(lu.x * inv_scale.x),
            soft_clip(lu.y * inv_scale.y),
            soft_clip(lu.z * inv_scale.z),
        ];

        let mut h1 = [0.0_f32; NEDO_WIDTH];
        for o in 0..NEDO_WIDTH {
            let mut acc = w[OFF_B1 + o];
            for k in 0..9 {
                acc += f[k] * w[OFF_W1 + k * NEDO_WIDTH + o];
            }
            h1[o] = silu(acc);
        }

        let mut h0 = [0.0_f32; NEDO_WIDTH];
        let mut mean = 0.0_f32;
        for o in 0..NEDO_WIDTH {
            let mut acc = w[OFF_B2 + o];
            for k in 0..NEDO_WIDTH {
                acc += h1[k] * w[OFF_W2 + k * NEDO_WIDTH + o];
            }
            h0[o] = acc;
            mean += acc;
        }
        mean *= 1.0 / (NEDO_WIDTH as f32);
        let mut var_sum = 0.0_f32;
        for &val in &h0 {
            let d = val - mean;
            var_sum += d * d;
        }
        let inv_std = 1.0 / (var_sum * (1.0 / (NEDO_WIDTH as f32)) + weights.norm_eps).sqrt();

        let base = i * NEDO_WIDTH;
        for o in 0..NEDO_WIDTH {
            let val = h0[o];
            h0_buf[base + o] = val;
            v_buf[base + o] = (val - mean) * inv_std * w[OFF_GAMMA1 + o] + w[OFF_BETA1 + o];
        }
    }

    // Stage 2b: nedo_restrict -> fixed-point cluster pooling
    hierarchy.restrict_fine_to_coarse_fixed_into(v_buf, &mut scratch.coarse_acc);

    // Stage 2c: nedo_coarse1
    let nc = hierarchy.num_clusters;
    scratch.coarse_h.resize(nc * NEDO_WIDTH, 0.0);
    let coarse_acc = &scratch.coarse_acc;
    let coarse_h = &mut scratch.coarse_h;
    for c in 0..nc {
        let start = hierarchy.coarse_row_ptr[c] as usize;
        let end = hierarchy.coarse_row_ptr[c + 1] as usize;
        let inv_deg = 1.0 / ((end - start).max(1) as f32);
        let mut cm = [0.0_f32; NEDO_WIDTH];
        for &nb in &hierarchy.coarse_neighbors[start..end] {
            let nb_idx = nb as usize;
            let nb_scale = hierarchy.cluster_inv_size[nb_idx] / NEDO_POOL_SCALE;
            let nb_base = nb_idx * NEDO_WIDTH;
            for o in 0..NEDO_WIDTH {
                cm[o] += (coarse_acc[nb_base + o] as f32) * nb_scale;
            }
        }
        for v in &mut cm {
            *v *= inv_deg;
        }
        let out_base = c * NEDO_WIDTH;
        for o in 0..NEDO_WIDTH {
            let mut acc = w[OFF_WC1_B + o];
            for k in 0..NEDO_WIDTH {
                acc += cm[k] * w[OFF_WC1_W + k * NEDO_WIDTH + o];
            }
            coarse_h[out_base + o] = silu(acc);
        }
    }

    // Stage 2c+: Tiny-NeDO v3 Level-2 Super-Cluster V-Cycle
    let ns = hierarchy.num_supers;
    if ns > 0 {
        hierarchy.restrict_coarse_to_super_fixed_into(coarse_h, &mut scratch.super_acc);
        scratch.super_h.resize(ns * NEDO_WIDTH, 0.0);
        let super_acc = &scratch.super_acc;
        let super_h = &mut scratch.super_h;
        for s in 0..ns {
            let st = hierarchy.super_row_ptr[s] as usize;
            let en = hierarchy.super_row_ptr[s + 1] as usize;
            let inv_d = 1.0 / ((en - st).max(1) as f32);
            let mut sm = [0.0_f32; NEDO_WIDTH];
            for &nb in &hierarchy.super_neighbors[st..en] {
                let nb_idx = nb as usize;
                let sc = hierarchy.super_inv_size[nb_idx] / NEDO_POOL_SCALE;
                let nb_base = nb_idx * NEDO_WIDTH;
                for o in 0..NEDO_WIDTH {
                    sm[o] += (super_acc[nb_base + o] as f32) * sc;
                }
            }
            for v in &mut sm {
                *v *= inv_d;
            }
            let ob = s * NEDO_WIDTH;
            for o in 0..NEDO_WIDTH {
                let mut acc = w[OFF_WS1_B + o];
                for k in 0..NEDO_WIDTH {
                    acc += sm[k] * w[OFF_WS1_W + k * NEDO_WIDTH + o];
                }
                super_h[ob + o] = silu(acc);
            }
        }

        scratch.super_out.resize(ns * NEDO_WIDTH, 0.0);
        let super_out = &mut scratch.super_out;
        for s in 0..ns {
            let st = hierarchy.super_row_ptr[s] as usize;
            let en = hierarchy.super_row_ptr[s + 1] as usize;
            let inv_d = 1.0 / ((en - st).max(1) as f32);
            let mut sm = [0.0_f32; NEDO_WIDTH];
            for &nb in &hierarchy.super_neighbors[st..en] {
                let nb_base = (nb as usize) * NEDO_WIDTH;
                for o in 0..NEDO_WIDTH {
                    sm[o] += super_h[nb_base + o];
                }
            }
            for v in &mut sm {
                *v *= inv_d;
            }
            let ob = s * NEDO_WIDTH;
            for o in 0..NEDO_WIDTH {
                let mut acc = w[OFF_WS2_B + o];
                for k in 0..NEDO_WIDTH {
                    acc += sm[k] * w[OFF_WS2_W + k * NEDO_WIDTH + o];
                }
                super_out[ob + o] = acc;
            }
        }

        // super_prolong
        for c in 0..nc {
            let cb = c * NEDO_WIDTH;
            let sb = (hierarchy.super_id[c] as usize) * NEDO_WIDTH;
            for o in 0..NEDO_WIDTH {
                coarse_h[cb + o] += super_out[sb + o];
            }
        }
    }

    // Stage 2d: nedo_coarse2
    scratch.coarse_out.resize(nc * NEDO_WIDTH, 0.0);
    let coarse_out = &mut scratch.coarse_out;
    for c in 0..nc {
        let start = hierarchy.coarse_row_ptr[c] as usize;
        let end = hierarchy.coarse_row_ptr[c + 1] as usize;
        let inv_deg = 1.0 / ((end - start).max(1) as f32);
        let mut cm = [0.0_f32; NEDO_WIDTH];
        for &nb in &hierarchy.coarse_neighbors[start..end] {
            let nb_base = (nb as usize) * NEDO_WIDTH;
            for o in 0..NEDO_WIDTH {
                cm[o] += coarse_h[nb_base + o];
            }
        }
        for v in &mut cm {
            *v *= inv_deg;
        }
        let out_base = c * NEDO_WIDTH;
        for o in 0..NEDO_WIDTH {
            let mut acc = w[OFF_WC2_B + o];
            for k in 0..NEDO_WIDTH {
                acc += cm[k] * w[OFF_WC2_W + k * NEDO_WIDTH + o];
            }
            coarse_out[out_base + o] = acc;
        }
    }

    // Stage 2e: nedo_prolong
    for i in 0..n {
        let v_base = i * NEDO_WIDTH;
        let c_base = (hierarchy.cluster_id[i] as usize) * NEDO_WIDTH;
        for o in 0..NEDO_WIDTH {
            h0_buf[v_base + o] += coarse_out[c_base + o];
        }
    }

    // Stage 3: nedo_update + deterministic fixed-point global pool
    scratch.deltas.resize(n, Vec3::ZERO);
    let mut pool_acc = [0_i32; NEDO_WIDTH];

    for (i, dir_out) in scratch.deltas.iter_mut().enumerate() {
        let start = hierarchy.csr_row_ptr[i] as usize;
        let end = hierarchy.csr_row_ptr[i + 1] as usize;
        let inv_deg = 1.0 / ((end - start).max(1) as f32);
        let mut m = [0.0_f32; NEDO_WIDTH];
        for &nb in &hierarchy.csr_neighbors[start..end] {
            let nb_base = (nb as usize) * NEDO_WIDTH;
            for c in 0..NEDO_WIDTH {
                m[c] += v_buf[nb_base + c];
            }
        }
        for v in &mut m {
            *v *= inv_deg;
        }

        let base = i * NEDO_WIDTH;
        let mut r = [0.0_f32; NEDO_WIDTH];
        let mut r_mean = 0.0_f32;
        for o in 0..NEDO_WIDTH {
            let mut acc = h0_buf[base + o] + w[OFF_PROJ_B + o];
            for k in 0..NEDO_WIDTH {
                acc += m[k] * w[OFF_PROJ_W + k * NEDO_WIDTH + o];
            }
            r[o] = acc;
            r_mean += acc;
        }
        r_mean *= 1.0 / (NEDO_WIDTH as f32);
        let mut r_var = 0.0_f32;
        for &val in &r {
            let d = val - r_mean;
            r_var += d * d;
        }
        let r_inv_std = 1.0 / (r_var * (1.0 / (NEDO_WIDTH as f32)) + weights.norm_eps).sqrt();
        let mut r_ln = [0.0_f32; NEDO_WIDTH];
        for o in 0..NEDO_WIDTH {
            r_ln[o] = (r[o] - r_mean) * r_inv_std;
        }

        let mut mid = [0.0_f32; NEDO_HIDDEN];
        for o in 0..NEDO_HIDDEN {
            let mut acc = w[OFF_B3 + o];
            for k in 0..NEDO_WIDTH {
                acc += r_ln[k] * w[OFF_W3 + k * NEDO_HIDDEN + o];
            }
            mid[o] = gelu(acc);
        }

        let mut h_out = [0.0_f32; NEDO_WIDTH];
        let mut h_mean = 0.0_f32;
        for o in 0..NEDO_WIDTH {
            let mut acc = r[o] + w[OFF_B4 + o];
            for k in 0..NEDO_HIDDEN {
                acc += mid[k] * w[OFF_W4 + k * NEDO_WIDTH + o];
            }
            h_out[o] = acc;
            h_mean += acc;
        }
        h_mean *= 1.0 / (NEDO_WIDTH as f32);
        let mut h_var = 0.0_f32;
        for &val in &h_out {
            let d = val - h_mean;
            h_var += d * d;
        }
        let h_inv_std = 1.0 / (h_var * (1.0 / (NEDO_WIDTH as f32)) + weights.norm_eps).sqrt();
        let mut h_ln = [0.0_f32; NEDO_WIDTH];
        for o in 0..NEDO_WIDTH {
            h_ln[o] = (h_out[o] - h_mean) * h_inv_std;
            pool_acc[o] = pool_acc[o].wrapping_add((h_ln[o] * NEDO_POOL_SCALE).round() as i32);
        }

        let mut dh = [0.0_f32; NEDO_WIDTH];
        for o in 0..NEDO_WIDTH {
            let mut acc = w[OFF_D1_B + o];
            for k in 0..NEDO_WIDTH {
                acc += h_ln[k] * w[OFF_D1_W + k * NEDO_WIDTH + o];
            }
            dh[o] = silu(acc);
        }
        let mut d3 = Vec3::new(w[OFF_D2_B], w[OFF_D2_B + 1], w[OFF_D2_B + 2]);
        for (k, &dh_k) in dh.iter().enumerate() {
            let row = OFF_D2_W + k * 4;
            d3.x += dh_k * w[row];
            d3.y += dh_k * w[row + 1];
            d3.z += dh_k * w[row + 2];
        }
        *dir_out = Vec3::new(safe_tanh(d3.x), safe_tanh(d3.y), safe_tanh(d3.z));
    }

    // Stage 4: nedo_finish
    let inv_n = 1.0 / (NEDO_POOL_SCALE * (n.max(1) as f32));
    let mut pooled = [0.0_f32; NEDO_WIDTH];
    for c in 0..NEDO_WIDTH {
        pooled[c] = (pool_acc[c] as f32) * inv_n;
    }
    let mut sh = [0.0_f32; NEDO_WIDTH];
    for o in 0..NEDO_WIDTH {
        let mut acc = w[OFF_S1_B + o];
        for k in 0..NEDO_WIDTH {
            acc += pooled[k] * w[OFF_S1_W + k * NEDO_WIDTH + o];
        }
        sh[o] = silu(acc);
    }
    let mut z = Vec3::new(w[OFF_S2_B], w[OFF_S2_B + 1], w[OFF_S2_B + 2]);
    for (k, &sh_k) in sh.iter().enumerate() {
        let row = OFF_S2_W + k * 4;
        z.x += sh_k * w[row];
        z.y += sh_k * w[row + 1];
        z.z += sh_k * w[row + 2];
    }
    let ctrl = Vec3::new(
        2.0 * safe_tanh(z.x * 0.5) - 1.0,
        2.0 * safe_tanh(z.y * 0.5) - 1.0,
        2.0 * safe_tanh(z.z * 0.5) - 1.0,
    );
    let next_ls = (log_scale + ctrl).clamp(
        Vec3::splat(NEDO_MIN_LOG_SCALE),
        Vec3::splat(NEDO_MAX_LOG_SCALE),
    );
    let next_scale = next_ls.exp();

    for (i, d) in scratch.deltas.iter_mut().enumerate() {
        if pinned[i] {
            *d = Vec3::ZERO;
        } else {
            *d = next_scale * *d;
        }
    }
    next_ls
}

// ============================================================================
// 3. XPBD Cloth, Cape & Long-Range-Attachment (LRA) Solver
// ============================================================================

/// Single simulated vertex in an [`XpbdClothMesh`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct XpbdClothParticle {
    pub position: Vec3,
    pub prev_position: Vec3,
    pub predicted_position: Vec3,
    pub velocity: Vec3,
    /// Inverse mass (`1 / mass_kg`), or `0.0` if pinned / kinematically attached.
    pub inv_mass: f32,
}

impl XpbdClothParticle {
    /// Create a dynamic or pinned (`mass_kg <= 0.0`) cloth particle.
    #[must_use]
    pub fn new(position: Vec3, mass_kg: f32, pinned: bool) -> Self {
        let inv_mass = if pinned || mass_kg <= 0.0 {
            0.0
        } else {
            1.0 / mass_kg
        };
        Self {
            position,
            prev_position: position,
            predicted_position: position,
            velocity: Vec3::ZERO,
            inv_mass,
        }
    }

    /// True if this particle is pinned (`inv_mass == 0.0`).
    #[must_use]
    pub fn is_pinned(&self) -> bool {
        self.inv_mass <= 0.0
    }
}

/// XPBD edge distance constraint (`FXPBDSpringConstraints`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct XpbdDistanceConstraint {
    pub a: usize,
    pub b: usize,
    pub rest_length: f32,
    /// XPBD compliance (`1 / k`), `0.0` = infinitely stiff.
    pub compliance: f32,
}

/// XPBD 4-vertex dihedral bending constraint across shared edge `(p0, p1)` and wings `(p2, p3)`.
///
/// Mirrors UE 5.9 `FXPBDBendingConstraints`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct XpbdBendingConstraint {
    pub p0: usize,
    pub p1: usize,
    pub p2: usize,
    pub p3: usize,
    /// Rest dihedral angle in radians (`0.0` for flat sheet).
    pub rest_angle: f32,
    pub compliance: f32,
}

/// Kim et al. (2012) Long-Range Attachment (LRA) geodesic tether constraint.
///
/// Mirrors UE 5.9 `Chaos::Softs::FXPBDLongRangeConstraints`, bounding each dynamic particle's
/// Euclidean distance to its nearest geodesic pinned root so capes/banners never stretch like
/// rubber during high-G dives or dashes.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct LraTetherConstraint {
    pub pinned_index: usize,
    pub dynamic_index: usize,
    /// Maximum allowed geodesic distance (`geodesic_rest_length * tether_scale`).
    pub max_distance: f32,
    pub compliance: f32,
}

/// Analytic body collider for soft-body cloth push-out (`FPBDSoftBodyCollisionConstraintBase`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum ClothBodyCollider {
    Sphere {
        center: Vec3,
        radius: f32,
        friction: f32,
    },
    Capsule {
        a: Vec3,
        b: Vec3,
        radius: f32,
        friction: f32,
    },
}

/// Quadratic aerodynamic wind & drag configuration (`FVelocityAndPressureField`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct ClothAeroConfig {
    pub air_density: f32,
    pub drag_coeff: f32,
    pub lift_coeff: f32,
    pub turbulence_ratio: f32,
    pub damping: f32,
}

impl Default for ClothAeroConfig {
    fn default() -> Self {
        Self {
            air_density: 1.225,
            drag_coeff: 0.65,
            lift_coeff: 0.25,
            turbulence_ratio: 1.0,
            damping: 0.02,
        }
    }
}

/// Configuration for building a rectangular [`XpbdClothMesh`] cape/garment grid.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CapeGridConfig {
    pub cols: usize,
    pub rows: usize,
    pub spacing_m: f32,
    pub particle_mass_kg: f32,
    pub compliance_distance: f32,
    pub compliance_bending: f32,
    pub tether_scale: f32,
}

impl Default for CapeGridConfig {
    fn default() -> Self {
        Self {
            cols: 5,
            rows: 8,
            spacing_m: 0.25,
            particle_mass_kg: 0.1,
            compliance_distance: 1e-6,
            compliance_bending: 1e-3,
            tether_scale: 1.02,
        }
    }
}

/// Reusable scratch buffers for [`XpbdClothMesh::step`] (zero steady-state heap allocations).
#[derive(Clone, Debug, Default)]
pub struct XpbdClothScratch {
    lambda_dist: Vec<f32>,
    lambda_bend: Vec<f32>,
    lambda_lra: Vec<f32>,
    aero_forces: Vec<Vec3>,
}

impl PartialEq for XpbdClothScratch {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// Extended Position-Based Dynamics (`XPBD`) cloth & cape mesh solver.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct XpbdClothMesh {
    pub particles: Vec<XpbdClothParticle>,
    pub triangles: Vec<[usize; 3]>,
    pub distance_constraints: Vec<XpbdDistanceConstraint>,
    pub bending_constraints: Vec<XpbdBendingConstraint>,
    pub lra_tethers: Vec<LraTetherConstraint>,
    pub colliders: Vec<ClothBodyCollider>,
    pub aero: ClothAeroConfig,
    pub collision_thickness: f32,
    pub compliance_distance: f32,
    pub compliance_bending: f32,
    pub compliance_lra: f32,
    #[serde(skip)]
    #[doc(hidden)]
    pub scratch: XpbdClothScratch,
}

impl XpbdClothMesh {
    /// Construct a planar rectangular cloth/cape grid (`cols x rows`) hanging from `origin` along
    /// `+X` width and `-Y` drop with `row == 0` pinned, complete with structural and shear distance
    /// constraints, interior dihedral bending constraints, and Dijkstra geodesic LRA tethers.
    #[must_use]
    pub fn new_cape_grid(origin: Vec3, config: CapeGridConfig) -> Self {
        let cols = config.cols.max(2);
        let rows = config.rows.max(2);
        let spacing_m = config.spacing_m;
        let particle_mass_kg = config.particle_mass_kg;
        let compliance_distance = config.compliance_distance;
        let compliance_bending = config.compliance_bending;
        let tether_scale = config.tether_scale;
        let mut particles = Vec::with_capacity(cols * rows);
        for r in 0..rows {
            for c in 0..cols {
                let pos = origin + Vec3::new(c as f32 * spacing_m, -(r as f32) * spacing_m, 0.0);
                particles.push(XpbdClothParticle::new(pos, particle_mass_kg, r == 0));
            }
        }

        let mut triangles = Vec::with_capacity((cols - 1) * (rows - 1) * 2);
        let mut distance_constraints = Vec::new();
        let mut bending_constraints = Vec::new();
        let mut edge_to_opposite: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();

        let idx = |r: usize, c: usize| r * cols + c;
        let mut add_dist = |a: usize, b: usize| {
            let rest = (particles[a].position - particles[b].position).length();
            distance_constraints.push(XpbdDistanceConstraint {
                a,
                b,
                rest_length: rest,
                compliance: compliance_distance,
            });
        };

        for r in 0..rows {
            for c in 0..cols {
                if c + 1 < cols {
                    add_dist(idx(r, c), idx(r, c + 1));
                }
                if r + 1 < rows {
                    add_dist(idx(r, c), idx(r + 1, c));
                }
                if r + 1 < rows && c + 1 < cols {
                    let i00 = idx(r, c);
                    let i10 = idx(r, c + 1);
                    let i01 = idx(r + 1, c);
                    let i11 = idx(r + 1, c + 1);
                    // Shear diagonals stabilize in-plane quad skew.
                    add_dist(i00, i11);
                    add_dist(i10, i01);

                    // Split quad into 2 consistently wound triangles: (i00, i01, i11) and (i00, i11, i10).
                    let t1 = [i00, i01, i11];
                    let t2 = [i00, i11, i10];
                    triangles.push(t1);
                    triangles.push(t2);

                    for tri in [t1, t2] {
                        for k in 0..3 {
                            let u = tri[k];
                            let v = tri[(k + 1) % 3];
                            let opp = tri[(k + 2) % 3];
                            let key = if u < v { (u, v) } else { (v, u) };
                            edge_to_opposite.entry(key).or_default().push(opp);
                        }
                    }
                }
            }
        }

        for ((p0, p1), opps) in edge_to_opposite {
            if opps.len() == 2 {
                let p2 = opps[0];
                let p3 = opps[1];
                let rest_angle = compute_dihedral_angle(
                    particles[p0].position,
                    particles[p1].position,
                    particles[p2].position,
                    particles[p3].position,
                );
                bending_constraints.push(XpbdBendingConstraint {
                    p0,
                    p1,
                    p2,
                    p3,
                    rest_angle,
                    compliance: compliance_bending,
                });
            }
        }

        let mut mesh = Self {
            particles,
            triangles,
            distance_constraints,
            bending_constraints,
            lra_tethers: Vec::new(),
            colliders: Vec::new(),
            aero: ClothAeroConfig::default(),
            collision_thickness: 0.015,
            compliance_distance,
            compliance_bending,
            compliance_lra: 0.0,
            scratch: XpbdClothScratch::default(),
        };
        mesh.rebuild_geodesic_lra_tethers(tether_scale);
        mesh
    }

    /// Recompute Kim (2012) geodesic LRA tethers from every dynamic vertex to its closest
    /// geodesic pinned (`inv_mass == 0`) root across the distance constraint graph.
    pub fn rebuild_geodesic_lra_tethers(&mut self, tether_scale: f32) {
        let n = self.particles.len();
        let scale = tether_scale.clamp(0.5, 2.0);
        let mut adj = vec![Vec::new(); n];
        for c in &self.distance_constraints {
            adj[c.a].push((c.b, c.rest_length));
            adj[c.b].push((c.a, c.rest_length));
        }

        let mut dist = vec![f32::INFINITY; n];
        let mut root_pin = vec![None::<usize>; n];
        // Deterministic Dijkstra via BTreeSet keyed on ordered bit-pattern + index.
        let mut pq: BTreeSet<(u32, usize)> = BTreeSet::new();

        for (i, p) in self.particles.iter().enumerate() {
            if p.is_pinned() {
                dist[i] = 0.0;
                root_pin[i] = Some(i);
                pq.insert((0.0_f32.to_bits(), i));
            }
        }

        while let Some((d_bits, u)) = pq.pop_first() {
            let d = f32::from_bits(d_bits);
            if d > dist[u] {
                continue;
            }
            for &(v, w) in &adj[u] {
                let nd = d + w;
                if nd < dist[v] {
                    if dist[v].is_finite() {
                        pq.remove(&(dist[v].to_bits(), v));
                    }
                    dist[v] = nd;
                    root_pin[v] = root_pin[u];
                    pq.insert((nd.to_bits(), v));
                }
            }
        }

        self.lra_tethers.clear();
        for i in 0..n {
            if !self.particles[i].is_pinned()
                && let Some(pin) = root_pin[i]
                && dist[i].is_finite()
            {
                self.lra_tethers.push(LraTetherConstraint {
                    pinned_index: pin,
                    dynamic_index: i,
                    max_distance: dist[i] * scale,
                    compliance: self.compliance_lra,
                });
            }
        }
    }

    /// Move a pinned particle (`inv_mass == 0`) to a new animated world position (e.g., character
    /// shoulder sockets).
    pub fn set_pinned_position(&mut self, index: usize, position: Vec3) {
        if let Some(p) = self.particles.get_mut(index)
            && p.is_pinned()
        {
            p.position = position;
            p.prev_position = position;
            p.predicted_position = position;
            p.velocity = Vec3::ZERO;
        }
    }

    /// Step the cloth solver over `dt_seconds` using `substeps` XPBD sub-iterations.
    pub fn step(&mut self, dt_seconds: f32, substeps: u32, gravity: Vec3, wind_velocity: Vec3) {
        if !dt_seconds.is_finite() || dt_seconds <= 0.0 || self.particles.is_empty() {
            return;
        }
        let Self {
            particles,
            triangles,
            distance_constraints,
            bending_constraints,
            lra_tethers,
            colliders,
            aero,
            collision_thickness,
            scratch,
            ..
        } = self;

        let steps = substeps.max(1);
        let h = dt_seconds / (steps as f32);
        let inv_h = 1.0 / h;

        scratch.lambda_dist.resize(distance_constraints.len(), 0.0);
        scratch.lambda_bend.resize(bending_constraints.len(), 0.0);
        scratch.lambda_lra.resize(lra_tethers.len(), 0.0);
        scratch.aero_forces.resize(particles.len(), Vec3::ZERO);

        for _ in 0..steps {
            // 1. Accumulate triangle aerodynamic lift/drag forces.
            scratch.aero_forces.fill(Vec3::ZERO);
            Self::accumulate_aero_forces(
                aero,
                triangles,
                particles,
                wind_velocity,
                &mut scratch.aero_forces,
            );

            // 2. Predict positions via symplectic Euler.
            let damping_factor = (1.0 - aero.damping * h).clamp(0.0, 1.0);
            for (i, p) in particles.iter_mut().enumerate() {
                p.prev_position = p.position;
                if p.inv_mass > 0.0 {
                    let accel = gravity + scratch.aero_forces[i] * p.inv_mass;
                    p.velocity = (p.velocity + accel * h) * damping_factor;
                    p.predicted_position = p.position + p.velocity * h;
                } else {
                    p.predicted_position = p.position;
                }
            }

            // 3. Reset XPBD Lagrange multipliers for this substep.
            scratch.lambda_dist.fill(0.0);
            scratch.lambda_bend.fill(0.0);
            scratch.lambda_lra.fill(0.0);

            // 4. Solve Distance -> Bending -> LRA Tether -> Analytic Body Colliders.
            Self::solve_distance_constraints(
                distance_constraints,
                particles,
                h,
                &mut scratch.lambda_dist,
            );
            Self::solve_bending_constraints(
                bending_constraints,
                particles,
                h,
                &mut scratch.lambda_bend,
            );
            Self::solve_lra_tethers(lra_tethers, particles, h, &mut scratch.lambda_lra);
            Self::resolve_body_colliders(*collision_thickness, colliders, particles);

            // 5. Derive velocities from XPBD position updates.
            for p in particles.iter_mut() {
                if p.inv_mass > 0.0 {
                    p.velocity = (p.predicted_position - p.prev_position) * inv_h;
                    p.position = p.predicted_position;
                }
            }
        }
    }

    fn accumulate_aero_forces(
        aero: &ClothAeroConfig,
        triangles: &[[usize; 3]],
        particles: &[XpbdClothParticle],
        wind_velocity: Vec3,
        out_forces: &mut [Vec3],
    ) {
        let quarter_rho = 0.25 * aero.air_density.max(0.0);
        if quarter_rho <= 0.0 {
            return;
        }
        let cd = aero.drag_coeff.max(0.0);
        let cl = aero.lift_coeff.max(0.0);
        let tr = aero.turbulence_ratio.clamp(0.0, 1.0);

        for &[i0, i1, i2] in triangles {
            let p0 = particles[i0].position;
            let p1 = particles[i1].position;
            let p2 = particles[i2].position;
            let n_raw = (p2 - p0).cross(p1 - p0);
            let double_area = n_raw.length();
            if double_area <= 1e-7 {
                continue;
            }
            let n = n_raw / double_area;

            let v_surf =
                (particles[i0].velocity + particles[i1].velocity + particles[i2].velocity) / 3.0;
            let v_rel = wind_velocity - v_surf;
            let v_sq = v_rel.length_squared();
            if v_sq <= 1e-9 {
                continue;
            }
            let v_dot_n = v_rel.dot(n);
            let turb = (1.0 - tr) / v_sq.sqrt() + tr;
            let tri_force = if v_dot_n >= 0.0 {
                quarter_rho * double_area * turb * ((cd - cl) * v_dot_n * v_rel + cl * v_sq * n)
            } else {
                quarter_rho * double_area * turb * ((cl - cd) * v_dot_n * v_rel - cl * v_sq * n)
            };
            let per_vert = tri_force / 3.0;
            out_forces[i0] += per_vert;
            out_forces[i1] += per_vert;
            out_forces[i2] += per_vert;
        }
    }

    fn solve_distance_constraints(
        distance_constraints: &[XpbdDistanceConstraint],
        particles: &mut [XpbdClothParticle],
        h: f32,
        lambdas: &mut [f32],
    ) {
        let inv_h_sq = 1.0 / (h * h);
        for (idx, c) in distance_constraints.iter().enumerate() {
            let wa = particles[c.a].inv_mass;
            let wb = particles[c.b].inv_mass;
            let w_sum = wa + wb;
            if w_sum <= 0.0 {
                continue;
            }
            let delta = particles[c.a].predicted_position - particles[c.b].predicted_position;
            let len = delta.length();
            if len <= 1e-7 {
                continue;
            }
            let n = delta / len;
            let constraint_err = len - c.rest_length;
            let alpha = c.compliance.max(0.0) * inv_h_sq;
            let d_lambda = (-constraint_err - alpha * lambdas[idx]) / (w_sum + alpha);
            lambdas[idx] += d_lambda;

            if wa > 0.0 {
                particles[c.a].predicted_position += n * (wa * d_lambda);
            }
            if wb > 0.0 {
                particles[c.b].predicted_position -= n * (wb * d_lambda);
            }
        }
    }

    fn solve_bending_constraints(
        bending_constraints: &[XpbdBendingConstraint],
        particles: &mut [XpbdClothParticle],
        h: f32,
        lambdas: &mut [f32],
    ) {
        let inv_h_sq = 1.0 / (h * h);
        for (idx, c) in bending_constraints.iter().enumerate() {
            let p0 = particles[c.p0].predicted_position;
            let p1 = particles[c.p1].predicted_position;
            let p2 = particles[c.p2].predicted_position;
            let p3 = particles[c.p3].predicted_position;

            let w0 = particles[c.p0].inv_mass;
            let w1 = particles[c.p1].inv_mass;
            let w2 = particles[c.p2].inv_mass;
            let w3 = particles[c.p3].inv_mass;
            if w0 + w1 + w2 + w3 <= 0.0 {
                continue;
            }

            let e = p1 - p0;
            let e_len = e.length();
            if e_len <= 1e-6 {
                continue;
            }
            let e_hat = e / e_len;
            let a = p2 - p0;
            let b = p3 - p0;

            let c1 = e.cross(a);
            let c2 = b.cross(e);
            let len_c1 = c1.length();
            let len_c2 = c2.length();
            if len_c1 <= 1e-6 || len_c2 <= 1e-6 {
                continue;
            }
            let n1 = c1 / len_c1;
            let n2 = c2 / len_c2;

            let sin_phi = n2.cross(n1).dot(e_hat);
            let cos_phi = n1.dot(n2).clamp(-1.0, 1.0);
            let phi = sin_phi.atan2(cos_phi);
            let err = wrap_angle_pi_local(phi - c.rest_angle);

            // Bridson dihedral gradients ensuring zero net linear and angular momentum.
            let g2 = n1 * (e_len / len_c1);
            let g3 = n2 * (e_len / len_c2);
            let g1 = n1 * (-(a.dot(e_hat)) / len_c1) + n2 * (-(b.dot(e_hat)) / len_c2);
            let g0 = n1 * ((a - e).dot(e_hat) / len_c1) + n2 * ((b - e).dot(e_hat) / len_c2);

            let weighted_grad_sq = w0 * g0.length_squared()
                + w1 * g1.length_squared()
                + w2 * g2.length_squared()
                + w3 * g3.length_squared();
            let alpha = c.compliance.max(0.0) * inv_h_sq;
            let denom = weighted_grad_sq + alpha;
            if denom <= 1e-9 {
                continue;
            }

            let d_lambda = (-err - alpha * lambdas[idx]) / denom;
            lambdas[idx] += d_lambda;

            if w0 > 0.0 {
                particles[c.p0].predicted_position += g0 * (w0 * d_lambda);
            }
            if w1 > 0.0 {
                particles[c.p1].predicted_position += g1 * (w1 * d_lambda);
            }
            if w2 > 0.0 {
                particles[c.p2].predicted_position += g2 * (w2 * d_lambda);
            }
            if w3 > 0.0 {
                particles[c.p3].predicted_position += g3 * (w3 * d_lambda);
            }
        }
    }

    fn solve_lra_tethers(
        lra_tethers: &[LraTetherConstraint],
        particles: &mut [XpbdClothParticle],
        h: f32,
        lambdas: &mut [f32],
    ) {
        let inv_h_sq = 1.0 / (h * h);
        for (idx, t) in lra_tethers.iter().enumerate() {
            let w_dyn = particles[t.dynamic_index].inv_mass;
            if w_dyn <= 0.0 {
                continue;
            }
            let p_pin = particles[t.pinned_index].predicted_position;
            let p_dyn = particles[t.dynamic_index].predicted_position;
            let delta = p_dyn - p_pin;
            let dist = delta.length();
            if dist <= t.max_distance || dist <= 1e-7 {
                continue;
            }
            let n = delta / dist;
            let err = dist - t.max_distance;
            let alpha = t.compliance.max(0.0) * inv_h_sq;
            let d_lambda = (-err - alpha * lambdas[idx]) / (w_dyn + alpha);
            lambdas[idx] += d_lambda;
            particles[t.dynamic_index].predicted_position += n * (w_dyn * d_lambda);
        }
    }

    fn resolve_body_colliders(
        collision_thickness: f32,
        colliders: &[ClothBodyCollider],
        particles: &mut [XpbdClothParticle],
    ) {
        let thickness = collision_thickness.max(0.0);
        for p in particles.iter_mut() {
            if p.inv_mass <= 0.0 {
                continue;
            }
            for col in colliders {
                let (closest, radius, friction) = match *col {
                    ClothBodyCollider::Sphere {
                        center,
                        radius,
                        friction,
                    } => (center, radius, friction),
                    ClothBodyCollider::Capsule {
                        a,
                        b,
                        radius,
                        friction,
                    } => {
                        let ab = b - a;
                        let len_sq = ab.length_squared();
                        let t = if len_sq > 1e-8 {
                            ((p.predicted_position - a).dot(ab) / len_sq).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        (a + ab * t, radius, friction)
                    }
                };
                let min_r = radius + thickness;
                let diff = p.predicted_position - closest;
                let dist = diff.length();
                if dist < min_r {
                    let normal = if dist > 1e-6 { diff / dist } else { Vec3::Y };
                    p.predicted_position = closest + normal * min_r;
                    // Coulomb tangential friction damping relative to prev_position.
                    let disp = p.predicted_position - p.prev_position;
                    let tang = disp - normal * disp.dot(normal);
                    let f = friction.clamp(0.0, 1.0);
                    p.predicted_position -= tang * f;
                }
            }
        }
    }
}

#[inline]
fn compute_dihedral_angle(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3) -> f32 {
    let e = p1 - p0;
    let e_len = e.length();
    if e_len <= 1e-6 {
        return 0.0;
    }
    let e_hat = e / e_len;
    let n1 = e.cross(p2 - p0).normalize_or_zero();
    let n2 = (p3 - p0).cross(e).normalize_or_zero();
    if n1.length_squared() < 1e-6 || n2.length_squared() < 1e-6 {
        return 0.0;
    }
    n2.cross(n1).dot(e_hat).atan2(n1.dot(n2))
}

#[inline]
fn wrap_angle_pi_local(angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

// ============================================================================
// 1. ChaosFlesh Tetrahedral Neo-Hookean + Inversion-Recovering XPBD
// ============================================================================

/// A tetrahedral soft-body vertex particle inside [`ChaosFleshTetMesh`].
///
/// Mirrors vertex mass (`MassAttribute`) and rest/deformed state in UE 5.9 `FFleshCollection`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TetSoftBodyParticle {
    /// Material-space rest position (m).
    pub rest_position: Vec3,
    /// Current world-space position (m).
    pub position: Vec3,
    /// Previous substep position (m) for velocity recovery.
    pub prev_position: Vec3,
    /// Linear velocity (m/s).
    pub velocity: Vec3,
    /// Inverse mass (`1.0 / mass_kg`), or `0.0` for kinematic/pinned vertices.
    pub inv_mass: f32,
}

impl TetSoftBodyParticle {
    /// Construct a dynamic or pinned tetrahedral particle at rest.
    #[must_use]
    pub fn new(rest_position: Vec3, mass_kg: f32) -> Self {
        let inv_mass = if mass_kg > 1e-6 && mass_kg.is_finite() {
            1.0 / mass_kg
        } else {
            0.0
        };
        Self {
            rest_position,
            position: rest_position,
            prev_position: rest_position,
            velocity: Vec3::ZERO,
            inv_mass,
        }
    }

    /// Construct a pinned (`inv_mass = 0`) particle.
    #[must_use]
    pub const fn pinned(rest_position: Vec3) -> Self {
        Self {
            rest_position,
            position: rest_position,
            prev_position: rest_position,
            velocity: Vec3::ZERO,
            inv_mass: 0.0,
        }
    }
}

/// A tetrahedral finite element with cached rest inverse material matrix $D_m^{-1}$
/// and Neo-Hookean Lamé parameters $(\mu, \lambda)$.
///
/// Mirrors a constraint entry in UE 5.9 `Chaos::Softs::FXPBDCorotatedTetrahedralConstraints`
/// and `Chaos::Softs::FGaussSeidelNeohookeanTetrahedralConstraints`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TetrahedronElement {
    /// Vertex indices `[i0, i1, i2, i3]` into [`ChaosFleshTetMesh::particles`].
    pub indices: [usize; 4],
    /// Cached inverse rest shape matrix $D_m^{-1} = [X_1 - X_0, X_2 - X_0, X_3 - X_0]^{-1}$.
    pub dm_inv: Mat3,
    /// Signed rest volume $V_0 = \frac{1}{6} \det(D_m)$.
    pub signed_rest_volume: f32,
    /// Positive rest volume $|V_0|$.
    pub rest_volume: f32,
    /// Lamé shear modulus $\mu = \frac{E}{2(1 + \nu)}$.
    pub mu: f32,
    /// Lamé first parameter $\lambda = \frac{E \nu}{(1 + \nu)(1 - 2\nu)}$.
    pub lambda: f32,
    /// Substep-accumulated deviatoric Lagrange multiplier.
    pub lambda_dev: f32,
    /// Substep-accumulated hydrostatic Lagrange multiplier.
    pub lambda_vol: f32,
}

impl TetrahedronElement {
    /// Build a tetrahedral element from rest vertex positions and isotropic $(E, \nu)$ material properties.
    ///
    /// Returns `None` if the rest tetrahedron is degenerate ($|V_0| \le 10^{-10}$).
    #[must_use]
    pub fn from_rest_positions(
        indices: [usize; 4],
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        youngs_modulus: f32,
        poissons_ratio: f32,
    ) -> Option<Self> {
        let dm = Mat3::from_cols(p1 - p0, p2 - p0, p3 - p0);
        let det = dm.determinant();
        let signed_rest_volume = det / 6.0;
        let rest_volume = signed_rest_volume.abs();
        if !rest_volume.is_finite() || rest_volume <= 1e-10 {
            return None;
        }
        let dm_inv = dm.inverse();
        let e = youngs_modulus.max(1.0);
        let nu = poissons_ratio.clamp(0.0, 0.495);
        let mu = e / (2.0 * (1.0 + nu));
        let lambda = (e * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
        Some(Self {
            indices,
            dm_inv,
            signed_rest_volume,
            rest_volume,
            mu,
            lambda,
            lambda_dev: 0.0,
            lambda_vol: 0.0,
        })
    }

    /// Compute current shape matrix $D_s = [p_1 - p_0, p_2 - p_0, p_3 - p_0]$ and deformation gradient $F = D_s D_m^{-1}$.
    #[must_use]
    pub fn deformation_gradient(&self, particles: &[TetSoftBodyParticle]) -> Mat3 {
        let p0 = particles[self.indices[0]].position;
        let p1 = particles[self.indices[1]].position;
        let p2 = particles[self.indices[2]].position;
        let p3 = particles[self.indices[3]].position;
        let ds = Mat3::from_cols(p1 - p0, p2 - p0, p3 - p0);
        ds * self.dm_inv
    }

    /// Current signed volume relative to rest orientation (`rest_volume * det(F)`).
    #[must_use]
    pub fn current_oriented_volume(&self, particles: &[TetSoftBodyParticle]) -> f32 {
        self.rest_volume * self.det_f(particles)
    }

    /// Deformation gradient determinant $J = \det(F)$.
    #[must_use]
    pub fn det_f(&self, particles: &[TetSoftBodyParticle]) -> f32 {
        self.deformation_gradient(particles).determinant()
    }

    /// Hydrostatic volume constraint $C_{\text{vol}} = \det(F) - (1 + \mu / \lambda)$.
    #[must_use]
    pub fn hydrostatic_constraint(&self, particles: &[TetSoftBodyParticle]) -> f32 {
        let gamma = 1.0 + self.mu / self.lambda.max(1e-6);
        self.det_f(particles) - gamma
    }

    /// Deviatoric Frobenius shear metric $C_{\text{dev,sq}} = \|F\|_F^2 - 3$.
    #[must_use]
    pub fn deviatoric_frobenius_error(&self, particles: &[TetSoftBodyParticle]) -> f32 {
        let f = self.deformation_gradient(particles);
        frobenius_norm_sq(&f) - 3.0
    }
}

/// Tetrahedral Neo-Hookean XPBD soft-body mesh solver (`ChaosFlesh` port).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ChaosFleshTetMesh {
    /// Vertex particle state array.
    pub particles: Vec<TetSoftBodyParticle>,
    /// Tetrahedral finite elements.
    pub elements: Vec<TetrahedronElement>,
    /// Uniform gravity acceleration ($m/s^2$).
    pub gravity: Vec3,
    /// Linear velocity damping rate ($s^{-1}$).
    pub damping: f32,
    /// Number of XPBD sub-steps per frame.
    pub substeps: u32,
    /// Number of Gauss-Seidel constraint passes per sub-step.
    pub solver_iterations: u32,
    /// Optional planar ground floor collision height ($y_{\text{floor}}$).
    pub floor_y: Option<f32>,
}

impl ChaosFleshTetMesh {
    /// Construct a tetrahedral soft-body mesh from rest positions, tetrahedron index tuples,
    /// total density (`kg/m^3`), Young's modulus ($Pa$), and Poisson's ratio $\nu \in [0, 0.495]$.
    #[must_use]
    pub fn new(
        rest_positions: &[Vec3],
        tets: &[[usize; 4]],
        density_kg_m3: f32,
        youngs_modulus: f32,
        poissons_ratio: f32,
    ) -> Self {
        let mut vertex_masses = vec![0.0_f32; rest_positions.len()];
        let mut elements = Vec::with_capacity(tets.len());
        let rho = density_kg_m3.max(1.0);

        for &idx in tets {
            if idx.iter().any(|&i| i >= rest_positions.len()) {
                continue;
            }
            if let Some(elem) = TetrahedronElement::from_rest_positions(
                idx,
                rest_positions[idx[0]],
                rest_positions[idx[1]],
                rest_positions[idx[2]],
                rest_positions[idx[3]],
                youngs_modulus,
                poissons_ratio,
            ) {
                let quarter_mass = 0.25 * elem.rest_volume * rho;
                for &v in &idx {
                    vertex_masses[v] += quarter_mass;
                }
                elements.push(elem);
            }
        }

        let particles = rest_positions
            .iter()
            .zip(vertex_masses.iter())
            .map(|(&pos, &mass)| TetSoftBodyParticle::new(pos, mass.max(1e-4)))
            .collect();

        Self {
            particles,
            elements,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            damping: 1.5,
            substeps: 8,
            solver_iterations: 4,
            floor_y: None,
        }
    }

    /// Pin a vertex (`inv_mass = 0`, velocity cleared).
    pub fn pin_particle(&mut self, index: usize) {
        if let Some(p) = self.particles.get_mut(index) {
            p.inv_mass = 0.0;
            p.velocity = Vec3::ZERO;
        }
    }

    /// Sum of rest element volumes ($m^3$).
    #[must_use]
    pub fn total_rest_volume(&self) -> f32 {
        self.elements.iter().map(|e| e.rest_volume).sum()
    }

    /// Sum of current oriented element volumes ($m^3$).
    #[must_use]
    pub fn total_current_volume(&self) -> f32 {
        self.elements
            .iter()
            .map(|e| e.current_oriented_volume(&self.particles))
            .sum()
    }

    /// Minimum $\det(F)$ across all tetrahedral elements.
    #[must_use]
    pub fn min_det_f(&self) -> f32 {
        self.elements
            .iter()
            .map(|e| e.det_f(&self.particles))
            .fold(f32::INFINITY, f32::min)
    }

    /// Count of elements currently inverted ($\det(F) \le 0$).
    #[must_use]
    pub fn inverted_element_count(&self) -> usize {
        self.elements
            .iter()
            .filter(|e| e.det_f(&self.particles) <= 0.0)
            .count()
    }

    /// Advance the tetrahedral soft body by `dt_seconds` using sub-stepped Neo-Hookean XPBD
    /// with automatic proper-$SO(3)$ SVD inversion recovery.
    pub fn step(&mut self, dt_seconds: f32) {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() || self.elements.is_empty() {
            return;
        }
        let substeps = self.substeps.max(1);
        let iters = self.solver_iterations.max(1);
        let sub_dt = dt_seconds / substeps as f32;
        let damp_factor = (-self.damping.max(0.0) * sub_dt).exp();

        for _ in 0..substeps {
            for p in &mut self.particles {
                p.prev_position = p.position;
                if p.inv_mass > 0.0 {
                    p.velocity += self.gravity * sub_dt;
                    p.velocity *= damp_factor;
                    p.position += p.velocity * sub_dt;
                } else {
                    p.velocity = Vec3::ZERO;
                }
            }

            for elem in &mut self.elements {
                elem.lambda_dev = 0.0;
                elem.lambda_vol = 0.0;
            }

            for _ in 0..iters {
                for elem in &mut self.elements {
                    solve_tet_element_xpbd(elem, &mut self.particles, sub_dt);
                }
                if let Some(floor_y) = self.floor_y {
                    for p in &mut self.particles {
                        if p.inv_mass > 0.0 && p.position.y < floor_y {
                            p.position.y = floor_y;
                        }
                    }
                }
            }

            for p in &mut self.particles {
                if p.inv_mass > 0.0 {
                    let vel = (p.position - p.prev_position) / sub_dt;
                    if vel.is_finite() {
                        p.velocity = vel;
                    }
                } else {
                    p.velocity = Vec3::ZERO;
                }
            }
        }
    }
}

#[inline]
fn frobenius_norm_sq(m: &Mat3) -> f32 {
    m.x_axis.length_squared() + m.y_axis.length_squared() + m.z_axis.length_squared()
}

#[inline]
fn matrix_cofactor(f: &Mat3) -> Mat3 {
    Mat3::from_cols(
        f.y_axis.cross(f.z_axis),
        f.z_axis.cross(f.x_axis),
        f.x_axis.cross(f.y_axis),
    )
}

#[inline]
fn gradients_from_matrix(df: &Mat3, dm_inv_t: &Mat3) -> [Vec3; 4] {
    let g = *df * *dm_inv_t;
    let g1 = g.x_axis;
    let g2 = g.y_axis;
    let g3 = g.z_axis;
    let g0 = -(g1 + g2 + g3);
    [g0, g1, g2, g3]
}

/// Compute the four right-handed proper rotations $R \in SO(3)$ ($\det(R) = +1$) formed from
/// the signed 3x3 Jacobi SVD of $F^T F$.
///
/// The first entry matches standard closest-rotation polar projection; the remaining three
/// flip pairs of singular axes so callers can avoid picking a rotated mirror that traps a
/// constrained/pinned element on an inverted face.
#[must_use]
fn proper_rotation_so3_candidates(f: &Mat3) -> [Mat3; 4] {
    let ata = f.transpose() * *f;
    let mut d = [
        [ata.x_axis.x, ata.y_axis.x, ata.z_axis.x],
        [ata.x_axis.y, ata.y_axis.y, ata.z_axis.y],
        [ata.x_axis.z, ata.y_axis.z, ata.z_axis.z],
    ];
    let mut v = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for _ in 0..12 {
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = d[p][q];
            if apq.abs() < 1e-10 {
                continue;
            }
            let app = d[p][p];
            let aqq = d[q][q];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            d[p][p] = app - t * apq;
            d[q][q] = aqq + t * apq;
            d[p][q] = 0.0;
            d[q][p] = 0.0;
            let r = 3 - p - q;
            let arp = d[r][p];
            let arq = d[r][q];
            d[r][p] = c * arp - s * arq;
            d[p][r] = d[r][p];
            d[r][q] = s * arp + c * arq;
            d[q][r] = d[r][q];
            for row in &mut v {
                let vrp = row[p];
                let vrq = row[q];
                row[p] = c * vrp - s * vrq;
                row[q] = s * vrp + c * vrq;
            }
        }
    }

    let mut cols = [
        Vec3::new(v[0][0], v[1][0], v[2][0]),
        Vec3::new(v[0][1], v[1][1], v[2][1]),
        Vec3::new(v[0][2], v[1][2], v[2][2]),
    ];
    let mut vals = [d[0][0].max(0.0), d[1][1].max(0.0), d[2][2].max(0.0)];

    // Sort eigenvalues descending so index 2 holds the smallest singular value.
    for i in 0..2 {
        for j in (i + 1)..3 {
            if vals[j] > vals[i] {
                vals.swap(i, j);
                cols.swap(i, j);
            }
        }
    }
    if cols[0].cross(cols[1]).dot(cols[2]) < 0.0 {
        cols[2] = -cols[2];
    }
    let v_mat = Mat3::from_cols(cols[0], cols[1], cols[2]);
    let s0 = vals[0].sqrt();
    let s1 = vals[1].sqrt();

    if s0 <= 1e-6 {
        return [Mat3::IDENTITY; 4];
    }

    let fv0 = *f * cols[0];
    let fv1 = *f * cols[1];
    let u0 = (fv0 / s0).normalize_or_zero();
    let u1 = if s1 > 1e-6 {
        let proj = fv1 / s1;
        let ortho = proj - u0 * u0.dot(proj);
        if ortho.length_squared() > 1e-10 {
            ortho.normalize()
        } else {
            any_perpendicular_unit(u0)
        }
    } else {
        any_perpendicular_unit(u0)
    };
    let u2 = u0.cross(u1).normalize_or_zero();
    let vt = v_mat.transpose();

    const SIGNS: [[f32; 3]; 4] = [
        [1.0, 1.0, 1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, 1.0, -1.0],
        [1.0, -1.0, -1.0],
    ];
    SIGNS.map(|[a, b, c]| {
        let r = Mat3::from_cols(u0 * a, u1 * b, u2 * c) * vt;
        if r.is_finite() { r } else { Mat3::IDENTITY }
    })
}

#[inline]
pub(crate) fn any_perpendicular_unit(n: Vec3) -> Vec3 {
    let ref_axis = if n.x.abs() < 0.85 { Vec3::X } else { Vec3::Y };
    ref_axis.cross(n).normalize_or_zero()
}

fn solve_tet_element_xpbd(
    elem: &mut TetrahedronElement,
    particles: &mut [TetSoftBodyParticle],
    sub_dt: f32,
) {
    let idx = elem.indices;
    let w = [
        particles[idx[0]].inv_mass,
        particles[idx[1]].inv_mass,
        particles[idx[2]].inv_mass,
        particles[idx[3]].inv_mass,
    ];
    if w[0] + w[1] + w[2] + w[3] <= 0.0 {
        return;
    }

    let f = elem.deformation_gradient(particles);
    if !f.is_finite() {
        return;
    }
    let j = f.determinant();
    let dm_inv_t = elem.dm_inv.transpose();
    let dt2_vol = (sub_dt * sub_dt * elem.rest_volume).max(1e-12);

    // When J <= inversion threshold, recover proper SO(3) orientation via SVD polar projection
    // before engaging coupled Neo-Hookean hydrostatic/deviatoric XPBD. Evaluate all four
    // right-handed SO(3) SVD sign-pair rotations and pick the one whose mass-weighted XPBD step
    // yields the largest first-order signed-volume increase dJ. Because the four rotations sum
    // to 0 and <cof(F), F>_W = det(F) * sum_k w_k |c_k|^2 < 0 when det(F) < 0, at least one
    // candidate is guaranteed to ascend signed volume even when a pinned base causes standard
    // closest-rotation SVD to select a rotated mirror trap (e.g. R = diag(1, -1, -1)).
    if j <= 1e-3 {
        elem.lambda_dev = 0.0;
        elem.lambda_vol = 0.0;

        let alpha_p = 1.0 / (elem.mu * dt2_vol);
        let g_vol = gradients_from_matrix(&matrix_cofactor(&f), &dm_inv_t);
        let candidates = proper_rotation_so3_candidates(&f);

        let mut best: Option<(f32, f32, f32, [Vec3; 4])> = None;
        for (i, r) in candidates.iter().enumerate() {
            let diff = f - *r;
            let c_polar = frobenius_norm_sq(&diff).sqrt();
            if c_polar <= 1e-6 || !c_polar.is_finite() {
                continue;
            }
            let df = diff / c_polar;
            let grads = gradients_from_matrix(&df, &dm_inv_t);
            let mut denom = alpha_p;
            let mut dj_dir = 0.0_f32;
            for k in 0..4 {
                let wk = w[k];
                if wk > 0.0 {
                    denom += wk * grads[k].length_squared();
                    dj_dir -= wk * g_vol[k].dot(grads[k]);
                }
            }
            if denom <= 1e-12 || !denom.is_finite() {
                continue;
            }
            let dj_step = (c_polar / denom) * dj_dir;
            let replace = match best {
                None => true,
                Some((best_dj, _, _, _)) => i > 0 && dj_step > best_dj + 1e-7,
            };
            if replace {
                best = Some((dj_step, c_polar, denom, grads));
            }
        }

        if let Some((_, c_polar, denom, grads)) = best {
            let d_lambda = -c_polar / denom;
            for k in 0..4 {
                if w[k] > 0.0 {
                    let delta = grads[k] * (w[k] * d_lambda);
                    if delta.is_finite() {
                        particles[idx[k]].position += delta;
                    }
                }
            }
        }
        return;
    }

    // Coupled 2x2 Macklin & Müller (2021) Neo-Hookean XPBD:
    //   C_dev = ||F||_F (deviatoric energy 0.5 * mu * (||F||_F^2 - 3))
    //   C_vol = det(F) - (1 + mu / lambda)
    let c_dev = frobenius_norm_sq(&f).sqrt();
    if c_dev <= 1e-8 {
        return;
    }
    let gamma = 1.0 + elem.mu / elem.lambda.max(1e-6);
    let c_vol = j - gamma;

    let df_dev = f / c_dev;
    let df_vol = matrix_cofactor(&f);
    let g_dev = gradients_from_matrix(&df_dev, &dm_inv_t);
    let g_vol = gradients_from_matrix(&df_vol, &dm_inv_t);

    let alpha_d = 1.0 / (elem.mu * dt2_vol);
    let alpha_v = 1.0 / (elem.lambda.max(1e-6) * dt2_vol);

    let mut a00 = alpha_d;
    let mut a11 = alpha_v;
    let mut a01 = 0.0_f32;
    for k in 0..4 {
        let wk = w[k];
        if wk > 0.0 {
            a00 += wk * g_dev[k].length_squared();
            a11 += wk * g_vol[k].length_squared();
            a01 += wk * g_dev[k].dot(g_vol[k]);
        }
    }

    let det2 = a00 * a11 - a01 * a01;
    if det2.abs() <= 1e-18 || !det2.is_finite() {
        return;
    }

    let b0 = -c_dev - alpha_d * elem.lambda_dev;
    let b1 = -c_vol - alpha_v * elem.lambda_vol;
    let d_lambda_d = (a11 * b0 - a01 * b1) / det2;
    let d_lambda_v = (a00 * b1 - a01 * b0) / det2;

    if !d_lambda_d.is_finite() || !d_lambda_v.is_finite() {
        return;
    }

    elem.lambda_dev += d_lambda_d;
    elem.lambda_vol += d_lambda_v;

    for k in 0..4 {
        if w[k] > 0.0 {
            let delta = (g_dev[k] * d_lambda_d + g_vol[k] * d_lambda_v) * w[k];
            if delta.is_finite() {
                particles[idx[k]].position += delta;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_grid_cloth(
        nx: usize,
        ny: usize,
        spacing: f32,
        y_height: f32,
    ) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let mut verts = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                verts.push(Vec3::new(
                    i as f32 * spacing,
                    y_height - j as f32 * spacing,
                    0.0,
                ));
            }
        }
        let mut faces = Vec::new();
        for j in 0..(ny - 1) {
            for i in 0..(nx - 1) {
                let a = (j * nx + i) as u32;
                let b = a + 1;
                let c = a + nx as u32;
                let d = c + 1;
                faces.push([a, c, b]);
                faces.push([b, c, d]);
            }
        }
        (verts, faces)
    }

    #[test]
    fn fp16_fp32_roundtrip_parity() {
        let weights = TinyNedoV3Weights::procedural_default(42);
        let f16_bytes = weights.to_f16_bytes();
        assert_eq!(f16_bytes.len(), NEDO_F16_BYTES);
        assert_eq!(f16_bytes.len(), 26_768);

        let decoded = TinyNedoV3Weights::from_f16_bytes(&f16_bytes).expect("decode f16");
        assert_eq!(decoded.data.len(), NEDO_TOTAL_WEIGHTS);

        for (&orig, &dec) in weights.data.iter().zip(decoded.data.iter()) {
            let tol = orig.abs() * 1.0e-3 + 1.0e-5;
            assert!(
                (orig - dec).abs() <= tol,
                "f16 roundtrip mismatch: orig={orig}, dec={dec}"
            );
        }

        // Exact subnormal/edge-case checks
        assert_eq!(f16_to_f32(f32_to_f16(0.0)), 0.0);
        assert_eq!(f16_to_f32(f32_to_f16(-1.5)), -1.5);
        assert_eq!(f16_to_f32(f32_to_f16(65504.0)), 65504.0);
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn fixed_point_grad64_is_order_independent_and_commutative() {
        let contribs = [
            12.345_678_f32,
            -0.000_012_3,
            999.125,
            -999.125,
            0.000_000_4,
            -12.345_678,
            42.5,
            -0.125,
        ];

        let mut acc_fwd = DeterministicFixedPointGrad64::new();
        for &c in &contribs {
            acc_fwd.add(c);
        }

        let mut acc_rev = DeterministicFixedPointGrad64::new();
        for &c in contribs.iter().rev() {
            acc_rev.add(c);
        }

        let mut acc_perm = DeterministicFixedPointGrad64::new();
        for idx in [3, 0, 7, 2, 5, 1, 6, 4] {
            acc_perm.add(contribs[idx]);
        }

        assert_eq!(acc_fwd, acc_rev);
        assert_eq!(acc_fwd, acc_perm);
        assert_eq!(acc_fwd.to_f32().to_bits(), acc_rev.to_f32().to_bits());
        let expected_f64: f64 = contribs.iter().map(|&c| f64::from(c)).sum();
        assert!((f64::from(acc_fwd.to_f32()) - expected_f64).abs() < 1.0e-5);
    }

    #[test]
    fn planar_dat_guarantees_zero_penetration_on_vt_and_ee_pairs() {
        let solver = PlanarDatSolver::new(0.95, 1.0);

        // Case 1: Vertex approaching triangle across z = 0
        let candidate_vt = vec![
            Vec3::new(0.25, 0.25, 0.05),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let mut deltas_vt = vec![
            Vec3::new(0.0, 0.0, -0.20),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO,
        ];
        let faces = [[1, 2, 3]];
        solver.truncate_displacements(
            &candidate_vt,
            &mut deltas_vt,
            &faces,
            &[(0, 0)],
            &[],
            &[],
            None,
        );
        let after_v = candidate_vt[0] + deltas_vt[0];
        assert!(
            after_v.z > 0.0,
            "VT vertex crossed triangle plane! z={}",
            after_v.z
        );

        // Case 2: Crossing edge-edge pair
        let candidate_ee = vec![
            Vec3::new(-0.5, 0.0, 0.05),
            Vec3::new(0.5, 0.0, 0.05),
            Vec3::new(0.0, -0.5, 0.0),
            Vec3::new(0.0, 0.5, 0.0),
        ];
        let mut deltas_ee = vec![
            Vec3::new(0.0, 0.0, -0.25),
            Vec3::new(0.0, 0.0, -0.25),
            Vec3::ZERO,
            Vec3::ZERO,
        ];
        let edges = [[0, 1], [2, 3]];
        solver.truncate_displacements(
            &candidate_ee,
            &mut deltas_ee,
            &[],
            &[],
            &edges,
            &[(0, 1)],
            None,
        );
        let after_a = candidate_ee[0] + deltas_ee[0];
        let after_b = candidate_ee[1] + deltas_ee[1];
        assert!(
            after_a.z > 0.0 && after_b.z > 0.0,
            "EE edge crossed opposing edge! a.z={}, b.z={}",
            after_a.z,
            after_b.z
        );
    }

    #[test]
    fn live_tearing_and_elastoplastic_yield() {
        let rest = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
        ];
        let faces = vec![[0, 1, 2], [1, 3, 2]];
        let mut membrane = AnisotropicClothMembrane::from_rest_mesh(&rest, faces, 200.0, 200.0);
        membrane.enable_plastic = true;
        membrane.enable_tear = true;
        membrane.yield_thresh = 1.1;
        membrane.tear_thresh = 1.75;

        // First stretch face 0 past yield (1.3x) -> plastic relaxation, not torn
        let mut deformed = rest.clone();
        deformed[0] = Vec3::new(-0.3, 0.0, 0.0);
        let dm_before = membrane.face_dm_inv[0];
        let rep1 = membrane.apply_plastic_and_tear(&deformed);
        assert_eq!(rep1.newly_torn_faces, 0);
        assert!(rep1.plastic_relaxed_faces >= 1);
        assert!(membrane.face_dm_inv[0][0].abs() < dm_before[0].abs());

        // Now stretch past tear limit (2.5x) -> face tears
        deformed[0] = Vec3::new(-1.5, 0.0, 0.0);
        let rep2 = membrane.apply_plastic_and_tear(&deformed);
        assert!(rep2.newly_torn_faces >= 1);
        assert!(membrane.face_torn[0]);
        assert_eq!(membrane.face_area[0], 0.0);
    }

    #[test]
    fn cosserat_rod_gravity_and_wind_stability() {
        let rest = vec![
            Vec3::new(0.0, 1.5, 0.0),
            Vec3::new(0.0, 1.3, 0.0),
            Vec3::new(0.0, 1.1, 0.0),
            Vec3::new(0.0, 0.9, 0.0),
        ];
        let chains = vec![vec![0, 1, 2, 3]];
        let mut rod = CosseratElasticRod::from_chains(&rest, &chains, 120.0, 8.0);
        rod.wind_vel = Vec3::new(4.0, 0.0, 0.0);
        rod.wind_drag_coeff = 0.8;

        let mut solver = TinyNedoDeformSolver::new(
            rest,
            &rod.segments,
            TinyNedoV3Weights::procedural_default(99),
        );
        solver.rods = Some(rod);
        solver.pin_vertex(0);

        for _ in 0..20 {
            let rep = solver.step(1.0 / 60.0, 4);
            assert!(rep.max_grad_norm.is_finite());
        }

        for (i, &p) in solver.pos_curr.iter().enumerate() {
            assert!(p.is_finite(), "rod node {i} non-finite: {p:?}");
        }
        assert!(
            solver.pos_curr[3].x > 0.0,
            "expected cross-wind to deflect tip in +X"
        );
    }

    #[test]
    fn solid_angle_mesh_sdf_classifies_inside_and_outside_cube() {
        // Unit cube centered at origin [-0.5, 0.5]^3 with outward CCW triangles
        let v = [
            Vec3::new(-0.5, -0.5, -0.5),
            Vec3::new(0.5, -0.5, -0.5),
            Vec3::new(0.5, 0.5, -0.5),
            Vec3::new(-0.5, 0.5, -0.5),
            Vec3::new(-0.5, -0.5, 0.5),
            Vec3::new(0.5, -0.5, 0.5),
            Vec3::new(0.5, 0.5, 0.5),
            Vec3::new(-0.5, 0.5, 0.5),
        ];
        let tris = [
            [v[0], v[2], v[1]],
            [v[0], v[3], v[2]], // -Z
            [v[4], v[5], v[6]],
            [v[4], v[6], v[7]], // +Z
            [v[0], v[1], v[5]],
            [v[0], v[5], v[4]], // -Y
            [v[3], v[7], v[6]],
            [v[3], v[6], v[2]], // +Y
            [v[0], v[4], v[7]],
            [v[0], v[7], v[3]], // -X
            [v[1], v[2], v[6]],
            [v[1], v[6], v[5]], // +X
        ];

        let inside = SolidAngleMeshSdfBaker::query_point(Vec3::new(0.1, -0.1, 0.05), &tris);
        assert!(inside.winding_number.abs() > 0.5);
        assert!(inside.signed_distance < 0.0);

        let outside = SolidAngleMeshSdfBaker::query_point(Vec3::new(1.5, 0.0, 0.0), &tris);
        assert!(outside.winding_number.abs() < 0.5);
        assert!((outside.signed_distance - 1.0).abs() < 1.0e-4);

        let grid = SolidAngleMeshSdfBaker::bake_voxel_grid(
            &tris,
            Vec3::splat(-1.0),
            Vec3::splat(1.0),
            [8, 8, 8],
        );
        let (_, d_in) = grid.sample_trilinear(Vec3::ZERO);
        let (_, d_out) = grid.sample_trilinear(Vec3::new(0.9, 0.0, 0.0));
        assert!(d_in < 0.0);
        assert!(d_out > 0.0);
    }

    #[test]
    fn deterministic_step_reproducibility_and_rigid_coupling() {
        let (verts, faces) = make_grid_cloth(4, 4, 0.25, 1.0);
        let membrane = AnisotropicClothMembrane::from_rest_mesh(&verts, faces, 150.0, 150.0);
        let edges = membrane.edges.clone();
        let weights = TinyNedoV3Weights::procedural_default(777);

        let mut solver_a = TinyNedoDeformSolver::new(verts.clone(), &edges, weights.clone());
        solver_a.cloth = Some(membrane.clone());
        solver_a.pin_vertex(0);
        solver_a.pin_vertex(3);
        solver_a.rigid_coupling = Some(TwoWayRigidCoupling::new(vec![CoupledRigidBody {
            position: Vec3::new(0.375, 0.6, 0.05),
            inv_mass: 1.0,
            velocity: Vec3::ZERO,
            radius: 0.2,
            orientation: Quat::IDENTITY,
            angular_velocity: Vec3::ZERO,
            inv_inertia: 2.0,
            box_half_extents: Vec3::ZERO,
            kind: RigidColliderKind::Sphere,
        }]));

        let mut solver_b = solver_a.clone();
        for _ in 0..10 {
            solver_a.step(1.0 / 60.0, 4);
            solver_b.step(1.0 / 60.0, 4);
        }

        assert_eq!(solver_a.pos_curr, solver_b.pos_curr);
        assert_eq!(solver_a.vel_curr, solver_b.vel_curr);
        assert_eq!(solver_a.rigid_coupling, solver_b.rigid_coupling);

        // Also test coarse-to-fine upsampler preserves bound rest positions
        let upsampler = CoarseToFineCageUpsampler::bind_to_coarse_triangles(
            &[Vec3::new(0.3, 0.9, 0.02)],
            &verts,
            &membrane.faces,
        );
        let mut fine_pos = vec![Vec3::ZERO; 1];
        let mut fine_norm = vec![Vec3::ZERO; 1];
        upsampler.upsample(&verts, &mut fine_pos, &mut fine_norm);
        assert!((fine_pos[0] - Vec3::new(0.3, 0.9, 0.02)).length() < 1.0e-4);
        assert!(fine_norm[0].length() > 0.99);
    }

    #[test]
    fn trained_v3_weights_load_cleanly_and_step_cloth() {
        let weights = TinyNedoV3Weights::trained_v3();
        assert_eq!(weights.data.len(), NEDO_TOTAL_WEIGHTS);
        assert!(
            weights.data.iter().all(|w| w.is_finite()),
            "trained_v3 weights must all be finite"
        );
        assert_eq!(weights.to_f16_bytes().len(), 26_768);

        let (verts, faces) = make_grid_cloth(4, 4, 0.25, 1.0);
        let membrane = AnisotropicClothMembrane::from_rest_mesh(&verts, faces, 150.0, 150.0);
        let edges = membrane.edges.clone();

        let mut solver = TinyNedoDeformSolver::new(verts, &edges, weights);
        solver.cloth = Some(membrane);
        solver.pin_vertex(0);
        solver.pin_vertex(3);

        for _ in 0..10 {
            let rep = solver.step(1.0 / 60.0, 4);
            assert!(rep.max_grad_norm.is_finite());
        }

        for (i, &p) in solver.pos_curr.iter().enumerate() {
            assert!(p.is_finite(), "cloth vertex {i} non-finite: {p:?}");
        }
    }

    #[inline]
    fn point_to_segment_distance(p: Vec3, a: Vec3, b: Vec3) -> f32 {
        let ab = b - a;
        let len_sq = ab.length_squared();
        if len_sq <= 1e-8 {
            return (p - a).length();
        }
        let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
        let closest = a + ab * t;
        (p - closest).length()
    }

    #[test]
    fn xpbd_cloth_pinned_cape_with_lra_does_not_overstretch_under_high_g() {
        let mut cloth = XpbdClothMesh::new_cape_grid(
            Vec3::new(0.0, 2.0, 0.0),
            CapeGridConfig {
                cols: 5,
                rows: 8,
                spacing_m: 0.25,
                particle_mass_kg: 0.1,
                compliance_distance: 1e-6,
                compliance_bending: 1e-3,
                tether_scale: 1.02,
            },
        );
        let rest_drop = 7.0 * 0.25; // 1.75m total length from top pin to bottom hem.

        // Simulate intense 50 m/s^2 downward orbital dive acceleration.
        for _ in 0..90 {
            cloth.step(1.0 / 60.0, 6, Vec3::new(0.0, -50.0, 0.0), Vec3::ZERO);
        }

        // Top row stays pinned at y = 2.0; bottom hem stays bounded by geodesic LRA tether.
        let top_left = cloth.particles[0].position;
        assert!((top_left.y - 2.0).abs() < 1e-6);

        let bottom_center = cloth.particles[7 * 5 + 2].position;
        let actual_drop = top_left.y - bottom_center.y;
        assert!(
            actual_drop <= rest_drop * 1.05,
            "LRA tether should prevent rubber stretching: drop={actual_drop}, rest={rest_drop}"
        );
    }

    #[test]
    fn xpbd_cloth_deflects_outside_body_capsule_collider() {
        let mut cloth = XpbdClothMesh::new_cape_grid(
            Vec3::new(-0.5, 2.0, 0.0),
            CapeGridConfig {
                cols: 5,
                rows: 6,
                spacing_m: 0.25,
                particle_mass_kg: 0.1,
                compliance_distance: 1e-5,
                compliance_bending: 1e-3,
                tether_scale: 1.03,
            },
        );
        let cap_a = Vec3::new(0.0, 0.8, 0.15);
        let cap_b = Vec3::new(0.0, 1.8, 0.15);
        let cap_r = 0.25;
        cloth.colliders.push(ClothBodyCollider::Capsule {
            a: cap_a,
            b: cap_b,
            radius: cap_r,
            friction: 0.4,
        });

        // Blow wind toward +Z directly into the character capsule.
        for _ in 0..60 {
            cloth.step(
                1.0 / 60.0,
                6,
                Vec3::new(0.0, -9.81, 0.0),
                Vec3::new(0.0, 0.0, 12.0),
            );
        }

        for p in &cloth.particles {
            if !p.is_pinned() {
                let d = point_to_segment_distance(p.position, cap_a, cap_b);
                assert!(
                    d >= cap_r - 1e-4,
                    "cloth particle penetrated capsule collider: d={d} < {cap_r}"
                );
            }
        }
    }

    #[test]
    fn xpbd_cloth_aerodynamic_wind_billows_cape_downwind() {
        let mut cloth = XpbdClothMesh::new_cape_grid(
            Vec3::new(-0.4, 2.0, 0.0),
            CapeGridConfig {
                cols: 4,
                rows: 6,
                spacing_m: 0.25,
                particle_mass_kg: 0.08,
                compliance_distance: 1e-5,
                compliance_bending: 2e-3,
                tether_scale: 1.03,
            },
        );
        for _ in 0..60 {
            cloth.step(
                1.0 / 60.0,
                4,
                Vec3::new(0.0, -9.81, 0.0),
                Vec3::new(0.0, 0.0, 15.0),
            );
        }
        let hem = cloth.particles[5 * 4 + 2].position;
        assert!(
            hem.z > 0.4,
            "wind along +Z should billow cape hem downwind, z={}",
            hem.z
        );
    }

    #[test]
    fn xpbd_dihedral_bending_restores_folded_sheet_toward_flat_rest() {
        let mut cloth = XpbdClothMesh::new_cape_grid(
            Vec3::new(0.0, 2.0, 0.0),
            CapeGridConfig {
                cols: 3,
                rows: 2,
                spacing_m: 0.5,
                particle_mass_kg: 0.1,
                compliance_distance: 1e-6,
                compliance_bending: 1e-5,
                tether_scale: 1.2,
            },
        );
        // Fold bottom row upward in Z out of plane while top row remains pinned.
        for c in 0..3 {
            cloth.particles[3 + c].position.z += 0.35;
            cloth.particles[3 + c].prev_position = cloth.particles[3 + c].position;
        }
        let z_before = cloth.particles[4].position.z;
        for _ in 0..45 {
            cloth.step(1.0 / 60.0, 6, Vec3::ZERO, Vec3::ZERO);
        }
        let z_after = cloth.particles[4].position.z;
        assert!(
            z_after.abs() < z_before.abs(),
            "bending compliance should relax folded sheet back toward flat rest: before={z_before}, after={z_after}"
        );
    }

    #[test]
    fn xpbd_cloth_sphere_collider_pushes_particles_outside_radius() {
        let mut cloth = XpbdClothMesh::new_cape_grid(
            Vec3::new(-0.5, 2.0, 0.0),
            CapeGridConfig {
                cols: 4,
                rows: 4,
                spacing_m: 0.25,
                particle_mass_kg: 0.1,
                compliance_distance: 1e-5,
                compliance_bending: 1e-3,
                tether_scale: 1.05,
            },
        );
        let center = Vec3::new(-0.1, 1.4, 0.0);
        let radius = 0.35;
        cloth.colliders.push(ClothBodyCollider::Sphere {
            center,
            radius,
            friction: 0.3,
        });

        for _ in 0..40 {
            cloth.step(1.0 / 60.0, 6, Vec3::new(0.0, -9.81, 0.0), Vec3::ZERO);
        }

        for p in &cloth.particles {
            if !p.is_pinned() {
                assert!(
                    (p.position - center).length() >= radius - 1e-4,
                    "particle penetrated sphere collider"
                );
            }
        }
    }

    fn unit_tetrahedron_mesh(youngs: f32, nu: f32) -> ChaosFleshTetMesh {
        let verts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let tets = vec![[0, 1, 2, 3]];
        let mut mesh = ChaosFleshTetMesh::new(&verts, &tets, 1000.0, youngs, nu);
        mesh.gravity = Vec3::ZERO;
        mesh
    }

    #[test]
    fn chaos_flesh_rest_tetrahedron_exact_equilibrium() {
        let mut mesh = unit_tetrahedron_mesh(50_000.0, 0.42);
        let rest_vol = mesh.total_rest_volume();
        assert!((rest_vol - (1.0 / 6.0)).abs() < 1e-6);

        for _ in 0..30 {
            mesh.step(1.0 / 60.0);
        }
        assert!(
            (mesh.total_current_volume() - rest_vol).abs() < 1e-5,
            "rest tet must stay at exact volume"
        );
        assert!(
            mesh.elements[0]
                .deviatoric_frobenius_error(&mesh.particles)
                .abs()
                < 1e-5
        );
    }

    #[test]
    fn chaos_flesh_compressed_and_stretched_tet_recovers_rest_volume() {
        let mut mesh = unit_tetrahedron_mesh(80_000.0, 0.40);
        mesh.pin_particle(0);
        let rest_vol = mesh.total_rest_volume();

        // Compress along X and stretch along Y.
        mesh.particles[1].position = Vec3::new(0.35, 0.0, 0.0);
        mesh.particles[2].position = Vec3::new(0.0, 2.2, 0.0);
        assert!(mesh.total_current_volume() < rest_vol * 0.9);

        for _ in 0..90 {
            mesh.step(1.0 / 60.0);
        }
        let vol_after = mesh.total_current_volume();
        assert!(
            (vol_after - rest_vol).abs() < 0.02,
            "expected recovered volume ~={rest_vol}, got {vol_after}"
        );
        assert!(mesh.particles.iter().all(|p| p.position.is_finite()));
    }

    #[test]
    fn chaos_flesh_inverted_tetrahedron_recovers_positive_volume_without_nans() {
        let mut mesh = unit_tetrahedron_mesh(300_000.0, 0.35);
        mesh.pin_particle(0);
        mesh.pin_particle(1);
        mesh.pin_particle(2);
        let rest_vol = mesh.total_rest_volume();

        // Flip free vertex 3 across the base plane into a fully inverted state (det(F) = -1 < 0)!
        mesh.particles[3].position = Vec3::new(0.0, 0.0, -1.0);
        assert!(mesh.elements[0].det_f(&mesh.particles) < -0.9);
        assert_eq!(mesh.inverted_element_count(), 1);

        for _ in 0..90 {
            mesh.step(1.0 / 60.0);
        }
        let det_after = mesh.elements[0].det_f(&mesh.particles);
        let vol_after = mesh.total_current_volume();
        assert!(
            det_after > 0.95,
            "inverted tet must un-invert, det(F)={det_after}"
        );
        assert!(
            (vol_after - rest_vol).abs() < 0.01,
            "expected recovered rest volume ~={rest_vol}, got {vol_after}"
        );
        assert!(
            mesh.particles
                .iter()
                .all(|p| p.position.is_finite() && p.velocity.is_finite())
        );
    }

    #[test]
    fn chaos_flesh_mirror_inverted_pinned_base_recovers_positive_volume() {
        // Reproduces proptest failure: inversion_y >= 1.0 makes Y the largest singular value,
        // so global SO(3) polar projection selects R = diag(1, -1, -1) and traps the free apex.
        let rest = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.25, 1.0, 0.25),
        ];
        for (inversion_y, youngs, nu) in [
            (1.0006889_f32, 8_000.0_f32, 0.35_f32),
            (1.0, 8_000.0, 0.35),
            (1.8, 8_000.0, 0.35),
            (1.0006889, 8_000.0, 0.0),
        ] {
            let mut tet = ChaosFleshTetMesh::new(&rest, &[[0, 1, 2, 3]], 1000.0, youngs, nu);
            tet.gravity = Vec3::ZERO;
            tet.damping = 6.0;
            tet.pin_particle(0);
            tet.pin_particle(1);
            tet.pin_particle(2);
            tet.particles[3].position.y = -inversion_y;
            tet.particles[3].prev_position = tet.particles[3].position;
            assert_eq!(tet.inverted_element_count(), 1);

            for _ in 0..90 {
                tet.step(1.0 / 60.0);
            }
            let min_det = tet.min_det_f();
            let vol = tet.total_current_volume();
            assert!(
                min_det.is_finite() && min_det > 0.0 && vol.is_finite() && vol > 0.0,
                "failed for inversion_y={inversion_y} youngs={youngs} nu={nu}: min_det={min_det}, vol={vol}"
            );
        }
    }

    #[test]
    fn chaos_flesh_point_collapsed_and_triple_inverted_tet_recovers() {
        // Test completely collapsed (det(F)=0) and central inversion (F=-I).
        let mut mesh_zero = unit_tetrahedron_mesh(300_000.0, 0.35);
        for p in &mut mesh_zero.particles {
            p.position = Vec3::new(0.25, 0.25, 0.25);
        }
        for _ in 0..90 {
            mesh_zero.step(1.0 / 60.0);
        }
        assert!(
            mesh_zero.min_det_f() > 0.92,
            "det(F)={}",
            mesh_zero.min_det_f()
        );
        assert!(mesh_zero.particles.iter().all(|p| p.position.is_finite()));

        let mut mesh_triple = unit_tetrahedron_mesh(300_000.0, 0.35);
        for p in &mut mesh_triple.particles {
            p.position = -p.rest_position;
        }
        assert!(mesh_triple.min_det_f() < -0.9);
        for _ in 0..90 {
            mesh_triple.step(1.0 / 60.0);
        }
        assert!(
            mesh_triple.min_det_f() > 0.92,
            "det(F)={}",
            mesh_triple.min_det_f()
        );
    }

    #[test]
    fn chaos_flesh_multi_tet_cube_gravity_drop_and_floor_bounce() {
        // Partition unit cube [0,1]^3 + (0, 1.5, 0) into 5 non-overlapping tetrahedra.
        let base = Vec3::new(0.0, 1.5, 0.0);
        let verts = vec![
            base + Vec3::new(0.0, 0.0, 0.0), // 0
            base + Vec3::new(1.0, 0.0, 0.0), // 1
            base + Vec3::new(1.0, 1.0, 0.0), // 2
            base + Vec3::new(0.0, 1.0, 0.0), // 3
            base + Vec3::new(0.0, 0.0, 1.0), // 4
            base + Vec3::new(1.0, 0.0, 1.0), // 5
            base + Vec3::new(1.0, 1.0, 1.0), // 6
            base + Vec3::new(0.0, 1.0, 1.0), // 7
        ];
        let tets = vec![
            [0, 1, 3, 4],
            [1, 2, 3, 6],
            [1, 4, 5, 6],
            [3, 4, 6, 7],
            [1, 3, 4, 6],
        ];
        let mut cube = ChaosFleshTetMesh::new(&verts, &tets, 1000.0, 250_000.0, 0.40);
        cube.floor_y = Some(0.0);
        assert!((cube.total_rest_volume() - 1.0).abs() < 1e-5);

        for _ in 0..90 {
            cube.step(1.0 / 60.0);
        }
        assert_eq!(cube.inverted_element_count(), 0);
        assert!(cube.min_det_f() > 0.65);
        assert!((cube.total_current_volume() - 1.0).abs() < 0.15);
        assert!(cube.particles.iter().all(|p| p.position.y >= -1e-4));
    }

    #[test]
    fn wrap_angle_pi_local_is_o1_and_finite_guarded() {
        let pi = std::f32::consts::PI;
        assert_eq!(wrap_angle_pi_local(0.0), 0.0);
        for x in [pi, -pi, 1.5e8_f32, -1.5e8_f32] {
            let w = wrap_angle_pi_local(x);
            assert!(w.is_finite() && (-pi..=pi).contains(&w), "x={x}, w={w}");
        }
        assert_eq!(wrap_angle_pi_local(f32::INFINITY), 0.0);
        assert_eq!(wrap_angle_pi_local(f32::NEG_INFINITY), 0.0);
        assert_eq!(wrap_angle_pi_local(f32::NAN), 0.0);
    }

    fn find_broadphase_pairs_bruteforce_oracle(
        positions: &[Vec3],
        faces: &[[u32; 3]],
        face_torn: &[bool],
        edges: &[[u32; 2]],
        query_radius: f32,
    ) -> BroadphasePairLists {
        let mut vt_pairs = Vec::new();
        let mut ee_pairs = Vec::new();
        let r2 = query_radius * query_radius;

        for (v_idx, &p) in positions.iter().enumerate() {
            let v = v_idx as u32;
            for (f_idx, &[a, b, c]) in faces.iter().enumerate() {
                if face_torn.get(f_idx).copied().unwrap_or(false) {
                    continue;
                }
                if v == a || v == b || v == c {
                    continue;
                }
                let pa = positions[a as usize];
                let pb = positions[b as usize];
                let pc = positions[c as usize];
                let lo = pa.min(pb).min(pc) - Vec3::splat(query_radius);
                let hi = pa.max(pb).max(pc) + Vec3::splat(query_radius);
                if p.cmplt(lo).any() || p.cmpgt(hi).any() {
                    continue;
                }
                let q = closest_point_on_triangle(p, pa, pb, pc);
                if p.distance_squared(q) <= r2 {
                    vt_pairs.push((v, f_idx as u32));
                }
            }
        }

        for i in 0..edges.len() {
            let ea = edges[i];
            let p0 = positions[ea[0] as usize];
            let q0 = positions[ea[1] as usize];
            let lo0 = p0.min(q0) - Vec3::splat(query_radius);
            let hi0 = p0.max(q0) + Vec3::splat(query_radius);
            for (j_offset, &eb) in edges.iter().skip(i + 1).enumerate() {
                let j = i + 1 + j_offset;
                if ea[0] == eb[0] || ea[0] == eb[1] || ea[1] == eb[0] || ea[1] == eb[1] {
                    continue;
                }
                let p1 = positions[eb[0] as usize];
                let q1 = positions[eb[1] as usize];
                let lo1 = p1.min(q1);
                let hi1 = p1.max(q1);
                if hi0.cmplt(lo1).any() || hi1.cmplt(lo0).any() {
                    continue;
                }
                let (s, t) = seg_seg_st(p0, q0, p1, q1);
                if p0.lerp(q0, s).distance_squared(p1.lerp(q1, t)) <= r2 {
                    ee_pairs.push((i as u32, j as u32));
                }
            }
        }

        (vt_pairs, ee_pairs)
    }

    type FoldedClothMesh = (Vec<Vec3>, Vec<[u32; 3]>, Vec<bool>, Vec<[u32; 2]>);

    fn build_folded_cloth_mesh(nx: usize, ny: usize) -> FoldedClothMesh {
        let mut positions = Vec::with_capacity(nx * ny);
        let spacing = 0.05_f32;
        for j in 0..ny {
            for i in 0..nx {
                let u = i as f32 * spacing;
                let v = j as f32 * spacing;
                // Fold the cloth back onto itself along Y so there are real non-adjacent VT & EE overlaps.
                let fold_z = if j > ny / 2 {
                    (ny - 1 - j) as f32 * spacing
                } else {
                    v
                };
                let y = if j > ny / 2 {
                    0.025 + 0.015 * (u * 5.0).sin()
                } else {
                    0.015 * (u * 5.0).cos()
                };
                positions.push(Vec3::new(u, y, fold_z));
            }
        }
        let mut faces = Vec::with_capacity((nx - 1) * (ny - 1) * 2);
        let mut edge_set = std::collections::BTreeSet::new();
        for j in 0..(ny - 1) {
            for i in 0..(nx - 1) {
                let a = (j * nx + i) as u32;
                let b = (j * nx + i + 1) as u32;
                let c = ((j + 1) * nx + i) as u32;
                let d = ((j + 1) * nx + i + 1) as u32;
                faces.push([a, b, d]);
                faces.push([a, d, c]);
                for (u, v) in [(a, b), (b, d), (a, d), (d, c), (c, a)] {
                    edge_set.insert((u.min(v), u.max(v)));
                }
            }
        }
        let mut face_torn = vec![false; faces.len()];
        for idx in (0..faces.len()).step_by(17) {
            face_torn[idx] = true;
        }
        let edges: Vec<[u32; 2]> = edge_set.into_iter().map(|(u, v)| [u, v]).collect();
        (positions, faces, face_torn, edges)
    }

    #[test]
    fn planar_dat_sap_broadphase_matches_bruteforce_exact_parity() {
        let (positions, faces, face_torn, edges) = build_folded_cloth_mesh(12, 12);
        let query_radius = 0.06_f32;

        let (sap_vt, sap_ee) =
            PlanarDatSolver::find_broadphase_pairs(&positions, &faces, &face_torn, &edges, query_radius);
        let (bf_vt, bf_ee) =
            find_broadphase_pairs_bruteforce_oracle(&positions, &faces, &face_torn, &edges, query_radius);

        assert!(!bf_vt.is_empty() && !bf_ee.is_empty(), "expected non-empty folded cloth pairs");

        let sap_vt_set: std::collections::BTreeSet<_> = sap_vt.iter().copied().collect();
        let bf_vt_set: std::collections::BTreeSet<_> = bf_vt.iter().copied().collect();
        let sap_ee_set: std::collections::BTreeSet<_> = sap_ee.iter().copied().collect();
        let bf_ee_set: std::collections::BTreeSet<_> = bf_ee.iter().copied().collect();

        assert_eq!(sap_vt_set, bf_vt_set, "VT pair set mismatch vs brute-force");
        assert_eq!(sap_ee_set, bf_ee_set, "EE pair set mismatch vs brute-force");
        assert_eq!(sap_vt, bf_vt, "VT sorted output order mismatch vs brute-force");
        assert_eq!(sap_ee, bf_ee, "EE sorted output order mismatch vs brute-force");

        // NaN / Inf vertex & bad radius must never panic.
        let mut bad_pos = positions;
        bad_pos[3] = Vec3::NAN;
        bad_pos[7] = Vec3::INFINITY;
        let _ = PlanarDatSolver::find_broadphase_pairs(&bad_pos, &faces, &face_torn, &edges, query_radius);
        let (empty_vt, empty_ee) =
            PlanarDatSolver::find_broadphase_pairs(&bad_pos, &faces, &face_torn, &edges, f32::NAN);
        assert!(empty_vt.is_empty() && empty_ee.is_empty());
    }

    #[test]
    #[ignore = "release timing benchmark; run with --release -- --ignored --nocapture"]
    fn bench_planar_dat_2k_cloth_sap_vs_bruteforce() {
        let (positions, faces, face_torn, edges) = build_folded_cloth_mesh(45, 45);
        assert_eq!(positions.len(), 2025);
        let query_radius = 0.045_f32;

        // Verify parity on full 2k cloth first
        let (sap_vt, sap_ee) =
            PlanarDatSolver::find_broadphase_pairs(&positions, &faces, &face_torn, &edges, query_radius);
        let (bf_vt, bf_ee) =
            find_broadphase_pairs_bruteforce_oracle(&positions, &faces, &face_torn, &edges, query_radius);
        assert_eq!(sap_vt, bf_vt);
        assert_eq!(sap_ee, bf_ee);

        let mut bf_us = Vec::new();
        for _ in 0..7 {
            let t0 = std::time::Instant::now();
            let res = find_broadphase_pairs_bruteforce_oracle(
                std::hint::black_box(&positions),
                std::hint::black_box(&faces),
                std::hint::black_box(&face_torn),
                std::hint::black_box(&edges),
                std::hint::black_box(query_radius),
            );
            std::hint::black_box(res);
            bf_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        bf_us.sort_by(f64::total_cmp);

        let mut sap_us = Vec::new();
        for _ in 0..21 {
            let t0 = std::time::Instant::now();
            let res = PlanarDatSolver::find_broadphase_pairs(
                std::hint::black_box(&positions),
                std::hint::black_box(&faces),
                std::hint::black_box(&face_torn),
                std::hint::black_box(&edges),
                std::hint::black_box(query_radius),
            );
            std::hint::black_box(res);
            sap_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        sap_us.sort_by(f64::total_cmp);

        let bf_p50 = bf_us[bf_us.len() / 2];
        let bf_p99 = bf_us[(bf_us.len() - 1) * 99 / 100];
        let sap_p50 = sap_us[sap_us.len() / 2];
        let sap_p99 = sap_us[(sap_us.len() - 1) * 99 / 100];
        eprintln!(
            "BENCH_NEDO_2K_CLOTH: verts={} faces={} edges={} vt={} ee={} BEFORE_us(min={:.1}, p50={:.1}, p99={:.1}) AFTER_us(min={:.1}, p50={:.1}, p99={:.1}) speedup={:.1}x",
            positions.len(),
            faces.len(),
            edges.len(),
            sap_vt.len(),
            sap_ee.len(),
            bf_us[0],
            bf_p50,
            bf_p99,
            sap_us[0],
            sap_p50,
            sap_p99,
            bf_p50 / sap_p50,
        );
    }

    #[test]
    fn broadphase_ee_preserves_canonical_edge_order_for_nearly_parallel_edges() {
        let positions = vec![
            Vec3::new(0.9, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(-0.1, 0.0601, 0.0),
            Vec3::new(1.1, 0.0599, 0.0),
        ];
        let query_radius = 0.06;

        // Order A: edge 0 has larger lo.x (0.0) than edge 1 (-0.1), so X-SAP visits edge 1 first.
        let edges_a = vec![[0u32, 1], [2, 3]];
        let (_, ee_a) = PlanarDatSolver::find_broadphase_pairs(&positions, &[], &[], &edges_a, query_radius);
        let (_, bf_a) = find_broadphase_pairs_bruteforce_oracle(&positions, &[], &[], &edges_a, query_radius);
        assert_eq!(ee_a, bf_a);
        assert_eq!(ee_a, vec![(0, 1)]);

        // Order B: swapped edge indices (edge 0 now has smaller lo.x) also matches the oracle exactly.
        let edges_b = vec![[2u32, 3], [0, 1]];
        let (_, ee_b) = PlanarDatSolver::find_broadphase_pairs(&positions, &[], &[], &edges_b, query_radius);
        let (_, bf_b) = find_broadphase_pairs_bruteforce_oracle(&positions, &[], &[], &edges_b, query_radius);
        assert_eq!(ee_b, bf_b);
        assert!(ee_b.is_empty());
    }

    #[test]
    fn tiny_nedo_step_ignores_non_finite_and_non_positive_dt() {
        let (verts, faces) = make_grid_cloth(4, 4, 0.25, 1.0);
        let membrane = AnisotropicClothMembrane::from_rest_mesh(&verts, faces, 150.0, 150.0);
        let edges = membrane.edges.clone();
        let mut solver = TinyNedoDeformSolver::new(verts, &edges, TinyNedoV3Weights::trained_v3());
        solver.cloth = Some(membrane);
        solver.pin_vertex(0);
        solver.pin_vertex(3);

        // Advance once so velocities and last_grad/last_update are non-zero.
        let _ = solver.step(1.0 / 60.0, 3);
        let pos_before = solver.pos_curr.clone();
        let vel_before = solver.vel_curr.clone();
        let ls_before = solver.log_scale;

        for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.016] {
            let rep = solver.step(bad_dt, 4);
            assert_eq!(
                rep,
                TinyNedoStepReport::default(),
                "expected default report on bad dt={bad_dt}"
            );
            assert_eq!(solver.pos_curr, pos_before, "pos mutated on bad dt={bad_dt}");
            assert_eq!(solver.vel_curr, vel_before, "vel mutated on bad dt={bad_dt}");
            assert_eq!(
                solver.log_scale, ls_before,
                "log_scale mutated on bad dt={bad_dt}"
            );
            assert!(solver.pos_curr.iter().all(|p| p.is_finite()));
        }
    }

    #[test]
    fn xpbd_cloth_step_ignores_non_finite_and_non_positive_dt() {
        let mut cloth = XpbdClothMesh::new_cape_grid(
            Vec3::new(0.0, 2.0, 0.0),
            CapeGridConfig::default(),
        );
        cloth.step(
            1.0 / 60.0,
            4,
            Vec3::new(0.0, -9.81, 0.0),
            Vec3::new(0.0, 0.0, 6.0),
        );
        let before = cloth.particles.clone();

        for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.016] {
            cloth.step(
                bad_dt,
                4,
                Vec3::new(0.0, -9.81, 0.0),
                Vec3::new(0.0, 0.0, 6.0),
            );
            assert_eq!(
                cloth.particles, before,
                "XpbdClothMesh mutated on bad dt={bad_dt}"
            );
            assert!(
                cloth
                    .particles
                    .iter()
                    .all(|p| p.position.is_finite() && p.velocity.is_finite())
            );
        }
    }

    #[test]
    fn tiny_nedo_scratch_zero_steady_state_realloc_partial_eq_and_exact_parity() {
        // Folded 6x6 mesh ensures active V-cycle L1+L2 super-clusters AND active VT/EE Planar-DAT pairs.
        let (positions, faces, _face_torn, _edges) = build_folded_cloth_mesh(6, 6);
        let membrane = AnisotropicClothMembrane::from_rest_mesh(&positions, faces, 150.0, 150.0);
        let edges = membrane.edges.clone();
        let weights = TinyNedoV3Weights::trained_v3();

        let mut fast = TinyNedoDeformSolver::new(positions, &edges, weights);
        fast.cloth = Some(membrane);
        fast.broadphase_radius = 0.06;
        fast.pin_vertex(0);
        fast.pin_vertex(5);
        assert!(fast.hierarchy.num_clusters > 0 && fast.hierarchy.num_supers > 0);

        let mut fresh_each_step = fast.clone();

        // Warmup step populates all fixed-size scratch buffers (including dat_frac via active broadphase pairs).
        let rep0 = fast.step(1.0 / 60.0, 4);
        let rep0_ref = fresh_each_step.step(1.0 / 60.0, 4);
        assert_eq!(rep0, rep0_ref);
        assert!(
            !fast.scratch.vt_pairs.is_empty() || !fast.scratch.ee_pairs.is_empty(),
            "expected active broadphase pairs so truncate_displacements scratch path is exercised"
        );

        let snapshot_ptrs = |s: &TinyNedoScratch| -> [(usize, usize); 17] {
            [
                (s.inertial.as_ptr() as usize, s.inertial.capacity()),
                (s.candidate.as_ptr() as usize, s.candidate.capacity()),
                (s.grad_acc.as_ptr() as usize, s.grad_acc.capacity()),
                (s.grad.as_ptr() as usize, s.grad.capacity()),
                (s.dat_frac.as_ptr() as usize, s.dat_frac.capacity()),
                (
                    s.broadphase.sap_verts.as_ptr() as usize,
                    s.broadphase.sap_verts.capacity(),
                ),
                (
                    s.broadphase.sap_faces.as_ptr() as usize,
                    s.broadphase.sap_faces.capacity(),
                ),
                (
                    s.broadphase.sap_edges.as_ptr() as usize,
                    s.broadphase.sap_edges.capacity(),
                ),
                (
                    s.vcycle.h0_buf.as_ptr() as usize,
                    s.vcycle.h0_buf.capacity(),
                ),
                (s.vcycle.v_buf.as_ptr() as usize, s.vcycle.v_buf.capacity()),
                (
                    s.vcycle.coarse_acc.as_ptr() as usize,
                    s.vcycle.coarse_acc.capacity(),
                ),
                (
                    s.vcycle.coarse_h.as_ptr() as usize,
                    s.vcycle.coarse_h.capacity(),
                ),
                (
                    s.vcycle.super_acc.as_ptr() as usize,
                    s.vcycle.super_acc.capacity(),
                ),
                (
                    s.vcycle.super_h.as_ptr() as usize,
                    s.vcycle.super_h.capacity(),
                ),
                (
                    s.vcycle.super_out.as_ptr() as usize,
                    s.vcycle.super_out.capacity(),
                ),
                (
                    s.vcycle.coarse_out.as_ptr() as usize,
                    s.vcycle.coarse_out.capacity(),
                ),
                (
                    s.vcycle.deltas.as_ptr() as usize,
                    s.vcycle.deltas.capacity(),
                ),
            ]
        };

        let ptrs_before = snapshot_ptrs(&fast.scratch);

        for _ in 0..10 {
            let rep_fast = fast.step(1.0 / 60.0, 4);
            // Reset reference solver scratch before every step to simulate uncached fresh allocation.
            fresh_each_step.scratch = TinyNedoScratch::default();
            let rep_ref = fresh_each_step.step(1.0 / 60.0, 4);
            assert_eq!(rep_fast, rep_ref);

            let ptrs_after = snapshot_ptrs(&fast.scratch);
            assert_eq!(ptrs_after, ptrs_before, "TinyNedoScratch reallocated in steady state");
        }

        // Exact numerical parity (< 1e-6, bit-exact) + PartialEq ignores scratch.
        let mut max_pos_err = 0.0_f32;
        for (&a, &b) in fast.pos_curr.iter().zip(fresh_each_step.pos_curr.iter()) {
            max_pos_err = max_pos_err.max(a.distance(b));
        }
        assert!(max_pos_err < 1.0e-6, "TinyNedoDeformSolver parity err={max_pos_err}");
        assert_eq!(fast.pos_curr, fresh_each_step.pos_curr);
        assert_eq!(fast.vel_curr, fresh_each_step.vel_curr);
        assert_eq!(fast.log_scale, fresh_each_step.log_scale);

        fresh_each_step.scratch = TinyNedoScratch::default();
        assert_eq!(fast, fresh_each_step, "PartialEq must ignore TinyNedoScratch");

        // Public eval_vcycle matches eval_vcycle_into bit-for-bit.
        let grad_snapshot = fast.scratch.grad.clone();
        let (pub_deltas, pub_ls) = fast.eval_vcycle(&grad_snapshot);
        let scratch_ls = eval_vcycle_into(
            &fast.weights,
            &fast.hierarchy,
            &fast.pinned,
            &fast.last_grad,
            &fast.last_update,
            fast.log_scale,
            &grad_snapshot,
            &mut fast.scratch.vcycle,
        );
        assert_eq!(pub_deltas, fast.scratch.vcycle.deltas);
        assert_eq!(pub_ls, scratch_ls);
    }

    #[test]
    fn xpbd_cloth_scratch_zero_steady_state_realloc_and_exact_parity() {
        let mut fast = XpbdClothMesh::new_cape_grid(
            Vec3::new(-0.5, 2.0, 0.0),
            CapeGridConfig {
                cols: 5,
                rows: 7,
                spacing_m: 0.25,
                particle_mass_kg: 0.1,
                compliance_distance: 1e-5,
                compliance_bending: 1e-3,
                tether_scale: 1.03,
            },
        );
        fast.colliders.push(ClothBodyCollider::Capsule {
            a: Vec3::new(0.0, 0.8, 0.15),
            b: Vec3::new(0.0, 1.8, 0.15),
            radius: 0.22,
            friction: 0.35,
        });
        fast.colliders.push(ClothBodyCollider::Sphere {
            center: Vec3::new(-0.1, 1.2, 0.2),
            radius: 0.18,
            friction: 0.25,
        });

        let mut fresh_each_step = fast.clone();
        let gravity = Vec3::new(0.0, -9.81, 0.0);
        let wind = Vec3::new(1.5, 0.0, 10.0);

        // Warmup step populates scratch.
        fast.step(1.0 / 60.0, 5, gravity, wind);
        fresh_each_step.step(1.0 / 60.0, 5, gravity, wind);

        let ptrs_before = (
            fast.scratch.lambda_dist.as_ptr(),
            fast.scratch.lambda_dist.capacity(),
            fast.scratch.lambda_bend.as_ptr(),
            fast.scratch.lambda_bend.capacity(),
            fast.scratch.lambda_lra.as_ptr(),
            fast.scratch.lambda_lra.capacity(),
            fast.scratch.aero_forces.as_ptr(),
            fast.scratch.aero_forces.capacity(),
        );
        assert!(fast.scratch.lambda_dist.capacity() >= fast.distance_constraints.len());
        assert!(fast.scratch.lambda_bend.capacity() >= fast.bending_constraints.len());
        assert!(fast.scratch.lambda_lra.capacity() >= fast.lra_tethers.len());
        assert!(fast.scratch.aero_forces.capacity() >= fast.particles.len());

        for _ in 0..15 {
            fast.step(1.0 / 60.0, 5, gravity, wind);
            fresh_each_step.scratch = XpbdClothScratch::default();
            fresh_each_step.step(1.0 / 60.0, 5, gravity, wind);

            let ptrs_after = (
                fast.scratch.lambda_dist.as_ptr(),
                fast.scratch.lambda_dist.capacity(),
                fast.scratch.lambda_bend.as_ptr(),
                fast.scratch.lambda_bend.capacity(),
                fast.scratch.lambda_lra.as_ptr(),
                fast.scratch.lambda_lra.capacity(),
                fast.scratch.aero_forces.as_ptr(),
                fast.scratch.aero_forces.capacity(),
            );
            assert_eq!(ptrs_after, ptrs_before, "XpbdClothScratch reallocated in steady state");
        }

        let mut max_err = 0.0_f32;
        for (a, b) in fast.particles.iter().zip(fresh_each_step.particles.iter()) {
            max_err = max_err
                .max(a.position.distance(b.position))
                .max(a.velocity.distance(b.velocity));
        }
        assert!(max_err < 1.0e-6, "XpbdClothMesh parity err={max_err}");
        assert_eq!(fast.particles, fresh_each_step.particles);
        assert_eq!(fast.scratch, XpbdClothScratch::default());
    }
}
