// SPDX-License-Identifier: MPL-2.0
//! 1.00-Bit Pure Sign `{-1, +1}` L2 Basis + `AdaSign-Newton-Had8 ZO` Online NRC
//! (`tc15` + `M6_r003` + `v4.2` error-feedback fold)
//! (`foreplay-render::rays_house::soma_had8_nrc`, `MPL-2.0`, zero `unsafe`).
//!
//! ## Architecture
//! - Network shape: `16 -> 32 -> 32 -> 3` (`1,632` weights = `51` `u32` words; padded to
//!   `w_bits: [u32; 52]` for 16-byte alignment).
//! - Basis: `M = 12` frozen pure-sign `{-1, +1}` basis atoms ([`Had8BasisAtom`], `224 B` each)
//!   with **per-layer FP16 scales** (`layer_scales_f16: [u32; 2]`, per `tc15` beating per-atom
//!   scaling by `+10.8%` PPL).
//! - Inner dot: **zero float multiplies** (`select(-v, v, bit == 1)`), scaling once per atom per
//!   layer by `alpha_{m,l} = c_m * s_{m,l}`.
//! - Online trainer: [`WGSL_HAD8_NRC_ZO_TRAIN`] dispatched `(8, 1, 1)` at `@workgroup_size(64)`
//!   — one workgroup per Hadamard-8 antithetic direction `c ± eps * h_d`, **zero weight atomics**,
//!   and `3,552 B <= 4,096 B` workgroup shared memory (`4.19×` smaller than `haar_nrc`'s `14,872 B`).
//! - Optimizer: [`step_adasign_had8_cpu`] applies diagonal AdaSign-Newton preconditioning with
//!   `v4.2` error-feedback residual folding (`err_fold: [f32; 12]`).
//!
//! Note: [`Had8ZoState::default`] is all-zeros (`Zeroable`). For online training of this
//! bias-free 3-layer MLP without starting at the `c = 0` saddle point, initialize with
//! [`Had8ZoState::initial`].

#![forbid(unsafe_code)]

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};

use crate::rays_house::soma_fwht_kivi::{pack_f16x2, unpack_f16x2};

/// MLP input dimension.
pub const HAD8_INPUT_DIM: usize = 16;
/// MLP hidden layer 1 dimension.
pub const HAD8_H1_DIM: usize = 32;
/// MLP hidden layer 2 dimension.
pub const HAD8_H2_DIM: usize = 32;
/// MLP RGB output dimension.
pub const HAD8_OUT_DIM: usize = 3;

/// Packed `u32` word offset of layer 1 (`16 * 32 = 512` bits = `16` words).
pub const HAD8_W1_WORD_OFF: usize = 0;
/// Packed `u32` word offset of layer 2 (`32 * 32 = 1,024` bits = `32` words).
pub const HAD8_W2_WORD_OFF: usize = 16;
/// Packed `u32` word offset of layer 3 (`32 * 3 = 96` bits = `3` words).
pub const HAD8_W3_WORD_OFF: usize = 48;

/// Total pure-sign binary weights (`512 + 1024 + 96 = 1,632`).
pub const HAD8_WEIGHT_COUNT: usize =
    HAD8_INPUT_DIM * HAD8_H1_DIM + HAD8_H1_DIM * HAD8_H2_DIM + HAD8_H2_DIM * HAD8_OUT_DIM;
/// Exact `u32` words occupied by `1,632` 1-bit weights (`51`).
pub const HAD8_WEIGHT_WORDS_USED: usize = HAD8_WEIGHT_COUNT / 32;
/// Padded `u32` word stride for 16-byte alignment (`52 * 4 = 208 B`).
pub const HAD8_WEIGHT_WORDS_PADDED: usize = 52;

/// Number of frozen pure-sign basis atoms (`M = 12`).
pub const HAD8_BASIS_COUNT: usize = 12;
/// Number of parallel Hadamard-8 antithetic ZO directions (workgroups dispatched).
pub const HAD8_DIRS: usize = 8;
/// Compute threads per workgroup.
pub const HAD8_WG_SIZE: usize = 64;
/// Exact workgroup shared-memory footprint (`624*4 + 36*4 + 36*4 + 64*4*3 = 3,552 B`).
pub const HAD8_WG_SHARED_BYTES: usize = (HAD8_BASIS_COUNT * HAD8_WEIGHT_WORDS_PADDED
    + HAD8_BASIS_COUNT * HAD8_OUT_DIM * 2
    + HAD8_WG_SIZE * 3)
    * size_of::<u32>();

const _: () = assert!(HAD8_WEIGHT_COUNT == 1632);
const _: () = assert!(HAD8_WEIGHT_WORDS_USED == 51);
const _: () = assert!(HAD8_WG_SHARED_BYTES == 3552);
const _: () = assert!(HAD8_WG_SHARED_BYTES <= 4096);

/// LeakyReLU negative slope matching `haar_nrc`.
pub const HAD8_LEAKY_SLOPE: f32 = 0.05;
/// Default denominator stabilizer for relative L2 radiance loss.
pub const HAD8_DEFAULT_REL_L2_EPS: f32 = 0.05;
/// Default HDR output clamp matching `haar_nrc`.
pub const HAD8_DEFAULT_OUT_CLAMP: f32 = 32.0;

/// Single frozen 1.00-bit pure-sign `{-1, +1}` basis atom (`224 B`, 16-byte aligned).
///
/// Weight bit layout packs each output neuron contiguously so a single `u32` load serves
/// the entire inner dot product:
/// - Layer 1 (`W1`): word `j >> 1`, bit offset `(j & 1) * 16 + i` (`i in 0..16, j in 0..32`).
/// - Layer 2 (`W2`): word `16 + j`, bit offset `i` (`i in 0..32, j in 0..32`).
/// - Layer 3 (`W3`): word `48 + k`, bit offset `i` (`i in 0..32, k in 0..3`).
/// - Word `51` is unused zero padding for 16-byte alignment.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Had8BasisAtom {
    /// Packed 1-bit sign weights (`1` => `+1`, `0` => `-1`).
    pub w_bits: [u32; HAD8_WEIGHT_WORDS_PADDED],
    /// Per-layer FP16 scales: `[pack(s_w1, s_w2), pack(s_w3, 0.0)]` (`tc15` winning layout).
    pub layer_scales_f16: [u32; 2],
    /// Reserved padding for 224-byte alignment.
    pub pad: [u32; 2],
}

const _: () = assert!(size_of::<Had8BasisAtom>() == 224);

impl Default for Had8BasisAtom {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl Had8BasisAtom {
    /// Construct an atom from packed sign words and per-layer `(s_w1, s_w2, s_w3)` scales.
    #[must_use]
    pub fn from_packed_bits(
        mut w_bits: [u32; HAD8_WEIGHT_WORDS_PADDED],
        layer_scales: [f32; HAD8_OUT_DIM],
    ) -> Self {
        w_bits[HAD8_WEIGHT_WORDS_USED] = 0;
        Self {
            w_bits,
            layer_scales_f16: [
                pack_f16x2(layer_scales[0], layer_scales[1]),
                pack_f16x2(layer_scales[2], 0.0),
            ],
            pad: [0, 0],
        }
    }

    /// Decode the per-layer FP16 scales `[s_w1, s_w2, s_w3]`.
    #[inline]
    #[must_use]
    pub fn layer_scales(&self) -> [f32; HAD8_OUT_DIM] {
        let (s1, s2) = unpack_f16x2(self.layer_scales_f16[0]);
        let (s3, _) = unpack_f16x2(self.layer_scales_f16[1]);
        [s1, s2, s3]
    }
}

/// 64-byte uniform buffer for [`WGSL_HAD8_NRC_ZO_TRAIN`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Had8NrcUniforms {
    /// `x` = sample_count, `y` = basis_count (`12`), `z` = step_index, `w` = flags (`0`).
    pub counts: [u32; 4],
    /// `x` = eps, `y` = lr, `z` = beta2, `w` = weight_decay.
    pub zo_params: [f32; 4],
    /// `x` = huber_delta (reserved `0.0`), `y` = rel_l2_eps, `z` = out_clamp_max, `w` = reserved.
    pub loss_params: [f32; 4],
    /// Reserved 16-byte padding.
    pub reserved: [f32; 4],
}

const _: () = assert!(size_of::<Had8NrcUniforms>() == 64);

/// 160-byte optimizer state for `AdaSign-Newton-Had8 ZO` with `v4.2` error-feedback fold.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Had8ZoState {
    /// Learnable scalar mixing coefficients for the `M = 12` frozen basis atoms.
    pub c: [f32; HAD8_BASIS_COUNT],
    /// Diagonal EMA second-moment preconditioner (`v_diag >= 0`).
    pub v_diag: [f32; HAD8_BASIS_COUNT],
    /// `v4.2` error-feedback residual accumulator folded into subsequent steps.
    pub err_fold: [f32; HAD8_BASIS_COUNT],
    /// `[step_index, last_mean_loss, last_grad_norm, last_err_norm]`.
    pub meta: [f32; 4],
}

const _: () = assert!(size_of::<Had8ZoState>() == 160);

impl Had8ZoState {
    /// Balanced non-zero initial coefficients avoiding the `c = 0` saddle point of the
    /// bias-free 3-layer MLP.
    #[must_use]
    pub const fn initial() -> Self {
        Self {
            c: [
                0.85, -0.75, 0.70, -0.65, 0.80, -0.70, 0.65, -0.80, 0.75, -0.60, 0.60, -0.85,
            ],
            v_diag: [0.0; HAD8_BASIS_COUNT],
            err_fold: [0.0; HAD8_BASIS_COUNT],
            meta: [0.0; 4],
        }
    }

    /// Integer step counter stored in `meta[0]`.
    #[inline]
    #[must_use]
    pub fn step_index(&self) -> u32 {
        if self.meta[0].is_finite() && self.meta[0] > 0.0 {
            self.meta[0] as u32
        } else {
            0
        }
    }
}

/// 80-byte exact training sample with zero spatial-hash coupling.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Had8TrainingSample {
    /// Full 16-element MLP input feature vector.
    pub x: [f32; HAD8_INPUT_DIM],
    /// `xyz` = linear HDR target RGB, `w` = non-negative sample weight.
    pub target_rgb_w: [f32; 4],
}

const _: () = assert!(size_of::<Had8TrainingSample>() == 80);

/// WGSL compute shader evaluating `8` antithetic Hadamard-8 ZO directions in parallel.
///
/// Dispatch `(8, 1, 1)` at `@workgroup_size(64, 1, 1)`:
/// - Workgroup shared memory: `3,552 B <= 4,096 B` (`4.19×` smaller than `haar_nrc`'s `14,872 B`).
/// - Zero weight atomics: each workgroup writes only its own `out_loss_pairs[wid.x]`.
/// - Zero float multiplies in inner dot products (`select(-v, v, bit == 1u)`).
pub const WGSL_HAD8_NRC_ZO_TRAIN: &str = r#"
const HAD8_INPUT_DIM: u32 = 16u;
const HAD8_H1_DIM: u32 = 32u;
const HAD8_H2_DIM: u32 = 32u;
const HAD8_OUT_DIM: u32 = 3u;
const HAD8_BASIS_COUNT: u32 = 12u;
const HAD8_WORD_STRIDE: u32 = 52u;
const HAD8_W1_WORD_OFF: u32 = 0u;
const HAD8_W2_WORD_OFF: u32 = 16u;
const HAD8_W3_WORD_OFF: u32 = 48u;
const HAD8_LEAKY: f32 = 0.05;

struct Had8NrcUniforms {
    counts: vec4<u32>,
    zo_params: vec4<f32>,
    loss_params: vec4<f32>,
    reserved: vec4<f32>,
};

struct Had8BasisAtom {
    w_bits: array<u32, 52>,
    layer_scales_f16: vec2<u32>,
    pad: vec2<u32>,
};

struct Had8ZoState {
    c: array<vec4<f32>, 3>,
    v_diag: array<vec4<f32>, 3>,
    err_fold: array<vec4<f32>, 3>,
    zo_meta: vec4<f32>,
};

struct Had8TrainingSample {
    x: array<vec4<f32>, 4>,
    target_rgb_w: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Had8NrcUniforms;
@group(0) @binding(1) var<storage, read> atoms: array<Had8BasisAtom>;
@group(0) @binding(2) var<storage, read> zo_state: Had8ZoState;
@group(0) @binding(3) var<storage, read> samples: array<Had8TrainingSample>;
@group(0) @binding(4) var<storage, read_write> out_loss_pairs: array<vec2<f32>>;

// Total workgroup shared memory = 2496 + 144 + 144 + 256 + 256 + 256 = 3,552 B <= 4,096 B.
var<workgroup> wg_atom_bits: array<u32, 624>;
var<workgroup> wg_alpha_pos: array<f32, 36>;
var<workgroup> wg_alpha_neg: array<f32, 36>;
var<workgroup> wg_loss_pos: array<f32, 64>;
var<workgroup> wg_loss_neg: array<f32, 64>;
var<workgroup> wg_weight: array<f32, 64>;

fn had8_dir_entry(dir_idx: u32, basis_idx: u32, step_index: u32) -> f32 {
    let block_shift = (step_index % 3u) * 4u;
    let local = (basis_idx + HAD8_BASIS_COUNT - block_shift) % HAD8_BASIS_COUNT;
    if (local >= 8u) {
        return 0.0;
    }
    let parity = countOneBits(dir_idx & local) & 1u;
    return select(1.0, -1.0, parity == 1u);
}

fn eval_had8_mlp(x: array<f32, 16>, is_pos: bool, out_clamp_max: f32) -> vec3<f32> {
    var h1: array<f32, 32>;
    for (var j: u32 = 0u; j < HAD8_H1_DIM; j = j + 1u) {
        var acc = 0.0;
        let w_off = HAD8_W1_WORD_OFF + (j >> 1u);
        let base_bit = (j & 1u) * 16u;
        for (var m: u32 = 0u; m < HAD8_BASIS_COUNT; m = m + 1u) {
            let word = wg_atom_bits[m * HAD8_WORD_STRIDE + w_off];
            var dot_k = 0.0;
            for (var i: u32 = 0u; i < HAD8_INPUT_DIM; i = i + 1u) {
                let bit = (word >> (base_bit + i)) & 1u;
                dot_k = dot_k + select(-x[i], x[i], bit == 1u);
            }
            let alpha = select(wg_alpha_neg[m * 3u + 0u], wg_alpha_pos[m * 3u + 0u], is_pos);
            acc = acc + alpha * dot_k;
        }
        h1[j] = select(acc * HAD8_LEAKY, acc, acc >= 0.0);
    }

    var h2: array<f32, 32>;
    for (var j: u32 = 0u; j < HAD8_H2_DIM; j = j + 1u) {
        var acc = 0.0;
        let w_off = HAD8_W2_WORD_OFF + j;
        for (var m: u32 = 0u; m < HAD8_BASIS_COUNT; m = m + 1u) {
            let word = wg_atom_bits[m * HAD8_WORD_STRIDE + w_off];
            var dot_k = 0.0;
            for (var i: u32 = 0u; i < HAD8_H1_DIM; i = i + 1u) {
                let bit = (word >> i) & 1u;
                dot_k = dot_k + select(-h1[i], h1[i], bit == 1u);
            }
            let alpha = select(wg_alpha_neg[m * 3u + 1u], wg_alpha_pos[m * 3u + 1u], is_pos);
            acc = acc + alpha * dot_k;
        }
        h2[j] = select(acc * HAD8_LEAKY, acc, acc >= 0.0);
    }

    var out_y = vec3<f32>(0.0, 0.0, 0.0);
    for (var k: u32 = 0u; k < HAD8_OUT_DIM; k = k + 1u) {
        var acc = 0.0;
        let w_off = HAD8_W3_WORD_OFF + k;
        for (var m: u32 = 0u; m < HAD8_BASIS_COUNT; m = m + 1u) {
            let word = wg_atom_bits[m * HAD8_WORD_STRIDE + w_off];
            var dot_k = 0.0;
            for (var i: u32 = 0u; i < HAD8_H2_DIM; i = i + 1u) {
                let bit = (word >> i) & 1u;
                dot_k = dot_k + select(-h2[i], h2[i], bit == 1u);
            }
            let alpha = select(wg_alpha_neg[m * 3u + 2u], wg_alpha_pos[m * 3u + 2u], is_pos);
            acc = acc + alpha * dot_k;
        }
        let clamped = clamp(acc, 0.0, out_clamp_max);
        if (k == 0u) {
            out_y.x = clamped;
        } else if (k == 1u) {
            out_y.y = clamped;
        } else {
            out_y.z = clamped;
        }
    }
    return out_y;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let dir_idx = wid.x;
    if (dir_idx >= 8u) {
        return;
    }
    let tid = lid.x;
    let sample_count = u.counts.x;
    if (sample_count == 0u) {
        if (tid == 0u) {
            out_loss_pairs[dir_idx] = vec2<f32>(0.0, 0.0);
        }
        return;
    }

    let step_idx = u.counts.z;
    let eps = select(1e-3, u.zo_params.x, u.zo_params.x > 1e-7);
    let rel_l2_eps = select(0.05, u.loss_params.y, u.loss_params.y > 1e-6);
    let out_clamp_max = select(32.0, u.loss_params.z, u.loss_params.z > 0.0);

    // Cooperatively load all 12 pure-sign basis atoms into workgroup shared memory.
    for (var idx: u32 = tid; idx < HAD8_BASIS_COUNT * HAD8_WORD_STRIDE; idx = idx + 64u) {
        let a = idx / HAD8_WORD_STRIDE;
        let w = idx - a * HAD8_WORD_STRIDE;
        wg_atom_bits[idx] = atoms[a].w_bits[w];
    }

    // Precompute per-atom per-layer antithetic scales alpha_{m,l} = (c_m ± eps * h_d) * s_{m,l}.
    if (tid < HAD8_BASIS_COUNT) {
        let c_vec = zo_state.c[tid >> 2u];
        let lane = tid & 3u;
        var c_val = c_vec.w;
        if (lane == 0u) {
            c_val = c_vec.x;
        } else if (lane == 1u) {
            c_val = c_vec.y;
        } else if (lane == 2u) {
            c_val = c_vec.z;
        }
        let h = had8_dir_entry(dir_idx, tid, step_idx);
        let c_pos = c_val + eps * h;
        let c_neg = c_val - eps * h;
        let s01 = unpack2x16float(atoms[tid].layer_scales_f16.x);
        let s23 = unpack2x16float(atoms[tid].layer_scales_f16.y);
        let off = tid * 3u;
        wg_alpha_pos[off + 0u] = c_pos * s01.x;
        wg_alpha_pos[off + 1u] = c_pos * s01.y;
        wg_alpha_pos[off + 2u] = c_pos * s23.x;
        wg_alpha_neg[off + 0u] = c_neg * s01.x;
        wg_alpha_neg[off + 1u] = c_neg * s01.y;
        wg_alpha_neg[off + 2u] = c_neg * s23.x;
    }
    workgroupBarrier();

    var local_pos = 0.0;
    var local_neg = 0.0;
    var local_w = 0.0;

    for (var s: u32 = tid; s < sample_count; s = s + 64u) {
        let samp = samples[s];
        let w = max(samp.target_rgb_w.w, 0.0);
        if (w <= 0.0) {
            continue;
        }
        var x: array<f32, 16>;
        x[0] = samp.x[0].x;
        x[1] = samp.x[0].y;
        x[2] = samp.x[0].z;
        x[3] = samp.x[0].w;
        x[4] = samp.x[1].x;
        x[5] = samp.x[1].y;
        x[6] = samp.x[1].z;
        x[7] = samp.x[1].w;
        x[8] = samp.x[2].x;
        x[9] = samp.x[2].y;
        x[10] = samp.x[2].z;
        x[11] = samp.x[2].w;
        x[12] = samp.x[3].x;
        x[13] = samp.x[3].y;
        x[14] = samp.x[3].z;
        x[15] = samp.x[3].w;

        let tgt = clamp(samp.target_rgb_w.xyz, vec3<f32>(0.0), vec3<f32>(out_clamp_max));
        let denom = dot(tgt, tgt) + rel_l2_eps;

        let y_pos = eval_had8_mlp(x, true, out_clamp_max);
        let d_pos = y_pos - tgt;
        local_pos = local_pos + w * (dot(d_pos, d_pos) / denom);

        let y_neg = eval_had8_mlp(x, false, out_clamp_max);
        let d_neg = y_neg - tgt;
        local_neg = local_neg + w * (dot(d_neg, d_neg) / denom);

        local_w = local_w + w;
    }

    wg_loss_pos[tid] = local_pos;
    wg_loss_neg[tid] = local_neg;
    wg_weight[tid] = local_w;
    workgroupBarrier();

    var stride: u32 = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            wg_loss_pos[tid] = wg_loss_pos[tid] + wg_loss_pos[tid + stride];
            wg_loss_neg[tid] = wg_loss_neg[tid] + wg_loss_neg[tid + stride];
            wg_weight[tid] = wg_weight[tid] + wg_weight[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u) {
        let w_sum = max(wg_weight[0], 1e-6);
        out_loss_pairs[dir_idx] = vec2<f32>(wg_loss_pos[0] / w_sum, wg_loss_neg[0] / w_sum);
    }
}
"#;

/// Deterministic Hadamard-8 direction entry `H_8[dir_idx, local] ∈ {-1, 0, +1}`.
///
/// Rotating an exact `8×8` orthogonal block across `step_index % 3` (`[0..8)`, `[4..12)`,
/// `[8..12) ∪ [0..4)`) eliminates cross-term aliasing among all active basis coefficients while
/// covering all `12` atoms symmetrically every 3 steps.
#[inline]
#[must_use]
pub fn had8_direction_entry(dir_idx: usize, basis_idx: usize, step_index: u32) -> f32 {
    if dir_idx >= HAD8_DIRS || basis_idx >= HAD8_BASIS_COUNT {
        return 0.0;
    }
    let block_shift = ((step_index % 3) as usize) * 4;
    let local = (basis_idx + HAD8_BASIS_COUNT - block_shift) % HAD8_BASIS_COUNT;
    if local >= HAD8_DIRS {
        return 0.0;
    }
    let parity = ((dir_idx as u32) & (local as u32)).count_ones() & 1;
    if parity == 1 { -1.0 } else { 1.0 }
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministically build `M = 12` frozen pure-sign basis atoms with Kaiming-scaled per-layer
/// FP16 scales (`tc15` winning configuration).
#[must_use]
pub fn build_deterministic_had8_atoms(seed: u64) -> [Had8BasisAtom; HAD8_BASIS_COUNT] {
    let mut rng = seed ^ 0x504D_A448_2026_1226;
    let inv_sqrt_m = 1.0_f32 / (HAD8_BASIS_COUNT as f32).sqrt();
    let base_s1 = (2.0_f32 / (HAD8_INPUT_DIM as f32)).sqrt() * inv_sqrt_m;
    let base_s2 = (2.0_f32 / (HAD8_H1_DIM as f32)).sqrt() * inv_sqrt_m;
    let base_s3 = (2.0_f32 / (HAD8_H2_DIM as f32)).sqrt() * inv_sqrt_m;

    let mut atoms = [Had8BasisAtom::default(); HAD8_BASIS_COUNT];
    for (m, atom) in atoms.iter_mut().enumerate() {
        let mut w_bits = [0u32; HAD8_WEIGHT_WORDS_PADDED];
        for word in w_bits.iter_mut().take(HAD8_WEIGHT_WORDS_USED) {
            *word = (splitmix64_next(&mut rng) >> 32) as u32;
        }
        let spread = 0.75 + 0.50 * ((m as f32) / ((HAD8_BASIS_COUNT - 1) as f32));
        let j1 = 0.90 + 0.20 * (((splitmix64_next(&mut rng) >> 40) as f32) / ((1u32 << 24) as f32));
        let j2 = 0.90 + 0.20 * (((splitmix64_next(&mut rng) >> 40) as f32) / ((1u32 << 24) as f32));
        let j3 = 0.90 + 0.20 * (((splitmix64_next(&mut rng) >> 40) as f32) / ((1u32 << 24) as f32));
        *atom = Had8BasisAtom::from_packed_bits(
            w_bits,
            [
                base_s1 * spread * j1,
                base_s2 * spread * j2,
                base_s3 * spread * j3,
            ],
        );
    }
    atoms
}

/// CPU reference forward pass matching [`WGSL_HAD8_NRC_ZO_TRAIN`] with zero float multiplies
/// inside the binary sign inner dots.
#[must_use]
pub fn eval_had8_mlp_cpu(
    atoms: &[Had8BasisAtom; HAD8_BASIS_COUNT],
    c: &[f32; HAD8_BASIS_COUNT],
    x: &[f32; HAD8_INPUT_DIM],
    out_clamp_max: f32,
) -> [f32; HAD8_OUT_DIM] {
    let clamp_max = if out_clamp_max.is_finite() && out_clamp_max > 0.0 {
        out_clamp_max
    } else {
        HAD8_DEFAULT_OUT_CLAMP
    };
    let mut alphas = [[0.0_f32; HAD8_OUT_DIM]; HAD8_BASIS_COUNT];
    for m in 0..HAD8_BASIS_COUNT {
        let s = atoms[m].layer_scales();
        let cm = if c[m].is_finite() { c[m] } else { 0.0 };
        alphas[m][0] = cm * s[0];
        alphas[m][1] = cm * s[1];
        alphas[m][2] = cm * s[2];
    }

    let mut h1 = [0.0_f32; HAD8_H1_DIM];
    for (j, h1_slot) in h1.iter_mut().enumerate() {
        let w_off = HAD8_W1_WORD_OFF + (j >> 1);
        let base_bit = (j & 1) * 16;
        let mut acc = 0.0_f32;
        for m in 0..HAD8_BASIS_COUNT {
            let word = atoms[m].w_bits[w_off];
            let mut dot_k = 0.0_f32;
            for (i, &xi) in x.iter().enumerate() {
                let bit = (word >> (base_bit + i)) & 1;
                dot_k += if bit == 1 { xi } else { -xi };
            }
            acc += alphas[m][0] * dot_k;
        }
        *h1_slot = if acc >= 0.0 {
            acc
        } else {
            acc * HAD8_LEAKY_SLOPE
        };
    }

    let mut h2 = [0.0_f32; HAD8_H2_DIM];
    for (j, h2_slot) in h2.iter_mut().enumerate() {
        let w_off = HAD8_W2_WORD_OFF + j;
        let mut acc = 0.0_f32;
        for m in 0..HAD8_BASIS_COUNT {
            let word = atoms[m].w_bits[w_off];
            let mut dot_k = 0.0_f32;
            for (i, &hi) in h1.iter().enumerate() {
                let bit = (word >> i) & 1;
                dot_k += if bit == 1 { hi } else { -hi };
            }
            acc += alphas[m][1] * dot_k;
        }
        *h2_slot = if acc >= 0.0 {
            acc
        } else {
            acc * HAD8_LEAKY_SLOPE
        };
    }

    let mut out_y = [0.0_f32; HAD8_OUT_DIM];
    for (k, out_slot) in out_y.iter_mut().enumerate() {
        let w_off = HAD8_W3_WORD_OFF + k;
        let mut acc = 0.0_f32;
        for m in 0..HAD8_BASIS_COUNT {
            let word = atoms[m].w_bits[w_off];
            let mut dot_k = 0.0_f32;
            for (i, &hi) in h2.iter().enumerate() {
                let bit = (word >> i) & 1;
                dot_k += if bit == 1 { hi } else { -hi };
            }
            acc += alphas[m][2] * dot_k;
        }
        *out_slot = acc.clamp(0.0, clamp_max);
    }
    out_y
}

/// Evaluate weighted target-stabilized relative L2 loss across a batch of samples.
#[must_use]
pub fn eval_had8_batch_loss_cpu(
    atoms: &[Had8BasisAtom; HAD8_BASIS_COUNT],
    c: &[f32; HAD8_BASIS_COUNT],
    samples: &[Had8TrainingSample],
    rel_l2_eps: f32,
    out_clamp_max: f32,
) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let eps_denom = if rel_l2_eps.is_finite() && rel_l2_eps > 1e-6 {
        rel_l2_eps
    } else {
        HAD8_DEFAULT_REL_L2_EPS
    };
    let clamp_max = if out_clamp_max.is_finite() && out_clamp_max > 0.0 {
        out_clamp_max
    } else {
        HAD8_DEFAULT_OUT_CLAMP
    };
    let mut loss_sum = 0.0_f32;
    let mut w_sum = 0.0_f32;
    for samp in samples {
        let w = if samp.target_rgb_w[3].is_finite() {
            samp.target_rgb_w[3].max(0.0)
        } else {
            0.0
        };
        if w <= 0.0 {
            continue;
        }
        let tgt = [
            samp.target_rgb_w[0].clamp(0.0, clamp_max),
            samp.target_rgb_w[1].clamp(0.0, clamp_max),
            samp.target_rgb_w[2].clamp(0.0, clamp_max),
        ];
        let denom = tgt[0] * tgt[0] + tgt[1] * tgt[1] + tgt[2] * tgt[2] + eps_denom;
        let pred = eval_had8_mlp_cpu(atoms, c, &samp.x, clamp_max);
        let d0 = pred[0] - tgt[0];
        let d1 = pred[1] - tgt[1];
        let d2 = pred[2] - tgt[2];
        loss_sum += w * ((d0 * d0 + d1 * d1 + d2 * d2) / denom);
        w_sum += w;
    }
    loss_sum / w_sum.max(1e-6)
}

/// CPU reference computing the exact `8` antithetic `(loss_pos, loss_neg)` pairs produced by
/// [`WGSL_HAD8_NRC_ZO_TRAIN`].
#[must_use]
pub fn eval_had8_loss_pairs_cpu(
    atoms: &[Had8BasisAtom; HAD8_BASIS_COUNT],
    state: &Had8ZoState,
    samples: &[Had8TrainingSample],
    step_index: u32,
    eps: f32,
    rel_l2_eps: f32,
    out_clamp_max: f32,
) -> [[f32; 2]; HAD8_DIRS] {
    if samples.is_empty() {
        return [[0.0; 2]; HAD8_DIRS];
    }
    let eps_safe = if eps.is_finite() && eps > 1e-7 {
        eps
    } else {
        1e-3
    };
    let mut pairs = [[0.0_f32; 2]; HAD8_DIRS];
    for (dir_idx, pair) in pairs.iter_mut().enumerate() {
        let mut c_pos = [0.0_f32; HAD8_BASIS_COUNT];
        let mut c_neg = [0.0_f32; HAD8_BASIS_COUNT];
        for m in 0..HAD8_BASIS_COUNT {
            let h = had8_direction_entry(dir_idx, m, step_index);
            c_pos[m] = state.c[m] + eps_safe * h;
            c_neg[m] = state.c[m] - eps_safe * h;
        }
        pair[0] = eval_had8_batch_loss_cpu(atoms, &c_pos, samples, rel_l2_eps, out_clamp_max);
        pair[1] = eval_had8_batch_loss_cpu(atoms, &c_neg, samples, rel_l2_eps, out_clamp_max);
    }
    pairs
}

/// Apply one `AdaSign-Newton-Had8 ZO` optimizer step with `v4.2` error-feedback residual folding.
pub fn step_adasign_had8_cpu(
    state: &mut Had8ZoState,
    loss_pairs: &[[f32; 2]; HAD8_DIRS],
    eps: f32,
    lr: f32,
    b2: f32,
) {
    let eps_safe = if eps.is_finite() && eps > 1e-7 {
        eps
    } else {
        1e-3
    };
    let lr_safe = if lr.is_finite() && lr >= 0.0 { lr } else { 0.0 };
    let b2_safe = if b2.is_finite() {
        b2.clamp(0.0, 0.9999)
    } else {
        0.9
    };
    let step_idx = state.step_index();

    let mut grad = [0.0_f32; HAD8_BASIS_COUNT];
    let mut mean_loss = 0.0_f32;
    for (dir_idx, pair) in loss_pairs.iter().enumerate() {
        let lp = if pair[0].is_finite() { pair[0] } else { 0.0 };
        let ln = if pair[1].is_finite() { pair[1] } else { 0.0 };
        let diff = ((lp - ln) / (2.0 * eps_safe)).clamp(-100.0, 100.0);
        mean_loss += 0.5 * (lp + ln);
        for (m, g_slot) in grad.iter_mut().enumerate() {
            *g_slot += diff * had8_direction_entry(dir_idx, m, step_idx);
        }
    }
    let inv_dirs = 1.0_f32 / (HAD8_DIRS as f32);
    mean_loss *= inv_dirs;

    let mut grad_sq = 0.0_f32;
    let mut err_sq = 0.0_f32;
    for (m, g_slot) in grad.iter_mut().enumerate() {
        let active = had8_direction_entry(0, m, step_idx) != 0.0;
        let g = (*g_slot * inv_dirs).clamp(-50.0, 50.0);
        *g_slot = g;
        grad_sq += g * g;

        let prev_v = if state.v_diag[m].is_finite() && state.v_diag[m] >= 0.0 {
            state.v_diag[m]
        } else {
            0.0
        };
        let prev_err = if state.err_fold[m].is_finite() {
            state.err_fold[m].clamp(-4.0, 4.0)
        } else {
            0.0
        };

        if active {
            let g_eff = (g + prev_err).clamp(-50.0, 50.0);
            let v_new = (b2_safe * prev_v + (1.0 - b2_safe) * g * g).clamp(0.0, 1e6);
            let denom = v_new.sqrt() + 1e-4;
            let u_ideal = g_eff / denom;
            let u_applied = u_ideal.clamp(-1.0, 1.0);
            let err_next = ((u_ideal - u_applied) * denom * 0.9).clamp(-4.0, 4.0);
            let prev_c = if state.c[m].is_finite() {
                state.c[m]
            } else {
                0.0
            };
            state.c[m] = (prev_c - lr_safe * u_applied).clamp(-8.0, 8.0);
            state.v_diag[m] = v_new;
            state.err_fold[m] = err_next;
        } else {
            state.v_diag[m] = prev_v;
            state.err_fold[m] = prev_err;
        }
        err_sq += state.err_fold[m] * state.err_fold[m];
    }

    state.meta = [
        (step_idx + 1) as f32,
        if mean_loss.is_finite() {
            mean_loss
        } else {
            0.0
        },
        grad_sq.sqrt(),
        err_sq.sqrt(),
    ];
}

/// Run `steps` online `AdaSign-Newton-Had8 ZO` training steps on CPU, returning per-step loss.
pub fn had8_zo_train_cpu(
    atoms: &[Had8BasisAtom; HAD8_BASIS_COUNT],
    state: &mut Had8ZoState,
    samples: &[Had8TrainingSample],
    steps: usize,
    eps: f32,
    lr: f32,
    b2: f32,
) -> Vec<f32> {
    let mut history = Vec::with_capacity(steps);
    for _ in 0..steps {
        let step_idx = state.step_index();
        let pairs = eval_had8_loss_pairs_cpu(
            atoms,
            state,
            samples,
            step_idx,
            eps,
            HAD8_DEFAULT_REL_L2_EPS,
            HAD8_DEFAULT_OUT_CLAMP,
        );
        step_adasign_had8_cpu(state, &pairs, eps, lr, b2);
        history.push(state.meta[1]);
    }
    history
}

/// Lazy `wgpu 30` compute runner for [`WGSL_HAD8_NRC_ZO_TRAIN`] with persistent pooled buffers
/// (zero allocations per step once sample capacity is established).
#[derive(Debug, Default)]
pub struct Had8NrcGpuRunner {
    bgl: Option<wgpu::BindGroupLayout>,
    pipeline: Option<wgpu::ComputePipeline>,
    uniform_buf: Option<wgpu::Buffer>,
    atoms_buf: Option<wgpu::Buffer>,
    state_buf: Option<wgpu::Buffer>,
    samples_buf: Option<wgpu::Buffer>,
    out_loss_buf: Option<wgpu::Buffer>,
    readback_buf: Option<wgpu::Buffer>,
    bind_group: Option<wgpu::BindGroup>,
    samples_capacity: usize,
}

impl Had8NrcGpuRunner {
    /// Create an empty runner; GPU resources are created lazily on first dispatch.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Compile [`WGSL_HAD8_NRC_ZO_TRAIN`] and bind-group layout once.
    pub fn ensure_pipeline(&mut self, device: &wgpu::Device) {
        if self.pipeline.is_some() {
            return;
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("soma_had8_nrc_zo_shader"),
            source: wgpu::ShaderSource::Wgsl(WGSL_HAD8_NRC_ZO_TRAIN.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("soma_had8_nrc_bgl"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("soma_had8_nrc_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("soma_had8_nrc_pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        self.bgl = Some(bgl);
        self.pipeline = Some(pipeline);
        self.bind_group = None;
    }

    fn ensure_buffers(&mut self, device: &wgpu::Device, sample_count: usize) -> Result<(), String> {
        self.ensure_pipeline(device);
        let req_samples = sample_count.max(1);
        let mut rebind = false;

        if self.uniform_buf.is_none() {
            self.uniform_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_had8_nrc_uniforms"),
                size: size_of::<Had8NrcUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            rebind = true;
        }
        if self.atoms_buf.is_none() {
            self.atoms_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_had8_nrc_atoms"),
                size: (HAD8_BASIS_COUNT * size_of::<Had8BasisAtom>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            rebind = true;
        }
        if self.state_buf.is_none() {
            self.state_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_had8_nrc_state"),
                size: size_of::<Had8ZoState>() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            rebind = true;
        }
        if self.samples_buf.is_none() || req_samples > self.samples_capacity {
            let new_cap = if self.samples_capacity == 0 {
                req_samples
            } else {
                req_samples.max(self.samples_capacity.saturating_mul(2))
            };
            self.samples_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_had8_nrc_samples"),
                size: (new_cap * size_of::<Had8TrainingSample>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.samples_capacity = new_cap;
            rebind = true;
        }
        let loss_bytes = (HAD8_DIRS * size_of::<[f32; 2]>()) as u64;
        if self.out_loss_buf.is_none() {
            self.out_loss_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_had8_nrc_out_loss"),
                size: loss_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            rebind = true;
        }
        if self.readback_buf.is_none() {
            self.readback_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_had8_nrc_readback"),
                size: loss_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }

        if rebind || self.bind_group.is_none() {
            let bgl = self
                .bgl
                .as_ref()
                .ok_or_else(|| "soma_had8_nrc bind group layout missing".to_string())?;
            let u_buf = self
                .uniform_buf
                .as_ref()
                .ok_or_else(|| "soma_had8_nrc uniform buffer missing".to_string())?;
            let a_buf = self
                .atoms_buf
                .as_ref()
                .ok_or_else(|| "soma_had8_nrc atoms buffer missing".to_string())?;
            let s_buf = self
                .state_buf
                .as_ref()
                .ok_or_else(|| "soma_had8_nrc state buffer missing".to_string())?;
            let samp_buf = self
                .samples_buf
                .as_ref()
                .ok_or_else(|| "soma_had8_nrc samples buffer missing".to_string())?;
            let o_buf = self
                .out_loss_buf
                .as_ref()
                .ok_or_else(|| "soma_had8_nrc output loss buffer missing".to_string())?;
            self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("soma_had8_nrc_bg"),
                layout: bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: a_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: s_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: samp_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: o_buf.as_entire_binding(),
                    },
                ],
            }));
        }
        Ok(())
    }

    /// Dispatch `8` parallel workgroups to evaluate antithetic `(loss_pos, loss_neg)` pairs.
    pub fn eval_loss_pairs_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &Had8NrcUniforms,
        atoms: &[Had8BasisAtom; HAD8_BASIS_COUNT],
        state: &Had8ZoState,
        samples: &[Had8TrainingSample],
    ) -> Result<[[f32; 2]; HAD8_DIRS], String> {
        if samples.is_empty() {
            return Ok([[0.0; 2]; HAD8_DIRS]);
        }
        self.ensure_buffers(device, samples.len())?;

        let u_buf = self
            .uniform_buf
            .as_ref()
            .ok_or_else(|| "soma_had8_nrc uniform buffer missing".to_string())?;
        let a_buf = self
            .atoms_buf
            .as_ref()
            .ok_or_else(|| "soma_had8_nrc atoms buffer missing".to_string())?;
        let s_buf = self
            .state_buf
            .as_ref()
            .ok_or_else(|| "soma_had8_nrc state buffer missing".to_string())?;
        let samp_buf = self
            .samples_buf
            .as_ref()
            .ok_or_else(|| "soma_had8_nrc samples buffer missing".to_string())?;
        let o_buf = self
            .out_loss_buf
            .as_ref()
            .ok_or_else(|| "soma_had8_nrc output loss buffer missing".to_string())?;
        let rb_buf = self
            .readback_buf
            .as_ref()
            .ok_or_else(|| "soma_had8_nrc readback buffer missing".to_string())?;
        let pipeline = self
            .pipeline
            .as_ref()
            .ok_or_else(|| "soma_had8_nrc pipeline missing".to_string())?;
        let bind_group = self
            .bind_group
            .as_ref()
            .ok_or_else(|| "soma_had8_nrc bind group missing".to_string())?;

        queue.write_buffer(u_buf, 0, bytemuck::bytes_of(uniforms));
        queue.write_buffer(a_buf, 0, bytemuck::bytes_of(atoms));
        queue.write_buffer(s_buf, 0, bytemuck::bytes_of(state));
        queue.write_buffer(samp_buf, 0, bytemuck::cast_slice(samples));

        let loss_bytes = (HAD8_DIRS * size_of::<[f32; 2]>()) as u64;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("soma_had8_nrc_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("soma_had8_nrc_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(HAD8_DIRS as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(o_buf, 0, rb_buf, 0, loss_bytes);
        queue.submit(Some(encoder.finish()));

        let slice = rb_buf.slice(..loss_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        if let Err(e) = device.poll(wgpu::PollType::wait_indefinitely()) {
            rb_buf.unmap();
            return Err(format!("soma_had8_nrc device.poll failed: {e:?}"));
        }
        if let Err(e) = rx
            .recv()
            .map_err(|err| format!("soma_had8_nrc map_async channel closed: {err}"))
            .and_then(|res| res.map_err(|err| format!("soma_had8_nrc map_async failed: {err:?}")))
        {
            rb_buf.unmap();
            return Err(e);
        }

        let mapped = match slice.get_mapped_range() {
            Ok(view) => view,
            Err(e) => {
                rb_buf.unmap();
                return Err(format!("soma_had8_nrc get_mapped_range failed: {e:?}"));
            }
        };
        let floats: &[f32] = bytemuck::cast_slice(&mapped);
        let mut out = [[0.0_f32; 2]; HAD8_DIRS];
        for (d, pair) in out.iter_mut().enumerate() {
            pair[0] = floats[d * 2];
            pair[1] = floats[d * 2 + 1];
        }
        drop(mapped);
        rb_buf.unmap();
        Ok(out)
    }

    /// Evaluate the `8` antithetic loss pairs on GPU and apply [`step_adasign_had8_cpu`].
    #[allow(clippy::too_many_arguments)]
    pub fn train_step_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        atoms: &[Had8BasisAtom; HAD8_BASIS_COUNT],
        state: &mut Had8ZoState,
        samples: &[Had8TrainingSample],
        eps: f32,
        lr: f32,
        b2: f32,
    ) -> Result<[[f32; 2]; HAD8_DIRS], String> {
        let count_u32 = u32::try_from(samples.len()).map_err(|_| {
            format!(
                "soma_had8_nrc sample count {} exceeds u32::MAX",
                samples.len()
            )
        })?;
        let uniforms = Had8NrcUniforms {
            counts: [count_u32, HAD8_BASIS_COUNT as u32, state.step_index(), 0],
            zo_params: [eps, lr, b2, 0.0],
            loss_params: [0.0, HAD8_DEFAULT_REL_L2_EPS, HAD8_DEFAULT_OUT_CLAMP, 0.0],
            reserved: [0.0; 4],
        };
        let pairs = self.eval_loss_pairs_gpu(device, queue, &uniforms, atoms, state, samples)?;
        step_adasign_had8_cpu(state, &pairs, eps, lr, b2);
        Ok(pairs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_signed(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((*state >> 32) as u32) as f32 / (u32::MAX as f32);
        (u - 0.5) * 2.0
    }

    fn build_synthetic_samples(
        atoms: &[Had8BasisAtom; HAD8_BASIS_COUNT],
        target_c: &[f32; HAD8_BASIS_COUNT],
        count: usize,
        seed: u64,
    ) -> Vec<Had8TrainingSample> {
        let mut rng = seed;
        let mut samples = Vec::with_capacity(count);
        for i in 0..count {
            let mut x = [0.0_f32; HAD8_INPUT_DIM];
            for slot in &mut x {
                *slot = lcg_signed(&mut rng);
            }
            let tgt = eval_had8_mlp_cpu(atoms, target_c, &x, HAD8_DEFAULT_OUT_CLAMP);
            let w = 0.25 + 0.75 * (((i % 8) as f32) / 7.0);
            samples.push(Had8TrainingSample {
                x,
                target_rgb_w: [tgt[0], tgt[1], tgt[2], w],
            });
        }
        samples
    }

    #[test]
    fn wgsl_had8_nrc_zo_train_validates_in_naga() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        let module = wgpu::naga::front::wgsl::parse_str(WGSL_HAD8_NRC_ZO_TRAIN)
            .expect("WGSL_HAD8_NRC_ZO_TRAIN must parse cleanly in naga");
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        validator
            .validate(&module)
            .expect("WGSL_HAD8_NRC_ZO_TRAIN must validate cleanly in naga");
        assert!(HAD8_WG_SHARED_BYTES <= 4096);
    }

    #[test]
    fn had8_zo_cpu_reduces_loss_and_preserves_finite_error_feedback() {
        let atoms = build_deterministic_had8_atoms(0x1234_5678_ABCD_EF01);
        let target_c = [
            1.45, -1.20, 1.15, -0.95, 1.30, -1.10, 0.90, -1.35, 1.25, -0.85, 1.05, -1.40,
        ];
        let samples = build_synthetic_samples(&atoms, &target_c, 64, 0x2026_1226_0007);

        let mut state = Had8ZoState::initial();
        let initial_loss = eval_had8_batch_loss_cpu(
            &atoms,
            &state.c,
            &samples,
            HAD8_DEFAULT_REL_L2_EPS,
            HAD8_DEFAULT_OUT_CLAMP,
        );
        let history = had8_zo_train_cpu(&atoms, &mut state, &samples, 45, 0.01, 0.04, 0.9);
        let final_loss = eval_had8_batch_loss_cpu(
            &atoms,
            &state.c,
            &samples,
            HAD8_DEFAULT_REL_L2_EPS,
            HAD8_DEFAULT_OUT_CLAMP,
        );

        assert_eq!(history.len(), 45);
        assert!(
            final_loss < initial_loss * 0.5,
            "Had8 ZO CPU training must cut loss by >=2x: initial={initial_loss:.6}, final={final_loss:.6}"
        );
        assert!(state.c.iter().all(|v| v.is_finite()));
        assert!(state.v_diag.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(state.err_fold.iter().all(|v| v.is_finite()));
        assert!(state.meta.iter().all(|v| v.is_finite()));

        // Verify v4.2 error-feedback stays finite and bounded under an extreme spike / NaN pair.
        let spike_pairs = [
            [10_000.0, 0.0],
            [0.0, 10_000.0],
            [f32::NAN, 1.0],
            [f32::INFINITY, -f32::INFINITY],
            [500.0, 10.0],
            [10.0, 500.0],
            [0.5, 0.2],
            [0.1, 0.9],
        ];
        step_adasign_had8_cpu(&mut state, &spike_pairs, 0.01, 0.05, 0.9);
        assert!(state.c.iter().all(|v| v.is_finite()));
        assert!(state.v_diag.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(
            state
                .err_fold
                .iter()
                .all(|v| v.is_finite() && v.abs() <= 4.0)
        );
        assert!(state.meta.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn had8_zo_gpu_matches_cpu_parity_on_metal() {
        let rd = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (rd.device(), rd.queue()) else {
            eprintln!(
                "skipping had8_zo_gpu_matches_cpu_parity_on_metal: no wgpu adapter available"
            );
            return;
        };

        let atoms = build_deterministic_had8_atoms(0xDEAD_BEEF_CAFE_2026);
        let target_c = [
            1.35, -1.05, 1.25, -0.90, 1.10, -1.30, 0.95, -1.15, 1.40, -0.80, 1.00, -1.20,
        ];
        let samples = build_synthetic_samples(&atoms, &target_c, 64, 0xCAFE_BABE_0008_0064);
        let state = Had8ZoState::initial();
        let eps = 0.02_f32;
        let step_index = state.step_index();

        let uniforms = Had8NrcUniforms {
            counts: [samples.len() as u32, HAD8_BASIS_COUNT as u32, step_index, 0],
            zo_params: [eps, 0.03, 0.9, 0.0],
            loss_params: [0.0, HAD8_DEFAULT_REL_L2_EPS, HAD8_DEFAULT_OUT_CLAMP, 0.0],
            reserved: [0.0; 4],
        };

        let cpu_pairs = eval_had8_loss_pairs_cpu(
            &atoms,
            &state,
            &samples,
            step_index,
            eps,
            HAD8_DEFAULT_REL_L2_EPS,
            HAD8_DEFAULT_OUT_CLAMP,
        );

        let mut runner = Had8NrcGpuRunner::new();
        let gpu_pairs = runner
            .eval_loss_pairs_gpu(device, queue, &uniforms, &atoms, &state, &samples)
            .expect("GPU Had8 ZO dispatch failed");

        let mut max_abs = 0.0_f32;
        for d in 0..HAD8_DIRS {
            for s in 0..2 {
                assert!(
                    gpu_pairs[d][s].is_finite(),
                    "non-finite GPU loss pair at dir={d} side={s}: {}",
                    gpu_pairs[d][s]
                );
                let diff = (gpu_pairs[d][s] - cpu_pairs[d][s]).abs();
                if diff > max_abs {
                    max_abs = diff;
                }
            }
        }
        assert!(
            max_abs <= 1e-3,
            "GPU vs CPU Had8 ZO loss_pairs max_abs must be <= 1e-3, got {max_abs:.6}"
        );
    }
}
