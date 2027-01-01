// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-allocation, SIMD-friendly flat MLP (`FlatMlp`) and `FPINST03` binary
//! format for Instinct FLOW.
//!
//! Replaces nested `Vec<(Vec<f32>, Vec<f32>)>` allocations and scalar `expf`
//! loops in [`crate::instinct::Instinct`] with:
//! - A single contiguous flat weight arena padded to [`LANE`] (`8`) output rows
//!   per SIMD tile (`[tile][in_k][0..8]`), enabling shuffle-free, reduction-free
//!   contiguous NEON `fmla.4s` / AVX2 `vfmadd231ps` kernels under
//!   `#![forbid(unsafe_code)]` for both single-sample and batched-8 evaluation.
//! - Caller-owned stack scratch buffers ([`MlpScratch`] and [`MlpBatch8Scratch`])
//!   for **zero heap allocations** during single, FiLM-conditioned, and
//!   batched-8 inference.
//! - A branchless rational Padé `[7/6]` [`fast_silu`] accurate to `< 6.1e-5`
//!   (well under `2e-4`) across `[-8, 8]` with exact asymptotic clamping outside.
//! - Optional rank-4 FiLM [`StyleAdapter`] per hidden layer, defaulting to
//!   exact zero-residual identity on `FPINST01` -> `FPINST03` upgrade.

use crate::flow_engine::bus::StyleVector;
use crate::flow_engine::style_cond::{STYLE_RANK, StyleAdapter};
use crate::instinct::Instinct;
use core::fmt;

/// SIMD tile width (in `f32` lanes) for padded weight tiles and vector FMAs.
pub const LANE: usize = 8;

/// Maximum supported width (input, hidden, or output) for stack-only evaluation.
pub const SCRATCH_CAP: usize = 1024;

/// Total cached hidden-neuron capacity (padded to [`LANE`]) for `FPINST04`
/// loader validation (`G3`).
pub const STYLE_CACHE_CAP: usize = 1024;

/// Internal [`StyleCache`] hidden-neuron capacity inside [`MlpScratch`],
/// covering `FPINST05`–`FPINST08` deep backbones (up to `4 × 1024 = 4096`
/// or `6 × 512 = 3072`) without altering the [`STYLE_CACHE_CAP`] `FPINST04`
/// schema gate.
const INTERNAL_STYLE_CACHE_CAP: usize = 4096;

/// Binary format header magic for flat + FiLM Instinct models.
pub const FPINST03_MAGIC: &[u8; 8] = b"FPINST03";

/// Current `FPINST03` binary schema version.
pub const FPINST03_VERSION: u32 = 1;

/// Binary format header magic for fused pose + phase + contact Instinct models.
pub const FPINST04_MAGIC: &[u8; 8] = b"FPINST04";

/// Current `FPINST04` binary schema version.
pub const FPINST04_VERSION: u32 = 1;

/// Required `FPINST04` input feature dimension.
pub const FPINST04_IN: usize = 18;

/// Binary format header magic for `76`-dim fused pose + phase + contact models (`f32`).
pub const FPINST05_MAGIC: &[u8; 8] = b"FPINST05";
/// Binary format header magic for `76`-dim fused pose + phase + contact models (`f16`).
pub const FPINST5H_MAGIC: &[u8; 8] = b"FPINST5H";
/// Required `FPINST05`/`FPINST5H` input feature dimension.
pub const FPINST05_IN: usize = 76;

/// Binary format header magic for `80`-dim fused pose + phase + contact models (`f32`).
pub const FPINST06_MAGIC: &[u8; 8] = b"FPINST06";
/// Binary format header magic for `80`-dim fused pose + phase + contact models (`f16`).
pub const FPINST6H_MAGIC: &[u8; 8] = b"FPINST6H";
/// Required `FPINST06`/`FPINST6H` input feature dimension.
pub const FPINST06_IN: usize = 80;

/// Binary format header magic for `92`-dim fused pose + phase + contact models (`f32`).
pub const FPINST07_MAGIC: &[u8; 8] = b"FPINST07";
/// Binary format header magic for `92`-dim fused pose + phase + contact models (`f16`).
pub const FPINST7H_MAGIC: &[u8; 8] = b"FPINST7H";
/// Required `FPINST07`/`FPINST7H` input feature dimension.
pub const FPINST07_IN: usize = 92;

/// Binary format header magic for `96`-dim fused pose + phase + contact models (`f32`).
pub const FPINST08_MAGIC: &[u8; 8] = b"FPINST08";
/// Binary format header magic for `96`-dim fused pose + phase + contact models (`f16`).
pub const FPINST8H_MAGIC: &[u8; 8] = b"FPINST8H";
/// Required `FPINST08`/`FPINST8H` input feature dimension.
pub const FPINST08_IN: usize = 96;

/// Required `FPINST04` pose head output dimension (`22 × 6D` ortho6d).
pub const FPINST04_POSE_OUT: usize = 132;

/// Required `FPINST04` auxiliary head output dimension
/// (`[sin_phase, cos_phase, left_foot_contact_logit, right_foot_contact_logit]`).
pub const FPINST04_AUX_OUT: usize = 4;

/// Required `FPINST04` fused output layer dimension (`132 + 4`).
pub const FPINST04_FUSED_OUT: usize = FPINST04_POSE_OUT + FPINST04_AUX_OUT;

/// Required Metal 4 tensor tile row alignment for `FPINST04::tile_pad_out`.
pub const FPINST04_TILE_ALIGN: usize = 16;

pub(crate) const FLAG_HAS_ADAPTERS: u32 = 1 << 0;
pub(crate) const FLAG_PHASE_CONTACT_AUX: u32 = 1 << 1;
const FLAG_HAS_ROW_I8_STATS: u32 = 1 << 2;
/// On `FPINST*H` (`f16`) magics, bit `1 << 2` denotes IEEE-754 binary16 payload
/// (weights, biases, adapter floats) and **NOT** `row_i8_stats`.
pub(crate) const FLAG_F16_PAYLOAD: u32 = 1 << 2;
const FPINST04_KNOWN_FLAGS: u32 =
    FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX | FLAG_HAS_ROW_I8_STATS;
const MAX_LAYERS: usize = 16;
pub(crate) const MAX_SOURCES_BYTES: usize = 1_048_576;
pub(crate) const MAX_METADATA_BYTES: usize = 1_048_576;

/// Round `n` up to the next multiple of [`LANE`].
#[inline]
#[must_use]
pub const fn pad_lane(n: usize) -> usize {
    (n + (LANE - 1)) & !(LANE - 1)
}

/// Convert an IEEE-754 binary16 (`f16`) bit pattern to `f32` without `unsafe`.
///
/// Correctly handles `+0.0`, `-0.0`, subnormals, normals, `±inf`, and NaNs
/// using branchless subnormal normalization (zero loop iterations).
#[inline]
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let abs_h = (bits & 0x7FFF) as u32;
    if abs_h >= 0x7C00 {
        return f32::from_bits(sign | 0x7F80_0000 | ((abs_h & 0x03FF) << 13));
    }
    if abs_h >= 0x0400 {
        return f32::from_bits(sign | ((abs_h + (112 << 10)) << 13));
    }
    let sub = f32::from_bits(0x3F00_0000 | abs_h) - 0.5;
    f32::from_bits(sign | sub.to_bits())
}

/// Fast, branchless, auto-vectorizable SiLU (`x * sigmoid(x)`) approximation.
///
/// Uses the identity `SiLU(x) = 0.5 * x * (1 + tanh(x / 2))` with the Padé
/// `[7/6]` rational approximation of `tanh(u)` on `u = (0.5 * x).clamp(-5.5, 5.5)`:
///
/// ```text
/// tanh(u) ≈ u * (135135 + 17325 u^2 + 378 u^4 + u^6)
///             / (135135 + 62370 u^2 + 3150 u^4 + 28 u^6)
/// ```
///
/// Maximum absolute error is `< 6.1e-5` across `[-8, 8]` (threshold `< 2e-4`),
/// `< 1.3e-7` across `[-4, 4]`, and smoothly saturates to `x` (positive) / `0.0`
/// (negative) outside the active range with zero scalar `expf` calls.
#[inline(always)]
#[must_use]
pub fn fast_silu(x: f32) -> f32 {
    let u = (0.5 * x).clamp(-5.5, 5.5);
    let z = u * u;
    let num = u * z.mul_add(z.mul_add(z + 378.0, 17_325.0), 135_135.0);
    let den = z.mul_add(z.mul_add(z.mul_add(28.0, 3_150.0), 62_370.0), 135_135.0);
    let t = (num / den).clamp(-1.0, 1.0);
    (0.5 * x) * (1.0 + t)
}

/// Zero-allocation per-hidden-layer FiLM `(gamma, beta)` cache keyed on
/// [`StyleVector`] bits and adapter identity.
///
/// Embedded inside [`MlpScratch`] so steady-state frames with an unchanged
/// [`StyleVector`] skip rank-4 basis projections completely and fuse `(gamma, beta)`
/// directly into the SIMD matvec epilogue.
#[repr(align(32))]
#[derive(Clone, Debug)]
pub struct StyleCache {
    valid: bool,
    style_bits: [u32; StyleVector::DIM],
    adapters_ptr: usize,
    adapters_len: usize,
    adapter_sig: u64,
    layer_offsets: [usize; MAX_LAYERS],
    layer_is_identity: [bool; MAX_LAYERS],
    gamma: [f32; INTERNAL_STYLE_CACHE_CAP],
    beta: [f32; INTERNAL_STYLE_CACHE_CAP],
    hits: u64,
    misses: u64,
}

impl Default for StyleCache {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl StyleCache {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            valid: false,
            style_bits: [0; StyleVector::DIM],
            adapters_ptr: 0,
            adapters_len: 0,
            adapter_sig: 0,
            layer_offsets: [0; MAX_LAYERS],
            layer_is_identity: [true; MAX_LAYERS],
            gamma: [1.0; INTERNAL_STYLE_CACHE_CAP],
            beta: [0.0; INTERNAL_STYLE_CACHE_CAP],
            hits: 0,
            misses: 0,
        }
    }

    #[inline]
    pub fn invalidate(&mut self) {
        self.valid = false;
    }

    #[inline]
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    #[inline]
    #[must_use]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    #[inline]
    fn prepare(
        &mut self,
        layers: &[FlatLayer],
        adapters: &[StyleAdapter],
        adapter_sig: u64,
        style: &StyleVector,
    ) -> bool {
        let bits = style_to_bits(style);
        let ptr = adapters.as_ptr() as usize;
        let len = adapters.len();

        if self.valid
            && self.style_bits == bits
            && self.adapters_ptr == ptr
            && self.adapters_len == len
            && self.adapter_sig == adapter_sig
        {
            self.hits = self.hits.wrapping_add(1);
            return true;
        }

        let hidden_count = layers.len().saturating_sub(1).min(adapters.len());
        if hidden_count > MAX_LAYERS {
            self.valid = false;
            return false;
        }

        let mut offset = 0usize;
        for l in 0..hidden_count {
            let padded = layers[l].padded_out;
            if offset + padded > INTERNAL_STYLE_CACHE_CAP {
                self.valid = false;
                return false;
            }
            self.layer_offsets[l] = offset;
            offset += padded;
        }

        for l in 0..hidden_count {
            let layer = &layers[l];
            let ad = &adapters[l];
            let off = self.layer_offsets[l];
            let z = ad.latent(style);
            if z[0] == 0.0 && z[1] == 0.0 && z[2] == 0.0 && z[3] == 0.0 {
                self.layer_is_identity[l] = true;
            } else {
                self.layer_is_identity[l] = false;
                let g_dst = &mut self.gamma[off..off + layer.padded_out];
                let b_dst = &mut self.beta[off..off + layer.padded_out];
                ad.compute_film(style, &mut g_dst[..layer.out_dim], &mut b_dst[..layer.out_dim]);
                g_dst[layer.out_dim..layer.padded_out].fill(1.0);
                b_dst[layer.out_dim..layer.padded_out].fill(0.0);
            }
        }

        self.valid = true;
        self.style_bits = bits;
        self.adapters_ptr = ptr;
        self.adapters_len = len;
        self.adapter_sig = adapter_sig;
        self.misses = self.misses.wrapping_add(1);
        true
    }
}

/// Caller-owned stack-friendly ping-pong scratch buffer (`2 × [f32; 1024]` +
/// zero-alloc [`StyleCache`]).
///
/// Reusing one `MlpScratch` across frames guarantees **zero heap allocations**
/// inside [`FlatMlp::eval_into`] and [`FlatMlp::eval_conditioned_into`], while
/// caching per-layer FiLM `(gamma, beta)` vectors across frames with unchanged
/// [`StyleVector`].
#[repr(align(32))]
#[derive(Clone, Debug)]
pub struct MlpScratch {
    pub a: [f32; SCRATCH_CAP],
    pub b: [f32; SCRATCH_CAP],
    pub style_cache: StyleCache,
}

impl Default for MlpScratch {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl MlpScratch {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            a: [0.0; SCRATCH_CAP],
            b: [0.0; SCRATCH_CAP],
            style_cache: StyleCache::new(),
        }
    }

    #[inline]
    pub fn invalidate_style_cache(&mut self) {
        self.style_cache.invalidate();
    }
}

/// Caller-owned stack-friendly ping-pong scratch buffer for 8-wide batched
/// inference (`2 × [[f32; 8]; 1024]`, 64 KiB).
///
/// Transposed `(feature, lane)` layout lets [`FlatMlp::eval_batch8_into`] load
/// every weight once per 8 samples with pure SIMD FMAs and zero horizontal adds.
#[repr(align(32))]
#[derive(Clone, Debug)]
pub struct MlpBatch8Scratch {
    pub a: [[f32; 8]; SCRATCH_CAP],
    pub b: [[f32; 8]; SCRATCH_CAP],
}

impl Default for MlpBatch8Scratch {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl MlpBatch8Scratch {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { a: [[0.0; 8]; SCRATCH_CAP], b: [[0.0; 8]; SCRATCH_CAP] }
    }
}

/// Caller-owned ping-pong scratch buffer for 16-wide crowd inference
/// (`2 × [[f32; 16]; 1024]`, 128 KiB + 8 KiB FiLM scratch).
///
/// Transposed `(feature, lane)` layout lets [`FlatMlp::eval_batch16_into`] and
/// [`FpinstModel::eval_pose_and_aux_crowd`] amortize every weight load across
/// 16 actors with a 4×16 register-blocked FMA microkernel (16 NEON accumulators).
#[repr(align(32))]
#[derive(Clone, Debug)]
pub struct MlpBatch16Scratch {
    pub a: [[f32; 16]; SCRATCH_CAP],
    pub b: [[f32; 16]; SCRATCH_CAP],
    pub film_gamma: [f32; SCRATCH_CAP],
    pub film_beta: [f32; SCRATCH_CAP],
}

impl Default for MlpBatch16Scratch {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl MlpBatch16Scratch {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            a: [[0.0; 16]; SCRATCH_CAP],
            b: [[0.0; 16]; SCRATCH_CAP],
            film_gamma: [1.0; SCRATCH_CAP],
            film_beta: [0.0; SCRATCH_CAP],
        }
    }
}

/// Descriptor for one dense layer inside [`FlatMlp`]'s contiguous arenas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlatLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    /// `out_dim` rounded up to a multiple of [`LANE`] (`8`).
    pub padded_out: usize,
    /// Offset into [`FlatMlp::weights`] (`padded_out * in_dim` floats in
    /// `[tile][k][0..8]` order).
    pub weight_offset: usize,
    /// Offset into [`FlatMlp::biases`] (`padded_out` floats).
    pub bias_offset: usize,
}

/// Deserialization / validation errors for `FPINST03` and `FPINST04`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlatMlpError {
    BadMagic,
    UnsupportedVersion(u32),
    UnsupportedFlags(u32),
    Truncated,
    InvalidLayerCount(usize),
    InvalidDimension(usize),
    InvalidSourcesLength(usize),
    InvalidUtf8,
    NonFiniteFloat,
    InvalidAdapterSchema,
    TrailingBytes(usize),
    MissingPhaseContactFlag,
    InvalidHeadContract { pose_out: usize, aux_out: usize },
    InvalidTilePadOut(usize),
    InvalidMetadataLength(usize),
    InvalidMetadata,
    InvalidRowI8Stats,
}

impl fmt::Display for FlatMlpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => write!(f, "invalid FPINST03/04 magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported FPINST03/04 version {v}"),
            Self::UnsupportedFlags(fl) => write!(f, "unsupported FPINST03/04 flags 0x{fl:x}"),
            Self::Truncated => write!(f, "unexpected end of FPINST03/04 buffer"),
            Self::InvalidLayerCount(n) => write!(f, "invalid FPINST03/04 layer count {n}"),
            Self::InvalidDimension(d) => write!(f, "invalid FPINST03/04 layer dimension {d}"),
            Self::InvalidSourcesLength(n) => write!(f, "invalid FPINST03/04 sources length {n}"),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 in FPINST03/04 metadata"),
            Self::NonFiniteFloat => write!(f, "non-finite f32 encountered in FPINST03/04 payload"),
            Self::InvalidAdapterSchema => write!(f, "invalid FPINST03/04 StyleAdapter header"),
            Self::TrailingBytes(n) => write!(f, "unexpected {n} trailing bytes in FPINST03/04 buffer"),
            Self::MissingPhaseContactFlag => {
                write!(f, "FPINST04 buffer missing FLAG_PHASE_CONTACT_AUX")
            }
            Self::InvalidHeadContract { pose_out, aux_out } => write!(
                f,
                "invalid FPINST04 head contract: pose_out={pose_out}, aux_out={aux_out}"
            ),
            Self::InvalidTilePadOut(pad) => write!(f, "invalid FPINST04 tile_pad_out {pad}"),
            Self::InvalidMetadataLength(n) => write!(f, "invalid FPINST04 metadata length {n}"),
            Self::InvalidMetadata => {
                write!(f, "FPINST04 metadata JSON missing phase_contact_aux=true")
            }
            Self::InvalidRowI8Stats => write!(f, "invalid FPINST04 row_i8_stats payload"),
        }
    }
}

impl std::error::Error for FlatMlpError {}

/// Single-arena, SIMD-tiled, zero-allocation MLP with optional rank-4 FiLM
/// style conditioning (`FPINST03`).
#[derive(Clone, Debug, PartialEq)]
pub struct FlatMlp {
    pub sizes: Vec<usize>,
    pub layers: Vec<FlatLayer>,
    pub mean: Vec<f32>,
    pub scale: Vec<f32>,
    /// Contiguous weight arena; each layer is packed in 8-row SIMD tiles
    /// `[tile][k][0..LANE]` with rows padded to a multiple of [`LANE`] (`8`).
    pub weights: Vec<f32>,
    /// Contiguous bias arena (padded to `padded_out` per layer with trailing 0.0).
    pub biases: Vec<f32>,
    /// Optional per-hidden-layer rank-4 FiLM adapters (`len == layers.len() - 1`).
    /// Kept private so every mutation automatically refreshes `adapter_sig`
    /// and `StyleCache` can never serve stale FiLM parameters.
    adapters: Option<Vec<StyleAdapter>>,
    /// Precomputed full-content FNV-1a 64-bit hash over all adapter weights
    /// (`proj_in`, `gamma_basis`, `beta_basis`) for O(1) `StyleCache` validation.
    adapter_sig: u64,
    /// Provenance metadata (mirrors `Instinct::sources`).
    pub sources: String,
}

impl FlatMlp {
    /// Fallible conversion from [`Instinct`] into [`FlatMlp`] returning a typed error.
    pub fn try_from_instinct_checked(instinct: &Instinct) -> Result<Self, FlatMlpError> {
        if instinct.sizes.len() < 2 || instinct.sizes.len() > MAX_LAYERS {
            return Err(FlatMlpError::InvalidLayerCount(instinct.sizes.len()));
        }
        if instinct.layers.len() != instinct.sizes.len() - 1 {
            return Err(FlatMlpError::InvalidLayerCount(instinct.layers.len()));
        }
        if let Some(&bad) =
            instinct.sizes.iter().find(|&&s| s == 0 || s > SCRATCH_CAP || pad_lane(s) > SCRATCH_CAP)
        {
            return Err(FlatMlpError::InvalidDimension(bad));
        }
        if instinct.sizes[0] != instinct.mean.len() || instinct.sizes[0] != instinct.scale.len() {
            return Err(FlatMlpError::InvalidDimension(instinct.sizes[0]));
        }
        if !instinct.mean.iter().all(|v| v.is_finite())
            || !instinct.scale.iter().all(|v| v.is_finite())
        {
            return Err(FlatMlpError::NonFiniteFloat);
        }
        for (l, pair) in instinct.sizes.windows(2).enumerate() {
            let (in_dim, out_dim) = (pair[0], pair[1]);
            let (w_src, b_src) = &instinct.layers[l];
            let expected_w = out_dim
                .checked_mul(in_dim)
                .ok_or(FlatMlpError::InvalidDimension(out_dim))?;
            if w_src.len() != expected_w || b_src.len() != out_dim {
                return Err(FlatMlpError::InvalidDimension(out_dim));
            }
            if !w_src.iter().all(|v| v.is_finite()) || !b_src.iter().all(|v| v.is_finite()) {
                return Err(FlatMlpError::NonFiniteFloat);
            }
        }
        Self::try_from_instinct(instinct)
            .ok_or_else(|| FlatMlpError::InvalidDimension(instinct.sizes[0]))
    }

    /// Zero-loss upgrade from legacy [`Instinct`] (`FPINST01`) into a contiguous
    /// `LANE = 8`-tiled [`FlatMlp`] with zero-residual identity [`StyleAdapter`]s.
    #[deprecated(note = "use try_from_instinct or try_from_instinct_checked for fallible conversion")]
    #[must_use]
    pub fn from_instinct(instinct: &Instinct) -> Self {
        Self::try_from_instinct(instinct).expect("valid Instinct network")
    }

    /// Fallible conversion from [`Instinct`] into [`FlatMlp`].
    #[must_use]
    pub fn try_from_instinct(instinct: &Instinct) -> Option<Self> {
        if instinct.sizes.len() < 2 || instinct.sizes.len() > MAX_LAYERS {
            return None;
        }
        if instinct.layers.len() != instinct.sizes.len() - 1 {
            return None;
        }
        if instinct.sizes.iter().any(|&s| s == 0 || s > SCRATCH_CAP || pad_lane(s) > SCRATCH_CAP) {
            return None;
        }
        if instinct.sizes[0] != instinct.mean.len() || instinct.sizes[0] != instinct.scale.len() {
            return None;
        }
        if !instinct.mean.iter().all(|v| v.is_finite())
            || !instinct.scale.iter().all(|v| v.is_finite())
        {
            return None;
        }

        let mut layers = Vec::with_capacity(instinct.layers.len());
        let mut total_weights = 0usize;
        let mut total_biases = 0usize;

        for (l, pair) in instinct.sizes.windows(2).enumerate() {
            let (in_dim, out_dim) = (pair[0], pair[1]);
            let (w_src, b_src) = &instinct.layers[l];
            if w_src.len() != out_dim.checked_mul(in_dim)? || b_src.len() != out_dim {
                return None;
            }
            if !w_src.iter().all(|v| v.is_finite()) || !b_src.iter().all(|v| v.is_finite()) {
                return None;
            }
            let padded_out = pad_lane(out_dim);
            layers.push(FlatLayer {
                in_dim,
                out_dim,
                padded_out,
                weight_offset: total_weights,
                bias_offset: total_biases,
            });
            total_weights = total_weights.checked_add(padded_out.checked_mul(in_dim)?)?;
            total_biases = total_biases.checked_add(padded_out)?;
        }

        let mut weights = vec![0.0f32; total_weights];
        let mut biases = vec![0.0f32; total_biases];

        for (l, desc) in layers.iter().enumerate() {
            let (w_src, b_src) = &instinct.layers[l];
            for r in 0..desc.out_dim {
                let tile = r / LANE;
                let lane = r % LANE;
                let src_row = &w_src[r * desc.in_dim..(r + 1) * desc.in_dim];
                let tile_base = desc.weight_offset + tile * desc.in_dim * LANE;
                for (k, &w) in src_row.iter().enumerate() {
                    weights[tile_base + k * LANE + lane] = w;
                }
            }
            biases[desc.bias_offset..desc.bias_offset + desc.out_dim].copy_from_slice(b_src);
        }

        // Attach zero-residual identity FiLM adapters on all hidden layers.
        let hidden_count = layers.len().saturating_sub(1);
        let adapters: Vec<StyleAdapter> = layers[..hidden_count]
            .iter()
            .map(|l| StyleAdapter::identity(l.out_dim))
            .collect();
        let adapter_sig = adapter_signature(&adapters);

        Some(Self {
            sizes: instinct.sizes.clone(),
            layers,
            mean: instinct.mean.to_vec(),
            scale: instinct.scale.to_vec(),
            weights,
            biases,
            adapters: Some(adapters),
            adapter_sig,
            sources: instinct.sources.clone(),
        })
    }

    /// Replace FiLM adapters with biomechanical prior adapters on all hidden layers.
    #[must_use]
    pub fn with_prior_adapters(mut self, strength: f32) -> Self {
        let hidden_count = self.layers.len().saturating_sub(1);
        let adapters: Vec<StyleAdapter> = self.layers[..hidden_count]
            .iter()
            .map(|l| StyleAdapter::from_prior(l.out_dim, strength))
            .collect();
        self.adapter_sig = adapter_signature(&adapters);
        self.adapters = Some(adapters);
        self
    }

    /// Remove FiLM adapters (pure unconditioned network).
    #[must_use]
    pub fn without_adapters(mut self) -> Self {
        self.adapters = None;
        self.adapter_sig = 0;
        self
    }

    /// Attach explicit per-hidden-layer [`StyleAdapter`]s after validating dimensions.
    #[must_use]
    pub fn with_adapters(mut self, adapters: Vec<StyleAdapter>) -> Option<Self> {
        let hidden_count = self.layers.len().saturating_sub(1);
        if adapters.len() != hidden_count {
            return None;
        }
        for (adapter, layer) in adapters.iter().zip(&self.layers[..hidden_count]) {
            if adapter.out_dim != layer.out_dim {
                return None;
            }
        }
        self.adapter_sig = adapter_signature(&adapters);
        self.adapters = Some(adapters);
        Some(self)
    }

    /// Read-only view of attached rank-4 FiLM [`StyleAdapter`]s.
    #[inline]
    #[must_use]
    pub fn adapters(&self) -> Option<&[StyleAdapter]> {
        self.adapters.as_deref()
    }

    /// Returns `true` when per-hidden-layer FiLM adapters are attached.
    #[inline]
    #[must_use]
    pub fn has_adapters(&self) -> bool {
        self.adapters.is_some()
    }

    /// Mutate attached FiLM adapters in place while unconditionally recomputing
    /// `adapter_sig` on exit (including panic unwinds) so `StyleCache` can never
    /// serve stale parameters.
    pub fn mutate_adapters<R>(&mut self, f: impl FnOnce(&mut [StyleAdapter]) -> R) -> Option<R> {
        struct SigGuard<'a> {
            adapters: &'a mut [StyleAdapter],
            sig: &'a mut u64,
        }
        impl Drop for SigGuard<'_> {
            fn drop(&mut self) {
                *self.sig = adapter_signature(self.adapters);
            }
        }
        let guard = SigGuard {
            adapters: self.adapters.as_deref_mut()?,
            sig: &mut self.adapter_sig,
        };
        Some(f(guard.adapters))
    }

    /// Return the precomputed full-content FNV-1a 64-bit signature of `self.adapters`.
    #[inline]
    #[must_use]
    pub const fn adapter_sig(&self) -> u64 {
        self.adapter_sig
    }

    #[inline]
    #[must_use]
    pub fn input_dim(&self) -> usize {
        self.sizes[0]
    }

    #[inline]
    #[must_use]
    pub fn output_dim(&self) -> usize {
        *self.sizes.last().unwrap_or(&0)
    }

    /// Zero-allocation unconditioned forward pass into caller-owned `out`.
    ///
    /// # Panics
    /// Panics if `input.len() < self.input_dim()` or `out.len() < self.output_dim()`.
    #[inline]
    pub fn eval_into(&self, input: &[f32], scratch: &mut MlpScratch, out: &mut [f32]) {
        self.eval_internal::<false>(input, None, scratch, out);
    }

    /// Zero-allocation FiLM-conditioned forward pass into caller-owned `out`.
    ///
    /// When `self.adapters` is `None` or zero-initialized identity, output is
    /// bit-identical to [`Self::eval_into`].
    #[inline]
    pub fn eval_conditioned_into(
        &self,
        input: &[f32],
        style: &StyleVector,
        scratch: &mut MlpScratch,
        out: &mut [f32],
    ) {
        self.eval_internal::<true>(input, Some(style), scratch, out);
    }

    fn eval_internal<const CONDITIONED: bool>(
        &self,
        input: &[f32],
        style: Option<&StyleVector>,
        scratch: &mut MlpScratch,
        out: &mut [f32],
    ) {
        let in_dim = self.input_dim();
        let out_dim = self.output_dim();
        assert!(input.len() >= in_dim, "FlatMlp input too short");
        assert!(out.len() >= out_dim, "FlatMlp output too short");

        let inp = &input[..in_dim];
        let mean = &self.mean[..in_dim];
        let scale = &self.scale[..in_dim];
        let dst0 = &mut scratch.a[..in_dim];
        for i in 0..in_dim {
            dst0[i] = (inp[i] - mean[i]) * scale[i];
        }

        let cache_ready = if CONDITIONED {
            if let (Some(st), Some(adapters)) = (style, self.adapters.as_deref()) {
                scratch.style_cache.prepare(&self.layers, adapters, self.adapter_sig, st)
            } else {
                false
            }
        } else {
            false
        };

        let last = self.layers.len() - 1;
        let mut src_is_a = true;

        for (l, layer) in self.layers.iter().enumerate() {
            let w_slice = &self.weights
                [layer.weight_offset..layer.weight_offset + layer.padded_out * layer.in_dim];
            let b_slice = &self.biases[layer.bias_offset..layer.bias_offset + layer.padded_out];

            let (src, dst): (&[f32], &mut [f32]) = if src_is_a {
                (&scratch.a[..layer.in_dim], &mut scratch.b[..layer.padded_out])
            } else {
                (&scratch.b[..layer.in_dim], &mut scratch.a[..layer.padded_out])
            };

            if l != last {
                if CONDITIONED {
                    if cache_ready {
                        if scratch.style_cache.layer_is_identity[l] {
                            matvec_tiled8_silu(
                                w_slice,
                                b_slice,
                                src,
                                layer.in_dim,
                                layer.padded_out,
                                dst,
                            );
                        } else {
                            let off = scratch.style_cache.layer_offsets[l];
                            let gamma = &scratch.style_cache.gamma[off..off + layer.padded_out];
                            let beta = &scratch.style_cache.beta[off..off + layer.padded_out];
                            matvec_tiled8_film_silu(
                                w_slice,
                                b_slice,
                                src,
                                layer.in_dim,
                                layer.padded_out,
                                gamma,
                                beta,
                                dst,
                            );
                        }
                    } else if let Some((st, ad)) = style
                        .zip(self.adapters.as_deref())
                        .and_then(|(st, list)| list.get(l).map(|a| (st, a)))
                    {
                        matvec_tiled8(w_slice, b_slice, src, layer.in_dim, layer.padded_out, dst);
                        ad.modulate_and_activate(st, &mut dst[..layer.out_dim], fast_silu);
                    } else {
                        matvec_tiled8_silu(
                            w_slice,
                            b_slice,
                            src,
                            layer.in_dim,
                            layer.padded_out,
                            dst,
                        );
                    }
                } else {
                    matvec_tiled8_silu(
                        w_slice,
                        b_slice,
                        src,
                        layer.in_dim,
                        layer.padded_out,
                        dst,
                    );
                }
                src_is_a = !src_is_a;
            } else {
                matvec_tiled8(w_slice, b_slice, src, layer.in_dim, layer.padded_out, dst);
                out[..layer.out_dim].copy_from_slice(&dst[..layer.out_dim]);
            }
        }
    }

    /// Zero-allocation batched-8 forward pass.
    ///
    /// Evaluates 8 independent input vectors simultaneously using an 8×8
    /// register-blocked FMA microkernel (16 NEON accumulators, 32 FMAs per load
    /// pair). Matches [`Self::eval_into`] within `< 1e-5`.
    pub fn eval_batch8_into(
        &self,
        inputs: &[&[f32]; 8],
        scratch: &mut MlpBatch8Scratch,
        outputs: &mut [&mut [f32]; 8],
    ) {
        self.eval_batch8_internal::<false>(inputs, None, scratch, outputs);
    }

    /// Zero-allocation batched-8 forward pass with per-actor [`StyleVector`]
    /// FiLM conditioning.
    pub fn eval_batch8_conditioned_into(
        &self,
        inputs: &[&[f32]; 8],
        styles: &[StyleVector; 8],
        scratch: &mut MlpBatch8Scratch,
        outputs: &mut [&mut [f32]; 8],
    ) {
        self.eval_batch8_internal::<true>(inputs, Some(styles), scratch, outputs);
    }

    /// Zero-allocation batched-16 forward pass.
    ///
    /// Evaluates 16 independent input vectors simultaneously using a 4×16
    /// register-blocked FMA microkernel (16 NEON accumulators per 4-row sub-tile),
    /// cutting weight memory bandwidth 16× vs single-actor evaluation.
    pub fn eval_batch16_into(
        &self,
        inputs: &[&[f32]; 16],
        scratch: &mut MlpBatch16Scratch,
        outputs: &mut [&mut [f32]; 16],
    ) {
        self.eval_batch16_internal::<false>(inputs, None, scratch, outputs);
    }

    /// Zero-allocation batched-16 forward pass with per-actor [`StyleVector`]
    /// FiLM conditioning.
    pub fn eval_batch16_conditioned_into(
        &self,
        inputs: &[&[f32]; 16],
        styles: &[StyleVector; 16],
        scratch: &mut MlpBatch16Scratch,
        outputs: &mut [&mut [f32]; 16],
    ) {
        self.eval_batch16_internal::<true>(inputs, Some(styles), scratch, outputs);
    }

    fn eval_batch16_internal<const CONDITIONED: bool>(
        &self,
        inputs: &[&[f32]; 16],
        styles: Option<&[StyleVector; 16]>,
        scratch: &mut MlpBatch16Scratch,
        outputs: &mut [&mut [f32]; 16],
    ) {
        let in_dim = self.input_dim();
        let out_dim = self.output_dim();
        for lane in 0..16 {
            assert!(inputs[lane].len() >= in_dim, "FlatMlp batch16 input too short");
            assert!(outputs[lane].len() >= out_dim, "FlatMlp batch16 output too short");
        }

        let mean = &self.mean[..in_dim];
        let scale = &self.scale[..in_dim];
        let dst0 = &mut scratch.a[..in_dim];
        for i in 0..in_dim {
            let m = mean[i];
            let s = scale[i];
            dst0[i] = core::array::from_fn(|lane| (inputs[lane][i] - m) * s);
        }

        let shared_style = if CONDITIONED {
            styles.and_then(|sts| {
                let first_bits = style_to_bits(&sts[0]);
                sts[1..].iter().all(|s| style_to_bits(s) == first_bits).then_some(&sts[0])
            })
        } else {
            None
        };

        let last = self.layers.len() - 1;
        let mut src_is_a = true;

        for (l, layer) in self.layers.iter().enumerate() {
            let w_slice = &self.weights
                [layer.weight_offset..layer.weight_offset + layer.padded_out * layer.in_dim];
            let b_slice = &self.biases[layer.bias_offset..layer.bias_offset + layer.padded_out];

            let (src, dst): (&[[f32; 16]], &mut [[f32; 16]]) = if src_is_a {
                (&scratch.a[..layer.in_dim], &mut scratch.b[..layer.padded_out])
            } else {
                (&scratch.b[..layer.in_dim], &mut scratch.a[..layer.padded_out])
            };

            if l != last {
                if CONDITIONED {
                    if let Some((sts, ad)) = styles
                        .zip(self.adapters.as_deref())
                        .and_then(|(sts, list)| list.get(l).map(|a| (sts, a)))
                    {
                        if let Some(st0) = shared_style {
                            let z = ad.latent(st0);
                            if z[0] == 0.0 && z[1] == 0.0 && z[2] == 0.0 && z[3] == 0.0 {
                                matvec_batch16_tiled4_silu(
                                    w_slice,
                                    b_slice,
                                    src,
                                    layer.in_dim,
                                    layer.padded_out,
                                    dst,
                                );
                            } else {
                                let g_dst = &mut scratch.film_gamma[..layer.padded_out];
                                let b_dst = &mut scratch.film_beta[..layer.padded_out];
                                ad.compute_film(
                                    st0,
                                    &mut g_dst[..layer.out_dim],
                                    &mut b_dst[..layer.out_dim],
                                );
                                g_dst[layer.out_dim..layer.padded_out].fill(1.0);
                                b_dst[layer.out_dim..layer.padded_out].fill(0.0);
                                matvec_batch16_tiled4_film_silu(
                                    w_slice,
                                    b_slice,
                                    src,
                                    layer.in_dim,
                                    layer.padded_out,
                                    g_dst,
                                    b_dst,
                                    dst,
                                );
                            }
                        } else {
                            matvec_batch16_tiled4(
                                w_slice,
                                b_slice,
                                src,
                                layer.in_dim,
                                layer.padded_out,
                                dst,
                            );
                            let mut z0 = [0.0f32; 16];
                            let mut z1 = [0.0f32; 16];
                            let mut z2 = [0.0f32; 16];
                            let mut z3 = [0.0f32; 16];
                            for lane in 0..16 {
                                let z = ad.latent(&sts[lane]);
                                z0[lane] = z[0];
                                z1[lane] = z[1];
                                z2[lane] = z[2];
                                z3[lane] = z[3];
                            }
                            let stride = ad.out_dim;
                            let n = layer.out_dim.min(stride);
                            let g0 = &ad.gamma_basis[..n];
                            let g1 = &ad.gamma_basis[stride..stride + n];
                            let g2 = &ad.gamma_basis[2 * stride..2 * stride + n];
                            let g3 = &ad.gamma_basis[3 * stride..3 * stride + n];
                            let b0 = &ad.beta_basis[..n];
                            let b1 = &ad.beta_basis[stride..stride + n];
                            let b2 = &ad.beta_basis[2 * stride..2 * stride + n];
                            let b3 = &ad.beta_basis[3 * stride..3 * stride + n];
                            for j in 0..n {
                                let row = &mut dst[j];
                                let (gv0, gv1, gv2, gv3) = (g0[j], g1[j], g2[j], g3[j]);
                                let (bv0, bv1, bv2, bv3) = (b0[j], b1[j], b2[j], b3[j]);
                                for lane in 0..16 {
                                    let gamma = z3[lane].mul_add(
                                        gv3,
                                        z2[lane].mul_add(
                                            gv2,
                                            z1[lane].mul_add(gv1, z0[lane].mul_add(gv0, 1.0)),
                                        ),
                                    );
                                    let beta = z3[lane].mul_add(
                                        bv3,
                                        z2[lane].mul_add(
                                            bv2,
                                            z1[lane].mul_add(bv1, z0[lane] * bv0),
                                        ),
                                    );
                                    row[lane] = fast_silu(row[lane].mul_add(gamma, beta));
                                }
                            }
                        }
                    } else {
                        matvec_batch16_tiled4_silu(
                            w_slice,
                            b_slice,
                            src,
                            layer.in_dim,
                            layer.padded_out,
                            dst,
                        );
                    }
                } else {
                    matvec_batch16_tiled4_silu(
                        w_slice,
                        b_slice,
                        src,
                        layer.in_dim,
                        layer.padded_out,
                        dst,
                    );
                }
                src_is_a = !src_is_a;
            } else {
                matvec_batch16_tiled4(
                    w_slice,
                    b_slice,
                    src,
                    layer.in_dim,
                    layer.padded_out,
                    dst,
                );
                for (r, row) in dst[..layer.out_dim].iter().enumerate() {
                    for lane in 0..16 {
                        outputs[lane][r] = row[lane];
                    }
                }
            }
        }
    }

    fn eval_batch8_internal<const CONDITIONED: bool>(
        &self,
        inputs: &[&[f32]; 8],
        styles: Option<&[StyleVector; 8]>,
        scratch: &mut MlpBatch8Scratch,
        outputs: &mut [&mut [f32]; 8],
    ) {
        let in_dim = self.input_dim();
        let out_dim = self.output_dim();
        for lane in 0..8 {
            assert!(inputs[lane].len() >= in_dim, "FlatMlp batch8 input too short");
            assert!(outputs[lane].len() >= out_dim, "FlatMlp batch8 output too short");
        }

        // Transpose & normalize 8 inputs into scratch.a[0..in_dim][0..8].
        let (x0, x1, x2, x3, x4, x5, x6, x7) = (
            &inputs[0][..in_dim],
            &inputs[1][..in_dim],
            &inputs[2][..in_dim],
            &inputs[3][..in_dim],
            &inputs[4][..in_dim],
            &inputs[5][..in_dim],
            &inputs[6][..in_dim],
            &inputs[7][..in_dim],
        );
        let mean = &self.mean[..in_dim];
        let scale = &self.scale[..in_dim];
        let dst0 = &mut scratch.a[..in_dim];
        for i in 0..in_dim {
            let m = mean[i];
            let s = scale[i];
            dst0[i] = [
                (x0[i] - m) * s,
                (x1[i] - m) * s,
                (x2[i] - m) * s,
                (x3[i] - m) * s,
                (x4[i] - m) * s,
                (x5[i] - m) * s,
                (x6[i] - m) * s,
                (x7[i] - m) * s,
            ];
        }

        let last = self.layers.len() - 1;
        let mut src_is_a = true;

        for (l, layer) in self.layers.iter().enumerate() {
            let w_slice = &self.weights
                [layer.weight_offset..layer.weight_offset + layer.padded_out * layer.in_dim];
            let b_slice = &self.biases[layer.bias_offset..layer.bias_offset + layer.padded_out];

            let (src, dst): (&[[f32; 8]], &mut [[f32; 8]]) = if src_is_a {
                (&scratch.a[..layer.in_dim], &mut scratch.b[..layer.padded_out])
            } else {
                (&scratch.b[..layer.in_dim], &mut scratch.a[..layer.padded_out])
            };

            matvec_batch8_tiled8(w_slice, b_slice, src, layer.in_dim, layer.padded_out, dst);

            if l != last {
                if CONDITIONED {
                    if let Some((sts, ad)) = styles
                        .zip(self.adapters.as_deref())
                        .and_then(|(sts, list)| list.get(l).map(|a| (sts, a)))
                    {
                        let mut z0 = [0.0f32; 8];
                        let mut z1 = [0.0f32; 8];
                        let mut z2 = [0.0f32; 8];
                        let mut z3 = [0.0f32; 8];
                        for lane in 0..8 {
                            let z = ad.latent(&sts[lane]);
                            z0[lane] = z[0];
                            z1[lane] = z[1];
                            z2[lane] = z[2];
                            z3[lane] = z[3];
                        }
                        let stride = ad.out_dim;
                        let n = layer.out_dim.min(stride);
                        let g0 = &ad.gamma_basis[..n];
                        let g1 = &ad.gamma_basis[stride..stride + n];
                        let g2 = &ad.gamma_basis[2 * stride..2 * stride + n];
                        let g3 = &ad.gamma_basis[3 * stride..3 * stride + n];
                        let b0 = &ad.beta_basis[..n];
                        let b1 = &ad.beta_basis[stride..stride + n];
                        let b2 = &ad.beta_basis[2 * stride..2 * stride + n];
                        let b3 = &ad.beta_basis[3 * stride..3 * stride + n];
                        for j in 0..n {
                            let row = &mut dst[j];
                            let (gv0, gv1, gv2, gv3) = (g0[j], g1[j], g2[j], g3[j]);
                            let (bv0, bv1, bv2, bv3) = (b0[j], b1[j], b2[j], b3[j]);
                            for lane in 0..8 {
                                let gamma = z3[lane].mul_add(
                                    gv3,
                                    z2[lane].mul_add(
                                        gv2,
                                        z1[lane].mul_add(gv1, z0[lane].mul_add(gv0, 1.0)),
                                    ),
                                );
                                let beta = z3[lane].mul_add(
                                    bv3,
                                    z2[lane].mul_add(bv2, z1[lane].mul_add(bv1, z0[lane] * bv0)),
                                );
                                row[lane] = fast_silu(row[lane].mul_add(gamma, beta));
                            }
                        }
                    } else {
                        for row in &mut dst[..layer.out_dim] {
                            for v in row.iter_mut() {
                                *v = fast_silu(*v);
                            }
                        }
                    }
                } else {
                    for row in &mut dst[..layer.out_dim] {
                        for v in row.iter_mut() {
                            *v = fast_silu(*v);
                        }
                    }
                }
                src_is_a = !src_is_a;
            } else {
                // Scatter final layer into caller outputs.
                let [o0, o1, o2, o3, o4, o5, o6, o7] = outputs;
                let (o0, o1, o2, o3, o4, o5, o6, o7) = (
                    &mut o0[..layer.out_dim],
                    &mut o1[..layer.out_dim],
                    &mut o2[..layer.out_dim],
                    &mut o3[..layer.out_dim],
                    &mut o4[..layer.out_dim],
                    &mut o5[..layer.out_dim],
                    &mut o6[..layer.out_dim],
                    &mut o7[..layer.out_dim],
                );
                for (r, row) in dst[..layer.out_dim].iter().enumerate() {
                    o0[r] = row[0];
                    o1[r] = row[1];
                    o2[r] = row[2];
                    o3[r] = row[3];
                    o4[r] = row[4];
                    o5[r] = row[5];
                    o6[r] = row[6];
                    o7[r] = row[7];
                }
            }
        }
    }

    /// Serialize to the compact `FPINST03` binary format.
    ///
    /// Stores canonical dense row-major weights `(out_dim, in_dim)` on disk so
    /// serialized bytes are minimal and independent of runtime SIMD tiling.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let has_adapters = self.adapters.is_some();
        let flags = if has_adapters { FLAG_HAS_ADAPTERS } else { 0 };
        let mut out = Vec::with_capacity(64 + self.weights.len() * 4);

        out.extend_from_slice(FPINST03_MAGIC);
        out.extend_from_slice(&FPINST03_VERSION.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&(self.sizes.len() as u32).to_le_bytes());
        for &s in &self.sizes {
            out.extend_from_slice(&(s as u32).to_le_bytes());
        }
        out.extend_from_slice(&(self.sources.len() as u32).to_le_bytes());
        out.extend_from_slice(self.sources.as_bytes());

        for &v in self.mean.iter().chain(&self.scale) {
            out.extend_from_slice(&v.to_le_bytes());
        }

        for layer in &self.layers {
            for r in 0..layer.out_dim {
                let tile = r / LANE;
                let lane = r % LANE;
                let tile_base = layer.weight_offset + tile * layer.in_dim * LANE;
                for k in 0..layer.in_dim {
                    let w = self.weights[tile_base + k * LANE + lane];
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            for &b in &self.biases[layer.bias_offset..layer.bias_offset + layer.out_dim] {
                out.extend_from_slice(&b.to_le_bytes());
            }
        }

        if let Some(adapters) = &self.adapters {
            out.extend_from_slice(&(STYLE_RANK as u32).to_le_bytes());
            out.extend_from_slice(&(StyleVector::DIM as u32).to_le_bytes());
            for ad in adapters {
                for row in &ad.proj_in {
                    for &v in row {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                for &v in &ad.gamma_basis {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                for &v in &ad.beta_basis {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }

        out
    }

    /// Deserialize and strictly validate an `FPINST03` byte buffer.
    ///
    /// Guaranteed panic-free on arbitrary, truncated, or corrupted inputs.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FlatMlpError> {
        let rest = bytes.strip_prefix(FPINST03_MAGIC).ok_or(FlatMlpError::BadMagic)?;
        let mut cur = ByteCursor(rest);

        let version = cur.take_u32()?;
        if version != FPINST03_VERSION {
            return Err(FlatMlpError::UnsupportedVersion(version));
        }

        let flags = cur.take_u32()?;
        if (flags & !FLAG_HAS_ADAPTERS) != 0 {
            return Err(FlatMlpError::UnsupportedFlags(flags));
        }
        let has_adapters = (flags & FLAG_HAS_ADAPTERS) != 0;

        let count = cur.take_u32()? as usize;
        if !(2..=MAX_LAYERS).contains(&count) {
            return Err(FlatMlpError::InvalidLayerCount(count));
        }

        let mut sizes = Vec::with_capacity(count);
        for _ in 0..count {
            let d = cur.take_u32()? as usize;
            if d == 0 || d > SCRATCH_CAP || pad_lane(d) > SCRATCH_CAP {
                return Err(FlatMlpError::InvalidDimension(d));
            }
            sizes.push(d);
        }

        let sources_len = cur.take_u32()? as usize;
        if sources_len > MAX_SOURCES_BYTES {
            return Err(FlatMlpError::InvalidSourcesLength(sources_len));
        }
        let sources_raw = cur.take(sources_len)?;
        let sources =
            String::from_utf8(sources_raw.to_vec()).map_err(|_| FlatMlpError::InvalidUtf8)?;

        let mlp = parse_mlp_body(&mut cur, sizes, has_adapters, sources)?;
        if cur.remaining() != 0 {
            return Err(FlatMlpError::TrailingBytes(cur.remaining()));
        }
        Ok(mlp)
    }
}

/// Supported fused pose + phase + foot-contact `FPINST` binary schemas.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FpinstSchema {
    /// `FPINST04`: `18`-dim input, `f32` payload, enforces `hidden_cache <= STYLE_CACHE_CAP`.
    V04,
    /// `FPINST05`: `76`-dim input, `f32` payload.
    V05,
    /// `FPINST5H`: `76`-dim input, IEEE-754 `f16` payload (bit `1<<2` = f16, no `row_i8_stats`).
    V05F16,
    /// `FPINST06`: `80`-dim input, `f32` payload.
    V06,
    /// `FPINST6H`: `80`-dim input, IEEE-754 `f16` payload (bit `1<<2` = f16, no `row_i8_stats`).
    V06F16,
    /// `FPINST07`: `92`-dim input, `f32` payload.
    V07,
    /// `FPINST7H`: `92`-dim input, IEEE-754 `f16` payload (bit `1<<2` = f16, no `row_i8_stats`).
    V07F16,
    /// `FPINST08`: `96`-dim input, `f32` payload.
    V08,
    /// `FPINST8H`: `96`-dim input, IEEE-754 `f16` payload (bit `1<<2` = f16, no `row_i8_stats`).
    V08F16,
}

impl FpinstSchema {
    /// Match an 8-byte header magic prefix and return `(schema, remaining_bytes)`.
    #[inline]
    #[must_use]
    pub fn from_magic(bytes: &[u8]) -> Option<(Self, &[u8])> {
        let (magic, rest) = bytes.split_at_checked(8)?;
        let schema = match magic {
            b"FPINST04" => Self::V04,
            b"FPINST05" => Self::V05,
            b"FPINST5H" => Self::V05F16,
            b"FPINST06" => Self::V06,
            b"FPINST6H" => Self::V06F16,
            b"FPINST07" => Self::V07,
            b"FPINST7H" => Self::V07F16,
            b"FPINST08" => Self::V08,
            b"FPINST8H" => Self::V08F16,
            _ => return None,
        };
        Some((schema, rest))
    }

    /// Canonical 8-byte magic header for this schema.
    #[inline]
    #[must_use]
    pub const fn magic(self) -> &'static [u8; 8] {
        match self {
            Self::V04 => FPINST04_MAGIC,
            Self::V05 => FPINST05_MAGIC,
            Self::V05F16 => FPINST5H_MAGIC,
            Self::V06 => FPINST06_MAGIC,
            Self::V06F16 => FPINST6H_MAGIC,
            Self::V07 => FPINST07_MAGIC,
            Self::V07F16 => FPINST7H_MAGIC,
            Self::V08 => FPINST08_MAGIC,
            Self::V08F16 => FPINST8H_MAGIC,
        }
    }

    /// Required input feature dimension for this schema.
    #[inline]
    #[must_use]
    pub const fn expected_in_dim(self) -> usize {
        match self {
            Self::V04 => FPINST04_IN,
            Self::V05 | Self::V05F16 => FPINST05_IN,
            Self::V06 | Self::V06F16 => FPINST06_IN,
            Self::V07 | Self::V07F16 => FPINST07_IN,
            Self::V08 | Self::V08F16 => FPINST08_IN,
        }
    }

    /// Returns `true` when the trailing 4 inputs carry autoregressive `lag4`
    /// (`[sin_phase, cos_phase, left_contact, right_contact]`).
    ///
    /// `FPINST04` (`18d`) inputs are purely kinematic (`5` tips × 3 + hip-local
    /// `+Y`) and have no trailing `lag4`.
    #[inline]
    #[must_use]
    pub const fn has_lag4(self) -> bool {
        match self {
            Self::V04 => false,
            Self::V05
            | Self::V05F16
            | Self::V06
            | Self::V06F16
            | Self::V07
            | Self::V07F16
            | Self::V08
            | Self::V08F16 => true,
        }
    }

    /// Returns `true` when weights, biases, and adapter floats use IEEE-754 binary16 LE.
    #[inline]
    #[must_use]
    pub const fn is_f16(self) -> bool {
        matches!(self, Self::V05F16 | Self::V06F16 | Self::V07F16 | Self::V08F16)
    }

    /// Returns `true` when the loader rejects hidden widths exceeding [`STYLE_CACHE_CAP`].
    /// Preserved strictly for `FPINST04` (`G3`).
    #[inline]
    #[must_use]
    pub const fn enforces_style_cache_cap(self) -> bool {
        matches!(self, Self::V04)
    }
}

/// Decoded auxiliary phase and foot-contact predictions from [`Fpinst04Model`]
/// or [`FpinstModel`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseContactAux {
    pub sin_phase: f32,
    pub cos_phase: f32,
    pub left_foot_contact: f32,
    pub right_foot_contact: f32,
}

/// Single-pass fused pose + phase + foot-contact Instinct model covering
/// `FPINST04`/`05`/`06`/`07`/`08` and IEEE-754 `f16` `FPINST5H`/`6H`/`7H`/`8H`.
///
/// Larger models whose combined hidden width exceeds [`STYLE_CACHE_CAP`] execute
/// with zero heap allocations via [`FlatMlp`]'s uncached FiLM fallback path.
#[derive(Clone, Debug, PartialEq)]
pub struct FpinstModel {
    schema: FpinstSchema,
    mlp: FlatMlp,
    pub metadata_json: String,
    pub tile_pad_out: usize,
    pub row_i8_scales: Vec<Vec<f32>>,
    pub row_i8_clips: Vec<Vec<f32>>,
}

impl FpinstModel {
    /// Returns the detected binary schema variant.
    #[inline]
    #[must_use]
    pub const fn schema(&self) -> FpinstSchema {
        self.schema
    }

    /// Returns a shared reference to the underlying fused [`FlatMlp`].
    #[inline]
    #[must_use]
    pub const fn mlp(&self) -> &FlatMlp {
        &self.mlp
    }

    /// Returns the model's expected input feature dimension.
    #[inline]
    #[must_use]
    pub fn input_dim(&self) -> usize {
        self.mlp.input_dim()
    }

    /// Deserialize and strictly validate any supported `FPINST04..08` or
    /// `FPINST5H..8H` byte buffer.
    ///
    /// Guaranteed panic-free on arbitrary, truncated, or corrupted inputs.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FlatMlpError> {
        let (schema, rest) = FpinstSchema::from_magic(bytes).ok_or(FlatMlpError::BadMagic)?;
        parse_fpinst_with_schema(schema, rest)
    }

    /// Zero-allocation single-pass evaluation taking an input slice of length
    /// `>= self.input_dim()`, returning the `132`-dim pose output together with
    /// unit-normalized `(sin_phase, cos_phase)` and sigmoid foot-contact probabilities.
    #[inline]
    pub fn eval_pose_and_aux_slice(
        &self,
        input: &[f32],
        style: &StyleVector,
        scratch: &mut MlpScratch,
    ) -> ([f32; FPINST04_POSE_OUT], PhaseContactAux) {
        eval_pose_and_aux_common(&self.mlp, input, style, scratch)
    }

    /// Zero-allocation batched-8 pose + auxiliary evaluation.
    ///
    /// Amortizes weight loads 8× across 8 actors with exact numerical parity
    /// against [`Self::eval_pose_and_aux_slice`].
    #[inline]
    pub fn eval_pose_and_aux_batch8(
        &self,
        inputs: &[&[f32]; 8],
        styles: &[StyleVector; 8],
        scratch: &mut MlpBatch8Scratch,
    ) -> [([f32; FPINST04_POSE_OUT], PhaseContactAux); 8] {
        let mut fused = [[0.0f32; FPINST04_FUSED_OUT]; 8];
        {
            let [f0, f1, f2, f3, f4, f5, f6, f7] = &mut fused;
            let mut refs: [&mut [f32]; 8] = [f0, f1, f2, f3, f4, f5, f6, f7];
            self.mlp.eval_batch8_conditioned_into(inputs, styles, scratch, &mut refs);
        }
        core::array::from_fn(|i| decode_fused_pose_and_aux(&fused[i]))
    }

    /// Zero-allocation crowd pose + auxiliary evaluation for an arbitrary actor
    /// slice (`inputs.len() == styles.len() == out_poses.len() == out_aux.len()`).
    ///
    /// Dispatches 16 actors per weight sweep via [`FlatMlp::eval_batch16_conditioned_into`]
    /// (up to 16× lower weight-memory traffic than single-actor loops), safely
    /// padding any trailing `< 16` remainder lane without extra allocations.
    pub fn eval_pose_and_aux_crowd(
        &self,
        inputs: &[&[f32]],
        styles: &[StyleVector],
        scratch: &mut MlpBatch16Scratch,
        out_poses: &mut [[f32; FPINST04_POSE_OUT]],
        out_aux: &mut [PhaseContactAux],
    ) {
        let n = inputs.len();
        assert_eq!(styles.len(), n, "crowd styles len mismatch");
        assert_eq!(out_poses.len(), n, "crowd out_poses len mismatch");
        assert_eq!(out_aux.len(), n, "crowd out_aux len mismatch");
        if n == 0 {
            return;
        }
        let mut fused = [[0.0f32; FPINST04_FUSED_OUT]; 16];
        let mut base = 0usize;
        while base < n {
            let take = (n - base).min(16);
            let in_refs: [&[f32]; 16] =
                core::array::from_fn(|lane| inputs[base + lane.min(take - 1)]);
            let st_arr: [StyleVector; 16] =
                core::array::from_fn(|lane| styles[base + lane.min(take - 1)]);
            {
                let [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15] =
                    &mut fused;
                let mut orefs: [&mut [f32]; 16] =
                    [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15];
                self.mlp.eval_batch16_conditioned_into(&in_refs, &st_arr, scratch, &mut orefs);
            }
            for lane in 0..take {
                let (pose, aux) = decode_fused_pose_and_aux(&fused[lane]);
                out_poses[base + lane] = pose;
                out_aux[base + lane] = aux;
            }
            base += take;
        }
    }
}

/// Single-pass fused pose + phase + foot-contact Instinct model (`FPINST04`).
///
/// Wraps a [`FlatMlp`] whose final layer outputs `136` floats (`132` pose
/// ortho6d channels + `4` auxiliary channels `[sin_phase, cos_phase,
/// left_foot_contact_logit, right_foot_contact_logit]`), alongside validated
/// JSON metadata, Metal 4 tile padding width, and optional per-row `i8` QAT
/// quantization statistics.
#[derive(Clone, Debug, PartialEq)]
pub struct Fpinst04Model {
    mlp: FlatMlp,
    pub metadata_json: String,
    pub tile_pad_out: usize,
    pub row_i8_scales: Vec<Vec<f32>>,
    pub row_i8_clips: Vec<Vec<f32>>,
}

impl Fpinst04Model {
    /// Returns a shared reference to the underlying fused [`FlatMlp`].
    #[inline]
    #[must_use]
    pub const fn mlp(&self) -> &FlatMlp {
        &self.mlp
    }

    /// Deserialize and strictly validate an `FPINST04` byte buffer matching
    /// `scripts/train_instinct_phase_contact_student.py::pack_fpinst04`.
    ///
    /// Guaranteed panic-free on arbitrary, truncated, or corrupted inputs.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FlatMlpError> {
        let rest = bytes.strip_prefix(FPINST04_MAGIC).ok_or(FlatMlpError::BadMagic)?;
        let model = parse_fpinst_with_schema(FpinstSchema::V04, rest)?;
        Ok(Self {
            mlp: model.mlp,
            metadata_json: model.metadata_json,
            tile_pad_out: model.tile_pad_out,
            row_i8_scales: model.row_i8_scales,
            row_i8_clips: model.row_i8_clips,
        })
    }

    /// Zero-allocation single-pass evaluation returning the `132`-dim pose output
    /// together with unit-normalized `(sin_phase, cos_phase)` and sigmoid
    /// foot-contact probabilities.
    #[inline]
    pub fn eval_pose_and_aux(
        &self,
        input: &[f32; FPINST04_IN],
        style: &StyleVector,
        scratch: &mut MlpScratch,
    ) -> ([f32; FPINST04_POSE_OUT], PhaseContactAux) {
        eval_pose_and_aux_common(&self.mlp, input, style, scratch)
    }
}

#[inline]
fn decode_fused_pose_and_aux(
    fused: &[f32; FPINST04_FUSED_OUT],
) -> ([f32; FPINST04_POSE_OUT], PhaseContactAux) {
    let mut pose = [0.0f32; FPINST04_POSE_OUT];
    pose.copy_from_slice(&fused[..FPINST04_POSE_OUT]);

    let (sin_phase, cos_phase) =
        normalize_phase_pair(fused[FPINST04_POSE_OUT], fused[FPINST04_POSE_OUT + 1]);
    let left_foot_contact = stable_sigmoid(fused[FPINST04_POSE_OUT + 2]);
    let right_foot_contact = stable_sigmoid(fused[FPINST04_POSE_OUT + 3]);

    (
        pose,
        PhaseContactAux { sin_phase, cos_phase, left_foot_contact, right_foot_contact },
    )
}

#[inline]
pub(crate) fn eval_pose_and_aux_common(
    mlp: &FlatMlp,
    input: &[f32],
    style: &StyleVector,
    scratch: &mut MlpScratch,
) -> ([f32; FPINST04_POSE_OUT], PhaseContactAux) {
    let mut fused = [0.0f32; FPINST04_FUSED_OUT];
    mlp.eval_conditioned_into(input, style, scratch, &mut fused);
    decode_fused_pose_and_aux(&fused)
}

fn parse_fpinst_with_schema(
    schema: FpinstSchema,
    rest: &[u8],
) -> Result<FpinstModel, FlatMlpError> {
    let mut cur = ByteCursor(rest);

    let version = cur.take_u32()?;
    if version != FPINST04_VERSION {
        return Err(FlatMlpError::UnsupportedVersion(version));
    }

    let flags = cur.take_u32()?;
    if (flags & !FPINST04_KNOWN_FLAGS) != 0 {
        return Err(FlatMlpError::UnsupportedFlags(flags));
    }
    if (flags & FLAG_PHASE_CONTACT_AUX) == 0 {
        return Err(FlatMlpError::MissingPhaseContactFlag);
    }
    let is_f16 = schema.is_f16();
    if is_f16 && (flags & FLAG_F16_PAYLOAD) == 0 {
        return Err(FlatMlpError::UnsupportedFlags(flags));
    }
    let has_adapters = (flags & FLAG_HAS_ADAPTERS) != 0;
    // On `FPINST*H`, bit 1<<2 flags IEEE-754 f16 payload, NOT row_i8_stats.
    let has_row_i8_stats = !is_f16 && (flags & FLAG_HAS_ROW_I8_STATS) != 0;

    let n_layers = cur.take_u32()? as usize;
    if !(2..=MAX_LAYERS).contains(&n_layers) {
        return Err(FlatMlpError::InvalidLayerCount(n_layers));
    }

    let mut sizes = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let d = cur.take_u32()? as usize;
        if d == 0 || d > SCRATCH_CAP || pad_lane(d) > SCRATCH_CAP {
            return Err(FlatMlpError::InvalidDimension(d));
        }
        sizes.push(d);
    }
    if sizes[0] != schema.expected_in_dim() {
        return Err(FlatMlpError::InvalidDimension(sizes[0]));
    }
    let last_dim = *sizes.last().unwrap_or(&0);
    if last_dim != FPINST04_FUSED_OUT {
        return Err(FlatMlpError::InvalidDimension(last_dim));
    }
    if schema.enforces_style_cache_cap() {
        let mut hidden_cache = 0usize;
        for &h in &sizes[1..sizes.len() - 1] {
            hidden_cache = hidden_cache
                .checked_add(pad_lane(h))
                .ok_or(FlatMlpError::InvalidDimension(h))?;
        }
        if hidden_cache > STYLE_CACHE_CAP {
            return Err(FlatMlpError::InvalidDimension(hidden_cache));
        }
    }

    let pose_out = cur.take_u32()? as usize;
    let aux_out = cur.take_u32()? as usize;
    let tile_pad_out = cur.take_u32()? as usize;
    if pose_out != FPINST04_POSE_OUT || aux_out != FPINST04_AUX_OUT {
        return Err(FlatMlpError::InvalidHeadContract { pose_out, aux_out });
    }
    if tile_pad_out < FPINST04_FUSED_OUT || (tile_pad_out % FPINST04_TILE_ALIGN) != 0 {
        return Err(FlatMlpError::InvalidTilePadOut(tile_pad_out));
    }

    let sources_len = cur.take_u32()? as usize;
    if sources_len > MAX_SOURCES_BYTES {
        return Err(FlatMlpError::InvalidSourcesLength(sources_len));
    }
    let sources_raw = cur.take(sources_len)?;
    let sources =
        String::from_utf8(sources_raw.to_vec()).map_err(|_| FlatMlpError::InvalidUtf8)?;

    let meta_len = cur.take_u32()? as usize;
    if meta_len > MAX_METADATA_BYTES {
        return Err(FlatMlpError::InvalidMetadataLength(meta_len));
    }
    let meta_raw = cur.take(meta_len)?;
    let metadata_json =
        String::from_utf8(meta_raw.to_vec()).map_err(|_| FlatMlpError::InvalidUtf8)?;
    if !metadata_has_phase_contact_aux_true(&metadata_json) {
        return Err(FlatMlpError::InvalidMetadata);
    }

    let mlp = parse_mlp_body_with_precision(&mut cur, sizes, has_adapters, is_f16, sources)?;

    let (row_i8_scales, row_i8_clips) = if has_row_i8_stats {
        let num_stat_layers = cur.take_u32()? as usize;
        if num_stat_layers != mlp.layers.len() {
            return Err(FlatMlpError::InvalidRowI8Stats);
        }
        let mut all_scales = Vec::with_capacity(num_stat_layers);
        let mut all_clips = Vec::with_capacity(num_stat_layers);
        for layer in &mlp.layers {
            let lo = cur.take_u32()? as usize;
            if lo != layer.out_dim {
                return Err(FlatMlpError::InvalidRowI8Stats);
            }
            let scales = cur.take_positive_f32_vec(lo)?;
            let clips = cur.take_positive_f32_vec(lo)?;
            all_scales.push(scales);
            all_clips.push(clips);
        }
        (all_scales, all_clips)
    } else {
        (Vec::new(), Vec::new())
    };

    if cur.remaining() != 0 {
        return Err(FlatMlpError::TrailingBytes(cur.remaining()));
    }

    Ok(FpinstModel { schema, mlp, metadata_json, tile_pad_out, row_i8_scales, row_i8_clips })
}

pub(crate) struct ByteCursor<'a>(pub(crate) &'a [u8]);

impl<'a> ByteCursor<'a> {
    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8], FlatMlpError> {
        let (head, tail) = self.0.split_at_checked(n).ok_or(FlatMlpError::Truncated)?;
        self.0 = tail;
        Ok(head)
    }

    pub(crate) fn take_u32(&mut self) -> Result<u32, FlatMlpError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(crate) fn take_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, FlatMlpError> {
        let byte_len = count.checked_mul(4).ok_or(FlatMlpError::Truncated)?;
        let raw = self.take(byte_len)?;
        let mut v = Vec::with_capacity(count);
        for c in raw.chunks_exact(4) {
            let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if !x.is_finite() {
                return Err(FlatMlpError::NonFiniteFloat);
            }
            v.push(x);
        }
        Ok(v)
    }

    pub(crate) fn take_f16_vec(&mut self, count: usize) -> Result<Vec<f32>, FlatMlpError> {
        let byte_len = count.checked_mul(2).ok_or(FlatMlpError::Truncated)?;
        let raw = self.take(byte_len)?;
        let mut v = Vec::with_capacity(count);
        for c in raw.chunks_exact(2) {
            let x = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            if !x.is_finite() {
                return Err(FlatMlpError::NonFiniteFloat);
            }
            v.push(x);
        }
        Ok(v)
    }

    pub(crate) fn take_payload_vec(
        &mut self,
        count: usize,
        is_f16: bool,
    ) -> Result<Vec<f32>, FlatMlpError> {
        if is_f16 {
            self.take_f16_vec(count)
        } else {
            self.take_f32_vec(count)
        }
    }

    fn take_positive_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, FlatMlpError> {
        let vals = self.take_f32_vec(count)?;
        if vals.iter().any(|&x| x <= 0.0) {
            return Err(FlatMlpError::InvalidRowI8Stats);
        }
        Ok(vals)
    }

    pub(crate) fn remaining(&self) -> usize {
        self.0.len()
    }
}

fn parse_mlp_body(
    cur: &mut ByteCursor<'_>,
    sizes: Vec<usize>,
    has_adapters: bool,
    sources: String,
) -> Result<FlatMlp, FlatMlpError> {
    parse_mlp_body_with_precision(cur, sizes, has_adapters, false, sources)
}

fn parse_mlp_body_with_precision(
    cur: &mut ByteCursor<'_>,
    sizes: Vec<usize>,
    has_adapters: bool,
    is_f16: bool,
    sources: String,
) -> Result<FlatMlp, FlatMlpError> {
    let count = sizes.len();
    let in_dim = sizes[0];
    // `mean` and `scale` remain f32 even in FPINST*H payloads.
    let mean = cur.take_f32_vec(in_dim)?;
    let scale = cur.take_f32_vec(in_dim)?;

    let mut layers = Vec::with_capacity(count - 1);
    let mut total_weights = 0usize;
    let mut total_biases = 0usize;
    for pair in sizes.windows(2) {
        let (li, lo) = (pair[0], pair[1]);
        let padded_out = pad_lane(lo);
        layers.push(FlatLayer {
            in_dim: li,
            out_dim: lo,
            padded_out,
            weight_offset: total_weights,
            bias_offset: total_biases,
        });
        total_weights = total_weights
            .checked_add(padded_out.checked_mul(li).ok_or(FlatMlpError::Truncated)?)
            .ok_or(FlatMlpError::Truncated)?;
        total_biases = total_biases.checked_add(padded_out).ok_or(FlatMlpError::Truncated)?;
    }

    let elem_bytes = if is_f16 { 2usize } else { 4usize };

    // Pre-validate remaining payload length before allocating weight/bias arenas.
    let mut required_floats = 0usize;
    for layer in &layers {
        let w_n = layer.out_dim.checked_mul(layer.in_dim).ok_or(FlatMlpError::Truncated)?;
        required_floats = required_floats
            .checked_add(w_n)
            .and_then(|x| x.checked_add(layer.out_dim))
            .ok_or(FlatMlpError::Truncated)?;
    }
    let required_bytes = required_floats.checked_mul(elem_bytes).ok_or(FlatMlpError::Truncated)?;
    if cur.remaining() < required_bytes {
        return Err(FlatMlpError::Truncated);
    }

    let mut weights = vec![0.0f32; total_weights];
    let mut biases = vec![0.0f32; total_biases];

    for layer in &layers {
        let row_bytes = layer.in_dim.checked_mul(elem_bytes).ok_or(FlatMlpError::Truncated)?;
        for r in 0..layer.out_dim {
            let raw = cur.take(row_bytes)?;
            let tile = r / LANE;
            let lane = r % LANE;
            let tile_base = layer.weight_offset + tile * layer.in_dim * LANE;
            if is_f16 {
                for (k, c) in raw.chunks_exact(2).enumerate() {
                    let x = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                    if !x.is_finite() {
                        return Err(FlatMlpError::NonFiniteFloat);
                    }
                    weights[tile_base + k * LANE + lane] = x;
                }
            } else {
                for (k, c) in raw.chunks_exact(4).enumerate() {
                    let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if !x.is_finite() {
                        return Err(FlatMlpError::NonFiniteFloat);
                    }
                    weights[tile_base + k * LANE + lane] = x;
                }
            }
        }
        let b_bytes = layer.out_dim.checked_mul(elem_bytes).ok_or(FlatMlpError::Truncated)?;
        let b_raw = cur.take(b_bytes)?;
        let b_dst = &mut biases[layer.bias_offset..layer.bias_offset + layer.out_dim];
        if is_f16 {
            for (dst_slot, c) in b_dst.iter_mut().zip(b_raw.chunks_exact(2)) {
                let x = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                if !x.is_finite() {
                    return Err(FlatMlpError::NonFiniteFloat);
                }
                *dst_slot = x;
            }
        } else {
            for (dst_slot, c) in b_dst.iter_mut().zip(b_raw.chunks_exact(4)) {
                let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if !x.is_finite() {
                    return Err(FlatMlpError::NonFiniteFloat);
                }
                *dst_slot = x;
            }
        }
    }

    let adapters = if has_adapters {
        let rank = cur.take_u32()? as usize;
        let style_dim = cur.take_u32()? as usize;
        if rank != STYLE_RANK || style_dim != StyleVector::DIM {
            return Err(FlatMlpError::InvalidAdapterSchema);
        }
        let hidden_count = layers.len().saturating_sub(1);
        let mut list = Vec::with_capacity(hidden_count);
        for layer in &layers[..hidden_count] {
            let proj_flat = cur.take_payload_vec(STYLE_RANK * StyleVector::DIM, is_f16)?;
            let mut proj_in = [[0.0f32; StyleVector::DIM]; STYLE_RANK];
            for r in 0..STYLE_RANK {
                proj_in[r]
                    .copy_from_slice(&proj_flat[r * StyleVector::DIM..(r + 1) * StyleVector::DIM]);
            }
            let gamma_basis = cur.take_payload_vec(STYLE_RANK * layer.out_dim, is_f16)?;
            let beta_basis = cur.take_payload_vec(STYLE_RANK * layer.out_dim, is_f16)?;
            let ad = StyleAdapter::new(layer.out_dim, proj_in, gamma_basis, beta_basis)
                .ok_or(FlatMlpError::InvalidAdapterSchema)?;
            list.push(ad);
        }
        Some(list)
    } else {
        None
    };

    let adapter_sig = adapters.as_deref().map_or(0, adapter_signature);
    Ok(FlatMlp { sizes, layers, mean, scale, weights, biases, adapters, adapter_sig, sources })
}

#[inline]
pub(crate) fn normalize_phase_pair(sin_raw: f32, cos_raw: f32) -> (f32, f32) {
    if !sin_raw.is_finite() || !cos_raw.is_finite() {
        return (0.0, 1.0);
    }
    let norm = sin_raw.hypot(cos_raw);
    if !norm.is_finite() || norm <= 1e-6 {
        (0.0, 1.0)
    } else {
        (sin_raw / norm, cos_raw / norm)
    }
}

#[inline]
pub(crate) fn stable_sigmoid(x: f32) -> f32 {
    if x.is_nan() {
        return 0.5;
    }
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

const MAX_JSON_DEPTH: usize = 64;

struct JsonValidator<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonValidator<'a> {
    #[inline]
    fn new(s: &'a str) -> Self {
        Self { bytes: s.as_bytes(), pos: 0 }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn bump(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        Some(b)
    }

    #[inline]
    fn consume_byte(&mut self, expected: u8) -> bool {
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    #[inline]
    fn consume_bytes(&mut self, expected: &[u8]) -> bool {
        if self.bytes[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            true
        } else {
            false
        }
    }

    /// RFC 8259 Section 2 whitespace strictly: space, tab, LF, CR.
    #[inline]
    fn skip_ws(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.peek() {
            self.pos += 1;
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, ()> {
        let mut val = 0u16;
        for _ in 0..4 {
            let b = self.bump().ok_or(())?;
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(()),
            };
            val = (val << 4) | digit;
        }
        Ok(val)
    }

    fn parse_string_with(&mut self, mut on_byte: impl FnMut(u8)) -> Result<(), ()> {
        if !self.consume_byte(b'"') {
            return Err(());
        }
        while let Some(b) = self.bump() {
            match b {
                b'"' => return Ok(()),
                b'\\' => {
                    let esc = self.bump().ok_or(())?;
                    match esc {
                        b'"' => on_byte(b'"'),
                        b'\\' => on_byte(b'\\'),
                        b'/' => on_byte(b'/'),
                        b'b' => on_byte(0x08),
                        b'f' => on_byte(0x0C),
                        b'n' => on_byte(b'\n'),
                        b'r' => on_byte(b'\r'),
                        b't' => on_byte(b'\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let scalar = if (0xD800..=0xDBFF).contains(&code) {
                                if !self.consume_bytes(b"\\u") {
                                    return Err(());
                                }
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(());
                                }
                                0x1_0000
                                    + ((((code - 0xD800) as u32) << 10) | ((low - 0xDC00) as u32))
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(());
                            } else {
                                code as u32
                            };
                            let ch = char::from_u32(scalar).ok_or(())?;
                            let mut utf8 = [0u8; 4];
                            for &eb in ch.encode_utf8(&mut utf8).as_bytes() {
                                on_byte(eb);
                            }
                        }
                        _ => return Err(()),
                    }
                }
                0x00..=0x1F => return Err(()),
                _ => on_byte(b),
            }
        }
        Err(())
    }

    fn parse_string_matches(&mut self, target: &[u8]) -> Result<bool, ()> {
        let mut matched = true;
        let mut idx = 0usize;
        self.parse_string_with(|b| {
            if matched {
                if idx < target.len() && target[idx] == b {
                    idx += 1;
                } else {
                    matched = false;
                }
            }
        })?;
        Ok(matched && idx == target.len())
    }

    fn parse_number(&mut self) -> Result<(), ()> {
        self.consume_byte(b'-');
        match self.bump().ok_or(())? {
            b'0' => {}
            b'1'..=b'9' => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(()),
        }
        if self.consume_byte(b'.') {
            if !matches!(self.bump(), Some(b'0'..=b'9')) {
                return Err(());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.bump(), Some(b'0'..=b'9')) {
                return Err(());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok(())
    }

    /// Validates a JSON value and returns `true` iff it is the boolean literal `true`.
    fn parse_value(&mut self, depth: usize) -> Result<bool, ()> {
        match self.peek().ok_or(())? {
            b'{' => {
                if depth >= MAX_JSON_DEPTH {
                    return Err(());
                }
                self.pos += 1;
                self.skip_ws();
                if self.consume_byte(b'}') {
                    return Ok(false);
                }
                loop {
                    self.parse_string_with(|_| {})?;
                    self.skip_ws();
                    if !self.consume_byte(b':') {
                        return Err(());
                    }
                    self.skip_ws();
                    let _ = self.parse_value(depth + 1)?;
                    self.skip_ws();
                    if self.consume_byte(b',') {
                        self.skip_ws();
                        continue;
                    }
                    if self.consume_byte(b'}') {
                        return Ok(false);
                    }
                    return Err(());
                }
            }
            b'[' => {
                if depth >= MAX_JSON_DEPTH {
                    return Err(());
                }
                self.pos += 1;
                self.skip_ws();
                if self.consume_byte(b']') {
                    return Ok(false);
                }
                loop {
                    let _ = self.parse_value(depth + 1)?;
                    self.skip_ws();
                    if self.consume_byte(b',') {
                        self.skip_ws();
                        continue;
                    }
                    if self.consume_byte(b']') {
                        return Ok(false);
                    }
                    return Err(());
                }
            }
            b'"' => {
                self.parse_string_with(|_| {})?;
                Ok(false)
            }
            b't' if self.consume_bytes(b"true") => Ok(true),
            b'f' if self.consume_bytes(b"false") => Ok(false),
            b'n' if self.consume_bytes(b"null") => Ok(false),
            b'-' | b'0'..=b'9' => {
                self.parse_number()?;
                Ok(false)
            }
            _ => Err(()),
        }
    }

    fn parse_root_phase_contact_aux(&mut self) -> Result<bool, ()> {
        self.skip_ws();
        if !self.consume_byte(b'{') {
            return Err(());
        }
        self.skip_ws();
        let mut phase_contact_aux = false;
        if !self.consume_byte(b'}') {
            loop {
                let is_target = self.parse_string_matches(b"phase_contact_aux")?;
                self.skip_ws();
                if !self.consume_byte(b':') {
                    return Err(());
                }
                self.skip_ws();
                let is_true_bool = self.parse_value(1)?;
                if is_target {
                    phase_contact_aux = is_true_bool;
                }
                self.skip_ws();
                if self.consume_byte(b',') {
                    self.skip_ws();
                    continue;
                }
                if self.consume_byte(b'}') {
                    break;
                }
                return Err(());
            }
        }
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(());
        }
        Ok(phase_contact_aux)
    }
}

/// Strictly validates RFC 8259 JSON with bounded recursion depth and returns
/// `true` iff the top-level object's final `"phase_contact_aux"` value
/// (last-value-wins, including JSON-escaped keys) is boolean `true`.
pub(crate) fn metadata_has_phase_contact_aux_true(meta: &str) -> bool {
    JsonValidator::new(meta).parse_root_phase_contact_aux().unwrap_or(false)
}

// ---------------------------------------------------------------------------
// Auto-vectorizable pure-safe SIMD microkernels (zero `unsafe`)
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn style_to_bits(style: &StyleVector) -> [u32; StyleVector::DIM] {
    let a = style.as_array();
    core::array::from_fn(|i| {
        let v = a[i];
        if v == 0.0 { 0u32 } else { v.to_bits() }
    })
}

#[inline]
fn fnv1a_byte(h: u64, byte: u8) -> u64 {
    (h ^ (byte as u64)).wrapping_mul(0x0000_0100_0000_01b3)
}

#[inline]
fn fnv1a_u32(mut h: u64, word: u32) -> u64 {
    for byte in word.to_le_bytes() {
        h = fnv1a_byte(h, byte);
    }
    h
}

#[inline]
fn fnv1a_f32(h: u64, value: f32) -> u64 {
    let bits = if value == 0.0 { 0u32 } else { value.to_bits() };
    fnv1a_u32(h, bits)
}

/// Deterministic full-content FNV-1a 64-bit hash over all adapter parameters
/// (`proj_in`, `gamma_basis`, `beta_basis`).
///
/// Computed once on [`FlatMlp`] construction or adapter mutation so hot-path
/// [`StyleCache`] validation is a single `u64 == u64` compare.
pub(crate) fn adapter_signature(adapters: &[StyleAdapter]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h = fnv1a_u32(h, adapters.len() as u32);
    for ad in adapters {
        h = fnv1a_u32(h, ad.out_dim as u32);
        for row in &ad.proj_in {
            for &v in row {
                h = fnv1a_f32(h, v);
            }
        }
        for &v in &ad.gamma_basis {
            h = fnv1a_f32(h, v);
        }
        for &v in &ad.beta_basis {
            h = fnv1a_f32(h, v);
        }
    }
    h
}

/// 2-tile (16-row) × 4-k-accumulator safe SIMD FMA matrix-vector core.
///
/// Pairs adjacent 8-row weight tiles `(t, t+1)` per pass over `x` (16 output
/// rows × 4 k-accumulators = 16 NEON `v`-registers), halving `x` loads and
/// saturating 4-wide FMA pipes while keeping bit-exact parity with 1-tile
/// 4-way accumulation (including on odd trailing tiles).
#[inline(always)]
fn matvec_tiled8_with_epilogue<F>(
    weights: &[f32],
    biases: &[f32],
    x: &[f32],
    in_dim: usize,
    padded_out: usize,
    dst: &mut [f32],
    mut epilogue: F,
) where
    F: FnMut(usize, [f32; 8]) -> [f32; 8],
{
    let n_tiles = padded_out / LANE;
    let tile_stride = in_dim * LANE;
    let (x4, x_rem) = x[..in_dim].as_chunks::<4>();
    let n4 = x4.len();
    let rem_base = n4 * 4;
    let (b_tiles, _) = biases[..padded_out].as_chunks::<8>();
    let (d_tiles, _) = dst[..padded_out].as_chunks_mut::<8>();
    let tiles = n_tiles.min(b_tiles.len()).min(d_tiles.len());

    let mut t = 0usize;
    while t + 1 < tiles {
        let mut a0 = b_tiles[t];
        let mut a1 = [0.0f32; 8];
        let mut a2 = [0.0f32; 8];
        let mut a3 = [0.0f32; 8];
        let mut c0 = b_tiles[t + 1];
        let mut c1 = [0.0f32; 8];
        let mut c2 = [0.0f32; 8];
        let mut c3 = [0.0f32; 8];

        let (tw0, _) = weights[t * tile_stride..(t + 1) * tile_stride].as_chunks::<8>();
        let (tw1, _) = weights[(t + 1) * tile_stride..(t + 2) * tile_stride].as_chunks::<8>();
        let (tw0_4, _) = tw0.as_chunks::<4>();
        let (tw1_4, _) = tw1.as_chunks::<4>();
        let n = n4.min(tw0_4.len()).min(tw1_4.len());

        for i in 0..n {
            let [x0, x1, x2, x3] = x4[i];
            let [u0, u1, u2, u3] = tw0_4[i];
            let [v0, v1, v2, v3] = tw1_4[i];
            for j in 0..8 {
                a0[j] = u0[j].mul_add(x0, a0[j]);
                a1[j] = u1[j].mul_add(x1, a1[j]);
                a2[j] = u2[j].mul_add(x2, a2[j]);
                a3[j] = u3[j].mul_add(x3, a3[j]);
                c0[j] = v0[j].mul_add(x0, c0[j]);
                c1[j] = v1[j].mul_add(x1, c1[j]);
                c2[j] = v2[j].mul_add(x2, c2[j]);
                c3[j] = v3[j].mul_add(x3, c3[j]);
            }
        }

        let rem_n = x_rem
            .len()
            .min(tw0.len().saturating_sub(rem_base))
            .min(tw1.len().saturating_sub(rem_base));
        for s in 0..rem_n {
            let xk = x_rem[s];
            let u = tw0[rem_base + s];
            let v = tw1[rem_base + s];
            for j in 0..8 {
                a0[j] = u[j].mul_add(xk, a0[j]);
                c0[j] = v[j].mul_add(xk, c0[j]);
            }
        }

        let mut pre0 = [0.0f32; 8];
        let mut pre1 = [0.0f32; 8];
        for j in 0..8 {
            pre0[j] = (a0[j] + a1[j]) + (a2[j] + a3[j]);
            pre1[j] = (c0[j] + c1[j]) + (c2[j] + c3[j]);
        }
        d_tiles[t] = epilogue(t, pre0);
        d_tiles[t + 1] = epilogue(t + 1, pre1);
        t += 2;
    }

    if t < tiles {
        let mut a0 = b_tiles[t];
        let mut a1 = [0.0f32; 8];
        let mut a2 = [0.0f32; 8];
        let mut a3 = [0.0f32; 8];

        let (tw, _) = weights[t * tile_stride..(t + 1) * tile_stride].as_chunks::<8>();
        let (tw4, _) = tw.as_chunks::<4>();
        let n = n4.min(tw4.len());

        for i in 0..n {
            let [x0, x1, x2, x3] = x4[i];
            let [w0, w1, w2, w3] = tw4[i];
            for j in 0..8 {
                a0[j] = w0[j].mul_add(x0, a0[j]);
                a1[j] = w1[j].mul_add(x1, a1[j]);
                a2[j] = w2[j].mul_add(x2, a2[j]);
                a3[j] = w3[j].mul_add(x3, a3[j]);
            }
        }

        let rem_n = x_rem.len().min(tw.len().saturating_sub(rem_base));
        for s in 0..rem_n {
            let xk = x_rem[s];
            let wk = tw[rem_base + s];
            for j in 0..8 {
                a0[j] = wk[j].mul_add(xk, a0[j]);
            }
        }

        let mut pre = [0.0f32; 8];
        for j in 0..8 {
            pre[j] = (a0[j] + a1[j]) + (a2[j] + a3[j]);
        }
        d_tiles[t] = epilogue(t, pre);
    }
}

/// 2-tile (16-row) × 4-k-accumulator safe SIMD FMA matrix-vector kernel
/// `dst = W * x + b`.
#[inline]
pub(crate) fn matvec_tiled8(
    weights: &[f32],
    biases: &[f32],
    x: &[f32],
    in_dim: usize,
    padded_out: usize,
    dst: &mut [f32],
) {
    matvec_tiled8_with_epilogue(weights, biases, x, in_dim, padded_out, dst, |_, pre| pre);
}

/// Fused 2-tile (16-row) matvec + `fast_silu` in registers (zero intermediate store/reload).
#[inline]
fn matvec_tiled8_silu(
    weights: &[f32],
    biases: &[f32],
    x: &[f32],
    in_dim: usize,
    padded_out: usize,
    dst: &mut [f32],
) {
    matvec_tiled8_with_epilogue(weights, biases, x, in_dim, padded_out, dst, |_, pre| {
        core::array::from_fn(|j| fast_silu(pre[j]))
    });
}

/// Fused 2-tile (16-row) matvec + cached FiLM `(gamma, beta)` + `fast_silu` in registers.
#[inline]
#[allow(clippy::too_many_arguments)]
fn matvec_tiled8_film_silu(
    weights: &[f32],
    biases: &[f32],
    x: &[f32],
    in_dim: usize,
    padded_out: usize,
    gamma: &[f32],
    beta: &[f32],
    dst: &mut [f32],
) {
    let (g_tiles, _) = gamma[..padded_out].as_chunks::<8>();
    let (bt_tiles, _) = beta[..padded_out].as_chunks::<8>();
    let safe_out = (g_tiles.len().min(bt_tiles.len())) * LANE;
    matvec_tiled8_with_epilogue(
        weights,
        biases,
        x,
        in_dim,
        padded_out.min(safe_out),
        dst,
        |t, pre| {
            let gt = g_tiles[t];
            let bt = bt_tiles[t];
            core::array::from_fn(|j| fast_silu(pre[j].mul_add(gt[j], bt[j])))
        },
    );
}

/// 4×16 register-blocked safe FMA matrix-matrix core for 16-wide crowd evaluation.
///
/// Splits each 8-row weight tile `[tile][k][0..8]` into two 4-row sub-tiles
/// (`0..4` then `4..8`), holding 4 × 16 = 64 floats (16 NEON accumulators) live
/// in registers with zero spills while reading each weight tile once from L2.
#[inline(always)]
fn matvec_batch16_tiled4_with_epilogue<F>(
    weights: &[f32],
    biases: &[f32],
    src: &[[f32; 16]],
    in_dim: usize,
    padded_out: usize,
    dst: &mut [[f32; 16]],
    mut epilogue: F,
) where
    F: FnMut(usize, [f32; 16]) -> [f32; 16],
{
    let n_tiles = padded_out / LANE;
    let tile_stride = in_dim * LANE;
    let (b_tiles, _) = biases[..padded_out].as_chunks::<8>();
    let (d_tiles, _) = dst[..padded_out].as_chunks_mut::<8>();
    let tiles = n_tiles.min(b_tiles.len()).min(d_tiles.len());

    for t in 0..tiles {
        let bt = b_tiles[t];
        let (tw, _) = weights[t * tile_stride..(t + 1) * tile_stride].as_chunks::<8>();
        let n = in_dim.min(src.len()).min(tw.len());
        let row_base = t * LANE;

        // Lower 4 rows of the 8-row weight tile (16 NEON accumulators).
        let mut a0 = [bt[0]; 16];
        let mut a1 = [bt[1]; 16];
        let mut a2 = [bt[2]; 16];
        let mut a3 = [bt[3]; 16];
        for k in 0..n {
            let xk = src[k];
            let w = tw[k];
            let (w0, w1, w2, w3) = (w[0], w[1], w[2], w[3]);
            for lane in 0..16 {
                let x = xk[lane];
                a0[lane] = w0.mul_add(x, a0[lane]);
                a1[lane] = w1.mul_add(x, a1[lane]);
                a2[lane] = w2.mul_add(x, a2[lane]);
                a3[lane] = w3.mul_add(x, a3[lane]);
            }
        }

        // Upper 4 rows (hits `tw` directly in L1d).
        let mut a4 = [bt[4]; 16];
        let mut a5 = [bt[5]; 16];
        let mut a6 = [bt[6]; 16];
        let mut a7 = [bt[7]; 16];
        for k in 0..n {
            let xk = src[k];
            let w = tw[k];
            let (w4, w5, w6, w7) = (w[4], w[5], w[6], w[7]);
            for lane in 0..16 {
                let x = xk[lane];
                a4[lane] = w4.mul_add(x, a4[lane]);
                a5[lane] = w5.mul_add(x, a5[lane]);
                a6[lane] = w6.mul_add(x, a6[lane]);
                a7[lane] = w7.mul_add(x, a7[lane]);
            }
        }

        d_tiles[t] = [
            epilogue(row_base, a0),
            epilogue(row_base + 1, a1),
            epilogue(row_base + 2, a2),
            epilogue(row_base + 3, a3),
            epilogue(row_base + 4, a4),
            epilogue(row_base + 5, a5),
            epilogue(row_base + 6, a6),
            epilogue(row_base + 7, a7),
        ];
    }
}

#[inline]
fn matvec_batch16_tiled4(
    weights: &[f32],
    biases: &[f32],
    src: &[[f32; 16]],
    in_dim: usize,
    padded_out: usize,
    dst: &mut [[f32; 16]],
) {
    matvec_batch16_tiled4_with_epilogue(weights, biases, src, in_dim, padded_out, dst, |_, row| row);
}

#[inline]
fn matvec_batch16_tiled4_silu(
    weights: &[f32],
    biases: &[f32],
    src: &[[f32; 16]],
    in_dim: usize,
    padded_out: usize,
    dst: &mut [[f32; 16]],
) {
    matvec_batch16_tiled4_with_epilogue(weights, biases, src, in_dim, padded_out, dst, |_, row| {
        core::array::from_fn(|l| fast_silu(row[l]))
    });
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn matvec_batch16_tiled4_film_silu(
    weights: &[f32],
    biases: &[f32],
    src: &[[f32; 16]],
    in_dim: usize,
    padded_out: usize,
    gamma: &[f32],
    beta: &[f32],
    dst: &mut [[f32; 16]],
) {
    let safe_out = padded_out.min(gamma.len()).min(beta.len()) & !(LANE - 1);
    matvec_batch16_tiled4_with_epilogue(
        weights,
        biases,
        src,
        in_dim,
        safe_out,
        dst,
        |row_idx, row| {
            let g = gamma[row_idx];
            let b = beta[row_idx];
            core::array::from_fn(|l| fast_silu(row[l].mul_add(g, b)))
        },
    );
}

/// 8×8 register-blocked safe FMA matrix-matrix microkernel for batched-8
/// evaluation: `dst[r][0..8] = b[r] + sum_k W[r, k] * src[k][0..8]`.
///
/// Each 8-row tile computes 8 output rows × 8 samples (16 NEON accumulators)
/// per sequential `k` sweep: 2 `ldp` loads feed 16 indexed `fmla.4s` ops with
/// zero spills, zero shuffles, and zero horizontal reductions.
#[inline]
fn matvec_batch8_tiled8(
    weights: &[f32],
    biases: &[f32],
    src: &[[f32; 8]],
    in_dim: usize,
    padded_out: usize,
    dst: &mut [[f32; 8]],
) {
    let n_tiles = padded_out / LANE;
    let tile_stride = in_dim * LANE;
    let (b_tiles, _) = biases[..padded_out].as_chunks::<8>();
    let (d_tiles, _) = dst[..padded_out].as_chunks_mut::<8>();
    let tiles = n_tiles.min(b_tiles.len()).min(d_tiles.len());

    for t in 0..tiles {
        let bt = b_tiles[t];
        let mut acc0 = [bt[0]; 8];
        let mut acc1 = [bt[1]; 8];
        let mut acc2 = [bt[2]; 8];
        let mut acc3 = [bt[3]; 8];
        let mut acc4 = [bt[4]; 8];
        let mut acc5 = [bt[5]; 8];
        let mut acc6 = [bt[6]; 8];
        let mut acc7 = [bt[7]; 8];

        let (tw, _) = weights[t * tile_stride..(t + 1) * tile_stride].as_chunks::<8>();
        let n = in_dim.min(src.len()).min(tw.len());
        for k in 0..n {
            let xk = src[k];
            let w = tw[k];
            let (w0, w1, w2, w3) = (w[0], w[1], w[2], w[3]);
            let (w4, w5, w6, w7) = (w[4], w[5], w[6], w[7]);
            for lane in 0..8 {
                acc0[lane] = w0.mul_add(xk[lane], acc0[lane]);
            }
            for lane in 0..8 {
                acc1[lane] = w1.mul_add(xk[lane], acc1[lane]);
            }
            for lane in 0..8 {
                acc2[lane] = w2.mul_add(xk[lane], acc2[lane]);
            }
            for lane in 0..8 {
                acc3[lane] = w3.mul_add(xk[lane], acc3[lane]);
            }
            for lane in 0..8 {
                acc4[lane] = w4.mul_add(xk[lane], acc4[lane]);
            }
            for lane in 0..8 {
                acc5[lane] = w5.mul_add(xk[lane], acc5[lane]);
            }
            for lane in 0..8 {
                acc6[lane] = w6.mul_add(xk[lane], acc6[lane]);
            }
            for lane in 0..8 {
                acc7[lane] = w7.mul_add(xk[lane], acc7[lane]);
            }
        }

        d_tiles[t] = [acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow_engine::style_cond;
    use crate::instinct::{IN, OUT, bend};

    fn synthetic_instinct(hidden: usize) -> Instinct {
        let sizes = vec![IN, hidden, hidden, OUT];
        let mut seed = 0x5EED_1234u32;
        let mut next = || -> f32 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        };
        let layers = sizes
            .windows(2)
            .map(|w| {
                let fan_in = w[0] as f32;
                let gain = (2.0 / fan_in).sqrt();
                let weights = (0..w[0] * w[1]).map(|_| next() * gain).collect();
                let biases = (0..w[1]).map(|_| next() * 0.1).collect();
                (weights, biases)
            })
            .collect();
        let mut mean = [0.0f32; IN];
        let mut scale = [1.0f32; IN];
        for i in 0..IN {
            mean[i] = next() * 0.25;
            scale[i] = 0.75 + 0.5 * next().abs();
        }
        Instinct { mean, scale, sizes, layers, sources: "synthetic-test\n".into() }
    }

    #[test]
    fn fast_silu_max_error_under_2e_4_on_minus8_to_8() {
        let mut max_err = 0.0f32;
        let mut worst_x = 0.0f32;
        let steps = 160_000;
        for i in 0..=steps {
            let x = -8.0 + 16.0 * (i as f32) / (steps as f32);
            let exact = bend(x).0;
            let approx = fast_silu(x);
            let err = (approx - exact).abs();
            if err > max_err {
                max_err = err;
                worst_x = x;
            }
        }
        assert!(
            max_err < 2e-4,
            "fast_silu max error {max_err:.3e} at x={worst_x} exceeded 2e-4"
        );

        // Safe saturation outside [-8, 8].
        assert_eq!(fast_silu(0.0), 0.0);
        assert!((fast_silu(50.0) - 50.0).abs() < 1e-5);
        assert!(fast_silu(-50.0).abs() < 1e-5);
        assert!(fast_silu(1000.0).is_finite());
        assert!(fast_silu(-1000.0).is_finite());
    }

    #[test]
    fn from_instinct_matches_legacy_answer_within_1e_3() {
        let legacy = synthetic_instinct(128);
        let flat = FlatMlp::try_from_instinct(&legacy).expect("valid");
        let mut scratch = MlpScratch::new();
        let mut out = [0.0f32; OUT];

        let mut max_err = 0.0f32;
        for sample in 0..64 {
            let mut x = [0.0f32; IN];
            for (k, slot) in x.iter_mut().enumerate() {
                *slot = ((sample * 13 + k * 7) as f32 * 0.17).sin() * 1.4;
            }
            let expected = legacy.answer(&x);
            flat.eval_into(&x, &mut scratch, &mut out);
            for (a, b) in expected.iter().zip(&out) {
                max_err = max_err.max((a - b).abs());
            }
        }
        assert!(max_err < 1e-3, "FlatMlp vs Instinct max error {max_err:.3e} >= 1e-3");
    }

    #[test]
    fn fpinst03_round_trip_and_corrupt_rejection() {
        // Round-trip with adapters.
        let legacy = synthetic_instinct(64);
        let with_ad = FlatMlp::try_from_instinct(&legacy).expect("valid").with_prior_adapters(0.11);
        let bytes = with_ad.to_bytes();
        let decoded = FlatMlp::from_bytes(&bytes).expect("valid FPINST03 with adapters");
        assert_eq!(with_ad, decoded);

        // Round-trip without adapters.
        let no_ad = FlatMlp::try_from_instinct(&legacy).expect("valid").without_adapters();
        let bytes_no_ad = no_ad.to_bytes();
        let decoded_no_ad = FlatMlp::from_bytes(&bytes_no_ad).expect("valid FPINST03 no adapters");
        assert_eq!(no_ad, decoded_no_ad);

        // Truncated at every prefix boundary must error cleanly without panicking.
        for cut in [0, 4, 8, 12, 16, 24, 48, bytes.len() / 2, bytes.len() - 1] {
            assert!(
                FlatMlp::from_bytes(&bytes[..cut]).is_err(),
                "expected error for truncation at {cut}"
            );
        }

        // Trailing garbage rejected.
        let mut trailing = bytes.clone();
        trailing.push(0xAA);
        assert_eq!(FlatMlp::from_bytes(&trailing), Err(FlatMlpError::TrailingBytes(1)));

        // Bad magic rejected.
        let mut bad_magic = bytes.clone();
        bad_magic[7] = b'1';
        assert_eq!(FlatMlp::from_bytes(&bad_magic), Err(FlatMlpError::BadMagic));

        // Bad version rejected.
        let mut bad_ver = bytes.clone();
        bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert_eq!(FlatMlp::from_bytes(&bad_ver), Err(FlatMlpError::UnsupportedVersion(99)));

        // Unknown flags rejected.
        let mut bad_flags = bytes.clone();
        bad_flags[12..16].copy_from_slice(&0x80u32.to_le_bytes());
        assert_eq!(FlatMlp::from_bytes(&bad_flags), Err(FlatMlpError::UnsupportedFlags(0x80)));

        // Huge bogus dimension rejected with zero OOM or panic.
        let mut huge_dims = FPINST03_MAGIC.to_vec();
        huge_dims.extend_from_slice(&FPINST03_VERSION.to_le_bytes());
        huge_dims.extend_from_slice(&0u32.to_le_bytes());
        huge_dims.extend_from_slice(&3u32.to_le_bytes());
        huge_dims.extend_from_slice(&u32::MAX.to_le_bytes());
        huge_dims.extend_from_slice(&u32::MAX.to_le_bytes());
        huge_dims.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(FlatMlp::from_bytes(&huge_dims), Err(FlatMlpError::InvalidDimension(_))));

        // NaN injected into float payload rejected.
        let mut nan_buf = bytes_no_ad.clone();
        let last_f32 = nan_buf.len() - 4;
        nan_buf[last_f32..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(FlatMlp::from_bytes(&nan_buf), Err(FlatMlpError::NonFiniteFloat));
    }

    #[test]
    fn identity_film_matches_unconditioned_and_nonzero_style_modulates_smoothly() {
        let legacy = synthetic_instinct(64);
        let id_mlp = FlatMlp::try_from_instinct(&legacy).expect("valid");
        let mut scratch = MlpScratch::new();
        let mut out_plain = [0.0f32; OUT];
        let mut out_film_id = [0.0f32; OUT];
        let x: [f32; IN] = core::array::from_fn(|i| (i as f32 * 0.37).cos());

        id_mlp.eval_into(&x, &mut scratch, &mut out_plain);
        id_mlp.eval_conditioned_into(&x, &style_cond::enraged(), &mut scratch, &mut out_film_id);
        assert_eq!(out_plain, out_film_id, "identity FiLM must match unconditioned bit-for-bit");

        // With biomechanical prior adapters, distinct styles produce smooth, distinct outputs.
        let styled_mlp = id_mlp.with_prior_adapters(0.15);
        let mut out_neu = [0.0f32; OUT];
        let mut out_fat = [0.0f32; OUT];
        let mut out_mid = [0.0f32; OUT];
        let mut out_sup = [0.0f32; OUT];

        styled_mlp.eval_conditioned_into(&x, &style_cond::neutral(), &mut scratch, &mut out_neu);
        assert_eq!(out_plain, out_neu, "neutral style must remain identical to unconditioned");

        styled_mlp.eval_conditioned_into(&x, &style_cond::fatigued(), &mut scratch, &mut out_fat);
        styled_mlp.eval_conditioned_into(
            &x,
            &style_cond::fatigued().lerp(style_cond::superhero(), 0.5),
            &mut scratch,
            &mut out_mid,
        );
        styled_mlp.eval_conditioned_into(&x, &style_cond::superhero(), &mut scratch, &mut out_sup);

        let dist_end: f32 = out_fat
            .iter()
            .zip(&out_sup)
            .map(|(a, b)| (a - b).abs())
            .sum();
        let dist_half: f32 = out_fat
            .iter()
            .zip(&out_mid)
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(dist_end > 1.0, "styles should distinctly modulate output, dist={dist_end}");
        assert!(
            dist_half > 0.1 && dist_half < dist_end,
            "lerped style should transition smoothly: half={dist_half}, full={dist_end}"
        );
    }

    #[test]
    fn batch8_matches_single_eval_within_1e_5() {
        let legacy = synthetic_instinct(128);
        let mlp = FlatMlp::try_from_instinct(&legacy).expect("valid").with_prior_adapters(0.12);

        let inputs_owned: [[f32; IN]; 8] = core::array::from_fn(|lane| {
            core::array::from_fn(|k| ((lane * 19 + k * 11) as f32 * 0.23).sin() * 1.3)
        });
        let input_refs: [&[f32]; 8] = core::array::from_fn(|i| &inputs_owned[i][..]);

        // Unconditioned batch8 vs single.
        let mut bscratch = MlpBatch8Scratch::new();
        let mut scratch = MlpScratch::new();
        let mut b_outs = [[0.0f32; OUT]; 8];
        {
            let [o0, o1, o2, o3, o4, o5, o6, o7] = &mut b_outs;
            let mut refs: [&mut [f32]; 8] = [o0, o1, o2, o3, o4, o5, o6, o7];
            mlp.eval_batch8_into(&input_refs, &mut bscratch, &mut refs);
        }
        let mut max_err_plain = 0.0f32;
        let mut single_out = [0.0f32; OUT];
        for lane in 0..8 {
            mlp.eval_into(&inputs_owned[lane], &mut scratch, &mut single_out);
            for (a, b) in single_out.iter().zip(&b_outs[lane]) {
                max_err_plain = max_err_plain.max((a - b).abs());
            }
        }
        assert!(
            max_err_plain < 1e-5,
            "batch8 unconditioned max err {max_err_plain:.3e} >= 1e-5"
        );

        // Conditioned batch8 vs single with 8 distinct style presets.
        let styles = [
            style_cond::neutral(),
            style_cond::fatigued(),
            style_cond::terrified(),
            style_cond::confident(),
            style_cond::enraged(),
            style_cond::injured_left(),
            style_cond::injured_right(),
            style_cond::superhero(),
        ];
        {
            let [o0, o1, o2, o3, o4, o5, o6, o7] = &mut b_outs;
            let mut refs: [&mut [f32]; 8] = [o0, o1, o2, o3, o4, o5, o6, o7];
            mlp.eval_batch8_conditioned_into(&input_refs, &styles, &mut bscratch, &mut refs);
        }
        let mut max_err_film = 0.0f32;
        for lane in 0..8 {
            mlp.eval_conditioned_into(
                &inputs_owned[lane],
                &styles[lane],
                &mut scratch,
                &mut single_out,
            );
            for (a, b) in single_out.iter().zip(&b_outs[lane]) {
                max_err_film = max_err_film.max((a - b).abs());
            }
        }
        assert!(
            max_err_film < 1e-5,
            "batch8 conditioned max err {max_err_film:.3e} >= 1e-5"
        );
    }

    #[test]
    fn style_cache_hits_on_repeat_and_invalidates_immediately_on_change() {
        let legacy = synthetic_instinct(128);
        let mlp_a = FlatMlp::try_from_instinct(&legacy).expect("valid").with_prior_adapters(0.14);
        let mlp_b = FlatMlp::try_from_instinct(&legacy).expect("valid").with_prior_adapters(0.28);
        let x: [f32; IN] = core::array::from_fn(|k| ((k * 13) as f32 * 0.21).sin());

        let mut scratch = MlpScratch::new();
        let mut out1 = [0.0f32; OUT];
        let mut out2 = [0.0f32; OUT];
        let mut out3 = [0.0f32; OUT];
        let mut out_fresh = [0.0f32; OUT];

        let style_a = style_cond::superhero();
        // First eval populates cache (1 miss, 0 hits).
        mlp_a.eval_conditioned_into(&x, &style_a, &mut scratch, &mut out1);
        assert_eq!(scratch.style_cache.misses(), 1);
        assert_eq!(scratch.style_cache.hits(), 0);

        // Repeated evals with identical StyleVector hit cache with bit-identical output.
        for _ in 0..5 {
            mlp_a.eval_conditioned_into(&x, &style_a, &mut scratch, &mut out2);
            assert_eq!(out1, out2);
        }
        assert_eq!(scratch.style_cache.misses(), 1);
        assert_eq!(scratch.style_cache.hits(), 5);

        // Tiny single-field change invalidates immediately and matches a fresh scratch bit-for-bit.
        let mut style_b = style_a;
        style_b.fatigue += 0.002;
        mlp_a.eval_conditioned_into(&x, &style_b, &mut scratch, &mut out3);
        assert_eq!(scratch.style_cache.misses(), 2);
        assert_eq!(scratch.style_cache.hits(), 5);
        assert_ne!(out1, out3, "changed StyleVector must produce updated output immediately");

        let mut fresh_scratch = MlpScratch::new();
        mlp_a.eval_conditioned_into(&x, &style_b, &mut fresh_scratch, &mut out_fresh);
        assert_eq!(out3, out_fresh, "invalidated cache output must match cold eval bit-for-bit");

        // Reusing the same scratch on a different FlatMlp with the same StyleVector also invalidates!
        let mut out_b = [0.0f32; OUT];
        let mut out_b_fresh = [0.0f32; OUT];
        mlp_b.eval_conditioned_into(&x, &style_b, &mut scratch, &mut out_b);
        assert_eq!(scratch.style_cache.misses(), 3);
        let mut fresh_b = MlpScratch::new();
        mlp_b.eval_conditioned_into(&x, &style_b, &mut fresh_b, &mut out_b_fresh);
        assert_eq!(out_b, out_b_fresh, "cross-model scratch reuse must never return stale FiLM");
        assert_ne!(out_b, out3, "different adapter weights must yield distinct output");
    }

    #[test]
    fn style_cache_invalidates_on_deep_gamma_basis_mutation() {
        let legacy = synthetic_instinct(128);
        let mut mlp = FlatMlp::try_from_instinct(&legacy).expect("valid").with_prior_adapters(0.14);
        let x: [f32; IN] = core::array::from_fn(|k| ((k * 17) as f32 * 0.19).cos());
        // Include lateral asymmetry so all 4 latent style axes (including row 3 tail) are active.
        let style = style_cond::superhero().lerp(style_cond::injured_left(), 0.5);

        let mut scratch = MlpScratch::new();
        let mut before = [0.0f32; OUT];
        let mut repeated = [0.0f32; OUT];
        let mut after_mut = [0.0f32; OUT];
        let mut cold_after = [0.0f32; OUT];

        mlp.eval_conditioned_into(&x, &style, &mut scratch, &mut before);
        mlp.eval_conditioned_into(&x, &style, &mut scratch, &mut repeated);
        assert_eq!(before, repeated);
        assert_eq!(scratch.style_cache.misses(), 1);
        assert_eq!(scratch.style_cache.hits(), 1);

        let sig_before = mlp.adapter_sig();
        // Mutate a deep element near the tail of the last hidden layer's gamma_basis;
        // `mutate_adapters` refreshes adapter_sig automatically so stale FiLM is unrepresentable.
        mlp.mutate_adapters(|adapters| {
            let last_ad = adapters.last_mut().expect("hidden adapter present");
            let deep_idx = last_ad.gamma_basis.len() - 7;
            last_ad.gamma_basis[deep_idx] += 0.35;
        })
        .expect("adapters present");
        let sig_after = mlp.adapter_sig();
        assert_ne!(sig_before, sig_after, "deep gamma_basis mutation must change FNV-1a signature");

        // Same scratch, same style, same Vec pointer/len — only adapter_sig changed.
        mlp.eval_conditioned_into(&x, &style, &mut scratch, &mut after_mut);
        assert_eq!(scratch.style_cache.misses(), 2, "cache must immediately invalidate on deep edit");
        assert_eq!(scratch.style_cache.hits(), 1);
        assert_ne!(before, after_mut, "mutated deep gamma_basis must alter output");

        let mut fresh = MlpScratch::new();
        mlp.eval_conditioned_into(&x, &style, &mut fresh, &mut cold_after);
        assert_eq!(after_mut, cold_after, "invalidated cache must match cold eval bit-for-bit");

        // Also verify with_adapters recomputes signature for deep beta_basis and proj_in edits.
        let mut cloned_ads = mlp.adapters().expect("adapters").to_vec();
        let mid_beta = cloned_ads[0].beta_basis.len() / 2;
        cloned_ads[0].beta_basis[mid_beta] += 0.25;
        let mlp_beta = mlp.clone().with_adapters(cloned_ads).expect("valid adapters");
        assert_ne!(sig_after, mlp_beta.adapter_sig(), "deep beta_basis mutation must alter signature");

        let mut proj_ads = mlp_beta.adapters().expect("adapters").to_vec();
        proj_ads[0].proj_in[STYLE_RANK - 1][StyleVector::DIM - 1] += 0.125;
        let mlp_proj = mlp_beta.clone().with_adapters(proj_ads).expect("valid adapters");
        assert_ne!(
            mlp_beta.adapter_sig(),
            mlp_proj.adapter_sig(),
            "deep proj_in mutation must alter signature"
        );
    }

    fn build_synthetic_fpinst04(
        sizes: &[usize],
        pose_out: usize,
        aux_out: usize,
        tile_pad_out: usize,
        flags: u32,
        meta_json: &str,
        row_stats: Option<(&[Vec<f32>], &[Vec<f32>])>,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(FPINST04_MAGIC);
        buf.extend_from_slice(&FPINST04_VERSION.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&(sizes.len() as u32).to_le_bytes());
        for &s in sizes {
            buf.extend_from_slice(&(s as u32).to_le_bytes());
        }
        buf.extend_from_slice(&(pose_out as u32).to_le_bytes());
        buf.extend_from_slice(&(aux_out as u32).to_le_bytes());
        buf.extend_from_slice(&(tile_pad_out as u32).to_le_bytes());

        let sources = "synthetic-fpinst04\n";
        buf.extend_from_slice(&(sources.len() as u32).to_le_bytes());
        buf.extend_from_slice(sources.as_bytes());
        buf.extend_from_slice(&(meta_json.len() as u32).to_le_bytes());
        buf.extend_from_slice(meta_json.as_bytes());

        let in_dim = sizes[0];
        for _ in 0..in_dim {
            buf.extend_from_slice(&0.0f32.to_le_bytes());
        }
        for _ in 0..in_dim {
            buf.extend_from_slice(&1.0f32.to_le_bytes());
        }
        for pair in sizes.windows(2) {
            let (li, lo) = (pair[0], pair[1]);
            for _ in 0..(lo * li) {
                buf.extend_from_slice(&0.01f32.to_le_bytes());
            }
            for _ in 0..lo {
                buf.extend_from_slice(&0.02f32.to_le_bytes());
            }
        }
        if (flags & FLAG_HAS_ADAPTERS) != 0 {
            buf.extend_from_slice(&(STYLE_RANK as u32).to_le_bytes());
            buf.extend_from_slice(&(StyleVector::DIM as u32).to_le_bytes());
            for &h in &sizes[1..sizes.len() - 1] {
                for _ in 0..(STYLE_RANK * StyleVector::DIM) {
                    buf.extend_from_slice(&0.05f32.to_le_bytes());
                }
                for _ in 0..(STYLE_RANK * h) {
                    buf.extend_from_slice(&0.03f32.to_le_bytes());
                }
                for _ in 0..(STYLE_RANK * h) {
                    buf.extend_from_slice(&(-0.02f32).to_le_bytes());
                }
            }
        }
        if let Some((scales, clips)) = row_stats {
            buf.extend_from_slice(&(scales.len() as u32).to_le_bytes());
            for (sc, cl) in scales.iter().zip(clips) {
                buf.extend_from_slice(&(sc.len() as u32).to_le_bytes());
                for &v in sc {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                for &v in cl {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        buf
    }

    #[test]
    fn fpinst04_validation_rejects_malformed_inputs() {
        let sizes = [FPINST04_IN, 16, FPINST04_FUSED_OUT];
        let meta = r#"{"phase_contact_aux":true}"#;
        let sc = vec![vec![0.01f32; 16], vec![0.02f32; FPINST04_FUSED_OUT]];
        let cl = vec![vec![0.5f32; 16], vec![0.6f32; FPINST04_FUSED_OUT]];
        let flags_all = FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX | FLAG_HAS_ROW_I8_STATS;
        let valid = build_synthetic_fpinst04(
            &sizes,
            FPINST04_POSE_OUT,
            FPINST04_AUX_OUT,
            144,
            flags_all,
            meta,
            Some((&sc, &cl)),
        );
        let parsed = Fpinst04Model::from_bytes(&valid).expect("valid synthetic FPINST04");
        assert_eq!(parsed.tile_pad_out, 144);
        assert_eq!(parsed.row_i8_scales, sc);
        assert_eq!(parsed.row_i8_clips, cl);
        assert_eq!(parsed.metadata_json, meta);

        // Truncation at representative boundaries.
        for cut in [0, 4, 8, 12, 16, 24, 48, valid.len() / 2, valid.len() - 1] {
            assert!(
                Fpinst04Model::from_bytes(&valid[..cut]).is_err(),
                "expected truncation error at {cut}"
            );
        }

        // Bad magic & version.
        let mut bad_magic = valid.clone();
        bad_magic[7] = b'3';
        assert_eq!(Fpinst04Model::from_bytes(&bad_magic), Err(FlatMlpError::BadMagic));

        let mut bad_ver = valid.clone();
        bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(Fpinst04Model::from_bytes(&bad_ver), Err(FlatMlpError::UnsupportedVersion(2)));

        // Unknown flags.
        let mut unknown_flags = valid.clone();
        unknown_flags[12..16].copy_from_slice(&(flags_all | (1 << 5)).to_le_bytes());
        assert_eq!(
            Fpinst04Model::from_bytes(&unknown_flags),
            Err(FlatMlpError::UnsupportedFlags(flags_all | (1 << 5)))
        );

        // Missing FLAG_PHASE_CONTACT_AUX.
        let missing_aux = build_synthetic_fpinst04(
            &sizes,
            FPINST04_POSE_OUT,
            FPINST04_AUX_OUT,
            144,
            FLAG_HAS_ADAPTERS,
            meta,
            None,
        );
        assert_eq!(
            Fpinst04Model::from_bytes(&missing_aux),
            Err(FlatMlpError::MissingPhaseContactFlag)
        );

        // Invalid input/output dimensions and head contract.
        let bad_in = build_synthetic_fpinst04(
            &[17, 16, FPINST04_FUSED_OUT],
            FPINST04_POSE_OUT,
            FPINST04_AUX_OUT,
            144,
            FLAG_PHASE_CONTACT_AUX,
            meta,
            None,
        );
        assert_eq!(Fpinst04Model::from_bytes(&bad_in), Err(FlatMlpError::InvalidDimension(17)));

        let bad_out = build_synthetic_fpinst04(
            &[FPINST04_IN, 16, FPINST04_POSE_OUT],
            FPINST04_POSE_OUT,
            FPINST04_AUX_OUT,
            144,
            FLAG_PHASE_CONTACT_AUX,
            meta,
            None,
        );
        assert_eq!(
            Fpinst04Model::from_bytes(&bad_out),
            Err(FlatMlpError::InvalidDimension(FPINST04_POSE_OUT))
        );

        let bad_head = build_synthetic_fpinst04(
            &sizes,
            130,
            6,
            144,
            FLAG_PHASE_CONTACT_AUX,
            meta,
            None,
        );
        assert_eq!(
            Fpinst04Model::from_bytes(&bad_head),
            Err(FlatMlpError::InvalidHeadContract { pose_out: 130, aux_out: 6 })
        );

        // Invalid tile_pad_out (< 136 or not % 16 == 0).
        for bad_pad in [128, 136, 140, 150] {
            let buf = build_synthetic_fpinst04(
                &sizes,
                FPINST04_POSE_OUT,
                FPINST04_AUX_OUT,
                bad_pad,
                FLAG_PHASE_CONTACT_AUX,
                meta,
                None,
            );
            assert_eq!(
                Fpinst04Model::from_bytes(&buf),
                Err(FlatMlpError::InvalidTilePadOut(bad_pad))
            );
        }

        // Invalid metadata (false, missing, spoofed nested string, RFC 8259 violations).
        let deep_array_in_obj = format!(
            r#"{{"phase_contact_aux":true,"a":{}{}}}"#,
            "[".repeat(200),
            "]".repeat(200)
        );
        let deep_obj_in_obj = format!(
            r#"{{"phase_contact_aux":true,"a":{}{}}}"#,
            r#"{"x":"#.repeat(200),
            "}".repeat(200)
        );
        let deep_bare_array = format!("{}{}", "[".repeat(200), "]".repeat(200));
        for bad_meta in [
            r#"{"phase_contact_aux":false}"#,
            r#"{"other":true}"#,
            r#"{"note":"\"phase_contact_aux\":true"}"#,
            r#"{"phase_contact_aux":"true"}"#,
            // G1 required negative cases:
            r#"{"phase_contact_aux":true,"phase_contact_aux":false}"#,
            r#"{"phase_contact_aux":true,"\u0070hase_contact_aux":false}"#,
            r#"{"\u0070hase_contact_aux":true,"phase_contact_aux":false}"#,
            r#"{"phase_contact_aux":true,"phase_contact_aux":1}"#,
            r#"{"note":"phase_contact_aux":true}"#,
            r#"{"phase_contact_aux":true,}"#,
            r#"{"phase_contact_aux":true, garbage}"#,
            r#"{"phase_contact_aux":true}{"phase_contact_aux":false}"#,
            r#"{"a":{}},{"phase_contact_aux":true}"#,
            r#"{"a":1}]{"phase_contact_aux":true}"#,
            "{\"a\":1,\"phase_contact_aux\":\x0ctrue}",
            // Strict RFC 8259 edge cases:
            r#"{"phase_contact_aux":true,"n":01}"#,
            r#"{"phase_contact_aux":true,"n":1.}"#,
            r#"{"phase_contact_aux":true,"n":1e}"#,
            r#"{"phase_contact_aux":true,"n":+1}"#,
            "{\"phase_contact_aux\":true,\"s\":\"bad\x01ctrl\"}",
            r#"{"phase_contact_aux":true,"s":"\uD800"}"#,
            r#"{"phase_contact_aux":true,"s":"\uDC00"}"#,
            r#"{"nested":{"phase_contact_aux":true}}"#,
            deep_array_in_obj.as_str(),
            deep_obj_in_obj.as_str(),
            deep_bare_array.as_str(),
        ] {
            let buf = build_synthetic_fpinst04(
                &sizes,
                FPINST04_POSE_OUT,
                FPINST04_AUX_OUT,
                144,
                FLAG_PHASE_CONTACT_AUX,
                bad_meta,
                None,
            );
            assert_eq!(
                Fpinst04Model::from_bytes(&buf),
                Err(FlatMlpError::InvalidMetadata),
                "metadata {bad_meta:?} must be rejected"
            );
        }

        // Valid RFC 8259 metadata edge cases (last-value-wins, escaped key, whitespace, surrogate pair).
        for good_meta in [
            " \t\n\r{\"phase_contact_aux\"\t:\r\ntrue}\n ",
            r#"{"phase_contact_aux":false,"phase_contact_aux":true}"#,
            r#"{"\u0070hase_contact_aux":true}"#,
            r#"{"phase_contact_aux":true,"nested":{"phase_contact_aux":false},"emoji":"\uD83D\uDE00"}"#,
            r#"{"phase_contact_aux":true,"nums":[0,-0,1.5e-3,-42E+2,null,false]}"#,
        ] {
            let buf = build_synthetic_fpinst04(
                &sizes,
                FPINST04_POSE_OUT,
                FPINST04_AUX_OUT,
                144,
                FLAG_PHASE_CONTACT_AUX,
                good_meta,
                None,
            );
            assert!(
                Fpinst04Model::from_bytes(&buf).is_ok(),
                "valid RFC 8259 metadata {good_meta:?} must be accepted"
            );
        }

        // G2: u32::MAX dimension rejected safely with no wrap/panic.
        let mut huge_dim_buf = FPINST04_MAGIC.to_vec();
        huge_dim_buf.extend_from_slice(&FPINST04_VERSION.to_le_bytes());
        huge_dim_buf.extend_from_slice(&FLAG_PHASE_CONTACT_AUX.to_le_bytes());
        huge_dim_buf.extend_from_slice(&3u32.to_le_bytes());
        huge_dim_buf.extend_from_slice(&u32::MAX.to_le_bytes());
        huge_dim_buf.extend_from_slice(&16u32.to_le_bytes());
        huge_dim_buf.extend_from_slice(&(FPINST04_FUSED_OUT as u32).to_le_bytes());
        assert_eq!(
            Fpinst04Model::from_bytes(&huge_dim_buf),
            Err(FlatMlpError::InvalidDimension(u32::MAX as usize))
        );

        // G3: n_layers out of bounds (1 and 17).
        for bad_n_layers in [1u32, 17u32] {
            let mut buf = FPINST04_MAGIC.to_vec();
            buf.extend_from_slice(&FPINST04_VERSION.to_le_bytes());
            buf.extend_from_slice(&FLAG_PHASE_CONTACT_AUX.to_le_bytes());
            buf.extend_from_slice(&bad_n_layers.to_le_bytes());
            assert_eq!(
                Fpinst04Model::from_bytes(&buf),
                Err(FlatMlpError::InvalidLayerCount(bad_n_layers as usize))
            );
        }

        // G3: hidden_cache > STYLE_CACHE_CAP ([18, 512, 512, 512, 136] => 1536 > 1024).
        let mut over_cache = FPINST04_MAGIC.to_vec();
        over_cache.extend_from_slice(&FPINST04_VERSION.to_le_bytes());
        over_cache.extend_from_slice(&FLAG_PHASE_CONTACT_AUX.to_le_bytes());
        over_cache.extend_from_slice(&5u32.to_le_bytes());
        for d in [FPINST04_IN, 512, 512, 512, FPINST04_FUSED_OUT] {
            over_cache.extend_from_slice(&(d as u32).to_le_bytes());
        }
        assert_eq!(
            Fpinst04Model::from_bytes(&over_cache),
            Err(FlatMlpError::InvalidDimension(1536))
        );

        // G3: InvalidSourcesLength & InvalidMetadataLength.
        let mut header_base = FPINST04_MAGIC.to_vec();
        header_base.extend_from_slice(&FPINST04_VERSION.to_le_bytes());
        header_base.extend_from_slice(&FLAG_PHASE_CONTACT_AUX.to_le_bytes());
        header_base.extend_from_slice(&(sizes.len() as u32).to_le_bytes());
        for &s in &sizes {
            header_base.extend_from_slice(&(s as u32).to_le_bytes());
        }
        header_base.extend_from_slice(&(FPINST04_POSE_OUT as u32).to_le_bytes());
        header_base.extend_from_slice(&(FPINST04_AUX_OUT as u32).to_le_bytes());
        header_base.extend_from_slice(&144u32.to_le_bytes());

        let mut bad_src_len = header_base.clone();
        bad_src_len.extend_from_slice(&((MAX_SOURCES_BYTES + 1) as u32).to_le_bytes());
        assert_eq!(
            Fpinst04Model::from_bytes(&bad_src_len),
            Err(FlatMlpError::InvalidSourcesLength(MAX_SOURCES_BYTES + 1))
        );

        let mut bad_meta_len = header_base.clone();
        bad_meta_len.extend_from_slice(&0u32.to_le_bytes());
        bad_meta_len.extend_from_slice(&((MAX_METADATA_BYTES + 1) as u32).to_le_bytes());
        assert_eq!(
            Fpinst04Model::from_bytes(&bad_meta_len),
            Err(FlatMlpError::InvalidMetadataLength(MAX_METADATA_BYTES + 1))
        );

        // G3: InvalidUtf8 in sources and metadata_json.
        let mut bad_src_utf8 = header_base.clone();
        bad_src_utf8.extend_from_slice(&2u32.to_le_bytes());
        bad_src_utf8.extend_from_slice(&[0xFF, 0xFE]);
        assert_eq!(Fpinst04Model::from_bytes(&bad_src_utf8), Err(FlatMlpError::InvalidUtf8));

        let mut bad_meta_utf8 = header_base;
        bad_meta_utf8.extend_from_slice(&1u32.to_le_bytes());
        bad_meta_utf8.push(b'x');
        bad_meta_utf8.extend_from_slice(&2u32.to_le_bytes());
        bad_meta_utf8.extend_from_slice(&[0xFF, 0xFE]);
        assert_eq!(Fpinst04Model::from_bytes(&bad_meta_utf8), Err(FlatMlpError::InvalidUtf8));

        // Trailing bytes rejected.
        let mut trailing = valid.clone();
        trailing.push(0x55);
        assert_eq!(Fpinst04Model::from_bytes(&trailing), Err(FlatMlpError::TrailingBytes(1)));

        // Non-finite float rejected (NaN, +Inf, -Inf in last row_i8_clip).
        for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut nf_buf = valid.clone();
            let last_f32 = nf_buf.len() - 4;
            nf_buf[last_f32..].copy_from_slice(&non_finite.to_le_bytes());
            assert_eq!(Fpinst04Model::from_bytes(&nf_buf), Err(FlatMlpError::NonFiniteFloat));
        }

        // Non-positive row_i8_stats rejected (0.0, -0.0, negative).
        for bad_scale in [0.0f32, -0.0f32] {
            let mut bad_sc = sc.clone();
            bad_sc[0][0] = bad_scale;
            let buf = build_synthetic_fpinst04(
                &sizes,
                FPINST04_POSE_OUT,
                FPINST04_AUX_OUT,
                144,
                flags_all,
                meta,
                Some((&bad_sc, &cl)),
            );
            assert_eq!(Fpinst04Model::from_bytes(&buf), Err(FlatMlpError::InvalidRowI8Stats));
        }

        let mut neg_cl = cl.clone();
        neg_cl[1][3] = -0.1;
        let neg_buf = build_synthetic_fpinst04(
            &sizes,
            FPINST04_POSE_OUT,
            FPINST04_AUX_OUT,
            144,
            flags_all,
            meta,
            Some((&sc, &neg_cl)),
        );
        assert_eq!(Fpinst04Model::from_bytes(&neg_buf), Err(FlatMlpError::InvalidRowI8Stats));

        // G3: num_stat_layers mismatch and stat_out mismatch.
        let short_sc = vec![sc[0].clone()];
        let short_cl = vec![cl[0].clone()];
        let bad_num_stats = build_synthetic_fpinst04(
            &sizes,
            FPINST04_POSE_OUT,
            FPINST04_AUX_OUT,
            144,
            flags_all,
            meta,
            Some((&short_sc, &short_cl)),
        );
        assert_eq!(
            Fpinst04Model::from_bytes(&bad_num_stats),
            Err(FlatMlpError::InvalidRowI8Stats)
        );

        let mut bad_out_sc = sc.clone();
        let mut bad_out_cl = cl.clone();
        bad_out_sc[0].push(0.01);
        bad_out_cl[0].push(0.5);
        let bad_stat_out = build_synthetic_fpinst04(
            &sizes,
            FPINST04_POSE_OUT,
            FPINST04_AUX_OUT,
            144,
            flags_all,
            meta,
            Some((&bad_out_sc, &bad_out_cl)),
        );
        assert_eq!(
            Fpinst04Model::from_bytes(&bad_stat_out),
            Err(FlatMlpError::InvalidRowI8Stats)
        );

        // G3: InvalidAdapterSchema (wrong STYLE_RANK and wrong StyleVector::DIM).
        let with_ad_only = build_synthetic_fpinst04(
            &sizes,
            FPINST04_POSE_OUT,
            FPINST04_AUX_OUT,
            144,
            FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX,
            meta,
            None,
        );
        let adapter_bytes = 8 + (STYLE_RANK * StyleVector::DIM + 2 * STYLE_RANK * 16) * 4;
        let ad_header_off = with_ad_only.len() - adapter_bytes;
        let mut bad_rank = with_ad_only.clone();
        bad_rank[ad_header_off..ad_header_off + 4]
            .copy_from_slice(&((STYLE_RANK + 1) as u32).to_le_bytes());
        assert_eq!(Fpinst04Model::from_bytes(&bad_rank), Err(FlatMlpError::InvalidAdapterSchema));

        let mut bad_style_dim = with_ad_only;
        bad_style_dim[ad_header_off + 4..ad_header_off + 8]
            .copy_from_slice(&((StyleVector::DIM + 1) as u32).to_le_bytes());
        assert_eq!(
            Fpinst04Model::from_bytes(&bad_style_dim),
            Err(FlatMlpError::InvalidAdapterSchema)
        );

        // Without optional adapters or row_i8_stats loads cleanly with empty stats.
        let minimal = build_synthetic_fpinst04(
            &sizes,
            FPINST04_POSE_OUT,
            FPINST04_AUX_OUT,
            144,
            FLAG_PHASE_CONTACT_AUX,
            meta,
            None,
        );
        let min_model = Fpinst04Model::from_bytes(&minimal).expect("minimal FPINST04");
        assert!(!min_model.mlp().has_adapters());
        assert!(min_model.row_i8_scales.is_empty());
        assert!(min_model.row_i8_clips.is_empty());
    }

    #[test]
    fn fpinst04_phase_normalization_and_extreme_sigmoid_stability() {
        assert_eq!(normalize_phase_pair(0.0, 0.0), (0.0, 1.0));
        assert_eq!(normalize_phase_pair(1e-8, -1e-8), (0.0, 1.0));
        assert_eq!(normalize_phase_pair(f32::NAN, 1.0), (0.0, 1.0));
        let (s, c) = normalize_phase_pair(3.0, 4.0);
        assert!((s - 0.6).abs() < 1e-6 && (c - 0.8).abs() < 1e-6);

        assert_eq!(stable_sigmoid(1000.0), 1.0);
        assert_eq!(stable_sigmoid(-1000.0), 0.0);
        assert_eq!(stable_sigmoid(f32::INFINITY), 1.0);
        assert_eq!(stable_sigmoid(f32::NEG_INFINITY), 0.0);
        assert!((stable_sigmoid(0.0) - 0.5).abs() < 1e-7);
        assert!(!stable_sigmoid(f32::NAN).is_nan());

        // End-to-end eval_pose_and_aux check with extreme logits and zero phase.
        let mut model = Fpinst04Model::from_bytes(&build_synthetic_fpinst04(
            &[FPINST04_IN, 16, FPINST04_FUSED_OUT],
            FPINST04_POSE_OUT,
            FPINST04_AUX_OUT,
            144,
            FLAG_PHASE_CONTACT_AUX,
            r#"{"phase_contact_aux":true}"#,
            None,
        ))
        .expect("valid");
        model.mlp.weights.fill(0.0);
        let out_layer = model.mlp.layers.last().expect("output layer");
        let b_off = out_layer.bias_offset;
        model.mlp.biases[b_off..b_off + FPINST04_POSE_OUT].fill(0.25);
        model.mlp.biases[b_off + FPINST04_POSE_OUT] = 0.0;
        model.mlp.biases[b_off + FPINST04_POSE_OUT + 1] = 0.0;
        model.mlp.biases[b_off + FPINST04_POSE_OUT + 2] = 1000.0;
        model.mlp.biases[b_off + FPINST04_POSE_OUT + 3] = -1000.0;

        let mut scratch = MlpScratch::new();
        let (pose, aux) = model.eval_pose_and_aux(&[0.0; FPINST04_IN], &style_cond::neutral(), &mut scratch);
        assert!(pose.iter().all(|&v| (v - 0.25).abs() < 1e-6));
        assert_eq!(aux.sin_phase, 0.0);
        assert_eq!(aux.cos_phase, 1.0);
        assert_eq!(aux.left_foot_contact, 1.0);
        assert_eq!(aux.right_foot_contact, 0.0);
    }

    #[test]
    fn fpinst04_cross_language_python_pack_matches_reference() {
        use std::process::Command;

        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../scripts/train_instinct_phase_contact_student.py");
        assert!(script.exists(), "missing trainer script at {}", script.display());

        let py_code = r#"
import importlib.util, json, math, sys
spec = importlib.util.spec_from_file_location("pc", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
sys.modules["pc"] = mod
spec.loader.exec_module(mod)

sizes = [int(x) for x in sys.argv[3].split(",")]
seed = 0x13572468 + len(sizes) * 17 + sum(sizes)
def rng():
    global seed
    seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
    return ((seed >> 8) / float(1 << 24)) * 2.0 - 1.0

mean = [round(rng() * 0.2, 4) for _ in range(18)]
scale = [round(0.7 + abs(rng()) * 0.5, 4) for _ in range(18)]
layers = []
row_stats = []
for li, lo in zip(sizes[:-1], sizes[1:]):
    gain = math.sqrt(2.0 / li)
    w = [[rng() * gain for _ in range(li)] for _ in range(lo)]
    b = [rng() * 0.1 for _ in range(lo)]
    layers.append((w, b))
    sc, cl, _ = mod.compute_row_i8_stats(w, clip_pct=0.995)
    row_stats.append((sc, cl))

adapters = []
for h in sizes[1:-1]:
    p = [[rng() * 0.25 for _ in range(12)] for _ in range(4)]
    g = [[rng() * 0.12 for _ in range(h)] for _ in range(4)]
    bb = [[rng() * 0.08 for _ in range(h)] for _ in range(4)]
    adapters.append((p, g, bb))

blob = mod.pack_fpinst04(
    sizes=sizes,
    mean=mean,
    scale=scale,
    layers=layers,
    adapters=adapters,
    sources="cross-lang-test\n",
    metadata=mod.build_fpinst04_metadata(clip_pct=0.995),
    row_i8_stats=row_stats,
)

# Reference FiLM-conditioned forward pass matching Rust StyleAdapter + SiLU.
inp = [math.sin(k * 0.31 + 0.1) for k in range(18)]
style = [0.2, 0.35, 0.5, 0.15, 0.4, 0.25, 0.6, 0.1, 0.3, 0.2, 0.45, 0.15]

def silu(x):
    return x / (1.0 + math.exp(-max(-60.0, min(60.0, x))))

def sigmoid(x):
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)

cur = [(x - m) * s for x, m, s in zip(inp, mean, scale)]
for l_idx, (w, b) in enumerate(layers):
    out = [sum(w[r][k] * cur[k] for k in range(len(cur))) + b[r] for r in range(len(b))]
    if l_idx < len(layers) - 1:
        p, g, bb = adapters[l_idx]
        z = [sum(p[rk][d] * style[d] for d in range(12)) for rk in range(4)]
        mod_out = []
        for r, val in enumerate(out):
            gamma = 1.0 + sum(z[rk] * g[rk][r] for rk in range(4))
            beta = sum(z[rk] * bb[rk][r] for rk in range(4))
            mod_out.append(silu(val * gamma + beta))
        cur = mod_out
    else:
        cur = out

pose = cur[:132]
sr, cr = cur[132], cur[133]
norm = math.hypot(sr, cr)
sp, cp = (0.0, 1.0) if norm <= 1e-6 else (sr / norm, cr / norm)
lc = sigmoid(cur[134])
rc = sigmoid(cur[135])

out_path = sys.argv[2]
with open(out_path, "wb") as f:
    f.write(blob)

print(json.dumps({
    "input": inp,
    "style": style,
    "pose": pose,
    "sin_phase": sp,
    "cos_phase": cp,
    "left_foot_contact": lc,
    "right_foot_contact": rc,
    "row_scales_l0": row_stats[0][0],
    "row_clips_last": row_stats[-1][1],
    "bytes": len(blob),
}))
"#;

        // Minimal JSON array/field extraction for stdlib-only reference verification.
        let extract_f32_array = |json_str: &str, key: &str| -> Vec<f32> {
            let needle = format!("\"{key}\": [");
            let start = json_str.find(&needle).unwrap_or_else(|| {
                let compact = format!("\"{key}\":[");
                json_str.find(&compact).expect("key present") + compact.len()
            });
            let rest = &json_str[start..];
            let rest = rest.strip_prefix(&needle).unwrap_or(rest);
            let end = rest.find(']').expect("closing bracket");
            rest[..end]
                .split(',')
                .map(|s| s.trim().parse::<f32>().expect("float"))
                .collect()
        };
        let extract_f32 = |json_str: &str, key: &str| -> f32 {
            let needle = format!("\"{key}\": ");
            let start = json_str.find(&needle).expect("scalar key") + needle.len();
            let end = json_str[start..]
                .find([',', '}'])
                .map(|i| start + i)
                .unwrap_or(json_str.len());
            json_str[start..end].trim().parse::<f32>().expect("scalar float")
        };

        for (case_idx, sizes) in [
            vec![18usize, 24, 16, 136],
            vec![18usize, 21, 13, 136],
            vec![18usize, 136],
        ]
        .into_iter()
        .enumerate()
        {
            let sizes_arg = sizes.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(",");
            let tmp_bin = std::env::temp_dir().join(format!(
                "fpinst04_xlang_{}_{}_{}.bin",
                std::process::id(),
                line!(),
                case_idx
            ));
            let output = Command::new("python3")
                .arg("-B")
                .arg("-c")
                .arg(py_code)
                .arg(&script)
                .arg(&tmp_bin)
                .arg(&sizes_arg)
                .output()
                .expect("run python3 -B with pack_fpinst04");
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success(),
                "python3 failed for {sizes_arg}:\nstdout={stdout}\nstderr={stderr}"
            );

            let blob = std::fs::read(&tmp_bin).expect("read python-packed FPINST04");
            let _ = std::fs::remove_file(&tmp_bin);

            let model = Fpinst04Model::from_bytes(&blob)
                .unwrap_or_else(|e| panic!("Rust must parse Python FPINST04 {sizes_arg}: {e}"));
            let expected_layers = sizes.len() - 1;
            assert_eq!(model.mlp().sizes, sizes);
            assert!(model.mlp().has_adapters());
            assert_eq!(model.tile_pad_out, 144);
            assert_eq!(model.row_i8_scales.len(), expected_layers);
            assert_eq!(model.row_i8_clips.len(), expected_layers);
            assert_eq!(model.row_i8_scales[0].len(), sizes[1]);
            assert_eq!(model.row_i8_clips[expected_layers - 1].len(), 136);
            assert!(model.metadata_json.contains("\"phase_contact_aux\":true"));

            let inp_vec = extract_f32_array(&stdout, "input");
            let style_vec = extract_f32_array(&stdout, "style");
            let ref_pose = extract_f32_array(&stdout, "pose");
            let ref_sp = extract_f32(&stdout, "sin_phase");
            let ref_cp = extract_f32(&stdout, "cos_phase");
            let ref_lc = extract_f32(&stdout, "left_foot_contact");
            let ref_rc = extract_f32(&stdout, "right_foot_contact");
            let ref_scales_l0 = extract_f32_array(&stdout, "row_scales_l0");
            let ref_clips_last = extract_f32_array(&stdout, "row_clips_last");

            let inp: [f32; FPINST04_IN] = inp_vec.try_into().expect("18 inputs");
            let style_arr: [f32; StyleVector::DIM] = style_vec.try_into().expect("12 style dims");
            let style = StyleVector::from_array(style_arr);

            let mut scratch = MlpScratch::new();
            let (pose, aux) = model.eval_pose_and_aux(&inp, &style, &mut scratch);

            let mut max_pose_err = 0.0f32;
            for (a, b) in pose.iter().zip(&ref_pose) {
                max_pose_err = max_pose_err.max((a - b).abs());
            }
            assert!(
                max_pose_err < 5e-4,
                "cross-lang pose max err for {sizes_arg}: {max_pose_err:.3e} >= 5e-4"
            );
            assert!(
                (aux.sin_phase - ref_sp).abs() < 5e-4,
                "sin_phase mismatch for {sizes_arg}: {} vs {}",
                aux.sin_phase,
                ref_sp
            );
            assert!(
                (aux.cos_phase - ref_cp).abs() < 5e-4,
                "cos_phase mismatch for {sizes_arg}: {} vs {}",
                aux.cos_phase,
                ref_cp
            );
            assert!(
                (aux.left_foot_contact - ref_lc).abs() < 5e-4,
                "left_foot_contact mismatch for {sizes_arg}: {} vs {}",
                aux.left_foot_contact,
                ref_lc
            );
            assert!(
                (aux.right_foot_contact - ref_rc).abs() < 5e-4,
                "right_foot_contact mismatch for {sizes_arg}: {} vs {}",
                aux.right_foot_contact,
                ref_rc
            );
            let unit_norm = aux.sin_phase.hypot(aux.cos_phase);
            assert!(
                (unit_norm - 1.0).abs() < 1e-5,
                "phase not unit norm for {sizes_arg}: {unit_norm}"
            );

            for (a, b) in model.row_i8_scales[0].iter().zip(&ref_scales_l0) {
                assert!((a - b).abs() < 1e-6);
            }
            for (a, b) in model.row_i8_clips[expected_layers - 1].iter().zip(&ref_clips_last) {
                assert!((a - b).abs() < 1e-6);
            }
        }
    }

    fn f32_to_f16_bits_test(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;
        if exp == 255 {
            if mant == 0 {
                return sign | 0x7C00;
            }
            return sign | 0x7E00;
        }
        let unbiased = exp - 127;
        if unbiased > 15 {
            return sign | 0x7C00;
        }
        if unbiased < -24 {
            return sign;
        }
        if unbiased < -14 {
            let full = mant | 0x0080_0000;
            let shift = (-14 - unbiased + 13) as u32;
            let rounded = (full + (1u32 << (shift - 1))) >> shift;
            return sign | (rounded as u16);
        }
        let h_exp = ((unbiased + 15) as u16) << 10;
        let h_mant = ((mant + 0x0000_1000) >> 13) as u16;
        sign | h_exp.wrapping_add(h_mant)
    }

    fn build_synthetic_fpinst(
        schema: FpinstSchema,
        sizes: &[usize],
        flags: u32,
        meta_json: &str,
        row_stats: Option<(&[Vec<f32>], &[Vec<f32>])>,
    ) -> Vec<u8> {
        let is_f16 = schema.is_f16();
        let mut buf = Vec::new();
        buf.extend_from_slice(schema.magic());
        buf.extend_from_slice(&FPINST04_VERSION.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&(sizes.len() as u32).to_le_bytes());
        for &s in sizes {
            buf.extend_from_slice(&(s as u32).to_le_bytes());
        }
        buf.extend_from_slice(&(FPINST04_POSE_OUT as u32).to_le_bytes());
        buf.extend_from_slice(&(FPINST04_AUX_OUT as u32).to_le_bytes());
        buf.extend_from_slice(&144u32.to_le_bytes());

        let sources = "synthetic-fpinst\n";
        buf.extend_from_slice(&(sources.len() as u32).to_le_bytes());
        buf.extend_from_slice(sources.as_bytes());
        buf.extend_from_slice(&(meta_json.len() as u32).to_le_bytes());
        buf.extend_from_slice(meta_json.as_bytes());

        let push_payload = |out: &mut Vec<u8>, v: f32| {
            if is_f16 {
                out.extend_from_slice(&f32_to_f16_bits_test(v).to_le_bytes());
            } else {
                out.extend_from_slice(&v.to_le_bytes());
            }
        };

        let in_dim = sizes[0];
        for i in 0..in_dim {
            buf.extend_from_slice(&(0.01f32 * (i as f32 - 3.0)).to_le_bytes());
        }
        for i in 0..in_dim {
            buf.extend_from_slice(&(1.0f32 + 0.005 * i as f32).to_le_bytes());
        }

        let mut seed = 0xCAFE_BABEu32;
        let mut next = || -> f32 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        };

        for pair in sizes.windows(2) {
            let (li, lo) = (pair[0], pair[1]);
            let gain = (2.0 / li as f32).sqrt() * 0.25;
            for _ in 0..(lo * li) {
                push_payload(&mut buf, next() * gain);
            }
            for _ in 0..lo {
                push_payload(&mut buf, next() * 0.05);
            }
        }
        if (flags & FLAG_HAS_ADAPTERS) != 0 {
            buf.extend_from_slice(&(STYLE_RANK as u32).to_le_bytes());
            buf.extend_from_slice(&(StyleVector::DIM as u32).to_le_bytes());
            for &h in &sizes[1..sizes.len() - 1] {
                for _ in 0..(STYLE_RANK * StyleVector::DIM) {
                    push_payload(&mut buf, next() * 0.1);
                }
                for _ in 0..(STYLE_RANK * h) {
                    push_payload(&mut buf, next() * 0.05);
                }
                for _ in 0..(STYLE_RANK * h) {
                    push_payload(&mut buf, next() * 0.05);
                }
            }
        }
        if !is_f16
            && let Some((scales, clips)) = row_stats
        {
            buf.extend_from_slice(&(scales.len() as u32).to_le_bytes());
            for (sc, cl) in scales.iter().zip(clips) {
                buf.extend_from_slice(&(sc.len() as u32).to_le_bytes());
                for &v in sc {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                for &v in cl {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        buf
    }

    #[test]
    fn f16_to_f32_exact_ieee754_vectors() {
        // Explicit spot vectors.
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        // Smallest positive subnormal: 2^-24
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        // Largest positive subnormal: 1023 * 2^-24
        assert_eq!(f16_to_f32(0x03FF), 1023.0 * 2.0f32.powi(-24));
        // Negative smallest subnormal
        assert_eq!(f16_to_f32(0x8001), -2.0f32.powi(-24));
        // Smallest positive normal: 2^-14
        assert_eq!(f16_to_f32(0x0400), 2.0f32.powi(-14));
        // 1.0 and -1.0
        assert_eq!(f16_to_f32(0x3C00), 1.0f32);
        assert_eq!(f16_to_f32(0xBC00), -1.0f32);
        // Max finite: 65504.0
        assert_eq!(f16_to_f32(0x7BFF), 65_504.0f32);
        assert_eq!(f16_to_f32(0xFBFF), -65_504.0f32);
        // +Inf, -Inf, quiet NaN, signaling NaN
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7E00).is_nan());
        assert!(f16_to_f32(0x7C01).is_nan());
        assert!(f16_to_f32(0xFFFF).is_nan());

        // Exhaustive check across all 65,536 IEEE-754 binary16 encodings.
        for bits in 0u16..=u16::MAX {
            let got = f16_to_f32(bits);
            let sign = if (bits & 0x8000) != 0 { -1.0f64 } else { 1.0f64 };
            let exp = ((bits >> 10) & 0x1F) as i32;
            let mant = (bits & 0x03FF) as f64;
            match exp {
                0 => {
                    let expected = (sign * mant * 2.0f64.powi(-24)) as f32;
                    assert_eq!(got.to_bits(), expected.to_bits(), "subnormal/zero 0x{bits:04X}");
                }
                31 if mant == 0.0 => {
                    let expected = if sign < 0.0 { f32::NEG_INFINITY } else { f32::INFINITY };
                    assert_eq!(got, expected, "inf 0x{bits:04X}");
                }
                31 => {
                    assert!(got.is_nan(), "nan 0x{bits:04X}");
                }
                _ => {
                    let expected = (sign * (1.0 + mant / 1024.0) * 2.0f64.powi(exp - 15)) as f32;
                    assert_eq!(got.to_bits(), expected.to_bits(), "normal 0x{bits:04X}");
                }
            }
        }
    }

    #[test]
    fn fpinst05_to_08_and_f16_round_trip_and_rejections() {
        let meta = r#"{"phase_contact_aux":true}"#;
        let cases = [
            (FpinstSchema::V05, FpinstSchema::V05F16, vec![FPINST05_IN, 32, 32, FPINST04_FUSED_OUT]),
            (FpinstSchema::V06, FpinstSchema::V06F16, vec![FPINST06_IN, 32, 32, FPINST04_FUSED_OUT]),
            (FpinstSchema::V07, FpinstSchema::V07F16, vec![FPINST07_IN, 32, 32, FPINST04_FUSED_OUT]),
            // Includes CT34-B 5-hidden-layer topology [96, 512x5, 136].
            (
                FpinstSchema::V08,
                FpinstSchema::V08F16,
                vec![FPINST08_IN, 512, 512, 512, 512, 512, FPINST04_FUSED_OUT],
            ),
        ];

        for (s32, s16, sizes) in cases {
            let b32 = build_synthetic_fpinst(
                s32,
                &sizes,
                FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX,
                meta,
                None,
            );
            let b16 = build_synthetic_fpinst(
                s16,
                &sizes,
                FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX | FLAG_F16_PAYLOAD,
                meta,
                None,
            );

            // Fpinst04Model must continue to reject FPINST05..08 magics strictly.
            assert_eq!(Fpinst04Model::from_bytes(&b32), Err(FlatMlpError::BadMagic));
            assert_eq!(Fpinst04Model::from_bytes(&b16), Err(FlatMlpError::BadMagic));

            let m32 = FpinstModel::from_bytes(&b32).expect("parse f32 FPINST");
            let m16 = FpinstModel::from_bytes(&b16).expect("parse f16 FPINST");
            assert_eq!(m32.schema(), s32);
            assert_eq!(m16.schema(), s16);
            assert_eq!(m32.input_dim(), sizes[0]);
            assert_eq!(m16.input_dim(), sizes[0]);
            assert_eq!(m32.mlp().sizes, sizes);
            assert_eq!(m16.mlp().sizes, sizes);
            assert!(m16.row_i8_scales.is_empty());
            assert!(m16.row_i8_clips.is_empty());
            assert!(m32.mlp().has_adapters());
            assert!(m16.mlp().has_adapters());

            // Eval parity between f32 and f16 on identical weights.
            let inp: Vec<f32> = (0..sizes[0]).map(|i| (i as f32 * 0.27).sin()).collect();
            let style = style_cond::superhero();
            let mut scratch = MlpScratch::new();
            let (p32, a32) = m32.eval_pose_and_aux_slice(&inp, &style, &mut scratch);
            let (p16, a16) = m16.eval_pose_and_aux_slice(&inp, &style, &mut scratch);
            let max_diff = p32
                .iter()
                .zip(&p16)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
                .max((a32.sin_phase - a16.sin_phase).abs())
                .max((a32.cos_phase - a16.cos_phase).abs())
                .max((a32.left_foot_contact - a16.left_foot_contact).abs())
                .max((a32.right_foot_contact - a16.right_foot_contact).abs());
            assert!(max_diff < 1e-2, "{s32:?} vs {s16:?} max_diff={max_diff:.3e}");
            assert!((a32.sin_phase.hypot(a32.cos_phase) - 1.0).abs() < 1e-5);
            assert!((a16.sin_phase.hypot(a16.cos_phase) - 1.0).abs() < 1e-5);

            // Trailing byte rejected (rem != 0).
            let mut trailing = b16.clone();
            trailing.push(0x42);
            assert_eq!(FpinstModel::from_bytes(&trailing), Err(FlatMlpError::TrailingBytes(1)));

            // Truncated rejected.
            assert_eq!(
                FpinstModel::from_bytes(&b16[..b16.len() - 1]),
                Err(FlatMlpError::Truncated)
            );
            assert_eq!(FpinstModel::from_bytes(&b32[..12]), Err(FlatMlpError::Truncated));

            // Wrong in_dim rejected.
            let mut wrong_in = sizes.clone();
            wrong_in[0] += 1;
            let bad_in = build_synthetic_fpinst(
                s32,
                &wrong_in,
                FLAG_PHASE_CONTACT_AUX,
                meta,
                None,
            );
            assert_eq!(
                FpinstModel::from_bytes(&bad_in),
                Err(FlatMlpError::InvalidDimension(sizes[0] + 1))
            );

            // Missing FLAG_F16_PAYLOAD on FPINST*H rejected.
            let missing_f16_flag = build_synthetic_fpinst(
                s16,
                &sizes,
                FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX,
                meta,
                None,
            );
            assert_eq!(
                FpinstModel::from_bytes(&missing_f16_flag),
                Err(FlatMlpError::UnsupportedFlags(FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX))
            );

            // NaN and Inf injected into final f16 adapter float rejected.
            for bad_h in [0x7E00u16, 0x7C00u16, 0xFC00u16] {
                let mut nan_f16 = b16.clone();
                let tail = nan_f16.len() - 2;
                nan_f16[tail..].copy_from_slice(&bad_h.to_le_bytes());
                assert_eq!(FpinstModel::from_bytes(&nan_f16), Err(FlatMlpError::NonFiniteFloat));
            }
        }
    }

    #[test]
    fn fpinst_real_artifacts_verify_and_f16_parity() {
        let base = std::path::Path::new("/Users/xmacbookm5/Projects/_artifacts/foreplay");
        let artifacts = [
            (
                "ct28",
                "instinct-ct28/instinct_ct28.fpinst05",
                "instinct-ct28/instinct_ct28.fpinst05_f16",
                FpinstSchema::V05,
                FpinstSchema::V05F16,
            ),
            (
                "ct30",
                "instinct-ct30/instinct_ct30.fpinst06",
                "instinct-ct30/instinct_ct30.fpinst06_f16",
                FpinstSchema::V06,
                FpinstSchema::V06F16,
            ),
            (
                "ct31",
                "instinct-ct31/instinct_ct31.fpinst07",
                "instinct-ct31/instinct_ct31.fpinst07_f16",
                FpinstSchema::V07,
                FpinstSchema::V07F16,
            ),
            (
                "ct33",
                "instinct-ct33/instinct_ct33.fpinst07",
                "instinct-ct33/instinct_ct33.fpinst07_f16",
                FpinstSchema::V07,
                FpinstSchema::V07F16,
            ),
        ];

        let mut verified = 0usize;
        let styles = [style_cond::neutral(), style_cond::superhero(), style_cond::fatigued()];
        let mut scratch = MlpScratch::new();

        for (tag, rel_f32, rel_f16, exp32, exp16) in artifacts {
            let p32 = base.join(rel_f32);
            let p16 = base.join(rel_f16);
            if !p32.exists() || !p16.exists() {
                continue;
            }
            let b32 = std::fs::read(&p32).expect("read f32 artifact");
            let b16 = std::fs::read(&p16).expect("read f16 artifact");
            let m32 = FpinstModel::from_bytes(&b32)
                .unwrap_or_else(|e| panic!("{tag} f32 parse failed: {e}"));
            let m16 = FpinstModel::from_bytes(&b16)
                .unwrap_or_else(|e| panic!("{tag} f16 parse failed: {e}"));

            assert_eq!(m32.schema(), exp32, "{tag} f32 schema");
            assert_eq!(m16.schema(), exp16, "{tag} f16 schema");
            assert_eq!(m32.mlp().sizes, m16.mlp().sizes, "{tag} sizes mismatch");
            assert!(m16.row_i8_scales.is_empty(), "{tag} f16 must skip row_i8_stats");
            assert!(m16.row_i8_clips.is_empty(), "{tag} f16 must skip row_i8_stats");

            let in_dim = m32.input_dim();
            let mut max_pose_diff = 0.0f32;
            let mut max_aux_diff = 0.0f32;
            for sample in 0..8usize {
                let inp: Vec<f32> = (0..in_dim)
                    .map(|k| ((sample * 13 + k * 7) as f32 * 0.19).sin() * 0.5)
                    .collect();
                for style in &styles {
                    let (pose32, aux32) = m32.eval_pose_and_aux_slice(&inp, style, &mut scratch);
                    let (pose16, aux16) = m16.eval_pose_and_aux_slice(&inp, style, &mut scratch);

                    assert!(pose32.iter().all(|v| v.is_finite()), "{tag} non-finite f32 pose");
                    assert!(pose16.iter().all(|v| v.is_finite()), "{tag} non-finite f16 pose");
                    assert!((aux32.sin_phase.hypot(aux32.cos_phase) - 1.0).abs() < 1e-5);
                    assert!((aux16.sin_phase.hypot(aux16.cos_phase) - 1.0).abs() < 1e-5);
                    assert!((0.0..=1.0).contains(&aux32.left_foot_contact));
                    assert!((0.0..=1.0).contains(&aux32.right_foot_contact));
                    assert!((0.0..=1.0).contains(&aux16.left_foot_contact));
                    assert!((0.0..=1.0).contains(&aux16.right_foot_contact));

                    for (a, b) in pose32.iter().zip(&pose16) {
                        max_pose_diff = max_pose_diff.max((a - b).abs());
                    }
                    max_aux_diff = max_aux_diff
                        .max((aux32.sin_phase - aux16.sin_phase).abs())
                        .max((aux32.cos_phase - aux16.cos_phase).abs())
                        .max((aux32.left_foot_contact - aux16.left_foot_contact).abs())
                        .max((aux32.right_foot_contact - aux16.right_foot_contact).abs());
                }
            }
            let overall = max_pose_diff.max(max_aux_diff);
            eprintln!(
                "FPINST parity {tag} ({:?} vs {:?}, sizes={:?}, f32={}B, f16={}B): pose_max={max_pose_diff:.6e} aux_max={max_aux_diff:.6e}",
                exp32,
                exp16,
                m32.mlp().sizes,
                b32.len(),
                b16.len()
            );
            assert!(
                overall < 1e-2,
                "{tag} f32 vs f16 parity exceeded 1e-2: pose_max={max_pose_diff:.6e} aux_max={max_aux_diff:.6e}"
            );
            verified += 1;
        }
        if verified == 0 {
            eprintln!("skipping fpinst_real_artifacts_verify_and_f16_parity (artifacts absent)");
        }
    }

    #[test]
    fn fpinst08_and_8h_4x1024_load_cache_and_reject_1025() {
        let sizes = [FPINST08_IN, 1024, 1024, 1024, 1024, FPINST04_FUSED_OUT];
        let inp: Vec<f32> = (0..FPINST08_IN).map(|i| (i as f32 * 0.19).sin() * 0.5).collect();
        let style = style_cond::superhero();

        for (schema, flags) in [
            (FpinstSchema::V08, FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX),
            (FpinstSchema::V08F16, FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX | FLAG_F16_PAYLOAD),
        ] {
            let bytes = build_synthetic_fpinst(
                schema,
                &sizes,
                flags,
                r#"{"phase_contact_aux":true}"#,
                None,
            );
            let model = FpinstModel::from_bytes(&bytes).expect("parse 4x1024 FPINST08/8H");
            assert_eq!(model.mlp().sizes, sizes);

            let mut scratch = MlpScratch::new();
            let (p1, a1) = model.eval_pose_and_aux_slice(&inp, &style, &mut scratch);
            assert!(p1.iter().all(|v| v.is_finite()));
            assert!(a1.sin_phase.is_finite() && a1.cos_phase.is_finite());
            assert_eq!(scratch.style_cache.misses(), 1);
            assert_eq!(scratch.style_cache.hits(), 0);

            let (p2, a2) = model.eval_pose_and_aux_slice(&inp, &style, &mut scratch);
            assert_eq!(scratch.style_cache.misses(), 1);
            assert_eq!(scratch.style_cache.hits(), 1);
            assert_eq!(p1, p2);
            assert_eq!(a1, a2);
        }

        // Width 1025 exceeds SCRATCH_CAP and must be rejected cleanly.
        let bad_sizes = [FPINST08_IN, 1025, FPINST04_FUSED_OUT];
        let bad_bytes = build_synthetic_fpinst(
            FpinstSchema::V08,
            &bad_sizes,
            FLAG_PHASE_CONTACT_AUX,
            r#"{"phase_contact_aux":true}"#,
            None,
        );
        assert_eq!(
            FpinstModel::from_bytes(&bad_bytes),
            Err(FlatMlpError::InvalidDimension(1025))
        );
    }

    #[test]
    fn fpinst08_style_cache_and_2tile_gemv_match_reference_within_1e_6() {
        let sizes = [FPINST08_IN, 512, 512, 512, 512, 512, FPINST04_FUSED_OUT];
        let bytes = build_synthetic_fpinst(
            FpinstSchema::V08F16,
            &sizes,
            FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX | FLAG_F16_PAYLOAD,
            r#"{"phase_contact_aux":true}"#,
            None,
        );
        let model = FpinstModel::from_bytes(&bytes).expect("parse 5x512 FPINST8H");
        let inp: Vec<f32> = (0..FPINST08_IN).map(|i| (i as f32 * 0.23).sin() * 0.7).collect();
        let style = style_cond::superhero();

        let mut scratch = MlpScratch::new();
        let (p1, a1) = model.eval_pose_and_aux_slice(&inp, &style, &mut scratch);
        assert_eq!(scratch.style_cache.misses(), 1, "5x512 FPINST08 must populate StyleCache");
        assert_eq!(scratch.style_cache.hits(), 0);

        let (p2, a2) = model.eval_pose_and_aux_slice(&inp, &style, &mut scratch);
        assert_eq!(scratch.style_cache.misses(), 1);
        assert_eq!(scratch.style_cache.hits(), 1, "second FPINST08 eval must hit StyleCache");
        assert_eq!(p1, p2);
        assert_eq!(a1, a2);

        // Compare against uncached 1-tile reference dot product (exact < 1e-6).
        let mlp = model.mlp();
        let mut cur: Vec<f32> =
            (0..FPINST08_IN).map(|i| (inp[i] - mlp.mean[i]) * mlp.scale[i]).collect();
        let adapters = mlp.adapters().expect("adapters");
        let last = mlp.layers.len() - 1;
        for (l, layer) in mlp.layers.iter().enumerate() {
            let mut next = vec![0.0f32; layer.out_dim];
            for r in 0..layer.out_dim {
                let tile = r / LANE;
                let lane = r % LANE;
                let base = layer.weight_offset + tile * layer.in_dim * LANE;
                let mut acc = mlp.biases[layer.bias_offset + r];
                for (k, &xk) in cur.iter().enumerate() {
                    acc = mlp.weights[base + k * LANE + lane].mul_add(xk, acc);
                }
                next[r] = acc;
            }
            if l != last {
                adapters[l].modulate_and_activate(&style, &mut next, fast_silu);
            }
            cur = next;
        }
        let mut max_err = 0.0f32;
        for (a, b) in p1.iter().zip(&cur[..FPINST04_POSE_OUT]) {
            max_err = max_err.max((a - b).abs());
        }
        assert!(max_err < 1e-6, "2-tile FPINST08 pose max_err={max_err:.3e} >= 1e-6");
    }

    #[test]
    fn fpinst08_batch8_and_crowd_batch16_match_single_eval() {
        let sizes = [FPINST08_IN, 64, 64, FPINST04_FUSED_OUT];
        let bytes = build_synthetic_fpinst(
            FpinstSchema::V08F16,
            &sizes,
            FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX | FLAG_F16_PAYLOAD,
            r#"{"phase_contact_aux":true}"#,
            None,
        );
        let model = FpinstModel::from_bytes(&bytes).expect("parse FPINST8H");
        let palette = [
            style_cond::neutral(),
            style_cond::fatigued(),
            style_cond::terrified(),
            style_cond::confident(),
            style_cond::enraged(),
            style_cond::injured_left(),
            style_cond::injured_right(),
            style_cond::superhero(),
        ];

        let mut single_scratch = MlpScratch::new();
        let mut batch8_scratch = MlpBatch8Scratch::new();
        let mut batch16_scratch = MlpBatch16Scratch::new();

        // Batch-8 parity check.
        let owned8: Vec<Vec<f32>> = (0..8)
            .map(|a| (0..FPINST08_IN).map(|k| ((a * 17 + k * 7) as f32 * 0.19).sin()).collect())
            .collect();
        let refs8: [&[f32]; 8] = core::array::from_fn(|i| owned8[i].as_slice());
        let out8 = model.eval_pose_and_aux_batch8(&refs8, &palette, &mut batch8_scratch);
        let mut max_err_b8 = 0.0f32;
        for i in 0..8 {
            let (sp, sa) = model.eval_pose_and_aux_slice(&owned8[i], &palette[i], &mut single_scratch);
            for (a, b) in sp.iter().zip(&out8[i].0) {
                max_err_b8 = max_err_b8.max((a - b).abs());
            }
            max_err_b8 = max_err_b8
                .max((sa.sin_phase - out8[i].1.sin_phase).abs())
                .max((sa.cos_phase - out8[i].1.cos_phase).abs())
                .max((sa.left_foot_contact - out8[i].1.left_foot_contact).abs())
                .max((sa.right_foot_contact - out8[i].1.right_foot_contact).abs());
        }
        assert!(max_err_b8 < 1e-6, "eval_pose_and_aux_batch8 max_err={max_err_b8:.3e}");

        // Crowd batch-16 across empty, tail, exact-16, and 35-actor sizes (shared & mixed styles).
        for (n, shared) in [(0, true), (1, true), (7, false), (16, true), (17, false), (35, true)] {
            let owned: Vec<Vec<f32>> = (0..n)
                .map(|a| (0..FPINST08_IN).map(|k| ((a * 13 + k * 11) as f32 * 0.17).cos()).collect())
                .collect();
            let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
            let styles: Vec<StyleVector> = (0..n)
                .map(|a| if shared { style_cond::superhero() } else { palette[a % palette.len()] })
                .collect();
            let mut poses = vec![[0.0f32; FPINST04_POSE_OUT]; n];
            let mut aux = vec![
                PhaseContactAux {
                    sin_phase: 0.0,
                    cos_phase: 1.0,
                    left_foot_contact: 0.0,
                    right_foot_contact: 0.0,
                };
                n
            ];
            model.eval_pose_and_aux_crowd(&refs, &styles, &mut batch16_scratch, &mut poses, &mut aux);

            let mut max_err = 0.0f32;
            for i in 0..n {
                let (sp, sa) = model.eval_pose_and_aux_slice(&owned[i], &styles[i], &mut single_scratch);
                for (a, b) in sp.iter().zip(&poses[i]) {
                    max_err = max_err.max((a - b).abs());
                }
                max_err = max_err
                    .max((sa.sin_phase - aux[i].sin_phase).abs())
                    .max((sa.cos_phase - aux[i].cos_phase).abs())
                    .max((sa.left_foot_contact - aux[i].left_foot_contact).abs())
                    .max((sa.right_foot_contact - aux[i].right_foot_contact).abs());
            }
            assert!(max_err < 1e-6, "crowd n={n} shared={shared} max_err={max_err:.3e}");
        }
    }

    #[test]
    #[ignore = "manual release benchmark for Wave 10 FPINST08 AFTER measurement"]
    fn bench_fpinst08_gemv_after() {
        use std::hint::black_box;
        use std::time::Instant;

        let real_path = std::path::Path::new(
            "/Users/xmacbookm5/Projects/_artifacts/foreplay/instinct-ct37/instinct_ct37.fpinst08_f16",
        );
        let (label, bytes) = if real_path.exists() {
            ("real_ct37_fpinst08_f16", std::fs::read(real_path).expect("read ct37"))
        } else {
            let sizes = [FPINST08_IN, 512, 512, 512, 512, 512, FPINST04_FUSED_OUT];
            (
                "synth_5x512_fpinst08_f16",
                build_synthetic_fpinst(
                    FpinstSchema::V08F16,
                    &sizes,
                    FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX | FLAG_F16_PAYLOAD,
                    r#"{"phase_contact_aux":true}"#,
                    None,
                ),
            )
        };
        let model = FpinstModel::from_bytes(&bytes).expect("parse FPINST8H");
        let in_dim = model.input_dim();
        let style = style_cond::superhero();
        let palette = [
            style_cond::neutral(),
            style_cond::fatigued(),
            style_cond::terrified(),
            style_cond::confident(),
            style_cond::enraged(),
            style_cond::injured_left(),
            style_cond::injured_right(),
            style_cond::superhero(),
        ];
        let inputs: Vec<Vec<f32>> = (0..100)
            .map(|a| (0..in_dim).map(|k| ((a * 17 + k * 11) as f32 * 0.13).sin()).collect())
            .collect();
        let input_refs: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
        let styles_shared = vec![style; 100];
        let styles_mixed: Vec<StyleVector> = (0..100).map(|i| palette[i % palette.len()]).collect();

        let mut scratch = MlpScratch::new();
        let mut b8 = MlpBatch8Scratch::new();
        let mut b16 = MlpBatch16Scratch::new();
        let mut poses = vec![[0.0f32; FPINST04_POSE_OUT]; 100];
        let mut aux = vec![
            PhaseContactAux {
                sin_phase: 0.0,
                cos_phase: 1.0,
                left_foot_contact: 0.0,
                right_foot_contact: 0.0,
            };
            100
        ];

        // Verify parity between single-actor and 16-wide crowd on real CT37 weights.
        model.eval_pose_and_aux_crowd(&input_refs, &styles_shared, &mut b16, &mut poses, &mut aux);
        let mut max_crowd_err = 0.0f32;
        for i in 0..100 {
            let (sp, sa) = model.eval_pose_and_aux_slice(&inputs[i], &styles_shared[i], &mut scratch);
            for (a, b) in sp.iter().zip(&poses[i]) {
                max_crowd_err = max_crowd_err.max((a - b).abs());
            }
            max_crowd_err = max_crowd_err
                .max((sa.sin_phase - aux[i].sin_phase).abs())
                .max((sa.cos_phase - aux[i].cos_phase).abs())
                .max((sa.left_foot_contact - aux[i].left_foot_contact).abs())
                .max((sa.right_foot_contact - aux[i].right_foot_contact).abs());
        }
        eprintln!("AFTER_PARITY {label} crowd16_vs_single max_err={max_crowd_err:.3e}");

        fn measure(name: &str, iters: usize, mut f: impl FnMut() -> f32) {
            for _ in 0..10 {
                black_box(f());
            }
            let mut samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                black_box(f());
                samples.push(t0.elapsed().as_nanos() as f64 / 1000.0);
            }
            samples.sort_by(f64::total_cmp);
            let min = samples[0];
            let p50 = samples[iters / 2];
            let p99 = samples[(iters * 99) / 100];
            eprintln!("BENCH_AFTER {name:<36} min={min:8.2} us  p50={p50:8.2} us  p99={p99:8.2} us");
        }

        measure("1-actor AFTER (2tile_k4+StyleCache)", 200, || {
            let (p, a) = model.eval_pose_and_aux_slice(black_box(&inputs[0]), black_box(&style), &mut scratch);
            p[0] + a.sin_phase
        });
        measure("100-actor AFTER (batch8)", 30, || {
            let mut acc = 0.0f32;
            let st8 = [style; 8];
            for chunk in (0..100).step_by(8) {
                let refs: [&[f32]; 8] = core::array::from_fn(|l| inputs[(chunk + l).min(99)].as_slice());
                let res = model.eval_pose_and_aux_batch8(black_box(&refs), black_box(&st8), &mut b8);
                acc += res[0].0[0] + res[0].1.sin_phase;
            }
            acc
        });
        measure("100-actor AFTER (crowd16 shared)", 30, || {
            model.eval_pose_and_aux_crowd(
                black_box(&input_refs),
                black_box(&styles_shared),
                &mut b16,
                &mut poses,
                &mut aux,
            );
            poses[99][0] + aux[99].sin_phase
        });
        measure("100-actor AFTER (crowd16 mixed)", 30, || {
            model.eval_pose_and_aux_crowd(
                black_box(&input_refs),
                black_box(&styles_mixed),
                &mut b16,
                &mut poses,
                &mut aux,
            );
            poses[99][0] + aux[99].sin_phase
        });
    }
}
