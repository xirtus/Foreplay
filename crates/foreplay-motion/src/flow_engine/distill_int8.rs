// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Single-weight `FPINST03` ([`FlatMlp`]) -> per-row `i8` crowd distillation
//! with optional zero-overhead FiLM style folding.
//!
//! Unpacks `FlatMlp`'s 8-row SIMD weight tiles (`[tile][k][0..LANE]`) back to
//! canonical row-major `[out_dim][in_dim]`, optionally folds a style preset's
//! rank-4 FiLM `(gamma, beta)` parameters directly into each hidden layer's
//! linear transform (`W' = gamma * W`, `b' = gamma * b + beta` — exact because
//! `FlatMlp` applies FiLM strictly pre-activation), and quantizes each row
//! symmetrically to `i8` via [`QuantizedLayer8::from_row_major_f32`].
//!
//! Zero `unsafe` code, zero heap allocations in batched-8 scratch inference,
//! and pure-Rust metadata describing the matching WebGPU/WGSL workgroup layout
//! for parity work (this module executes exclusively on the CPU host).

use crate::crowd_instinct::{Activation, QuantizedLayer8, QuantizedMlp8};
use crate::flow_engine::bus::StyleVector;
use crate::flow_engine::flat_mlp::{FlatMlp, LANE, MlpScratch, SCRATCH_CAP};
use crate::instinct::{self, IN, OUT};
use core::f32::consts::PI;

/// Number of articulated joints emitted by the standard humanoid body network
/// (`OUT / 6 == 22`).
const BODY_JOINTS: usize = OUT / 6;

/// WGSL/WebGPU compute workgroup parity specification for [`QuantizedLayer8`].
///
/// Metadata only: this module provides **no GPU dispatch** and executes purely
/// on the CPU host. Any future WGSL compute kernel matching these exact layout
/// constants produces numerically equivalent outputs to [`DistilledMlp8`].
pub const WGSL_WORKGROUP_SPEC: &str = r#"
// FPINST03 -> int8 Crowd Compute Kernel Specification (CPU reference parity)
// Status: DESIGN SPEC ONLY — NOT EXECUTED ON GPU BY distill_int8.rs
//
// Weight packing (matches QuantizedLayer8::weights_i8):
//   Full 4-row blocks: [blk = 0..floor(out_dim/4)][k = 0..in_dim][r = 0..4] as i8
//   -> 4 bytes/feature/block, packed little-endian into array<u32>
//   -> decoded in shader via unpack4xI8(w_packed) -> vec4<f32>
//   Tail rows (out_dim % 4, e.g. 0 when out_dim is 128/132/256): plain row-major i8
//
// Per-row affine buffers (f32):
//   row_scales: array<f32>  (length = out_dim, symmetric max_abs / 127.0)
//   biases:     array<f32>  (length = out_dim, FiLM-folded b' = gamma * b + beta)
//   in_mean:    array<f32>  (length = in_dim = 18)
//   in_scale:   array<f32>  (length = in_dim = 18)
//
// Workgroup & shared memory tiling (fits WebGPU 16 KiB min workgroup limit):
//   @workgroup_size(8, 8, 1)  // 64 threads: 8 agent lanes x 8 output 4-row blocks
//   TILE_K          = 64      // input-feature reduction tile
//   AGENTS_PER_WG   = 64      // 8 SoA panels of 8 agents per workgroup
//   var<workgroup> x_tile: array<f32, 64 * 64>; // 16,384 bytes (exact 16 KiB)
//
// Accumulator tile per thread:
//   4 output rows x 1 agent = vec4<f32> (16 bytes regs/thread)
//   Across 8-lane warp slice = 4x8 panel matching QuantizedLayer8::eval_batch8
//
// Typical hidden layer weight bytes (i8 only vs f32 dense):
//   18  -> 128:  2,304 B i8  (vs  9,216 B f32) + 1,024 B scales+biases
//   128 -> 128: 16,384 B i8  (vs 65,536 B f32) + 1,024 B scales+biases
//   128 -> 132: 16,896 B i8  (vs 67,584 B f32) + 1,056 B scales+biases
//   18  -> 256:  4,608 B i8  (vs 18,432 B f32) + 2,048 B scales+biases
//   256 -> 256: 65,536 B i8  (vs 262,144 B f32) + 2,048 B scales+biases
//   256 -> 132: 33,792 B i8  (vs 135,168 B f32) + 1,056 B scales+biases
"#;

/// Compact per-hidden-layer `i8`-quantized FiLM residual (`gamma - 1.0`, `beta`).
///
/// Stores 2 bytes per hidden neuron per style preset (plus two `f32` scales),
/// allowing one shared base model to represent many style variations cheaply.
#[derive(Clone, Debug, PartialEq)]
pub struct DistilledFilmLayer {
    pub out_dim: usize,
    /// Symmetric `i8` quantization of `gamma[j] - 1.0`.
    pub gamma_delta_q: Vec<i8>,
    /// Dequantization scale for [`Self::gamma_delta_q`] (`max_abs / 127.0`).
    pub gamma_delta_scale: f32,
    /// Symmetric `i8` quantization of `beta[j]`.
    pub beta_q: Vec<i8>,
    /// Dequantization scale for [`Self::beta_q`] (`max_abs / 127.0`).
    pub beta_scale: f32,
}

impl DistilledFilmLayer {
    /// Quantizes full-precision FiLM vectors `(gamma, beta)` into symmetric `i8`.
    pub fn from_gamma_beta(gamma: &[f32], beta: &[f32]) -> Result<Self, &'static str> {
        if gamma.is_empty() || gamma.len() != beta.len() {
            return Err("FiLM gamma/beta length mismatch or empty");
        }
        if !gamma.iter().all(|v| v.is_finite()) || !beta.iter().all(|v| v.is_finite()) {
            return Err("non-finite FiLM gamma/beta value");
        }

        let mut max_dg = 0.0f32;
        let mut max_b = 0.0f32;
        for (&g, &b) in gamma.iter().zip(beta.iter()) {
            max_dg = max_dg.max((g - 1.0).abs());
            max_b = max_b.max(b.abs());
        }
        if !max_dg.is_finite() || !max_b.is_finite() {
            return Err("non-finite FiLM residual range");
        }

        let (gamma_delta_q, gamma_delta_scale) = quantize_vec_sym_i8(
            gamma.iter().map(|&g| g - 1.0),
            gamma.len(),
            max_dg,
        );
        let (beta_q, beta_scale) = quantize_vec_sym_i8(beta.iter().copied(), beta.len(), max_b);

        Ok(Self {
            out_dim: gamma.len(),
            gamma_delta_q,
            gamma_delta_scale,
            beta_q,
            beta_scale,
        })
    }

    /// Reconstructs `(gamma, beta)` into caller-owned slices.
    pub fn dequant_into(&self, gamma_out: &mut [f32], beta_out: &mut [f32]) {
        let n = self.out_dim.min(gamma_out.len()).min(beta_out.len());
        let gs = self.gamma_delta_scale;
        let bs = self.beta_scale;
        for j in 0..n {
            gamma_out[j] = 1.0 + f32::from(self.gamma_delta_q[j]) * gs;
            beta_out[j] = f32::from(self.beta_q[j]) * bs;
        }
    }

    /// Storage size in bytes (`i8` payloads + two `f32` scales).
    #[inline]
    #[must_use]
    pub fn byte_size(&self) -> usize {
        self.gamma_delta_q.len() + self.beta_q.len() + 2 * size_of::<f32>()
    }
}

/// Optional bank of pre-baked, `i8`-quantized per-hidden-layer FiLM presets
/// distilled from a single [`FlatMlp`] checkpoint.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DistilledFilmBank {
    presets: Vec<(String, Vec<DistilledFilmLayer>)>,
}

impl DistilledFilmBank {
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.presets.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.presets.is_empty()
    }

    /// Evaluates `mlp`'s rank-4 FiLM adapters for `style` and stores the
    /// quantized per-hidden-layer `(gamma - 1, beta)` residuals under `name`.
    pub fn push_from_flat_mlp(
        &mut self,
        mlp: &FlatMlp,
        name: impl Into<String>,
        style: &StyleVector,
    ) -> Result<(), &'static str> {
        let hidden_count = mlp.layers.len().saturating_sub(1);
        let adapters = mlp
            .adapters()
            .ok_or("FlatMlp has no FiLM adapters attached")?;
        if adapters.len() < hidden_count {
            return Err("FlatMlp adapter count is smaller than hidden layer count");
        }
        let mut layers = Vec::with_capacity(hidden_count);
        for l in 0..hidden_count {
            let out_dim = mlp.layers[l].out_dim;
            let ad = &adapters[l];
            if ad.out_dim != out_dim {
                return Err("StyleAdapter out_dim does not match FlatLayer out_dim");
            }
            validate_adapter_finite(ad)?;
            let mut gamma = vec![1.0f32; out_dim];
            let mut beta = vec![0.0f32; out_dim];
            ad.compute_film(style, &mut gamma, &mut beta);
            layers.push(DistilledFilmLayer::from_gamma_beta(&gamma, &beta)?);
        }
        self.presets.push((name.into(), layers));
        Ok(())
    }

    /// Looks up a named preset's per-hidden-layer quantized FiLM vectors.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&[DistilledFilmLayer]> {
        self.presets
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_slice())
    }

    /// Iterates over `(name, layers)` in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &[DistilledFilmLayer])> {
        self.presets.iter().map(|(k, v)| (k.as_str(), v.as_slice()))
    }

    /// Total payload bytes across all quantized presets (excluding `String` heap capacity).
    #[must_use]
    pub fn byte_size(&self) -> usize {
        self.presets
            .iter()
            .map(|(_, ls)| ls.iter().map(DistilledFilmLayer::byte_size).sum::<usize>())
            .sum()
    }
}

/// Reusable stack-friendly scratch buffer for zero-allocation 8-agent
/// [`DistilledMlp8`] inference.
#[repr(align(32))]
#[derive(Clone, Debug)]
pub struct DistilledScratch8 {
    pub input_soa: [[f32; 8]; IN],
    pub hidden_a: [[f32; 8]; SCRATCH_CAP],
    pub hidden_b: [[f32; 8]; SCRATCH_CAP],
    pub out_soa: [[f32; 8]; OUT],
}

impl Default for DistilledScratch8 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl DistilledScratch8 {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            input_soa: [[0.0; 8]; IN],
            hidden_a: [[0.0; 8]; SCRATCH_CAP],
            hidden_b: [[0.0; 8]; SCRATCH_CAP],
            out_soa: [[0.0; 8]; OUT],
        }
    }
}

/// Per-row `i8`-quantized crowd MLP distilled from a single `FPINST03`
/// [`FlatMlp`] checkpoint, optionally carrying a pre-folded FiLM style or an
/// auxiliary [`DistilledFilmBank`].
#[derive(Clone, Debug, PartialEq)]
pub struct DistilledMlp8 {
    pub mlp: QuantizedMlp8,
    /// Optional style preset already folded directly into `mlp`'s weights and
    /// biases (`W' = gamma * W`, `b' = gamma * b + beta`).
    pub folded_style: Option<StyleVector>,
    /// Optional quantized residual FiLM bank for multi-style metadata/export.
    pub film_bank: Option<DistilledFilmBank>,
    /// Unpadded dense `f32` weight bytes of the source [`FlatMlp`].
    pub f32_weight_bytes: usize,
    /// Padded `LANE = 8` arena `f32` weight bytes of the source [`FlatMlp`].
    pub f32_padded_weight_bytes: usize,
}

impl DistilledMlp8 {
    /// Attaches an optional [`DistilledFilmBank`] without affecting `mlp` inference.
    #[must_use]
    pub fn with_film_bank(mut self, bank: DistilledFilmBank) -> Self {
        self.film_bank = Some(bank);
        self
    }

    /// Quantized `i8` weight payload size in bytes (`weights_i8` only).
    #[inline]
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        self.mlp.weight_bytes()
    }

    /// Total runtime byte footprint of [`Self::mlp`] (`weights_i8` + `row_scales`
    /// + `biases` + input normalization vectors).
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        let norm_bytes = (self.mlp.in_mean.len() + self.mlp.in_scale.len()) * size_of::<f32>();
        let layer_bytes: usize = self
            .mlp
            .layers
            .iter()
            .map(|l| l.weights_i8.len() + (l.row_scales.len() + l.biases.len()) * size_of::<f32>())
            .sum();
        norm_bytes + layer_bytes
    }

    /// Weight-only compression ratio (`f32_weight_bytes / i8_weight_bytes`).
    #[inline]
    #[must_use]
    pub fn weight_compression_ratio(&self) -> f32 {
        self.f32_weight_bytes as f32 / self.weight_bytes().max(1) as f32
    }

    /// Total runtime compression ratio (`f32_weight_bytes / total_bytes`).
    #[inline]
    #[must_use]
    pub fn compression_ratio(&self) -> f32 {
        self.f32_weight_bytes as f32 / self.total_bytes().max(1) as f32
    }

    /// Evaluates 8 body-pose queries (`[8][18] -> [8][132]`) using an internal
    /// stack-allocated [`DistilledScratch8`].
    ///
    /// Returns immediately without modifying `out` if `self.mlp` dimensions do
    /// not match `(IN, OUT)` or exceed [`SCRATCH_CAP`].
    pub fn eval_batch8_into(&self, xs: &[[f32; IN]; 8], out: &mut [[f32; OUT]; 8]) {
        let mut scratch = DistilledScratch8::new();
        self.eval_batch8_with_scratch(xs, &mut scratch, out);
    }

    /// Zero-allocation 8-agent body-pose evaluation reusing caller-owned
    /// [`DistilledScratch8`].
    #[inline]
    pub fn eval_batch8_with_scratch(
        &self,
        xs: &[[f32; IN]; 8],
        scratch: &mut DistilledScratch8,
        out: &mut [[f32; OUT]; 8],
    ) {
        if self.mlp.in_dim != IN
            || self.mlp.out_dim != OUT
            || self.mlp.max_hidden_dim > SCRATCH_CAP
        {
            return;
        }
        // Transpose [8][IN] -> SoA [IN][8] with fused input normalization.
        for i in 0..IN {
            let m = self.mlp.in_mean[i];
            let s = self.mlp.in_scale[i];
            scratch.input_soa[i] = [
                (xs[0][i] - m) * s,
                (xs[1][i] - m) * s,
                (xs[2][i] - m) * s,
                (xs[3][i] - m) * s,
                (xs[4][i] - m) * s,
                (xs[5][i] - m) * s,
                (xs[6][i] - m) * s,
                (xs[7][i] - m) * s,
            ];
        }

        let max_h = self.mlp.max_hidden_dim;
        self.mlp.eval_batch8(
            &scratch.input_soa,
            &mut scratch.hidden_a[..max_h],
            &mut scratch.hidden_b[..max_h],
            &mut scratch.out_soa,
        );

        // Scatter SoA [OUT][8] -> [8][OUT].
        for j in 0..OUT {
            let row = scratch.out_soa[j];
            out[0][j] = row[0];
            out[1][j] = row[1];
            out[2][j] = row[2];
            out[3][j] = row[3];
            out[4][j] = row[4];
            out[5][j] = row[5];
            out[6][j] = row[6];
            out[7][j] = row[7];
        }
    }

    /// Direct SoA pass-through into [`QuantizedMlp8::eval_batch8`] for native
    /// SoA crowd pipelines (zero transpose overhead).
    #[inline]
    pub fn eval_batch8_soa(
        &self,
        input_soa: &mut [[f32; 8]],
        hidden_a: &mut [[f32; 8]],
        hidden_b: &mut [[f32; 8]],
        out_soa: &mut [[f32; 8]],
    ) {
        self.mlp.normalize_batch8(input_soa);
        self.mlp.eval_batch8(input_soa, hidden_a, hidden_b, out_soa);
    }
}

/// Unpacks one 8-row SIMD-tiled layer from [`FlatMlp`] into canonical
/// row-major `(weights[out_dim * in_dim], biases[out_dim])`.
pub fn unpack_flat_layer_row_major(
    mlp: &FlatMlp,
    layer_idx: usize,
) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
    let layer = mlp
        .layers
        .get(layer_idx)
        .ok_or("layer index out of bounds")?;
    if layer.in_dim == 0 || layer.out_dim == 0 {
        return Err("layer has zero dimension");
    }
    if layer.padded_out < layer.out_dim || layer.padded_out % LANE != 0 {
        return Err("layer padded_out is invalid or not aligned to LANE");
    }
    let w_arena_len = layer
        .padded_out
        .checked_mul(layer.in_dim)
        .ok_or("layer weight arena size overflow")?;
    let w_end = layer
        .weight_offset
        .checked_add(w_arena_len)
        .ok_or("layer weight_offset overflow")?;
    let b_end = layer
        .bias_offset
        .checked_add(layer.padded_out)
        .ok_or("layer bias_offset overflow")?;

    let w_src = mlp
        .weights
        .get(layer.weight_offset..w_end)
        .ok_or("FlatMlp weights arena truncated")?;
    let b_src = mlp
        .biases
        .get(layer.bias_offset..b_end)
        .ok_or("FlatMlp biases arena truncated")?;

    let row_major_len = layer
        .out_dim
        .checked_mul(layer.in_dim)
        .ok_or("row-major weight size overflow")?;
    let mut w_row_major = vec![0.0f32; row_major_len];
    let tile_stride = layer
        .in_dim
        .checked_mul(LANE)
        .ok_or("tile stride overflow")?;

    for r in 0..layer.out_dim {
        let tile = r / LANE;
        let lane = r % LANE;
        let tile_base = tile
            .checked_mul(tile_stride)
            .ok_or("tile offset overflow")?;
        let dst_row = &mut w_row_major[r * layer.in_dim..(r + 1) * layer.in_dim];
        for (k, dst) in dst_row.iter_mut().enumerate() {
            let val = w_src[tile_base + k * LANE + lane];
            if !val.is_finite() {
                return Err("non-finite weight encountered while unpacking FlatMlp");
            }
            *dst = val;
        }
    }

    let mut biases = Vec::with_capacity(layer.out_dim);
    for &b in &b_src[..layer.out_dim] {
        if !b.is_finite() {
            return Err("non-finite bias encountered while unpacking FlatMlp");
        }
        biases.push(b);
    }

    Ok((w_row_major, biases))
}

/// Distills a single `FPINST03` [`FlatMlp`] checkpoint directly into a
/// per-row `i8`-quantized [`DistilledMlp8`].
///
/// When `style` is `Some` and `mlp` has attached rank-4 FiLM adapters, each
/// hidden layer's `(gamma, beta)` modulation is **folded into** the linear
/// weights and biases (`W' = gamma * W`, `b' = gamma * b + beta`) before
/// quantization, giving **zero runtime FiLM overhead** for crowd agents.
pub fn distill_from_flat_mlp(
    mlp: &FlatMlp,
    style: Option<&StyleVector>,
) -> Result<DistilledMlp8, &'static str> {
    if mlp.sizes.len() < 2 {
        return Err("FlatMlp must have at least 2 layer sizes");
    }
    if mlp.layers.len() != mlp.sizes.len() - 1 {
        return Err("FlatMlp layer count does not match sizes");
    }
    if mlp.sizes.iter().any(|&s| s == 0) {
        return Err("FlatMlp contains a zero-sized layer");
    }
    let in_dim = mlp.sizes[0];
    let out_dim = *mlp
        .sizes
        .last()
        .ok_or("FlatMlp sizes unexpectedly empty")?;
    if mlp.mean.len() != in_dim || mlp.scale.len() != in_dim {
        return Err("FlatMlp mean/scale length mismatch");
    }
    if !mlp.mean.iter().all(|v| v.is_finite()) || !mlp.scale.iter().all(|v| v.is_finite()) {
        return Err("FlatMlp mean/scale contains non-finite float");
    }
    if let Some(st) = style
        && !st.as_array().iter().all(|v| v.is_finite())
    {
        return Err("StyleVector contains non-finite float");
    }

    let last = mlp.layers.len() - 1;
    let mut q_layers = Vec::with_capacity(mlp.layers.len());
    let mut max_hidden_dim = 0usize;
    let mut f32_weight_bytes = 0usize;

    for (l, pair) in mlp.sizes.windows(2).enumerate() {
        let layer = &mlp.layers[l];
        if layer.in_dim != pair[0] || layer.out_dim != pair[1] {
            return Err("FlatLayer dimensions do not match FlatMlp::sizes");
        }
        let (mut w_row_major, mut biases) = unpack_flat_layer_row_major(mlp, l)?;
        let layer_f32_bytes = w_row_major
            .len()
            .checked_mul(size_of::<f32>())
            .ok_or("f32 byte count overflow")?;
        f32_weight_bytes = f32_weight_bytes
            .checked_add(layer_f32_bytes)
            .ok_or("total f32 byte count overflow")?;

        if l != last {
            max_hidden_dim = max_hidden_dim.max(layer.out_dim);
            if let (Some(st), Some(ad)) = (style, mlp.adapters().and_then(|list| list.get(l))) {
                if ad.out_dim != layer.out_dim {
                    return Err("StyleAdapter out_dim does not match FlatLayer out_dim");
                }
                validate_adapter_finite(ad)?;
                let mut gamma = vec![1.0f32; layer.out_dim];
                let mut beta = vec![0.0f32; layer.out_dim];
                ad.compute_film(st, &mut gamma, &mut beta);
                for r in 0..layer.out_dim {
                    let g = gamma[r];
                    let b = beta[r];
                    if !g.is_finite() || !b.is_finite() {
                        return Err("non-finite FiLM modulation factor");
                    }
                    let nb = biases[r].mul_add(g, b);
                    if !nb.is_finite() {
                        return Err("non-finite bias after FiLM folding");
                    }
                    biases[r] = nb;
                    let row = &mut w_row_major[r * layer.in_dim..(r + 1) * layer.in_dim];
                    for w in row.iter_mut() {
                        let nw = *w * g;
                        if !nw.is_finite() {
                            return Err("non-finite weight after FiLM folding");
                        }
                        *w = nw;
                    }
                }
            }
        }

        let act = if l == last {
            None
        } else {
            Some(Activation::Silu)
        };
        q_layers.push(QuantizedLayer8::from_row_major_f32(
            layer.in_dim,
            layer.out_dim,
            &w_row_major,
            &biases,
            act,
        ));
    }

    let f32_padded_weight_bytes = mlp
        .weights
        .len()
        .checked_mul(size_of::<f32>())
        .ok_or("padded f32 byte count overflow")?;

    Ok(DistilledMlp8 {
        mlp: QuantizedMlp8 {
            in_mean: mlp.mean.clone(),
            in_scale: mlp.scale.clone(),
            layers: q_layers,
            in_dim,
            out_dim,
            max_hidden_dim,
        },
        folded_style: style.copied(),
        film_bank: None,
        f32_weight_bytes,
        f32_padded_weight_bytes,
    })
}

/// Computes `(mean_deg, max_deg)` joint-rotation error across all 22 humanoid
/// joints comparing `distilled` (evaluated via the real batched-8 kernel) against
/// `flat` (evaluated via `eval_conditioned_into` when `style` is `Some`, else
/// `eval_into`).
///
/// Returns `(0.0, 0.0)` when `inputs` is empty, or `(f32::INFINITY, f32::INFINITY)`
/// if either network does not match the `(IN=18, OUT=132)` body signature.
#[must_use]
pub fn mean_joint_deg_error(
    flat: &FlatMlp,
    distilled: &DistilledMlp8,
    inputs: &[[f32; IN]],
    style: Option<&StyleVector>,
) -> (f32, f32) {
    if inputs.is_empty() {
        return (0.0, 0.0);
    }
    if flat.input_dim() != IN
        || flat.output_dim() != OUT
        || distilled.mlp.in_dim != IN
        || distilled.mlp.out_dim != OUT
        || distilled.mlp.max_hidden_dim > SCRATCH_CAP
    {
        return (f32::INFINITY, f32::INFINITY);
    }

    let mut flat_scratch = MlpScratch::new();
    let mut dist_scratch = DistilledScratch8::new();
    let mut ref_out = [0.0f32; OUT];
    let mut batch_in = [[0.0f32; IN]; 8];
    let mut batch_out = [[0.0f32; OUT]; 8];

    let mut sum_deg = 0.0f64;
    let mut max_deg = 0.0f32;
    let mut count = 0usize;
    let rad_to_deg = 180.0 / PI;

    for chunk in inputs.chunks(8) {
        for lane in 0..8 {
            batch_in[lane] = if lane < chunk.len() {
                chunk[lane]
            } else {
                chunk[0]
            };
        }
        distilled.eval_batch8_with_scratch(&batch_in, &mut dist_scratch, &mut batch_out);

        for (lane, x) in chunk.iter().enumerate() {
            match style {
                Some(st) => flat.eval_conditioned_into(x, st, &mut flat_scratch, &mut ref_out),
                None => flat.eval_into(x, &mut flat_scratch, &mut ref_out),
            }
            let got = &batch_out[lane];
            for j in 0..BODY_JOINTS {
                let s = j * 6;
                let q_ref = instinct::turn(&ref_out[s..s + 6]);
                let q_got = instinct::turn(&got[s..s + 6]);
                let deg = q_ref.angle_between(q_got) * rad_to_deg;
                if deg.is_finite() {
                    sum_deg += f64::from(deg);
                    if deg > max_deg {
                        max_deg = deg;
                    }
                } else {
                    sum_deg += 180.0;
                    max_deg = f32::INFINITY;
                }
                count += 1;
            }
        }
    }

    if count == 0 {
        (0.0, 0.0)
    } else {
        ((sum_deg / count as f64) as f32, max_deg)
    }
}

fn quantize_vec_sym_i8(
    values: impl Iterator<Item = f32>,
    len: usize,
    max_abs: f32,
) -> (Vec<i8>, f32) {
    let mut out = Vec::with_capacity(len);
    if max_abs <= 0.0 {
        out.resize(len, 0);
        return (out, 0.0);
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    for v in values {
        out.push((v * inv_scale).round().clamp(-127.0, 127.0) as i8);
    }
    (out, scale)
}

fn validate_adapter_finite(
    ad: &crate::flow_engine::style_cond::StyleAdapter,
) -> Result<(), &'static str> {
    if !ad.proj_in.iter().flatten().all(|v| v.is_finite())
        || !ad.gamma_basis.iter().all(|v| v.is_finite())
        || !ad.beta_basis.iter().all(|v| v.is_finite())
    {
        return Err("non-finite parameter in StyleAdapter");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow_engine::style_cond;
    use crate::instinct::Instinct;
    use bevy_math::{EulerRot, Quat};

    fn lcg_next(state: &mut u32) -> f32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((*state >> 16) as f32 / 65_536.0) - 0.5
    }

    fn build_synthetic_instinct(hidden: &[usize], weight_amp: f32) -> Instinct {
        let mut sizes = Vec::with_capacity(hidden.len() + 2);
        sizes.push(IN);
        sizes.extend_from_slice(hidden);
        sizes.push(OUT);

        let mut seed = 0x1337_cafe_u32;
        let last = sizes.len() - 2;
        let mut layers = Vec::with_capacity(sizes.len() - 1);
        for (l, pair) in sizes.windows(2).enumerate() {
            let (in_d, out_d) = (pair[0], pair[1]);
            let fan_scale = weight_amp / (in_d as f32).sqrt();
            let w: Vec<f32> = (0..in_d * out_d)
                .map(|_| lcg_next(&mut seed) * 2.0 * fan_scale)
                .collect();
            let b: Vec<f32> = if l == last {
                // Well-conditioned unit 6D rotation axes around varied valid poses.
                let mut out_b = vec![0.0f32; out_d];
                for j in 0..BODY_JOINTS {
                    let q = Quat::from_euler(
                        EulerRot::XYZ,
                        lcg_next(&mut seed) * 0.8,
                        lcg_next(&mut seed) * 0.8,
                        lcg_next(&mut seed) * 0.6,
                    );
                    out_b[j * 6..j * 6 + 6].copy_from_slice(&instinct::axes(q));
                }
                out_b
            } else {
                (0..out_d).map(|_| lcg_next(&mut seed) * 0.25).collect()
            };
            layers.push((w, b));
        }

        Instinct {
            mean: [0.05; IN],
            scale: [1.1; IN],
            sizes,
            layers,
            sources: "synthetic-m1-test".into(),
        }
    }

    fn synthetic_inputs(n: usize) -> Vec<[f32; IN]> {
        let mut seed = 0xdead_beef_u32;
        (0..n)
            .map(|_| core::array::from_fn(|_| lcg_next(&mut seed) * 1.4))
            .collect()
    }

    #[test]
    fn unpack_roundtrip_matches_flat_mlp_on_synthetic_network() {
        let net = build_synthetic_instinct(&[24, 16], 0.35);
        let flat = FlatMlp::try_from_instinct(&net).expect("valid synthetic instinct");

        for (l, (orig_w, orig_b)) in net.layers.iter().enumerate() {
            let (w, b) = unpack_flat_layer_row_major(&flat, l).expect("unpack layer");
            assert_eq!(w, *orig_w, "layer {l} weights must round-trip bit-exactly");
            assert_eq!(b, *orig_b, "layer {l} biases must round-trip bit-exactly");
        }

        let distilled = distill_from_flat_mlp(&flat, None).expect("distill");
        assert_eq!(distilled.mlp.in_dim, IN);
        assert_eq!(distilled.mlp.out_dim, OUT);
        assert_eq!(distilled.f32_weight_bytes, net.layers.iter().map(|(w, _)| w.len() * 4).sum::<usize>());
        assert!(distilled.weight_compression_ratio() > 3.9);

        let inputs = synthetic_inputs(16);
        let (mean_deg, max_deg) = mean_joint_deg_error(&flat, &distilled, &inputs, None);
        assert!(mean_deg < 0.5, "unexpected unpack/int8 mean error: {mean_deg}°");
        assert!(max_deg < 2.0, "unexpected unpack/int8 max error: {max_deg}°");
    }

    #[test]
    fn film_folded_style_changes_output_and_matches_conditioned_flat_mlp() {
        let net = build_synthetic_instinct(&[32, 32], 0.45);
        let flat = FlatMlp::try_from_instinct(&net)
            .expect("valid synthetic instinct")
            .with_prior_adapters(0.18);
        let fatigued = style_cond::fatigued();

        let d_uncond = distill_from_flat_mlp(&flat, None).expect("uncond distill");
        let d_fat = distill_from_flat_mlp(&flat, Some(&fatigued)).expect("fatigued distill");
        assert_eq!(d_fat.folded_style, Some(fatigued));

        let inputs = synthetic_inputs(16);
        let mut batch_in = [[0.0f32; IN]; 8];
        batch_in.copy_from_slice(&inputs[..8]);
        let mut out_u = [[0.0f32; OUT]; 8];
        let mut out_f = [[0.0f32; OUT]; 8];
        d_uncond.eval_batch8_into(&batch_in, &mut out_u);
        d_fat.eval_batch8_into(&batch_in, &mut out_f);

        let diff: f32 = out_u
            .iter()
            .zip(&out_f)
            .flat_map(|(a, b)| a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()))
            .sum();
        assert!(diff > 1.0, "FiLM folding must change output cleanly, diff={diff}");

        let (mean_deg, max_deg) =
            mean_joint_deg_error(&flat, &d_fat, &inputs, Some(&fatigued));
        assert!(
            mean_deg < 1.5,
            "FiLM-folded i8 error exceeded 1.5°: mean={mean_deg}°, max={max_deg}°"
        );
    }

    #[test]
    fn int8_error_under_1_5_deg_on_well_conditioned_network() {
        let net = build_synthetic_instinct(&[64, 64], 0.40);
        let flat = FlatMlp::try_from_instinct(&net).expect("valid synthetic instinct");
        let distilled = distill_from_flat_mlp(&flat, None).expect("distill");
        let inputs = synthetic_inputs(32);

        let (mean_deg, max_deg) = mean_joint_deg_error(&flat, &distilled, &inputs, None);
        assert!(
            mean_deg < 1.5,
            "expected mean_deg < 1.5°, got mean={mean_deg}°, max={max_deg}°"
        );
        assert!(max_deg.is_finite());
    }

    #[test]
    fn distill_rejects_invalid_and_non_finite() {
        let net = build_synthetic_instinct(&[16], 0.3);
        let base = FlatMlp::try_from_instinct(&net).expect("valid synthetic instinct");

        let mut bad_nan = base.clone();
        bad_nan.weights[0] = f32::NAN;
        assert!(distill_from_flat_mlp(&bad_nan, None).is_err());

        let mut bad_inf_bias = base.clone();
        bad_inf_bias.biases[0] = f32::INFINITY;
        assert!(distill_from_flat_mlp(&bad_inf_bias, None).is_err());

        let mut bad_mean = base.clone();
        bad_mean.mean[0] = f32::NAN;
        assert!(distill_from_flat_mlp(&bad_mean, None).is_err());

        let mut bad_zero = base.clone();
        bad_zero.sizes[1] = 0;
        assert!(distill_from_flat_mlp(&bad_zero, None).is_err());

        let mut bad_sizes = base.clone();
        bad_sizes.sizes.truncate(1);
        assert!(distill_from_flat_mlp(&bad_sizes, None).is_err());

        let mut bad_trunc = base.clone();
        bad_trunc.weights.pop();
        assert!(distill_from_flat_mlp(&bad_trunc, None).is_err());

        let mut bad_style = style_cond::neutral();
        bad_style.fatigue = f32::NAN;
        assert!(distill_from_flat_mlp(&base, Some(&bad_style)).is_err());
    }

    #[test]
    fn distilled_film_bank_quantizes_and_dequantizes_compactly() {
        let net = build_synthetic_instinct(&[32, 32], 0.35);
        let flat = FlatMlp::try_from_instinct(&net)
            .expect("valid synthetic instinct")
            .with_prior_adapters(0.15);

        let mut bank = DistilledFilmBank::new();
        bank.push_from_flat_mlp(&flat, "fatigue", &style_cond::fatigued())
            .expect("push fatigue");
        bank.push_from_flat_mlp(&flat, "superhero", &style_cond::superhero())
            .expect("push superhero");
        assert_eq!(bank.len(), 2);
        assert!(!bank.is_empty());
        assert_eq!(bank.byte_size(), 2 * 2 * (32 + 32 + 8));

        let fat_layers = bank.get("fatigue").expect("lookup fatigue");
        assert_eq!(fat_layers.len(), 2);
        let mut g_ref = [0.0f32; 32];
        let mut b_ref = [0.0f32; 32];
        flat.adapters().expect("adapters")[0].compute_film(
            &style_cond::fatigued(),
            &mut g_ref,
            &mut b_ref,
        );
        let mut g_got = [0.0f32; 32];
        let mut b_got = [0.0f32; 32];
        fat_layers[0].dequant_into(&mut g_got, &mut b_got);
        for j in 0..32 {
            assert!((g_got[j] - g_ref[j]).abs() < 5e-3);
            assert!((b_got[j] - b_ref[j]).abs() < 5e-3);
        }
    }

    #[test]
    fn eval_batch8_into_matches_soa_and_rejects_spec_empty() {
        assert!(WGSL_WORKGROUP_SPEC.contains("16,384"));
        let net = build_synthetic_instinct(&[24], 0.3);
        let flat = FlatMlp::try_from_instinct(&net).expect("valid synthetic instinct");
        let distilled = distill_from_flat_mlp(&flat, None).expect("distill");

        let inputs = synthetic_inputs(8);
        let mut batch_in = [[0.0f32; IN]; 8];
        batch_in.copy_from_slice(&inputs);
        let mut out_a = [[0.0f32; OUT]; 8];
        distilled.eval_batch8_into(&batch_in, &mut out_a);

        let mut in_soa = [[0.0f32; 8]; IN];
        for i in 0..IN {
            for lane in 0..8 {
                in_soa[i][lane] = batch_in[lane][i];
            }
        }
        let mut ha = [[0.0f32; 8]; 24];
        let mut hb = [[0.0f32; 8]; 24];
        let mut out_soa = [[0.0f32; 8]; OUT];
        distilled.eval_batch8_soa(&mut in_soa, &mut ha, &mut hb, &mut out_soa);

        for lane in 0..8 {
            for j in 0..OUT {
                assert_eq!(out_a[lane][j], out_soa[j][lane]);
            }
        }
    }
}
