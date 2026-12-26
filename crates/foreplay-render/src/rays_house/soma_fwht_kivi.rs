// SPDX-License-Identifier: MPL-2.0
//! `KIVI + FWHT-64` Quantized Temporal Memory & 4-Sink FP16 Anchor Compression
//! (`foreplay-render::rays_house::soma_fwht_kivi`, `MPL-2.0`, zero `unsafe`).
//!
//! Clean port of the `#![no_std]`/`MPL-2.0` math from `soma-kv-kernel`:
//! - Exact binary-scale involution [`fwht64_inplace`] (`1 / sqrt(64) = 0.125`), spreading
//!   path-tracing firefly outliers uniformly across all 64 coefficients before 4-bit quantization.
//! - KIVI per-channel asymmetric 4-bit key tile ([`KiviKeyTileQ4`]) with fused
//!   zero-materialization dot-product scoring.
//! - Hadamard-rotated 2-group 4-bit value vector ([`KiviValueHad64Q4`]) with single-FWHT readout.
//! - RaysHouse temporal tile specialization ([`Fwht64TemporalTile`]): compresses 8 pixels of
//!   [`TemporalMemory8Ch`] (`32 B/px` = `253.125 MiB` @ 4K!) down to **`52 B` per 8-pixel tile
//!   (`6.5 B/px` = `51.42 MiB` @ 4K — cleanly under WebGPU/Metal's `128 MiB` binding limit!)**
//!   using 4 unquantized FP16 deviation anchor bins + FWHT-64 + 2-group Q4 nibbles.

#![forbid(unsafe_code)]

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};

use crate::rays_house::denoiser::TemporalMemory8Ch;
use crate::rays_house::soma_hologram_rt::{f16_bits_to_f32, f32_to_f16_bits};

/// Transform / tile element count (`8 px × 8 ch = 64 floats`, exact power of two).
pub const FWHT_TILE_DIM: usize = 64;
/// Number of [`TemporalMemory8Ch`] pixels packed into one [`Fwht64TemporalTile`].
pub const TEMPORAL_TILE_PIXELS: usize = 8;
/// Number of scalar channels in [`TemporalMemory8Ch`].
pub const TEMPORAL_CHANNELS: usize = 8;
/// Number of unquantized FP16 anchor sink bins per tile.
pub const ANCHOR_SINK_COUNT: usize = 4;
/// Quantization group size inside the 64-element Hadamard-rotated tile (`2` groups of `32`).
pub const FWHT_GROUP_SIZE: usize = 32;
/// Number of tokens in a KIVI per-channel 4-bit key tile.
pub const KIVI_K_TILE_TOKENS: usize = 64;
/// Exact compressed byte size of one [`Fwht64TemporalTile`] (`6.5 B/px`).
pub const FWHT64_TEMPORAL_TILE_BYTES: usize = 52;
/// Sentinel byte stored in `anchor_indices_packed` when an anchor slot is unused.
pub const ANCHOR_INDEX_UNUSED: u8 = 0xFF;
/// Largest finite IEEE 754 binary16 magnitude (`pack2x16float` clamps here to avoid `Inf`).
pub const F16_MAX_FINITE: f32 = 65_504.0;

/// Replace non-finite scalars with `0.0` and clamp finite values to `[-F16_MAX_FINITE, F16_MAX_FINITE]`.
#[inline]
#[must_use]
fn clamp_f16_finite(val: f32) -> f32 {
    if val.is_finite() {
        val.clamp(-F16_MAX_FINITE, F16_MAX_FINITE)
    } else {
        0.0
    }
}

/// Fast in-place normalized 64-point Walsh–Hadamard Transform (`O(d log d)`, zero multiplies in
/// the butterfly). Exact orthogonal involution: `fwht64_inplace(fwht64_inplace(x)) == x`.
#[inline]
pub fn fwht64_inplace(x: &mut [f32; FWHT_TILE_DIM]) {
    let mut len = 1usize;
    while len < FWHT_TILE_DIM {
        let step = len << 1;
        let mut i = 0usize;
        while i < FWHT_TILE_DIM {
            let mut j = 0usize;
            while j < len {
                let u = x[i + j];
                let v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
                j += 1;
            }
            i += step;
        }
        len = step;
    }
    // 1 / sqrt(64) = 0.125 (exact binary power-of-two scale).
    for v in x.iter_mut() {
        *v *= 0.125;
    }
}

/// Pack two `f32` scalars into one little-endian `f16x2` `u32` (`low = a`, `high = b`),
/// clamping to `[-65504.0, 65504.0]` and replacing non-finite values with `0.0`.
#[inline]
#[must_use]
pub fn pack_f16x2(a: f32, b: f32) -> u32 {
    u32::from(f32_to_f16_bits(clamp_f16_finite(a)))
        | (u32::from(f32_to_f16_bits(clamp_f16_finite(b))) << 16)
}

/// Unpack one little-endian `f16x2` `u32` into `(low, high)` `f32` scalars.
#[inline]
#[must_use]
pub fn unpack_f16x2(word: u32) -> (f32, f32) {
    (
        f16_bits_to_f32((word & 0xFFFF) as u16),
        f16_bits_to_f32((word >> 16) as u16),
    )
}

/// Compute `(uncompressed_bytes, compressed_bytes)` for a `width × height` `TemporalMemory8Ch`
/// surface compressed with [`Fwht64TemporalTile`].
#[must_use]
pub const fn temporal_surface_memory_bytes(width: u32, height: u32) -> (u64, u64) {
    let px = (width as u64) * (height as u64);
    let tiles = px.div_ceil(TEMPORAL_TILE_PIXELS as u64);
    (
        px * (size_of::<TemporalMemory8Ch>() as u64),
        tiles * (FWHT64_TEMPORAL_TILE_BYTES as u64),
    )
}

/// Packed 4-bit per-channel asymmetric key tile (`64` tokens × `64` dims).
/// Mirrors `soma_kv_kernel::PackedKTileQ4`.
#[derive(Clone, Debug)]
pub struct KiviKeyTileQ4 {
    pub valid_tokens: usize,
    pub ch_min: [f32; FWHT_TILE_DIM],
    pub ch_scale: [f32; FWHT_TILE_DIM],
    /// Packed 4-bit unsigned nibbles `[token_idx][ch_pair]` (`64 * 32 = 2,048 B`).
    pub nibbles: [u8; KIVI_K_TILE_TOKENS * (FWHT_TILE_DIM / 2)],
}

impl KiviKeyTileQ4 {
    /// Wire size in bytes with `f16` `(min, scale)` metadata (`2,048 + 256 = 2,304 B`).
    pub const WIRE_BYTES: usize = KIVI_K_TILE_TOKENS * (FWHT_TILE_DIM / 2) + FWHT_TILE_DIM * 4;

    /// Pack up to 64 key vectors using KIVI per-channel asymmetric 4-bit quantization.
    #[must_use]
    pub fn pack(keys: &[[f32; FWHT_TILE_DIM]]) -> Self {
        let n = keys.len().min(KIVI_K_TILE_TOKENS);
        let mut ch_min = [f32::INFINITY; FWHT_TILE_DIM];
        let mut ch_max = [f32::NEG_INFINITY; FWHT_TILE_DIM];

        for row in keys.iter().take(n) {
            for c in 0..FWHT_TILE_DIM {
                let v = row[c];
                if v < ch_min[c] {
                    ch_min[c] = v;
                }
                if v > ch_max[c] {
                    ch_max[c] = v;
                }
            }
        }
        let mut ch_scale = [1e-8_f32; FWHT_TILE_DIM];
        for c in 0..FWHT_TILE_DIM {
            if n == 0 {
                ch_min[c] = 0.0;
            } else {
                let span = ch_max[c] - ch_min[c];
                ch_scale[c] = if span > 1e-8 { span / 15.0 } else { 1e-8 };
            }
        }

        let mut nibbles = [0u8; KIVI_K_TILE_TOKENS * (FWHT_TILE_DIM / 2)];
        for (t, row) in keys.iter().take(n).enumerate() {
            let base = t * (FWHT_TILE_DIM / 2);
            for p in 0..(FWHT_TILE_DIM / 2) {
                let c0 = p * 2;
                let c1 = c0 + 1;
                let q0 = ((row[c0] - ch_min[c0]) / ch_scale[c0] + 0.5) as i32;
                let q1 = ((row[c1] - ch_min[c1]) / ch_scale[c1] + 0.5) as i32;
                let u0 = q0.clamp(0, 15) as u8;
                let u1 = q1.clamp(0, 15) as u8;
                nibbles[base + p] = (u0 & 0x0F) | ((u1 & 0x0F) << 4);
            }
        }

        Self {
            valid_tokens: n,
            ch_min,
            ch_scale,
            nibbles,
        }
    }

    /// Fused `q · k` logit scorer directly over packed 4-bit nibbles (zero FP32 materialization).
    #[inline]
    pub fn score_query(
        &self,
        q: &[f32; FWHT_TILE_DIM],
        scale_attn: f32,
        out_scores: &mut [f32; KIVI_K_TILE_TOKENS],
    ) {
        let mut q_scaled = [0.0_f32; FWHT_TILE_DIM];
        let mut base_bias = 0.0_f32;
        for c in 0..FWHT_TILE_DIM {
            base_bias += q[c] * self.ch_min[c];
            q_scaled[c] = q[c] * self.ch_scale[c];
        }

        for (t, score) in out_scores.iter_mut().take(self.valid_tokens).enumerate() {
            let base = t * (FWHT_TILE_DIM / 2);
            let mut acc = base_bias;
            for p in 0..(FWHT_TILE_DIM / 2) {
                let byte = self.nibbles[base + p];
                let u0 = f32::from(byte & 0x0F);
                let u1 = f32::from((byte >> 4) & 0x0F);
                acc += q_scaled[p * 2] * u0 + q_scaled[p * 2 + 1] * u1;
            }
            *score = acc * scale_attn;
        }
    }
}

/// Packed 4-bit Hadamard-rotated 64-element value vector (`2` groups of `32`).
/// Mirrors `soma_kv_kernel::PackedVTokenHad64Q4`.
#[derive(Clone, Copy, Debug)]
pub struct KiviValueHad64Q4 {
    pub g_min: [f32; 2],
    pub g_scale: [f32; 2],
    pub nibbles: [u8; FWHT_TILE_DIM / 2],
}

impl KiviValueHad64Q4 {
    /// Wire size in bytes with `f16` `(min, scale)` metadata (`32 + 8 = 40 B`).
    pub const WIRE_BYTES: usize = (FWHT_TILE_DIM / 2) + 8;

    /// Rotate via [`fwht64_inplace`] and pack into two asymmetric 4-bit groups of 32 elements.
    #[inline]
    #[must_use]
    pub fn pack(v: &[f32; FWHT_TILE_DIM]) -> Self {
        let mut rot = *v;
        fwht64_inplace(&mut rot);

        let mut g_min = [0.0_f32; 2];
        let mut g_scale = [1e-8_f32; 2];
        let mut nibbles = [0u8; FWHT_TILE_DIM / 2];

        for g in 0..2 {
            let off = g * FWHT_GROUP_SIZE;
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for i in 0..FWHT_GROUP_SIZE {
                let x = rot[off + i];
                if x < mn {
                    mn = x;
                }
                if x > mx {
                    mx = x;
                }
            }
            let sc = if mx - mn > 1e-8 {
                (mx - mn) / 15.0
            } else {
                1e-8
            };
            g_min[g] = mn;
            g_scale[g] = sc;
            for p in 0..(FWHT_GROUP_SIZE / 2) {
                let i0 = off + p * 2;
                let i1 = i0 + 1;
                let u0 = (((rot[i0] - mn) / sc + 0.5) as i32).clamp(0, 15) as u8;
                let u1 = (((rot[i1] - mn) / sc + 0.5) as i32).clamp(0, 15) as u8;
                nibbles[g * (FWHT_GROUP_SIZE / 2) + p] = (u0 & 0x0F) | ((u1 & 0x0F) << 4);
            }
        }

        Self {
            g_min,
            g_scale,
            nibbles,
        }
    }

    /// Accumulate `weight * V_rot` directly in Hadamard space (single inverse FWHT after reduction).
    #[inline]
    pub fn accum_weighted_rotated(&self, weight: f32, acc_rot: &mut [f32; FWHT_TILE_DIM]) {
        for g in 0..2 {
            let off = g * FWHT_GROUP_SIZE;
            let w_min = weight * self.g_min[g];
            let w_sc = weight * self.g_scale[g];
            for p in 0..(FWHT_GROUP_SIZE / 2) {
                let byte = self.nibbles[g * (FWHT_GROUP_SIZE / 2) + p];
                let u0 = f32::from(byte & 0x0F);
                let u1 = f32::from((byte >> 4) & 0x0F);
                acc_rot[off + p * 2] += w_min + w_sc * u0;
                acc_rot[off + p * 2 + 1] += w_min + w_sc * u1;
            }
        }
    }
}

/// GPU-ready `52 B` compressed RaysHouse temporal tile covering `8 px × 8 ch = 64 floats`.
///
/// Memory footprint vs [`TemporalMemory8Ch`] (`32 B/px`):
/// - **`6.5 B/px`** (`4.92×` compression).
/// - At 4K (`3840 × 2160`): **`51.42 MiB`** vs **`253.13 MiB`** uncompressed (fits cleanly inside
///   WebGPU/Metal's `128 MiB` storage binding ceiling!).
///
/// Layout (zero padding, `align(4)`):
/// - `nibbles: [u32; 8]` (`32 B`): 64 packed 4-bit unsigned codes (8 nibbles per `u32`).
/// - `group_min_scale_f16: [u32; 2]` (`8 B`): per-group `(f16 min, f16 scale)` for 2 groups of 32.
/// - `anchor_vals_f16: [u32; 2]` (`8 B`): 4 unquantized `f16` anchor sink values.
/// - `anchor_indices_packed: u32` (`4 B`): 4 element indices (`0..63`, or `0xFF` if unused).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Fwht64TemporalTile {
    pub nibbles: [u32; 8],
    pub group_min_scale_f16: [u32; 2],
    pub anchor_vals_f16: [u32; 2],
    pub anchor_indices_packed: u32,
}

const _: () = assert!(size_of::<Fwht64TemporalTile>() == FWHT64_TEMPORAL_TILE_BYTES);

impl Fwht64TemporalTile {
    /// Bytes stored per [`TemporalMemory8Ch`] pixel (`52 / 8 = 6.5`).
    pub const BYTES_PER_PIXEL: f32 =
        (FWHT64_TEMPORAL_TILE_BYTES as f32) / (TEMPORAL_TILE_PIXELS as f32);

    /// Pack 64 floats with 4 unquantized FP16 deviation anchor bins + FWHT-64 + 2-group Q4.
    #[must_use]
    pub fn pack(vals: &[f32; FWHT_TILE_DIM]) -> Self {
        Self::pack_impl(vals, true)
    }

    /// Pack 64 floats using pure FWHT-64 + 2-group Q4 without anchor extraction (control path
    /// proving FWHT-64 itself suppresses firefly quantization error).
    #[must_use]
    pub fn pack_without_anchors(vals: &[f32; FWHT_TILE_DIM]) -> Self {
        Self::pack_impl(vals, false)
    }

    fn pack_impl(vals: &[f32; FWHT_TILE_DIM], use_anchors: bool) -> Self {
        let mut work = *vals;
        for v in &mut work {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        let mut anchor_idx = [ANCHOR_INDEX_UNUSED; ANCHOR_SINK_COUNT];
        let mut anchor_vals = [0.0_f32; ANCHOR_SINK_COUNT];

        if use_anchors {
            let mut sum = 0.0_f32;
            for &v in &work {
                sum += v;
            }
            let mean = sum * (1.0 / (FWHT_TILE_DIM as f32));

            let mut used = [false; FWHT_TILE_DIM];
            for k in 0..ANCHOR_SINK_COUNT {
                let mut best_i = 0usize;
                let mut best_dev = -1.0_f32;
                for i in 0..FWHT_TILE_DIM {
                    if used[i] {
                        continue;
                    }
                    let dev = (work[i] - mean).abs();
                    if dev > best_dev {
                        best_dev = dev;
                        best_i = i;
                    }
                }
                used[best_i] = true;
                anchor_idx[k] = best_i as u8;
                anchor_vals[k] = clamp_f16_finite(work[best_i]);
                // Smooth-fill outlier slot with mean so removing the spike introduces no step.
                work[best_i] = mean;
            }
        }

        fwht64_inplace(&mut work);

        let mut group_min_scale_f16 = [0u32; 2];
        let mut nibbles = [0u32; 8];
        for g in 0..2 {
            let off = g * FWHT_GROUP_SIZE;
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for i in 0..FWHT_GROUP_SIZE {
                let x = work[off + i];
                if x < mn {
                    mn = x;
                }
                if x > mx {
                    mx = x;
                }
            }
            let span = mx - mn;
            let sc = if span > 1e-8 { span / 15.0 } else { 1e-8 };
            let packed_ms = pack_f16x2(clamp_f16_finite(mn), clamp_f16_finite(sc));
            group_min_scale_f16[g] = packed_ms;
            // Quantize using the exact FP16-rounded metadata that the decoder will read back.
            let (mn_q_raw, sc_q_raw) = unpack_f16x2(packed_ms);
            let mn_q = clamp_f16_finite(mn_q_raw);
            let sc_q_c = clamp_f16_finite(sc_q_raw);
            let sc_q = if sc_q_c > 1e-8 { sc_q_c } else { 1e-8 };
            for i in 0..FWHT_GROUP_SIZE {
                let global_i = off + i;
                let code = (((work[global_i] - mn_q) / sc_q + 0.5) as i32).clamp(0, 15) as u32;
                let word_idx = global_i >> 3;
                let shift = (global_i & 7) * 4;
                nibbles[word_idx] |= code << shift;
            }
        }

        let anchor_vals_f16 = [
            pack_f16x2(anchor_vals[0], anchor_vals[1]),
            pack_f16x2(anchor_vals[2], anchor_vals[3]),
        ];
        let anchor_indices_packed = u32::from(anchor_idx[0])
            | (u32::from(anchor_idx[1]) << 8)
            | (u32::from(anchor_idx[2]) << 16)
            | (u32::from(anchor_idx[3]) << 24);

        Self {
            nibbles,
            group_min_scale_f16,
            anchor_vals_f16,
            anchor_indices_packed,
        }
    }

    /// Unpack back to 64 floats via inverse [`fwht64_inplace`] and restore any FP16 anchor bins.
    #[must_use]
    pub fn unpack(&self) -> [f32; FWHT_TILE_DIM] {
        let mut out = [0.0_f32; FWHT_TILE_DIM];
        for g in 0..2 {
            let (mn, sc) = unpack_f16x2(self.group_min_scale_f16[g]);
            let off = g * FWHT_GROUP_SIZE;
            for i in 0..FWHT_GROUP_SIZE {
                let global_i = off + i;
                let word = self.nibbles[global_i >> 3];
                let code = (word >> ((global_i & 7) * 4)) & 0x0F;
                out[global_i] = mn + sc * (code as f32);
            }
        }

        fwht64_inplace(&mut out);

        let (a0, a1) = unpack_f16x2(self.anchor_vals_f16[0]);
        let (a2, a3) = unpack_f16x2(self.anchor_vals_f16[1]);
        let anchors = [a0, a1, a2, a3];
        for (k, &val) in anchors.iter().enumerate() {
            let idx = ((self.anchor_indices_packed >> (k * 8)) & 0xFF) as usize;
            if idx < FWHT_TILE_DIM {
                out[idx] = val;
            }
        }
        out
    }

    /// Pack 8 [`TemporalMemory8Ch`] records (`256 B`) into one `52 B` [`Fwht64TemporalTile`].
    #[must_use]
    pub fn pack_temporal_8px(pixels: &[TemporalMemory8Ch; TEMPORAL_TILE_PIXELS]) -> Self {
        let mut flat = [0.0_f32; FWHT_TILE_DIM];
        for (p, mem) in pixels.iter().enumerate() {
            let base = p * TEMPORAL_CHANNELS;
            flat[base..base + 4].copy_from_slice(&mem.diff_rgb_history_len);
            flat[base + 4..base + 8].copy_from_slice(&mem.spec_rgb_fast_frames);
        }
        Self::pack(&flat)
    }

    /// Unpack one `52 B` [`Fwht64TemporalTile`] back to 8 [`TemporalMemory8Ch`] records.
    #[must_use]
    pub fn unpack_temporal_8px(&self) -> [TemporalMemory8Ch; TEMPORAL_TILE_PIXELS] {
        let flat = self.unpack();
        let mut pixels = [TemporalMemory8Ch::default(); TEMPORAL_TILE_PIXELS];
        for (p, mem) in pixels.iter_mut().enumerate() {
            let base = p * TEMPORAL_CHANNELS;
            mem.diff_rgb_history_len
                .copy_from_slice(&flat[base..base + 4]);
            mem.spec_rgb_fast_frames
                .copy_from_slice(&flat[base + 4..base + 8]);
        }
        pixels
    }
}

/// Naive 2-group asymmetric Q4 pack/unpack baseline (no FWHT-64, no FP16 anchor sinks) used for
/// RMSE falsification comparisons.
#[must_use]
pub fn naive_q4_pack_unpack_tile(vals: &[f32; FWHT_TILE_DIM]) -> [f32; FWHT_TILE_DIM] {
    let mut out = [0.0_f32; FWHT_TILE_DIM];
    for g in 0..2 {
        let off = g * FWHT_GROUP_SIZE;
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for i in 0..FWHT_GROUP_SIZE {
            let x = vals[off + i];
            if x < mn {
                mn = x;
            }
            if x > mx {
                mx = x;
            }
        }
        let span = mx - mn;
        let sc = if span > 1e-8 { span / 15.0 } else { 1e-8 };
        let (mn_q, sc_q_raw) = unpack_f16x2(pack_f16x2(mn, sc));
        let sc_q = if sc_q_raw > 1e-8 { sc_q_raw } else { 1e-8 };
        for i in 0..FWHT_GROUP_SIZE {
            let code = (((vals[off + i] - mn_q) / sc_q + 0.5) as i32).clamp(0, 15) as f32;
            out[off + i] = mn_q + sc_q * code;
        }
    }
    out
}

/// Uniform block (`16 B`) for [`WGSL_FWHT64_KIVI_PACK_UNPACK`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Fwht64KiviUniforms {
    pub tile_count: u32,
    /// Non-zero enables 4 FP16 deviation anchor sink extraction prior to FWHT-64.
    pub use_anchors: u32,
    pub pad0: u32,
    pub pad1: u32,
}

const _: () = assert!(size_of::<Fwht64KiviUniforms>() == 16);

/// `wgpu 30` WGSL compute shader performing cooperative 64-lane `var<workgroup>` FWHT-64
/// butterfly forward transform, optional 4 FP16 anchor sink extraction, 2-group asymmetric Q4
/// packing into [`Fwht64TemporalTile`], and immediate inverse unpack round-trip verification.
pub const WGSL_FWHT64_KIVI_PACK_UNPACK: &str = r#"
struct Fwht64Uniforms {
    tile_count: u32,
    use_anchors: u32,
    pad0: u32,
    pad1: u32,
};

struct Fwht64TemporalTileGpu {
    nibbles: array<u32, 8>,
    group_min_scale_f16: array<u32, 2>,
    anchor_vals_f16: array<u32, 2>,
    anchor_indices_packed: u32,
};

@group(0) @binding(0) var<uniform> u: Fwht64Uniforms;
@group(0) @binding(1) var<storage, read> in_vals: array<f32>;
@group(0) @binding(2) var<storage, read_write> packed_tiles: array<Fwht64TemporalTileGpu>;
@group(0) @binding(3) var<storage, read_write> out_roundtrip: array<f32>;

var<workgroup> wg_vals: array<f32, 64>;
var<workgroup> wg_scratch: array<f32, 64>;
var<workgroup> wg_codes: array<u32, 64>;
var<workgroup> wg_min: array<f32, 2>;
var<workgroup> wg_scale: array<f32, 2>;
var<workgroup> wg_anchor_vals: array<f32, 4>;
var<workgroup> wg_anchor_idx: array<u32, 4>;

const F16_MAX_FINITE: f32 = 65504.0;

fn clamp_f16_finite(x: f32) -> f32 {
    let is_fin = (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
    let clean = select(0.0, x, is_fin);
    return clamp(clean, -F16_MAX_FINITE, F16_MAX_FINITE);
}

fn pack_f16x2_safe(a: f32, b: f32) -> u32 {
    return pack2x16float(vec2<f32>(clamp_f16_finite(a), clamp_f16_finite(b)));
}

fn fwht64_workgroup(lane: u32) {
    var len = 1u;
    loop {
        if (len >= 64u) {
            break;
        }
        let partner = lane ^ len;
        let u_val = wg_vals[lane];
        let v_val = wg_vals[partner];
        workgroupBarrier();
        if ((lane & len) == 0u) {
            wg_vals[lane] = u_val + v_val;
        } else {
            wg_vals[lane] = v_val - u_val;
        }
        workgroupBarrier();
        len = len << 1u;
    }
    wg_vals[lane] = wg_vals[lane] * 0.125;
    workgroupBarrier();
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tile_idx = wid.x;
    let lane = lid.x;
    let valid = tile_idx < u.tile_count;
    let base_idx = tile_idx * 64u;

    if (valid) {
        let raw = in_vals[base_idx + lane];
        let is_fin = (bitcast<u32>(raw) & 0x7f800000u) != 0x7f800000u;
        wg_vals[lane] = select(0.0, raw, is_fin);
    } else {
        wg_vals[lane] = 0.0;
    }
    workgroupBarrier();

    // Optional top-4 deviation FP16 anchor extraction before FWHT-64.
    if (lane == 0u) {
        if (u.use_anchors != 0u) {
            var sum = 0.0;
            for (var i = 0u; i < 64u; i = i + 1u) {
                sum = sum + wg_vals[i];
            }
            let mean = sum * (1.0 / 64.0);
            var i0 = 255u;
            var i1 = 255u;
            var i2 = 255u;
            var i3 = 255u;
            for (var k = 0u; k < 4u; k = k + 1u) {
                var best_i = 0u;
                var best_dev = -1.0;
                for (var i = 0u; i < 64u; i = i + 1u) {
                    let already = (i == i0) || (i == i1) || (i == i2) || (i == i3);
                    if (!already) {
                        let dev = abs(wg_vals[i] - mean);
                        if (dev > best_dev) {
                            best_dev = dev;
                            best_i = i;
                        }
                    }
                }
                let raw_a = wg_vals[best_i];
                let q_a = unpack2x16float(pack_f16x2_safe(raw_a, 0.0)).x;
                wg_anchor_idx[k] = best_i;
                wg_anchor_vals[k] = clamp_f16_finite(q_a);
                wg_vals[best_i] = mean;
                if (k == 0u) {
                    i0 = best_i;
                } else if (k == 1u) {
                    i1 = best_i;
                } else if (k == 2u) {
                    i2 = best_i;
                } else {
                    i3 = best_i;
                }
            }
        } else {
            for (var k = 0u; k < 4u; k = k + 1u) {
                wg_anchor_idx[k] = 255u;
                wg_anchor_vals[k] = 0.0;
            }
        }
    }
    workgroupBarrier();

    // Forward normalized FWHT-64 butterfly in workgroup SRAM.
    fwht64_workgroup(lane);

    // Parallel min reduction for two 32-element quantization groups.
    wg_scratch[lane] = wg_vals[lane];
    workgroupBarrier();
    var stride = 16u;
    loop {
        if (stride == 0u) {
            break;
        }
        let local_i = lane & 31u;
        let other = min(lane + stride, 63u);
        let a = wg_scratch[lane];
        let b = wg_scratch[other];
        workgroupBarrier();
        if (local_i < stride) {
            wg_scratch[lane] = min(a, b);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lane == 0u) {
        wg_min[0] = wg_scratch[0];
    } else if (lane == 32u) {
        wg_min[1] = wg_scratch[32];
    }
    workgroupBarrier();

    // Parallel max reduction for two 32-element quantization groups.
    wg_scratch[lane] = wg_vals[lane];
    workgroupBarrier();
    stride = 16u;
    loop {
        if (stride == 0u) {
            break;
        }
        let local_i = lane & 31u;
        let other = min(lane + stride, 63u);
        let a = wg_scratch[lane];
        let b = wg_scratch[other];
        workgroupBarrier();
        if (local_i < stride) {
            wg_scratch[lane] = max(a, b);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lane == 0u) {
        let span0 = wg_scratch[0] - wg_min[0];
        let sc0 = select(1e-8, span0 / 15.0, span0 > 1e-8);
        let q0 = unpack2x16float(pack_f16x2_safe(wg_min[0], sc0));
        wg_min[0] = clamp_f16_finite(q0.x);
        let sc0_q = clamp_f16_finite(q0.y);
        wg_scale[0] = select(1e-8, sc0_q, sc0_q > 1e-8);
    } else if (lane == 32u) {
        let span1 = wg_scratch[32] - wg_min[1];
        let sc1 = select(1e-8, span1 / 15.0, span1 > 1e-8);
        let q1 = unpack2x16float(pack_f16x2_safe(wg_min[1], sc1));
        wg_min[1] = clamp_f16_finite(q1.x);
        let sc1_q = clamp_f16_finite(q1.y);
        wg_scale[1] = select(1e-8, sc1_q, sc1_q > 1e-8);
    }
    workgroupBarrier();

    // Quantize each lane to an unsigned 4-bit code in 0..15.
    let grp = lane >> 5u;
    let mn = wg_min[grp];
    let sc = wg_scale[grp];
    let q_f = clamp(floor((wg_vals[lane] - mn) / sc + 0.5), 0.0, 15.0);
    let code = u32(q_f);
    wg_codes[lane] = code;
    workgroupBarrier();

    // Coalesced pack into storage tile.
    if (valid && lane < 8u) {
        let word_base = lane * 8u;
        var word = 0u;
        for (var k = 0u; k < 8u; k = k + 1u) {
            word = word | ((wg_codes[word_base + k] & 0xFu) << (k * 4u));
        }
        packed_tiles[tile_idx].nibbles[lane] = word;
    }
    if (valid && lane < 2u) {
        packed_tiles[tile_idx].group_min_scale_f16[lane] =
            pack_f16x2_safe(wg_min[lane], wg_scale[lane]);
    }
    if (valid && lane == 0u) {
        packed_tiles[tile_idx].anchor_vals_f16[0] =
            pack_f16x2_safe(wg_anchor_vals[0], wg_anchor_vals[1]);
        packed_tiles[tile_idx].anchor_vals_f16[1] =
            pack_f16x2_safe(wg_anchor_vals[2], wg_anchor_vals[3]);
        packed_tiles[tile_idx].anchor_indices_packed =
            (wg_anchor_idx[0] & 0xFFu)
            | ((wg_anchor_idx[1] & 0xFFu) << 8u)
            | ((wg_anchor_idx[2] & 0xFFu) << 16u)
            | ((wg_anchor_idx[3] & 0xFFu) << 24u);
    }

    // Immediate unpack + inverse FWHT-64 round-trip check.
    wg_vals[lane] = mn + sc * f32(code);
    workgroupBarrier();
    fwht64_workgroup(lane);

    if (lane == 0u) {
        for (var k = 0u; k < 4u; k = k + 1u) {
            let idx = wg_anchor_idx[k];
            if (idx < 64u) {
                wg_vals[idx] = wg_anchor_vals[k];
            }
        }
    }
    workgroupBarrier();

    if (valid) {
        out_roundtrip[base_idx + lane] = wg_vals[lane];
    }
}
"#;

const MAX_DISPATCH_TILES: usize = 65_535;
const MIN_POOLED_TILES: u64 = 4;

#[derive(Debug)]
struct Fwht64PooledBuffer {
    buffer: wgpu::Buffer,
    capacity: u64,
    gen_id: u64,
}

impl Fwht64PooledBuffer {
    fn new(
        device: &wgpu::Device,
        label: &str,
        size: u64,
        usage: wgpu::BufferUsages,
        next_gen: &mut u64,
    ) -> Self {
        let capacity = size.max(16).next_multiple_of(16);
        let gen_id = *next_gen;
        *next_gen = next_gen.wrapping_add(1);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: capacity,
            usage,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            capacity,
            gen_id,
        }
    }

    fn ensure_capacity(
        &mut self,
        device: &wgpu::Device,
        label: &str,
        min_bytes: u64,
        usage: wgpu::BufferUsages,
        next_gen: &mut u64,
    ) {
        let needed = min_bytes.max(16).next_multiple_of(16);
        if needed <= self.capacity {
            return;
        }
        let capacity = needed
            .max(self.capacity.saturating_mul(2))
            .next_multiple_of(16);
        let gen_id = *next_gen;
        *next_gen = next_gen.wrapping_add(1);
        self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: capacity,
            usage,
            mapped_at_creation: false,
        });
        self.capacity = capacity;
        self.gen_id = gen_id;
    }
}

#[derive(Debug)]
struct Fwht64GpuBuffers {
    uniforms: Fwht64PooledBuffer,
    in_vals: Fwht64PooledBuffer,
    packed_tiles: Fwht64PooledBuffer,
    out_roundtrip: Fwht64PooledBuffer,
    packed_readback: Fwht64PooledBuffer,
    roundtrip_readback: Fwht64PooledBuffer,
    cached_bind_group: Option<([u64; 4], wgpu::BindGroup)>,
    next_gen: u64,
}

impl Fwht64GpuBuffers {
    fn new(device: &wgpu::Device) -> Self {
        let mut next_gen = 1u64;
        let float_bytes = MIN_POOLED_TILES * (FWHT_TILE_DIM as u64) * (size_of::<f32>() as u64);
        let packed_bytes = MIN_POOLED_TILES * (FWHT64_TEMPORAL_TILE_BYTES as u64);
        let uniforms = Fwht64PooledBuffer::new(
            device,
            "fwht64_kivi_uniforms",
            size_of::<Fwht64KiviUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            &mut next_gen,
        );
        let in_vals = Fwht64PooledBuffer::new(
            device,
            "fwht64_kivi_in_vals",
            float_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            &mut next_gen,
        );
        let packed_tiles = Fwht64PooledBuffer::new(
            device,
            "fwht64_kivi_packed_tiles",
            packed_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            &mut next_gen,
        );
        let out_roundtrip = Fwht64PooledBuffer::new(
            device,
            "fwht64_kivi_out_roundtrip",
            float_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            &mut next_gen,
        );
        let packed_readback = Fwht64PooledBuffer::new(
            device,
            "fwht64_kivi_packed_readback",
            packed_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            &mut next_gen,
        );
        let roundtrip_readback = Fwht64PooledBuffer::new(
            device,
            "fwht64_kivi_roundtrip_readback",
            float_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            &mut next_gen,
        );
        Self {
            uniforms,
            in_vals,
            packed_tiles,
            out_roundtrip,
            packed_readback,
            roundtrip_readback,
            cached_bind_group: None,
            next_gen,
        }
    }
}

#[derive(Debug)]
struct Fwht64GpuPipeline {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

/// Lazy `wgpu 30` compute runner for [`WGSL_FWHT64_KIVI_PACK_UNPACK`] with persistent
/// capacity-keyed pooled buffers and cached bind group (zero per-frame allocations).
#[derive(Debug, Default)]
pub struct Fwht64TemporalGpuRunner {
    pipeline: Option<Fwht64GpuPipeline>,
    buffers: Option<Fwht64GpuBuffers>,
    upload_scratch: Vec<f32>,
}

impl Fwht64TemporalGpuRunner {
    /// Construct an uninitialized runner; GPU pipeline and buffers are created lazily on first use.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Lazily compile [`WGSL_FWHT64_KIVI_PACK_UNPACK`] and initialize pooled buffers.
    pub fn ensure_pipeline(&mut self, device: &wgpu::Device) {
        if self.pipeline.is_none() {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("fwht64_kivi_shader"),
                source: wgpu::ShaderSource::Wgsl(WGSL_FWHT64_KIVI_PACK_UNPACK.into()),
            });
            let bind_group_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("fwht64_kivi_bgl"),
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
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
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
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("fwht64_kivi_pl"),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("fwht64_kivi_pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            self.pipeline = Some(Fwht64GpuPipeline {
                pipeline,
                bind_group_layout,
            });
        }
        if self.buffers.is_none() {
            self.buffers = Some(Fwht64GpuBuffers::new(device));
        }
    }

    /// Pack `tiles` (`8 px` per [`Fwht64TemporalTile`], zero-padded on a partial tail tile),
    /// execute the inverse round-trip on the GPU, and synchronously read back both outputs.
    pub fn run_roundtrip_cpu_sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tiles: &[TemporalMemory8Ch],
        use_anchors: bool,
    ) -> Result<(Vec<Fwht64TemporalTile>, Vec<f32>), String> {
        if tiles.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let tile_count = tiles.len().div_ceil(TEMPORAL_TILE_PIXELS);
        if tile_count > MAX_DISPATCH_TILES {
            return Err(format!(
                "fwht64 tile_count {tile_count} exceeds single-dim dispatch limit {MAX_DISPATCH_TILES}"
            ));
        }

        self.ensure_pipeline(device);
        let pipe = self
            .pipeline
            .as_ref()
            .ok_or_else(|| "fwht64 pipeline failed to initialize".to_string())?;
        let buffers = self
            .buffers
            .as_mut()
            .ok_or_else(|| "fwht64 buffers failed to initialize".to_string())?;

        let total_floats = tile_count * FWHT_TILE_DIM;
        let float_bytes = (total_floats * size_of::<f32>()) as u64;
        let packed_bytes = tile_count * FWHT64_TEMPORAL_TILE_BYTES;
        let packed_copy_bytes = (packed_bytes as u64).next_multiple_of(8);
        let roundtrip_copy_bytes = float_bytes.next_multiple_of(8);

        buffers.in_vals.ensure_capacity(
            device,
            "fwht64_kivi_in_vals",
            float_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            &mut buffers.next_gen,
        );
        buffers.packed_tiles.ensure_capacity(
            device,
            "fwht64_kivi_packed_tiles",
            packed_copy_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            &mut buffers.next_gen,
        );
        buffers.out_roundtrip.ensure_capacity(
            device,
            "fwht64_kivi_out_roundtrip",
            roundtrip_copy_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            &mut buffers.next_gen,
        );
        buffers.packed_readback.ensure_capacity(
            device,
            "fwht64_kivi_packed_readback",
            packed_copy_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            &mut buffers.next_gen,
        );
        buffers.roundtrip_readback.ensure_capacity(
            device,
            "fwht64_kivi_roundtrip_readback",
            roundtrip_copy_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            &mut buffers.next_gen,
        );

        let uniforms = Fwht64KiviUniforms {
            tile_count: tile_count as u32,
            use_anchors: u32::from(use_anchors),
            pad0: 0,
            pad1: 0,
        };
        queue.write_buffer(&buffers.uniforms.buffer, 0, bytemuck::bytes_of(&uniforms));

        if tiles.len().is_multiple_of(TEMPORAL_TILE_PIXELS) {
            queue.write_buffer(&buffers.in_vals.buffer, 0, bytemuck::cast_slice(tiles));
        } else {
            self.upload_scratch.clear();
            self.upload_scratch.resize(total_floats, 0.0);
            for (p, mem) in tiles.iter().enumerate() {
                let base = p * TEMPORAL_CHANNELS;
                self.upload_scratch[base..base + 4].copy_from_slice(&mem.diff_rgb_history_len);
                self.upload_scratch[base + 4..base + 8].copy_from_slice(&mem.spec_rgb_fast_frames);
            }
            queue.write_buffer(
                &buffers.in_vals.buffer,
                0,
                bytemuck::cast_slice(&self.upload_scratch),
            );
        }

        let bg_key = [
            buffers.uniforms.gen_id,
            buffers.in_vals.gen_id,
            buffers.packed_tiles.gen_id,
            buffers.out_roundtrip.gen_id,
        ];
        let needs_rebuild =
            !matches!(buffers.cached_bind_group.as_ref(), Some((k, _)) if *k == bg_key);
        if needs_rebuild {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fwht64_kivi_bg"),
                layout: &pipe.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffers.uniforms.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buffers.in_vals.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: buffers.packed_tiles.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: buffers.out_roundtrip.buffer.as_entire_binding(),
                    },
                ],
            });
            buffers.cached_bind_group = Some((bg_key, bg));
        }
        let bind_group = &buffers
            .cached_bind_group
            .as_ref()
            .ok_or_else(|| "fwht64 bind group missing after creation".to_string())?
            .1;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fwht64_kivi_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fwht64_kivi_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(tile_count as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(
            &buffers.packed_tiles.buffer,
            0,
            &buffers.packed_readback.buffer,
            0,
            packed_copy_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &buffers.out_roundtrip.buffer,
            0,
            &buffers.roundtrip_readback.buffer,
            0,
            roundtrip_copy_bytes,
        );
        queue.submit(Some(encoder.finish()));

        let packed_slice = buffers.packed_readback.buffer.slice(..packed_copy_bytes);
        let rt_slice = buffers
            .roundtrip_readback
            .buffer
            .slice(..roundtrip_copy_bytes);
        let (tx_packed, rx_packed) = std::sync::mpsc::channel();
        let (tx_rt, rx_rt) = std::sync::mpsc::channel();
        packed_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx_packed.send(res);
        });
        rt_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx_rt.send(res);
        });
        if let Err(e) = device.poll(wgpu::PollType::wait_indefinitely()) {
            buffers.packed_readback.buffer.unmap();
            buffers.roundtrip_readback.buffer.unmap();
            return Err(format!("fwht64 device.poll failed: {e:?}"));
        }

        let packed_map = rx_packed
            .recv()
            .map_err(|e| format!("fwht64 packed map_async channel dropped: {e}"))
            .and_then(|r| r.map_err(|e| format!("fwht64 packed map_async failed: {e:?}")));
        let rt_map = rx_rt
            .recv()
            .map_err(|e| format!("fwht64 roundtrip map_async channel dropped: {e}"))
            .and_then(|r| r.map_err(|e| format!("fwht64 roundtrip map_async failed: {e:?}")));

        let packed_res = match packed_map {
            Ok(()) => {
                let res = packed_slice
                    .get_mapped_range()
                    .map(|view| {
                        bytemuck::cast_slice::<u8, Fwht64TemporalTile>(&view[..packed_bytes])
                            .to_vec()
                    })
                    .map_err(|e| format!("fwht64 packed get_mapped_range failed: {e:?}"));
                buffers.packed_readback.buffer.unmap();
                res
            }
            Err(e) => Err(e),
        };
        let rt_res = match rt_map {
            Ok(()) => {
                let res = rt_slice
                    .get_mapped_range()
                    .map(|view| {
                        bytemuck::cast_slice::<u8, f32>(&view[..float_bytes as usize]).to_vec()
                    })
                    .map_err(|e| format!("fwht64 roundtrip get_mapped_range failed: {e:?}"));
                buffers.roundtrip_readback.buffer.unmap();
                res
            }
            Err(e) => Err(e),
        };

        Ok((packed_res?, rt_res?))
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

    fn rmse(a: &[f32; FWHT_TILE_DIM], b: &[f32; FWHT_TILE_DIM]) -> f32 {
        let mut sq = 0.0_f32;
        for i in 0..FWHT_TILE_DIM {
            let d = a[i] - b[i];
            sq += d * d;
        }
        (sq / (FWHT_TILE_DIM as f32)).sqrt()
    }

    #[test]
    fn fwht64_is_exact_involution() {
        let mut state = 0xCAFE_BABE_1234_5678u64;
        let mut orig = [0.0_f32; FWHT_TILE_DIM];
        for slot in &mut orig {
            *slot = lcg_signed(&mut state) * 7.5;
        }
        let mut x = orig;
        fwht64_inplace(&mut x);
        fwht64_inplace(&mut x);
        let max_err = orig
            .iter()
            .zip(x.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-5,
            "FWHT-64 involution max_err must be < 1e-5, got {max_err}"
        );
    }

    #[test]
    fn fwht64_q4_beats_naive_q4_on_firefly_tile() {
        let mut state = 0x2026_1225_0001_u64;
        let mut tile = [0.0_f32; FWHT_TILE_DIM];
        for slot in &mut tile {
            *slot = 0.5 + lcg_signed(&mut state) * 0.45;
        }
        // Inject a 25x path-tracing firefly spike into an 8-ch temporal tile.
        tile[11] = 25.0;

        let naive_rec = naive_q4_pack_unpack_tile(&tile);
        let fwht_no_anchor_rec = Fwht64TemporalTile::pack_without_anchors(&tile).unpack();
        let fwht_anchored_rec = Fwht64TemporalTile::pack(&tile).unpack();

        let err_naive = rmse(&tile, &naive_rec);
        let err_fwht_pure = rmse(&tile, &fwht_no_anchor_rec);
        let err_fwht_anchored = rmse(&tile, &fwht_anchored_rec);

        assert!(
            err_fwht_pure < err_naive,
            "pure FWHT-64 Q4 must beat naive Q4 on 25x firefly: fwht={err_fwht_pure:.5} naive={err_naive:.5}"
        );
        assert!(
            err_fwht_anchored < err_fwht_pure,
            "anchored FWHT-64 Q4 must beat pure FWHT-64 Q4 on 25x firefly: anchored={err_fwht_anchored:.5} pure={err_fwht_pure:.5}"
        );
        assert!(
            Fwht64TemporalTile::BYTES_PER_PIXEL <= 8.0,
            "Fwht64TemporalTile must be <= 8.0 B/px, got {}",
            Fwht64TemporalTile::BYTES_PER_PIXEL
        );

        let (uncomp_4k, comp_4k) = temporal_surface_memory_bytes(3840, 2160);
        assert!(uncomp_4k > 250 * 1024 * 1024);
        assert!(
            comp_4k < 64 * 1024 * 1024,
            "4K compressed temporal memory must fit comfortably under 128 MiB binding limit, got {comp_4k} B"
        );
    }

    #[test]
    fn fwht64_temporal_8px_roundtrip_and_kivi_score() {
        let mut pixels = [TemporalMemory8Ch::default(); TEMPORAL_TILE_PIXELS];
        for (i, p) in pixels.iter_mut().enumerate() {
            let v = (i as f32) * 0.12 + 0.1;
            p.diff_rgb_history_len = [v, v * 0.8, v * 0.6, 8.0];
            p.spec_rgb_fast_frames = [v * 0.3, v * 0.25, v * 0.2, 2.0];
        }
        pixels[3].spec_rgb_fast_frames[0] = 24.0;
        let packed = Fwht64TemporalTile::pack_temporal_8px(&pixels);
        let unpacked = packed.unpack_temporal_8px();
        assert!((unpacked[3].spec_rgb_fast_frames[0] - 24.0).abs() < 0.05);

        let mut keys = [[0.0_f32; FWHT_TILE_DIM]; KIVI_K_TILE_TOKENS];
        let mut state = 999u64;
        for row in &mut keys {
            for slot in row.iter_mut() {
                *slot = lcg_signed(&mut state);
            }
        }
        let k_tile = KiviKeyTileQ4::pack(&keys);
        let mut q = [0.0_f32; FWHT_TILE_DIM];
        for slot in &mut q {
            *slot = lcg_signed(&mut state);
        }
        let mut scores = [0.0_f32; KIVI_K_TILE_TOKENS];
        k_tile.score_query(&q, 0.125, &mut scores);
        assert!(scores.iter().all(|s| s.is_finite()));

        let v_packed = KiviValueHad64Q4::pack(&keys[0]);
        let mut acc = [0.0_f32; FWHT_TILE_DIM];
        v_packed.accum_weighted_rotated(1.0, &mut acc);
        fwht64_inplace(&mut acc);
        assert!(acc.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn wgsl_fwht64_kivi_validates_in_naga() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        let module = wgpu::naga::front::wgsl::parse_str(WGSL_FWHT64_KIVI_PACK_UNPACK)
            .expect("WGSL_FWHT64_KIVI_PACK_UNPACK must parse cleanly in naga");
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        validator
            .validate(&module)
            .expect("WGSL_FWHT64_KIVI_PACK_UNPACK must validate cleanly in naga");
    }

    #[test]
    fn fwht64_kivi_gpu_matches_cpu_on_firefly_temporal_batch() {
        let gpu = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            return;
        };

        let tile_count = 4usize;
        let mut state = 0x5A17_F00D_2026_1226u64;
        let mut pixels = [TemporalMemory8Ch::default(); 32];
        for (i, p) in pixels.iter_mut().enumerate() {
            let base = 0.25 + (i as f32) * 0.03;
            p.diff_rgb_history_len = [
                base + lcg_signed(&mut state) * 0.1,
                base * 0.9 + lcg_signed(&mut state) * 0.1,
                base * 0.7 + lcg_signed(&mut state) * 0.1,
                8.0,
            ];
            p.spec_rgb_fast_frames = [
                base * 0.4 + lcg_signed(&mut state) * 0.08,
                base * 0.3 + lcg_signed(&mut state) * 0.08,
                base * 0.2 + lcg_signed(&mut state) * 0.08,
                2.0,
            ];
        }
        // Tile 1: 250.0 firefly spike.
        pixels[11].spec_rgb_fast_frames[0] = 250.0;
        // Tile 2: 100_000.0 extreme spike (must clamp to +/-65504 f16, never Inf) + NaN.
        pixels[18].diff_rgb_history_len[1] = 100_000.0;
        pixels[21].spec_rgb_fast_frames[2] = f32::NAN;
        // Tile 3: extreme negative spike.
        pixels[27].diff_rgb_history_len[0] = -100_000.0;

        let mut runner = Fwht64TemporalGpuRunner::new();
        runner.ensure_pipeline(device);
        let (gpu_packed, gpu_rt) = runner
            .run_roundtrip_cpu_sync(device, queue, &pixels, true)
            .expect("FWHT-64 KIVI GPU roundtrip must succeed");

        assert_eq!(gpu_packed.len(), tile_count);
        assert_eq!(gpu_rt.len(), tile_count * FWHT_TILE_DIM);
        assert!(
            gpu_rt.iter().all(|v| v.is_finite()),
            "GPU out_roundtrip must contain zero NaN/Inf on extreme spikes + NaN input"
        );

        let mut max_rt_err = 0.0_f32;
        let mut max_unpack_err = 0.0_f32;
        for t in 0..tile_count {
            let chunk: &[TemporalMemory8Ch; TEMPORAL_TILE_PIXELS] = pixels
                [t * TEMPORAL_TILE_PIXELS..(t + 1) * TEMPORAL_TILE_PIXELS]
                .try_into()
                .expect("8 pixels per tile");
            let cpu_packed = Fwht64TemporalTile::pack_temporal_8px(chunk);
            let cpu_unpacked = cpu_packed.unpack();
            let gpu_unpacked = gpu_packed[t].unpack();
            assert!(
                gpu_unpacked.iter().all(|v| v.is_finite()),
                "tile {t}: GPU-packed tile unpacked to non-finite value"
            );
            for i in 0..FWHT_TILE_DIM {
                max_rt_err =
                    max_rt_err.max((gpu_rt[t * FWHT_TILE_DIM + i] - cpu_unpacked[i]).abs());
                max_unpack_err = max_unpack_err.max((gpu_unpacked[i] - cpu_unpacked[i]).abs());
            }
        }
        assert!(
            max_rt_err < 1e-2,
            "GPU out_roundtrip vs CPU unpack max_err must be < 1e-2, got {max_rt_err}"
        );
        assert!(
            max_unpack_err < 1e-2,
            "GPU packed tile vs CPU packed tile max_err must be < 1e-2, got {max_unpack_err}"
        );
    }
}
