// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pure-WGSL `var<workgroup>` 10,000-agent Instinct crowd MLP compute runner.
//!
//! Strictly portable WGSL (`Capabilities::empty()`, **zero** `enable f16;`):
//! - Parses `FPINST03` (`132`-dim) and `FPINST04` (`136`-dim fused pose + phase + foot-contact)
//!   binary weight files directly (standalone, zero `crate::` deps).
//! - Supports fused rank-4 FiLM `StyleVector` (`12`-D) conditioning inside hidden layers with
//!   **zero extra compute passes** (broadcast or per-agent SoA style buffers; default zero-style
//!   is bit-identical to the unconditioned baseline).
//! - Packs dense layer weights as either [`WeightFormat::Int8RowScaled`] (`4×` smaller,
//!   4 signed `i8` per `u32`, tiled `var<workgroup>` **4,352 B** kernel) or
//!   [`WeightFormat::Fp16Packed`] (`2×` smaller, 2 IEEE-754 `f16` per `u32` decoded via
//!   core WGSL `unpack2x16float`, **0 B `var<workgroup>`**, zero barriers, pre-transposed
//!   `[kw][out_row]` contiguous uniform broadcasts on a 2D agent-major dispatch).

#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;

/// Binary magic header for `FPINST03` models.
pub const FPINST03_MAGIC: &[u8; 8] = b"FPINST03";
/// Binary magic header for `FPINST04` fused pose + phase + foot-contact models.
pub const FPINST04_MAGIC: &[u8; 8] = b"FPINST04";

/// Supported `FPINST03` schema version.
pub const FPINST03_VERSION: u32 = 1;
/// Supported `FPINST04` schema version.
pub const FPINST04_VERSION: u32 = 1;

const FLAG_HAS_ADAPTERS: u32 = 1 << 0;
/// `FPINST04` flag indicating optional rank-4 FiLM style adapters are present.
pub const FPINST04_FLAG_HAS_ADAPTERS: u32 = 1 << 0;
/// `FPINST04` required flag confirming the 4-D phase + foot-contact auxiliary head.
pub const FPINST04_FLAG_PHASE_CONTACT_AUX: u32 = 1 << 1;
/// `FPINST04` optional flag indicating per-row int8 quantization stats are present.
pub const FPINST04_FLAG_HAS_ROW_I8_STATS: u32 = 1 << 2;
const FPINST04_KNOWN_FLAGS: u32 =
    FPINST04_FLAG_HAS_ADAPTERS | FPINST04_FLAG_PHASE_CONTACT_AUX | FPINST04_FLAG_HAS_ROW_I8_STATS;
/// Required Metal 4 tile alignment for `FPINST04`'s `tile_pad_out` header field.
pub const FPINST04_METAL4_TILE_ALIGN: usize = 16;

const MAX_LAYERS: usize = 16;
const MAX_SOURCES_BYTES: usize = 1_048_576;
const MAX_METADATA_BYTES: usize = 1_048_576;
const MAX_DIM: usize = 512;

/// Expected Instinct body input feature count.
pub const INSTINCT_IN_DIM: usize = 18;
/// Expected Instinct body pose output count (`22` joints × `6D` ortho6d rotation).
pub const INSTINCT_OUT_DIM: usize = 132;
/// Expected Instinct `FPINST04` auxiliary head count (`sin_phase`, `cos_phase`, L/R foot contact logit).
pub const INSTINCT_AUX_DIM: usize = 4;
/// Expected Instinct `FPINST04` fused output count (`132` pose + `4` aux).
pub const INSTINCT_FUSED_OUT_DIM: usize = INSTINCT_OUT_DIM + INSTINCT_AUX_DIM;
/// Number of body joints represented by [`INSTINCT_OUT_DIM`] (`132 / 6`).
pub const INSTINCT_BODY_JOINTS: usize = 22;
/// Default FiLM conditioning style vector dimensionality.
pub const INSTINCT_STYLE_DIM: usize = 12;
/// Default FiLM conditioning adapter rank.
pub const INSTINCT_STYLE_RANK: usize = 4;
/// Rank-4 FiLM style conditioning vector (`12`-D).
pub type StyleVector = [f32; INSTINCT_STYLE_DIM];

const STYLE_MODE_DISABLED: u32 = 0;
const STYLE_MODE_BROADCAST: u32 = 1;
const STYLE_MODE_PER_AGENT: u32 = 2;

/// Compute workgroup width (`64` threads per workgroup).
pub const WORKGROUP_SIZE: u32 = 64;
/// Agents handled per workgroup for `Fp16Packed` (`64` threads × `1` agent/thread).
pub const FP16_AGENTS_PER_WG: u32 = 64;
/// Output rows tiled per outer pass (`Int8RowScaled`: `8 × vec4<f32>` register accumulators).
#[allow(dead_code)]
pub const OUT_TILE: u32 = 32;
/// Input features loaded per cooperative `var<workgroup>` weight tile (`Int8RowScaled`).
#[allow(dead_code)]
pub const K_TILE: u32 = 64;
/// Total `var<workgroup>` memory bytes used by the `Int8RowScaled` kernel (`4096 + 128 + 128 = 4352 B`).
pub const WORKGROUP_MEMORY_BYTES: usize = 1024 * 4 + 32 * 4 + 32 * 4;
/// Total `var<workgroup>` memory bytes used by the `Fp16Packed` zero-barrier uniform broadcast kernel (`0 B`).
#[allow(dead_code)]
pub const FP16_WORKGROUP_MEMORY_BYTES: usize = 0;

/// Number of timestamp query slots allocated when `TIMESTAMP_QUERY` is enabled
/// (`2` per layer across `3` layers).
const TIMESTAMP_QUERY_COUNT: u32 = 6;
const TIMESTAMP_BUFFER_BYTES: u64 = (TIMESTAMP_QUERY_COUNT as u64) * 8;

/// Weight quantization / packing mode for GPU compute inference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightFormat {
    /// 4 signed `i8` weights packed little-endian per `u32`, with per-row `f32` scale
    /// applied once in the output epilogue (`4×` smaller than `f32`).
    Int8RowScaled,
    /// 2 IEEE-754 `f16` weights packed little-endian per `u32`, decoded via core WGSL
    /// `unpack2x16float` with zero `enable f16;` extension (`2×` smaller than `f32`).
    Fp16Packed,
}

impl WeightFormat {
    /// Short human-readable label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Int8RowScaled => "Int8RowScaled",
            Self::Fp16Packed => "Fp16Packed",
        }
    }
}

/// Metadata for one packed dense layer inside [`InstinctGpuNetwork`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedLayerDesc {
    pub in_dim: usize,
    /// `in_dim` rounded up to a multiple of `4`.
    pub k_pad: usize,
    pub out_dim: usize,
    /// Offset in `u32` words into [`InstinctGpuNetwork::weights_u32`].
    pub w_offset_u32: usize,
    /// Number of packed `u32` words per output row (`k_pad / 4` or `k_pad / 2`).
    pub words_per_row: usize,
    /// Offset in `f32` elements into [`InstinctGpuNetwork::biases`].
    pub b_offset: usize,
    /// Offset in `f32` elements into [`InstinctGpuNetwork::scales`].
    pub s_offset: usize,
}

/// Optional rank-`R` FiLM conditioning adapter attached to one hidden layer.
#[derive(Clone, Debug)]
pub struct FilmAdapter {
    pub rank: usize,
    pub style_dim: usize,
    pub out_dim: usize,
    /// Projection matrix `P` laid out row-major `(rank, style_dim)`.
    pub proj: Vec<f32>,
    /// Multiplicative basis `G` laid out row-major `(rank, out_dim)`.
    pub gamma: Vec<f32>,
    /// Additive basis `B` laid out row-major `(rank, out_dim)`.
    pub beta: Vec<f32>,
}

/// Optional per-row symmetric int8 quantization stats carried by `FPINST04`.
#[derive(Clone, Debug)]
pub struct LayerRowI8Stats {
    pub scales: Vec<f32>,
    pub clips: Vec<f32>,
}

/// Parsed `FPINST03` / `FPINST04` network holding both original `f32` reference
/// parameters (including optional FiLM adapters) and GPU-packed arenas.
#[derive(Clone, Debug)]
pub struct InstinctGpuNetwork {
    format: WeightFormat,
    is_fpinst04: bool,
    #[allow(dead_code)]
    sizes: Vec<usize>,
    pose_out_dim: usize,
    aux_out_dim: usize,
    tile_pad_out_dim: usize,
    #[allow(dead_code)]
    sources: String,
    metadata_json: Option<String>,
    mean: Vec<f32>,
    scale: Vec<f32>,
    /// Original row-major `f32` weights `(out_dim, in_dim)` per layer for CPU reference parity.
    ref_weights: Vec<Vec<f32>>,
    /// Original bias vector `(out_dim)` per layer for CPU reference parity.
    ref_biases: Vec<Vec<f32>>,
    /// Optional FiLM style adapters for hidden layers (`0..layers.len() - 1`).
    adapters: Vec<FilmAdapter>,
    /// Flattened GPU adapter arena `[P, G, B]` per hidden layer.
    adapters_f32: Vec<f32>,
    /// Per-layer offset (in `f32` elements) into `adapters_f32`.
    adapter_offsets: Vec<usize>,
    /// Whether `FPINST04` `FLAG_HAS_ROW_I8_STATS` stats were present and applied.
    has_row_i8_stats: bool,
    /// Packed GPU layer descriptors (`len == 3` for standard Instinct body models).
    pub layers: Vec<PackedLayerDesc>,
    /// Packed GPU weights (`u32` words; `4× i8` or `2× f16`).
    pub weights_u32: Vec<u32>,
    /// Contiguous GPU biases (`f32`).
    pub biases: Vec<f32>,
    /// Contiguous GPU per-row dequantization scales (`f32`; all `1.0` for [`WeightFormat::Fp16Packed`]).
    pub scales: Vec<f32>,
}

impl InstinctGpuNetwork {
    /// Load and pack an `FPINST03` or `FPINST04` network from disk, dispatching on magic header.
    pub fn from_file(path: impl AsRef<Path>, format: WeightFormat) -> Result<Self, String> {
        let p = path.as_ref();
        let data = fs::read(p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
        Self::from_bytes(&data, format)
    }

    /// Parse an `FPINST03` or `FPINST04` byte buffer, dispatching on magic header.
    pub fn from_bytes(bytes: &[u8], format: WeightFormat) -> Result<Self, String> {
        if bytes.starts_with(FPINST04_MAGIC) {
            Self::from_fpinst04_bytes(bytes, format)
        } else if bytes.starts_with(FPINST03_MAGIC) {
            Self::from_fpinst03_bytes(bytes, format)
        } else {
            Err("invalid FPINST03/FPINST04 magic header".to_string())
        }
    }

    /// Load and pack an `FPINST03` network from disk.
    pub fn from_fpinst03_file(
        path: impl AsRef<Path>,
        format: WeightFormat,
    ) -> Result<Self, String> {
        let p = path.as_ref();
        let data = fs::read(p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
        Self::from_fpinst03_bytes(&data, format)
    }

    /// Load and pack an `FPINST04` fused pose+phase+contact network from disk.
    pub fn from_fpinst04_file(
        path: impl AsRef<Path>,
        format: WeightFormat,
    ) -> Result<Self, String> {
        let p = path.as_ref();
        let data = fs::read(p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
        Self::from_fpinst04_bytes(&data, format)
    }

    /// Parse and strictly validate an `FPINST03` byte buffer, packing weights into `format`.
    pub fn from_fpinst03_bytes(bytes: &[u8], format: WeightFormat) -> Result<Self, String> {
        let mut cur = ByteCursor::new(
            bytes
                .strip_prefix(FPINST03_MAGIC)
                .ok_or_else(|| "invalid FPINST03 magic header".to_string())?,
            "FPINST03",
        );

        let version = cur.take_u32()?;
        if version != FPINST03_VERSION {
            return Err(format!("unsupported FPINST03 version {version}"));
        }

        let flags = cur.take_u32()?;
        if (flags & !FLAG_HAS_ADAPTERS) != 0 {
            return Err(format!("unsupported FPINST03 flags 0x{flags:x}"));
        }
        let has_adapters = (flags & FLAG_HAS_ADAPTERS) != 0;

        let count = cur.take_u32()? as usize;
        if !(2..=MAX_LAYERS).contains(&count) {
            return Err(format!("invalid FPINST03 layer count {count}"));
        }

        let mut sizes = Vec::with_capacity(count);
        for _ in 0..count {
            let d = cur.take_u32()? as usize;
            if d == 0 || d > MAX_DIM {
                return Err(format!(
                    "invalid FPINST03 dimension {d} (expected 1..={MAX_DIM})"
                ));
            }
            sizes.push(d);
        }

        let sources_len = cur.take_u32()? as usize;
        if sources_len > MAX_SOURCES_BYTES {
            return Err(format!("invalid FPINST03 sources length {sources_len}"));
        }
        let sources_raw = cur.take(sources_len)?;
        let sources = String::from_utf8(sources_raw.to_vec())
            .map_err(|_| "invalid UTF-8 in FPINST03 sources metadata".to_string())?;

        let (mean, scale, ref_weights, ref_biases, adapters) =
            parse_body_and_adapters(&mut cur, &sizes, has_adapters, false)?;

        if cur.remaining() != 0 {
            return Err(format!(
                "unexpected {} trailing bytes in FPINST03 buffer",
                cur.remaining()
            ));
        }

        let num_layers = count - 1;
        if num_layers != 3 || sizes[0] != INSTINCT_IN_DIM || sizes[3] != INSTINCT_OUT_DIM {
            return Err(format!(
                "expected 3-layer Instinct network ({INSTINCT_IN_DIM}->H->H->{INSTINCT_OUT_DIM}), got {sizes:?}"
            ));
        }

        Self::pack_parsed(
            format,
            false,
            sizes,
            INSTINCT_OUT_DIM,
            0,
            INSTINCT_OUT_DIM,
            sources,
            None,
            mean,
            scale,
            ref_weights,
            ref_biases,
            adapters,
            None,
        )
    }

    /// Parse and strictly validate an `FPINST04` (`136`-dim fused pose+phase+contact)
    /// byte buffer, packing weights into `format`.
    pub fn from_fpinst04_bytes(bytes: &[u8], format: WeightFormat) -> Result<Self, String> {
        let mut cur = ByteCursor::new(
            bytes
                .strip_prefix(FPINST04_MAGIC)
                .ok_or_else(|| "invalid FPINST04 magic header".to_string())?,
            "FPINST04",
        );

        let version = cur.take_u32()?;
        if version != FPINST04_VERSION {
            return Err(format!("unsupported FPINST04 version {version}"));
        }

        let flags = cur.take_u32()?;
        if (flags & !FPINST04_KNOWN_FLAGS) != 0 {
            return Err(format!("unsupported FPINST04 flags 0x{flags:x}"));
        }
        if (flags & FPINST04_FLAG_PHASE_CONTACT_AUX) == 0 {
            return Err("FPINST04 buffer missing required FLAG_PHASE_CONTACT_AUX".to_string());
        }
        let has_adapters = (flags & FPINST04_FLAG_HAS_ADAPTERS) != 0;
        let has_row_i8_stats = (flags & FPINST04_FLAG_HAS_ROW_I8_STATS) != 0;

        let count = cur.take_u32()? as usize;
        if !(2..=MAX_LAYERS).contains(&count) {
            return Err(format!("invalid FPINST04 layer count {count}"));
        }

        let mut sizes = Vec::with_capacity(count);
        for _ in 0..count {
            let d = cur.take_u32()? as usize;
            if d == 0 || d > MAX_DIM {
                return Err(format!(
                    "invalid FPINST04 dimension {d} (expected 1..={MAX_DIM})"
                ));
            }
            sizes.push(d);
        }

        let pose_out = cur.take_u32()? as usize;
        let aux_out = cur.take_u32()? as usize;
        let tile_pad_out = cur.take_u32()? as usize;
        let last_dim = sizes[count - 1];
        if pose_out != INSTINCT_OUT_DIM || aux_out != INSTINCT_AUX_DIM {
            return Err(format!(
                "invalid FPINST04 head contract: pose_out={pose_out}, aux_out={aux_out} (expected {INSTINCT_OUT_DIM}, {INSTINCT_AUX_DIM})"
            ));
        }
        if pose_out.checked_add(aux_out) != Some(last_dim) {
            return Err(format!(
                "FPINST04 head dims ({pose_out} + {aux_out}) do not equal output layer dim {last_dim}"
            ));
        }
        if tile_pad_out < last_dim || !tile_pad_out.is_multiple_of(FPINST04_METAL4_TILE_ALIGN) {
            return Err(format!(
                "invalid FPINST04 tile_pad_out {tile_pad_out} (must be >= {last_dim} and divisible by {FPINST04_METAL4_TILE_ALIGN})"
            ));
        }

        let sources_len = cur.take_u32()? as usize;
        if sources_len > MAX_SOURCES_BYTES {
            return Err(format!("invalid FPINST04 sources length {sources_len}"));
        }
        let sources_raw = cur.take(sources_len)?;
        let sources = String::from_utf8(sources_raw.to_vec())
            .map_err(|_| "invalid UTF-8 in FPINST04 sources metadata".to_string())?;

        let meta_len = cur.take_u32()? as usize;
        if meta_len > MAX_METADATA_BYTES {
            return Err(format!("invalid FPINST04 metadata length {meta_len}"));
        }
        let meta_raw = cur.take(meta_len)?;
        let meta_str = String::from_utf8(meta_raw.to_vec())
            .map_err(|_| "invalid UTF-8 in FPINST04 JSON metadata".to_string())?;
        let meta_val: serde_json::Value = serde_json::from_str(&meta_str)
            .map_err(|e| format!("invalid JSON in FPINST04 metadata: {e}"))?;
        let meta_obj = meta_val
            .as_object()
            .ok_or_else(|| "FPINST04 metadata must be a JSON object".to_string())?;
        if meta_obj
            .get("phase_contact_aux")
            .and_then(serde_json::Value::as_bool)
            != Some(true)
        {
            return Err("FPINST04 metadata missing phase_contact_aux=true".to_string());
        }

        let (mean, scale, ref_weights, ref_biases, adapters) =
            parse_body_and_adapters(&mut cur, &sizes, has_adapters, true)?;

        let num_layers = count - 1;
        let row_i8_stats = if has_row_i8_stats {
            let n_stat_layers = cur.take_u32()? as usize;
            if n_stat_layers != num_layers {
                return Err(format!(
                    "FPINST04 row_i8_stats count mismatch: {n_stat_layers} != {num_layers}"
                ));
            }
            let mut stats = Vec::with_capacity(num_layers);
            for pair in sizes.windows(2) {
                let lo = pair[1];
                let stat_out = cur.take_u32()? as usize;
                if stat_out != lo {
                    return Err(format!(
                        "FPINST04 row_i8_stats out_dim mismatch: {stat_out} != {lo}"
                    ));
                }
                let scales = cur.take_positive_reciprocal_f32_vec(lo)?;
                let clips = cur.take_positive_f32_vec(lo)?;
                stats.push(LayerRowI8Stats { scales, clips });
            }
            Some(stats)
        } else {
            None
        };

        if cur.remaining() != 0 {
            return Err(format!(
                "unexpected {} trailing bytes in FPINST04 buffer",
                cur.remaining()
            ));
        }

        if num_layers != 3 || sizes[0] != INSTINCT_IN_DIM || sizes[3] != INSTINCT_FUSED_OUT_DIM {
            return Err(format!(
                "expected 3-layer FPINST04 network ({INSTINCT_IN_DIM}->H->H->{INSTINCT_FUSED_OUT_DIM}), got {sizes:?}"
            ));
        }

        Self::pack_parsed(
            format,
            true,
            sizes,
            pose_out,
            aux_out,
            tile_pad_out,
            sources,
            Some(meta_str),
            mean,
            scale,
            ref_weights,
            ref_biases,
            adapters,
            row_i8_stats,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_parsed(
        format: WeightFormat,
        is_fpinst04: bool,
        sizes: Vec<usize>,
        pose_out_dim: usize,
        aux_out_dim: usize,
        tile_pad_out_dim: usize,
        sources: String,
        metadata_json: Option<String>,
        mean: Vec<f32>,
        scale: Vec<f32>,
        ref_weights: Vec<Vec<f32>>,
        ref_biases: Vec<Vec<f32>>,
        adapters: Vec<FilmAdapter>,
        row_i8_stats: Option<Vec<LayerRowI8Stats>>,
    ) -> Result<Self, String> {
        let num_layers = sizes.len() - 1;
        let has_row_i8_stats = row_i8_stats.is_some();

        let mut layers = Vec::with_capacity(num_layers);
        let mut weights_u32 = Vec::new();
        let mut biases = Vec::new();
        let mut scales = Vec::new();

        for (l, pair) in sizes.windows(2).enumerate() {
            let (li, lo) = (pair[0], pair[1]);
            let k_pad = li.div_ceil(4) * 4;
            let words_per_row = match format {
                WeightFormat::Int8RowScaled => k_pad / 4,
                WeightFormat::Fp16Packed => k_pad / 2,
            };
            let w_offset_u32 = weights_u32.len();
            let b_offset = biases.len();
            let s_offset = scales.len();

            let w_src = &ref_weights[l];
            biases.extend_from_slice(&ref_biases[l]);

            match format {
                WeightFormat::Int8RowScaled => {
                    let layer_stats = row_i8_stats.as_ref().and_then(|s| s.get(l));
                    for r in 0..lo {
                        let row = &w_src[r * li..(r + 1) * li];
                        let (row_scale, inv_scale, clip_opt) = if let Some(st) = layer_stats {
                            let sc = st.scales[r];
                            (sc, 1.0 / sc, Some(st.clips[r]))
                        } else {
                            let max_abs = row.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
                            if max_abs > 0.0 {
                                (max_abs / 127.0, 127.0 / max_abs, None)
                            } else {
                                (0.0, 0.0, None)
                            }
                        };
                        scales.push(row_scale);
                        for k_base in (0..k_pad).step_by(4) {
                            let mut q = [0u8; 4];
                            for j in 0..4 {
                                let k = k_base + j;
                                if k < li {
                                    let raw_v = match clip_opt {
                                        Some(lim) => row[k].clamp(-lim, lim),
                                        None => row[k],
                                    };
                                    let val =
                                        (raw_v * inv_scale).round().clamp(-127.0, 127.0) as i8;
                                    q[j] = val as u8;
                                }
                            }
                            weights_u32.push(u32::from_le_bytes(q));
                        }
                    }
                }
                WeightFormat::Fp16Packed => {
                    // Store transposed `[kw][out_row]` so zero-barrier SIMD uniform broadcasts
                    // read 32 contiguous `u32` words (one single 128-byte cache line) per k step!
                    scales.resize(scales.len() + lo, 1.0);
                    let num_kw = k_pad / 2;
                    for kw in 0..num_kw {
                        let k0 = kw * 2;
                        let k1 = k0 + 1;
                        for r in 0..lo {
                            let row = &w_src[r * li..(r + 1) * li];
                            let h0 = if k0 < li { f32_to_f16_bits(row[k0]) } else { 0 };
                            let h1 = if k1 < li { f32_to_f16_bits(row[k1]) } else { 0 };
                            weights_u32.push(u32::from(h0) | (u32::from(h1) << 16));
                        }
                    }
                }
            }

            layers.push(PackedLayerDesc {
                in_dim: li,
                k_pad,
                out_dim: lo,
                w_offset_u32,
                words_per_row,
                b_offset,
                s_offset,
            });
        }

        let mut adapters_f32 = Vec::new();
        let mut adapter_offsets = Vec::with_capacity(adapters.len());
        for ad in &adapters {
            adapter_offsets.push(adapters_f32.len());
            adapters_f32.extend_from_slice(&ad.proj);
            adapters_f32.extend_from_slice(&ad.gamma);
            adapters_f32.extend_from_slice(&ad.beta);
        }

        Ok(Self {
            format,
            is_fpinst04,
            sizes,
            pose_out_dim,
            aux_out_dim,
            tile_pad_out_dim,
            sources,
            metadata_json,
            mean,
            scale,
            ref_weights,
            ref_biases,
            adapters,
            adapters_f32,
            adapter_offsets,
            has_row_i8_stats,
            layers,
            weights_u32,
            biases,
            scales,
        })
    }

    /// Total GPU-resident model parameter bytes (packed weights + biases + scales + norm + adapters).
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.weights_u32.len() * 4
            + self.biases.len() * 4
            + self.scales.len() * 4
            + (self.mean.len() + self.scale.len()) * 4
            + self.adapters_f32.len() * 4
    }

    /// Output dimensionality (`132` for `FPINST03`, `136` for `FPINST04`).
    #[inline]
    #[must_use]
    pub fn output_dim(&self) -> usize {
        self.pose_out_dim + self.aux_out_dim
    }

    /// Whether this network was loaded from an `FPINST04` fused pose+phase+contact file.
    #[inline]
    #[must_use]
    pub const fn is_fpinst04(&self) -> bool {
        self.is_fpinst04
    }

    /// Pose head dimensionality (`132`).
    #[inline]
    #[must_use]
    pub const fn pose_out_dim(&self) -> usize {
        self.pose_out_dim
    }

    /// Auxiliary head dimensionality (`0` for `FPINST03`, `4` for `FPINST04`).
    #[inline]
    #[must_use]
    pub const fn aux_out_dim(&self) -> usize {
        self.aux_out_dim
    }

    /// Metal 4 tile-padded output width (`132` for `FPINST03`, multiple of `16` for `FPINST04`).
    #[inline]
    #[must_use]
    pub const fn tile_pad_out_dim(&self) -> usize {
        self.tile_pad_out_dim
    }

    /// Whether FiLM conditioning adapters are present for the hidden layers.
    #[inline]
    #[must_use]
    pub fn has_adapters(&self) -> bool {
        !self.adapters.is_empty()
    }

    /// Whether all hidden layers carry GPU-compatible FiLM adapters (`rank in 1..=4`, `style_dim == 12`).
    #[inline]
    #[must_use]
    pub fn supports_gpu_film(&self) -> bool {
        let hidden_count = self.layers.len().saturating_sub(1);
        self.adapters.len() == hidden_count
            && hidden_count > 0
            && self
                .adapters
                .iter()
                .all(|a| (1..=INSTINCT_STYLE_RANK).contains(&a.rank) && a.style_dim == INSTINCT_STYLE_DIM)
    }

    /// Whether `FPINST04` `FLAG_HAS_ROW_I8_STATS` per-row quantization stats were parsed.
    #[inline]
    #[must_use]
    pub const fn has_row_i8_stats(&self) -> bool {
        self.has_row_i8_stats
    }

    /// Raw validated JSON metadata string when loaded from `FPINST04`.
    #[inline]
    #[must_use]
    pub fn metadata_json(&self) -> Option<&str> {
        self.metadata_json.as_deref()
    }

    /// Packed weight format.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub const fn format(&self) -> WeightFormat {
        self.format
    }

    /// Network layer dimensions (`[18, H, H, 132]` or `[18, H, H, 136]`).
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub fn sizes(&self) -> &[usize] {
        &self.sizes
    }

    /// Model provenance metadata string.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub fn sources(&self) -> &str {
        &self.sources
    }

    /// Exact `f32` CPU reference forward pass returning the full output vector (`132` or `136`),
    /// optionally applying rank-`R` FiLM conditioning inside hidden layers.
    #[must_use]
    pub fn eval_cpu_reference_fused_f32(
        &self,
        input: &[f32; INSTINCT_IN_DIM],
        style: Option<&[f32]>,
    ) -> Vec<f32> {
        let mut a = [0.0_f32; MAX_DIM];
        let mut b = [0.0_f32; MAX_DIM];

        for i in 0..INSTINCT_IN_DIM {
            a[i] = (input[i] - self.mean[i]) * self.scale[i];
        }

        let style_nonzero = style.is_some_and(|s| s.iter().any(|&v| v != 0.0));
        let mut src_is_a = true;
        let last = self.layers.len() - 1;
        for (l, desc) in self.layers.iter().enumerate() {
            let w = &self.ref_weights[l];
            let bias = &self.ref_biases[l];
            let (src, dst): (&[f32], &mut [f32]) = if src_is_a {
                (&a[..desc.in_dim], &mut b[..desc.out_dim])
            } else {
                (&b[..desc.in_dim], &mut a[..desc.out_dim])
            };

            let adapter_opt = if l != last && style_nonzero {
                self.adapters.get(l)
            } else {
                None
            };

            let mut z_buf = [0.0_f32; 64];
            let z_active = if let (Some(ad), Some(s)) = (adapter_opt, style) {
                if s.len() == ad.style_dim && ad.rank <= z_buf.len() {
                    let mut any = false;
                    for r in 0..ad.rank {
                        let p_row = &ad.proj[r * ad.style_dim..(r + 1) * ad.style_dim];
                        let mut acc = 0.0_f32;
                        for (d, &sd) in s.iter().enumerate() {
                            if sd != 0.0 {
                                acc = sd.mul_add(p_row[d], acc);
                            }
                        }
                        z_buf[r] = acc;
                        if acc != 0.0 {
                            any = true;
                        }
                    }
                    any
                } else {
                    false
                }
            } else {
                false
            };

            for r in 0..desc.out_dim {
                let row = &w[r * desc.in_dim..(r + 1) * desc.in_dim];
                let mut acc = bias[r];
                for (k, &wv) in row.iter().enumerate() {
                    acc = wv.mul_add(src[k], acc);
                }
                if z_active && let Some(ad) = adapter_opt {
                    let mut dg = 0.0_f32;
                    let mut db = 0.0_f32;
                    for ar in 0..ad.rank {
                        let zr = z_buf[ar];
                        dg = zr.mul_add(ad.gamma[ar * desc.out_dim + r], dg);
                        db = zr.mul_add(ad.beta[ar * desc.out_dim + r], db);
                    }
                    acc = acc * (1.0 + dg) + db;
                }
                dst[r] = if l != last { exact_silu(acc) } else { acc };
            }
            src_is_a = !src_is_a;
        }

        let out_dim = self.output_dim();
        let out_slice = if src_is_a {
            &a[..out_dim]
        } else {
            &b[..out_dim]
        };
        out_slice.to_vec()
    }

    /// Exact unconditioned `f32` CPU reference forward pass returning the 132-dim pose slice.
    #[must_use]
    pub fn eval_cpu_reference_f32(&self, input: &[f32; INSTINCT_IN_DIM]) -> [f32; INSTINCT_OUT_DIM] {
        let fused = self.eval_cpu_reference_fused_f32(input, None);
        let mut out = [0.0_f32; INSTINCT_OUT_DIM];
        out.copy_from_slice(&fused[..INSTINCT_OUT_DIM]);
        out
    }

    /// Exact FiLM-styled `f32` CPU reference forward pass returning the full output (`132` or `136`).
    #[must_use]
    pub fn eval_cpu_reference_styled_f32(
        &self,
        input: &[f32; INSTINCT_IN_DIM],
        style: &StyleVector,
    ) -> Vec<f32> {
        self.eval_cpu_reference_fused_f32(input, Some(style))
    }

    /// Exact `f32` CPU reference auxiliary head `[sin_phase, cos_phase, L_contact, R_contact]`
    /// for `FPINST04` models (`None` for `FPINST03`).
    #[must_use]
    pub fn eval_cpu_reference_aux_f32(
        &self,
        input: &[f32; INSTINCT_IN_DIM],
        style: Option<&StyleVector>,
    ) -> Option<[f32; INSTINCT_AUX_DIM]> {
        if !self.is_fpinst04 {
            return None;
        }
        let fused = self.eval_cpu_reference_fused_f32(input, style.map(|s| s.as_slice()));
        let slice = fused.get(INSTINCT_OUT_DIM..INSTINCT_FUSED_OUT_DIM)?;
        Some([slice[0], slice[1], slice[2], slice[3]])
    }
}

/// Per-layer FiLM descriptor stored on the runner to keep `upload_inputs` and
/// `set_style_*` ordering independent (single source of truth).
#[derive(Clone, Copy, Debug, Default)]
struct FilmLayerDesc {
    offset_f32: u32,
    rank: u32,
    style_dim: u32,
}

/// GPU compute runner executing 3-layer Instinct MLPs across up to `max_agents`
/// in parallel using cooperatively tiled `var<workgroup>` shared weights.
///
/// Supports both `FPINST03` (`132`-dim) and `FPINST04` (`136`-dim fused pose + phase +
/// foot-contact) models, with optional fused rank-4 FiLM `StyleVector` (`12`-D)
/// conditioning inside hidden layers and zero extra compute passes.
pub struct InstinctCrowdGpuRunner {
    format: WeightFormat,
    is_fpinst04: bool,
    has_adapters: bool,
    supports_gpu_film: bool,
    max_agents: usize,
    agent_stride: usize,
    last_agent_count: AtomicUsize,
    style_mode: u32,
    film_descs: [FilmLayerDesc; 3],
    in_dim: usize,
    out_dim: usize,
    pipeline: wgpu::ComputePipeline,
    bind_groups: [wgpu::BindGroup; 3],
    uniform_buffers: [wgpu::Buffer; 3],
    layers: [PackedLayerDesc; 3],
    input_buffer: wgpu::Buffer,
    style_buffer: wgpu::Buffer,
    output_buffer: wgpu::Buffer,
    readback_buffer: wgpu::Buffer,
    soa_scratch: Vec<f32>,
    style_soa_scratch: Vec<f32>,
    /// Scratch buffers kept alive for the lifetime of the pre-built bind groups.
    _weights_buffer: wgpu::Buffer,
    _biases_buffer: wgpu::Buffer,
    _scales_buffer: wgpu::Buffer,
    _norm_buffer: wgpu::Buffer,
    _adapters_buffer: wgpu::Buffer,
    _scratch_a: wgpu::Buffer,
    _scratch_b: wgpu::Buffer,
    /// Optional timestamp query resources when `Features::TIMESTAMP_QUERY` is enabled.
    timestamp_query_set: Option<wgpu::QuerySet>,
    timestamp_resolve_buffer: Option<wgpu::Buffer>,
    timestamp_readback_buffer: Option<wgpu::Buffer>,
    timestamp_period_ns: f64,
}

impl std::fmt::Debug for InstinctCrowdGpuRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InstinctCrowdGpuRunner")
            .field("format", &self.format)
            .field("is_fpinst04", &self.is_fpinst04)
            .field("max_agents", &self.max_agents)
            .field("out_dim", &self.out_dim)
            .field("style_mode", &self.style_mode)
            .finish()
    }
}

impl InstinctCrowdGpuRunner {
    /// Allocate persistent GPU buffers, upload packed weights (and optional FiLM adapters),
    /// and compile the portable WGSL compute pipeline for `net`.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        net: &InstinctGpuNetwork,
        max_agents: usize,
    ) -> Result<Self, String> {
        if net.layers.len() != 3 {
            return Err(format!("expected 3 layers, got {}", net.layers.len()));
        }
        if max_agents == 0 {
            return Err("max_agents must be >= 1".to_string());
        }

        let layers: [PackedLayerDesc; 3] = [net.layers[0], net.layers[1], net.layers[2]];
        let in_dim = layers[0].in_dim;
        let out_dim = layers[2].out_dim;
        let max_hid = layers[0].out_dim.max(layers[1].out_dim);
        let stride_align = match net.format {
            WeightFormat::Int8RowScaled => WORKGROUP_SIZE as usize,
            WeightFormat::Fp16Packed => FP16_AGENTS_PER_WG as usize,
        };
        let agent_stride = max_agents.div_ceil(stride_align) * stride_align;
        let supports_gpu_film = net.supports_gpu_film();
        let film_descs: [FilmLayerDesc; 3] = if supports_gpu_film {
            [
                FilmLayerDesc {
                    offset_f32: net.adapter_offsets[0] as u32,
                    rank: net.adapters[0].rank as u32,
                    style_dim: net.adapters[0].style_dim as u32,
                },
                FilmLayerDesc {
                    offset_f32: net.adapter_offsets[1] as u32,
                    rank: net.adapters[1].rank as u32,
                    style_dim: net.adapters[1].style_dim as u32,
                },
                FilmLayerDesc::default(),
            ]
        } else {
            [FilmLayerDesc::default(); 3]
        };

        let wgsl = match net.format {
            WeightFormat::Int8RowScaled => INSTINCT_INT8_WGSL,
            WeightFormat::Fp16Packed => INSTINCT_FP16_WGSL,
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(match net.format {
                WeightFormat::Int8RowScaled => "instinct_crowd_int8_shader",
                WeightFormat::Fp16Packed => "instinct_crowd_fp16_shader",
            }),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("instinct_crowd_bgl"),
            entries: &[
                bgl_buffer_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_buffer_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer_entry(4, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer_entry(5, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buffer_entry(7, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer_entry(8, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("instinct_crowd_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(match net.format {
                WeightFormat::Int8RowScaled => "instinct_crowd_int8_pipeline",
                WeightFormat::Fp16Packed => "instinct_crowd_fp16_pipeline",
            }),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let weights_bytes = u32_slice_to_le_bytes(&net.weights_u32);
        let biases_bytes = f32_slice_to_le_bytes(&net.biases);
        let scales_bytes = f32_slice_to_le_bytes(&net.scales);
        let mut norm_vec = Vec::with_capacity(net.mean.len() + net.scale.len());
        norm_vec.extend_from_slice(&net.mean);
        norm_vec.extend_from_slice(&net.scale);
        let norm_bytes = f32_slice_to_le_bytes(&norm_vec);
        let adapters_bytes = if supports_gpu_film {
            f32_slice_to_le_bytes(&net.adapters_f32)
        } else {
            Vec::new()
        };

        let weights_buffer = create_buffer_with_bytes(
            device,
            queue,
            "instinct_weights",
            &weights_bytes,
            wgpu::BufferUsages::STORAGE,
        );
        let biases_buffer = create_buffer_with_bytes(
            device,
            queue,
            "instinct_biases",
            &biases_bytes,
            wgpu::BufferUsages::STORAGE,
        );
        let scales_buffer = create_buffer_with_bytes(
            device,
            queue,
            "instinct_scales",
            &scales_bytes,
            wgpu::BufferUsages::STORAGE,
        );
        let norm_buffer = create_buffer_with_bytes(
            device,
            queue,
            "instinct_norm",
            &norm_bytes,
            wgpu::BufferUsages::STORAGE,
        );
        let adapters_buffer = create_buffer_with_bytes(
            device,
            queue,
            "instinct_film_adapters",
            &adapters_bytes,
            wgpu::BufferUsages::STORAGE,
        );

        let input_bytes = ((in_dim * agent_stride * 4) as u64).max(16);
        let style_bytes = ((INSTINCT_STYLE_DIM * agent_stride * 4) as u64).max(64);
        let scratch_bytes = ((max_hid * agent_stride * 4) as u64).max(16);
        let output_bytes = ((out_dim * agent_stride * 4) as u64).max(16);

        let input_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instinct_input_soa"),
            size: input_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let style_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instinct_style_soa"),
            size: style_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scratch_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instinct_scratch_a"),
            size: scratch_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let scratch_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instinct_scratch_b"),
            size: scratch_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instinct_output_soa"),
            size: output_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instinct_output_readback"),
            size: output_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let u0 = LayerUniforms::for_layer(
            max_agents,
            agent_stride,
            &layers[0],
            true,
            true,
            STYLE_MODE_DISABLED,
            film_descs[0],
        );
        let u1 = LayerUniforms::for_layer(
            max_agents,
            agent_stride,
            &layers[1],
            false,
            true,
            STYLE_MODE_DISABLED,
            film_descs[1],
        );
        let u2 = LayerUniforms::for_layer(
            max_agents,
            agent_stride,
            &layers[2],
            false,
            false,
            STYLE_MODE_DISABLED,
            film_descs[2],
        );

        let ub0 = create_buffer_with_bytes(
            device,
            queue,
            "instinct_u_layer0",
            &u0.to_le_bytes(),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let ub1 = create_buffer_with_bytes(
            device,
            queue,
            "instinct_u_layer1",
            &u1.to_le_bytes(),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let ub2 = create_buffer_with_bytes(
            device,
            queue,
            "instinct_u_layer2",
            &u2.to_le_bytes(),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );

        let make_bg = |label: &str,
                       ub: &wgpu::Buffer,
                       inp: &wgpu::Buffer,
                       out: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &bgl,
                entries: &[
                    buf_entry(0, ub),
                    buf_entry(1, &weights_buffer),
                    buf_entry(2, &biases_buffer),
                    buf_entry(3, &scales_buffer),
                    buf_entry(4, &norm_buffer),
                    buf_entry(5, inp),
                    buf_entry(6, out),
                    buf_entry(7, &adapters_buffer),
                    buf_entry(8, &style_buffer),
                ],
            })
        };

        let bg0 = make_bg("instinct_bg_layer0", &ub0, &input_buffer, &scratch_a);
        let bg1 = make_bg("instinct_bg_layer1", &ub1, &scratch_a, &scratch_b);
        let bg2 = make_bg("instinct_bg_layer2", &ub2, &scratch_b, &output_buffer);

        let has_timestamps = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (timestamp_query_set, timestamp_resolve_buffer, timestamp_readback_buffer) =
            if has_timestamps {
                let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("instinct_ts_queries"),
                    ty: wgpu::QueryType::Timestamp,
                    count: TIMESTAMP_QUERY_COUNT,
                });
                let res = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("instinct_ts_resolve"),
                    size: TIMESTAMP_BUFFER_BYTES,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let rb = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("instinct_ts_readback"),
                    size: TIMESTAMP_BUFFER_BYTES,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                (Some(qs), Some(res), Some(rb))
            } else {
                (None, None, None)
            };

        Ok(Self {
            format: net.format,
            is_fpinst04: net.is_fpinst04,
            has_adapters: net.has_adapters(),
            supports_gpu_film,
            max_agents,
            agent_stride,
            last_agent_count: AtomicUsize::new(max_agents),
            style_mode: STYLE_MODE_DISABLED,
            film_descs,
            in_dim,
            out_dim,
            pipeline,
            bind_groups: [bg0, bg1, bg2],
            uniform_buffers: [ub0, ub1, ub2],
            layers,
            input_buffer,
            style_buffer,
            output_buffer,
            readback_buffer,
            soa_scratch: vec![0.0_f32; in_dim * agent_stride],
            style_soa_scratch: vec![0.0_f32; INSTINCT_STYLE_DIM * agent_stride],
            _weights_buffer: weights_buffer,
            _biases_buffer: biases_buffer,
            _scales_buffer: scales_buffer,
            _norm_buffer: norm_buffer,
            _adapters_buffer: adapters_buffer,
            _scratch_a: scratch_a,
            _scratch_b: scratch_b,
            timestamp_query_set,
            timestamp_resolve_buffer,
            timestamp_readback_buffer,
            timestamp_period_ns: f64::from(queue.get_timestamp_period()),
        })
    }

    /// Output dimensionality (`132` for `FPINST03`, `136` for `FPINST04`).
    #[inline]
    #[must_use]
    pub const fn output_dim(&self) -> usize {
        self.out_dim
    }

    /// Whether this runner executes an `FPINST04` (`136`-dim fused pose+phase+contact) model.
    #[inline]
    #[must_use]
    pub const fn is_fpinst04(&self) -> bool {
        self.is_fpinst04
    }

    /// Whether the bound network carries FiLM style adapters.
    #[inline]
    #[must_use]
    pub const fn has_adapters(&self) -> bool {
        self.has_adapters
    }

    /// Whether the bound network supports GPU fused FiLM conditioning (`rank in 1..=4`, `style_dim == 12`).
    #[inline]
    #[must_use]
    pub const fn supports_gpu_film(&self) -> bool {
        self.supports_gpu_film
    }

    /// Active style conditioning mode (`0` = disabled/zero-style, `1` = broadcast, `2` = per-agent SoA).
    #[inline]
    #[must_use]
    pub const fn style_mode(&self) -> u32 {
        self.style_mode
    }

    /// Disable FiLM conditioning (restores bit-identical unconditioned baseline).
    pub fn clear_style(&mut self, queue: &wgpu::Queue) {
        self.style_mode = STYLE_MODE_DISABLED;
        self.write_layer_uniforms(queue, self.last_agent_count.load(Ordering::Relaxed));
    }

    /// Upload a broadcast `12`-D [`StyleVector`] applied to every dispatched agent inside
    /// hidden layers (zero extra compute passes). An all-zero vector disables FiLM so
    /// output is bit-identical to the unconditioned baseline with zero GPU overhead.
    pub fn set_style_broadcast(
        &mut self,
        queue: &wgpu::Queue,
        style: &StyleVector,
    ) -> Result<(), String> {
        if !style.iter().all(|v| v.is_finite()) {
            return Err("non-finite value in FiLM broadcast StyleVector".to_string());
        }
        if style.iter().all(|&v| v == 0.0) {
            self.clear_style(queue);
            return Ok(());
        }
        if !self.supports_gpu_film {
            return Err(
                "model lacks GPU-compatible FiLM adapters (requires rank 1..=4, style_dim=12)"
                    .to_string(),
            );
        }
        queue.write_buffer(&self.style_buffer, 0, &f32_slice_to_le_bytes(style));
        self.style_mode = STYLE_MODE_BROADCAST;
        self.write_layer_uniforms(queue, self.last_agent_count.load(Ordering::Relaxed));
        Ok(())
    }

    /// Upload per-agent `12`-D [`StyleVector`]s transposed into coalesced SoA layout
    /// (`style[d * agent_stride + agent]`). Agents beyond `styles.len()` receive zero style
    /// (bit-identical unconditioned output). An empty or all-zero slice disables FiLM.
    pub fn set_styles_per_agent(
        &mut self,
        queue: &wgpu::Queue,
        styles: &[StyleVector],
    ) -> Result<(), String> {
        let count = styles.len().min(self.max_agents);
        if count == 0 || styles[..count].iter().all(|s| s.iter().all(|&v| v == 0.0)) {
            self.clear_style(queue);
            return Ok(());
        }
        if !styles[..count]
            .iter()
            .all(|s| s.iter().all(|v| v.is_finite()))
        {
            return Err("non-finite value in per-agent FiLM StyleVector slice".to_string());
        }
        if !self.supports_gpu_film {
            return Err(
                "model lacks GPU-compatible FiLM adapters (requires rank 1..=4, style_dim=12)"
                    .to_string(),
            );
        }

        self.style_soa_scratch.fill(0.0);
        for (agent, st) in styles.iter().take(count).enumerate() {
            for (d, &v) in st.iter().enumerate() {
                self.style_soa_scratch[d * self.agent_stride + agent] = v;
            }
        }
        #[cfg(target_endian = "little")]
        queue.write_buffer(
            &self.style_buffer,
            0,
            bytemuck::cast_slice(&self.style_soa_scratch),
        );
        #[cfg(not(target_endian = "little"))]
        queue.write_buffer(
            &self.style_buffer,
            0,
            &f32_slice_to_le_bytes(&self.style_soa_scratch),
        );

        self.style_mode = STYLE_MODE_PER_AGENT;
        self.write_layer_uniforms(queue, self.last_agent_count.load(Ordering::Relaxed));
        Ok(())
    }

    fn write_layer_uniforms(&self, queue: &wgpu::Queue, agent_count: usize) {
        let sm = if self.supports_gpu_film {
            self.style_mode
        } else {
            STYLE_MODE_DISABLED
        };
        let uniforms = [
            LayerUniforms::for_layer(
                agent_count,
                self.agent_stride,
                &self.layers[0],
                true,
                true,
                sm,
                self.film_descs[0],
            ),
            LayerUniforms::for_layer(
                agent_count,
                self.agent_stride,
                &self.layers[1],
                false,
                true,
                sm,
                self.film_descs[1],
            ),
            LayerUniforms::for_layer(
                agent_count,
                self.agent_stride,
                &self.layers[2],
                false,
                false,
                STYLE_MODE_DISABLED,
                self.film_descs[2],
            ),
        ];
        for (ub, u) in self.uniform_buffers.iter().zip(&uniforms) {
            queue.write_buffer(ub, 0, &u.to_le_bytes());
        }
    }

    /// Whether hardware `TIMESTAMP_QUERY` pass timing is enabled on this runner.
    #[inline]
    #[must_use]
    pub fn supports_timestamps(&self) -> bool {
        self.timestamp_query_set.is_some()
    }

    /// Packed weight format executed by this runner.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub const fn format(&self) -> WeightFormat {
        self.format
    }

    /// Maximum agent capacity configured for this runner.
    #[inline]
    #[must_use]
    pub const fn max_agents(&self) -> usize {
        self.max_agents
    }

    /// Padded SoA agent stride (multiple of `64`).
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub const fn agent_stride(&self) -> usize {
        self.agent_stride
    }

    /// Total `var<workgroup>` shared memory bytes used by the `Int8RowScaled` kernel (`4,352 B`).
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub const fn workgroup_memory_bytes() -> usize {
        WORKGROUP_MEMORY_BYTES
    }

    /// GPU-resident SoA output buffer (`out[feature * agent_stride + agent]`).
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.output_buffer
    }

    /// Upload agent inputs (`&[[f32; 18]]`), transposing into coalesced SoA layout
    /// and updating per-layer `agent_count` uniforms (preserving active FiLM style mode).
    pub fn upload_inputs(&self, queue: &wgpu::Queue, inputs: &[[f32; INSTINCT_IN_DIM]]) {
        let count = inputs.len().min(self.max_agents);
        if count == 0 {
            return;
        }
        let mut soa = vec![0.0_f32; self.in_dim * self.agent_stride];
        for (agent, inp) in inputs.iter().take(count).enumerate() {
            for (feat, &v) in inp.iter().enumerate() {
                soa[feat * self.agent_stride + agent] = v;
            }
        }
        queue.write_buffer(&self.input_buffer, 0, &f32_slice_to_le_bytes(&soa));
        self.last_agent_count.store(count, Ordering::Relaxed);
        self.write_layer_uniforms(queue, count);
    }

    /// Zero-allocation variant of [`Self::upload_inputs`] reusing an internal persistent
    /// SoA staging buffer. On little-endian hosts this performs zero heap allocations per frame.
    pub fn upload_inputs_reuse(&mut self, queue: &wgpu::Queue, inputs: &[[f32; INSTINCT_IN_DIM]]) {
        let count = inputs.len().min(self.max_agents);
        if count == 0 {
            return;
        }
        for (agent, inp) in inputs.iter().take(count).enumerate() {
            for (feat, &v) in inp.iter().enumerate() {
                self.soa_scratch[feat * self.agent_stride + agent] = v;
            }
        }
        #[cfg(target_endian = "little")]
        queue.write_buffer(&self.input_buffer, 0, bytemuck::cast_slice(&self.soa_scratch));
        #[cfg(not(target_endian = "little"))]
        queue.write_buffer(
            &self.input_buffer,
            0,
            &f32_slice_to_le_bytes(&self.soa_scratch),
        );
        self.last_agent_count.store(count, Ordering::Relaxed);
        self.write_layer_uniforms(queue, count);
    }

    /// Encode all 3 Instinct MLP compute passes into `encoder` for `agent_count` agents.
    ///
    /// When [`Self::supports_timestamps`] is `true`, pass-boundary timestamps are recorded
    /// for all 3 layers (resolved via [`Self::resolve_and_read_timestamps_ms`] after submit).
    pub fn dispatch(&self, encoder: &mut wgpu::CommandEncoder, agent_count: usize) {
        let count = agent_count.min(self.max_agents);
        if count == 0 {
            return;
        }
        let (wg_x, wg_y) = match self.format {
            WeightFormat::Int8RowScaled => ((count as u32).div_ceil(WORKGROUP_SIZE), 1u32),
            WeightFormat::Fp16Packed => ((count as u32).div_ceil(FP16_AGENTS_PER_WG), 0u32),
        };
        let pass_labels = [
            "instinct_crowd_layer0",
            "instinct_crowd_layer1",
            "instinct_crowd_layer2",
        ];

        for l in 0..3 {
            let timestamp_writes = self.timestamp_query_set.as_ref().map(|qs| {
                let base = (l as u32) * 2;
                wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(base),
                    end_of_pass_write_index: Some(base + 1),
                }
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(pass_labels[l]),
                timestamp_writes,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_groups[l], &[]);
            if wg_y == 0 {
                // Agent-major Y so all row tiles for the same 64 agents run concurrently
                // and share the exact same 64–128 KiB input slice hot in L1/L2!
                let y_rows = (self.layers[l].out_dim as u32).div_ceil(16);
                pass.dispatch_workgroups(y_rows, wg_x, 1);
            } else {
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
        }
    }

    /// Resolve and read back the GPU timestamp query buffer recorded by the most recent
    /// [`Self::dispatch`], returning `Ok(Some([total_ms, l0_ms, l1_ms, l2_ms]))` when
    /// timestamps are supported and strictly monotonic, or `Ok(None)` otherwise.
    ///
    /// Call **after** the timed dispatch submission has completed so resolve/readback
    /// never pollutes the GPU pass timing.
    pub fn resolve_and_read_timestamps_ms(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Option<[f64; 4]>, String> {
        let (Some(qs), Some(resolve_buf), Some(read_buf)) = (
            self.timestamp_query_set.as_ref(),
            self.timestamp_resolve_buffer.as_ref(),
            self.timestamp_readback_buffer.as_ref(),
        ) else {
            return Ok(None);
        };

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("instinct_ts_resolve_enc"),
        });
        enc.resolve_query_set(qs, 0..TIMESTAMP_QUERY_COUNT, resolve_buf, 0);
        enc.copy_buffer_to_buffer(resolve_buf, 0, read_buf, 0, TIMESTAMP_BUFFER_BYTES);
        queue.submit(Some(enc.finish()));

        let raw = map_and_read_buffer(device, read_buf, TIMESTAMP_BUFFER_BYTES)?;
        if raw.len() < TIMESTAMP_BUFFER_BYTES as usize {
            return Err("timestamp readback buffer truncated".to_string());
        }

        let mut ticks = [0u64; TIMESTAMP_QUERY_COUNT as usize];
        for (i, chunk) in raw.chunks_exact(8).take(ticks.len()).enumerate() {
            ticks[i] = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
        }

        let ns_to_ms = self.timestamp_period_ns * 1e-6;
        if !(ns_to_ms > 0.0 && ns_to_ms.is_finite()) {
            return Ok(None);
        }

        let mut layer_ms = [0.0_f64; 3];
        for l in 0..3 {
            let t0 = ticks[l * 2];
            let t1 = ticks[l * 2 + 1];
            if t1 <= t0 || t0 == 0 {
                return Ok(None);
            }
            layer_ms[l] = ((t1 - t0) as f64) * ns_to_ms;
        }
        if ticks[5] <= ticks[0] {
            return Ok(None);
        }
        let total_ms = ((ticks[5] - ticks[0]) as f64) * ns_to_ms;
        Ok(Some([total_ms, layer_ms[0], layer_ms[1], layer_ms[2]]))
    }

    /// Copy the SoA pose slice (`0..132`) back to host memory and transpose the first
    /// `agent_count` agents into `Vec<[f32; 132]>`. Works on both `FPINST03` and `FPINST04`.
    pub fn read_outputs(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        agent_count: usize,
    ) -> Result<Vec<[f32; INSTINCT_OUT_DIM]>, String> {
        let count = agent_count.min(self.max_agents);
        if count == 0 {
            return Ok(Vec::new());
        }
        let pose_bytes = (INSTINCT_OUT_DIM * self.agent_stride * 4) as u64;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("instinct_output_readback_enc"),
        });
        enc.copy_buffer_to_buffer(&self.output_buffer, 0, &self.readback_buffer, 0, pose_bytes);
        queue.submit(Some(enc.finish()));

        let raw = map_and_read_buffer(device, &self.readback_buffer, pose_bytes)?;
        let expected = INSTINCT_OUT_DIM * self.agent_stride * 4;
        if raw.len() < expected {
            return Err(format!(
                "output readback truncated: got {} bytes, expected {expected}",
                raw.len()
            ));
        }

        let mut out = vec![[0.0_f32; INSTINCT_OUT_DIM]; count];
        for feat in 0..INSTINCT_OUT_DIM {
            let feat_base = feat * self.agent_stride * 4;
            for (agent, dst) in out.iter_mut().enumerate() {
                let off = feat_base + agent * 4;
                dst[feat] = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            }
        }
        Ok(out)
    }

    /// Copy the full SoA output buffer (`132` for `FPINST03`, `136` for `FPINST04`) back
    /// to host memory and transpose the first `agent_count` agents.
    pub fn read_outputs_fused(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        agent_count: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        let count = agent_count.min(self.max_agents);
        if count == 0 {
            return Ok(Vec::new());
        }
        let total_bytes = (self.out_dim * self.agent_stride * 4) as u64;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("instinct_output_fused_readback_enc"),
        });
        enc.copy_buffer_to_buffer(&self.output_buffer, 0, &self.readback_buffer, 0, total_bytes);
        queue.submit(Some(enc.finish()));

        let raw = map_and_read_buffer(device, &self.readback_buffer, total_bytes)?;
        let expected = self.out_dim * self.agent_stride * 4;
        if raw.len() < expected {
            return Err(format!(
                "fused output readback truncated: got {} bytes, expected {expected}",
                raw.len()
            ));
        }

        let mut out = vec![vec![0.0_f32; self.out_dim]; count];
        for feat in 0..self.out_dim {
            let feat_base = feat * self.agent_stride * 4;
            for (agent, dst) in out.iter_mut().enumerate() {
                let off = feat_base + agent * 4;
                dst[feat] = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            }
        }
        Ok(out)
    }

    /// Copy only the 4-D `FPINST04` auxiliary head (`[sin_phase, cos_phase, L_contact, R_contact]`)
    /// starting at feature `132` from the GPU output buffer.
    pub fn read_aux_outputs(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        agent_count: usize,
    ) -> Result<Vec<[f32; INSTINCT_AUX_DIM]>, String> {
        if !self.is_fpinst04 || self.out_dim < INSTINCT_FUSED_OUT_DIM {
            return Err("read_aux_outputs requires an FPINST04 (136-dim) model".to_string());
        }
        let count = agent_count.min(self.max_agents);
        if count == 0 {
            return Ok(Vec::new());
        }
        let src_offset = (INSTINCT_OUT_DIM * self.agent_stride * 4) as u64;
        let aux_bytes = (INSTINCT_AUX_DIM * self.agent_stride * 4) as u64;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("instinct_aux_readback_enc"),
        });
        enc.copy_buffer_to_buffer(
            &self.output_buffer,
            src_offset,
            &self.readback_buffer,
            0,
            aux_bytes,
        );
        queue.submit(Some(enc.finish()));

        let raw = map_and_read_buffer(device, &self.readback_buffer, aux_bytes)?;
        let expected = INSTINCT_AUX_DIM * self.agent_stride * 4;
        if raw.len() < expected {
            return Err(format!(
                "aux readback truncated: got {} bytes, expected {expected}",
                raw.len()
            ));
        }

        let mut out = vec![[0.0_f32; INSTINCT_AUX_DIM]; count];
        for aux_i in 0..INSTINCT_AUX_DIM {
            let feat_base = aux_i * self.agent_stride * 4;
            for (agent, dst) in out.iter_mut().enumerate() {
                let off = feat_base + agent * 4;
                dst[aux_i] =
                    f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            }
        }
        Ok(out)
    }
}

/// Compute exact SO(3) geodesic angle error `(mean_deg, max_deg)` over all 22 6D-ortho6d
/// body joints between two `[f32; 132]` pose predictions.
#[must_use]
pub fn pose_joint_deg_error(
    reference: &[f32; INSTINCT_OUT_DIM],
    got: &[f32; INSTINCT_OUT_DIM],
) -> (f64, f64) {
    let mut per_joint = [0.0_f64; INSTINCT_BODY_JOINTS];
    pose_joint_deg_errors_into(reference, got, &mut per_joint)
}

/// Write exact per-joint SO(3) geodesic errors (degrees) into `out_degs` and return
/// `(mean_deg, max_deg)`.
pub fn pose_joint_deg_errors_into(
    reference: &[f32; INSTINCT_OUT_DIM],
    got: &[f32; INSTINCT_OUT_DIM],
    out_degs: &mut [f64; INSTINCT_BODY_JOINTS],
) -> (f64, f64) {
    let mut sum_deg = 0.0_f64;
    let mut max_deg = 0.0_f64;
    let rad_to_deg = 180.0_f64 / std::f64::consts::PI;

    for (j, slot) in out_degs.iter_mut().enumerate() {
        let s = j * 6;
        let r_ref = ortho6d_to_mat3(&reference[s..s + 6]);
        let r_got = ortho6d_to_mat3(&got[s..s + 6]);
        let mut trace = 0.0_f64;
        for col in 0..3 {
            trace += f64::from(r_ref[col][0]) * f64::from(r_got[col][0])
                + f64::from(r_ref[col][1]) * f64::from(r_got[col][1])
                + f64::from(r_ref[col][2]) * f64::from(r_got[col][2]);
        }
        let deg = if trace.is_finite() {
            ((trace - 1.0) * 0.5).clamp(-1.0, 1.0).acos() * rad_to_deg
        } else {
            180.0
        };
        *slot = deg;
        sum_deg += deg;
        if deg > max_deg {
            max_deg = deg;
        }
    }
    (sum_deg / (INSTINCT_BODY_JOINTS as f64), max_deg)
}

// ---------------------------------------------------------------------------
// Portable WGSL Compute Shaders (NO `enable f16;`, 4,352 B var<workgroup>)
// ---------------------------------------------------------------------------

/// `Int8RowScaled` compute shader (`4× i8` packed per `u32`, `4,352 B` workgroup memory).
pub const INSTINCT_INT8_WGSL: &str = r#"
struct LayerUniforms {
    agent_count: u32,
    agent_stride: u32,
    in_dim: u32,
    k_pad: u32,
    out_dim: u32,
    w_offset: u32,
    words_per_row: u32,
    b_offset: u32,
    s_offset: u32,
    apply_input_norm: u32,
    apply_silu: u32,
    style_mode: u32,
    film_offset: u32,
    film_rank: u32,
    style_dim: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u_layer: LayerUniforms;
@group(0) @binding(1) var<storage, read> b_weights: array<u32>;
@group(0) @binding(2) var<storage, read> b_biases: array<f32>;
@group(0) @binding(3) var<storage, read> b_scales: array<f32>;
@group(0) @binding(4) var<storage, read> b_norm: array<f32>;
@group(0) @binding(5) var<storage, read> b_in: array<f32>;
@group(0) @binding(6) var<storage, read_write> b_out: array<f32>;
@group(0) @binding(7) var<storage, read> b_adapters: array<f32>;
@group(0) @binding(8) var<storage, read> b_styles: array<f32>;

// 1024 * 4 B + 32 * 4 B + 32 * 4 B = 4,352 B (<= 16 KiB everywhere)
var<workgroup> w_shared: array<u32, 1024>;
var<workgroup> b_shared: array<f32, 32>;
var<workgroup> s_shared: array<f32, 32>;

fn unpack4x_i8_f32(p: u32) -> vec4<f32> {
    let s = bitcast<i32>(p);
    return vec4<f32>(
        f32(extractBits(s, 0u, 8u)),
        f32(extractBits(s, 8u, 8u)),
        f32(extractBits(s, 16u, 8u)),
        f32(extractBits(s, 24u, 8u))
    );
}

fn silu(x: f32) -> f32 {
    let xc = clamp(x, -80.0, 80.0);
    return x / (1.0 + exp(-xc));
}

fn compute_film_z(agent: u32) -> vec4<f32> {
    if (u_layer.style_mode == 0u || u_layer.film_rank == 0u) {
        return vec4<f32>(0.0);
    }
    let p_off = u_layer.film_offset;
    let sdim = u_layer.style_dim;
    let rank = u_layer.film_rank;
    let stride = u_layer.agent_stride;
    var z = vec4<f32>(0.0);
    if (u_layer.style_mode == 1u) {
        for (var d = 0u; d < sdim; d += 1u) {
            let sd = b_styles[d];
            if (sd != 0.0) {
                z.x += sd * b_adapters[p_off + d];
                if (rank > 1u) { z.y += sd * b_adapters[p_off + sdim + d]; }
                if (rank > 2u) { z.z += sd * b_adapters[p_off + sdim * 2u + d]; }
                if (rank > 3u) { z.w += sd * b_adapters[p_off + sdim * 3u + d]; }
            }
        }
    } else {
        for (var d = 0u; d < sdim; d += 1u) {
            let sd = b_styles[d * stride + agent];
            if (sd != 0.0) {
                z.x += sd * b_adapters[p_off + d];
                if (rank > 1u) { z.y += sd * b_adapters[p_off + sdim + d]; }
                if (rank > 2u) { z.z += sd * b_adapters[p_off + sdim * 2u + d]; }
                if (rank > 3u) { z.w += sd * b_adapters[p_off + sdim * 3u + d]; }
            }
        }
    }
    return z;
}

fn apply_film(gr: u32, v: f32, z: vec4<f32>) -> f32 {
    let rank = u_layer.film_rank;
    let sdim = u_layer.style_dim;
    let out_dim = u_layer.out_dim;
    let g_off = u_layer.film_offset + rank * sdim;
    let b_off = g_off + rank * out_dim;
    var dg = z.x * b_adapters[g_off + gr];
    var db = z.x * b_adapters[b_off + gr];
    if (rank > 1u) {
        dg += z.y * b_adapters[g_off + out_dim + gr];
        db += z.y * b_adapters[b_off + out_dim + gr];
    }
    if (rank > 2u) {
        dg += z.z * b_adapters[g_off + out_dim * 2u + gr];
        db += z.z * b_adapters[b_off + out_dim * 2u + gr];
    }
    if (rank > 3u) {
        dg += z.w * b_adapters[g_off + out_dim * 3u + gr];
        db += z.w * b_adapters[b_off + out_dim * 3u + gr];
    }
    return v * (1.0 + dg) + db;
}

fn load_in(k: u32, agent: u32, is_active: bool) -> f32 {
    if (!is_active || k >= u_layer.in_dim) {
        return 0.0;
    }
    let v = b_in[k * u_layer.agent_stride + agent];
    if (u_layer.apply_input_norm != 0u) {
        return (v - b_norm[k]) * b_norm[u_layer.in_dim + k];
    }
    return v;
}

fn store_out(gr: u32, lr: u32, acc: f32, agent: u32, is_active: bool, z: vec4<f32>, has_z: bool) {
    if (!is_active || gr >= u_layer.out_dim) {
        return;
    }
    var v = acc * s_shared[lr] + b_shared[lr];
    if (has_z) {
        v = apply_film(gr, v, z);
    }
    if (u_layer.apply_silu != 0u) {
        v = silu(v);
    }
    b_out[gr * u_layer.agent_stride + agent] = v;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let agent = wid_v.x * 64u + lid;
    let is_active = agent < u_layer.agent_count;
    var film_z = vec4<f32>(0.0);
    if (is_active && u_layer.style_mode != 0u) {
        film_z = compute_film_z(agent);
    }
    let has_z = (u_layer.style_mode != 0u)
        && ((film_z.x != 0.0) || (film_z.y != 0.0) || (film_z.z != 0.0) || (film_z.w != 0.0));

    for (var row_base = 0u; row_base < u_layer.out_dim; row_base += 32u) {
        if (lid < 32u) {
            let gr = row_base + lid;
            if (gr < u_layer.out_dim) {
                b_shared[lid] = b_biases[u_layer.b_offset + gr];
                s_shared[lid] = b_scales[u_layer.s_offset + gr];
            } else {
                b_shared[lid] = 0.0;
                s_shared[lid] = 0.0;
            }
        }

        var a0 = vec4<f32>(0.0);
        var a1 = vec4<f32>(0.0);
        var a2 = vec4<f32>(0.0);
        var a3 = vec4<f32>(0.0);
        var a4 = vec4<f32>(0.0);
        var a5 = vec4<f32>(0.0);
        var a6 = vec4<f32>(0.0);
        var a7 = vec4<f32>(0.0);

        for (var k_base = 0u; k_base < u_layer.k_pad; k_base += 64u) {
            let kw_base = k_base >> 2u;
            // Cooperatively load 32 rows x 16 u32 words (64 i8 inputs) transposed as [lw][lr].
            for (var idx = lid; idx < 512u; idx += 64u) {
                let lr = idx >> 4u;
                let lw = idx & 15u;
                let gr = row_base + lr;
                let gw = kw_base + lw;
                var word = 0u;
                if (gr < u_layer.out_dim && gw < u_layer.words_per_row) {
                    word = b_weights[u_layer.w_offset + gr * u_layer.words_per_row + gw];
                }
                w_shared[lw * 32u + lr] = word;
            }
            workgroupBarrier();

            let k_chunk = min(64u, u_layer.k_pad - k_base);
            for (var lk = 0u; lk < k_chunk; lk += 4u) {
                let gk = k_base + lk;
                let xv = vec4<f32>(
                    load_in(gk + 0u, agent, is_active),
                    load_in(gk + 1u, agent, is_active),
                    load_in(gk + 2u, agent, is_active),
                    load_in(gk + 3u, agent, is_active),
                );
                let wb = (lk >> 2u) * 32u;

                a0.x += dot(unpack4x_i8_f32(w_shared[wb + 0u]), xv);
                a0.y += dot(unpack4x_i8_f32(w_shared[wb + 1u]), xv);
                a0.z += dot(unpack4x_i8_f32(w_shared[wb + 2u]), xv);
                a0.w += dot(unpack4x_i8_f32(w_shared[wb + 3u]), xv);

                a1.x += dot(unpack4x_i8_f32(w_shared[wb + 4u]), xv);
                a1.y += dot(unpack4x_i8_f32(w_shared[wb + 5u]), xv);
                a1.z += dot(unpack4x_i8_f32(w_shared[wb + 6u]), xv);
                a1.w += dot(unpack4x_i8_f32(w_shared[wb + 7u]), xv);

                a2.x += dot(unpack4x_i8_f32(w_shared[wb + 8u]), xv);
                a2.y += dot(unpack4x_i8_f32(w_shared[wb + 9u]), xv);
                a2.z += dot(unpack4x_i8_f32(w_shared[wb + 10u]), xv);
                a2.w += dot(unpack4x_i8_f32(w_shared[wb + 11u]), xv);

                a3.x += dot(unpack4x_i8_f32(w_shared[wb + 12u]), xv);
                a3.y += dot(unpack4x_i8_f32(w_shared[wb + 13u]), xv);
                a3.z += dot(unpack4x_i8_f32(w_shared[wb + 14u]), xv);
                a3.w += dot(unpack4x_i8_f32(w_shared[wb + 15u]), xv);

                a4.x += dot(unpack4x_i8_f32(w_shared[wb + 16u]), xv);
                a4.y += dot(unpack4x_i8_f32(w_shared[wb + 17u]), xv);
                a4.z += dot(unpack4x_i8_f32(w_shared[wb + 18u]), xv);
                a4.w += dot(unpack4x_i8_f32(w_shared[wb + 19u]), xv);

                a5.x += dot(unpack4x_i8_f32(w_shared[wb + 20u]), xv);
                a5.y += dot(unpack4x_i8_f32(w_shared[wb + 21u]), xv);
                a5.z += dot(unpack4x_i8_f32(w_shared[wb + 22u]), xv);
                a5.w += dot(unpack4x_i8_f32(w_shared[wb + 23u]), xv);

                a6.x += dot(unpack4x_i8_f32(w_shared[wb + 24u]), xv);
                a6.y += dot(unpack4x_i8_f32(w_shared[wb + 25u]), xv);
                a6.z += dot(unpack4x_i8_f32(w_shared[wb + 26u]), xv);
                a6.w += dot(unpack4x_i8_f32(w_shared[wb + 27u]), xv);

                a7.x += dot(unpack4x_i8_f32(w_shared[wb + 28u]), xv);
                a7.y += dot(unpack4x_i8_f32(w_shared[wb + 29u]), xv);
                a7.z += dot(unpack4x_i8_f32(w_shared[wb + 30u]), xv);
                a7.w += dot(unpack4x_i8_f32(w_shared[wb + 31u]), xv);
            }
            workgroupBarrier();
        }

        store_out(row_base + 0u, 0u, a0.x, agent, is_active, film_z, has_z);
        store_out(row_base + 1u, 1u, a0.y, agent, is_active, film_z, has_z);
        store_out(row_base + 2u, 2u, a0.z, agent, is_active, film_z, has_z);
        store_out(row_base + 3u, 3u, a0.w, agent, is_active, film_z, has_z);

        store_out(row_base + 4u, 4u, a1.x, agent, is_active, film_z, has_z);
        store_out(row_base + 5u, 5u, a1.y, agent, is_active, film_z, has_z);
        store_out(row_base + 6u, 6u, a1.z, agent, is_active, film_z, has_z);
        store_out(row_base + 7u, 7u, a1.w, agent, is_active, film_z, has_z);

        store_out(row_base + 8u, 8u, a2.x, agent, is_active, film_z, has_z);
        store_out(row_base + 9u, 9u, a2.y, agent, is_active, film_z, has_z);
        store_out(row_base + 10u, 10u, a2.z, agent, is_active, film_z, has_z);
        store_out(row_base + 11u, 11u, a2.w, agent, is_active, film_z, has_z);

        store_out(row_base + 12u, 12u, a3.x, agent, is_active, film_z, has_z);
        store_out(row_base + 13u, 13u, a3.y, agent, is_active, film_z, has_z);
        store_out(row_base + 14u, 14u, a3.z, agent, is_active, film_z, has_z);
        store_out(row_base + 15u, 15u, a3.w, agent, is_active, film_z, has_z);

        store_out(row_base + 16u, 16u, a4.x, agent, is_active, film_z, has_z);
        store_out(row_base + 17u, 17u, a4.y, agent, is_active, film_z, has_z);
        store_out(row_base + 18u, 18u, a4.z, agent, is_active, film_z, has_z);
        store_out(row_base + 19u, 19u, a4.w, agent, is_active, film_z, has_z);

        store_out(row_base + 20u, 20u, a5.x, agent, is_active, film_z, has_z);
        store_out(row_base + 21u, 21u, a5.y, agent, is_active, film_z, has_z);
        store_out(row_base + 22u, 22u, a5.z, agent, is_active, film_z, has_z);
        store_out(row_base + 23u, 23u, a5.w, agent, is_active, film_z, has_z);

        store_out(row_base + 24u, 24u, a6.x, agent, is_active, film_z, has_z);
        store_out(row_base + 25u, 25u, a6.y, agent, is_active, film_z, has_z);
        store_out(row_base + 26u, 26u, a6.z, agent, is_active, film_z, has_z);
        store_out(row_base + 27u, 27u, a6.w, agent, is_active, film_z, has_z);

        store_out(row_base + 28u, 28u, a7.x, agent, is_active, film_z, has_z);
        store_out(row_base + 29u, 29u, a7.y, agent, is_active, film_z, has_z);
        store_out(row_base + 30u, 30u, a7.z, agent, is_active, film_z, has_z);
        store_out(row_base + 31u, 31u, a7.w, agent, is_active, film_z, has_z);
        // Finish reading this tile's bias and scale before any lane replaces them.
        workgroupBarrier();
    }
}
"#;

/// `Fp16Packed` compute shader (`2× f16` packed per `u32`, core WGSL `unpack2x16float`,
/// NO `enable f16;`, **ZERO `var<workgroup>`, ZERO `workgroupBarrier()`**).
///
/// Weights are pre-transposed to `[kw][out_row]` during upload so every uniform SIMD
/// broadcast reads `32` **contiguous** `u32` words (a single 128-byte cache line) per
/// input pair with zero threadgroup SRAM overhead and maximum occupancy.
pub const INSTINCT_FP16_WGSL: &str = r#"
struct LayerUniforms {
    agent_count: u32,
    agent_stride: u32,
    in_dim: u32,
    k_pad: u32,
    out_dim: u32,
    w_offset: u32,
    words_per_row: u32,
    b_offset: u32,
    s_offset: u32,
    apply_input_norm: u32,
    apply_silu: u32,
    style_mode: u32,
    film_offset: u32,
    film_rank: u32,
    style_dim: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u_layer: LayerUniforms;
@group(0) @binding(1) var<storage, read> b_weights: array<u32>;
@group(0) @binding(2) var<storage, read> b_biases: array<f32>;
@group(0) @binding(3) var<storage, read> b_scales: array<f32>;
@group(0) @binding(4) var<storage, read> b_norm: array<f32>;
@group(0) @binding(5) var<storage, read> b_in: array<f32>;
@group(0) @binding(6) var<storage, read_write> b_out: array<f32>;
@group(0) @binding(7) var<storage, read> b_adapters: array<f32>;
@group(0) @binding(8) var<storage, read> b_styles: array<f32>;

fn silu(x: f32) -> f32 {
    let xc = clamp(x, -80.0, 80.0);
    return x / (1.0 + exp(-xc));
}

fn compute_film_z(agent: u32) -> vec4<f32> {
    if (u_layer.style_mode == 0u || u_layer.film_rank == 0u) {
        return vec4<f32>(0.0);
    }
    let p_off = u_layer.film_offset;
    let sdim = u_layer.style_dim;
    let rank = u_layer.film_rank;
    let stride = u_layer.agent_stride;
    var z = vec4<f32>(0.0);
    if (u_layer.style_mode == 1u) {
        for (var d = 0u; d < sdim; d += 1u) {
            let sd = b_styles[d];
            if (sd != 0.0) {
                z.x += sd * b_adapters[p_off + d];
                if (rank > 1u) { z.y += sd * b_adapters[p_off + sdim + d]; }
                if (rank > 2u) { z.z += sd * b_adapters[p_off + sdim * 2u + d]; }
                if (rank > 3u) { z.w += sd * b_adapters[p_off + sdim * 3u + d]; }
            }
        }
    } else {
        for (var d = 0u; d < sdim; d += 1u) {
            let sd = b_styles[d * stride + agent];
            if (sd != 0.0) {
                z.x += sd * b_adapters[p_off + d];
                if (rank > 1u) { z.y += sd * b_adapters[p_off + sdim + d]; }
                if (rank > 2u) { z.z += sd * b_adapters[p_off + sdim * 2u + d]; }
                if (rank > 3u) { z.w += sd * b_adapters[p_off + sdim * 3u + d]; }
            }
        }
    }
    return z;
}

fn apply_film(gr: u32, v: f32, z: vec4<f32>) -> f32 {
    let rank = u_layer.film_rank;
    let sdim = u_layer.style_dim;
    let out_dim = u_layer.out_dim;
    let g_off = u_layer.film_offset + rank * sdim;
    let b_off = g_off + rank * out_dim;
    var dg = z.x * b_adapters[g_off + gr];
    var db = z.x * b_adapters[b_off + gr];
    if (rank > 1u) {
        dg += z.y * b_adapters[g_off + out_dim + gr];
        db += z.y * b_adapters[b_off + out_dim + gr];
    }
    if (rank > 2u) {
        dg += z.z * b_adapters[g_off + out_dim * 2u + gr];
        db += z.z * b_adapters[b_off + out_dim * 2u + gr];
    }
    if (rank > 3u) {
        dg += z.w * b_adapters[g_off + out_dim * 3u + gr];
        db += z.w * b_adapters[b_off + out_dim * 3u + gr];
    }
    return v * (1.0 + dg) + db;
}

fn load_in(k: u32, agent: u32) -> f32 {
    if (k >= u_layer.in_dim) {
        return 0.0;
    }
    let v = b_in[k * u_layer.agent_stride + agent];
    if (u_layer.apply_input_norm != 0u) {
        return (v - b_norm[k]) * b_norm[u_layer.in_dim + k];
    }
    return v;
}

fn store_out(gr: u32, acc: f32, agent: u32, z: vec4<f32>, has_z: bool) {
    if (gr >= u_layer.out_dim) {
        return;
    }
    var v = acc + b_biases[u_layer.b_offset + gr];
    if (has_z) {
        v = apply_film(gr, v, z);
    }
    if (u_layer.apply_silu != 0u) {
        v = silu(v);
    }
    b_out[gr * u_layer.agent_stride + agent] = v;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wid_v: vec3<u32>,
) {
    let agent = wid_v.y * 64u + lid_v.x;
    if (agent >= u_layer.agent_count) {
        return;
    }
    let use_norm = u_layer.apply_input_norm != 0u;
    let stride = u_layer.agent_stride;
    let w_off = u_layer.w_offset;
    let out_dim = u_layer.out_dim;
    let num_kw = u_layer.words_per_row;
    let fast_full = !use_norm && u_layer.k_pad == u_layer.in_dim;

    // 2D agent-major dispatch: 16 output rows (4 × vec4 = 16 f32 accumulators)
    // per thread with zero threadgroup SRAM, zero barriers, and contiguous weight broadcasts.
    let row_base = wid_v.x * 16u;
    if (row_base >= out_dim) {
        return;
    }

    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);

    let full_rows = (row_base + 16u) <= out_dim;
    if (fast_full && full_rows) {
        var off = agent;
        var wb = w_off + row_base;
        for (var k = 0u; k < u_layer.k_pad; k += 4u) {
            let xv0 = vec2<f32>(b_in[off], b_in[off + stride]);
            let xv1 = vec2<f32>(b_in[off + stride * 2u], b_in[off + stride * 3u]);
            off += stride * 4u;
            let wb1 = wb + out_dim;

            a0.x += dot(unpack2x16float(b_weights[wb + 0u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 0u]), xv1);
            a0.y += dot(unpack2x16float(b_weights[wb + 1u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 1u]), xv1);
            a0.z += dot(unpack2x16float(b_weights[wb + 2u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 2u]), xv1);
            a0.w += dot(unpack2x16float(b_weights[wb + 3u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 3u]), xv1);

            a1.x += dot(unpack2x16float(b_weights[wb + 4u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 4u]), xv1);
            a1.y += dot(unpack2x16float(b_weights[wb + 5u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 5u]), xv1);
            a1.z += dot(unpack2x16float(b_weights[wb + 6u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 6u]), xv1);
            a1.w += dot(unpack2x16float(b_weights[wb + 7u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 7u]), xv1);

            a2.x += dot(unpack2x16float(b_weights[wb + 8u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 8u]), xv1);
            a2.y += dot(unpack2x16float(b_weights[wb + 9u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 9u]), xv1);
            a2.z += dot(unpack2x16float(b_weights[wb + 10u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 10u]), xv1);
            a2.w += dot(unpack2x16float(b_weights[wb + 11u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 11u]), xv1);

            a3.x += dot(unpack2x16float(b_weights[wb + 12u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 12u]), xv1);
            a3.y += dot(unpack2x16float(b_weights[wb + 13u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 13u]), xv1);
            a3.z += dot(unpack2x16float(b_weights[wb + 14u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 14u]), xv1);
            a3.w += dot(unpack2x16float(b_weights[wb + 15u]), xv0) + dot(unpack2x16float(b_weights[wb1 + 15u]), xv1);

            wb += out_dim * 2u;
        }
    } else if (full_rows) {
        var wb = w_off + row_base;
        for (var kw = 0u; kw < num_kw; kw += 1u) {
            let k = kw * 2u;
            let xv = vec2<f32>(load_in(k, agent), load_in(k + 1u, agent));
            a0.x += dot(unpack2x16float(b_weights[wb + 0u]), xv);  a0.y += dot(unpack2x16float(b_weights[wb + 1u]), xv);
            a0.z += dot(unpack2x16float(b_weights[wb + 2u]), xv);  a0.w += dot(unpack2x16float(b_weights[wb + 3u]), xv);
            a1.x += dot(unpack2x16float(b_weights[wb + 4u]), xv);  a1.y += dot(unpack2x16float(b_weights[wb + 5u]), xv);
            a1.z += dot(unpack2x16float(b_weights[wb + 6u]), xv);  a1.w += dot(unpack2x16float(b_weights[wb + 7u]), xv);
            a2.x += dot(unpack2x16float(b_weights[wb + 8u]), xv);  a2.y += dot(unpack2x16float(b_weights[wb + 9u]), xv);
            a2.z += dot(unpack2x16float(b_weights[wb + 10u]), xv); a2.w += dot(unpack2x16float(b_weights[wb + 11u]), xv);
            a3.x += dot(unpack2x16float(b_weights[wb + 12u]), xv); a3.y += dot(unpack2x16float(b_weights[wb + 13u]), xv);
            a3.z += dot(unpack2x16float(b_weights[wb + 14u]), xv); a3.w += dot(unpack2x16float(b_weights[wb + 15u]), xv);
            wb += out_dim;
        }
    } else {
        let n_rows = out_dim - row_base;
        var wb = w_off + row_base;
        for (var kw = 0u; kw < num_kw; kw += 1u) {
            let k = kw * 2u;
            let xv = vec2<f32>(load_in(k, agent), load_in(k + 1u, agent));
            if (n_rows > 0u)  { a0.x += dot(unpack2x16float(b_weights[wb + 0u]), xv); }
            if (n_rows > 1u)  { a0.y += dot(unpack2x16float(b_weights[wb + 1u]), xv); }
            if (n_rows > 2u)  { a0.z += dot(unpack2x16float(b_weights[wb + 2u]), xv); }
            if (n_rows > 3u)  { a0.w += dot(unpack2x16float(b_weights[wb + 3u]), xv); }
            if (n_rows > 4u)  { a1.x += dot(unpack2x16float(b_weights[wb + 4u]), xv); }
            if (n_rows > 5u)  { a1.y += dot(unpack2x16float(b_weights[wb + 5u]), xv); }
            if (n_rows > 6u)  { a1.z += dot(unpack2x16float(b_weights[wb + 6u]), xv); }
            if (n_rows > 7u)  { a1.w += dot(unpack2x16float(b_weights[wb + 7u]), xv); }
            if (n_rows > 8u)  { a2.x += dot(unpack2x16float(b_weights[wb + 8u]), xv); }
            if (n_rows > 9u)  { a2.y += dot(unpack2x16float(b_weights[wb + 9u]), xv); }
            if (n_rows > 10u) { a2.z += dot(unpack2x16float(b_weights[wb + 10u]), xv); }
            if (n_rows > 11u) { a2.w += dot(unpack2x16float(b_weights[wb + 11u]), xv); }
            if (n_rows > 12u) { a3.x += dot(unpack2x16float(b_weights[wb + 12u]), xv); }
            if (n_rows > 13u) { a3.y += dot(unpack2x16float(b_weights[wb + 13u]), xv); }
            if (n_rows > 14u) { a3.z += dot(unpack2x16float(b_weights[wb + 14u]), xv); }
            wb += out_dim;
        }
    }

    var film_z = vec4<f32>(0.0);
    if (u_layer.style_mode != 0u) {
        film_z = compute_film_z(agent);
    }
    let has_z = (u_layer.style_mode != 0u)
        && ((film_z.x != 0.0) || (film_z.y != 0.0) || (film_z.z != 0.0) || (film_z.w != 0.0));

    store_out(row_base + 0u, a0.x, agent, film_z, has_z);  store_out(row_base + 1u, a0.y, agent, film_z, has_z);
    store_out(row_base + 2u, a0.z, agent, film_z, has_z);  store_out(row_base + 3u, a0.w, agent, film_z, has_z);
    store_out(row_base + 4u, a1.x, agent, film_z, has_z);  store_out(row_base + 5u, a1.y, agent, film_z, has_z);
    store_out(row_base + 6u, a1.z, agent, film_z, has_z);  store_out(row_base + 7u, a1.w, agent, film_z, has_z);
    store_out(row_base + 8u, a2.x, agent, film_z, has_z);  store_out(row_base + 9u, a2.y, agent, film_z, has_z);
    store_out(row_base + 10u, a2.z, agent, film_z, has_z); store_out(row_base + 11u, a2.w, agent, film_z, has_z);
    store_out(row_base + 12u, a3.x, agent, film_z, has_z); store_out(row_base + 13u, a3.y, agent, film_z, has_z);
    store_out(row_base + 14u, a3.z, agent, film_z, has_z); store_out(row_base + 15u, a3.w, agent, film_z, has_z);
}
"#;

// ---------------------------------------------------------------------------
// Internal helpers (zero `unsafe`, zero non-test `unwrap()`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct LayerUniforms {
    agent_count: u32,
    agent_stride: u32,
    in_dim: u32,
    k_pad: u32,
    out_dim: u32,
    w_offset: u32,
    words_per_row: u32,
    b_offset: u32,
    s_offset: u32,
    apply_input_norm: u32,
    apply_silu: u32,
    style_mode: u32,
    film_offset: u32,
    film_rank: u32,
    style_dim: u32,
    _pad: u32,
}

impl LayerUniforms {
    fn for_layer(
        agent_count: usize,
        agent_stride: usize,
        desc: &PackedLayerDesc,
        apply_input_norm: bool,
        apply_silu: bool,
        style_mode: u32,
        film: FilmLayerDesc,
    ) -> Self {
        Self {
            agent_count: agent_count as u32,
            agent_stride: agent_stride as u32,
            in_dim: desc.in_dim as u32,
            k_pad: desc.k_pad as u32,
            out_dim: desc.out_dim as u32,
            w_offset: desc.w_offset_u32 as u32,
            words_per_row: desc.words_per_row as u32,
            b_offset: desc.b_offset as u32,
            s_offset: desc.s_offset as u32,
            apply_input_norm: u32::from(apply_input_norm),
            apply_silu: u32::from(apply_silu),
            style_mode,
            film_offset: film.offset_f32,
            film_rank: film.rank,
            style_dim: film.style_dim,
            _pad: 0,
        }
    }

    fn to_le_bytes(self) -> [u8; 64] {
        let words = [
            self.agent_count,
            self.agent_stride,
            self.in_dim,
            self.k_pad,
            self.out_dim,
            self.w_offset,
            self.words_per_row,
            self.b_offset,
            self.s_offset,
            self.apply_input_norm,
            self.apply_silu,
            self.style_mode,
            self.film_offset,
            self.film_rank,
            self.style_dim,
            self._pad,
        ];
        let mut out = [0u8; 64];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

struct ByteCursor<'a> {
    data: &'a [u8],
    label: &'static str,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8], label: &'static str) -> Self {
        Self { data, label }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let (head, tail) = self
            .data
            .split_at_checked(n)
            .ok_or_else(|| format!("unexpected end of {} buffer", self.label))?;
        self.data = tail;
        Ok(head)
    }

    fn take_u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn take_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| format!("{} float array overflow", self.label))?;
        let raw = self.take(byte_len)?;
        let mut v = Vec::with_capacity(count);
        for c in raw.chunks_exact(4) {
            let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if !x.is_finite() {
                return Err(format!("non-finite f32 encountered in {} payload", self.label));
            }
            v.push(x);
        }
        Ok(v)
    }

    fn take_positive_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let v = self.take_f32_vec(count)?;
        if v.iter().any(|&x| x <= 0.0) {
            return Err(format!(
                "expected strictly positive f32 in {} row_i8_stats",
                self.label
            ));
        }
        Ok(v)
    }

    fn take_positive_reciprocal_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let v = self.take_positive_f32_vec(count)?;
        if v.iter().any(|&x| !(1.0_f32 / x).is_finite()) {
            return Err(format!(
                "subnormal f32 scale overflows reciprocal in {} row_i8_stats",
                self.label
            ));
        }
        Ok(v)
    }

    fn remaining(&self) -> usize {
        self.data.len()
    }
}

#[allow(clippy::type_complexity)]
fn parse_body_and_adapters(
    cur: &mut ByteCursor<'_>,
    sizes: &[usize],
    has_adapters: bool,
    strict_fpinst04_adapter: bool,
) -> Result<(Vec<f32>, Vec<f32>, Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<FilmAdapter>), String> {
    let in_dim0 = sizes[0];
    let mean = cur.take_f32_vec(in_dim0)?;
    let scale = cur.take_f32_vec(in_dim0)?;

    let num_layers = sizes.len() - 1;
    let mut ref_weights = Vec::with_capacity(num_layers);
    let mut ref_biases = Vec::with_capacity(num_layers);
    for pair in sizes.windows(2) {
        let (li, lo) = (pair[0], pair[1]);
        let w_count = li
            .checked_mul(lo)
            .ok_or_else(|| format!("{} weight count overflow", cur.label))?;
        ref_weights.push(cur.take_f32_vec(w_count)?);
        ref_biases.push(cur.take_f32_vec(lo)?);
    }

    let mut adapters = Vec::new();
    if has_adapters {
        let rank = cur.take_u32()? as usize;
        let style_dim = cur.take_u32()? as usize;
        let valid_schema = if strict_fpinst04_adapter {
            rank == INSTINCT_STYLE_RANK && style_dim == INSTINCT_STYLE_DIM
        } else {
            (1..=64).contains(&rank) && (1..=256).contains(&style_dim)
        };
        if !valid_schema {
            return Err(format!(
                "invalid {} adapter schema (rank={rank}, style_dim={style_dim})",
                cur.label
            ));
        }
        let hidden_count = num_layers.saturating_sub(1);
        adapters.reserve(hidden_count);
        for pair in sizes.windows(2).take(hidden_count) {
            let lo = pair[1];
            let proj_n = rank
                .checked_mul(style_dim)
                .ok_or_else(|| format!("{} adapter proj overflow", cur.label))?;
            let basis_n = rank
                .checked_mul(lo)
                .ok_or_else(|| format!("{} adapter basis overflow", cur.label))?;
            let proj = cur.take_f32_vec(proj_n)?;
            let gamma = cur.take_f32_vec(basis_n)?;
            let beta = cur.take_f32_vec(basis_n)?;
            adapters.push(FilmAdapter {
                rank,
                style_dim,
                out_dim: lo,
                proj,
                gamma,
                beta,
            });
        }
    }

    Ok((mean, scale, ref_weights, ref_biases, adapters))
}

#[inline]
fn exact_silu(x: f32) -> f32 {
    let xc = x.clamp(-80.0, 80.0);
    x / (1.0 + (-xc).exp())
}

/// Convert `f32` to IEEE-754 binary16 bit pattern (round-to-nearest-even).
#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        let nan_mant = if mant != 0 { 0x0200 } else { 0 };
        return sign | 0x7C00 | nan_mant;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = (-unbiased - 14) + 13;
        let full = mant | 0x0080_0000;
        let rounded = full.saturating_add(1u32 << (shift - 1));
        return sign | ((rounded >> shift) as u16);
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let round_bit = (mant >> 12) & 1;
    let sticky = u32::from((mant & 0x0FFF) != 0);
    let h_mant = (mant >> 13) as u16;
    let inc = u16::from(round_bit != 0 && (sticky != 0 || (h_mant & 1) != 0));
    sign | (h_exp + h_mant + inc)
}

/// Convert 6D ortho6d rotation `[a, b]` to column-major orthonormal `Mat3`.
fn ortho6d_to_mat3(v: &[f32]) -> [[f32; 3]; 3] {
    let a = norm3_or([v[0], v[1], v[2]], [1.0, 0.0, 0.0]);
    let b = [v[3], v[4], v[5]];
    let c_raw = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let c = norm3_or(c_raw, [0.0, 0.0, 1.0]);
    let b_ortho = [
        c[1] * a[2] - c[2] * a[1],
        c[2] * a[0] - c[0] * a[2],
        c[0] * a[1] - c[1] * a[0],
    ];
    [a, b_ortho, c]
}

fn norm3_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len2 > 1e-12 && len2.is_finite() {
        let inv = 1.0 / len2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        fallback
    }
}

fn bgl_buffer_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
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

fn buf_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn u32_slice_to_le_bytes(data: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &w in data {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn f32_slice_to_le_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn create_buffer_with_bytes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    data: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let padded_size = (data.len() as u64).div_ceil(4).max(4) * 4;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: padded_size.max(16),
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !data.is_empty() {
        queue.write_buffer(&buf, 0, data);
    }
    buf
}

fn map_and_read_buffer(
    device: &wgpu::Device,
    buf: &wgpu::Buffer,
    size_bytes: u64,
) -> Result<Vec<u8>, String> {
    let slice = buf.slice(0..size_bytes);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .map_err(|e| format!("device.poll failed: {e:?}"))?;
    rx.recv()
        .map_err(|_| "buffer readback channel closed".to_string())?
        .map_err(|e| format!("buffer map_async failed: {e:?}"))?;

    let view = slice
        .get_mapped_range()
        .map_err(|e| format!("get_mapped_range failed: {e}"))?;
    let bytes = view.to_vec();
    drop(view);
    buf.unmap();
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = u32::from(bits >> 15) << 31;
        let exp = u32::from((bits >> 10) & 0x1F);
        let mant = u32::from(bits & 0x03FF);
        let f32_bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut e: i32 = -14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03FF;
                sign | (((e + 127) as u32) << 23) | (m << 13)
            }
        } else if exp == 31 {
            sign | 0x7F80_0000 | (mant << 13)
        } else {
            sign | ((exp + 112) << 23) | (mant << 13)
        };
        f32::from_bits(f32_bits)
    }

    #[test]
    fn f16_roundtrip_accuracy() {
        for &v in &[0.0_f32, -0.0, 1.0, -1.0, 0.125, -0.375, 12.5, -0.001_953_125] {
            let h = f32_to_f16_bits(v);
            let r = f16_bits_to_f32(h);
            assert!((v - r).abs() <= v.abs() * 1e-3 + 1e-5, "v={v} r={r}");
        }
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-1.0), 0xBC00);
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
    }

    #[test]
    fn ortho6d_identity_has_zero_deg_error() {
        let mut pose = [0.0_f32; INSTINCT_OUT_DIM];
        for j in 0..INSTINCT_BODY_JOINTS {
            let s = j * 6;
            pose[s] = 1.0;
            pose[s + 4] = 1.0;
        }
        let (mean_deg, max_deg) = pose_joint_deg_error(&pose, &pose);
        assert!(mean_deg < 1e-6);
        assert!(max_deg < 1e-6);
    }

    #[test]
    fn workgroup_memory_under_16kib() {
        assert_eq!(WORKGROUP_MEMORY_BYTES, 4_352);
        assert!(WORKGROUP_MEMORY_BYTES <= 16_384);
    }

    #[test]
    fn parser_rejects_bad_magic_and_truncation() {
        assert!(InstinctGpuNetwork::from_fpinst03_bytes(b"NOPE", WeightFormat::Fp16Packed).is_err());
        assert!(
            InstinctGpuNetwork::from_fpinst03_bytes(FPINST03_MAGIC, WeightFormat::Int8RowScaled)
                .is_err()
        );
        assert!(InstinctGpuNetwork::from_fpinst04_bytes(b"NOPE", WeightFormat::Fp16Packed).is_err());
        assert!(
            InstinctGpuNetwork::from_fpinst04_bytes(FPINST04_MAGIC, WeightFormat::Int8RowScaled)
                .is_err()
        );
        assert!(InstinctGpuNetwork::from_bytes(b"FPINST99", WeightFormat::Fp16Packed).is_err());
    }

    fn build_synthetic_fpinst04_bytes(
        dims: [usize; 4],
        flags: u32,
        tile_pad_out: u32,
        metadata_bytes: &[u8],
        with_adapters: bool,
        with_row_i8_stats: bool,
        inject_nan_weight: bool,
        inject_zero_stat: bool,
        trailing: &[u8],
    ) -> Vec<u8> {
        let mut bytes = FPINST04_MAGIC.to_vec();
        bytes.extend(FPINST04_VERSION.to_le_bytes());
        bytes.extend(flags.to_le_bytes());
        bytes.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            bytes.extend((d as u32).to_le_bytes());
        }
        bytes.extend((INSTINCT_OUT_DIM as u32).to_le_bytes());
        bytes.extend((INSTINCT_AUX_DIM as u32).to_le_bytes());
        bytes.extend(tile_pad_out.to_le_bytes());

        let src = b"synthetic-fpinst04-test";
        bytes.extend((src.len() as u32).to_le_bytes());
        bytes.extend(src);
        bytes.extend((metadata_bytes.len() as u32).to_le_bytes());
        bytes.extend(metadata_bytes);

        let mean = (0..dims[0]).map(|i| (i as f32 - 5.0) / 16.0);
        let scale = std::iter::repeat_n(0.75_f32, dims[0]);
        bytes.extend(mean.chain(scale).flat_map(f32::to_le_bytes));

        for (li, pair) in dims.windows(2).enumerate() {
            let (input, output) = (pair[0], pair[1]);
            for row in 0..output {
                for col in 0..input {
                    let mut value: f32 = if col == (row * 7 + 3 + li) % input {
                        0.5
                    } else if col == (row * 3 + 1) % input {
                        -0.5
                    } else {
                        0.0
                    };
                    if inject_nan_weight && li == 0 && row == 0 && col == 0 {
                        value = f32::NAN;
                    }
                    bytes.extend(value.to_le_bytes());
                }
            }
            for row in 0..output {
                let v = if li == dims.len() - 2 {
                    match row % 6 {
                        0 | 4 => 1.0_f32,
                        _ => (row as f32) * 0.002,
                    }
                } else {
                    (row as f32 - 35.0) / 128.0
                };
                bytes.extend(v.to_le_bytes());
            }
        }

        if with_adapters {
            bytes.extend((INSTINCT_STYLE_RANK as u32).to_le_bytes());
            bytes.extend((INSTINCT_STYLE_DIM as u32).to_le_bytes());
            for (li, &h_out) in dims[1..3].iter().enumerate() {
                for r in 0..INSTINCT_STYLE_RANK {
                    for d in 0..INSTINCT_STYLE_DIM {
                        let v = ((r * 13 + d * 7 + li * 5) % 11) as f32 * 0.05 - 0.25;
                        bytes.extend(v.to_le_bytes());
                    }
                }
                for r in 0..INSTINCT_STYLE_RANK {
                    for j in 0..h_out {
                        let v = (((r * 19 + j * 3 + li) % 17) as f32 - 8.0) * 0.03;
                        bytes.extend(v.to_le_bytes());
                    }
                }
                for r in 0..INSTINCT_STYLE_RANK {
                    for j in 0..h_out {
                        let v = (((r * 23 + j * 5 + li * 2) % 19) as f32 - 9.0) * 0.04;
                        bytes.extend(v.to_le_bytes());
                    }
                }
            }
        }

        if with_row_i8_stats {
            bytes.extend(3u32.to_le_bytes());
            for (li, pair) in dims.windows(2).enumerate() {
                let lo = pair[1];
                bytes.extend((lo as u32).to_le_bytes());
                for r in 0..lo {
                    let sc = if inject_zero_stat && li == 0 && r == 0 {
                        0.0_f32
                    } else {
                        0.5 / 127.0
                    };
                    bytes.extend(sc.to_le_bytes());
                }
                for _ in 0..lo {
                    bytes.extend(0.5_f32.to_le_bytes());
                }
            }
        }

        bytes.extend(trailing);
        bytes
    }

    #[test]
    fn fpinst04_parser_rejects_malformed_variants() {
        let dims = [INSTINCT_IN_DIM, 65, 37, INSTINCT_FUSED_OUT_DIM];
        let good_meta = br#"{"phase_contact_aux":true}"#;
        let all_flags =
            FPINST04_FLAG_HAS_ADAPTERS | FPINST04_FLAG_PHASE_CONTACT_AUX | FPINST04_FLAG_HAS_ROW_I8_STATS;

        // Sanity: baseline valid buffer parses cleanly.
        let valid = build_synthetic_fpinst04_bytes(
            dims, all_flags, 144, good_meta, true, true, false, false, &[],
        );
        let net = InstinctGpuNetwork::from_fpinst04_bytes(&valid, WeightFormat::Fp16Packed)
            .expect("valid FPINST04 must parse");
        assert!(net.is_fpinst04());
        assert_eq!(net.output_dim(), 136);
        assert_eq!(net.pose_out_dim(), 132);
        assert_eq!(net.aux_out_dim(), 4);
        assert_eq!(net.tile_pad_out_dim(), 144);
        assert!(net.has_adapters());
        assert!(net.supports_gpu_film());
        assert!(net.has_row_i8_stats());

        // Missing FLAG_PHASE_CONTACT_AUX
        let b = build_synthetic_fpinst04_bytes(
            dims, FPINST04_FLAG_HAS_ADAPTERS, 144, good_meta, true, false, false, false, &[],
        );
        assert!(InstinctGpuNetwork::from_fpinst04_bytes(&b, WeightFormat::Fp16Packed).is_err());

        // Unknown flag bit
        let b = build_synthetic_fpinst04_bytes(
            dims, all_flags | (1 << 7), 144, good_meta, true, true, false, false, &[],
        );
        assert!(InstinctGpuNetwork::from_fpinst04_bytes(&b, WeightFormat::Fp16Packed).is_err());

        // Wrong version
        let mut b = valid.clone();
        b[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(InstinctGpuNetwork::from_fpinst04_bytes(&b, WeightFormat::Fp16Packed).is_err());

        // Unaligned tile_pad_out
        let b = build_synthetic_fpinst04_bytes(
            dims, all_flags, 136, good_meta, true, true, false, false, &[],
        );
        assert!(InstinctGpuNetwork::from_fpinst04_bytes(&b, WeightFormat::Fp16Packed).is_err());

        // tile_pad_out < 136
        let b = build_synthetic_fpinst04_bytes(
            dims, all_flags, 128, good_meta, true, true, false, false, &[],
        );
        assert!(InstinctGpuNetwork::from_fpinst04_bytes(&b, WeightFormat::Fp16Packed).is_err());

        // Invalid UTF-8 metadata
        let b = build_synthetic_fpinst04_bytes(
            dims, all_flags, 144, &[0xFF, 0xFE], true, true, false, false, &[],
        );
        assert!(InstinctGpuNetwork::from_fpinst04_bytes(&b, WeightFormat::Fp16Packed).is_err());

        // Invalid JSON metadata
        let b = build_synthetic_fpinst04_bytes(
            dims, all_flags, 144, b"{not json", true, true, false, false, &[],
        );
        assert!(InstinctGpuNetwork::from_fpinst04_bytes(&b, WeightFormat::Fp16Packed).is_err());

        // Metadata missing phase_contact_aux=true
        let b = build_synthetic_fpinst04_bytes(
            dims, all_flags, 144, br#"{"phase_contact_aux":false}"#, true, true, false, false, &[],
        );
        assert!(InstinctGpuNetwork::from_fpinst04_bytes(&b, WeightFormat::Fp16Packed).is_err());

        // Non-finite weight
        let b = build_synthetic_fpinst04_bytes(
            dims, all_flags, 144, good_meta, true, true, true, false, &[],
        );
        assert!(InstinctGpuNetwork::from_fpinst04_bytes(&b, WeightFormat::Fp16Packed).is_err());

        // Non-positive row_i8_stats scale
        let b = build_synthetic_fpinst04_bytes(
            dims, all_flags, 144, good_meta, true, true, false, true, &[],
        );
        assert!(InstinctGpuNetwork::from_fpinst04_bytes(&b, WeightFormat::Int8RowScaled).is_err());

        // Subnormal row_i8_stats scale whose reciprocal overflows f32::INFINITY
        let mut subnormal = build_synthetic_fpinst04_bytes(
            dims, all_flags, 144, good_meta, true, true, false, false, &[],
        );
        let tail_layer0_header = subnormal.len()
            - (4 + (4 + 2 * 65 * 4) + (4 + 2 * 37 * 4) + (4 + 2 * 136 * 4));
        let scale0_off = tail_layer0_header + 4 + 4;
        subnormal[scale0_off..scale0_off + 4].copy_from_slice(&1e-40_f32.to_le_bytes());
        assert!(
            InstinctGpuNetwork::from_fpinst04_bytes(&subnormal, WeightFormat::Int8RowScaled)
                .is_err()
        );

        // Trailing bytes
        let b = build_synthetic_fpinst04_bytes(
            dims, all_flags, 144, good_meta, true, true, false, false, &[0xAA],
        );
        assert!(InstinctGpuNetwork::from_fpinst04_bytes(&b, WeightFormat::Fp16Packed).is_err());

        // Truncated buffer
        assert!(
            InstinctGpuNetwork::from_fpinst04_bytes(&valid[..valid.len() - 1], WeightFormat::Fp16Packed)
                .is_err()
        );
    }

    #[test]
    fn fpinst04_row_i8_stats_applies_clip_and_scale() {
        let dims = [INSTINCT_IN_DIM, 65, 37, INSTINCT_FUSED_OUT_DIM];
        let flags = FPINST04_FLAG_PHASE_CONTACT_AUX | FPINST04_FLAG_HAS_ROW_I8_STATS;
        let mut bytes = build_synthetic_fpinst04_bytes(
            dims,
            flags,
            144,
            br#"{"phase_contact_aux":true}"#,
            false,
            true,
            false,
            false,
            &[],
        );
        // Rewrite layer 0 row 0 clip/scale in the tail section so weight 0.5 clips to 0.25.
        let tail_layer0_header = bytes.len()
            - (4 + (4 + 2 * 65 * 4) + (4 + 2 * 37 * 4) + (4 + 2 * 136 * 4));
        let scale0_off = tail_layer0_header + 4 + 4;
        let clip0_off = scale0_off + 65 * 4;
        bytes[scale0_off..scale0_off + 4].copy_from_slice(&(0.25_f32 / 127.0).to_le_bytes());
        bytes[clip0_off..clip0_off + 4].copy_from_slice(&0.25_f32.to_le_bytes());

        let net = InstinctGpuNetwork::from_fpinst04_bytes(&bytes, WeightFormat::Int8RowScaled)
            .expect("clipped FPINST04 must parse");
        assert!(net.has_row_i8_stats());
        assert!((net.scales[0] - (0.25_f32 / 127.0)).abs() < 1e-9);
        // Weight 0.5 in row 0 col 3 must have clipped to +127 (at scale 0.25/127), not 0.5.
        let word0 = net.weights_u32[0].to_le_bytes();
        assert_eq!(word0[3] as i8, 127);
    }

    #[test]
    fn gpu_fpinst04_and_film_style_parity_and_bit_identical_zero() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("No GPU adapter available for FPINST04/FiLM parity");
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
            .expect("FPINST04/FiLM parity device");
        let validation_guard = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let dims = [INSTINCT_IN_DIM, 65, 37, INSTINCT_FUSED_OUT_DIM];
        let flags =
            FPINST04_FLAG_HAS_ADAPTERS | FPINST04_FLAG_PHASE_CONTACT_AUX | FPINST04_FLAG_HAS_ROW_I8_STATS;
        let bytes = build_synthetic_fpinst04_bytes(
            dims,
            flags,
            144,
            br#"{"phase_contact_aux":true,"aux_layout":["sin_phase","cos_phase","left_foot_contact_logit","right_foot_contact_logit"]}"#,
            true,
            true,
            false,
            false,
            &[],
        );

        let inputs: Vec<_> = (0..65)
            .map(|agent| std::array::from_fn(|i| ((agent * 7 + i * 17) % 103) as f32 / 32.0))
            .collect();
        let zero_style: StyleVector = [0.0; INSTINCT_STYLE_DIM];
        let active_style: StyleVector = [
            0.8, -0.4, 0.5, -0.2, 0.7, 0.1, -0.6, 0.9, -0.3, 0.4, -0.8, 0.6,
        ];
        let mixed_styles: Vec<StyleVector> = (0..inputs.len())
            .map(|i| {
                if i % 3 == 0 {
                    zero_style
                } else {
                    let s = ((i as f32) * 0.13).sin();
                    std::array::from_fn(|d| (d as f32 * 0.37 + i as f32 * 0.19).cos() * 0.8 + s * 0.2)
                }
            })
            .collect();

        for format in [WeightFormat::Int8RowScaled, WeightFormat::Fp16Packed] {
            let max_tol = match format {
                WeightFormat::Fp16Packed => 1e-4_f32,
                // Synthetic weights use exact {-0.5, 0.0, 0.5} quanta at scale 0.5/127.
                WeightFormat::Int8RowScaled => 1e-4_f32,
            };
            let net = InstinctGpuNetwork::from_bytes(&bytes, format).unwrap();
            let mut runner = InstinctCrowdGpuRunner::new(&device, &queue, &net, inputs.len()).unwrap();
            assert!(runner.is_fpinst04());
            assert_eq!(runner.output_dim(), INSTINCT_FUSED_OUT_DIM);
            assert!(runner.supports_gpu_film());
            assert_eq!(runner.style_mode(), 0);

            // 1. Default unconditioned dispatch (136-dim fused + 4-dim aux readback).
            runner.upload_inputs(&queue, &inputs);
            let mut enc = device.create_command_encoder(&Default::default());
            runner.dispatch(&mut enc, inputs.len());
            queue.submit([encoder_finish(enc)]);
            let base_fused = runner.read_outputs_fused(&device, &queue, inputs.len()).unwrap();
            let base_pose = runner.read_outputs(&device, &queue, inputs.len()).unwrap();
            let base_aux = runner.read_aux_outputs(&device, &queue, inputs.len()).unwrap();
            let mut base_max_err = 0.0_f32;
            for (agent, (fused, (pose, aux))) in base_fused
                .iter()
                .zip(base_pose.iter().zip(base_aux.iter()))
                .enumerate()
            {
                assert_eq!(fused.len(), INSTINCT_FUSED_OUT_DIM);
                assert_eq!(&fused[..INSTINCT_OUT_DIM], pose.as_slice());
                assert_eq!(&fused[INSTINCT_OUT_DIM..], aux.as_slice());
                let exp = net.eval_cpu_reference_fused_f32(&inputs[agent], None);
                let exp_aux = net.eval_cpu_reference_aux_f32(&inputs[agent], None).unwrap();
                assert_eq!(&exp[INSTINCT_OUT_DIM..], exp_aux.as_slice());
                let err = fused
                    .iter()
                    .zip(exp.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                base_max_err = base_max_err.max(err);
                assert!(err < max_tol, "{format:?} FPINST04 baseline err={err} > {max_tol}");
            }

            // 2. Explicit zero-style broadcast must be BIT-IDENTICAL to unconditioned baseline.
            runner.set_style_broadcast(&queue, &zero_style).unwrap();
            assert_eq!(runner.style_mode(), 0);
            let mut enc = device.create_command_encoder(&Default::default());
            runner.dispatch(&mut enc, inputs.len());
            queue.submit([encoder_finish(enc)]);
            let zero_fused = runner.read_outputs_fused(&device, &queue, inputs.len()).unwrap();
            for (a, b) in base_fused.iter().zip(zero_fused.iter()) {
                for (&x, &y) in a.iter().zip(b.iter()) {
                    assert_eq!(x.to_bits(), y.to_bits(), "{format:?} zero-style not bit-identical");
                }
            }

            // 3. Non-zero broadcast FiLM style matches CPU reference (< 0.1 deg)
            //    and materially alters both pose and aux outputs.
            runner.set_style_broadcast(&queue, &active_style).unwrap();
            assert_eq!(runner.style_mode(), 1);
            // Verify upload_inputs preserves style mode.
            runner.upload_inputs(&queue, &inputs);
            assert_eq!(runner.style_mode(), 1);
            let mut enc = device.create_command_encoder(&Default::default());
            runner.dispatch(&mut enc, inputs.len());
            queue.submit([encoder_finish(enc)]);
            let styled_fused = runner.read_outputs_fused(&device, &queue, inputs.len()).unwrap();
            let styled_aux = runner.read_aux_outputs(&device, &queue, inputs.len()).unwrap();
            let mut max_delta_from_base = 0.0_f32;
            let mut max_err = 0.0_f32;
            let mut max_aux_err = 0.0_f32;
            let mut sum_mean_deg = 0.0_f64;
            let mut max_joint_deg = 0.0_f64;
            for (agent, got) in styled_fused.iter().enumerate() {
                let exp = net.eval_cpu_reference_styled_f32(&inputs[agent], &active_style);
                let exp_aux = net
                    .eval_cpu_reference_aux_f32(&inputs[agent], Some(&active_style))
                    .unwrap();
                let mut got_pose = [0.0_f32; INSTINCT_OUT_DIM];
                let mut exp_pose = [0.0_f32; INSTINCT_OUT_DIM];
                got_pose.copy_from_slice(&got[..INSTINCT_OUT_DIM]);
                exp_pose.copy_from_slice(&exp[..INSTINCT_OUT_DIM]);
                let (md, xd) = pose_joint_deg_error(&exp_pose, &got_pose);
                sum_mean_deg += md;
                max_joint_deg = max_joint_deg.max(xd);
                let aux_err = styled_aux[agent]
                    .iter()
                    .zip(exp_aux.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                max_aux_err = max_aux_err.max(aux_err);
                let err = got
                    .iter()
                    .zip(exp.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                max_err = max_err.max(err);
                let delta = got
                    .iter()
                    .zip(base_fused[agent].iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                max_delta_from_base = max_delta_from_base.max(delta);
            }
            let mean_deg = sum_mean_deg / (inputs.len() as f64);
            assert!(max_delta_from_base > 1e-3, "{format:?} FiLM broadcast had no effect");
            assert!(max_err < max_tol, "{format:?} FiLM broadcast CPU/GPU err={max_err} > {max_tol}");
            assert!(max_aux_err < max_tol, "{format:?} FiLM broadcast aux err={max_aux_err} > {max_tol}");
            assert!(mean_deg < 0.1, "{format:?} FiLM broadcast mean_deg={mean_deg:.4}° >= 0.1°");

            // 4. Per-agent SoA styles: zero-style agents remain bit-identical to baseline,
            //    styled agents match CPU reference.
            runner.set_styles_per_agent(&queue, &mixed_styles).unwrap();
            assert_eq!(runner.style_mode(), 2);
            let mut enc = device.create_command_encoder(&Default::default());
            runner.dispatch(&mut enc, inputs.len());
            queue.submit([encoder_finish(enc)]);
            let mix_fused = runner.read_outputs_fused(&device, &queue, inputs.len()).unwrap();
            let mut mix_max_err = 0.0_f32;
            let mut mix_sum_deg = 0.0_f64;
            let mut mix_styled_n = 0usize;
            for (agent, got) in mix_fused.iter().enumerate() {
                if agent % 3 == 0 {
                    for (&x, &y) in got.iter().zip(base_fused[agent].iter()) {
                        assert_eq!(
                            x.to_bits(),
                            y.to_bits(),
                            "{format:?} mixed zero-style agent {agent} not bit-identical"
                        );
                    }
                } else {
                    let exp = net.eval_cpu_reference_styled_f32(&inputs[agent], &mixed_styles[agent]);
                    let mut got_pose = [0.0_f32; INSTINCT_OUT_DIM];
                    let mut exp_pose = [0.0_f32; INSTINCT_OUT_DIM];
                    got_pose.copy_from_slice(&got[..INSTINCT_OUT_DIM]);
                    exp_pose.copy_from_slice(&exp[..INSTINCT_OUT_DIM]);
                    let (md, _) = pose_joint_deg_error(&exp_pose, &got_pose);
                    mix_sum_deg += md;
                    mix_styled_n += 1;
                    let err = got
                        .iter()
                        .zip(exp.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    mix_max_err = mix_max_err.max(err);
                    assert!(
                        err < max_tol,
                        "{format:?} per-agent FiLM err={err} > {max_tol} on agent {agent}"
                    );
                }
            }
            let mix_mean_deg = mix_sum_deg / (mix_styled_n.max(1) as f64);
            assert!(
                mix_mean_deg < 0.1,
                "{format:?} per-agent FiLM mean_deg={mix_mean_deg:.4}° >= 0.1°"
            );
            eprintln!(
                "FPINST04+FiLM [{:?}] base_err={base_max_err:.5} bcast_err={max_err:.5} aux_err={max_aux_err:.5} bcast_deg={mean_deg:.4}°/{max_joint_deg:.4}° mix_err={mix_max_err:.5} mix_deg={mix_mean_deg:.4}° delta={max_delta_from_base:.4}",
                format
            );

            // 5. Reject non-finite style vector cleanly.
            let mut nan_style = zero_style;
            nan_style[3] = f32::NAN;
            assert!(runner.set_style_broadcast(&queue, &nan_style).is_err());

            // 6. clear_style restores bit-identical unconditioned output.
            runner.clear_style(&queue);
            assert_eq!(runner.style_mode(), 0);
            let mut enc = device.create_command_encoder(&Default::default());
            runner.dispatch(&mut enc, inputs.len());
            queue.submit([encoder_finish(enc)]);
            let cleared = runner.read_outputs_fused(&device, &queue, inputs.len()).unwrap();
            for (a, b) in base_fused.iter().zip(cleared.iter()) {
                for (&x, &y) in a.iter().zip(b.iter()) {
                    assert_eq!(x.to_bits(), y.to_bits());
                }
            }
            // 7. Regression: upload_inputs(n < max_agents) followed by set_style_broadcast
            //    must NOT clobber u_layer.agent_count back to max_agents.
            let max_cap = 100usize;
            let partial = 65usize;
            let mut cap_runner =
                InstinctCrowdGpuRunner::new(&device, &queue, &net, max_cap).unwrap();
            let full_inputs: Vec<[f32; INSTINCT_IN_DIM]> = (0..max_cap)
                .map(|a| std::array::from_fn(|i| ((a * 11 + i * 5) % 97) as f32 / 31.0))
                .collect();
            cap_runner.upload_inputs(&queue, &full_inputs);
            let mut enc = device.create_command_encoder(&Default::default());
            cap_runner.dispatch(&mut enc, max_cap);
            queue.submit([encoder_finish(enc)]);
            let full_baseline = cap_runner.read_outputs_fused(&device, &queue, max_cap).unwrap();

            cap_runner.upload_inputs(&queue, &inputs[..partial]);
            cap_runner.set_style_broadcast(&queue, &active_style).unwrap();
            let mut enc = device.create_command_encoder(&Default::default());
            cap_runner.dispatch(&mut enc, partial);
            queue.submit([encoder_finish(enc)]);
            let after_partial = cap_runner.read_outputs_fused(&device, &queue, max_cap).unwrap();
            for agent in 0..partial {
                let exp = net.eval_cpu_reference_styled_f32(&inputs[agent], &active_style);
                let err = after_partial[agent]
                    .iter()
                    .zip(exp.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(err < max_tol, "{format:?} partial agent {agent} err={err}");
            }
            for agent in partial..max_cap {
                for (&x, &y) in after_partial[agent].iter().zip(full_baseline[agent].iter()) {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "{format:?} tail agent {agent} was clobbered after upload_inputs+set_style_broadcast"
                    );
                }
            }
        }

        let err = pollster::block_on(validation_guard.pop());
        assert!(err.is_none(), "unexpected wgpu validation error: {err:?}");
    }

    fn encoder_finish(enc: wgpu::CommandEncoder) -> wgpu::CommandBuffer {
        enc.finish()
    }

    #[test]
    fn gpu_matches_reference_across_padded_and_partial_tiles() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("No GPU adapter available for Instinct parity");
            return;
        };
        eprintln!("Instinct parity on {:?}", adapter.get_info().backend);
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
            .expect("Instinct parity device");
        let dims = [INSTINCT_IN_DIM, 65, 37, INSTINCT_OUT_DIM];
        let mut bytes = FPINST03_MAGIC.to_vec();
        for n in [FPINST03_VERSION, 0, dims.len() as u32]
            .into_iter()
            .chain(dims.map(|dim| dim as u32))
            .chain([0])
        {
            bytes.extend(n.to_le_bytes());
        }
        let mean = (0..INSTINCT_IN_DIM).map(|i| (i as f32 - 5.0) / 16.0);
        let scale = std::iter::repeat_n(0.75, INSTINCT_IN_DIM);
        bytes.extend(mean.chain(scale).flat_map(f32::to_le_bytes));
        for pair in dims.windows(2) {
            let (input, output) = (pair[0], pair[1]);
            for row in 0..output {
                for col in 0..input {
                    let value: f32 = if col == (row * 7 + 3) % input { 0.5 } else { 0.0 };
                    bytes.extend(value.to_le_bytes());
                }
            }
            for row in 0..output {
                bytes.extend(((row as f32 - 35.0) / 128.0).to_le_bytes());
            }
        }
        let inputs: Vec<_> = (0..65)
            .map(|agent| std::array::from_fn(|i| ((agent * 7 + i * 17) % 103) as f32 / 32.0))
            .collect();
        for format in [WeightFormat::Int8RowScaled, WeightFormat::Fp16Packed] {
            let net = InstinctGpuNetwork::from_fpinst03_bytes(&bytes, format).unwrap();
            assert!(!net.is_fpinst04());
            assert_eq!(net.output_dim(), INSTINCT_OUT_DIM);
            assert!(!net.has_adapters());
            let mut runner = InstinctCrowdGpuRunner::new(&device, &queue, &net, inputs.len()).unwrap();
            assert!(!runner.is_fpinst04());
            assert_eq!(runner.output_dim(), INSTINCT_OUT_DIM);
            assert!(runner.read_aux_outputs(&device, &queue, 1).is_err());
            assert!(runner.set_style_broadcast(&queue, &[0.5; INSTINCT_STYLE_DIM]).is_err());
            runner.upload_inputs(&queue, &inputs);
            for _ in 0..3 {
                let mut encoder = device.create_command_encoder(&Default::default());
                runner.dispatch(&mut encoder, inputs.len());
                queue.submit([encoder.finish()]);
                let output = runner.read_outputs(&device, &queue, inputs.len()).unwrap();
                for (input, actual) in inputs.iter().zip(output) {
                    let expected = net.eval_cpu_reference_f32(input);
                    assert!(actual.iter().all(|value| value.is_finite()));
                    let error = actual
                        .into_iter()
                        .zip(expected)
                        .map(|(actual, expected)| (actual - expected).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(error < 1e-4, "{format:?} GPU/CPU error {error}");
                }
            }
        }
    }
}
