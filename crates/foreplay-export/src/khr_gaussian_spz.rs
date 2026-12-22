// SPDX-License-Identifier: GPL-3.0-only
//! glTF 2.0 `KHR_gaussian_splatting` + `KHR_spz_gaussian_splats_compression` + `EXT_fp_causal_field`
//! Binary Exporter/Importer with `NanoGS` / `LightGaussian` Significance Pruning (`GPL-3.0-only`).
//!
//! Features:
//! - **`NanoGS` / `LightGaussian` Pruning & LOD Simplification:** volume-weighted opacity
//!   significance scoring, threshold pruning, and covariance-preserving spatial voxel merging.
//! - **`KHR_spz` Binary Codec:** `10-10-10-2` smallest-3 quaternions, `fp16` or 24-bit
//!   fixed-point grid positions, `fp16` or `log-u8` scales, `u8x3` SH DC color, `u8` opacity,
//!   and optional deterministic LZ77 compression targeting `<= 25 MB` per `5M` source splats.
//! - **Embedded `EXT_fp_causal_field` Sidecar:** lossless binary serialization of sparse
//!   `WorldField` chunks (`FieldChunk3D`), `ResponseCardGpu128[]` palette, `LangSplatV2Dict`
//!   `256`-atom table (+ `SemanticSparseCode12[]`), and `CausalClusterBinding16[]`.
//! - **Valid GLB 2.0 Container:** full JSON + BIN chunk serializer and round-trip deserializer.

use std::collections::BTreeMap;

use bevy_math::{Quat, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_core::causal_field::{
    CausalClusterBinding16, FIELD_CHUNK_CELLS, FieldChunk3D, FieldChunkCoord, LangSplatV2Dict,
    ResponseCardGpu128, SemanticSparseCode12, WorldField, WorldFieldCell32,
};
use foreplay_flora::splat::{
    f16_to_f32, f32_to_f16, pack_quat_spz_10_10_10_2, unpack_quat_spz_10_10_10_2,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// GLB 2.0 magic (`"glTF"` little-endian).
pub const GLB_MAGIC: u32 = 0x4654_6C67;
/// GLB 2.0 format version.
pub const GLB_VERSION: u32 = 2;
/// GLB JSON chunk type (`"JSON"`).
pub const GLB_CHUNK_JSON: u32 = 0x4E4F_534A;
/// GLB BIN chunk type (`"BIN\0"`).
pub const GLB_CHUNK_BIN: u32 = 0x004E_4942;

/// SPZ binary magic (`"NGSP"` little-endian = `0x5053474E`).
pub const SPZ_MAGIC: u32 = 0x5053_474E;
/// SPZ binary format version implemented here.
pub const SPZ_VERSION: u32 = 3;
/// `EXT_fp_causal_field` sidecar binary magic (`"FPCF"`).
pub const EXT_FP_CAUSAL_FIELD_MAGIC: [u8; 4] = *b"FPCF";
/// Target disk ceiling (`25 MB` = `25,000,000` bytes) for `5M` source splats after `NanoGS` pruning.
pub const TARGET_MAX_BYTES_PER_5M_SPLATS: usize = 25_000_000;

/// Errors emitted by `KHR_gaussian_splatting` / `KHR_spz` / `EXT_fp_causal_field` operations.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum KhrSpzError {
    #[error("buffer truncated or invalid size: {0}")]
    Truncated(String),
    #[error("invalid magic header: {0}")]
    InvalidMagic(String),
    #[error("unsupported format version: {0}")]
    UnsupportedVersion(u32),
    #[error("checksum mismatch: expected {expected:#018x}, computed {computed:#018x}")]
    ChecksumMismatch { expected: u64, computed: u64 },
    #[error("invalid glTF JSON or missing extension: {0}")]
    InvalidGltfJson(String),
}

// ============================================================================
// 1. Source Splat & NanoGS / LightGaussian Pruning + LOD Simplification
// ============================================================================

/// Uncompressed source 3D Gaussian splat prior to `NanoGS` pruning & `KHR_spz` encoding.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GaussianSplatSource {
    pub position: [f32; 3],
    pub scale: [f32; 3],
    pub rotation_xyzw: [f32; 4],
    pub opacity: f32,
    pub sh_dc_rgb: [f32; 3],
    pub cluster_id: u32,
}

impl Default for GaussianSplatSource {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            scale: [0.05, 0.05, 0.05],
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            opacity: 1.0,
            sh_dc_rgb: [0.5, 0.5, 0.5],
            cluster_id: 0,
        }
    }
}

/// Configuration for `NanoGS` / `LightGaussian` significance pruning & LOD simplification.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NanoGsPruneConfig {
    /// Target fraction of source splats to retain (`(0.0, 1.0]`). Default `0.20` (5x pruning).
    pub target_keep_ratio: f32,
    /// Hard minimum opacity threshold below which splats are discarded immediately.
    pub min_opacity: f32,
    /// Optional voxel cell size (meters) for merging excess/low-significance splats into LOD proxies.
    pub lod_merge_cell_size_m: f32,
    /// Optional hard cap on output splat count.
    pub max_splats: Option<usize>,
}

impl Default for NanoGsPruneConfig {
    fn default() -> Self {
        Self {
            target_keep_ratio: 0.20,
            min_opacity: 0.015,
            lod_merge_cell_size_m: 0.0,
            max_splats: None,
        }
    }
}

/// Telemetry emitted by [`prune_and_simplify_nanogs`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NanoGsPruneReceipt {
    pub source_count: usize,
    pub kept_count: usize,
    pub merged_proxy_count: usize,
    pub discarded_count: usize,
    pub compression_ratio: f32,
    pub retained_significance_fraction: f32,
}

/// Single LOD tier produced by [`build_nanogs_lod_hierarchy`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NanoGsLodLevel {
    pub lod_index: u32,
    pub cell_size_m: f32,
    pub splats: Vec<GaussianSplatSource>,
    pub receipt: NanoGsPruneReceipt,
}

/// Compute `LightGaussian` / `NanoGS` volume-weighted significance score for a single splat.
#[inline]
#[must_use]
pub fn compute_splat_significance(s: &GaussianSplatSource) -> f32 {
    let sx = s.scale[0].abs().max(1e-5);
    let sy = s.scale[1].abs().max(1e-5);
    let sz = s.scale[2].abs().max(1e-5);
    let vol_proxy = (sx * sy * sz).cbrt();
    let luma = (0.2126 * s.sh_dc_rgb[0] + 0.7152 * s.sh_dc_rgb[1] + 0.0722 * s.sh_dc_rgb[2])
        .clamp(0.0, 4.0);
    s.opacity.clamp(0.0, 1.0) * vol_proxy * (0.25 + luma)
}

/// Perform `NanoGS` / `LightGaussian` significance pruning and optional covariance-preserving LOD merge.
#[must_use]
pub fn prune_and_simplify_nanogs(
    splats: &[GaussianSplatSource],
    cfg: &NanoGsPruneConfig,
) -> (Vec<GaussianSplatSource>, NanoGsPruneReceipt) {
    if splats.is_empty() {
        return (
            Vec::new(),
            NanoGsPruneReceipt {
                source_count: 0,
                kept_count: 0,
                merged_proxy_count: 0,
                discarded_count: 0,
                compression_ratio: 1.0,
                retained_significance_fraction: 1.0,
            },
        );
    }

    let mut total_sig = 0.0_f64;
    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(splats.len());
    for (idx, s) in splats.iter().enumerate() {
        let sig = compute_splat_significance(s);
        total_sig += f64::from(sig);
        if s.opacity >= cfg.min_opacity && sig > 0.0 {
            scored.push((idx, sig));
        }
    }

    scored.sort_by(|a, b| b.1.total_cmp(&a.1));

    let keep_ratio = cfg.target_keep_ratio.clamp(0.001, 1.0);
    let mut keep_target = ((splats.len() as f32) * keep_ratio).ceil() as usize;
    if let Some(cap) = cfg.max_splats {
        keep_target = keep_target.min(cap);
    }
    keep_target = keep_target.min(scored.len());

    let mut top_kept: Vec<(usize, f32)> = scored[..keep_target].to_vec();
    top_kept.sort_unstable_by_key(|&(idx, _)| idx);

    let mut out = Vec::with_capacity(keep_target + 64);
    let mut kept_sig = 0.0_f64;
    for &(idx, sig) in &top_kept {
        out.push(splats[idx]);
        kept_sig += f64::from(sig);
    }

    let mut merged_proxy_count = 0usize;
    if cfg.lod_merge_cell_size_m > 1e-4 && keep_target < scored.len() {
        type VoxelMergeBuckets = BTreeMap<(u32, [i32; 3]), Vec<(usize, f32)>>;
        let cell = cfg.lod_merge_cell_size_m;
        let mut buckets: VoxelMergeBuckets = BTreeMap::new();
        for &(idx, sig) in scored.iter().skip(keep_target) {
            let p = splats[idx].position;
            let key = (
                splats[idx].cluster_id,
                [
                    (p[0] / cell).floor() as i32,
                    (p[1] / cell).floor() as i32,
                    (p[2] / cell).floor() as i32,
                ],
            );
            buckets.entry(key).or_default().push((idx, sig));
        }
        for ((cluster_id, _), group) in buckets {
            if group.is_empty() {
                continue;
            }
            let merged = merge_splat_group(splats, &group, cluster_id);
            kept_sig += f64::from(compute_splat_significance(&merged));
            out.push(merged);
            merged_proxy_count += 1;
        }
    }

    let kept_count = out.len();
    let discarded_count = splats.len().saturating_sub(kept_count);
    let compression_ratio = (splats.len() as f32) / (kept_count.max(1) as f32);
    let retained_significance_fraction = if total_sig > 1e-9 {
        (kept_sig / total_sig).clamp(0.0, 1.0) as f32
    } else {
        1.0
    };

    (
        out,
        NanoGsPruneReceipt {
            source_count: splats.len(),
            kept_count,
            merged_proxy_count,
            discarded_count,
            compression_ratio,
            retained_significance_fraction,
        },
    )
}

/// Build a multi-level progressive `NanoGS` LOD hierarchy (`LOD0`..`LOD{levels-1}`).
#[must_use]
pub fn build_nanogs_lod_hierarchy(
    splats: &[GaussianSplatSource],
    levels: usize,
    base_cell_size_m: f32,
) -> Vec<NanoGsLodLevel> {
    let count = levels.clamp(1, 6);
    let mut out = Vec::with_capacity(count);
    for l in 0..count {
        let ratio = (0.5_f32).powi(l as i32);
        let cell = if l == 0 {
            0.0
        } else {
            base_cell_size_m.max(0.05) * (2.0_f32).powi((l - 1) as i32)
        };
        let cfg = NanoGsPruneConfig {
            target_keep_ratio: ratio,
            min_opacity: 0.01,
            lod_merge_cell_size_m: cell,
            max_splats: None,
        };
        let (lod_splats, receipt) = prune_and_simplify_nanogs(splats, &cfg);
        out.push(NanoGsLodLevel {
            lod_index: l as u32,
            cell_size_m: cell,
            splats: lod_splats,
            receipt,
        });
    }
    out
}

fn merge_splat_group(
    splats: &[GaussianSplatSource],
    group: &[(usize, f32)],
    cluster_id: u32,
) -> GaussianSplatSource {
    let mut w_sum = 0.0_f32;
    let mut pos = Vec3::ZERO;
    let mut rgb = Vec3::ZERO;
    let mut opacity_prod = 1.0_f32;
    let mut q_acc = [0.0_f32; 4];
    let q_ref = Quat::from_array(splats[group[0].0].rotation_xyzw).normalize();

    for &(idx, sig) in group {
        let s = &splats[idx];
        let w = sig.max(1e-6);
        w_sum += w;
        pos += Vec3::from_array(s.position) * w;
        rgb += Vec3::from_array(s.sh_dc_rgb) * w;
        opacity_prod *= 1.0 - s.opacity.clamp(0.0, 0.99);
        let mut q = Quat::from_array(s.rotation_xyzw).normalize();
        if q.dot(q_ref) < 0.0 {
            q = -q;
        }
        q_acc[0] += q.x * w;
        q_acc[1] += q.y * w;
        q_acc[2] += q.z * w;
        q_acc[3] += q.w * w;
    }

    let inv_w = 1.0 / w_sum.max(1e-6);
    let mu = pos * inv_w;
    let mut var = Vec3::ZERO;
    for &(idx, sig) in group {
        let s = &splats[idx];
        let w = sig.max(1e-6);
        let dp = Vec3::from_array(s.position) - mu;
        var.x += w * (s.scale[0] * s.scale[0] + dp.x * dp.x);
        var.y += w * (s.scale[1] * s.scale[1] + dp.y * dp.y);
        var.z += w * (s.scale[2] * s.scale[2] + dp.z * dp.z);
    }
    var *= inv_w;

    let q_final = Quat::from_xyzw(q_acc[0], q_acc[1], q_acc[2], q_acc[3]).normalize();
    GaussianSplatSource {
        position: mu.to_array(),
        scale: [
            var.x.sqrt().max(1e-4),
            var.y.sqrt().max(1e-4),
            var.z.sqrt().max(1e-4),
        ],
        rotation_xyzw: q_final.to_array(),
        opacity: (1.0 - opacity_prod).clamp(0.02, 1.0),
        sh_dc_rgb: (rgb * inv_w).to_array(),
        cluster_id,
    }
}

// ============================================================================
// 2. KHR_spz Binary Codec (10-10-10-2 Quaternions + Quantized Positions/Scales)
// ============================================================================

/// Position quantization strategy in the `KHR_spz` stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpzPositionEncoding {
    /// 24-bit signed fixed-point grid (`9 B/splat`) at `1 << fractional_bits` resolution.
    FixedPoint24 { fractional_bits: u8 },
    /// IEEE-754 binary16 (`6 B/splat`) per axis.
    Fp16,
}

/// Scale quantization strategy in the `KHR_spz` stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpzScaleEncoding {
    /// IEEE-754 binary16 (`6 B/splat`) per axis.
    Fp16,
    /// Log-scale `u8` (`3 B/splat`): `scale = exp((q - 128) / 16.0)`.
    LogU8,
}

/// Configuration for [`encode_spz`] / [`decode_spz`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpzQuantConfig {
    pub position_encoding: SpzPositionEncoding,
    pub scale_encoding: SpzScaleEncoding,
    pub compress_lz77: bool,
    pub sh_color_max: f32,
}

impl Default for SpzQuantConfig {
    fn default() -> Self {
        Self {
            position_encoding: SpzPositionEncoding::FixedPoint24 {
                fractional_bits: 12,
            },
            scale_encoding: SpzScaleEncoding::LogU8,
            compress_lz77: false,
            sh_color_max: 2.0,
        }
    }
}

impl SpzQuantConfig {
    /// High-precision `fp16` positions & scales (`20 B/splat` raw).
    #[must_use]
    pub const fn fp16_high_precision() -> Self {
        Self {
            position_encoding: SpzPositionEncoding::Fp16,
            scale_encoding: SpzScaleEncoding::Fp16,
            compress_lz77: false,
            sh_color_max: 2.0,
        }
    }

    /// Raw per-splat byte stride before optional LZ77 compression.
    #[must_use]
    pub const fn raw_bytes_per_splat(&self) -> usize {
        let pos_b = match self.position_encoding {
            SpzPositionEncoding::FixedPoint24 { .. } => 9,
            SpzPositionEncoding::Fp16 => 6,
        };
        let scale_b = match self.scale_encoding {
            SpzScaleEncoding::Fp16 => 6,
            SpzScaleEncoding::LogU8 => 3,
        };
        // pos + scale + 10-10-10-2 quat (4B) + sh_dc_rgb (3B) + opacity (1B) + cluster_id (2B)
        pos_b + scale_b + 4 + 3 + 1 + 2
    }
}

/// Encode splats into a `KHR_spz_gaussian_splats_compression` binary stream using
/// `10-10-10-2` smallest-3 quaternions and quantized positions/scales.
#[must_use]
pub fn encode_spz(splats: &[GaussianSplatSource], cfg: &SpzQuantConfig) -> Vec<u8> {
    let n = splats.len();
    let raw_stride = cfg.raw_bytes_per_splat();
    let mut raw_body = Vec::with_capacity(n * raw_stride);

    let (pos_mode, frac_bits) = match cfg.position_encoding {
        SpzPositionEncoding::FixedPoint24 { fractional_bits } => (0_u8, fractional_bits.min(18)),
        SpzPositionEncoding::Fp16 => (1_u8, 0_u8),
    };
    let scale_mode = match cfg.scale_encoding {
        SpzScaleEncoding::Fp16 => 0_u8,
        SpzScaleEncoding::LogU8 => 1_u8,
    };

    let pos_scale = (1_u32 << frac_bits) as f32;
    let color_max = cfg.sh_color_max.max(1.0);

    // Structure-of-Arrays (SoA) layout matches SPZ specification and compresses tightly!
    // 1. Positions
    for s in splats {
        match cfg.position_encoding {
            SpzPositionEncoding::FixedPoint24 { .. } => {
                for &v in &s.position {
                    let q = (v * pos_scale).round().clamp(-8_388_607.0, 8_388_607.0) as i32;
                    let le = q.to_le_bytes();
                    raw_body.extend_from_slice(&le[0..3]);
                }
            }
            SpzPositionEncoding::Fp16 => {
                for &v in &s.position {
                    raw_body.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
            }
        }
    }
    // 2. Opacity (`u8`)
    for s in splats {
        raw_body.push((s.opacity.clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    // 3. SH DC RGB (`u8x3`)
    for s in splats {
        for &c in &s.sh_dc_rgb {
            let q = ((c / color_max).clamp(0.0, 1.0) * 255.0).round() as u8;
            raw_body.push(q);
        }
    }
    // 4. Scales (`Fp16` or `LogU8`)
    for s in splats {
        match cfg.scale_encoding {
            SpzScaleEncoding::Fp16 => {
                for &sc in &s.scale {
                    raw_body.extend_from_slice(&f32_to_f16(sc.abs().max(1e-5)).to_le_bytes());
                }
            }
            SpzScaleEncoding::LogU8 => {
                for &sc in &s.scale {
                    let log_s = sc.abs().max(1e-5).ln();
                    let q = (log_s * 16.0 + 128.0).round().clamp(0.0, 255.0) as u8;
                    raw_body.push(q);
                }
            }
        }
    }
    // 5. Rotations (`10-10-10-2` smallest-3 quaternion = 4 bytes)
    for s in splats {
        let q = Quat::from_array(s.rotation_xyzw).normalize();
        let packed = pack_quat_spz_10_10_10_2(q);
        raw_body.extend_from_slice(&packed.to_le_bytes());
    }
    // 6. Causal Cluster ID (`u16` per splat for EXT_fp_causal_field binding)
    for s in splats {
        raw_body.extend_from_slice(&(s.cluster_id.min(u32::from(u16::MAX)) as u16).to_le_bytes());
    }

    let (flags, body) = if cfg.compress_lz77 && !raw_body.is_empty() {
        let comp = lz77_compress(&raw_body);
        if comp.len() < raw_body.len() {
            (1_u8, comp)
        } else {
            (0_u8, raw_body.clone())
        }
    } else {
        (0_u8, raw_body.clone())
    };

    // Header (32 bytes):
    // magic(4) + version(4) + num_points(4) + sh_degree(1) + frac_bits(1) + pos_mode(1) + scale_mode(1)
    // + flags(1) + pad(3) + sh_color_max(4) + raw_len(4) + fnv1a_lo32(4) = 32 bytes.
    let mut out = Vec::with_capacity(32 + body.len());
    out.extend_from_slice(&SPZ_MAGIC.to_le_bytes());
    out.extend_from_slice(&SPZ_VERSION.to_le_bytes());
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.push(0); // sh_degree = 0
    out.push(frac_bits);
    out.push(pos_mode);
    out.push(scale_mode);
    out.push(flags);
    out.extend_from_slice(&[0_u8; 3]);
    out.extend_from_slice(&color_max.to_le_bytes());
    out.extend_from_slice(&(raw_body.len() as u32).to_le_bytes());
    let csum = (fnv1a_64(&body) ^ (fnv1a_64(&body) >> 32)) as u32;
    out.extend_from_slice(&csum.to_le_bytes());
    out.extend_from_slice(&body);
    out
}

/// Decode a `KHR_spz` binary stream produced by [`encode_spz`].
pub fn decode_spz(bytes: &[u8]) -> Result<Vec<GaussianSplatSource>, KhrSpzError> {
    if bytes.len() < 32 {
        return Err(KhrSpzError::Truncated("SPZ header < 32 bytes".into()));
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().expect("4 bytes"));
    if magic != SPZ_MAGIC {
        return Err(KhrSpzError::InvalidMagic(format!("0x{magic:08x}")));
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
    if version != SPZ_VERSION {
        return Err(KhrSpzError::UnsupportedVersion(version));
    }
    let n = u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes")) as usize;
    let frac_bits = bytes[13];
    let pos_mode = bytes[14];
    let scale_mode = bytes[15];
    let flags = bytes[16];
    let color_max = f32::from_le_bytes(bytes[20..24].try_into().expect("4 bytes"));
    let raw_len = u32::from_le_bytes(bytes[24..28].try_into().expect("4 bytes")) as usize;
    let expected_csum = u32::from_le_bytes(bytes[28..32].try_into().expect("4 bytes"));

    let payload = &bytes[32..];
    let actual_csum = (fnv1a_64(payload) ^ (fnv1a_64(payload) >> 32)) as u32;
    if actual_csum != expected_csum {
        return Err(KhrSpzError::ChecksumMismatch {
            expected: u64::from(expected_csum),
            computed: u64::from(actual_csum),
        });
    }

    let raw_storage;
    let raw: &[u8] = if (flags & 1) != 0 {
        raw_storage = lz77_decompress(payload, raw_len)?;
        &raw_storage
    } else {
        payload
    };

    let pos_bytes = if pos_mode == 0 { 9 } else { 6 };
    let scale_bytes = if scale_mode == 0 { 6 } else { 3 };
    let expected_raw = n * (pos_bytes + 1 + 3 + scale_bytes + 4 + 2);
    if raw.len() < expected_raw {
        return Err(KhrSpzError::Truncated(format!(
            "SPZ body expected {expected_raw} bytes, got {}",
            raw.len()
        )));
    }

    let off_pos = 0usize;
    let off_opacity = off_pos + n * pos_bytes;
    let off_color = off_opacity + n;
    let off_scale = off_color + n * 3;
    let off_rot = off_scale + n * scale_bytes;
    let off_cluster = off_rot + n * 4;

    let inv_pos_scale = 1.0 / ((1_u32 << frac_bits.min(18)) as f32);
    let mut out = Vec::with_capacity(n);

    for i in 0..n {
        let position = if pos_mode == 0 {
            let base = off_pos + i * 9;
            let mut p = [0.0_f32; 3];
            for (axis, dst) in p.iter_mut().enumerate() {
                let b = &raw[base + axis * 3..base + axis * 3 + 3];
                let sign = if (b[2] & 0x80) != 0 { 0xFF } else { 0x00 };
                let q = i32::from_le_bytes([b[0], b[1], b[2], sign]);
                *dst = (q as f32) * inv_pos_scale;
            }
            p
        } else {
            let base = off_pos + i * 6;
            [
                f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]])),
                f16_to_f32(u16::from_le_bytes([raw[base + 2], raw[base + 3]])),
                f16_to_f32(u16::from_le_bytes([raw[base + 4], raw[base + 5]])),
            ]
        };

        let opacity = f32::from(raw[off_opacity + i]) / 255.0;

        let c_base = off_color + i * 3;
        let sh_dc_rgb = [
            (f32::from(raw[c_base]) / 255.0) * color_max,
            (f32::from(raw[c_base + 1]) / 255.0) * color_max,
            (f32::from(raw[c_base + 2]) / 255.0) * color_max,
        ];

        let scale = if scale_mode == 0 {
            let s_base = off_scale + i * 6;
            [
                f16_to_f32(u16::from_le_bytes([raw[s_base], raw[s_base + 1]])),
                f16_to_f32(u16::from_le_bytes([raw[s_base + 2], raw[s_base + 3]])),
                f16_to_f32(u16::from_le_bytes([raw[s_base + 4], raw[s_base + 5]])),
            ]
        } else {
            let s_base = off_scale + i * 3;
            [
                ((f32::from(raw[s_base]) - 128.0) / 16.0).exp(),
                ((f32::from(raw[s_base + 1]) - 128.0) / 16.0).exp(),
                ((f32::from(raw[s_base + 2]) - 128.0) / 16.0).exp(),
            ]
        };

        let r_base = off_rot + i * 4;
        let rot_packed = u32::from_le_bytes(raw[r_base..r_base + 4].try_into().expect("4 bytes"));
        let quat = unpack_quat_spz_10_10_10_2(rot_packed);

        let cl_base = off_cluster + i * 2;
        let cluster_id = u32::from(u16::from_le_bytes([raw[cl_base], raw[cl_base + 1]]));

        out.push(GaussianSplatSource {
            position,
            scale,
            rotation_xyzw: quat.to_array(),
            opacity,
            sh_dc_rgb,
            cluster_id,
        });
    }

    Ok(out)
}

// ============================================================================
// 3. EXT_fp_causal_field Sidecar Binary Payload
// ============================================================================

/// Serialized sparse `WorldField` chunk record matching [`FieldChunk3D`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldFieldChunkSidecar {
    pub coord: FieldChunkCoord,
    pub populated_mask: [u64; 4],
    pub max_tier: u8,
    pub last_touched_epoch: u16,
    pub cells: Vec<WorldFieldCell32>,
}

/// Complete `EXT_fp_causal_field` sidecar payload embedded inside glTF 2.0 `.glb` exports.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExtFpCausalFieldPayload {
    pub cell_size_m: f32,
    pub epoch: u16,
    pub chunks: Vec<WorldFieldChunkSidecar>,
    pub response_cards: Vec<ResponseCardGpu128>,
    pub lang_dict: LangSplatV2Dict,
    pub semantic_codes: Vec<SemanticSparseCode12>,
    pub cluster_bindings: Vec<CausalClusterBinding16>,
}

impl ExtFpCausalFieldPayload {
    /// Construct from live `WorldField`, `ResponseCardGpu128[]`, `LangSplatV2Dict`, and bindings.
    #[must_use]
    pub fn from_world_field(
        world_field: &WorldField,
        response_cards: Vec<ResponseCardGpu128>,
        lang_dict: LangSplatV2Dict,
        semantic_codes: Vec<SemanticSparseCode12>,
        cluster_bindings: Vec<CausalClusterBinding16>,
    ) -> Self {
        let chunks = world_field
            .chunks
            .values()
            .map(|c| WorldFieldChunkSidecar {
                coord: c.coord,
                populated_mask: c.populated_mask,
                max_tier: c.max_tier as u8,
                last_touched_epoch: c.last_touched_epoch,
                cells: c.cells.clone(),
            })
            .collect();
        Self {
            cell_size_m: world_field.cell_size_m,
            epoch: world_field.epoch,
            chunks,
            response_cards,
            lang_dict,
            semantic_codes,
            cluster_bindings,
        }
    }

    /// Reconstruct the sparse [`WorldField`] from the decoded sidecar chunks.
    #[must_use]
    pub fn to_world_field(&self) -> WorldField {
        let mut wf = WorldField::new(self.cell_size_m);
        wf.epoch = self.epoch;
        for c in &self.chunks {
            let mut chunk = FieldChunk3D::new(c.coord);
            chunk.populated_mask = c.populated_mask;
            chunk.max_tier = foreplay_core::causal_field::ActiveTier::from_u8(c.max_tier);
            chunk.last_touched_epoch = c.last_touched_epoch;
            let copy_len = c.cells.len().min(FIELD_CHUNK_CELLS);
            chunk.cells[..copy_len].copy_from_slice(&c.cells[..copy_len]);
            wf.chunks.insert(c.coord, chunk);
        }
        wf
    }

    /// Encode into a deterministic, checksummed binary `EXT_fp_causal_field` sidecar blob.
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut body = Vec::with_capacity(
            64 + self.chunks.len() * 8224
                + self.response_cards.len() * 128
                + self.lang_dict.dict_bytes()
                + self.semantic_codes.len() * 12
                + self.cluster_bindings.len() * 16,
        );

        body.extend_from_slice(&self.cell_size_m.to_le_bytes());
        body.extend_from_slice(&self.epoch.to_le_bytes());
        body.extend_from_slice(&0_u16.to_le_bytes());

        // Counts
        body.extend_from_slice(&(self.chunks.len() as u32).to_le_bytes());
        body.extend_from_slice(&(self.response_cards.len() as u32).to_le_bytes());
        body.extend_from_slice(&(self.lang_dict.dim as u32).to_le_bytes());
        body.extend_from_slice(&(self.lang_dict.atom_labels.len() as u32).to_le_bytes());
        body.extend_from_slice(&(self.semantic_codes.len() as u32).to_le_bytes());
        body.extend_from_slice(&(self.cluster_bindings.len() as u32).to_le_bytes());

        // 1. WorldFieldChunks
        for ch in &self.chunks {
            body.extend_from_slice(&ch.coord.x.to_le_bytes());
            body.extend_from_slice(&ch.coord.y.to_le_bytes());
            body.extend_from_slice(&ch.coord.z.to_le_bytes());
            for m in ch.populated_mask {
                body.extend_from_slice(&m.to_le_bytes());
            }
            body.push(ch.max_tier);
            body.push(0);
            body.extend_from_slice(&ch.last_touched_epoch.to_le_bytes());
            body.extend_from_slice(&(ch.cells.len() as u32).to_le_bytes());
            for cell in &ch.cells {
                body.extend_from_slice(bytemuck::bytes_of(cell));
            }
        }

        // 2. ResponseCardGpu128[]
        for card in &self.response_cards {
            body.extend_from_slice(bytemuck::bytes_of(card));
        }

        // 3. LangSplatV2Dict (256-atom sparse table)
        body.extend_from_slice(&(self.lang_dict.atoms_fp16.len() as u32).to_le_bytes());
        for &a in &self.lang_dict.atoms_fp16 {
            body.extend_from_slice(&a.to_le_bytes());
        }
        for lbl in &self.lang_dict.atom_labels {
            let b = lbl.as_bytes();
            let len = b.len().min(u16::MAX as usize) as u16;
            body.extend_from_slice(&len.to_le_bytes());
            body.extend_from_slice(&b[..len as usize]);
        }

        // 4. SemanticSparseCode12[]
        for code in &self.semantic_codes {
            body.extend_from_slice(bytemuck::bytes_of(code));
        }

        // 5. CausalClusterBinding16[]
        for binding in &self.cluster_bindings {
            body.extend_from_slice(bytemuck::bytes_of(binding));
        }

        let checksum = fnv1a_64(&body);
        let mut out = Vec::with_capacity(16 + body.len());
        out.extend_from_slice(&EXT_FP_CAUSAL_FIELD_MAGIC);
        out.extend_from_slice(&1_u32.to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    /// Decode an `EXT_fp_causal_field` sidecar payload losslessly.
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, KhrSpzError> {
        if bytes.len() < 16 + 32 {
            return Err(KhrSpzError::Truncated(
                "EXT_fp_causal_field < 48 bytes".into(),
            ));
        }
        if bytes[0..4] != EXT_FP_CAUSAL_FIELD_MAGIC {
            return Err(KhrSpzError::InvalidMagic("expected FPCF".into()));
        }
        let ver = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
        if ver != 1 {
            return Err(KhrSpzError::UnsupportedVersion(ver));
        }
        let expected_sum = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
        let body = &bytes[16..];
        let actual_sum = fnv1a_64(body);
        if actual_sum != expected_sum {
            return Err(KhrSpzError::ChecksumMismatch {
                expected: expected_sum,
                computed: actual_sum,
            });
        }

        let mut cur = 0usize;
        let read_u32 = |c: &mut usize| -> Result<u32, KhrSpzError> {
            if *c + 4 > body.len() {
                return Err(KhrSpzError::Truncated("u32".into()));
            }
            let v = u32::from_le_bytes(body[*c..*c + 4].try_into().expect("4 bytes"));
            *c += 4;
            Ok(v)
        };
        let read_u16 = |c: &mut usize| -> Result<u16, KhrSpzError> {
            if *c + 2 > body.len() {
                return Err(KhrSpzError::Truncated("u16".into()));
            }
            let v = u16::from_le_bytes([body[*c], body[*c + 1]]);
            *c += 2;
            Ok(v)
        };
        let read_u64 = |c: &mut usize| -> Result<u64, KhrSpzError> {
            if *c + 8 > body.len() {
                return Err(KhrSpzError::Truncated("u64".into()));
            }
            let v = u64::from_le_bytes(body[*c..*c + 8].try_into().expect("8 bytes"));
            *c += 8;
            Ok(v)
        };

        let cell_size_m = f32::from_bits(read_u32(&mut cur)?);
        let epoch = read_u16(&mut cur)?;
        let _pad = read_u16(&mut cur)?;

        let chunk_count = read_u32(&mut cur)? as usize;
        let card_count = read_u32(&mut cur)? as usize;
        let dict_dim = read_u32(&mut cur)? as usize;
        let label_count = read_u32(&mut cur)? as usize;
        let code_count = read_u32(&mut cur)? as usize;
        let binding_count = read_u32(&mut cur)? as usize;

        let mut chunks = Vec::with_capacity(chunk_count.min(4096));
        for _ in 0..chunk_count {
            let cx = read_u32(&mut cur)? as i32;
            let cy = read_u32(&mut cur)? as i32;
            let cz = read_u32(&mut cur)? as i32;
            let populated_mask = [
                read_u64(&mut cur)?,
                read_u64(&mut cur)?,
                read_u64(&mut cur)?,
                read_u64(&mut cur)?,
            ];
            if cur + 4 > body.len() {
                return Err(KhrSpzError::Truncated("chunk meta".into()));
            }
            let max_tier = body[cur];
            let last_touched_epoch = u16::from_le_bytes([body[cur + 2], body[cur + 3]]);
            cur += 4;
            let cell_len = read_u32(&mut cur)? as usize;
            let cells = read_pod_vec::<WorldFieldCell32>(body, &mut cur, cell_len)?;
            chunks.push(WorldFieldChunkSidecar {
                coord: FieldChunkCoord {
                    x: cx,
                    y: cy,
                    z: cz,
                },
                populated_mask,
                max_tier,
                last_touched_epoch,
                cells,
            });
        }

        let response_cards = read_pod_vec::<ResponseCardGpu128>(body, &mut cur, card_count)?;

        let fp16_len = read_u32(&mut cur)? as usize;
        if cur + fp16_len * 2 > body.len() {
            return Err(KhrSpzError::Truncated("atoms_fp16".into()));
        }
        let mut atoms_fp16 = Vec::with_capacity(fp16_len);
        for _ in 0..fp16_len {
            atoms_fp16.push(read_u16(&mut cur)?);
        }
        let mut atom_labels = Vec::with_capacity(label_count);
        for _ in 0..label_count {
            let len = read_u16(&mut cur)? as usize;
            if cur + len > body.len() {
                return Err(KhrSpzError::Truncated("atom label".into()));
            }
            let s = String::from_utf8_lossy(&body[cur..cur + len]).into_owned();
            cur += len;
            atom_labels.push(s);
        }

        let semantic_codes = read_pod_vec::<SemanticSparseCode12>(body, &mut cur, code_count)?;
        let cluster_bindings =
            read_pod_vec::<CausalClusterBinding16>(body, &mut cur, binding_count)?;

        Ok(Self {
            cell_size_m,
            epoch,
            chunks,
            response_cards,
            lang_dict: LangSplatV2Dict {
                dim: dict_dim,
                atoms_fp16,
                atom_labels,
            },
            semantic_codes,
            cluster_bindings,
        })
    }
}

fn read_pod_vec<T: Pod + Zeroable>(
    buf: &[u8],
    cur: &mut usize,
    count: usize,
) -> Result<Vec<T>, KhrSpzError> {
    let elem_size = std::mem::size_of::<T>();
    let byte_len = count
        .checked_mul(elem_size)
        .ok_or_else(|| KhrSpzError::Truncated("pod vec overflow".into()))?;
    if *cur + byte_len > buf.len() {
        return Err(KhrSpzError::Truncated("pod vec truncated".into()));
    }
    let mut out = vec![T::zeroed(); count];
    let dst = bytemuck::cast_slice_mut::<T, u8>(&mut out);
    dst.copy_from_slice(&buf[*cur..*cur + byte_len]);
    *cur += byte_len;
    Ok(out)
}

// ============================================================================
// 4. Genuine glTF 2.0 `.glb` Exporter & Importer
// ============================================================================

/// Summary receipt returned by [`KhrGaussianGlbExporter::export_glb`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KhrGaussianGlbReceipt {
    pub total_glb_bytes: usize,
    pub spz_bytes: usize,
    pub causal_field_bytes: usize,
    pub source_splat_count: usize,
    pub exported_splat_count: usize,
    pub bytes_per_exported_splat: f64,
    pub projected_5m_source_bytes: usize,
    pub prune_receipt: NanoGsPruneReceipt,
}

/// Decoded contents of a glTF 2.0 `KHR_gaussian_splatting` + `KHR_spz` + `EXT_fp_causal_field` `.glb`.
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedGaussianGlb {
    pub gltf_json: serde_json::Value,
    pub splats: Vec<GaussianSplatSource>,
    pub causal_field: ExtFpCausalFieldPayload,
    pub spz_bytes_len: usize,
}

/// glTF 2.0 `.glb` exporter/importer wiring `NanoGS` pruning + `KHR_spz` + `EXT_fp_causal_field`.
#[derive(Clone, Copy, Debug, Default)]
pub struct KhrGaussianGlbExporter {
    pub prune_config: NanoGsPruneConfig,
    pub spz_config: SpzQuantConfig,
}

impl KhrGaussianGlbExporter {
    /// Export splats and causal sidecar into a valid glTF 2.0 `.glb` binary buffer.
    #[must_use]
    pub fn export_glb(
        &self,
        asset_name: &str,
        source_splats: &[GaussianSplatSource],
        causal_field: &ExtFpCausalFieldPayload,
    ) -> (Vec<u8>, KhrGaussianGlbReceipt) {
        let (pruned, prune_receipt) = prune_and_simplify_nanogs(source_splats, &self.prune_config);
        let spz_bytes = encode_spz(&pruned, &self.spz_config);
        let causal_bytes = causal_field.encode_bytes();

        // Build unified BIN buffer: [spz_bytes padded to 4B] + [causal_bytes padded to 4B].
        let spz_off = 0usize;
        let spz_len = spz_bytes.len();
        let spz_padded = spz_len.next_multiple_of(4);
        let cf_off = spz_padded;
        let cf_len = causal_bytes.len();
        let cf_padded = cf_len.next_multiple_of(4);

        let mut bin_chunk = Vec::with_capacity(spz_padded + cf_padded);
        bin_chunk.extend_from_slice(&spz_bytes);
        bin_chunk.resize(spz_padded, 0);
        bin_chunk.extend_from_slice(&causal_bytes);
        bin_chunk.resize(spz_padded + cf_padded, 0);

        let (bmin, bmax) = splat_bounds(&pruned);
        let gltf_json = serde_json::json!({
            "asset": {
                "version": "2.0",
                "generator": "Foreplay MandalaEffect KHR_gaussian_splatting/SPZ Exporter"
            },
            "extensionsUsed": [
                "KHR_gaussian_splatting",
                "KHR_spz_gaussian_splats_compression",
                "EXT_fp_causal_field"
            ],
            "extensionsRequired": [
                "KHR_gaussian_splatting"
            ],
            "scene": 0,
            "scenes": [{ "name": asset_name, "nodes": [0] }],
            "nodes": [{ "name": asset_name, "mesh": 0 }],
            "buffers": [{ "byteLength": bin_chunk.len() }],
            "bufferViews": [
                {
                    "buffer": 0,
                    "byteOffset": spz_off,
                    "byteLength": spz_len,
                    "name": "khr_spz_stream"
                },
                {
                    "buffer": 0,
                    "byteOffset": cf_off,
                    "byteLength": cf_len,
                    "name": "ext_fp_causal_field_sidecar"
                }
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": pruned.len(),
                    "type": "VEC3",
                    "min": bmin,
                    "max": bmax
                }
            ],
            "meshes": [
                {
                    "name": asset_name,
                    "primitives": [
                        {
                            "mode": 0,
                            "attributes": { "POSITION": 0 },
                            "extensions": {
                                "KHR_gaussian_splatting": {
                                    "kernel": "ellipse",
                                    "colorSpace": "srgb_rec709_display",
                                    "shDegree": 0,
                                    "count": pruned.len(),
                                    "compression": {
                                        "KHR_spz_gaussian_splats_compression": {
                                            "bufferView": 0,
                                            "spzVersion": SPZ_VERSION,
                                            "quaternionFormat": "10_10_10_2_smallest3"
                                        }
                                    }
                                },
                                "KHR_spz_gaussian_splats_compression": {
                                    "bufferView": 0
                                }
                            }
                        }
                    ]
                }
            ],
            "extensions": {
                "EXT_fp_causal_field": {
                    "version": 1,
                    "bufferView": 1,
                    "worldFieldChunks": causal_field.chunks.len(),
                    "responseCardCount": causal_field.response_cards.len(),
                    "langSplatAtoms": 256,
                    "langSplatDim": causal_field.lang_dict.dim,
                    "clusterBindingCount": causal_field.cluster_bindings.len()
                }
            }
        });

        let mut json_bytes = serde_json::to_vec(&gltf_json).expect("serialize glTF JSON");
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }

        let total_glb_bytes = 12 + 8 + json_bytes.len() + 8 + bin_chunk.len();
        let mut glb = Vec::with_capacity(total_glb_bytes);
        glb.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        glb.extend_from_slice(&GLB_VERSION.to_le_bytes());
        glb.extend_from_slice(&(total_glb_bytes as u32).to_le_bytes());

        // JSON chunk
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
        glb.extend_from_slice(&json_bytes);

        // BIN chunk
        glb.extend_from_slice(&(bin_chunk.len() as u32).to_le_bytes());
        glb.extend_from_slice(&GLB_CHUNK_BIN.to_le_bytes());
        glb.extend_from_slice(&bin_chunk);

        let exported_count = pruned.len();
        let bytes_per_exported_splat = if exported_count > 0 {
            spz_len as f64 / exported_count as f64
        } else {
            0.0
        };
        let keep = self.prune_config.target_keep_ratio.clamp(0.001, 1.0) as f64;
        let projected_5m_source_bytes = ((5_000_000.0 * keep) * bytes_per_exported_splat).ceil()
            as usize
            + cf_len
            + json_bytes.len()
            + 28;

        let receipt = KhrGaussianGlbReceipt {
            total_glb_bytes,
            spz_bytes: spz_len,
            causal_field_bytes: cf_len,
            source_splat_count: source_splats.len(),
            exported_splat_count: exported_count,
            bytes_per_exported_splat,
            projected_5m_source_bytes,
            prune_receipt,
        };

        (glb, receipt)
    }

    /// Import and validate a GLB 2.0 `KHR_gaussian_splatting` + `KHR_spz` + `EXT_fp_causal_field` container.
    pub fn import_glb(glb_bytes: &[u8]) -> Result<ImportedGaussianGlb, KhrSpzError> {
        if glb_bytes.len() < 20 {
            return Err(KhrSpzError::Truncated("GLB < 20 bytes".into()));
        }
        let magic = u32::from_le_bytes(glb_bytes[0..4].try_into().expect("4 bytes"));
        if magic != GLB_MAGIC {
            return Err(KhrSpzError::InvalidMagic(format!("0x{magic:08x}")));
        }
        let version = u32::from_le_bytes(glb_bytes[4..8].try_into().expect("4 bytes"));
        if version != GLB_VERSION {
            return Err(KhrSpzError::UnsupportedVersion(version));
        }
        let declared_len =
            u32::from_le_bytes(glb_bytes[8..12].try_into().expect("4 bytes")) as usize;
        if glb_bytes.len() < declared_len {
            return Err(KhrSpzError::Truncated(
                "GLB shorter than declared length".into(),
            ));
        }

        // Chunk 0: JSON
        let mut cur = 12usize;
        let json_len =
            u32::from_le_bytes(glb_bytes[cur..cur + 4].try_into().expect("4 bytes")) as usize;
        let json_type =
            u32::from_le_bytes(glb_bytes[cur + 4..cur + 8].try_into().expect("4 bytes"));
        cur += 8;
        if json_type != GLB_CHUNK_JSON || cur + json_len > declared_len {
            return Err(KhrSpzError::InvalidGltfJson("missing JSON chunk".into()));
        }
        let gltf_json: serde_json::Value = serde_json::from_slice(&glb_bytes[cur..cur + json_len])
            .map_err(|e| KhrSpzError::InvalidGltfJson(e.to_string()))?;
        cur += json_len;

        // Chunk 1: BIN
        if cur + 8 > declared_len {
            return Err(KhrSpzError::Truncated("missing BIN chunk".into()));
        }
        let bin_len =
            u32::from_le_bytes(glb_bytes[cur..cur + 4].try_into().expect("4 bytes")) as usize;
        let bin_type = u32::from_le_bytes(glb_bytes[cur + 4..cur + 8].try_into().expect("4 bytes"));
        cur += 8;
        if bin_type != GLB_CHUNK_BIN || cur + bin_len > declared_len {
            return Err(KhrSpzError::Truncated("truncated BIN chunk".into()));
        }
        let bin = &glb_bytes[cur..cur + bin_len];

        let views = gltf_json["bufferViews"]
            .as_array()
            .ok_or_else(|| KhrSpzError::InvalidGltfJson("missing bufferViews".into()))?;
        let spz_bv_idx = gltf_json["meshes"][0]["primitives"][0]["extensions"]
            ["KHR_spz_gaussian_splats_compression"]["bufferView"]
            .as_u64()
            .ok_or_else(|| {
                KhrSpzError::InvalidGltfJson("missing KHR_spz_gaussian_splats_compression".into())
            })? as usize;
        let cf_bv_idx = gltf_json["extensions"]["EXT_fp_causal_field"]["bufferView"]
            .as_u64()
            .ok_or_else(|| KhrSpzError::InvalidGltfJson("missing EXT_fp_causal_field".into()))?
            as usize;

        let spz_slice = slice_buffer_view(bin, views, spz_bv_idx)?;
        let cf_slice = slice_buffer_view(bin, views, cf_bv_idx)?;

        let splats = decode_spz(spz_slice)?;
        let causal_field = ExtFpCausalFieldPayload::decode_bytes(cf_slice)?;

        Ok(ImportedGaussianGlb {
            gltf_json,
            splats,
            causal_field,
            spz_bytes_len: spz_slice.len(),
        })
    }
}

fn slice_buffer_view<'a>(
    bin: &'a [u8],
    views: &[serde_json::Value],
    idx: usize,
) -> Result<&'a [u8], KhrSpzError> {
    let bv = views
        .get(idx)
        .ok_or_else(|| KhrSpzError::InvalidGltfJson(format!("missing bufferView {idx}")))?;
    let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
    let len = bv["byteLength"]
        .as_u64()
        .ok_or_else(|| KhrSpzError::InvalidGltfJson("bufferView missing byteLength".into()))?
        as usize;
    bin.get(off..off + len)
        .ok_or_else(|| KhrSpzError::Truncated("bufferView exceeds BIN chunk".into()))
}

fn splat_bounds(splats: &[GaussianSplatSource]) -> ([f32; 3], [f32; 3]) {
    if splats.is_empty() {
        return ([0.0; 3], [0.0; 3]);
    }
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for s in splats {
        for i in 0..3 {
            bmin[i] = bmin[i].min(s.position[i]);
            bmax[i] = bmax[i].max(s.position[i]);
        }
    }
    (bmin, bmax)
}

#[inline]
fn fnv1a_64(data: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = OFFSET_BASIS;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(PRIME);
    }
    h
}

/// Deterministic sliding-window LZ77 compressor (window <= 4096, match len 3..=18).
fn lz77_compress(src: &[u8]) -> Vec<u8> {
    if src.is_empty() {
        return Vec::new();
    }
    let mut head = [-1_i32; 4096];
    let mut prev = vec![-1_i32; src.len()];
    let mut out = Vec::with_capacity(src.len());
    let mut i = 0usize;

    while i < src.len() {
        let flag_pos = out.len();
        out.push(0);
        let mut flags = 0_u8;
        for bit in 0..8 {
            if i >= src.len() {
                break;
            }
            let mut best_len = 0usize;
            let mut best_dist = 0usize;
            if i + 3 <= src.len() {
                let h = (((src[i] as usize) << 4)
                    ^ ((src[i + 1] as usize) << 2)
                    ^ (src[i + 2] as usize))
                    & 4095;
                let mut cand = head[h];
                let mut steps = 0usize;
                while cand >= 0 && steps < 24 {
                    let c = cand as usize;
                    let dist = i - c;
                    if dist > 4096 || dist == 0 {
                        break;
                    }
                    let max_m = (src.len() - i).min(18);
                    let mut m = 0usize;
                    while m < max_m && src[c + m] == src[i + m] {
                        m += 1;
                    }
                    if m >= 3 && m > best_len {
                        best_len = m;
                        best_dist = dist;
                        if m == 18 {
                            break;
                        }
                    }
                    cand = prev[c];
                    steps += 1;
                }
                prev[i] = head[h];
                head[h] = i as i32;
            }

            if best_len >= 3 {
                flags |= 1 << bit;
                let dist_m1 = (best_dist - 1) as u16;
                let len_m3 = (best_len - 3) as u16;
                let token = ((dist_m1 & 0x0FFF) << 4) | (len_m3 & 0x000F);
                out.extend_from_slice(&token.to_le_bytes());
                for k in 1..best_len {
                    let p = i + k;
                    if p + 3 <= src.len() {
                        let hk = (((src[p] as usize) << 4)
                            ^ ((src[p + 1] as usize) << 2)
                            ^ (src[p + 2] as usize))
                            & 4095;
                        prev[p] = head[hk];
                        head[hk] = p as i32;
                    }
                }
                i += best_len;
            } else {
                out.push(src[i]);
                i += 1;
            }
        }
        out[flag_pos] = flags;
    }
    out
}

fn lz77_decompress(src: &[u8], expected_len: usize) -> Result<Vec<u8>, KhrSpzError> {
    let mut out = Vec::with_capacity(expected_len);
    let mut cur = 0usize;
    while cur < src.len() && out.len() < expected_len {
        let flags = src[cur];
        cur += 1;
        for bit in 0..8 {
            if out.len() >= expected_len || cur >= src.len() {
                break;
            }
            if (flags & (1 << bit)) != 0 {
                if cur + 2 > src.len() {
                    return Err(KhrSpzError::Truncated("lz77 token truncated".into()));
                }
                let token = u16::from_le_bytes([src[cur], src[cur + 1]]);
                cur += 2;
                let dist = ((token >> 4) & 0x0FFF) as usize + 1;
                let len = (token & 0x000F) as usize + 3;
                if dist > out.len() {
                    return Err(KhrSpzError::Truncated("lz77 invalid backreference".into()));
                }
                for _ in 0..len {
                    if out.len() >= expected_len {
                        break;
                    }
                    let b = out[out.len() - dist];
                    out.push(b);
                }
            } else {
                out.push(src[cur]);
                cur += 1;
            }
        }
    }
    if out.len() != expected_len {
        return Err(KhrSpzError::Truncated(format!(
            "lz77 expected {expected_len} bytes, got {}",
            out.len()
        )));
    }
    Ok(out)
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_core::causal_field::{
        FieldCellCoord, ResponseCardId, ResponsePalette, WorldFieldCell32,
    };

    fn synthetic_splats(count: usize) -> Vec<GaussianSplatSource> {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let f = i as f32;
            let axis = Vec3::new((f * 0.31).sin(), (f * 0.17).cos(), (f * 0.53).sin()).normalize();
            let q = Quat::from_axis_angle(axis, (f * 0.11) % std::f32::consts::TAU);
            out.push(GaussianSplatSource {
                position: [
                    ((i % 64) as f32) * 0.15 - 4.8,
                    ((i / 64 % 32) as f32) * 0.12,
                    ((i / 2048) as f32) * 0.25 - 1.0,
                ],
                scale: [
                    0.02 + (i % 7) as f32 * 0.015,
                    0.03 + (i % 5) as f32 * 0.012,
                    0.025 + (i % 9) as f32 * 0.01,
                ],
                rotation_xyzw: q.to_array(),
                opacity: 0.15 + ((i % 17) as f32) * 0.05,
                sh_dc_rgb: [
                    0.15 + ((i % 11) as f32) * 0.07,
                    0.25 + ((i % 13) as f32) * 0.05,
                    0.20 + ((i % 19) as f32) * 0.04,
                ],
                cluster_id: (i % 8) as u32,
            });
        }
        out
    }

    fn sample_causal_sidecar() -> ExtFpCausalFieldPayload {
        let mut wf = WorldField::new(1.0);
        wf.set_cell(
            FieldCellCoord { x: 1, y: 0, z: 2 },
            WorldFieldCell32::with_card(ResponseCardId::WetBasalt, 14.5),
        );
        wf.set_cell(
            FieldCellCoord { x: -3, y: 1, z: 4 },
            WorldFieldCell32::with_card(ResponseCardId::DryPineNeedles, 22.0),
        );
        let palette = ResponsePalette::curated_default();
        let dict = LangSplatV2Dict::new_deterministic(32, 0xCAFE_1234).unwrap();
        let code = dict.encode_dense(&[0.4; 32]);
        let binding = CausalClusterBinding16::new(
            0,
            ResponseCardId::WetBasalt.as_u16(),
            0,
            0.9,
            1.0,
            Vec3::ZERO,
            0,
        );

        ExtFpCausalFieldPayload::from_world_field(
            &wf,
            palette.gpu_cards(),
            dict,
            vec![code],
            vec![binding],
        )
    }

    #[test]
    fn spz_and_ext_fp_causal_field_glb_roundtrip_is_bounded_and_lossless() {
        let splats = synthetic_splats(1024);
        let sidecar = sample_causal_sidecar();

        let exporter = KhrGaussianGlbExporter {
            prune_config: NanoGsPruneConfig {
                target_keep_ratio: 1.0,
                min_opacity: 0.0,
                lod_merge_cell_size_m: 0.0,
                max_splats: None,
            },
            spz_config: SpzQuantConfig::default(),
        };

        let (glb, receipt) = exporter.export_glb("MandalaBoulder", &splats, &sidecar);
        assert_eq!(receipt.exported_splat_count, 1024);

        let imported = KhrGaussianGlbExporter::import_glb(&glb).expect("import valid GLB");
        assert_eq!(imported.splats.len(), 1024);

        // Lossless EXT_fp_causal_field sidecar verification.
        assert_eq!(imported.causal_field, sidecar);
        let restored_wf = imported.causal_field.to_world_field();
        assert_eq!(
            restored_wf.digest_fnv1a(),
            sidecar.to_world_field().digest_fnv1a()
        );

        // Bounded SPZ quantization error checks (FixedPoint24 + LogU8 + 10-10-10-2 quat).
        for (src, dst) in splats.iter().zip(imported.splats.iter()) {
            for k in 0..3 {
                assert!(
                    (src.position[k] - dst.position[k]).abs() < 5e-4,
                    "pos err too high"
                );
                assert!(
                    (src.scale[k] - dst.scale[k]).abs() / src.scale[k].max(1e-4) < 0.08,
                    "scale err too high"
                );
                assert!((src.sh_dc_rgb[k] - dst.sh_dc_rgb[k]).abs() < 0.015);
            }
            assert!((src.opacity - dst.opacity).abs() < 0.006);
            let q0 = Quat::from_array(src.rotation_xyzw).normalize();
            let q1 = Quat::from_array(dst.rotation_xyzw).normalize();
            assert!(
                q0.dot(q1).abs() > 0.999,
                "10-10-10-2 quat error too high: dot={}",
                q0.dot(q1)
            );
            assert_eq!(src.cluster_id, dst.cluster_id);
        }

        // Also verify fp16 high-precision mode round-trip.
        let fp16_spz = encode_spz(&splats[..64], &SpzQuantConfig::fp16_high_precision());
        let decoded_fp16 = decode_spz(&fp16_spz).unwrap();
        for (src, dst) in splats[..64].iter().zip(decoded_fp16.iter()) {
            for k in 0..3 {
                assert!((src.position[k] - dst.position[k]).abs() < 5e-3);
                assert!((src.scale[k] - dst.scale[k]).abs() < 5e-4);
            }
        }
    }

    #[test]
    fn nanogs_pruning_and_5m_source_splat_budget_stay_under_25mb() {
        // Test real pruning + LOD hierarchy on 4,096 splats, then verify actual SPZ encoding
        // at 5x NanoGS pruning (1,000,000 surviving splats for 5,000,000 source splats) <= 25 MB!
        let splats = synthetic_splats(4096);
        let lods = build_nanogs_lod_hierarchy(&splats, 3, 0.25);
        assert_eq!(lods.len(), 3);
        assert!(lods[0].splats.len() >= lods[1].splats.len());

        let (pruned, receipt) = prune_and_simplify_nanogs(
            &splats,
            &NanoGsPruneConfig {
                target_keep_ratio: 0.20,
                min_opacity: 0.015,
                lod_merge_cell_size_m: 0.5,
                max_splats: None,
            },
        );
        assert!(pruned.len() < splats.len());
        assert!(receipt.retained_significance_fraction > 0.25);

        let sidecar = sample_causal_sidecar();
        let exporter = KhrGaussianGlbExporter {
            prune_config: NanoGsPruneConfig {
                target_keep_ratio: 0.20,
                min_opacity: 0.015,
                lod_merge_cell_size_m: 0.0,
                max_splats: None,
            },
            spz_config: SpzQuantConfig::default(),
        };
        let (_glb, glb_receipt) = exporter.export_glb("FiveMillionBudgetTest", &splats, &sidecar);
        assert!(
            glb_receipt.projected_5m_source_bytes <= TARGET_MAX_BYTES_PER_5M_SPLATS,
            "projected 5M splats {} B > {} B",
            glb_receipt.projected_5m_source_bytes,
            TARGET_MAX_BYTES_PER_5M_SPLATS
        );

        // Also physically encode 1,000,000 surviving splats (representing 5M pruned at 0.20)
        // to prove real encoded byte size <= 25 MB!
        let one_million_surviving = vec![splats[0]; 1_000_000];
        let real_1m_spz = encode_spz(&one_million_surviving, &SpzQuantConfig::default());
        assert!(
            real_1m_spz.len() + sidecar.encode_bytes().len() <= TARGET_MAX_BYTES_PER_5M_SPLATS,
            "real 1M surviving SPZ + sidecar = {} B exceeds 25 MB",
            real_1m_spz.len()
        );
    }
}
