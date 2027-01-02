// SPDX-License-Identifier: MPL-2.0
//! Full-width `CT12-B` `PixSoma-Cine v2` (`c = 64, K = 3`, shared looped organ) typed FP16 weight
//! loader, CPU reference forward pass, and zero-readback `wgpu` WGSL compute runner
//! (`foreplay-render::rays_house::pixsoma_full_c64`).
//!
//! Decodes the exact `47,444 B` `PXSM` v2 binary emitted by
//! `docs/moonshots/pixsoma-dlss5/pixsoma_colab_train.py` (`22,888` IEEE-754 binary16 scalars,
//! `32`-byte header + `1,636`-byte tensor directory + `45,776`-byte payload).
//!
//! Decoded weights are promoted to `f32` via [`crate::gaussian_causal_splats::f16_to_f32`] so
//! GPU execution passes strict WebGPU `Capabilities::empty()` validation with zero `shader-f16`
//! requirement and preserves the 19 tiny trained `f16` subnormals in `CT12-B` as normal `f32`
//! values without FTZ flush.

#![forbid(unsafe_code)]

use std::io::Read;
use std::num::NonZeroU64;
use std::path::Path;

use bytemuck::{Pod, Zeroable};
use thiserror::Error;

use crate::gaussian_causal_splats::{f16_to_f32, f32_to_f16};

/// Exact `PXSM` v2 binary magic (`0x4D53_5850` little-endian).
pub const PIXSOMA_C64_MAGIC: [u8; 4] = *b"PXSM";
/// Exact `PXSM` format version.
pub const PIXSOMA_C64_VERSION: u32 = 2;
/// `flags == 1` designates the weight-shared looped organ layout (`CT12-B`).
pub const PIXSOMA_C64_FLAG_SHARED_ORGAN: u32 = 1;
/// Total input channels concatenated at the stem (`16` G-buffer + `8` temporal).
pub const PIXSOMA_C64_INPUT_CH: usize = 24;
/// G-buffer feature channels per pixel.
pub const PIXSOMA_C64_GBUFFER_CH: usize = 16;
/// Streaming temporal feature channels per pixel.
pub const PIXSOMA_C64_TEMPORAL_CH: usize = 8;
/// Hidden feature width `C`.
pub const PIXSOMA_C64_HIDDEN_CH: usize = 64;
/// Shared looped organ iterations `K`.
pub const PIXSOMA_C64_LOOP_K: usize = 3;
/// Directory tensor count (`stem`, `pre_block`, `organ.0`, `temporal_gate`, `head`, `film_optics`).
pub const PIXSOMA_C64_TENSOR_COUNT: usize = 32;
/// Total scalar parameter count (`22,888`).
pub const PIXSOMA_C64_PARAM_COUNT: usize = 22_888;
/// Fixed header length in bytes.
pub const PIXSOMA_C64_HEADER_BYTES: usize = 32;
/// Fixed tensor directory length in bytes for `CT12-B`.
pub const PIXSOMA_C64_DIR_BYTES: usize = 1_636;
/// Payload length in bytes (`22,888 × 2`).
pub const PIXSOMA_C64_PAYLOAD_BYTES: usize = PIXSOMA_C64_PARAM_COUNT * 2;
/// Exact total binary size in bytes (`32 + 1,636 + 45,776 = 47,444 B`).
pub const PIXSOMA_C64_TOTAL_BYTES: usize =
    PIXSOMA_C64_HEADER_BYTES + PIXSOMA_C64_DIR_BYTES + PIXSOMA_C64_PAYLOAD_BYTES;
/// Maximum finite IEEE-754 binary16 magnitude.
pub const PIXSOMA_C64_F16_MAX_FINITE: f32 = 65_504.0;
/// Clamp magnitude on the color-balance log-ratio head (`ln(2.0)` => `[0.5, 2.0]`).
pub const PIXSOMA_C64_LOG_RATIO_CLAMP: f32 = std::f32::consts::LN_2;

/// Expected `PXSM` v2 FP16 dtype code.
const PXSM_DTYPE_F16: u16 = 1;
/// Dynamic uniform slot alignment required by baseline WebGPU.
const UNIFORM_DYNAMIC_STRIDE: u64 = 256;

/// Verified `SHA-256` digest of the `CT12-B` reference checkpoint (`pixsoma_weights_fp16.bin`).
pub const PIXSOMA_C64_CT12_B_SHA256: &str =
    "9eb418d437a817c3d53c540b91a811334e4ee11ef2b7ee964c0e72c27550525a";
/// Verified `SHA-256` digest of the `CT25_TEACHER_C64_ZL` checkpoint (`ct25_teacher_c64_zl_fp16.bin`).
pub const PIXSOMA_C64_CT25_TEACHER_SHA256: &str =
    "493064e898521f16f2c94689658e30de0ab18b1d464ff21f4360d907e1e3ceed";

// Element offsets matching `pixsoma_weights_meta.wgsl`.
const OFF_STEM_WEIGHT: usize = 0;
const OFF_STEM_BIAS: usize = 1_536;
const OFF_PRE_DW1_WEIGHT: usize = 1_600;
const OFF_PRE_DW1_BIAS: usize = 2_176;
const OFF_PRE_PW1_WEIGHT: usize = 2_240;
const OFF_PRE_PW1_BIAS: usize = 6_336;
const OFF_PRE_DW2_WEIGHT: usize = 6_400;
const OFF_PRE_DW2_BIAS: usize = 6_976;
const OFF_PRE_PW2_WEIGHT: usize = 7_040;
const OFF_PRE_PW2_BIAS: usize = 11_136;
const OFF_PRE_FILM_WEIGHT: usize = 11_200;
const OFF_PRE_FILM_BIAS: usize = 11_328;
const OFF_ORGAN_DW1_WEIGHT: usize = 11_456;
const OFF_ORGAN_DW1_BIAS: usize = 12_032;
const OFF_ORGAN_PW1_WEIGHT: usize = 12_096;
const OFF_ORGAN_PW1_BIAS: usize = 16_192;
const OFF_ORGAN_DW2_WEIGHT: usize = 16_256;
const OFF_ORGAN_DW2_BIAS: usize = 16_832;
const OFF_ORGAN_PW2_WEIGHT: usize = 16_896;
const OFF_ORGAN_PW2_BIAS: usize = 20_992;
const OFF_ORGAN_FILM_WEIGHT: usize = 21_056;
const OFF_ORGAN_FILM_BIAS: usize = 21_184;
const OFF_TEMPORAL_GATE_WEIGHT: usize = 21_312;
const OFF_TEMPORAL_GATE_BIAS: usize = 22_464;
const OFF_HEAD_WEIGHT: usize = 22_480;
const OFF_HEAD_BIAS: usize = 22_864;

/// Static directory specification for one tensor in the `CT12-B` `PXSM` v2 file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixSomaC64TensorSpec {
    pub name: &'static str,
    pub ndim: u16,
    pub dims: [u32; 4],
    pub elem_offset: usize,
    pub elem_count: usize,
}

/// Exact 32-tensor directory emitted by `CT12-B` (`pixsoma_weights_meta.wgsl`).
pub const PIXSOMA_C64_TENSOR_SPECS: [PixSomaC64TensorSpec; PIXSOMA_C64_TENSOR_COUNT] = [
    PixSomaC64TensorSpec { name: "stem.weight", ndim: 4, dims: [64, 24, 1, 1], elem_offset: OFF_STEM_WEIGHT, elem_count: 1_536 },
    PixSomaC64TensorSpec { name: "stem.bias", ndim: 1, dims: [64, 1, 1, 1], elem_offset: OFF_STEM_BIAS, elem_count: 64 },
    PixSomaC64TensorSpec { name: "pre_block.dw1.weight", ndim: 4, dims: [64, 1, 3, 3], elem_offset: OFF_PRE_DW1_WEIGHT, elem_count: 576 },
    PixSomaC64TensorSpec { name: "pre_block.dw1.bias", ndim: 1, dims: [64, 1, 1, 1], elem_offset: OFF_PRE_DW1_BIAS, elem_count: 64 },
    PixSomaC64TensorSpec { name: "pre_block.pw1.weight", ndim: 4, dims: [64, 64, 1, 1], elem_offset: OFF_PRE_PW1_WEIGHT, elem_count: 4_096 },
    PixSomaC64TensorSpec { name: "pre_block.pw1.bias", ndim: 1, dims: [64, 1, 1, 1], elem_offset: OFF_PRE_PW1_BIAS, elem_count: 64 },
    PixSomaC64TensorSpec { name: "pre_block.dw2.weight", ndim: 4, dims: [64, 1, 3, 3], elem_offset: OFF_PRE_DW2_WEIGHT, elem_count: 576 },
    PixSomaC64TensorSpec { name: "pre_block.dw2.bias", ndim: 1, dims: [64, 1, 1, 1], elem_offset: OFF_PRE_DW2_BIAS, elem_count: 64 },
    PixSomaC64TensorSpec { name: "pre_block.pw2.weight", ndim: 4, dims: [64, 64, 1, 1], elem_offset: OFF_PRE_PW2_WEIGHT, elem_count: 4_096 },
    PixSomaC64TensorSpec { name: "pre_block.pw2.bias", ndim: 1, dims: [64, 1, 1, 1], elem_offset: OFF_PRE_PW2_BIAS, elem_count: 64 },
    PixSomaC64TensorSpec { name: "pre_block.film.weight", ndim: 2, dims: [128, 1, 1, 1], elem_offset: OFF_PRE_FILM_WEIGHT, elem_count: 128 },
    PixSomaC64TensorSpec { name: "pre_block.film.bias", ndim: 1, dims: [128, 1, 1, 1], elem_offset: OFF_PRE_FILM_BIAS, elem_count: 128 },
    PixSomaC64TensorSpec { name: "organ.0.dw1.weight", ndim: 4, dims: [64, 1, 3, 3], elem_offset: OFF_ORGAN_DW1_WEIGHT, elem_count: 576 },
    PixSomaC64TensorSpec { name: "organ.0.dw1.bias", ndim: 1, dims: [64, 1, 1, 1], elem_offset: OFF_ORGAN_DW1_BIAS, elem_count: 64 },
    PixSomaC64TensorSpec { name: "organ.0.pw1.weight", ndim: 4, dims: [64, 64, 1, 1], elem_offset: OFF_ORGAN_PW1_WEIGHT, elem_count: 4_096 },
    PixSomaC64TensorSpec { name: "organ.0.pw1.bias", ndim: 1, dims: [64, 1, 1, 1], elem_offset: OFF_ORGAN_PW1_BIAS, elem_count: 64 },
    PixSomaC64TensorSpec { name: "organ.0.dw2.weight", ndim: 4, dims: [64, 1, 3, 3], elem_offset: OFF_ORGAN_DW2_WEIGHT, elem_count: 576 },
    PixSomaC64TensorSpec { name: "organ.0.dw2.bias", ndim: 1, dims: [64, 1, 1, 1], elem_offset: OFF_ORGAN_DW2_BIAS, elem_count: 64 },
    PixSomaC64TensorSpec { name: "organ.0.pw2.weight", ndim: 4, dims: [64, 64, 1, 1], elem_offset: OFF_ORGAN_PW2_WEIGHT, elem_count: 4_096 },
    PixSomaC64TensorSpec { name: "organ.0.pw2.bias", ndim: 1, dims: [64, 1, 1, 1], elem_offset: OFF_ORGAN_PW2_BIAS, elem_count: 64 },
    PixSomaC64TensorSpec { name: "organ.0.film.weight", ndim: 2, dims: [128, 1, 1, 1], elem_offset: OFF_ORGAN_FILM_WEIGHT, elem_count: 128 },
    PixSomaC64TensorSpec { name: "organ.0.film.bias", ndim: 1, dims: [128, 1, 1, 1], elem_offset: OFF_ORGAN_FILM_BIAS, elem_count: 128 },
    PixSomaC64TensorSpec { name: "temporal_gate.weight", ndim: 4, dims: [16, 72, 1, 1], elem_offset: OFF_TEMPORAL_GATE_WEIGHT, elem_count: 1_152 },
    PixSomaC64TensorSpec { name: "temporal_gate.bias", ndim: 1, dims: [16, 1, 1, 1], elem_offset: OFF_TEMPORAL_GATE_BIAS, elem_count: 16 },
    PixSomaC64TensorSpec { name: "head.weight", ndim: 4, dims: [6, 64, 1, 1], elem_offset: OFF_HEAD_WEIGHT, elem_count: 384 },
    PixSomaC64TensorSpec { name: "head.bias", ndim: 1, dims: [6, 1, 1, 1], elem_offset: OFF_HEAD_BIAS, elem_count: 6 },
    PixSomaC64TensorSpec { name: "film_optics.halation_threshold", ndim: 1, dims: [1, 1, 1, 1], elem_offset: 22_870, elem_count: 1 },
    PixSomaC64TensorSpec { name: "film_optics.halation_rgb", ndim: 1, dims: [3, 1, 1, 1], elem_offset: 22_871, elem_count: 3 },
    PixSomaC64TensorSpec { name: "film_optics.glare_strength", ndim: 1, dims: [1, 1, 1, 1], elem_offset: 22_874, elem_count: 1 },
    PixSomaC64TensorSpec { name: "film_optics.chroma_delta", ndim: 2, dims: [3, 3, 1, 1], elem_offset: 22_875, elem_count: 9 },
    PixSomaC64TensorSpec { name: "film_optics.highlight_knee_shoulder", ndim: 1, dims: [2, 1, 1, 1], elem_offset: 22_884, elem_count: 2 },
    PixSomaC64TensorSpec { name: "film_optics.grain_sigma_midtone", ndim: 1, dims: [2, 1, 1, 1], elem_offset: 22_886, elem_count: 2 },
];

const fn const_dir_size() -> usize {
    let mut i = 0;
    let mut total = 0;
    while i < PIXSOMA_C64_TENSOR_SPECS.len() {
        total += 32 + PIXSOMA_C64_TENSOR_SPECS[i].name.len();
        i += 1;
    }
    total
}

const fn const_payload_elems() -> usize {
    let mut i = 0;
    let mut cursor = 0;
    while i < PIXSOMA_C64_TENSOR_SPECS.len() {
        assert!(PIXSOMA_C64_TENSOR_SPECS[i].elem_offset == cursor);
        cursor += PIXSOMA_C64_TENSOR_SPECS[i].elem_count;
        i += 1;
    }
    cursor
}

const _: () = assert!(const_dir_size() == PIXSOMA_C64_DIR_BYTES);
const _: () = assert!(const_payload_elems() == PIXSOMA_C64_PARAM_COUNT);
const _: () = assert!(PIXSOMA_C64_TOTAL_BYTES == 47_444);

/// Error returned when decoding or loading a `CT12-B` `PixSomaFullC64Weights` payload fails.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PixSomaFullC64WeightsError {
    #[error("pixsoma c64 byte length mismatch: expected {expected} B, got {actual} B")]
    ByteLengthMismatch { expected: usize, actual: usize },
    #[error("pixsoma c64 bad magic: expected b\"PXSM\", got {0:?}")]
    BadMagic([u8; 4]),
    #[error("pixsoma c64 unsupported format version: expected 2, got {0}")]
    UnsupportedVersion(u32),
    #[error("pixsoma c64 unsupported flags: expected 1 (shared organ), got {0}")]
    UnsupportedFlags(u32),
    #[error("pixsoma c64 param count mismatch: expected {expected}, got {actual}")]
    UnexpectedParamCount { expected: usize, actual: usize },
    #[error("pixsoma c64 tensor count mismatch: expected {expected}, got {actual}")]
    UnexpectedTensorCount { expected: usize, actual: usize },
    #[error("pixsoma c64 hidden channels mismatch: expected {expected}, got {actual}")]
    UnexpectedHiddenChannels { expected: usize, actual: usize },
    #[error("pixsoma c64 loop count mismatch: expected {expected}, got {actual}")]
    UnexpectedLoopCount { expected: usize, actual: usize },
    #[error("pixsoma c64 directory byte length mismatch: expected {expected}, got {actual}")]
    UnexpectedDirBytes { expected: usize, actual: usize },
    #[error("pixsoma c64 directory entry {index} extends past directory bounds")]
    DirectoryBounds { index: usize },
    #[error("pixsoma c64 directory entry {index} has invalid UTF-8 name")]
    DirectoryNameInvalid { index: usize },
    #[error("pixsoma c64 directory entry {index} ('{name}') does not match CT12-B layout")]
    DirectoryEntryMismatch { index: usize, name: String },
    #[error("pixsoma c64 weight at scalar index {index} is non-finite (NaN/Inf)")]
    NonFiniteScalar { index: usize },
    #[error("pixsoma c64 decoded f32 weight at scalar index {index} is subnormal")]
    SubnormalF32Scalar { index: usize },
    #[error("pixsoma c64 weight at scalar index {index} exceeds finite f16 range (|v| > 65504.0)")]
    OutOfRangeScalar { index: usize },
    #[error("pixsoma c64 weight payload is all zeros")]
    AllZeroPayload,
    #[error("pixsoma c64 I/O error: {0}")]
    Io(String),
}

/// Validated `CT12-B` `PixSoma-Cine v2` (`c = 64, K = 3`, shared organ) weights stored as
/// `22,888` exact `f32` scalars promoted from IEEE-754 binary16.
///
/// Note on `f16` subnormals: the reference `CT12-B` checkpoint contains `19` trained `f16`
/// subnormals (down to `~2.8e-6`); once decoded into `f32`, they are exact normal `f32` values
/// and are preserved without GPU FTZ flushing.
#[derive(Clone, Debug, PartialEq)]
pub struct PixSomaFullC64Weights {
    params: Vec<f32>,
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

impl PixSomaFullC64Weights {
    /// Decode and strictly validate an exact `47,444 B` `PXSM` v2 `CT12-B` FP16 weight payload.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PixSomaFullC64WeightsError> {
        if bytes.len() != PIXSOMA_C64_TOTAL_BYTES {
            return Err(PixSomaFullC64WeightsError::ByteLengthMismatch {
                expected: PIXSOMA_C64_TOTAL_BYTES,
                actual: bytes.len(),
            });
        }
        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != PIXSOMA_C64_MAGIC {
            return Err(PixSomaFullC64WeightsError::BadMagic(magic));
        }
        let version = read_u32_le(bytes, 4);
        if version != PIXSOMA_C64_VERSION {
            return Err(PixSomaFullC64WeightsError::UnsupportedVersion(version));
        }
        let flags = read_u32_le(bytes, 8);
        if flags != PIXSOMA_C64_FLAG_SHARED_ORGAN {
            return Err(PixSomaFullC64WeightsError::UnsupportedFlags(flags));
        }
        let param_count = read_u32_le(bytes, 12) as usize;
        if param_count != PIXSOMA_C64_PARAM_COUNT {
            return Err(PixSomaFullC64WeightsError::UnexpectedParamCount {
                expected: PIXSOMA_C64_PARAM_COUNT,
                actual: param_count,
            });
        }
        let tensor_count = read_u32_le(bytes, 16) as usize;
        if tensor_count != PIXSOMA_C64_TENSOR_COUNT {
            return Err(PixSomaFullC64WeightsError::UnexpectedTensorCount {
                expected: PIXSOMA_C64_TENSOR_COUNT,
                actual: tensor_count,
            });
        }
        let hidden_ch = read_u32_le(bytes, 20) as usize;
        if hidden_ch != PIXSOMA_C64_HIDDEN_CH {
            return Err(PixSomaFullC64WeightsError::UnexpectedHiddenChannels {
                expected: PIXSOMA_C64_HIDDEN_CH,
                actual: hidden_ch,
            });
        }
        let loop_k = read_u32_le(bytes, 24) as usize;
        if loop_k != PIXSOMA_C64_LOOP_K {
            return Err(PixSomaFullC64WeightsError::UnexpectedLoopCount {
                expected: PIXSOMA_C64_LOOP_K,
                actual: loop_k,
            });
        }
        let dir_bytes = read_u32_le(bytes, 28) as usize;
        if dir_bytes != PIXSOMA_C64_DIR_BYTES {
            return Err(PixSomaFullC64WeightsError::UnexpectedDirBytes {
                expected: PIXSOMA_C64_DIR_BYTES,
                actual: dir_bytes,
            });
        }

        let dir_end = PIXSOMA_C64_HEADER_BYTES + dir_bytes;
        let mut cursor = PIXSOMA_C64_HEADER_BYTES;
        for (index, spec) in PIXSOMA_C64_TENSOR_SPECS.iter().enumerate() {
            let entry_end = cursor
                .checked_add(32)
                .ok_or(PixSomaFullC64WeightsError::DirectoryBounds { index })?;
            if entry_end > dir_end {
                return Err(PixSomaFullC64WeightsError::DirectoryBounds { index });
            }
            let name_len = read_u16_le(bytes, cursor) as usize;
            let dtype = read_u16_le(bytes, cursor + 2);
            let ndim = read_u16_le(bytes, cursor + 4);
            let reserved = read_u16_le(bytes, cursor + 6);
            let dims = [
                read_u32_le(bytes, cursor + 8),
                read_u32_le(bytes, cursor + 12),
                read_u32_le(bytes, cursor + 16),
                read_u32_le(bytes, cursor + 20),
            ];
            let byte_off = read_u32_le(bytes, cursor + 24) as usize;
            let byte_len = read_u32_le(bytes, cursor + 28) as usize;
            let name_end = entry_end
                .checked_add(name_len)
                .ok_or(PixSomaFullC64WeightsError::DirectoryBounds { index })?;
            if name_end > dir_end {
                return Err(PixSomaFullC64WeightsError::DirectoryBounds { index });
            }
            let name = std::str::from_utf8(&bytes[entry_end..name_end])
                .map_err(|_| PixSomaFullC64WeightsError::DirectoryNameInvalid { index })?;
            if name != spec.name
                || dtype != PXSM_DTYPE_F16
                || ndim != spec.ndim
                || reserved != 0
                || dims != spec.dims
                || byte_off != spec.elem_offset * 2
                || byte_len != spec.elem_count * 2
            {
                return Err(PixSomaFullC64WeightsError::DirectoryEntryMismatch {
                    index,
                    name: name.to_string(),
                });
            }
            cursor = name_end;
        }
        if cursor != dir_end {
            return Err(PixSomaFullC64WeightsError::UnexpectedDirBytes {
                expected: cursor - PIXSOMA_C64_HEADER_BYTES,
                actual: dir_bytes,
            });
        }

        let payload = &bytes[dir_end..];
        let mut params = Vec::with_capacity(PIXSOMA_C64_PARAM_COUNT);
        let mut any_nonzero = false;
        for (index, chunk) in payload.chunks_exact(2).enumerate() {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            if (bits & 0x7C00) == 0x7C00 {
                return Err(PixSomaFullC64WeightsError::NonFiniteScalar { index });
            }
            let val = f16_to_f32(bits);
            if !val.is_finite() {
                return Err(PixSomaFullC64WeightsError::NonFiniteScalar { index });
            }
            if val.is_subnormal() {
                return Err(PixSomaFullC64WeightsError::SubnormalF32Scalar { index });
            }
            if val.abs() > PIXSOMA_C64_F16_MAX_FINITE {
                return Err(PixSomaFullC64WeightsError::OutOfRangeScalar { index });
            }
            if val != 0.0 {
                any_nonzero = true;
            }
            params.push(val);
        }
        if !any_nonzero {
            return Err(PixSomaFullC64WeightsError::AllZeroPayload);
        }
        Ok(Self { params })
    }

    /// Bounded read (`<= 47,445 B`) and strict [`Self::from_bytes`] validation from disk.
    pub fn load_file(path: impl AsRef<Path>) -> Result<Self, PixSomaFullC64WeightsError> {
        let path = path.as_ref();
        let file = std::fs::File::open(path).map_err(|err| {
            PixSomaFullC64WeightsError::Io(format!("open '{}': {err}", path.display()))
        })?;
        let max_read = (PIXSOMA_C64_TOTAL_BYTES as u64).saturating_add(1);
        let mut bytes = Vec::with_capacity(PIXSOMA_C64_TOTAL_BYTES);
        file.take(max_read).read_to_end(&mut bytes).map_err(|err| {
            PixSomaFullC64WeightsError::Io(format!("read '{}': {err}", path.display()))
        })?;
        Self::from_bytes(&bytes)
    }

    /// Serialize weights back into the exact deterministic `47,444 B` `PXSM` v2 FP16 layout.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(PIXSOMA_C64_TOTAL_BYTES);
        out.extend_from_slice(&PIXSOMA_C64_MAGIC);
        out.extend_from_slice(&PIXSOMA_C64_VERSION.to_le_bytes());
        out.extend_from_slice(&PIXSOMA_C64_FLAG_SHARED_ORGAN.to_le_bytes());
        out.extend_from_slice(&(PIXSOMA_C64_PARAM_COUNT as u32).to_le_bytes());
        out.extend_from_slice(&(PIXSOMA_C64_TENSOR_COUNT as u32).to_le_bytes());
        out.extend_from_slice(&(PIXSOMA_C64_HIDDEN_CH as u32).to_le_bytes());
        out.extend_from_slice(&(PIXSOMA_C64_LOOP_K as u32).to_le_bytes());
        out.extend_from_slice(&(PIXSOMA_C64_DIR_BYTES as u32).to_le_bytes());

        for spec in &PIXSOMA_C64_TENSOR_SPECS {
            out.extend_from_slice(&(spec.name.len() as u16).to_le_bytes());
            out.extend_from_slice(&PXSM_DTYPE_F16.to_le_bytes());
            out.extend_from_slice(&spec.ndim.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            for d in spec.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&((spec.elem_offset * 2) as u32).to_le_bytes());
            out.extend_from_slice(&((spec.elem_count * 2) as u32).to_le_bytes());
            out.extend_from_slice(spec.name.as_bytes());
        }
        for &v in &self.params {
            out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        debug_assert_eq!(out.len(), PIXSOMA_C64_TOTAL_BYTES);
        out
    }

    /// Deterministic non-zero synthetic weights for unit/parity tests (zero external files).
    #[must_use]
    pub fn deterministic_test_baseline() -> Self {
        let mut state: u64 = 0xC64B_0001_CAFE_BABE;
        let mut next_signed = |scale: f32| -> f32 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        };
        let mut params = Vec::with_capacity(PIXSOMA_C64_PARAM_COUNT);
        for i in 0..PIXSOMA_C64_PARAM_COUNT {
            let scale = if (OFF_HEAD_WEIGHT..22_870).contains(&i) {
                0.03
            } else {
                0.06
            };
            let bits = f32_to_f16(next_signed(scale));
            params.push(f16_to_f32(bits));
        }
        // Small non-zero head bias quantized to exact f16 values so roundtrip is bit-exact.
        params[OFF_HEAD_BIAS] = f16_to_f32(f32_to_f16(0.025));
        params[OFF_HEAD_BIAS + 1] = f16_to_f32(f32_to_f16(-0.015));
        params[OFF_HEAD_BIAS + 2] = f16_to_f32(f32_to_f16(0.010));
        params[OFF_HEAD_BIAS + 3] = f16_to_f32(f32_to_f16(0.04));
        params[OFF_HEAD_BIAS + 4] = f16_to_f32(f32_to_f16(-0.03));
        params[OFF_HEAD_BIAS + 5] = f16_to_f32(f32_to_f16(0.02));
        Self { params }
    }

    /// Read-only view of all `22,888` decoded `f32` scalars.
    #[inline]
    #[must_use]
    pub fn params_f32(&self) -> &[f32] {
        &self.params
    }

    /// Zero-copy slice for one directory tensor by index (`0..32`).
    #[must_use]
    pub fn tensor_slice(&self, index: usize) -> Option<&[f32]> {
        let spec = PIXSOMA_C64_TENSOR_SPECS.get(index)?;
        Some(&self.params[spec.elem_offset..spec.elem_offset + spec.elem_count])
    }
}

/// Output buffers produced by [`eval_pixsoma_full_c64_cpu`].
#[derive(Clone, Debug, PartialEq)]
pub struct PixSomaFullC64Output {
    /// Predicted scene-linear HDR RGB per pixel (`[H * W]`).
    pub pred_hdr: Vec<[f32; 3]>,
    /// Updated 8-channel streaming temporal feature per pixel (`[H * W * 8]`).
    pub next_feat: Vec<f32>,
    /// Raw 3-channel log-domain residual head output (`[H * W]`).
    pub delta_log: Vec<[f32; 3]>,
}

/// Output rows per horizontal strip processed in the resident `C = 64` ping-pong scratch buffers.
pub const PIXSOMA_C64_STRIP_HEIGHT: u32 = 128;
/// Exact spatial receptive-field halo radius (`4` blocks × `2` depthwise `3×3` convs = `8` px).
pub const PIXSOMA_C64_RECEPTIVE_RADIUS: u32 = 8;
/// Maximum padded strip height (`128 + 2 × 8 = 144` rows).
pub const PIXSOMA_C64_MAX_STRIP_H: u32 =
    PIXSOMA_C64_STRIP_HEIGHT + 2 * PIXSOMA_C64_RECEPTIVE_RADIUS;
/// Maximum pixels staged through persistent CPU scratch per `upload_inputs` chunk (`704 KiB` cap).
const UPLOAD_CHUNK_PIXELS: usize = 16_384;
/// Static zero chunk used by `reset_temporal` for zero-allocation buffer clears.
const ZERO_CLEAR_CHUNK: [u8; 65_536] = [0_u8; 65_536];

// Compile-time guarantees that all vectorized `vec4<f32>` weight offsets are 16-byte aligned.
const _: () = {
    assert!(PIXSOMA_C64_PARAM_COUNT % 4 == 0);
    assert!(OFF_STEM_WEIGHT % 4 == 0);
    assert!(OFF_PRE_PW1_WEIGHT % 4 == 0);
    assert!(OFF_PRE_PW1_BIAS % 4 == 0);
    assert!(OFF_PRE_PW2_WEIGHT % 4 == 0);
    assert!(OFF_PRE_PW2_BIAS % 4 == 0);
    assert!(OFF_ORGAN_PW1_WEIGHT % 4 == 0);
    assert!(OFF_ORGAN_PW1_BIAS % 4 == 0);
    assert!(OFF_ORGAN_PW2_WEIGHT % 4 == 0);
    assert!(OFF_ORGAN_PW2_BIAS % 4 == 0);
    assert!(OFF_TEMPORAL_GATE_WEIGHT % 4 == 0);
    assert!(OFF_TEMPORAL_GATE_BIAS % 4 == 0);
    assert!(OFF_HEAD_WEIGHT % 4 == 0);
};

#[inline]
fn silu(x: f32) -> f32 {
    let xc = x.clamp(-15.0, 15.0);
    x / (1.0 + (-xc).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    let xc = x.clamp(-15.0, 15.0);
    1.0 / (1.0 + (-xc).exp())
}

#[inline]
fn safe_tanh(x: f32) -> f32 {
    let xc = x.clamp(-15.0, 15.0);
    let e = (-2.0 * xc.abs()).exp();
    let t = (1.0 - e) / (1.0 + e);
    if xc >= 0.0 { t } else { -t }
}

#[allow(clippy::too_many_arguments)]
fn eval_dw_pw1_cpu(
    params: &[f32],
    width: usize,
    height: usize,
    feat_in: &[f32],
    dw1_w: usize,
    dw1_b: usize,
    pw1_w: usize,
    pw1_b: usize,
    feat_out: &mut [f32],
) {
    let c_hid = PIXSOMA_C64_HIDDEN_CH;
    let mut dw_buf = [0.0_f32; PIXSOMA_C64_HIDDEN_CH];
    for y in 0..height {
        for x in 0..width {
            for c in 0..c_hid {
                let mut acc = params[dw1_b + c];
                let wbase = dw1_w + c * 9;
                for ky in 0..3 {
                    let sy = y as isize + ky as isize - 1;
                    if sy < 0 || sy >= height as isize {
                        continue;
                    }
                    for kx in 0..3 {
                        let sx = x as isize + kx as isize - 1;
                        if sx < 0 || sx >= width as isize {
                            continue;
                        }
                        let pidx = (sy as usize) * width + (sx as usize);
                        acc += feat_in[pidx * c_hid + c] * params[wbase + ky * 3 + kx];
                    }
                }
                dw_buf[c] = acc;
            }
            let obase = (y * width + x) * c_hid;
            for oc in 0..c_hid {
                let mut acc = params[pw1_b + oc];
                let pw_row = pw1_w + oc * c_hid;
                for ic in 0..c_hid {
                    acc += dw_buf[ic] * params[pw_row + ic];
                }
                feat_out[obase + oc] = silu(acc);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_dw_pw2_film_cpu(
    params: &[f32],
    width: usize,
    height: usize,
    feat_mid: &[f32],
    lam: f32,
    dw2_w: usize,
    dw2_b: usize,
    pw2_w: usize,
    pw2_b: usize,
    film_w: usize,
    film_b: usize,
    feat_res: &mut [f32],
) {
    let c_hid = PIXSOMA_C64_HIDDEN_CH;
    let mut dw_buf = [0.0_f32; PIXSOMA_C64_HIDDEN_CH];
    for y in 0..height {
        for x in 0..width {
            for c in 0..c_hid {
                let mut acc = params[dw2_b + c];
                let wbase = dw2_w + c * 9;
                for ky in 0..3 {
                    let sy = y as isize + ky as isize - 1;
                    if sy < 0 || sy >= height as isize {
                        continue;
                    }
                    for kx in 0..3 {
                        let sx = x as isize + kx as isize - 1;
                        if sx < 0 || sx >= width as isize {
                            continue;
                        }
                        let pidx = (sy as usize) * width + (sx as usize);
                        acc += feat_mid[pidx * c_hid + c] * params[wbase + ky * 3 + kx];
                    }
                }
                dw_buf[c] = acc;
            }
            let obase = (y * width + x) * c_hid;
            for oc in 0..c_hid {
                let mut acc = params[pw2_b + oc];
                let pw_row = pw2_w + oc * c_hid;
                for ic in 0..c_hid {
                    acc += dw_buf[ic] * params[pw_row + ic];
                }
                let gamma = 1.0 + 0.25 * safe_tanh(params[film_w + oc] * lam + params[film_b + oc]);
                let beta = 0.1
                    * safe_tanh(
                        params[film_w + c_hid + oc] * lam + params[film_b + c_hid + oc],
                    );
                feat_res[obase + oc] += silu(gamma * acc + beta);
            }
        }
    }
}

/// Exact CPU reference matching `PixSomaTinyTorch::forward` (`CT12-B`, `c = 64, K = 3`, shared organ)
/// and [`PixSomaFullC64GpuRunner`].
///
/// # Panics
/// Panics if any input slice is shorter than the required pixel/channel count for `width × height`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_pixsoma_full_c64_cpu(
    weights: &PixSomaFullC64Weights,
    width: usize,
    height: usize,
    gbuf_feat: &[f32],
    raw_hdr: &[[f32; 3]],
    prev_feat: &[f32],
    text_mask: Option<&[f32]>,
    landmark_mask: Option<&[f32]>,
    lam: f32,
) -> PixSomaFullC64Output {
    let pixels = width
        .checked_mul(height)
        .expect("pixsoma c64 dimensions overflow");
    assert!(gbuf_feat.len() >= pixels * PIXSOMA_C64_GBUFFER_CH);
    assert!(raw_hdr.len() >= pixels);
    assert!(prev_feat.len() >= pixels * PIXSOMA_C64_TEMPORAL_CH);
    if let Some(m) = text_mask {
        assert!(m.len() >= pixels);
    }
    if let Some(m) = landmark_mask {
        assert!(m.len() >= pixels);
    }

    let p = weights.params_f32();
    let lam_c = if lam.is_finite() {
        lam.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let c_hid = PIXSOMA_C64_HIDDEN_CH;
    let c_g = PIXSOMA_C64_GBUFFER_CH;
    let c_t = PIXSOMA_C64_TEMPORAL_CH;
    let c_in = PIXSOMA_C64_INPUT_CH;

    let mut feat_a = vec![0.0_f32; pixels * c_hid];
    let mut feat_b = vec![0.0_f32; pixels * c_hid];

    // 1. Stem 1x1 conv + SiLU
    for idx in 0..pixels {
        let gbase = idx * c_g;
        let tbase = idx * c_t;
        let obase = idx * c_hid;
        for oc in 0..c_hid {
            let mut acc = p[OFF_STEM_BIAS + oc];
            let wrow = OFF_STEM_WEIGHT + oc * c_in;
            for ic in 0..c_g {
                acc += gbuf_feat[gbase + ic] * p[wrow + ic];
            }
            for ic in 0..c_t {
                acc += prev_feat[tbase + ic] * p[wrow + c_g + ic];
            }
            feat_a[obase + oc] = silu(acc);
        }
    }

    // 2. pre_block + K=3 shared organ.0
    let blocks = [
        (
            OFF_PRE_DW1_WEIGHT,
            OFF_PRE_DW1_BIAS,
            OFF_PRE_PW1_WEIGHT,
            OFF_PRE_PW1_BIAS,
            OFF_PRE_DW2_WEIGHT,
            OFF_PRE_DW2_BIAS,
            OFF_PRE_PW2_WEIGHT,
            OFF_PRE_PW2_BIAS,
            OFF_PRE_FILM_WEIGHT,
            OFF_PRE_FILM_BIAS,
        ),
        (
            OFF_ORGAN_DW1_WEIGHT,
            OFF_ORGAN_DW1_BIAS,
            OFF_ORGAN_PW1_WEIGHT,
            OFF_ORGAN_PW1_BIAS,
            OFF_ORGAN_DW2_WEIGHT,
            OFF_ORGAN_DW2_BIAS,
            OFF_ORGAN_PW2_WEIGHT,
            OFF_ORGAN_PW2_BIAS,
            OFF_ORGAN_FILM_WEIGHT,
            OFF_ORGAN_FILM_BIAS,
        ),
        (
            OFF_ORGAN_DW1_WEIGHT,
            OFF_ORGAN_DW1_BIAS,
            OFF_ORGAN_PW1_WEIGHT,
            OFF_ORGAN_PW1_BIAS,
            OFF_ORGAN_DW2_WEIGHT,
            OFF_ORGAN_DW2_BIAS,
            OFF_ORGAN_PW2_WEIGHT,
            OFF_ORGAN_PW2_BIAS,
            OFF_ORGAN_FILM_WEIGHT,
            OFF_ORGAN_FILM_BIAS,
        ),
        (
            OFF_ORGAN_DW1_WEIGHT,
            OFF_ORGAN_DW1_BIAS,
            OFF_ORGAN_PW1_WEIGHT,
            OFF_ORGAN_PW1_BIAS,
            OFF_ORGAN_DW2_WEIGHT,
            OFF_ORGAN_DW2_BIAS,
            OFF_ORGAN_PW2_WEIGHT,
            OFF_ORGAN_PW2_BIAS,
            OFF_ORGAN_FILM_WEIGHT,
            OFF_ORGAN_FILM_BIAS,
        ),
    ];
    for (dw1_w, dw1_b, pw1_w, pw1_b, dw2_w, dw2_b, pw2_w, pw2_b, film_w, film_b) in blocks {
        eval_dw_pw1_cpu(p, width, height, &feat_a, dw1_w, dw1_b, pw1_w, pw1_b, &mut feat_b);
        eval_dw_pw2_film_cpu(
            p,
            width,
            height,
            &feat_b,
            lam_c,
            dw2_w,
            dw2_b,
            pw2_w,
            pw2_b,
            film_w,
            film_b,
            &mut feat_a,
        );
    }

    // 3. Temporal gate + 6-channel HDR residual head
    let mut next_feat = vec![0.0_f32; pixels * c_t];
    let mut pred_hdr = vec![[0.0_f32; 3]; pixels];
    let mut delta_log_out = vec![[0.0_f32; 3]; pixels];
    let tg_in = c_hid + c_t;

    for idx in 0..pixels {
        let hbase = idx * c_hid;
        let tbase = idx * c_t;
        for tc in 0..c_t {
            let mut z_acc = p[OFF_TEMPORAL_GATE_BIAS + tc];
            let mut c_acc = p[OFF_TEMPORAL_GATE_BIAS + c_t + tc];
            let z_row = OFF_TEMPORAL_GATE_WEIGHT + tc * tg_in;
            let c_row = OFF_TEMPORAL_GATE_WEIGHT + (c_t + tc) * tg_in;
            for ic in 0..c_hid {
                let hv = feat_a[hbase + ic];
                z_acc += hv * p[z_row + ic];
                c_acc += hv * p[c_row + ic];
            }
            for ic in 0..c_t {
                let pv = prev_feat[tbase + ic];
                z_acc += pv * p[z_row + c_hid + ic];
                c_acc += pv * p[c_row + c_hid + ic];
            }
            let z = sigmoid(z_acc);
            let prev = prev_feat[tbase + tc];
            next_feat[tbase + tc] = (1.0 - z) * prev + z * safe_tanh(c_acc);
        }

        let mut out6 = [0.0_f32; 6];
        for oc in 0..6 {
            let mut acc = p[OFF_HEAD_BIAS + oc];
            let wrow = OFF_HEAD_WEIGHT + oc * c_hid;
            for ic in 0..c_hid {
                acc += feat_a[hbase + ic] * p[wrow + ic];
            }
            out6[oc] = acc;
        }
        let tm = text_mask.map_or(0.0, |m| {
            let v = m[idx];
            if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
        });
        let lm = landmark_mask.map_or(0.0, |m| {
            let v = m[idx];
            if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
        });
        let eff_lam = lam_c * (1.0 - tm) * (1.0 - 0.85 * lm);
        let dlog = [out6[0], out6[1], out6[2]];
        delta_log_out[idx] = dlog;

        let mut out_rgb = [0.0_f32; 3];
        for ch in 0..3 {
            let raw_c = if raw_hdr[idx][ch].is_finite() {
                raw_hdr[idx][ch].max(0.0)
            } else {
                0.0
            };
            let log_ratio = out6[3 + ch].clamp(
                -PIXSOMA_C64_LOG_RATIO_CLAMP,
                PIXSOMA_C64_LOG_RATIO_CLAMP,
            );
            let raw_log = (1.0 + raw_c).ln();
            let blended_log = (raw_log + eff_lam * dlog[ch]).clamp(0.0, 11.0);
            let lin = blended_log.exp() - 1.0;
            let ratio_lin = raw_c * (eff_lam * log_ratio).exp();
            out_rgb[ch] = (0.8 * lin + 0.2 * ratio_lin).clamp(0.0, PIXSOMA_C64_F16_MAX_FINITE);
        }
        pred_hdr[idx] = out_rgb;
    }

    PixSomaFullC64Output {
        pred_hdr,
        next_feat,
        delta_log: delta_log_out,
    }
}

/// 16-channel G-buffer stem packing contract for [`PixSomaFullC64GpuRunner`] and
/// [`pack_pixsoma_full_c64_gbuf_cpu`].
///
/// Different trained `47,444 B` `PXSM` v2 checkpoints expect different 16-channel layouts at
/// the `cs_stem` input:
/// - [`Self::Ct12b`] (default): matches `CT12-B` (`pixsoma_colab_train.py`) —
///   `[0..3]=log1p(0.85*hdr)`, `[3..6]=log1p(0.15*hdr)`, `[6..9]=albedo.rgb`,
///   `[9..12]=normal.xyz` (default `(0, 0, 1)`), `[12]=clamp(depth_m * 0.01, 0, 1)`,
///   `[13]=rough` (default `8/15`), `[14]=metal`, `[15]=mat_flag`.
/// - [`Self::Ct25Raw`]: matches `CT25_TEACHER_C64_ZL` (`ct25_pixsoma.py` /
///   `recovered_ct20d.py::build_raw_gbuf_from_hdr`) —
///   `[0..3]=log1p(raw_hdr)`, `[3..6]=log1p(box5x5(raw_hdr))`, `[6..9]=(0.5, 0.5, 0.5)`,
///   `[9..12]=(0.5, 0.5, 1.0)` (unnormalized camera-fallback normal),
///   `[12]=clamp(luma / 16.0, 0, 1)`, `[13]=1.0`, `[14..16]=0.0`.
///   Using [`Self::Ct12b`] with `CT25_TEACHER_C64_ZL` lifts `0.18` neutral-gray gain to `1.128x`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PixSomaFullC64GbufLayout {
    /// Original `CT12-B` 0.85/0.15 G-buffer layout (`pixsoma_colab_train.py`).
    #[default]
    Ct12b = 0,
    /// `CT25_TEACHER_C64_ZL` raw HDR + `box5x5` trainer layout (`recovered_ct20d.py`).
    Ct25Raw = 1,
}

impl PixSomaFullC64GbufLayout {
    /// Default layout matching `CT12-B` (`PIXSOMA_C64_CT12_B_SHA256`).
    #[must_use]
    pub const fn ct12b_defaults() -> Self {
        Self::Ct12b
    }

    /// Typed layout matching `CT25_TEACHER_C64_ZL` (`PIXSOMA_C64_CT25_TEACHER_SHA256`).
    #[must_use]
    pub const fn ct25_teacher_c64_zl_defaults() -> Self {
        Self::Ct25Raw
    }
}

/// Pack a `width × height` linear-HDR frame (plus optional `CT12-B` surface guides) into the
/// exact 16-channel `gbuf_feat` buffer required by [`eval_pixsoma_full_c64_cpu`] for `layout`.
///
/// For [`PixSomaFullC64GbufLayout::Ct25Raw`], produces the exact `recovered_ct20d.py`
/// `build_raw_gbuf_from_hdr` tensor layout (`[0..3]=log1p(raw)`, `[3..6]=log1p(box5x5)`,
/// `[6..9]=0.5`, `[9..12]=[0.5, 0.5, 1.0]`, `[12]=clamp(luma / 16.0, 0, 1)`, `[13]=1.0`,
/// `[14..16]=0.0`) using a border-clamped `5×5` box filter, ignoring optional `CT12-B` guides.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn pack_pixsoma_full_c64_gbuf_cpu(
    layout: PixSomaFullC64GbufLayout,
    width: usize,
    height: usize,
    raw_hdr: &[[f32; 3]],
    albedo: Option<&[[f32; 3]]>,
    normal: Option<&[[f32; 3]]>,
    depth_norm: Option<&[f32]>,
    roughness: Option<&[f32]>,
    metal: Option<&[f32]>,
    mat_flag: Option<&[f32]>,
) -> Vec<f32> {
    let pixels = width
        .checked_mul(height)
        .expect("pixsoma c64 gbuf dimensions overflow");
    assert!(raw_hdr.len() >= pixels);
    let clean_pos = |v: f32| {
        if v.is_finite() {
            v.clamp(0.0, PIXSOMA_C64_F16_MAX_FINITE)
        } else {
            0.0
        }
    };
    let mut gbuf = vec![0.0_f32; pixels * PIXSOMA_C64_GBUFFER_CH];
    match layout {
        PixSomaFullC64GbufLayout::Ct12b => {
            for p in 0..pixels {
                let r = clean_pos(raw_hdr[p][0]);
                let g = clean_pos(raw_hdr[p][1]);
                let b = clean_pos(raw_hdr[p][2]);
                let gb = p * PIXSOMA_C64_GBUFFER_CH;
                gbuf[gb] = (1.0 + r * 0.85).ln().clamp(0.0, 11.0);
                gbuf[gb + 1] = (1.0 + g * 0.85).ln().clamp(0.0, 11.0);
                gbuf[gb + 2] = (1.0 + b * 0.85).ln().clamp(0.0, 11.0);
                gbuf[gb + 3] = (1.0 + r * 0.15).ln().clamp(0.0, 11.0);
                gbuf[gb + 4] = (1.0 + g * 0.15).ln().clamp(0.0, 11.0);
                gbuf[gb + 5] = (1.0 + b * 0.15).ln().clamp(0.0, 11.0);
                let alb = albedo.and_then(|s| s.get(p)).copied().unwrap_or([0.0; 3]);
                gbuf[gb + 6] = alb[0].clamp(0.0, 4.0);
                gbuf[gb + 7] = alb[1].clamp(0.0, 4.0);
                gbuf[gb + 8] = alb[2].clamp(0.0, 4.0);
                let nrm = normal
                    .and_then(|s| s.get(p))
                    .copied()
                    .unwrap_or([0.0, 0.0, 1.0]);
                gbuf[gb + 9] = nrm[0].clamp(-1.0, 1.0);
                gbuf[gb + 10] = nrm[1].clamp(-1.0, 1.0);
                gbuf[gb + 11] = nrm[2].clamp(-1.0, 1.0);
                gbuf[gb + 12] = depth_norm
                    .and_then(|s| s.get(p))
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(0.0, 1.0);
                gbuf[gb + 13] = roughness
                    .and_then(|s| s.get(p))
                    .copied()
                    .unwrap_or(8.0 / 15.0)
                    .clamp(0.0, 1.0);
                gbuf[gb + 14] = metal
                    .and_then(|s| s.get(p))
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(0.0, 1.0);
                gbuf[gb + 15] = mat_flag
                    .and_then(|s| s.get(p))
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(0.0, 1.0);
            }
        }
        PixSomaFullC64GbufLayout::Ct25Raw => {
            for y in 0..height {
                for x in 0..width {
                    let p = y * width + x;
                    let r = clean_pos(raw_hdr[p][0]);
                    let g = clean_pos(raw_hdr[p][1]);
                    let b = clean_pos(raw_hdr[p][2]);
                    let mut sum = [0.0_f32; 3];
                    for dy in -2_isize..=2 {
                        let sy = (y as isize + dy).clamp(0, height as isize - 1) as usize;
                        for dx in -2_isize..=2 {
                            let sx = (x as isize + dx).clamp(0, width as isize - 1) as usize;
                            let sp = sy * width + sx;
                            sum[0] += clean_pos(raw_hdr[sp][0]);
                            sum[1] += clean_pos(raw_hdr[sp][1]);
                            sum[2] += clean_pos(raw_hdr[sp][2]);
                        }
                    }
                    let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.0);
                    let gb = p * PIXSOMA_C64_GBUFFER_CH;
                    gbuf[gb] = (1.0 + r).ln().clamp(0.0, 11.0);
                    gbuf[gb + 1] = (1.0 + g).ln().clamp(0.0, 11.0);
                    gbuf[gb + 2] = (1.0 + b).ln().clamp(0.0, 11.0);
                    gbuf[gb + 3] = (1.0 + sum[0] * 0.04).ln().clamp(0.0, 11.0);
                    gbuf[gb + 4] = (1.0 + sum[1] * 0.04).ln().clamp(0.0, 11.0);
                    gbuf[gb + 5] = (1.0 + sum[2] * 0.04).ln().clamp(0.0, 11.0);
                    gbuf[gb + 6] = 0.5;
                    gbuf[gb + 7] = 0.5;
                    gbuf[gb + 8] = 0.5;
                    gbuf[gb + 9] = 0.5;
                    gbuf[gb + 10] = 0.5;
                    gbuf[gb + 11] = 1.0;
                    gbuf[gb + 12] = (luma * 0.0625).clamp(0.0, 1.0);
                    gbuf[gb + 13] = 1.0;
                    gbuf[gb + 14] = 0.0;
                    gbuf[gb + 15] = 0.0;
                }
            }
        }
    }
    gbuf
}

/// External GPU-resident texture views bound by [`PixSomaFullC64GpuRunner::bind_external_inputs`].
///
/// Mirrors [`crate::rays_house::denoiser::PixSomaV2ExternalInputs`] so `UnifiedPipeline` resident
/// handles plug directly into `CT12-B` with zero CPU staging copies and zero readbacks.
#[derive(Clone, Copy, Debug)]
pub struct PixSomaFullC64ExternalInputs<'a> {
    /// Pre-tonemap linear HDR `Rgba16Float` view (e.g. `resident.final_hdr_tex.view`).
    pub hdr_view: &'a wgpu::TextureView,
    /// Scene depth `TextureView` (`R32Float` only — linear view depth in meters or NDC `[0, 1]`
    /// stored in a float color texture; **not** `Depth32Float`, because `cs_pack_external` binds
    /// `texture_2d<f32>`).
    pub depth_view: &'a wgpu::TextureView,
    /// Motion-vector `Rgba16Float` view (retained for `UnifiedPipeline` API parity; unused by
    /// the `--arch full` `CT12-B` 16-ch G-buffer stem, which carries `metal` and `mat_flag` in
    /// channels `14..=15`).
    pub motion_view: &'a wgpu::TextureView,
    /// Optional normal `Rgba16Float` view (`.xyz` shading normal `[-1, 1]`, `.w` `mat_flag` `[0, 1]`).
    pub normal_view: Option<&'a wgpu::TextureView>,
    /// Optional albedo/roughness `Rgba16Float` view (`.rgb` linear albedo, `.a` roughness `[0, 1]`).
    pub albedo_rough_view: Option<&'a wgpu::TextureView>,
    /// Optional locked UI/text mask view (`R8Unorm` or `Rg8Unorm`: `.r` = text, `.g` = landmark).
    pub locked_ui_mask_view: Option<&'a wgpu::TextureView>,
    /// `true` when the `R32Float` `depth_view` stores standard-Z NDC `[0, 1]`;
    /// `false` when it already stores linear view depth in meters (`<= 0.0` marks invalid/sky).
    pub depth_is_ndc_01: bool,
    /// Perspective `(near_m, far_m)` planes for standard-Z NDC `[0, 1]` linearization.
    pub depth_near_far: [f32; 2],
}

/// 32-byte frame uniform shared across all `CT12-B` compute stages.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct PixSomaC64FrameUniforms {
    /// `[width, height, 0, 0]`
    dims: [u32; 4],
    /// `[lambda, 0.0, 0.0, 0.0]`
    params: [f32; 4],
}

/// 48-byte block offset uniform for dynamic dispatch across `pre_block` and shared `organ.0`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct PixSomaC64BlockUniforms {
    /// `[dw1_w_scalar, dw1_b_scalar, pw1_w_vec4, pw1_b_vec4]`
    dw1_pw1: [u32; 4],
    /// `[dw2_w_scalar, dw2_b_scalar, pw2_w_vec4, pw2_b_vec4]`
    dw2_pw2: [u32; 4],
    /// `[film_w_scalar, film_b_scalar, 0, 0]`
    film: [u32; 4],
}

/// 32-byte horizontal strip uniform (`dynamic offset`, `256 B` stride).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct PixSomaC64StripUniforms {
    /// `[src_y0, strip_h, out_y0, out_h]`
    rows: [u32; 4],
    /// `[out_offset_y, 0, 0, 0]`
    offsets: [u32; 4],
}

/// 32-byte uniform block for [`WGSL_PIXSOMA_FULL_C64_PACK_EXTERNAL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct PixSomaC64PackExtUniforms {
    /// `[width, height, flags, 0]`
    /// Flags: bit 0 `has_normal`, bit 1 `has_albedo`, bit 2 `depth_is_ndc_01`,
    /// bit 3 `has_ui_mask`, bit 4 `ct25_raw_gbuf`.
    dims_flags: [u32; 4],
    /// `[near_m, far_m, 0.0, 0.0]`
    depth_near_far: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<PixSomaC64FrameUniforms>() == 32);
const _: () = assert!(std::mem::size_of::<PixSomaC64BlockUniforms>() == 48);
const _: () = assert!(std::mem::size_of::<PixSomaC64StripUniforms>() == 32);
const _: () = assert!(std::mem::size_of::<PixSomaC64PackExtUniforms>() == 32);

/// Zero-readback GPU surface packer converting external `Rgba16Float` / `R32Float` (float color
/// only; **not** `Depth32Float`) / `R8Unorm` views directly into packed `f16` `gbuf`, `raw_hdr`,
/// and `masks` buffers in the exact `--arch full` `PixSomaTinyTorch` 16-ch layout matching
/// `docs/moonshots/pixsoma-dlss5/pixsoma_colab_train.py` (`_frame_to_tensors`).
///
/// Cross-platform safety: every `textureLoad` is clamped against `textureDimensions(tex, 0)` and
/// optional views are gated behind `flags` bits, preventing out-of-bounds reads even if a `1×1`
/// dummy fallback texture is bound.
/// Storage buffers: `3/8` (WebGPU baseline limit). Sampled textures: `6/16`.
pub const WGSL_PIXSOMA_FULL_C64_PACK_EXTERNAL: &str = r#"
struct PackExtUniforms {
    dims_flags: vec4<u32>,
    depth_near_far: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: PackExtUniforms;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_2d<f32>;
@group(0) @binding(3) var motion_tex: texture_2d<f32>;
@group(0) @binding(4) var normal_tex: texture_2d<f32>;
@group(0) @binding(5) var albedo_tex: texture_2d<f32>;
@group(0) @binding(6) var mask_tex: texture_2d<f32>;
@group(0) @binding(7) var<storage, read_write> gbuf_out: array<vec4<u32>>;
@group(0) @binding(8) var<storage, read_write> raw_hdr_out: array<vec2<u32>>;
@group(0) @binding(9) var<storage, read_write> masks_out: array<u32>;

const F16_MAX: f32 = 65504.0;
const FLAG_HAS_NORMAL: u32 = 1u;
const FLAG_HAS_ALBEDO: u32 = 2u;
const FLAG_DEPTH_NDC_01: u32 = 4u;
const FLAG_HAS_UI_MASK: u32 = 8u;
const FLAG_CT25_RAW_GBUF: u32 = 16u;

fn c64_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn c64_clean(v: f32, fallback: f32) -> f32 {
    return select(fallback, v, c64_is_finite(v));
}

// Pure-u32 IEEE-754 binary32 <-> binary16 helpers (zero SHADER_FLOAT16_IN_FLOAT32 capability;
// passes strict wgpu::naga::valid::Capabilities::empty() validation on all WebGPU backends).
fn c64_f32_to_f16(val: f32) -> u32 {
    let clean = select(0.0, val, c64_is_finite(val));
    let clamped = clamp(clean, -F16_MAX, F16_MAX);
    let bits = bitcast<u32>(clamped);
    let sign = (bits >> 16u) & 0x8000u;
    let exp_raw = i32((bits >> 23u) & 0xFFu) - 127;
    let mant = bits & 0x007FFFFFu;
    if (exp_raw < -24) {
        return sign;
    }
    if (exp_raw < -14) {
        let shift = u32(-14 - exp_raw);
        let full_m = mant | 0x00800000u;
        let sub_m = (full_m + (1u << (12u + shift))) >> (13u + shift);
        return sign | min(sub_m, 0x03FFu);
    }
    let h_exp = u32(exp_raw + 15) << 10u;
    let h_mant = (mant + 0x00001000u) >> 13u;
    return sign | (h_exp + h_mant);
}

fn c64_pack2(a: f32, b: f32) -> u32 {
    return c64_f32_to_f16(a) | (c64_f32_to_f16(b) << 16u);
}

fn safe_load_2d(tex: texture_2d<f32>, px: u32, py: u32) -> vec4<f32> {
    let dims = textureDimensions(tex, 0);
    if (dims.x == 0u || dims.y == 0u) {
        return vec4<f32>(0.0);
    }
    let cx = min(px, dims.x - 1u);
    let cy = min(py, dims.y - 1u);
    return textureLoad(tex, vec2<i32>(i32(cx), i32(cy)), 0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_pack_external(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_flags.x;
    let h = u.dims_flags.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let flags = u.dims_flags.z;
    let idx = gid.y * w + gid.x;

    let hdr_s = safe_load_2d(hdr_tex, gid.x, gid.y);
    let hr = clamp(c64_clean(hdr_s.x, 0.0), 0.0, F16_MAX);
    let hg = clamp(c64_clean(hdr_s.y, 0.0), 0.0, F16_MAX);
    let hb = clamp(c64_clean(hdr_s.z, 0.0), 0.0, F16_MAX);
    let ha = clamp(c64_clean(hdr_s.w, 1.0), 0.0, F16_MAX);
    raw_hdr_out[idx] = vec2<u32>(c64_pack2(hr, hg), c64_pack2(hb, ha));

    let raw_d = c64_clean(safe_load_2d(depth_tex, gid.x, gid.y).x, 0.0);
    var depth_m = 0.0;
    var depth_valid = 0.0;
    if ((flags & FLAG_DEPTH_NDC_01) != 0u) {
        let near_m = max(u.depth_near_far.x, 1e-4);
        let far_m = max(u.depth_near_far.y, near_m + 1e-3);
        if (raw_d >= 0.0 && raw_d < 1.0) {
            let denom = far_m - raw_d * (far_m - near_m);
            depth_m = select(0.0, (near_m * far_m) / max(denom, 1e-5), denom > 1e-5);
            depth_valid = 1.0;
        }
    } else if (raw_d > 0.0 && raw_d < F16_MAX) {
        depth_m = raw_d;
        depth_valid = 1.0;
    }

    var nrm = vec4<f32>(0.0, 0.0, 1.0, 0.0);
    if ((flags & FLAG_HAS_NORMAL) != 0u) {
        let ns = safe_load_2d(normal_tex, gid.x, gid.y);
        nrm = vec4<f32>(
            clamp(c64_clean(ns.x, 0.0), -1.0, 1.0),
            clamp(c64_clean(ns.y, 0.0), -1.0, 1.0),
            clamp(c64_clean(ns.z, 1.0), -1.0, 1.0),
            clamp(c64_clean(ns.w, 0.0), 0.0, 1.0),
        );
    }

    var alb = vec4<f32>(0.0, 0.0, 0.0, 8.0 / 15.0);
    if ((flags & FLAG_HAS_ALBEDO) != 0u) {
        let a_s = safe_load_2d(albedo_tex, gid.x, gid.y);
        alb = vec4<f32>(
            clamp(c64_clean(a_s.x, 0.0), 0.0, 4.0),
            clamp(c64_clean(a_s.y, 0.0), 0.0, 4.0),
            clamp(c64_clean(a_s.z, 0.0), 0.0, 4.0),
            clamp(c64_clean(a_s.w, 8.0 / 15.0), 0.0, 1.0),
        );
    }

    var tm = 0.0;
    var lm = 0.0;
    if ((flags & FLAG_HAS_UI_MASK) != 0u) {
        let ms = safe_load_2d(mask_tex, gid.x, gid.y);
        tm = clamp(c64_clean(ms.x, 0.0), 0.0, 1.0);
        lm = clamp(c64_clean(ms.y, 0.0), 0.0, 1.0);
    }
    masks_out[idx] = c64_pack2(tm, lm);

    let gbase = idx * 2u;
    if ((flags & FLAG_CT25_RAW_GBUF) != 0u) {
        // Exact CT25_TEACHER_C64_ZL 16-ch layout matching `recovered_ct20d.py::build_raw_gbuf_from_hdr`:
        //   [0..3]   = log1p(raw_hdr)
        //   [3..6]   = log1p(box5x5(raw_hdr)) (border-clamped 5x5 average)
        //   [6..9]   = (0.5, 0.5, 0.5)
        //   [9..12]  = (0.5, 0.5, 1.0) (unnormalized camera-fallback normal)
        //   [12]     = clamp(luma / 16.0, 0, 1)
        //   [13]     = 1.0
        //   [14..16] = (0.0, 0.0)
        var box_sum = vec3<f32>(0.0);
        for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
            let sy = u32(clamp(i32(gid.y) + dy, 0, i32(h) - 1));
            for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
                let sx = u32(clamp(i32(gid.x) + dx, 0, i32(w) - 1));
                let s = safe_load_2d(hdr_tex, sx, sy);
                box_sum += vec3<f32>(
                    clamp(c64_clean(s.x, 0.0), 0.0, F16_MAX),
                    clamp(c64_clean(s.y, 0.0), 0.0, F16_MAX),
                    clamp(c64_clean(s.z, 0.0), 0.0, F16_MAX),
                );
            }
        }
        let box_avg = box_sum * 0.04;
        let luma = max(0.0, 0.2126 * hr + 0.7152 * hg + 0.0722 * hb);
        let lr0 = clamp(log(1.0 + hr), 0.0, 11.0);
        let lr1 = clamp(log(1.0 + hg), 0.0, 11.0);
        let lr2 = clamp(log(1.0 + hb), 0.0, 11.0);
        let lb0 = clamp(log(1.0 + box_avg.x), 0.0, 11.0);
        let lb1 = clamp(log(1.0 + box_avg.y), 0.0, 11.0);
        let lb2 = clamp(log(1.0 + box_avg.z), 0.0, 11.0);
        gbuf_out[gbase] = vec4<u32>(
            c64_pack2(lr0, lr1),
            c64_pack2(lr2, lb0),
            c64_pack2(lb1, lb2),
            c64_pack2(0.5, 0.5),
        );
        gbuf_out[gbase + 1u] = vec4<u32>(
            c64_pack2(0.5, 0.5),
            c64_pack2(0.5, 1.0),
            c64_pack2(clamp(luma * 0.0625, 0.0, 1.0), 1.0),
            c64_pack2(0.0, 0.0),
        );
    } else {
        // Exact `--arch full` CT12-B 16-ch layout matching `pixsoma_colab_train.py`
        // (`_make_scene_frame_py`, `_frame_to_tensors`, and `_build_neutral_gray_batch_torch`):
        //   [0..3]  = log1p(raw_hdr * 0.85)       (diffuse HDR proxy)
        //   [3..6]  = log1p(raw_hdr * 0.15)       (specular GI proxy)
        //   [6..9]  = albedo.rgb                  ([0, 4])
        //   [9..12] = normal.xyz                  ([-1, 1], default (0, 0, 1))
        //   [12]    = clamp(depth_m * 0.01, 0, 1) (0.0 when depth invalid)
        //   [13]    = rough                       ([0, 1], default 8.0 / 15.0)
        //   [14]    = metal                       (0.0 when unavailable)
        //   [15]    = mat_flag                    (normal.w clamped [0, 1] when has_normal, else 0.0)
        // `motion_tex` (@binding(3)) remains bound for UnifiedPipeline compatibility; the
        // `--arch full` 16-ch stem does not consume motion vectors.
        let log_d0 = clamp(log(1.0 + hr * 0.85), 0.0, 11.0);
        let log_d1 = clamp(log(1.0 + hg * 0.85), 0.0, 11.0);
        let log_d2 = clamp(log(1.0 + hb * 0.85), 0.0, 11.0);
        let log_s0 = clamp(log(1.0 + hr * 0.15), 0.0, 11.0);
        let log_s1 = clamp(log(1.0 + hg * 0.15), 0.0, 11.0);
        let log_s2 = clamp(log(1.0 + hb * 0.15), 0.0, 11.0);
        let depth_norm = select(0.0, clamp(depth_m * 0.01, 0.0, 1.0), depth_valid > 0.5);

        gbuf_out[gbase] = vec4<u32>(
            c64_pack2(log_d0, log_d1),
            c64_pack2(log_d2, log_s0),
            c64_pack2(log_s1, log_s2),
            c64_pack2(alb.x, alb.y),
        );
        gbuf_out[gbase + 1u] = vec4<u32>(
            c64_pack2(alb.z, nrm.x),
            c64_pack2(nrm.y, nrm.z),
            c64_pack2(depth_norm, alb.w),
            c64_pack2(0.0, nrm.w),
        );
    }
}
"#;

/// Vectorized pure-WGSL (`Capabilities::empty()`, zero `shader-f16`) stem stage (`cs_stem`).
///
/// Reads packed `f16` `gbuf` (`2 × vec4<u32>` = 32 B/px) and `prev_feat` (`1 × vec4<u32>` = 16 B/px)
/// and writes packed `f16` strip features (`8 × vec4<u32>` = 128 B/px).
/// Storage buffers: `4/8`.
pub const WGSL_PIXSOMA_FULL_C64_STEM: &str = r#"
struct FrameUniforms {
    dims: vec4<u32>,
    params: vec4<f32>,
};

struct StripUniforms {
    rows: vec4<u32>,
    offsets: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> strip: StripUniforms;
@group(0) @binding(2) var<storage, read> weights: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> gbuf_feat: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> prev_feat: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> feat_a: array<vec4<u32>>;

const OFF_STEM_W_V4: u32 = 0u;
const OFF_STEM_B_V4: u32 = 384u;
const F16_MAX: f32 = 65504.0;

fn c64_silu(x: f32) -> f32 {
    let xc = clamp(x, -15.0, 15.0);
    return x / (1.0 + exp(-xc));
}

fn c64_f32_to_f16(val: f32) -> u32 {
    let clean = select(0.0, val, (bitcast<u32>(val) & 0x7f800000u) != 0x7f800000u);
    let clamped = clamp(clean, -F16_MAX, F16_MAX);
    let bits = bitcast<u32>(clamped);
    let sign = (bits >> 16u) & 0x8000u;
    let exp_raw = i32((bits >> 23u) & 0xFFu) - 127;
    let mant = bits & 0x007FFFFFu;
    if (exp_raw < -24) {
        return sign;
    }
    if (exp_raw < -14) {
        let shift = u32(-14 - exp_raw);
        let full_m = mant | 0x00800000u;
        let sub_m = (full_m + (1u << (12u + shift))) >> (13u + shift);
        return sign | min(sub_m, 0x03FFu);
    }
    let h_exp = u32(exp_raw + 15) << 10u;
    let h_mant = (mant + 0x00001000u) >> 13u;
    return sign | (h_exp + h_mant);
}

fn c64_f16_to_f32(h: u32) -> f32 {
    let sign = (h & 0x8000u) << 16u;
    let exp_h = (h >> 10u) & 0x1Fu;
    let mant = h & 0x03FFu;
    let normal = bitcast<f32>(sign | ((exp_h + 112u) << 23u) | (mant << 13u));
    let sub = select(-1.0, 1.0, sign == 0u) * (f32(mant) * 5.960464477539063e-8);
    return select(normal, sub, exp_h == 0u);
}

fn c64_pack2(a: f32, b: f32) -> u32 {
    return c64_f32_to_f16(a) | (c64_f32_to_f16(b) << 16u);
}

fn c64_unpack2(p: u32) -> vec2<f32> {
    return vec2<f32>(c64_f16_to_f32(p & 0xFFFFu), c64_f16_to_f32(p >> 16u));
}

@compute @workgroup_size(8, 8, 1)
fn cs_stem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let strip_h = strip.rows.y;
    if (gid.x >= w || gid.y >= strip_h) {
        return;
    }
    let gy = strip.rows.x + gid.y;
    let g_idx = gy * w + gid.x;
    let s_idx = gid.y * w + gid.x;

    let gb0 = gbuf_feat[g_idx * 2u];
    let gb1 = gbuf_feat[g_idx * 2u + 1u];
    let tp = prev_feat[g_idx];

    let g0 = vec4<f32>(c64_unpack2(gb0.x), c64_unpack2(gb0.y));
    let g1 = vec4<f32>(c64_unpack2(gb0.z), c64_unpack2(gb0.w));
    let g2 = vec4<f32>(c64_unpack2(gb1.x), c64_unpack2(gb1.y));
    let g3 = vec4<f32>(c64_unpack2(gb1.z), c64_unpack2(gb1.w));
    let t0 = vec4<f32>(c64_unpack2(tp.x), c64_unpack2(tp.y));
    let t1 = vec4<f32>(c64_unpack2(tp.z), c64_unpack2(tp.w));

    let obase = s_idx * 8u;
    for (var og: u32 = 0u; og < 8u; og = og + 1u) {
        let b0 = weights[OFF_STEM_B_V4 + og * 2u];
        let b1 = weights[OFF_STEM_B_V4 + og * 2u + 1u];
        let oc_base = og * 8u;
        var v0: vec4<f32>;
        var v1: vec4<f32>;

        let r0 = OFF_STEM_W_V4 + (oc_base + 0u) * 6u;
        v0.x = c64_silu(b0.x + dot(g0, weights[r0]) + dot(g1, weights[r0 + 1u]) + dot(g2, weights[r0 + 2u]) + dot(g3, weights[r0 + 3u]) + dot(t0, weights[r0 + 4u]) + dot(t1, weights[r0 + 5u]));
        let r1 = OFF_STEM_W_V4 + (oc_base + 1u) * 6u;
        v0.y = c64_silu(b0.y + dot(g0, weights[r1]) + dot(g1, weights[r1 + 1u]) + dot(g2, weights[r1 + 2u]) + dot(g3, weights[r1 + 3u]) + dot(t0, weights[r1 + 4u]) + dot(t1, weights[r1 + 5u]));
        let r2 = OFF_STEM_W_V4 + (oc_base + 2u) * 6u;
        v0.z = c64_silu(b0.z + dot(g0, weights[r2]) + dot(g1, weights[r2 + 1u]) + dot(g2, weights[r2 + 2u]) + dot(g3, weights[r2 + 3u]) + dot(t0, weights[r2 + 4u]) + dot(t1, weights[r2 + 5u]));
        let r3 = OFF_STEM_W_V4 + (oc_base + 3u) * 6u;
        v0.w = c64_silu(b0.w + dot(g0, weights[r3]) + dot(g1, weights[r3 + 1u]) + dot(g2, weights[r3 + 2u]) + dot(g3, weights[r3 + 3u]) + dot(t0, weights[r3 + 4u]) + dot(t1, weights[r3 + 5u]));

        let r4 = OFF_STEM_W_V4 + (oc_base + 4u) * 6u;
        v1.x = c64_silu(b1.x + dot(g0, weights[r4]) + dot(g1, weights[r4 + 1u]) + dot(g2, weights[r4 + 2u]) + dot(g3, weights[r4 + 3u]) + dot(t0, weights[r4 + 4u]) + dot(t1, weights[r4 + 5u]));
        let r5 = OFF_STEM_W_V4 + (oc_base + 5u) * 6u;
        v1.y = c64_silu(b1.y + dot(g0, weights[r5]) + dot(g1, weights[r5 + 1u]) + dot(g2, weights[r5 + 2u]) + dot(g3, weights[r5 + 3u]) + dot(t0, weights[r5 + 4u]) + dot(t1, weights[r5 + 5u]));
        let r6 = OFF_STEM_W_V4 + (oc_base + 6u) * 6u;
        v1.z = c64_silu(b1.z + dot(g0, weights[r6]) + dot(g1, weights[r6 + 1u]) + dot(g2, weights[r6 + 2u]) + dot(g3, weights[r6 + 3u]) + dot(t0, weights[r6 + 4u]) + dot(t1, weights[r6 + 5u]));
        let r7 = OFF_STEM_W_V4 + (oc_base + 7u) * 6u;
        v1.w = c64_silu(b1.w + dot(g0, weights[r7]) + dot(g1, weights[r7 + 1u]) + dot(g2, weights[r7 + 2u]) + dot(g3, weights[r7 + 3u]) + dot(t0, weights[r7 + 4u]) + dot(t1, weights[r7 + 5u]));

        feat_a[obase + og] = vec4<u32>(c64_pack2(v0.x, v0.y), c64_pack2(v0.z, v0.w), c64_pack2(v1.x, v1.y), c64_pack2(v1.z, v1.w));
    }
}
"#;

/// High-occupancy zero-spill `dw1 + pw1 + silu` and `dw2 + pw2 + FiLM + residual` compute
/// shader pair (`cs_dw_pw1`, `cs_dw_pw2_film`).
///
/// Key Kintsugi + Moonshot wins:
/// - **Strict `Capabilities::empty()` pure-`u32` IEEE-754 binary16 packing** (zero
///   `SHADER_FLOAT16_IN_FLOAT32` / `shader-f16` extension required on any backend).
/// - **Zero `var dw_buf: array<f32, 64>` scalar stack spill**: processes 8 input channels at a time
///   in `vec4<f32>` registers (`d0, d1`) and accumulates all 64 output channels across 16 named
///   `vec4<f32>` registers (`a0..a15`, zero private arrays, zero dynamic indexing).
/// - **Zero redundant halo `pw1` compute & zero shared-memory occupancy cliff**: splitting `dw_pw1`
///   and `dw_pw2_film` inside the strip-windowed `f16` scratch buffers keeps 100% SIMD utilization,
///   runs `dw` once per pixel, and keeps `1080p` resident VRAM at `281.16 MiB` (`4.95×` reduction).
/// - **Storage buffers:** `3/8` (WebGPU baseline limit).
pub const WGSL_PIXSOMA_FULL_C64_BLOCK: &str = r#"
struct FrameUniforms {
    dims: vec4<u32>,
    params: vec4<f32>,
};

struct BlockUniforms {
    dw1_pw1: vec4<u32>,
    dw2_pw2: vec4<u32>,
    film: vec4<u32>,
};

struct StripUniforms {
    rows: vec4<u32>,
    offsets: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> blk: BlockUniforms;
@group(0) @binding(2) var<uniform> strip: StripUniforms;
@group(0) @binding(3) var<storage, read> weights: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> feat_in: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> feat_out: array<vec4<u32>>;

const F16_MAX: f32 = 65504.0;

fn w_scalar(idx: u32) -> f32 {
    return weights[idx >> 2u][idx & 3u];
}

fn c64_silu4(v: vec4<f32>) -> vec4<f32> {
    let vc = clamp(v, vec4<f32>(-15.0), vec4<f32>(15.0));
    return v / (vec4<f32>(1.0) + exp(-vc));
}

fn c64_tanh(x: f32) -> f32 {
    let xc = clamp(x, -15.0, 15.0);
    let e = exp(-2.0 * abs(xc));
    let t = (1.0 - e) / (1.0 + e);
    return select(-t, t, xc >= 0.0);
}

fn c64_f32_to_f16(val: f32) -> u32 {
    let clean = select(0.0, val, (bitcast<u32>(val) & 0x7f800000u) != 0x7f800000u);
    let clamped = clamp(clean, -F16_MAX, F16_MAX);
    let bits = bitcast<u32>(clamped);
    let sign = (bits >> 16u) & 0x8000u;
    let exp_raw = i32((bits >> 23u) & 0xFFu) - 127;
    let mant = bits & 0x007FFFFFu;
    if (exp_raw < -24) {
        return sign;
    }
    if (exp_raw < -14) {
        let shift = u32(-14 - exp_raw);
        let full_m = mant | 0x00800000u;
        let sub_m = (full_m + (1u << (12u + shift))) >> (13u + shift);
        return sign | min(sub_m, 0x03FFu);
    }
    let h_exp = u32(exp_raw + 15) << 10u;
    let h_mant = (mant + 0x00001000u) >> 13u;
    return sign | (h_exp + h_mant);
}

fn c64_f16_to_f32(h: u32) -> f32 {
    let sign = (h & 0x8000u) << 16u;
    let exp_h = (h >> 10u) & 0x1Fu;
    let mant = h & 0x03FFu;
    let normal = bitcast<f32>(sign | ((exp_h + 112u) << 23u) | (mant << 13u));
    let sub = select(-1.0, 1.0, sign == 0u) * (f32(mant) * 5.960464477539063e-8);
    return select(normal, sub, exp_h == 0u);
}

fn c64_unpack2(p: u32) -> vec2<f32> {
    return vec2<f32>(c64_f16_to_f32(p & 0xFFFFu), c64_f16_to_f32(p >> 16u));
}

fn c64_pack8(a: vec4<f32>, b: vec4<f32>) -> vec4<u32> {
    return vec4<u32>(
        c64_f32_to_f16(a.x) | (c64_f32_to_f16(a.y) << 16u),
        c64_f32_to_f16(a.z) | (c64_f32_to_f16(a.w) << 16u),
        c64_f32_to_f16(b.x) | (c64_f32_to_f16(b.y) << 16u),
        c64_f32_to_f16(b.z) | (c64_f32_to_f16(b.w) << 16u),
    );
}

fn dot8_row(d0: vec4<f32>, d1: vec4<f32>, pw_vbase: u32, oc: u32, ig: u32) -> f32 {
    let row = pw_vbase + oc * 16u + ig * 2u;
    return dot(d0, weights[row]) + dot(d1, weights[row + 1u]);
}

fn film_silu4(v: vec4<f32>, film_w: u32, film_b: u32, oc_base: u32, lam: f32) -> vec4<f32> {
    let g = vec4<f32>(
        1.0 + 0.25 * c64_tanh(w_scalar(film_w + oc_base + 0u) * lam + w_scalar(film_b + oc_base + 0u)),
        1.0 + 0.25 * c64_tanh(w_scalar(film_w + oc_base + 1u) * lam + w_scalar(film_b + oc_base + 1u)),
        1.0 + 0.25 * c64_tanh(w_scalar(film_w + oc_base + 2u) * lam + w_scalar(film_b + oc_base + 2u)),
        1.0 + 0.25 * c64_tanh(w_scalar(film_w + oc_base + 3u) * lam + w_scalar(film_b + oc_base + 3u)),
    );
    let b = vec4<f32>(
        0.1 * c64_tanh(w_scalar(film_w + 64u + oc_base + 0u) * lam + w_scalar(film_b + 64u + oc_base + 0u)),
        0.1 * c64_tanh(w_scalar(film_w + 64u + oc_base + 1u) * lam + w_scalar(film_b + 64u + oc_base + 1u)),
        0.1 * c64_tanh(w_scalar(film_w + 64u + oc_base + 2u) * lam + w_scalar(film_b + 64u + oc_base + 2u)),
        0.1 * c64_tanh(w_scalar(film_w + 64u + oc_base + 3u) * lam + w_scalar(film_b + 64u + oc_base + 3u)),
    );
    return c64_silu4(g * v + b);
}

fn dw3x3_global(mx: i32, my: i32, wi: i32, hi: i32, w: u32, dw_w: u32, dw_b: u32, ig: u32) -> array<vec4<f32>, 2> {
    let c_base = ig * 8u;
    var d0 = vec4<f32>(
        w_scalar(dw_b + c_base + 0u),
        w_scalar(dw_b + c_base + 1u),
        w_scalar(dw_b + c_base + 2u),
        w_scalar(dw_b + c_base + 3u),
    );
    var d1 = vec4<f32>(
        w_scalar(dw_b + c_base + 4u),
        w_scalar(dw_b + c_base + 5u),
        w_scalar(dw_b + c_base + 6u),
        w_scalar(dw_b + c_base + 7u),
    );
    for (var ky: i32 = 0; ky < 3; ky = ky + 1) {
        let sy = my + ky - 1;
        if (sy < 0 || sy >= hi) {
            continue;
        }
        let row_base = u32(sy) * w;
        for (var kx: i32 = 0; kx < 3; kx = kx + 1) {
            let sx = mx + kx - 1;
            if (sx < 0 || sx >= wi) {
                continue;
            }
            let pk = feat_in[(row_base + u32(sx)) * 8u + ig];
            let t0 = vec4<f32>(c64_unpack2(pk.x), c64_unpack2(pk.y));
            let t1 = vec4<f32>(c64_unpack2(pk.z), c64_unpack2(pk.w));
            let k = u32(ky * 3 + kx);
            let w0 = vec4<f32>(
                w_scalar(dw_w + (c_base + 0u) * 9u + k),
                w_scalar(dw_w + (c_base + 1u) * 9u + k),
                w_scalar(dw_w + (c_base + 2u) * 9u + k),
                w_scalar(dw_w + (c_base + 3u) * 9u + k),
            );
            let w1 = vec4<f32>(
                w_scalar(dw_w + (c_base + 4u) * 9u + k),
                w_scalar(dw_w + (c_base + 5u) * 9u + k),
                w_scalar(dw_w + (c_base + 6u) * 9u + k),
                w_scalar(dw_w + (c_base + 7u) * 9u + k),
            );
            d0 = fma(t0, w0, d0);
            d1 = fma(t1, w1, d1);
        }
    }
    return array<vec4<f32>, 2>(d0, d1);
}

@compute @workgroup_size(8, 8, 1)
fn cs_dw_pw1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let strip_h = strip.rows.y;
    if (gid.x >= w || gid.y >= strip_h) {
        return;
    }
    let dw_w = blk.dw1_pw1.x;
    let dw_b = blk.dw1_pw1.y;
    let pw_w_v4 = blk.dw1_pw1.z;
    let pw_b_v4 = blk.dw1_pw1.w;
    let mx = i32(gid.x);
    let my = i32(gid.y);
    let wi = i32(w);
    let hi = i32(strip_h);

    var a0 = weights[pw_b_v4 + 0u];
    var a1 = weights[pw_b_v4 + 1u];
    var a2 = weights[pw_b_v4 + 2u];
    var a3 = weights[pw_b_v4 + 3u];
    var a4 = weights[pw_b_v4 + 4u];
    var a5 = weights[pw_b_v4 + 5u];
    var a6 = weights[pw_b_v4 + 6u];
    var a7 = weights[pw_b_v4 + 7u];
    var a8 = weights[pw_b_v4 + 8u];
    var a9 = weights[pw_b_v4 + 9u];
    var a10 = weights[pw_b_v4 + 10u];
    var a11 = weights[pw_b_v4 + 11u];
    var a12 = weights[pw_b_v4 + 12u];
    var a13 = weights[pw_b_v4 + 13u];
    var a14 = weights[pw_b_v4 + 14u];
    var a15 = weights[pw_b_v4 + 15u];

    for (var ig: u32 = 0u; ig < 8u; ig = ig + 1u) {
        let d = dw3x3_global(mx, my, wi, hi, w, dw_w, dw_b, ig);
        let d0 = d[0];
        let d1 = d[1];
        a0 = a0 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 0u, ig), dot8_row(d0, d1, pw_w_v4, 1u, ig), dot8_row(d0, d1, pw_w_v4, 2u, ig), dot8_row(d0, d1, pw_w_v4, 3u, ig));
        a1 = a1 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 4u, ig), dot8_row(d0, d1, pw_w_v4, 5u, ig), dot8_row(d0, d1, pw_w_v4, 6u, ig), dot8_row(d0, d1, pw_w_v4, 7u, ig));
        a2 = a2 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 8u, ig), dot8_row(d0, d1, pw_w_v4, 9u, ig), dot8_row(d0, d1, pw_w_v4, 10u, ig), dot8_row(d0, d1, pw_w_v4, 11u, ig));
        a3 = a3 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 12u, ig), dot8_row(d0, d1, pw_w_v4, 13u, ig), dot8_row(d0, d1, pw_w_v4, 14u, ig), dot8_row(d0, d1, pw_w_v4, 15u, ig));
        a4 = a4 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 16u, ig), dot8_row(d0, d1, pw_w_v4, 17u, ig), dot8_row(d0, d1, pw_w_v4, 18u, ig), dot8_row(d0, d1, pw_w_v4, 19u, ig));
        a5 = a5 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 20u, ig), dot8_row(d0, d1, pw_w_v4, 21u, ig), dot8_row(d0, d1, pw_w_v4, 22u, ig), dot8_row(d0, d1, pw_w_v4, 23u, ig));
        a6 = a6 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 24u, ig), dot8_row(d0, d1, pw_w_v4, 25u, ig), dot8_row(d0, d1, pw_w_v4, 26u, ig), dot8_row(d0, d1, pw_w_v4, 27u, ig));
        a7 = a7 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 28u, ig), dot8_row(d0, d1, pw_w_v4, 29u, ig), dot8_row(d0, d1, pw_w_v4, 30u, ig), dot8_row(d0, d1, pw_w_v4, 31u, ig));
        a8 = a8 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 32u, ig), dot8_row(d0, d1, pw_w_v4, 33u, ig), dot8_row(d0, d1, pw_w_v4, 34u, ig), dot8_row(d0, d1, pw_w_v4, 35u, ig));
        a9 = a9 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 36u, ig), dot8_row(d0, d1, pw_w_v4, 37u, ig), dot8_row(d0, d1, pw_w_v4, 38u, ig), dot8_row(d0, d1, pw_w_v4, 39u, ig));
        a10 = a10 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 40u, ig), dot8_row(d0, d1, pw_w_v4, 41u, ig), dot8_row(d0, d1, pw_w_v4, 42u, ig), dot8_row(d0, d1, pw_w_v4, 43u, ig));
        a11 = a11 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 44u, ig), dot8_row(d0, d1, pw_w_v4, 45u, ig), dot8_row(d0, d1, pw_w_v4, 46u, ig), dot8_row(d0, d1, pw_w_v4, 47u, ig));
        a12 = a12 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 48u, ig), dot8_row(d0, d1, pw_w_v4, 49u, ig), dot8_row(d0, d1, pw_w_v4, 50u, ig), dot8_row(d0, d1, pw_w_v4, 51u, ig));
        a13 = a13 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 52u, ig), dot8_row(d0, d1, pw_w_v4, 53u, ig), dot8_row(d0, d1, pw_w_v4, 54u, ig), dot8_row(d0, d1, pw_w_v4, 55u, ig));
        a14 = a14 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 56u, ig), dot8_row(d0, d1, pw_w_v4, 57u, ig), dot8_row(d0, d1, pw_w_v4, 58u, ig), dot8_row(d0, d1, pw_w_v4, 59u, ig));
        a15 = a15 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 60u, ig), dot8_row(d0, d1, pw_w_v4, 61u, ig), dot8_row(d0, d1, pw_w_v4, 62u, ig), dot8_row(d0, d1, pw_w_v4, 63u, ig));
    }

    let obase = (gid.y * w + gid.x) * 8u;
    feat_out[obase + 0u] = c64_pack8(c64_silu4(a0), c64_silu4(a1));
    feat_out[obase + 1u] = c64_pack8(c64_silu4(a2), c64_silu4(a3));
    feat_out[obase + 2u] = c64_pack8(c64_silu4(a4), c64_silu4(a5));
    feat_out[obase + 3u] = c64_pack8(c64_silu4(a6), c64_silu4(a7));
    feat_out[obase + 4u] = c64_pack8(c64_silu4(a8), c64_silu4(a9));
    feat_out[obase + 5u] = c64_pack8(c64_silu4(a10), c64_silu4(a11));
    feat_out[obase + 6u] = c64_pack8(c64_silu4(a12), c64_silu4(a13));
    feat_out[obase + 7u] = c64_pack8(c64_silu4(a14), c64_silu4(a15));
}

// Safe pixel-local read-modify-write on feat_out (each thread accesses only its own gid.xy).
@compute @workgroup_size(8, 8, 1)
fn cs_dw_pw2_film(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let strip_h = strip.rows.y;
    if (gid.x >= w || gid.y >= strip_h) {
        return;
    }
    let dw_w = blk.dw2_pw2.x;
    let dw_b = blk.dw2_pw2.y;
    let pw_w_v4 = blk.dw2_pw2.z;
    let pw_b_v4 = blk.dw2_pw2.w;
    let film_w = blk.film.x;
    let film_b = blk.film.y;
    let lam = clamp(u.params.x, 0.0, 1.0);
    let mx = i32(gid.x);
    let my = i32(gid.y);
    let wi = i32(w);
    let hi = i32(strip_h);

    var a0 = weights[pw_b_v4 + 0u];
    var a1 = weights[pw_b_v4 + 1u];
    var a2 = weights[pw_b_v4 + 2u];
    var a3 = weights[pw_b_v4 + 3u];
    var a4 = weights[pw_b_v4 + 4u];
    var a5 = weights[pw_b_v4 + 5u];
    var a6 = weights[pw_b_v4 + 6u];
    var a7 = weights[pw_b_v4 + 7u];
    var a8 = weights[pw_b_v4 + 8u];
    var a9 = weights[pw_b_v4 + 9u];
    var a10 = weights[pw_b_v4 + 10u];
    var a11 = weights[pw_b_v4 + 11u];
    var a12 = weights[pw_b_v4 + 12u];
    var a13 = weights[pw_b_v4 + 13u];
    var a14 = weights[pw_b_v4 + 14u];
    var a15 = weights[pw_b_v4 + 15u];

    for (var ig: u32 = 0u; ig < 8u; ig = ig + 1u) {
        let d = dw3x3_global(mx, my, wi, hi, w, dw_w, dw_b, ig);
        let d0 = d[0];
        let d1 = d[1];
        a0 = a0 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 0u, ig), dot8_row(d0, d1, pw_w_v4, 1u, ig), dot8_row(d0, d1, pw_w_v4, 2u, ig), dot8_row(d0, d1, pw_w_v4, 3u, ig));
        a1 = a1 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 4u, ig), dot8_row(d0, d1, pw_w_v4, 5u, ig), dot8_row(d0, d1, pw_w_v4, 6u, ig), dot8_row(d0, d1, pw_w_v4, 7u, ig));
        a2 = a2 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 8u, ig), dot8_row(d0, d1, pw_w_v4, 9u, ig), dot8_row(d0, d1, pw_w_v4, 10u, ig), dot8_row(d0, d1, pw_w_v4, 11u, ig));
        a3 = a3 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 12u, ig), dot8_row(d0, d1, pw_w_v4, 13u, ig), dot8_row(d0, d1, pw_w_v4, 14u, ig), dot8_row(d0, d1, pw_w_v4, 15u, ig));
        a4 = a4 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 16u, ig), dot8_row(d0, d1, pw_w_v4, 17u, ig), dot8_row(d0, d1, pw_w_v4, 18u, ig), dot8_row(d0, d1, pw_w_v4, 19u, ig));
        a5 = a5 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 20u, ig), dot8_row(d0, d1, pw_w_v4, 21u, ig), dot8_row(d0, d1, pw_w_v4, 22u, ig), dot8_row(d0, d1, pw_w_v4, 23u, ig));
        a6 = a6 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 24u, ig), dot8_row(d0, d1, pw_w_v4, 25u, ig), dot8_row(d0, d1, pw_w_v4, 26u, ig), dot8_row(d0, d1, pw_w_v4, 27u, ig));
        a7 = a7 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 28u, ig), dot8_row(d0, d1, pw_w_v4, 29u, ig), dot8_row(d0, d1, pw_w_v4, 30u, ig), dot8_row(d0, d1, pw_w_v4, 31u, ig));
        a8 = a8 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 32u, ig), dot8_row(d0, d1, pw_w_v4, 33u, ig), dot8_row(d0, d1, pw_w_v4, 34u, ig), dot8_row(d0, d1, pw_w_v4, 35u, ig));
        a9 = a9 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 36u, ig), dot8_row(d0, d1, pw_w_v4, 37u, ig), dot8_row(d0, d1, pw_w_v4, 38u, ig), dot8_row(d0, d1, pw_w_v4, 39u, ig));
        a10 = a10 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 40u, ig), dot8_row(d0, d1, pw_w_v4, 41u, ig), dot8_row(d0, d1, pw_w_v4, 42u, ig), dot8_row(d0, d1, pw_w_v4, 43u, ig));
        a11 = a11 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 44u, ig), dot8_row(d0, d1, pw_w_v4, 45u, ig), dot8_row(d0, d1, pw_w_v4, 46u, ig), dot8_row(d0, d1, pw_w_v4, 47u, ig));
        a12 = a12 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 48u, ig), dot8_row(d0, d1, pw_w_v4, 49u, ig), dot8_row(d0, d1, pw_w_v4, 50u, ig), dot8_row(d0, d1, pw_w_v4, 51u, ig));
        a13 = a13 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 52u, ig), dot8_row(d0, d1, pw_w_v4, 53u, ig), dot8_row(d0, d1, pw_w_v4, 54u, ig), dot8_row(d0, d1, pw_w_v4, 55u, ig));
        a14 = a14 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 56u, ig), dot8_row(d0, d1, pw_w_v4, 57u, ig), dot8_row(d0, d1, pw_w_v4, 58u, ig), dot8_row(d0, d1, pw_w_v4, 59u, ig));
        a15 = a15 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 60u, ig), dot8_row(d0, d1, pw_w_v4, 61u, ig), dot8_row(d0, d1, pw_w_v4, 62u, ig), dot8_row(d0, d1, pw_w_v4, 63u, ig));
    }

    let obase = (gid.y * w + gid.x) * 8u;
    let r0 = feat_out[obase + 0u];
    let r1 = feat_out[obase + 1u];
    let r2 = feat_out[obase + 2u];
    let r3 = feat_out[obase + 3u];
    let r4 = feat_out[obase + 4u];
    let r5 = feat_out[obase + 5u];
    let r6 = feat_out[obase + 6u];
    let r7 = feat_out[obase + 7u];

    feat_out[obase + 0u] = c64_pack8(vec4<f32>(c64_unpack2(r0.x), c64_unpack2(r0.y)) + film_silu4(a0, film_w, film_b, 0u, lam), vec4<f32>(c64_unpack2(r0.z), c64_unpack2(r0.w)) + film_silu4(a1, film_w, film_b, 4u, lam));
    feat_out[obase + 1u] = c64_pack8(vec4<f32>(c64_unpack2(r1.x), c64_unpack2(r1.y)) + film_silu4(a2, film_w, film_b, 8u, lam), vec4<f32>(c64_unpack2(r1.z), c64_unpack2(r1.w)) + film_silu4(a3, film_w, film_b, 12u, lam));
    feat_out[obase + 2u] = c64_pack8(vec4<f32>(c64_unpack2(r2.x), c64_unpack2(r2.y)) + film_silu4(a4, film_w, film_b, 16u, lam), vec4<f32>(c64_unpack2(r2.z), c64_unpack2(r2.w)) + film_silu4(a5, film_w, film_b, 20u, lam));
    feat_out[obase + 3u] = c64_pack8(vec4<f32>(c64_unpack2(r3.x), c64_unpack2(r3.y)) + film_silu4(a6, film_w, film_b, 24u, lam), vec4<f32>(c64_unpack2(r3.z), c64_unpack2(r3.w)) + film_silu4(a7, film_w, film_b, 28u, lam));
    feat_out[obase + 4u] = c64_pack8(vec4<f32>(c64_unpack2(r4.x), c64_unpack2(r4.y)) + film_silu4(a8, film_w, film_b, 32u, lam), vec4<f32>(c64_unpack2(r4.z), c64_unpack2(r4.w)) + film_silu4(a9, film_w, film_b, 36u, lam));
    feat_out[obase + 5u] = c64_pack8(vec4<f32>(c64_unpack2(r5.x), c64_unpack2(r5.y)) + film_silu4(a10, film_w, film_b, 40u, lam), vec4<f32>(c64_unpack2(r5.z), c64_unpack2(r5.w)) + film_silu4(a11, film_w, film_b, 44u, lam));
    feat_out[obase + 6u] = c64_pack8(vec4<f32>(c64_unpack2(r6.x), c64_unpack2(r6.y)) + film_silu4(a12, film_w, film_b, 48u, lam), vec4<f32>(c64_unpack2(r6.z), c64_unpack2(r6.w)) + film_silu4(a13, film_w, film_b, 52u, lam));
    feat_out[obase + 7u] = c64_pack8(vec4<f32>(c64_unpack2(r7.x), c64_unpack2(r7.y)) + film_silu4(a14, film_w, film_b, 56u, lam), vec4<f32>(c64_unpack2(r7.z), c64_unpack2(r7.w)) + film_silu4(a15, film_w, film_b, 60u, lam));
}
"#;

/// Temporal GRU-style gate + 6-channel log-residual / color-ratio HDR head (`cs_temporal_and_head`).
///
/// Uses exactly `8/8` storage buffers per shader stage (WebGPU baseline cap: `weights`, `feat_a`,
/// `prev_feat`, `raw_hdr`, `masks`, `next_feat`, `out_hdr`, `out_delta`). `feat_a`, `prev_feat`,
/// `next_feat`, `raw_hdr`, and `masks` are packed `f16` (`pack2x16float` / `unpack2x16float`).
/// `out_hdr` and `out_delta` remain full `vec4<f32>` to preserve the public buffer contract.
pub const WGSL_PIXSOMA_FULL_C64_TEMPORAL_HEAD: &str = r#"
struct FrameUniforms {
    dims: vec4<u32>,
    params: vec4<f32>,
};

struct StripUniforms {
    rows: vec4<u32>,
    offsets: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> strip: StripUniforms;
@group(0) @binding(2) var<storage, read> weights: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> feat_a: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> prev_feat: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> raw_hdr: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read> masks: array<u32>;
@group(0) @binding(7) var<storage, read_write> next_feat: array<vec4<u32>>;
@group(0) @binding(8) var<storage, read_write> out_hdr: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> out_delta: array<vec4<f32>>;

const OFF_TG_W_V4: u32 = 5328u;
const OFF_TG_B_SCALAR: u32 = 22464u;
const OFF_HEAD_W_V4: u32 = 5620u;
const OFF_HEAD_B_SCALAR: u32 = 22864u;
const LOG_RATIO_CLAMP: f32 = 0.69314718;
const F16_MAX: f32 = 65504.0;

fn w_scalar(idx: u32) -> f32 {
    return weights[idx >> 2u][idx & 3u];
}

fn c64_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn c64_sigmoid(x: f32) -> f32 {
    let xc = clamp(x, -15.0, 15.0);
    return 1.0 / (1.0 + exp(-xc));
}

fn c64_tanh(x: f32) -> f32 {
    let xc = clamp(x, -15.0, 15.0);
    let e = exp(-2.0 * abs(xc));
    let t = (1.0 - e) / (1.0 + e);
    return select(-t, t, xc >= 0.0);
}

fn c64_f32_to_f16(val: f32) -> u32 {
    let clean = select(0.0, val, c64_is_finite(val));
    let clamped = clamp(clean, -F16_MAX, F16_MAX);
    let bits = bitcast<u32>(clamped);
    let sign = (bits >> 16u) & 0x8000u;
    let exp_raw = i32((bits >> 23u) & 0xFFu) - 127;
    let mant = bits & 0x007FFFFFu;
    if (exp_raw < -24) {
        return sign;
    }
    if (exp_raw < -14) {
        let shift = u32(-14 - exp_raw);
        let full_m = mant | 0x00800000u;
        let sub_m = (full_m + (1u << (12u + shift))) >> (13u + shift);
        return sign | min(sub_m, 0x03FFu);
    }
    let h_exp = u32(exp_raw + 15) << 10u;
    let h_mant = (mant + 0x00001000u) >> 13u;
    return sign | (h_exp + h_mant);
}

fn c64_f16_to_f32(h: u32) -> f32 {
    let sign = (h & 0x8000u) << 16u;
    let exp_h = (h >> 10u) & 0x1Fu;
    let mant = h & 0x03FFu;
    let normal = bitcast<f32>(sign | ((exp_h + 112u) << 23u) | (mant << 13u));
    let sub = select(-1.0, 1.0, sign == 0u) * (f32(mant) * 5.960464477539063e-8);
    return select(normal, sub, exp_h == 0u);
}

fn c64_pack2(a: f32, b: f32) -> u32 {
    return c64_f32_to_f16(a) | (c64_f32_to_f16(b) << 16u);
}

fn c64_unpack2(p: u32) -> vec2<f32> {
    return vec2<f32>(c64_f16_to_f32(p & 0xFFFFu), c64_f16_to_f32(p >> 16u));
}

@compute @workgroup_size(8, 8, 1)
fn cs_temporal_and_head(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let out_h = strip.rows.w;
    if (gid.x >= w || gid.y >= out_h) {
        return;
    }
    let gy = strip.rows.z + gid.y;
    let f_base = ((strip.offsets.x + gid.y) * w + gid.x) * 8u;
    let g_idx = gy * w + gid.x;

    let pk_prev = prev_feat[g_idx];
    let p0 = vec4<f32>(c64_unpack2(pk_prev.x), c64_unpack2(pk_prev.y));
    let p1 = vec4<f32>(c64_unpack2(pk_prev.z), c64_unpack2(pk_prev.w));

    var n_lo = vec4<f32>(0.0);
    var n_hi = vec4<f32>(0.0);
    for (var tc: u32 = 0u; tc < 8u; tc = tc + 1u) {
        let z_row = OFF_TG_W_V4 + tc * 18u;
        let c_row = OFF_TG_W_V4 + (8u + tc) * 18u;
        var z_acc = w_scalar(OFF_TG_B_SCALAR + tc) + dot(p0, weights[z_row + 16u]) + dot(p1, weights[z_row + 17u]);
        var c_acc = w_scalar(OFF_TG_B_SCALAR + 8u + tc) + dot(p0, weights[c_row + 16u]) + dot(p1, weights[c_row + 17u]);
        for (var ig: u32 = 0u; ig < 8u; ig = ig + 1u) {
            let pf = feat_a[f_base + ig];
            let f0 = vec4<f32>(c64_unpack2(pf.x), c64_unpack2(pf.y));
            let f1 = vec4<f32>(c64_unpack2(pf.z), c64_unpack2(pf.w));
            z_acc = z_acc + dot(f0, weights[z_row + ig * 2u]) + dot(f1, weights[z_row + ig * 2u + 1u]);
            c_acc = c_acc + dot(f0, weights[c_row + ig * 2u]) + dot(f1, weights[c_row + ig * 2u + 1u]);
        }
        let z = c64_sigmoid(z_acc);
        var prev_v = 0.0;
        if (tc < 4u) {
            prev_v = p0[tc];
        } else {
            prev_v = p1[tc - 4u];
        }
        let nv = (1.0 - z) * prev_v + z * c64_tanh(c_acc);
        if (tc < 4u) {
            n_lo[tc] = nv;
        } else {
            n_hi[tc - 4u] = nv;
        }
    }
    next_feat[g_idx] = vec4<u32>(
        c64_pack2(n_lo.x, n_lo.y),
        c64_pack2(n_lo.z, n_lo.w),
        c64_pack2(n_hi.x, n_hi.y),
        c64_pack2(n_hi.z, n_hi.w),
    );

    // 6-channel head kept in scalar/vector registers (zero private array spill).
    var h0 = w_scalar(OFF_HEAD_B_SCALAR + 0u);
    var h1 = w_scalar(OFF_HEAD_B_SCALAR + 1u);
    var h2 = w_scalar(OFF_HEAD_B_SCALAR + 2u);
    var h3 = w_scalar(OFF_HEAD_B_SCALAR + 3u);
    var h4 = w_scalar(OFF_HEAD_B_SCALAR + 4u);
    var h5 = w_scalar(OFF_HEAD_B_SCALAR + 5u);
    for (var ig: u32 = 0u; ig < 8u; ig = ig + 1u) {
        let pf = feat_a[f_base + ig];
        let f0 = vec4<f32>(c64_unpack2(pf.x), c64_unpack2(pf.y));
        let f1 = vec4<f32>(c64_unpack2(pf.z), c64_unpack2(pf.w));
        let c0 = ig * 2u;
        let c1 = c0 + 1u;
        h0 = h0 + dot(f0, weights[OFF_HEAD_W_V4 + 0u * 16u + c0]) + dot(f1, weights[OFF_HEAD_W_V4 + 0u * 16u + c1]);
        h1 = h1 + dot(f0, weights[OFF_HEAD_W_V4 + 1u * 16u + c0]) + dot(f1, weights[OFF_HEAD_W_V4 + 1u * 16u + c1]);
        h2 = h2 + dot(f0, weights[OFF_HEAD_W_V4 + 2u * 16u + c0]) + dot(f1, weights[OFF_HEAD_W_V4 + 2u * 16u + c1]);
        h3 = h3 + dot(f0, weights[OFF_HEAD_W_V4 + 3u * 16u + c0]) + dot(f1, weights[OFF_HEAD_W_V4 + 3u * 16u + c1]);
        h4 = h4 + dot(f0, weights[OFF_HEAD_W_V4 + 4u * 16u + c0]) + dot(f1, weights[OFF_HEAD_W_V4 + 4u * 16u + c1]);
        h5 = h5 + dot(f0, weights[OFF_HEAD_W_V4 + 5u * 16u + c0]) + dot(f1, weights[OFF_HEAD_W_V4 + 5u * 16u + c1]);
    }

    let raw_lam = u.params.x;
    let lam_c = select(1.0, clamp(raw_lam, 0.0, 1.0), c64_is_finite(raw_lam));
    let m = c64_unpack2(masks[g_idx]);
    let tm = select(0.0, clamp(m.x, 0.0, 1.0), c64_is_finite(m.x));
    let lm = select(0.0, clamp(m.y, 0.0, 1.0), c64_is_finite(m.y));
    let eff_lam = lam_c * (1.0 - tm) * (1.0 - 0.85 * lm);

    let r_pk = raw_hdr[g_idx];
    let r_rg = c64_unpack2(r_pk.x);
    let r_ba = c64_unpack2(r_pk.y);
    let rc0 = select(0.0, max(r_rg.x, 0.0), c64_is_finite(r_rg.x));
    let rc1 = select(0.0, max(r_rg.y, 0.0), c64_is_finite(r_rg.y));
    let rc2 = select(0.0, max(r_ba.x, 0.0), c64_is_finite(r_ba.x));

    let lr0 = clamp(h3, -LOG_RATIO_CLAMP, LOG_RATIO_CLAMP);
    let lr1 = clamp(h4, -LOG_RATIO_CLAMP, LOG_RATIO_CLAMP);
    let lr2 = clamp(h5, -LOG_RATIO_CLAMP, LOG_RATIO_CLAMP);

    let o0 = clamp(0.8 * (exp(clamp(log(1.0 + rc0) + eff_lam * h0, 0.0, 11.0)) - 1.0) + 0.2 * (rc0 * exp(eff_lam * lr0)), 0.0, F16_MAX);
    let o1 = clamp(0.8 * (exp(clamp(log(1.0 + rc1) + eff_lam * h1, 0.0, 11.0)) - 1.0) + 0.2 * (rc1 * exp(eff_lam * lr1)), 0.0, F16_MAX);
    let o2 = clamp(0.8 * (exp(clamp(log(1.0 + rc2) + eff_lam * h2, 0.0, 11.0)) - 1.0) + 0.2 * (rc2 * exp(eff_lam * lr2)), 0.0, F16_MAX);

    out_hdr[g_idx] = vec4<f32>(o0, o1, o2, r_ba.y);
    out_delta[g_idx] = vec4<f32>(h0, h1, h2, 0.0);
}
"#;

/// Native `enable f16;` stem stage (`cs_stem`) when `wgpu::Features::SHADER_F16` is available.
///
/// Uses the exact same packed `f16` storage buffers (`32 B/px` `gbuf`, `16 B/px` `prev_feat`,
/// `128 B/px` strip `feat_a`) bound directly as `array<vec4<f16>>` to eliminate software
/// bit-twiddling pack/unpack ALU overhead. Storage buffers: `4/8`.
pub const WGSL_PIXSOMA_FULL_C64_STEM_F16: &str = r#"
enable f16;

struct FrameUniforms {
    dims: vec4<u32>,
    params: vec4<f32>,
};

struct StripUniforms {
    rows: vec4<u32>,
    offsets: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> strip: StripUniforms;
@group(0) @binding(2) var<storage, read> weights: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> gbuf_feat: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> prev_feat: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read_write> feat_a: array<vec4<f16>>;

const OFF_STEM_W_V4: u32 = 0u;
const OFF_STEM_B_V4: u32 = 384u;
const F16_MAX: f32 = 65504.0;

fn c64_silu_f16(x: f32) -> f16 {
    let clean = select(0.0, x, (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u);
    let xc = clamp(clean, -15.0, 15.0);
    let y = clean / (1.0 + exp(-xc));
    return f16(clamp(y, -F16_MAX, F16_MAX));
}

@compute @workgroup_size(8, 8, 1)
fn cs_stem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let strip_h = strip.rows.y;
    if (gid.x >= w || gid.y >= strip_h) {
        return;
    }
    let gy = strip.rows.x + gid.y;
    let g_idx = gy * w + gid.x;
    let s_idx = gid.y * w + gid.x;

    let g0 = vec4<f32>(gbuf_feat[g_idx * 4u + 0u]);
    let g1 = vec4<f32>(gbuf_feat[g_idx * 4u + 1u]);
    let g2 = vec4<f32>(gbuf_feat[g_idx * 4u + 2u]);
    let g3 = vec4<f32>(gbuf_feat[g_idx * 4u + 3u]);
    let t0 = vec4<f32>(prev_feat[g_idx * 2u + 0u]);
    let t1 = vec4<f32>(prev_feat[g_idx * 2u + 1u]);

    let obase = s_idx * 16u;
    for (var og: u32 = 0u; og < 16u; og = og + 1u) {
        let b = weights[OFF_STEM_B_V4 + og];
        let oc_base = og * 4u;
        let r0 = OFF_STEM_W_V4 + (oc_base + 0u) * 6u;
        let v0 = c64_silu_f16(b.x + dot(g0, weights[r0]) + dot(g1, weights[r0 + 1u]) + dot(g2, weights[r0 + 2u]) + dot(g3, weights[r0 + 3u]) + dot(t0, weights[r0 + 4u]) + dot(t1, weights[r0 + 5u]));
        let r1 = OFF_STEM_W_V4 + (oc_base + 1u) * 6u;
        let v1 = c64_silu_f16(b.y + dot(g0, weights[r1]) + dot(g1, weights[r1 + 1u]) + dot(g2, weights[r1 + 2u]) + dot(g3, weights[r1 + 3u]) + dot(t0, weights[r1 + 4u]) + dot(t1, weights[r1 + 5u]));
        let r2 = OFF_STEM_W_V4 + (oc_base + 2u) * 6u;
        let v2 = c64_silu_f16(b.z + dot(g0, weights[r2]) + dot(g1, weights[r2 + 1u]) + dot(g2, weights[r2 + 2u]) + dot(g3, weights[r2 + 3u]) + dot(t0, weights[r2 + 4u]) + dot(t1, weights[r2 + 5u]));
        let r3 = OFF_STEM_W_V4 + (oc_base + 3u) * 6u;
        let v3 = c64_silu_f16(b.w + dot(g0, weights[r3]) + dot(g1, weights[r3 + 1u]) + dot(g2, weights[r3 + 2u]) + dot(g3, weights[r3 + 3u]) + dot(t0, weights[r3 + 4u]) + dot(t1, weights[r3 + 5u]));
        feat_a[obase + og] = vec4<f16>(v0, v1, v2, v3);
    }
}
"#;

/// Native `enable f16;` zero-spill `dw1 + pw1 + silu` and `dw2 + pw2 + FiLM + residual` compute
/// shader pair (`cs_dw_pw1`, `cs_dw_pw2_film`) for `wgpu::Features::SHADER_F16` devices.
///
/// Replaces all software `c64_unpack2` / `c64_pack8` bit-twiddling with native hardware
/// `array<vec4<f16>>` loads and stores on the exact same `128 B/px` strip scratch buffers (`0 B`
/// extra VRAM), while keeping depthwise and pointwise accumulation intermediates in `f32` so
/// high-radiance features (`> 65,504` before pointwise reduction) never overflow to `Inf`/`NaN`.
/// Storage buffers: `3/8`.
pub const WGSL_PIXSOMA_FULL_C64_BLOCK_F16: &str = r#"
enable f16;

struct FrameUniforms {
    dims: vec4<u32>,
    params: vec4<f32>,
};

struct BlockUniforms {
    dw1_pw1: vec4<u32>,
    dw2_pw2: vec4<u32>,
    film: vec4<u32>,
};

struct StripUniforms {
    rows: vec4<u32>,
    offsets: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> blk: BlockUniforms;
@group(0) @binding(2) var<uniform> strip: StripUniforms;
@group(0) @binding(3) var<storage, read> weights: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> feat_in: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read_write> feat_out: array<vec4<f16>>;

const F16_MAX: f32 = 65504.0;

fn w_scalar(idx: u32) -> f32 {
    return weights[idx >> 2u][idx & 3u];
}

fn c64_sanitize4(v: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        select(0.0, v.x, (bitcast<u32>(v.x) & 0x7f800000u) != 0x7f800000u),
        select(0.0, v.y, (bitcast<u32>(v.y) & 0x7f800000u) != 0x7f800000u),
        select(0.0, v.z, (bitcast<u32>(v.z) & 0x7f800000u) != 0x7f800000u),
        select(0.0, v.w, (bitcast<u32>(v.w) & 0x7f800000u) != 0x7f800000u),
    );
}

fn c64_clamp_f16(v: vec4<f32>) -> vec4<f16> {
    let clean = c64_sanitize4(v);
    return vec4<f16>(clamp(clean, vec4<f32>(-F16_MAX), vec4<f32>(F16_MAX)));
}

fn c64_silu4_to_f16(v: vec4<f32>) -> vec4<f16> {
    let clean = c64_sanitize4(v);
    let vc = clamp(clean, vec4<f32>(-15.0), vec4<f32>(15.0));
    let y = clean / (vec4<f32>(1.0) + exp(-vc));
    return c64_clamp_f16(y);
}

fn c64_tanh(x: f32) -> f32 {
    let xc = clamp(x, -15.0, 15.0);
    let e = exp(-2.0 * abs(xc));
    let t = (1.0 - e) / (1.0 + e);
    return select(-t, t, xc >= 0.0);
}

fn dot8_row(d0: vec4<f32>, d1: vec4<f32>, pw_vbase: u32, oc: u32, ig: u32) -> f32 {
    let row = pw_vbase + oc * 16u + ig * 2u;
    return dot(d0, weights[row]) + dot(d1, weights[row + 1u]);
}

fn film_silu4_f32(v: vec4<f32>, film_w: u32, film_b: u32, oc_base: u32, lam: f32) -> vec4<f32> {
    let g = vec4<f32>(
        1.0 + 0.25 * c64_tanh(w_scalar(film_w + oc_base + 0u) * lam + w_scalar(film_b + oc_base + 0u)),
        1.0 + 0.25 * c64_tanh(w_scalar(film_w + oc_base + 1u) * lam + w_scalar(film_b + oc_base + 1u)),
        1.0 + 0.25 * c64_tanh(w_scalar(film_w + oc_base + 2u) * lam + w_scalar(film_b + oc_base + 2u)),
        1.0 + 0.25 * c64_tanh(w_scalar(film_w + oc_base + 3u) * lam + w_scalar(film_b + oc_base + 3u)),
    );
    let b = vec4<f32>(
        0.1 * c64_tanh(w_scalar(film_w + 64u + oc_base + 0u) * lam + w_scalar(film_b + 64u + oc_base + 0u)),
        0.1 * c64_tanh(w_scalar(film_w + 64u + oc_base + 1u) * lam + w_scalar(film_b + 64u + oc_base + 1u)),
        0.1 * c64_tanh(w_scalar(film_w + 64u + oc_base + 2u) * lam + w_scalar(film_b + 64u + oc_base + 2u)),
        0.1 * c64_tanh(w_scalar(film_w + 64u + oc_base + 3u) * lam + w_scalar(film_b + 64u + oc_base + 3u)),
    );
    let x = c64_sanitize4(g * v + b);
    let xc = clamp(x, vec4<f32>(-15.0), vec4<f32>(15.0));
    return x / (vec4<f32>(1.0) + exp(-xc));
}

fn dw3x3_global_f16io(mx: i32, my: i32, wi: i32, hi: i32, w: u32, dw_w: u32, dw_b: u32, ig: u32) -> array<vec4<f32>, 2> {
    let c_base = ig * 8u;
    var d0 = vec4<f32>(
        w_scalar(dw_b + c_base + 0u),
        w_scalar(dw_b + c_base + 1u),
        w_scalar(dw_b + c_base + 2u),
        w_scalar(dw_b + c_base + 3u),
    );
    var d1 = vec4<f32>(
        w_scalar(dw_b + c_base + 4u),
        w_scalar(dw_b + c_base + 5u),
        w_scalar(dw_b + c_base + 6u),
        w_scalar(dw_b + c_base + 7u),
    );
    for (var ky: i32 = 0; ky < 3; ky = ky + 1) {
        let sy = my + ky - 1;
        if (sy < 0 || sy >= hi) {
            continue;
        }
        let row_base = u32(sy) * w;
        for (var kx: i32 = 0; kx < 3; kx = kx + 1) {
            let sx = mx + kx - 1;
            if (sx < 0 || sx >= wi) {
                continue;
            }
            let f_idx = (row_base + u32(sx)) * 16u + ig * 2u;
            let t0 = vec4<f32>(feat_in[f_idx]);
            let t1 = vec4<f32>(feat_in[f_idx + 1u]);
            let k = u32(ky * 3 + kx);
            let w0 = vec4<f32>(
                w_scalar(dw_w + (c_base + 0u) * 9u + k),
                w_scalar(dw_w + (c_base + 1u) * 9u + k),
                w_scalar(dw_w + (c_base + 2u) * 9u + k),
                w_scalar(dw_w + (c_base + 3u) * 9u + k),
            );
            let w1 = vec4<f32>(
                w_scalar(dw_w + (c_base + 4u) * 9u + k),
                w_scalar(dw_w + (c_base + 5u) * 9u + k),
                w_scalar(dw_w + (c_base + 6u) * 9u + k),
                w_scalar(dw_w + (c_base + 7u) * 9u + k),
            );
            d0 = fma(t0, w0, d0);
            d1 = fma(t1, w1, d1);
        }
    }
    return array<vec4<f32>, 2>(d0, d1);
}

@compute @workgroup_size(8, 8, 1)
fn cs_dw_pw1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let strip_h = strip.rows.y;
    if (gid.x >= w || gid.y >= strip_h) {
        return;
    }
    let dw_w = blk.dw1_pw1.x;
    let dw_b = blk.dw1_pw1.y;
    let pw_w_v4 = blk.dw1_pw1.z;
    let pw_b_v4 = blk.dw1_pw1.w;
    let mx = i32(gid.x);
    let my = i32(gid.y);
    let wi = i32(w);
    let hi = i32(strip_h);

    var a0 = weights[pw_b_v4 + 0u];
    var a1 = weights[pw_b_v4 + 1u];
    var a2 = weights[pw_b_v4 + 2u];
    var a3 = weights[pw_b_v4 + 3u];
    var a4 = weights[pw_b_v4 + 4u];
    var a5 = weights[pw_b_v4 + 5u];
    var a6 = weights[pw_b_v4 + 6u];
    var a7 = weights[pw_b_v4 + 7u];
    var a8 = weights[pw_b_v4 + 8u];
    var a9 = weights[pw_b_v4 + 9u];
    var a10 = weights[pw_b_v4 + 10u];
    var a11 = weights[pw_b_v4 + 11u];
    var a12 = weights[pw_b_v4 + 12u];
    var a13 = weights[pw_b_v4 + 13u];
    var a14 = weights[pw_b_v4 + 14u];
    var a15 = weights[pw_b_v4 + 15u];

    for (var ig: u32 = 0u; ig < 8u; ig = ig + 1u) {
        let d = dw3x3_global_f16io(mx, my, wi, hi, w, dw_w, dw_b, ig);
        let d0 = d[0];
        let d1 = d[1];
        a0 = a0 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 0u, ig), dot8_row(d0, d1, pw_w_v4, 1u, ig), dot8_row(d0, d1, pw_w_v4, 2u, ig), dot8_row(d0, d1, pw_w_v4, 3u, ig));
        a1 = a1 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 4u, ig), dot8_row(d0, d1, pw_w_v4, 5u, ig), dot8_row(d0, d1, pw_w_v4, 6u, ig), dot8_row(d0, d1, pw_w_v4, 7u, ig));
        a2 = a2 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 8u, ig), dot8_row(d0, d1, pw_w_v4, 9u, ig), dot8_row(d0, d1, pw_w_v4, 10u, ig), dot8_row(d0, d1, pw_w_v4, 11u, ig));
        a3 = a3 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 12u, ig), dot8_row(d0, d1, pw_w_v4, 13u, ig), dot8_row(d0, d1, pw_w_v4, 14u, ig), dot8_row(d0, d1, pw_w_v4, 15u, ig));
        a4 = a4 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 16u, ig), dot8_row(d0, d1, pw_w_v4, 17u, ig), dot8_row(d0, d1, pw_w_v4, 18u, ig), dot8_row(d0, d1, pw_w_v4, 19u, ig));
        a5 = a5 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 20u, ig), dot8_row(d0, d1, pw_w_v4, 21u, ig), dot8_row(d0, d1, pw_w_v4, 22u, ig), dot8_row(d0, d1, pw_w_v4, 23u, ig));
        a6 = a6 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 24u, ig), dot8_row(d0, d1, pw_w_v4, 25u, ig), dot8_row(d0, d1, pw_w_v4, 26u, ig), dot8_row(d0, d1, pw_w_v4, 27u, ig));
        a7 = a7 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 28u, ig), dot8_row(d0, d1, pw_w_v4, 29u, ig), dot8_row(d0, d1, pw_w_v4, 30u, ig), dot8_row(d0, d1, pw_w_v4, 31u, ig));
        a8 = a8 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 32u, ig), dot8_row(d0, d1, pw_w_v4, 33u, ig), dot8_row(d0, d1, pw_w_v4, 34u, ig), dot8_row(d0, d1, pw_w_v4, 35u, ig));
        a9 = a9 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 36u, ig), dot8_row(d0, d1, pw_w_v4, 37u, ig), dot8_row(d0, d1, pw_w_v4, 38u, ig), dot8_row(d0, d1, pw_w_v4, 39u, ig));
        a10 = a10 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 40u, ig), dot8_row(d0, d1, pw_w_v4, 41u, ig), dot8_row(d0, d1, pw_w_v4, 42u, ig), dot8_row(d0, d1, pw_w_v4, 43u, ig));
        a11 = a11 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 44u, ig), dot8_row(d0, d1, pw_w_v4, 45u, ig), dot8_row(d0, d1, pw_w_v4, 46u, ig), dot8_row(d0, d1, pw_w_v4, 47u, ig));
        a12 = a12 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 48u, ig), dot8_row(d0, d1, pw_w_v4, 49u, ig), dot8_row(d0, d1, pw_w_v4, 50u, ig), dot8_row(d0, d1, pw_w_v4, 51u, ig));
        a13 = a13 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 52u, ig), dot8_row(d0, d1, pw_w_v4, 53u, ig), dot8_row(d0, d1, pw_w_v4, 54u, ig), dot8_row(d0, d1, pw_w_v4, 55u, ig));
        a14 = a14 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 56u, ig), dot8_row(d0, d1, pw_w_v4, 57u, ig), dot8_row(d0, d1, pw_w_v4, 58u, ig), dot8_row(d0, d1, pw_w_v4, 59u, ig));
        a15 = a15 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 60u, ig), dot8_row(d0, d1, pw_w_v4, 61u, ig), dot8_row(d0, d1, pw_w_v4, 62u, ig), dot8_row(d0, d1, pw_w_v4, 63u, ig));
    }

    let obase = (gid.y * w + gid.x) * 16u;
    feat_out[obase + 0u] = c64_silu4_to_f16(a0);
    feat_out[obase + 1u] = c64_silu4_to_f16(a1);
    feat_out[obase + 2u] = c64_silu4_to_f16(a2);
    feat_out[obase + 3u] = c64_silu4_to_f16(a3);
    feat_out[obase + 4u] = c64_silu4_to_f16(a4);
    feat_out[obase + 5u] = c64_silu4_to_f16(a5);
    feat_out[obase + 6u] = c64_silu4_to_f16(a6);
    feat_out[obase + 7u] = c64_silu4_to_f16(a7);
    feat_out[obase + 8u] = c64_silu4_to_f16(a8);
    feat_out[obase + 9u] = c64_silu4_to_f16(a9);
    feat_out[obase + 10u] = c64_silu4_to_f16(a10);
    feat_out[obase + 11u] = c64_silu4_to_f16(a11);
    feat_out[obase + 12u] = c64_silu4_to_f16(a12);
    feat_out[obase + 13u] = c64_silu4_to_f16(a13);
    feat_out[obase + 14u] = c64_silu4_to_f16(a14);
    feat_out[obase + 15u] = c64_silu4_to_f16(a15);
}

@compute @workgroup_size(8, 8, 1)
fn cs_dw_pw2_film(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let strip_h = strip.rows.y;
    if (gid.x >= w || gid.y >= strip_h) {
        return;
    }
    let dw_w = blk.dw2_pw2.x;
    let dw_b = blk.dw2_pw2.y;
    let pw_w_v4 = blk.dw2_pw2.z;
    let pw_b_v4 = blk.dw2_pw2.w;
    let film_w = blk.film.x;
    let film_b = blk.film.y;
    let lam = clamp(u.params.x, 0.0, 1.0);
    let mx = i32(gid.x);
    let my = i32(gid.y);
    let wi = i32(w);
    let hi = i32(strip_h);

    var a0 = weights[pw_b_v4 + 0u];
    var a1 = weights[pw_b_v4 + 1u];
    var a2 = weights[pw_b_v4 + 2u];
    var a3 = weights[pw_b_v4 + 3u];
    var a4 = weights[pw_b_v4 + 4u];
    var a5 = weights[pw_b_v4 + 5u];
    var a6 = weights[pw_b_v4 + 6u];
    var a7 = weights[pw_b_v4 + 7u];
    var a8 = weights[pw_b_v4 + 8u];
    var a9 = weights[pw_b_v4 + 9u];
    var a10 = weights[pw_b_v4 + 10u];
    var a11 = weights[pw_b_v4 + 11u];
    var a12 = weights[pw_b_v4 + 12u];
    var a13 = weights[pw_b_v4 + 13u];
    var a14 = weights[pw_b_v4 + 14u];
    var a15 = weights[pw_b_v4 + 15u];

    for (var ig: u32 = 0u; ig < 8u; ig = ig + 1u) {
        let d = dw3x3_global_f16io(mx, my, wi, hi, w, dw_w, dw_b, ig);
        let d0 = d[0];
        let d1 = d[1];
        a0 = a0 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 0u, ig), dot8_row(d0, d1, pw_w_v4, 1u, ig), dot8_row(d0, d1, pw_w_v4, 2u, ig), dot8_row(d0, d1, pw_w_v4, 3u, ig));
        a1 = a1 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 4u, ig), dot8_row(d0, d1, pw_w_v4, 5u, ig), dot8_row(d0, d1, pw_w_v4, 6u, ig), dot8_row(d0, d1, pw_w_v4, 7u, ig));
        a2 = a2 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 8u, ig), dot8_row(d0, d1, pw_w_v4, 9u, ig), dot8_row(d0, d1, pw_w_v4, 10u, ig), dot8_row(d0, d1, pw_w_v4, 11u, ig));
        a3 = a3 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 12u, ig), dot8_row(d0, d1, pw_w_v4, 13u, ig), dot8_row(d0, d1, pw_w_v4, 14u, ig), dot8_row(d0, d1, pw_w_v4, 15u, ig));
        a4 = a4 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 16u, ig), dot8_row(d0, d1, pw_w_v4, 17u, ig), dot8_row(d0, d1, pw_w_v4, 18u, ig), dot8_row(d0, d1, pw_w_v4, 19u, ig));
        a5 = a5 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 20u, ig), dot8_row(d0, d1, pw_w_v4, 21u, ig), dot8_row(d0, d1, pw_w_v4, 22u, ig), dot8_row(d0, d1, pw_w_v4, 23u, ig));
        a6 = a6 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 24u, ig), dot8_row(d0, d1, pw_w_v4, 25u, ig), dot8_row(d0, d1, pw_w_v4, 26u, ig), dot8_row(d0, d1, pw_w_v4, 27u, ig));
        a7 = a7 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 28u, ig), dot8_row(d0, d1, pw_w_v4, 29u, ig), dot8_row(d0, d1, pw_w_v4, 30u, ig), dot8_row(d0, d1, pw_w_v4, 31u, ig));
        a8 = a8 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 32u, ig), dot8_row(d0, d1, pw_w_v4, 33u, ig), dot8_row(d0, d1, pw_w_v4, 34u, ig), dot8_row(d0, d1, pw_w_v4, 35u, ig));
        a9 = a9 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 36u, ig), dot8_row(d0, d1, pw_w_v4, 37u, ig), dot8_row(d0, d1, pw_w_v4, 38u, ig), dot8_row(d0, d1, pw_w_v4, 39u, ig));
        a10 = a10 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 40u, ig), dot8_row(d0, d1, pw_w_v4, 41u, ig), dot8_row(d0, d1, pw_w_v4, 42u, ig), dot8_row(d0, d1, pw_w_v4, 43u, ig));
        a11 = a11 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 44u, ig), dot8_row(d0, d1, pw_w_v4, 45u, ig), dot8_row(d0, d1, pw_w_v4, 46u, ig), dot8_row(d0, d1, pw_w_v4, 47u, ig));
        a12 = a12 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 48u, ig), dot8_row(d0, d1, pw_w_v4, 49u, ig), dot8_row(d0, d1, pw_w_v4, 50u, ig), dot8_row(d0, d1, pw_w_v4, 51u, ig));
        a13 = a13 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 52u, ig), dot8_row(d0, d1, pw_w_v4, 53u, ig), dot8_row(d0, d1, pw_w_v4, 54u, ig), dot8_row(d0, d1, pw_w_v4, 55u, ig));
        a14 = a14 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 56u, ig), dot8_row(d0, d1, pw_w_v4, 57u, ig), dot8_row(d0, d1, pw_w_v4, 58u, ig), dot8_row(d0, d1, pw_w_v4, 59u, ig));
        a15 = a15 + vec4<f32>(dot8_row(d0, d1, pw_w_v4, 60u, ig), dot8_row(d0, d1, pw_w_v4, 61u, ig), dot8_row(d0, d1, pw_w_v4, 62u, ig), dot8_row(d0, d1, pw_w_v4, 63u, ig));
    }

    let obase = (gid.y * w + gid.x) * 16u;
    feat_out[obase + 0u] = c64_clamp_f16(vec4<f32>(feat_out[obase + 0u]) + film_silu4_f32(a0, film_w, film_b, 0u, lam));
    feat_out[obase + 1u] = c64_clamp_f16(vec4<f32>(feat_out[obase + 1u]) + film_silu4_f32(a1, film_w, film_b, 4u, lam));
    feat_out[obase + 2u] = c64_clamp_f16(vec4<f32>(feat_out[obase + 2u]) + film_silu4_f32(a2, film_w, film_b, 8u, lam));
    feat_out[obase + 3u] = c64_clamp_f16(vec4<f32>(feat_out[obase + 3u]) + film_silu4_f32(a3, film_w, film_b, 12u, lam));
    feat_out[obase + 4u] = c64_clamp_f16(vec4<f32>(feat_out[obase + 4u]) + film_silu4_f32(a4, film_w, film_b, 16u, lam));
    feat_out[obase + 5u] = c64_clamp_f16(vec4<f32>(feat_out[obase + 5u]) + film_silu4_f32(a5, film_w, film_b, 20u, lam));
    feat_out[obase + 6u] = c64_clamp_f16(vec4<f32>(feat_out[obase + 6u]) + film_silu4_f32(a6, film_w, film_b, 24u, lam));
    feat_out[obase + 7u] = c64_clamp_f16(vec4<f32>(feat_out[obase + 7u]) + film_silu4_f32(a7, film_w, film_b, 28u, lam));
    feat_out[obase + 8u] = c64_clamp_f16(vec4<f32>(feat_out[obase + 8u]) + film_silu4_f32(a8, film_w, film_b, 32u, lam));
    feat_out[obase + 9u] = c64_clamp_f16(vec4<f32>(feat_out[obase + 9u]) + film_silu4_f32(a9, film_w, film_b, 36u, lam));
    feat_out[obase + 10u] = c64_clamp_f16(vec4<f32>(feat_out[obase + 10u]) + film_silu4_f32(a10, film_w, film_b, 40u, lam));
    feat_out[obase + 11u] = c64_clamp_f16(vec4<f32>(feat_out[obase + 11u]) + film_silu4_f32(a11, film_w, film_b, 44u, lam));
    feat_out[obase + 12u] = c64_clamp_f16(vec4<f32>(feat_out[obase + 12u]) + film_silu4_f32(a12, film_w, film_b, 48u, lam));
    feat_out[obase + 13u] = c64_clamp_f16(vec4<f32>(feat_out[obase + 13u]) + film_silu4_f32(a13, film_w, film_b, 52u, lam));
    feat_out[obase + 14u] = c64_clamp_f16(vec4<f32>(feat_out[obase + 14u]) + film_silu4_f32(a14, film_w, film_b, 56u, lam));
    feat_out[obase + 15u] = c64_clamp_f16(vec4<f32>(feat_out[obase + 15u]) + film_silu4_f32(a15, film_w, film_b, 60u, lam));
}
"#;

/// Native `enable f16;` temporal GRU gate + 6-channel HDR head (`cs_temporal_and_head`) when
/// `wgpu::Features::SHADER_F16` is available. Storage buffers: `8/8`.
pub const WGSL_PIXSOMA_FULL_C64_TEMPORAL_HEAD_F16: &str = r#"
enable f16;

struct FrameUniforms {
    dims: vec4<u32>,
    params: vec4<f32>,
};

struct StripUniforms {
    rows: vec4<u32>,
    offsets: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> strip: StripUniforms;
@group(0) @binding(2) var<storage, read> weights: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> feat_a: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> prev_feat: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read> raw_hdr: array<vec4<f16>>;
@group(0) @binding(6) var<storage, read> masks: array<vec2<f16>>;
@group(0) @binding(7) var<storage, read_write> next_feat: array<vec4<f16>>;
@group(0) @binding(8) var<storage, read_write> out_hdr: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> out_delta: array<vec4<f32>>;

const OFF_TG_W_V4: u32 = 5328u;
const OFF_TG_B_SCALAR: u32 = 22464u;
const OFF_HEAD_W_V4: u32 = 5620u;
const OFF_HEAD_B_SCALAR: u32 = 22864u;
const LOG_RATIO_CLAMP: f32 = 0.69314718;
const F16_MAX: f32 = 65504.0;

fn w_scalar(idx: u32) -> f32 {
    return weights[idx >> 2u][idx & 3u];
}

fn c64_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn c64_sigmoid(x: f32) -> f32 {
    let xc = clamp(x, -15.0, 15.0);
    return 1.0 / (1.0 + exp(-xc));
}

fn c64_tanh(x: f32) -> f32 {
    let xc = clamp(x, -15.0, 15.0);
    let e = exp(-2.0 * abs(xc));
    let t = (1.0 - e) / (1.0 + e);
    return select(-t, t, xc >= 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_temporal_and_head(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let out_h = strip.rows.w;
    if (gid.x >= w || gid.y >= out_h) {
        return;
    }
    let gy = strip.rows.z + gid.y;
    let f_base = ((strip.offsets.x + gid.y) * w + gid.x) * 16u;
    let g_idx = gy * w + gid.x;

    let p0 = vec4<f32>(prev_feat[g_idx * 2u + 0u]);
    let p1 = vec4<f32>(prev_feat[g_idx * 2u + 1u]);

    var n_lo = vec4<f32>(0.0);
    var n_hi = vec4<f32>(0.0);
    for (var tc: u32 = 0u; tc < 8u; tc = tc + 1u) {
        let z_row = OFF_TG_W_V4 + tc * 18u;
        let c_row = OFF_TG_W_V4 + (8u + tc) * 18u;
        var z_acc = w_scalar(OFF_TG_B_SCALAR + tc) + dot(p0, weights[z_row + 16u]) + dot(p1, weights[z_row + 17u]);
        var c_acc = w_scalar(OFF_TG_B_SCALAR + 8u + tc) + dot(p0, weights[c_row + 16u]) + dot(p1, weights[c_row + 17u]);
        for (var ig: u32 = 0u; ig < 16u; ig = ig + 1u) {
            let fv = vec4<f32>(feat_a[f_base + ig]);
            z_acc = z_acc + dot(fv, weights[z_row + ig]);
            c_acc = c_acc + dot(fv, weights[c_row + ig]);
        }
        let z = c64_sigmoid(z_acc);
        var prev_v = 0.0;
        if (tc < 4u) {
            prev_v = p0[tc];
        } else {
            prev_v = p1[tc - 4u];
        }
        let nv = (1.0 - z) * prev_v + z * c64_tanh(c_acc);
        if (tc < 4u) {
            n_lo[tc] = nv;
        } else {
            n_hi[tc - 4u] = nv;
        }
    }
    next_feat[g_idx * 2u + 0u] = vec4<f16>(clamp(n_lo, vec4<f32>(-F16_MAX), vec4<f32>(F16_MAX)));
    next_feat[g_idx * 2u + 1u] = vec4<f16>(clamp(n_hi, vec4<f32>(-F16_MAX), vec4<f32>(F16_MAX)));

    var h0 = w_scalar(OFF_HEAD_B_SCALAR + 0u);
    var h1 = w_scalar(OFF_HEAD_B_SCALAR + 1u);
    var h2 = w_scalar(OFF_HEAD_B_SCALAR + 2u);
    var h3 = w_scalar(OFF_HEAD_B_SCALAR + 3u);
    var h4 = w_scalar(OFF_HEAD_B_SCALAR + 4u);
    var h5 = w_scalar(OFF_HEAD_B_SCALAR + 5u);
    for (var ig: u32 = 0u; ig < 16u; ig = ig + 1u) {
        let fv = vec4<f32>(feat_a[f_base + ig]);
        h0 = h0 + dot(fv, weights[OFF_HEAD_W_V4 + 0u * 16u + ig]);
        h1 = h1 + dot(fv, weights[OFF_HEAD_W_V4 + 1u * 16u + ig]);
        h2 = h2 + dot(fv, weights[OFF_HEAD_W_V4 + 2u * 16u + ig]);
        h3 = h3 + dot(fv, weights[OFF_HEAD_W_V4 + 3u * 16u + ig]);
        h4 = h4 + dot(fv, weights[OFF_HEAD_W_V4 + 4u * 16u + ig]);
        h5 = h5 + dot(fv, weights[OFF_HEAD_W_V4 + 5u * 16u + ig]);
    }

    let raw_lam = u.params.x;
    let lam_c = select(1.0, clamp(raw_lam, 0.0, 1.0), c64_is_finite(raw_lam));
    let m = vec2<f32>(masks[g_idx]);
    let tm = select(0.0, clamp(m.x, 0.0, 1.0), c64_is_finite(m.x));
    let lm = select(0.0, clamp(m.y, 0.0, 1.0), c64_is_finite(m.y));
    let eff_lam = lam_c * (1.0 - tm) * (1.0 - 0.85 * lm);

    let r_v = vec4<f32>(raw_hdr[g_idx]);
    let rc0 = select(0.0, max(r_v.x, 0.0), c64_is_finite(r_v.x));
    let rc1 = select(0.0, max(r_v.y, 0.0), c64_is_finite(r_v.y));
    let rc2 = select(0.0, max(r_v.z, 0.0), c64_is_finite(r_v.z));

    let lr0 = clamp(h3, -LOG_RATIO_CLAMP, LOG_RATIO_CLAMP);
    let lr1 = clamp(h4, -LOG_RATIO_CLAMP, LOG_RATIO_CLAMP);
    let lr2 = clamp(h5, -LOG_RATIO_CLAMP, LOG_RATIO_CLAMP);

    let o0 = clamp(0.8 * (exp(clamp(log(1.0 + rc0) + eff_lam * h0, 0.0, 11.0)) - 1.0) + 0.2 * (rc0 * exp(eff_lam * lr0)), 0.0, F16_MAX);
    let o1 = clamp(0.8 * (exp(clamp(log(1.0 + rc1) + eff_lam * h1, 0.0, 11.0)) - 1.0) + 0.2 * (rc1 * exp(eff_lam * lr1)), 0.0, F16_MAX);
    let o2 = clamp(0.8 * (exp(clamp(log(1.0 + rc2) + eff_lam * h2, 0.0, 11.0)) - 1.0) + 0.2 * (rc2 * exp(eff_lam * lr2)), 0.0, F16_MAX);

    out_hdr[g_idx] = vec4<f32>(o0, o1, o2, r_v.w);
    out_delta[g_idx] = vec4<f32>(h0, h1, h2, 0.0);
}
"#;

/// Unpack a slice of IEEE-754 binary16 scalars (e.g., from [`PixSomaFullC64GpuRunner::current_temporal_buffer`])
/// into `f32`.
pub fn unpack_f16_to_f32(packed: &[u16], out: &mut [f32]) {
    let n = packed.len().min(out.len());
    for i in 0..n {
        out[i] = f16_to_f32(packed[i]);
    }
}

/// Typed GPU synchronization and readback errors for [`PixSomaFullC64GpuRunner`] staging reads.
#[derive(Debug, Error)]
pub enum PixSomaFullC64GpuError {
    /// `device.poll(wgpu::PollType::wait_indefinitely())` returned an error.
    #[error("pixsoma_full_c64 device poll failed: {0}")]
    DevicePoll(#[from] wgpu::PollError),
    /// `BufferSlice::map_async` failed.
    #[error("pixsoma_full_c64 map_async failed: {0}")]
    MapAsync(#[from] wgpu::BufferAsyncError),
    /// The internal `map_async` completion channel closed before delivering a result.
    #[error("pixsoma_full_c64 map_async completion channel closed")]
    ChannelClosed,
    /// `BufferSlice::get_mapped_range` failed after mapping completed.
    #[error("pixsoma_full_c64 get_mapped_range failed: {0}")]
    MappedRange(#[from] wgpu::MapRangeError),
    /// Mapped buffer size did not match expected element count.
    #[error(
        "pixsoma_full_c64 readback buffer layout mismatch: expected {expected_bytes} B, got {actual_bytes} B"
    )]
    InvalidReadbackLayout {
        expected_bytes: usize,
        actual_bytes: usize,
    },
}

/// Complete a `map_async` read with a wgpu-30 Idle-safe unmap guard:
/// calls `unmap()` **only** when `recv_res` is `Ok(Ok(()))` (buffer is actually mapped),
/// skipping `unmap()` when `recv_res` is `Ok(Err(_))` or `Err(_)` (already `Idle` in wgpu 30).
fn complete_mapped_read<T, M>(
    poll_res: Result<wgpu::PollStatus, wgpu::PollError>,
    recv_res: Result<Result<(), wgpu::BufferAsyncError>, std::sync::mpsc::RecvError>,
    get_range: impl FnOnce() -> Result<M, wgpu::MapRangeError>,
    read_fn: impl FnOnce(&M) -> Result<T, PixSomaFullC64GpuError>,
    unmap: impl FnOnce(),
) -> Result<T, PixSomaFullC64GpuError> {
    if let Err(err) = poll_res {
        if matches!(recv_res, Ok(Ok(()))) {
            unmap();
        }
        return Err(PixSomaFullC64GpuError::DevicePoll(err));
    }
    match recv_res {
        Ok(Ok(())) => {}
        Ok(Err(err)) => return Err(PixSomaFullC64GpuError::MapAsync(err)),
        Err(_) => return Err(PixSomaFullC64GpuError::ChannelClosed),
    }
    let result = match get_range() {
        Ok(data) => read_fn(&data),
        Err(err) => Err(PixSomaFullC64GpuError::MappedRange(err)),
    };
    unmap();
    result
}

/// Alignment-safe `Pod` extraction from a raw byte slice.
fn read_pod_from_bytes<T: Pod>(
    bytes: &[u8],
    expected_len: usize,
) -> Result<Vec<T>, PixSomaFullC64GpuError> {
    let expected_bytes = expected_len
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(PixSomaFullC64GpuError::InvalidReadbackLayout {
            expected_bytes: usize::MAX,
            actual_bytes: bytes.len(),
        })?;
    if bytes.len() < expected_bytes {
        return Err(PixSomaFullC64GpuError::InvalidReadbackLayout {
            expected_bytes,
            actual_bytes: bytes.len(),
        });
    }
    let mut out = vec![T::zeroed(); expected_len];
    bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(&bytes[..expected_bytes]);
    Ok(out)
}

/// Map a `MAP_READ` staging buffer and copy `expected_len` elements of `T: Pod` with a
/// non-blocking poll-error drain, wgpu-30 Idle-safe unmap guard, and alignment-safe copy.
pub fn map_buffer_read_pod_checked<T: Pod>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    expected_len: usize,
) -> Result<Vec<T>, PixSomaFullC64GpuError> {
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
    complete_mapped_read(
        poll_res,
        recv_res,
        || slice.get_mapped_range(),
        |view| read_pod_from_bytes::<T>(&view, expected_len),
        || buffer.unmap(),
    )
}

/// Zero-readback GPU runner for the full-width `CT12-B` `PixSoma-Cine v2` (`c = 64, K = 3`) model.
///
/// Memory architecture:
/// - **Packed `f16` storage** (pure-`u32` IEEE-754 binary16 helpers, strict `Capabilities::empty()`,
///   zero `shader-f16` / `SHADER_FLOAT16_IN_FLOAT32` extension): `gbuf` `32 B/px`, `raw_hdr` `8 B/px`,
///   `masks` `4 B/px`, `temp_a/b` `16 B/px` each.
/// - **Strip-windowed `C = 64` ping-pong scratch** (`PIXSOMA_C64_STRIP_HEIGHT = 128`, halo `8 px`,
///   max strip height `144` rows): mathematically exact with zero seam drift while shrinking
///   `1920×1080` resident VRAM from **`1,392.28 MiB` (`704 B/px`)** to **`281.16 MiB` (`142.18 B/px`,
///   `4.95×` reduction)**.
/// - **High-occupancy zero-spill residual blocks** (`cs_dw_pw1`, `cs_dw_pw2_film`): zero private
///   arrays, zero `dw_buf` register spill, zero shared-memory halo recompute, `3/8` storage buffers.
/// - **Zero steady-state CPU heap allocations**: persistent bounded chunk scratch buffers
///   (`<= 704 KiB` CPU RAM at any resolution) power `upload_inputs` / `upload_temporal_state`, and
///   a static zero chunk powers `reset_temporal`.
/// - **Zero-readback external seam**: call [`Self::bind_external_inputs`] once on resize and
///   [`Self::encode_resident`] per frame.
#[derive(Debug)]
pub struct PixSomaFullC64GpuRunner {
    width: u32,
    height: u32,
    pixels: usize,
    strip_count: u32,
    lambda: f32,
    ping: bool,
    native_f16: bool,
    gbuf_layout: PixSomaFullC64GbufLayout,
    pack_uniforms: PixSomaC64PackExtUniforms,
    frame_index: u64,
    frame_u_buf: wgpu::Buffer,
    block_u_buf: wgpu::Buffer,
    strip_u_buf: wgpu::Buffer,
    pack_u_buf: wgpu::Buffer,
    weights_buf: wgpu::Buffer,
    gbuf_buf: wgpu::Buffer,
    raw_hdr_buf: wgpu::Buffer,
    masks_buf: wgpu::Buffer,
    feat_a_buf: wgpu::Buffer,
    feat_b_buf: wgpu::Buffer,
    temp_a_buf: wgpu::Buffer,
    temp_b_buf: wgpu::Buffer,
    out_hdr_buf: wgpu::Buffer,
    out_delta_buf: wgpu::Buffer,
    dummy_rgba_view: wgpu::TextureView,
    dummy_mask_view: wgpu::TextureView,
    pack_bgl: wgpu::BindGroupLayout,
    pack_bg: Option<wgpu::BindGroup>,
    pack_pipe: wgpu::ComputePipeline,
    stem_pipe: wgpu::ComputePipeline,
    dw_pw1_pipe: wgpu::ComputePipeline,
    dw_pw2_film_pipe: wgpu::ComputePipeline,
    temp_head_pipe: wgpu::ComputePipeline,
    stem_bg_a: wgpu::BindGroup,
    stem_bg_b: wgpu::BindGroup,
    block_bg_ab: wgpu::BindGroup,
    block_bg_ba: wgpu::BindGroup,
    temp_head_bg_a: wgpu::BindGroup,
    temp_head_bg_b: wgpu::BindGroup,
    // Persistent bounded CPU staging scratch (0 steady-state heap allocations).
    gbuf_scratch: Vec<u16>,
    hdr_scratch: Vec<u16>,
    masks_scratch: Vec<u16>,
    temp_scratch: Vec<u16>,
}

impl PixSomaFullC64GpuRunner {
    /// Exact resident GPU VRAM footprint estimate in bytes for `(width, height)`.
    #[must_use]
    pub fn estimate_resident_vram_bytes(width: u32, height: u32) -> u64 {
        let w = width.max(1) as u64;
        let h = height.max(1) as u64;
        let pixels = w.saturating_mul(h);
        let strip_count = h.div_ceil(PIXSOMA_C64_STRIP_HEIGHT as u64);
        let max_strip_h = h.min(PIXSOMA_C64_MAX_STRIP_H as u64);
        let strip_pixels = w.saturating_mul(max_strip_h);

        let fixed = std::mem::size_of::<PixSomaC64FrameUniforms>() as u64
            + UNIFORM_DYNAMIC_STRIDE * 2
            + strip_count * UNIFORM_DYNAMIC_STRIDE
            + std::mem::size_of::<PixSomaC64PackExtUniforms>() as u64
            + (PIXSOMA_C64_PARAM_COUNT * 4) as u64;
        let gbuf_bytes = pixels * 32; // 16 x f16
        let hdr_bytes = pixels * 8; // 4 x f16
        let masks_bytes = pixels * 4; // 2 x f16
        let feat_bytes = strip_pixels * 128; // 64 x f16 (strip-windowed)
        let temp_bytes = pixels * 16; // 8 x f16
        let out_bytes = pixels * 16; // vec4<f32>
        fixed
            + gbuf_bytes
            + hdr_bytes
            + masks_bytes
            + feat_bytes * 2
            + temp_bytes * 2
            + out_bytes * 2
    }

    /// Allocate resident buffers and compile compute pipelines, automatically opting into native
    /// `enable f16;` kernels when `device.features().contains(wgpu::Features::SHADER_F16)` and
    /// falling back cleanly to pure-`u32` `Capabilities::empty()` kernels otherwise.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        weights: &PixSomaFullC64Weights,
    ) -> Self {
        let prefer_f16 = device.features().contains(wgpu::Features::SHADER_F16);
        Self::new_with_f16_mode(device, queue, width, height, weights, prefer_f16)
    }

    /// Allocate resident buffers and explicitly select native `enable f16;` (`true`, guarded by
    /// `device.features().contains(wgpu::Features::SHADER_F16)`) vs pure-`u32` `Capabilities::empty()`
    /// (`false`) compute pipelines. Defaults to [`PixSomaFullC64GbufLayout::Ct12b`].
    #[must_use]
    pub fn new_with_f16_mode(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        weights: &PixSomaFullC64Weights,
        prefer_native_f16: bool,
    ) -> Self {
        Self::new_with_gbuf_layout(
            device,
            queue,
            width,
            height,
            weights,
            prefer_native_f16,
            PixSomaFullC64GbufLayout::Ct12b,
        )
    }

    /// Construct a runner configured with [`PixSomaFullC64GbufLayout::ct25_teacher_c64_zl_defaults`]
    /// for `CT25_TEACHER_C64_ZL` (`47,444 B`, `SHA-256 493064e8...`).
    #[must_use]
    pub fn new_ct25_teacher_c64_zl(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        weights: &PixSomaFullC64Weights,
    ) -> Self {
        let prefer_f16 = device.features().contains(wgpu::Features::SHADER_F16);
        Self::new_with_gbuf_layout(
            device,
            queue,
            width,
            height,
            weights,
            prefer_f16,
            PixSomaFullC64GbufLayout::ct25_teacher_c64_zl_defaults(),
        )
    }

    /// Allocate resident buffers with explicit `SHADER_F16` mode and [`PixSomaFullC64GbufLayout`].
    #[must_use]
    pub fn new_with_gbuf_layout(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        weights: &PixSomaFullC64Weights,
        prefer_native_f16: bool,
        gbuf_layout: PixSomaFullC64GbufLayout,
    ) -> Self {
        let native_f16 = prefer_native_f16 && device.features().contains(wgpu::Features::SHADER_F16);
        let w = width.max(1);
        let h = height.max(1);
        let pixels = (w as usize)
            .checked_mul(h as usize)
            .expect("pixsoma c64 dimensions overflow");
        let strip_count = h.div_ceil(PIXSOMA_C64_STRIP_HEIGHT);
        let max_strip_h = h.min(PIXSOMA_C64_MAX_STRIP_H);
        let strip_pixels = (w as usize)
            .checked_mul(max_strip_h as usize)
            .expect("pixsoma c64 strip dimensions overflow");

        let feat_bytes = (strip_pixels as u64)
            .checked_mul((PIXSOMA_C64_HIDDEN_CH * 2) as u64)
            .expect("pixsoma c64 feature buffer overflow");
        let gbuf_bytes = (pixels as u64)
            .checked_mul((PIXSOMA_C64_GBUFFER_CH * 2) as u64)
            .expect("pixsoma c64 gbuf buffer overflow");
        let temp_bytes = (pixels as u64)
            .checked_mul((PIXSOMA_C64_TEMPORAL_CH * 2) as u64)
            .expect("pixsoma c64 temporal buffer overflow");
        let hdr_f16_bytes = (pixels as u64)
            .checked_mul(8)
            .expect("pixsoma c64 raw_hdr buffer overflow");
        let masks_f16_bytes = (pixels as u64)
            .checked_mul(4)
            .expect("pixsoma c64 masks buffer overflow");
        let vec4_bytes = (pixels as u64)
            .checked_mul(16)
            .expect("pixsoma c64 vec4 buffer overflow");
        let weights_bytes = (PIXSOMA_C64_PARAM_COUNT * 4) as u64;

        let mk_buf = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let storage_io = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let storage_rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;

        let frame_u_buf = mk_buf(
            "pixsoma_c64_frame_u",
            std::mem::size_of::<PixSomaC64FrameUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let block_u_buf = mk_buf(
            "pixsoma_c64_block_u",
            UNIFORM_DYNAMIC_STRIDE * 2,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let strip_u_buf = mk_buf(
            "pixsoma_c64_strip_u",
            (strip_count as u64) * UNIFORM_DYNAMIC_STRIDE,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let pack_u_buf = mk_buf(
            "pixsoma_c64_pack_u",
            std::mem::size_of::<PixSomaC64PackExtUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let weights_buf = mk_buf(
            "pixsoma_c64_weights",
            weights_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let gbuf_buf = mk_buf("pixsoma_c64_gbuf_f16", gbuf_bytes, storage_io);
        let raw_hdr_buf = mk_buf("pixsoma_c64_raw_hdr_f16", hdr_f16_bytes, storage_io);
        let masks_buf = mk_buf("pixsoma_c64_masks_f16", masks_f16_bytes, storage_io);
        let feat_a_buf = mk_buf("pixsoma_c64_feat_a_f16", feat_bytes, wgpu::BufferUsages::STORAGE);
        let feat_b_buf = mk_buf("pixsoma_c64_feat_b_f16", feat_bytes, wgpu::BufferUsages::STORAGE);
        let temp_a_buf = mk_buf("pixsoma_c64_temp_a_f16", temp_bytes, storage_io);
        let temp_b_buf = mk_buf("pixsoma_c64_temp_b_f16", temp_bytes, storage_io);
        let out_hdr_buf = mk_buf("pixsoma_c64_out_hdr", vec4_bytes, storage_rw);
        let out_delta_buf = mk_buf("pixsoma_c64_out_delta", vec4_bytes, storage_rw);

        let dummy_rgba_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pixsoma_c64_dummy_rgba"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let dummy_mask_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pixsoma_c64_dummy_mask"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let zero_rgba = [0_u8; 8];
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &dummy_rgba_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &zero_rgba,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &dummy_mask_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0_u8],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(1), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        let dummy_rgba_view = dummy_rgba_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let dummy_mask_view = dummy_mask_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let frame_u = PixSomaC64FrameUniforms {
            dims: [w, h, 0, 0],
            params: [1.0, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&frame_u_buf, 0, bytemuck::bytes_of(&frame_u));

        let pre_u = PixSomaC64BlockUniforms {
            dw1_pw1: [
                OFF_PRE_DW1_WEIGHT as u32,
                OFF_PRE_DW1_BIAS as u32,
                (OFF_PRE_PW1_WEIGHT / 4) as u32,
                (OFF_PRE_PW1_BIAS / 4) as u32,
            ],
            dw2_pw2: [
                OFF_PRE_DW2_WEIGHT as u32,
                OFF_PRE_DW2_BIAS as u32,
                (OFF_PRE_PW2_WEIGHT / 4) as u32,
                (OFF_PRE_PW2_BIAS / 4) as u32,
            ],
            film: [OFF_PRE_FILM_WEIGHT as u32, OFF_PRE_FILM_BIAS as u32, 0, 0],
        };
        let organ_u = PixSomaC64BlockUniforms {
            dw1_pw1: [
                OFF_ORGAN_DW1_WEIGHT as u32,
                OFF_ORGAN_DW1_BIAS as u32,
                (OFF_ORGAN_PW1_WEIGHT / 4) as u32,
                (OFF_ORGAN_PW1_BIAS / 4) as u32,
            ],
            dw2_pw2: [
                OFF_ORGAN_DW2_WEIGHT as u32,
                OFF_ORGAN_DW2_BIAS as u32,
                (OFF_ORGAN_PW2_WEIGHT / 4) as u32,
                (OFF_ORGAN_PW2_BIAS / 4) as u32,
            ],
            film: [OFF_ORGAN_FILM_WEIGHT as u32, OFF_ORGAN_FILM_BIAS as u32, 0, 0],
        };
        queue.write_buffer(&block_u_buf, 0, bytemuck::bytes_of(&pre_u));
        queue.write_buffer(&block_u_buf, UNIFORM_DYNAMIC_STRIDE, bytemuck::bytes_of(&organ_u));

        for s in 0..strip_count {
            let out_y0 = s * PIXSOMA_C64_STRIP_HEIGHT;
            let out_y1 = (out_y0 + PIXSOMA_C64_STRIP_HEIGHT).min(h);
            let src_y0 = out_y0.saturating_sub(PIXSOMA_C64_RECEPTIVE_RADIUS);
            let src_y1 = (out_y1 + PIXSOMA_C64_RECEPTIVE_RADIUS).min(h);
            let su = PixSomaC64StripUniforms {
                rows: [src_y0, src_y1 - src_y0, out_y0, out_y1 - out_y0],
                offsets: [out_y0 - src_y0, 0, 0, 0],
            };
            queue.write_buffer(
                &strip_u_buf,
                (s as u64) * UNIFORM_DYNAMIC_STRIDE,
                bytemuck::bytes_of(&su),
            );
        }
        queue.write_buffer(&weights_buf, 0, bytemuck::cast_slice(weights.params_f32()));

        let u_entry = |binding: u32, dynamic: bool, min_bytes: Option<u64>| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: min_bytes.and_then(NonZeroU64::new),
            },
            count: None,
        };
        let s_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let mk_pipe = |label: &str, src: &str, entry: &str, bgl: &wgpu::BindGroupLayout| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let strip_u_sz = std::mem::size_of::<PixSomaC64StripUniforms>() as u64;
        let block_u_sz = std::mem::size_of::<PixSomaC64BlockUniforms>() as u64;

        let pack_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pixsoma_c64_pack_bgl"),
            entries: &[
                u_entry(0, false, None),
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
                tex_entry(4),
                tex_entry(5),
                tex_entry(6),
                s_entry(7, false),
                s_entry(8, false),
                s_entry(9, false),
            ],
        });
        let stem_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pixsoma_c64_stem_bgl"),
            entries: &[
                u_entry(0, false, None),
                u_entry(1, true, Some(strip_u_sz)),
                s_entry(2, true),
                s_entry(3, true),
                s_entry(4, true),
                s_entry(5, false),
            ],
        });
        let block_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pixsoma_c64_block_bgl"),
            entries: &[
                u_entry(0, false, None),
                u_entry(1, true, Some(block_u_sz)),
                u_entry(2, true, Some(strip_u_sz)),
                s_entry(3, true),
                s_entry(4, true),
                s_entry(5, false),
            ],
        });
        let temp_head_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pixsoma_c64_temp_head_bgl"),
            entries: &[
                u_entry(0, false, None),
                u_entry(1, true, Some(strip_u_sz)),
                s_entry(2, true),
                s_entry(3, true),
                s_entry(4, true),
                s_entry(5, true),
                s_entry(6, true),
                s_entry(7, false),
                s_entry(8, false),
                s_entry(9, false),
            ],
        });

        let pack_pipe = mk_pipe(
            "pixsoma_c64_pack_ext",
            WGSL_PIXSOMA_FULL_C64_PACK_EXTERNAL,
            "cs_pack_external",
            &pack_bgl,
        );
        let stem_src = if native_f16 {
            WGSL_PIXSOMA_FULL_C64_STEM_F16
        } else {
            WGSL_PIXSOMA_FULL_C64_STEM
        };
        let block_src = if native_f16 {
            WGSL_PIXSOMA_FULL_C64_BLOCK_F16
        } else {
            WGSL_PIXSOMA_FULL_C64_BLOCK
        };
        let temp_head_src = if native_f16 {
            WGSL_PIXSOMA_FULL_C64_TEMPORAL_HEAD_F16
        } else {
            WGSL_PIXSOMA_FULL_C64_TEMPORAL_HEAD
        };
        let stem_pipe = mk_pipe("pixsoma_c64_stem", stem_src, "cs_stem", &stem_bgl);
        let dw_pw1_pipe = mk_pipe(
            "pixsoma_c64_dw_pw1",
            block_src,
            "cs_dw_pw1",
            &block_bgl,
        );
        let dw_pw2_film_pipe = mk_pipe(
            "pixsoma_c64_dw_pw2_film",
            block_src,
            "cs_dw_pw2_film",
            &block_bgl,
        );
        let temp_head_pipe = mk_pipe(
            "pixsoma_c64_temp_head",
            temp_head_src,
            "cs_temporal_and_head",
            &temp_head_bgl,
        );

        let block_u_binding = wgpu::BufferBinding {
            buffer: &block_u_buf,
            offset: 0,
            size: NonZeroU64::new(block_u_sz),
        };
        let strip_u_binding = wgpu::BufferBinding {
            buffer: &strip_u_buf,
            offset: 0,
            size: NonZeroU64::new(strip_u_sz),
        };

        let mk_stem_bg = |label: &str, prev_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &stem_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: frame_u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Buffer(strip_u_binding.clone()) },
                    wgpu::BindGroupEntry { binding: 2, resource: weights_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: gbuf_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: prev_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: feat_a_buf.as_entire_binding() },
                ],
            })
        };
        let mk_block_bg = |label: &str, fin: &wgpu::Buffer, fout: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &block_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: frame_u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Buffer(block_u_binding.clone()) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(strip_u_binding.clone()) },
                    wgpu::BindGroupEntry { binding: 3, resource: weights_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: fin.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: fout.as_entire_binding() },
                ],
            })
        };
        let mk_temp_head_bg = |label: &str, prev_buf: &wgpu::Buffer, next_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &temp_head_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: frame_u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Buffer(strip_u_binding.clone()) },
                    wgpu::BindGroupEntry { binding: 2, resource: weights_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: feat_a_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: prev_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: raw_hdr_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: masks_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: next_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: out_hdr_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: out_delta_buf.as_entire_binding() },
                ],
            })
        };

        let stem_bg_a = mk_stem_bg("pixsoma_c64_stem_bg_a", &temp_a_buf);
        let stem_bg_b = mk_stem_bg("pixsoma_c64_stem_bg_b", &temp_b_buf);
        let block_bg_ab = mk_block_bg("pixsoma_c64_block_bg_ab", &feat_a_buf, &feat_b_buf);
        let block_bg_ba = mk_block_bg("pixsoma_c64_block_bg_ba", &feat_b_buf, &feat_a_buf);
        let temp_head_bg_a = mk_temp_head_bg("pixsoma_c64_th_bg_a", &temp_a_buf, &temp_b_buf);
        let temp_head_bg_b = mk_temp_head_bg("pixsoma_c64_th_bg_b", &temp_b_buf, &temp_a_buf);

        let chunk_px = pixels.min(UPLOAD_CHUNK_PIXELS);
        let mut runner = Self {
            width: w,
            height: h,
            pixels,
            strip_count,
            lambda: 1.0,
            ping: false,
            native_f16,
            gbuf_layout,
            pack_uniforms: PixSomaC64PackExtUniforms {
                dims_flags: [
                    w,
                    h,
                    if gbuf_layout == PixSomaFullC64GbufLayout::Ct25Raw {
                        16
                    } else {
                        0
                    },
                    0,
                ],
                depth_near_far: [0.1, 1000.0, 0.0, 0.0],
            },
            frame_index: 0,
            frame_u_buf,
            block_u_buf,
            strip_u_buf,
            pack_u_buf,
            weights_buf,
            gbuf_buf,
            raw_hdr_buf,
            masks_buf,
            feat_a_buf,
            feat_b_buf,
            temp_a_buf,
            temp_b_buf,
            out_hdr_buf,
            out_delta_buf,
            dummy_rgba_view,
            dummy_mask_view,
            pack_bgl,
            pack_bg: None,
            pack_pipe,
            stem_pipe,
            dw_pw1_pipe,
            dw_pw2_film_pipe,
            temp_head_pipe,
            stem_bg_a,
            stem_bg_b,
            block_bg_ab,
            block_bg_ba,
            temp_head_bg_a,
            temp_head_bg_b,
            gbuf_scratch: vec![0_u16; chunk_px * PIXSOMA_C64_GBUFFER_CH],
            hdr_scratch: vec![0_u16; chunk_px * 4],
            masks_scratch: vec![0_u16; chunk_px * 2],
            temp_scratch: vec![0_u16; chunk_px * PIXSOMA_C64_TEMPORAL_CH],
        };
        runner.reset_temporal(queue);
        runner
    }

    #[inline]
    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[inline]
    #[must_use]
    pub const fn frame_index(&self) -> u64 {
        self.frame_index
    }

    /// Returns `true` when this runner compiled and dispatches the native `enable f16;` kernels.
    #[inline]
    #[must_use]
    pub const fn uses_native_f16(&self) -> bool {
        self.native_f16
    }

    /// Active external G-buffer packing contract ([`PixSomaFullC64GbufLayout::Ct12b`] by default).
    #[inline]
    #[must_use]
    pub const fn gbuf_layout(&self) -> PixSomaFullC64GbufLayout {
        self.gbuf_layout
    }

    /// Switch the active external G-buffer packing contract and sync the packer uniform immediately.
    pub fn set_gbuf_layout(&mut self, queue: &wgpu::Queue, layout: PixSomaFullC64GbufLayout) {
        self.gbuf_layout = layout;
        if layout == PixSomaFullC64GbufLayout::Ct25Raw {
            self.pack_uniforms.dims_flags[2] |= 16;
        } else {
            self.pack_uniforms.dims_flags[2] &= !16;
        }
        queue.write_buffer(&self.pack_u_buf, 0, bytemuck::bytes_of(&self.pack_uniforms));
    }

    /// Returns `true` when external GPU-resident texture views are currently bound.
    #[inline]
    #[must_use]
    pub fn has_external_inputs(&self) -> bool {
        self.pack_bg.is_some()
    }

    /// Detach any previously bound external texture views.
    pub fn clear_external_inputs(&mut self) {
        self.pack_bg = None;
    }

    /// Bind external GPU-resident HDR, depth, motion, optional G-buffer, and optional UI mask
    /// views once on creation/resize so [`Self::encode_resident`] runs with zero CPU copies and
    /// zero steady-state allocations.
    pub fn bind_external_inputs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        inputs: PixSomaFullC64ExternalInputs<'_>,
    ) {
        let mut flags = 0_u32;
        if inputs.normal_view.is_some() {
            flags |= 1;
        }
        if inputs.albedo_rough_view.is_some() {
            flags |= 2;
        }
        if inputs.depth_is_ndc_01 {
            flags |= 4;
        }
        if inputs.locked_ui_mask_view.is_some() {
            flags |= 8;
        }
        if self.gbuf_layout == PixSomaFullC64GbufLayout::Ct25Raw {
            flags |= 16;
        }
        let near_m = if inputs.depth_near_far[0].is_finite() && inputs.depth_near_far[0] > 0.0 {
            inputs.depth_near_far[0]
        } else {
            0.1
        };
        let far_m = if inputs.depth_near_far[1].is_finite() && inputs.depth_near_far[1] > near_m {
            inputs.depth_near_far[1]
        } else {
            1000.0
        };
        let u = PixSomaC64PackExtUniforms {
            dims_flags: [self.width, self.height, flags, 0],
            depth_near_far: [near_m, far_m, 0.0, 0.0],
        };
        self.pack_uniforms = u;
        queue.write_buffer(&self.pack_u_buf, 0, bytemuck::bytes_of(&u));

        let normal_v = inputs.normal_view.unwrap_or(&self.dummy_rgba_view);
        let albedo_v = inputs.albedo_rough_view.unwrap_or(&self.dummy_rgba_view);
        let mask_v = inputs.locked_ui_mask_view.unwrap_or(&self.dummy_mask_view);
        self.pack_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pixsoma_c64_pack_ext_bg"),
            layout: &self.pack_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.pack_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(inputs.hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(inputs.depth_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(inputs.motion_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(normal_v) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(albedo_v) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(mask_v) },
                wgpu::BindGroupEntry { binding: 7, resource: self.gbuf_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: self.raw_hdr_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: self.masks_buf.as_entire_binding() },
            ],
        }));
    }

    /// Hot-swap validated `CT12-B` weights with zero allocations and zero bind-group rebuilds.
    pub fn set_weights(&self, queue: &wgpu::Queue, weights: &PixSomaFullC64Weights) {
        queue.write_buffer(&self.weights_buf, 0, bytemuck::cast_slice(weights.params_f32()));
    }

    /// Set adherence strength `lambda` (clamped `[0.0, 1.0]`).
    pub fn set_lambda(&mut self, queue: &wgpu::Queue, lambda: f32) {
        let clamped = if lambda.is_finite() {
            lambda.clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.lambda = clamped;
        let u = PixSomaC64FrameUniforms {
            dims: [self.width, self.height, 0, 0],
            params: [clamped, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.frame_u_buf, 0, bytemuck::bytes_of(&u));
    }

    /// Reset streaming temporal ping-pong buffers to zero (camera cut) with **zero heap allocations**.
    pub fn reset_temporal(&mut self, queue: &wgpu::Queue) {
        let total = self.temp_a_buf.size() as usize;
        let mut off = 0usize;
        while off < total {
            let len = (total - off).min(ZERO_CLEAR_CHUNK.len());
            queue.write_buffer(&self.temp_a_buf, off as u64, &ZERO_CLEAR_CHUNK[..len]);
            queue.write_buffer(&self.temp_b_buf, off as u64, &ZERO_CLEAR_CHUNK[..len]);
            off += len;
        }
        self.ping = false;
        self.frame_index = 0;
    }

    /// Upload an initial 8-channel temporal state into the currently active ping-pong buffer
    /// using persistent bounded CPU scratch (**zero steady-state heap allocations**).
    pub fn upload_temporal_state(&mut self, queue: &wgpu::Queue, prev_feat: &[f32]) {
        let need = self.pixels * PIXSOMA_C64_TEMPORAL_CH;
        assert!(prev_feat.len() >= need);
        let dst_buf = if self.ping {
            &self.temp_b_buf
        } else {
            &self.temp_a_buf
        };
        let chunk_px = self.temp_scratch.len() / PIXSOMA_C64_TEMPORAL_CH;
        let mut p0 = 0usize;
        while p0 < self.pixels {
            let n = (self.pixels - p0).min(chunk_px);
            let s0 = p0 * PIXSOMA_C64_TEMPORAL_CH;
            let len = n * PIXSOMA_C64_TEMPORAL_CH;
            for i in 0..len {
                let v = prev_feat[s0 + i];
                let clean = if v.is_finite() {
                    v.clamp(-PIXSOMA_C64_F16_MAX_FINITE, PIXSOMA_C64_F16_MAX_FINITE)
                } else {
                    0.0
                };
                self.temp_scratch[i] = f32_to_f16(clean);
            }
            queue.write_buffer(
                dst_buf,
                (s0 * 2) as u64,
                bytemuck::cast_slice(&self.temp_scratch[..len]),
            );
            p0 += n;
        }
    }

    /// Upload G-buffer features, linear HDR, and optional `[text_mask, landmark_mask]` packed as
    /// IEEE-754 binary16 via persistent bounded CPU scratch (**zero steady-state heap allocations**).
    pub fn upload_inputs(
        &mut self,
        queue: &wgpu::Queue,
        gbuf_feat: &[f32],
        raw_hdr: &[[f32; 3]],
        text_mask: Option<&[f32]>,
        landmark_mask: Option<&[f32]>,
    ) {
        assert!(gbuf_feat.len() >= self.pixels * PIXSOMA_C64_GBUFFER_CH);
        assert!(raw_hdr.len() >= self.pixels);
        if let Some(m) = text_mask {
            assert!(m.len() >= self.pixels);
        }
        if let Some(m) = landmark_mask {
            assert!(m.len() >= self.pixels);
        }

        let chunk_px = self.hdr_scratch.len() / 4;
        let pack_f16 = |v: f32| -> u16 {
            let c = if v.is_finite() {
                v.clamp(-PIXSOMA_C64_F16_MAX_FINITE, PIXSOMA_C64_F16_MAX_FINITE)
            } else {
                0.0
            };
            f32_to_f16(c)
        };

        let mut p0 = 0usize;
        while p0 < self.pixels {
            let n = (self.pixels - p0).min(chunk_px);
            let g_off = p0 * PIXSOMA_C64_GBUFFER_CH;
            let g_len = n * PIXSOMA_C64_GBUFFER_CH;
            for i in 0..g_len {
                self.gbuf_scratch[i] = pack_f16(gbuf_feat[g_off + i]);
            }
            queue.write_buffer(
                &self.gbuf_buf,
                (g_off * 2) as u64,
                bytemuck::cast_slice(&self.gbuf_scratch[..g_len]),
            );

            for i in 0..n {
                let rgb = raw_hdr[p0 + i];
                let hbase = i * 4;
                self.hdr_scratch[hbase] = pack_f16(rgb[0]);
                self.hdr_scratch[hbase + 1] = pack_f16(rgb[1]);
                self.hdr_scratch[hbase + 2] = pack_f16(rgb[2]);
                self.hdr_scratch[hbase + 3] = f32_to_f16(1.0);
                let tm = text_mask.map_or(0.0, |m| m[p0 + i]);
                let lm = landmark_mask.map_or(0.0, |m| m[p0 + i]);
                self.masks_scratch[i * 2] = pack_f16(tm);
                self.masks_scratch[i * 2 + 1] = pack_f16(lm);
            }
            queue.write_buffer(
                &self.raw_hdr_buf,
                (p0 * 8) as u64,
                bytemuck::cast_slice(&self.hdr_scratch[..n * 4]),
            );
            queue.write_buffer(
                &self.masks_buf,
                (p0 * 4) as u64,
                bytemuck::cast_slice(&self.masks_scratch[..n * 2]),
            );
            p0 += n;
        }
    }

    /// Resident output HDR buffer (`vec4<f32>` per pixel, `.rgb` linear HDR, `.a` preserved).
    #[inline]
    #[must_use]
    pub fn output_hdr_buffer(&self) -> &wgpu::Buffer {
        &self.out_hdr_buf
    }

    /// Resident log-domain delta buffer (`vec4<f32>` per pixel).
    #[inline]
    #[must_use]
    pub fn output_delta_buffer(&self) -> &wgpu::Buffer {
        &self.out_delta_buf
    }

    /// Resident active temporal feature buffer (written by the most recent [`Self::encode_pass`],
    /// packed as `8 × f16` (`vec4<u32>`, `16 B/px`) — decode on CPU via [`unpack_f16_to_f32`]).
    #[inline]
    #[must_use]
    pub fn current_temporal_buffer(&self) -> &wgpu::Buffer {
        if self.ping {
            &self.temp_b_buf
        } else {
            &self.temp_a_buf
        }
    }

    /// Total GPU VRAM allocated by this runner in bytes.
    #[must_use]
    pub fn resident_vram_bytes(&self) -> u64 {
        self.frame_u_buf.size()
            + self.block_u_buf.size()
            + self.strip_u_buf.size()
            + self.pack_u_buf.size()
            + self.weights_buf.size()
            + self.gbuf_buf.size()
            + self.raw_hdr_buf.size()
            + self.masks_buf.size()
            + self.feat_a_buf.size()
            + self.feat_b_buf.size()
            + self.temp_a_buf.size()
            + self.temp_b_buf.size()
            + self.out_hdr_buf.size()
            + self.out_delta_buf.size()
    }

    /// Exact resident GPU VRAM bytes per pixel for this runner instance.
    #[inline]
    #[must_use]
    pub fn bytes_per_pixel(&self) -> f64 {
        self.resident_vram_bytes() as f64 / self.pixels as f64
    }

    /// Encode optional external-surface GPU packing (if [`Self::bind_external_inputs`] was called)
    /// followed by all strip-windowed `CT12-B` compute dispatches into `encoder` with zero staging
    /// copies, zero CPU readbacks, and zero steady-state allocations.
    pub fn encode_resident(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(pack_bg) = self.pack_bg.as_ref() {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pixsoma_c64_pack_ext_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pack_pipe);
            pass.set_bind_group(0, pack_bg, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }
        self.encode_pass(encoder);
    }

    /// Encode strip-windowed `stem`, `pre_block`, `3× organ.0` (fused shared-memory residual
    /// blocks), and `temporal_and_head` dispatches into one `wgpu::ComputePass` with zero
    /// allocations and zero CPU readbacks.
    pub fn encode_pass(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let wg_x = self.width.div_ceil(8);
        let (stem_bg, th_bg) = if self.ping {
            (&self.stem_bg_b, &self.temp_head_bg_b)
        } else {
            (&self.stem_bg_a, &self.temp_head_bg_a)
        };
        let pre_off = 0_u32;
        let org_off = UNIFORM_DYNAMIC_STRIDE as u32;

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("pixsoma_c64_pass"),
            timestamp_writes: None,
        });
        for s in 0..self.strip_count {
            let out_y0 = s * PIXSOMA_C64_STRIP_HEIGHT;
            let out_y1 = (out_y0 + PIXSOMA_C64_STRIP_HEIGHT).min(self.height);
            let src_y0 = out_y0.saturating_sub(PIXSOMA_C64_RECEPTIVE_RADIUS);
            let src_y1 = (out_y1 + PIXSOMA_C64_RECEPTIVE_RADIUS).min(self.height);
            let strip_h = src_y1 - src_y0;
            let out_h = out_y1 - out_y0;
            let wg_y_strip = strip_h.div_ceil(8);
            let wg_y_out = out_h.div_ceil(8);
            let strip_off = (s as u64 * UNIFORM_DYNAMIC_STRIDE) as u32;

            pass.set_pipeline(&self.stem_pipe);
            pass.set_bind_group(0, stem_bg, &[strip_off]);
            pass.dispatch_workgroups(wg_x, wg_y_strip, 1);

            for blk_off in [pre_off, org_off, org_off, org_off] {
                pass.set_pipeline(&self.dw_pw1_pipe);
                pass.set_bind_group(0, &self.block_bg_ab, &[blk_off, strip_off]);
                pass.dispatch_workgroups(wg_x, wg_y_strip, 1);

                pass.set_pipeline(&self.dw_pw2_film_pipe);
                pass.set_bind_group(0, &self.block_bg_ba, &[blk_off, strip_off]);
                pass.dispatch_workgroups(wg_x, wg_y_strip, 1);
            }

            pass.set_pipeline(&self.temp_head_pipe);
            pass.set_bind_group(0, th_bg, &[strip_off]);
            pass.dispatch_workgroups(wg_x, wg_y_out, 1);
        }
        drop(pass);

        self.ping = !self.ping;
        self.frame_index = self.frame_index.wrapping_add(1);
    }
}

#[cfg(test)]
pub(super) fn sha256_hex(msg: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut padded = msg.to_vec();
    let bit_len = (msg.len() as u64) * 8;
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.chunks_exact(64) {
        let mut w = [0_u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    format!(
        "{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}",
        h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WgpuRenderDevice;

    #[test]
    fn pixsoma_full_c64_wgsl_passes_strict_naga_validation() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        for (label, src) in [
            ("cs_pack_external", WGSL_PIXSOMA_FULL_C64_PACK_EXTERNAL),
            ("cs_stem", WGSL_PIXSOMA_FULL_C64_STEM),
            ("cs_block", WGSL_PIXSOMA_FULL_C64_BLOCK),
            ("cs_temporal_and_head", WGSL_PIXSOMA_FULL_C64_TEMPORAL_HEAD),
        ] {
            let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|err| {
                panic!("[{label}] Naga parse failed:\n{}", err.emit_to_string(src))
            });
            Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|err| panic!("[{label}] Naga validation failed: {err:?}"));
        }
    }

    #[test]
    fn pixsoma_full_c64_weights_roundtrip_and_strict_guards() {
        struct TempFileGuard(std::path::PathBuf);
        impl Drop for TempFileGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let base = PixSomaFullC64Weights::deterministic_test_baseline();
        let bytes = base.to_bytes();
        assert_eq!(bytes.len(), PIXSOMA_C64_TOTAL_BYTES);
        let decoded = PixSomaFullC64Weights::from_bytes(&bytes).expect("roundtrip must pass");
        assert_eq!(decoded, base);
        assert_eq!(decoded.to_bytes(), bytes);
        assert_eq!(decoded.tensor_slice(0).map(<[f32]>::len), Some(1_536));
        assert_eq!(decoded.tensor_slice(31).map(<[f32]>::len), Some(2));
        assert!(decoded.tensor_slice(32).is_none());

        // Reject wrong lengths, bad magic, version, flags, param count, NaN, Inf, all-zero.
        assert!(matches!(
            PixSomaFullC64Weights::from_bytes(&bytes[..64]),
            Err(PixSomaFullC64WeightsError::ByteLengthMismatch { .. })
        ));
        let mut bad_magic = bytes.clone();
        bad_magic[0..4].copy_from_slice(b"NOPE");
        assert_eq!(
            PixSomaFullC64Weights::from_bytes(&bad_magic),
            Err(PixSomaFullC64WeightsError::BadMagic(*b"NOPE"))
        );
        let mut bad_ver = bytes.clone();
        bad_ver[4..8].copy_from_slice(&3_u32.to_le_bytes());
        assert_eq!(
            PixSomaFullC64Weights::from_bytes(&bad_ver),
            Err(PixSomaFullC64WeightsError::UnsupportedVersion(3))
        );
        let mut bad_flags = bytes.clone();
        bad_flags[8..12].copy_from_slice(&0_u32.to_le_bytes());
        assert_eq!(
            PixSomaFullC64Weights::from_bytes(&bad_flags),
            Err(PixSomaFullC64WeightsError::UnsupportedFlags(0))
        );
        let mut bad_nan = bytes.clone();
        let payload_off = PIXSOMA_C64_HEADER_BYTES + PIXSOMA_C64_DIR_BYTES;
        bad_nan[payload_off..payload_off + 2].copy_from_slice(&0x7E00_u16.to_le_bytes());
        assert_eq!(
            PixSomaFullC64Weights::from_bytes(&bad_nan),
            Err(PixSomaFullC64WeightsError::NonFiniteScalar { index: 0 })
        );
        let mut bad_inf = bytes.clone();
        bad_inf[payload_off + 2..payload_off + 4].copy_from_slice(&0x7C00_u16.to_le_bytes());
        assert_eq!(
            PixSomaFullC64Weights::from_bytes(&bad_inf),
            Err(PixSomaFullC64WeightsError::NonFiniteScalar { index: 1 })
        );
        let mut all_zero = bytes.clone();
        all_zero[payload_off..].fill(0);
        assert_eq!(
            PixSomaFullC64Weights::from_bytes(&all_zero),
            Err(PixSomaFullC64WeightsError::AllZeroPayload)
        );
        // Valid f16 subnormal (0x002F ~= 2.8e-6) must decode cleanly to normal f32.
        let mut with_f16_sub = bytes.clone();
        with_f16_sub[payload_off..payload_off + 2].copy_from_slice(&0x002F_u16.to_le_bytes());
        let sub_dec =
            PixSomaFullC64Weights::from_bytes(&with_f16_sub).expect("f16 subnormal must be valid");
        assert!(sub_dec.params_f32()[0].is_normal());

        // Bounded file read check.
        let pid = std::process::id();
        let valid_path = std::env::temp_dir().join(format!("fp_pixsoma_c64_valid_{pid}.bin"));
        let over_path = std::env::temp_dir().join(format!("fp_pixsoma_c64_over_{pid}.bin"));
        let _g1 = TempFileGuard(valid_path.clone());
        let _g2 = TempFileGuard(over_path.clone());
        std::fs::write(&valid_path, &bytes).expect("write temp c64 weights");
        let mut over = bytes.clone();
        over.push(0);
        std::fs::write(&over_path, &over).expect("write oversize c64 weights");
        assert_eq!(
            PixSomaFullC64Weights::load_file(&valid_path).expect("load_file valid"),
            base
        );
        assert!(matches!(
            PixSomaFullC64Weights::load_file(&over_path),
            Err(PixSomaFullC64WeightsError::ByteLengthMismatch { actual: 47_445, .. })
        ));
    }

    #[test]
    fn pixsoma_full_c64_cpu_vs_gpu_parity_and_local_ct12_b_artifact() {
        let w = 4usize;
        let h = 4usize;
        let pixels = w * h;
        let mut gbuf = vec![0.0_f32; pixels * PIXSOMA_C64_GBUFFER_CH];
        let mut prev = vec![0.0_f32; pixels * PIXSOMA_C64_TEMPORAL_CH];
        let mut hdr = vec![[0.0_f32; 3]; pixels];
        let mut text_mask = vec![0.0_f32; pixels];
        let mut landmark_mask = vec![0.0_f32; pixels];
        for p in 0..pixels {
            for c in 0..PIXSOMA_C64_GBUFFER_CH {
                gbuf[p * PIXSOMA_C64_GBUFFER_CH + c] = ((p * 7 + c * 3) as f32 * 0.031).sin() * 0.4;
            }
            for c in 0..PIXSOMA_C64_TEMPORAL_CH {
                prev[p * PIXSOMA_C64_TEMPORAL_CH + c] = ((p + c * 5) as f32 * 0.07).cos() * 0.15;
            }
            hdr[p] = [0.2 + p as f32 * 0.04, 0.35 + (p % 4) as f32 * 0.06, 0.5];
            if p == 0 {
                text_mask[p] = 1.0;
            }
            if p == 5 {
                landmark_mask[p] = 1.0;
            }
        }

        // Optional local CT12-B checkpoint verification (zero hardcoded user paths; skipped on CI).
        let local_artifact = std::env::var_os("FP_PIXSOMA_C64_ARTIFACT")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|home| {
                    std::path::PathBuf::from(home)
                        .join("Projects/_artifacts/foreplay/pixsoma-ct12/full_c64/pixsoma_weights_fp16.bin")
                })
            });
        let weights = if let Some(ref artifact_path) = local_artifact
            && artifact_path.exists()
        {
            let raw = std::fs::read(artifact_path).expect("read CT12-B checkpoint");
            assert_eq!(raw.len(), PIXSOMA_C64_TOTAL_BYTES);
            assert_eq!(sha256_hex(&raw), PIXSOMA_C64_CT12_B_SHA256);
            let loaded = PixSomaFullC64Weights::load_file(artifact_path)
                .expect("decode CT12-B pixsoma_weights_fp16.bin");
            assert_eq!(
                loaded.to_bytes(),
                raw,
                "PXSM v2 round-trip must be bit-exact"
            );
            loaded
        } else {
            PixSomaFullC64Weights::deterministic_test_baseline()
        };

        let cpu_out = eval_pixsoma_full_c64_cpu(
            &weights,
            w,
            h,
            &gbuf,
            &hdr,
            &prev,
            Some(&text_mask),
            Some(&landmark_mask),
            1.0,
        );
        // Text-locked pixel p=0 must match raw HDR exactly.
        for ch in 0..3 {
            assert!((cpu_out.pred_hdr[0][ch] - hdr[0][ch]).abs() < 1e-6);
            assert!(cpu_out.pred_hdr[1][ch].is_finite());
        }

        let dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (dev.device(), dev.queue()) else {
            eprintln!("SKIP GPU parity: {}", dev.adapter_summary());
            return;
        };
        if !dev.is_hardware_accelerated() {
            return;
        }

        let mut runner = PixSomaFullC64GpuRunner::new(device, queue, w as u32, h as u32, &weights);
        runner.upload_temporal_state(queue, &prev);
        runner.upload_inputs(queue, &gbuf, &hdr, Some(&text_mask), Some(&landmark_mask));

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pixsoma_c64_test_enc"),
        });
        runner.encode_pass(&mut enc);

        let rb_hdr = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pixsoma_c64_rb_hdr"),
            size: runner.output_hdr_buffer().size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rb_delta = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pixsoma_c64_rb_delta"),
            size: runner.output_delta_buffer().size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rb_temp = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pixsoma_c64_rb_temp"),
            size: runner.current_temporal_buffer().size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(runner.output_hdr_buffer(), 0, &rb_hdr, 0, rb_hdr.size());
        enc.copy_buffer_to_buffer(runner.output_delta_buffer(), 0, &rb_delta, 0, rb_delta.size());
        enc.copy_buffer_to_buffer(runner.current_temporal_buffer(), 0, &rb_temp, 0, rb_temp.size());
        queue.submit(Some(enc.finish()));

        let gpu_hdr = map_buffer_read_pod_checked::<f32>(device, &rb_hdr, pixels * 4)
            .expect("readback rb_hdr");
        let gpu_delta = map_buffer_read_pod_checked::<f32>(device, &rb_delta, pixels * 4)
            .expect("readback rb_delta");
        let gpu_temp_u16 = map_buffer_read_pod_checked::<u16>(
            device,
            &rb_temp,
            pixels * PIXSOMA_C64_TEMPORAL_CH,
        )
        .expect("readback rb_temp");
        let mut gpu_temp = vec![0.0_f32; pixels * PIXSOMA_C64_TEMPORAL_CH];
        unpack_f16_to_f32(&gpu_temp_u16, &mut gpu_temp);

        let mut max_hdr_err = 0.0_f32;
        let mut max_delta_err = 0.0_f32;
        let mut max_temp_err = 0.0_f32;
        for p in 0..pixels {
            for ch in 0..3 {
                assert!(gpu_hdr[p * 4 + ch].is_finite());
                assert!(gpu_delta[p * 4 + ch].is_finite());
                max_hdr_err = max_hdr_err.max((gpu_hdr[p * 4 + ch] - cpu_out.pred_hdr[p][ch]).abs());
                max_delta_err =
                    max_delta_err.max((gpu_delta[p * 4 + ch] - cpu_out.delta_log[p][ch]).abs());
            }
            for tc in 0..PIXSOMA_C64_TEMPORAL_CH {
                let gi = p * PIXSOMA_C64_TEMPORAL_CH + tc;
                assert!(gpu_temp[gi].is_finite());
                max_temp_err = max_temp_err.max((gpu_temp[gi] - cpu_out.next_feat[gi]).abs());
            }
        }
        eprintln!(
            "CT12-B f16-packed CPU vs GPU parity: max_hdr_err={max_hdr_err:.6}, max_delta_err={max_delta_err:.6}, max_temp_err={max_temp_err:.6}"
        );
        // Tight IEEE-754 binary16 intermediate feature tolerance (< 5e-3 in linear HDR, >46 dB PSNR).
        assert!(
            max_hdr_err < 5e-3,
            "CPU vs GPU HDR mismatch: max_hdr_err={max_hdr_err}"
        );
        assert!(
            max_delta_err < 5e-3,
            "CPU vs GPU delta mismatch: max_delta_err={max_delta_err}"
        );
        assert!(
            max_temp_err < 5e-3,
            "CPU vs GPU temporal mismatch: max_temp_err={max_temp_err}"
        );
        // Text-locked pixel p=0 must match raw HDR within f16 input quantization.
        for ch in 0..3 {
            assert!((gpu_hdr[ch] - hdr[0][ch]).abs() < 1e-3);
        }
        assert_eq!(runner.frame_index(), 1);
        runner.reset_temporal(queue);
        assert_eq!(runner.frame_index(), 0);
    }

    #[test]
    fn pixsoma_full_c64_strip_seam_exact_parity_and_zero_readback_resident() {
        let dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (dev.device(), dev.queue()) else {
            eprintln!("SKIP GPU strip/resident test: {}", dev.adapter_summary());
            return;
        };
        if !dev.is_hardware_accelerated() {
            return;
        }
        // Height 145 forces 2 strips across the 128-row boundary (tests exact 8-px halo seam).
        let (w, h) = (16usize, 145usize);
        let pixels = w * h;
        let weights = PixSomaFullC64Weights::deterministic_test_baseline();

        let mut gbuf = vec![0.0_f32; pixels * PIXSOMA_C64_GBUFFER_CH];
        let mut prev = vec![0.0_f32; pixels * PIXSOMA_C64_TEMPORAL_CH];
        let mut hdr = vec![[0.0_f32; 3]; pixels];
        let mut text_mask = vec![0.0_f32; pixels];
        for y in 0..h {
            for x in 0..w {
                let p = y * w + x;
                for c in 0..PIXSOMA_C64_GBUFFER_CH {
                    gbuf[p * PIXSOMA_C64_GBUFFER_CH + c] =
                        ((x * 5 + y * 3 + c * 7) as f32 * 0.041).sin() * 0.35;
                }
                for c in 0..PIXSOMA_C64_TEMPORAL_CH {
                    prev[p * PIXSOMA_C64_TEMPORAL_CH + c] =
                        ((x * 2 + y + c * 5) as f32 * 0.05).cos() * 0.12;
                }
                hdr[p] = [
                    0.15 + (x as f32) * 0.03,
                    0.25 + ((y % 17) as f32) * 0.04,
                    0.45,
                ];
                if y == 128 && x == 4 {
                    text_mask[p] = 1.0;
                }
            }
        }
        let cpu_out = eval_pixsoma_full_c64_cpu(
            &weights,
            w,
            h,
            &gbuf,
            &hdr,
            &prev,
            Some(&text_mask),
            None,
            1.0,
        );

        let mut runner = PixSomaFullC64GpuRunner::new(device, queue, w as u32, h as u32, &weights);
        runner.upload_temporal_state(queue, &prev);
        runner.upload_inputs(queue, &gbuf, &hdr, Some(&text_mask), None);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        runner.encode_pass(&mut enc);
        let rb_hdr = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pixsoma_c64_seam_rb"),
            size: runner.output_hdr_buffer().size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(runner.output_hdr_buffer(), 0, &rb_hdr, 0, rb_hdr.size());
        queue.submit(Some(enc.finish()));
        let read_f32 = |buf: &wgpu::Buffer| -> Vec<f32> {
            let expected_len = (buf.size() as usize) / std::mem::size_of::<f32>();
            map_buffer_read_pod_checked::<f32>(device, buf, expected_len)
                .expect("readback seam rb_hdr")
        };
        let gpu_hdr = read_f32(&rb_hdr);
        let mut max_seam_err = 0.0_f32;
        let mut max_all_err = 0.0_f32;
        for y in 0..h {
            for x in 0..w {
                let p = y * w + x;
                for ch in 0..3 {
                    let v = gpu_hdr[p * 4 + ch];
                    assert!(v.is_finite(), "non-finite at ({x},{y}) ch={ch}");
                    let err = (v - cpu_out.pred_hdr[p][ch]).abs();
                    max_all_err = max_all_err.max(err);
                    if (120..=136).contains(&y) {
                        max_seam_err = max_seam_err.max(err);
                    }
                }
            }
        }
        eprintln!(
            "Strip seam test (16x145): max_all_err={max_all_err:.6}, max_seam_err={max_seam_err:.6}"
        );
        assert!(max_all_err < 5e-3, "strip parity err={max_all_err}");
        assert!(max_seam_err < 5e-3, "strip seam err={max_seam_err}");
        // Locked text pixel right on strip boundary y=128, x=4.
        let lp = 128 * w + 4;
        for ch in 0..3 {
            assert!((gpu_hdr[lp * 4 + ch] - hdr[lp][ch]).abs() < 1e-3);
        }

        // Exercise zero-readback external texture seam with None optional views (verifies no 1x1 dummy OOB).
        let mk_tex = |label: &str, fmt: wgpu::TextureFormat, bpp: u32, data: &[u8]| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: fmt,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w as u32 * bpp),
                    rows_per_image: Some(h as u32),
                },
                wgpu::Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 },
            );
            tex.create_view(&wgpu::TextureViewDescriptor::default())
        };
        let mut hdr_f16 = Vec::with_capacity(pixels * 4);
        let mut mot_f16 = Vec::with_capacity(pixels * 4);
        let mut depth_f32 = Vec::with_capacity(pixels);
        let mut mask_u8 = vec![0_u8; pixels];
        for p in 0..pixels {
            hdr_f16.extend_from_slice(&[
                f32_to_f16(hdr[p][0]),
                f32_to_f16(hdr[p][1]),
                f32_to_f16(hdr[p][2]),
                f32_to_f16(0.75),
            ]);
            mot_f16.extend_from_slice(&[f32_to_f16(0.01), f32_to_f16(-0.02), 0, 0]);
            depth_f32.push(2.5 + (p % 13) as f32 * 0.2);
        }
        mask_u8[128 * w + 4] = 255;

        let hdr_view = mk_tex("ext_hdr", wgpu::TextureFormat::Rgba16Float, 8, bytemuck::cast_slice(&hdr_f16));
        let depth_view = mk_tex("ext_depth", wgpu::TextureFormat::R32Float, 4, bytemuck::cast_slice(&depth_f32));
        let motion_view = mk_tex("ext_motion", wgpu::TextureFormat::Rgba16Float, 8, bytemuck::cast_slice(&mot_f16));
        let mask_view = mk_tex("ext_mask", wgpu::TextureFormat::R8Unorm, 1, &mask_u8);

        runner.reset_temporal(queue);
        runner.bind_external_inputs(
            device,
            queue,
            PixSomaFullC64ExternalInputs {
                hdr_view: &hdr_view,
                depth_view: &depth_view,
                motion_view: &motion_view,
                normal_view: None,
                albedo_rough_view: None,
                locked_ui_mask_view: Some(&mask_view),
                depth_is_ndc_01: false,
                depth_near_far: [0.1, 1000.0],
            },
        );
        assert!(runner.has_external_inputs());
        let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        runner.encode_resident(&mut enc2);
        enc2.copy_buffer_to_buffer(runner.output_hdr_buffer(), 0, &rb_hdr, 0, rb_hdr.size());
        queue.submit(Some(enc2.finish()));
        let res_hdr = read_f32(&rb_hdr);
        let mut non_finite = 0usize;
        for (i, &v) in res_hdr.iter().enumerate() {
            if !v.is_finite() {
                non_finite += 1;
                if non_finite <= 4 {
                    eprintln!("non-finite resident output at idx={i}: {v}");
                }
            }
        }
        assert_eq!(non_finite, 0, "encode_resident produced non-finite values");
        // Alpha preserved from hdr_view (.w = 0.75) and text-locked pixel preserved.
        assert!((res_hdr[lp * 4 + 3] - 0.75).abs() < 1e-3);
        for ch in 0..3 {
            assert!((res_hdr[lp * 4 + ch] - hdr[lp][ch]).abs() < 1e-3);
        }
        // Regression check: bind full scene G-buffer textures (normal/mat_flag, albedo/rough,
        // linear depth, HDR, UI mask) and verify `cs_pack_external` + `encode_resident` matches
        // `eval_pixsoma_full_c64_cpu` fed with the exact `--arch full` `_frame_to_tensors` layout:
        // [0..3]=log1p(0.85*hdr), [3..6]=log1p(0.15*hdr), [6..9]=albedo, [9..12]=normal,
        // [12]=clamp(depth_m*0.01,0,1), [13]=rough, [14]=0.0, [15]=mat_flag.
        let mut norm_f16 = Vec::with_capacity(pixels * 4);
        let mut alb_f16 = Vec::with_capacity(pixels * 4);
        let mut expected_gbuf = vec![0.0_f32; pixels * PIXSOMA_C64_GBUFFER_CH];
        for y in 0..h {
            for x in 0..w {
                let p = y * w + x;
                let nx = ((x as f32 / w as f32) - 0.5) * 0.8;
                let ny = ((y as f32 / h as f32) - 0.5) * 0.6;
                let nz = (1.0 - nx * nx - ny * ny).max(0.1).sqrt();
                let mat_flag = match (x + y) % 3 {
                    0 => 0.0_f32,
                    1 => 0.5_f32,
                    _ => 1.0_f32,
                };
                let ar = 0.25 + (x as f32 / w as f32) * 0.6;
                let ag = 0.35 + ((y % 11) as f32 / 11.0) * 0.45;
                let ab = 0.18 + ((p % 7) as f32 / 7.0) * 0.5;
                let rough = 0.12 + ((x * 3 + y) % 13) as f32 * 0.06;
                norm_f16.extend_from_slice(&[
                    f32_to_f16(nx),
                    f32_to_f16(ny),
                    f32_to_f16(nz),
                    f32_to_f16(mat_flag),
                ]);
                alb_f16.extend_from_slice(&[
                    f32_to_f16(ar),
                    f32_to_f16(ag),
                    f32_to_f16(ab),
                    f32_to_f16(rough),
                ]);
                let d_norm = (depth_f32[p] * 0.01).clamp(0.0, 1.0);
                let g = &mut expected_gbuf[p * PIXSOMA_C64_GBUFFER_CH..(p + 1) * PIXSOMA_C64_GBUFFER_CH];
                g[0] = (hdr[p][0] * 0.85).max(0.0).ln_1p();
                g[1] = (hdr[p][1] * 0.85).max(0.0).ln_1p();
                g[2] = (hdr[p][2] * 0.85).max(0.0).ln_1p();
                g[3] = (hdr[p][0] * 0.15).max(0.0).ln_1p();
                g[4] = (hdr[p][1] * 0.15).max(0.0).ln_1p();
                g[5] = (hdr[p][2] * 0.15).max(0.0).ln_1p();
                g[6] = ar;
                g[7] = ag;
                g[8] = ab;
                g[9] = nx;
                g[10] = ny;
                g[11] = nz;
                g[12] = d_norm;
                g[13] = rough;
                g[14] = 0.0;
                g[15] = mat_flag;
            }
        }
        let norm_view = mk_tex("ext_norm", wgpu::TextureFormat::Rgba16Float, 8, bytemuck::cast_slice(&norm_f16));
        let alb_view = mk_tex("ext_alb", wgpu::TextureFormat::Rgba16Float, 8, bytemuck::cast_slice(&alb_f16));
        let zero_prev = vec![0.0_f32; pixels * PIXSOMA_C64_TEMPORAL_CH];
        let ext_cpu = eval_pixsoma_full_c64_cpu(
            &weights,
            w,
            h,
            &expected_gbuf,
            &hdr,
            &zero_prev,
            Some(&text_mask),
            None,
            1.0,
        );
        runner.reset_temporal(queue);
        runner.bind_external_inputs(
            device,
            queue,
            PixSomaFullC64ExternalInputs {
                hdr_view: &hdr_view,
                depth_view: &depth_view,
                motion_view: &motion_view,
                normal_view: Some(&norm_view),
                albedo_rough_view: Some(&alb_view),
                locked_ui_mask_view: Some(&mask_view),
                depth_is_ndc_01: false,
                depth_near_far: [0.1, 1000.0],
            },
        );
        let mut enc3 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        runner.encode_resident(&mut enc3);
        enc3.copy_buffer_to_buffer(runner.output_hdr_buffer(), 0, &rb_hdr, 0, rb_hdr.size());
        queue.submit(Some(enc3.finish()));
        let res_scene = read_f32(&rb_hdr);
        let mut max_scene_err = 0.0_f32;
        let mut max_scene_delta_from_hdr = 0.0_f32;
        for p in 0..pixels {
            for ch in 0..3 {
                let v = res_scene[p * 4 + ch];
                assert!(v.is_finite(), "non-finite scene resident output at p={p} ch={ch}");
                max_scene_err = max_scene_err.max((v - ext_cpu.pred_hdr[p][ch]).abs());
                max_scene_delta_from_hdr = max_scene_delta_from_hdr.max((v - hdr[p][ch]).abs());
            }
        }
        eprintln!(
            "Resident full-layout CPU parity (16x145): max_scene_err={max_scene_err:.6}, max_delta_from_hdr={max_scene_delta_from_hdr:.6}"
        );
        assert!(
            max_scene_delta_from_hdr > 1e-3,
            "expected non-identity inference delta, got {max_scene_delta_from_hdr}"
        );
        assert!(
            max_scene_err < 5e-3,
            "cs_pack_external layout mismatch vs _frame_to_tensors full layout: max_scene_err={max_scene_err}"
        );
        // Detach check.
        runner.clear_external_inputs();
        assert!(!runner.has_external_inputs());
    }

    #[test]
    fn pixsoma_full_c64_vram_and_metal_latency_report() {
        let before_1080p_bytes = 704.0 * 1920.0 * 1080.0 + 92_096.0;
        let after_1080p_bytes = PixSomaFullC64GpuRunner::estimate_resident_vram_bytes(1920, 1080) as f64;
        let after_1080p_bpp = after_1080p_bytes / (1920.0 * 1080.0);
        let reduction = before_1080p_bytes / after_1080p_bytes;
        assert!(
            reduction >= 4.0,
            "expected >=4x 1080p VRAM reduction, got {reduction:.2}x ({after_1080p_bpp:.2} B/px)"
        );

        let dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (dev.device(), dev.queue()) else {
            println!(
                "1080p estimate: BEFORE={:.2} MiB (704.04 B/px) -> AFTER={:.2} MiB ({:.2} B/px, {:.2}x reduction)",
                before_1080p_bytes / (1024.0 * 1024.0),
                after_1080p_bytes / (1024.0 * 1024.0),
                after_1080p_bpp,
                reduction
            );
            return;
        };
        if !dev.is_hardware_accelerated() {
            return;
        }
        let (w, h) = (256u32, 256u32);
        let weights = PixSomaFullC64Weights::deterministic_test_baseline();
        let mut runner = PixSomaFullC64GpuRunner::new(device, queue, w, h, &weights);
        let gbuf = vec![0.1_f32; (w * h) as usize * PIXSOMA_C64_GBUFFER_CH];
        let hdr = vec![[0.5_f32, 0.4, 0.3]; (w * h) as usize];
        runner.upload_inputs(queue, &gbuf, &hdr, None, None);
        let vram = runner.resident_vram_bytes();
        let bpp = runner.bytes_per_pixel();
        for _ in 0..3 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            runner.encode_pass(&mut enc);
            queue.submit(Some(enc.finish()));
            let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        }
        let mut ms = Vec::with_capacity(11);
        for _ in 0..11 {
            let t0 = std::time::Instant::now();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            runner.encode_pass(&mut enc);
            queue.submit(Some(enc.finish()));
            let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(|a, b| a.total_cmp(b));
        let p50 = ms[5];
        println!(
            "AFTER 256x256: vram={vram} B ({bpp:.2} B/px), p50={p50:.3} ms, min={:.3} ms, max={:.3} ms | 1080p_est={:.2} MiB ({after_1080p_bpp:.2} B/px, {reduction:.2}x vs BEFORE 1392.28 MiB / 704.04 B/px)",
            ms[0],
            ms[10],
            after_1080p_bytes / (1024.0 * 1024.0)
        );
        if std::env::var("FP_ENFORCE_C64_GPU_BUDGET").as_deref() == Ok("1") {
            let budget_ms = 56.0_f64;
            assert!(
                p50 < budget_ms,
                "CT12-B 256x256 p50 {p50:.3} ms exceeded budget {budget_ms:.3} ms"
            );
        }
    }

    #[test]
    fn pixsoma_full_c64_native_f16_naga_and_fallback_validation() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        // Pure-u32 shaders must validate under strict Capabilities::empty().
        for (name, src) in [
            ("pack_ext", WGSL_PIXSOMA_FULL_C64_PACK_EXTERNAL),
            ("stem_u32", WGSL_PIXSOMA_FULL_C64_STEM),
            ("block_u32", WGSL_PIXSOMA_FULL_C64_BLOCK),
            ("temp_head_u32", WGSL_PIXSOMA_FULL_C64_TEMPORAL_HEAD),
        ] {
            let module = wgpu::naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("naga parse {name} failed: {}", e.emit_to_string(src)));
            let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("naga validate {name} under empty caps failed: {e:?}"));
        }

        // Native enable f16 shaders must validate under Capabilities::SHADER_FLOAT16
        // and be rejected under Capabilities::empty().
        for (name, src) in [
            ("stem_f16", WGSL_PIXSOMA_FULL_C64_STEM_F16),
            ("block_f16", WGSL_PIXSOMA_FULL_C64_BLOCK_F16),
            ("temp_head_f16", WGSL_PIXSOMA_FULL_C64_TEMPORAL_HEAD_F16),
        ] {
            let module = wgpu::naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("naga parse {name} failed: {}", e.emit_to_string(src)));
            let mut v_f16 = Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16);
            v_f16
                .validate(&module)
                .unwrap_or_else(|e| panic!("naga validate {name} under SHADER_FLOAT16 failed: {e:?}"));

            let mut v_empty = Validator::new(ValidationFlags::all(), Capabilities::empty());
            assert!(
                v_empty.validate(&module).is_err(),
                "{name} must require SHADER_FLOAT16 capability"
            );
        }

        // Verify safe fallback when SHADER_F16 is not enabled on the device.
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        if let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        })) {
            if let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("c64_no_f16_fallback_dev"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            })) {
                let weights = PixSomaFullC64Weights::deterministic_test_baseline();
                let r = PixSomaFullC64GpuRunner::new_with_f16_mode(&device, &queue, 16, 16, &weights, true);
                assert!(!r.uses_native_f16(), "must safely fall back to u32 path when device lacks SHADER_F16");
            }
        }
    }

    #[test]
    fn pixsoma_full_c64_native_f16_metal_parity_and_bench() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        })) else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu
            || !adapter.features().contains(wgpu::Features::SHADER_F16)
        {
            eprintln!(
                "SKIP: adapter {:?} lacks hardware SHADER_F16 (features={:?})",
                info.device_type,
                adapter.features().contains(wgpu::Features::SHADER_F16)
            );
            return;
        }
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("c64_native_f16_parity_bench"),
            required_features: wgpu::Features::SHADER_F16,
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        })) else {
            eprintln!("SKIP: failed to request SHADER_F16 device");
            return;
        };

        let weights = PixSomaFullC64Weights::deterministic_test_baseline();

        // 1. Exact parity + non_finite == 0 check across 64x64 with normal, extreme HDR, and locked masks.
        let (pw, ph) = (64u32, 64u32);
        let pn = (pw * ph) as usize;
        let mut gbuf = vec![0.0_f32; pn * PIXSOMA_C64_GBUFFER_CH];
        let mut hdr = vec![[0.0_f32; 3]; pn];
        let mut text_mask = vec![0.0_f32; pn];
        let mut lm_mask = vec![0.0_f32; pn];
        for y in 0..ph as usize {
            for x in 0..pw as usize {
                let p = y * pw as usize + x;
                let r = 0.05 + 1.8 * (x as f32 / pw as f32);
                let g = 0.04 + 1.4 * (y as f32 / ph as f32);
                let b = 0.03 + 0.9 * (((x ^ y) as f32) / pw as f32);
                hdr[p] = if p == 0 {
                    [2000.0, 65_504.0, 120_000.0]
                } else {
                    [r, g, b]
                };
                let gb = p * PIXSOMA_C64_GBUFFER_CH;
                gbuf[gb] = (1.0 + r * 0.85).ln();
                gbuf[gb + 1] = (1.0 + g * 0.85).ln();
                gbuf[gb + 2] = (1.0 + b * 0.85).ln();
                gbuf[gb + 3] = (1.0 + r * 0.15).ln();
                gbuf[gb + 4] = (1.0 + g * 0.15).ln();
                gbuf[gb + 5] = (1.0 + b * 0.15).ln();
                gbuf[gb + 6] = 0.6;
                gbuf[gb + 7] = 0.55;
                gbuf[gb + 8] = 0.5;
                gbuf[gb + 11] = 1.0;
                gbuf[gb + 12] = 0.25;
                gbuf[gb + 13] = 0.5;
                if x >= 8 && x < 16 && y >= 8 && y < 16 {
                    text_mask[p] = 1.0;
                }
                if x >= 24 && x < 32 && y >= 24 && y < 32 {
                    lm_mask[p] = 1.0;
                }
            }
        }

        let mut r_u32 = PixSomaFullC64GpuRunner::new_with_f16_mode(&device, &queue, pw, ph, &weights, false);
        let mut r_f16 = PixSomaFullC64GpuRunner::new_with_f16_mode(&device, &queue, pw, ph, &weights, true);
        assert!(!r_u32.uses_native_f16());
        assert!(r_f16.uses_native_f16());
        assert_eq!(r_u32.resident_vram_bytes(), r_f16.resident_vram_bytes());

        r_u32.upload_inputs(&queue, &gbuf, &hdr, Some(&text_mask), Some(&lm_mask));
        r_f16.upload_inputs(&queue, &gbuf, &hdr, Some(&text_mask), Some(&lm_mask));
        for _ in 0..2 {
            let mut e1 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            r_u32.encode_pass(&mut e1);
            queue.submit(Some(e1.finish()));
            let mut e2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            r_f16.encode_pass(&mut e2);
            queue.submit(Some(e2.finish()));
        }
        let read_hdr_buf = |src: &wgpu::Buffer| -> Vec<f32> {
            let rb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("c64_f16_test_rb"),
                size: src.size(),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            enc.copy_buffer_to_buffer(src, 0, &rb, 0, src.size());
            queue.submit(Some(enc.finish()));
            let expected_len = (src.size() as usize) / std::mem::size_of::<f32>();
            map_buffer_read_pod_checked::<f32>(&device, &rb, expected_len)
                .expect("readback c64 f16 test buffer")
        };
        let out_u32 = read_hdr_buf(r_u32.output_hdr_buffer());
        let out_f16 = read_hdr_buf(r_f16.output_hdr_buffer());
        assert_eq!(out_u32.len(), out_f16.len());

        let mut max_abs_err_normal = 0.0_f32;
        let mut max_rel_err_extreme = 0.0_f32;
        let mut sum_abs_err = 0.0_f64;
        let mut non_finite = 0usize;
        for (i, (&a, &b)) in out_u32.iter().zip(out_f16.iter()).enumerate() {
            if !a.is_finite() || !b.is_finite() {
                non_finite += 1;
            }
            if i % 4 < 3 {
                let px = i / 4;
                let d = (a - b).abs();
                sum_abs_err += d as f64;
                if px == 0 {
                    max_rel_err_extreme = max_rel_err_extreme.max(d / a.abs().max(1.0));
                } else {
                    max_abs_err_normal = max_abs_err_normal.max(d);
                }
            }
        }
        let mean_abs_err = (sum_abs_err / ((pn * 3) as f64)) as f32;
        assert_eq!(non_finite, 0, "native f16 output must have non_finite == 0");
        assert!(
            max_abs_err_normal < 1e-3,
            "native f16 vs u32/f32 normal HDR max_abs_err={max_abs_err_normal:.6} exceeded 1e-3 (mean={mean_abs_err:.6})"
        );
        assert!(
            max_rel_err_extreme < 1e-3,
            "native f16 vs u32/f32 extreme HDR (65504) max_rel_err={max_rel_err_extreme:.6} exceeded 1e-3"
        );

        // 2. Measure 256x256 p50 ms: f32/u32 vs native f16 on hardware GPU.
        let (bw, bh) = (256u32, 256u32);
        let bn = (bw * bh) as usize;
        let b_gbuf = vec![0.1_f32; bn * PIXSOMA_C64_GBUFFER_CH];
        let b_hdr = vec![[0.5_f32, 0.4, 0.3]; bn];
        let mut bench_u32 = PixSomaFullC64GpuRunner::new_with_f16_mode(&device, &queue, bw, bh, &weights, false);
        let mut bench_f16 = PixSomaFullC64GpuRunner::new_with_f16_mode(&device, &queue, bw, bh, &weights, true);
        bench_u32.upload_inputs(&queue, &b_gbuf, &b_hdr, None, None);
        bench_f16.upload_inputs(&queue, &b_gbuf, &b_hdr, None, None);

        let bench_p50 = |runner: &mut PixSomaFullC64GpuRunner| -> f64 {
            for _ in 0..3 {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                runner.encode_pass(&mut enc);
                queue.submit(Some(enc.finish()));
                device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).expect("warmup poll");
            }
            let mut samples = Vec::with_capacity(11);
            for _ in 0..11 {
                let t0 = std::time::Instant::now();
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                runner.encode_pass(&mut enc);
                queue.submit(Some(enc.finish()));
                device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).expect("bench poll");
                samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            samples[5]
        };
        let p50_u32 = bench_p50(&mut bench_u32);
        let p50_f16 = bench_p50(&mut bench_f16);
        let speedup = p50_u32 / p50_f16.max(1e-6);
        println!(
            "[CT12-B-NATIVE-F16] adapter={:?} | 256x256 p50: u32/f32={p50_u32:.3} ms -> native_f16_io_f32_accum={p50_f16:.3} ms ({speedup:.2}x) | \
             64x64 parity: normal_max_abs={max_abs_err_normal:.6} extreme_rel={max_rel_err_extreme:.6} mean_abs={mean_abs_err:.6} non_finite=0 | vram_delta=0 B",
            info.name
        );

        // 3. High-radiance regression test (Codex P2 #1449):
        // Stored feature = 40,000.0 -> dw1 center tap * 2.0 = 80,000.0 (> 65,504 f16 max!) ->
        // pw1 * 0.25 = 20,000.0 -> dw2 * 1.0 -> pw2 ch1 = 20,000.0 -> head h0 = 20,000.0 * 0.0001 = 2.0.
        // Must stay finite and match f32 accurately (zero intermediate f16 overflow to Inf/NaN).
        let mut hi_params = vec![0.0_f32; PIXSOMA_C64_PARAM_COUNT];
        hi_params[OFF_STEM_BIAS] = 40_000.0;
        hi_params[OFF_PRE_DW1_WEIGHT + 4] = 2.0; // ch 0, center 3x3 tap (ky=1, kx=1)
        hi_params[OFF_PRE_PW1_WEIGHT] = 0.25; // oc=0, ic=0
        hi_params[OFF_PRE_DW2_WEIGHT + 4] = 1.0; // ch 0, center 3x3 tap
        hi_params[OFF_PRE_PW2_WEIGHT + 64] = 1.0; // oc=1, ic=0
        hi_params[OFF_HEAD_WEIGHT + 1] = 0.0001; // head ch 0, ic=1 => h0 = 20,000 * 0.0001 = 2.0
        let hi_weights = PixSomaFullC64Weights { params: hi_params };

        let (hw, hh) = (8u32, 8u32);
        let hn = (hw * hh) as usize;
        let hi_gbuf = vec![0.0_f32; hn * PIXSOMA_C64_GBUFFER_CH];
        let hi_hdr = vec![[1.0_f32, 1.0, 1.0]; hn];
        let mut hi_u32 = PixSomaFullC64GpuRunner::new_with_f16_mode(&device, &queue, hw, hh, &hi_weights, false);
        let mut hi_f16 = PixSomaFullC64GpuRunner::new_with_f16_mode(&device, &queue, hw, hh, &hi_weights, true);
        hi_u32.upload_inputs(&queue, &hi_gbuf, &hi_hdr, None, None);
        hi_f16.upload_inputs(&queue, &hi_gbuf, &hi_hdr, None, None);
        let mut e_hi1 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        hi_u32.encode_pass(&mut e_hi1);
        queue.submit(Some(e_hi1.finish()));
        let mut e_hi2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        hi_f16.encode_pass(&mut e_hi2);
        queue.submit(Some(e_hi2.finish()));

        let delta_u32 = read_hdr_buf(hi_u32.output_delta_buffer());
        let delta_f16 = read_hdr_buf(hi_f16.output_delta_buffer());
        let mut hi_max_err = 0.0_f32;
        for p in 0..hn {
            let d_ref = delta_u32[p * 4];
            let d_got = delta_f16[p * 4];
            assert!(d_ref.is_finite() && d_got.is_finite(), "high-radiance delta must be finite at px {p}");
            assert!(
                (d_got - 2.0).abs() < 0.02,
                "40,000 * 2.0 * 0.25 -> 20,000 (* 1e-4 = 2.0) overflowed or drifted at px {p}: got={d_got} ref={d_ref}"
            );
            hi_max_err = hi_max_err.max((d_got - d_ref).abs());
        }
        assert!(
            hi_max_err < 1e-4,
            "high-radiance f16-io/f32-accum vs u32/f32 mismatch: hi_max_err={hi_max_err:.6}"
        );
        println!(
            "[CT12-B-HIGH-RADIANCE-NO-OVERFLOW] 40000*2.0*0.25->20000 (h0=2.0): ref={:.5} got={:.5} max_err={hi_max_err:.6}",
            delta_u32[0], delta_f16[0]
        );
    }

    #[test]
    fn pixsoma_full_c64_complete_mapped_read_idle_safe_unmap_guard() {
        // 1. Happy path: mapped and read succeeded -> unmap() called once.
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

        // 2. MapAsync failure: buffer is already Idle in wgpu-30 -> skip unmap().
        let mut unmaps = 0usize;
        let map_err = complete_mapped_read(
            Ok(wgpu::PollStatus::QueueEmpty),
            Ok(Err(wgpu::BufferAsyncError)),
            || Ok::<&[u8], wgpu::MapRangeError>(&[]),
            |_| Ok(()),
            || unmaps += 1,
        );
        assert!(matches!(map_err, Err(PixSomaFullC64GpuError::MapAsync(_))));
        assert_eq!(unmaps, 0);

        // 3. ChannelClosed: buffer is already Idle -> skip unmap().
        let mut unmaps = 0usize;
        let ch_err = complete_mapped_read(
            Ok(wgpu::PollStatus::QueueEmpty),
            Err(std::sync::mpsc::RecvError),
            || Ok::<&[u8], wgpu::MapRangeError>(&[]),
            |_| Ok(()),
            || unmaps += 1,
        );
        assert!(matches!(
            ch_err,
            Err(PixSomaFullC64GpuError::ChannelClosed)
        ));
        assert_eq!(unmaps, 0);

        // 4. DevicePoll failure with empty/disconnected channel -> skip unmap().
        let mut unmaps = 0usize;
        let poll_err_idle = complete_mapped_read(
            Err(wgpu::PollError::Timeout),
            Err(std::sync::mpsc::RecvError),
            || Ok::<&[u8], wgpu::MapRangeError>(&[]),
            |_| Ok(()),
            || unmaps += 1,
        );
        assert!(matches!(
            poll_err_idle,
            Err(PixSomaFullC64GpuError::DevicePoll(_))
        ));
        assert_eq!(unmaps, 0);

        // 5. DevicePoll failure with map_async error already delivered -> skip unmap().
        let mut unmaps = 0usize;
        let poll_err_map_err = complete_mapped_read(
            Err(wgpu::PollError::Timeout),
            Ok(Err(wgpu::BufferAsyncError)),
            || Ok::<&[u8], wgpu::MapRangeError>(&[]),
            |_| Ok(()),
            || unmaps += 1,
        );
        assert!(matches!(
            poll_err_map_err,
            Err(PixSomaFullC64GpuError::DevicePoll(_))
        ));
        assert_eq!(unmaps, 0);

        // 6. DevicePoll failure after map_async already succeeded -> unmap() once.
        let mut unmaps = 0usize;
        let poll_err_mapped = complete_mapped_read(
            Err(wgpu::PollError::Timeout),
            Ok(Ok(())),
            || Ok::<&[u8], wgpu::MapRangeError>(&[]),
            |_| Ok(()),
            || unmaps += 1,
        );
        assert!(matches!(
            poll_err_mapped,
            Err(PixSomaFullC64GpuError::DevicePoll(_))
        ));
        assert_eq!(unmaps, 1);

        // 7. Read callback error after map succeeded -> MUST still unmap() once.
        let mut unmaps = 0usize;
        let layout_err = complete_mapped_read(
            Ok(wgpu::PollStatus::QueueEmpty),
            Ok(Ok(())),
            || Ok::<&[u8], wgpu::MapRangeError>(&[0u8; 2]),
            |b| read_pod_from_bytes::<f32>(b, 1),
            || unmaps += 1,
        );
        assert!(matches!(
            layout_err,
            Err(PixSomaFullC64GpuError::InvalidReadbackLayout {
                expected_bytes: 4,
                actual_bytes: 2
            })
        ));
        assert_eq!(unmaps, 1);
    }

    #[test]
    fn pixsoma_full_c64_poll_error_drain_is_non_blocking() {
        // Keep `tx` alive and never send: if poll errors, non-blocking `try_recv()` must return
        // immediately instead of deadlocking on `rx.recv()`.
        let (_tx, rx) = std::sync::mpsc::channel::<Result<(), wgpu::BufferAsyncError>>();
        let poll_res: Result<wgpu::PollStatus, wgpu::PollError> = Err(wgpu::PollError::Timeout);
        let recv_res = if poll_res.is_ok() {
            rx.recv()
        } else {
            rx.try_recv().map_err(|_| std::sync::mpsc::RecvError)
        };
        let mut unmaps = 0usize;
        let res = complete_mapped_read(
            poll_res,
            recv_res,
            || Ok::<&[u8], wgpu::MapRangeError>(&[]),
            |_| Ok(()),
            || unmaps += 1,
        );
        assert!(matches!(res, Err(PixSomaFullC64GpuError::DevicePoll(_))));
        assert_eq!(unmaps, 0);
    }

    #[test]
    fn pixsoma_full_c64_read_pod_from_bytes_alignment_and_layout_guards() {
        let vals = [1.25_f32, -3.5_f32, 42.0_f32];
        let mut unaligned = vec![0xAA_u8; 1 + vals.len() * std::mem::size_of::<f32>()];
        unaligned[1..].copy_from_slice(bytemuck::cast_slice(&vals));

        // Intentionally offset by 1 byte to prove zero alignment assumptions.
        let decoded = read_pod_from_bytes::<f32>(&unaligned[1..], vals.len())
            .expect("unaligned slice must decode safely");
        assert_eq!(decoded, vals);

        // Short buffer returns typed InvalidReadbackLayout.
        let short = read_pod_from_bytes::<f32>(&unaligned[1..9], vals.len());
        assert!(matches!(
            short,
            Err(PixSomaFullC64GpuError::InvalidReadbackLayout {
                expected_bytes: 12,
                actual_bytes: 8
            })
        ));

        // Overflowing element count returns InvalidReadbackLayout without panicking.
        let overflow = read_pod_from_bytes::<f32>(&unaligned[1..], usize::MAX);
        assert!(matches!(
            overflow,
            Err(PixSomaFullC64GpuError::InvalidReadbackLayout { .. })
        ));

        // Zero-length readback succeeds cleanly.
        assert!(read_pod_from_bytes::<f32>(&[], 0).unwrap().is_empty());
    }

    struct C64ParityReport {
        gray_gains: [f32; 3],
        cpu_vs_u32_max_abs: f32,
        f16_vs_u32_max_abs: Option<f32>,
        f16_vs_u32_max_rel: Option<f32>,
        f16_vs_u32_psnr_drift_db: Option<f64>,
        adapter_name: Option<String>,
    }

    fn verify_c64_weights_and_parity(
        raw_bytes: &[u8],
        label: &str,
        gbuf_layout: PixSomaFullC64GbufLayout,
        check_neutral_gray_band: bool,
    ) -> C64ParityReport {
        assert_eq!(
            raw_bytes.len(),
            PIXSOMA_C64_TOTAL_BYTES,
            "{label}: expected exact {PIXSOMA_C64_TOTAL_BYTES} B"
        );
        let weights = PixSomaFullC64Weights::from_bytes(raw_bytes)
            .unwrap_or_else(|e| panic!("{label}: strict PXSM v2 decode failed: {e}"));
        assert_eq!(
            weights.to_bytes(),
            raw_bytes,
            "{label}: PXSM v2 round-trip must be bit-exact"
        );
        assert!(
            weights.params_f32().iter().all(|v| v.is_finite() && !v.is_subnormal()),
            "{label}: decoded f32 weights must be finite and non-subnormal"
        );

        // Negative checks: truncated and corrupt byte buffers must fail cleanly with no panic.
        for cut in [0usize, 16, PIXSOMA_C64_HEADER_BYTES, PIXSOMA_C64_TOTAL_BYTES - 1] {
            assert!(
                matches!(
                    PixSomaFullC64Weights::from_bytes(&raw_bytes[..cut]),
                    Err(PixSomaFullC64WeightsError::ByteLengthMismatch { .. })
                ),
                "{label}: truncated slice ({cut} B) must be rejected"
            );
        }
        let mut corrupt_hdr = raw_bytes.to_vec();
        corrupt_hdr[0] ^= 0xFF;
        assert!(matches!(
            PixSomaFullC64Weights::from_bytes(&corrupt_hdr),
            Err(PixSomaFullC64WeightsError::BadMagic(_))
        ));
        let mut corrupt_dir = raw_bytes.to_vec();
        corrupt_dir[PIXSOMA_C64_HEADER_BYTES + 2] ^= 0x04;
        assert!(matches!(
            PixSomaFullC64Weights::from_bytes(&corrupt_dir),
            Err(PixSomaFullC64WeightsError::DirectoryEntryMismatch { .. })
        ));
        let mut corrupt_nan = raw_bytes.to_vec();
        let payload_off = PIXSOMA_C64_HEADER_BYTES + PIXSOMA_C64_DIR_BYTES;
        corrupt_nan[payload_off..payload_off + 2].copy_from_slice(&0x7E00_u16.to_le_bytes());
        assert_eq!(
            PixSomaFullC64Weights::from_bytes(&corrupt_nan),
            Err(PixSomaFullC64WeightsError::NonFiniteScalar { index: 0 })
        );

        // 1. Neutral-gray stability probe on CPU reference ([0.18, 0.50, 1.00], 16x16 uniform frames)
        // using the explicit typed `gbuf_layout` single-source-of-truth packer.
        let (gw, gh) = (16usize, 16usize);
        let gn = gw * gh;
        let zeros_t = vec![0.0_f32; gn * PIXSOMA_C64_TEMPORAL_CH];
        let mut gray_gains = [0.0_f32; 3];
        for (gi, &gval) in [0.18_f32, 0.50, 1.00].iter().enumerate() {
            let hdr = vec![[gval, gval, gval]; gn];
            let gbuf = pack_pixsoma_full_c64_gbuf_cpu(
                gbuf_layout,
                gw,
                gh,
                &hdr,
                Some(&vec![[1.0_f32, 1.0, 1.0]; gn]),
                Some(&vec![[0.0_f32, 0.0, 1.0]; gn]),
                Some(&vec![0.5_f32; gn]),
                Some(&vec![8.0_f32 / 15.0; gn]),
                None,
                None,
            );
            let out = eval_pixsoma_full_c64_cpu(&weights, gw, gh, &gbuf, &hdr, &zeros_t, None, None, 1.0);
            let mut sum = 0.0_f64;
            for px in &out.pred_hdr {
                for &c in px {
                    assert!(c.is_finite(), "{label}: gray {gval} produced non-finite output");
                    sum += c as f64;
                }
            }
            let gain = (sum / ((gn * 3) as f64 * gval as f64)) as f32;
            gray_gains[gi] = gain;
            if check_neutral_gray_band {
                assert!(
                    (0.98..=1.02).contains(&gain),
                    "{label}: neutral gray {gval} gain={gain:.5} drifted outside [0.98, 1.02]"
                );
            }
        }

        // 2. Deterministic HDR + locked text/landmark forward pass (CPU reference + optional GPU f32/f16).
        let (pw, ph) = (16usize, 16usize);
        let pn = pw * ph;
        let mut hdr = vec![[0.0_f32; 3]; pn];
        let mut prev = vec![0.0_f32; pn * PIXSOMA_C64_TEMPORAL_CH];
        let mut text_mask = vec![0.0_f32; pn];
        let mut lm_mask = vec![0.0_f32; pn];
        for y in 0..ph {
            for x in 0..pw {
                let p = y * pw + x;
                let r = 0.08 + 1.4 * (x as f32 / pw as f32);
                let g = 0.06 + 1.1 * (y as f32 / ph as f32);
                let b = 0.05 + 0.8 * (((x ^ y) as f32) / pw as f32);
                hdr[p] = [r, g, b];
                for tc in 0..PIXSOMA_C64_TEMPORAL_CH {
                    prev[p * PIXSOMA_C64_TEMPORAL_CH + tc] =
                        ((p * 3 + tc * 7) as f32 * 0.05).sin() * 0.1;
                }
                if x < 4 && y < 4 {
                    text_mask[p] = 1.0;
                }
                if (6..10).contains(&x) && (6..10).contains(&y) {
                    lm_mask[p] = 1.0;
                }
            }
        }
        let gbuf = pack_pixsoma_full_c64_gbuf_cpu(
            gbuf_layout,
            pw,
            ph,
            &hdr,
            Some(&vec![[0.75_f32, 0.72, 0.68]; pn]),
            Some(&vec![[0.0_f32, 0.0, 1.0]; pn]),
            Some(&vec![0.25_f32; pn]),
            Some(&vec![0.5_f32; pn]),
            None,
            None,
        );
        let cpu_out = eval_pixsoma_full_c64_cpu(
            &weights,
            pw,
            ph,
            &gbuf,
            &hdr,
            &prev,
            Some(&text_mask),
            Some(&lm_mask),
            1.0,
        );
        for p in 0..pn {
            for ch in 0..3 {
                assert!(cpu_out.pred_hdr[p][ch].is_finite(), "{label}: CPU output non-finite");
                if text_mask[p] == 1.0 {
                    assert!((cpu_out.pred_hdr[p][ch] - hdr[p][ch]).abs() < 1e-6);
                }
            }
        }

        let mut report = C64ParityReport {
            gray_gains,
            cpu_vs_u32_max_abs: 0.0,
            f16_vs_u32_max_abs: None,
            f16_vs_u32_max_rel: None,
            f16_vs_u32_psnr_drift_db: None,
            adapter_name: None,
        };

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        })) else {
            return report;
        };
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return report;
        }
        let has_f16 = adapter.features().contains(wgpu::Features::SHADER_F16);
        let req_features = if has_f16 {
            wgpu::Features::SHADER_F16
        } else {
            wgpu::Features::empty()
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("c64_parity_check_device"),
            required_features: req_features,
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        })) else {
            return report;
        };
        report.adapter_name = Some(info.name);

        let read_hdr_buf = |src: &wgpu::Buffer| -> Vec<f32> {
            let rb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("c64_parity_rb"),
                size: src.size(),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            enc.copy_buffer_to_buffer(src, 0, &rb, 0, src.size());
            queue.submit(Some(enc.finish()));
            let len = (src.size() as usize) / std::mem::size_of::<f32>();
            map_buffer_read_pod_checked::<f32>(&device, &rb, len).expect("c64 parity readback")
        };

        let mut r_u32 = PixSomaFullC64GpuRunner::new_with_gbuf_layout(
            &device,
            &queue,
            pw as u32,
            ph as u32,
            &weights,
            false,
            gbuf_layout,
        );
        assert_eq!(r_u32.gbuf_layout(), gbuf_layout);
        r_u32.upload_temporal_state(&queue, &prev);
        r_u32.upload_inputs(&queue, &gbuf, &hdr, Some(&text_mask), Some(&lm_mask));
        let mut e1 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        r_u32.encode_pass(&mut e1);
        queue.submit(Some(e1.finish()));
        let out_u32 = read_hdr_buf(r_u32.output_hdr_buffer());
        let mut cpu_max_abs = 0.0_f32;
        for p in 0..pn {
            for ch in 0..3 {
                let g = out_u32[p * 4 + ch];
                assert!(g.is_finite(), "{label}: GPU u32/f32 output non-finite");
                cpu_max_abs = cpu_max_abs.max((g - cpu_out.pred_hdr[p][ch]).abs());
            }
        }
        assert!(
            cpu_max_abs < 5e-3,
            "{label}: CPU vs GPU u32/f32 max_abs={cpu_max_abs:.6} exceeded 5e-3"
        );
        report.cpu_vs_u32_max_abs = cpu_max_abs;

        if has_f16 {
            let mut r_f16 = PixSomaFullC64GpuRunner::new_with_gbuf_layout(
                &device,
                &queue,
                pw as u32,
                ph as u32,
                &weights,
                true,
                gbuf_layout,
            );
            assert!(r_f16.uses_native_f16());
            r_f16.upload_temporal_state(&queue, &prev);
            r_f16.upload_inputs(&queue, &gbuf, &hdr, Some(&text_mask), Some(&lm_mask));
            let mut e2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            r_f16.encode_pass(&mut e2);
            queue.submit(Some(e2.finish()));
            let out_f16 = read_hdr_buf(r_f16.output_hdr_buffer());

            let mut max_abs = 0.0_f32;
            let mut max_rel = 0.0_f32;
            let mut mse_sum = 0.0_f64;
            let mut peak = 1e-6_f64;
            for p in 0..pn {
                for ch in 0..3 {
                    let a = out_u32[p * 4 + ch];
                    let b = out_f16[p * 4 + ch];
                    assert!(b.is_finite(), "{label}: GPU native f16 output non-finite");
                    if text_mask[p] == 1.0 {
                        assert_eq!(a.to_bits(), b.to_bits(), "{label}: text-locked px {p} must be bit-exact");
                    }
                    let d = (a - b).abs();
                    max_abs = max_abs.max(d);
                    max_rel = max_rel.max(d / a.abs().max(1.0));
                    mse_sum += (d as f64) * (d as f64);
                    peak = peak.max(a.abs() as f64);
                }
            }
            let mse = mse_sum / ((pn * 3) as f64);
            let psnr_f16_vs_f32 = if mse == 0.0 {
                f64::INFINITY
            } else {
                10.0 * (peak * peak / mse).log10()
            };
            assert!(
                max_abs < 1e-3 && max_rel < 1e-3,
                "{label}: GPU u32/f32 vs native f16 mismatch: max_abs={max_abs:.6} max_rel={max_rel:.6}"
            );
            report.f16_vs_u32_max_abs = Some(max_abs);
            report.f16_vs_u32_max_rel = Some(max_rel);
            report.f16_vs_u32_psnr_drift_db = Some(psnr_f16_vs_f32);
        }

        // 3. External GPU packer parity (`bind_external_inputs` + `encode_resident`) for `gbuf_layout`.
        let mk_tex = |label: &str, fmt: wgpu::TextureFormat, bytes: &[u8], bpp: u32| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: pw as u32,
                    height: ph as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: fmt,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                tex.as_image_copy(),
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some((pw as u32) * bpp),
                    rows_per_image: Some(ph as u32),
                },
                wgpu::Extent3d {
                    width: pw as u32,
                    height: ph as u32,
                    depth_or_array_layers: 1,
                },
            );
            tex.create_view(&wgpu::TextureViewDescriptor::default())
        };
        let mut hdr_f16_bytes = Vec::with_capacity(pn * 8);
        let mut depth_bytes = Vec::with_capacity(pn * 4);
        let mut motion_bytes = Vec::with_capacity(pn * 8);
        let mut nrm_bytes = Vec::with_capacity(pn * 8);
        let mut alb_bytes = Vec::with_capacity(pn * 8);
        let mut mask_bytes = Vec::with_capacity(pn * 2);
        for p in 0..pn {
            for &v in &[hdr[p][0], hdr[p][1], hdr[p][2], 1.0_f32] {
                hdr_f16_bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
            depth_bytes.extend_from_slice(&25.0_f32.to_le_bytes());
            for &v in &[0.0_f32, 0.0, 0.0, 0.0] {
                motion_bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
            for &v in &[0.0_f32, 0.0, 1.0, 0.0] {
                nrm_bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
            for &v in &[0.75_f32, 0.72, 0.68, 0.5] {
                alb_bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
            mask_bytes.push((text_mask[p] * 255.0) as u8);
            mask_bytes.push((lm_mask[p] * 255.0) as u8);
        }
        let hdr_v = mk_tex("c64_ext_hdr", wgpu::TextureFormat::Rgba16Float, &hdr_f16_bytes, 8);
        let depth_v = mk_tex("c64_ext_depth", wgpu::TextureFormat::R32Float, &depth_bytes, 4);
        let motion_v = mk_tex("c64_ext_motion", wgpu::TextureFormat::Rgba16Float, &motion_bytes, 8);
        let nrm_v = mk_tex("c64_ext_nrm", wgpu::TextureFormat::Rgba16Float, &nrm_bytes, 8);
        let alb_v = mk_tex("c64_ext_alb", wgpu::TextureFormat::Rgba16Float, &alb_bytes, 8);
        let mask_v = mk_tex("c64_ext_mask", wgpu::TextureFormat::Rg8Unorm, &mask_bytes, 2);
        let mut r_ext = PixSomaFullC64GpuRunner::new_with_gbuf_layout(
            &device,
            &queue,
            pw as u32,
            ph as u32,
            &weights,
            false,
            gbuf_layout,
        );
        r_ext.upload_temporal_state(&queue, &prev);
        r_ext.bind_external_inputs(
            &device,
            &queue,
            PixSomaFullC64ExternalInputs {
                hdr_view: &hdr_v,
                depth_view: &depth_v,
                motion_view: &motion_v,
                normal_view: Some(&nrm_v),
                albedo_rough_view: Some(&alb_v),
                locked_ui_mask_view: Some(&mask_v),
                depth_is_ndc_01: false,
                depth_near_far: [0.1, 1000.0],
            },
        );
        let mut e_ext = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        r_ext.encode_resident(&mut e_ext);
        queue.submit(Some(e_ext.finish()));
        let out_ext = read_hdr_buf(r_ext.output_hdr_buffer());
        let mut ext_max_abs = 0.0_f32;
        for p in 0..pn {
            for ch in 0..3 {
                let g = out_ext[p * 4 + ch];
                assert!(g.is_finite(), "{label}: external packer GPU output non-finite");
                ext_max_abs = ext_max_abs.max((g - out_u32[p * 4 + ch]).abs());
            }
        }
        assert!(
            ext_max_abs < 5e-3,
            "{label}: external GPU packer ({gbuf_layout:?}) vs uploaded CPU gbuf mismatch: ext_max_abs={ext_max_abs:.6}"
        );

        report
    }

    #[test]
    fn pixsoma_full_c64_ct25_parity_helper_synthetic_and_guards() {
        assert_eq!(
            PixSomaFullC64GbufLayout::default(),
            PixSomaFullC64GbufLayout::Ct12b
        );
        assert_eq!(
            PixSomaFullC64GbufLayout::ct12b_defaults(),
            PixSomaFullC64GbufLayout::Ct12b
        );
        assert_eq!(
            PixSomaFullC64GbufLayout::ct25_teacher_c64_zl_defaults(),
            PixSomaFullC64GbufLayout::Ct25Raw
        );
        let bytes = PixSomaFullC64Weights::deterministic_test_baseline().to_bytes();
        let rep_ct12 = verify_c64_weights_and_parity(
            &bytes,
            "SYNTHETIC_C64_CT12B",
            PixSomaFullC64GbufLayout::ct12b_defaults(),
            false,
        );
        let rep = verify_c64_weights_and_parity(
            &bytes,
            "SYNTHETIC_C64_CT25RAW",
            PixSomaFullC64GbufLayout::ct25_teacher_c64_zl_defaults(),
            false,
        );
        eprintln!(
            "CT25 synthetic parity: adapter={:?} ct12b_cpu_vs_u32={:.6} ct25raw_cpu_vs_u32={:.6} gray_gains={:?} f16_max_abs={:?} f16_max_rel={:?} f16_vs_f32_psnr_db={:?}",
            rep.adapter_name,
            rep_ct12.cpu_vs_u32_max_abs,
            rep.cpu_vs_u32_max_abs,
            rep.gray_gains,
            rep.f16_vs_u32_max_abs,
            rep.f16_vs_u32_max_rel,
            rep.f16_vs_u32_psnr_drift_db,
        );
    }

    #[test]
    fn host_ct25_teacher_c64_zl_and_fpcine01_parity_if_present() {
        let dir = std::env::var_os("FP_PIXSOMA_CT25_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|home| {
                    std::path::PathBuf::from(home)
                        .join("Projects/_artifacts/foreplay/pixsoma-ct25")
                })
            });
        let Some(dir) = dir else {
            eprintln!("skipping host CT25_TEACHER_C64_ZL parity test: no dir/HOME");
            return;
        };
        let weights_path = dir.join("ct25_teacher_c64_zl_fp16.bin");
        if !weights_path.exists() {
            eprintln!(
                "skipping host CT25_TEACHER_C64_ZL parity test: artifact absent at {}",
                weights_path.display()
            );
            return;
        }
        let raw = std::fs::read(&weights_path).expect("read ct25_teacher_c64_zl_fp16.bin");
        assert_eq!(raw.len(), PIXSOMA_C64_TOTAL_BYTES);
        assert_eq!(
            sha256_hex(&raw),
            PIXSOMA_C64_CT25_TEACHER_SHA256,
            "CT25_TEACHER_C64_ZL SHA-256 mismatch"
        );
        // Count preserved IEEE-754 binary16 subnormals promoted cleanly to normal f32.
        let payload = &raw[PIXSOMA_C64_HEADER_BYTES + PIXSOMA_C64_DIR_BYTES..];
        let f16_subnormals = payload
            .chunks_exact(2)
            .filter(|c| {
                let b = u16::from_le_bytes([c[0], c[1]]);
                (b & 0x7C00) == 0 && (b & 0x03FF) != 0
            })
            .count();
        let rep = verify_c64_weights_and_parity(
            &raw,
            "CT25_TEACHER_C64_ZL",
            PixSomaFullC64GbufLayout::ct25_teacher_c64_zl_defaults(),
            true,
        );

        let cine_path = dir.join("pixsoma_ct25_teacher.fpcine01");
        let cine_summary = if cine_path.exists() {
            let cine_raw = std::fs::read(&cine_path).expect("read pixsoma_ct25_teacher.fpcine01");
            assert_eq!(cine_raw.len(), crate::cine_postprocess::CINEMA_CARTRIDGE_BYTES);
            let cine = crate::cine_postprocess::CinemaStockCartridge::from_bytes(&cine_raw)
                .expect("pixsoma_ct25_teacher.fpcine01 must decode with valid FNV-1a checksum");
            assert_eq!(cine.stock_id, 2101);
            assert!(
                matches!(
                    crate::cine_postprocess::CinemaStockCartridge::from_bytes(&cine_raw[..64]),
                    Err(crate::cine_postprocess::CinemaCartridgeError::Truncated { .. })
                ),
                "truncated FPCINE01 must be rejected"
            );
            format!("stock_id={} name={:?} ({} B)", cine.stock_id, cine.name, cine_raw.len())
        } else {
            "absent".to_string()
        };

        eprintln!(
            "CT25_TEACHER_C64_ZL VERIFIED: bytes={} f16_subnormals_promoted={f16_subnormals} adapter={:?} gray_gains={:?} cpu_vs_u32_max_abs={:.6} f16_max_abs={:?} f16_max_rel={:?} f16_vs_f32_psnr_db={:?} fpcine01={cine_summary}",
            raw.len(),
            rep.adapter_name,
            rep.gray_gains,
            rep.cpu_vs_u32_max_abs,
            rep.f16_vs_u32_max_abs,
            rep.f16_vs_u32_max_rel,
            rep.f16_vs_u32_psnr_drift_db,
        );
    }
}
