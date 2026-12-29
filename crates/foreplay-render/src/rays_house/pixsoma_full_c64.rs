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

/// 16-byte frame uniform for [`WGSL_PIXSOMA_FULL_C64`].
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
    dw1_pw1: [u32; 4],
    dw2_pw2: [u32; 4],
    film: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<PixSomaC64FrameUniforms>() == 32);
const _: () = assert!(std::mem::size_of::<PixSomaC64BlockUniforms>() == 48);

/// Pure-WGSL (`Capabilities::empty()`, zero `shader-f16`) compute implementation of `CT12-B`
/// `PixSoma-Cine v2` (`c = 64, K = 3`, shared looped organ).
pub const WGSL_PIXSOMA_FULL_C64_STEM: &str = r#"
struct FrameUniforms {
    dims: vec4<u32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> gbuf_feat: array<f32>;
@group(0) @binding(3) var<storage, read> prev_feat: array<f32>;
@group(0) @binding(4) var<storage, read_write> feat_a: array<f32>;

const C_GBUF: u32 = 16u;
const C_TEMP: u32 = 8u;
const C_IN: u32 = 24u;
const C_HID: u32 = 64u;
const OFF_STEM_W: u32 = 0u;
const OFF_STEM_B: u32 = 1536u;

fn c64_silu(x: f32) -> f32 {
    let xc = clamp(x, -15.0, 15.0);
    return x / (1.0 + exp(-xc));
}

@compute @workgroup_size(8, 8, 1)
fn cs_stem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let gbase = idx * C_GBUF;
    let tbase = idx * C_TEMP;
    let obase = idx * C_HID;
    for (var oc: u32 = 0u; oc < C_HID; oc = oc + 1u) {
        var acc = weights[OFF_STEM_B + oc];
        let wrow = OFF_STEM_W + oc * C_IN;
        for (var ic: u32 = 0u; ic < C_GBUF; ic = ic + 1u) {
            acc = acc + gbuf_feat[gbase + ic] * weights[wrow + ic];
        }
        for (var ic: u32 = 0u; ic < C_TEMP; ic = ic + 1u) {
            acc = acc + prev_feat[tbase + ic] * weights[wrow + C_GBUF + ic];
        }
        feat_a[obase + oc] = c64_silu(acc);
    }
}
"#;

/// Depthwise `3×3` + Pointwise `1×1` + SiLU stage (`cs_dw_pw1`).
pub const WGSL_PIXSOMA_FULL_C64_DW_PW1: &str = r#"
struct FrameUniforms {
    dims: vec4<u32>,
    params: vec4<f32>,
};

struct BlockUniforms {
    dw1_pw1: vec4<u32>,
    dw2_pw2: vec4<u32>,
    film: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> blk: BlockUniforms;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read> feat_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> feat_out: array<f32>;

const C_HID: u32 = 64u;

fn c64_silu(x: f32) -> f32 {
    let xc = clamp(x, -15.0, 15.0);
    return x / (1.0 + exp(-xc));
}

@compute @workgroup_size(8, 8, 1)
fn cs_dw_pw1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let dw_w = blk.dw1_pw1.x;
    let dw_b = blk.dw1_pw1.y;
    let pw_w = blk.dw1_pw1.z;
    let pw_b = blk.dw1_pw1.w;
    var dw_buf: array<f32, 64>;
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let wi = i32(w);
    let hi = i32(h);

    for (var c: u32 = 0u; c < C_HID; c = c + 1u) {
        var acc = weights[dw_b + c];
        let wbase = dw_w + c * 9u;
        for (var ky: i32 = 0; ky < 3; ky = ky + 1) {
            let sy = yi + ky - 1;
            if (sy < 0 || sy >= hi) {
                continue;
            }
            for (var kx: i32 = 0; kx < 3; kx = kx + 1) {
                let sx = xi + kx - 1;
                if (sx < 0 || sx >= wi) {
                    continue;
                }
                let pidx = u32(sy) * w + u32(sx);
                acc = acc + feat_in[pidx * C_HID + c] * weights[wbase + u32(ky * 3 + kx)];
            }
        }
        dw_buf[c] = acc;
    }

    let obase = (gid.y * w + gid.x) * C_HID;
    for (var oc: u32 = 0u; oc < C_HID; oc = oc + 1u) {
        var acc = weights[pw_b + oc];
        let pw_row = pw_w + oc * C_HID;
        for (var ic: u32 = 0u; ic < C_HID; ic = ic + 1u) {
            acc = acc + dw_buf[ic] * weights[pw_row + ic];
        }
        feat_out[obase + oc] = c64_silu(acc);
    }
}
"#;

/// Depthwise `3×3` + Pointwise `1×1` + FiLM + residual add stage (`cs_dw_pw2_film`).
/// Safe in-place update on `feat_res` because each thread accesses only its own pixel `gid.xy`.
pub const WGSL_PIXSOMA_FULL_C64_DW_PW2_FILM: &str = r#"
struct FrameUniforms {
    dims: vec4<u32>,
    params: vec4<f32>,
};

struct BlockUniforms {
    dw1_pw1: vec4<u32>,
    dw2_pw2: vec4<u32>,
    film: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> blk: BlockUniforms;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read> feat_mid: array<f32>;
@group(0) @binding(4) var<storage, read_write> feat_res: array<f32>;

const C_HID: u32 = 64u;

fn c64_silu(x: f32) -> f32 {
    let xc = clamp(x, -15.0, 15.0);
    return x / (1.0 + exp(-xc));
}

fn c64_tanh(x: f32) -> f32 {
    let xc = clamp(x, -15.0, 15.0);
    let e = exp(-2.0 * abs(xc));
    let t = (1.0 - e) / (1.0 + e);
    return select(-t, t, xc >= 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_dw_pw2_film(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let dw_w = blk.dw2_pw2.x;
    let dw_b = blk.dw2_pw2.y;
    let pw_w = blk.dw2_pw2.z;
    let pw_b = blk.dw2_pw2.w;
    let film_w = blk.film.x;
    let film_b = blk.film.y;
    let lam = clamp(u.params.x, 0.0, 1.0);
    var dw_buf: array<f32, 64>;
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let wi = i32(w);
    let hi = i32(h);

    for (var c: u32 = 0u; c < C_HID; c = c + 1u) {
        var acc = weights[dw_b + c];
        let wbase = dw_w + c * 9u;
        for (var ky: i32 = 0; ky < 3; ky = ky + 1) {
            let sy = yi + ky - 1;
            if (sy < 0 || sy >= hi) {
                continue;
            }
            for (var kx: i32 = 0; kx < 3; kx = kx + 1) {
                let sx = xi + kx - 1;
                if (sx < 0 || sx >= wi) {
                    continue;
                }
                let pidx = u32(sy) * w + u32(sx);
                acc = acc + feat_mid[pidx * C_HID + c] * weights[wbase + u32(ky * 3 + kx)];
            }
        }
        dw_buf[c] = acc;
    }

    let obase = (gid.y * w + gid.x) * C_HID;
    for (var oc: u32 = 0u; oc < C_HID; oc = oc + 1u) {
        var acc = weights[pw_b + oc];
        let pw_row = pw_w + oc * C_HID;
        for (var ic: u32 = 0u; ic < C_HID; ic = ic + 1u) {
            acc = acc + dw_buf[ic] * weights[pw_row + ic];
        }
        let gamma = 1.0 + 0.25 * c64_tanh(weights[film_w + oc] * lam + weights[film_b + oc]);
        let beta = 0.1 * c64_tanh(weights[film_w + C_HID + oc] * lam + weights[film_b + C_HID + oc]);
        feat_res[obase + oc] = feat_res[obase + oc] + c64_silu(gamma * acc + beta);
    }
}
"#;

/// Temporal GRU-style gate + 6-channel log-residual / color-ratio HDR head (`cs_temporal_and_head`).
/// Uses exactly `8/8` storage buffers per shader stage (WebGPU baseline limit).
pub const WGSL_PIXSOMA_FULL_C64_TEMPORAL_HEAD: &str = r#"
struct FrameUniforms {
    dims: vec4<u32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> feat_a: array<f32>;
@group(0) @binding(3) var<storage, read> prev_feat: array<f32>;
@group(0) @binding(4) var<storage, read> raw_hdr: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> masks: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> next_feat: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_hdr: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> out_delta: array<vec4<f32>>;

const C_HID: u32 = 64u;
const C_TEMP: u32 = 8u;
const TG_IN: u32 = 72u;
const OFF_TG_W: u32 = 21312u;
const OFF_TG_B: u32 = 22464u;
const OFF_HEAD_W: u32 = 22480u;
const OFF_HEAD_B: u32 = 22864u;
const LOG_RATIO_CLAMP: f32 = 0.69314718;
const F16_MAX: f32 = 65504.0;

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
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let hbase = idx * C_HID;
    let tbase = idx * C_TEMP;

    for (var tc: u32 = 0u; tc < C_TEMP; tc = tc + 1u) {
        var z_acc = weights[OFF_TG_B + tc];
        var c_acc = weights[OFF_TG_B + C_TEMP + tc];
        let z_row = OFF_TG_W + tc * TG_IN;
        let c_row = OFF_TG_W + (C_TEMP + tc) * TG_IN;
        for (var ic: u32 = 0u; ic < C_HID; ic = ic + 1u) {
            let hv = feat_a[hbase + ic];
            z_acc = z_acc + hv * weights[z_row + ic];
            c_acc = c_acc + hv * weights[c_row + ic];
        }
        for (var ic: u32 = 0u; ic < C_TEMP; ic = ic + 1u) {
            let pv = prev_feat[tbase + ic];
            z_acc = z_acc + pv * weights[z_row + C_HID + ic];
            c_acc = c_acc + pv * weights[c_row + C_HID + ic];
        }
        let z = c64_sigmoid(z_acc);
        let prev = prev_feat[tbase + tc];
        next_feat[tbase + tc] = (1.0 - z) * prev + z * c64_tanh(c_acc);
    }

    var out6: array<f32, 6>;
    for (var oc: u32 = 0u; oc < 6u; oc = oc + 1u) {
        var acc = weights[OFF_HEAD_B + oc];
        let wrow = OFF_HEAD_W + oc * C_HID;
        for (var ic: u32 = 0u; ic < C_HID; ic = ic + 1u) {
            acc = acc + feat_a[hbase + ic] * weights[wrow + ic];
        }
        out6[oc] = acc;
    }

    let raw_lam = u.params.x;
    let lam_c = select(1.0, clamp(raw_lam, 0.0, 1.0), c64_is_finite(raw_lam));
    let m = masks[idx];
    let tm = select(0.0, clamp(m.x, 0.0, 1.0), c64_is_finite(m.x));
    let lm = select(0.0, clamp(m.y, 0.0, 1.0), c64_is_finite(m.y));
    let eff_lam = lam_c * (1.0 - tm) * (1.0 - 0.85 * lm);

    let r = raw_hdr[idx];
    let rc0 = select(0.0, max(r.x, 0.0), c64_is_finite(r.x));
    let rc1 = select(0.0, max(r.y, 0.0), c64_is_finite(r.y));
    let rc2 = select(0.0, max(r.z, 0.0), c64_is_finite(r.z));

    let lr0 = clamp(out6[3], -LOG_RATIO_CLAMP, LOG_RATIO_CLAMP);
    let lr1 = clamp(out6[4], -LOG_RATIO_CLAMP, LOG_RATIO_CLAMP);
    let lr2 = clamp(out6[5], -LOG_RATIO_CLAMP, LOG_RATIO_CLAMP);

    let o0 = clamp(0.8 * (exp(clamp(log(1.0 + rc0) + eff_lam * out6[0], 0.0, 11.0)) - 1.0) + 0.2 * (rc0 * exp(eff_lam * lr0)), 0.0, F16_MAX);
    let o1 = clamp(0.8 * (exp(clamp(log(1.0 + rc1) + eff_lam * out6[1], 0.0, 11.0)) - 1.0) + 0.2 * (rc1 * exp(eff_lam * lr1)), 0.0, F16_MAX);
    let o2 = clamp(0.8 * (exp(clamp(log(1.0 + rc2) + eff_lam * out6[2], 0.0, 11.0)) - 1.0) + 0.2 * (rc2 * exp(eff_lam * lr2)), 0.0, F16_MAX);

    out_hdr[idx] = vec4<f32>(o0, o1, o2, r.w);
    out_delta[idx] = vec4<f32>(out6[0], out6[1], out6[2], 0.0);
}
"#;

/// Zero-readback GPU runner for the full-width `CT12-B` `PixSoma-Cine v2` (`c = 64, K = 3`) model.
///
/// Designed for quarter-resolution or tile-sized HDR/G-buffer buffers (`256×256` uses `32 MiB`
/// across its two `C=64` resident feature buffers). Encodes all `10` dispatches into the caller's
/// `wgpu::CommandEncoder` with zero steady-state allocations and zero CPU readbacks.
#[derive(Debug)]
pub struct PixSomaFullC64GpuRunner {
    width: u32,
    height: u32,
    pixels: usize,
    lambda: f32,
    ping: bool,
    frame_index: u64,
    frame_u_buf: wgpu::Buffer,
    block_u_buf: wgpu::Buffer,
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
    stem_pipe: wgpu::ComputePipeline,
    dw_pw1_pipe: wgpu::ComputePipeline,
    dw_pw2_film_pipe: wgpu::ComputePipeline,
    temp_head_pipe: wgpu::ComputePipeline,
    stem_bg_a: wgpu::BindGroup,
    stem_bg_b: wgpu::BindGroup,
    dw_pw1_bg: wgpu::BindGroup,
    dw_pw2_film_bg: wgpu::BindGroup,
    temp_head_bg_a: wgpu::BindGroup,
    temp_head_bg_b: wgpu::BindGroup,
}

impl PixSomaFullC64GpuRunner {
    /// Allocate resident buffers and compile all 4 pure-WGSL `Capabilities::empty()` pipelines.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        weights: &PixSomaFullC64Weights,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let pixels = (w as usize)
            .checked_mul(h as usize)
            .expect("pixsoma c64 dimensions overflow");
        let feat_bytes = (pixels as u64)
            .checked_mul((PIXSOMA_C64_HIDDEN_CH * 4) as u64)
            .expect("pixsoma c64 feature buffer overflow");
        let gbuf_bytes = (pixels as u64)
            .checked_mul((PIXSOMA_C64_GBUFFER_CH * 4) as u64)
            .expect("pixsoma c64 gbuf buffer overflow");
        let temp_bytes = (pixels as u64)
            .checked_mul((PIXSOMA_C64_TEMPORAL_CH * 4) as u64)
            .expect("pixsoma c64 temporal buffer overflow");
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
        let weights_buf = mk_buf(
            "pixsoma_c64_weights",
            weights_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let gbuf_buf = mk_buf("pixsoma_c64_gbuf", gbuf_bytes, storage_io);
        let raw_hdr_buf = mk_buf("pixsoma_c64_raw_hdr", vec4_bytes, storage_io);
        let masks_buf = mk_buf("pixsoma_c64_masks", vec4_bytes, storage_io);
        let feat_a_buf = mk_buf("pixsoma_c64_feat_a", feat_bytes, wgpu::BufferUsages::STORAGE);
        let feat_b_buf = mk_buf("pixsoma_c64_feat_b", feat_bytes, wgpu::BufferUsages::STORAGE);
        let temp_a_buf = mk_buf("pixsoma_c64_temp_a", temp_bytes, storage_io);
        let temp_b_buf = mk_buf("pixsoma_c64_temp_b", temp_bytes, storage_io);
        let out_hdr_buf = mk_buf("pixsoma_c64_out_hdr", vec4_bytes, storage_rw);
        let out_delta_buf = mk_buf("pixsoma_c64_out_delta", vec4_bytes, storage_rw);

        let frame_u = PixSomaC64FrameUniforms {
            dims: [w, h, 0, 0],
            params: [1.0, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&frame_u_buf, 0, bytemuck::bytes_of(&frame_u));

        let pre_u = PixSomaC64BlockUniforms {
            dw1_pw1: [
                OFF_PRE_DW1_WEIGHT as u32,
                OFF_PRE_DW1_BIAS as u32,
                OFF_PRE_PW1_WEIGHT as u32,
                OFF_PRE_PW1_BIAS as u32,
            ],
            dw2_pw2: [
                OFF_PRE_DW2_WEIGHT as u32,
                OFF_PRE_DW2_BIAS as u32,
                OFF_PRE_PW2_WEIGHT as u32,
                OFF_PRE_PW2_BIAS as u32,
            ],
            film: [OFF_PRE_FILM_WEIGHT as u32, OFF_PRE_FILM_BIAS as u32, 0, 0],
        };
        let organ_u = PixSomaC64BlockUniforms {
            dw1_pw1: [
                OFF_ORGAN_DW1_WEIGHT as u32,
                OFF_ORGAN_DW1_BIAS as u32,
                OFF_ORGAN_PW1_WEIGHT as u32,
                OFF_ORGAN_PW1_BIAS as u32,
            ],
            dw2_pw2: [
                OFF_ORGAN_DW2_WEIGHT as u32,
                OFF_ORGAN_DW2_BIAS as u32,
                OFF_ORGAN_PW2_WEIGHT as u32,
                OFF_ORGAN_PW2_BIAS as u32,
            ],
            film: [
                OFF_ORGAN_FILM_WEIGHT as u32,
                OFF_ORGAN_FILM_BIAS as u32,
                0,
                0,
            ],
        };
        queue.write_buffer(&block_u_buf, 0, bytemuck::bytes_of(&pre_u));
        queue.write_buffer(
            &block_u_buf,
            UNIFORM_DYNAMIC_STRIDE,
            bytemuck::bytes_of(&organ_u),
        );
        queue.write_buffer(&weights_buf, 0, bytemuck::cast_slice(weights.params_f32()));

        let u_entry = |binding: u32, dynamic: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: if dynamic {
                    NonZeroU64::new(std::mem::size_of::<PixSomaC64BlockUniforms>() as u64)
                } else {
                    None
                },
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

        let stem_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pixsoma_c64_stem_bgl"),
            entries: &[
                u_entry(0, false),
                s_entry(1, true),
                s_entry(2, true),
                s_entry(3, true),
                s_entry(4, false),
            ],
        });
        let block_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pixsoma_c64_block_bgl"),
            entries: &[
                u_entry(0, false),
                u_entry(1, true),
                s_entry(2, true),
                s_entry(3, true),
                s_entry(4, false),
            ],
        });
        let temp_head_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pixsoma_c64_temp_head_bgl"),
            entries: &[
                u_entry(0, false),
                s_entry(1, true),
                s_entry(2, true),
                s_entry(3, true),
                s_entry(4, true),
                s_entry(5, true),
                s_entry(6, false),
                s_entry(7, false),
                s_entry(8, false),
            ],
        });

        let stem_pipe = mk_pipe("pixsoma_c64_stem", WGSL_PIXSOMA_FULL_C64_STEM, "cs_stem", &stem_bgl);
        let dw_pw1_pipe = mk_pipe(
            "pixsoma_c64_dw_pw1",
            WGSL_PIXSOMA_FULL_C64_DW_PW1,
            "cs_dw_pw1",
            &block_bgl,
        );
        let dw_pw2_film_pipe = mk_pipe(
            "pixsoma_c64_dw_pw2_film",
            WGSL_PIXSOMA_FULL_C64_DW_PW2_FILM,
            "cs_dw_pw2_film",
            &block_bgl,
        );
        let temp_head_pipe = mk_pipe(
            "pixsoma_c64_temp_head",
            WGSL_PIXSOMA_FULL_C64_TEMPORAL_HEAD,
            "cs_temporal_and_head",
            &temp_head_bgl,
        );

        let mk_stem_bg = |label: &str, prev_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &stem_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: frame_u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: weights_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: gbuf_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: prev_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: feat_a_buf.as_entire_binding() },
                ],
            })
        };
        let block_u_binding = wgpu::BufferBinding {
            buffer: &block_u_buf,
            offset: 0,
            size: NonZeroU64::new(std::mem::size_of::<PixSomaC64BlockUniforms>() as u64),
        };
        let dw_pw1_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pixsoma_c64_dw_pw1_bg"),
            layout: &block_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: frame_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Buffer(block_u_binding.clone()) },
                wgpu::BindGroupEntry { binding: 2, resource: weights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: feat_a_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: feat_b_buf.as_entire_binding() },
            ],
        });
        let dw_pw2_film_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pixsoma_c64_dw_pw2_film_bg"),
            layout: &block_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: frame_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Buffer(block_u_binding) },
                wgpu::BindGroupEntry { binding: 2, resource: weights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: feat_b_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: feat_a_buf.as_entire_binding() },
            ],
        });
        let mk_temp_head_bg = |label: &str, prev_buf: &wgpu::Buffer, next_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &temp_head_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: frame_u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: weights_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: feat_a_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: prev_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: raw_hdr_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: masks_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: next_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: out_hdr_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: out_delta_buf.as_entire_binding() },
                ],
            })
        };

        let stem_bg_a = mk_stem_bg("pixsoma_c64_stem_bg_a", &temp_a_buf);
        let stem_bg_b = mk_stem_bg("pixsoma_c64_stem_bg_b", &temp_b_buf);
        let temp_head_bg_a = mk_temp_head_bg("pixsoma_c64_th_bg_a", &temp_a_buf, &temp_b_buf);
        let temp_head_bg_b = mk_temp_head_bg("pixsoma_c64_th_bg_b", &temp_b_buf, &temp_a_buf);

        let mut runner = Self {
            width: w,
            height: h,
            pixels,
            lambda: 1.0,
            ping: false,
            frame_index: 0,
            frame_u_buf,
            block_u_buf,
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
            stem_pipe,
            dw_pw1_pipe,
            dw_pw2_film_pipe,
            temp_head_pipe,
            stem_bg_a,
            stem_bg_b,
            dw_pw1_bg,
            dw_pw2_film_bg,
            temp_head_bg_a,
            temp_head_bg_b,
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

    /// Reset streaming temporal ping-pong buffers to zero (camera cut).
    pub fn reset_temporal(&mut self, queue: &wgpu::Queue) {
        let zeros = vec![0_u8; self.pixels * PIXSOMA_C64_TEMPORAL_CH * 4];
        queue.write_buffer(&self.temp_a_buf, 0, &zeros);
        queue.write_buffer(&self.temp_b_buf, 0, &zeros);
        self.ping = false;
        self.frame_index = 0;
    }

    /// Upload G-buffer features, linear HDR, and optional `[text_mask, landmark_mask, 0, 0]`.
    pub fn upload_inputs(
        &self,
        queue: &wgpu::Queue,
        gbuf_feat: &[f32],
        raw_hdr: &[[f32; 3]],
        text_mask: Option<&[f32]>,
        landmark_mask: Option<&[f32]>,
    ) {
        assert!(gbuf_feat.len() >= self.pixels * PIXSOMA_C64_GBUFFER_CH);
        assert!(raw_hdr.len() >= self.pixels);
        queue.write_buffer(
            &self.gbuf_buf,
            0,
            bytemuck::cast_slice(&gbuf_feat[..self.pixels * PIXSOMA_C64_GBUFFER_CH]),
        );
        let mut hdr4 = Vec::with_capacity(self.pixels);
        for &rgb in &raw_hdr[..self.pixels] {
            hdr4.push([rgb[0], rgb[1], rgb[2], 1.0]);
        }
        queue.write_buffer(&self.raw_hdr_buf, 0, bytemuck::cast_slice(&hdr4));
        let mut masks4 = Vec::with_capacity(self.pixels);
        for i in 0..self.pixels {
            let tm = text_mask.map_or(0.0, |m| m[i]);
            let lm = landmark_mask.map_or(0.0, |m| m[i]);
            masks4.push([tm, lm, 0.0, 0.0]);
        }
        queue.write_buffer(&self.masks_buf, 0, bytemuck::cast_slice(&masks4));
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

    /// Resident active temporal feature buffer (written by the most recent [`Self::encode_pass`]).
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

    /// Encode all `10` compute dispatches (`stem`, `pre_block`, `3× organ.0`, `temporal_and_head`)
    /// into one `wgpu::ComputePass` with zero allocations and zero CPU readbacks.
    pub fn encode_pass(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let wg_x = self.width.div_ceil(8);
        let wg_y = self.height.div_ceil(8);
        let (stem_bg, th_bg) = if self.ping {
            (&self.stem_bg_b, &self.temp_head_bg_b)
        } else {
            (&self.stem_bg_a, &self.temp_head_bg_a)
        };

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("pixsoma_c64_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.stem_pipe);
        pass.set_bind_group(0, stem_bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);

        let block_offsets = [
            0_u32,
            UNIFORM_DYNAMIC_STRIDE as u32,
            UNIFORM_DYNAMIC_STRIDE as u32,
            UNIFORM_DYNAMIC_STRIDE as u32,
        ];
        for dyn_off in block_offsets {
            pass.set_pipeline(&self.dw_pw1_pipe);
            pass.set_bind_group(0, &self.dw_pw1_bg, &[dyn_off]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);

            pass.set_pipeline(&self.dw_pw2_film_pipe);
            pass.set_bind_group(0, &self.dw_pw2_film_bg, &[dyn_off]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        pass.set_pipeline(&self.temp_head_pipe);
        pass.set_bind_group(0, th_bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
        drop(pass);

        self.ping = !self.ping;
        self.frame_index = self.frame_index.wrapping_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WgpuRenderDevice;

    fn sha256_hex(msg: &[u8]) -> String {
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

    #[test]
    fn pixsoma_full_c64_wgsl_passes_strict_naga_validation() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        for (label, src) in [
            ("cs_stem", WGSL_PIXSOMA_FULL_C64_STEM),
            ("cs_dw_pw1", WGSL_PIXSOMA_FULL_C64_DW_PW1),
            ("cs_dw_pw2_film", WGSL_PIXSOMA_FULL_C64_DW_PW2_FILM),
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
        queue.write_buffer(&runner.temp_a_buf, 0, bytemuck::cast_slice(&prev));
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

        let read_vec = |buf: &wgpu::Buffer| -> Vec<f32> {
            let slice = buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            rx.recv().unwrap().unwrap();
            let view = match slice.get_mapped_range() {
                Ok(view) => view,
                Err(err) => {
                    buf.unmap();
                    panic!("map staging readback buffer failed: {err}");
                }
            };
            let vals: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
            drop(view);
            buf.unmap();
            vals
        };

        let gpu_hdr = read_vec(&rb_hdr);
        let gpu_delta = read_vec(&rb_delta);
        let gpu_temp = read_vec(&rb_temp);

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
        assert!(
            max_hdr_err < 1e-4,
            "CPU vs GPU HDR mismatch: max_hdr_err={max_hdr_err}"
        );
        assert!(
            max_delta_err < 1e-4,
            "CPU vs GPU delta mismatch: max_delta_err={max_delta_err}"
        );
        assert!(
            max_temp_err < 1e-4,
            "CPU vs GPU temporal mismatch: max_temp_err={max_temp_err}"
        );
        assert_eq!(runner.frame_index(), 1);
        runner.reset_temporal(queue);
        assert_eq!(runner.frame_index(), 0);
    }
}
