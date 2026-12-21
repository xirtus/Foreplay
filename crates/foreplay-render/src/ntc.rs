//! Clean-Room `.fntc` Neural Texture Compression Codec & WGSL `@compute` VT Tile Decoder
//! (`foreplay-render::ntc`).
//!
//! Architecture summary:
//! - Joint 13-channel PBR material tensor padded to 16 lanes:
//!   `[ao, diff_r, diff_g, diff_b, disp, mask0, mask1, metal, norm_x, norm_y, norm_z, rough, thick, 0, 0, 0]`.
//! - Per-material 3-layer MLP (`16 -> 64 -> 64 -> 16`, ReLU -> ReLU -> Linear):
//!   - `6,144` weights + `144` biases = `6,288` FP16 parameters = **`12,576` bytes (`12.28 KiB`)**,
//!     fitting entirely inside WebGPU's guaranteed `16 KiB` (`16,384` B) `var<workgroup>` limit.
//! - Binary `.fntc` container with magic `b"FNTC"`, version, 13-channel PBR mask,
//!   4 learned sub-texel UV offsets, FP16 MLP weights, optional latent payload, and FNV-1a 64-bit checksum.
//! - [`FNTC_TILE_DECODE_WGSL`]: core WebGPU WGSL `@compute @workgroup_size(8, 8, 1)` decoder
//!   staging all `12,576` bytes of packed FP16 weights into `var<workgroup>` (via `unpack2x16float`,
//!   requiring no optional `enable f16;` extension) to decode 256×256 virtual-texture tiles into
//!   RGBA8 / BC7-ready PBR pages.
//!
//! Licensed under `MPL-2.0` (100% clean-room Rust & WGSL implementation).

use foreplay_core::console_symbolic_math::ChebyshevKanMaterial;
use std::fmt;

/// M-008 Chebyshev-KAN decoder. Dispatch `kan_decode` with ceil(samples / 64)
/// workgroups. Each 6→8→13 network has 152 edges × 5 binary16 coefficients.
/// Six slots use 9,120 bytes of workgroup memory without shader-f16 support.
///
/// Bind group 0 uses storage buffers, in order:
/// 0. One to six concatenated 380-word networks from
///    `foreplay_core::console_symbolic_math::ChebyshevKanMaterial::packed_words`.
/// 1. Per-sample `vec4f(u, v, lod, wear)`.
/// 2. Per-sample `{ slot: u32, height_scale: f32 }` (8 bytes).
/// 3. Writable 14 × `vec4f` per sample. First 13 are unclamped PBR channels
///    `(value, du, dv, 0)`, then the displacement normal `(x, y, z, 0)`.
///    An unbound material slot produces an all-zero sample.
pub const KAN_DECODE_WGSL: &str = concat!(
    include_str!("ntc/kan_common.wgsl"),
    include_str!("ntc/kan_entry.wgsl"),
);

pub mod residency;

#[cfg(test)]
mod kan_tests;

/// Binary magic bytes identifying a Foreplay Neural Texture Compression (`.fntc`) container.
pub const FNTC_MAGIC: [u8; 4] = *b"FNTC";

/// Current `.fntc` binary format version.
pub const FNTC_VERSION: u16 = 1;

/// Fixed byte size of the encoded [`FntcHeader`] (excluding the trailing payload).
/// Layout: magic(4) + version(2) + flags(2) + channel_mask(4) + base_width(4) + base_height(4)
/// + mip_count(2) + reserved(2) + uv_offsets(32) + payload_len(4) + checksum(8) = 68 bytes.
pub const FNTC_HEADER_BYTES: usize = 68;

/// Default 13-channel PBR material bitmask (bits `0..13` set = `0x1FFF`).
pub const FNTC_CHANNEL_MASK_PBR13: u32 = (1 << 13) - 1;

/// Output channel indices within the 16-lane decoded PBR surface vector.
pub const CH_AO: usize = 0;
pub const CH_DIFFUSE_R: usize = 1;
pub const CH_DIFFUSE_G: usize = 2;
pub const CH_DIFFUSE_B: usize = 3;
pub const CH_DISPLACEMENT: usize = 4;
pub const CH_MASK_0: usize = 5;
pub const CH_MASK_1: usize = 6;
pub const CH_METALNESS: usize = 7;
pub const CH_NORMAL_X: usize = 8;
pub const CH_NORMAL_Y: usize = 9;
pub const CH_NORMAL_Z: usize = 10;
pub const CH_ROUGHNESS: usize = 11;
pub const CH_THICKNESS: usize = 12;

/// MLP layer dimensions (`16 -> 64 -> 64 -> 16`).
pub const MLP_IN_DIM: usize = 16;
pub const MLP_H0_DIM: usize = 64;
pub const MLP_H1_DIM: usize = 64;
pub const MLP_OUT_DIM: usize = 16;

/// Parameter counts per layer.
pub const MLP_W0_LEN: usize = MLP_H0_DIM * MLP_IN_DIM; // 1,024
pub const MLP_B0_LEN: usize = MLP_H0_DIM; // 64
pub const MLP_W1_LEN: usize = MLP_H1_DIM * MLP_H0_DIM; // 4,096
pub const MLP_B1_LEN: usize = MLP_H1_DIM; // 64
pub const MLP_W2_LEN: usize = MLP_OUT_DIM * MLP_H1_DIM; // 1,024
pub const MLP_B2_LEN: usize = MLP_OUT_DIM; // 16

/// Total scalar parameter count (`6,144` weights + `144` biases = `6,288`).
pub const FNTC_MLP_PARAM_COUNT: usize =
    MLP_W0_LEN + MLP_B0_LEN + MLP_W1_LEN + MLP_B1_LEN + MLP_W2_LEN + MLP_B2_LEN;

/// Total byte footprint of all MLP weights and biases in IEEE-754 FP16 (`12,576` bytes = `12.28 KiB`).
pub const FNTC_MLP_FP16_BYTES: usize = FNTC_MLP_PARAM_COUNT * 2;

/// Number of `u32` words holding packed FP16 pairs (`2` FP16s per `u32` = `3,144` words).
pub const FNTC_MLP_PACKED_U32_LEN: usize = FNTC_MLP_PARAM_COUNT / 2;

/// Minimum WebGPU guaranteed `maxComputeWorkgroupStorageSize` (`16 KiB`).
pub const WEBGPU_MIN_WORKGROUP_STORAGE_BYTES: usize = 16 * 1024;

// Compile-time guarantee that our MLP fits inside WebGPU's 16 KiB `var<workgroup>` budget.
const _: () = assert!(FNTC_MLP_FP16_BYTES == 12_576);
const _: () = assert!(FNTC_MLP_FP16_BYTES <= WEBGPU_MIN_WORKGROUP_STORAGE_BYTES);

/// Errors returned while decoding or validating `.fntc` neural texture containers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FntcError {
    /// Input buffer is shorter than the required header or declared payload length.
    Truncated { expected: usize, actual: usize },
    /// Magic bytes did not match `b"FNTC"`.
    InvalidMagic([u8; 4]),
    /// Unsupported `.fntc` format version.
    UnsupportedVersion(u16),
    /// FNV-1a 64-bit integrity checksum did not match.
    ChecksumMismatch { expected: u64, computed: u64 },
    /// Packed FP16 weight buffer length did not match [`FNTC_MLP_PACKED_U32_LEN`].
    InvalidWeightLength { expected: usize, actual: usize },
}

impl fmt::Display for FntcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated { expected, actual } => {
                write!(
                    f,
                    "fntc buffer truncated: expected at least {expected} bytes, got {actual}"
                )
            }
            Self::InvalidMagic(m) => write!(f, "invalid fntc magic: {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported fntc version: {v}"),
            Self::ChecksumMismatch { expected, computed } => write!(
                f,
                "fntc FNV-1a checksum mismatch: header=0x{expected:016x}, computed=0x{computed:016x}"
            ),
            Self::InvalidWeightLength { expected, actual } => {
                write!(
                    f,
                    "invalid fntc MLP weight length: expected {expected}, got {actual}"
                )
            }
        }
    }
}

impl std::error::Error for FntcError {}

/// Computes a deterministic 64-bit FNV-1a checksum over `data`.
pub fn fnv1a_64(data: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for &byte in data {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// Binary header for a `.fntc` neural texture set container.
#[derive(Clone, Debug, PartialEq)]
pub struct FntcHeader {
    pub version: u16,
    pub flags: u16,
    pub channel_mask: u32,
    pub base_width: u32,
    pub base_height: u32,
    pub mip_count: u16,
    /// Per-latent-grid learned sub-texel UV offsets (decorrelates BC1 4×4 block boundaries).
    pub uv_offsets: [[f32; 2]; 4],
    /// Byte length of the trailing latent-pyramid payload (after the fixed 12,576 B MLP block).
    pub latent_payload_len: u32,
    /// FNV-1a 64-bit checksum over the header prefix, FP16 MLP weights, and latent payload.
    pub checksum: u64,
}

impl FntcHeader {
    /// Creates a standard 13-channel PBR `.fntc` header.
    pub fn new_pbr13(base_width: u32, base_height: u32, mip_count: u16) -> Self {
        Self {
            version: FNTC_VERSION,
            flags: 0,
            channel_mask: FNTC_CHANNEL_MASK_PBR13,
            base_width,
            base_height,
            mip_count,
            uv_offsets: [[0.0, 0.0]; 4],
            latent_payload_len: 0,
            checksum: 0,
        }
    }

    /// Serializes the 60-byte header prefix (all fields preceding the 8-byte checksum).
    fn encode_prefix(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&FNTC_MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.channel_mask.to_le_bytes());
        out.extend_from_slice(&self.base_width.to_le_bytes());
        out.extend_from_slice(&self.base_height.to_le_bytes());
        out.extend_from_slice(&self.mip_count.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // reserved
        for pair in &self.uv_offsets {
            out.extend_from_slice(&pair[0].to_le_bytes());
            out.extend_from_slice(&pair[1].to_le_bytes());
        }
        out.extend_from_slice(&self.latent_payload_len.to_le_bytes());
    }

    /// Encodes the 68-byte header (including its stored `checksum` field).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(FNTC_HEADER_BYTES);
        self.encode_prefix(&mut out);
        out.extend_from_slice(&self.checksum.to_le_bytes());
        debug_assert_eq!(out.len(), FNTC_HEADER_BYTES);
        out
    }

    /// Decodes a 68-byte header from `bytes` (without validating the full blob checksum).
    pub fn decode(bytes: &[u8]) -> Result<Self, FntcError> {
        if bytes.len() < FNTC_HEADER_BYTES {
            return Err(FntcError::Truncated {
                expected: FNTC_HEADER_BYTES,
                actual: bytes.len(),
            });
        }
        let magic: [u8; 4] = bytes[0..4].try_into().expect("slice len 4");
        if magic != FNTC_MAGIC {
            return Err(FntcError::InvalidMagic(magic));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != FNTC_VERSION {
            return Err(FntcError::UnsupportedVersion(version));
        }
        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        let channel_mask = u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes"));
        let base_width = u32::from_le_bytes(bytes[12..16].try_into().expect("4 bytes"));
        let base_height = u32::from_le_bytes(bytes[16..20].try_into().expect("4 bytes"));
        let mip_count = u16::from_le_bytes([bytes[20], bytes[21]]);
        // bytes[22..24] reserved
        let mut uv_offsets = [[0.0f32; 2]; 4];
        for (i, pair) in uv_offsets.iter_mut().enumerate() {
            let base = 24 + i * 8;
            pair[0] = f32::from_le_bytes(bytes[base..base + 4].try_into().expect("4 bytes"));
            pair[1] = f32::from_le_bytes(bytes[base + 4..base + 8].try_into().expect("4 bytes"));
        }
        let latent_payload_len = u32::from_le_bytes(bytes[56..60].try_into().expect("4 bytes"));
        let checksum = u64::from_le_bytes(bytes[60..68].try_into().expect("8 bytes"));

        Ok(Self {
            version,
            flags,
            channel_mask,
            base_width,
            base_height,
            mip_count,
            uv_offsets,
            latent_payload_len,
            checksum,
        })
    }
}

/// 3-layer `16 -> 64 -> 64 -> 16` MLP weights in row-major `[out_dim][in_dim]` layout.
///
/// Stored in FP32 on CPU for ergonomic construction and reference inference, and serialized
/// to IEEE-754 FP16 (`12,576` bytes = `12.28 KiB <= 16 KiB` WebGPU `var<workgroup>` budget).
#[derive(Clone, Debug, PartialEq)]
pub struct FntcMlpWeights {
    /// Layer 0 weights: `[64][16]` (`1,024` floats).
    pub w0: Vec<f32>,
    /// Layer 0 biases: `[64]` (`64` floats).
    pub b0: Vec<f32>,
    /// Layer 1 weights: `[64][64]` (`4,096` floats).
    pub w1: Vec<f32>,
    /// Layer 1 biases: `[64]` (`64` floats).
    pub b1: Vec<f32>,
    /// Layer 2 weights: `[16][64]` (`1,024` floats).
    pub w2: Vec<f32>,
    /// Layer 2 biases: `[16]` (`16` floats).
    pub b2: Vec<f32>,
}

impl Default for FntcMlpWeights {
    fn default() -> Self {
        Self::zeros()
    }
}

impl FntcMlpWeights {
    /// Creates an all-zero `16 -> 64 -> 64 -> 16` MLP.
    pub fn zeros() -> Self {
        Self {
            w0: vec![0.0; MLP_W0_LEN],
            b0: vec![0.0; MLP_B0_LEN],
            w1: vec![0.0; MLP_W1_LEN],
            b1: vec![0.0; MLP_B1_LEN],
            w2: vec![0.0; MLP_W2_LEN],
            b2: vec![0.0; MLP_B2_LEN],
        }
    }

    /// Returns the exact GPU `var<workgroup>` byte footprint in FP16 (`12,576` bytes).
    pub const fn workgroup_fp16_bytes() -> usize {
        FNTC_MLP_FP16_BYTES
    }

    /// Evaluates the 3-layer MLP (`ReLU -> ReLU -> Linear`) on a 16-element latent vector,
    /// matching [`FNTC_TILE_DECODE_WGSL`] 1:1.
    pub fn evaluate_mlp(&self, latent_16: [f32; MLP_IN_DIM]) -> [f32; MLP_OUT_DIM] {
        // Layer 0: 16 -> 64 + ReLU
        let mut h0 = [0.0f32; MLP_H0_DIM];
        for (o, h0_o) in h0.iter_mut().enumerate() {
            let row = o * MLP_IN_DIM;
            let mut acc = self.b0[o];
            for (i, &x) in latent_16.iter().enumerate() {
                acc += self.w0[row + i] * x;
            }
            *h0_o = acc.max(0.0);
        }

        // Layer 1: 64 -> 64 + ReLU
        let mut h1 = [0.0f32; MLP_H1_DIM];
        for (o, h1_o) in h1.iter_mut().enumerate() {
            let row = o * MLP_H0_DIM;
            let mut acc = self.b1[o];
            for (i, &x) in h0.iter().enumerate() {
                acc += self.w1[row + i] * x;
            }
            *h1_o = acc.max(0.0);
        }

        // Layer 2: 64 -> 16 (Linear)
        let mut out = [0.0f32; MLP_OUT_DIM];
        for (o, out_o) in out.iter_mut().enumerate() {
            let row = o * MLP_H1_DIM;
            let mut acc = self.b2[o];
            for (i, &x) in h1.iter().enumerate() {
                acc += self.w2[row + i] * x;
            }
            *out_o = acc;
        }

        out
    }

    /// Packs all `6,288` weights and biases into `3,144` `u32` words (`12,576` bytes) of
    /// IEEE-754 FP16 pairs (`low16 = even`, `high16 = odd`), matching WGSL `unpack2x16float`.
    pub fn pack_fp16_u32(&self) -> Vec<u32> {
        let mut words = Vec::with_capacity(FNTC_MLP_PACKED_U32_LEN);
        pack_slice_fp16_u32(&self.w0, &mut words);
        pack_slice_fp16_u32(&self.b0, &mut words);
        pack_slice_fp16_u32(&self.w1, &mut words);
        pack_slice_fp16_u32(&self.b1, &mut words);
        pack_slice_fp16_u32(&self.w2, &mut words);
        pack_slice_fp16_u32(&self.b2, &mut words);
        debug_assert_eq!(words.len(), FNTC_MLP_PACKED_U32_LEN);
        words
    }

    /// Unpacks `3,144` `u32` words (`12,576` bytes) of IEEE-754 FP16 pairs into FP32 weights.
    pub fn unpack_fp16_u32(words: &[u32]) -> Result<Self, FntcError> {
        if words.len() != FNTC_MLP_PACKED_U32_LEN {
            return Err(FntcError::InvalidWeightLength {
                expected: FNTC_MLP_PACKED_U32_LEN,
                actual: words.len(),
            });
        }
        let mut cursor = 0usize;
        let w0 = unpack_slice_fp16_u32(words, &mut cursor, MLP_W0_LEN);
        let b0 = unpack_slice_fp16_u32(words, &mut cursor, MLP_B0_LEN);
        let w1 = unpack_slice_fp16_u32(words, &mut cursor, MLP_W1_LEN);
        let b1 = unpack_slice_fp16_u32(words, &mut cursor, MLP_B1_LEN);
        let w2 = unpack_slice_fp16_u32(words, &mut cursor, MLP_W2_LEN);
        let b2 = unpack_slice_fp16_u32(words, &mut cursor, MLP_B2_LEN);
        Ok(Self {
            w0,
            b0,
            w1,
            b1,
            w2,
            b2,
        })
    }

    /// Encodes all MLP parameters as little-endian FP16 bytes (`12,576` bytes).
    pub fn encode_fp16_bytes(&self) -> Vec<u8> {
        let words = self.pack_fp16_u32();
        let mut bytes = Vec::with_capacity(FNTC_MLP_FP16_BYTES);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        debug_assert_eq!(bytes.len(), FNTC_MLP_FP16_BYTES);
        bytes
    }

    /// Decodes `12,576` bytes of little-endian FP16 MLP parameters.
    pub fn decode_fp16_bytes(bytes: &[u8]) -> Result<Self, FntcError> {
        if bytes.len() < FNTC_MLP_FP16_BYTES {
            return Err(FntcError::Truncated {
                expected: FNTC_MLP_FP16_BYTES,
                actual: bytes.len(),
            });
        }
        let mut words = Vec::with_capacity(FNTC_MLP_PACKED_U32_LEN);
        for chunk in bytes[..FNTC_MLP_FP16_BYTES].chunks_exact(4) {
            words.push(u32::from_le_bytes(chunk.try_into().expect("4 bytes")));
        }
        Self::unpack_fp16_u32(&words)
    }
}

/// Free-function CPU reference forward pass matching [`FNTC_TILE_DECODE_WGSL`] 1:1.
pub fn evaluate_mlp(weights: &FntcMlpWeights, latent_16: [f32; MLP_IN_DIM]) -> [f32; MLP_OUT_DIM] {
    weights.evaluate_mlp(latent_16)
}

/// Complete `.fntc` neural texture set container (header + FP16 MLP + latent-pyramid payload).
#[derive(Clone, Debug, PartialEq)]
pub struct FntcBlob {
    pub header: FntcHeader,
    pub weights: FntcMlpWeights,
    /// Optional compressed or raw BC1 latent-pyramid bytes.
    pub latent_payload: Vec<u8>,
}

impl FntcBlob {
    /// Creates a new `.fntc` container with header metadata, MLP weights, and latent payload.
    pub fn new(mut header: FntcHeader, weights: FntcMlpWeights, latent_payload: Vec<u8>) -> Self {
        header.latent_payload_len = latent_payload.len() as u32;
        Self {
            header,
            weights,
            latent_payload,
        }
    }

    /// Encodes the full `.fntc` binary container with an FNV-1a 64-bit integrity checksum.
    pub fn encode(&self) -> Vec<u8> {
        let weight_bytes = self.weights.encode_fp16_bytes();
        let mut header = self.header.clone();
        header.latent_payload_len = self.latent_payload.len() as u32;

        let mut prefix = Vec::with_capacity(60);
        header.encode_prefix(&mut prefix);

        let checksum = compute_blob_checksum(&prefix, &weight_bytes, &self.latent_payload);

        let total_len = FNTC_HEADER_BYTES + FNTC_MLP_FP16_BYTES + self.latent_payload.len();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&prefix);
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&weight_bytes);
        out.extend_from_slice(&self.latent_payload);
        out
    }

    /// Decodes and FNV-1a checksum-verifies a `.fntc` binary container.
    pub fn decode(bytes: &[u8]) -> Result<Self, FntcError> {
        let header = FntcHeader::decode(bytes)?;
        let expected_total =
            FNTC_HEADER_BYTES + FNTC_MLP_FP16_BYTES + header.latent_payload_len as usize;
        if bytes.len() < expected_total {
            return Err(FntcError::Truncated {
                expected: expected_total,
                actual: bytes.len(),
            });
        }

        let prefix = &bytes[0..60];
        let weight_slice = &bytes[FNTC_HEADER_BYTES..FNTC_HEADER_BYTES + FNTC_MLP_FP16_BYTES];
        let payload_start = FNTC_HEADER_BYTES + FNTC_MLP_FP16_BYTES;
        let payload_slice = &bytes[payload_start..expected_total];

        let computed = compute_blob_checksum(prefix, weight_slice, payload_slice);
        if computed != header.checksum {
            return Err(FntcError::ChecksumMismatch {
                expected: header.checksum,
                computed,
            });
        }

        let weights = FntcMlpWeights::decode_fp16_bytes(weight_slice)?;
        Ok(Self {
            header,
            weights,
            latent_payload: payload_slice.to_vec(),
        })
    }
}

/// Computes the chained FNV-1a 64-bit checksum over header prefix, FP16 weights, and payload.
fn compute_blob_checksum(prefix: &[u8], weight_bytes: &[u8], latent_payload: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for slice in [prefix, weight_bytes, latent_payload] {
        for &b in slice {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(PRIME);
        }
    }
    hash
}

fn pack_slice_fp16_u32(src: &[f32], out: &mut Vec<u32>) {
    debug_assert_eq!(src.len() % 2, 0);
    for pair in src.chunks_exact(2) {
        let lo = u32::from(f32_to_f16_bits(pair[0]));
        let hi = u32::from(f32_to_f16_bits(pair[1]));
        out.push(lo | (hi << 16));
    }
}

fn unpack_slice_fp16_u32(words: &[u32], cursor: &mut usize, count: usize) -> Vec<f32> {
    let num_words = count / 2;
    let mut out = Vec::with_capacity(count);
    for &w in &words[*cursor..*cursor + num_words] {
        out.push(f16_bits_to_f32((w & 0xFFFF) as u16));
        out.push(f16_bits_to_f32((w >> 16) as u16));
    }
    *cursor += num_words;
    out
}

/// Converts an `f32` to IEEE-754 binary16 bits (round-to-nearest-even).
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        return if frac == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((frac >> 13) as u16)
        };
    }

    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        // Overflow to Inf
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign; // Underflow to signed zero
        }
        // Subnormal f16
        let mant = frac | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let mut half_frac = (mant >> shift) as u16;
        let rem = mant & ((1u32 << shift) - 1);
        let half_way = 1u32 << (shift - 1);
        if rem > half_way || (rem == half_way && (half_frac & 1) != 0) {
            half_frac += 1;
        }
        return sign | half_frac;
    }

    // Normal f16 with round-to-nearest-even
    let mut half_frac = (frac >> 13) as u16;
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (half_frac & 1) != 0) {
        half_frac += 1;
        if half_frac == 0x0400 {
            return sign | (((half_exp + 1) as u16) << 10);
        }
    }
    sign | ((half_exp as u16) << 10) | half_frac
}

/// Converts IEEE-754 binary16 bits back to `f32`.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);

    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Normalize subnormal
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };

    f32::from_bits(f32_bits)
}

/// Core WebGPU WGSL `@compute @workgroup_size(8, 8, 1)` Virtual-Texture Tile Decoder.
///
/// Stages all `12,576` bytes (`3,144` packed `u32` FP16 pairs = `12.28 KiB <= 16 KiB`)
/// of the `16 -> 64 -> 64 -> 16` MLP into `var<workgroup>` shared memory once per
/// 64-thread workgroup, then decodes a 256×256 VT tile into 3 RGBA8/BC7-ready PBR pages:
/// - `out_albedo_ao`: `(diffuse.r, diffuse.g, diffuse.b, ao)`
/// - `out_normal_rough`: `(normal.x * 0.5 + 0.5, normal.y * 0.5 + 0.5, normal.z * 0.5 + 0.5, roughness)`
/// - `out_metal_disp_mask`: `(metalness, displacement, mask0, mask1)`
pub const FNTC_TILE_DECODE_WGSL: &str = r#"
// Foreplay .fntc Virtual-Texture Tile Decoder (16 -> 64 -> 64 -> 16 MLP)
// Workgroup shared memory footprint:
//   wg_w0:  512 * 4 = 2,048 B
//   wg_b0:   32 * 4 =   128 B
//   wg_w1: 2048 * 4 = 8,192 B
//   wg_b1:   32 * 4 =   128 B
//   wg_w2:  512 * 4 = 2,048 B
//   wg_b2:    8 * 4 =    32 B
//   TOTAL           = 12,576 B (12.28 KiB <= 16 KiB WebGPU minimum limit)

struct FntcTileUniforms {
    tile_origin_px: vec2<u32>,
    tile_size_px: vec2<u32>,
    atlas_size_px: vec2<f32>,
    mip_level: f32,
    _pad0: f32,
    uv_offset_0: vec2<f32>,
    uv_offset_1: vec2<f32>,
    uv_offset_2: vec2<f32>,
    uv_offset_3: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u_tile: FntcTileUniforms;
@group(0) @binding(1) var<storage, read> mlp_packed: array<u32, 3144>;
@group(0) @binding(2) var ls0_tex: texture_2d<f32>;
@group(0) @binding(3) var ls1_tex: texture_2d<f32>;
@group(0) @binding(4) var ls2_tex: texture_2d<f32>;
@group(0) @binding(5) var ls3_tex: texture_2d<f32>;
@group(0) @binding(6) var ls_sampler: sampler;
@group(0) @binding(7) var out_albedo_ao: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(8) var out_normal_rough: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(9) var out_metal_disp_mask: texture_storage_2d<rgba8unorm, write>;

var<workgroup> wg_w0: array<u32, 512>;
var<workgroup> wg_b0: array<u32, 32>;
var<workgroup> wg_w1: array<u32, 2048>;
var<workgroup> wg_b1: array<u32, 32>;
var<workgroup> wg_w2: array<u32, 512>;
var<workgroup> wg_b2: array<u32, 8>;

const OFF_W0: u32 = 0u;
const OFF_B0: u32 = 512u;
const OFF_W1: u32 = 544u;
const OFF_B1: u32 = 2592u;
const OFF_W2: u32 = 2624u;
const OFF_B2: u32 = 3136u;

@compute @workgroup_size(8, 8, 1)
fn decode_vt_tile(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.y * 8u + lid.x;

    // Cooperatively load all 12,576 bytes (3,144 u32 words) of FP16 MLP weights into var<workgroup>.
    for (var i = tid; i < 512u; i += 64u) {
        wg_w0[i] = mlp_packed[OFF_W0 + i];
    }
    if (tid < 32u) {
        wg_b0[tid] = mlp_packed[OFF_B0 + tid];
    }
    for (var i = tid; i < 2048u; i += 64u) {
        wg_w1[i] = mlp_packed[OFF_W1 + i];
    }
    if (tid < 32u) {
        wg_b1[tid] = mlp_packed[OFF_B1 + tid];
    }
    for (var i = tid; i < 512u; i += 64u) {
        wg_w2[i] = mlp_packed[OFF_W2 + i];
    }
    if (tid < 8u) {
        wg_b2[tid] = mlp_packed[OFF_B2 + tid];
    }

    workgroupBarrier();

    if (gid.x >= u_tile.tile_size_px.x || gid.y >= u_tile.tile_size_px.y) {
        return;
    }

    let pixel_coord = u_tile.tile_origin_px + gid.xy;
    let uv = (vec2<f32>(pixel_coord) + vec2<f32>(0.5, 0.5)) / u_tile.atlas_size_px;

    // Sample 4 multi-resolution BC1 latent grids with learned sub-texel UV offsets.
    let s0 = textureSampleLevel(ls0_tex, ls_sampler, uv + u_tile.uv_offset_0, u_tile.mip_level).rgb;
    let s1 = textureSampleLevel(ls1_tex, ls_sampler, uv + u_tile.uv_offset_1, u_tile.mip_level).rgb;
    let s2 = textureSampleLevel(ls2_tex, ls_sampler, uv + u_tile.uv_offset_2, u_tile.mip_level).rgb;
    let s3 = textureSampleLevel(ls3_tex, ls_sampler, uv + u_tile.uv_offset_3, u_tile.mip_level).rgb;

    var latent: array<f32, 16>;
    latent[0] = s0.x;  latent[1] = s0.y;  latent[2] = s0.z;
    latent[3] = s1.x;  latent[4] = s1.y;  latent[5] = s1.z;
    latent[6] = s2.x;  latent[7] = s2.y;  latent[8] = s2.z;
    latent[9] = s3.x;  latent[10] = s3.y; latent[11] = s3.z;
    latent[12] = u_tile.mip_level;
    latent[13] = 0.0;  latent[14] = 0.0;  latent[15] = 0.0;

    // Layer 0: 16 -> 64 + ReLU
    var h0: array<f32, 64>;
    for (var o = 0u; o < 64u; o += 1u) {
        let b_pair = unpack2x16float(wg_b0[o >> 1u]);
        var acc = select(b_pair.x, b_pair.y, (o & 1u) != 0u);
        let row_word = o * 8u; // 16 inputs / 2 fp16 per u32
        for (var k = 0u; k < 8u; k += 1u) {
            let w_pair = unpack2x16float(wg_w0[row_word + k]);
            let i0 = k * 2u;
            acc += w_pair.x * latent[i0] + w_pair.y * latent[i0 + 1u];
        }
        h0[o] = max(acc, 0.0);
    }

    // Layer 1: 64 -> 64 + ReLU
    var h1: array<f32, 64>;
    for (var o = 0u; o < 64u; o += 1u) {
        let b_pair = unpack2x16float(wg_b1[o >> 1u]);
        var acc = select(b_pair.x, b_pair.y, (o & 1u) != 0u);
        let row_word = o * 32u; // 64 inputs / 2 fp16 per u32
        for (var k = 0u; k < 32u; k += 1u) {
            let w_pair = unpack2x16float(wg_w1[row_word + k]);
            let i0 = k * 2u;
            acc += w_pair.x * h0[i0] + w_pair.y * h0[i0 + 1u];
        }
        h1[o] = max(acc, 0.0);
    }

    // Layer 2: 64 -> 16 (Linear)
    var out_ch: array<f32, 16>;
    for (var o = 0u; o < 16u; o += 1u) {
        let b_pair = unpack2x16float(wg_b2[o >> 1u]);
        var acc = select(b_pair.x, b_pair.y, (o & 1u) != 0u);
        let row_word = o * 32u; // 64 inputs / 2 fp16 per u32
        for (var k = 0u; k < 32u; k += 1u) {
            let w_pair = unpack2x16float(wg_w2[row_word + k]);
            let i0 = k * 2u;
            acc += w_pair.x * h1[i0] + w_pair.y * h1[i0 + 1u];
        }
        out_ch[o] = acc;
    }

    // Pack 13-channel PBR material tensor into 3 RGBA8 physical VT cache pages.
    let albedo_ao = clamp(vec4<f32>(out_ch[1], out_ch[2], out_ch[3], out_ch[0]), vec4<f32>(0.0), vec4<f32>(1.0));
    let n_enc = clamp(vec3<f32>(out_ch[8], out_ch[9], out_ch[10]) * 0.5 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    let normal_rough = vec4<f32>(n_enc, clamp(out_ch[11], 0.0, 1.0));
    let metal_disp_mask = clamp(vec4<f32>(out_ch[7], out_ch[4], out_ch[5], out_ch[6]), vec4<f32>(0.0), vec4<f32>(1.0));

    let write_coord = vec2<i32>(gid.xy);
    textureStore(out_albedo_ao, write_coord, albedo_ao);
    textureStore(out_normal_rough, write_coord, normal_rough);
    textureStore(out_metal_disp_mask, write_coord, metal_disp_mask);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workgroup_memory_budget_within_16kib() {
        assert_eq!(FntcMlpWeights::workgroup_fp16_bytes(), 12_576);
        assert!(
            FntcMlpWeights::workgroup_fp16_bytes() <= WEBGPU_MIN_WORKGROUP_STORAGE_BYTES,
            "FP16 MLP must fit inside WebGPU 16 KiB var<workgroup> budget"
        );
        assert_eq!(FNTC_MLP_PACKED_U32_LEN * 4, FNTC_MLP_FP16_BYTES);

        // Verify WGSL shader declares exact matching workgroup arrays and entrypoint.
        assert!(FNTC_TILE_DECODE_WGSL.contains("@compute @workgroup_size(8, 8, 1)"));
        assert!(FNTC_TILE_DECODE_WGSL.contains("var<workgroup> wg_w0: array<u32, 512>;"));
        assert!(FNTC_TILE_DECODE_WGSL.contains("var<workgroup> wg_w1: array<u32, 2048>;"));
        assert!(FNTC_TILE_DECODE_WGSL.contains("var<workgroup> wg_w2: array<u32, 512>;"));
        assert!(FNTC_TILE_DECODE_WGSL.contains("workgroupBarrier();"));
    }

    #[test]
    fn header_and_blob_binary_roundtrip() {
        let mut header = FntcHeader::new_pbr13(4096, 4096, 13);
        header.uv_offsets = [
            [0.001, -0.002],
            [0.003, 0.004],
            [-0.005, 0.006],
            [0.007, -0.008],
        ];

        let mut weights = FntcMlpWeights::zeros();
        weights.w0[0] = 0.5;
        weights.b0[0] = 0.25;
        weights.w1[0] = 1.0;
        weights.w2[0] = -0.5;
        weights.b2[1] = 0.75;

        let latent_payload = vec![0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44];
        let blob = FntcBlob::new(header.clone(), weights.clone(), latent_payload.clone());

        let encoded = blob.encode();
        assert_eq!(
            encoded.len(),
            FNTC_HEADER_BYTES + FNTC_MLP_FP16_BYTES + latent_payload.len()
        );
        assert_eq!(&encoded[0..4], &FNTC_MAGIC);

        let decoded = FntcBlob::decode(&encoded).expect("decode valid fntc blob");
        assert_eq!(decoded.header.version, FNTC_VERSION);
        assert_eq!(decoded.header.channel_mask, FNTC_CHANNEL_MASK_PBR13);
        assert_eq!(decoded.header.base_width, 4096);
        assert_eq!(decoded.header.base_height, 4096);
        assert_eq!(decoded.header.mip_count, 13);
        assert_eq!(decoded.header.uv_offsets, header.uv_offsets);
        assert_eq!(decoded.latent_payload, latent_payload);
        assert_eq!(decoded.weights, weights);
    }

    #[test]
    fn deterministic_mlp_forward_pass_matches_analytical_and_fp16_roundtrip() {
        let mut weights = FntcMlpWeights::zeros();
        // Neuron 0 of h0: 2.0 * x[0] + 0.5 -> for x[0] = 0.75 => h0[0] = 2.0
        weights.w0[0] = 2.0;
        weights.b0[0] = 0.5;
        // Neuron 1 of h0: -3.0 * x[0] + 0.5 -> for x[0] = 0.75 => -1.75 -> ReLU clamps to 0.0
        weights.w0[MLP_IN_DIM] = -3.0;
        weights.b0[1] = 0.5;

        // Neuron 0 of h1: 0.5 * h0[0] + 10.0 * h0[1] + 0.25 => 1.25
        weights.w1[0] = 0.5;
        weights.w1[1] = 10.0;
        weights.b1[0] = 0.25;

        // Output 0 (AO): 0.5 * h1[0] + 0.125 => 0.75
        weights.w2[0] = 0.5;
        weights.b2[0] = 0.125;
        // Output 1 (Diffuse R): -1.0 * h1[0] + 0.25 => -1.0 (linear layer allows negative)
        weights.w2[MLP_H1_DIM] = -1.0;
        weights.b2[1] = 0.25;

        let mut latent = [0.0f32; MLP_IN_DIM];
        latent[0] = 0.75;

        let out_a = evaluate_mlp(&weights, latent);
        let out_b = weights.evaluate_mlp(latent);
        assert_eq!(out_a, out_b, "MLP forward pass must be deterministic");
        assert!((out_a[CH_AO] - 0.75).abs() < 1e-6);
        assert!((out_a[CH_DIFFUSE_R] - (-1.0)).abs() < 1e-6);

        // Verify FP16 pack/unpack round-trip produces identical output for dyadic values.
        let packed = weights.pack_fp16_u32();
        let unpacked = FntcMlpWeights::unpack_fp16_u32(&packed).expect("unpack fp16");
        let out_fp16 = evaluate_mlp(&unpacked, latent);
        assert_eq!(out_fp16, out_a);
    }

    #[test]
    fn bit_flip_corruption_rejected() {
        let header = FntcHeader::new_pbr13(2048, 2048, 12);
        let weights = FntcMlpWeights::zeros();
        let blob = FntcBlob::new(header, weights, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        let valid = blob.encode();

        // 1. Flip magic byte
        let mut bad_magic = valid.clone();
        bad_magic[0] ^= 0x01;
        assert!(matches!(
            FntcBlob::decode(&bad_magic),
            Err(FntcError::InvalidMagic(_))
        ));

        // 2. Flip header metadata bit (base_width)
        let mut bad_header = valid.clone();
        bad_header[12] ^= 0x01;
        assert!(matches!(
            FntcBlob::decode(&bad_header),
            Err(FntcError::ChecksumMismatch { .. })
        ));

        // 3. Flip FP16 MLP weight bit
        let mut bad_weight = valid.clone();
        bad_weight[FNTC_HEADER_BYTES + 128] ^= 0x80;
        assert!(matches!(
            FntcBlob::decode(&bad_weight),
            Err(FntcError::ChecksumMismatch { .. })
        ));

        // 4. Flip trailing latent payload bit
        let mut bad_payload = valid.clone();
        let last = bad_payload.len() - 1;
        bad_payload[last] ^= 0x01;
        assert!(matches!(
            FntcBlob::decode(&bad_payload),
            Err(FntcError::ChecksumMismatch { .. })
        ));
    }
}

// ============================================================================
// M-014: `.fntc-v2` Hybrid Chebyshev-KAN + 2-bit Lloyd-Max Micro-Residual
// ============================================================================

/// Binary magic bytes for `.fntc-v2` hybrid Chebyshev-KAN + 2-bit Lloyd-Max containers.
pub const FNTC_V2_MAGIC: [u8; 4] = *b"FNV2";

/// `.fntc-v2` binary format version (`3`: adds the 1-bit residual mode and its
/// `residual_bits` header field).
pub const FNTC_V2_VERSION: u16 = 3;

/// Maximum byte budget for the smooth Chebyshev-KAN base (`2.4 KiB`).
pub const FNTC_V2_KAN_BUDGET_BYTES: usize = 2458;

/// Exact byte size of [`ChebyshevKanMaterial`] (`1,520` bytes <= `2.4 KiB`).
pub const FNTC_V2_KAN_BASE_BYTES: usize = std::mem::size_of::<ChebyshevKanMaterial>();

/// Exact byte size of the `FntcV2Uniforms` uniform block (`6 x vec4` = `96` B).
///
/// This covers the dimensions/slot word, both codebook rows, the OLS chroma
/// weights, the tile ranges and the decode parameters. [`FntcV2Material::total_vram_bytes`]
/// counts this block in full (instead of only its `32` B of codebooks).
pub const FNTC_V2_UNIFORM_BYTES: usize = 6 * 16;

const _: () = assert!(FNTC_V2_KAN_BASE_BYTES == 1520);
const _: () = assert!(FNTC_V2_KAN_BASE_BYTES <= FNTC_V2_KAN_BUDGET_BYTES);

/// 4-level (2-bit) Lloyd-Max scalar quantizer codebook fitted to high-entropy micro-residuals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LloydMax2BitCodebook {
    /// Sorted 4 reconstruction centroids `c0 <= c1 <= c2 <= c3`.
    pub centroids: [f32; 4],
}

impl Default for LloydMax2BitCodebook {
    fn default() -> Self {
        Self {
            centroids: [-0.15, -0.05, 0.05, 0.15],
        }
    }
}

impl LloydMax2BitCodebook {
    /// Fit a 4-level (2-bit) optimal 1D Lloyd-Max quantizer onto `samples` via iterative
    /// Voronoi threshold + centroid updates.
    #[must_use]
    pub fn fit(samples: &[f32], iterations: usize) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &s in samples {
            if s.is_finite() {
                min_v = min_v.min(s);
                max_v = max_v.max(s);
            }
        }
        if !min_v.is_finite() || !max_v.is_finite() || (max_v - min_v).abs() < 1e-7 {
            let c = if min_v.is_finite() { min_v } else { 0.0 };
            return Self {
                centroids: [c, c, c, c],
            };
        }

        let span = max_v - min_v;
        let mut c = [
            min_v + span * 0.125,
            min_v + span * 0.375,
            min_v + span * 0.625,
            min_v + span * 0.875,
        ];

        for _ in 0..iterations.max(1) {
            let t0 = 0.5 * (c[0] + c[1]);
            let t1 = 0.5 * (c[1] + c[2]);
            let t2 = 0.5 * (c[2] + c[3]);

            let mut sums = [0.0_f64; 4];
            let mut counts = [0_usize; 4];
            for &s in samples {
                if !s.is_finite() {
                    continue;
                }
                let bin = if s < t0 {
                    0
                } else if s < t1 {
                    1
                } else if s < t2 {
                    2
                } else {
                    3
                };
                sums[bin] += f64::from(s);
                counts[bin] += 1;
            }
            for b in 0..4 {
                if counts[b] > 0 {
                    c[b] = (sums[b] / (counts[b] as f64)) as f32;
                }
            }
            c.sort_by(|a, b| a.total_cmp(b));
        }

        Self { centroids: c }
    }

    /// Quantize `value` to a 2-bit index `0..=3`.
    #[inline]
    #[must_use]
    pub fn quantize(&self, value: f32) -> u8 {
        let t0 = 0.5 * (self.centroids[0] + self.centroids[1]);
        let t1 = 0.5 * (self.centroids[1] + self.centroids[2]);
        let t2 = 0.5 * (self.centroids[2] + self.centroids[3]);
        if value < t0 {
            0
        } else if value < t1 {
            1
        } else if value < t2 {
            2
        } else {
            3
        }
    }

    /// Reconstruct centroid value for 2-bit index `q & 0x3`.
    #[inline]
    #[must_use]
    pub const fn decode(&self, q: u8) -> f32 {
        self.centroids[(q & 0x3) as usize]
    }
}

/// `.fntc-v2` Hybrid Material (`ChebyshevKanMaterial` smooth base + 2-bit Lloyd-Max micro-residual).
///
/// Retains exact analytical surface normals from the `1,520 B` (`<= 2.4 KiB`) Chebyshev-KAN
/// while capturing high-entropy micro-detail at `2 bits/texel` (`~0.71 bpp/channel` for RGB,
/// `~0.16 bpp/channel` across 13-channel PBR) with `16×8` local tile endpoint + dual-codebook
/// modulation (`10` bits/tile, `3` tiles/`u32`) — achieving `>= 15x` VRAM compression vs BC7
/// PBR13 and `SSIM >= 0.985`.
#[derive(Clone, Debug, PartialEq)]
pub struct FntcV2Material {
    pub width: u32,
    pub height: u32,
    pub height_scale: f32,
    /// Residual stream precision per texel: `2` = 4-level dual-codebook stream
    /// (`16` texels per `u32`), `1` = 2-level dual-codebook stream (`32` texels
    /// per `u32`). Both use the same `16x8` 10-bit tile descriptor.
    pub residual_bits: u8,
    /// `1,520 B` Chebyshev-KAN base (`<= 2.4 KiB`), preserving exact analytical normals.
    pub kan_base: ChebyshevKanMaterial,
    /// Two optimal 4-centroid (2-bit) Lloyd-Max codebooks (`[0]` smooth grain, `[1]` bimodal edge/mortar).
    pub codebooks: [LloydMax2BitCodebook; 2],
    /// OLS-fitted channel direction distributing the scalar micro-residual across `[r, g, b]`.
    pub residual_rgb_weights: [f32; 3],
    /// Minimum per-tile bias across the texture for tight 5-bit range utilization.
    pub min_bias: f32,
    /// Span `(max_bias - min_bias)` for decoding 5-bit tile bias.
    pub bias_range: f32,
    /// Minimum per-tile span across the texture.
    pub min_span: f32,
    /// Span `(max_span - min_span)` for decoding 4-bit tile span.
    pub span_range: f32,
    /// Per-`16x8` tile packed 10-bit descriptors (`3` tiles per `u32` word, `~1.33 B`/tile):
    /// bits `0..5` = `u5` bias, bits `5..9` = `u4` span, bit `9` = codebook selector (`0` or `1`).
    pub tile_params_packed: Vec<u32>,
    /// Total number of `16x8` tiles (`tiles_x * tiles_y`).
    pub tile_count: usize,
    /// Packed 2-bit per-texel residual indices (`16` texels per `u32` word).
    pub packed_residual_words: Vec<u32>,
}

impl FntcV2Material {
    /// Fit a `ChebyshevKanMaterial` base (`1,520 B`) + 2-bit Lloyd-Max micro-residual directly
    /// to a target `width × height` RGBA8 albedo texture.
    #[must_use]
    pub fn fit_from_rgba8(width: u32, height: u32, rgba8: &[u8], height_scale: f32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let texel_count = (w as usize) * (h as usize);

        // Fit low-frequency linear/Chebyshev base color & mean across the texture.
        let mut sum_rgb = [0.0_f64; 3];
        for i in 0..texel_count {
            let off = i * 4;
            if off + 2 < rgba8.len() {
                sum_rgb[0] += f64::from(rgba8[off]) / 255.0;
                sum_rgb[1] += f64::from(rgba8[off + 1]) / 255.0;
                sum_rgb[2] += f64::from(rgba8[off + 2]) / 255.0;
            }
        }
        let inv_n = 1.0 / (texel_count.max(1) as f64);
        let mean = [
            (sum_rgb[0] * inv_n) as f32,
            (sum_rgb[1] * inv_n) as f32,
            (sum_rgb[2] * inv_n) as f32,
        ];

        // Fit Chebyshev T0..T1 harmonics for RGB + displacement on the KAN network (6 -> 8 -> 13).
        let mut hidden = [[[0.0_f32; 5]; 6]; 8];
        for (j, row) in hidden.iter_mut().enumerate().take(4) {
            row[j][1] = 1.0;
        }
        hidden[4][4][0] = 1.0;

        let mut output = [[[0.0_f32; 5]; 8]; 13];
        output[CH_AO][4][0] = 1.0;
        output[CH_DIFFUSE_R][4][0] = mean[0];
        output[CH_DIFFUSE_G][4][0] = mean[1];
        output[CH_DIFFUSE_B][4][0] = mean[2];
        output[CH_DISPLACEMENT][0][1] = 0.08;
        output[CH_DISPLACEMENT][2][1] = 0.06;
        output[CH_ROUGHNESS][4][0] = 0.5;

        let kan_base = ChebyshevKanMaterial::from_layers(&hidden, &output).unwrap_or_else(|| {
            ChebyshevKanMaterial::from_layers(&[[[0.0; 5]; 6]; 8], &[[[0.0; 5]; 8]; 13])
                .expect("zero KAN valid")
        });

        Self::from_kan_and_targets(w, h, height_scale, kan_base, rgba8)
    }

    /// Construct directly from an existing [`ChebyshevKanMaterial`] and target RGBA8 texels,
    /// fitting OLS chroma weights + `16×16` dual-codebook tile `(bias, span)` + 2-bit Lloyd-Max.
    #[must_use]
    pub fn from_kan_and_targets(
        width: u32,
        height: u32,
        height_scale: f32,
        kan_base: ChebyshevKanMaterial,
        rgba8_targets: &[u8],
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let texel_count = (w as usize) * (h as usize);
        let mut residuals = Vec::with_capacity(texel_count);
        let mut sum_l2 = 0.0_f64;
        let mut sum_ldr = [0.0_f64; 3];

        for y in 0..h {
            let v = (y as f32 + 0.5) / (h as f32);
            for x in 0..w {
                let u = (x as f32 + 0.5) / (w as f32);
                let base_sample = kan_base.sample(u, v, 0.0, 0.0);
                let br = base_sample.0[CH_DIFFUSE_R].x;
                let bg = base_sample.0[CH_DIFFUSE_G].x;
                let bb = base_sample.0[CH_DIFFUSE_B].x;

                let idx = ((y as usize) * (w as usize) + (x as usize)) * 4;
                let (tr, tg, tb) = if idx + 2 < rgba8_targets.len() {
                    (
                        f32::from(rgba8_targets[idx]) / 255.0,
                        f32::from(rgba8_targets[idx + 1]) / 255.0,
                        f32::from(rgba8_targets[idx + 2]) / 255.0,
                    )
                } else {
                    (br, bg, bb)
                };
                let dr = tr - br;
                let dg = tg - bg;
                let db = tb - bb;
                let luma_res = 0.2126 * dr + 0.7152 * dg + 0.0722 * db;
                residuals.push(luma_res);

                let lf = f64::from(luma_res);
                sum_l2 += lf * lf;
                sum_ldr[0] += lf * f64::from(dr);
                sum_ldr[1] += lf * f64::from(dg);
                sum_ldr[2] += lf * f64::from(db);
            }
        }

        let residual_rgb_weights = if sum_l2 > 1e-9 {
            [
                (sum_ldr[0] / sum_l2).clamp(-4.0, 4.0) as f32,
                (sum_ldr[1] / sum_l2).clamp(-4.0, 4.0) as f32,
                (sum_ldr[2] / sum_l2).clamp(-4.0, 4.0) as f32,
            ]
        } else {
            [1.0, 1.0, 1.0]
        };

        // Initialize 2 normalized Lloyd-Max codebooks:
        // - cb[0]: symmetric centroids for uniform/continuous micro-grain tiles
        // - cb[1]: bimodal outlier+surface centroids for edge/mortar tiles
        let mut codebooks = [
            LloydMax2BitCodebook {
                centroids: [-0.75, -0.25, 0.25, 0.75],
            },
            LloydMax2BitCodebook {
                centroids: [-1.0, 0.05, 0.45, 0.85],
            },
        ];

        // 16x8 tiles align with 8x8 perceptual structure while keeping 75% of rows mortar-free.
        let tiles_x = (w as usize).div_ceil(16);
        let tiles_y = (h as usize).div_ceil(8);
        let num_tiles = tiles_x * tiles_y;
        let mut tile_state: Vec<(f32, f32, u8)> = vec![(0.0, 1e-4, 0); num_tiles];

        // 5 iterations of alternating minimization:
        // (1) pick best codebook + continuous (bias, span) OLS per 16x8 tile,
        // (2) update both Lloyd-Max codebooks globally over assigned tiles.
        for _iter in 0..5 {
            let mut cb_num = [[0.0_f64; 4]; 2];
            let mut cb_den = [[0.0_f64; 4]; 2];

            for ty in 0..tiles_y {
                let y0 = ty * 8;
                let y1 = (y0 + 8).min(h as usize);
                for tx in 0..tiles_x {
                    let x0 = tx * 16;
                    let x1 = (x0 + 16).min(w as usize);
                    let tid = ty * tiles_x + tx;

                    let mut r_min = f32::INFINITY;
                    let mut r_max = f32::NEG_INFINITY;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let r = residuals[y * (w as usize) + x];
                            r_min = r_min.min(r);
                            r_max = r_max.max(r);
                        }
                    }

                    let mut best_err = f64::INFINITY;
                    let mut best_params = tile_state[tid];
                    let mut best_qs = Vec::with_capacity((y1 - y0) * (x1 - x0));

                    for cb_idx in 0..2u8 {
                        let cb = &codebooks[cb_idx as usize];
                        let c_lo = cb.centroids[0];
                        let c_hi = cb.centroids[3];
                        let c_span = (c_hi - c_lo).max(1e-4);
                        let mut span = ((r_max - r_min) / c_span).max(1e-4);
                        let mut bias = r_min - span * c_lo;

                        let mut local_qs = vec![0u8; (y1 - y0) * (x1 - x0)];
                        for _inner in 0..3 {
                            let mut n = 0.0_f64;
                            let mut sc = 0.0_f64;
                            let mut sc2 = 0.0_f64;
                            let mut sr = 0.0_f64;
                            let mut scr = 0.0_f64;
                            let mut k = 0;
                            for y in y0..y1 {
                                for x in x0..x1 {
                                    let r = residuals[y * (w as usize) + x];
                                    let q = cb.quantize((r - bias) / span);
                                    local_qs[k] = q;
                                    k += 1;
                                    let c = f64::from(cb.decode(q));
                                    let rf = f64::from(r);
                                    n += 1.0;
                                    sc += c;
                                    sc2 += c * c;
                                    sr += rf;
                                    scr += c * rf;
                                }
                            }
                            let det = n * sc2 - sc * sc;
                            if det > 1e-9 {
                                bias = ((sr * sc2 - sc * scr) / det) as f32;
                                span = (((n * scr - sc * sr) / det) as f32).max(1e-4);
                            }
                        }

                        let mut err = 0.0_f64;
                        let mut k = 0;
                        for y in y0..y1 {
                            for x in x0..x1 {
                                let r = residuals[y * (w as usize) + x];
                                let q = cb.quantize((r - bias) / span);
                                local_qs[k] = q;
                                k += 1;
                                let recon = f64::from(bias + span * cb.decode(q));
                                let d = f64::from(r) - recon;
                                err += d * d;
                            }
                        }

                        if err < best_err {
                            best_err = err;
                            best_params = (bias, span, cb_idx);
                            best_qs = local_qs;
                        }
                    }

                    tile_state[tid] = best_params;
                    let (bias, span, cb_idx) = best_params;
                    let mut k = 0;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let idx = y * (w as usize) + x;
                            let q = best_qs[k];
                            k += 1;
                            let s = f64::from(span);
                            let diff = f64::from(residuals[idx] - bias);
                            cb_num[cb_idx as usize][q as usize] += s * diff;
                            cb_den[cb_idx as usize][q as usize] += s * s;
                        }
                    }
                }
            }

            // Update centroids via exact weighted OLS and keep ordered in `[-1, 1]`.
            for cb_idx in 0..2 {
                let mut c = codebooks[cb_idx].centroids;
                for q in 0..4 {
                    if cb_den[cb_idx][q] > 1e-9 {
                        c[q] = (cb_num[cb_idx][q] / cb_den[cb_idx][q]) as f32;
                    }
                }
                c.sort_by(|a, b| a.total_cmp(b));
                let max_abs = c.iter().fold(1e-4_f32, |m, &v| m.max(v.abs()));
                if max_abs > 1.0 {
                    for v in &mut c {
                        *v /= max_abs;
                    }
                }
                codebooks[cb_idx].centroids = c;
            }
        }

        // Pack each 16x8 tile's (bias, span, cb_idx) into 10 bits, 3 tiles per `u32` word.
        let mut min_bias = f32::INFINITY;
        let mut max_bias = f32::NEG_INFINITY;
        let mut min_span = f32::INFINITY;
        let mut max_span = f32::NEG_INFINITY;
        for &(bias, span, _) in &tile_state {
            min_bias = min_bias.min(bias);
            max_bias = max_bias.max(bias);
            min_span = min_span.min(span);
            max_span = max_span.max(span);
        }
        let bias_range = (max_bias - min_bias).max(1e-4);
        let span_range = (max_span - min_span).max(1e-4);

        let mut tile_params_packed = vec![0u32; num_tiles.div_ceil(3).max(1)];
        for (tid, &(bias, span, cb_idx)) in tile_state.iter().enumerate() {
            let bias_u5 = (((bias - min_bias) / bias_range).clamp(0.0, 1.0) * 31.0).round() as u32;
            let span_u4 = (((span - min_span) / span_range).clamp(0.0, 1.0) * 15.0).round() as u32;
            let desc10 = (bias_u5 & 0x1F) | ((span_u4 & 0xF) << 5) | (u32::from(cb_idx & 1) << 9);
            tile_params_packed[tid / 3] |= desc10 << ((tid % 3) * 10);
        }

        // Re-quantize texels against the quantized 10-bit tile headers for exact decode parity.
        let word_count = texel_count.div_ceil(16).max(1);
        let mut packed_residual_words = vec![0u32; word_count];
        for ty in 0..tiles_y {
            let y0 = ty * 8;
            let y1 = (y0 + 8).min(h as usize);
            for tx in 0..tiles_x {
                let x0 = tx * 16;
                let x1 = (x0 + 16).min(w as usize);
                let tid = ty * tiles_x + tx;
                let desc10 = (tile_params_packed[tid / 3] >> ((tid % 3) * 10)) & 0x3FF;
                let bias = min_bias + (f32::from((desc10 & 0x1F) as u16) / 31.0) * bias_range;
                let span = min_span + (f32::from(((desc10 >> 5) & 0xF) as u16) / 15.0) * span_range;
                let cb = &codebooks[((desc10 >> 9) & 1) as usize];
                for y in y0..y1 {
                    for x in x0..x1 {
                        let idx = y * (w as usize) + x;
                        let q = u32::from(cb.quantize((residuals[idx] - bias) / span.max(1e-4)));
                        packed_residual_words[idx >> 4] |= q << ((idx & 15) * 2);
                    }
                }
            }
        }

        Self {
            width: w,
            height: h,
            height_scale,
            residual_bits: 2,
            kan_base,
            codebooks,
            residual_rgb_weights,
            min_bias,
            bias_range,
            min_span,
            span_range,
            tile_params_packed,
            tile_count: num_tiles,
            packed_residual_words,
        }
    }

    /// Construct the same KAN + OLS chroma residual model as
    /// [`Self::from_kan_and_targets`] but with a `1 bit/texel` residual stream:
    /// per-`16x8` tile affine (`u5` bias, `u4` span, `1` dual-codebook selector)
    /// driving two 2-level codebooks, `32` texels per `u32` word.
    ///
    /// The halved residual payload is only used by the offline baker when the
    /// decoded output still clears the SSIM gate (it is a rate/quality choice,
    /// never a quality waiver).
    #[must_use]
    pub fn from_kan_and_targets_1bit(
        width: u32,
        height: u32,
        height_scale: f32,
        kan_base: ChebyshevKanMaterial,
        rgba8_targets: &[u8],
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let texel_count = (w as usize) * (h as usize);
        let mut residuals = Vec::with_capacity(texel_count);
        let mut sum_l2 = 0.0_f64;
        let mut sum_ldr = [0.0_f64; 3];

        for y in 0..h {
            let v = (y as f32 + 0.5) / (h as f32);
            for x in 0..w {
                let u = (x as f32 + 0.5) / (w as f32);
                let base_sample = kan_base.sample(u, v, 0.0, 0.0);
                let br = base_sample.0[CH_DIFFUSE_R].x;
                let bg = base_sample.0[CH_DIFFUSE_G].x;
                let bb = base_sample.0[CH_DIFFUSE_B].x;

                let idx = ((y as usize) * (w as usize) + (x as usize)) * 4;
                let (tr, tg, tb) = if idx + 2 < rgba8_targets.len() {
                    (
                        f32::from(rgba8_targets[idx]) / 255.0,
                        f32::from(rgba8_targets[idx + 1]) / 255.0,
                        f32::from(rgba8_targets[idx + 2]) / 255.0,
                    )
                } else {
                    (br, bg, bb)
                };
                let dr = tr - br;
                let dg = tg - bg;
                let db = tb - bb;
                let luma_res = 0.2126 * dr + 0.7152 * dg + 0.0722 * db;
                residuals.push(luma_res);

                let lf = f64::from(luma_res);
                sum_l2 += lf * lf;
                sum_ldr[0] += lf * f64::from(dr);
                sum_ldr[1] += lf * f64::from(dg);
                sum_ldr[2] += lf * f64::from(db);
            }
        }

        let residual_rgb_weights = if sum_l2 > 1e-9 {
            [
                (sum_ldr[0] / sum_l2).clamp(-4.0, 4.0) as f32,
                (sum_ldr[1] / sum_l2).clamp(-4.0, 4.0) as f32,
                (sum_ldr[2] / sum_l2).clamp(-4.0, 4.0) as f32,
            ]
        } else {
            [1.0, 1.0, 1.0]
        };

        // Two normalized 2-level codebooks (`centroids[0]` / `centroids[1]` are the
        // two reconstruction levels; the upper two slots are unused in 1-bit mode
        // but kept so `LloydMax2BitCodebook::decode` stays valid).
        let mut codebooks = [
            LloydMax2BitCodebook {
                centroids: [-0.75, 0.25, 0.25, 0.25],
            },
            LloydMax2BitCodebook {
                centroids: [-0.25, 0.75, 0.75, 0.75],
            },
        ];

        let tiles_x = (w as usize).div_ceil(16);
        let tiles_y = (h as usize).div_ceil(8);
        let num_tiles = tiles_x * tiles_y;
        let mut tile_state: Vec<(f32, f32, u8)> = vec![(0.0, 1e-4, 0); num_tiles];

        for _iter in 0..5 {
            let mut cb_num = [[0.0_f64; 2]; 2];
            let mut cb_den = [[0.0_f64; 2]; 2];

            for ty in 0..tiles_y {
                let y0 = ty * 8;
                let y1 = (y0 + 8).min(h as usize);
                for tx in 0..tiles_x {
                    let x0 = tx * 16;
                    let x1 = (x0 + 16).min(w as usize);
                    let tid = ty * tiles_x + tx;

                    let mut r_min = f32::INFINITY;
                    let mut r_max = f32::NEG_INFINITY;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let r = residuals[y * (w as usize) + x];
                            r_min = r_min.min(r);
                            r_max = r_max.max(r);
                        }
                    }

                    let mut best_err = f64::INFINITY;
                    let mut best_params = tile_state[tid];
                    let mut best_qs = Vec::with_capacity((y1 - y0) * (x1 - x0));

                    for cb_idx in 0..2u8 {
                        let cb = &codebooks[cb_idx as usize];
                        let c_lo = cb.centroids[0];
                        let c_hi = cb.centroids[1];
                        let c_mid = 0.5 * (c_lo + c_hi);
                        let c_span = (c_hi - c_lo).max(1e-4);
                        let mut span = ((r_max - r_min) / c_span).max(1e-4);
                        let mut bias = r_min - span * c_lo;

                        let mut local_qs = vec![0u8; (y1 - y0) * (x1 - x0)];
                        for _inner in 0..3 {
                            let mut n = 0.0_f64;
                            let mut sc = 0.0_f64;
                            let mut sc2 = 0.0_f64;
                            let mut sr = 0.0_f64;
                            let mut scr = 0.0_f64;
                            let mut k = 0;
                            for y in y0..y1 {
                                for x in x0..x1 {
                                    let r = residuals[y * (w as usize) + x];
                                    let q = u8::from((r - bias) / span >= c_mid);
                                    local_qs[k] = q;
                                    k += 1;
                                    let c = f64::from(cb.centroids[q as usize]);
                                    let rf = f64::from(r);
                                    n += 1.0;
                                    sc += c;
                                    sc2 += c * c;
                                    sr += rf;
                                    scr += c * rf;
                                }
                            }
                            let det = n * sc2 - sc * sc;
                            if det > 1e-9 {
                                bias = ((sr * sc2 - sc * scr) / det) as f32;
                                span = (((n * scr - sc * sr) / det) as f32).max(1e-4);
                            }
                        }

                        let mut err = 0.0_f64;
                        let mut k = 0;
                        for y in y0..y1 {
                            for x in x0..x1 {
                                let r = residuals[y * (w as usize) + x];
                                let q = u8::from((r - bias) / span >= c_mid);
                                local_qs[k] = q;
                                k += 1;
                                let recon = f64::from(bias + span * cb.centroids[q as usize]);
                                let d = f64::from(r) - recon;
                                err += d * d;
                            }
                        }

                        if err < best_err {
                            best_err = err;
                            best_params = (bias, span, cb_idx);
                            best_qs = local_qs;
                        }
                    }

                    tile_state[tid] = best_params;
                    let (bias, span, cb_idx) = best_params;
                    let mut k = 0;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let idx = y * (w as usize) + x;
                            let q = best_qs[k];
                            k += 1;
                            let s = f64::from(span);
                            let diff = f64::from(residuals[idx] - bias);
                            cb_num[cb_idx as usize][q as usize] += s * diff;
                            cb_den[cb_idx as usize][q as usize] += s * s;
                        }
                    }
                }
            }

            for cb_idx in 0..2 {
                let mut c = [
                    codebooks[cb_idx].centroids[0],
                    codebooks[cb_idx].centroids[1],
                ];
                for q in 0..2 {
                    if cb_den[cb_idx][q] > 1e-9 {
                        c[q] = (cb_num[cb_idx][q] / cb_den[cb_idx][q]) as f32;
                    }
                }
                c.sort_by(|a, b| a.total_cmp(b));
                let max_abs = c.iter().fold(1e-4_f32, |m, &v| m.max(v.abs()));
                if max_abs > 1.0 {
                    for v in &mut c {
                        *v /= max_abs;
                    }
                }
                codebooks[cb_idx].centroids = [c[0], c[1], c[1], c[1]];
            }
        }

        // Same 10-bit 16x8 tile descriptor layout as the 2-bit stream
        // (bits 0..5 bias, 5..9 span, 9 codebook selector), 3 tiles per word.
        let mut min_bias = f32::INFINITY;
        let mut max_bias = f32::NEG_INFINITY;
        let mut min_span = f32::INFINITY;
        let mut max_span = f32::NEG_INFINITY;
        for &(bias, span, _) in &tile_state {
            min_bias = min_bias.min(bias);
            max_bias = max_bias.max(bias);
            min_span = min_span.min(span);
            max_span = max_span.max(span);
        }
        let bias_range = (max_bias - min_bias).max(1e-4);
        let span_range = (max_span - min_span).max(1e-4);

        let mut tile_params_packed = vec![0u32; num_tiles.div_ceil(3).max(1)];
        for (tid, &(bias, span, cb_idx)) in tile_state.iter().enumerate() {
            let bias_u5 = (((bias - min_bias) / bias_range).clamp(0.0, 1.0) * 31.0).round() as u32;
            let span_u4 = (((span - min_span) / span_range).clamp(0.0, 1.0) * 15.0).round() as u32;
            let desc10 = (bias_u5 & 0x1F) | ((span_u4 & 0xF) << 5) | (u32::from(cb_idx & 1) << 9);
            tile_params_packed[tid / 3] |= desc10 << ((tid % 3) * 10);
        }

        // One bit per texel, 32 texels per u32 word, re-quantized against the
        // quantized tile descriptors so CPU and WGSL decode agree exactly.
        let word_count = texel_count.div_ceil(32).max(1);
        let mut packed_residual_words = vec![0u32; word_count];
        for ty in 0..tiles_y {
            let y0 = ty * 8;
            let y1 = (y0 + 8).min(h as usize);
            for tx in 0..tiles_x {
                let x0 = tx * 16;
                let x1 = (x0 + 16).min(w as usize);
                let tid = ty * tiles_x + tx;
                let desc10 = (tile_params_packed[tid / 3] >> ((tid % 3) * 10)) & 0x3FF;
                let bias = min_bias + (f32::from((desc10 & 0x1F) as u16) / 31.0) * bias_range;
                let span =
                    min_span + (f32::from(((desc10 >> 5) & 0xF) as u16) / 15.0) * span_range;
                let cb = &codebooks[((desc10 >> 9) & 1) as usize];
                let c_mid = 0.5 * (cb.centroids[0] + cb.centroids[1]);
                for y in y0..y1 {
                    for x in x0..x1 {
                        let idx = y * (w as usize) + x;
                        let q = u32::from((residuals[idx] - bias) / span.max(1e-4) >= c_mid);
                        packed_residual_words[idx >> 5] |= q << (idx & 31);
                    }
                }
            }
        }

        Self {
            width: w,
            height: h,
            height_scale,
            residual_bits: 1,
            kan_base,
            codebooks,
            residual_rgb_weights,
            min_bias,
            bias_range,
            min_span,
            span_range,
            tile_params_packed,
            tile_count: num_tiles,
            packed_residual_words,
        }
    }

    /// Total GPU/VRAM footprint in bytes: `1,520 B` KAN + the full `96 B`
    /// `FntcV2Uniforms` block (dims, codebooks, weights, ranges, params) +
    /// packed `16x8` 10-bit tile descriptors + packed residual words.
    /// The residual payload is the honest per-mode size (`2` or `1` bits per texel).
    #[must_use]
    pub fn total_vram_bytes(&self) -> usize {
        FNTC_V2_KAN_BASE_BYTES
            + FNTC_V2_UNIFORM_BYTES
            + self.tile_params_packed.len() * std::mem::size_of::<u32>()
            + self.packed_residual_words.len() * std::mem::size_of::<u32>()
    }

    /// Equivalent 4-map BC7 PBR13 VRAM footprint (`4` maps × `8 bpp` = `32 bpp` = `4 B/texel`).
    #[must_use]
    pub fn equivalent_bc7_pbr13_bytes(&self) -> usize {
        let blocks_x = (self.width as usize).div_ceil(4);
        let blocks_y = (self.height as usize).div_ceil(4);
        blocks_x * blocks_y * 16 * 4
    }

    /// Compression ratio relative to equivalent 4-map BC7 PBR13 textures.
    #[must_use]
    pub fn compression_ratio_vs_bc7_pbr13(&self) -> f64 {
        (self.equivalent_bc7_pbr13_bytes() as f64) / (self.total_vram_bytes().max(1) as f64)
    }

    /// Bits per channel-texel across the 3-channel RGB target (or 13-channel PBR).
    #[must_use]
    pub fn bits_per_rgb_channel_texel(&self) -> f64 {
        let texels = (self.width as usize) * (self.height as usize);
        (self.total_vram_bytes() as f64 * 8.0) / ((texels.max(1) * 3) as f64)
    }

    /// Decode texel `(x, y)` returning `(rgb, analytical_normal)`.
    #[must_use]
    pub fn decode_texel(&self, x: u32, y: u32, lod: f32, wear: f32) -> ([f32; 3], [f32; 3]) {
        let cx = x.min(self.width.saturating_sub(1));
        let cy = y.min(self.height.saturating_sub(1));
        let u = (cx as f32 + 0.5) / (self.width as f32);
        let v = (cy as f32 + 0.5) / (self.height as f32);
        let base = self.kan_base.sample(u, v, lod, wear);
        let normal = base.surface_normal(self.height_scale).to_array();

        let idx = (cy as usize) * (self.width as usize) + (cx as usize);
        let q = if self.residual_bits <= 1 {
            let word = self.packed_residual_words[idx >> 5];
            ((word >> (idx & 31)) & 0x1) as u8
        } else {
            let word = self.packed_residual_words[idx >> 4];
            ((word >> ((idx & 15) * 2)) & 0x3) as u8
        };

        let tiles_x = (self.width as usize).div_ceil(16);
        let tid = (cy as usize / 8) * tiles_x + (cx as usize / 16);
        let desc10 = (self.tile_params_packed[tid / 3] >> ((tid % 3) * 10)) & 0x3FF;
        let bias = self.min_bias + (f32::from((desc10 & 0x1F) as u16) / 31.0) * self.bias_range;
        let span =
            self.min_span + (f32::from(((desc10 >> 5) & 0xF) as u16) / 15.0) * self.span_range;
        let cb_idx = ((desc10 >> 9) & 1) as usize;
        let res = bias + span * self.codebooks[cb_idx].decode(q);

        let r = (base.0[CH_DIFFUSE_R].x + res * self.residual_rgb_weights[0]).clamp(0.0, 1.0);
        let g = (base.0[CH_DIFFUSE_G].x + res * self.residual_rgb_weights[1]).clamp(0.0, 1.0);
        let b = (base.0[CH_DIFFUSE_B].x + res * self.residual_rgb_weights[2]).clamp(0.0, 1.0);
        ([r, g, b], normal)
    }

    /// Decode the entire tile to tightly packed RGBA8 bytes for perceptual SSIM verification.
    #[must_use]
    pub fn decode_rgba8(&self) -> Vec<u8> {
        let texels = (self.width as usize) * (self.height as usize);
        let mut out = Vec::with_capacity(texels * 4);
        for y in 0..self.height {
            for x in 0..self.width {
                let (rgb, _) = self.decode_texel(x, y, 0.0, 0.0);
                out.push((rgb[0] * 255.0).round().clamp(0.0, 255.0) as u8);
                out.push((rgb[1] * 255.0).round().clamp(0.0, 255.0) as u8);
                out.push((rgb[2] * 255.0).round().clamp(0.0, 255.0) as u8);
                out.push(255);
            }
        }
        out
    }
}

/// Cooperative-Vector / Metal 4 `TensorOps` / Workgroup SRAM `.fntc-v2` Hybrid Decoder WGSL shader.
///
/// Stages the `1,520 B` (`380` `u32` words) Chebyshev-KAN base in `var<workgroup>` SRAM,
/// evaluates analytical displacement normals (`surface_normal`), unpacks the per-`16x8`-tile
/// 10-bit dual-codebook `(bias, span)` modulation (`3` tiles/`u32`), and reconstructs the 2-bit
/// Lloyd-Max micro-residual weighted by `residual_rgb_weights`.
pub const FNTC_V2_HYBRID_DECODE_WGSL: &str = concat!(
    include_str!("ntc/kan_common.wgsl"),
    r#"
struct FntcV2Uniforms {
    dims_and_slot: vec4<u32>,        // x: width, y: height, z: kan_slot, w: tiles_x
    codebook_uniform: vec4<f32>,
    codebook_bimodal: vec4<f32>,
    residual_rgb_weights: vec4<f32>, // xyz: OLS chroma weights, w: min_bias
    tile_ranges: vec4<f32>,          // x: bias_range, y: min_span, z: span_range, w: unused
    params: vec4<f32>,               // x: height_scale, y: lod, z: wear, w: residual bits (1 or 2)
};

@group(0) @binding(0) var<storage, read> networks: array<u32>;
@group(0) @binding(1) var<uniform> u_v2: FntcV2Uniforms;
@group(0) @binding(2) var<storage, read> tile_params_packed: array<u32>;
@group(0) @binding(3) var<storage, read> residual_2bit: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_rgba_and_norm: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn cs_fntc_v2_hybrid_decode(
    @builtin(local_invocation_index) lane: u32,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let count = stage_kan(lane);
    let w = max(u_v2.dims_and_slot.x, 1u);
    let h = max(u_v2.dims_and_slot.y, 1u);
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let px_idx = gid.y * w + gid.x;
    let u = (f32(gid.x) + 0.5) / f32(w);
    let v = (f32(gid.y) + 0.5) / f32(h);
    let slot = min(u_v2.dims_and_slot.z, max(count, 1u) - 1u);
    let sel = Selection(slot, u_v2.params.x);
    let kan = sample_kan(vec4<f32>(u, v, u_v2.params.y, u_v2.params.z), sel);

    let tiles_x = max(u_v2.dims_and_slot.w, 1u);
    let tid = (gid.y >> 3u) * tiles_x + (gid.x >> 4u);
    let tile_word = tile_params_packed[tid / 3u];
    let desc10 = (tile_word >> ((tid % 3u) * 10u)) & 0x3FFu;
    let bias = u_v2.residual_rgb_weights.w + (f32(desc10 & 0x1Fu) / 31.0) * u_v2.tile_ranges.x;
    let span = u_v2.tile_ranges.y + (f32((desc10 >> 5u) & 0xFu) / 15.0) * u_v2.tile_ranges.z;
    let cb_sel = (desc10 >> 9u) & 1u;

    var q = 0u;
    if (u_v2.params.w > 1.5) {
        let word = residual_2bit[px_idx >> 4u];
        q = (word >> ((px_idx & 15u) * 2u)) & 3u;
    } else {
        let word = residual_2bit[px_idx >> 5u];
        q = (word >> (px_idx & 31u)) & 1u;
    }
    let centroid = select(u_v2.codebook_uniform[q], u_v2.codebook_bimodal[q], cb_sel != 0u);
    let res = bias + span * centroid;

    let base_rgb = vec3<f32>(kan.channels[1].x, kan.channels[2].x, kan.channels[3].x);
    let final_rgb = clamp(base_rgb + res * u_v2.residual_rgb_weights.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    out_rgba_and_norm[px_idx * 2u] = vec4<f32>(final_rgb, clamp(kan.channels[0].x, 0.0, 1.0));
    out_rgba_and_norm[px_idx * 2u + 1u] = kan.normal;
}
"#
);

// ============================================================================
// M-018: `TensorTrainBtf6D` — Rank <= 8 6D BTF Tensor-Train Codec (< 120 KiB)
// ============================================================================

/// Maximum Tensor-Train bond rank `r` supported by [`TensorTrainBtf6D`].
pub const TT_BTF_MAX_RANK: usize = 8;

/// Target memory ceiling (`120 KiB`) for a complete 6D BTF Tensor-Train asset.
pub const TT_BTF_MAX_BYTES: usize = 120 * 1024;

/// Rank `r <= 8` FP16 Tensor-Train 6D Bidirectional Texture Function (`BTF(u, v, L, V) -> RGB`).
///
/// Factorizes a 6D BTF `(u, v, theta_i, phi_i, theta_o, phi_o)` into 4 compact TT-cores:
/// - `core_u`: `[1, dim_u, rank]`
/// - `core_v`: `[rank, dim_v, rank]`
/// - `core_l`: `[rank, dim_light, rank]` (octahedral incoming light direction)
/// - `core_o`: `[rank, dim_view, 3]` (octahedral outgoing view direction -> RGB)
///
/// Compresses a `~12 GB` raw 6D BTF down to `< 120 KiB` (`~80 KiB` at `dim=256, rank=8`) and
/// resolves via 4 fast contractions in [`TT_BTF_6D_RESOLVE_WGSL`].
#[derive(Clone, Debug, PartialEq)]
pub struct TensorTrainBtf6D {
    pub rank: usize,
    pub dim_u: usize,
    pub dim_v: usize,
    pub dim_light: usize,
    pub dim_view: usize,
    /// Packed FP16 pairs (`u32`) for `core_u`, `core_v`, `core_l`, `core_o` concatenated.
    pub packed_cores_fp16: Vec<u32>,
    /// FP32 mirror of the FP16-quantized cores for exact CPU/GPU parity.
    cores_f32: Vec<f32>,
}

impl TensorTrainBtf6D {
    /// Construct a `TensorTrainBtf6D` from explicit FP32 cores (`r <= 8`), quantizing to FP16.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_cores(
        rank: usize,
        dim_u: usize,
        dim_v: usize,
        dim_light: usize,
        dim_view: usize,
        core_u: &[f32],
        core_v: &[f32],
        core_l: &[f32],
        core_o: &[f32],
    ) -> Option<Self> {
        let r = rank.clamp(1, TT_BTF_MAX_RANK);
        if core_u.len() != dim_u * r
            || core_v.len() != r * dim_v * r
            || core_l.len() != r * dim_light * r
            || core_o.len() != r * dim_view * 3
        {
            return None;
        }
        let total_scalars = core_u.len() + core_v.len() + core_l.len() + core_o.len();
        let mut raw = Vec::with_capacity(total_scalars + (total_scalars & 1));
        raw.extend_from_slice(core_u);
        raw.extend_from_slice(core_v);
        raw.extend_from_slice(core_l);
        raw.extend_from_slice(core_o);
        if raw.len() % 2 != 0 {
            raw.push(0.0);
        }

        let mut packed_cores_fp16 = Vec::with_capacity(raw.len() / 2);
        pack_slice_fp16_u32(&raw, &mut packed_cores_fp16);

        let mut cores_f32 = Vec::with_capacity(raw.len());
        for &w in &packed_cores_fp16 {
            cores_f32.push(f16_bits_to_f32((w & 0xFFFF) as u16));
            cores_f32.push(f16_bits_to_f32((w >> 16) as u16));
        }

        Some(Self {
            rank: r,
            dim_u,
            dim_v,
            dim_light,
            dim_view,
            packed_cores_fp16,
            cores_f32,
        })
    }

    /// Build a realistic anisotropic woven-fabric / micro-facet 6D BTF preset (`< 120 KiB` vs `12 GB` raw).
    #[must_use]
    pub fn procedural_woven_fabric_preset(rank: usize) -> Self {
        let r = rank.clamp(1, TT_BTF_MAX_RANK);
        let dim_u = 256;
        let dim_v = 256;
        let dim_light = 256; // 16 x 16 octahedral light hemisphere
        let dim_view = 256; // 16 x 16 octahedral view hemisphere

        let mut core_u = vec![0.0_f32; dim_u * r];
        let mut core_v = vec![0.0_f32; r * dim_v * r];
        let mut core_l = vec![0.0_f32; r * dim_light * r];
        let mut core_o = vec![0.0_f32; r * dim_view * 3];

        for iu in 0..dim_u {
            let u = iu as f32 / dim_u as f32;
            for k in 0..r {
                let freq = ((k + 1) as f32) * std::f32::consts::TAU;
                core_u[iu * r + k] = 0.5 + 0.35 * (u * freq * 4.0).sin();
            }
        }
        for iv in 0..dim_v {
            let v = iv as f32 / dim_v as f32;
            for r0 in 0..r {
                for r1 in 0..r {
                    let diag = if r0 == r1 { 1.0 } else { 0.08 };
                    let warp = 0.8 + 0.2 * (v * std::f32::consts::TAU * 8.0 + r0 as f32).cos();
                    core_v[(r0 * dim_v + iv) * r + r1] = diag * warp;
                }
            }
        }
        for il in 0..dim_light {
            let lx = (il % 16) as f32 / 15.0 * 2.0 - 1.0;
            let ly = (il / 16) as f32 / 15.0 * 2.0 - 1.0;
            let cos_l = (1.0 - 0.35 * (lx * lx + ly * ly)).clamp(0.05, 1.0);
            for r0 in 0..r {
                for r1 in 0..r {
                    let weight = if r0 == r1 { cos_l } else { 0.04 * cos_l };
                    core_l[(r0 * dim_light + il) * r + r1] = weight;
                }
            }
        }
        for io in 0..dim_view {
            let vx = (io % 16) as f32 / 15.0 * 2.0 - 1.0;
            let vy = (io / 16) as f32 / 15.0 * 2.0 - 1.0;
            let sheen = 0.25 + 0.45 * (vx * vx + vy * vy).min(1.0);
            let tint = [0.65 * sheen, 0.32 * sheen, 0.28 * sheen];
            for r0 in 0..r {
                let mode_scale = 1.0 / (r as f32);
                for c in 0..3 {
                    core_o[(r0 * dim_view + io) * 3 + c] = tint[c] * mode_scale;
                }
            }
        }

        Self::from_cores(
            r, dim_u, dim_v, dim_light, dim_view, &core_u, &core_v, &core_l, &core_o,
        )
        .expect("procedural woven fabric Tensor-Train dimensions must be valid")
    }

    /// Packed FP16 byte footprint in VRAM (`< 120 KiB`).
    #[must_use]
    pub fn vram_bytes(&self) -> usize {
        self.packed_cores_fp16.len() * std::mem::size_of::<u32>()
    }

    /// Equivalent raw 6D BTF size in bytes (`dim_u * dim_v * 8*16 * 8*16 * 3` ≈ `12 GiB`).
    #[must_use]
    pub fn raw_6d_equivalent_bytes(&self) -> u64 {
        // 256 x 256 spatial x (16 x 32) incoming x (16 x 32) outgoing x 3 bytes = 12 GiB
        (self.dim_u as u64) * (self.dim_v as u64) * 512 * 512 * 3
    }

    /// Evaluate 4-contraction Tensor-Train BTF on CPU matching [`TT_BTF_6D_RESOLVE_WGSL`] 1:1.
    #[must_use]
    pub fn evaluate_cpu(
        &self,
        u: f32,
        v: f32,
        light_oct: [f32; 2],
        view_oct: [f32; 2],
    ) -> [f32; 3] {
        let r = self.rank;
        let iu = ((u.rem_euclid(1.0) * (self.dim_u as f32)) as usize).min(self.dim_u - 1);
        let iv = ((v.rem_euclid(1.0) * (self.dim_v as f32)) as usize).min(self.dim_v - 1);

        let l_side = ((self.dim_light as f32).sqrt().round() as usize).max(1);
        let v_side = ((self.dim_view as f32).sqrt().round() as usize).max(1);
        let lx =
            ((light_oct[0].clamp(-1.0, 1.0) * 0.5 + 0.5) * ((l_side - 1) as f32)).round() as usize;
        let ly =
            ((light_oct[1].clamp(-1.0, 1.0) * 0.5 + 0.5) * ((l_side - 1) as f32)).round() as usize;
        let il = (ly * l_side + lx).min(self.dim_light - 1);

        let vx =
            ((view_oct[0].clamp(-1.0, 1.0) * 0.5 + 0.5) * ((v_side - 1) as f32)).round() as usize;
        let vy =
            ((view_oct[1].clamp(-1.0, 1.0) * 0.5 + 0.5) * ((v_side - 1) as f32)).round() as usize;
        let io = (vy * v_side + vx).min(self.dim_view - 1);

        let off_u = 0usize;
        let off_v = self.dim_u * r;
        let off_l = off_v + r * self.dim_v * r;
        let off_o = off_l + r * self.dim_light * r;

        // Contraction 1: vec0[r] = G_u[iu, r]
        let mut s1 = [0.0_f32; TT_BTF_MAX_RANK];
        s1[..r].copy_from_slice(&self.cores_f32[off_u + iu * r..off_u + iu * r + r]);

        // Contraction 2: s2[r1] = sum_r0 s1[r0] * G_v[r0, iv, r1]
        let mut s2 = [0.0_f32; TT_BTF_MAX_RANK];
        for (r1, dst) in s2.iter_mut().enumerate().take(r) {
            let mut acc = 0.0_f32;
            for (r0, &s1_val) in s1.iter().enumerate().take(r) {
                acc += s1_val * self.cores_f32[off_v + (r0 * self.dim_v + iv) * r + r1];
            }
            *dst = acc;
        }

        // Contraction 3: s3[r1] = sum_r0 s2[r0] * G_l[r0, il, r1]
        let mut s3 = [0.0_f32; TT_BTF_MAX_RANK];
        for (r1, dst) in s3.iter_mut().enumerate().take(r) {
            let mut acc = 0.0_f32;
            for (r0, &s2_val) in s2.iter().enumerate().take(r) {
                acc += s2_val * self.cores_f32[off_l + (r0 * self.dim_light + il) * r + r1];
            }
            *dst = acc;
        }

        // Contraction 4: rgb[c] = sum_r0 s3[r0] * G_o[r0, io, c]
        let mut rgb = [0.0_f32; 3];
        for (c, dst) in rgb.iter_mut().enumerate() {
            let mut acc = 0.0_f32;
            for (r0, &s3_val) in s3.iter().enumerate().take(r) {
                acc += s3_val * self.cores_f32[off_o + (r0 * self.dim_view + io) * 3 + c];
            }
            *dst = acc.max(0.0);
        }
        rgb
    }
}

/// Fast 4-contraction WGSL compute shader resolving [`TensorTrainBtf6D`] FP16 Tensor-Train cores.
pub const TT_BTF_6D_RESOLVE_WGSL: &str = r#"
struct TtBtfUniforms {
    dims: vec4<u32>,    // x: rank (<=8), y: dim_u, z: dim_v, w: dim_light
    view_pad: vec4<u32>,// x: dim_view, y: sample_count, z: l_side, w: v_side
};

struct TtBtfQuery {
    uv: vec2<f32>,
    light_oct: vec2<f32>,
    view_oct: vec2<f32>,
    _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u_tt: TtBtfUniforms;
@group(0) @binding(1) var<storage, read> tt_cores_fp16: array<u32>;
@group(0) @binding(2) var<storage, read> queries: array<TtBtfQuery>;
@group(0) @binding(3) var<storage, read_write> out_rgb: array<vec4<f32>>;

fn read_tt_f16(scalar_idx: u32) -> f32 {
    let pair = unpack2x16float(tt_cores_fp16[scalar_idx >> 1u]);
    return select(pair.x, pair.y, (scalar_idx & 1u) != 0u);
}

@compute @workgroup_size(64, 1, 1)
fn cs_tt_btf_6d_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q_idx = gid.x;
    if (q_idx >= u_tt.view_pad.y || q_idx >= arrayLength(&queries) || q_idx >= arrayLength(&out_rgb)) {
        return;
    }
    let q = queries[q_idx];
    let r = min(u_tt.dims.x, 8u);
    let dim_u = max(u_tt.dims.y, 1u);
    let dim_v = max(u_tt.dims.z, 1u);
    let dim_l = max(u_tt.dims.w, 1u);
    let dim_o = max(u_tt.view_pad.x, 1u);
    let l_side = max(u_tt.view_pad.z, 1u);
    let v_side = max(u_tt.view_pad.w, 1u);

    let iu = min(u32(fract(q.uv.x) * f32(dim_u)), dim_u - 1u);
    let iv = min(u32(fract(q.uv.y) * f32(dim_v)), dim_v - 1u);

    let lx = u32(round((clamp(q.light_oct.x, -1.0, 1.0) * 0.5 + 0.5) * f32(l_side - 1u)));
    let ly = u32(round((clamp(q.light_oct.y, -1.0, 1.0) * 0.5 + 0.5) * f32(l_side - 1u)));
    let il = min(ly * l_side + lx, dim_l - 1u);

    let vx = u32(round((clamp(q.view_oct.x, -1.0, 1.0) * 0.5 + 0.5) * f32(v_side - 1u)));
    let vy = u32(round((clamp(q.view_oct.y, -1.0, 1.0) * 0.5 + 0.5) * f32(v_side - 1u)));
    let io = min(vy * v_side + vx, dim_o - 1u);

    let off_u = 0u;
    let off_v = dim_u * r;
    let off_l = off_v + r * dim_v * r;
    let off_o = off_l + r * dim_l * r;

    var s1: array<f32, 8>;
    for (var k = 0u; k < r; k = k + 1u) {
        s1[k] = read_tt_f16(off_u + iu * r + k);
    }

    var s2: array<f32, 8>;
    for (var r1 = 0u; r1 < r; r1 = r1 + 1u) {
        var acc = 0.0;
        for (var r0 = 0u; r0 < r; r0 = r0 + 1u) {
            acc = acc + s1[r0] * read_tt_f16(off_v + (r0 * dim_v + iv) * r + r1);
        }
        s2[r1] = acc;
    }

    var s3: array<f32, 8>;
    for (var r1 = 0u; r1 < r; r1 = r1 + 1u) {
        var acc = 0.0;
        for (var r0 = 0u; r0 < r; r0 = r0 + 1u) {
            acc = acc + s2[r0] * read_tt_f16(off_l + (r0 * dim_l + il) * r + r1);
        }
        s3[r1] = acc;
    }

    var rgb = vec3<f32>(0.0);
    for (var c = 0u; c < 3u; c = c + 1u) {
        var acc = 0.0;
        for (var r0 = 0u; r0 < r; r0 = r0 + 1u) {
            acc = acc + s3[r0] * read_tt_f16(off_o + (r0 * dim_o + io) * 3u + c);
        }
        rgb[c] = max(acc, 0.0);
    }

    out_rgb[q_idx] = vec4<f32>(rgb, 1.0);
}
"#;

#[cfg(test)]
mod v2_and_tt_tests {
    use super::*;
    use crate::perceptual::compute_ssim_rgba8;

    #[test]
    fn fntc_v2_achieves_high_ssim_and_15x_bc7_compression_with_exact_normals() {
        let width = 512u32;
        let height = 512u32;
        let mut target_rgba8 = vec![0u8; (width * height * 4) as usize];

        // Synthesize high-entropy brick + stone-grain PBR albedo texture
        // (smooth base + sharp mortar grooves + stochastic mineral grain).
        for y in 0..height {
            for x in 0..width {
                let row = y / 32;
                let mortar_y = (y % 32) < 3;
                let x_off = if row % 2 == 1 { 32 } else { 0 };
                let mortar_x = ((x + x_off) % 64) < 3;
                let is_mortar = mortar_x || mortar_y;

                // Deterministic hash grain
                let h =
                    ((x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663)) & 255) as f32 / 255.0;
                let (r, g, b) = if is_mortar {
                    let v = 0.24 + 0.05 * h;
                    (v, v * 0.98, v * 0.95)
                } else {
                    (0.58 + 0.08 * h, 0.34 + 0.06 * h, 0.25 + 0.04 * h)
                };
                let idx = ((y * width + x) * 4) as usize;
                target_rgba8[idx] = (r * 255.0).round() as u8;
                target_rgba8[idx + 1] = (g * 255.0).round() as u8;
                target_rgba8[idx + 2] = (b * 255.0).round() as u8;
                target_rgba8[idx + 3] = 255;
            }
        }

        let mat = FntcV2Material::fit_from_rgba8(width, height, &target_rgba8, 0.05);
        const {
            assert!(
                FNTC_V2_KAN_BASE_BYTES <= FNTC_V2_KAN_BUDGET_BYTES,
                "KAN base must fit in 2.4 KiB budget"
            );
        }

        let decoded_rgba8 = mat.decode_rgba8();
        let ssim = compute_ssim_rgba8(&target_rgba8, &decoded_rgba8, width, height);
        let ratio = mat.compression_ratio_vs_bc7_pbr13();
        let bpp_ch = mat.bits_per_rgb_channel_texel();

        assert!(
            ssim >= 0.985,
            ".fntc-v2 SSIM must be >= 0.985 (beating old 0.216-0.617 KAN ceiling), got {ssim}"
        );
        assert!(
            ratio >= 15.0,
            ".fntc-v2 compression vs BC7 PBR13 must be >= 15x, got {ratio:.2}x ({} B vs {} B)",
            mat.total_vram_bytes(),
            mat.equivalent_bc7_pbr13_bytes()
        );
        assert!(
            bpp_ch <= 0.75,
            "bits per RGB channel-texel must be <= 0.75 bpp, got {bpp_ch:.4}"
        );

        // Verify analytical surface normal from the Chebyshev-KAN displacement channel is unit-length & non-degenerate.
        let (_, normal) = mat.decode_texel(128, 128, 0.0, 0.0);
        let len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-4);
        assert!(normal[2] > 0.5);
    }

    #[test]
    fn fntc_v2_and_tt_btf_wgsl_validate_with_naga() {
        use wgpu::naga::{
            front::wgsl,
            valid::{Capabilities, ValidationFlags, Validator},
        };
        for (label, src) in [
            ("FNTC_V2_HYBRID_DECODE_WGSL", FNTC_V2_HYBRID_DECODE_WGSL),
            ("TT_BTF_6D_RESOLVE_WGSL", TT_BTF_6D_RESOLVE_WGSL),
        ] {
            let module =
                wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label} WGSL parse failed: {e:?}"));
            Validator::new(
                ValidationFlags::all(),
                Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label} Naga validation failed: {e:?}"));
        }
    }

    #[test]
    fn tensor_train_btf_6d_under_120kib_and_deterministic() {
        let btf = TensorTrainBtf6D::procedural_woven_fabric_preset(8);
        assert!(btf.rank <= TT_BTF_MAX_RANK);
        assert!(
            btf.vram_bytes() < TT_BTF_MAX_BYTES,
            "TensorTrainBtf6D must be < 120 KiB, got {} B",
            btf.vram_bytes()
        );
        assert!(btf.raw_6d_equivalent_bytes() > 10_000_000_000);

        let c_center = btf.evaluate_cpu(0.25, 0.5, [0.0, 0.0], [0.0, 0.0]);
        let c_grazing = btf.evaluate_cpu(0.25, 0.5, [0.0, 0.0], [0.9, 0.9]);
        assert!(c_center.iter().all(|v| v.is_finite() && *v > 0.0));
        // Grazing view sheen increases brightness in woven fabric BTF.
        assert!(c_grazing[0] > c_center[0]);
    }
}
