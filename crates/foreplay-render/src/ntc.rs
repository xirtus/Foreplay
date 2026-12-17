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
                write!(f, "fntc buffer truncated: expected at least {expected} bytes, got {actual}")
            }
            Self::InvalidMagic(m) => write!(f, "invalid fntc magic: {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported fntc version: {v}"),
            Self::ChecksumMismatch { expected, computed } => write!(
                f,
                "fntc FNV-1a checksum mismatch: header=0x{expected:016x}, computed=0x{computed:016x}"
            ),
            Self::InvalidWeightLength { expected, actual } => {
                write!(f, "invalid fntc MLP weight length: expected {expected}, got {actual}")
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
        header.uv_offsets = [[0.001, -0.002], [0.003, 0.004], [-0.005, 0.006], [0.007, -0.008]];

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
        assert!(matches!(FntcBlob::decode(&bad_magic), Err(FntcError::InvalidMagic(_))));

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
