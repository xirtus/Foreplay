// SPDX-License-Identifier: MPL-2.0
//! UE 5.9 `Iris`-Inspired Bit-Level Quantization, Delta Baseline Replication, and Spatial Prioritization.
//!
//! Clean-room Rust netcode (`MPL-2.0`) providing:
//! - [`BitPackWriter`] & [`BitPackReader`]: bounds-checked `1..=32`-bit packing/unpacking with zero `unsafe`.
//! - [`pack_quat_smallest_three_48`] & [`unpack_quat_smallest_three_48`]: 48-bit smallest-three unit
//!   quaternion codec (`2`-bit largest index + `3 x 15`-bit signed components + `1` flag bit, `< 1e-4` rad error).
//! - [`QuantizedVec3Bounds`]: configurable millimeter/centimeter bounded fixed-point 3D position codec.
//! - [`ReplicatedTransformState`], [`encode_delta_packet`], & [`decode_delta_packet`]: dirty-field
//!   changemask delta serialization against client ACKed baselines.
//! - [`IrisSpatialPrioritizer`]: FOV cone + distance sphere + velocity delta + starvation-age
//!   entity prioritization scaling cleanly to 1,000+ entities under strict byte-per-tick budgets.

use std::collections::BTreeSet;
use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};
use std::fmt;

/// Bitmask flags inside [`DeltaEncodedPacket::change_mask`].
pub const DELTA_FIELD_POSITION: u8 = 0b0001;
pub const DELTA_FIELD_ROTATION: u8 = 0b0010;
pub const DELTA_FIELD_VELOCITY: u8 = 0b0100;
pub const DELTA_FIELD_FLAGS: u8 = 0b1000;

/// Maximum signed magnitude for 15-bit symmetric quaternion quantization (`[-16383, +16383]`).
const QUAT_Q15_MAX: i32 = 16_383;

/// Fixed quantized velocity bounds (`[-256.0, +256.0]` m/s at `0.05` m/s -> 14 bits/axis).
const DEFAULT_VEL_MIN: f32 = -256.0;
const DEFAULT_VEL_MAX: f32 = 256.0;
const DEFAULT_VEL_PRECISION: f32 = 0.05;

/// Errors returned by [`BitPackWriter`], [`BitPackReader`], quantizers, and delta codecs.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum IrisNetError {
    InvalidBitCount(u8),
    BitStreamOverflow,
    UnexpectedEndOfStream,
    NonFiniteFloat,
    InvalidQuaternion,
    InvalidQuantizeBounds(&'static str),
    SignedValueOutOfRange { value: i32, bit_count: u8 },
}

impl fmt::Display for IrisNetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBitCount(bits) => {
                write!(f, "invalid bit count {bits} (expected 1..=32)")
            }
            Self::BitStreamOverflow => write!(f, "bit stream writer exceeded maximum capacity"),
            Self::UnexpectedEndOfStream => write!(f, "bit stream reader reached end of buffer"),
            Self::NonFiniteFloat => write!(f, "rejected non-finite float (NaN or Inf)"),
            Self::InvalidQuaternion => write!(f, "rejected zero-length or degenerate quaternion"),
            Self::InvalidQuantizeBounds(msg) => write!(f, "invalid quantization bounds: {msg}"),
            Self::SignedValueOutOfRange { value, bit_count } => {
                write!(f, "signed value {value} does not fit in {bit_count} bits")
            }
        }
    }
}

impl std::error::Error for IrisNetError {}

/// Bit-level writer packing arbitrary `1..=32`-bit integers in LSB-first bit order with zero `unsafe`.
#[derive(Clone, Debug)]
pub struct BitPackWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
    max_bits: Option<usize>,
}

impl Default for BitPackWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl BitPackWriter {
    /// Create a growable bit writer starting at bit offset `0`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(32),
            bit_pos: 0,
            max_bits: None,
        }
    }

    /// Create a bit writer with a strict capacity ceiling in bytes.
    #[must_use]
    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(max_bytes),
            bit_pos: 0,
            max_bits: Some(max_bytes.saturating_mul(8)),
        }
    }

    /// Current cursor position in bits.
    #[must_use]
    pub const fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    /// Current encoded byte count (`ceil(bit_pos / 8)`).
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.bit_pos.div_ceil(8)
    }

    /// Borrow the packed bytes written so far.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Consume the writer and return the packed byte buffer.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Write the low `bit_count` (`1..=32`) bits of `value` into the stream.
    pub fn write_bits(&mut self, value: u32, bit_count: u8) -> Result<(), IrisNetError> {
        if bit_count == 0 || bit_count > 32 {
            return Err(IrisNetError::InvalidBitCount(bit_count));
        }
        let count = usize::from(bit_count);
        if let Some(limit) = self.max_bits
            && self.bit_pos.saturating_add(count) > limit
        {
            return Err(IrisNetError::BitStreamOverflow);
        }

        let masked = if bit_count == 32 {
            value
        } else {
            value & ((1u32 << bit_count) - 1)
        };

        let mut remaining = count;
        let mut val = masked;
        while remaining > 0 {
            let byte_idx = self.bit_pos >> 3;
            let bit_in_byte = self.bit_pos & 7;
            if byte_idx >= self.bytes.len() {
                self.bytes.push(0);
            }
            let avail = 8 - bit_in_byte;
            let take = remaining.min(avail);
            let chunk_mask = if take == 8 { 0xFF } else { (1u8 << take) - 1 };
            let chunk = (val as u8) & chunk_mask;
            self.bytes[byte_idx] |= chunk << bit_in_byte;
            self.bit_pos += take;
            val >>= take;
            remaining -= take;
        }
        Ok(())
    }

    /// Write a single boolean flag (`1` bit).
    pub fn write_bool(&mut self, value: bool) -> Result<(), IrisNetError> {
        self.write_bits(u32::from(value), 1)
    }

    /// Write a signed two's-complement integer using `bit_count` (`1..=32`) bits.
    pub fn write_signed_bits(&mut self, value: i32, bit_count: u8) -> Result<(), IrisNetError> {
        if bit_count == 0 || bit_count > 32 {
            return Err(IrisNetError::InvalidBitCount(bit_count));
        }
        if bit_count < 32 {
            let min_val = -(1i64 << (bit_count - 1));
            let max_val = (1i64 << (bit_count - 1)) - 1;
            let v64 = i64::from(value);
            if v64 < min_val || v64 > max_val {
                return Err(IrisNetError::SignedValueOutOfRange { value, bit_count });
            }
        }
        self.write_bits(value as u32, bit_count)
    }

    /// Write a `u32` compactly using a 2-bit byte-length tag (`1..=4` bytes).
    pub fn write_compact_u32(&mut self, value: u32) -> Result<(), IrisNetError> {
        let (tag, bit_width) = if value <= u32::from(u8::MAX) {
            (0u32, 8u8)
        } else if value <= u32::from(u16::MAX) {
            (1u32, 16u8)
        } else if value <= 0x00FF_FFFF {
            (2u32, 24u8)
        } else {
            (3u32, 32u8)
        };
        self.write_bits(tag, 2)?;
        self.write_bits(value, bit_width)
    }
}

/// Bit-level reader unpacking arbitrary `1..=32`-bit integers in LSB-first bit order with bounds checks.
#[derive(Clone, Debug)]
pub struct BitPackReader<'a> {
    buf: &'a [u8],
    total_bits: usize,
    bit_pos: usize,
}

impl<'a> BitPackReader<'a> {
    /// Create a bit reader covering all bytes of `buf`.
    #[must_use]
    pub const fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            total_bits: buf.len().saturating_mul(8),
            bit_pos: 0,
        }
    }

    /// Create a bit reader restricted to `bit_len` bits inside `buf`.
    pub fn with_bit_len(buf: &'a [u8], bit_len: usize) -> Result<Self, IrisNetError> {
        if bit_len > buf.len().saturating_mul(8) {
            return Err(IrisNetError::UnexpectedEndOfStream);
        }
        Ok(Self {
            buf,
            total_bits: bit_len,
            bit_pos: 0,
        })
    }

    /// Current cursor position in bits.
    #[must_use]
    pub const fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    /// Number of unread bits remaining in the stream.
    #[must_use]
    pub const fn bits_remaining(&self) -> usize {
        self.total_bits.saturating_sub(self.bit_pos)
    }

    /// Read `bit_count` (`1..=32`) bits as an unsigned `u32` (zero-extended in high bits).
    pub fn read_bits(&mut self, bit_count: u8) -> Result<u32, IrisNetError> {
        if bit_count == 0 || bit_count > 32 {
            return Err(IrisNetError::InvalidBitCount(bit_count));
        }
        let count = usize::from(bit_count);
        if self.bit_pos.saturating_add(count) > self.total_bits {
            return Err(IrisNetError::UnexpectedEndOfStream);
        }

        let mut out = 0u32;
        let mut written = 0usize;
        let mut remaining = count;
        while remaining > 0 {
            let byte_idx = self.bit_pos >> 3;
            let bit_in_byte = self.bit_pos & 7;
            let avail = 8 - bit_in_byte;
            let take = remaining.min(avail);
            let mask = if take == 8 { 0xFF } else { (1u8 << take) - 1 };
            let chunk = (self.buf[byte_idx] >> bit_in_byte) & mask;
            out |= u32::from(chunk) << written;
            self.bit_pos += take;
            written += take;
            remaining -= take;
        }
        Ok(out)
    }

    /// Read a single boolean flag (`1` bit).
    pub fn read_bool(&mut self) -> Result<bool, IrisNetError> {
        Ok(self.read_bits(1)? != 0)
    }

    /// Read a signed two's-complement integer of `bit_count` (`1..=32`) bits with sign extension.
    pub fn read_signed_bits(&mut self, bit_count: u8) -> Result<i32, IrisNetError> {
        let raw = self.read_bits(bit_count)?;
        if bit_count == 32 {
            return Ok(raw as i32);
        }
        let sign_bit = 1u32 << (bit_count - 1);
        if (raw & sign_bit) != 0 {
            let extend_mask = !((1u32 << bit_count) - 1);
            Ok((raw | extend_mask) as i32)
        } else {
            Ok(raw as i32)
        }
    }

    /// Read a compact `u32` written by [`BitPackWriter::write_compact_u32`].
    pub fn read_compact_u32(&mut self) -> Result<u32, IrisNetError> {
        let tag = self.read_bits(2)?;
        let bit_width = match tag {
            0 => 8u8,
            1 => 16u8,
            2 => 24u8,
            _ => 32u8,
        };
        self.read_bits(bit_width)
    }
}

/// Pack a unit quaternion `[x, y, z, w]` into 48 bits (`[u8; 6]`) using smallest-three encoding.
///
/// Bit layout (`48` bits total vs `128` bits raw `f32x4`):
/// - Bits `0..2`: `largest_idx` (`0..=3`)
/// - Bits `2..17`: smallest component `0` (`15`-bit centered signed fixed point in `[-1/sqrt(2), +1/sqrt(2)]`)
/// - Bits `17..32`: smallest component `1` (`15`-bit centered signed fixed point)
/// - Bits `32..47`: smallest component `2` (`15`-bit centered signed fixed point)
/// - Bit `47`: reserved/flag bit (`0` by default; see [`pack_quat_smallest_three_48_with_flag`])
///
/// Guarantees worst-case geodesic rotation error `< 1.5e-4` rad (`< 2e-4` rad bound) and
/// canonical double-cover handling (`q` and `-q` encode identically).
pub fn pack_quat_smallest_three_48(quat: [f32; 4]) -> Result<[u8; 6], IrisNetError> {
    pack_quat_smallest_three_48_with_flag(quat, false)
}

/// Pack a unit quaternion `[x, y, z, w]` into 48 bits (`[u8; 6]`) along with 1 flag bit in bit 47.
pub fn pack_quat_smallest_three_48_with_flag(
    quat: [f32; 4],
    reserved_flag: bool,
) -> Result<[u8; 6], IrisNetError> {
    if !quat.iter().all(|c| c.is_finite()) {
        return Err(IrisNetError::NonFiniteFloat);
    }

    let q64 = [
        f64::from(quat[0]),
        f64::from(quat[1]),
        f64::from(quat[2]),
        f64::from(quat[3]),
    ];
    let len_sq = q64[0] * q64[0] + q64[1] * q64[1] + q64[2] * q64[2] + q64[3] * q64[3];
    if len_sq <= 1e-10 {
        return Err(IrisNetError::InvalidQuaternion);
    }
    let inv_len = 1.0 / len_sq.sqrt();
    let mut norm = [
        q64[0] * inv_len,
        q64[1] * inv_len,
        q64[2] * inv_len,
        q64[3] * inv_len,
    ];

    let mut largest_idx = 0usize;
    let mut largest_abs = norm[0].abs();
    for (i, &c) in norm.iter().enumerate().skip(1) {
        let a = c.abs();
        if a > largest_abs {
            largest_abs = a;
            largest_idx = i;
        }
    }

    // Canonicalize hemisphere so omitted largest component is always non-negative.
    if norm[largest_idx] < 0.0 {
        for c in &mut norm {
            *c = -*c;
        }
    }

    let mut smallest = [0.0_f64; 3];
    let mut s_idx = 0usize;
    for (i, &c) in norm.iter().enumerate() {
        if i != largest_idx {
            smallest[s_idx] = c;
            s_idx += 1;
        }
    }

    let scale = f64::from(QUAT_Q15_MAX) * SQRT_2;
    let mut encoded = [0u64; 3];
    for i in 0..3 {
        let signed = (smallest[i] * scale)
            .round()
            .clamp(-f64::from(QUAT_Q15_MAX), f64::from(QUAT_Q15_MAX)) as i32;
        encoded[i] = (signed + QUAT_Q15_MAX) as u64;
    }

    let packed: u64 = (largest_idx as u64)
        | (encoded[0] << 2)
        | (encoded[1] << 17)
        | (encoded[2] << 32)
        | (u64::from(reserved_flag) << 47);

    let le = packed.to_le_bytes();
    Ok([le[0], le[1], le[2], le[3], le[4], le[5]])
}

/// Unpack a 48-bit (`[u8; 6]`) smallest-three encoded unit quaternion `[x, y, z, w]`.
#[must_use]
pub fn unpack_quat_smallest_three_48(bytes: [u8; 6]) -> [f32; 4] {
    unpack_quat_smallest_three_48_with_flag(bytes).0
}

/// Unpack a 48-bit (`[u8; 6]`) smallest-three quaternion and its bit-47 reserved flag.
#[must_use]
pub fn unpack_quat_smallest_three_48_with_flag(bytes: [u8; 6]) -> ([f32; 4], bool) {
    let packed = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], 0, 0,
    ]);
    let largest_idx = (packed & 0x03) as usize;
    let inv_scale = FRAC_1_SQRT_2 / f64::from(QUAT_Q15_MAX);

    let mut c = [0.0_f64; 3];
    for (i, slot) in c.iter_mut().enumerate() {
        let raw_u = ((packed >> (2 + i * 15)) & 0x7FFF) as i32;
        let signed = (raw_u - QUAT_Q15_MAX).clamp(-QUAT_Q15_MAX, QUAT_Q15_MAX);
        *slot = f64::from(signed) * inv_scale;
    }

    let sum_sq = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
    let largest = (1.0 - sum_sq).max(0.0).sqrt();

    let raw = match largest_idx {
        0 => [largest, c[0], c[1], c[2]],
        1 => [c[0], largest, c[1], c[2]],
        2 => [c[0], c[1], largest, c[2]],
        _ => [c[0], c[1], c[2], largest],
    };

    let len_sq = raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2] + raw[3] * raw[3];
    let inv_len = if len_sq > 1e-12 {
        1.0 / len_sq.sqrt()
    } else {
        1.0
    };
    let flag = ((packed >> 47) & 1) != 0;
    (
        [
            (raw[0] * inv_len) as f32,
            (raw[1] * inv_len) as f32,
            (raw[2] * inv_len) as f32,
            (raw[3] * inv_len) as f32,
        ],
        flag,
    )
}

/// Configurable world-space bounds and precision for fixed-point `Vec3` bitpacking.
///
/// Mirrors UE 5.9 `FVectorNetQuantize{,10,100}NetSerializer` while computing exact minimal
/// bit widths per axis (`1..=32` bits) for millimeter/centimeter precision.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct QuantizedVec3Bounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub precision: f32,
    bits_per_axis: [u8; 3],
    max_step: [u32; 3],
}

impl Default for QuantizedVec3Bounds {
    fn default() -> Self {
        Self::arena_1km_mm()
    }
}

impl QuantizedVec3Bounds {
    /// Construct bounded fixed-point 3D quantizer covering `[min, max]` at `precision` meters.
    pub fn new(min: [f32; 3], max: [f32; 3], precision: f32) -> Result<Self, IrisNetError> {
        if !min.iter().all(|v| v.is_finite())
            || !max.iter().all(|v| v.is_finite())
            || !precision.is_finite()
        {
            return Err(IrisNetError::NonFiniteFloat);
        }
        if precision <= 0.0 {
            return Err(IrisNetError::InvalidQuantizeBounds(
                "precision must be strictly positive",
            ));
        }

        let mut bits_per_axis = [1u8; 3];
        let mut max_step = [0u32; 3];

        for axis in 0..3 {
            if max[axis] < min[axis] {
                return Err(IrisNetError::InvalidQuantizeBounds(
                    "max bound must be >= min bound on all axes",
                ));
            }
            let span = f64::from(max[axis]) - f64::from(min[axis]);
            let steps_f = (span / f64::from(precision)).ceil();
            if steps_f > f64::from(u32::MAX) {
                return Err(IrisNetError::InvalidQuantizeBounds(
                    "span / precision exceeds 32-bit unsigned quantization capacity",
                ));
            }
            let steps = steps_f as u32;
            max_step[axis] = steps;
            let bits_needed = if steps == 0 {
                1u8
            } else {
                (u64::from(steps) + 1)
                    .next_power_of_two()
                    .trailing_zeros()
                    .clamp(1, 32) as u8
            };
            bits_per_axis[axis] = bits_needed;
        }

        Ok(Self {
            min,
            max,
            precision,
            bits_per_axis,
            max_step,
        })
    }

    /// Preset covering `[-512.0, +512.0]` m on all axes at `1 mm` (`0.001` m) precision (`20` bits/axis).
    #[must_use]
    pub fn arena_1km_mm() -> Self {
        Self::new([-512.0; 3], [512.0; 3], 0.001).expect("static valid arena bounds")
    }

    /// Preset covering `[-10_000.0, +10_000.0]` m on all axes at `1 cm` (`0.01` m) precision (`21` bits/axis).
    #[must_use]
    pub fn world_20km_cm() -> Self {
        Self::new([-10_000.0; 3], [10_000.0; 3], 0.01).expect("static valid world bounds")
    }

    /// Bit widths required for X, Y, and Z axes (`1..=32`).
    #[must_use]
    pub const fn bits_per_axis(&self) -> [u8; 3] {
        self.bits_per_axis
    }

    /// Total bit payload of an encoded quantized `Vec3`.
    #[must_use]
    pub const fn total_bits(&self) -> usize {
        self.bits_per_axis[0] as usize
            + self.bits_per_axis[1] as usize
            + self.bits_per_axis[2] as usize
    }

    /// Quantize a world coordinate `[x, y, z]` into clamped integer grid indices.
    pub fn quantize(&self, v: [f32; 3]) -> Result<[u32; 3], IrisNetError> {
        if !v.iter().all(|c| c.is_finite()) {
            return Err(IrisNetError::NonFiniteFloat);
        }
        let mut q = [0u32; 3];
        for axis in 0..3 {
            let clamped = v[axis].clamp(self.min[axis], self.max[axis]);
            let offset =
                (f64::from(clamped) - f64::from(self.min[axis])) / f64::from(self.precision);
            let step = (offset.round() as u64).min(u64::from(self.max_step[axis])) as u32;
            q[axis] = step;
        }
        Ok(q)
    }

    /// Reconstruct world coordinate `[x, y, z]` from quantized grid indices.
    #[must_use]
    pub fn dequantize(&self, q: [u32; 3]) -> [f32; 3] {
        [
            (f64::from(self.min[0])
                + f64::from(q[0].min(self.max_step[0])) * f64::from(self.precision))
                as f32,
            (f64::from(self.min[1])
                + f64::from(q[1].min(self.max_step[1])) * f64::from(self.precision))
                as f32,
            (f64::from(self.min[2])
                + f64::from(q[2].min(self.max_step[2])) * f64::from(self.precision))
                as f32,
        ]
    }

    /// Quantize and write `[x, y, z]` into `writer`.
    pub fn write(&self, writer: &mut BitPackWriter, v: [f32; 3]) -> Result<(), IrisNetError> {
        let q = self.quantize(v)?;
        for (val, bits) in q.into_iter().zip(self.bits_per_axis) {
            writer.write_bits(val, bits)?;
        }
        Ok(())
    }

    /// Read and dequantize `[x, y, z]` from `reader`.
    pub fn read(&self, reader: &mut BitPackReader<'_>) -> Result<[f32; 3], IrisNetError> {
        let mut q = [0u32; 3];
        for (slot, bits) in q.iter_mut().zip(self.bits_per_axis) {
            *slot = reader.read_bits(bits)?;
        }
        Ok(self.dequantize(q))
    }
}

/// Network-replicated entity transform & gameplay state snapshot.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ReplicatedTransformState {
    pub entity_id: u32,
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    pub velocity: [f32; 3],
    pub flags: u16,
}

/// Result of encoding a delta transform packet against an optional client ACKed baseline.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DeltaEncodedPacket {
    pub bytes: Vec<u8>,
    pub bit_len: usize,
    pub change_mask: u8,
    pub has_baseline: bool,
}

fn default_velocity_bounds() -> QuantizedVec3Bounds {
    QuantizedVec3Bounds::new(
        [DEFAULT_VEL_MIN; 3],
        [DEFAULT_VEL_MAX; 3],
        DEFAULT_VEL_PRECISION,
    )
    .expect("static valid velocity bounds")
}

/// Encode `current` transform state relative to `baseline` using Iris-style quantized changemask delta packing.
///
/// Header bits:
/// - `1` bit: `has_baseline`
/// - `4` bits: dirty `change_mask` (`DELTA_FIELD_POSITION | ROTATION | VELOCITY | FLAGS`)
/// - Compact `entity_id` (`2`-bit byte-size tag + `8/16/24/32` bits)
///
/// If `baseline` is `Some` and no quantized fields differ, `change_mask == 0` and zero field
/// payload bits are emitted (only header bits).
pub fn encode_delta_packet(
    current: &ReplicatedTransformState,
    baseline: Option<&ReplicatedTransformState>,
    pos_bounds: &QuantizedVec3Bounds,
) -> Result<DeltaEncodedPacket, IrisNetError> {
    let vel_bounds = default_velocity_bounds();
    let cur_pos_q = pos_bounds.quantize(current.position)?;
    let cur_quat_48 = pack_quat_smallest_three_48(current.rotation)?;
    let cur_vel_q = vel_bounds.quantize(current.velocity)?;

    let (has_baseline, change_mask) = match baseline {
        Some(base) => {
            let base_pos_q = pos_bounds.quantize(base.position)?;
            let base_quat_48 = pack_quat_smallest_three_48(base.rotation)?;
            let base_vel_q = vel_bounds.quantize(base.velocity)?;

            let mut mask = 0u8;
            if cur_pos_q != base_pos_q {
                mask |= DELTA_FIELD_POSITION;
            }
            if cur_quat_48 != base_quat_48 {
                mask |= DELTA_FIELD_ROTATION;
            }
            if cur_vel_q != base_vel_q {
                mask |= DELTA_FIELD_VELOCITY;
            }
            if current.flags != base.flags {
                mask |= DELTA_FIELD_FLAGS;
            }
            (true, mask)
        }
        None => (
            false,
            DELTA_FIELD_POSITION | DELTA_FIELD_ROTATION | DELTA_FIELD_VELOCITY | DELTA_FIELD_FLAGS,
        ),
    };

    let mut writer = BitPackWriter::new();
    writer.write_bool(has_baseline)?;
    writer.write_bits(u32::from(change_mask), 4)?;
    writer.write_compact_u32(current.entity_id)?;

    if (change_mask & DELTA_FIELD_POSITION) != 0 {
        let bits = pos_bounds.bits_per_axis();
        for axis in 0..3 {
            writer.write_bits(cur_pos_q[axis], bits[axis])?;
        }
    }
    if (change_mask & DELTA_FIELD_ROTATION) != 0 {
        for byte in cur_quat_48 {
            writer.write_bits(u32::from(byte), 8)?;
        }
    }
    if (change_mask & DELTA_FIELD_VELOCITY) != 0 {
        let bits = vel_bounds.bits_per_axis();
        for axis in 0..3 {
            writer.write_bits(cur_vel_q[axis], bits[axis])?;
        }
    }
    if (change_mask & DELTA_FIELD_FLAGS) != 0 {
        writer.write_bits(u32::from(current.flags), 16)?;
    }

    let bit_len = writer.bit_pos();
    Ok(DeltaEncodedPacket {
        bytes: writer.into_bytes(),
        bit_len,
        change_mask,
        has_baseline,
    })
}

/// Decode a delta packet encoded by [`encode_delta_packet`] using the matching `baseline` snapshot.
pub fn decode_delta_packet(
    packet_bytes: &[u8],
    baseline: Option<&ReplicatedTransformState>,
    pos_bounds: &QuantizedVec3Bounds,
) -> Result<ReplicatedTransformState, IrisNetError> {
    let vel_bounds = default_velocity_bounds();
    let mut reader = BitPackReader::new(packet_bytes);

    let has_baseline = reader.read_bool()?;
    let change_mask = reader.read_bits(4)? as u8;
    let entity_id = reader.read_compact_u32()?;

    let mut out = if has_baseline {
        match baseline {
            Some(base) => *base,
            None => {
                return Err(IrisNetError::InvalidQuantizeBounds(
                    "delta packet requires baseline snapshot",
                ));
            }
        }
    } else {
        ReplicatedTransformState {
            entity_id,
            position: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            velocity: [0.0; 3],
            flags: 0,
        }
    };
    out.entity_id = entity_id;

    if (change_mask & DELTA_FIELD_POSITION) != 0 {
        out.position = pos_bounds.read(&mut reader)?;
    }
    if (change_mask & DELTA_FIELD_ROTATION) != 0 {
        let mut quat_bytes = [0u8; 6];
        for slot in &mut quat_bytes {
            *slot = reader.read_bits(8)? as u8;
        }
        out.rotation = unpack_quat_smallest_three_48(quat_bytes);
    }
    if (change_mask & DELTA_FIELD_VELOCITY) != 0 {
        out.velocity = vel_bounds.read(&mut reader)?;
    }
    if (change_mask & DELTA_FIELD_FLAGS) != 0 {
        out.flags = reader.read_bits(16)? as u16;
    }

    Ok(out)
}

/// Tuning parameters for [`IrisSpatialPrioritizer`], mirroring UE 5.9 `UFieldOfViewNetObjectPrioritizerConfig`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct IrisSpatialPrioritizerConfig {
    pub inner_sphere_radius_m: f32,
    pub outer_sphere_radius_m: f32,
    pub inner_sphere_priority: f32,
    pub outer_sphere_priority: f32,
    pub cone_fov_degrees: f32,
    pub inner_cone_length_m: f32,
    pub cone_length_m: f32,
    pub cone_max_priority: f32,
    pub cone_min_priority: f32,
    pub outside_priority: f32,
    pub velocity_delta_weight: f32,
    pub starvation_boost_per_tick: f32,
}

impl Default for IrisSpatialPrioritizerConfig {
    fn default() -> Self {
        Self {
            inner_sphere_radius_m: 15.0,
            outer_sphere_radius_m: 100.0,
            inner_sphere_priority: 1.0,
            outer_sphere_priority: 0.25,
            cone_fov_degrees: 60.0,
            inner_cone_length_m: 25.0,
            cone_length_m: 200.0,
            cone_max_priority: 1.0,
            cone_min_priority: 0.20,
            outside_priority: 0.05,
            velocity_delta_weight: 0.15,
            starvation_boost_per_tick: 0.05,
        }
    }
}

/// Connection camera view position and forward direction for spatial prioritization.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ReplicationCameraView {
    pub position: [f32; 3],
    pub forward: [f32; 3],
}

/// Replicated entity candidate submitted to [`IrisSpatialPrioritizer`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PrioritizedEntityCandidate {
    pub entity_id: u32,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub prev_velocity: [f32; 3],
    pub ticks_since_last_sent: u32,
    pub estimated_bytes: usize,
    pub dirty: bool,
}

/// Scored and budget-selected entity scheduled for replication on the current tick.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PrioritizedEntitySelection {
    pub entity_id: u32,
    pub priority: f32,
    pub estimated_bytes: usize,
}

/// UE 5.9 `Iris`-inspired spatial FOV, distance, velocity-delta, and anti-starvation entity prioritizer.
#[derive(Clone, Debug)]
pub struct IrisSpatialPrioritizer {
    pub config: IrisSpatialPrioritizerConfig,
}

impl Default for IrisSpatialPrioritizer {
    fn default() -> Self {
        Self::new(IrisSpatialPrioritizerConfig::default())
    }
}

impl IrisSpatialPrioritizer {
    /// Construct a spatial prioritizer with `config`.
    #[must_use]
    pub const fn new(config: IrisSpatialPrioritizerConfig) -> Self {
        Self { config }
    }

    /// Compute the scalar replication priority score for `entity` relative to `view`.
    ///
    /// Returns `0.0` when the entity is clean (`!entity.dirty`) and has no starvation backlog.
    #[must_use]
    pub fn score_entity(
        &self,
        view: &ReplicationCameraView,
        entity: &PrioritizedEntityCandidate,
    ) -> f32 {
        if !entity.dirty && entity.ticks_since_last_sent == 0 {
            return 0.0;
        }
        if !view.position.iter().all(|c| c.is_finite())
            || !view.forward.iter().all(|c| c.is_finite())
            || !entity.position.iter().all(|c| c.is_finite())
            || !entity.velocity.iter().all(|c| c.is_finite())
            || !entity.prev_velocity.iter().all(|c| c.is_finite())
        {
            return 0.0;
        }

        let dx = entity.position[0] - view.position[0];
        let dy = entity.position[1] - view.position[1];
        let dz = entity.position[2] - view.position[2];
        let dist_sq = dx * dx + dy * dy + dz * dz;
        let dist = dist_sq.sqrt();

        let mut spatial_prio = self.config.outside_priority;

        let inner_r = self.config.inner_sphere_radius_m.max(0.0);
        let outer_r = self.config.outer_sphere_radius_m.max(inner_r);
        if dist <= inner_r {
            spatial_prio = spatial_prio.max(self.config.inner_sphere_priority);
        } else if dist <= outer_r {
            spatial_prio = spatial_prio.max(self.config.outer_sphere_priority);
        }

        // Camera view cone dot-product falloff (mirrors UFieldOfViewNetObjectPrioritizer).
        let fwd_len = (view.forward[0] * view.forward[0]
            + view.forward[1] * view.forward[1]
            + view.forward[2] * view.forward[2])
            .sqrt();
        if fwd_len > 1e-5 && dist > 1e-5 && dist <= self.config.cone_length_m {
            let inv_fwd = 1.0 / fwd_len;
            let inv_dist = 1.0 / dist;
            let dot = ((dx * view.forward[0] + dy * view.forward[1] + dz * view.forward[2])
                * inv_fwd
                * inv_dist)
                .clamp(-1.0, 1.0);
            let half_fov_rad = (self.config.cone_fov_degrees.clamp(1.0, 179.0) * 0.5).to_radians();
            if dot >= half_fov_rad.cos() {
                let inner_c = self.config.inner_cone_length_m.max(0.0);
                let outer_c = self.config.cone_length_m.max(inner_c + 1e-3);
                let cone_prio = if dist <= inner_c {
                    self.config.cone_max_priority
                } else {
                    let t = ((dist - inner_c) / (outer_c - inner_c)).clamp(0.0, 1.0);
                    self.config.cone_max_priority
                        + t * (self.config.cone_min_priority - self.config.cone_max_priority)
                };
                spatial_prio = spatial_prio.max(cone_prio);
            }
        } else if dist <= 1e-5 {
            spatial_prio = spatial_prio.max(self.config.cone_max_priority);
        }

        let dvx = entity.velocity[0] - entity.prev_velocity[0];
        let dvy = entity.velocity[1] - entity.prev_velocity[1];
        let dvz = entity.velocity[2] - entity.prev_velocity[2];
        let vel_delta = (dvx * dvx + dvy * dvy + dvz * dvz).sqrt();
        let vel_boost = vel_delta * self.config.velocity_delta_weight.max(0.0);

        let starvation_boost =
            (entity.ticks_since_last_sent as f32) * self.config.starvation_boost_per_tick.max(0.0);

        (spatial_prio + vel_boost + starvation_boost).max(0.0)
    }

    /// Score all `candidates` and greedily select the highest-priority subset fitting within `byte_budget`.
    ///
    /// Scales linearly with `candidates.len()` (handles `1,000+` entities rapidly) and guarantees
    /// deterministic ordering with starvation tie-breaking.
    #[must_use]
    pub fn select_within_budget(
        &self,
        view: &ReplicationCameraView,
        candidates: &[PrioritizedEntityCandidate],
        byte_budget: usize,
    ) -> Vec<PrioritizedEntitySelection> {
        if byte_budget == 0 || candidates.is_empty() {
            return Vec::new();
        }

        let mut scored: Vec<(usize, f32, u32)> = candidates
            .iter()
            .enumerate()
            .filter_map(|(idx, c)| {
                if c.estimated_bytes == 0 || c.estimated_bytes > byte_budget {
                    return None;
                }
                let prio = self.score_entity(view, c);
                if prio > 0.0 {
                    Some((idx, prio, c.ticks_since_last_sent))
                } else {
                    None
                }
            })
            .collect();

        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| candidates[a.0].entity_id.cmp(&candidates[b.0].entity_id))
        });

        let mut used_bytes = 0usize;
        let mut selected = Vec::new();
        for (idx, prio, _) in scored {
            let cand = &candidates[idx];
            if used_bytes + cand.estimated_bytes <= byte_budget {
                used_bytes += cand.estimated_bytes;
                selected.push(PrioritizedEntitySelection {
                    entity_id: cand.entity_id,
                    priority: prio,
                    estimated_bytes: cand.estimated_bytes,
                });
            }
        }
        selected
    }

    /// Update starvation counters after a tick: sent entities reset to `0`; unsent dirty entities increment by `1`.
    pub fn update_starvation_after_tick(
        candidates: &mut [PrioritizedEntityCandidate],
        sent: &[PrioritizedEntitySelection],
    ) {
        let sent_ids: BTreeSet<u32> = sent.iter().map(|s| s.entity_id).collect();
        for c in candidates.iter_mut() {
            if sent_ids.contains(&c.entity_id) {
                c.ticks_since_last_sent = 0;
            } else if c.dirty || c.ticks_since_last_sent > 0 {
                c.ticks_since_last_sent = c.ticks_since_last_sent.saturating_add(1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quat_angular_error_rad(a: [f32; 4], b: [f32; 4]) -> f64 {
        let norm = |q: [f32; 4]| -> [f64; 4] {
            let q64 = [
                f64::from(q[0]),
                f64::from(q[1]),
                f64::from(q[2]),
                f64::from(q[3]),
            ];
            let len =
                (q64[0] * q64[0] + q64[1] * q64[1] + q64[2] * q64[2] + q64[3] * q64[3]).sqrt();
            [q64[0] / len, q64[1] / len, q64[2] / len, q64[3] / len]
        };
        let na = norm(a);
        let nb = norm(b);
        let dot = (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2] + na[3] * nb[3])
            .abs()
            .clamp(0.0, 1.0);
        2.0 * dot.acos()
    }

    #[test]
    fn bitstream_roundtrip_across_all_bit_widths_1_to_32() {
        let mut writer = BitPackWriter::new();
        let mut expected = Vec::new();

        for width in 1u8..=32u8 {
            let mask = if width == 32 {
                u32::MAX
            } else {
                (1u32 << width) - 1
            };
            let val = (0xA5A5_5A5A_u32.wrapping_mul(u32::from(width) + 3)) & mask;
            writer.write_bits(val, width).expect("write succeeds");
            expected.push((width, val));
        }

        let bit_len = writer.bit_pos();
        assert_eq!(bit_len, (1..=32).sum::<usize>());
        let bytes = writer.into_bytes();

        let mut reader = BitPackReader::with_bit_len(&bytes, bit_len).expect("valid bit len");
        for (width, val) in expected {
            let got = reader.read_bits(width).expect("read succeeds");
            assert_eq!(got, val, "mismatch at bit width {width}");
        }
        assert_eq!(reader.bits_remaining(), 0);
        assert_eq!(
            reader.read_bits(1),
            Err(IrisNetError::UnexpectedEndOfStream)
        );
    }

    #[test]
    fn bitstream_signed_values_bools_and_bounds_errors() {
        let mut writer = BitPackWriter::with_max_bytes(4);
        assert_eq!(
            writer.write_bits(1, 0),
            Err(IrisNetError::InvalidBitCount(0))
        );
        assert_eq!(
            writer.write_bits(1, 33),
            Err(IrisNetError::InvalidBitCount(33))
        );
        assert_eq!(
            writer.write_signed_bits(16, 5),
            Err(IrisNetError::SignedValueOutOfRange {
                value: 16,
                bit_count: 5
            })
        );

        writer.write_bool(true).unwrap();
        writer.write_signed_bits(-16, 5).unwrap();
        writer.write_signed_bits(15, 5).unwrap();
        writer.write_bits(0x3FFF, 14).unwrap();
        // 1 + 5 + 5 + 14 = 25 bits used; 7 bits left in 4-byte cap -> 8 bits overflows cleanly.
        assert_eq!(
            writer.write_bits(1, 8),
            Err(IrisNetError::BitStreamOverflow)
        );

        let bytes = writer.into_bytes();
        let mut reader = BitPackReader::new(&bytes);
        assert!(reader.read_bool().unwrap());
        assert_eq!(reader.read_signed_bits(5).unwrap(), -16);
        assert_eq!(reader.read_signed_bits(5).unwrap(), 15);
        assert_eq!(reader.read_bits(14).unwrap(), 0x3FFF);
    }

    #[test]
    fn quat_smallest_three_48_roundtrip_axis_aligned_antipodal_and_arbitrary() {
        let cases: &[[f32; 4]] = &[
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, -1.0], // antipodal identity
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.5, 0.5, 0.5, 0.5],
            [-0.5, 0.5, -0.5, 0.5],
            [0.182574, -0.365148, 0.547723, 0.730297], // normalized arbitrary
            [-0.71, 0.42, -0.33, 0.45],
        ];

        for &q in cases {
            let packed = pack_quat_smallest_three_48_with_flag(q, true).expect("valid quat");
            assert_eq!(packed.len(), 6); // 48 bits
            let (decoded, flag) = unpack_quat_smallest_three_48_with_flag(packed);
            assert!(flag);

            let err_rad = quat_angular_error_rad(q, decoded);
            assert!(
                err_rad < 2e-4,
                "quaternion angular error {err_rad} rad exceeded 2e-4 for {q:?} -> {decoded:?}"
            );
        }

        // Antipodal quaternions must produce identical canonical 48-bit wire representation.
        let p_pos =
            pack_quat_smallest_three_48([0.3, -0.4, 0.5, std::f32::consts::FRAC_1_SQRT_2]).unwrap();
        let p_neg =
            pack_quat_smallest_three_48([-0.3, 0.4, -0.5, -std::f32::consts::FRAC_1_SQRT_2])
                .unwrap();
        assert_eq!(p_pos, p_neg);
    }

    #[test]
    fn quat_smallest_three_48_rejects_degenerate_and_non_finite() {
        assert_eq!(
            pack_quat_smallest_three_48([0.0, 0.0, 0.0, 0.0]),
            Err(IrisNetError::InvalidQuaternion)
        );
        assert_eq!(
            pack_quat_smallest_three_48([f32::NAN, 0.0, 0.0, 1.0]),
            Err(IrisNetError::NonFiniteFloat)
        );
        assert_eq!(
            pack_quat_smallest_three_48([0.0, f32::INFINITY, 0.0, 1.0]),
            Err(IrisNetError::NonFiniteFloat)
        );
    }

    #[test]
    fn quantized_vec3_bounds_millimeter_and_centimeter_precision() {
        let mm_bounds = QuantizedVec3Bounds::arena_1km_mm();
        assert_eq!(mm_bounds.bits_per_axis(), [20, 20, 20]);

        let mut writer = BitPackWriter::new();
        let pos = [-123.456, 0.789, 412.345];
        mm_bounds.write(&mut writer, pos).unwrap();
        assert_eq!(writer.bit_pos(), 60);

        let bytes = writer.into_bytes();
        let mut reader = BitPackReader::new(&bytes);
        let decoded = mm_bounds.read(&mut reader).unwrap();
        for axis in 0..3 {
            assert!(
                (decoded[axis] - pos[axis]).abs() <= 0.001,
                "mm drift on axis {axis}: {} vs {}",
                decoded[axis],
                pos[axis]
            );
        }

        let cm_bounds = QuantizedVec3Bounds::world_20km_cm();
        let big_pos = [-8765.43, 1234.56, 9999.99];
        let q = cm_bounds.quantize(big_pos).unwrap();
        let big_dec = cm_bounds.dequantize(q);
        for axis in 0..3 {
            assert!((big_dec[axis] - big_pos[axis]).abs() <= 0.01);
        }
    }

    #[test]
    fn delta_baseline_unchanged_state_requires_only_header_bits() {
        let bounds = QuantizedVec3Bounds::arena_1km_mm();
        let baseline = ReplicatedTransformState {
            entity_id: 42,
            position: [12.345, -67.890, 3.210],
            rotation: [0.0, 0.70710677, 0.0, 0.70710677],
            velocity: [4.5, 0.0, -2.25],
            flags: 0x00A5,
        };

        // Full packet (no baseline) vs unchanged delta packet (with baseline).
        let full_pkt = encode_delta_packet(&baseline, None, &bounds).unwrap();
        assert!(!full_pkt.has_baseline);
        assert_eq!(full_pkt.change_mask, 0b1111);
        assert!(full_pkt.bit_len > 150);

        // Identical state + tiny sub-LSB noise < 0.1 mm produces 0 dirty fields -> header-only bits!
        let slightly_noisy = ReplicatedTransformState {
            position: [12.34502, -67.89001, 3.21001],
            ..baseline
        };
        let delta_pkt = encode_delta_packet(&slightly_noisy, Some(&baseline), &bounds).unwrap();
        assert!(delta_pkt.has_baseline);
        assert_eq!(delta_pkt.change_mask, 0);
        // Header only = 1 (has_baseline) + 4 (mask) + 2 (id tag) + 8 (id=42) = 15 bits (2 bytes)!
        assert_eq!(delta_pkt.bit_len, 15);
        assert_eq!(delta_pkt.bytes.len(), 2);

        let decoded = decode_delta_packet(&delta_pkt.bytes, Some(&baseline), &bounds).unwrap();
        assert_eq!(decoded, baseline);
    }

    #[test]
    fn delta_baseline_partial_dirty_fields_transmit_only_changed_fields() {
        let bounds = QuantizedVec3Bounds::arena_1km_mm();
        let baseline = ReplicatedTransformState {
            entity_id: 7,
            position: [1.0, 2.0, 3.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            velocity: [0.0, 0.0, 0.0],
            flags: 1,
        };

        // Only rotation changed.
        let rotated = ReplicatedTransformState {
            rotation: [0.0, 0.38268343, 0.0, 0.9238795], // 45 deg Y
            ..baseline
        };
        let pkt = encode_delta_packet(&rotated, Some(&baseline), &bounds).unwrap();
        assert_eq!(pkt.change_mask, DELTA_FIELD_ROTATION);
        // 15 header bits + 48 quat bits = 63 bits (8 bytes) vs full ~172 bits!
        assert_eq!(pkt.bit_len, 63);

        let decoded = decode_delta_packet(&pkt.bytes, Some(&baseline), &bounds).unwrap();
        assert_eq!(decoded.entity_id, baseline.entity_id);
        assert_eq!(decoded.position, baseline.position);
        assert_eq!(decoded.velocity, baseline.velocity);
        assert_eq!(decoded.flags, baseline.flags);
        assert!(quat_angular_error_rad(rotated.rotation, decoded.rotation) < 2e-4);
    }

    #[test]
    fn spatial_prioritizer_prefers_in_cone_and_nearby_accelerating_entities() {
        let prioritizer = IrisSpatialPrioritizer::default();
        let view = ReplicationCameraView {
            position: [0.0, 0.0, 0.0],
            forward: [0.0, 0.0, 1.0],
        };

        let in_cone_fast = PrioritizedEntityCandidate {
            entity_id: 1,
            position: [0.0, 0.0, 40.0],
            velocity: [15.0, 0.0, 0.0],
            prev_velocity: [0.0, 0.0, 0.0],
            ticks_since_last_sent: 0,
            estimated_bytes: 12,
            dirty: true,
        };
        let behind_far = PrioritizedEntityCandidate {
            entity_id: 2,
            position: [0.0, 0.0, -140.0],
            velocity: [0.0, 0.0, 0.0],
            prev_velocity: [0.0, 0.0, 0.0],
            ticks_since_last_sent: 0,
            estimated_bytes: 12,
            dirty: true,
        };
        let clean_idle = PrioritizedEntityCandidate {
            entity_id: 3,
            position: [0.0, 0.0, 5.0],
            velocity: [0.0, 0.0, 0.0],
            prev_velocity: [0.0, 0.0, 0.0],
            ticks_since_last_sent: 0,
            estimated_bytes: 12,
            dirty: false,
        };

        let s1 = prioritizer.score_entity(&view, &in_cone_fast);
        let s2 = prioritizer.score_entity(&view, &behind_far);
        let s3 = prioritizer.score_entity(&view, &clean_idle);
        assert!(
            s1 > s2 * 10.0,
            "in-cone accelerating entity should far outrank rear entity ({s1} vs {s2})"
        );
        assert_eq!(s3, 0.0);
    }

    #[test]
    fn spatial_prioritizer_1000_entities_budget_and_starvation_guarantee() {
        let prioritizer = IrisSpatialPrioritizer::default();
        let view = ReplicationCameraView {
            position: [0.0, 0.0, 0.0],
            forward: [0.0, 0.0, 1.0],
        };

        // 1,200 replicated entities: first 20 are close/in-cone high-action actors; remaining 1,180 are distant/behind.
        let mut entities: Vec<PrioritizedEntityCandidate> = (0..1200u32)
            .map(|id| {
                let is_foreground = id < 20;
                PrioritizedEntityCandidate {
                    entity_id: id,
                    position: if is_foreground {
                        [0.0, 0.0, 10.0 + (id as f32)]
                    } else {
                        [
                            ((id % 50) as f32) * 3.0,
                            0.0,
                            -150.0 - ((id / 50) as f32) * 5.0,
                        ]
                    },
                    velocity: if is_foreground {
                        [8.0, 0.0, 0.0]
                    } else {
                        [0.0; 3]
                    },
                    prev_velocity: [0.0; 3],
                    ticks_since_last_sent: 0,
                    estimated_bytes: 16,
                    dirty: true,
                }
            })
            .collect();

        // Tight cap: only 160 bytes = 10 entities per tick!
        let byte_budget = 160usize;
        let mut ever_sent = BTreeSet::new();

        // Foreground entities score ~2.20, so background entities catch up after ~43 ticks of starvation
        // boost (0.05/tick) and then drain 10/tick across the remaining ~118 ticks -> guaranteed within 180 ticks.
        for _tick in 0..180 {
            let chosen = prioritizer.select_within_budget(&view, &entities, byte_budget);
            let used: usize = chosen.iter().map(|c| c.estimated_bytes).sum();
            assert!(used <= byte_budget);
            for item in &chosen {
                ever_sent.insert(item.entity_id);
            }
            IrisSpatialPrioritizer::update_starvation_after_tick(&mut entities, &chosen);
        }

        assert_eq!(
            ever_sent.len(),
            1200,
            "starvation boost failed to deliver all 1,200 entities under tight cap (delivered {})",
            ever_sent.len()
        );
    }

    #[test]
    fn compact_u32_and_delta_error_handling_boundaries() {
        let mut writer = BitPackWriter::new();
        for &id in &[
            0u32,
            255,
            256,
            65_535,
            65_536,
            0x00FF_FFFF,
            0x0100_0000,
            u32::MAX,
        ] {
            writer.write_compact_u32(id).unwrap();
        }
        let bytes = writer.into_bytes();
        let mut reader = BitPackReader::new(&bytes);
        for &expected in &[
            0u32,
            255,
            256,
            65_535,
            65_536,
            0x00FF_FFFF,
            0x0100_0000,
            u32::MAX,
        ] {
            assert_eq!(reader.read_compact_u32().unwrap(), expected);
        }

        // Missing baseline when decoding a baseline-dependent delta packet must return clean error.
        let bounds = QuantizedVec3Bounds::arena_1km_mm();
        let state = ReplicatedTransformState {
            entity_id: 9,
            position: [1.0, 2.0, 3.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            velocity: [0.0; 3],
            flags: 0,
        };
        let pkt = encode_delta_packet(&state, Some(&state), &bounds).unwrap();
        assert!(matches!(
            decode_delta_packet(&pkt.bytes, None, &bounds),
            Err(IrisNetError::InvalidQuantizeBounds(_))
        ));
    }

    #[test]
    fn quantized_vec3_bounds_validation_and_full_delta_roundtrip() {
        assert_eq!(
            QuantizedVec3Bounds::new([0.0; 3], [10.0; 3], 0.0),
            Err(IrisNetError::InvalidQuantizeBounds(
                "precision must be strictly positive"
            ))
        );
        assert_eq!(
            QuantizedVec3Bounds::new([5.0; 3], [1.0; 3], 0.01),
            Err(IrisNetError::InvalidQuantizeBounds(
                "max bound must be >= min bound on all axes"
            ))
        );
        assert_eq!(
            QuantizedVec3Bounds::new([f32::NAN, 0.0, 0.0], [1.0; 3], 0.01),
            Err(IrisNetError::NonFiniteFloat)
        );

        let bounds = QuantizedVec3Bounds::world_20km_cm();
        let initial = ReplicatedTransformState {
            entity_id: 70_000,
            position: [1234.56, -432.10, 88.88],
            rotation: [0.35, -0.45, 0.55, 0.608276],
            velocity: [-33.25, 12.50, 1.75],
            flags: 0xBEEF,
        };
        let pkt = encode_delta_packet(&initial, None, &bounds).unwrap();
        assert!(!pkt.has_baseline);
        let decoded = decode_delta_packet(&pkt.bytes, None, &bounds).unwrap();
        assert_eq!(decoded.entity_id, initial.entity_id);
        assert_eq!(decoded.flags, initial.flags);
        for axis in 0..3 {
            assert!((decoded.position[axis] - initial.position[axis]).abs() <= 0.01);
            assert!((decoded.velocity[axis] - initial.velocity[axis]).abs() <= 0.05);
        }
        assert!(quat_angular_error_rad(initial.rotation, decoded.rotation) < 2e-4);
    }
}
