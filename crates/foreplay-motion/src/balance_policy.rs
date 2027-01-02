// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Compact learned residual policy (`FPBAL001`) for closed-loop active balance.
//!
//! Predicts bounded residual deltas added on top of the analytical LIPM
//! capture-point controller in `capture_balance.rs` without allocating during
//! inference.
//!
//! Coordinate convention (matching `capture_balance.rs`):
//! - `+Z` forward, `+X` left, `+Y` up
//! - Units: metres, seconds, radians, Coulomb friction coefficient `mu`
//! - `ang_pos_x` / `ang_vel_x`: pitch about X; `ang_pos_z` / `ang_vel_z`: roll about Z
//!
//! Binary layout (`FPBAL001`, little-endian):
//! - Magic (8 B): `b"FPBAL001"`
//! - Header (`5 x u32` LE): `version (1)`, `in_dim (14)`, `h1`, `h2`, `out_dim (5)`
//! - `sources_len: u32` LE + UTF-8 bytes (`<= MAX_META_BYTES`)
//! - `metadata_len: u32` LE + UTF-8 bytes (`<= MAX_META_BYTES`)
//! - `mean: [f32; 14]` LE f32
//! - `scale: [f32; 14]` LE f32 (strictly positive, finite)
//! - `w1: [f32; h1 * 14]`, `b1: [f32; h1]` (row-major `[out, in]`, LE f32)
//! - `w2: [f32; h2 * h1]`, `b2: [f32; h2]` (row-major `[out, in]`, LE f32)
//! - `w3: [f32; 5 * h2]`, `b3: [f32; 5]` (row-major `[out, in]`, LE f32)

#![forbid(unsafe_code)]

use std::fmt;

/// 8-byte file magic identifying a serialized balance residual policy.
pub const FPBAL001_MAGIC: &[u8; 8] = b"FPBAL001";
/// Supported `FPBAL001` binary format version.
pub const FPBAL001_VERSION: u32 = 1;
/// Number of input features consumed by [`BalanceResidualPolicy::predict`].
pub const BALANCE_POLICY_IN: usize = 14;
/// Number of raw output logits produced by the policy network.
pub const BALANCE_POLICY_OUT: usize = 5;
/// Maximum allowed width for either hidden layer (keeps inference on the stack).
pub const MAX_BALANCE_HIDDEN: usize = 256;

/// Maximum byte length allowed for `sources` or `metadata_json`.
const MAX_META_BYTES: usize = 1_048_576;
/// Fixed header size after the magic bytes (`version, in_dim, h1, h2, out_dim`).
const HEADER_U32_COUNT: usize = 5;
/// Clamp applied to standardized input features before layer 1.
const INPUT_NORM_CLAMP: f32 = 10.0;
/// Maximum step-lead delta along X or Z (m).
const MAX_STEP_LEAD_M: f32 = 0.25;
/// Maximum hip braking acceleration delta along X or Z (m/s^2).
const MAX_HIP_BRAKE_MPS2: f32 = 2.0;
/// Half-range of the trunk lean compensation scale around `1.0`.
const STEP_DUR_HALF_RANGE: f32 = 0.5;
/// Threshold below which `silu(z)` underflows cleanly to `0.0`.
const SILU_ZERO_THRESHOLD: f32 = -80.0;

/// Feature vector fed into [`BalanceResidualPolicy::predict`].
///
/// Aligns with `capture_balance.rs` (`+Z` forward, `+X` left, `+Y` up).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BalancePolicyInput {
    /// Center-of-mass X offset relative to support center (m).
    pub com_rel_x: f32,
    /// Center-of-mass Z offset relative to support center (m).
    pub com_rel_z: f32,
    /// Horizontal center-of-mass velocity along X (m/s).
    pub vel_x: f32,
    /// Horizontal center-of-mass velocity along Z (m/s).
    pub vel_z: f32,
    /// Instantaneous capture point X offset relative to support center (m).
    pub xi_rel_x: f32,
    /// Instantaneous capture point Z offset relative to support center (m).
    pub xi_rel_z: f32,
    /// Signed distance from capture point to support polygon edge (m).
    pub support_margin_m: f32,
    /// Ground Coulomb friction coefficient (`mu >= 0`).
    pub friction_mu: f32,
    /// Whole-body pitch tilt about X (rad).
    pub ang_pos_x: f32,
    /// Whole-body roll tilt about Z (rad).
    pub ang_pos_z: f32,
    /// Whole-body pitch angular velocity about X (rad/s).
    pub ang_vel_x: f32,
    /// Whole-body roll angular velocity about Z (rad/s).
    pub ang_vel_z: f32,
    /// Ground surface slope along X (`dy/dx`, dimensionless).
    pub slope_x: f32,
    /// Ground surface slope along Z (`dy/dz`, dimensionless).
    pub slope_z: f32,
}

impl BalancePolicyInput {
    /// Packs the feature struct into the canonical 14-element input array.
    #[must_use]
    pub const fn to_array(&self) -> [f32; BALANCE_POLICY_IN] {
        [
            self.com_rel_x,
            self.com_rel_z,
            self.vel_x,
            self.vel_z,
            self.xi_rel_x,
            self.xi_rel_z,
            self.support_margin_m,
            self.friction_mu,
            self.ang_pos_x,
            self.ang_pos_z,
            self.ang_vel_x,
            self.ang_vel_z,
            self.slope_x,
            self.slope_z,
        ]
    }

    /// Unpacks the canonical 14-element input array into a feature struct.
    #[must_use]
    pub const fn from_array(values: [f32; BALANCE_POLICY_IN]) -> Self {
        Self {
            com_rel_x: values[0],
            com_rel_z: values[1],
            vel_x: values[2],
            vel_z: values[3],
            xi_rel_x: values[4],
            xi_rel_z: values[5],
            support_margin_m: values[6],
            friction_mu: values[7],
            ang_pos_x: values[8],
            ang_pos_z: values[9],
            ang_vel_x: values[10],
            ang_vel_z: values[11],
            slope_x: values[12],
            slope_z: values[13],
        }
    }
}

/// Bounded residual correction emitted by [`BalanceResidualPolicy::predict`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BalancePolicyDelta {
    /// Step-target lead adjustment along X (m), bounded to `[-0.25, 0.25]`.
    pub step_lead_dx: f32,
    /// Step-target lead adjustment along Z (m), bounded to `[-0.25, 0.25]`.
    pub step_lead_dz: f32,
    /// Hip/CMP braking acceleration adjustment along X (m/s^2), bounded to `[-2.0, 2.0]`.
    pub hip_brake_x: f32,
    /// Hip/CMP braking acceleration adjustment along Z (m/s^2), bounded to `[-2.0, 2.0]`.
    pub hip_brake_z: f32,
    /// Multiplicative protective recovery step-duration scale, bounded to `[0.5, 1.5]`.
    pub step_dur_scale: f32,
}

impl Default for BalancePolicyDelta {
    fn default() -> Self {
        Self {
            step_lead_dx: 0.0,
            step_lead_dz: 0.0,
            hip_brake_x: 0.0,
            hip_brake_z: 0.0,
            step_dur_scale: 1.0,
        }
    }
}

/// Errors produced when decoding or validating an `FPBAL001` policy payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BalancePolicyError {
    /// Input does not begin with [`FPBAL001_MAGIC`].
    BadMagic,
    /// Header version does not match [`FPBAL001_VERSION`].
    UnsupportedVersion(u32),
    /// Layer dimension or metadata length is zero or exceeds allowed bounds.
    InvalidDimension(usize),
    /// Buffer ended before all declared sections were read.
    Truncated,
    /// Buffer contained extra unconsumed bytes after the final bias tensor.
    TrailingBytes(usize),
    /// One or more float parameters were `NaN` or infinite.
    NonFiniteFloat,
    /// One or more standardization `scale` entries were zero or negative.
    InvalidStd,
    /// Metadata or provenance field was not valid UTF-8.
    InvalidUtf8,
}

impl fmt::Display for BalancePolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => f.write_str("invalid FPBAL001 magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported FPBAL001 version: {v}"),
            Self::InvalidDimension(d) => write!(f, "invalid FPBAL001 dimension or length: {d}"),
            Self::Truncated => f.write_str("truncated FPBAL001 policy payload"),
            Self::TrailingBytes(n) => write!(f, "unexpected {n} trailing bytes in FPBAL001 payload"),
            Self::NonFiniteFloat => f.write_str("non-finite float in FPBAL001 policy"),
            Self::InvalidStd => f.write_str("non-positive standardization scale in FPBAL001 policy"),
            Self::InvalidUtf8 => f.write_str("invalid UTF-8 metadata in FPBAL001 policy"),
        }
    }
}

impl std::error::Error for BalancePolicyError {}

/// Three-layer SiLU residual MLP (`14 -> h1 -> h2 -> 5`) for active balance.
///
/// All weights and standardization parameters are validated at load time and
/// stored privately so [`Self::predict`] runs strictly on stack buffers with
/// zero heap allocations.
#[derive(Clone, Debug, PartialEq)]
pub struct BalanceResidualPolicy {
    h1: usize,
    h2: usize,
    mean: [f32; BALANCE_POLICY_IN],
    scale: [f32; BALANCE_POLICY_IN],
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    w3: Vec<f32>,
    b3: Vec<f32>,
    sources: String,
    metadata_json: String,
}

impl BalanceResidualPolicy {
    /// Decodes and validates an `FPBAL001` policy from a byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BalancePolicyError> {
        let mut reader = ByteReader::new(bytes);

        let magic = reader.read_exact(FPBAL001_MAGIC.len())?;
        if magic != FPBAL001_MAGIC {
            return Err(BalancePolicyError::BadMagic);
        }

        let version = reader.read_u32_le()?;
        if version != FPBAL001_VERSION {
            return Err(BalancePolicyError::UnsupportedVersion(version));
        }

        let in_dim = reader.read_u32_le()? as usize;
        let h1 = reader.read_u32_le()? as usize;
        let h2 = reader.read_u32_le()? as usize;
        let out_dim = reader.read_u32_le()? as usize;

        if in_dim != BALANCE_POLICY_IN {
            return Err(BalancePolicyError::InvalidDimension(in_dim));
        }
        if h1 == 0 || h1 > MAX_BALANCE_HIDDEN {
            return Err(BalancePolicyError::InvalidDimension(h1));
        }
        if h2 == 0 || h2 > MAX_BALANCE_HIDDEN {
            return Err(BalancePolicyError::InvalidDimension(h2));
        }
        if out_dim != BALANCE_POLICY_OUT {
            return Err(BalancePolicyError::InvalidDimension(out_dim));
        }

        let sources = reader.read_utf8_block()?;
        let metadata_json = reader.read_utf8_block()?;

        let mut mean = [0.0_f32; BALANCE_POLICY_IN];
        for slot in &mut mean {
            *slot = reader.read_finite_f32_le()?;
        }

        let mut scale = [1.0_f32; BALANCE_POLICY_IN];
        for slot in &mut scale {
            let s = reader.read_finite_f32_le()?;
            if s <= 0.0 {
                return Err(BalancePolicyError::InvalidStd);
            }
            *slot = s;
        }

        let w1_len = checked_prod(h1, BALANCE_POLICY_IN)?;
        let w2_len = checked_prod(h2, h1)?;
        let w3_len = checked_prod(BALANCE_POLICY_OUT, h2)?;

        let w1 = reader.read_finite_f32_vec(w1_len)?;
        let b1 = reader.read_finite_f32_vec(h1)?;
        let w2 = reader.read_finite_f32_vec(w2_len)?;
        let b2 = reader.read_finite_f32_vec(h2)?;
        let w3 = reader.read_finite_f32_vec(w3_len)?;
        let b3 = reader.read_finite_f32_vec(BALANCE_POLICY_OUT)?;

        let trailing = reader.remaining();
        if trailing != 0 {
            return Err(BalancePolicyError::TrailingBytes(trailing));
        }

        Ok(Self {
            h1,
            h2,
            mean,
            scale,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            sources,
            metadata_json,
        })
    }

    /// Serializes the policy into the exact little-endian `FPBAL001` format.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let sources_bytes = self.sources.as_bytes();
        let meta_bytes = self.metadata_json.as_bytes();
        let sources_len = sources_bytes.len().min(u32::MAX as usize);
        let meta_len = meta_bytes.len().min(u32::MAX as usize);

        let float_count = self.mean.len()
            + self.scale.len()
            + self.w1.len()
            + self.b1.len()
            + self.w2.len()
            + self.b2.len()
            + self.w3.len()
            + self.b3.len();
        let capacity = FPBAL001_MAGIC.len()
            + HEADER_U32_COUNT * 4
            + 8
            + sources_len
            + meta_len
            + float_count * 4;

        let mut out = Vec::with_capacity(capacity);
        out.extend_from_slice(FPBAL001_MAGIC);
        out.extend_from_slice(&FPBAL001_VERSION.to_le_bytes());
        out.extend_from_slice(&(BALANCE_POLICY_IN as u32).to_le_bytes());
        out.extend_from_slice(&(self.h1 as u32).to_le_bytes());
        out.extend_from_slice(&(self.h2 as u32).to_le_bytes());
        out.extend_from_slice(&(BALANCE_POLICY_OUT as u32).to_le_bytes());

        out.extend_from_slice(&(sources_len as u32).to_le_bytes());
        out.extend_from_slice(&sources_bytes[..sources_len]);
        out.extend_from_slice(&(meta_len as u32).to_le_bytes());
        out.extend_from_slice(&meta_bytes[..meta_len]);

        write_f32_slice(&mut out, &self.mean);
        write_f32_slice(&mut out, &self.scale);
        write_f32_slice(&mut out, &self.w1);
        write_f32_slice(&mut out, &self.b1);
        write_f32_slice(&mut out, &self.w2);
        write_f32_slice(&mut out, &self.b2);
        write_f32_slice(&mut out, &self.w3);
        write_f32_slice(&mut out, &self.b3);
        out
    }

    /// Constructs a zero-initialized residual policy that always outputs
    /// [`BalancePolicyDelta::default()`].
    ///
    /// Hidden widths are clamped to `1..=MAX_BALANCE_HIDDEN`.
    #[must_use]
    pub fn zero_residual(h1: usize, h2: usize) -> Self {
        let h1 = h1.clamp(1, MAX_BALANCE_HIDDEN);
        let h2 = h2.clamp(1, MAX_BALANCE_HIDDEN);
        Self {
            h1,
            h2,
            mean: [0.0; BALANCE_POLICY_IN],
            scale: [1.0; BALANCE_POLICY_IN],
            w1: vec![0.0; h1 * BALANCE_POLICY_IN],
            b1: vec![0.0; h1],
            w2: vec![0.0; h2 * h1],
            b2: vec![0.0; h2],
            w3: vec![0.0; BALANCE_POLICY_OUT * h2],
            b3: vec![0.0; BALANCE_POLICY_OUT],
            sources: String::new(),
            metadata_json: String::from("{}"),
        }
    }

    /// Runs the 3-layer SiLU MLP with zero heap allocations.
    ///
    /// Non-finite inputs are sanitized to `0.0` before standardization, and
    /// standardized features are clamped to `[-10.0, 10.0]`.
    #[must_use]
    pub fn predict(&self, input: &BalancePolicyInput) -> BalancePolicyDelta {
        if self.h1 == 0
            || self.h1 > MAX_BALANCE_HIDDEN
            || self.h2 == 0
            || self.h2 > MAX_BALANCE_HIDDEN
        {
            return BalancePolicyDelta::default();
        }

        let raw = input.to_array();
        let mut x_norm = [0.0_f32; BALANCE_POLICY_IN];
        for i in 0..BALANCE_POLICY_IN {
            let x = if raw[i].is_finite() { raw[i] } else { 0.0 };
            let m = if self.mean[i].is_finite() {
                self.mean[i]
            } else {
                0.0
            };
            let s = if self.scale[i].is_finite() && self.scale[i] > 0.0 {
                self.scale[i]
            } else {
                1.0
            };
            x_norm[i] = ((x - m) / s).clamp(-INPUT_NORM_CLAMP, INPUT_NORM_CLAMP);
        }

        let mut h1_buf = [0.0_f32; MAX_BALANCE_HIDDEN];
        for ((slot, row), &bias) in h1_buf[..self.h1]
            .iter_mut()
            .zip(self.w1.chunks_exact(BALANCE_POLICY_IN))
            .zip(self.b1.iter())
        {
            *slot = silu(dot_add(row, &x_norm, bias));
        }

        let mut h2_buf = [0.0_f32; MAX_BALANCE_HIDDEN];
        let h1_slice = &h1_buf[..self.h1];
        for ((slot, row), &bias) in h2_buf[..self.h2]
            .iter_mut()
            .zip(self.w2.chunks_exact(self.h1))
            .zip(self.b2.iter())
        {
            *slot = silu(dot_add(row, h1_slice, bias));
        }

        let mut out_buf = [0.0_f32; BALANCE_POLICY_OUT];
        let h2_slice = &h2_buf[..self.h2];
        for ((slot, row), &bias) in out_buf
            .iter_mut()
            .zip(self.w3.chunks_exact(self.h2))
            .zip(self.b3.iter())
        {
            *slot = dot_add(row, h2_slice, bias);
        }

        BalancePolicyDelta {
            step_lead_dx: sanitize_tanh(out_buf[0]) * MAX_STEP_LEAD_M,
            step_lead_dz: sanitize_tanh(out_buf[1]) * MAX_STEP_LEAD_M,
            hip_brake_x: sanitize_tanh(out_buf[2]) * MAX_HIP_BRAKE_MPS2,
            hip_brake_z: sanitize_tanh(out_buf[3]) * MAX_HIP_BRAKE_MPS2,
            step_dur_scale: 1.0 + STEP_DUR_HALF_RANGE * sanitize_tanh(out_buf[4]),
        }
    }

    /// Returns the hidden layer dimensions `(h1, h2)`.
    #[must_use]
    pub const fn dims(&self) -> (usize, usize) {
        (self.h1, self.h2)
    }

    /// Returns the provenance/source tag string embedded in the policy.
    #[must_use]
    pub fn sources(&self) -> &str {
        &self.sources
    }

    /// Returns the JSON metadata string embedded in the policy.
    #[must_use]
    pub fn metadata_json(&self) -> &str {
        &self.metadata_json
    }
}

struct ByteReader<'a> {
    data: &'a [u8],
    offset: usize,
}

impl<'a> ByteReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, offset: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.offset)
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8], BalancePolicyError> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or(BalancePolicyError::Truncated)?;
        let slice = self
            .data
            .get(self.offset..end)
            .ok_or(BalancePolicyError::Truncated)?;
        self.offset = end;
        Ok(slice)
    }

    fn read_u32_le(&mut self) -> Result<u32, BalancePolicyError> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_finite_f32_le(&mut self) -> Result<f32, BalancePolicyError> {
        let b = self.read_exact(4)?;
        let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if !v.is_finite() {
            return Err(BalancePolicyError::NonFiniteFloat);
        }
        Ok(v)
    }

    fn read_finite_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, BalancePolicyError> {
        let byte_len = checked_prod(count, 4)?;
        let raw = self.read_exact(byte_len)?;
        let mut values = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return Err(BalancePolicyError::NonFiniteFloat);
            }
            values.push(v);
        }
        Ok(values)
    }

    fn read_utf8_block(&mut self) -> Result<String, BalancePolicyError> {
        let len = self.read_u32_le()? as usize;
        if len > MAX_META_BYTES {
            return Err(BalancePolicyError::InvalidDimension(len));
        }
        let raw = self.read_exact(len)?;
        let text = std::str::from_utf8(raw).map_err(|_| BalancePolicyError::InvalidUtf8)?;
        Ok(text.to_owned())
    }
}

fn checked_prod(a: usize, b: usize) -> Result<usize, BalancePolicyError> {
    a.checked_mul(b)
        .ok_or(BalancePolicyError::InvalidDimension(a))
}

fn write_f32_slice(out: &mut Vec<u8>, values: &[f32]) {
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

#[inline]
fn dot_add(weights: &[f32], inputs: &[f32], bias: f32) -> f32 {
    let mut acc = bias;
    for (&w, &x) in weights.iter().zip(inputs.iter()) {
        acc += w * x;
    }
    acc
}

#[inline]
fn silu(z: f32) -> f32 {
    if !z.is_finite() || z < SILU_ZERO_THRESHOLD {
        return 0.0;
    }
    z / (1.0 + (-z).exp())
}

#[inline]
fn sanitize_tanh(z: f32) -> f32 {
    if z.is_finite() { z.tanh() } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_policy(h1: usize, h2: usize) -> BalanceResidualPolicy {
        let mut policy = BalanceResidualPolicy::zero_residual(h1, h2);
        policy.sources = String::from("unit-test-sim");
        policy.metadata_json = String::from(r#"{"epoch":42,"loss":0.01}"#);
        for i in 0..BALANCE_POLICY_IN {
            policy.mean[i] = (i as f32 - 6.5) * 0.05;
            policy.scale[i] = 0.5 + i as f32 * 0.1;
        }
        for (i, w) in policy.w1.iter_mut().enumerate() {
            *w = ((i % 13) as f32 - 6.0) * 0.07;
        }
        for (i, b) in policy.b1.iter_mut().enumerate() {
            *b = (i as f32 - 1.5) * 0.04;
        }
        for (i, w) in policy.w2.iter_mut().enumerate() {
            *w = ((i % 11) as f32 - 5.0) * 0.09;
        }
        for (i, b) in policy.b2.iter_mut().enumerate() {
            *b = (i as f32 - 1.0) * 0.03;
        }
        for (i, w) in policy.w3.iter_mut().enumerate() {
            *w = ((i % 7) as f32 - 3.0) * 0.15;
        }
        policy.b3 = vec![0.1, -0.2, 0.3, -0.15, 0.25];
        policy
    }

    fn sample_input() -> BalancePolicyInput {
        BalancePolicyInput {
            com_rel_x: 0.08,
            com_rel_z: -0.12,
            vel_x: 0.65,
            vel_z: -0.45,
            xi_rel_x: 0.28,
            xi_rel_z: -0.26,
            support_margin_m: -0.09,
            friction_mu: 0.42,
            ang_pos_x: -0.11,
            ang_pos_z: 0.07,
            ang_vel_x: -0.55,
            ang_vel_z: 0.38,
            slope_x: 0.05,
            slope_z: -0.03,
        }
    }

    #[test]
    fn byte_round_trip_preserves_model_and_predictions() {
        let original = sample_policy(6, 4);
        let bytes = original.to_bytes();
        let decoded = BalanceResidualPolicy::from_bytes(&bytes).expect("round-trip decode");

        assert_eq!(decoded, original);
        assert_eq!(decoded.dims(), (6, 4));
        assert_eq!(decoded.sources(), "unit-test-sim");
        assert_eq!(decoded.metadata_json(), r#"{"epoch":42,"loss":0.01}"#);

        let inp = sample_input();
        assert_eq!(decoded.predict(&inp), original.predict(&inp));
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = sample_policy(4, 4).to_bytes();
        bytes[0] = b'X';
        assert_eq!(
            BalanceResidualPolicy::from_bytes(&bytes),
            Err(BalancePolicyError::BadMagic)
        );
    }

    #[test]
    fn rejects_unsupported_version() {
        let mut bytes = sample_policy(4, 4).to_bytes();
        bytes[8..12].copy_from_slice(&99_u32.to_le_bytes());
        assert_eq!(
            BalanceResidualPolicy::from_bytes(&bytes),
            Err(BalancePolicyError::UnsupportedVersion(99))
        );
    }

    #[test]
    fn rejects_truncated_payloads() {
        let bytes = sample_policy(4, 3).to_bytes();
        for cut in [0, 4, 8, 20, 32, bytes.len() - 1] {
            assert_eq!(
                BalanceResidualPolicy::from_bytes(&bytes[..cut]),
                Err(BalancePolicyError::Truncated),
                "cut at {cut}"
            );
        }
    }

    #[test]
    fn rejects_trailing_bytes() {
        let mut bytes = sample_policy(4, 3).to_bytes();
        bytes.extend_from_slice(&[1, 2, 3]);
        assert_eq!(
            BalanceResidualPolicy::from_bytes(&bytes),
            Err(BalancePolicyError::TrailingBytes(3))
        );
    }

    #[test]
    fn rejects_nan_and_non_positive_scale() {
        let policy = BalanceResidualPolicy::zero_residual(2, 2);
        let base = policy.to_bytes();
        // Header (8 + 20) + sources_len (4) + sources (0) + meta_len (4) + meta (2) = 38.
        let mean_offset = 8 + 20 + 4 + policy.sources.len() + 4 + policy.metadata_json.len();
        let scale_offset = mean_offset + BALANCE_POLICY_IN * 4;
        let w1_offset = scale_offset + BALANCE_POLICY_IN * 4;

        let mut bad_zero = base.clone();
        bad_zero[scale_offset..scale_offset + 4].copy_from_slice(&0.0_f32.to_le_bytes());
        assert_eq!(
            BalanceResidualPolicy::from_bytes(&bad_zero),
            Err(BalancePolicyError::InvalidStd)
        );

        let mut bad_neg = base.clone();
        bad_neg[scale_offset..scale_offset + 4].copy_from_slice(&(-0.5_f32).to_le_bytes());
        assert_eq!(
            BalanceResidualPolicy::from_bytes(&bad_neg),
            Err(BalancePolicyError::InvalidStd)
        );

        let mut bad_scale_nan = base.clone();
        bad_scale_nan[scale_offset..scale_offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(
            BalanceResidualPolicy::from_bytes(&bad_scale_nan),
            Err(BalancePolicyError::NonFiniteFloat)
        );

        let mut bad_mean_inf = base.clone();
        bad_mean_inf[mean_offset..mean_offset + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert_eq!(
            BalanceResidualPolicy::from_bytes(&bad_mean_inf),
            Err(BalancePolicyError::NonFiniteFloat)
        );

        let mut bad_weight_nan = base;
        bad_weight_nan[w1_offset..w1_offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(
            BalanceResidualPolicy::from_bytes(&bad_weight_nan),
            Err(BalancePolicyError::NonFiniteFloat)
        );
    }

    #[test]
    fn rejects_invalid_dimensions_and_utf8() {
        let base = BalanceResidualPolicy::zero_residual(2, 2).to_bytes();

        let mut bad_in = base.clone();
        bad_in[12..16].copy_from_slice(&13_u32.to_le_bytes());
        assert_eq!(
            BalanceResidualPolicy::from_bytes(&bad_in),
            Err(BalancePolicyError::InvalidDimension(13))
        );

        let mut bad_h1_zero = base.clone();
        bad_h1_zero[16..20].copy_from_slice(&0_u32.to_le_bytes());
        assert_eq!(
            BalanceResidualPolicy::from_bytes(&bad_h1_zero),
            Err(BalancePolicyError::InvalidDimension(0))
        );

        let mut bad_h2_big = base.clone();
        bad_h2_big[20..24].copy_from_slice(&((MAX_BALANCE_HIDDEN + 1) as u32).to_le_bytes());
        assert_eq!(
            BalanceResidualPolicy::from_bytes(&bad_h2_big),
            Err(BalancePolicyError::InvalidDimension(MAX_BALANCE_HIDDEN + 1))
        );

        let mut bad_out = base.clone();
        bad_out[24..28].copy_from_slice(&6_u32.to_le_bytes());
        assert_eq!(
            BalanceResidualPolicy::from_bytes(&bad_out),
            Err(BalancePolicyError::InvalidDimension(6))
        );

        let mut bad_utf8 = sample_policy(2, 2).to_bytes();
        // Overwrite first byte of sources string with invalid UTF-8 lead byte.
        bad_utf8[32] = 0xFF;
        assert_eq!(
            BalanceResidualPolicy::from_bytes(&bad_utf8),
            Err(BalancePolicyError::InvalidUtf8)
        );
    }

    #[test]
    fn zero_residual_is_identity() {
        let policy = BalanceResidualPolicy::zero_residual(16, 8);
        assert_eq!(policy.predict(&BalancePolicyInput::default()), BalancePolicyDelta::default());
        assert_eq!(policy.predict(&sample_input()), BalancePolicyDelta::default());
    }

    #[test]
    fn non_flat_policy_responds_to_inputs_within_bounds() {
        let policy = sample_policy(8, 6);
        let a = policy.predict(&BalancePolicyInput::default());
        let b = policy.predict(&sample_input());
        let c = policy.predict(&BalancePolicyInput {
            vel_x: -3.0,
            vel_z: 2.5,
            xi_rel_x: -1.1,
            xi_rel_z: 0.9,
            friction_mu: 0.1,
            ..BalancePolicyInput::default()
        });

        assert_ne!(a, b);
        assert_ne!(b, c);
        for d in [a, b, c] {
            assert!((-MAX_STEP_LEAD_M..=MAX_STEP_LEAD_M).contains(&d.step_lead_dx));
            assert!((-MAX_STEP_LEAD_M..=MAX_STEP_LEAD_M).contains(&d.step_lead_dz));
            assert!((-MAX_HIP_BRAKE_MPS2..=MAX_HIP_BRAKE_MPS2).contains(&d.hip_brake_x));
            assert!((-MAX_HIP_BRAKE_MPS2..=MAX_HIP_BRAKE_MPS2).contains(&d.hip_brake_z));
            assert!((0.5..=1.5).contains(&d.step_dur_scale));
        }
    }

    #[test]
    fn sanitizes_non_finite_inputs() {
        let policy = sample_policy(6, 4);
        let dirty = BalancePolicyInput {
            com_rel_x: f32::NAN,
            com_rel_z: f32::INFINITY,
            vel_x: f32::NEG_INFINITY,
            friction_mu: f32::NAN,
            slope_z: f32::INFINITY,
            ..sample_input()
        };
        let cleaned = BalancePolicyInput {
            com_rel_x: 0.0,
            com_rel_z: 0.0,
            vel_x: 0.0,
            friction_mu: 0.0,
            slope_z: 0.0,
            ..sample_input()
        };

        let d_dirty = policy.predict(&dirty);
        let d_clean = policy.predict(&cleaned);
        assert_eq!(d_dirty, d_clean);
        assert!(d_dirty.step_lead_dx.is_finite());
        assert!(d_dirty.step_lead_dz.is_finite());
        assert!(d_dirty.hip_brake_x.is_finite());
        assert!(d_dirty.hip_brake_z.is_finite());
        assert!(d_dirty.step_dur_scale.is_finite());
    }

    #[test]
    fn input_array_round_trip_matches_canonical_order() {
        let inp = sample_input();
        let arr = inp.to_array();
        assert_eq!(arr[0], inp.com_rel_x);
        assert_eq!(arr[1], inp.com_rel_z);
        assert_eq!(arr[2], inp.vel_x);
        assert_eq!(arr[3], inp.vel_z);
        assert_eq!(arr[4], inp.xi_rel_x);
        assert_eq!(arr[5], inp.xi_rel_z);
        assert_eq!(arr[6], inp.support_margin_m);
        assert_eq!(arr[7], inp.friction_mu);
        assert_eq!(arr[8], inp.ang_pos_x);
        assert_eq!(arr[9], inp.ang_pos_z);
        assert_eq!(arr[10], inp.ang_vel_x);
        assert_eq!(arr[11], inp.ang_vel_z);
        assert_eq!(arr[12], inp.slope_x);
        assert_eq!(arr[13], inp.slope_z);
        assert_eq!(BalancePolicyInput::from_array(arr), inp);
    }

    #[test]
    fn capture_balance_integrates_residual_policy() {
        let mut ctrl = crate::capture_balance::CaptureBalanceController::default();
        let policy = sample_policy(8, 8);
        ctrl.set_residual_policy(Some(policy));
        ctrl.apply_impulse(bevy_math::Vec3::new(0.0, 0.0, 140.0), 0.96);
        for _ in 0..90 {
            let cmd = ctrl.step(
                1.0 / 60.0,
                bevy_math::Vec3::new(0.12, 0.0, 0.0),
                bevy_math::Vec3::new(-0.12, 0.0, 0.0),
                0.0,
            );
            assert!(cmd.com_offset.is_finite());
            assert!(cmd.support_margin_m.is_finite());
        }
        assert!(ctrl.residual_policy().is_some());
    }

    #[test]
    #[ignore]
    fn verify_w5_checkpoints() {
        use crate::face_instinct::{FaceContext, FaceInstinct};
        use crate::flow_engine::bus::StyleVector;
        use crate::flow_engine::fpinst_dual::FpinstDualModel;
        use crate::flow_engine::phase::DeepPhasePae;
        use std::path::PathBuf;

        let dir = PathBuf::from(
            std::env::var("INSTINCT_W5_CHECKPOINTS")
                .expect("set INSTINCT_W5_CHECKPOINTS to checkpoint directory"),
        );

        // 1. FPBAL001
        let bal_path = dir.join("balance_policy_w5.fpbal001");
        let bal_bytes = std::fs::read(&bal_path).expect("read balance_policy_w5.fpbal001");
        let bal = BalanceResidualPolicy::from_bytes(&bal_bytes).expect("decode FPBAL001");
        let d0 = bal.predict(&BalancePolicyInput::default());
        let d1 = bal.predict(&BalancePolicyInput {
            vel_z: 2.2,
            xi_rel_z: 0.72,
            support_margin_m: -0.45,
            friction_mu: 0.15,
            slope_z: 0.15,
            ..BalancePolicyInput::default()
        });
        assert!(d0.step_lead_dz.is_finite() && d1.step_lead_dz.is_finite());
        let bal_delta = (d1.step_lead_dz - d0.step_lead_dz).abs()
            + (d1.hip_brake_z - d0.hip_brake_z).abs()
            + (d1.step_dur_scale - d0.step_dur_scale).abs();
        assert!(
            bal_delta.is_finite() && bal_delta > 1e-5,
            "FPBAL001 policy output is flat: {bal_delta}"
        );
        eprintln!(
            "VERIFY FPBAL001: bytes={} dims={:?} d0={:?} d1={:?} delta={bal_delta:.5}",
            bal_bytes.len(),
            bal.dims(),
            d0,
            d1
        );

        // 2. FPPAE001
        let pae_path = dir.join("deepphase_w5.fppae001");
        let pae_bytes = std::fs::read(&pae_path).expect("read deepphase_w5.fppae001");
        let pae = DeepPhasePae::from_bytes(&pae_bytes).expect("decode FPPAE001");
        let win_a = vec![0.0f32; 60 * 27];
        let win_b: Vec<f32> = (0..60 * 27).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut pooled = vec![0.0f32; 64];
        let mut x_norm = vec![0.0f32; 60 * 27];
        let ma = pae.encode_window_into(&win_a, &mut pooled, &mut x_norm).expect("pae a");
        let mb = pae.encode_window_into(&win_b, &mut pooled, &mut x_norm).expect("pae b");
        let pae_diff: f32 = ma
            .channels
            .iter()
            .zip(mb.channels.iter())
            .map(|(a, b)| (a.amplitude - b.amplitude).abs() + (a.freq_hz - b.freq_hz).abs())
            .sum();
        assert!(pae_diff.is_finite() && pae_diff > 1e-5, "PAE flat: {pae_diff}");
        eprintln!("VERIFY FPPAE001: bytes={} diff={pae_diff:.5}", pae_bytes.len());

        // 3. FPINST10 + FPINSTAH
        for fname in ["instinct_w5.fpinst10", "instinct_w5.fpinstah"] {
            let p = dir.join(fname);
            let bytes = std::fs::read(&p).expect("read FPINST dual");
            let model = FpinstDualModel::from_bytes(&bytes).expect("decode FPINST dual");
            let mut st_a = model.new_state();
            let mut st_b = model.new_state();
            let x_raw: Vec<f32> = (0..model.in_dim()).map(|i| (i as f32 * 0.07).sin()).collect();
            let mut out_a = [0.0f32; 136];
            let mut out_b = [0.0f32; 136];
            let style_calm = StyleVector::default();
            let style_tired = StyleVector {
                fatigue: 0.9,
                injured_left: 0.7,
                age: 0.8,
                heaviness: 0.8,
                ..StyleVector::default()
            };
            model
                .step_raw_into(&x_raw, &style_calm, &mut st_a, &mut out_a)
                .expect("step calm");
            model
                .step_raw_into(&x_raw, &style_tired, &mut st_b, &mut out_b)
                .expect("step tired");
            assert!(out_a.iter().all(|v| v.is_finite()));
            assert!(out_b.iter().all(|v| v.is_finite()));
            let style_diff: f32 = out_a
                .iter()
                .zip(out_b.iter())
                .map(|(a, b)| (a - b).abs())
                .sum();
            assert!(
                style_diff.is_finite() && style_diff > 1e-5,
                "{fname} FiLM style output is flat: {style_diff}"
            );
            eprintln!(
                "VERIFY {fname}: bytes={} in={} gru_h={} style_diff={style_diff:.5}",
                bytes.len(),
                model.in_dim(),
                model.gru_h()
            );
        }

        // 4. FPFACE01
        let face_path = dir.join("face_w5.fpface01");
        let face_bytes = std::fs::read(&face_path).expect("read face_w5.fpface01");
        let face = FaceInstinct::from_bytes(&face_bytes).expect("decode FPFACE01");
        let f_neutral = face.predict(&FaceContext::default());
        let f_smile = face.predict(&FaceContext {
            valence: 0.9,
            social_smile: 0.95,
            speech_energy: 0.8,
            speech_open: 0.7,
            ..FaceContext::default()
        });
        let face_diff: f32 = f_neutral
            .values
            .iter()
            .zip(f_smile.values.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(face_diff.is_finite() && face_diff > 1e-3, "Face flat: {face_diff}");
        eprintln!("VERIFY FPFACE01: bytes={} face_diff={face_diff:.5}", face_bytes.len());
    }
}
