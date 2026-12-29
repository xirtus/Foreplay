// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! `DeepPhase` 5-channel Periodic Autoencoder (PAE) runtime stepper and
//! `FPPAE001` binary weight loader for Instinct FLOW.
//!
//! Provides:
//! - Zero-alloc [`PhaseManifold`] holding 5 channels of `(amplitude, phase_rad, freq_hz)`
//!   with amplitude-gated idle stability and smooth circular stepping into
//!   [`PhaseState::manifold`] (`[[a * cos(phi), a * sin(phi)]; 5]`).
//! - Smooth amplitude-weighted circular phase distance [`PhaseManifold::phase_distance_sq`]
//!   matching the 10 extra coordinates needed to augment 27D motion matching into
//!   a **37D** phase-aware search space.
//! - Panic-free, bounds-checked, finite-verified `FPPAE001` binary serializer /
//!   deserializer ([`DeepPhasePae`]) for Colab-trained PAE checkpoints.

use crate::database::DIMS;
use crate::flow_engine::pose::PhaseState;
use core::f32::consts::TAU;
use core::fmt;

/// Number of `DeepPhase` latent periodic channels (`5 × 2D = 10` floats).
pub const PHASE_CHANNELS: usize = 5;

/// Flattened 2D manifold feature width (`[a*cos, a*sin]` per channel).
pub const PHASE_MANIFOLD_DIMS: usize = PHASE_CHANNELS * 2;

/// Combined feature width for phase-augmented motion matching (`27 + 10 = 37D`).
pub const PHASE_AUGMENTED_DIMS: usize = DIMS + PHASE_MANIFOLD_DIMS;

/// Default amplitude threshold below which a channel holds its phase angle
/// steady so idle frames never accumulate meaningless phase spin.
pub const DEFAULT_IDLE_AMP_EPS: f32 = 1e-3;

/// Binary magic header for serialized `DeepPhase` 5-channel PAE checkpoints.
pub const FPPAE001_MAGIC: &[u8; 8] = b"FPPAE001";

/// Current `FPPAE001` binary schema version.
pub const FPPAE001_VERSION: u32 = 1;

const MAX_PAE_INPUT_DIM: usize = 512;
const MAX_PAE_WINDOW: usize = 256;
const MAX_PAE_HIDDEN: usize = 512;
const MAX_PAE_METADATA_BYTES: usize = 1_048_576;
const MAX_PAE_TOTAL_FLOATS: usize = 16_777_216;
const PARAMS_PER_CHANNEL: usize = 4;

/// Wrap an angle into `[0, TAU)`, sanitizing non-finite values to `0.0`.
#[inline]
#[must_use]
pub fn wrap_phase_rad(angle: f32) -> f32 {
    if !angle.is_finite() { 0.0 } else { angle.rem_euclid(TAU) }
}

/// One periodic phase channel parameterized by polar `(amplitude, phase_rad, freq_hz)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhaseChannel {
    /// Envelope amplitude (`>= 0.0`; near zero represents idle/non-periodic motion).
    pub amplitude: f32,
    /// Instantaneous phase angle in radians, canonically wrapped to `[0, TAU)`.
    pub phase_rad: f32,
    /// Instantaneous oscillation frequency in Hz.
    pub freq_hz: f32,
}

impl PhaseChannel {
    #[inline]
    #[must_use]
    pub fn new(amplitude: f32, phase_rad: f32, freq_hz: f32) -> Self {
        Self {
            amplitude: if amplitude.is_finite() { amplitude.max(0.0) } else { 0.0 },
            phase_rad: wrap_phase_rad(phase_rad),
            freq_hz: if freq_hz.is_finite() { freq_hz } else { 0.0 },
        }
    }

    /// Convert polar state into Cartesian 2D manifold point `[a * cos(phi), a * sin(phi)]`.
    #[inline]
    #[must_use]
    pub fn to_vec2(self) -> [f32; 2] {
        let a = if self.amplitude.is_finite() { self.amplitude.max(0.0) } else { 0.0 };
        if a == 0.0 || !self.phase_rad.is_finite() {
            return [0.0, 0.0];
        }
        let (s, c) = self.phase_rad.sin_cos();
        [a * c, a * s]
    }

    /// Recover polar state from a 2D manifold point `[x, y]` and cycle frequency `freq_hz`.
    #[inline]
    #[must_use]
    pub fn from_vec2(xy: [f32; 2], freq_hz: f32) -> Self {
        let x = if xy[0].is_finite() { xy[0] } else { 0.0 };
        let y = if xy[1].is_finite() { xy[1] } else { 0.0 };
        let amp = (x * x + y * y).sqrt();
        let phase_rad = if amp > 1e-6 { wrap_phase_rad(y.atan2(x)) } else { 0.0 };
        Self::new(amp, phase_rad, freq_hz)
    }

    /// Advance phase by `dt` seconds with amplitude-gated idle stability.
    #[inline]
    pub fn step_with_gate(&mut self, dt: f32, min_amp: f32) {
        if !self.amplitude.is_finite() || self.amplitude < 0.0 {
            self.amplitude = 0.0;
        }
        if !self.phase_rad.is_finite() {
            self.phase_rad = 0.0;
        }
        if !self.freq_hz.is_finite() {
            self.freq_hz = 0.0;
        }
        if !dt.is_finite() || dt <= 0.0 {
            self.phase_rad = wrap_phase_rad(self.phase_rad);
            return;
        }
        let gate = if min_amp.is_finite() { min_amp.max(0.0) } else { DEFAULT_IDLE_AMP_EPS };
        if self.amplitude <= gate || self.freq_hz == 0.0 {
            self.phase_rad = wrap_phase_rad(self.phase_rad);
            return;
        }
        self.phase_rad = wrap_phase_rad(self.phase_rad + TAU * self.freq_hz * dt);
    }
}

/// Zero-alloc 5-channel `DeepPhase` polar phase manifold.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhaseManifold {
    pub channels: [PhaseChannel; PHASE_CHANNELS],
}

impl PhaseManifold {
    /// Construct from explicit per-channel states.
    #[inline]
    #[must_use]
    pub const fn new(channels: [PhaseChannel; PHASE_CHANNELS]) -> Self {
        Self { channels }
    }

    /// Zero-amplitude, zero-frequency idle manifold.
    #[inline]
    #[must_use]
    pub const fn idle() -> Self {
        Self {
            channels: [PhaseChannel { amplitude: 0.0, phase_rad: 0.0, freq_hz: 0.0 };
                PHASE_CHANNELS],
        }
    }

    /// Construct from parallel `(amplitudes, phases_rad, freqs_hz)` arrays.
    #[inline]
    #[must_use]
    pub fn from_arrays(
        amplitudes: [f32; PHASE_CHANNELS],
        phases_rad: [f32; PHASE_CHANNELS],
        freqs_hz: [f32; PHASE_CHANNELS],
    ) -> Self {
        Self {
            channels: core::array::from_fn(|i| {
                PhaseChannel::new(amplitudes[i], phases_rad[i], freqs_hz[i])
            }),
        }
    }

    /// Advance all 5 channels by `dt` seconds with [`DEFAULT_IDLE_AMP_EPS`] gating.
    #[inline]
    pub fn step(&mut self, dt: f32) {
        self.step_with_gate(dt, DEFAULT_IDLE_AMP_EPS);
    }

    /// Advance all 5 channels by `dt` seconds, holding phase steady for any
    /// channel whose amplitude is `<= min_amp`.
    #[inline]
    pub fn step_with_gate(&mut self, dt: f32, min_amp: f32) {
        for ch in &mut self.channels {
            ch.step_with_gate(dt, min_amp);
        }
    }

    /// Smoothly interpolate in Cartesian 2D `(a*cos, a*sin)` space to preserve
    /// circular continuity across the `0 / TAU` seam and attenuate idle jitter.
    #[inline]
    pub fn blend_toward(&mut self, target: &Self, alpha: f32) {
        let t = if alpha.is_finite() { alpha.clamp(0.0, 1.0) } else { 0.0 };
        if t == 0.0 {
            return;
        }
        let inv_t = 1.0 - t;
        for (dst, src) in self.channels.iter_mut().zip(&target.channels) {
            let a = dst.to_vec2();
            let b = src.to_vec2();
            let xy = [a[0] * inv_t + b[0] * t, a[1] * inv_t + b[1] * t];
            let freq = dst.freq_hz * inv_t + src.freq_hz * t;
            *dst = PhaseChannel::from_vec2(xy, freq);
        }
    }

    /// Convert to `[[a * cos(phi), a * sin(phi)]; 5]` matching [`PhaseState::manifold`].
    #[inline]
    #[must_use]
    pub fn to_manifold_2d(&self) -> [[f32; 2]; PHASE_CHANNELS] {
        core::array::from_fn(|i| self.channels[i].to_vec2())
    }

    /// Flatten into 10 contiguous floats `[x0, y0, ..., x4, y4]` for 37D feature packing.
    #[inline]
    #[must_use]
    pub fn to_flat_10(&self) -> [f32; PHASE_MANIFOLD_DIMS] {
        let m = self.to_manifold_2d();
        [m[0][0], m[0][1], m[1][0], m[1][1], m[2][0], m[2][1], m[3][0], m[3][1], m[4][0], m[4][1]]
    }

    /// Update a [`PhaseState`] in place with zero heap allocation.
    #[inline]
    pub fn write_into_phase_state(&self, out: &mut PhaseState, primary_channel: usize) {
        let idx = primary_channel.min(PHASE_CHANNELS - 1);
        let primary = self.channels[idx];
        out.manifold = self.to_manifold_2d();
        out.cycle = wrap_phase_rad(primary.phase_rad) / TAU;
        out.freq_hz = if primary.freq_hz.is_finite() { primary.freq_hz.max(0.0) } else { 0.0 };
    }

    /// Build a [`PhaseState`] using `primary_channel` for scalar `(cycle, freq_hz)`.
    #[inline]
    #[must_use]
    pub fn to_phase_state(&self, primary_channel: usize) -> PhaseState {
        let mut out = PhaseState::default();
        self.write_into_phase_state(&mut out, primary_channel);
        out
    }

    /// Reconstruct polar channels from a [`PhaseState`] and known per-channel frequencies.
    #[inline]
    #[must_use]
    pub fn from_phase_state(state: &PhaseState, freqs_hz: [f32; PHASE_CHANNELS]) -> Self {
        Self {
            channels: core::array::from_fn(|i| {
                PhaseChannel::from_vec2(state.manifold[i], freqs_hz[i])
            }),
        }
    }

    /// Smooth, symmetric, amplitude-weighted squared distance in the 5-channel
    /// 2D phase manifold:
    ///
    /// `sum_c || (a_c cos p_c, a_c sin p_c) - (b_c cos q_c, b_c sin q_c) ||^2`
    ///
    /// Matches the exact squared Euclidean distance over the 10 appended phase
    /// dimensions in a 37D [`crate::flow_engine::kdtree::QuantizedSoaIndex`] query.
    #[inline]
    #[must_use]
    pub fn phase_distance_sq(&self, other: &Self) -> f32 {
        let mut sum = 0.0f32;
        for (a, b) in self.channels.iter().zip(&other.channels) {
            let va = a.to_vec2();
            let vb = b.to_vec2();
            let dx = va[0] - vb[0];
            let dy = va[1] - vb[1];
            sum = dx.mul_add(dx, dy.mul_add(dy, sum));
        }
        sum
    }

    /// Per-channel weighted variant of [`Self::phase_distance_sq`].
    #[inline]
    #[must_use]
    pub fn phase_distance_sq_weighted(
        &self,
        other: &Self,
        weights: [f32; PHASE_CHANNELS],
    ) -> f32 {
        let mut sum = 0.0f32;
        for i in 0..PHASE_CHANNELS {
            let w = if weights[i].is_finite() { weights[i].max(0.0) } else { 0.0 };
            if w == 0.0 {
                continue;
            }
            let va = self.channels[i].to_vec2();
            let vb = other.channels[i].to_vec2();
            let dx = va[0] - vb[0];
            let dy = va[1] - vb[1];
            sum = w.mul_add(dx * dx + dy * dy, sum);
        }
        sum
    }
}

/// Pack a 27D motion-matching feature vector and a 5-channel [`PhaseManifold`]
/// into a 37D query vector ready for phase-augmented index search.
#[inline]
#[must_use]
pub fn augment_feature_37d(
    base_27d: &[f32; DIMS],
    phase: &PhaseManifold,
    phase_weight: f32,
) -> [f32; PHASE_AUGMENTED_DIMS] {
    let w = if phase_weight.is_finite() { phase_weight.max(0.0) } else { 0.0 };
    let mut out = [0.0f32; PHASE_AUGMENTED_DIMS];
    out[..DIMS].copy_from_slice(base_27d);
    let flat = phase.to_flat_10();
    for (dst, &v) in out[DIMS..].iter_mut().zip(&flat) {
        *dst = v * w;
    }
    out
}

/// Deserialization / validation errors for `FPPAE001` checkpoints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PaeError {
    BadMagic,
    UnsupportedVersion(u32),
    UnsupportedFlags(u32),
    Truncated,
    InvalidChannelCount(usize),
    InvalidDimension(usize),
    InvalidSampleRate,
    InvalidStd,
    InvalidMetadataLength(usize),
    InvalidUtf8,
    PayloadTooLarge,
    NonFiniteFloat,
    TrailingBytes(usize),
}

impl fmt::Display for PaeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => write!(f, "invalid FPPAE001 magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported FPPAE001 version {v}"),
            Self::UnsupportedFlags(fl) => write!(f, "unsupported FPPAE001 flags 0x{fl:x}"),
            Self::Truncated => write!(f, "unexpected end of FPPAE001 buffer"),
            Self::InvalidChannelCount(c) => write!(f, "invalid FPPAE001 channel count {c}"),
            Self::InvalidDimension(d) => write!(f, "invalid FPPAE001 dimension {d}"),
            Self::InvalidSampleRate => write!(f, "invalid FPPAE001 sample rate"),
            Self::InvalidStd => write!(f, "non-positive or non-finite FPPAE001 input_std"),
            Self::InvalidMetadataLength(n) => write!(f, "invalid FPPAE001 metadata length {n}"),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 in FPPAE001 metadata"),
            Self::PayloadTooLarge => write!(f, "FPPAE001 payload exceeds safety limit"),
            Self::NonFiniteFloat => write!(f, "non-finite f32 encountered in FPPAE001 payload"),
            Self::TrailingBytes(n) => write!(f, "unexpected {n} trailing bytes in FPPAE001 buffer"),
        }
    }
}

impl std::error::Error for PaeError {}

/// Validated `FPPAE001` binary weights container for a 5-channel `DeepPhase` PAE.
#[derive(Clone, Debug, PartialEq)]
pub struct DeepPhasePae {
    pub channels: usize,
    pub input_dim: usize,
    pub window_frames: usize,
    pub hidden_dim: usize,
    pub kernel_size: usize,
    pub sample_rate_hz: f32,
    pub metadata: String,
    /// Per-feature normalization mean (`len == input_dim`).
    pub input_mean: Vec<f32>,
    /// Per-feature normalization std (`len == input_dim`, strictly `> 0.0`).
    pub input_std: Vec<f32>,
    /// Temporal encoder weights (`len == hidden_dim * input_dim * kernel_size`).
    pub enc_weight: Vec<f32>,
    /// Temporal encoder biases (`len == hidden_dim`).
    pub enc_bias: Vec<f32>,
    /// Latent head projection weights (`len == channels * 4 * hidden_dim`)
    /// producing `(amp, sin, cos, freq)` parameters per channel.
    pub proj_weight: Vec<f32>,
    /// Latent head projection biases (`len == channels * 4`).
    pub proj_bias: Vec<f32>,
}

impl DeepPhasePae {
    /// Serialize into the canonical little-endian `FPPAE001` binary format.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let total_floats = self.input_mean.len()
            + self.input_std.len()
            + self.enc_weight.len()
            + self.enc_bias.len()
            + self.proj_weight.len()
            + self.proj_bias.len();
        let mut out = Vec::with_capacity(48 + self.metadata.len() + total_floats * 4);
        out.extend_from_slice(FPPAE001_MAGIC);
        out.extend_from_slice(&FPPAE001_VERSION.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // flags
        out.extend_from_slice(&(self.channels as u32).to_le_bytes());
        out.extend_from_slice(&(self.input_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.window_frames as u32).to_le_bytes());
        out.extend_from_slice(&(self.hidden_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.kernel_size as u32).to_le_bytes());
        out.extend_from_slice(&self.sample_rate_hz.to_le_bytes());
        out.extend_from_slice(&(self.metadata.len() as u32).to_le_bytes());
        out.extend_from_slice(self.metadata.as_bytes());
        for slice in [
            self.input_mean.as_slice(),
            self.input_std.as_slice(),
            self.enc_weight.as_slice(),
            self.enc_bias.as_slice(),
            self.proj_weight.as_slice(),
            self.proj_bias.as_slice(),
        ] {
            for &v in slice {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// Deserialize and strictly validate an `FPPAE001` byte buffer.
    ///
    /// Guaranteed panic-free on arbitrary, truncated, oversized, or corrupted bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PaeError> {
        struct ByteCursor<'a>(&'a [u8]);
        impl<'a> ByteCursor<'a> {
            fn take(&mut self, n: usize) -> Result<&'a [u8], PaeError> {
                let (head, tail) = self.0.split_at_checked(n).ok_or(PaeError::Truncated)?;
                self.0 = tail;
                Ok(head)
            }
            fn take_u32(&mut self) -> Result<u32, PaeError> {
                let b = self.take(4)?;
                Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            fn take_f32(&mut self) -> Result<f32, PaeError> {
                let b = self.take(4)?;
                Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            fn take_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, PaeError> {
                let byte_len = count.checked_mul(4).ok_or(PaeError::Truncated)?;
                let raw = self.take(byte_len)?;
                let mut v = Vec::with_capacity(count);
                for c in raw.chunks_exact(4) {
                    let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if !x.is_finite() {
                        return Err(PaeError::NonFiniteFloat);
                    }
                    v.push(x);
                }
                Ok(v)
            }
            fn remaining(&self) -> usize {
                self.0.len()
            }
        }

        let rest = bytes.strip_prefix(FPPAE001_MAGIC).ok_or(PaeError::BadMagic)?;
        let mut cur = ByteCursor(rest);

        let version = cur.take_u32()?;
        if version != FPPAE001_VERSION {
            return Err(PaeError::UnsupportedVersion(version));
        }
        let flags = cur.take_u32()?;
        if flags != 0 {
            return Err(PaeError::UnsupportedFlags(flags));
        }

        let channels = cur.take_u32()? as usize;
        if channels != PHASE_CHANNELS {
            return Err(PaeError::InvalidChannelCount(channels));
        }
        let input_dim = cur.take_u32()? as usize;
        if input_dim == 0 || input_dim > MAX_PAE_INPUT_DIM {
            return Err(PaeError::InvalidDimension(input_dim));
        }
        let window_frames = cur.take_u32()? as usize;
        if window_frames == 0 || window_frames > MAX_PAE_WINDOW {
            return Err(PaeError::InvalidDimension(window_frames));
        }
        let hidden_dim = cur.take_u32()? as usize;
        if hidden_dim == 0 || hidden_dim > MAX_PAE_HIDDEN {
            return Err(PaeError::InvalidDimension(hidden_dim));
        }
        let kernel_size = cur.take_u32()? as usize;
        if kernel_size == 0 || kernel_size > window_frames {
            return Err(PaeError::InvalidDimension(kernel_size));
        }
        let sample_rate_hz = cur.take_f32()?;
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err(PaeError::InvalidSampleRate);
        }

        let metadata_len = cur.take_u32()? as usize;
        if metadata_len > MAX_PAE_METADATA_BYTES {
            return Err(PaeError::InvalidMetadataLength(metadata_len));
        }
        let metadata_raw = cur.take(metadata_len)?;
        let metadata =
            String::from_utf8(metadata_raw.to_vec()).map_err(|_| PaeError::InvalidUtf8)?;

        // Check total float count and remaining byte budget before allocating.
        let enc_w_len = hidden_dim
            .checked_mul(input_dim)
            .and_then(|x| x.checked_mul(kernel_size))
            .ok_or(PaeError::PayloadTooLarge)?;
        let proj_b_len = channels.checked_mul(PARAMS_PER_CHANNEL).ok_or(PaeError::PayloadTooLarge)?;
        let proj_w_len = proj_b_len.checked_mul(hidden_dim).ok_or(PaeError::PayloadTooLarge)?;
        let total_floats = input_dim
            .checked_add(input_dim)
            .and_then(|x| x.checked_add(enc_w_len))
            .and_then(|x| x.checked_add(hidden_dim))
            .and_then(|x| x.checked_add(proj_w_len))
            .and_then(|x| x.checked_add(proj_b_len))
            .ok_or(PaeError::PayloadTooLarge)?;
        if total_floats > MAX_PAE_TOTAL_FLOATS {
            return Err(PaeError::PayloadTooLarge);
        }
        let total_bytes = total_floats.checked_mul(4).ok_or(PaeError::PayloadTooLarge)?;
        if cur.remaining() < total_bytes {
            return Err(PaeError::Truncated);
        }

        let input_mean = cur.take_f32_vec(input_dim)?;
        let input_std = cur.take_f32_vec(input_dim)?;
        if input_std.iter().any(|&s| s <= 0.0) {
            return Err(PaeError::InvalidStd);
        }
        let enc_weight = cur.take_f32_vec(enc_w_len)?;
        let enc_bias = cur.take_f32_vec(hidden_dim)?;
        let proj_weight = cur.take_f32_vec(proj_w_len)?;
        let proj_bias = cur.take_f32_vec(proj_b_len)?;

        if cur.remaining() != 0 {
            return Err(PaeError::TrailingBytes(cur.remaining()));
        }

        Ok(Self {
            channels,
            input_dim,
            window_frames,
            hidden_dim,
            kernel_size,
            sample_rate_hz,
            metadata,
            input_mean,
            input_std,
            enc_weight,
            enc_bias,
            proj_weight,
            proj_bias,
        })
    }

    /// Encode a row-major velocity window (`[window_frames * input_dim]`, layout
    /// `window[t * input_dim + c]`) into a 5-channel [`PhaseManifold`].
    ///
    /// Exact pure-Rust parity with `DeepPhaseNet::forward`:
    /// `(x - mean) / std` → `Conv1d(pad = kernel_size / 2)` → `ELU` → temporal
    /// mean pool → `Linear(hidden_dim, 20)` → `(softplus(amp), atan2(sin, cos), softplus(freq)*2.5+0.1)`.
    /// Zero-allocation encoder using caller-owned `pooled` (`len >= hidden_dim`)
    /// and `x_norm` (`len >= window_frames * input_dim`) scratch buffers.
    pub fn encode_window_into(
        &self,
        window: &[f32],
        pooled: &mut [f32],
        x_norm: &mut [f32],
    ) -> Result<PhaseManifold, PaeError> {
        let expected = self
            .window_frames
            .checked_mul(self.input_dim)
            .ok_or(PaeError::PayloadTooLarge)?;
        if window.len() != expected || x_norm.len() < expected {
            return Err(PaeError::InvalidDimension(window.len()));
        }
        if pooled.len() < self.hidden_dim {
            return Err(PaeError::InvalidDimension(pooled.len()));
        }
        if window.iter().any(|v| !v.is_finite()) {
            return Err(PaeError::NonFiniteFloat);
        }
        let pad = self.kernel_size / 2;
        let inv_t = 1.0 / self.window_frames as f32;
        let pooled = &mut pooled[..self.hidden_dim];
        let x_norm = &mut x_norm[..expected];
        pooled.fill(0.0);
        // Pre-normalize once into (input_dim, window_frames) for tight inner dot loop.
        for t in 0..self.window_frames {
            let row = t * self.input_dim;
            for c in 0..self.input_dim {
                x_norm[c * self.window_frames + t] =
                    (window[row + c] - self.input_mean[c]) / self.input_std[c];
            }
        }
        for (h, pool_slot) in pooled.iter_mut().enumerate() {
            let h_base = h * self.input_dim * self.kernel_size;
            let bias = self.enc_bias[h];
            let mut acc = 0.0f32;
            for t in 0..self.window_frames {
                let mut sum = bias;
                for c in 0..self.input_dim {
                    let x_row = c * self.window_frames;
                    let w_row = h_base + c * self.kernel_size;
                    for k in 0..self.kernel_size {
                        let ti = t as isize + k as isize - pad as isize;
                        if ti >= 0 && (ti as usize) < self.window_frames {
                            sum = self.enc_weight[w_row + k].mul_add(x_norm[x_row + ti as usize], sum);
                        }
                    }
                }
                let elu = if sum >= 0.0 { sum } else { sum.exp() - 1.0 };
                acc += elu;
            }
            *pool_slot = acc * inv_t;
        }

        let mut channels = [PhaseChannel::default(); PHASE_CHANNELS];
        for (ch, slot) in channels.iter_mut().enumerate() {
            let mut p = [0.0f32; PARAMS_PER_CHANNEL];
            for (j, pj) in p.iter_mut().enumerate() {
                let out_idx = ch * PARAMS_PER_CHANNEL + j;
                let w_row = out_idx * self.hidden_dim;
                let mut sum = self.proj_bias[out_idx];
                for (h, &hv) in pooled.iter().enumerate() {
                    sum = self.proj_weight[w_row + h].mul_add(hv, sum);
                }
                *pj = sum;
            }
            let amp = stable_softplus(p[0]);
            let phase_rad = wrap_phase_rad(p[1].atan2(p[2]));
            let freq_hz = stable_softplus(p[3]) * 2.5 + 0.1;
            *slot = PhaseChannel::new(amp, phase_rad, freq_hz);
        }
        Ok(PhaseManifold::new(channels))
    }

    pub fn encode_window(&self, window: &[f32]) -> Result<PhaseManifold, PaeError> {
        let expected = self
            .window_frames
            .checked_mul(self.input_dim)
            .ok_or(PaeError::PayloadTooLarge)?;
        if window.len() != expected {
            return Err(PaeError::InvalidDimension(window.len()));
        }
        let mut pooled = vec![0.0f32; self.hidden_dim];
        let mut x_norm = vec![0.0f32; expected];
        self.encode_window_into(window, &mut pooled, &mut x_norm)
    }
}

#[inline]
fn stable_softplus(z: f32) -> f32 {
    if z > 20.0 {
        z
    } else if z < -20.0 {
        z.exp()
    } else {
        z.max(0.0) + (-z.abs()).exp().ln_1p()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_pae() -> DeepPhasePae {
        let channels = PHASE_CHANNELS;
        let input_dim = 6;
        let window_frames = 15;
        let hidden_dim = 8;
        let kernel_size = 5;
        let enc_w_len = hidden_dim * input_dim * kernel_size;
        let proj_b_len = channels * PARAMS_PER_CHANNEL;
        let proj_w_len = proj_b_len * hidden_dim;
        DeepPhasePae {
            channels,
            input_dim,
            window_frames,
            hidden_dim,
            kernel_size,
            sample_rate_hz: 120.0,
            metadata: "deepphase-test\n".into(),
            input_mean: (0..input_dim).map(|i| i as f32 * 0.1).collect(),
            input_std: vec![1.0; input_dim],
            enc_weight: (0..enc_w_len).map(|i| (i as f32 * 0.13).sin() * 0.25).collect(),
            enc_bias: (0..hidden_dim).map(|i| i as f32 * 0.01).collect(),
            proj_weight: (0..proj_w_len).map(|i| (i as f32 * 0.19).cos() * 0.2).collect(),
            proj_bias: (0..proj_b_len).map(|i| i as f32 * -0.01).collect(),
        }
    }

    #[test]
    fn circular_continuity_and_phase_state_conversion() {
        let mut m = PhaseManifold::from_arrays(
            [1.0, 0.8, 0.6, 0.4, 0.2],
            [TAU - 0.02, 0.5, 1.2, 2.4, 4.1],
            [1.0, 2.0, 0.5, 1.5, 0.75],
        );
        let before = m.to_manifold_2d();
        // Step just across the 0 / TAU boundary for channel 0.
        let dt = 0.04 / TAU;
        m.step(dt);
        let after = m.to_manifold_2d();

        let dx = after[0][0] - before[0][0];
        let dy = after[0][1] - before[0][1];
        let chord = (dx * dx + dy * dy).sqrt();
        assert!(m.channels[0].phase_rad >= 0.0 && m.channels[0].phase_rad < TAU);
        assert!(chord < 0.05, "2D manifold must be continuous across 0/TAU wrap: chord={chord}");

        // Exact conversion into PoseFrame's PhaseState.
        let state = m.to_phase_state(1);
        assert_eq!(state.manifold, after);
        assert!((state.freq_hz - 2.0).abs() < 1e-6);
        assert!(state.cycle >= 0.0 && state.cycle < 1.0);

        let round_trip = PhaseManifold::from_phase_state(&state, [1.0, 2.0, 0.5, 1.5, 0.75]);
        assert!(
            m.phase_distance_sq(&round_trip) < 1e-10,
            "polar <-> cartesian round-trip must preserve manifold"
        );
    }

    #[test]
    fn amplitude_gated_idle_stability() {
        let mut idle = PhaseManifold::from_arrays(
            [0.0, 5e-4, 1e-3, 0.5, 0.0],
            [0.3, 1.1, 2.2, 0.0, 5.0],
            [2.0, 3.0, 4.0, 1.0, 10.0],
        );
        let orig_phases = idle.channels.map(|c| c.phase_rad);
        idle.step(0.25);

        // Channels 0, 1, 2 are <= DEFAULT_IDLE_AMP_EPS (1e-3) and must not drift.
        assert_eq!(idle.channels[0].phase_rad, orig_phases[0]);
        assert_eq!(idle.channels[1].phase_rad, orig_phases[1]);
        assert_eq!(idle.channels[2].phase_rad, orig_phases[2]);
        assert_eq!(idle.channels[4].phase_rad, orig_phases[4]);
        // Active channel 3 advances by a quarter turn.
        assert!((idle.channels[3].phase_rad - 0.25 * TAU).abs() < 1e-5);

        // Two idle manifolds with wildly different phases have zero phase distance.
        let idle_a = PhaseManifold::from_arrays([0.0; 5], [0.0, 1.0, 2.0, 3.0, 4.0], [1.0; 5]);
        let idle_b = PhaseManifold::from_arrays([0.0; 5], [5.0, 4.0, 3.0, 2.0, 1.0], [9.0; 5]);
        assert_eq!(idle_a.phase_distance_sq(&idle_b), 0.0);
    }

    #[test]
    fn distance_symmetry_identity_and_37d_packing() {
        let a = PhaseManifold::from_arrays(
            [0.9, 0.4, 1.0, 0.2, 0.7],
            [0.1, 2.3, TAU - 0.05, 1.7, 3.8],
            [1.2, 0.8, 1.5, 2.1, 0.6],
        );
        let b = PhaseManifold::from_arrays(
            [0.6, 0.8, 0.95, 0.5, 0.3],
            [0.4, 1.9, 0.05, 2.9, 0.2],
            [1.1, 1.0, 1.4, 1.9, 0.7],
        );

        assert_eq!(a.phase_distance_sq(&a), 0.0);
        let d_ab = a.phase_distance_sq(&b);
        let d_ba = b.phase_distance_sq(&a);
        assert!(d_ab > 0.0 && d_ab.is_finite());
        assert!((d_ab - d_ba).abs() < 1e-6, "phase_distance_sq must be symmetric");

        // Distance across the 0/TAU wrap must match small angular delta, not ~2*pi.
        let near_zero = PhaseManifold::from_arrays([1.0, 0.0, 0.0, 0.0, 0.0], [0.05; 5], [1.0; 5]);
        let near_tau =
            PhaseManifold::from_arrays([1.0, 0.0, 0.0, 0.0, 0.0], [TAU - 0.05; 5], [1.0; 5]);
        let wrap_d = near_zero.phase_distance_sq(&near_tau);
        assert!(wrap_d < 0.011, "wrap-around distance must stay small: {wrap_d}");

        // Verify exact equivalence with the 10 extra dims in 37D packing.
        let base_27 = [0.0f32; DIMS];
        let v_a = augment_feature_37d(&base_27, &a, 1.0);
        let v_b = augment_feature_37d(&base_27, &b, 1.0);
        assert_eq!(v_a.len(), 37);
        let sq_37: f32 = v_a[DIMS..]
            .iter()
            .zip(&v_b[DIMS..])
            .map(|(x, y)| (x - y) * (x - y))
            .sum();
        assert!((sq_37 - d_ab).abs() < 1e-5);
    }

    #[test]
    fn fppae001_round_trip_and_corrupt_byte_rejection() {
        let pae = sample_pae();
        let bytes = pae.to_bytes();
        let decoded = DeepPhasePae::from_bytes(&bytes).expect("valid FPPAE001");
        assert_eq!(pae, decoded);

        // Truncated buffers rejected without panicking.
        for cut in [0, 4, 8, 12, 16, 28, 44, bytes.len() / 2, bytes.len() - 1] {
            assert!(
                DeepPhasePae::from_bytes(&bytes[..cut]).is_err(),
                "expected truncation error at byte {cut}"
            );
        }

        // Trailing byte rejected.
        let mut trailing = bytes.clone();
        trailing.push(0x55);
        assert_eq!(DeepPhasePae::from_bytes(&trailing), Err(PaeError::TrailingBytes(1)));

        // Bad magic rejected.
        let mut bad_magic = bytes.clone();
        bad_magic[7] = b'2';
        assert_eq!(DeepPhasePae::from_bytes(&bad_magic), Err(PaeError::BadMagic));

        // Unsupported version / flags rejected.
        let mut bad_ver = bytes.clone();
        bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(DeepPhasePae::from_bytes(&bad_ver), Err(PaeError::UnsupportedVersion(2)));

        let mut bad_flags = bytes.clone();
        bad_flags[12..16].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(DeepPhasePae::from_bytes(&bad_flags), Err(PaeError::UnsupportedFlags(1)));

        // Wrong channel count rejected.
        let mut bad_ch = bytes.clone();
        bad_ch[16..20].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(DeepPhasePae::from_bytes(&bad_ch), Err(PaeError::InvalidChannelCount(4)));

        // Kernel > window rejected.
        let mut bad_k = bytes.clone();
        bad_k[32..36].copy_from_slice(&99u32.to_le_bytes());
        assert_eq!(DeepPhasePae::from_bytes(&bad_k), Err(PaeError::InvalidDimension(99)));

        // Non-positive sample rate rejected.
        let mut bad_sr = bytes.clone();
        bad_sr[36..40].copy_from_slice(&0.0f32.to_le_bytes());
        assert_eq!(DeepPhasePae::from_bytes(&bad_sr), Err(PaeError::InvalidSampleRate));

        // Non-finite float in payload rejected.
        let mut nan_buf = bytes.clone();
        let last = nan_buf.len() - 4;
        nan_buf[last..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(DeepPhasePae::from_bytes(&nan_buf), Err(PaeError::NonFiniteFloat));

        // Zero std rejected.
        let mut zero_std = pae.clone();
        zero_std.input_std[0] = 0.0;
        assert_eq!(DeepPhasePae::from_bytes(&zero_std.to_bytes()), Err(PaeError::InvalidStd));
    }

    #[test]
    fn encode_window_is_finite_sensitive_and_rejects_bad_input() {
        let pae = sample_pae();
        let n = pae.window_frames * pae.input_dim;
        let idle = vec![0.0f32; n];
        let mut wave = vec![0.0f32; n];
        for t in 0..pae.window_frames {
            for c in 0..pae.input_dim {
                wave[t * pae.input_dim + c] = ((t + c) as f32 * 0.45).sin() * 2.0;
            }
        }
        let m_idle = pae.encode_window(&idle).expect("idle window");
        let m_wave = pae.encode_window(&wave).expect("wave window");
        assert!(m_idle.channels.iter().all(|c| c.amplitude >= 0.0 && c.freq_hz >= 0.1));
        assert!(m_wave.channels.iter().all(|c| c.phase_rad >= 0.0 && c.phase_rad < TAU));
        assert!(m_idle.phase_distance_sq(&m_wave) > 1e-4, "encoder must differentiate inputs");

        assert_eq!(pae.encode_window(&idle[..n - 1]), Err(PaeError::InvalidDimension(n - 1)));
        let mut nan_win = idle.clone();
        nan_win[0] = f32::NAN;
        assert_eq!(pae.encode_window(&nan_win), Err(PaeError::NonFiniteFloat));

        // Caller-owned scratch encoder matches allocating wrapper bit-for-bit.
        let mut pooled = vec![99.0f32; pae.hidden_dim];
        let mut x_norm = vec![-99.0f32; n];
        let m_wave_into = pae
            .encode_window_into(&wave, &mut pooled, &mut x_norm)
            .expect("scratch encode");
        assert_eq!(m_wave_into, m_wave);
        assert_eq!(
            pae.encode_window_into(&wave, &mut pooled[..pae.hidden_dim - 1], &mut x_norm),
            Err(PaeError::InvalidDimension(pae.hidden_dim - 1))
        );
    }
}
