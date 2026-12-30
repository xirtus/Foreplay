// SPDX-License-Identifier: MPL-2.0
//! Godot 4 Parity Audio Bus DSP Effect Suite (`AudioEffect` & 15 Processors).
//!
//! Clean-room `MPL-2.0` pure-Rust DSP implementations covering the complete Godot 4
//! `AudioEffect` hierarchy (`servers/audio/effects/`):
//! - **Spatial / Ambience:** [`AudioEffectReverb`], [`AudioEffectDelay`],
//!   [`AudioEffectChorus`], [`AudioEffectPhaser`], [`AudioEffectStereoEnhance`]
//! - **Dynamics / Gain:** [`AudioEffectCompressor`] (Peak/RMS + soft-knee + external
//!   sidechain ducking), [`AudioEffectLimiter`], [`AudioEffectAmplify`]
//! - **Filtering / EQ:** [`AudioEffectEq3Band`] (4th-order Linkwitz-Riley crossover),
//!   [`AudioEffectLowPassFilter`], [`AudioEffectBandPassFilter`], [`AudioEffectHighPassFilter`]
//! - **Spectral / Pitch / Capture:** [`AudioEffectPitchShift`] (STFT phase vocoder),
//!   [`AudioEffectSpectrumAnalyzer`] (real-time radix-2 FFT magnitude bands),
//!   [`AudioEffectCapture`] (lock-free SPSC atomic ring buffer capture)
//!
//! All processors sanitize non-finite inputs, flush subnormal floats to zero, and perform
//! zero heap allocations inside [`AudioEffect::process_stereo`].

use crate::hardware_io::AudioRingBuffer;
use crate::{db_to_linear, linear_to_db};
use std::f32::consts::{FRAC_1_SQRT_2, PI, TAU};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Default DSP sample rate used when an effect is constructed without an explicit rate.
pub const DEFAULT_EFFECT_SAMPLE_RATE: f32 = 44_100.0;

/// Sanitize a floating-point sample: map `NaN`/`±Inf` to `0.0`, flush denormals `< 1e-24`
/// to `0.0`, and bound extreme spikes to `[-1e6, 1e6]` so downstream IIR state never overflows.
#[inline]
fn sanitize_sample(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-24 {
        0.0
    } else {
        x.clamp(-1e6, 1e6)
    }
}

/// Sanitize a scalar parameter, replacing `NaN`/`±Inf` with `fallback`.
#[inline]
fn sanitize_param(x: f32, fallback: f32) -> f32 {
    if x.is_finite() { x } else { fallback }
}

/// Flush denormal/non-finite IIR filter state to `0.0`.
#[inline]
fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-24 {
        0.0
    } else {
        x
    }
}

/// Common trait for all stereo audio DSP effect processors.
///
/// Mirrors `AudioEffectInstance` (`servers/audio/audio_effect.h`).
pub trait AudioEffect: Send + Sync + fmt::Debug {
    /// Process a single stereo sample frame `(left, right)` in-place.
    fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32);

    /// Reset internal delay lines, ring buffers, and filter memory.
    fn reset(&mut self);

    /// Update the active sample rate in Hz (optional; default is a no-op).
    fn set_sample_rate(&mut self, _sample_rate: f32) {}

    /// Process a contiguous block of stereo `[L, R]` frames in-place.
    fn process_block(&mut self, frames: &mut [[f32; 2]]) {
        for frame in frames.iter_mut() {
            let (l, r) = self.process_stereo(frame[0], frame[1]);
            frame[0] = l;
            frame[1] = r;
        }
    }
}

// ---------------------------------------------------------------------------
// Internal Shared DSP Primitives: RBJ Biquad & Radix-2 Cooley-Tukey FFT
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BiquadKind {
    Low,
    High,
    Band,
    All,
}

#[derive(Clone, Copy, Debug)]
struct BiquadChannel {
    z1: f32,
    z2: f32,
}

impl BiquadChannel {
    const fn new() -> Self {
        Self { z1: 0.0, z2: 0.0 }
    }

    #[inline]
    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f32, c: &BiquadCoeffs) -> f32 {
        let y = c.b0 * x + self.z1;
        self.z1 = flush_denormal(c.b1 * x - c.a1 * y + self.z2);
        self.z2 = flush_denormal(c.b2 * x - c.a2 * y);
        flush_denormal(y)
    }
}

#[derive(Clone, Copy, Debug)]
struct BiquadCoeffs {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
}

impl BiquadCoeffs {
    fn compute(kind: BiquadKind, freq_hz: f32, q: f32, sample_rate: f32) -> Self {
        let sr = sanitize_param(sample_rate, DEFAULT_EFFECT_SAMPLE_RATE).clamp(8_000.0, 192_000.0);
        let fc = sanitize_param(freq_hz, 1_000.0).clamp(10.0, sr * 0.49);
        let q_clamped = sanitize_param(q, FRAC_1_SQRT_2).clamp(0.1, 30.0);

        let w0 = TAU * fc / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q_clamped);
        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;

        let (b0, b1, b2) = match kind {
            BiquadKind::Low => {
                let half = (1.0 - cos_w0) * 0.5;
                (half, 1.0 - cos_w0, half)
            }
            BiquadKind::High => {
                let half = (1.0 + cos_w0) * 0.5;
                (half, -(1.0 + cos_w0), half)
            }
            BiquadKind::Band => (alpha, 0.0, -alpha),
            BiquadKind::All => (1.0 - alpha, -2.0 * cos_w0, 1.0 + alpha),
        };

        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;

        Self {
            b0: b0 * inv_a0,
            b1: b1 * inv_a0,
            b2: b2 * inv_a0,
            a1: a1 * inv_a0,
            a2: a2 * inv_a0,
        }
    }
}

/// Shared Hann window table `[0..n)` for STFT pitch shifting and spectrum analysis.
#[must_use]
fn hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 * (1.0 - (TAU * (i as f32) / (n as f32)).cos()))
        .collect()
}

/// Shared stereo RBJ biquad state backing LowPass, BandPass, and HighPass filters.
#[derive(Clone, Debug)]
struct StereoBiquadCore {
    kind: BiquadKind,
    sample_rate: f32,
    ch_l: BiquadChannel,
    ch_r: BiquadChannel,
    cached_key: (u32, u32, u32),
    coeffs: BiquadCoeffs,
}

impl StereoBiquadCore {
    fn new(kind: BiquadKind, cutoff_hz: f32, resonance: f32) -> Self {
        let sr = DEFAULT_EFFECT_SAMPLE_RATE;
        Self {
            kind,
            sample_rate: sr,
            ch_l: BiquadChannel::new(),
            ch_r: BiquadChannel::new(),
            cached_key: (cutoff_hz.to_bits(), resonance.to_bits(), sr.to_bits()),
            coeffs: BiquadCoeffs::compute(kind, cutoff_hz, resonance, sr),
        }
    }

    #[inline]
    fn sync(&mut self, cutoff_hz: f32, resonance: f32) {
        let key = (
            cutoff_hz.to_bits(),
            resonance.to_bits(),
            self.sample_rate.to_bits(),
        );
        if key != self.cached_key {
            self.cached_key = key;
            self.coeffs = BiquadCoeffs::compute(self.kind, cutoff_hz, resonance, self.sample_rate);
        }
    }

    #[inline]
    fn process(
        &mut self,
        cutoff_hz: f32,
        resonance: f32,
        gain: f32,
        in_l: f32,
        in_r: f32,
    ) -> (f32, f32) {
        self.sync(cutoff_hz, resonance);
        let l = sanitize_sample(in_l);
        let r = sanitize_sample(in_r);
        let g = sanitize_param(gain, 1.0).clamp(0.0, 4.0);
        (
            self.ch_l.process(l, &self.coeffs) * g,
            self.ch_r.process(r, &self.coeffs) * g,
        )
    }

    fn reset(&mut self) {
        self.ch_l.reset();
        self.ch_r.reset();
    }

    fn set_sample_rate(&mut self, sample_rate: f32, cutoff_hz: f32, resonance: f32) {
        self.sample_rate =
            sanitize_param(sample_rate, DEFAULT_EFFECT_SAMPLE_RATE).clamp(8_000.0, 192_000.0);
        self.sync(cutoff_hz, resonance);
    }
}

/// Precomputed radix-2 Cooley-Tukey FFT plan (L1-resident bit-reversal + twiddle tables).
#[derive(Clone, Debug)]
struct FftPlan {
    n: usize,
    inv_n: f32,
    bitrev: Vec<usize>,
    /// Stage-packed unit-circle twiddles `exp(-i * TAU * k / len)` for `len = 2, 4, ..., n`.
    twiddles: Vec<(f32, f32)>,
}

impl FftPlan {
    fn new(n: usize) -> Self {
        debug_assert!(n >= 2 && n.is_power_of_two());
        let mut bitrev = vec![0usize; n];
        let mut j = 0usize;
        for slot in bitrev.iter_mut().skip(1) {
            let mut bit = n >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            *slot = j;
        }
        let mut twiddles = Vec::with_capacity(n - 1);
        let mut len = 2usize;
        while len <= n {
            let half = len >> 1;
            let base = -TAU / (len as f32);
            for k in 0..half {
                let (s, c) = (base * (k as f32)).sin_cos();
                twiddles.push((c, s));
            }
            len <<= 1;
        }
        Self {
            n,
            inv_n: 1.0 / (n as f32),
            bitrev,
            twiddles,
        }
    }

    fn execute(&self, buf: &mut [(f32, f32)], inverse: bool) {
        let n = self.n;
        debug_assert_eq!(buf.len(), n);
        for (i, &j) in self.bitrev.iter().enumerate() {
            if i < j {
                buf.swap(i, j);
            }
        }

        // Fast first stage (len = 2, twiddle = (1, 0)).
        let mut i = 0usize;
        while i < n {
            let u = buf[i];
            let v = buf[i + 1];
            buf[i] = (u.0 + v.0, u.1 + v.1);
            buf[i + 1] = (u.0 - v.0, u.1 - v.1);
            i += 2;
        }

        let mut tw_off = 1usize;
        let mut len = 4usize;
        let inv_sign = if inverse { -1.0_f32 } else { 1.0_f32 };
        while len <= n {
            let half = len >> 1;
            let tw = &self.twiddles[tw_off..tw_off + half];
            let mut start = 0usize;
            while start < n {
                let (lo, hi) = buf[start..start + len].split_at_mut(half);
                for k in 0..half {
                    let wr = tw[k].0;
                    let wi = tw[k].1 * inv_sign;
                    let u = lo[k];
                    let v = hi[k];
                    let tr = v.0 * wr - v.1 * wi;
                    let ti = v.0 * wi + v.1 * wr;
                    lo[k] = (u.0 + tr, u.1 + ti);
                    hi[k] = (u.0 - tr, u.1 - ti);
                }
                start += len;
            }
            tw_off += half;
            len <<= 1;
        }

        if inverse {
            let inv_n = self.inv_n;
            for c in buf.iter_mut() {
                c.0 *= inv_n;
                c.1 *= inv_n;
            }
        }
    }

    #[inline]
    fn unpack_real_pair(work: &[(f32, f32)], k: usize) -> ((f32, f32), (f32, f32)) {
        let n = work.len();
        let (zr, zi) = work[k];
        let (cr, ci) = if k == 0 { work[0] } else { work[n - k] };
        let l = (0.5 * (zr + cr), 0.5 * (zi - ci));
        let r = (0.5 * (zi + ci), 0.5 * (cr - zr));
        (l, r)
    }
}

#[inline]
fn wrap_tau_fast(mut phase: f32) -> f32 {
    if !(0.0..TAU).contains(&phase) {
        phase -= (phase * (1.0 / TAU)).floor() * TAU;
    }
    phase
}

/// Fractional linear interpolation in a circular delay buffer.
#[inline]
fn read_circular_linear(buf: &[f32], write_idx: usize, delay_samples: f32) -> f32 {
    let len = buf.len();
    if len == 0 {
        return 0.0;
    }
    let max_d = (len.saturating_sub(2)) as f32;
    let d = sanitize_param(delay_samples, 0.0).clamp(0.0, max_d);
    let d_int = d.floor() as usize;
    let frac = d - (d_int as f32);
    let idx0 = (write_idx + len - d_int) % len;
    let idx1 = (write_idx + len - (d_int + 1)) % len;
    buf[idx0] * (1.0 - frac) + buf[idx1] * frac
}

// ---------------------------------------------------------------------------
// 1. AudioEffectReverb (Existing + Upgraded Stereo Freeverb Comb/Allpass)
// ---------------------------------------------------------------------------

/// Stereo Schroeder/Freeverb reverberator combining damped parallel comb filters
/// and series allpass diffusers with stereo spread and optional predelay.
///
/// Mirrors `AudioEffectReverb` (`servers/audio/effects/audio_effect_reverb.h`).
#[derive(Debug, Clone)]
pub struct AudioEffectReverb {
    pub room_size: f32,
    pub damping: f32,
    pub wet_mix: f32,
    pub dry_mix: f32,
    comb_buffers_l: [Vec<f32>; 4],
    comb_buffers_r: [Vec<f32>; 4],
    comb_indices_l: [usize; 4],
    comb_indices_r: [usize; 4],
    comb_filter_l: [f32; 4],
    comb_filter_r: [f32; 4],
    allpass_buffers_l: [Vec<f32>; 2],
    allpass_buffers_r: [Vec<f32>; 2],
    allpass_indices_l: [usize; 2],
    allpass_indices_r: [usize; 2],
    predelay_ms: f32,
    predelay_buf: Vec<f32>,
    predelay_idx: usize,
    spread: f32,
    sample_rate: f32,
}

impl Default for AudioEffectReverb {
    fn default() -> Self {
        Self::new(0.8, 0.5, 0.3)
    }
}

impl AudioEffectReverb {
    /// Create a stereo reverb processor with normalized `room_size`, `damping`, and `wet` mix.
    #[must_use]
    pub fn new(room_size: f32, damping: f32, wet: f32) -> Self {
        let comb_lens_l = [1116, 1188, 1277, 1356];
        let spread_offset = 23usize;
        let allpass_lens_l = [225, 556];

        let comb_buffers_l = [
            vec![0.0; comb_lens_l[0]],
            vec![0.0; comb_lens_l[1]],
            vec![0.0; comb_lens_l[2]],
            vec![0.0; comb_lens_l[3]],
        ];
        let comb_buffers_r = [
            vec![0.0; comb_lens_l[0] + spread_offset],
            vec![0.0; comb_lens_l[1] + spread_offset],
            vec![0.0; comb_lens_l[2] + spread_offset],
            vec![0.0; comb_lens_l[3] + spread_offset],
        ];

        let allpass_buffers_l = [vec![0.0; allpass_lens_l[0]], vec![0.0; allpass_lens_l[1]]];
        let allpass_buffers_r = [
            vec![0.0; allpass_lens_l[0] + spread_offset],
            vec![0.0; allpass_lens_l[1] + spread_offset],
        ];

        let wet_clamped = sanitize_param(wet, 0.3).clamp(0.0, 1.0);
        Self {
            room_size: sanitize_param(room_size, 0.8).clamp(0.0, 0.98),
            damping: sanitize_param(damping, 0.5).clamp(0.0, 1.0),
            wet_mix: wet_clamped,
            dry_mix: 1.0 - wet_clamped,
            comb_buffers_l,
            comb_buffers_r,
            comb_indices_l: [0; 4],
            comb_indices_r: [0; 4],
            comb_filter_l: [0.0; 4],
            comb_filter_r: [0.0; 4],
            allpass_buffers_l,
            allpass_buffers_r,
            allpass_indices_l: [0; 2],
            allpass_indices_r: [0; 2],
            predelay_ms: 0.0,
            predelay_buf: vec![0.0; 9600],
            predelay_idx: 0,
            spread: 1.0,
            sample_rate: DEFAULT_EFFECT_SAMPLE_RATE,
        }
    }

    /// Configure predelay in milliseconds (`0.0..=200.0`).
    #[must_use]
    pub fn with_predelay_ms(mut self, predelay_ms: f32) -> Self {
        self.predelay_ms = sanitize_param(predelay_ms, 0.0).clamp(0.0, 200.0);
        self
    }

    /// Configure stereo width spread (`0.0..=1.0`).
    #[must_use]
    pub fn with_spread(mut self, spread: f32) -> Self {
        self.spread = sanitize_param(spread, 1.0).clamp(0.0, 1.0);
        self
    }
}

impl AudioEffect for AudioEffectReverb {
    fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let dry_l = sanitize_sample(in_l);
        let dry_r = sanitize_sample(in_r);
        let mono_in = (dry_l + dry_r) * 0.5;

        // Optional predelay line
        let pd_samples = ((self.predelay_ms * 0.001) * self.sample_rate)
            .clamp(0.0, (self.predelay_buf.len() - 2) as f32);
        self.predelay_buf[self.predelay_idx] = mono_in;
        let feed = if pd_samples >= 1.0 {
            read_circular_linear(&self.predelay_buf, self.predelay_idx, pd_samples)
        } else {
            mono_in
        };
        self.predelay_idx = (self.predelay_idx + 1) % self.predelay_buf.len();

        let room = sanitize_param(self.room_size, 0.8).clamp(0.0, 0.98);
        let damp = sanitize_param(self.damping, 0.5).clamp(0.0, 1.0);
        let damp_inv = 1.0 - damp;

        // Parallel damped comb filters (L & R decorrelated)
        let mut comb_sum_l = 0.0_f32;
        let mut comb_sum_r = 0.0_f32;
        for i in 0..4 {
            // Left comb
            let buf_l = &mut self.comb_buffers_l[i];
            let idx_l = self.comb_indices_l[i];
            let out_l = buf_l[idx_l];
            self.comb_filter_l[i] = flush_denormal(out_l * damp_inv + self.comb_filter_l[i] * damp);
            buf_l[idx_l] = flush_denormal(feed + self.comb_filter_l[i] * room);
            self.comb_indices_l[i] = (idx_l + 1) % buf_l.len();
            comb_sum_l += out_l;

            // Right comb
            let buf_r = &mut self.comb_buffers_r[i];
            let idx_r = self.comb_indices_r[i];
            let out_r = buf_r[idx_r];
            self.comb_filter_r[i] = flush_denormal(out_r * damp_inv + self.comb_filter_r[i] * damp);
            buf_r[idx_r] = flush_denormal(feed + self.comb_filter_r[i] * room);
            self.comb_indices_r[i] = (idx_r + 1) % buf_r.len();
            comb_sum_r += out_r;
        }

        // Series allpass diffusers
        let mut ap_l = comb_sum_l * 0.25;
        let mut ap_r = comb_sum_r * 0.25;
        let g = 0.5_f32;
        for i in 0..2 {
            let buf_l = &mut self.allpass_buffers_l[i];
            let idx_l = self.allpass_indices_l[i];
            let delayed_l = buf_l[idx_l];
            buf_l[idx_l] = flush_denormal(ap_l + delayed_l * g);
            ap_l = delayed_l - ap_l * g;
            self.allpass_indices_l[i] = (idx_l + 1) % buf_l.len();

            let buf_r = &mut self.allpass_buffers_r[i];
            let idx_r = self.allpass_indices_r[i];
            let delayed_r = buf_r[idx_r];
            buf_r[idx_r] = flush_denormal(ap_r + delayed_r * g);
            ap_r = delayed_r - ap_r * g;
            self.allpass_indices_r[i] = (idx_r + 1) % buf_r.len();
        }

        // Stereo width blend on wet signal
        let wet1 = 0.5 * (1.0 + self.spread);
        let wet2 = 0.5 * (1.0 - self.spread);
        let wet_l = ap_l * wet1 + ap_r * wet2;
        let wet_r = ap_r * wet1 + ap_l * wet2;

        let dry_mix = sanitize_param(self.dry_mix, 0.7).clamp(0.0, 2.0);
        let wet_mix = sanitize_param(self.wet_mix, 0.3).clamp(0.0, 2.0);

        (
            flush_denormal(dry_l * dry_mix + wet_l * wet_mix),
            flush_denormal(dry_r * dry_mix + wet_r * wet_mix),
        )
    }

    fn reset(&mut self) {
        for buf in &mut self.comb_buffers_l {
            buf.fill(0.0);
        }
        for buf in &mut self.comb_buffers_r {
            buf.fill(0.0);
        }
        for buf in &mut self.allpass_buffers_l {
            buf.fill(0.0);
        }
        for buf in &mut self.allpass_buffers_r {
            buf.fill(0.0);
        }
        self.predelay_buf.fill(0.0);
        self.comb_indices_l = [0; 4];
        self.comb_indices_r = [0; 4];
        self.comb_filter_l = [0.0; 4];
        self.comb_filter_r = [0.0; 4];
        self.allpass_indices_l = [0; 2];
        self.allpass_indices_r = [0; 2];
        self.predelay_idx = 0;
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate =
            sanitize_param(sample_rate, DEFAULT_EFFECT_SAMPLE_RATE).clamp(8_000.0, 192_000.0);
    }
}

// ---------------------------------------------------------------------------
// 2. AudioEffectEq3Band (Existing + Upgraded 4th-Order Linkwitz-Riley Crossover)
// ---------------------------------------------------------------------------

/// 3-Band Equalizer (Low, Mid, High gains in dB) built with a phase-coherent
/// 4th-order Linkwitz-Riley (`LR4`) crossover network (exact unity sum at `0 dB`).
///
/// Mirrors `AudioEffectEQ` / 3-band EQ (`servers/audio/effects/audio_effect_eq.h`).
#[derive(Debug, Clone)]
pub struct AudioEffectEq3Band {
    pub low_gain_db: f32,
    pub mid_gain_db: f32,
    pub high_gain_db: f32,
    low_crossover_hz: f32,
    high_crossover_hz: f32,
    sample_rate: f32,
    lp_low_1_l: BiquadChannel,
    lp_low_2_l: BiquadChannel,
    lp_low_1_r: BiquadChannel,
    lp_low_2_r: BiquadChannel,
    hp_low_1_l: BiquadChannel,
    hp_low_2_l: BiquadChannel,
    hp_low_1_r: BiquadChannel,
    hp_low_2_r: BiquadChannel,
    lp_high_1_l: BiquadChannel,
    lp_high_2_l: BiquadChannel,
    lp_high_1_r: BiquadChannel,
    lp_high_2_r: BiquadChannel,
    hp_high_1_l: BiquadChannel,
    hp_high_2_l: BiquadChannel,
    hp_high_1_r: BiquadChannel,
    hp_high_2_r: BiquadChannel,
    ap_low_l: BiquadChannel,
    ap_low_r: BiquadChannel,
    cached_key: (u32, u32, u32),
    c_lp_low: BiquadCoeffs,
    c_hp_low: BiquadCoeffs,
    c_lp_high: BiquadCoeffs,
    c_hp_high: BiquadCoeffs,
    c_ap_high: BiquadCoeffs,
}

impl Default for AudioEffectEq3Band {
    fn default() -> Self {
        Self::new(0.0, 0.0, 0.0)
    }
}

impl AudioEffectEq3Band {
    /// Construct a 3-band EQ with gains in dB (default crossovers: `250 Hz` and `4000 Hz`).
    #[must_use]
    pub fn new(low_db: f32, mid_db: f32, high_db: f32) -> Self {
        let low_x = 250.0;
        let high_x = 4000.0;
        let sr = DEFAULT_EFFECT_SAMPLE_RATE;
        Self {
            low_gain_db: low_db,
            mid_gain_db: mid_db,
            high_gain_db: high_db,
            low_crossover_hz: low_x,
            high_crossover_hz: high_x,
            sample_rate: sr,
            lp_low_1_l: BiquadChannel::new(),
            lp_low_2_l: BiquadChannel::new(),
            lp_low_1_r: BiquadChannel::new(),
            lp_low_2_r: BiquadChannel::new(),
            hp_low_1_l: BiquadChannel::new(),
            hp_low_2_l: BiquadChannel::new(),
            hp_low_1_r: BiquadChannel::new(),
            hp_low_2_r: BiquadChannel::new(),
            lp_high_1_l: BiquadChannel::new(),
            lp_high_2_l: BiquadChannel::new(),
            lp_high_1_r: BiquadChannel::new(),
            lp_high_2_r: BiquadChannel::new(),
            hp_high_1_l: BiquadChannel::new(),
            hp_high_2_l: BiquadChannel::new(),
            hp_high_1_r: BiquadChannel::new(),
            hp_high_2_r: BiquadChannel::new(),
            ap_low_l: BiquadChannel::new(),
            ap_low_r: BiquadChannel::new(),
            cached_key: (low_x.to_bits(), high_x.to_bits(), sr.to_bits()),
            c_lp_low: BiquadCoeffs::compute(BiquadKind::Low, low_x, FRAC_1_SQRT_2, sr),
            c_hp_low: BiquadCoeffs::compute(BiquadKind::High, low_x, FRAC_1_SQRT_2, sr),
            c_lp_high: BiquadCoeffs::compute(BiquadKind::Low, high_x, FRAC_1_SQRT_2, sr),
            c_hp_high: BiquadCoeffs::compute(BiquadKind::High, high_x, FRAC_1_SQRT_2, sr),
            c_ap_high: BiquadCoeffs::compute(BiquadKind::All, high_x, FRAC_1_SQRT_2, sr),
        }
    }

    /// Customize low-mid and mid-high crossover frequencies in Hz.
    #[must_use]
    pub fn with_crossovers(mut self, low_hz: f32, high_hz: f32) -> Self {
        let low = sanitize_param(low_hz, 250.0).clamp(40.0, 2_000.0);
        let high = sanitize_param(high_hz, 4000.0).clamp(low + 100.0, 16_000.0);
        self.low_crossover_hz = low;
        self.high_crossover_hz = high;
        self.sync_coeffs();
        self
    }

    fn sync_coeffs(&mut self) {
        let key = (
            self.low_crossover_hz.to_bits(),
            self.high_crossover_hz.to_bits(),
            self.sample_rate.to_bits(),
        );
        if key != self.cached_key {
            self.cached_key = key;
            self.c_lp_low = BiquadCoeffs::compute(
                BiquadKind::Low,
                self.low_crossover_hz,
                FRAC_1_SQRT_2,
                self.sample_rate,
            );
            self.c_hp_low = BiquadCoeffs::compute(
                BiquadKind::High,
                self.low_crossover_hz,
                FRAC_1_SQRT_2,
                self.sample_rate,
            );
            self.c_lp_high = BiquadCoeffs::compute(
                BiquadKind::Low,
                self.high_crossover_hz,
                FRAC_1_SQRT_2,
                self.sample_rate,
            );
            self.c_hp_high = BiquadCoeffs::compute(
                BiquadKind::High,
                self.high_crossover_hz,
                FRAC_1_SQRT_2,
                self.sample_rate,
            );
            self.c_ap_high = BiquadCoeffs::compute(
                BiquadKind::All,
                self.high_crossover_hz,
                FRAC_1_SQRT_2,
                self.sample_rate,
            );
        }
    }
}

impl AudioEffect for AudioEffectEq3Band {
    fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        self.sync_coeffs();
        let x_l = sanitize_sample(in_l);
        let x_r = sanitize_sample(in_r);

        // First LR4 split: Low vs (Mid + High)
        let low_l_raw = self
            .lp_low_2_l
            .process(self.lp_low_1_l.process(x_l, &self.c_lp_low), &self.c_lp_low);
        let low_r_raw = self
            .lp_low_2_r
            .process(self.lp_low_1_r.process(x_r, &self.c_lp_low), &self.c_lp_low);
        let mh_l = self
            .hp_low_2_l
            .process(self.hp_low_1_l.process(x_l, &self.c_hp_low), &self.c_hp_low);
        let mh_r = self
            .hp_low_2_r
            .process(self.hp_low_1_r.process(x_r, &self.c_hp_low), &self.c_hp_low);

        // Phase-align Low band to High crossover allpass so Low + Mid + High sums with flat 0 dB magnitude
        let low_l = self.ap_low_l.process(low_l_raw, &self.c_ap_high);
        let low_r = self.ap_low_r.process(low_r_raw, &self.c_ap_high);

        // Second LR4 split: Mid vs High
        let mid_l = self.lp_high_2_l.process(
            self.lp_high_1_l.process(mh_l, &self.c_lp_high),
            &self.c_lp_high,
        );
        let mid_r = self.lp_high_2_r.process(
            self.lp_high_1_r.process(mh_r, &self.c_lp_high),
            &self.c_lp_high,
        );
        let high_l = self.hp_high_2_l.process(
            self.hp_high_1_l.process(mh_l, &self.c_hp_high),
            &self.c_hp_high,
        );
        let high_r = self.hp_high_2_r.process(
            self.hp_high_1_r.process(mh_r, &self.c_hp_high),
            &self.c_hp_high,
        );

        let g_low = db_to_linear(sanitize_param(self.low_gain_db, 0.0).clamp(-60.0, 24.0));
        let g_mid = db_to_linear(sanitize_param(self.mid_gain_db, 0.0).clamp(-60.0, 24.0));
        let g_high = db_to_linear(sanitize_param(self.high_gain_db, 0.0).clamp(-60.0, 24.0));

        (
            flush_denormal(low_l * g_low + mid_l * g_mid + high_l * g_high),
            flush_denormal(low_r * g_low + mid_r * g_mid + high_r * g_high),
        )
    }

    fn reset(&mut self) {
        self.lp_low_1_l.reset();
        self.lp_low_2_l.reset();
        self.lp_low_1_r.reset();
        self.lp_low_2_r.reset();
        self.hp_low_1_l.reset();
        self.hp_low_2_l.reset();
        self.hp_low_1_r.reset();
        self.hp_low_2_r.reset();
        self.lp_high_1_l.reset();
        self.lp_high_2_l.reset();
        self.lp_high_1_r.reset();
        self.lp_high_2_r.reset();
        self.hp_high_1_l.reset();
        self.hp_high_2_l.reset();
        self.hp_high_1_r.reset();
        self.hp_high_2_r.reset();
        self.ap_low_l.reset();
        self.ap_low_r.reset();
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate =
            sanitize_param(sample_rate, DEFAULT_EFFECT_SAMPLE_RATE).clamp(8_000.0, 192_000.0);
        self.sync_coeffs();
    }
}

// ---------------------------------------------------------------------------
// 3. AudioEffectLimiter (Existing + Hard Brickwall Ceiling Guarantee)
// ---------------------------------------------------------------------------

/// Peak brickwall limiter clamping signal output strictly within `ceiling_db`.
///
/// Mirrors `AudioEffectLimiter` (`servers/audio/effects/audio_effect_limiter.h`).
#[derive(Debug, Clone)]
pub struct AudioEffectLimiter {
    pub ceiling_db: f32,
    envelope: f32,
    release_coeff: f32,
    sample_rate: f32,
    last_gain_reduction_db: f32,
}

impl Default for AudioEffectLimiter {
    fn default() -> Self {
        Self::new(-0.1)
    }
}

impl AudioEffectLimiter {
    /// Construct a peak limiter with ceiling in decibels (e.g. `-0.1`).
    #[must_use]
    pub const fn new(ceiling_db: f32) -> Self {
        Self {
            ceiling_db,
            envelope: 0.0,
            release_coeff: 0.999,
            sample_rate: DEFAULT_EFFECT_SAMPLE_RATE,
            last_gain_reduction_db: 0.0,
        }
    }

    /// Current instantaneous gain reduction applied in dB (0.0 or negative).
    #[must_use]
    pub const fn gain_reduction_db(&self) -> f32 {
        self.last_gain_reduction_db
    }
}

impl AudioEffect for AudioEffectLimiter {
    fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let l = sanitize_sample(in_l);
        let r = sanitize_sample(in_r);
        let max_val = l.abs().max(r.abs());

        // Instantaneous attack prevents first-sample overshoot; smooth exponential release prevents pumping.
        if max_val > self.envelope {
            self.envelope = max_val;
        } else {
            self.envelope = flush_denormal(
                self.release_coeff * self.envelope + (1.0 - self.release_coeff) * max_val,
            );
        }

        let ceiling_lin =
            db_to_linear(sanitize_param(self.ceiling_db, -0.1).clamp(-60.0, 0.0)).max(1e-5);
        let gain = if self.envelope > ceiling_lin && self.envelope > 1e-6 {
            ceiling_lin / self.envelope
        } else {
            1.0
        };
        self.last_gain_reduction_db = linear_to_db(gain).min(0.0);

        let out_l = (l * gain).clamp(-ceiling_lin, ceiling_lin);
        let out_r = (r * gain).clamp(-ceiling_lin, ceiling_lin);
        (flush_denormal(out_l), flush_denormal(out_r))
    }

    fn reset(&mut self) {
        self.envelope = 0.0;
        self.last_gain_reduction_db = 0.0;
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate =
            sanitize_param(sample_rate, DEFAULT_EFFECT_SAMPLE_RATE).clamp(8_000.0, 192_000.0);
        // ~45 ms release time constant
        self.release_coeff = (-1.0 / (0.045 * self.sample_rate)).exp();
    }
}

// ---------------------------------------------------------------------------
// 4. AudioEffectLowPassFilter (Existing + 2-Pole RBJ Biquad Upgrade)
// ---------------------------------------------------------------------------

/// 2-pole resonant Butterworth/RBJ low-pass filter (`-12 dB/octave`).
///
/// Mirrors `AudioEffectLowPassFilter` (`servers/audio/effects/audio_effect_filter.h`).
#[derive(Debug, Clone)]
pub struct AudioEffectLowPassFilter {
    pub cutoff_hz: f32,
    resonance: f32,
    core: StereoBiquadCore,
}

impl Default for AudioEffectLowPassFilter {
    fn default() -> Self {
        Self::new(2000.0)
    }
}

impl AudioEffectLowPassFilter {
    /// Construct a 2-pole low-pass filter with Butterworth `Q = 1/sqrt(2)`.
    #[must_use]
    pub fn new(cutoff_hz: f32) -> Self {
        let q = FRAC_1_SQRT_2;
        Self {
            cutoff_hz,
            resonance: q,
            core: StereoBiquadCore::new(BiquadKind::Low, cutoff_hz, q),
        }
    }

    /// Set filter resonance (`Q` factor in `0.1..=20.0`).
    #[must_use]
    pub fn with_resonance(mut self, q: f32) -> Self {
        self.resonance = sanitize_param(q, FRAC_1_SQRT_2).clamp(0.1, 20.0);
        self.core.sync(self.cutoff_hz, self.resonance);
        self
    }
}

impl AudioEffect for AudioEffectLowPassFilter {
    fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        self.core
            .process(self.cutoff_hz, self.resonance, 1.0, in_l, in_r)
    }

    fn reset(&mut self) {
        self.core.reset();
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.core
            .set_sample_rate(sample_rate, self.cutoff_hz, self.resonance);
    }
}

// ---------------------------------------------------------------------------
// 5. AudioEffectChorus (Existing + Fractional-Delay Quadrature Stereo Chorus)
// ---------------------------------------------------------------------------

/// Modulated fractional-delay stereo chorus effect with quadrature LFOs.
///
/// Mirrors `AudioEffectChorus` (`servers/audio/effects/audio_effect_chorus.h`).
#[derive(Debug, Clone)]
pub struct AudioEffectChorus {
    pub rate_hz: f32,
    pub depth_ms: f32,
    pub wet: f32,
    buffer_l: Vec<f32>,
    buffer_r: Vec<f32>,
    idx: usize,
    phase: f32,
    sample_rate: f32,
}

impl Default for AudioEffectChorus {
    fn default() -> Self {
        Self::new(1.2, 4.0, 0.4)
    }
}

impl AudioEffectChorus {
    /// Construct a stereo chorus effect with LFO `rate_hz`, `depth_ms`, and `wet` mix.
    #[must_use]
    pub fn new(rate_hz: f32, depth_ms: f32, wet: f32) -> Self {
        let max_samples = 4096;
        Self {
            rate_hz,
            depth_ms,
            wet: sanitize_param(wet, 0.4).clamp(0.0, 1.0),
            buffer_l: vec![0.0; max_samples],
            buffer_r: vec![0.0; max_samples],
            idx: 0,
            phase: 0.0,
            sample_rate: DEFAULT_EFFECT_SAMPLE_RATE,
        }
    }
}

impl AudioEffect for AudioEffectChorus {
    fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let l = sanitize_sample(in_l);
        let r = sanitize_sample(in_r);

        let max_len = self.buffer_l.len();
        self.buffer_l[self.idx] = l;
        self.buffer_r[self.idx] = r;

        let rate = sanitize_param(self.rate_hz, 1.2).clamp(0.01, 20.0);
        self.phase += (TAU * rate) / self.sample_rate;
        if self.phase >= TAU {
            self.phase -= TAU;
        }

        let lfo_l = (self.phase.sin() + 1.0) * 0.5;
        let lfo_r = ((self.phase + std::f32::consts::FRAC_PI_2).sin() + 1.0) * 0.5;

        let ms_to_samples = self.sample_rate * 0.001;
        let depth = sanitize_param(self.depth_ms, 4.0).clamp(0.1, 40.0);
        let delay_samples_l =
            (2.0 + depth * ms_to_samples * lfo_l).clamp(1.0, (max_len - 2) as f32);
        let delay_samples_r =
            (2.0 + depth * ms_to_samples * lfo_r).clamp(1.0, (max_len - 2) as f32);

        let delayed_l = read_circular_linear(&self.buffer_l, self.idx, delay_samples_l);
        let delayed_r = read_circular_linear(&self.buffer_r, self.idx, delay_samples_r);

        self.idx = (self.idx + 1) % max_len;

        let wet = sanitize_param(self.wet, 0.4).clamp(0.0, 1.0);
        let out_l = l * (1.0 - wet) + delayed_l * wet;
        let out_r = r * (1.0 - wet) + delayed_r * wet;

        (flush_denormal(out_l), flush_denormal(out_r))
    }

    fn reset(&mut self) {
        self.buffer_l.fill(0.0);
        self.buffer_r.fill(0.0);
        self.idx = 0;
        self.phase = 0.0;
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate =
            sanitize_param(sample_rate, DEFAULT_EFFECT_SAMPLE_RATE).clamp(8_000.0, 192_000.0);
    }
}

// ---------------------------------------------------------------------------
// 6. AudioEffectCompressor (RMS/Peak Envelope + Soft Knee + Sidechain Ducking)
// ---------------------------------------------------------------------------

/// Envelope detection topology for [`AudioEffectCompressor`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CompressorDetectionMode {
    /// Instantaneous stereo peak follower (`max(|L|, |R|)`).
    Peak,
    /// Mean-square RMS energy follower (`sqrt(0.5 * (L^2 + R^2))`).
    #[default]
    Rms,
}

/// Dynamic range compressor with Peak/RMS detection, soft-knee transfer curve,
/// parallel wet/dry mix, makeup gain, and external sidechain ducking hook.
///
/// Mirrors `AudioEffectCompressor` (`servers/audio/effects/audio_effect_compressor.h`).
#[derive(Clone, Debug)]
pub struct AudioEffectCompressor {
    pub threshold_db: f32,
    pub ratio: f32,
    pub gain_db: f32,
    pub attack_us: f32,
    pub release_ms: f32,
    pub mix: f32,
    pub knee_db: f32,
    pub detection_mode: CompressorDetectionMode,
    /// When `true`, envelope detection reads from `feed_sidechain` instead of main input.
    pub sidechain_enabled: bool,
    sample_rate: f32,
    envelope: f32,
    pending_sidechain: Option<(f32, f32)>,
    last_gain_reduction_db: f32,
}

impl Default for AudioEffectCompressor {
    fn default() -> Self {
        Self::new(0.0, 4.0)
    }
}

impl AudioEffectCompressor {
    /// Construct a compressor with `threshold_db` (`-60.0..=0.0`) and `ratio` (`1.0..=48.0`).
    #[must_use]
    pub fn new(threshold_db: f32, ratio: f32) -> Self {
        Self {
            threshold_db: sanitize_param(threshold_db, 0.0).clamp(-60.0, 0.0),
            ratio: sanitize_param(ratio, 4.0).clamp(1.0, 48.0),
            gain_db: 0.0,
            attack_us: 20_000.0, // 20 ms default
            release_ms: 250.0,
            mix: 1.0,
            knee_db: 6.0,
            detection_mode: CompressorDetectionMode::Rms,
            sidechain_enabled: false,
            sample_rate: DEFAULT_EFFECT_SAMPLE_RATE,
            envelope: 0.0,
            pending_sidechain: None,
            last_gain_reduction_db: 0.0,
        }
    }

    /// Builder for soft knee width in dB (`0.0` = hard knee).
    #[must_use]
    pub fn with_knee_db(mut self, knee_db: f32) -> Self {
        self.knee_db = sanitize_param(knee_db, 6.0).clamp(0.0, 30.0);
        self
    }

    /// Builder for attack/release ballistics in milliseconds.
    #[must_use]
    pub fn with_attack_release_ms(mut self, attack_ms: f32, release_ms: f32) -> Self {
        self.attack_us = (sanitize_param(attack_ms, 20.0).clamp(0.02, 500.0)) * 1000.0;
        self.release_ms = sanitize_param(release_ms, 250.0).clamp(1.0, 5000.0);
        self
    }

    /// Builder for makeup gain in dB and parallel mix in `0.0..=1.0`.
    #[must_use]
    pub fn with_makeup_and_mix(mut self, gain_db: f32, mix: f32) -> Self {
        self.gain_db = sanitize_param(gain_db, 0.0).clamp(-24.0, 24.0);
        self.mix = sanitize_param(mix, 1.0).clamp(0.0, 1.0);
        self
    }

    /// Builder enabling external sidechain ducking mode.
    #[must_use]
    pub fn with_sidechain(mut self, enabled: bool) -> Self {
        self.sidechain_enabled = enabled;
        self
    }

    /// Feed a stereo sample pair from a sidechain bus (e.g. Voice ducking Music) prior
    /// to calling [`AudioEffect::process_stereo`].
    #[inline]
    pub fn feed_sidechain(&mut self, sc_l: f32, sc_r: f32) {
        self.pending_sidechain = Some((sanitize_sample(sc_l), sanitize_sample(sc_r)));
    }

    /// Process a main stereo frame while simultaneously reading a sidechain stereo frame.
    pub fn process_stereo_sidechain(
        &mut self,
        in_l: f32,
        in_r: f32,
        sc_l: f32,
        sc_r: f32,
    ) -> (f32, f32) {
        self.sidechain_enabled = true;
        self.feed_sidechain(sc_l, sc_r);
        self.process_stereo(in_l, in_r)
    }

    /// Process a block of main audio ducked by a matching sidechain buffer.
    pub fn process_block_sidechain(&mut self, main: &mut [[f32; 2]], sidechain: &[[f32; 2]]) {
        self.sidechain_enabled = true;
        for (i, frame) in main.iter_mut().enumerate() {
            let sc = sidechain.get(i).copied().unwrap_or([0.0, 0.0]);
            self.feed_sidechain(sc[0], sc[1]);
            let (l, r) = self.process_stereo(frame[0], frame[1]);
            frame[0] = l;
            frame[1] = r;
        }
    }

    /// Evaluate the static soft-knee gain reduction (in positive dB attenuated) for a detector level in dB.
    #[must_use]
    pub fn compute_gain_reduction_db(&self, detector_db: f32) -> f32 {
        let thresh = sanitize_param(self.threshold_db, 0.0).clamp(-80.0, 0.0);
        let ratio = sanitize_param(self.ratio, 4.0).clamp(1.0, 100.0);
        let slope = 1.0 - 1.0 / ratio;
        let knee = sanitize_param(self.knee_db, 6.0).clamp(0.0, 30.0);
        let overshoot = detector_db - thresh;

        if knee <= 1e-4 {
            if overshoot > 0.0 {
                slope * overshoot
            } else {
                0.0
            }
        } else if 2.0 * overshoot < -knee {
            0.0
        } else if 2.0 * overshoot.abs() <= knee {
            let delta = overshoot + 0.5 * knee;
            slope * (delta * delta) / (2.0 * knee)
        } else {
            slope * overshoot
        }
    }

    /// Most recent gain reduction applied in dB (`>= 0.0` means attenuation magnitude).
    #[must_use]
    pub const fn current_gain_reduction_db(&self) -> f32 {
        self.last_gain_reduction_db
    }
}

impl AudioEffect for AudioEffectCompressor {
    fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let l = sanitize_sample(in_l);
        let r = sanitize_sample(in_r);

        let (det_l, det_r) = if self.sidechain_enabled {
            self.pending_sidechain.take().unwrap_or((0.0, 0.0))
        } else {
            (l, r)
        };

        let attack_secs = (sanitize_param(self.attack_us, 20_000.0).clamp(20.0, 500_000.0)) * 1e-6;
        let release_secs = (sanitize_param(self.release_ms, 250.0).clamp(1.0, 5_000.0)) * 1e-3;
        let attack_coeff = (-1.0 / (attack_secs * self.sample_rate)).exp();
        let release_coeff = (-1.0 / (release_secs * self.sample_rate)).exp();

        let detector_level = match self.detection_mode {
            CompressorDetectionMode::Peak => {
                let peak = det_l.abs().max(det_r.abs());
                let coeff = if peak > self.envelope {
                    attack_coeff
                } else {
                    release_coeff
                };
                self.envelope = flush_denormal(coeff * self.envelope + (1.0 - coeff) * peak);
                self.envelope
            }
            CompressorDetectionMode::Rms => {
                let mean_sq = 0.5 * (det_l * det_l + det_r * det_r);
                let coeff = if mean_sq > self.envelope {
                    attack_coeff
                } else {
                    release_coeff
                };
                self.envelope = flush_denormal(coeff * self.envelope + (1.0 - coeff) * mean_sq);
                self.envelope.max(0.0).sqrt()
            }
        };

        let env_db = linear_to_db(detector_level);
        let gr_db = self.compute_gain_reduction_db(env_db);
        self.last_gain_reduction_db = gr_db;

        let makeup_db = sanitize_param(self.gain_db, 0.0).clamp(-24.0, 24.0);
        let wet_gain = db_to_linear(makeup_db - gr_db);
        let mix = sanitize_param(self.mix, 1.0).clamp(0.0, 1.0);

        let comp_l = l * wet_gain;
        let comp_r = r * wet_gain;
        let out_l = l * (1.0 - mix) + comp_l * mix;
        let out_r = r * (1.0 - mix) + comp_r * mix;

        (flush_denormal(out_l), flush_denormal(out_r))
    }

    fn reset(&mut self) {
        self.envelope = 0.0;
        self.pending_sidechain = None;
        self.last_gain_reduction_db = 0.0;
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate =
            sanitize_param(sample_rate, DEFAULT_EFFECT_SAMPLE_RATE).clamp(8_000.0, 192_000.0);
    }
}

// ---------------------------------------------------------------------------
// 7. AudioEffectDelay (Multi-Tap + Stereo Ping-Pong Feedback + Lowpass Damping)
// ---------------------------------------------------------------------------

/// Multi-tap stereo delay with optional ping-pong cross-feedback and feedback low-pass damping.
///
/// Mirrors `AudioEffectDelay` (`servers/audio/effects/audio_effect_delay.h`).
#[derive(Clone, Debug)]
pub struct AudioEffectDelay {
    pub dry: f32,
    pub tap1_active: bool,
    pub tap1_delay_ms: f32,
    pub tap1_level_db: f32,
    pub tap1_pan: f32,
    pub tap2_active: bool,
    pub tap2_delay_ms: f32,
    pub tap2_level_db: f32,
    pub tap2_pan: f32,
    pub feedback_active: bool,
    pub feedback_delay_ms: f32,
    pub feedback_level_db: f32,
    pub feedback_lowpass_hz: f32,
    pub ping_pong: bool,
    sample_rate: f32,
    tap_buf_l: Vec<f32>,
    tap_buf_r: Vec<f32>,
    fb_buf_l: Vec<f32>,
    fb_buf_r: Vec<f32>,
    write_idx: usize,
    fb_lp_l: f32,
    fb_lp_r: f32,
}

impl Default for AudioEffectDelay {
    fn default() -> Self {
        Self::new(1.0, 340.0)
    }
}

impl AudioEffectDelay {
    /// Maximum supported delay duration in milliseconds (2.0 seconds).
    pub const MAX_DELAY_MS: f32 = 2000.0;

    /// Construct a stereo delay effect matching Godot defaults (`dry = 1.0`, `feedback_delay_ms = 340.0`).
    #[must_use]
    pub fn new(dry: f32, feedback_delay_ms: f32) -> Self {
        let cap = 96_000 * 2 + 16; // Supports up to 2s @ 96kHz without reallocation
        Self {
            dry: sanitize_param(dry, 1.0).clamp(0.0, 1.0),
            tap1_active: true,
            tap1_delay_ms: 250.0,
            tap1_level_db: -6.0,
            tap1_pan: 0.2,
            tap2_active: true,
            tap2_delay_ms: 500.0,
            tap2_level_db: -12.0,
            tap2_pan: -0.4,
            feedback_active: false,
            feedback_delay_ms: sanitize_param(feedback_delay_ms, 340.0)
                .clamp(1.0, Self::MAX_DELAY_MS),
            feedback_level_db: -6.0,
            feedback_lowpass_hz: 16_000.0,
            ping_pong: false,
            sample_rate: DEFAULT_EFFECT_SAMPLE_RATE,
            tap_buf_l: vec![0.0; cap],
            tap_buf_r: vec![0.0; cap],
            fb_buf_l: vec![0.0; cap],
            fb_buf_r: vec![0.0; cap],
            write_idx: 0,
            fb_lp_l: 0.0,
            fb_lp_r: 0.0,
        }
    }

    /// Enable stereo ping-pong feedback with explicit delay time and feedback level in dB.
    #[must_use]
    pub fn with_ping_pong(mut self, delay_ms: f32, feedback_db: f32) -> Self {
        self.ping_pong = true;
        self.feedback_active = true;
        self.feedback_delay_ms = sanitize_param(delay_ms, 340.0).clamp(1.0, Self::MAX_DELAY_MS);
        self.feedback_level_db = sanitize_param(feedback_db, -6.0).clamp(-60.0, -0.1);
        self
    }

    #[inline]
    fn pan_gains(pan: f32) -> (f32, f32) {
        let p = sanitize_param(pan, 0.0).clamp(-1.0, 1.0);
        let angle = (p + 1.0) * 0.25 * PI;
        (angle.cos(), angle.sin())
    }
}

impl AudioEffect for AudioEffectDelay {
    fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let l = sanitize_sample(in_l);
        let r = sanitize_sample(in_r);
        let len = self.tap_buf_l.len();
        let ms_to_samples = self.sample_rate * 0.001;
        let max_samples = (len - 2) as f32;

        self.tap_buf_l[self.write_idx] = l;
        self.tap_buf_r[self.write_idx] = r;

        let dry = sanitize_param(self.dry, 1.0).clamp(0.0, 2.0);
        let mut out_l = l * dry;
        let mut out_r = r * dry;

        if self.tap1_active {
            let d1 =
                (sanitize_param(self.tap1_delay_ms, 250.0) * ms_to_samples).clamp(1.0, max_samples);
            let t1_l = read_circular_linear(&self.tap_buf_l, self.write_idx, d1);
            let t1_r = read_circular_linear(&self.tap_buf_r, self.write_idx, d1);
            let g1 = db_to_linear(sanitize_param(self.tap1_level_db, -6.0).clamp(-80.0, 12.0));
            let (pl, pr) = Self::pan_gains(self.tap1_pan);
            let mono1 = 0.5 * (t1_l + t1_r);
            // Preserve stereo width when pan == 0, steer proportionally as |pan| increases
            let pan_mix = self.tap1_pan.abs().clamp(0.0, 1.0);
            let mix_l = t1_l * (1.0 - pan_mix) + mono1 * pl * pan_mix * std::f32::consts::SQRT_2;
            let mix_r = t1_r * (1.0 - pan_mix) + mono1 * pr * pan_mix * std::f32::consts::SQRT_2;
            out_l += mix_l * g1;
            out_r += mix_r * g1;
        }

        if self.tap2_active {
            let d2 =
                (sanitize_param(self.tap2_delay_ms, 500.0) * ms_to_samples).clamp(1.0, max_samples);
            let t2_l = read_circular_linear(&self.tap_buf_l, self.write_idx, d2);
            let t2_r = read_circular_linear(&self.tap_buf_r, self.write_idx, d2);
            let g2 = db_to_linear(sanitize_param(self.tap2_level_db, -12.0).clamp(-80.0, 12.0));
            let (pl, pr) = Self::pan_gains(self.tap2_pan);
            let mono2 = 0.5 * (t2_l + t2_r);
            let pan_mix = self.tap2_pan.abs().clamp(0.0, 1.0);
            let mix_l = t2_l * (1.0 - pan_mix) + mono2 * pl * pan_mix * std::f32::consts::SQRT_2;
            let mix_r = t2_r * (1.0 - pan_mix) + mono2 * pr * pan_mix * std::f32::consts::SQRT_2;
            out_l += mix_l * g2;
            out_r += mix_r * g2;
        }

        if self.feedback_active {
            let d_fb = (sanitize_param(self.feedback_delay_ms, 340.0) * ms_to_samples)
                .clamp(1.0, max_samples);
            let fb_read_l = read_circular_linear(&self.fb_buf_l, self.write_idx, d_fb);
            let fb_read_r = read_circular_linear(&self.fb_buf_r, self.write_idx, d_fb);
            let fb_gain =
                db_to_linear(sanitize_param(self.feedback_level_db, -6.0).clamp(-80.0, -0.05))
                    .min(0.985);

            let lp_fc = sanitize_param(self.feedback_lowpass_hz, 16_000.0)
                .clamp(100.0, self.sample_rate * 0.45);
            let lp_alpha = (1.0 - (-TAU * lp_fc / self.sample_rate).exp()).clamp(0.001, 1.0);
            self.fb_lp_l = flush_denormal(self.fb_lp_l + lp_alpha * (fb_read_l - self.fb_lp_l));
            self.fb_lp_r = flush_denormal(self.fb_lp_r + lp_alpha * (fb_read_r - self.fb_lp_r));

            if self.ping_pong {
                // Mono injection into left delay line, alternating L -> R -> L cross-feedback
                let mono_in = 0.5 * (l + r);
                self.fb_buf_l[self.write_idx] = flush_denormal(mono_in + self.fb_lp_r * fb_gain);
                self.fb_buf_r[self.write_idx] = flush_denormal(self.fb_lp_l * fb_gain);
            } else {
                self.fb_buf_l[self.write_idx] = flush_denormal(l + self.fb_lp_l * fb_gain);
                self.fb_buf_r[self.write_idx] = flush_denormal(r + self.fb_lp_r * fb_gain);
            }

            out_l += fb_read_l * fb_gain;
            out_r += fb_read_r * fb_gain;
        } else {
            self.fb_buf_l[self.write_idx] = 0.0;
            self.fb_buf_r[self.write_idx] = 0.0;
        }

        self.write_idx = (self.write_idx + 1) % len;
        (flush_denormal(out_l), flush_denormal(out_r))
    }

    fn reset(&mut self) {
        self.tap_buf_l.fill(0.0);
        self.tap_buf_r.fill(0.0);
        self.fb_buf_l.fill(0.0);
        self.fb_buf_r.fill(0.0);
        self.write_idx = 0;
        self.fb_lp_l = 0.0;
        self.fb_lp_r = 0.0;
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate =
            sanitize_param(sample_rate, DEFAULT_EFFECT_SAMPLE_RATE).clamp(8_000.0, 192_000.0);
    }
}

// ---------------------------------------------------------------------------
// 8. AudioEffectPitchShift (STFT Phase Vocoder with Hann COLA Reconstruction)
// ---------------------------------------------------------------------------

/// Supported FFT window sizes for [`AudioEffectPitchShift`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum PitchShiftFftSize {
    Fft256 = 256,
    Fft512 = 512,
    #[default]
    Fft1024 = 1024,
    Fft2048 = 2048,
    Fft4096 = 4096,
}

#[derive(Clone, Debug)]
struct PhaseVocoderChannel {
    in_fifo: Vec<f32>,
    out_fifo: Vec<f32>,
    output_accum: Vec<f32>,
    last_phase: Vec<f32>,
    sum_phase: Vec<f32>,
    ana_magn: Vec<f32>,
    ana_freq: Vec<f32>,
    syn_magn: Vec<f32>,
    syn_freq: Vec<f32>,
    peak_src_mag: Vec<f32>,
    rover: usize,
}

impl PhaseVocoderChannel {
    fn new(fft_size: usize, oversampling: usize) -> Self {
        let hop = (fft_size / oversampling).max(1);
        let latency = fft_size - hop;
        let bins = fft_size / 2 + 1;
        Self {
            in_fifo: vec![0.0; fft_size],
            out_fifo: vec![0.0; fft_size],
            output_accum: vec![0.0; fft_size * 2],
            last_phase: vec![0.0; bins],
            sum_phase: vec![0.0; bins],
            ana_magn: vec![0.0; bins],
            ana_freq: vec![0.0; bins],
            syn_magn: vec![0.0; bins],
            syn_freq: vec![0.0; bins],
            peak_src_mag: vec![0.0; bins],
            rover: latency,
        }
    }

    fn reset(&mut self, fft_size: usize, oversampling: usize) {
        let hop = (fft_size / oversampling).max(1);
        self.in_fifo.fill(0.0);
        self.out_fifo.fill(0.0);
        self.output_accum.fill(0.0);
        self.last_phase.fill(0.0);
        self.sum_phase.fill(0.0);
        self.ana_magn.fill(0.0);
        self.ana_freq.fill(0.0);
        self.syn_magn.fill(0.0);
        self.syn_freq.fill(0.0);
        self.peak_src_mag.fill(0.0);
        self.rover = fft_size - hop;
    }

    fn analyze_and_remap_from_spectrum(
        &mut self,
        work: &[(f32, f32)],
        is_right: bool,
        pitch_scale: f32,
        fft_size: usize,
        oversampling: usize,
    ) {
        let bins = fft_size / 2 + 1;
        let expect = TAU / (oversampling as f32);
        let freq_per_bin_inv = (oversampling as f32) / TAU;

        for k in 0..bins {
            let (l_bin, r_bin) = FftPlan::unpack_real_pair(work, k);
            let (re, im) = if is_right { r_bin } else { l_bin };
            let magn = (re * re + im * im).sqrt();
            let phase = crate::fast_atan2_f32(im, re);

            let mut tmp = phase - self.last_phase[k];
            self.last_phase[k] = phase;
            tmp -= (k as f32) * expect;

            let mut qpd = (tmp * (1.0 / PI)) as i32;
            if qpd >= 0 {
                qpd += qpd & 1;
            } else {
                qpd -= qpd & 1;
            }
            tmp -= PI * (qpd as f32);

            let true_bin = (k as f32) + tmp * freq_per_bin_inv;
            self.ana_magn[k] = magn;
            self.ana_freq[k] = true_bin;
        }

        self.syn_magn.fill(0.0);
        self.syn_freq.fill(0.0);
        self.peak_src_mag.fill(0.0);

        for k in 0..bins {
            let idx = ((k as f32) * pitch_scale).round() as usize;
            if idx < bins {
                let m = self.ana_magn[k];
                self.syn_magn[idx] += m;
                if m >= self.peak_src_mag[idx] {
                    self.peak_src_mag[idx] = m;
                    self.syn_freq[idx] = self.ana_freq[k] * pitch_scale;
                }
            }
        }
    }

    fn overlap_add_real(&mut self, work: &[(f32, f32)], is_right: bool, hann: &[f32], hop: usize, cola_norm: f32) {
        let fft_size = hann.len();
        for (accum, (&c, &win)) in self
            .output_accum
            .iter_mut()
            .zip(work.iter().zip(hann.iter()))
        {
            let re = if is_right { c.1 } else { c.0 };
            let synth = re * win * cola_norm;
            *accum = flush_denormal(*accum + synth);
        }
        self.out_fifo[..hop].copy_from_slice(&self.output_accum[..hop]);
        self.output_accum.copy_within(hop..fft_size + hop, 0);
        self.output_accum[fft_size..].fill(0.0);
        self.in_fifo.copy_within(hop..fft_size, 0);
    }
}

/// Real-time STFT phase-vocoder pitch shifter preserving duration while scaling pitch.
///
/// Mirrors `AudioEffectPitchShift` (`servers/audio/effects/audio_effect_pitch_shift.h`).
#[derive(Clone, Debug)]
pub struct AudioEffectPitchShift {
    pub pitch_scale: f32,
    fft_size: PitchShiftFftSize,
    oversampling: usize,
    hann: Vec<f32>,
    plan: FftPlan,
    fft_work: Vec<(f32, f32)>,
    ch_l: PhaseVocoderChannel,
    ch_r: PhaseVocoderChannel,
}

impl Default for AudioEffectPitchShift {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl AudioEffectPitchShift {
    /// Construct a phase-vocoder pitch shifter (`1.0` = unity, `2.0` = +1 octave, `0.5` = -1 octave).
    #[must_use]
    pub fn new(pitch_scale: f32) -> Self {
        Self::with_config(pitch_scale, PitchShiftFftSize::Fft1024, 4)
    }

    /// Construct with explicit FFT window size and oversampling factor (`4` or `8`).
    #[must_use]
    pub fn with_config(pitch_scale: f32, fft_size: PitchShiftFftSize, oversampling: usize) -> Self {
        let n = fft_size as usize;
        let osamp = if oversampling >= 8 { 8 } else { 4 };
        let hann = hann_window(n);
        Self {
            pitch_scale: sanitize_param(pitch_scale, 1.0).clamp(0.25, 4.0),
            fft_size,
            oversampling: osamp,
            hann,
            plan: FftPlan::new(n),
            fft_work: vec![(0.0, 0.0); n],
            ch_l: PhaseVocoderChannel::new(n, osamp),
            ch_r: PhaseVocoderChannel::new(n, osamp),
        }
    }

    /// Configured FFT window size in samples.
    #[must_use]
    pub const fn fft_size(&self) -> usize {
        self.fft_size as usize
    }

    /// Processing latency in samples (`fft_size - fft_size / oversampling`).
    #[must_use]
    pub const fn latency_samples(&self) -> usize {
        let n = self.fft_size as usize;
        n - n / self.oversampling
    }
}

impl AudioEffect for AudioEffectPitchShift {
    fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let l = sanitize_sample(in_l);
        let r = sanitize_sample(in_r);
        let scale = sanitize_param(self.pitch_scale, 1.0).clamp(0.25, 4.0);
        let fft_size = self.hann.len();
        let hop = (fft_size / self.oversampling).max(1);
        let latency = fft_size - hop;

        let rover = self.ch_l.rover;
        self.ch_l.in_fifo[rover] = l;
        self.ch_r.in_fifo[rover] = r;
        let out_l = flush_denormal(self.ch_l.out_fifo[rover - latency]);
        let out_r = flush_denormal(self.ch_r.out_fifo[rover - latency]);
        let next_rover = rover + 1;

        if next_rover >= fft_size {
            self.ch_l.rover = latency;
            self.ch_r.rover = latency;

            // Joint real-pair forward FFT: pack L in real, R in imag (2x fewer FFTs).
            for i in 0..fft_size {
                let w = self.hann[i];
                self.fft_work[i] = (self.ch_l.in_fifo[i] * w, self.ch_r.in_fifo[i] * w);
            }
            self.plan.execute(&mut self.fft_work, false);

            self.ch_l.analyze_and_remap_from_spectrum(
                &self.fft_work,
                false,
                scale,
                fft_size,
                self.oversampling,
            );
            self.ch_r.analyze_and_remap_from_spectrum(
                &self.fft_work,
                true,
                scale,
                fft_size,
                self.oversampling,
            );

            // Joint Hermitian inverse spectrum: Z = L + i*R.
            let bins = fft_size / 2 + 1;
            let expect = TAU / (self.oversampling as f32);
            for k in 0..bins {
                let dl = self.ch_l.syn_freq[k] * expect;
                self.ch_l.sum_phase[k] = wrap_tau_fast(self.ch_l.sum_phase[k] + dl);
                let ml = self.ch_l.syn_magn[k];
                let (lr, li) = if ml != 0.0 {
                    let (sl, cl) = crate::fast_sin_cos_tau(self.ch_l.sum_phase[k]);
                    (ml * cl, ml * sl)
                } else {
                    (0.0, 0.0)
                };

                let dr = self.ch_r.syn_freq[k] * expect;
                self.ch_r.sum_phase[k] = wrap_tau_fast(self.ch_r.sum_phase[k] + dr);
                let mr = self.ch_r.syn_magn[k];
                let (rr, ri) = if mr != 0.0 {
                    let (sr, cr) = crate::fast_sin_cos_tau(self.ch_r.sum_phase[k]);
                    (mr * cr, mr * sr)
                } else {
                    (0.0, 0.0)
                };

                if k == 0 || k == fft_size / 2 {
                    self.fft_work[k] = (lr, rr);
                } else {
                    self.fft_work[k] = (lr - ri, li + rr);
                    self.fft_work[fft_size - k] = (lr + ri, rr - li);
                }
            }
            self.plan.execute(&mut self.fft_work, true);

            let cola_norm = 1.0 / ((self.oversampling as f32) * 0.375);
            self.ch_l
                .overlap_add_real(&self.fft_work, false, &self.hann, hop, cola_norm);
            self.ch_r
                .overlap_add_real(&self.fft_work, true, &self.hann, hop, cola_norm);
        } else {
            self.ch_l.rover = next_rover;
            self.ch_r.rover = next_rover;
        }

        (out_l, out_r)
    }

    fn reset(&mut self) {
        let n = self.fft_size as usize;
        self.fft_work.fill((0.0, 0.0));
        self.ch_l.reset(n, self.oversampling);
        self.ch_r.reset(n, self.oversampling);
    }
}

// ---------------------------------------------------------------------------
// 9. AudioEffectPhaser (6-Stage All-Pass Notch Cascade + LFO)
// ---------------------------------------------------------------------------

/// Multi-stage first-order all-pass notch cascade phaser swept by a logarithmic LFO.
///
/// Mirrors `AudioEffectPhaser` (`servers/audio/effects/audio_effect_phaser.h`).
#[derive(Clone, Debug)]
pub struct AudioEffectPhaser {
    pub range_min_hz: f32,
    pub range_max_hz: f32,
    pub rate_hz: f32,
    pub feedback: f32,
    pub depth: f32,
    stages: usize,
    sample_rate: f32,
    lfo_phase: f32,
    ap_state_l: Vec<f32>,
    ap_state_r: Vec<f32>,
    fb_l: f32,
    fb_r: f32,
}

impl Default for AudioEffectPhaser {
    fn default() -> Self {
        Self::new(440.0, 1600.0, 0.5, 0.7, 1.0)
    }
}

impl AudioEffectPhaser {
    /// Construct a 6-stage stereo phaser with sweep range, LFO rate, feedback, and depth.
    #[must_use]
    pub fn new(
        range_min_hz: f32,
        range_max_hz: f32,
        rate_hz: f32,
        feedback: f32,
        depth: f32,
    ) -> Self {
        let stages = 6usize;
        Self {
            range_min_hz: sanitize_param(range_min_hz, 440.0).clamp(20.0, 18_000.0),
            range_max_hz: sanitize_param(range_max_hz, 1600.0).clamp(40.0, 20_000.0),
            rate_hz: sanitize_param(rate_hz, 0.5).clamp(0.01, 20.0),
            feedback: sanitize_param(feedback, 0.7).clamp(-0.95, 0.95),
            depth: sanitize_param(depth, 1.0).clamp(0.0, 4.0),
            stages,
            sample_rate: DEFAULT_EFFECT_SAMPLE_RATE,
            lfo_phase: 0.0,
            ap_state_l: vec![0.0; stages],
            ap_state_r: vec![0.0; stages],
            fb_l: 0.0,
            fb_r: 0.0,
        }
    }

    /// Configure the number of cascaded 1st-order all-pass stages (`2..=12`, even recommended).
    #[must_use]
    pub fn with_stages(mut self, stages: usize) -> Self {
        let s = stages.clamp(2, 12);
        self.stages = s;
        self.ap_state_l.resize(s, 0.0);
        self.ap_state_r.resize(s, 0.0);
        self.reset();
        self
    }

    #[inline]
    fn compute_allpass_coeff(freq_hz: f32, sample_rate: f32) -> f32 {
        let wc = (PI * freq_hz.clamp(20.0, sample_rate * 0.45) / sample_rate).tan();
        (1.0 - wc) / (1.0 + wc)
    }

    /// Current instantaneous LFO center frequency in Hz.
    #[must_use]
    pub fn current_lfo_hz(&self) -> f32 {
        let f_min = sanitize_param(self.range_min_hz, 440.0).clamp(20.0, 18_000.0);
        let f_max = sanitize_param(self.range_max_hz, 1600.0)
            .max(f_min + 1.0)
            .min(20_000.0);
        let t = 0.5 * (self.lfo_phase.sin() + 1.0);
        f_min * (f_max / f_min).powf(t)
    }
}

impl AudioEffect for AudioEffectPhaser {
    fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let l = sanitize_sample(in_l);
        let r = sanitize_sample(in_r);

        let rate = sanitize_param(self.rate_hz, 0.5).clamp(0.01, 20.0);
        self.lfo_phase = (self.lfo_phase + TAU * rate / self.sample_rate) % TAU;

        let f_min = sanitize_param(self.range_min_hz, 440.0).clamp(20.0, 18_000.0);
        let f_max = sanitize_param(self.range_max_hz, 1600.0)
            .max(f_min + 1.0)
            .min(self.sample_rate * 0.45);
        let depth = sanitize_param(self.depth, 1.0).clamp(0.0, 4.0);
        let fb = sanitize_param(self.feedback, 0.7).clamp(-0.95, 0.95);

        let mod_l = (0.5 * (self.lfo_phase.sin() + 1.0) * depth).clamp(0.0, 1.0);
        let mod_r = (0.5 * ((self.lfo_phase + std::f32::consts::FRAC_PI_2).sin() + 1.0) * depth)
            .clamp(0.0, 1.0);
        let freq_l = f_min * (f_max / f_min).powf(mod_l);
        let freq_r = f_min * (f_max / f_min).powf(mod_r);

        let coeff_l = Self::compute_allpass_coeff(freq_l, self.sample_rate);
        let coeff_r = Self::compute_allpass_coeff(freq_r, self.sample_rate);

        let mut ap_l = l + self.fb_l * fb;
        let mut ap_r = r + self.fb_r * fb;

        for st in &mut self.ap_state_l {
            let y = -coeff_l * ap_l + *st;
            *st = flush_denormal(ap_l + coeff_l * y);
            ap_l = y;
        }
        for st in &mut self.ap_state_r {
            let y = -coeff_r * ap_r + *st;
            *st = flush_denormal(ap_r + coeff_r * y);
            ap_r = y;
        }

        // Soft saturation prevents runaway resonance near extreme feedback values
        self.fb_l = flush_denormal(ap_l.clamp(-4.0, 4.0));
        self.fb_r = flush_denormal(ap_r.clamp(-4.0, 4.0));

        let out_l = 0.5 * (l + ap_l);
        let out_r = 0.5 * (r + ap_r);
        (flush_denormal(out_l), flush_denormal(out_r))
    }

    fn reset(&mut self) {
        self.lfo_phase = 0.0;
        self.ap_state_l.fill(0.0);
        self.ap_state_r.fill(0.0);
        self.fb_l = 0.0;
        self.fb_r = 0.0;
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate =
            sanitize_param(sample_rate, DEFAULT_EFFECT_SAMPLE_RATE).clamp(8_000.0, 192_000.0);
    }
}

// ---------------------------------------------------------------------------
// 10. AudioEffectBandPassFilter
// ---------------------------------------------------------------------------

/// 2-pole constant-peak-gain resonant band-pass filter (`AudioEffectBandPassFilter`).
///
/// Mirrors `AudioEffectBandPassFilter` (`servers/audio/effects/audio_effect_filter.h`).
#[derive(Clone, Debug)]
pub struct AudioEffectBandPassFilter {
    pub cutoff_hz: f32,
    pub resonance: f32,
    pub gain: f32,
    core: StereoBiquadCore,
}

impl Default for AudioEffectBandPassFilter {
    fn default() -> Self {
        Self::new(1000.0, FRAC_1_SQRT_2)
    }
}

impl AudioEffectBandPassFilter {
    /// Construct a band-pass filter centered at `cutoff_hz` with quality factor `resonance`.
    #[must_use]
    pub fn new(cutoff_hz: f32, resonance: f32) -> Self {
        let q = sanitize_param(resonance, FRAC_1_SQRT_2).clamp(0.1, 30.0);
        let fc = sanitize_param(cutoff_hz, 1000.0).clamp(20.0, 20_000.0);
        Self {
            cutoff_hz: fc,
            resonance: q,
            gain: 1.0,
            core: StereoBiquadCore::new(BiquadKind::Band, fc, q),
        }
    }
}

impl AudioEffect for AudioEffectBandPassFilter {
    fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        self.core
            .process(self.cutoff_hz, self.resonance, self.gain, in_l, in_r)
    }

    fn reset(&mut self) {
        self.core.reset();
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.core
            .set_sample_rate(sample_rate, self.cutoff_hz, self.resonance);
    }
}

// ---------------------------------------------------------------------------
// 11. AudioEffectHighPassFilter
// ---------------------------------------------------------------------------

/// 2-pole resonant Butterworth/RBJ high-pass filter (`-12 dB/octave`).
///
/// Mirrors `AudioEffectHighPassFilter` (`servers/audio/effects/audio_effect_filter.h`).
#[derive(Clone, Debug)]
pub struct AudioEffectHighPassFilter {
    pub cutoff_hz: f32,
    pub resonance: f32,
    pub gain: f32,
    core: StereoBiquadCore,
}

impl Default for AudioEffectHighPassFilter {
    fn default() -> Self {
        Self::new(500.0)
    }
}

impl AudioEffectHighPassFilter {
    /// Construct a 2-pole high-pass filter at `cutoff_hz` with Butterworth `Q = 1/sqrt(2)`.
    #[must_use]
    pub fn new(cutoff_hz: f32) -> Self {
        let q = FRAC_1_SQRT_2;
        let fc = sanitize_param(cutoff_hz, 500.0).clamp(10.0, 20_000.0);
        Self {
            cutoff_hz: fc,
            resonance: q,
            gain: 1.0,
            core: StereoBiquadCore::new(BiquadKind::High, fc, q),
        }
    }

    /// Set resonance (`Q` factor in `0.1..=20.0`).
    #[must_use]
    pub fn with_resonance(mut self, q: f32) -> Self {
        self.resonance = sanitize_param(q, FRAC_1_SQRT_2).clamp(0.1, 20.0);
        self.core.sync(self.cutoff_hz, self.resonance);
        self
    }
}

impl AudioEffect for AudioEffectHighPassFilter {
    fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        self.core
            .process(self.cutoff_hz, self.resonance, self.gain, in_l, in_r)
    }

    fn reset(&mut self) {
        self.core.reset();
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.core
            .set_sample_rate(sample_rate, self.cutoff_hz, self.resonance);
    }
}

// ---------------------------------------------------------------------------
// 12. AudioEffectAmplify
// ---------------------------------------------------------------------------

/// Bus gain amplification/attenuation processor in decibels.
///
/// Mirrors `AudioEffectAmplify` (`servers/audio/effects/audio_effect_amplify.h`).
#[derive(Clone, Copy, Debug)]
pub struct AudioEffectAmplify {
    pub volume_db: f32,
}

impl Default for AudioEffectAmplify {
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl AudioEffectAmplify {
    /// Construct an amplify processor with initial gain in decibels (`-80.0..=24.0`).
    #[must_use]
    pub const fn new(volume_db: f32) -> Self {
        Self { volume_db }
    }
}

impl AudioEffect for AudioEffectAmplify {
    fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let l = sanitize_sample(in_l);
        let r = sanitize_sample(in_r);
        let gain = db_to_linear(sanitize_param(self.volume_db, 0.0).clamp(-80.0, 24.0));
        (flush_denormal(l * gain), flush_denormal(r * gain))
    }

    fn reset(&mut self) {}
}

// ---------------------------------------------------------------------------
// 13. AudioEffectStereoEnhance (Mid-Side Width + Haas Delay + Surround)
// ---------------------------------------------------------------------------

/// Mid-Side stereo width, Haas micro-delay, and surround cross-diffuser processor.
///
/// Mirrors `AudioEffectStereoEnhance` (`servers/audio/effects/audio_effect_stereo_enhance.h`).
#[derive(Clone, Debug)]
pub struct AudioEffectStereoEnhance {
    /// Stereo width multiplier via Mid-Side (`0.0` = mono, `1.0` = unity, `> 1.0` = widened).
    pub pan_pullout: f32,
    /// Haas right-channel micro-delay in milliseconds (`0.0..=50.0`).
    pub time_pullout_ms: f32,
    /// Haas surround cross-feed strength (`0.0..=1.0`).
    pub surround: f32,
    sample_rate: f32,
    delay_buf: Vec<f32>,
    write_idx: usize,
}

impl Default for AudioEffectStereoEnhance {
    fn default() -> Self {
        Self::new(1.0, 0.0, 0.0)
    }
}

impl AudioEffectStereoEnhance {
    /// Construct a stereo enhance processor with `pan_pullout`, `time_pullout_ms`, and `surround`.
    #[must_use]
    pub fn new(pan_pullout: f32, time_pullout_ms: f32, surround: f32) -> Self {
        Self {
            pan_pullout: sanitize_param(pan_pullout, 1.0).clamp(0.0, 4.0),
            time_pullout_ms: sanitize_param(time_pullout_ms, 0.0).clamp(0.0, 50.0),
            surround: sanitize_param(surround, 0.0).clamp(0.0, 1.0),
            sample_rate: DEFAULT_EFFECT_SAMPLE_RATE,
            delay_buf: vec![0.0; 16_384],
            write_idx: 0,
        }
    }
}

impl AudioEffect for AudioEffectStereoEnhance {
    fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let l = sanitize_sample(in_l);
        let r = sanitize_sample(in_r);

        // Mid-Side width scaling
        let width = sanitize_param(self.pan_pullout, 1.0).clamp(0.0, 4.0);
        let mid = 0.5 * (l + r);
        let side = 0.5 * (l - r) * width;
        let ms_l = mid + side;
        let mut ms_r = mid - side;

        // Haas micro-delay on right channel + optional surround anti-phase reflection
        self.delay_buf[self.write_idx] = ms_r;
        let delay_ms = sanitize_param(self.time_pullout_ms, 0.0).clamp(0.0, 50.0);
        let delay_samples =
            (delay_ms * 0.001 * self.sample_rate).clamp(0.0, (self.delay_buf.len() - 2) as f32);

        let surround = sanitize_param(self.surround, 0.0).clamp(0.0, 1.0);
        let mut out_l = ms_l;
        if delay_samples >= 0.5 {
            let delayed_r = read_circular_linear(&self.delay_buf, self.write_idx, delay_samples);
            ms_r = delayed_r;
            if surround > 0.0 {
                let s_mix = surround * 0.35;
                out_l -= delayed_r * s_mix;
                ms_r += ms_l * s_mix;
            }
        }

        self.write_idx = (self.write_idx + 1) % self.delay_buf.len();
        (flush_denormal(out_l), flush_denormal(ms_r))
    }

    fn reset(&mut self) {
        self.delay_buf.fill(0.0);
        self.write_idx = 0;
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate =
            sanitize_param(sample_rate, DEFAULT_EFFECT_SAMPLE_RATE).clamp(8_000.0, 192_000.0);
    }
}

// ---------------------------------------------------------------------------
// 14. AudioEffectSpectrumAnalyzer (Real-Time FFT Magnitude Bands)
// ---------------------------------------------------------------------------

/// Supported FFT resolutions for [`AudioEffectSpectrumAnalyzer`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum SpectrumFftSize {
    Fft256 = 256,
    Fft512 = 512,
    #[default]
    Fft1024 = 1024,
    Fft2048 = 2048,
    Fft4096 = 4096,
}

/// Aggregation mode across FFT bins inside a frequency range.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum SpectrumMagnitudeMode {
    Average,
    #[default]
    Max,
}

/// Pre-allocated upper bound for `AudioEffectSpectrumAnalyzer::band_scratch`
/// covering every unique bin of [`SpectrumFftSize::Fft4096`] (`4096 / 2 + 1`).
const MAX_SPECTRUM_BAND_SCRATCH: usize = SpectrumFftSize::Fft4096 as usize / 2 + 1;

/// Pass-through bus analyzer computing real-time Hann-windowed radix-2 FFT
/// magnitude spectra for left and right channels.
///
/// Mirrors `AudioEffectSpectrumAnalyzer` (`servers/audio/effects/audio_effect_spectrum_analyzer.h`).
#[derive(Clone, Debug)]
pub struct AudioEffectSpectrumAnalyzer {
    pub fft_size: SpectrumFftSize,
    pub buffer_length_secs: f32,
    pub tap_back_pos: f32,
    sample_rate: f32,
    ring_l: Vec<f32>,
    ring_r: Vec<f32>,
    write_idx: usize,
    samples_since_fft: usize,
    total_samples: u64,
    hann: Vec<f32>,
    plan: FftPlan,
    work_l: Vec<(f32, f32)>,
    magnitudes_l: Vec<f32>,
    magnitudes_r: Vec<f32>,
    band_scratch: Vec<[f32; 2]>,
}

impl Default for AudioEffectSpectrumAnalyzer {
    fn default() -> Self {
        Self::new(SpectrumFftSize::Fft1024)
    }
}

impl AudioEffectSpectrumAnalyzer {
    /// Construct a real-time FFT spectrum analyzer with the chosen [`SpectrumFftSize`].
    #[must_use]
    pub fn new(fft_size: SpectrumFftSize) -> Self {
        let n = fft_size as usize;
        let bins = n / 2 + 1;
        let hann = hann_window(n);
        let ring_cap = n.max(8192);
        Self {
            fft_size,
            buffer_length_secs: 2.0,
            tap_back_pos: 0.01,
            sample_rate: DEFAULT_EFFECT_SAMPLE_RATE,
            ring_l: vec![0.0; ring_cap],
            ring_r: vec![0.0; ring_cap],
            write_idx: 0,
            samples_since_fft: 0,
            total_samples: 0,
            hann,
            plan: FftPlan::new(n),
            work_l: vec![(0.0, 0.0); n],
            magnitudes_l: vec![0.0; bins],
            magnitudes_r: vec![0.0; bins],
            band_scratch: vec![[0.0, 0.0]; bins.max(MAX_SPECTRUM_BAND_SCRATCH)],
        }
    }

    /// Configured audio sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Compute the FFT magnitude spectrum immediately from the latest `fft_size` ring samples.
    pub fn compute_fft_now(&mut self) {
        let n = self.fft_size as usize;
        let ring_len = self.ring_l.len();
        let start = (self.write_idx + ring_len - n) % ring_len;

        // Joint real-pair FFT: pack L in real, R in imag (2x fewer FFTs).
        for i in 0..n {
            let idx = if start + i < ring_len {
                start + i
            } else {
                start + i - ring_len
            };
            let w = self.hann[i];
            self.work_l[i] = (self.ring_l[idx] * w, self.ring_r[idx] * w);
        }

        self.plan.execute(&mut self.work_l, false);

        // Coherent Hann window gain is N/2; single-sided sine split gives N/4 -> scale by 4/N.
        let scale = 4.0 / (n as f32);
        let bins = n / 2 + 1;
        for k in 0..bins {
            let (l_bin, r_bin) = FftPlan::unpack_real_pair(&self.work_l, k);
            let ml = (l_bin.0 * l_bin.0 + l_bin.1 * l_bin.1).sqrt() * scale;
            let mr = (r_bin.0 * r_bin.0 + r_bin.1 * r_bin.1).sqrt() * scale;
            let norm = if k == 0 || k == n / 2 { 0.5 } else { 1.0 };
            self.magnitudes_l[k] = ml * norm;
            self.magnitudes_r[k] = mr * norm;
        }
        self.samples_since_fft = 0;
    }

    /// Query linear stereo magnitude `[left, right]` across `[from_hz, to_hz]`.
    pub fn get_magnitude_for_frequency_range(
        &mut self,
        from_hz: f32,
        to_hz: f32,
        mode: SpectrumMagnitudeMode,
    ) -> [f32; 2] {
        if self.samples_since_fft > 0 {
            self.compute_fft_now();
        }
        let n = self.fft_size as usize;
        let bins = self.magnitudes_l.len();
        let bin_hz = self.sample_rate / (n as f32);
        let f_lo = sanitize_param(from_hz, 0.0).max(0.0);
        let f_hi = sanitize_param(to_hz, self.sample_rate * 0.5).max(f_lo);

        let b_lo = ((f_lo / bin_hz).floor() as usize).min(bins - 1);
        let b_hi = ((f_hi / bin_hz).ceil() as usize).min(bins - 1).max(b_lo);

        let mut acc_l = 0.0_f32;
        let mut acc_r = 0.0_f32;
        let mut count = 0usize;
        for k in b_lo..=b_hi {
            let ml = self.magnitudes_l[k];
            let mr = self.magnitudes_r[k];
            match mode {
                SpectrumMagnitudeMode::Max => {
                    acc_l = acc_l.max(ml);
                    acc_r = acc_r.max(mr);
                }
                SpectrumMagnitudeMode::Average => {
                    acc_l += ml;
                    acc_r += mr;
                    count += 1;
                }
            }
        }
        if mode == SpectrumMagnitudeMode::Average && count > 0 {
            acc_l /= count as f32;
            acc_r /= count as f32;
        }
        [acc_l, acc_r]
    }

    /// Query decibel stereo magnitude `[left_db, right_db]` across `[from_hz, to_hz]`.
    pub fn get_magnitude_db_for_frequency_range(
        &mut self,
        from_hz: f32,
        to_hz: f32,
        mode: SpectrumMagnitudeMode,
    ) -> [f32; 2] {
        let [ml, mr] = self.get_magnitude_for_frequency_range(from_hz, to_hz, mode);
        [linear_to_db(ml), linear_to_db(mr)]
    }

    /// Fill caller-provided `out` slice with logarithmically spaced frequency bands (`20 Hz..20 kHz`)
    /// with zero heap allocations.
    pub fn fill_band_magnitudes(&mut self, mode: SpectrumMagnitudeMode, out: &mut [[f32; 2]]) {
        if out.is_empty() {
            return;
        }
        let f_min = 20.0_f32;
        let f_max = (self.sample_rate * 0.45).min(20_000.0).max(f_min * 2.0);
        let ratio = (f_max / f_min).powf(1.0 / (out.len() as f32));
        let mut lo = f_min;
        for slot in out.iter_mut() {
            let hi = lo * ratio;
            *slot = self.get_magnitude_for_frequency_range(lo, hi, mode);
            lo = hi;
        }
    }

    /// Borrow `band_count` logarithmically spaced frequency bands backed by a
    /// pre-allocated internal scratch buffer (zero heap allocations; clamped to
    /// `2049` bands, matching `Fft4096` bin resolution). Callers needing more
    /// bands should use [`Self::fill_band_magnitudes`] or [`Self::band_magnitudes`].
    pub fn band_magnitudes_slice(
        &mut self,
        band_count: usize,
        mode: SpectrumMagnitudeMode,
    ) -> &[[f32; 2]] {
        let count = band_count.max(1).min(self.band_scratch.len());
        let mut scratch = std::mem::take(&mut self.band_scratch);
        self.fill_band_magnitudes(mode, &mut scratch[..count]);
        self.band_scratch = scratch;
        &self.band_scratch[..count]
    }

    /// Compute `band_count` logarithmically spaced frequency bands from `20 Hz` to `20 kHz`.
    pub fn band_magnitudes(
        &mut self,
        band_count: usize,
        mode: SpectrumMagnitudeMode,
    ) -> Vec<[f32; 2]> {
        let mut out = vec![[0.0, 0.0]; band_count.max(1)];
        self.fill_band_magnitudes(mode, &mut out);
        out
    }
}

impl AudioEffect for AudioEffectSpectrumAnalyzer {
    fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let l = sanitize_sample(in_l);
        let r = sanitize_sample(in_r);

        self.ring_l[self.write_idx] = l;
        self.ring_r[self.write_idx] = r;
        self.write_idx = (self.write_idx + 1) % self.ring_l.len();
        self.samples_since_fft += 1;
        self.total_samples += 1;

        let hop = (self.fft_size as usize) / 2;
        if self.samples_since_fft >= hop {
            self.compute_fft_now();
        }

        (l, r)
    }

    fn reset(&mut self) {
        self.ring_l.fill(0.0);
        self.ring_r.fill(0.0);
        self.magnitudes_l.fill(0.0);
        self.magnitudes_r.fill(0.0);
        self.write_idx = 0;
        self.samples_since_fft = 0;
        self.total_samples = 0;
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate =
            sanitize_param(sample_rate, DEFAULT_EFFECT_SAMPLE_RATE).clamp(8_000.0, 192_000.0);
    }
}

// ---------------------------------------------------------------------------
// 15. AudioEffectCapture (Lock-Free Atomic SPSC Ring Buffer Capture)
// ---------------------------------------------------------------------------

/// Pass-through bus capture effect recording stereo frames into a lock-free
/// atomic SPSC [`AudioRingBuffer`] for thread-safe game-thread consumption.
///
/// Mirrors `AudioEffectCapture` (`servers/audio/effects/audio_effect_capture.h`).
#[derive(Clone, Debug)]
pub struct AudioEffectCapture {
    pub buffer_length_secs: f32,
    sample_rate: f32,
    ring: Arc<AudioRingBuffer>,
    pushed_frames: Arc<AtomicU64>,
    discarded_frames: Arc<AtomicU64>,
}

impl Default for AudioEffectCapture {
    fn default() -> Self {
        Self::new(0.1, DEFAULT_EFFECT_SAMPLE_RATE)
    }
}

impl AudioEffectCapture {
    /// Construct a lock-free stereo capture ring buffer sized for `buffer_length_secs`.
    #[must_use]
    pub fn new(buffer_length_secs: f32, sample_rate: f32) -> Self {
        let sr = sanitize_param(sample_rate, DEFAULT_EFFECT_SAMPLE_RATE).clamp(8_000.0, 192_000.0);
        let secs = sanitize_param(buffer_length_secs, 0.1).clamp(0.005, 10.0);
        let cap = ((secs * sr).round() as usize).max(64);
        Self {
            buffer_length_secs: secs,
            sample_rate: sr,
            ring: Arc::new(AudioRingBuffer::new(cap)),
            pushed_frames: Arc::new(AtomicU64::new(0)),
            discarded_frames: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Number of captured stereo frames currently waiting to be read.
    #[must_use]
    pub fn get_frames_available(&self) -> usize {
        self.ring.available_read()
    }

    /// Returns `true` if at least `frames` stereo samples can be read immediately.
    #[must_use]
    pub fn can_get_buffer(&self, frames: usize) -> bool {
        self.ring.available_read() >= frames
    }

    /// Pop up to `frames` captured stereo frames from the lock-free ring buffer.
    #[must_use]
    pub fn get_buffer(&self, frames: usize) -> Vec<[f32; 2]> {
        let count = frames.min(self.ring.available_read());
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            if let Some(s) = self.ring.pop() {
                out.push(s);
            } else {
                break;
            }
        }
        out
    }

    /// Discard all buffered frames.
    pub fn clear_buffer(&self) {
        self.ring.clear();
    }

    /// Total frames successfully pushed into the capture ring buffer.
    #[must_use]
    pub fn get_pushed_frames(&self) -> u64 {
        self.pushed_frames.load(Ordering::Relaxed)
    }

    /// Total frames dropped due to ring buffer overflow.
    #[must_use]
    pub fn get_discarded_frames(&self) -> u64 {
        self.discarded_frames.load(Ordering::Relaxed)
    }

    /// Capacity of the internal ring buffer in stereo frames.
    #[must_use]
    pub fn get_buffer_length_frames(&self) -> usize {
        self.ring.capacity()
    }

    /// Shared handle to the lock-free atomic ring buffer for cross-thread consumer reading.
    #[must_use]
    pub fn ring_buffer(&self) -> Arc<AudioRingBuffer> {
        Arc::clone(&self.ring)
    }
}

impl AudioEffect for AudioEffectCapture {
    fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let l = sanitize_sample(in_l);
        let r = sanitize_sample(in_r);
        if self.ring.push([l, r]) {
            self.pushed_frames.fetch_add(1, Ordering::Relaxed);
        } else {
            self.discarded_frames.fetch_add(1, Ordering::Relaxed);
        }
        (l, r)
    }

    fn reset(&mut self) {
        self.ring.clear();
        self.pushed_frames.store(0, Ordering::Relaxed);
        self.discarded_frames.store(0, Ordering::Relaxed);
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate =
            sanitize_param(sample_rate, DEFAULT_EFFECT_SAMPLE_RATE).clamp(8_000.0, 192_000.0);
    }
}

// ---------------------------------------------------------------------------
// Deterministic DSP Frequency-Response, Energy/Headroom & Stability Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_rms(
        effect: &mut dyn AudioEffect,
        freq_hz: f32,
        sample_rate: f32,
        total_samples: usize,
    ) -> f32 {
        effect.set_sample_rate(sample_rate);
        effect.reset();
        let warmup = total_samples / 2;
        let mut sum_sq = 0.0_f64;
        let mut count = 0usize;
        for i in 0..total_samples {
            let x = (TAU * freq_hz * (i as f32) / sample_rate).sin();
            let (l, r) = effect.process_stereo(x, x);
            assert!(l.is_finite() && r.is_finite());
            if i >= warmup {
                sum_sq += f64::from(l * l);
                count += 1;
            }
        }
        ((sum_sq / (count.max(1) as f64)).sqrt()) as f32
    }

    #[test]
    fn filters_and_eq3_frequency_response() {
        let sr = 48_000.0;

        // LowPass at 1000 Hz passes 150 Hz strongly and attenuates 8000 Hz deeply
        let mut lpf = AudioEffectLowPassFilter::new(1000.0);
        let lp_low = sine_rms(&mut lpf, 150.0, sr, 4096);
        let lp_high = sine_rms(&mut lpf, 8000.0, sr, 4096);
        assert!(lp_low > 0.68, "LPF should pass 150 Hz: {lp_low}");
        assert!(
            lp_high < 0.03,
            "LPF should attenuate 8000 Hz (-36 dB @ 3 octaves): {lp_high}"
        );

        // HighPass at 1000 Hz attenuates 100 Hz and passes 8000 Hz
        let mut hpf = AudioEffectHighPassFilter::new(1000.0);
        let hp_low = sine_rms(&mut hpf, 100.0, sr, 4096);
        let hp_high = sine_rms(&mut hpf, 8000.0, sr, 4096);
        assert!(hp_low < 0.02, "HPF should attenuate 100 Hz: {hp_low}");
        assert!(hp_high > 0.68, "HPF should pass 8000 Hz: {hp_high}");

        // BandPass centered at 1000 Hz (Q = 4.0) peaks at 1000 Hz and rejects 100 Hz & 8000 Hz
        let mut bpf = AudioEffectBandPassFilter::new(1000.0, 4.0);
        let bp_center = sine_rms(&mut bpf, 1000.0, sr, 4096);
        let bp_low = sine_rms(&mut bpf, 100.0, sr, 4096);
        let bp_high = sine_rms(&mut bpf, 8000.0, sr, 4096);
        assert!(
            bp_center > 0.65,
            "BPF should have ~0 dB peak at 1000 Hz: {bp_center}"
        );
        assert!(
            bp_low < 0.05 && bp_high < 0.05,
            "BPF stopband must reject far frequencies: {bp_low}, {bp_high}"
        );

        // Eq3Band Linkwitz-Riley flat unity sum when all gains = 0 dB
        let mut eq_flat = AudioEffectEq3Band::new(0.0, 0.0, 0.0);
        for freq in [80.0, 250.0, 1000.0, 4000.0, 10_000.0] {
            let rms = sine_rms(&mut eq_flat, freq, sr, 8192);
            let unity = FRAC_1_SQRT_2; // sine RMS = 0.7071
            assert!(
                (rms - unity).abs() < 0.03,
                "Flat 3-band LR4 EQ must preserve unity magnitude at {freq} Hz: got {rms} vs {unity}"
            );
        }

        // Eq3Band boosting lows (+6 dB) raises 80 Hz relative to 10 kHz
        let mut eq_bass = AudioEffectEq3Band::new(6.0206, 0.0, 0.0);
        let bass_rms = sine_rms(&mut eq_bass, 80.0, sr, 8192);
        let treb_rms = sine_rms(&mut eq_bass, 10_000.0, sr, 8192);
        assert!(bass_rms > 1.3 && treb_rms < 0.8);
    }

    #[test]
    fn compressor_soft_knee_and_sidechain_ducking_headroom() {
        let sr = 48_000.0;
        let mut comp = AudioEffectCompressor::new(-12.0, 4.0)
            .with_knee_db(6.0)
            .with_attack_release_ms(2.0, 50.0);
        comp.set_sample_rate(sr);

        // Soft knee curve monotonicity & exact mathematical values
        let gr_below = comp.compute_gain_reduction_db(-20.0);
        let gr_knee = comp.compute_gain_reduction_db(-12.0);
        let gr_above = comp.compute_gain_reduction_db(0.0);
        assert_eq!(gr_below, 0.0);
        assert!(
            (gr_knee - 0.5625).abs() < 1e-4,
            "Soft knee at threshold: {gr_knee}"
        );
        assert!(
            (gr_above - 9.0).abs() < 1e-4,
            "12 dB over at 4:1 -> 9 dB GR: {gr_above}"
        );

        // Sidechain ducking test: constant quiet music bed ducked by loud voice impulse
        let mut duck = AudioEffectCompressor::new(-18.0, 6.0)
            .with_knee_db(2.0)
            .with_attack_release_ms(1.0, 40.0)
            .with_sidechain(true);
        duck.set_sample_rate(sr);

        let (un_l, _) = duck.process_stereo_sidechain(0.5, 0.5, 0.0, 0.0);
        assert!(
            (un_l - 0.5).abs() < 1e-4,
            "Silent sidechain must not duck main: {un_l}"
        );

        let mut ducked_l = 0.5;
        for _ in 0..2000 {
            let (l, _) = duck.process_stereo_sidechain(0.5, 0.5, 1.0, 1.0);
            ducked_l = l;
        }
        assert!(
            ducked_l < 0.25,
            "Loud sidechain must duck music bed cleanly: {ducked_l}"
        );
        assert!(duck.current_gain_reduction_db() > 6.0);
    }

    #[test]
    fn delay_ping_pong_and_taps_energy() {
        let sr = 48_000.0;
        let mut delay = AudioEffectDelay::new(1.0, 10.0).with_ping_pong(10.0, -6.0);
        delay.tap1_active = false;
        delay.tap2_active = false;
        delay.set_sample_rate(sr);

        // 10 ms at 48 kHz = 480 samples
        let mut outputs = Vec::with_capacity(1600);
        for i in 0..1600 {
            let inp = if i == 0 { (1.0, 0.0) } else { (0.0, 0.0) };
            outputs.push(delay.process_stereo(inp.0, inp.1));
        }

        // Dry impulse at sample 0
        assert!((outputs[0].0 - 1.0).abs() < 1e-4);
        // First ping-pong echo arrives at ~480 samples in Left (mono injected into fb_buf_l)
        let peak_1_l = outputs[478..=482]
            .iter()
            .map(|s| s.0.abs())
            .fold(0.0_f32, f32::max);
        let peak_1_r = outputs[478..=482]
            .iter()
            .map(|s| s.1.abs())
            .fold(0.0_f32, f32::max);
        assert!(
            peak_1_l > 0.2 && peak_1_r < 0.01,
            "First echo on L: {peak_1_l}, R: {peak_1_r}"
        );

        // Second echo bounces L -> R at ~960 samples!
        let peak_2_r = outputs[958..=962]
            .iter()
            .map(|s| s.1.abs())
            .fold(0.0_f32, f32::max);
        assert!(
            peak_2_r > 0.08,
            "Second ping-pong bounce must land on Right channel: {peak_2_r}"
        );
    }

    #[test]
    fn pitch_shift_doubles_440hz_to_880hz() {
        let sr = 48_000.0;
        let mut shifter = AudioEffectPitchShift::with_config(2.0, PitchShiftFftSize::Fft1024, 4);
        let mut analyzer = AudioEffectSpectrumAnalyzer::new(SpectrumFftSize::Fft2048);
        analyzer.set_sample_rate(sr);

        let total = 8192;
        let warmup = 3072;
        for i in 0..total {
            let x = (TAU * 440.0 * (i as f32) / sr).sin() * 0.8;
            let (l, r) = shifter.process_stereo(x, x);
            assert!(l.is_finite() && r.is_finite());
            if i >= warmup {
                analyzer.process_stereo(l, r);
            }
        }
        analyzer.compute_fft_now();

        let mag_440 =
            analyzer.get_magnitude_for_frequency_range(380.0, 500.0, SpectrumMagnitudeMode::Max)[0];
        let mag_880 =
            analyzer.get_magnitude_for_frequency_range(820.0, 940.0, SpectrumMagnitudeMode::Max)[0];
        assert!(
            mag_880 > 0.35 && mag_880 > mag_440 * 5.0,
            "2.0x pitch shift must shift 440 Hz -> 880 Hz (880 Hz mag={mag_880}, 440 Hz mag={mag_440})"
        );

        // Downward pitch shift 0.5x: 880 Hz -> 440 Hz
        let mut down_shifter =
            AudioEffectPitchShift::with_config(0.5, PitchShiftFftSize::Fft1024, 4);
        analyzer.reset();
        for i in 0..total {
            let x = (TAU * 880.0 * (i as f32) / sr).sin() * 0.8;
            let (l, r) = down_shifter.process_stereo(x, x);
            if i >= warmup {
                analyzer.process_stereo(l, r);
            }
        }
        analyzer.compute_fft_now();
        let down_440 =
            analyzer.get_magnitude_for_frequency_range(380.0, 500.0, SpectrumMagnitudeMode::Max)[0];
        let down_880 =
            analyzer.get_magnitude_for_frequency_range(820.0, 940.0, SpectrumMagnitudeMode::Max)[0];
        assert!(
            down_440 > 0.35 && down_440 > down_880 * 4.0,
            "0.5x pitch shift must shift 880 Hz -> 440 Hz (440 Hz mag={down_440}, 880 Hz mag={down_880})"
        );
    }

    #[test]
    fn reverb_tail_decays_stably_without_energy_explosion() {
        let mut rev = AudioEffectReverb::new(0.82, 0.4, 0.6).with_predelay_ms(10.0);
        rev.set_sample_rate(48_000.0);

        let mut early_energy = 0.0_f32;
        let mut late_energy = 0.0_f32;
        for i in 0..48_000 {
            let inp = if i == 0 { 1.0 } else { 0.0 };
            let (l, r) = rev.process_stereo(inp, inp);
            assert!(l.is_finite() && r.is_finite());
            let e = l * l + r * r;
            if (500..4000).contains(&i) {
                early_energy += e;
            } else if i >= 44_000 {
                late_energy += e;
            }
        }
        assert!(
            early_energy > 0.05,
            "Reverb should generate early tail energy: {early_energy}"
        );
        assert!(
            late_energy < early_energy * 0.25,
            "Reverb tail must decay stably: early={early_energy}, late={late_energy}"
        );
    }

    #[test]
    fn phaser_amplify_stereo_enhance_spectrum_and_capture() {
        let sr = 48_000.0;

        // Amplify (+6.02 dB = 2x, -6.02 dB = 0.5x)
        let mut amp_up = AudioEffectAmplify::new(6.0206);
        let (l, r) = amp_up.process_stereo(0.25, -0.25);
        assert!((l - 0.5).abs() < 1e-3 && (r + 0.5).abs() < 1e-3);

        // StereoEnhance mono fold (pan_pullout = 0.0) & Haas time pullout
        let mut mono_fold = AudioEffectStereoEnhance::new(0.0, 0.0, 0.0);
        let (ml, mr) = mono_fold.process_stereo(1.0, 0.0);
        assert!((ml - 0.5).abs() < 1e-5 && (mr - 0.5).abs() < 1e-5);

        let mut haas = AudioEffectStereoEnhance::new(1.0, 10.0, 0.5);
        haas.set_sample_rate(sr);
        let mut haas_r = Vec::new();
        for i in 0..600 {
            let inp = if i == 0 { 1.0 } else { 0.0 };
            haas_r.push(haas.process_stereo(inp, inp).1);
        }
        assert!(
            haas_r[480].abs() > 0.5,
            "Haas 10 ms delay must arrive on right channel at ~480 samples"
        );

        // Phaser notch cascade stays finite & bounded
        let mut phaser = AudioEffectPhaser::default();
        phaser.set_sample_rate(sr);
        for i in 0..2048 {
            let x = (TAU * 1000.0 * (i as f32) / sr).sin();
            let (pl, pr) = phaser.process_stereo(x, x);
            assert!(pl.is_finite() && pr.is_finite() && pl.abs() <= 4.0);
        }

        // SpectrumAnalyzer detects 1000 Hz tone accurately
        let mut spec = AudioEffectSpectrumAnalyzer::new(SpectrumFftSize::Fft1024);
        spec.set_sample_rate(sr);
        for i in 0..1024 {
            let x = (TAU * 1000.0 * (i as f32) / sr).sin();
            spec.process_stereo(x, x);
        }
        let peak_1k =
            spec.get_magnitude_for_frequency_range(900.0, 1100.0, SpectrumMagnitudeMode::Max)[0];
        let noise_5k =
            spec.get_magnitude_for_frequency_range(4500.0, 5500.0, SpectrumMagnitudeMode::Max)[0];
        assert!(
            peak_1k > 0.7 && noise_5k < 0.05,
            "1 kHz FFT peak={peak_1k}, 5 kHz={noise_5k}"
        );
        let bands_len = spec
            .band_magnitudes_slice(16, SpectrumMagnitudeMode::Max)
            .len();
        assert_eq!(bands_len, 16);
        let band_ptr = spec.band_scratch.as_ptr();
        let band_cap = spec.band_scratch.capacity();
        for _ in 0..8 {
            assert_eq!(
                spec.band_magnitudes_slice(16, SpectrumMagnitudeMode::Average)
                    .len(),
                16
            );
            assert_eq!(spec.band_scratch.as_ptr(), band_ptr);
            assert_eq!(spec.band_scratch.capacity(), band_cap);
        }

        // AudioEffectCapture lock-free ring buffer roundtrip
        let mut capture = AudioEffectCapture::new(0.1, sr);
        for i in 0..128 {
            let v = i as f32 / 128.0;
            let (ol, or) = capture.process_stereo(v, -v);
            assert_eq!((ol, or), (v, -v));
        }
        assert_eq!(capture.get_pushed_frames(), 128);
        assert_eq!(capture.get_frames_available(), 128);
        assert!(capture.can_get_buffer(128));
        let popped = capture.get_buffer(128);
        assert_eq!(popped.len(), 128);
        assert!((popped[64][0] - 0.5).abs() < 1e-6);
        assert!((popped[64][1] + 0.5).abs() < 1e-6);
        assert_eq!(capture.get_frames_available(), 0);
    }

    #[test]
    fn all_15_effects_survive_nan_inf_subnormal_and_spikes() {
        let mut effects: Vec<Box<dyn AudioEffect>> = vec![
            Box::new(AudioEffectReverb::default()),
            Box::new(AudioEffectEq3Band::default()),
            Box::new(AudioEffectLimiter::default()),
            Box::new(AudioEffectLowPassFilter::default()),
            Box::new(AudioEffectChorus::default()),
            Box::new(AudioEffectCompressor::default()),
            Box::new(AudioEffectDelay::default().with_ping_pong(120.0, -6.0)),
            Box::new(AudioEffectPitchShift::default()),
            Box::new(AudioEffectPhaser::default()),
            Box::new(AudioEffectBandPassFilter::default()),
            Box::new(AudioEffectHighPassFilter::default()),
            Box::new(AudioEffectAmplify::default()),
            Box::new(AudioEffectStereoEnhance::default()),
            Box::new(AudioEffectSpectrumAnalyzer::default()),
            Box::new(AudioEffectCapture::default()),
        ];

        let poison = [
            (f32::NAN, 0.5),
            (f32::INFINITY, f32::NEG_INFINITY),
            (1e10, -1e10),
            (f32::from_bits(1), -f32::from_bits(1)),
            (0.5, -0.5),
        ];

        for eff in &mut effects {
            eff.reset();
            for &(l, r) in &poison {
                let (ol, or) = eff.process_stereo(l, r);
                assert!(
                    ol.is_finite() && or.is_finite(),
                    "Non-finite output from {:?}",
                    eff
                );
            }
            for _ in 0..32 {
                let (ol, or) = eff.process_stereo(0.25, -0.25);
                assert!(ol.is_finite() && or.is_finite());
            }
        }
    }

    #[test]
    fn spectrum_band_magnitudes_slice_never_reallocates_beyond_prealloc() {
        let sr = 48_000.0;
        let mut spec = AudioEffectSpectrumAnalyzer::new(SpectrumFftSize::Fft1024);
        spec.set_sample_rate(sr);
        for i in 0..1024 {
            let x = (TAU * 1000.0 * (i as f32) / sr).sin();
            spec.process_stereo(x, x);
        }

        let ptr = spec.band_scratch.as_ptr();
        let cap = spec.band_scratch.capacity();
        assert!(cap >= MAX_SPECTRUM_BAND_SCRATCH);

        for count in [16usize, 64, 128, 512, 1024, MAX_SPECTRUM_BAND_SCRATCH] {
            let mut expected = vec![[0.0_f32; 2]; count];
            spec.fill_band_magnitudes(SpectrumMagnitudeMode::Max, &mut expected);
            let got = spec.band_magnitudes_slice(count, SpectrumMagnitudeMode::Max);
            assert_eq!(got.len(), count);
            assert_eq!(got, expected.as_slice());
            assert_eq!(spec.band_scratch.as_ptr(), ptr);
            assert_eq!(spec.band_scratch.capacity(), cap);
        }

        // Oversized slice request clamps to pre-allocated capacity without reallocating.
        let clamped = spec.band_magnitudes_slice(4096, SpectrumMagnitudeMode::Average);
        assert_eq!(clamped.len(), MAX_SPECTRUM_BAND_SCRATCH);
        assert!(clamped.iter().all(|b| b[0].is_finite() && b[1].is_finite()));
        assert_eq!(spec.band_scratch.as_ptr(), ptr);
        assert_eq!(spec.band_scratch.capacity(), cap);

        // Allocating convenience API supports arbitrary band counts without growing scratch.
        let mut expected_large = vec![[0.0_f32; 2]; 3000];
        spec.fill_band_magnitudes(SpectrumMagnitudeMode::Max, &mut expected_large);
        let large = spec.band_magnitudes(3000, SpectrumMagnitudeMode::Max);
        assert_eq!(large, expected_large);
        assert_eq!(spec.band_scratch.as_ptr(), ptr);
        assert_eq!(spec.band_scratch.capacity(), cap);
    }
}
