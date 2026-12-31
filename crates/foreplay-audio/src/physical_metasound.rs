// SPDX-License-Identifier: MPL-2.0
//! UE 5.9 MetaSound-inspired Sample-Accurate Physical Modeling Foley & Acoustic Engine.
//!
//! Clean-room Rust DSP architecture uniting:
//! - Sample-accurate sub-buffer trigger scheduling (`MetaSound::FTrigger` style)
//! - Modal impact & fracture resonator banks (`ModalResonatorBank`, 0 bytes of `.wav` assets)
//! - Karplus-Strong fractional-delay digital waveguide strings/cables (`WaveguideStringVoice`)
//! - Stochastic Poisson raindrop / wind gust / turbulence synthesis (`ProceduralAtmosphereFoley`)
//! - UTD-inspired geometric acoustic occlusion & diffraction filtering (`AcousticOcclusionState`)

use std::f64::consts::{PI, TAU};
use std::fmt;

/// Number of parallel second-order damped modes in [`ModalResonatorBank`].
pub const MODAL_MODE_COUNT: usize = 8;

/// Maximum pool size for stochastic raindrop bubble voices in [`ProceduralAtmosphereFoley`].
const MAX_RAINDROP_VOICES: usize = 16;

/// Sanitize a floating-point parameter, mapping `NaN`/`Inf` to `fallback`.
#[inline]
fn sanitize_f32(val: f32, fallback: f32) -> f32 {
    if val.is_finite() { val } else { fallback }
}

/// Hardware FMA where guaranteed by target (`aarch64` or explicit `+fma`), otherwise
/// vectorizable `a * b + c` to avoid slow scalar `fmaf` libm calls on baseline x86_64.
#[inline(always)]
fn fmadd_f32(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

/// Hardware FMA for `f64` where guaranteed by target, otherwise vectorizable `a * b + c`
/// to avoid scalar `fma` libm calls on baseline x86_64.
#[inline(always)]
fn fmadd_f64(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

/// Deterministic XorShift64 PRNG returning values in `[-1.0, 1.0]` and `[0.0, 1.0)`.
#[derive(Clone, Copy, Debug)]
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    #[inline]
    fn next_unit_f64(&mut self) -> f64 {
        // 53-bit uniform mantissa in [0.0, 1.0)
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_bipolar_f64(&mut self) -> f64 {
        self.next_unit_f64() * 2.0 - 1.0
    }
}

/// Specification of a single resonant modal partial for a physical surface material.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ModalModeSpec {
    pub freq_ratio: f32,
    pub quality_factor: f32,
    pub amplitude: f32,
}

/// Physical surface material presets for [`ModalResonatorBank`].
///
/// Each preset encodes calibrated modal frequency ratios, quality factors ($Q$),
/// base fundamental frequency, and impact hardness so impacts synthesize realistic
/// footsteps, sword clangs, glass shatters, wood creaks, shell casings, and stone
/// hits with 0 bytes of `.wav` assets.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, serde::Serialize, serde::Deserialize)]
pub enum SurfaceMaterialModalPreset {
    TemperedSteel,
    HollowWood,
    ShatteredGlass,
    WetConcrete,
    CeramicTile,
    CarbonFiberBoard,
}

impl SurfaceMaterialModalPreset {
    /// All six calibrated physical surface presets.
    pub const ALL: [Self; 6] = [
        Self::TemperedSteel,
        Self::HollowWood,
        Self::ShatteredGlass,
        Self::WetConcrete,
        Self::CeramicTile,
        Self::CarbonFiberBoard,
    ];

    /// Base fundamental frequency in Hz at unit size scale (`size_scale = 1.0`).
    #[must_use]
    pub const fn base_frequency_hz(self) -> f32 {
        match self {
            Self::TemperedSteel => 420.0,
            Self::HollowWood => 165.0,
            Self::ShatteredGlass => 1120.0,
            Self::WetConcrete => 110.0,
            Self::CeramicTile => 680.0,
            Self::CarbonFiberBoard => 290.0,
        }
    }

    /// Material contact hardness in `0.0..=1.0`, shaping impact pulse width and brightness.
    #[must_use]
    pub const fn hardness(self) -> f32 {
        match self {
            Self::TemperedSteel => 0.95,
            Self::HollowWood => 0.45,
            Self::ShatteredGlass => 0.98,
            Self::WetConcrete => 0.34,
            Self::CeramicTile => 0.86,
            Self::CarbonFiberBoard => 0.78,
        }
    }

    /// Modal partial specifications (`MODAL_MODE_COUNT = 8` modes).
    #[must_use]
    pub const fn modes(self) -> [ModalModeSpec; MODAL_MODE_COUNT] {
        match self {
            Self::TemperedSteel => [
                ModalModeSpec {
                    freq_ratio: 1.00,
                    quality_factor: 240.0,
                    amplitude: 0.42,
                },
                ModalModeSpec {
                    freq_ratio: 2.31,
                    quality_factor: 210.0,
                    amplitude: 0.34,
                },
                ModalModeSpec {
                    freq_ratio: 3.76,
                    quality_factor: 185.0,
                    amplitude: 0.28,
                },
                ModalModeSpec {
                    freq_ratio: 5.42,
                    quality_factor: 160.0,
                    amplitude: 0.22,
                },
                ModalModeSpec {
                    freq_ratio: 7.18,
                    quality_factor: 140.0,
                    amplitude: 0.17,
                },
                ModalModeSpec {
                    freq_ratio: 9.04,
                    quality_factor: 115.0,
                    amplitude: 0.13,
                },
                ModalModeSpec {
                    freq_ratio: 11.20,
                    quality_factor: 95.0,
                    amplitude: 0.10,
                },
                ModalModeSpec {
                    freq_ratio: 13.80,
                    quality_factor: 80.0,
                    amplitude: 0.08,
                },
            ],
            Self::HollowWood => [
                ModalModeSpec {
                    freq_ratio: 1.00,
                    quality_factor: 26.0,
                    amplitude: 0.48,
                },
                ModalModeSpec {
                    freq_ratio: 1.58,
                    quality_factor: 22.0,
                    amplitude: 0.38,
                },
                ModalModeSpec {
                    freq_ratio: 2.41,
                    quality_factor: 19.0,
                    amplitude: 0.26,
                },
                ModalModeSpec {
                    freq_ratio: 3.12,
                    quality_factor: 16.0,
                    amplitude: 0.18,
                },
                ModalModeSpec {
                    freq_ratio: 4.25,
                    quality_factor: 13.0,
                    amplitude: 0.12,
                },
                ModalModeSpec {
                    freq_ratio: 5.60,
                    quality_factor: 11.0,
                    amplitude: 0.08,
                },
                ModalModeSpec {
                    freq_ratio: 7.10,
                    quality_factor: 9.0,
                    amplitude: 0.05,
                },
                ModalModeSpec {
                    freq_ratio: 8.90,
                    quality_factor: 7.5,
                    amplitude: 0.03,
                },
            ],
            Self::ShatteredGlass => [
                ModalModeSpec {
                    freq_ratio: 1.00,
                    quality_factor: 140.0,
                    amplitude: 0.36,
                },
                ModalModeSpec {
                    freq_ratio: 1.47,
                    quality_factor: 130.0,
                    amplitude: 0.33,
                },
                ModalModeSpec {
                    freq_ratio: 2.13,
                    quality_factor: 115.0,
                    amplitude: 0.28,
                },
                ModalModeSpec {
                    freq_ratio: 2.89,
                    quality_factor: 100.0,
                    amplitude: 0.24,
                },
                ModalModeSpec {
                    freq_ratio: 3.64,
                    quality_factor: 90.0,
                    amplitude: 0.19,
                },
                ModalModeSpec {
                    freq_ratio: 4.41,
                    quality_factor: 80.0,
                    amplitude: 0.15,
                },
                ModalModeSpec {
                    freq_ratio: 5.33,
                    quality_factor: 70.0,
                    amplitude: 0.12,
                },
                ModalModeSpec {
                    freq_ratio: 6.27,
                    quality_factor: 60.0,
                    amplitude: 0.09,
                },
            ],
            Self::WetConcrete => [
                ModalModeSpec {
                    freq_ratio: 1.00,
                    quality_factor: 8.5,
                    amplitude: 0.52,
                },
                ModalModeSpec {
                    freq_ratio: 1.41,
                    quality_factor: 7.5,
                    amplitude: 0.34,
                },
                ModalModeSpec {
                    freq_ratio: 1.93,
                    quality_factor: 6.8,
                    amplitude: 0.22,
                },
                ModalModeSpec {
                    freq_ratio: 2.75,
                    quality_factor: 6.0,
                    amplitude: 0.15,
                },
                ModalModeSpec {
                    freq_ratio: 3.88,
                    quality_factor: 5.5,
                    amplitude: 0.10,
                },
                ModalModeSpec {
                    freq_ratio: 5.10,
                    quality_factor: 5.0,
                    amplitude: 0.07,
                },
                ModalModeSpec {
                    freq_ratio: 6.95,
                    quality_factor: 4.5,
                    amplitude: 0.05,
                },
                ModalModeSpec {
                    freq_ratio: 9.20,
                    quality_factor: 4.0,
                    amplitude: 0.03,
                },
            ],
            Self::CeramicTile => [
                ModalModeSpec {
                    freq_ratio: 1.00,
                    quality_factor: 115.0,
                    amplitude: 0.40,
                },
                ModalModeSpec {
                    freq_ratio: 1.88,
                    quality_factor: 100.0,
                    amplitude: 0.32,
                },
                ModalModeSpec {
                    freq_ratio: 2.67,
                    quality_factor: 88.0,
                    amplitude: 0.24,
                },
                ModalModeSpec {
                    freq_ratio: 3.81,
                    quality_factor: 75.0,
                    amplitude: 0.18,
                },
                ModalModeSpec {
                    freq_ratio: 5.05,
                    quality_factor: 65.0,
                    amplitude: 0.14,
                },
                ModalModeSpec {
                    freq_ratio: 6.42,
                    quality_factor: 55.0,
                    amplitude: 0.10,
                },
                ModalModeSpec {
                    freq_ratio: 7.90,
                    quality_factor: 48.0,
                    amplitude: 0.07,
                },
                ModalModeSpec {
                    freq_ratio: 9.60,
                    quality_factor: 42.0,
                    amplitude: 0.05,
                },
            ],
            Self::CarbonFiberBoard => [
                ModalModeSpec {
                    freq_ratio: 1.00,
                    quality_factor: 64.0,
                    amplitude: 0.42,
                },
                ModalModeSpec {
                    freq_ratio: 1.72,
                    quality_factor: 56.0,
                    amplitude: 0.34,
                },
                ModalModeSpec {
                    freq_ratio: 2.59,
                    quality_factor: 48.0,
                    amplitude: 0.25,
                },
                ModalModeSpec {
                    freq_ratio: 3.94,
                    quality_factor: 42.0,
                    amplitude: 0.19,
                },
                ModalModeSpec {
                    freq_ratio: 5.48,
                    quality_factor: 36.0,
                    amplitude: 0.14,
                },
                ModalModeSpec {
                    freq_ratio: 7.15,
                    quality_factor: 30.0,
                    amplitude: 0.10,
                },
                ModalModeSpec {
                    freq_ratio: 8.92,
                    quality_factor: 25.0,
                    amplitude: 0.07,
                },
                ModalModeSpec {
                    freq_ratio: 10.80,
                    quality_factor: 22.0,
                    amplitude: 0.05,
                },
            ],
        }
    }
}

/// Subnormal / non-finite flush threshold for modal resonator state.
///
/// Even at the steepest allowed pole decay (`r = 0.45`), a 64-sample block decays
/// by `0.45^64 ~= 6.3e-23`; flushing below `1e-14` (`-280 dBFS`) keeps both `f64`
/// state and `f32` block projections strictly above `f32::MIN_POSITIVE` (`1.175e-38`)
/// with zero subnormal stalls and zero audible impact.
const MODAL_DENORMAL_FLUSH: f64 = 1e-14;

/// Number of samples computed per transposed NEON-friendly sub-block in
/// [`ModalResonatorBank::process_block`].
const MODAL_TRANSPOSED_STEP: usize = 16;

#[inline]
fn flush_modal_state(v: f64) -> f64 {
    if v.is_finite() && v.abs() >= MODAL_DENORMAL_FLUSH {
        v
    } else {
        0.0
    }
}

/// Branchless 4-wide vectorizable `[7/6]` Padé `tanh` over a small sample slice,
/// falling back to [`crate::fast_tanh_f32`] only when any sample exceeds `|x| > 3.0`.
#[inline]
fn fast_tanh_slice(src: &[f32], dst: &mut [f32]) {
    let mut peak = 0.0_f32;
    for &x in src {
        peak = peak.max(x.abs());
    }
    if peak <= 3.0 {
        for (d, &x) in dst.iter_mut().zip(src.iter()) {
            let x2 = x * x;
            let num = x * (((x2 + 378.0) * x2 + 17_325.0) * x2 + 135_135.0);
            let den = ((28.0 * x2 + 3_150.0) * x2 + 62_370.0) * x2 + 135_135.0;
            *d = num / den;
        }
    } else {
        for (d, &x) in dst.iter_mut().zip(src.iter()) {
            *d = crate::fast_tanh_f32(x).clamp(-1.0, 1.0);
        }
    }
}

/// Zero-asset physical modal impact and fracture resonator bank.
///
/// Synthesizes footsteps, blade clangs, glass shatters, wood creaks, shell casings,
/// and concrete impacts with zero `.wav` files by driving 8 parallel damped modal
/// resonators stored in 8-wide Structure-of-Arrays (SoA8) coupled-form phasor layout
/// (`z[n] = (r * e^{i w}) * (z[n-1] + inj * x[n])`, `y[n] = Im(z[n])`).
///
/// Ring-out blocks execute a horizontal-reduction-free 16-sample transposed hybrid
/// kernel (`f32` 4-wide SIMD sample projection anchored to exact `f64` 16-sample complex
/// state steps) with zero `sin`/`cos`/`exp` in the audio loop and `< 1e-6` parity vs
/// double-precision direct-form resonators.
#[derive(Clone, Debug)]
pub struct ModalResonatorBank {
    sample_rate: f32,
    preset: SurfaceMaterialModalPreset,
    size_scale: f32,
    // Exact f64 coupled-form phasor state & 1-sample rotation coefficients (SoA8).
    re: [f64; MODAL_MODE_COUNT],
    im: [f64; MODAL_MODE_COUNT],
    dc: [f64; MODAL_MODE_COUNT],
    ds: [f64; MODAL_MODE_COUNT],
    inj: [f64; MODAL_MODE_COUNT],
    inv_r_sq: [f64; MODAL_MODE_COUNT],
    // Exact f64 16-sample complex step `(r * e^{i w})^16` for drift-free block anchoring.
    step16_dc: [f64; MODAL_MODE_COUNT],
    step16_ds: [f64; MODAL_MODE_COUNT],
    // Transposed `[mode][k]` `f32` powers `(r * e^{i w})^(k+1)` for horizontal-free 16-sample SIMD.
    p16_dc_t: [[f32; MODAL_TRANSPOSED_STEP]; MODAL_MODE_COUNT],
    p16_ds_t: [[f32; MODAL_TRANSPOSED_STEP]; MODAL_MODE_COUNT],
    freq_hz: [f32; MODAL_MODE_COUNT],
    q_factor: [f32; MODAL_MODE_COUNT],
    transient_samples_remaining: usize,
    transient_total_samples: usize,
    transient_amplitude: f64,
    transient_grit: f64,
    rng: DeterministicRng,
}

impl ModalResonatorBank {
    /// Construct a new modal resonator bank for `preset` at `sample_rate` Hz.
    #[must_use]
    pub fn new(sample_rate: f32, preset: SurfaceMaterialModalPreset) -> Self {
        let sr = sanitize_f32(sample_rate, 48_000.0).clamp(8_000.0, 192_000.0);
        let mut bank = Self {
            sample_rate: sr,
            preset,
            size_scale: 1.0,
            re: [0.0; MODAL_MODE_COUNT],
            im: [0.0; MODAL_MODE_COUNT],
            dc: [0.0; MODAL_MODE_COUNT],
            ds: [0.0; MODAL_MODE_COUNT],
            inj: [0.0; MODAL_MODE_COUNT],
            inv_r_sq: [1.0; MODAL_MODE_COUNT],
            step16_dc: [0.0; MODAL_MODE_COUNT],
            step16_ds: [0.0; MODAL_MODE_COUNT],
            p16_dc_t: [[0.0; MODAL_TRANSPOSED_STEP]; MODAL_MODE_COUNT],
            p16_ds_t: [[0.0; MODAL_TRANSPOSED_STEP]; MODAL_MODE_COUNT],
            freq_hz: [0.0; MODAL_MODE_COUNT],
            q_factor: [0.0; MODAL_MODE_COUNT],
            transient_samples_remaining: 0,
            transient_total_samples: 1,
            transient_amplitude: 0.0,
            transient_grit: 0.0,
            rng: DeterministicRng::new(0x4D4F_4441_4C5F_5253),
        };
        bank.reconfigure_modes(1.0);
        bank
    }

    fn configure_mode(&mut self, idx: usize, freq_hz: f64, q: f64, amp: f64, sample_rate: f64) {
        let nyquist_cap = sample_rate * 0.45;
        let f = freq_hz.clamp(25.0, nyquist_cap);
        let q = q.max(0.8);
        let w = TAU * f / sample_rate;

        // Cap decay time constant <= 0.30s so rings remain natural and reach silence cleanly.
        let tau = (q / (PI * f)).min(0.30);
        let r = (-1.0 / (tau * sample_rate)).exp().clamp(0.45, 0.99993);
        let (sw, cw) = w.sin_cos();
        let dc = r * cw;
        let ds = r * sw;
        // Scale input gain by sin(w) so unit-impulse peak amplitude tracks `amp` uniformly across pitch.
        let gain_a = amp * sw.abs().max(1e-4);

        self.freq_hz[idx] = f as f32;
        self.q_factor[idx] = q as f32;
        self.dc[idx] = dc;
        self.ds[idx] = ds;
        self.inj[idx] = if ds.abs() > 1e-12 { gain_a / ds } else { 0.0 };
        self.inv_r_sq[idx] = 1.0 / (r * r);

        // Precompute `(r * e^{i w})^k` for `k = 1..=16` via recurrence (zero extra trig calls).
        let mut cur_c = 1.0_f64;
        let mut cur_s = 0.0_f64;
        for k in 0..MODAL_TRANSPOSED_STEP {
            let nc = fmadd_f64(cur_c, dc, -cur_s * ds);
            let ns = fmadd_f64(cur_c, ds, cur_s * dc);
            cur_c = nc;
            cur_s = ns;
            self.p16_dc_t[idx][k] = cur_c as f32;
            self.p16_ds_t[idx][k] = cur_s as f32;
        }
        self.step16_dc[idx] = cur_c;
        self.step16_ds[idx] = cur_s;
    }

    /// Change the surface material preset and reconfigure modal resonators.
    pub fn set_preset(&mut self, preset: SurfaceMaterialModalPreset) {
        self.preset = preset;
        self.reconfigure_modes(1.0);
    }

    /// Current surface material preset.
    #[must_use]
    pub const fn preset(&self) -> SurfaceMaterialModalPreset {
        self.preset
    }

    /// Configured sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Trigger a physical impact with normalized `strike_velocity` (`0.0..=1.0`)
    /// and object `size_scale` (`> 1.0` = larger/lower-pitched, `< 1.0` = smaller/higher-pitched).
    pub fn trigger_impact(&mut self, strike_velocity: f32, size_scale: f32) {
        let vel = sanitize_f32(strike_velocity, 0.0).clamp(0.0, 1.0);
        if vel <= 1e-5 {
            return;
        }
        let scale = sanitize_f32(size_scale, 1.0).clamp(0.15, 6.0);
        self.size_scale = scale;
        self.reconfigure_modes(vel);

        // Hardness + velocity govern contact pulse width (0.12 ms sharp steel .. 3.2 ms soft thud).
        let eff_hardness = (self.preset.hardness() * (0.35 + 0.65 * vel)).clamp(0.08, 1.0);
        let pulse_ms = 3.2 - 3.08 * eff_hardness;
        let pulse_samples = ((pulse_ms * 0.001 * self.sample_rate).round() as usize).clamp(3, 256);

        self.transient_total_samples = pulse_samples;
        self.transient_samples_remaining = pulse_samples;
        // Unit-area half-sine normalization: sum(sin(pi*(i+0.5)/N)) ~= (2/pi)*N, so scaling by
        // (pi/2)/N keeps modal excitation strictly proportional to velocity in the linear regime.
        self.transient_amplitude =
            f64::from(vel) * (std::f64::consts::FRAC_PI_2 / (pulse_samples as f64));
        self.transient_grit = 0.18 * f64::from(eff_hardness * eff_hardness * vel);
    }

    fn reconfigure_modes(&mut self, strike_velocity: f32) {
        let sr = f64::from(self.sample_rate);
        let pitch_scale = 1.0 / f64::from(self.size_scale);
        let base_hz = f64::from(self.preset.base_frequency_hz()) * pitch_scale;
        let vel = f64::from(sanitize_f32(strike_velocity, 1.0).clamp(0.0, 1.0));
        let specs = self.preset.modes();

        for (i, spec) in specs.iter().enumerate() {
            // Higher-order modes receive noticeably brighter excitation on harder strikes.
            let mode_brightness = (0.18 + 0.82 * vel).powf(0.32 * (i as f64));
            let freq = base_hz * f64::from(spec.freq_ratio);
            let q = (f64::from(spec.quality_factor)
                * (0.75 + 0.25 * f64::from(self.size_scale).sqrt()))
            .max(1.5);
            let amp = f64::from(spec.amplitude) * mode_brightness;
            self.configure_mode(i, freq, q, amp, sr);
        }
    }

    /// Reconfigure the 8 modal resonators continuously from CausalField physical state
    /// without clearing existing resonator state or allocating heap memory:
    /// - `f_n(comp, T) = f_{n,0} * (0.75 + 0.55 * comp) * (1.0 + 0.35 * frost)`
    /// - `Q_n` damps smoothly as `liquid_fraction` and wetness rise.
    #[allow(clippy::too_many_arguments)]
    pub fn configure_causal_modes(
        &mut self,
        base_hz: f32,
        specs: &[ModalModeSpec; MODAL_MODE_COUNT],
        compaction: f32,
        temperature_c: f32,
        liquid_fraction: f32,
        wetness: f32,
        q_damp: f32,
        brightness: f32,
    ) {
        let sr = f64::from(self.sample_rate);
        let comp = sanitize_f32(compaction, 0.5).clamp(0.0, 1.0);
        let temp = sanitize_f32(temperature_c, 15.0);
        let frost = ((-temp) / 15.0).clamp(0.0, 1.0);
        let liq = sanitize_f32(liquid_fraction, 0.0).clamp(0.0, 1.0);
        let wet = sanitize_f32(wetness, 0.0).clamp(0.0, 1.0);
        let qd = sanitize_f32(q_damp, 0.0).max(0.0);
        let bright = sanitize_f32(brightness, 0.7).clamp(0.0, 1.0);

        let f0 = f64::from(sanitize_f32(base_hz, 165.0).clamp(25.0, self.sample_rate * 0.40));
        let freq_scale = f64::from(0.75 + 0.55 * comp) * f64::from(1.0 + 0.35 * frost);
        let q_scale = f64::from((1.0 + 0.30 * frost) / (1.0 + 3.2 * liq + 0.45 * wet + 0.12 * qd));

        for (i, spec) in specs.iter().enumerate() {
            let mode_brightness = (0.20 + 0.80 * f64::from(bright)).powf(0.32 * (i as f64));
            let f_n0 = f0 * f64::from(spec.freq_ratio);
            let freq = f_n0 * freq_scale;
            let q = (f64::from(spec.quality_factor) * q_scale).clamp(0.8, 400.0);
            let amp = f64::from(spec.amplitude) * mode_brightness;
            self.configure_mode(i, freq, q, amp, sr);
        }
    }

    /// Trigger an impact directly from CausalField surface parameters (zero `.wav` stems).
    #[allow(clippy::too_many_arguments)]
    pub fn trigger_causal_impact(
        &mut self,
        base_hz: f32,
        specs: &[ModalModeSpec; MODAL_MODE_COUNT],
        compaction: f32,
        temperature_c: f32,
        liquid_fraction: f32,
        wetness: f32,
        q_damp: f32,
        hardness: f32,
        strike_velocity: f32,
    ) {
        let vel = sanitize_f32(strike_velocity, 0.0).clamp(0.0, 1.0);
        if vel <= 1e-5 {
            return;
        }
        self.configure_causal_modes(
            base_hz,
            specs,
            compaction,
            temperature_c,
            liquid_fraction,
            wetness,
            q_damp,
            vel,
        );

        let liq = sanitize_f32(liquid_fraction, 0.0).clamp(0.0, 1.0);
        let hard = sanitize_f32(hardness, 0.5).clamp(0.05, 1.0);
        let eff_hardness = (hard * (1.0 - 0.55 * liq) * (0.35 + 0.65 * vel)).clamp(0.08, 1.0);
        let pulse_ms = 3.2 - 3.08 * eff_hardness;
        let pulse_samples = ((pulse_ms * 0.001 * self.sample_rate).round() as usize).clamp(3, 256);

        self.transient_total_samples = pulse_samples;
        self.transient_samples_remaining = pulse_samples;
        self.transient_amplitude =
            f64::from(vel) * (std::f64::consts::FRAC_PI_2 / (pulse_samples as f64));
        self.transient_grit = 0.18 * f64::from(eff_hardness * eff_hardness * vel);
    }

    /// Current configured center frequencies (Hz) across the 8 modal resonators.
    #[must_use]
    pub fn mode_frequencies_hz(&self) -> [f32; MODAL_MODE_COUNT] {
        self.freq_hz
    }

    /// Current configured quality factors ($Q_n$) across the 8 modal resonators.
    #[must_use]
    pub fn mode_quality_factors(&self) -> [f32; MODAL_MODE_COUNT] {
        self.q_factor
    }

    #[inline]
    fn next_internal_excitation(&mut self) -> f64 {
        if self.transient_samples_remaining > 0 {
            let idx = self.transient_total_samples - self.transient_samples_remaining;
            self.transient_samples_remaining -= 1;
            let phase = ((idx as f64) + 0.5) / (self.transient_total_samples as f64);
            let half_sine = (PI * phase).sin();
            let noise = self.rng.next_bipolar_f64() * self.transient_grit;
            self.transient_amplitude * (half_sine + noise)
        } else {
            0.0
        }
    }

    /// Advance the resonator bank by one sample, adding an external continuous excitation
    /// (e.g. Poisson granular crunch impulses) and returning a bounded float in `[-1.0, 1.0]`.
    #[inline]
    pub fn process_sample_with_excitation(&mut self, external_excitation: f32) -> f32 {
        let internal = self.next_internal_excitation();
        let ext = f64::from(sanitize_f32(external_excitation, 0.0).clamp(-4.0, 4.0));
        let excitation = internal + ext;

        let mut sum = 0.0_f64;
        for m in 0..MODAL_MODE_COUNT {
            let r_in = fmadd_f64(self.re[m], 1.0, self.inj[m] * excitation);
            let i_in = self.im[m];
            let nr = fmadd_f64(r_in, self.dc[m], -i_in * self.ds[m]);
            let ni = fmadd_f64(r_in, self.ds[m], i_in * self.dc[m]);
            self.re[m] = flush_modal_state(nr);
            self.im[m] = flush_modal_state(ni);
            sum += ni;
        }
        // Smooth saturation guaranteeing bounded finite output in [-1.0, 1.0].
        crate::fast_tanh_f32(sum as f32).clamp(-1.0, 1.0)
    }

    /// Advance the resonator bank by one sample and return a bounded float in `[-1.0, 1.0]`.
    #[inline]
    pub fn process_sample(&mut self) -> f32 {
        self.process_sample_with_excitation(0.0)
    }

    #[inline]
    fn all_states_zero(&self) -> bool {
        let mut mag = 0.0_f64;
        for m in 0..MODAL_MODE_COUNT {
            mag += self.re[m].abs() + self.im[m].abs();
        }
        mag == 0.0
    }

    /// Fill `out` with synthesized mono samples in `[-1.0, 1.0]`. Zero heap allocations.
    pub fn process_block(&mut self, out: &mut [f32]) {
        let mut pos = 0usize;
        let len = out.len();

        // 1. Drain any remaining impact contact transient samples (at most 3..256 samples).
        while pos < len && self.transient_samples_remaining > 0 {
            out[pos] = self.process_sample_with_excitation(0.0);
            pos += 1;
        }
        if pos >= len {
            return;
        }

        // 2. Fast silence bypass once all modes have decayed and flushed.
        if self.all_states_zero() {
            out[pos..].fill(0.0);
            return;
        }

        // 3. Register-resident 16-sample transposed hybrid SoA ring-out kernel.
        //    Each 16-sample sub-block accumulates 8 modes across 4 NEON f32x4 vectors
        //    with zero horizontal reductions, then anchors exact f64 state via `step16`.
        let mut r64 = self.re;
        let mut i64 = self.im;
        let step_dc = self.step16_dc;
        let step_ds = self.step16_ds;

        let tail = &mut out[pos..];
        let mut chunks = tail.chunks_exact_mut(MODAL_TRANSPOSED_STEP);
        let mut sub_count = 0usize;
        for sub in chunks.by_ref() {
            let mut y = [0.0_f32; MODAL_TRANSPOSED_STEP];
            for m in 0..MODAL_MODE_COUNT {
                let rm = r64[m] as f32;
                let im_m = i64[m] as f32;
                let dc = &self.p16_dc_t[m];
                let ds = &self.p16_ds_t[m];
                for k in 0..MODAL_TRANSPOSED_STEP {
                    y[k] = fmadd_f32(rm, ds[k], fmadd_f32(im_m, dc[k], y[k]));
                }
            }
            fast_tanh_slice(&y, sub);

            for m in 0..MODAL_MODE_COUNT {
                let nr = fmadd_f64(r64[m], step_dc[m], -i64[m] * step_ds[m]);
                let ni = fmadd_f64(r64[m], step_ds[m], i64[m] * step_dc[m]);
                r64[m] = nr;
                i64[m] = ni;
            }
            sub_count += 1;
            // Periodic denormal/NaN flush every 32 samples (2 x 16): even at extreme r = 0.45,
            // 1e-14 * 0.45^32 ~= 8e-26 >> f32::MIN_POSITIVE regardless of |sin(k * w)|.
            if sub_count & 1 == 0 {
                for m in 0..MODAL_MODE_COUNT {
                    r64[m] = flush_modal_state(r64[m]);
                    i64[m] = flush_modal_state(i64[m]);
                }
            }
        }

        // 4. Tail (< 16 samples) via exact f64 1-sample coupled-form phasor.
        let rem = chunks.into_remainder();
        if !rem.is_empty() {
            let dc1 = self.dc;
            let ds1 = self.ds;
            let mut y_rem = [0.0_f32; MODAL_TRANSPOSED_STEP];
            for (k, slot) in y_rem.iter_mut().take(rem.len()).enumerate() {
                let _ = k;
                let mut sum = 0.0_f64;
                for m in 0..MODAL_MODE_COUNT {
                    let nr = fmadd_f64(r64[m], dc1[m], -i64[m] * ds1[m]);
                    let ni = fmadd_f64(r64[m], ds1[m], i64[m] * dc1[m]);
                    r64[m] = nr;
                    i64[m] = ni;
                    sum += ni;
                }
                *slot = sum as f32;
            }
            fast_tanh_slice(&y_rem[..rem.len()], rem);
        }

        for m in 0..MODAL_MODE_COUNT {
            self.re[m] = flush_modal_state(r64[m]);
            self.im[m] = flush_modal_state(i64[m]);
        }
    }

    /// Fill `out` with synthesized mono samples driven by per-sample `external_excitation`.
    /// Zero heap allocations; keeps the 8-mode SoA phasor state register-resident across
    /// 64-sample inner blocks with branchless Padé `tanh` and block-boundary denormal flush.
    pub fn process_block_with_excitation(&mut self, external_excitation: &[f32], out: &mut [f32]) {
        let len = external_excitation.len().min(out.len());
        let mut pos = 0usize;

        while pos < len && self.transient_samples_remaining > 0 {
            out[pos] = self.process_sample_with_excitation(external_excitation[pos]);
            pos += 1;
        }
        if pos >= len {
            return;
        }

        let dc = self.dc;
        let ds = self.ds;
        let inj = self.inj;
        let mut r64 = self.re;
        let mut i64 = self.im;
        let mut raw = [0.0_f32; 64];

        while pos < len {
            let chunk = (len - pos).min(64);
            let ext_slice = &external_excitation[pos..pos + chunk];
            for (s, &ext_f32) in ext_slice.iter().enumerate() {
                let ext = f64::from(sanitize_f32(ext_f32, 0.0).clamp(-4.0, 4.0));
                let mut sum = 0.0_f64;
                for m in 0..MODAL_MODE_COUNT {
                    let r_in = fmadd_f64(r64[m], 1.0, inj[m] * ext);
                    let i_in = i64[m];
                    let nr = fmadd_f64(r_in, dc[m], -i_in * ds[m]);
                    let ni = fmadd_f64(r_in, ds[m], i_in * dc[m]);
                    r64[m] = nr;
                    i64[m] = ni;
                    sum += ni;
                }
                raw[s] = sum as f32;
            }
            fast_tanh_slice(&raw[..chunk], &mut out[pos..pos + chunk]);
            for m in 0..MODAL_MODE_COUNT {
                r64[m] = flush_modal_state(r64[m]);
                i64[m] = flush_modal_state(i64[m]);
            }
            pos += chunk;
        }

        self.re = r64;
        self.im = i64;
    }

    /// Instantaneous normalized vibrational energy across all modal states.
    #[must_use]
    pub fn energy(&self) -> f32 {
        let mut e = 0.0_f64;
        for m in 0..MODAL_MODE_COUNT {
            // Exact phase-independent squared amplitude bound for coupled-form phasors:
            // (re^2 + im^2) / r^2 equals the direct-form peak^2 invariant at zero crossings.
            e += (self.re[m] * self.re[m] + self.im[m] * self.im[m]) * self.inv_r_sq[m];
        }
        e as f32
    }

    /// Returns `true` when both transient excitation and resonator state energy have decayed below `threshold`.
    #[must_use]
    pub fn is_silent(&self, threshold: f32) -> bool {
        self.transient_samples_remaining == 0 && self.energy() <= threshold.max(0.0)
    }

    /// Clear all resonator states back to silence.
    pub fn reset(&mut self) {
        self.transient_samples_remaining = 0;
        self.re = [0.0; MODAL_MODE_COUNT];
        self.im = [0.0; MODAL_MODE_COUNT];
    }
}

/// Karplus-Strong fractional-delay digital waveguide string/cable voice.
///
/// Uses a pre-allocated power-of-two ring buffer, 1-pole loop damping lowpass,
/// exact fundamental-phase allpass fractional delay, and pick-position comb filtering
/// to synthesize bowstrings, plucked instruments, steel suspension cables, and laser twangs.
#[derive(Clone, Debug)]
pub struct WaveguideStringVoice {
    sample_rate: f32,
    delay_buf: Vec<f64>,
    delay_mask: usize,
    write_pos: usize,
    excitation_buf: Vec<f64>,
    scratch_buf: Vec<f64>,
    excitation_len: usize,
    excitation_pos: usize,
    frequency_hz: f32,
    int_delay: usize,
    lp_alpha: f64,
    lp_y1: f64,
    ap_coeff: f64,
    ap_x1: f64,
    ap_y1: f64,
    loop_gain: f64,
    dc_x1: f64,
    dc_y1: f64,
    rng: DeterministicRng,
}

impl WaveguideStringVoice {
    /// Construct a pre-allocated waveguide string/cable voice (supports pitches down to ~25 Hz).
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize_f32(sample_rate, 48_000.0).clamp(8_000.0, 192_000.0);
        let min_len = ((sr / 20.0).ceil() as usize) + 16;
        let cap = min_len.next_power_of_two();
        let mut voice = Self {
            sample_rate: sr,
            delay_buf: vec![0.0; cap],
            delay_mask: cap - 1,
            write_pos: 0,
            excitation_buf: vec![0.0; cap],
            scratch_buf: vec![0.0; cap],
            excitation_len: 0,
            excitation_pos: 0,
            frequency_hz: 220.0,
            int_delay: 100,
            lp_alpha: 0.25,
            lp_y1: 0.0,
            ap_coeff: 0.0,
            ap_x1: 0.0,
            ap_y1: 0.0,
            loop_gain: 0.996,
            dc_x1: 0.0,
            dc_y1: 0.0,
            rng: DeterministicRng::new(0x5741_5645_4755_4944),
        };
        voice.configure_tuning(220.0, 0.7, 2.5);
        voice
    }

    /// Configured sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current fundamental pitch in Hz.
    #[must_use]
    pub const fn frequency_hz(&self) -> f32 {
        self.frequency_hz
    }

    /// Update waveguide tuning, loop damping, and feedback decay without clearing ringing state.
    pub fn configure_tuning(&mut self, frequency_hz: f32, brightness: f32, decay_seconds: f32) {
        let sr = f64::from(self.sample_rate);
        let max_freq = (sr * 0.22).min(8_000.0);
        let freq = f64::from(sanitize_f32(frequency_hz, 220.0)).clamp(30.0, max_freq);
        self.frequency_hz = freq as f32;

        let bright = f64::from(sanitize_f32(brightness, 0.7).clamp(0.0, 1.0));
        self.lp_alpha = ((1.0 - bright) * 0.55).clamp(0.0, 0.70);

        let w0 = TAU * freq / sr;
        // Exact closed-form phase delay of H_lp(z) = (1 - a) / (1 - a z^-1) at w0.
        let lp_delay = if self.lp_alpha > 1e-7 {
            let num = self.lp_alpha * w0.sin();
            let den = 1.0 - self.lp_alpha * w0.cos();
            num.atan2(den) / w0
        } else {
            0.0
        };

        let total_delay = sr / freq;
        let max_int_delay = self.delay_mask.saturating_sub(4);
        let remaining = (total_delay - lp_delay).clamp(2.0, (max_int_delay as f64) + 1.0);

        let int_delay = ((remaining - 0.5).floor() as usize).clamp(1, max_int_delay);
        let frac_delay = (remaining - (int_delay as f64)).clamp(0.35, 1.65);

        // Exact phase-matched 1st-order allpass coefficient at fundamental w0:
        // H_ap(z) = (a + z^-1) / (1 + a z^-1) achieves exact delay `frac_delay` at w0.
        let theta = w0 * frac_delay;
        let denom = (0.5 * (w0 + theta)).sin();
        let ap_coeff = if denom.abs() > 1e-7 {
            (0.5 * (w0 - theta)).sin() / denom
        } else {
            (1.0 - frac_delay) / (1.0 + frac_delay)
        };
        self.int_delay = int_delay;
        self.ap_coeff = ap_coeff.clamp(-0.65, 0.65);

        // Target -60 dB RT60 across `decay_seconds`, compensating gently for loop LPF magnitude at w0.
        let decay = f64::from(sanitize_f32(decay_seconds, 2.5)).clamp(0.05, 15.0);
        let lp_mag = if self.lp_alpha > 1e-7 {
            (1.0 - self.lp_alpha)
                / (1.0 - 2.0 * self.lp_alpha * w0.cos() + self.lp_alpha * self.lp_alpha).sqrt()
        } else {
            1.0
        };
        let desired_loop = 10.0_f64.powf(-3.0 / (freq * decay).max(1.0));
        self.loop_gain = (desired_loop / lp_mag.max(0.25)).clamp(0.75, 0.9998);
    }

    /// Pluck or strike the waveguide string/cable with pick-position comb filtering.
    ///
    /// - `frequency_hz`: fundamental frequency in Hz
    /// - `velocity`: normalized excitation amplitude (`0.0..=1.0`)
    /// - `brightness`: `0.0` (warm nylon/muted) to `1.0` (bright steel cable)
    /// - `pick_position`: normalized pluck position along string length (`0.05..=0.95`)
    /// - `decay_seconds`: target `-60 dB` ring duration
    pub fn pluck(
        &mut self,
        frequency_hz: f32,
        velocity: f32,
        brightness: f32,
        pick_position: f32,
        decay_seconds: f32,
    ) {
        let vel = f64::from(sanitize_f32(velocity, 0.0).clamp(0.0, 1.0));
        if vel <= 1e-5 {
            return;
        }
        self.configure_tuning(frequency_hz, brightness, decay_seconds);

        let period_samples = f64::from(self.sample_rate) / f64::from(self.frequency_hz);
        let burst_len = (period_samples.round() as usize).clamp(4, self.delay_mask);
        let pick = f64::from(sanitize_f32(pick_position, 0.25).clamp(0.05, 0.95));
        let comb_offset = ((period_samples * pick).round() as usize).clamp(1, burst_len - 1);

        // Write raw filtered noise burst into `scratch_buf[0..burst_len]`.
        let mut prev_lp = 0.0;
        let bright = f64::from(sanitize_f32(brightness, 0.7).clamp(0.0, 1.0));
        let exc_lp = ((1.0 - bright) * 0.45).clamp(0.0, 0.65);
        for i in 0..burst_len {
            let raw = self.rng.next_bipolar_f64();
            prev_lp = (1.0 - exc_lp) * raw + exc_lp * prev_lp;
            self.scratch_buf[i] = prev_lp;
        }

        // Apply circular pick-position comb filter across one string period:
        // e[i] = raw[i] - raw[(i + L - comb_offset) % L] suppresses harmonics near k / pick_position.
        for i in 0..burst_len {
            let delayed_idx = (i + burst_len - comb_offset) % burst_len;
            self.excitation_buf[i] = self.scratch_buf[i] - self.scratch_buf[delayed_idx];
        }

        // Normalize RMS & remove DC residual so loop energy never drifts.
        let mut mean = 0.0;
        let mut sum_sq = 0.0_f64;
        for &s in &self.excitation_buf[..burst_len] {
            mean += s;
            sum_sq += s * s;
        }
        mean /= burst_len as f64;
        let rms = (sum_sq / (burst_len as f64)).sqrt().max(1e-6);
        let gain = (vel * 0.35) / rms;
        for s in &mut self.excitation_buf[..burst_len] {
            *s = ((*s - mean) * gain).clamp(-0.95, 0.95);
        }

        self.excitation_len = burst_len;
        self.excitation_pos = 0;
    }

    /// Advance the waveguide by one sample and return a bounded float in `[-1.0, 1.0]`.
    #[inline]
    pub fn process_sample(&mut self) -> f32 {
        let exc = if self.excitation_pos < self.excitation_len {
            let s = self.excitation_buf[self.excitation_pos];
            self.excitation_pos += 1;
            s
        } else {
            0.0
        };

        let read_idx = self.write_pos.wrapping_sub(self.int_delay) & self.delay_mask;
        let delayed = self.delay_buf[read_idx];

        // 1-pole loop damping lowpass.
        let lp_out = (1.0 - self.lp_alpha) * delayed + self.lp_alpha * self.lp_y1;
        self.lp_y1 = lp_out;

        // 1st-order allpass fractional delay.
        let ap_out = self.ap_coeff * lp_out + self.ap_x1 - self.ap_coeff * self.ap_y1;
        self.ap_x1 = lp_out;
        self.ap_y1 = ap_out;

        let loop_sample = (exc + ap_out * self.loop_gain).clamp(-2.0, 2.0);
        self.delay_buf[self.write_pos] = loop_sample;
        self.write_pos = (self.write_pos + 1) & self.delay_mask;

        // Gentle DC blocker on the output tap (outside loop so phase tuning stays exact).
        let out = loop_sample - self.dc_x1 + 0.996 * self.dc_y1;
        self.dc_x1 = loop_sample;
        self.dc_y1 = out;

        (out.tanh() as f32).clamp(-1.0, 1.0)
    }

    /// Render a mono audio block into `out`. Zero heap allocations.
    pub fn process_block(&mut self, out: &mut [f32]) {
        for sample in out.iter_mut() {
            *sample = self.process_sample();
        }
    }

    /// Reset all waveguide delay lines and filter memory to silence.
    pub fn reset(&mut self) {
        self.delay_buf.fill(0.0);
        self.write_pos = 0;
        self.excitation_len = 0;
        self.excitation_pos = 0;
        self.lp_y1 = 0.0;
        self.ap_x1 = 0.0;
        self.ap_y1 = 0.0;
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct RaindropVoice {
    active: bool,
    phase: f64,
    freq_hz: f64,
    chirp_per_sample: f64,
    amp: f64,
    decay_mul: f64,
}

/// Zero-sample procedural atmosphere & mechanical turbulence synthesizer.
///
/// Combines:
/// - Stochastic Poisson raindrop bubble/droplet chirps (Minnaert bubble acoustics) + rain sheet bed
/// - 3-pole Paul-Kellet pink-noise gusting wind + resonant bandpass wind whistling
/// - Engine/propeller firing rumble & aerodynamic turbulence layer
#[derive(Clone, Debug)]
pub struct ProceduralAtmosphereFoley {
    sample_rate: f32,
    pub rain_intensity: f32,
    pub wind_speed_mps: f32,
    pub engine_rpm: f32,
    pub turbulence: f32,
    droplets: [RaindropVoice; MAX_RAINDROP_VOICES],
    rain_bed_lp: f64,
    pink_b0: f64,
    pink_b1: f64,
    pink_b2: f64,
    gust_phase_a: f64,
    gust_phase_b: f64,
    whistle_z1: f64,
    whistle_z2: f64,
    engine_phase: f64,
    turb_lp: f64,
    rng: DeterministicRng,
}

impl ProceduralAtmosphereFoley {
    /// Construct a procedural weather and turbulence synthesizer at `sample_rate` Hz.
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize_f32(sample_rate, 48_000.0).clamp(8_000.0, 192_000.0);
        Self {
            sample_rate: sr,
            rain_intensity: 0.0,
            wind_speed_mps: 0.0,
            engine_rpm: 0.0,
            turbulence: 0.0,
            droplets: [RaindropVoice::default(); MAX_RAINDROP_VOICES],
            rain_bed_lp: 0.0,
            pink_b0: 0.0,
            pink_b1: 0.0,
            pink_b2: 0.0,
            gust_phase_a: 0.0,
            gust_phase_b: 0.0,
            whistle_z1: 0.0,
            whistle_z2: 0.0,
            engine_phase: 0.0,
            turb_lp: 0.0,
            rng: DeterministicRng::new(0x4154_4D4F_535F_464F),
        }
    }

    /// Update atmospheric and engine synthesis parameters cleanly.
    pub fn set_parameters(
        &mut self,
        rain_intensity: f32,
        wind_speed_mps: f32,
        engine_rpm: f32,
        turbulence: f32,
    ) {
        self.rain_intensity = sanitize_f32(rain_intensity, 0.0).clamp(0.0, 1.0);
        self.wind_speed_mps = sanitize_f32(wind_speed_mps, 0.0).clamp(0.0, 80.0);
        self.engine_rpm = sanitize_f32(engine_rpm, 0.0).clamp(0.0, 18_000.0);
        self.turbulence = sanitize_f32(turbulence, 0.0).clamp(0.0, 1.0);
    }

    fn spawn_raindrop(&mut self, intensity: f64) {
        // Find free slot or steal the quietest active voice.
        let mut target_idx = 0;
        let mut lowest_amp = f64::INFINITY;
        for (i, d) in self.droplets.iter().enumerate() {
            if !d.active {
                target_idx = i;
                break;
            }
            if d.amp < lowest_amp {
                lowest_amp = d.amp;
                target_idx = i;
            }
        }

        let u_freq = self.rng.next_unit_f64();
        let u_dur = self.rng.next_unit_f64();
        let u_amp = self.rng.next_unit_f64();

        let sr = f64::from(self.sample_rate);
        let freq_hz = (550.0 + u_freq * 3200.0).min(sr * 0.40);
        let duration_secs = 0.004 + u_dur * 0.014;
        // Minnaert bubble upward chirp (+22% over lifetime).
        let chirp_per_sample = 1.0 + 0.22 / (duration_secs * sr);
        let decay_mul = (-4.5 / (duration_secs * sr)).exp();

        self.droplets[target_idx] = RaindropVoice {
            active: true,
            phase: 0.0,
            freq_hz,
            chirp_per_sample,
            amp: (0.04 + 0.14 * u_amp) * (0.35 + 0.65 * intensity),
            decay_mul,
        };
    }

    /// Synthesize one mono sample in `[-1.0, 1.0]`.
    pub fn process_sample(&mut self) -> f32 {
        let sr = f64::from(self.sample_rate);
        let dt = 1.0 / sr;
        let white = self.rng.next_bipolar_f64();

        // 1. Stochastic Poisson raindrop bubble generator + continuous rain bed.
        let rain = f64::from(self.rain_intensity.clamp(0.0, 1.0));
        let mut rain_out = 0.0;
        if rain > 1e-4 {
            let lambda_per_sample = (rain * rain * 220.0) * dt;
            if self.rng.next_unit_f64() < (1.0 - (-lambda_per_sample).exp()) {
                self.spawn_raindrop(rain);
            }
            for drop in &mut self.droplets {
                if !drop.active {
                    continue;
                }
                drop.phase = (drop.phase + TAU * drop.freq_hz * dt) % TAU;
                rain_out += drop.phase.sin() * drop.amp;
                drop.freq_hz = (drop.freq_hz * drop.chirp_per_sample).min(sr * 0.44);
                drop.amp *= drop.decay_mul;
                if drop.amp < 1e-4 {
                    drop.active = false;
                }
            }
            let bed_alpha = (2400.0 * TAU * dt).clamp(0.01, 0.7);
            self.rain_bed_lp += bed_alpha * (white - self.rain_bed_lp);
            rain_out += self.rain_bed_lp * rain.powf(1.3) * 0.14;
        }

        // 2. Pink noise wind + resonant gust whistling.
        let wind = f64::from(self.wind_speed_mps.clamp(0.0, 80.0));
        let mut wind_out = 0.0;
        if wind > 0.05 {
            self.pink_b0 = 0.99765 * self.pink_b0 + white * 0.0990460;
            self.pink_b1 = 0.96300 * self.pink_b1 + white * 0.2965164;
            self.pink_b2 = 0.57000 * self.pink_b2 + white * 1.0526913;
            let pink = (self.pink_b0 + self.pink_b1 + self.pink_b2 + white * 0.1848) * 0.12;

            self.gust_phase_a = (self.gust_phase_a + TAU * 0.19 * dt) % TAU;
            self.gust_phase_b = (self.gust_phase_b + TAU * 0.07 * dt) % TAU;
            let gust = 0.55 + 0.30 * self.gust_phase_a.sin() + 0.15 * self.gust_phase_b.cos();
            let wind_norm = (wind / 25.0).clamp(0.0, 1.5);

            // Constant-0-dB-peak bandpass whistle formant driven by wind speed.
            let whistle_hz = (180.0 + wind * 24.0 * gust).clamp(80.0, sr * 0.40);
            let w0 = TAU * whistle_hz * dt;
            let q = 4.0 + 4.5 * wind_norm.min(1.0);
            let alpha = w0.sin() / (2.0 * q);
            let a0 = 1.0 + alpha;
            let b0 = alpha / a0;
            let b2 = -alpha / a0;
            let a1 = (-2.0 * w0.cos()) / a0;
            let a2 = (1.0 - alpha) / a0;
            let whistle = b0 * white + self.whistle_z1;
            self.whistle_z1 = -a1 * whistle + self.whistle_z2;
            self.whistle_z2 = b2 * white - a2 * whistle;

            wind_out = (pink * 0.7 + whistle * 0.35) * wind_norm * gust * 0.45;
        }

        // 3. Engine cadence rumble + aerodynamic turbulence.
        let rpm = f64::from(self.engine_rpm.clamp(0.0, 18_000.0));
        let turb = f64::from(self.turbulence.clamp(0.0, 1.0));
        let mut mech_out = 0.0;
        if rpm > 1.0 {
            let firing_hz = ((rpm / 60.0) * 2.0).clamp(10.0, sr * 0.25);
            self.engine_phase = (self.engine_phase + firing_hz * dt).fract();
            let saw = self.engine_phase * 2.0 - 1.0;
            let sub = (self.engine_phase * TAU).sin();
            mech_out += (0.55 * sub + 0.25 * saw) * (rpm / 6000.0).clamp(0.15, 0.45);
        }
        if turb > 1e-4 {
            let turb_alpha = (350.0 * TAU * dt).clamp(0.005, 0.5);
            self.turb_lp += turb_alpha * (white - self.turb_lp);
            mech_out += self.turb_lp * turb * 0.35;
        }

        let total = rain_out + wind_out + mech_out;
        (total.tanh() as f32).clamp(-1.0, 1.0)
    }

    /// Fill `out` with synthesized mono atmosphere samples in `[-1.0, 1.0]`. Zero heap allocations.
    pub fn process_block(&mut self, out: &mut [f32]) {
        for sample in out.iter_mut() {
            *sample = self.process_sample();
        }
    }

    /// Reset internal droplet voices and filter states.
    pub fn reset(&mut self) {
        self.droplets = [RaindropVoice::default(); MAX_RAINDROP_VOICES];
        self.rain_bed_lp = 0.0;
        self.pink_b0 = 0.0;
        self.pink_b1 = 0.0;
        self.pink_b2 = 0.0;
        self.whistle_z1 = 0.0;
        self.whistle_z2 = 0.0;
        self.turb_lp = 0.0;
    }
}

/// Geometric acoustic portal, wall-transmission, and UTD edge-diffraction occlusion state.
///
/// Mirrors UE 5.9 `AudioGameplayVolume` (`UFilterVolumeComponent` / `FProxyMutator_Filter`)
/// combined with Uniform Theory of Diffraction (UTD) detour attenuation.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct AcousticOcclusionState {
    pub direct_occluded: bool,
    pub occlusion_factor: f32,
    pub wall_count: u8,
    pub wall_thickness_m: f32,
    pub diffraction_angle_rad: f32,
    pub diffraction_detour_m: f32,
    pub portal_openness: f32,
    pub material_absorption: f32,
}

impl Default for AcousticOcclusionState {
    fn default() -> Self {
        Self::unobstructed()
    }
}

impl AcousticOcclusionState {
    /// Unobstructed open-air / open-portal acoustic path.
    #[must_use]
    pub const fn unobstructed() -> Self {
        Self {
            direct_occluded: false,
            occlusion_factor: 0.0,
            wall_count: 0,
            wall_thickness_m: 0.0,
            diffraction_angle_rad: 0.0,
            diffraction_detour_m: 0.0,
            portal_openness: 1.0,
            material_absorption: 0.0,
        }
    }

    /// Acoustic path blocked by a single concrete/brick wall with slight edge diffraction.
    #[must_use]
    pub const fn behind_wall(wall_thickness_m: f32, diffraction_angle_rad: f32) -> Self {
        Self {
            direct_occluded: true,
            occlusion_factor: 0.65,
            wall_count: 1,
            wall_thickness_m,
            diffraction_angle_rad,
            diffraction_detour_m: 1.5,
            portal_openness: 0.0,
            material_absorption: 0.75,
        }
    }

    /// Compute effective monotonic severity scalar in `[0.0, 1.0)` driving attenuation & LPF cutoff.
    #[must_use]
    pub fn effective_severity(&self) -> f32 {
        let occ_raw = sanitize_f32(self.occlusion_factor, 0.0).clamp(0.0, 1.0);
        let occ = if self.direct_occluded {
            occ_raw.max(0.15)
        } else {
            occ_raw
        };

        let thickness = sanitize_f32(self.wall_thickness_m, 0.0).clamp(0.0, 10.0);
        let absorption = sanitize_f32(self.material_absorption, 0.0).clamp(0.0, 1.0);
        let wall_block =
            (f32::from(self.wall_count) * 0.22 + thickness * 0.16) * (0.35 + 0.65 * absorption);

        let angle = sanitize_f32(self.diffraction_angle_rad, 0.0).clamp(0.0, std::f32::consts::PI);
        let detour = sanitize_f32(self.diffraction_detour_m, 0.0).clamp(0.0, 50.0);
        let diff_block = (angle / std::f32::consts::PI) * 0.45 + (detour / 15.0) * 0.25;

        let openness = sanitize_f32(self.portal_openness, 1.0).clamp(0.0, 1.0);
        let portal_atten = 1.0 - 0.70 * openness;

        let raw = (occ + wall_block + diff_block) * portal_atten;
        if raw <= 0.0 {
            0.0
        } else {
            (raw / (1.0 + raw)).clamp(0.0, 0.9999)
        }
    }

    /// Linear direct-path gain attenuation derived from occlusion, wall transmission, and diffraction.
    #[must_use]
    pub fn direct_gain(&self) -> f32 {
        let sev = self.effective_severity();
        (1.0 - 0.85 * sev).clamp(0.05, 1.0)
    }
}

/// Compute monotonic geometric acoustic low-pass cutoff frequency in Hz from [`AcousticOcclusionState`].
///
/// Guarantees:
/// - Unobstructed line-of-sight returns `min(0.45 * sample_rate, 20_000.0)` Hz.
/// - Increasing occlusion, wall count/thickness, material absorption, or diffraction angle/detour
///   monotonically lowers the cutoff down toward `180.0` Hz.
/// - Opening a portal (`portal_openness` increasing toward `1.0`) monotonically raises the cutoff.
#[must_use]
pub fn compute_acoustic_occlusion_cutoff_hz(
    state: &AcousticOcclusionState,
    sample_rate: f32,
) -> f32 {
    let sr = sanitize_f32(sample_rate, 48_000.0).clamp(8_000.0, 192_000.0);
    let max_cutoff = (sr * 0.45).clamp(250.0, 20_000.0);
    let min_cutoff = 180.0_f32.min(max_cutoff);
    let severity = state.effective_severity();
    max_cutoff * (min_cutoff / max_cutoff).powf(severity)
}

/// Stateful real-time acoustic occlusion and portal diffraction low-pass filter.
#[derive(Clone, Copy, Debug)]
pub struct AcousticOcclusionFilter {
    sample_rate: f32,
    lp_state: f32,
    smoothed_gain: f32,
}

impl AcousticOcclusionFilter {
    /// Construct an acoustic occlusion filter initialized to unity unobstructed pass-through.
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate: sanitize_f32(sample_rate, 48_000.0).clamp(8_000.0, 192_000.0),
            lp_state: 0.0,
            smoothed_gain: 1.0,
        }
    }

    /// Apply geometric occlusion low-pass filtering and gain attenuation to `block` in place.
    pub fn process_block(&mut self, state: &AcousticOcclusionState, block: &mut [f32]) {
        let cutoff = compute_acoustic_occlusion_cutoff_hz(state, self.sample_rate);
        let target_gain = state.direct_gain();
        let dt = 1.0 / self.sample_rate;
        let rc = 1.0 / (std::f32::consts::TAU * cutoff);
        let alpha = (dt / (rc + dt)).clamp(0.001, 1.0);
        let slew = 0.015_f32;

        for sample in block.iter_mut() {
            let x = sanitize_f32(*sample, 0.0);
            self.lp_state += alpha * (x - self.lp_state);
            self.smoothed_gain += slew * (target_gain - self.smoothed_gain);
            *sample = (self.lp_state * self.smoothed_gain).clamp(-1.0, 1.0);
        }
    }

    /// Reset internal filter memory.
    pub fn reset(&mut self) {
        self.lp_state = 0.0;
        self.smoothed_gain = 1.0;
    }
}

/// A sub-buffer sample-accurate scheduled audio event mirroring UE 5.9 `Metasound::FTrigger`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ScheduledBlockTrigger<T> {
    /// Sample offset within the target audio block (`0..block_len`) when due in the current block,
    /// or total samples remaining until execution across future blocks.
    pub samples_until_trigger: u64,
    /// Sequence tie-breaker preserving FIFO order when two triggers land on the exact same sample.
    sequence: u64,
    /// User/Foley event payload.
    pub payload: T,
}

/// Operation emitted in exact chronological sample order by [`MetaSoundTriggerScheduler::execute_block_steps`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum BlockExecutionStep<'a, T> {
    /// Render contiguous audio frames `[start..end)` with no intervening triggers.
    RenderSlice { start: usize, end: usize },
    /// Fire scheduled trigger `payload` at exact sub-buffer frame index `sample_offset`.
    Trigger {
        sample_offset: usize,
        payload: &'a T,
    },
}

/// Sample-accurate sub-buffer trigger scheduler mirroring UE 5.9 `Metasound::FTrigger`.
///
/// Sorts scheduled events by sample offset and splits audio blocks cleanly into contiguous
/// pre-trigger / post-trigger rendering spans so rapid gunfire, `240 BPM` rhythms, and
/// multi-shard fractures never quantize to coarse game-frame boundaries.
#[derive(Clone, Debug)]
pub struct MetaSoundTriggerScheduler<T> {
    triggers: Vec<ScheduledBlockTrigger<T>>,
    next_sequence: u64,
}

impl<T> Default for MetaSoundTriggerScheduler<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> MetaSoundTriggerScheduler<T> {
    /// Create a new empty sample-accurate trigger scheduler.
    #[must_use]
    pub fn new() -> Self {
        Self {
            triggers: Vec::with_capacity(32),
            next_sequence: 0,
        }
    }

    /// Number of queued (current + future) triggers.
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.triggers.len()
    }

    /// Schedule a trigger at exact `sample_offset_in_block` (or `samples_until_trigger` samples from block start).
    pub fn schedule_at_sample_offset(&mut self, sample_offset_in_block: u64, payload: T) {
        let seq = self.next_sequence;
        self.next_sequence = self.next_sequence.wrapping_add(1);

        let item = ScheduledBlockTrigger {
            samples_until_trigger: sample_offset_in_block,
            sequence: seq,
            payload,
        };
        let insert_idx = self.triggers.partition_point(|existing| {
            (existing.samples_until_trigger, existing.sequence)
                <= (item.samples_until_trigger, item.sequence)
        });
        self.triggers.insert(insert_idx, item);
    }

    /// Schedule periodic triggers across `horizon_samples` starting at `initial_offset_samples` for a given `bpm`.
    pub fn schedule_bpm_grid(
        &mut self,
        bpm: f32,
        sample_rate: f32,
        initial_offset_samples: f64,
        horizon_samples: u64,
        mut make_payload: impl FnMut(usize) -> T,
    ) {
        let safe_bpm = sanitize_f32(bpm, 120.0).clamp(1.0, 2000.0);
        let safe_sr = sanitize_f32(sample_rate, 48_000.0).clamp(8_000.0, 192_000.0);
        let period_samples = (60.0 / f64::from(safe_bpm)) * f64::from(safe_sr);

        let mut pos = initial_offset_samples.max(0.0);
        let mut beat_idx = 0usize;
        while (pos.round() as u64) < horizon_samples {
            let offset = pos.round() as u64;
            let payload = make_payload(beat_idx);
            self.schedule_at_sample_offset(offset, payload);
            pos += period_samples;
            beat_idx += 1;
        }
    }

    /// Execute one audio block of `block_len` frames over mutable DSP `state` with sample-accurate segmentation.
    ///
    /// For every due trigger (`sample_offset < block_len`), `render_slice(state, start, end)` is invoked
    /// for samples preceding `sample_offset`, then `on_trigger(state, sample_offset, &payload)` fires at
    /// the exact sample boundary, and finally `render_slice(state, last_offset, block_len)` renders the tail.
    /// Future triggers automatically decrement by `block_len` (`FTrigger::AdvanceBlock` semantics).
    pub fn execute_block<S>(
        &mut self,
        block_len: usize,
        state: &mut S,
        mut on_trigger: impl FnMut(&mut S, usize, &T),
        mut render_slice: impl FnMut(&mut S, usize, usize),
    ) {
        self.execute_block_steps(block_len, |step| match step {
            BlockExecutionStep::RenderSlice { start, end } => render_slice(state, start, end),
            BlockExecutionStep::Trigger {
                sample_offset,
                payload,
            } => on_trigger(state, sample_offset, payload),
        });
    }

    /// Execute one audio block emitting ordered [`BlockExecutionStep`] events (`RenderSlice` / `Trigger`).
    pub fn execute_block_steps(
        &mut self,
        block_len: usize,
        mut on_step: impl FnMut(BlockExecutionStep<'_, T>),
    ) {
        let block_len_u64 = block_len as u64;
        let due_count = self
            .triggers
            .partition_point(|t| t.samples_until_trigger < block_len_u64);

        let mut cursor = 0usize;
        for trig in &self.triggers[..due_count] {
            let offset = trig.samples_until_trigger as usize;
            if offset > cursor {
                on_step(BlockExecutionStep::RenderSlice {
                    start: cursor,
                    end: offset,
                });
                cursor = offset;
            }
            on_step(BlockExecutionStep::Trigger {
                sample_offset: offset,
                payload: &trig.payload,
            });
        }

        if cursor < block_len {
            on_step(BlockExecutionStep::RenderSlice {
                start: cursor,
                end: block_len,
            });
        }

        // Remove executed triggers and advance future triggers by `block_len`.
        if due_count > 0 {
            self.triggers.drain(0..due_count);
        }
        for trig in &mut self.triggers {
            trig.samples_until_trigger -= block_len_u64;
        }
    }

    /// Clear all scheduled triggers.
    pub fn clear(&mut self) {
        self.triggers.clear();
    }
}

impl<T: fmt::Display> fmt::Display for ScheduledBlockTrigger<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Trigger(offset={}, payload={})",
            self.samples_until_trigger, self.payload
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modal_all_six_presets_produce_bounded_finite_nonzero_samples() {
        let sr = 48_000.0;
        for preset in SurfaceMaterialModalPreset::ALL {
            let mut bank = ModalResonatorBank::new(sr, preset);
            bank.trigger_impact(0.9, 1.0);

            let mut block = vec![0.0_f32; 4096];
            bank.process_block(&mut block);

            let mut max_abs = 0.0_f32;
            for &s in &block {
                assert!(
                    s.is_finite(),
                    "preset {preset:?} produced non-finite sample"
                );
                assert!(
                    (-1.0..=1.0).contains(&s),
                    "preset {preset:?} exceeded [-1, 1]: {s}"
                );
                max_abs = max_abs.max(s.abs());
            }
            assert!(
                max_abs > 0.02,
                "preset {preset:?} produced unexpectedly weak output: {max_abs}"
            );
        }
    }

    #[test]
    fn modal_transposed_block_matches_scalar_reference() {
        let sr = 48_000.0;
        let len = 519; // spans transient + multiple 16-sample sub-blocks + non-aligned tail
        for preset in SurfaceMaterialModalPreset::ALL {
            let mut block_bank = ModalResonatorBank::new(sr, preset);
            let mut scalar_bank = ModalResonatorBank::new(sr, preset);
            block_bank.trigger_impact(0.9, 1.0);
            scalar_bank.trigger_impact(0.9, 1.0);

            let mut block = vec![0.0_f32; len];
            block_bank.process_block(&mut block);

            let mut max_err = 0.0_f32;
            for (i, &got) in block.iter().enumerate() {
                let want = scalar_bank.process_sample();
                let err = (got - want).abs();
                max_err = max_err.max(err);
                assert!(
                    err < 1e-4,
                    "preset {preset:?} sample {i}: transposed={got} scalar={want} err={err}"
                );
            }
            assert!(max_err < 1e-4);
            assert!(
                (block_bank.energy() - scalar_bank.energy()).abs() < 1e-5,
                "preset {preset:?} energy drift: {} vs {}",
                block_bank.energy(),
                scalar_bank.energy()
            );
        }
    }

    #[test]
    fn modal_resonator_decays_to_silence_after_excitation() {
        let mut bank = ModalResonatorBank::new(48_000.0, SurfaceMaterialModalPreset::HollowWood);
        bank.trigger_impact(1.0, 1.0);

        let mut block = vec![0.0_f32; 48_000 * 3]; // 3.0 seconds
        bank.process_block(&mut block);

        let tail_peak = block[48_000 * 2..]
            .iter()
            .fold(0.0_f32, |acc, &s| acc.max(s.abs()));
        assert!(
            tail_peak < 1e-3,
            "wood resonator tail failed to decay: {tail_peak}"
        );
        assert!(
            bank.is_silent(1e-5),
            "resonator energy still elevated: {}",
            bank.energy()
        );
    }

    #[test]
    fn modal_size_scaling_shifts_pitch_down_for_larger_objects() {
        let mut small =
            ModalResonatorBank::new(48_000.0, SurfaceMaterialModalPreset::TemperedSteel);
        let mut large =
            ModalResonatorBank::new(48_000.0, SurfaceMaterialModalPreset::TemperedSteel);
        small.trigger_impact(0.85, 0.5);
        large.trigger_impact(0.85, 2.0);

        let mut buf_small = vec![0.0_f32; 4096];
        let mut buf_large = vec![0.0_f32; 4096];
        small.process_block(&mut buf_small);
        large.process_block(&mut buf_large);

        let zc_small = buf_small
            .windows(2)
            .filter(|w| w[0] <= 0.0 && w[1] > 0.0)
            .count();
        let zc_large = buf_large
            .windows(2)
            .filter(|w| w[0] <= 0.0 && w[1] > 0.0)
            .count();
        assert!(
            zc_small > zc_large * 2,
            "smaller steel object should ring higher than larger object (zc_small={zc_small}, zc_large={zc_large})"
        );
    }

    #[test]
    fn modal_velocity_brightens_high_modes_and_scales_amplitude() {
        let mut soft = ModalResonatorBank::new(48_000.0, SurfaceMaterialModalPreset::CeramicTile);
        let mut hard = ModalResonatorBank::new(48_000.0, SurfaceMaterialModalPreset::CeramicTile);
        soft.trigger_impact(0.15, 1.0);
        hard.trigger_impact(0.95, 1.0);

        let mut buf_soft = vec![0.0_f32; 2048];
        let mut buf_hard = vec![0.0_f32; 2048];
        soft.process_block(&mut buf_soft);
        hard.process_block(&mut buf_hard);

        let rms_soft: f32 = (buf_soft.iter().map(|s| s * s).sum::<f32>() / 2048.0).sqrt();
        let rms_hard: f32 = (buf_hard.iter().map(|s| s * s).sum::<f32>() / 2048.0).sqrt();
        assert!(rms_hard > rms_soft * 3.0);

        // High-frequency derivative energy ratio increases on hard hits.
        let hf_soft: f32 = buf_soft
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .sum::<f32>()
            / buf_soft.iter().map(|s| s.abs()).sum::<f32>().max(1e-6);
        let hf_hard: f32 = buf_hard
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .sum::<f32>()
            / buf_hard.iter().map(|s| s.abs()).sum::<f32>().max(1e-6);
        assert!(
            hf_hard > hf_soft,
            "hard hit should exhibit higher HF brightness ratio: soft={hf_soft}, hard={hf_hard}"
        );
    }

    #[test]
    fn waveguide_string_autocorrelation_pitch_accuracy() {
        let sr = 48_000.0_f32;
        for &target_hz in &[110.0_f32, 220.0, 440.0, 659.25] {
            let mut voice = WaveguideStringVoice::new(sr);
            voice.pluck(target_hz, 0.9, 0.85, 0.22, 3.0);

            let mut buf = vec![0.0_f32; 16_384];
            voice.process_block(&mut buf);

            for &s in &buf {
                assert!(s.is_finite() && (-1.0..=1.0).contains(&s));
            }

            // Skip initial attack transient and locate autocorrelation peak near expected lag.
            let start = 2048usize;
            let len = 4096usize;
            let expected_lag = (sr / target_hz).round() as usize;
            let min_lag = (expected_lag as f32 * 0.85).floor() as usize;
            let max_lag = (expected_lag as f32 * 1.15).ceil() as usize;

            let mut best_lag = min_lag;
            let mut best_corr = f64::NEG_INFINITY;
            for lag in min_lag..=max_lag {
                let mut corr = 0.0_f64;
                for i in 0..len {
                    corr += f64::from(buf[start + i]) * f64::from(buf[start + i + lag]);
                }
                if corr > best_corr {
                    best_corr = corr;
                    best_lag = lag;
                }
            }

            let est_hz = sr / (best_lag as f32);
            let rel_err = (est_hz - target_hz).abs() / target_hz;
            assert!(
                rel_err < 0.015,
                "waveguide pitch mismatch for {target_hz} Hz: estimated {est_hz} Hz (lag={best_lag}, expected={expected_lag})"
            );
        }
    }

    #[test]
    fn waveguide_pick_position_comb_shapes_harmonic_spectrum() {
        let mut bridge_pluck = WaveguideStringVoice::new(48_000.0);
        let mut mid_pluck = WaveguideStringVoice::new(48_000.0);

        bridge_pluck.pluck(220.0, 0.8, 0.85, 0.08, 2.0);
        mid_pluck.pluck(220.0, 0.8, 0.85, 0.50, 2.0);

        let mut b_buf = vec![0.0_f32; 4096];
        let mut m_buf = vec![0.0_f32; 4096];
        bridge_pluck.process_block(&mut b_buf);
        mid_pluck.process_block(&mut m_buf);

        // Compute spectral ratio (2nd harmonic 440 Hz / fundamental 220 Hz) via DFT:
        // plucking at midpoint (0.50) strongly suppresses even harmonics relative to bridge pluck (0.08).
        let harmonic_mag = |samples: &[f32], freq_hz: f64| -> f64 {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            let w = TAU * freq_hz / 48_000.0;
            for (n, &s) in samples.iter().enumerate().skip(512) {
                let ang = w * (n as f64);
                re += f64::from(s) * ang.cos();
                im -= f64::from(s) * ang.sin();
            }
            (re * re + im * im).sqrt()
        };

        let ratio_bridge = harmonic_mag(&b_buf, 440.0) / harmonic_mag(&b_buf, 220.0).max(1e-6);
        let ratio_mid = harmonic_mag(&m_buf, 440.0) / harmonic_mag(&m_buf, 220.0).max(1e-6);
        assert!(
            ratio_bridge > ratio_mid * 4.0,
            "midpoint pluck should suppress 2nd/1st harmonic ratio: bridge={ratio_bridge}, mid={ratio_mid}"
        );
    }

    #[test]
    fn modal_and_waveguide_sanitize_nan_and_zero_velocity_inputs() {
        let mut bank = ModalResonatorBank::new(f32::NAN, SurfaceMaterialModalPreset::WetConcrete);
        bank.trigger_impact(f32::NAN, f32::INFINITY);
        bank.trigger_impact(0.0, 1.0);
        let mut out = [0.0_f32; 128];
        bank.process_block(&mut out);
        assert!(out.iter().all(|&s| s == 0.0));

        let mut voice = WaveguideStringVoice::new(48_000.0);
        voice.pluck(f32::NAN, 0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN);
        voice.process_block(&mut out);
        assert!(out.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn procedural_atmosphere_rain_wind_engine_stay_bounded_and_nonzero() {
        let mut atmos = ProceduralAtmosphereFoley::new(48_000.0);

        // Silent when all inputs are zero.
        let mut silent_buf = vec![0.0_f32; 256];
        atmos.process_block(&mut silent_buf);
        assert!(silent_buf.iter().all(|&s| s == 0.0));

        // Active rain + wind + engine.
        atmos.set_parameters(0.8, 18.0, 3600.0, 0.6);
        let mut active_buf = vec![0.0_f32; 24_000];
        atmos.process_block(&mut active_buf);

        let mut peak = 0.0_f32;
        for &s in &active_buf {
            assert!(s.is_finite() && (-1.0..=1.0).contains(&s));
            peak = peak.max(s.abs());
        }
        assert!(
            peak > 0.05,
            "atmosphere foley produced insufficient energy: {peak}"
        );
    }

    #[test]
    fn acoustic_diffraction_and_portal_cutoff_monotonicity() {
        let sr = 48_000.0;
        let open = AcousticOcclusionState::unobstructed();
        let open_hz = compute_acoustic_occlusion_cutoff_hz(&open, sr);
        assert!((open_hz - 20_000.0).abs() < 1.0);

        // Increasing diffraction angle monotonically decreases cutoff frequency.
        let mut prev_hz = open_hz;
        for step in 1..=6 {
            let angle = (step as f32) * (std::f32::consts::PI / 6.0);
            let st = AcousticOcclusionState {
                diffraction_angle_rad: angle,
                ..AcousticOcclusionState::unobstructed()
            };
            let hz = compute_acoustic_occlusion_cutoff_hz(&st, sr);
            assert!(
                hz < prev_hz,
                "cutoff must decrease monotonically with diffraction angle: step={step} hz={hz} prev={prev_hz}"
            );
            prev_hz = hz;
        }

        // Opening a portal monotonically increases cutoff frequency.
        let closed_portal = AcousticOcclusionState::behind_wall(0.3, 0.8);
        let half_portal = AcousticOcclusionState {
            portal_openness: 0.5,
            ..closed_portal
        };
        let open_portal = AcousticOcclusionState {
            portal_openness: 1.0,
            ..closed_portal
        };
        let hz_closed = compute_acoustic_occlusion_cutoff_hz(&closed_portal, sr);
        let hz_half = compute_acoustic_occlusion_cutoff_hz(&half_portal, sr);
        let hz_open = compute_acoustic_occlusion_cutoff_hz(&open_portal, sr);
        assert!(hz_closed < hz_half && hz_half < hz_open);
    }

    #[test]
    fn acoustic_occlusion_filter_attenuates_high_frequencies() {
        let sr = 48_000.0;
        let mut signal_open: Vec<f32> = (0..2048)
            .map(|n| (std::f32::consts::TAU * 6000.0 * (n as f32) / sr).sin() * 0.5)
            .collect();
        let mut signal_occluded = signal_open.clone();

        let mut filter_open = AcousticOcclusionFilter::new(sr);
        let mut filter_occ = AcousticOcclusionFilter::new(sr);

        filter_open.process_block(&AcousticOcclusionState::unobstructed(), &mut signal_open);
        filter_occ.process_block(
            &AcousticOcclusionState::behind_wall(0.4, 1.2),
            &mut signal_occluded,
        );

        let rms = |buf: &[f32]| -> f32 {
            (buf[512..].iter().map(|s| s * s).sum::<f32>() / (buf.len() - 512) as f32).sqrt()
        };
        assert!(rms(&signal_occluded) < rms(&signal_open) * 0.35);
    }

    #[test]
    fn metasound_trigger_scheduler_sub_buffer_alignment_and_cross_block_advance() {
        let mut sched = MetaSoundTriggerScheduler::new();
        // Schedule two triggers inside block 0 (256 samples) and one in block 1 (offset 300).
        sched.schedule_at_sample_offset(137, "shot_b");
        sched.schedule_at_sample_offset(42, "shot_a");
        sched.schedule_at_sample_offset(300, "shot_c");

        let mut bank = ModalResonatorBank::new(48_000.0, SurfaceMaterialModalPreset::TemperedSteel);
        let mut block0 = vec![0.0_f32; 256];
        let mut fired_offsets0 = Vec::new();
        let mut slices0 = Vec::new();

        sched.execute_block(
            256,
            &mut bank,
            |b, offset, payload| {
                fired_offsets0.push((offset, *payload));
                b.trigger_impact(0.9, 1.0);
            },
            |b, start, end| {
                slices0.push((start, end));
                b.process_block(&mut block0[start..end]);
            },
        );

        assert_eq!(fired_offsets0, vec![(42, "shot_a"), (137, "shot_b")]);
        assert_eq!(slices0, vec![(0, 42), (42, 137), (137, 256)]);
        // Samples before first trigger at index 42 must remain exact zero!
        assert!(block0[..42].iter().all(|&s| s == 0.0));
        // Samples at and after sample 42 must be non-zero immediately without block quantization!
        assert!(block0[42..50].iter().any(|&s| s.abs() > 1e-4));

        // Block 1 should fire "shot_c" at exact offset 300 - 256 = 44!
        let mut fired_offsets1 = Vec::new();
        let mut block1 = vec![0.0_f32; 256];
        sched.execute_block(
            256,
            &mut bank,
            |b, offset, payload| {
                fired_offsets1.push((offset, *payload));
                b.trigger_impact(0.9, 1.0);
            },
            |b, start, end| {
                b.process_block(&mut block1[start..end]);
            },
        );
        assert_eq!(fired_offsets1, vec![(44, "shot_c")]);
        assert_eq!(sched.pending_count(), 0);
    }

    #[test]
    fn metasound_trigger_scheduler_240_bpm_sample_accurate_grid() {
        // 240 BPM at 48,000 Hz = 4 beats/sec = exact 12,000 samples/beat.
        let mut sched = MetaSoundTriggerScheduler::new();
        sched.schedule_bpm_grid(240.0, 48_000.0, 0.0, 48_000, |idx| idx);
        assert_eq!(sched.pending_count(), 4);

        let mut captured = Vec::new();
        let block_size = 512usize;
        let mut total_processed = 0usize;
        for _ in 0..(48_000 / block_size + 1) {
            sched.execute_block(
                block_size,
                &mut captured,
                |out, offset, &beat| out.push((total_processed + offset, beat)),
                |_, _, _| {},
            );
            total_processed += block_size;
        }
        assert_eq!(
            captured,
            vec![(0, 0), (12_000, 1), (24_000, 2), (36_000, 3)]
        );
    }
}
