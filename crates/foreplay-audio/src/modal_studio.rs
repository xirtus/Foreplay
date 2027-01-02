// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Clean-room audio DSP studio utilities:
//! - [`ModalResonator`]: 16-mode stack-only damped phasor modal synthesis.
//! - [`analyze_tempo_key_chords`]: onset-flux BPM, Goertzel chroma, Krumhansl-Schmuckler key, and triad chord analysis.
//! - [`ListeningMaster`]: ITU-R BS.1770-4 K-weighted loudness measurement and soft-knee ceiling mastering.
//! - [`AudioUndoStack`]: transactional compound undo/redo history stack.

use std::f64::consts::PI;
use std::sync::OnceLock;

const NUM_MODES: usize = 16;

// ============================================================================
// 1. Physical-Modeling Modal Resonator
// ============================================================================

/// Resonant body material archetype for [`ModalResonator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModalBodyKind {
    String,
    Wood,
    Glass,
    Metal,
    Membrane,
}

/// Physical excitation gesture applied to [`ModalResonator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExcitationKind {
    Strike,
    Pluck,
    Bow,
    Dust,
}

#[derive(Clone, Copy, Debug)]
struct ModalParams {
    ratios: [f64; NUM_MODES],
    base_taus_s: [f64; NUM_MODES],
    base_gains: [f64; NUM_MODES],
}

fn body_modal_params(body: ModalBodyKind) -> ModalParams {
    match body {
        ModalBodyKind::String => {
            let mut ratios = [1.0; NUM_MODES];
            let mut taus = [1.0; NUM_MODES];
            let mut gains = [1.0; NUM_MODES];
            let stiffness = 0.00025_f64;
            for i in 0..NUM_MODES {
                let n = (i + 1) as f64;
                ratios[i] = n * (1.0 + stiffness * n * n).sqrt();
                taus[i] = 1.8 / (1.0 + 0.30 * i as f64);
                gains[i] = 1.0 / n.powf(0.85);
            }
            ModalParams {
                ratios,
                base_taus_s: taus,
                base_gains: gains,
            }
        }
        ModalBodyKind::Wood => {
            let ratios = [
                1.000, 2.756, 3.980, 5.404, 6.850, 8.930, 10.420, 12.150, 13.340, 15.100, 16.900,
                18.800, 20.600, 22.500, 24.400, 26.300,
            ];
            let mut taus = [0.0; NUM_MODES];
            let mut gains = [0.0; NUM_MODES];
            for i in 0..NUM_MODES {
                taus[i] = 0.42 / (1.0 + 0.65 * i as f64);
                gains[i] = 1.0 / (1.0 + 0.45 * i as f64);
            }
            ModalParams {
                ratios,
                base_taus_s: taus,
                base_gains: gains,
            }
        }
        ModalBodyKind::Glass => {
            let ratios = [
                1.000, 2.320, 3.850, 5.120, 6.710, 8.450, 9.940, 11.630, 13.200, 14.900, 16.700,
                18.500, 20.100, 22.000, 23.800, 25.600,
            ];
            let mut taus = [0.0; NUM_MODES];
            let mut gains = [0.0; NUM_MODES];
            for i in 0..NUM_MODES {
                taus[i] = 2.4 / (1.0 + 0.18 * i as f64);
                gains[i] = 1.0 / (1.0 + 0.28 * i as f64);
            }
            ModalParams {
                ratios,
                base_taus_s: taus,
                base_gains: gains,
            }
        }
        ModalBodyKind::Metal => {
            let ratios = [
                1.000, 1.506, 2.000, 2.510, 2.950, 3.580, 4.110, 4.720, 5.340, 6.080, 6.820,
                7.510, 8.290, 9.150, 10.020, 10.950,
            ];
            let mut taus = [0.0; NUM_MODES];
            let mut gains = [0.0; NUM_MODES];
            for i in 0..NUM_MODES {
                taus[i] = 3.0 / (1.0 + 0.14 * i as f64);
                gains[i] = 1.0 / (1.0 + 0.20 * i as f64);
            }
            ModalParams {
                ratios,
                base_taus_s: taus,
                base_gains: gains,
            }
        }
        ModalBodyKind::Membrane => {
            // Circular drumhead Bessel J_mn zeros normalized to j_01 = 2.4048.
            let ratios = [
                1.000, 1.593, 2.135, 2.295, 2.653, 2.917, 3.155, 3.500, 3.600, 3.652, 4.059,
                4.154, 4.478, 4.603, 4.903, 5.131,
            ];
            let mut taus = [0.0; NUM_MODES];
            let mut gains = [0.0; NUM_MODES];
            for i in 0..NUM_MODES {
                taus[i] = 0.65 / (1.0 + 0.45 * i as f64);
                gains[i] = 1.0 / (1.0 + 0.35 * i as f64);
            }
            ModalParams {
                ratios,
                base_taus_s: taus,
                base_gains: gains,
            }
        }
    }
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn splitmix_bipolar_f64(state: &mut u64) -> f64 {
    let bits = splitmix64(state) >> 11;
    let unit = (bits as f64) * (1.0 / ((1_u64 << 53) as f64));
    unit * 2.0 - 1.0
}

/// Zero-allocation, stack-only 16-mode damped sinusoidal modal resonator.
#[derive(Clone, Debug)]
pub struct ModalResonator {
    sample_rate: f64,
    base_freq_hz: f64,
    ratios: [f64; NUM_MODES],
    taus_s: [f64; NUM_MODES],
    gains: [f64; NUM_MODES],
    // Coupled complex phasor rotation coefficients: a = r * cos(w), b = r * sin(w).
    coeff_a: [f64; NUM_MODES],
    coeff_b: [f64; NUM_MODES],
    active: [bool; NUM_MODES],
    re: [f64; NUM_MODES],
    im: [f64; NUM_MODES],
    excite_counter: u64,
}

impl ModalResonator {
    /// Creates a new 16-mode resonator for the given sample rate, body type, and fundamental frequency.
    pub fn new(sample_rate: f32, body: ModalBodyKind, base_freq_hz: f32) -> Result<Self, String> {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return Err(format!("invalid sample_rate: {sample_rate}"));
        }
        if !base_freq_hz.is_finite() || base_freq_hz <= 0.0 {
            return Err(format!("invalid base_freq_hz: {base_freq_hz}"));
        }

        let params = body_modal_params(body);
        let mut resonator = Self {
            sample_rate: f64::from(sample_rate),
            base_freq_hz: f64::from(base_freq_hz),
            ratios: params.ratios,
            taus_s: params.base_taus_s,
            gains: params.base_gains,
            coeff_a: [0.0; NUM_MODES],
            coeff_b: [0.0; NUM_MODES],
            active: [false; NUM_MODES],
            re: [0.0; NUM_MODES],
            im: [0.0; NUM_MODES],
            excite_counter: 0x517C_C1B7_2722_0A95,
        };
        resonator.recompute_phasors();
        Ok(resonator)
    }

    fn recompute_phasors(&mut self) {
        let nyquist_guard = 0.48 * self.sample_rate;
        let dt = 1.0 / self.sample_rate;
        for i in 0..NUM_MODES {
            let freq = self.base_freq_hz * self.ratios[i];
            if !freq.is_finite() || freq <= 1.0 || freq >= nyquist_guard {
                self.active[i] = false;
                self.coeff_a[i] = 0.0;
                self.coeff_b[i] = 0.0;
                self.re[i] = 0.0;
                self.im[i] = 0.0;
                continue;
            }
            let tau = self.taus_s[i].max(0.002);
            // Strictly < 1.0 so the phasor never grows even under finite-precision rounding.
            let r = (-dt / tau).exp().min(0.999_999_5);
            let omega = 2.0 * PI * freq * dt;
            self.coeff_a[i] = r * omega.cos();
            self.coeff_b[i] = r * omega.sin();
            self.active[i] = true;
        }
    }

    /// Excites the resonator modes with the given physical gesture, velocity, and brightness.
    pub fn excite(&mut self, kind: ExcitationKind, velocity: f32, brightness: f32) {
        let vel = if velocity.is_finite() {
            f64::from(velocity).clamp(0.0, 2.0)
        } else {
            0.0
        };
        if vel == 0.0 {
            return;
        }
        let bright = if brightness.is_finite() {
            f64::from(brightness).clamp(0.0, 1.0)
        } else {
            0.5
        };

        self.excite_counter = self.excite_counter.wrapping_add(1);
        let mut rng = self.excite_counter ^ 0xA076_1D64_78BD_642F;

        for i in 0..NUM_MODES {
            if !self.active[i] {
                continue;
            }
            let n = (i + 1) as f64;
            let (amp, phase_re, phase_im) = match kind {
                ExcitationKind::Strike => {
                    let tilt = n.powf(-(1.6 - 1.3 * bright));
                    let sign = if i % 2 == 0 { 1.0 } else { -0.85 };
                    (vel * tilt * self.gains[i] * sign, 0.9, 0.435_889_89)
                }
                ExcitationKind::Pluck => {
                    let pluck_pos = 0.23;
                    let comb = (PI * n * pluck_pos).sin().abs().max(0.15);
                    let tilt = n.powf(-(2.0 - 1.3 * bright));
                    (vel * tilt * comb * self.gains[i], 1.0, 0.0)
                }
                ExcitationKind::Bow => {
                    // Emphasize fundamental and low partials with smooth quadrature onset.
                    let tilt = n.powf(-(2.2 - 1.2 * bright));
                    let bow_weight = if i < 4 { 1.2 } else { 0.75 };
                    (vel * tilt * bow_weight * self.gains[i], 0.35, 0.936_749_7)
                }
                ExcitationKind::Dust => {
                    let rand_sign = if splitmix_bipolar_f64(&mut rng) >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    let rand_mag = 0.45 + 0.55 * splitmix_bipolar_f64(&mut rng).abs();
                    let tilt = n.powf(-(1.3 - 1.1 * bright));
                    (vel * tilt * rand_mag * rand_sign * self.gains[i], 0.75, 0.661_437_8)
                }
            };
            let inj = 0.25 * amp;
            self.re[i] += inj * phase_re;
            self.im[i] += inj * phase_im;
        }
    }

    /// Renders `out.len()` mono samples into `out` without heap allocation.
    pub fn render_block(&mut self, out: &mut [f32]) {
        for sample in out.iter_mut() {
            let mut sum = 0.0_f64;
            for i in 0..NUM_MODES {
                if !self.active[i] {
                    continue;
                }
                let r_i = self.re[i];
                let m_i = self.im[i];
                if r_i.abs() < 1e-18 && m_i.abs() < 1e-18 {
                    self.re[i] = 0.0;
                    self.im[i] = 0.0;
                    continue;
                }
                let a = self.coeff_a[i];
                let b = self.coeff_b[i];
                let next_re = a * r_i - b * m_i;
                let next_im = b * r_i + a * m_i;
                self.re[i] = next_re;
                self.im[i] = next_im;
                sum += next_re;
            }
            *sample = sum as f32;
        }
    }

    /// Deterministically mutates modal ratios, decay times, and gains using SplitMix64.
    pub fn mutate(&mut self, seed: u64, amount: f32) {
        let amt = if amount.is_finite() {
            f64::from(amount).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if amt == 0.0 {
            return;
        }
        let mut state = seed ^ 0x94D0_49BB_1331_11EB;
        for i in 0..NUM_MODES {
            let df = splitmix_bipolar_f64(&mut state) * 0.18 * amt;
            let dt = splitmix_bipolar_f64(&mut state) * 0.45 * amt;
            let dg = splitmix_bipolar_f64(&mut state) * 0.40 * amt;
            // Keep fundamental close to pitch while varying higher modes more freely.
            let ratio_scale = if i == 0 { 1.0 + 0.15 * df } else { 1.0 + df };
            self.ratios[i] = (self.ratios[i] * ratio_scale).max(0.25);
            self.taus_s[i] = (self.taus_s[i] * (1.0 + dt)).clamp(0.005, 12.0);
            self.gains[i] = (self.gains[i] * (1.0 + dg)).clamp(0.02, 2.0);
        }
        self.recompute_phasors();
    }
}

// ============================================================================
// 2. Offline Musical Analysis (Tempo, Key, Chords)
// ============================================================================

/// A detected harmonic chord span within an analyzed audio buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetectedChord {
    pub start_s: f32,
    pub end_s: f32,
    pub root_pc: u8,
    pub is_minor: bool,
    pub confidence: f32,
}

/// Result of offline tempo, key, and chord analysis.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioMusicalAnalysis {
    pub bpm: f32,
    pub bpm_confidence: f32,
    pub key_root_pc: u8,
    pub is_minor: bool,
    pub key_confidence: f32,
    pub chords: Vec<DetectedChord>,
}

// Krumhansl-Schmuckler tonal hierarchy profiles (C = 0 .. B = 11).
const MAJOR_PROFILE: [f64; 12] = [
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
];
const MINOR_PROFILE: [f64; 12] = [
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
];

fn pearson_correlation_12(x: &[f64; 12], profile: &[f64; 12], root: usize) -> f64 {
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    for pc in 0..12 {
        sum_x += x[pc];
        sum_y += profile[(pc + 12 - root) % 12];
    }
    let mean_x = sum_x / 12.0;
    let mean_y = sum_y / 12.0;
    let mut num = 0.0;
    let mut den_x = 0.0;
    let mut den_y = 0.0;
    for pc in 0..12 {
        let dx = x[pc] - mean_x;
        let dy = profile[(pc + 12 - root) % 12] - mean_y;
        num += dx * dy;
        den_x += dx * dx;
        den_y += dy * dy;
    }
    let den = (den_x * den_y).sqrt();
    if den <= 1e-12 { 0.0 } else { num / den }
}

fn estimate_bpm(samples: &[f32], sample_rate: f64) -> (f32, f32) {
    // 200 Hz onset envelope (5 ms hop) gives ~0.6 BPM grid spacing around 120 BPM before interpolation.
    let target_env_rate = 200.0_f64;
    let hop = (sample_rate / target_env_rate).round().max(1.0) as usize;
    let env_rate = sample_rate / hop as f64;
    let num_frames = samples.len() / hop;
    if num_frames < 16 {
        return (0.0, 0.0);
    }

    let mut frame_rms = Vec::with_capacity(num_frames);
    for f in 0..num_frames {
        let start = f * hop;
        let end = start + hop;
        let mut sq = 0.0_f64;
        for &s in &samples[start..end] {
            if s.is_finite() {
                let v = f64::from(s);
                sq += v * v;
            }
        }
        frame_rms.push((sq / hop as f64).sqrt());
    }

    let mut raw_flux = Vec::with_capacity(num_frames);
    raw_flux.push(frame_rms[0]);
    for i in 1..num_frames {
        raw_flux.push((frame_rms[i] - frame_rms[i - 1]).max(0.0));
    }

    // Light [0.2, 0.6, 0.2] smoothing ensures single-sample impulses overlap cleanly at fractional BPMs.
    let mut onset = vec![0.0_f64; num_frames];
    for i in 0..num_frames {
        let left = if i > 0 { raw_flux[i - 1] } else { 0.0 };
        let right = if i + 1 < num_frames { raw_flux[i + 1] } else { 0.0 };
        onset[i] = 0.2 * left + 0.6 * raw_flux[i] + 0.2 * right;
    }

    let mean_onset = onset.iter().sum::<f64>() / num_frames as f64;
    let energy_sum: f64 = onset.iter().map(|&v| v * v).sum();
    if energy_sum <= 1e-12 {
        return (0.0, 0.0);
    }

    let mut centered = Vec::with_capacity(num_frames);
    let mut centered_sq = 0.0_f64;
    for &v in &onset {
        let c = v - mean_onset;
        centered_sq += c * c;
        centered.push(c);
    }
    if centered_sq <= 1e-12 {
        return (0.0, 0.0);
    }

    let min_lag = ((60.0 / 180.0) * env_rate).floor().max(1.0) as usize;
    let max_lag = ((60.0 / 60.0) * env_rate).ceil() as usize;
    if max_lag >= num_frames || min_lag >= max_lag {
        return (0.0, 0.0);
    }

    let mut raw_acf = vec![0.0_f64; max_lag + 1];
    let mut scored_acf = vec![0.0_f64; max_lag + 1];
    for lag in min_lag..=max_lag {
        let mut dot = 0.0_f64;
        for m in 0..(num_frames - lag) {
            dot += centered[m] * centered[m + lag];
        }
        let biased = dot / centered_sq;
        raw_acf[lag] = biased;
        let bpm = 60.0 * env_rate / lag as f64;
        let oct_dist = (bpm / 120.0).log2();
        let prior = 0.85 + 0.15 * (-0.5 * (oct_dist / 0.75).powi(2)).exp();
        scored_acf[lag] = biased * prior;
    }

    let mut best_lag = min_lag;
    let mut best_score = f64::NEG_INFINITY;
    for lag in min_lag..=max_lag {
        if scored_acf[lag] > best_score {
            best_score = scored_acf[lag];
            best_lag = lag;
        }
    }
    if best_score <= 0.0 {
        return (0.0, 0.0);
    }

    // Prefer the metrical half-lag (double BPM) when it is within 60..=180 BPM and strongly supported.
    let half_lag = best_lag / 2;
    if half_lag >= min_lag && half_lag <= max_lag {
        let search_lo = half_lag.saturating_sub(2).max(min_lag);
        let search_hi = (half_lag + 2).min(max_lag);
        let mut best_half = search_lo;
        for lag in search_lo..=search_hi {
            if scored_acf[lag] > scored_acf[best_half] {
                best_half = lag;
            }
        }
        if scored_acf[best_half] >= 0.75 * best_score {
            best_lag = best_half;
            best_score = scored_acf[best_half];
        }
    }

    // Parabolic sub-frame refinement on raw biased autocorrelation.
    let mut refined_lag = best_lag as f64;
    if best_lag > min_lag && best_lag < max_lag {
        let y_m = raw_acf[best_lag - 1];
        let y_0 = raw_acf[best_lag];
        let y_p = raw_acf[best_lag + 1];
        let denom = y_m - 2.0 * y_0 + y_p;
        if denom < -1e-12 {
            let delta = 0.5 * (y_m - y_p) / denom;
            if delta.abs() <= 0.5 {
                refined_lag += delta;
            }
        }
    }

    let bpm = (60.0 * env_rate / refined_lag).clamp(60.0, 180.0) as f32;
    let conf = best_score.clamp(0.0, 1.0) as f32;
    (bpm, conf)
}

fn goertzel_chroma_frame(frame: &[f32], sample_rate: f64) -> ([f64; 12], f64) {
    let n = frame.len();
    let mut chroma = [0.0_f64; 12];
    if n < 16 {
        return (chroma, 0.0);
    }

    // Pre-window the frame into a single scratch allocation once per frame, or compute Hann on the fly.
    let mut win_sum = 0.0_f64;
    let mut rms_sq = 0.0_f64;
    let n_minus_1 = (n - 1) as f64;
    let mut windowed = Vec::with_capacity(n);
    for (idx, &s) in frame.iter().enumerate() {
        let w = 0.5 * (1.0 - (2.0 * PI * idx as f64 / n_minus_1).cos());
        let val = if s.is_finite() { f64::from(s) } else { 0.0 };
        rms_sq += val * val;
        win_sum += w;
        windowed.push(val * w);
    }

    let rms = (rms_sq / n as f64).sqrt();
    if rms <= 1e-8 || win_sum <= 1e-8 {
        return (chroma, 0.0);
    }

    // MIDI 36 (C2 = 65.41 Hz) through MIDI 83 (B5 = 987.77 Hz).
    for midi in 36_u32..=83 {
        let freq = 440.0 * 2.0_f64.powf((midi as f64 - 69.0) / 12.0);
        if freq >= 0.49 * sample_rate {
            continue;
        }
        let omega = 2.0 * PI * freq / sample_rate;
        let coeff = 2.0 * omega.cos();
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        for &x in &windowed {
            let s0 = x + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        let mag_sq = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
        let mag = mag_sq.sqrt() / win_sum;
        let pc = (midi % 12) as usize;
        chroma[pc] += mag;
    }

    (chroma, rms)
}

fn match_chord_template(chroma: &[f64; 12]) -> (u8, bool, f32) {
    let norm: f64 = chroma.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if norm <= 1e-12 {
        return (0, false, 0.0);
    }

    // Slightly root-weighted triad template norm: sqrt(1.0^2 + 0.85^2 + 0.90^2).
    let w_root = 1.0_f64;
    let w_third = 0.85_f64;
    let w_fifth = 0.90_f64;
    let tmpl_norm = (w_root * w_root + w_third * w_third + w_fifth * w_fifth).sqrt();

    let mut best_root = 0_u8;
    let mut best_minor = false;
    let mut best_score = f64::NEG_INFINITY;

    for root in 0..12_usize {
        let fifth = (root + 7) % 12;
        let maj_third = (root + 4) % 12;
        let min_third = (root + 3) % 12;

        let maj_dot = w_root * chroma[root] + w_third * chroma[maj_third] + w_fifth * chroma[fifth];
        let maj_cos = maj_dot / (norm * tmpl_norm);
        if maj_cos > best_score {
            best_score = maj_cos;
            best_root = root as u8;
            best_minor = false;
        }

        let min_dot = w_root * chroma[root] + w_third * chroma[min_third] + w_fifth * chroma[fifth];
        let min_cos = min_dot / (norm * tmpl_norm);
        if min_cos > best_score {
            best_score = min_cos;
            best_root = root as u8;
            best_minor = true;
        }
    }

    (best_root, best_minor, best_score.clamp(0.0, 1.0) as f32)
}

/// Analyzes tempo (BPM), musical key, and chord progression from mono PCM samples.
pub fn analyze_tempo_key_chords(samples: &[f32], sample_rate: f32) -> AudioMusicalAnalysis {
    if samples.is_empty() || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return AudioMusicalAnalysis {
            bpm: 0.0,
            bpm_confidence: 0.0,
            key_root_pc: 0,
            is_minor: false,
            key_confidence: 0.0,
            chords: Vec::new(),
        };
    }

    let sr = f64::from(sample_rate);
    let (bpm, bpm_confidence) = estimate_bpm(samples, sr);

    // 0.25 s window (~4 Hz bin spacing) cleanly separates C2 (65.4 Hz) and C#2 (69.3 Hz).
    let win_len = ((0.25 * sr).round() as usize).min(samples.len()).max(16);
    let hop_len = (win_len / 2).max(1);

    let mut global_chroma = [0.0_f64; 12];
    let mut chords: Vec<DetectedChord> = Vec::new();

    let mut pos = 0_usize;
    while pos < samples.len() {
        let end = (pos + win_len).min(samples.len());
        if end - pos < 16 {
            break;
        }
        let (frame_chroma, rms) = goertzel_chroma_frame(&samples[pos..end], sr);
        if rms > 1e-6 {
            for pc in 0..12 {
                global_chroma[pc] += frame_chroma[pc] * rms;
            }
            let (root_pc, is_minor, conf) = match_chord_template(&frame_chroma);
            let start_s = (pos as f64 / sr) as f32;
            let end_s = (end as f64 / sr) as f32;

            if let Some(last) = chords.last_mut() {
                if last.root_pc == root_pc && last.is_minor == is_minor {
                    let prev_dur = (last.end_s - last.start_s).max(1e-4);
                    let cur_dur = (end_s - start_s).max(1e-4);
                    last.confidence =
                        (last.confidence * prev_dur + conf * cur_dur) / (prev_dur + cur_dur);
                    last.end_s = end_s;
                } else {
                    let new_start_s = if start_s < last.end_s {
                        let boundary = (start_s + 0.5 * (last.end_s - start_s))
                            .clamp(last.start_s, end_s);
                        last.end_s = boundary;
                        boundary
                    } else {
                        start_s
                    };
                    chords.push(DetectedChord {
                        start_s: new_start_s,
                        end_s,
                        root_pc,
                        is_minor,
                        confidence: conf,
                    });
                }
            } else {
                chords.push(DetectedChord {
                    start_s,
                    end_s,
                    root_pc,
                    is_minor,
                    confidence: conf,
                });
            }
        }
        if end == samples.len() {
            break;
        }
        pos += hop_len;
    }

    let global_sum: f64 = global_chroma.iter().sum();
    if global_sum <= 1e-12 {
        return AudioMusicalAnalysis {
            bpm,
            bpm_confidence,
            key_root_pc: 0,
            is_minor: false,
            key_confidence: 0.0,
            chords,
        };
    }

    let mut best_key_root = 0_u8;
    let mut best_key_minor = false;
    let mut best_corr = f64::NEG_INFINITY;
    for root in 0..12_usize {
        let maj_r = pearson_correlation_12(&global_chroma, &MAJOR_PROFILE, root);
        if maj_r > best_corr {
            best_corr = maj_r;
            best_key_root = root as u8;
            best_key_minor = false;
        }
        let min_r = pearson_correlation_12(&global_chroma, &MINOR_PROFILE, root);
        if min_r > best_corr {
            best_corr = min_r;
            best_key_root = root as u8;
            best_key_minor = true;
        }
    }

    AudioMusicalAnalysis {
        bpm,
        bpm_confidence,
        key_root_pc: best_key_root,
        is_minor: best_key_minor,
        key_confidence: best_corr.clamp(0.0, 1.0) as f32,
        chords,
    }
}

// ============================================================================
// 3. Listening Auto-Master (ITU-R BS.1770-4 K-Weighting + Soft-Knee Limiter)
// ============================================================================

/// Configuration for [`ListeningMaster`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MasterConfig {
    pub target_lufs: f32,
    pub true_peak_ceiling_db: f32,
    pub max_gain_db: f32,
}

impl Default for MasterConfig {
    fn default() -> Self {
        Self {
            target_lufs: -14.0,
            true_peak_ceiling_db: -1.0,
            max_gain_db: 24.0,
        }
    }
}

/// Summary report emitted by [`ListeningMaster::master_mono_in_place`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MasterReport {
    pub input_lufs: f32,
    pub output_lufs: f32,
    pub gain_applied_db: f32,
    pub peak_after: f32,
}

#[derive(Clone, Copy, Debug)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        // Direct Form II Transposed.
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// ITU-R BS.1770-4 Stage 1 (pre-filter high-shelf) + Stage 2 (RLB high-pass) cascade.
#[derive(Clone, Copy, Debug)]
struct KWeightingFilter {
    stage1: Biquad,
    stage2: Biquad,
}

impl KWeightingFilter {
    fn new(sample_rate: f64) -> Self {
        // ITU-R BS.1770-4 Stage 1 high-shelf analog parameters (exact at 48 kHz Table 1).
        let f0_1 = 1681.974_450_955_533_f64;
        let q_1 = 0.707_175_236_955_419_6_f64;
        let db_1 = 3.999_843_853_973_347_f64;
        let vh = 10.0_f64.powf(db_1 / 20.0);
        let vb = vh.powf(0.499_666_774_154_541_6);
        let w1 = (PI * f0_1.min(0.45 * sample_rate) / sample_rate).tan();
        let w1_sq = w1 * w1;
        let a0_1 = 1.0 + w1 / q_1 + w1_sq;

        let stage1 = Biquad {
            b0: (vh + vb * w1 / q_1 + w1_sq) / a0_1,
            b1: 2.0 * (w1_sq - vh) / a0_1,
            b2: (vh - vb * w1 / q_1 + w1_sq) / a0_1,
            a1: 2.0 * (w1_sq - 1.0) / a0_1,
            a2: (1.0 - w1 / q_1 + w1_sq) / a0_1,
            z1: 0.0,
            z2: 0.0,
        };

        // ITU-R BS.1770-4 Stage 2 RLB 2nd-order high-pass filter.
        let f0_2 = 38.135_470_876_024_44_f64;
        let q_2 = 0.500_327_037_323_877_3_f64;
        let w2 = (PI * f0_2.min(0.45 * sample_rate) / sample_rate).tan();
        let w2_sq = w2 * w2;
        let a0_2 = 1.0 + w2 / q_2 + w2_sq;

        let stage2 = Biquad {
            b0: 1.0 / a0_2,
            b1: -2.0 / a0_2,
            b2: 1.0 / a0_2,
            a1: 2.0 * (w2_sq - 1.0) / a0_2,
            a2: (1.0 - w2 / q_2 + w2_sq) / a0_2,
            z1: 0.0,
            z2: 0.0,
        };

        Self { stage1, stage2 }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let s1 = self.stage1.process(x);
        self.stage2.process(s1)
    }
}

const TP_TAPS: usize = 16;
const TP_HALF: usize = TP_TAPS / 2;
const TP_KAISER_BETA: f64 = 9.0;

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let half_x_sq = 0.25 * x * x;
    for k in 1..30_u32 {
        term *= half_x_sq / f64::from(k * k);
        sum += term;
        if term < sum * 1e-15 {
            break;
        }
    }
    sum
}

/// 4x polyphase Kaiser-windowed sinc interpolation kernels for sub-sample phases 1/4, 2/4, 3/4.
/// Each kernel spans sample offsets `-7..=8` relative to index `i` with unit DC gain.
fn true_peak_4x_kernels() -> &'static [[f64; TP_TAPS]; 3] {
    static KERNELS: OnceLock<[[f64; TP_TAPS]; 3]> = OnceLock::new();
    KERNELS.get_or_init(|| {
        let i0_beta = bessel_i0(TP_KAISER_BETA);
        let mut kernels = [[0.0_f64; TP_TAPS]; 3];
        for (phase_idx, taps) in kernels.iter_mut().enumerate() {
            let frac = (phase_idx + 1) as f64 * 0.25;
            let mut sum = 0.0_f64;
            for (j, tap) in taps.iter_mut().enumerate() {
                let d = frac - (j as f64 - (TP_HALF as f64 - 1.0));
                let sinc = if d.abs() < 1e-12 {
                    1.0
                } else {
                    let px = PI * d;
                    px.sin() / px
                };
                let u = d / TP_HALF as f64;
                let win = if u.abs() < 1.0 {
                    bessel_i0(TP_KAISER_BETA * (1.0 - u * u).sqrt()) / i0_beta
                } else {
                    0.0
                };
                let val = sinc * win;
                *tap = val;
                sum += val;
            }
            if sum.abs() > 1e-12 {
                let inv = 1.0 / sum;
                for tap in taps.iter_mut() {
                    *tap *= inv;
                }
            }
        }
        kernels
    })
}

fn sample_true_peak_4x(samples: &[f32], i: usize, kernels: &[[f64; TP_TAPS]; 3]) -> f64 {
    let n = samples.len();
    let mut peak = f64::from(samples[i]).abs();
    let base = i as isize - (TP_HALF as isize - 1);
    if i >= TP_HALF - 1 && i + TP_HALF < n {
        let window = &samples[base as usize..base as usize + TP_TAPS];
        for taps in kernels {
            let mut acc = 0.0_f64;
            for (&s, &h) in window.iter().zip(taps.iter()) {
                acc += f64::from(s) * h;
            }
            peak = peak.max(acc.abs());
        }
    } else {
        for taps in kernels {
            let mut acc = 0.0_f64;
            for (j, &h) in taps.iter().enumerate() {
                let idx = base + j as isize;
                if idx >= 0 && (idx as usize) < n {
                    acc += f64::from(samples[idx as usize]) * h;
                }
            }
            peak = peak.max(acc.abs());
        }
    }
    peak
}

fn measure_true_peak_4x(samples: &[f32], kernels: &[[f64; TP_TAPS]; 3]) -> f64 {
    let mut peak = 0.0_f64;
    for i in 0..samples.len() {
        peak = peak.max(sample_true_peak_4x(samples, i, kernels));
    }
    peak
}

/// Smoothly attenuates sample neighborhoods whose 4x reconstructed peak exceeds `ceiling_lin`
/// and returns the verified 4x true peak of the processed buffer.
fn limit_true_peak_in_place(samples: &mut [f32], ceiling_lin: f64) -> f64 {
    let n = samples.len();
    if n == 0 || ceiling_lin <= 0.0 {
        return 0.0;
    }
    let kernels = true_peak_4x_kernels();
    let ceiling_f32 = ceiling_lin as f32;
    let mut peak_after = measure_true_peak_4x(samples, kernels);
    if peak_after <= ceiling_lin {
        return peak_after;
    }

    let mut target_g = vec![1.0_f64; n];
    const RELEASE_SLEW: f64 = 0.005;

    for _pass in 0..3 {
        target_g.fill(1.0);
        let mut any_over = false;
        for i in 0..n {
            let tp = sample_true_peak_4x(samples, i, kernels);
            if tp > ceiling_lin {
                any_over = true;
                let g = (ceiling_lin * (1.0 - 1e-6)) / tp;
                let lo = i.saturating_sub(TP_HALF);
                let hi = (i + TP_HALF).min(n - 1);
                for slot in &mut target_g[lo..=hi] {
                    *slot = slot.min(g);
                }
            }
        }
        if !any_over {
            break;
        }
        // Smooth release outward without ever raising gain above a required attenuation.
        for i in 1..n {
            target_g[i] = target_g[i].min(target_g[i - 1] + RELEASE_SLEW);
        }
        for i in (0..n.saturating_sub(1)).rev() {
            target_g[i] = target_g[i].min(target_g[i + 1] + RELEASE_SLEW);
        }
        for (s, &g) in samples.iter_mut().zip(target_g.iter()) {
            if g < 1.0 {
                *s = ((f64::from(*s) * g) as f32).clamp(-ceiling_f32, ceiling_f32);
            }
        }
        peak_after = measure_true_peak_4x(samples, kernels);
        if peak_after <= ceiling_lin {
            return peak_after;
        }
    }

    // Final uniform trim guaranteed by FIR linearity if rounding left a tiny residual overshoot.
    if peak_after > ceiling_lin && peak_after.is_finite() {
        let trim = (ceiling_lin * (1.0 - 1e-6)) / peak_after;
        for s in samples.iter_mut() {
            *s = ((f64::from(*s) * trim) as f32).clamp(-ceiling_f32, ceiling_f32);
        }
        peak_after = measure_true_peak_4x(samples, kernels);
    }
    peak_after
}

#[inline]
fn soft_knee_limit(x: f64, ceiling: f64) -> f64 {
    if ceiling <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let abs_x = x.abs();
    let knee = 0.80 * ceiling;
    if abs_x <= knee {
        return x;
    }
    let margin = ceiling - knee;
    let shaped = if margin > 1e-12 {
        knee + margin * ((abs_x - knee) / margin).tanh()
    } else {
        ceiling
    };
    (x.signum() * shaped).clamp(-ceiling, ceiling)
}

fn measure_k_weighted_lufs_with_transform(
    samples: &[f32],
    sample_rate: f64,
    gain_lin: f64,
    ceiling: Option<f64>,
) -> f64 {
    if samples.is_empty() || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return -120.0;
    }

    let mut filter = KWeightingFilter::new(sample_rate);
    let block_len = (0.4 * sample_rate).round().max(1.0) as usize;
    let step_len = (0.1 * sample_rate).round().max(1.0) as usize;

    let mut total_sq = 0.0_f64;
    if samples.len() < block_len {
        for &raw in samples {
            let mut s = if raw.is_finite() {
                f64::from(raw) * gain_lin
            } else {
                0.0
            };
            if let Some(c) = ceiling {
                s = soft_knee_limit(s, c);
            }
            let y = filter.process(s);
            total_sq += y * y;
        }
        let mean_sq = total_sq / samples.len() as f64;
        if mean_sq <= 1e-12 {
            return -120.0;
        }
        return -0.691 + 10.0 * mean_sq.log10();
    }

    // 100 ms sub-blocks combine into 400 ms BS.1770-4 gating windows with zero extra sample buffer.
    let mut sub_sq = Vec::with_capacity(samples.len() / step_len + 1);
    let mut cur_sq = 0.0_f64;
    let mut cur_count = 0_usize;
    for &raw in samples {
        let mut s = if raw.is_finite() {
            f64::from(raw) * gain_lin
        } else {
            0.0
        };
        if let Some(c) = ceiling {
            s = soft_knee_limit(s, c);
        }
        let y = filter.process(s);
        let y2 = y * y;
        total_sq += y2;
        cur_sq += y2;
        cur_count += 1;
        if cur_count == step_len {
            sub_sq.push((cur_sq, cur_count));
            cur_sq = 0.0;
            cur_count = 0;
        }
    }

    let full_mean_sq = total_sq / samples.len() as f64;
    if full_mean_sq <= 1e-12 {
        return -120.0;
    }

    if sub_sq.len() < 4 {
        return -0.691 + 10.0 * full_mean_sq.log10();
    }

    let mut block_means = Vec::with_capacity(sub_sq.len() - 3);
    let mut abs_sum = 0.0_f64;
    let mut abs_count = 0_usize;
    for w in sub_sq.windows(4) {
        let sum_sq: f64 = w.iter().map(|&(sq, _)| sq).sum();
        let count: usize = w.iter().map(|&(_, c)| c).sum();
        let mean_sq = sum_sq / count.max(1) as f64;
        block_means.push(mean_sq);
        let block_lufs = if mean_sq > 1e-12 {
            -0.691 + 10.0 * mean_sq.log10()
        } else {
            -120.0
        };
        if block_lufs > -70.0 {
            abs_sum += mean_sq;
            abs_count += 1;
        }
    }

    if abs_count == 0 {
        return -0.691 + 10.0 * full_mean_sq.log10();
    }

    let rel_threshold = (-0.691 + 10.0 * (abs_sum / abs_count as f64).log10()) - 10.0;
    let mut rel_sum = 0.0_f64;
    let mut rel_count = 0_usize;
    for &mean_sq in &block_means {
        if mean_sq > 1e-12 {
            let block_lufs = -0.691 + 10.0 * mean_sq.log10();
            if block_lufs > -70.0 && block_lufs > rel_threshold {
                rel_sum += mean_sq;
                rel_count += 1;
            }
        }
    }

    if rel_count == 0 {
        -0.691 + 10.0 * (abs_sum / abs_count as f64).log10()
    } else {
        -0.691 + 10.0 * (rel_sum / rel_count as f64).log10()
    }
}

/// Integrated loudness auto-mastering processor with smooth soft-knee peak ceiling.
#[derive(Clone, Copy, Debug)]
pub struct ListeningMaster {
    config: MasterConfig,
}

impl ListeningMaster {
    /// Creates a new auto-mastering processor from `config`.
    pub fn new(config: MasterConfig) -> Self {
        Self { config }
    }

    /// Returns the active mastering configuration.
    pub fn config(&self) -> MasterConfig {
        self.config
    }

    /// Measures integrated BS.1770-4 K-weighted loudness in LUFS for a mono buffer.
    pub fn measure_lufs(&self, samples: &[f32], sample_rate: f32) -> f32 {
        if samples.is_empty() || !sample_rate.is_finite() || sample_rate <= 0.0 {
            return -120.0;
        }
        measure_k_weighted_lufs_with_transform(samples, f64::from(sample_rate), 1.0, None) as f32
    }

    /// Normalizes a mono buffer in-place toward `target_lufs` while enforcing `true_peak_ceiling_db`.
    pub fn master_mono_in_place(&self, samples: &mut [f32], sample_rate: f32) -> MasterReport {
        for s in samples.iter_mut() {
            if !s.is_finite() {
                *s = 0.0;
            }
        }

        if samples.is_empty() || !sample_rate.is_finite() || sample_rate <= 0.0 {
            return MasterReport {
                input_lufs: -120.0,
                output_lufs: -120.0,
                gain_applied_db: 0.0,
                peak_after: 0.0,
            };
        }

        let sr = f64::from(sample_rate);
        let input_lufs = measure_k_weighted_lufs_with_transform(samples, sr, 1.0, None);
        if input_lufs <= -119.0 {
            return MasterReport {
                input_lufs: input_lufs as f32,
                output_lufs: input_lufs as f32,
                gain_applied_db: 0.0,
                peak_after: 0.0,
            };
        }

        let target = if self.config.target_lufs.is_finite() {
            f64::from(self.config.target_lufs)
        } else {
            -14.0
        };
        let max_gain_db = if self.config.max_gain_db.is_finite() {
            f64::from(self.config.max_gain_db).max(0.0)
        } else {
            24.0
        };
        let ceiling_db = if self.config.true_peak_ceiling_db.is_finite() {
            f64::from(self.config.true_peak_ceiling_db).min(0.0)
        } else {
            -1.0
        };
        let ceiling_lin = 10.0_f64.powf(ceiling_db / 20.0);

        let mut gain_db = (target - input_lufs).clamp(-60.0, max_gain_db);
        for _ in 0..4 {
            let gain_lin = 10.0_f64.powf(gain_db / 20.0);
            let predicted_lufs =
                measure_k_weighted_lufs_with_transform(samples, sr, gain_lin, Some(ceiling_lin));
            let err = target - predicted_lufs;
            if err.abs() <= 0.1 || (err > 0.0 && gain_db >= max_gain_db - 1e-4) {
                break;
            }
            let next_gain_db = (gain_db + err).clamp(-60.0, max_gain_db);
            if (next_gain_db - gain_db).abs() < 0.02 {
                break;
            }
            gain_db = next_gain_db;
        }

        let gain_lin = 10.0_f64.powf(gain_db / 20.0);
        let ceiling_f32 = ceiling_lin as f32;
        for s in samples.iter_mut() {
            let limited = soft_knee_limit(f64::from(*s) * gain_lin, ceiling_lin) as f32;
            *s = limited.clamp(-ceiling_f32, ceiling_f32);
        }
        let peak_after = limit_true_peak_in_place(samples, ceiling_lin) as f32;

        let output_lufs = measure_k_weighted_lufs_with_transform(samples, sr, 1.0, None);
        MasterReport {
            input_lufs: input_lufs as f32,
            output_lufs: output_lufs as f32,
            gain_applied_db: gain_db as f32,
            peak_after,
        }
    }
}

// ============================================================================
// 4. Transactional Undo Stack
// ============================================================================

/// Transactional undo/redo stack supporting compound edits and rollback ordering.
#[derive(Clone, Debug)]
pub struct AudioUndoStack<Op> {
    undo_stack: Vec<Vec<Op>>,
    redo_stack: Vec<Vec<Op>>,
    active_tx: Option<Vec<Op>>,
}

impl<Op> Default for AudioUndoStack<Op> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Op> AudioUndoStack<Op> {
    /// Creates an empty undo/redo stack.
    pub fn new() -> Self {
        Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            active_tx: None,
        }
    }

    /// Starts a compound transaction. Redundant nested calls merge cleanly into the open transaction.
    pub fn begin_transaction(&mut self) {
        if self.active_tx.is_none() {
            self.active_tx = Some(Vec::new());
        }
    }

    /// Appends an operation to the open transaction, or commits it immediately if none is open.
    pub fn push_op(&mut self, op: Op) {
        if let Some(tx) = self.active_tx.as_mut() {
            tx.push(op);
        } else {
            self.undo_stack.push(vec![op]);
            self.redo_stack.clear();
        }
    }

    /// Commits the active transaction and clears the redo stack. Returns `false` if no ops were committed.
    pub fn commit_transaction(&mut self) -> bool {
        let Some(tx) = self.active_tx.take() else {
            return false;
        };
        if tx.is_empty() {
            return false;
        }
        self.undo_stack.push(tx);
        self.redo_stack.clear();
        true
    }

    /// Aborts the active transaction and returns its operations in rollback (reverse) order.
    pub fn abort_transaction(&mut self) -> Vec<Op> {
        let Some(mut tx) = self.active_tx.take() else {
            return Vec::new();
        };
        tx.reverse();
        tx
    }

    /// Returns `true` if a transaction is currently open.
    pub fn in_transaction(&self) -> bool {
        self.active_tx.is_some()
    }

    /// Number of committed undo steps available.
    pub fn undo_depth(&self) -> usize {
        self.undo_stack.len()
    }

    /// Number of redo steps available.
    pub fn redo_depth(&self) -> usize {
        self.redo_stack.len()
    }
}

impl<Op: Clone> AudioUndoStack<Op> {
    /// Pops the latest committed transaction, pushes it to redo, and returns ops in rollback (reverse) order.
    pub fn undo(&mut self) -> Option<Vec<Op>> {
        let mut ops = self.undo_stack.pop()?;
        self.redo_stack.push(ops.clone());
        ops.reverse();
        Some(ops)
    }

    /// Pops the latest undone transaction, pushes it to undo, and returns ops in replay (forward) order.
    pub fn redo(&mut self) -> Option<Vec<Op>> {
        let ops = self.redo_stack.pop()?;
        self.undo_stack.push(ops.clone());
        Some(ops)
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        (sq / samples.len() as f64).sqrt() as f32
    }

    #[test]
    fn modal_resonator_all_bodies_and_excitations_decay_and_stay_finite() {
        let bodies = [
            ModalBodyKind::String,
            ModalBodyKind::Wood,
            ModalBodyKind::Glass,
            ModalBodyKind::Metal,
            ModalBodyKind::Membrane,
        ];
        let excitations = [
            ExcitationKind::Strike,
            ExcitationKind::Pluck,
            ExcitationKind::Bow,
            ExcitationKind::Dust,
        ];

        for body in bodies {
            for exc in excitations {
                let mut res = ModalResonator::new(48_000.0, body, 220.0).expect("valid params");
                res.excite(exc, 0.9, 0.65);

                let mut early = vec![0.0_f32; 24_000];
                let mut mid = vec![0.0_f32; 48_000];
                let mut late = vec![0.0_f32; 48_000];
                res.render_block(&mut early);
                res.render_block(&mut mid);
                res.render_block(&mut late);

                assert!(
                    early.iter().all(|s| s.is_finite())
                        && mid.iter().all(|s| s.is_finite())
                        && late.iter().all(|s| s.is_finite()),
                    "non-finite output for {body:?} / {exc:?}"
                );
                let r_early = rms(&early);
                let r_late = rms(&late);
                assert!(
                    r_early > 1e-4,
                    "silent output for {body:?} / {exc:?}: rms={r_early}"
                );
                assert!(
                    r_late < r_early,
                    "expected decay for {body:?} / {exc:?}: early={r_early}, late={r_late}"
                );
            }
        }
    }

    #[test]
    fn modal_resonator_mutate_is_deterministic_and_alters_spectrum() {
        let mut r1 = ModalResonator::new(48_000.0, ModalBodyKind::Metal, 330.0).expect("valid");
        let mut r2 = ModalResonator::new(48_000.0, ModalBodyKind::Metal, 330.0).expect("valid");
        let mut base = ModalResonator::new(48_000.0, ModalBodyKind::Metal, 330.0).expect("valid");

        r1.mutate(42, 0.6);
        r2.mutate(42, 0.6);

        r1.excite(ExcitationKind::Strike, 1.0, 0.8);
        r2.excite(ExcitationKind::Strike, 1.0, 0.8);
        base.excite(ExcitationKind::Strike, 1.0, 0.8);

        let mut b1 = vec![0.0_f32; 4096];
        let mut b2 = vec![0.0_f32; 4096];
        let mut bb = vec![0.0_f32; 4096];
        r1.render_block(&mut b1);
        r2.render_block(&mut b2);
        base.render_block(&mut bb);

        assert_eq!(b1, b2, "same seed must mutate deterministically");
        let diff_energy: f64 = b1
            .iter()
            .zip(bb.iter())
            .map(|(&x, &y)| {
                let d = f64::from(x - y);
                d * d
            })
            .sum();
        assert!(diff_energy > 1e-3, "mutation must alter spectral output");
    }

    #[test]
    fn modal_resonator_rejects_invalid_params() {
        assert!(ModalResonator::new(0.0, ModalBodyKind::String, 220.0).is_err());
        assert!(ModalResonator::new(48_000.0, ModalBodyKind::String, -10.0).is_err());
        assert!(ModalResonator::new(f32::NAN, ModalBodyKind::Glass, 220.0).is_err());
    }

    #[test]
    fn analyze_bpm_recovers_120_bpm_click_track() {
        let sr = 48_000.0_f32;
        let total = 4 * sr as usize;
        let mut buf = vec![0.0_f32; total];
        let beat_interval = (sr * 0.5) as usize; // 120 BPM = 0.5 s/beat.
        for beat in 0..8 {
            let start = beat * beat_interval;
            for k in 0..240 {
                if start + k < total {
                    let t = k as f32 / sr;
                    buf[start + k] = (2.0 * std::f32::consts::PI * 1000.0 * t).sin() * (-t * 250.0).exp();
                }
            }
        }
        let analysis = analyze_tempo_key_chords(&buf, sr);
        assert!(
            (analysis.bpm - 120.0).abs() <= 2.0,
            "expected 120 BPM ± 2, got {} (conf={})",
            analysis.bpm,
            analysis.bpm_confidence
        );
        assert!(analysis.bpm_confidence > 0.3);
    }

    #[test]
    fn analyze_key_and_chords_detects_c_major_and_a_minor() {
        let sr = 48_000.0_f32;
        let n = 48_000_usize;

        let synth_triad = |freqs: [f32; 3]| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let t = i as f32 / sr;
                    freqs
                        .iter()
                        .map(|&f| (2.0 * std::f32::consts::PI * f * t).sin())
                        .sum::<f32>()
                        / 3.0
                })
                .collect()
        };

        // C4 (261.63), E4 (329.63), G4 (392.00) -> C major (root_pc = 0, is_minor = false).
        let c_maj = synth_triad([261.6256, 329.6276, 391.9954]);
        let res_c = analyze_tempo_key_chords(&c_maj, sr);
        assert_eq!(res_c.key_root_pc, 0);
        assert!(!res_c.is_minor);
        assert!(!res_c.chords.is_empty());
        assert_eq!(res_c.chords[0].root_pc, 0);
        assert!(!res_c.chords[0].is_minor);

        // A3 (220.00), C4 (261.63), E4 (329.63) -> A minor (root_pc = 9, is_minor = true).
        let a_min = synth_triad([220.0, 261.6256, 329.6276]);
        let res_a = analyze_tempo_key_chords(&a_min, sr);
        assert_eq!(res_a.key_root_pc, 9);
        assert!(res_a.is_minor);
        assert!(!res_a.chords.is_empty());
        assert_eq!(res_a.chords[0].root_pc, 9);
        assert!(res_a.chords[0].is_minor);
    }

    #[test]
    fn analyze_chords_partitions_spans_without_overlap() {
        let sr = 48_000.0_f32;
        let n = 48_000_usize;
        let synth_triad = |freqs: [f32; 3]| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let t = i as f32 / sr;
                    freqs
                        .iter()
                        .map(|&f| (2.0 * std::f32::consts::PI * f * t).sin())
                        .sum::<f32>()
                        / 3.0
                })
                .collect()
        };

        let mut combined = synth_triad([261.6256, 329.6276, 391.9954]);
        combined.extend(synth_triad([220.0, 261.6256, 329.6276]));

        let res = analyze_tempo_key_chords(&combined, sr);
        assert!(res.chords.len() >= 2, "expected chord change, got {:?}", res.chords);
        assert_eq!((res.chords[0].root_pc, res.chords[0].is_minor), (0, false));
        let last = res.chords.last().unwrap();
        assert_eq!((last.root_pc, last.is_minor), (9, true));
        for c in &res.chords {
            assert!(c.start_s < c.end_s, "degenerate chord span: {c:?}");
        }
        for w in res.chords.windows(2) {
            assert!(
                w[0].end_s <= w[1].start_s,
                "overlapping chord spans: {:?} vs {:?}",
                w[0],
                w[1]
            );
        }
    }

    #[test]
    fn analyze_handles_empty_short_silent_and_nan() {
        let empty = analyze_tempo_key_chords(&[], 48_000.0);
        assert_eq!(empty.bpm, 0.0);
        assert!(empty.chords.is_empty());

        let short = analyze_tempo_key_chords(&[0.1, -0.2, 0.3], 48_000.0);
        assert!(short.bpm.is_finite());

        let silent = analyze_tempo_key_chords(&vec![0.0_f32; 24_000], 48_000.0);
        assert_eq!(silent.bpm, 0.0);
        assert!(silent.chords.is_empty());

        let nan_buf = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 0.1];
        let nan_res = analyze_tempo_key_chords(&nan_buf, 48_000.0);
        assert!(nan_res.bpm.is_finite() && nan_res.key_confidence.is_finite());
    }

    #[test]
    fn k_weighting_1khz_gain_matches_bs1770_calibration() {
        let sr = 48_000.0_f64;
        let mut filter = KWeightingFilter::new(sr);
        let freq = 1000.0_f64;
        let n = 48_000_usize;
        let mut sum_sq = 0.0_f64;
        // Skip first 4800 samples of filter startup transient.
        for i in 0..n {
            let x = (2.0 * PI * freq * i as f64 / sr).sin();
            let y = filter.process(x);
            if i >= 4800 {
                sum_sq += y * y;
            }
        }
        let rms_in_sq = 0.5_f64;
        let rms_out_sq = sum_sq / (n - 4800) as f64;
        let filter_gain_db = 10.0 * (rms_out_sq / rms_in_sq).log10();
        let calibrated_gain_db = filter_gain_db - 0.691;
        assert!(
            calibrated_gain_db.abs() < 0.1,
            "expected BS.1770-4 calibrated 1 kHz gain ≈ 0 dB, got {calibrated_gain_db:.4} dB (filter={filter_gain_db:.4} dB)"
        );
    }

    #[test]
    fn listening_master_converges_quiet_and_loud_signals_and_enforces_ceiling() {
        let master = ListeningMaster::new(MasterConfig::default());
        let sr = 48_000.0_f32;
        let n = 48_000_usize; // 1 second

        let gen_sine_at_lufs = |target_lufs: f32| -> Vec<f32> {
            // RMS = 10^(lufs/20), peak = RMS * sqrt(2) for 1 kHz sine (since calibrated 1 kHz K-gain ≈ 0 dB).
            let amp = 10.0_f32.powf(target_lufs / 20.0) * std::f32::consts::SQRT_2;
            (0..n)
                .map(|i| amp * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / sr).sin())
                .collect()
        };

        let mut quiet = gen_sine_at_lufs(-28.0);
        let q_rep = master.master_mono_in_place(&mut quiet, sr);
        assert!(
            (q_rep.input_lufs - (-28.0)).abs() <= 0.5,
            "quiet input LUFS={}",
            q_rep.input_lufs
        );
        assert!(
            (q_rep.output_lufs - (-14.0)).abs() <= 0.5,
            "quiet output LUFS={}",
            q_rep.output_lufs
        );
        assert!(q_rep.peak_after <= 0.892, "peak={}", q_rep.peak_after);

        let mut loud = gen_sine_at_lufs(-6.0);
        let l_rep = master.master_mono_in_place(&mut loud, sr);
        assert!(
            (l_rep.input_lufs - (-6.0)).abs() <= 0.5,
            "loud input LUFS={}",
            l_rep.input_lufs
        );
        assert!(
            (l_rep.output_lufs - (-14.0)).abs() <= 0.5,
            "loud output LUFS={}",
            l_rep.output_lufs
        );
        assert!(l_rep.peak_after <= 0.892, "peak={}", l_rep.peak_after);

        // High-crest spike signal should stay strictly below -1.0 dBTP ceiling (≈ 0.89125).
        let mut spiky = gen_sine_at_lufs(-20.0);
        spiky[10_000] = 0.99;
        spiky[20_000] = -0.99;
        let s_rep = master.master_mono_in_place(&mut spiky, sr);
        assert!(s_rep.peak_after <= 0.8915, "spiky peak={}", s_rep.peak_after);
    }

    #[test]
    fn listening_master_handles_empty_and_nan_safely() {
        let master = ListeningMaster::new(MasterConfig::default());
        let rep_empty = master.master_mono_in_place(&mut [], 48_000.0);
        assert_eq!(rep_empty.peak_after, 0.0);

        let mut nan_buf = vec![f32::NAN, 0.0, f32::INFINITY, -0.05, 0.05];
        let rep_nan = master.master_mono_in_place(&mut nan_buf, 48_000.0);
        assert!(rep_nan.output_lufs.is_finite());
        assert!(rep_nan.peak_after.is_finite());
        assert!(nan_buf.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn listening_master_enforces_true_peak_ceiling_on_intersample_overs() {
        let sr = 48_000.0_f32;
        let n = 48_000_usize;
        let ceiling_db = -1.0_f32;
        let ceiling_lin = 10.0_f64.powf(f64::from(ceiling_db) / 20.0);
        let master = ListeningMaster::new(MasterConfig {
            target_lufs: 0.0,
            true_peak_ceiling_db: ceiling_db,
            max_gain_db: 24.0,
        });

        // 12 kHz sine at 48 kHz with pi/4 phase offset: samples are ±A/sqrt(2), true peak is A.
        // Compute phase in f64 so adjacent samples stay in exact 90-degree quadrature across 48k frames.
        let amp = 0.966_f64;
        let mut buf: Vec<f32> = (0..n)
            .map(|i| {
                let phase = 2.0 * PI * 12_000.0 * (i as f64 / f64::from(sr))
                    + std::f64::consts::FRAC_PI_4;
                (amp * phase.sin()) as f32
            })
            .collect();

        let rep = master.master_mono_in_place(&mut buf, sr);
        assert!(
            f64::from(rep.peak_after) <= ceiling_lin + 1e-5,
            "reported true peak {} exceeds ceiling {ceiling_lin}",
            rep.peak_after
        );

        // At fs/4, consecutive interior samples are in exact 90-degree quadrature,
        // so hypot(s[i], s[i+1]) is the exact reconstructed analog envelope peak.
        let reconstructed_peak = buf[64..n - 64]
            .windows(2)
            .map(|w| f64::from(w[0]).hypot(f64::from(w[1])))
            .fold(0.0_f64, f64::max);
        assert!(
            reconstructed_peak <= ceiling_lin + 1e-5,
            "reconstructed intersample peak {reconstructed_peak:.6} exceeds ceiling {ceiling_lin:.6} (reported peak_after={})",
            rep.peak_after
        );
    }

    #[test]
    fn undo_stack_commit_abort_compound_undo_redo_and_clear() {
        let mut stack = AudioUndoStack::<i32>::new();
        assert!(!stack.in_transaction());
        assert_eq!(stack.undo_depth(), 0);
        assert_eq!(stack.redo_depth(), 0);
        assert!(!stack.commit_transaction());

        // Compound commit with nested-safe begin_transaction.
        stack.begin_transaction();
        stack.begin_transaction();
        assert!(stack.in_transaction());
        stack.push_op(1);
        stack.push_op(2);
        stack.push_op(3);
        assert!(stack.commit_transaction());
        assert!(!stack.in_transaction());
        assert_eq!(stack.undo_depth(), 1);

        // Abort returns ops in rollback (reverse) order without changing depth.
        stack.begin_transaction();
        stack.push_op(10);
        stack.push_op(20);
        assert_eq!(stack.abort_transaction(), vec![20, 10]);
        assert!(!stack.in_transaction());
        assert_eq!(stack.undo_depth(), 1);

        // Undo returns rollback order; redo returns replay order.
        assert_eq!(stack.undo(), Some(vec![3, 2, 1]));
        assert_eq!(stack.undo_depth(), 0);
        assert_eq!(stack.redo_depth(), 1);

        assert_eq!(stack.redo(), Some(vec![1, 2, 3]));
        assert_eq!(stack.undo_depth(), 1);
        assert_eq!(stack.redo_depth(), 0);

        // Undo then new commit clears redo stack.
        assert_eq!(stack.undo(), Some(vec![3, 2, 1]));
        assert_eq!(stack.redo_depth(), 1);
        stack.begin_transaction();
        stack.push_op(99);
        assert!(stack.commit_transaction());
        assert_eq!(stack.redo_depth(), 0);
        assert_eq!(stack.undo_depth(), 1);
        assert_eq!(stack.undo(), Some(vec![99]));
    }
}
