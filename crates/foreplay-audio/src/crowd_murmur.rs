// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-allocation 10,000-person acoustic crowd murmur bed (`#954` Moonshot #3).
//!
//! Replaces up to 10,000 individual voice channels with a single stereo
//! procedural bed composed of 3 parallel formant-chatter SVF bands driven by
//! decorrelated noise and 3 staggered syllable-rate LFOs (`3.5 Hz`, `4.7 Hz`,
//! `6.1 Hz`). Center frequencies, Q, modulation depth, and burst density morph
//! continuously with [`CrowdMoodHistogram`].

#![forbid(unsafe_code)]

use std::f32::consts::TAU;

use crate::island_soundscape::Svf;

/// Maximum per-sample contribution of the crowd bed so murmur never drowns hero voices.
pub const CROWD_MURMUR_MAX_GAIN: f32 = 0.35;

/// Sub-block control rate (samples) for LFO syllable envelopes and SVF coeffs.
const SUB_BLOCK: usize = 32;

/// Summary histogram describing a distant or surrounding crowd of up to 10k+ people.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrowdMoodHistogram {
    /// Total people contributing incoherent acoustic energy.
    pub total_people: u32,
    /// Happy / cheerful / laughing energy weight (`0.0..=1.0`).
    pub happy: f32,
    /// Angry / agitated / shouting energy weight (`0.0..=1.0`).
    pub angry: f32,
    /// Panic / fleeing / screaming energy weight (`0.0..=1.0`).
    pub panic: f32,
    /// Mourning / subdued / hushed energy weight (`0.0..=1.0`).
    pub mourn: f32,
    /// Spatial crowd packing density (`0.0..=1.0`).
    pub density: f32,
    /// Effective distance from the listener to the crowd centroid (m).
    pub distance_m: f32,
}

impl CrowdMoodHistogram {
    /// Empty silent crowd preset.
    pub const CALM_EMPTY: Self = Self {
        total_people: 0,
        happy: 0.0,
        angry: 0.0,
        panic: 0.0,
        mourn: 0.0,
        density: 0.0,
        distance_m: 0.0,
    };

    /// Clamps all weights to finite safe bounds (`[0.0, 1.0]`, distance `[0.0, 2000.0]`).
    #[must_use]
    pub fn sanitize(self) -> Self {
        let unit = |x: f32| {
            if x.is_finite() {
                x.clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        let distance_m = if self.distance_m.is_finite() {
            self.distance_m.clamp(0.0, 2_000.0)
        } else {
            2_000.0
        };
        Self {
            total_people: self.total_people,
            happy: unit(self.happy),
            angry: unit(self.angry),
            panic: unit(self.panic),
            mourn: unit(self.mourn),
            density: unit(self.density),
            distance_m,
        }
    }
}

impl Default for CrowdMoodHistogram {
    fn default() -> Self {
        Self::CALM_EMPTY
    }
}

/// Pure-stack, zero-allocation stereo crowd murmur synthesizer.
#[derive(Clone, Debug)]
pub struct CrowdMurmurBed {
    sr: f32,
    inv_sr: f32,
    target: CrowdMoodHistogram,
    cur_happy: f32,
    cur_angry: f32,
    cur_panic: f32,
    cur_mourn: f32,
    cur_gain: f32,
    cur_air_hz: f32,
    lfo_phase: [f32; 3],
    rng_l: u64,
    rng_r: u64,
    // 3 stereo formant-chatter SVF bands (low chest, mid syllable, high excitement/panic).
    band_l: [Svf; 3],
    band_r: [Svf; 3],
    air_l: Svf,
    air_r: Svf,
}

impl Default for CrowdMurmurBed {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl CrowdMurmurBed {
    /// Creates a new zero-allocation crowd murmur bed at `sample_rate` Hz.
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        let sr = if sample_rate.is_finite() && sample_rate > 8_000.0 {
            sample_rate
        } else {
            48_000.0
        };
        Self {
            sr,
            inv_sr: 1.0 / sr,
            target: CrowdMoodHistogram::CALM_EMPTY,
            cur_happy: 0.0,
            cur_angry: 0.0,
            cur_panic: 0.0,
            cur_mourn: 0.0,
            cur_gain: 0.0,
            cur_air_hz: 14_000.0,
            lfo_phase: [0.0, 1.7, 3.9],
            rng_l: 0x9e37_79b9_7f4a_7c15,
            rng_r: 0xd1b5_4a32_d192_ed03,
            band_l: [Svf::default(); 3],
            band_r: [Svf::default(); 3],
            air_l: Svf::default(),
            air_r: Svf::default(),
        }
    }

    /// Updates the crowd mood histogram (sanitized immediately; DSP smooths transitions).
    pub fn set_histogram(&mut self, hist: CrowdMoodHistogram) {
        self.target = hist.sanitize();
    }

    /// Current sanitized crowd mood histogram.
    #[must_use]
    pub const fn histogram(&self) -> CrowdMoodHistogram {
        self.target
    }

    #[inline]
    fn next_noise(state: &mut u64) -> f32 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        ((x >> 40) as f32 * (1.0 / 8_388_608.0)) - 1.0
    }

    #[inline]
    fn target_gain_and_air(hist: CrowdMoodHistogram) -> (f32, f32) {
        if hist.total_people == 0 || hist.density <= 0.0 {
            return (0.0, 14_000.0);
        }
        // Incoherent summation: 10 * log10(N) saturating cleanly up to 10,000+ people.
        let people_db_norm = (10.0 * (hist.total_people as f32).max(1.0).log10() * (1.0 / 40.0))
            .clamp(0.0, 1.0);
        let density_gain = hist.density.sqrt();
        // Smooth inverse-distance attenuation + far fade.
        let dist_atten = (1.0 / (1.0 + hist.distance_m * (1.0 / 18.0)))
            * (1.0 - hist.distance_m * (1.0 / 600.0)).clamp(0.0, 1.0);
        // Mood energy modulation: mourn hushes slightly, angry/panic project louder.
        let mood_drive = (1.0 + 0.18 * hist.happy + 0.40 * hist.angry + 0.55 * hist.panic
            - 0.35 * hist.mourn)
            .clamp(0.45, 1.65);
        let gain = (0.28 * people_db_norm * density_gain * dist_atten * mood_drive)
            .clamp(0.0, CROWD_MURMUR_MAX_GAIN);
        let air_hz = (14_000.0 / (1.0 + hist.distance_m * 0.03)).max(450.0);
        (gain, air_hz)
    }

    /// Mixes the crowd murmur bed additively into `dst` (zero allocations, NaN-safe,
    /// bed contribution clamped to `[-0.35, 0.35]`).
    pub fn render_stereo(&mut self, dst: &mut [[f32; 2]]) {
        if dst.is_empty() {
            return;
        }
        let (target_gain, target_air_hz) = Self::target_gain_and_air(self.target);
        if target_gain == 0.0 && self.cur_gain < 1e-5 {
            self.cur_gain = 0.0;
            return;
        }

        let sr = self.sr;
        let inv_sr = self.inv_sr;
        let mut idx = 0usize;
        let total = dst.len();

        // Staggered syllable LFO rates (Hz).
        const LFO_HZ: [f32; 3] = [3.5, 4.7, 6.1];

        while idx < total {
            let chunk = (total - idx).min(SUB_BLOCK);
            let dt = chunk as f32 * inv_sr;
            let smooth = (1.0 - (-dt * 18.0).exp()).clamp(0.02, 1.0);

            self.cur_happy += (self.target.happy - self.cur_happy) * smooth;
            self.cur_angry += (self.target.angry - self.cur_angry) * smooth;
            self.cur_panic += (self.target.panic - self.cur_panic) * smooth;
            self.cur_mourn += (self.target.mourn - self.cur_mourn) * smooth;
            self.cur_gain += (target_gain - self.cur_gain) * smooth;
            self.cur_air_hz += (target_air_hz - self.cur_air_hz) * smooth;

            let happy = self.cur_happy;
            let angry = self.cur_angry;
            let panic = self.cur_panic;
            let mourn = self.cur_mourn;
            let agitate = (angry * 0.7 + panic).clamp(0.0, 1.0);

            // Mood-shaped formant centers (Hz), Q, and band mix weights.
            let f0 = (310.0 + 45.0 * happy + 65.0 * angry + 100.0 * panic - 70.0 * mourn)
                .clamp(240.0, 420.0);
            let f1 = (780.0 + 120.0 * happy + 190.0 * angry + 300.0 * panic - 180.0 * mourn)
                .clamp(600.0, 1_100.0);
            let f2 = (1_920.0 + 260.0 * happy + 500.0 * angry + 850.0 * panic - 320.0 * mourn)
                .clamp(1_600.0, 2_800.0);

            let q0 = 1.6 + 0.9 * mourn + 0.4 * angry;
            let q1 = 2.0 + 1.1 * happy + 1.4 * agitate;
            let q2 = 2.4 + 1.8 * agitate + 0.5 * happy;

            let (g0, k0, a0) = Svf::coeffs(f0, q0, sr);
            let (g1, k1, a1) = Svf::coeffs(f1, q1, sr);
            let (g2, k2, a2) = Svf::coeffs(f2, q2, sr);
            let (ga, ka, aa) = Svf::coeffs(self.cur_air_hz, 0.707, sr);

            // Advance staggered LFOs at syllable rate (sped slightly under anger/panic).
            let rate_scale = (1.0 + 0.15 * happy + 0.42 * angry + 0.75 * panic - 0.35 * mourn)
                .clamp(0.55, 1.85);
            let mod_depth = (0.35 + 0.25 * happy + 0.30 * agitate - 0.18 * mourn).clamp(0.15, 0.85);

            for b in 0..3 {
                self.lfo_phase[b] = (self.lfo_phase[b] + TAU * LFO_HZ[b] * rate_scale * dt) % TAU;
            }
            let e0 = (1.0 - mod_depth * 0.5) + mod_depth * 0.5 * self.lfo_phase[0].sin();
            let e1 = (1.0 - mod_depth * 0.55) + mod_depth * 0.55 * self.lfo_phase[1].sin();
            let e2 = (1.0 - mod_depth * 0.65) + mod_depth * 0.65 * self.lfo_phase[2].sin();

            // Band weights: mourn favors chest murmur; panic/angry drive upper overtones.
            let w0 = (0.72 + 0.38 * mourn - 0.12 * panic).clamp(0.35, 1.2) * e0;
            let w1 = (0.56 + 0.26 * happy + 0.22 * angry + 0.18 * panic - 0.22 * mourn)
                .clamp(0.25, 1.25)
                * e1;
            let w2 = (0.14 + 0.18 * happy + 0.42 * angry + 0.78 * panic - 0.10 * mourn)
                .clamp(0.03, 1.35)
                * e2;

            // Burst density (occasional loud foreground shout/gasp inside large crowds).
            let burst_prob = (0.002 + 0.006 * happy + 0.015 * angry + 0.028 * panic) * (1.0 - 0.8 * mourn);
            let gain = self.cur_gain;

            for out in &mut dst[idx..idx + chunk] {
                let mut nl = Self::next_noise(&mut self.rng_l);
                let mut nr = Self::next_noise(&mut self.rng_r);
                if burst_prob > 0.0 {
                    // Sparse syllable peaks from upper RNG bits (zero extra RNG call).
                    let peak_l = ((self.rng_l >> 24) & 0xFFFF) as f32 * (1.0 / 65_536.0);
                    let peak_r = ((self.rng_r >> 24) & 0xFFFF) as f32 * (1.0 / 65_536.0);
                    if peak_l < burst_prob {
                        nl *= 2.1;
                    }
                    if peak_r < burst_prob {
                        nr *= 2.1;
                    }
                }

                let (_, bl0, _) = self.band_l[0].run_coeffs(nl, g0, k0, a0);
                let (_, bl1, _) = self.band_l[1].run_coeffs(nl, g1, k1, a1);
                let (_, bl2, _) = self.band_l[2].run_coeffs(nl, g2, k2, a2);
                let (_, br0, _) = self.band_r[0].run_coeffs(nr, g0, k0, a0);
                let (_, br1, _) = self.band_r[1].run_coeffs(nr, g1, k1, a1);
                let (_, br2, _) = self.band_r[2].run_coeffs(nr, g2, k2, a2);

                let sum_l = (bl0 * w0 + bl1 * w1 + bl2 * w2) * gain;
                let sum_r = (br0 * w0 + br1 * w1 + br2 * w2) * gain;

                let (al, _, _) = self.air_l.run_coeffs(sum_l, ga, ka, aa);
                let (ar, _, _) = self.air_r.run_coeffs(sum_r, ga, ka, aa);

                let sl = if al.is_finite() {
                    al.clamp(-CROWD_MURMUR_MAX_GAIN, CROWD_MURMUR_MAX_GAIN)
                } else {
                    0.0
                };
                let sr_out = if ar.is_finite() {
                    ar.clamp(-CROWD_MURMUR_MAX_GAIN, CROWD_MURMUR_MAX_GAIN)
                } else {
                    0.0
                };

                out[0] += sl;
                out[1] += sr_out;
            }

            idx += chunk;
        }
    }
}
