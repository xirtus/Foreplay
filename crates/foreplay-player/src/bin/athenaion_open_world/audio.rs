// SPDX-License-Identifier: MPL-2.0
//! Zero-asset procedural Mediterranean audio synthesizer for the Athenaion Aegean Open World.
//!
//! Synthesizes 48 kHz stereo audio in real time via [`foreplay_audio::CpalAudioDriver`]
//! (with automatic `HeadlessVirtual` fallback when no audio hardware is present):
//! - RPM-mapped car engine & exhaust harmonics + intake buzz
//! - Speed- and drift-scaled tire scrub & wind rush
//! - Distance-attenuated Aegean Sea surf swell
//! - Plaza fountain water sparkle
//! - Modal stone/cobble footsteps triggered on `walk_phase` zero-crossings

#![forbid(unsafe_code)]

use std::f32::consts::TAU;

use foreplay_audio::CpalAudioDriver;

use super::types::FountainPlaza;
use super::world_gen::AegeanTerrain;

const TARGET_SAMPLE_RATE: u32 = 48_000;
const MAX_BUFFERED_FRAMES: usize = 4096;

/// Procedural Mediterranean stereo audio engine.
pub struct AegeanAudio {
    driver: CpalAudioDriver,
    sample_rate: f32,
    rng_state: u32,

    // Engine synthesis state
    engine_phase: f32,
    engine_rpm: f32,
    engine_gain: f32,

    // Wind & tire scrub filter state
    wind_lp: f32,
    scrub_lp: f32,
    scrub_bp: f32,
    scrub_gain: f32,

    // Aegean sea surf state
    sea_lfo_phase: f32,
    sea_lp1: f32,
    sea_lp2: f32,
    sea_gain: f32,

    // Fountain sparkle state
    prev_noise: f32,
    sparkle_phase: f32,
    sparkle_freq: f32,
    sparkle_env: f32,
    fountain_gain: f32,

    // Modal stone footstep state
    prev_walk_phase: f32,
    foot_active: bool,
    foot_time: f32,
    foot_amp: f32,
    foot_pan: f32,
    foot_pitch_mul: f32,

    scratch_frames: Vec<[f32; 2]>,
}

impl Default for AegeanAudio {
    fn default() -> Self {
        Self::new()
    }
}

impl AegeanAudio {
    /// Initialize the procedural audio synthesizer on the default output device (48 kHz).
    pub fn new() -> Self {
        let driver = CpalAudioDriver::try_start_default_output(TARGET_SAMPLE_RATE);
        let sample_rate = driver.sample_rate().max(8_000) as f32;
        Self {
            driver,
            sample_rate,
            rng_state: 0x6D2B_79F5,
            engine_phase: 0.0,
            engine_rpm: 850.0,
            engine_gain: 0.0,
            wind_lp: 0.0,
            scrub_lp: 0.0,
            scrub_bp: 0.0,
            scrub_gain: 0.0,
            sea_lfo_phase: 0.0,
            sea_lp1: 0.0,
            sea_lp2: 0.0,
            sea_gain: 0.0,
            prev_noise: 0.0,
            sparkle_phase: 0.0,
            sparkle_freq: 2200.0,
            sparkle_env: 0.0,
            fountain_gain: 0.0,
            prev_walk_phase: 0.0,
            foot_active: false,
            foot_time: 0.0,
            foot_amp: 0.0,
            foot_pan: 0.12,
            foot_pitch_mul: 1.0,
            scratch_frames: Vec::with_capacity(2048),
        }
    }

    /// Advance all procedural audio layers by `dt` seconds and push bounded stereo frames.
    #[allow(clippy::too_many_arguments)]
    pub fn step_and_push(
        &mut self,
        dt: f32,
        cam_pos: [f32; 3],
        driving_speed_mps: Option<f32>,
        throttle: f32,
        drifting: bool,
        on_foot_speed: f32,
        walk_phase: f32,
        terrain: &AegeanTerrain,
        fountains: &[FountainPlaza],
    ) {
        let dt = dt.clamp(0.0, 0.05);
        if dt <= 0.0 {
            return;
        }

        // Detect walk-cycle zero-crossings for modal stone footsteps when on foot.
        if driving_speed_mps.is_none() && on_foot_speed > 0.35 {
            let s_prev = self.prev_walk_phase.sin();
            let s_curr = walk_phase.sin();
            if (s_prev < 0.0 && s_curr >= 0.0) || (s_prev >= 0.0 && s_curr < 0.0) {
                self.foot_active = true;
                self.foot_time = 0.0;
                self.foot_amp = (on_foot_speed / 5.2).clamp(0.35, 1.15) * 0.28;
                self.foot_pan = -self.foot_pan;
                self.foot_pitch_mul = 0.94 + self.next_unit_rand() * 0.12;
            }
        }
        self.prev_walk_phase = walk_phase;

        // Compute target environmental & vehicle gains.
        let water_dist = terrain.water_sdf(cam_pos[0], cam_pos[2]).max(0.0);
        let target_sea_gain = (1.0 / (1.0 + (water_dist / 42.0).powi(2))) * 0.20;

        let mut min_fountain_dist_sq = f32::INFINITY;
        for f in fountains {
            let dx = cam_pos[0] - f.x;
            let dz = cam_pos[2] - f.z;
            let d_sq = dx * dx + dz * dz;
            if d_sq < min_fountain_dist_sq {
                min_fountain_dist_sq = d_sq;
            }
        }
        let target_fountain_gain = if min_fountain_dist_sq.is_finite() {
            (1.0 / (1.0 + min_fountain_dist_sq / (15.0 * 15.0))) * 0.14
        } else {
            0.0
        };

        let (target_engine_gain, target_rpm, active_speed, target_scrub) = if let Some(speed) =
            driving_speed_mps
        {
            let speed_abs = speed.abs();
            let speed_norm = (speed_abs / 45.0).clamp(0.0, 1.0);
            // Simulated stepped 5-speed RPM curve + throttle load.
            let gear_saw = (speed_norm * 4.2).fract();
            let rpm =
                900.0 + speed_norm * 2800.0 + gear_saw * 1350.0 + throttle.clamp(0.0, 1.0) * 1250.0;
            let scrub = if drifting && speed_abs > 3.0 {
                (speed_abs / 22.0).clamp(0.2, 1.0) * 0.24
            } else {
                0.0
            };
            (0.22, rpm.clamp(850.0, 6800.0), speed_abs, scrub)
        } else {
            (0.0, 850.0, on_foot_speed.abs(), 0.0)
        };

        let wind_level = ((active_speed / 45.0).powf(1.45) * 0.18).clamp(0.0, 0.20);

        // Bound ring-buffer fill so we never overflow or accumulate latency.
        let rb = self.driver.ring_buffer();
        let desired_frames = (dt * self.sample_rate).round() as usize;
        let headroom = MAX_BUFFERED_FRAMES.saturating_sub(rb.available_read());
        let frames_to_gen = desired_frames.min(headroom).min(rb.available_write());
        if frames_to_gen == 0 {
            return;
        }

        self.scratch_frames.clear();
        self.scratch_frames.reserve(frames_to_gen);

        let inv_sr = 1.0 / self.sample_rate;
        let smooth_k = (12.0 * inv_sr).min(1.0);

        for _ in 0..frames_to_gen {
            self.engine_rpm += (target_rpm - self.engine_rpm) * smooth_k;
            self.engine_gain += (target_engine_gain - self.engine_gain) * smooth_k;
            self.scrub_gain += (target_scrub - self.scrub_gain) * smooth_k;
            self.sea_gain += (target_sea_gain - self.sea_gain) * smooth_k;
            self.fountain_gain += (target_fountain_gain - self.fountain_gain) * smooth_k;

            let noise = self.next_signed_rand();

            // 1. Car Engine & Exhaust (fundamental + 2nd/3rd harmonics + intake buzz).
            let mut engine_sig = 0.0_f32;
            if self.engine_gain > 1e-4 {
                let f0 = self.engine_rpm / 30.0;
                self.engine_phase = (self.engine_phase + f0 * inv_sr).fract();
                let p = self.engine_phase * TAU;
                let fundamental = p.sin();
                let h2 = (p * 2.0).sin() * 0.52;
                let h3 = (p * 3.0).sin() * 0.26;
                let intake = (p * 5.0).sin() * (0.08 + 0.10 * throttle.clamp(0.0, 1.0));
                engine_sig = ((fundamental + h2 + h3 + intake) * 0.85).tanh() * self.engine_gain;
            }

            // 2. Tire Scrub & Wind Rush.
            self.wind_lp += (noise - self.wind_lp) * 0.045;
            let wind_sig = self.wind_lp * wind_level;

            let scrub_hp = noise - self.scrub_lp;
            self.scrub_lp += scrub_hp * 0.12;
            self.scrub_bp += (scrub_hp - self.scrub_bp) * 0.22;
            let scrub_sig = self.scrub_bp * self.scrub_gain;

            // 3. Aegean Sea Surf (slow swelling pink-filtered surf wash).
            self.sea_lfo_phase = (self.sea_lfo_phase + 0.13 * inv_sr) % TAU;
            let swell = 0.55
                + 0.45 * (self.sea_lfo_phase.sin() * 0.7 + (self.sea_lfo_phase * 0.53).cos() * 0.3);
            self.sea_lp1 += (noise - self.sea_lp1) * 0.028;
            self.sea_lp2 += (self.sea_lp1 - self.sea_lp2) * 0.014;
            let sea_l = self.sea_lp2 * swell * self.sea_gain;
            let sea_r = (self.sea_lp2 * 0.85 + self.sea_lp1 * 0.15) * swell * self.sea_gain;

            // 4. Fountain Water Sparkle (high-band splash + bubbling droplets).
            let hp_splash = noise - self.prev_noise;
            self.prev_noise = noise;
            if self.sparkle_env < 0.01 && self.next_unit_rand() < 0.0009 {
                self.sparkle_env = 0.5 + self.next_unit_rand() * 0.5;
                self.sparkle_freq = 1650.0 + self.next_unit_rand() * 1750.0;
            }
            self.sparkle_env *= 0.9965;
            self.sparkle_phase = (self.sparkle_phase + self.sparkle_freq * inv_sr).fract();
            let droplet = (self.sparkle_phase * TAU).sin() * self.sparkle_env * 0.25;
            let fountain_sig = (hp_splash * 0.35 + droplet) * self.fountain_gain;

            // 5. Modal Stone Footsteps.
            let mut foot_l = 0.0_f32;
            let mut foot_r = 0.0_f32;
            if self.foot_active {
                let t = self.foot_time;
                if t > 0.085 {
                    self.foot_active = false;
                } else {
                    let env = (-52.0 * t).exp();
                    let m0 = (TAU * 310.0 * self.foot_pitch_mul * t).sin() * 0.55;
                    let m1 =
                        (TAU * 780.0 * self.foot_pitch_mul * t).sin() * 0.32 * (-85.0 * t).exp();
                    let m2 =
                        (TAU * 1420.0 * self.foot_pitch_mul * t).sin() * 0.18 * (-130.0 * t).exp();
                    let tap = (m0 + m1 + m2) * env * self.foot_amp;
                    foot_l = tap * (0.5 - self.foot_pan);
                    foot_r = tap * (0.5 + self.foot_pan);
                    self.foot_time += inv_sr;
                }
            }

            let mono_shared = engine_sig + wind_sig + scrub_sig + fountain_sig;
            let left = ((mono_shared + sea_l + foot_l) * 0.85).tanh();
            let right = ((mono_shared + sea_r + foot_r) * 0.85).tanh();
            self.scratch_frames.push([left, right]);
        }

        self.driver.push_frames(&self.scratch_frames);
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        x
    }

    #[inline]
    fn next_unit_rand(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }

    #[inline]
    fn next_signed_rand(&mut self) -> f32 {
        self.next_unit_rand() * 2.0 - 1.0
    }
}
