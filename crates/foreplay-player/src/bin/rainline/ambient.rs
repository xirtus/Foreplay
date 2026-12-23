// SPDX-License-Identifier: MPL-2.0

use super::{mud_cinema_audio, mud_drive::Drive};
use bevy_math::Vec3;
use foreplay_audio::CpalAudioDriver;
use foreplay_audio::klank_canopy::{CanopyAcousticFieldReport, CanopyWindDrive, KlankCanopySynth};
use foreplay_core::seed_tree_pcg::SeedTreeRng;
use neptune::GpuLipSegment;
use std::io::{self, Write};
use std::path::Path;

const RATE: u32 = mud_cinema_audio::SAMPLE_RATE;
const BLOCK: usize = 480;
const WATER_DENSITY_KG_M3: f32 = 1_000.0;
const NOMINAL_FALL_POWER_W: f32 = 16_000.0;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct FallAcoustics {
    impact_center: Vec3,
    impact_power_w: f32,
}

impl FallAcoustics {
    pub(super) fn from_lips(lips: &[GpuLipSegment]) -> Self {
        // Mirrors Neptune's cs_acoustic_reduce_lips (acoustics.rs). Rainline
        // already owns the lip records on the CPU when it publishes the falls.
        let mut impact_power_w = 0.0;
        let mut weighted_center = Vec3::ZERO;
        for lip in lips {
            let flux = lip.pos_q[3];
            let width = lip.outward_meta[2];
            if flux <= 0.0 || width <= 0.0 || lip.vel_tau[3] < 0.0 {
                continue;
            }
            let impact = super::water::impact(lip);
            let speed_sq = super::water::impact_velocity(lip).length_squared();
            let discharge_m3_s = flux * width;
            let power = 0.5 * WATER_DENSITY_KG_M3 * discharge_m3_s * speed_sq;
            if power.is_finite() && impact.is_finite() {
                impact_power_w += power;
                weighted_center += impact * power;
            }
        }
        if impact_power_w <= 0.0 {
            return Self::default();
        }
        Self {
            impact_center: weighted_center / impact_power_w,
            impact_power_w,
        }
    }

    fn listener(self, eye: Vec3, right: Vec3) -> (f32, f32) {
        if self.impact_power_w == 0.0 {
            return (0.0, 0.0);
        }
        let delta = self.impact_center - eye;
        let gain = (self.impact_power_w / NOMINAL_FALL_POWER_W).sqrt().min(1.4);
        let distance_gain = 1.0 / (1.0 + 0.045 * delta.length());
        let pan = delta.normalize_or_zero().dot(right).clamp(-0.85, 0.85);
        (gain * distance_gain, pan)
    }
}

struct Mix {
    canopy: KlankCanopySynth,
    random: SeedTreeRng,
    river: [f32; 2],
    air: [f32; 2],
    foot_tail: f32,
    step_clock: f32,
    fall_gain: f32,
    fall_pan: f32,
}

impl Mix {
    fn new() -> Self {
        Self {
            canopy: KlankCanopySynth::new(RATE as f32, 0x8db2_4405),
            random: SeedTreeRng::from_seed(0x07a4_39c9),
            river: [0.; 2],
            air: [0.; 2],
            foot_tail: 0.,
            step_clock: 0.,
            fall_gain: 0.0,
            fall_pan: 0.0,
        }
    }

    fn render(
        &mut self,
        eye: Vec3,
        right: Vec3,
        time: f32,
        walking: bool,
        falls: FallAcoustics,
        samples: &mut [[f32; 2]],
    ) {
        let (fall_gain, fall_pan) = falls.listener(eye, right);
        let stream = (eye.x - super::river_x(eye.z)).abs();
        let near_stream = 1.0 / (1.0 + 0.085 * stream);
        let acoustics = CanopyAcousticFieldReport {
            band_transmission: [0.88, 0.76, 0.54],
            open_sky_ratio: 0.42,
            mean_wetness: 0.50,
            wet_cliff_reflection_gain: 0.23 * self.fall_gain,
            wet_cliff_delay_ms: 34.0 + stream * 0.9,
            wet_cliff_pan: self.fall_pan,
            estimated_rt60_secs: 0.28,
            ..Default::default()
        };
        let gust = 0.52 * (time * 1.47).sin() + 0.36 * (time * 0.82).sin();
        let drive = CanopyWindDrive {
            wind_speed_mps: 3.2 + gust,
            lbm_vorticity_sq: 1.8 + 0.9 * gust,
            leaf_area_density: 1.37,
            pine_needle_density: 0.07,
            ..Default::default()
        };
        self.canopy.render_stereo_block(&drive, &acoustics, samples);
        for pair in samples {
            // Retarget the audio without a gain or pan step at publication.
            self.fall_gain += 0.001 * (fall_gain - self.fall_gain);
            self.fall_pan += 0.001 * (fall_pan - self.fall_pan);
            if walking {
                self.step_clock += 1.0 / RATE as f32;
                if self.step_clock > 0.49 {
                    self.step_clock -= 0.49;
                    self.foot_tail = 1.0;
                }
            }
            for (channel, sample) in pair.iter_mut().enumerate() {
                let noise = self.random.range_f32(-1., 1.);
                self.river[channel] += (noise - self.river[channel]) * 0.027;
                self.air[channel] += (noise - self.air[channel]) * 0.17;
                let side = if channel == 0 { -1. } else { 1. };
                let wash = (self.air[channel] - 0.51 * self.river[channel])
                    * 0.115
                    * self.fall_gain
                    * (1.0 + side * self.fall_pan * 0.58);
                let creek = (self.river[channel] * 0.13 + (noise - self.air[channel]) * 0.015)
                    * near_stream;
                let gravel = (noise * 0.11 + self.river[channel] * 0.62) * self.foot_tail;
                *sample = (*sample * 0.15 + wash + creek + gravel).clamp(-0.92, 0.92);
            }
            self.foot_tail *= 0.99910;
        }
    }
}

struct K10Audio {
    mix: mud_cinema_audio::Mix,
    driver_eye: bool,
    gain: f32,
}

impl K10Audio {
    fn new(drive: &Drive) -> Self {
        let mut mix = mud_cinema_audio::Mix::new();
        mix.begin_take(drive);
        Self {
            mix,
            driver_eye: false,
            gain: 0.0,
        }
    }

    fn mix_block(&mut self, driving: bool, world: &mut [[f32; 2]; BLOCK]) {
        const DRIVE_GAIN: f32 = 0.72;
        let next_gain = if driving {
            (self.gain + DRIVE_GAIN / 3.0).min(DRIVE_GAIN)
        } else {
            (self.gain - DRIVE_GAIN / 3.0).max(0.0)
        };
        let mut truck = [[0.0; 2]; BLOCK];
        self.mix.render(self.driver_eye, &mut truck);
        for (i, (world, truck)) in world.iter_mut().zip(truck).enumerate() {
            let gain = self.gain + (next_gain - self.gain) * (i + 1) as f32 / BLOCK as f32;
            for (world, truck) in world.iter_mut().zip(truck) {
                *world = (*world + truck * gain).clamp(-0.92, 0.92);
            }
        }
        self.gain = next_gain;
    }
}

pub struct LiveAudio {
    driver: CpalAudioDriver,
    mix: Mix,
    k10: Option<K10Audio>,
    clock: f32,
}

impl LiveAudio {
    pub fn new() -> Self {
        Self {
            driver: CpalAudioDriver::try_start_default_output(RATE),
            mix: Mix::new(),
            k10: None,
            clock: 0.,
        }
    }

    pub(super) fn push(
        &mut self,
        eye: Vec3,
        right: Vec3,
        time: f32,
        walking: bool,
        falls: FallAcoustics,
        driving: Option<(&Drive, bool, f32)>,
    ) {
        if self.driver.is_virtual() {
            return;
        }
        if let Some((drive, driver_eye, step_secs)) = driving {
            let k10 = self.k10.get_or_insert_with(|| K10Audio::new(drive));
            k10.driver_eye = driver_eye;
            k10.mix.observe_drive(drive, step_secs);
        }
        let ring = self.driver.ring_buffer();
        while ring.available_read() < BLOCK * 3 && ring.available_write() >= BLOCK {
            let mut block = [[0.; 2]; BLOCK];
            self.mix
                .render(eye, right, time.max(self.clock), walking, falls, &mut block);
            if let Some(k10) = &mut self.k10 {
                k10.mix_block(driving.is_some(), &mut block);
                if k10.gain == 0.0 {
                    self.k10 = None;
                }
            }
            self.driver.push_frames(&block);
            self.clock += BLOCK as f32 / RATE as f32;
        }
    }
}

pub(super) fn write_preview(path: &Path, lips: &[GpuLipSegment]) -> io::Result<()> {
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let duration = 10;
    let data_size = RATE * duration * 4;
    file.write_all(b"RIFF")?;
    file.write_all(&(data_size + 36).to_le_bytes())?;
    file.write_all(b"WAVEfmt ")?;
    file.write_all(&16u32.to_le_bytes())?;
    file.write_all(&1u16.to_le_bytes())?;
    file.write_all(&2u16.to_le_bytes())?;
    file.write_all(&RATE.to_le_bytes())?;
    file.write_all(&(RATE * 4).to_le_bytes())?;
    file.write_all(&4u16.to_le_bytes())?;
    file.write_all(&16u16.to_le_bytes())?;
    file.write_all(b"data")?;
    file.write_all(&data_size.to_le_bytes())?;
    let mut mix = Mix::new();
    let falls = FallAcoustics::from_lips(lips);
    let mut peak = 0.0_f32;
    for block in 0..RATE * duration / BLOCK as u32 {
        let mut samples = [[0.; 2]; BLOCK];
        let time = block as f32 * BLOCK as f32 / RATE as f32;
        let eye = Vec3::new(8.2, 2.6, 14.0 - time * 2.8);
        mix.render(
            eye,
            Vec3::X,
            time,
            (1.0..7.0).contains(&time),
            falls,
            &mut samples,
        );
        for sample in samples.into_iter().flatten() {
            peak = peak.max(sample.abs());
            file.write_all(&((sample * i16::MAX as f32).round() as i16).to_le_bytes())?;
        }
    }
    if peak < 0.01 || peak > 0.91 {
        return Err(io::Error::other("procedural audio is silent or clipping"));
    }
    file.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k10_audio_blends_in_and_releases_into_world_audio() {
        let drive = Drive::spawn().expect("Kotor K10 spawns at the mud trail");
        let mut audio = K10Audio::new(&drive);
        let world = [[0.05; 2]; BLOCK];
        for _ in 0..2 {
            let mut transitioning = world;
            audio.mix_block(true, &mut transitioning);
        }
        let mut driving = world;
        audio.mix_block(true, &mut driving);
        assert_eq!(audio.gain, 0.72);
        assert_ne!(driving, world);

        let mut released = world;
        for _ in 0..4 {
            released = world;
            audio.mix_block(false, &mut released);
        }
        assert_eq!(audio.gain, 0.0);
        assert_eq!(released, world);
    }

    fn lip(x: f32, flux: f32) -> GpuLipSegment {
        GpuLipSegment {
            pos_q: [x, 5.0, 0.0, flux],
            vel_tau: [2.0, 0.0, 0.0, 1.0],
            outward_meta: [1.0, 0.0, 0.5, 0.2],
        }
    }

    #[test]
    fn waterfall_acoustics_follow_power_weighted_ballistic_impacts() {
        let weak = lip(-6.0, 0.25);
        let strong = lip(6.0, 0.75);
        let dry = lip(100.0, 0.0);
        let waterfall = FallAcoustics::from_lips(&[weak, strong, dry]);
        let expected =
            super::super::water::impact(&weak).lerp(super::super::water::impact(&strong), 0.75);
        assert!(expected.distance(waterfall.impact_center) < 1.0e-5);
        let expected_power_w = 250.0 * (4.0 + 9.81_f32.powi(2));
        assert!((waterfall.impact_power_w - expected_power_w).abs() < 0.01);
        let (close_gain, right_pan) = waterfall.listener(Vec3::ZERO, Vec3::X);
        let (far_gain, left_pan) = waterfall.listener(Vec3::X * 30.0, Vec3::X);
        assert!(close_gain > far_gain && far_gain > 0.0);
        assert!(right_pan > 0.8 && left_pan < -0.8);
        assert_eq!(
            FallAcoustics::from_lips(&[dry])
                .listener(Vec3::ZERO, Vec3::X)
                .0,
            0.0
        );
    }
}
