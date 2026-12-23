// SPDX-License-Identifier: MPL-2.0
//! Rainline canopy acoustics with support, windway and courier cues.

use foreplay_audio::{
    CpalAudioDriver, ModalResonatorBank, SurfaceMaterialModalPreset, WaveguideStringVoice,
    klank_canopy::{CanopyAcousticFieldReport, CanopyWindDrive, KlankCanopySynth},
};

use super::{Game, Mode};

const RATE: u32 = 48_000;
const BLOCK: usize = 384;

struct Mix {
    canopy: KlankCanopySynth,
    step: ModalResonatorBank,
    chimes: [WaveguideStringVoice; 3],
    distance_to_step: f32,
    wind_gain: f32,
}

impl Mix {
    fn new() -> Self {
        Self {
            canopy: KlankCanopySynth::new(RATE as f32, 0x81af_662d),
            step: ModalResonatorBank::new(RATE as f32, SurfaceMaterialModalPreset::HollowWood),
            chimes: std::array::from_fn(|_| WaveguideStringVoice::new(RATE as f32)),
            distance_to_step: 0.65,
            wind_gain: 0.0,
        }
    }

    fn chime(&mut self, tones: &[f32]) {
        for (voice, &pitch) in self.chimes.iter_mut().zip(tones) {
            voice.pluck(pitch, 0.37, 0.60, 0.28, 1.15);
        }
    }

    fn block(
        &mut self,
        speed: f32,
        walking: bool,
        sheltered: bool,
        glide: bool,
        time: f32,
        frames: &mut [[f32; 2]],
    ) {
        let weather = 3.2 + (time * 0.83).sin() * 0.65 + (time * 1.22).sin() * 0.42;
        let wind = if sheltered {
            weather * 0.44
        } else {
            weather + speed * 0.45
        };
        let acoustics = CanopyAcousticFieldReport {
            open_sky_ratio: if sheltered { 0.16 } else { 0.48 },
            band_transmission: if sheltered {
                [0.70, 0.42, 0.23]
            } else {
                [0.91, 0.76, 0.61]
            },
            estimated_rt60_secs: if sheltered { 0.24 } else { 0.14 },
            ..Default::default()
        };
        let drive = CanopyWindDrive {
            wind_speed_mps: wind,
            lbm_vorticity_sq: if glide { 2.0 } else { 1.14 },
            leaf_area_density: if sheltered { 0.55 } else { 1.2 },
            pine_needle_density: 0.16,
            ..Default::default()
        };
        self.canopy.render_stereo_block(&drive, &acoustics, frames);
        let gain = (0.055 + wind * 0.016).min(0.27);
        for pair in frames {
            self.wind_gain += (gain - self.wind_gain) * 0.0015;
            if walking {
                self.distance_to_step -= speed / RATE as f32;
                if self.distance_to_step <= 0.0 {
                    self.step.trigger_impact(
                        (speed * 0.07).clamp(0.1, 0.48),
                        if sheltered { 0.55 } else { 0.95 },
                    );
                    self.distance_to_step += (0.8 + speed * 0.055).min(1.16);
                }
            }
            let footfall = self.step.process_sample() * 0.26;
            let [a, b, c] = self.chimes.each_mut().map(|v| v.process_sample() * 0.13);
            pair[0] =
                (pair[0] * self.wind_gain + footfall + a + b * 0.52 + c * 0.80).clamp(-0.92, 0.92);
            pair[1] =
                (pair[1] * self.wind_gain + footfall + a * 0.8 + b + c * 0.55).clamp(-0.92, 0.92);
        }
    }
}

pub(super) struct Audio {
    driver: CpalAudioDriver,
    mix: Mix,
    previous: (bool, u32, bool, u32),
    clock: f32,
}

impl Audio {
    pub(super) fn new() -> Self {
        Self {
            driver: CpalAudioDriver::try_start_default_output(RATE),
            mix: Mix::new(),
            previous: (false, 0, false, 0),
            clock: 0.0,
        }
    }

    pub(super) fn update(&mut self, game: &Game, focused: bool) {
        if self.driver.is_virtual() || !focused {
            return;
        }
        let p = &game.player;
        let cur = (
            p.progress.windway_crossed,
            p.progress.rail_catches,
            p.progress.reached_house,
            p.progress.resets,
        );
        if cur.3 == self.previous.3 {
            if cur.2 && !self.previous.2 {
                self.mix.chime(&[523.25, 659.25, 783.99]);
            } else if cur.1 > self.previous.1 {
                self.mix.chime(&[293.66, 440.0]);
            } else if cur.0 && !self.previous.0 {
                self.mix.chime(&[392.0, 587.33]);
            }
        }
        self.previous = cur;
        let inspect = game.flow.is_open();
        let speed = if inspect { 0.0 } else { p.velocity.length() };
        let walking = !inspect && matches!(p.mode, Mode::Walking | Mode::Branch) && speed > 0.35;
        let sheltered = game.course.houses.iter().any(|h| {
            let local = (p.feet - h.center).abs();
            local.x < h.half_width && local.z < h.half_depth && local.y < h.wall_height
        });
        let ring = self.driver.ring_buffer();
        while ring.available_read() < BLOCK * 3 && ring.available_write() >= BLOCK {
            let mut samples = [[0.0; 2]; BLOCK];
            self.mix.block(
                speed,
                walking,
                sheltered,
                p.mode == Mode::Glide,
                self.clock,
                &mut samples,
            );
            self.driver.push_frames(&samples);
            self.clock += BLOCK as f32 / RATE as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sound_cues_are_audible_bounded_and_reproducible() {
        let render = || {
            let mut mix = Mix::new();
            mix.chime(&[392.0, 587.33]);
            let mut samples = [[0.0; 2]; BLOCK * 4];
            mix.block(12.0, false, false, true, 0.0, &mut samples);
            samples
        };
        let first = render();
        assert_eq!(first, render());
        assert!(
            first
                .iter()
                .flatten()
                .all(|s| s.is_finite() && s.abs() <= 0.92)
        );
        assert!(first.iter().flatten().any(|s| s.abs() > 0.003));
    }
}
