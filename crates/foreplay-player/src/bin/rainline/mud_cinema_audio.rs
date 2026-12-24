// SPDX-License-Identifier: MPL-2.0
//! K10 exhaust, wet tread and modal water impacts shared by live and captured drives.

use super::mud_drive::Drive;
use foreplay_audio::fernbank_soundscape::{
    FernbankSoundscapeEngine, SoundscapeEnvState, SoundscapeEvent,
};
use std::io::{self, Write};

pub(super) const SAMPLE_RATE: u32 = 48_000;
const SPLASH_REFERENCE_SECS: f32 = 1.0 / 24.0;
const SPLASH_COOLDOWN_SAMPLES: usize = SAMPLE_RATE as usize * 5 / 24;

#[derive(Default)]
struct ContactSound {
    rpm: f32,
    pedal: f32,
    water_depth: f32,
    sink: f32,
    speed: f32,
    births: u64,
    body_clod_hits: u64,
}

impl From<&Drive> for ContactSound {
    fn from(drive: &Drive) -> Self {
        let (rpm, pedal) = drive.engine_sound_state();
        let (water_depth, sink) = drive.contact_depths_m();
        let spray = drive.spray_stats();
        Self {
            rpm,
            pedal,
            water_depth,
            sink,
            speed: drive.speed_mps().abs(),
            births: spray.born,
            body_clod_hits: spray.body_clod_hits,
        }
    }
}

pub(super) struct Mix {
    water: FernbankSoundscapeEngine,
    seed: u32,
    cycle: f32,
    rpm: f32,
    pedal: f32,
    left_bank: f32,
    right_bank: f32,
    wet_low: f32,
    wet_high: f32,
    rumble: f32,
    contact: ContactSound,
    wash: f32,
    tread: f32,
    body_splat: f32,
    splash_cooldown: usize,
}

impl Mix {
    pub fn new() -> Self {
        let mut water = FernbankSoundscapeEngine::with_sample_rate(SAMPLE_RATE as f32);
        water.set_env(SoundscapeEnvState::silent());
        water.snap_env_smoothers();
        Self {
            water,
            seed: 0x36dd_84e9,
            cycle: 0.0,
            rpm: 720.0,
            pedal: 0.0,
            left_bank: 0.0,
            right_bank: 0.0,
            wet_low: 0.0,
            wet_high: 0.0,
            rumble: 0.0,
            contact: ContactSound::default(),
            wash: 0.0,
            tread: 0.0,
            body_splat: 0.0,
            splash_cooldown: 0,
        }
    }

    pub fn begin_take(&mut self, drive: &Drive) {
        self.begin(drive.into());
    }

    fn begin(&mut self, contact: ContactSound) {
        self.rpm = contact.rpm;
        self.pedal = contact.pedal;
        self.contact = contact;
        self.body_splat = 0.0;
        self.splash_cooldown = 0;
    }

    pub fn observe_drive(&mut self, drive: &Drive, step_secs: f32) {
        self.observe(drive.into(), step_secs);
    }

    fn observe(&mut self, contact: ContactSound, step_secs: f32) {
        let births = contact.births.saturating_sub(self.contact.births) as f32;
        let births = births * (SPLASH_REFERENCE_SECS / step_secs.max(SPLASH_REFERENCE_SECS / 4.0));
        let splash =
            (contact.water_depth - self.contact.water_depth).max(0.0) * 2.4 + births * 0.020;
        if splash > 0.27 && self.splash_cooldown == 0 {
            self.water.trigger(SoundscapeEvent::WaterSplash {
                intensity: (0.26 + splash * 0.85).min(1.2),
            });
            self.splash_cooldown = SPLASH_COOLDOWN_SAMPLES;
        }
        self.wash =
            (contact.water_depth * (0.18 + contact.speed * 0.17) + births * 0.017).min(0.85);
        self.tread = (contact.speed * (0.14 + 0.6 * contact.sink)).min(0.66);
        let clod_hits = contact
            .body_clod_hits
            .saturating_sub(self.contact.body_clod_hits) as f32;
        self.body_splat = (self.body_splat + 0.12 * clod_hits.sqrt()).min(0.72);
        self.contact = contact;
    }

    pub fn frame<const SAMPLES: usize>(
        &mut self,
        drive: &Drive,
        driver_eye: bool,
        frame_gain: [f32; 2],
        output: &mut impl Write,
    ) -> io::Result<()> {
        self.observe_drive(drive, SAMPLES as f32 / SAMPLE_RATE as f32);
        let mut block = [[0.0; 2]; SAMPLES];
        self.render(driver_eye, &mut block);
        for (i, pair) in block.into_iter().enumerate() {
            let gain = frame_gain[0] + (frame_gain[1] - frame_gain[0]) * i as f32 / SAMPLES as f32;
            for sample in pair {
                output.write_all(&(gain * sample).to_le_bytes())?;
            }
        }
        Ok(())
    }

    pub fn render<const SAMPLES: usize>(
        &mut self,
        driver_eye: bool,
        block: &mut [[f32; 2]; SAMPLES],
    ) {
        self.splash_cooldown = self.splash_cooldown.saturating_sub(SAMPLES);
        let mut left = [0.0; SAMPLES];
        let mut right = [0.0; SAMPLES];
        self.water.render_stereo(&mut left, &mut right);

        for (i, pair) in block.iter_mut().enumerate() {
            self.rpm += (self.contact.rpm.clamp(720.0, 5000.0) - self.rpm) * 0.0018;
            self.pedal += (self.contact.pedal - self.pedal) * 0.0035;
            // One four-stroke cycle covers two crank revolutions. A cross-plane
            // V8 has evenly spaced firings overall and uneven intervals per bank.
            let next = self.cycle + self.rpm / (120.0 * SAMPLE_RATE as f32);
            let cylinder = (next * 8.0) as usize;
            if cylinder != (self.cycle * 8.0) as usize {
                let amplitude = 0.33 + self.pedal * 0.52;
                if [0, 2, 3, 5].contains(&(cylinder % 8)) {
                    self.left_bank += amplitude;
                } else {
                    self.right_bank += amplitude;
                }
            }
            self.cycle = next.fract();
            self.left_bank *= 0.982;
            self.right_bank *= 0.979;
            let exhaust = self.left_bank * 0.62 + self.right_bank * 0.54;
            self.rumble += (exhaust - self.rumble) * 0.013;
            let motor = (exhaust - self.rumble) * if driver_eye { 0.42 } else { 0.58 };

            self.seed ^= self.seed << 13;
            self.seed ^= self.seed >> 17;
            self.seed ^= self.seed << 5;
            let noise = self.seed as f32 / u32::MAX as f32 * 2.0 - 1.0;
            self.wet_low += (noise - self.wet_low) * 0.026;
            self.wet_high += (noise - self.wet_high) * if driver_eye { 0.13 } else { 0.30 };
            let tires = self.wet_low * self.tread * 0.65
                + (self.wet_high - self.wet_low) * self.wash * 0.65;
            let splat = self.wet_low * self.body_splat * if driver_eye { 1.0 } else { 0.72 };
            self.body_splat *= 0.9995;
            *pair = [
                motor + tires + splat + left[i] * 0.65,
                motor + tires * 0.93 + splat * 0.89 + right[i] * 0.65,
            ]
            .map(|sample| sample.clamp(-1.0, 1.0));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dry_contact() -> ContactSound {
        ContactSound {
            rpm: 720.0,
            speed: 2.0,
            ..Default::default()
        }
    }

    #[test]
    fn k10_audio_uses_rpm_cab_position_and_modal_water_contact() {
        const BLOCK: usize = 2_000;
        let mut chase = Mix::new();
        let mut cabin = Mix::new();
        let mut wet = Mix::new();
        for mix in [&mut chase, &mut cabin, &mut wet] {
            mix.begin(dry_contact());
        }
        wet.observe(
            ContactSound {
                water_depth: 0.60,
                sink: 0.08,
                births: 45,
                body_clod_hits: 12,
                ..dry_contact()
            },
            1.0 / 60.0,
        );
        chase.observe(dry_contact(), 1.0 / 60.0);
        cabin.observe(dry_contact(), 1.0 / 60.0);
        let mut base = [[0.0; 2]; BLOCK];
        let mut inside = [[0.0; 2]; BLOCK];
        let mut splash = [[0.0; 2]; BLOCK];
        chase.render(false, &mut base);
        cabin.render(true, &mut inside);
        wet.render(false, &mut splash);

        let energy = |block: &[[f32; 2]; BLOCK]| block.iter().flatten().map(|x| x * x).sum::<f32>();
        assert!(energy(&base) > energy(&inside));
        assert!(energy(&splash) > energy(&base));
        assert_eq!(wet.splash_cooldown, SPLASH_COOLDOWN_SAMPLES - BLOCK);
        assert!((0.1..0.2).contains(&wet.body_splat));
        assert_eq!(chase.splash_cooldown, 0);
        assert!(
            splash
                .iter()
                .flatten()
                .all(|x| x.is_finite() && x.abs() <= 1.0)
        );

        chase.observe(
            ContactSound {
                rpm: 2_800.0,
                pedal: 0.78,
                ..dry_contact()
            },
            1.0 / 60.0,
        );
        chase.render(false, &mut base);
        assert!((1_900.0..2_800.0).contains(&chase.rpm));
        assert!((0.5..0.78).contains(&chase.pedal));
    }
}
