// SPDX-License-Identifier: MPL-2.0
//! Reuse the film's two independent tires and wind at hardware sample rate.
//! In play the live wheel loads and materials replace route-clocked cues.
use super::super::film_audio::Tire;
use foreplay_audio::{CpalAudioDriver, ProceduralAtmosphereFoley};
use foreplay_core::seed_tree_pcg::SeedTreeRng;
use foreplay_physics::bmx::BmxRig;

pub(super) struct Foley {
    driver: CpalAudioDriver,
    wind: ProceduralAtmosphereFoley,
    rng: SeedTreeRng,
    tires: [Tire; 2],
}

impl Foley {
    pub fn new(driver: CpalAudioDriver) -> Self {
        Self {
            wind: ProceduralAtmosphereFoley::new(driver.sample_rate() as f32),
            driver,
            rng: SeedTreeRng::from_seed(0x4827),
            tires: Default::default(),
        }
    }

    pub fn refill(&mut self, bike: &BmxRig) {
        let speed = bike.speed();
        let mix = bike.wheels.map(|wheel| {
            let gain = if wheel.contact {
                (wheel.load / 450.).clamp(0., 2.).sqrt() * (0.70 + 0.55 * wheel.slip)
            } else {
                0.
            };
            // The surveyed surface IDs mark the exposed root and deck.
            (gain, matches!(wheel.surface.material, 2 | 3))
        });
        self.wind.set_parameters(0., 1.7 + 2. * speed, 0., 0.);
        // Feed by actual device demand. Keep a short cushion over redraw jitter.
        let ring = self.driver.ring_buffer();
        let goal = ring.capacity().min(self.driver.sample_rate() as usize / 20);
        for _ in ring.available_read()..goal {
            let wind = self.wind.process_sample();
            let [front, rear] = [0, 1].map(|i| {
                let (gain, wood) = mix[i];
                self.tires[i].sample(self.rng.range_f32(-1., 1.), speed, wood) * gain
            });
            ring.push([
                (wind + front + 0.68 * rear).tanh(),
                (wind + rear + 0.68 * front).tanh(),
            ]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::RideSession;
    use super::*;

    #[test]
    fn two_patch_stereo_tails_off_in_flight() {
        let mut sound = Foley::new(CpalAudioDriver::new_virtual(48_000));
        let mut bike = RideSession::new().bike;
        sound.refill(&bike);
        let stereo = sound.driver.pump_virtual(2400);
        assert!(stereo.iter().any(|[l, r]| (l - r).abs() > 0.001));
        assert!(stereo.iter().flatten().all(|s| s.abs() <= 1.));
        for wheel in &mut bike.wheels {
            wheel.contact = false;
        }
        sound.refill(&bike);
        let air = sound.driver.pump_virtual(2400);
        assert!(air.iter().all(|[l, r]| l == r));
        assert!(air.iter().any(|[l, _]| *l != 0.));
    }
}
