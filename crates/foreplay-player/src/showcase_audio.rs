// SPDX-License-Identifier: MPL-2.0
//! Coastal soundscape for both presentation tiers. Synthesis runs on the
//! producer thread at the device rate. Only simulation ticks advance it.
use foreplay_audio::CpalAudioDriver;
use foreplay_player::showcase::{
    Game, Session,
    api::{Gesture, LabView, Shape},
    terrain,
};
use std::f32::consts::TAU;

#[derive(Debug, Default, Clone, Copy)]
struct Scene {
    wet: f32,
    air: bool,
    rail: bool,
    cast: bool,
    bloom: bool,
    rivals: usize,
    crystals: usize,
    won: bool,
}

impl Scene {
    fn read(game: Game, v: &LabView) -> Self {
        let mut s = Self {
            won: v.completed,
            ..Self::default()
        };
        match game {
            Game::Adventure | Game::Hyper => {
                for item in &v.items {
                    match item.shape {
                        Shape::Hero => s.cast = item.gesture == Gesture::Cast,
                        Shape::Sphere => s.bloom = true,
                        Shape::Rival => s.rivals += 1,
                        Shape::Crystal => s.crystals += 1,
                        _ => {}
                    }
                }
            }
            Game::Driving => {
                // Same authored drainage zones and surface function as showcase_conditions.
                if let Some(car) = v.items.iter().find(|i| i.shape == Shape::Car) {
                    let p = car.position;
                    for zone in v
                        .items
                        .iter()
                        .filter(|i| i.shape == Shape::Box && i.color == 0x306584)
                    {
                        s.wet = s
                            .wet
                            .max(terrain::wetness(p.x, p.z, zone.position, zone.size));
                    }
                }
            }
            Game::Skating => {
                // Skating::rider crouches in flight; an upright rider above
                // the deck is supported by a rail. Keep this independent of HUD text.
                if let Some(rider) = v.items.iter().find(|i| i.shape == Shape::Skater) {
                    let p = rider.position;
                    let clearance = p.y - rider.size.y * 0.5 - terrain::offset(game, p.x, p.z);
                    s.air = rider.size.y < 1.45;
                    s.rail = !s.air && clearance > 0.24;
                }
            }
            Game::Flying => {}
        }
        s
    }
}

#[derive(Debug, Default)]
struct Bell {
    hz: f32,
    age: f32,
}

impl Bell {
    fn ring(&mut self, hz: f32, delay: f32) {
        self.hz = hz;
        self.age = -delay;
    }
    fn sample(&mut self, dt: f32) -> f32 {
        if self.hz == 0. || self.age >= 0.7 {
            return 0.;
        }
        let t = self.age;
        self.age += dt;
        if t < 0. {
            return 0.;
        }
        let angle = TAU * self.hz * t;
        let envelope = (t * 160.).min(1.) * (1. - t / 0.7).powi(4);
        (angle.sin() + 0.28 * (angle * 2.017).sin()) * envelope * 0.082
    }
}

#[derive(Debug, Default)]
struct Mix {
    phase: [f32; 2],
    surf: f32,
    foam: [f32; 2],
    rumble: [f32; 2],
    speed: f32,
    wet: f32,
    roll: f32,
    grind: f32,
    thud: f32,
    bells: [Bell; 3],
    fade: f32,
}

impl Mix {
    fn cues(&mut self, old: Scene, s: Scene) {
        if s.air != old.air || s.rail != old.rail {
            self.thud = if s.air { 0.48 } else { 1. };
        }
        if s.cast && !old.cast {
            self.bells[0].ring(if s.bloom { 440. } else { 220. }, 0.);
        }
        if s.rivals < old.rivals {
            self.bells[1].ring(659.25, 0.02);
        }
        if s.crystals < old.crystals {
            self.bells[2].ring(880., 0.);
        }
        if s.won && !old.won {
            for (i, hz) in [523.25, 659.25, 784.].into_iter().enumerate() {
                self.bells[i].ring(hz, i as f32 * 0.105);
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct TrialSound {
    last: Option<(Game, u64, u32, Scene)>,
    mix: Mix,
    remainder: u32,
    seed: u32,
    frames: Vec<[f32; 2]>,
}

impl TrialSound {
    pub(crate) fn new() -> Self {
        Self {
            last: None,
            mix: Mix::default(),
            remainder: 0,
            seed: 9191,
            frames: Vec::with_capacity(2400),
        }
    }

    pub(crate) fn push(
        &mut self,
        driver: &CpalAudioDriver,
        session: &Session,
        view: &LabView,
        speed_mps: f32,
    ) {
        let (game, tick, rate) = (session.game(), session.tick(), driver.sample_rate());
        if rate == 0 {
            return;
        }
        let previous = self
            .last
            .filter(|&(g, t, r, _)| g == game && r == rate && tick >= t);
        if previous.is_some_and(|(_, t, _, _)| t == tick) {
            return;
        }
        let scene = Scene::read(game, view);
        self.last = Some((game, tick, rate, scene));
        let elapsed = if let Some((_, t, _, old)) = previous {
            self.mix.cues(old, scene);
            tick - t
        } else {
            self.mix = Mix::default();
            self.remainder = 0;
            self.seed = 9191;
            tick
        };
        if elapsed == 0 {
            return;
        }
        // Preserve the fractional sample clock at rates such as 44.1 kHz.
        // Drop stale time after stalls and bound queued audio to eight ticks.
        let ring = driver.ring_buffer();
        let limit = ring.capacity().min(rate.div_ceil(120) as usize * 8);
        let clock = elapsed.min(6) * u64::from(rate) + u64::from(self.remainder);
        self.remainder = (clock % 120) as u32;
        let mut count = (clock / 120) as usize;
        count = count.min(limit);
        if driver.is_virtual() {
            while ring.available_read() > limit - count {
                let _ = ring.pop();
            }
        } else {
            if ring.is_empty() {
                self.mix.fade = 0.;
                for _ in 0..(rate as usize / 60).min(limit - count) {
                    let _ = ring.push([0.; 2]);
                }
            }
            count = count.min(limit.saturating_sub(ring.available_read()));
        }
        let speed = if speed_mps.is_finite() && !view.failed && !view.completed {
            speed_mps.abs().min(90.)
        } else {
            0.
        };
        self.render(game, scene, speed, rate, count);
        let written = driver.push_frames(&self.frames);
        debug_assert_eq!(written, count);
    }

    fn render(&mut self, game: Game, s: Scene, speed: f32, rate: u32, count: usize) {
        self.frames.clear();
        let dt = 1. / rate as f32;
        let m = &mut self.mix;
        let glide = (dt * 48.).min(1.);
        let roll = f32::from(!s.air && !s.rail);
        let rail = f32::from(s.rail);
        let low = 1. - (-dt * 1200.).exp();
        let high = 1. - (-dt * 9200.).exp();
        for _ in 0..count {
            m.fade = (m.fade + dt * 80.).min(1.);
            m.speed += (speed - m.speed) * glide;
            m.wet += (s.wet - m.wet) * glide;
            m.roll += (roll - m.roll) * glide;
            m.grind += (rail - m.grind) * glide;
            m.surf = (m.surf + dt * 0.89) % TAU;
            m.thud *= (1. - dt * 26.).max(0.);
            let mut stereo = [0.; 2];
            let bell: f32 = m.bells.iter_mut().map(|b| b.sample(dt)).sum();
            for (i, out) in stereo.iter_mut().enumerate() {
                self.seed = self.seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let noise = (self.seed >> 8) as f32 / 8388608. - 1.;
                m.foam[i] += (noise - m.foam[i]) * high;
                m.rumble[i] += (noise - m.rumble[i]) * low;
                let bass = m.rumble[i];
                let hiss = m.foam[i] - bass;
                let swell = 0.7 + 0.3 * (m.surf + 0.58 * i as f32).sin();
                let wash = swell * (0.083 * bass + 0.022 * hiss);
                let velocity = m.speed;
                let hz = match game {
                    Game::Driving => 32. + velocity * 3.9,
                    Game::Flying => (41. + velocity * 1.6) * (1. + 0.012 * i as f32),
                    Game::Skating => 8. + velocity * 4.5,
                    Game::Adventure => velocity.min(6.) / 1.25,
                    Game::Hyper => velocity.min(10.) / 1.43,
                };
                m.phase[i] = (m.phase[i] + TAU * hz * dt) % TAU;
                let p = m.phase[i];
                let power = match game {
                    Game::Driving => {
                        let load = (velocity / 22.).min(1.);
                        let motor = p.sin() + 0.47 * (2. * p).sin() + 0.21 * (4. * p).sin();
                        motor * (0.029 + 0.037 * load)
                            + load * (0.09 * bass + (0.043 + 0.21 * m.wet) * hiss)
                    }
                    Game::Flying => {
                        let wind = (velocity / 42.).min(1.);
                        let blade = (2. * p).sin();
                        (p.sin() + 0.61 * blade + 0.19 * (3. * p).sin()) * (0.033 + wind * 0.022)
                            + (1. + 0.34 * blade) * (bass * 0.19 + hiss * 0.045) * wind
                    }
                    Game::Skating => {
                        let moving = (velocity / 8.).min(1.);
                        let wheels = (0.14 * bass + 0.064 * hiss) * (0.76 + 0.24 * p.sin());
                        let metal = 0.18 * hiss + 0.031 * (p * 11.).sin();
                        moving * (m.roll * wheels + m.grind * metal)
                            + m.thud * (0.19 * noise + 0.29 * bass)
                    }
                    Game::Hyper => {
                        let tread = (0.5 + 0.5 * p.sin()).powi(6) * (velocity / 4.).min(1.);
                        let chime = 0.013 * (TAU * 196. * (m.surf + 0.0002 * i as f32)).sin();
                        tread * (0.16 * bass + 0.014 * hiss) + chime
                    }
                    Game::Adventure => {
                        let step = (0.5 + 0.5 * p.sin()).powi(8);
                        step * (velocity / 4.).min(1.) * (0.14 * bass + 0.03 * hiss)
                    }
                };
                *out = ((wash + power + bell) * m.fade).clamp(-0.86, 0.86);
            }
            self.frames.push(stereo);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_player::showcase::api::LabInput;

    #[test]
    fn exact_cadence_repeated_draw_stall_and_restart() {
        for rate in [44100, 48000] {
            let driver = CpalAudioDriver::new_virtual(rate);
            let ring = driver.ring_buffer();
            let mut sound = TrialSound::new();
            let mut game = Session::new(Game::Driving, false).unwrap();
            let mut total = 0;
            for _ in 0..40 {
                for _ in 0..3 {
                    game.step(LabInput::default());
                }
                let view = game.view();
                sound.push(&driver, &game, &view, 8.);
                let count = ring.available_read();
                sound.push(&driver, &game, &view, 8.);
                assert_eq!(ring.available_read(), count);
                total += count;
                let _ = driver.pump_virtual(count);
            }
            assert_eq!(total, rate as usize);
            for _ in 0..90 {
                game.step(LabInput::default());
            }
            sound.push(&driver, &game, &game.view(), f32::NAN);
            assert_eq!(ring.available_read(), rate as usize / 20);
            assert!(sound.frames.iter().flatten().all(|x| x.is_finite()));
            let mut fresh = Session::new(Game::Driving, false).unwrap();
            fresh.step(LabInput::default());
            sound.push(&driver, &fresh, &fresh.view(), 0.);
            assert_eq!(sound.mix.speed, 0.);
            assert_eq!(sound.frames.len(), rate as usize / 120);
            let mut flight = Session::new(Game::Flying, false).unwrap();
            flight.step(LabInput::default());
            sound.push(&driver, &flight, &flight.view(), 12.);
            assert!(sound.mix.speed > 0.);
        }
    }

    #[test]
    fn real_replays_trigger_cues_and_remain_bounded() {
        let mut signatures = Vec::new();
        for game in Game::ALL {
            let driver = CpalAudioDriver::new_virtual(48000);
            let mut sound = TrialSound::new();
            let mut run = Session::new(game, true).unwrap();
            let mut last = Scene::read(game, &run.view());
            let mut reactions = [false; 3];
            let mut peak = 0_f32;
            let mut victory = false;
            let mut heard_bloom = false;
            let mut spread = 0_f32;
            while run.tick() < game.replay_ticks() {
                for _ in 0..3 {
                    run.step(LabInput::default());
                }
                let v = run.view();
                sound.push(&driver, &run, &v, 12.);
                assert!(driver.ring_buffer().available_read() <= 3200);
                let now = sound.last.unwrap().3;
                if game == Game::Adventure {
                    heard_bloom |= now.bloom && sound.mix.bells[0].hz == 440.;
                    reactions[0] |= now.cast && sound.mix.bells[0].hz > 0.;
                    reactions[1] |= now.rivals < last.rivals && sound.mix.bells[1].hz > 0.;
                    reactions[2] |= now.crystals < last.crystals && sound.mix.bells[2].hz > 0.;
                } else if game == Game::Skating {
                    reactions[0] |= now.air;
                    reactions[1] |= now.rail && sound.mix.grind > 0.;
                    reactions[2] |= last.air && !now.air && sound.mix.thud > 0.;
                }
                victory |= now.won && sound.mix.bells[0].hz == 523.25;
                last = now;
                for &[l, r] in &sound.frames {
                    assert!(l.is_finite() && r.is_finite());
                    peak = peak.max(l.abs()).max(r.abs());
                    spread += (l - r).abs();
                }
                if run.tick() == 3 {
                    assert!(!signatures.contains(&sound.frames));
                    signatures.push(sound.frames.clone());
                }
            }
            println!("{game:?} peak {peak:.4} reactions {reactions:?} victory {victory}");
            assert!(victory && peak > 0.03 && peak < 0.86 && spread > 0.);
            if game == Game::Adventure {
                assert!(heard_bloom);
            }
            if matches!(game, Game::Adventure | Game::Skating) {
                assert_eq!(reactions, [true; 3]);
            }
        }
    }

    #[test]
    fn driving_spray_uses_real_zone_geometry() {
        let mut view = Session::new(Game::Driving, false).unwrap().view();
        let zone = view
            .items
            .iter()
            .find(|item| item.color == 0x306584)
            .unwrap()
            .position;
        assert!(Scene::read(Game::Driving, &view).wet < 0.01);
        view.items
            .iter_mut()
            .find(|item| item.shape == Shape::Car)
            .unwrap()
            .position = zone;
        let wet = Scene::read(Game::Driving, &view);
        assert!(wet.wet > 0.9);
        let (mut dry, mut spray) = (TrialSound::new(), TrialSound::new());
        dry.render(Game::Driving, Scene::default(), 18., 48000, 2400);
        spray.render(Game::Driving, wet, 18., 48000, 2400);
        assert_ne!(dry.frames, spray.frames);
    }
}
