// SPDX-License-Identifier: MPL-2.0
//! What one hears, all of it worked out sample by sample: motors and gears, wheels rolling and
//! knocking over the joints, flanges squealing in the bend, brakes, doors with their chime,
//! footsteps, the city, and the echo of tiled walls.

use crate::play::{Game, Spot};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::TAU;

/// One train as it sounds from where the listener is.
#[derive(Clone, Copy, Debug, Default)]
struct Heard {
    speed: f32,
    /// Pull above nothing, brake below, -1..1.
    effort: f32,
    /// Sharpness of the bend, 1/m.
    bend: f32,
    near: f32,
    side: f32,
    doors: f32,
}

/// What the game tells the ears, once a frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct Scene {
    trains: [Heard; 2],
    /// The listener rides in this one.
    aboard: Option<usize>,
    /// 0 in the street, 1 under it.
    under: f32,
    step: f32,
    /// Stone, or the floor of a car.
    hollow: bool,
}

impl Scene {
    #[must_use]
    pub fn of(g: &Game) -> Self {
        let ear = g.eye();
        let right = ear.ahead.cross(Vec3::Y).normalize_or(Vec3::X);
        let mut s = Self { under: if g.spot == Spot::Street { 0.0 } else { 1.0 }, ..Self::default() };
        let many = g.town.trains.many;
        for (k, t) in g.town.trains.trains.iter().enumerate() {
            let cars = &g.town.trains.cars.cars[k * many..][..many];
            let to = |c: &foreplay_rail::ride::Car| Vec3::from(c.at.translation) + Vec3::Y - ear.at;
            // the nearest point of the train
            let d = cars.iter().map(|c| { let q = to(c); let z = Vec3::from(c.at.matrix3.z_axis); q - z * q.dot(z).clamp(-9.0, 9.0) }).min_by(|a, b| a.length().total_cmp(&b.length())).unwrap_or(Vec3::X * 999.0);
            let (a, b) = (Vec3::from(cars[0].at.matrix3.z_axis), Vec3::from(cars[many - 1].at.matrix3.z_axis));
            s.trains[k] = Heard {
                speed: t.run.speed,
                effort: (t.run.effort / if t.run.effort > 0.0 { t.run.pace.pull } else { t.run.pace.brake }).clamp(-1.0, 1.0),
                bend: a.cross(b).y.abs() / 37.0,
                near: (3.5 / d.length().max(3.5)).powf(1.15),
                side: d.normalize_or_zero().dot(right),
                doors: t.run.doors[1],
            };
        }
        if let Spot::Train(k) = g.spot {
            s.aboard = Some(k / many);
            s.hollow = true;
        }
        s
    }

    /// Adds a footfall heard since the last frame.
    pub fn step(&mut self, how: f32) {
        self.step = self.step.max(how);
    }
}

/// Second order filter that lets a band through.
#[derive(Clone, Copy, Debug, Default)]
struct Band {
    low: f32,
    band: f32,
}

impl Band {
    /// `f` in cycles per sample, `q` sharpness; gives low and band.
    fn run(&mut self, x: f32, f: f32, q: f32) -> [f32; 2] {
        let k = 2.0 * (std::f32::consts::PI * f.min(0.16)).sin();
        self.low += k * self.band;
        let high = x - self.low - self.band / q;
        self.band += k * high;
        [self.low, self.band]
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Voice {
    now: Heard,
    turn: [f32; 6],
    rolled: f32,
    knock: [f32; 2],
    f: [Band; 6],
    was_doors: f32,
    /// Seconds since the doors began to move, and which way.
    doors: Option<(f32, bool)>,
    air: f32,
}

/// Joints lie a stick of rail apart.
const JOINT: f32 = 11.9;
/// Axles from the front of a car, metres.
const AXLES: [f32; 4] = [1.34, 3.43, 14.93, 17.02];

#[derive(Debug)]
pub struct Sound {
    rate: f32,
    scene: Scene,
    voices: [Voice; 2],
    seed: u32,
    under: f32,
    aboard: f32,
    step: (f32, f32),
    f: [Band; 6],
    /// Lines of the echo, with a damping memory each.
    echo: Vec<(Vec<f32>, usize, f32)>,
    clock: f32,
    horn: (f32, f32, f32),
}

impl Sound {
    #[must_use]
    pub fn new(rate: f32) -> Self {
        let echo = [0.0411, 0.0533, 0.0677, 0.0797, 0.0291, 0.0373, 0.0599, 0.0881].map(|s| (vec![0.0; (s * rate) as usize], 0, 0.0)).into();
        Self { rate, scene: Scene::default(), voices: Default::default(), seed: 1, under: 0.0, aboard: 0.0, step: (9.0, 0.0), f: Default::default(), echo, clock: 0.0, horn: (99.0, 0.0, 0.0) }
    }

    pub fn hear(&mut self, s: Scene) {
        if s.step > 0.0 {
            self.step = (0.0, s.step);
        }
        self.scene = s;
    }

    fn noise(&mut self) -> f32 {
        self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.seed >> 8) as f32 / 8_388_608.0 - 1.0
    }

    /// Fills a buffer of left and right samples.
    pub fn mix(&mut self, out: &mut [f32]) {
        for s in out.chunks_exact_mut(2) {
            let v = self.sample();
            // soft at the top
            s.copy_from_slice(&[v.x.tanh(), v.y.tanh()]);
        }
    }

    fn sample(&mut self) -> Vec2 {
        let dt = 1.0 / self.rate;
        let ease = dt / 0.08;
        self.under += (self.scene.under - self.under) * ease;
        self.aboard += (f32::from(u8::from(self.scene.aboard.is_some())) - self.aboard) * ease;
        self.clock += dt;
        let mut dry = Vec2::ZERO;
        let mut wet = 0.0;
        for k in 0..2 {
            let (own, far) = (self.scene.aboard == Some(k), self.scene.trains[k]);
            let n = [self.noise(), self.noise()];
            let v = &mut self.voices[k];
            let s = &mut v.now;
            s.speed += (far.speed - s.speed) * ease;
            s.effort += (far.effort - s.effort) * ease * 0.6;
            s.bend += (far.bend - s.bend) * ease * 0.3;
            s.near += (far.near - s.near) * ease;
            s.side += (far.side - s.side) * ease;
            let speed = s.speed;
            let mut x = 0.0;
            // gears and motors: tones that climb with the speed, louder under load
            let gear = speed * 47.0;
            let load = 0.25 + 0.75 * s.effort.abs();
            let gain = (speed * 0.5).min(1.0) * load;
            for (i, (m, g)) in [(1.0, 0.9), (2.0, 0.42), (3.02, 0.24), (0.249, 0.55), (4.97, 0.09)].into_iter().enumerate() {
                v.turn[i] = (v.turn[i] + gear * m * dt).fract();
                x += (v.turn[i] * TAU).sin() * g * gain * 0.055 * (1.0 - (gear * m / 3800.0).min(1.0));
            }
            // wheels on the rail
            let go = (speed / 15.0).powf(1.3);
            let rumble = v.f[0].run(n[0], (55.0 + speed * 6.0) * dt, 0.9)[0];
            let roar = v.f[1].run(n[1], (260.0 + speed * 22.0) * dt, 1.2)[1];
            x += (rumble * 0.55 + roar * 0.16) * go;
            // every axle knocks at every joint
            let before = v.rolled;
            v.rolled = (v.rolled + speed * dt) % (JOINT * 64.0);
            for a in AXLES {
                let at = |r: f32| ((r + a) / JOINT).floor();
                if at(v.rolled) != at(before) {
                    v.knock = [(speed / 13.0).min(1.2), 0.0];
                }
            }
            v.knock[0] *= 1.0 - dt / 0.022;
            let hit = v.knock[0] * n[0];
            x += v.f[2].run(hit, 92.0 * dt, 3.0)[1] * 0.9 + v.f[3].run(hit, 640.0 * dt, 4.0)[1] * 0.16;
            // flanges in a sharp bend
            let squeal = ((s.bend - 0.0040) * 700.0).clamp(0.0, 1.0) * (speed / 7.0).min(1.0) * (0.55 + 0.45 * (self.clock * 1.7).sin() * (self.clock * 0.43).sin());
            v.turn[5] = (v.turn[5] + (2310.0 + 60.0 * (self.clock * 3.1).sin() + n[1] * 90.0) * dt).fract();
            x += ((v.turn[5] * TAU).sin() * 0.55 + (v.turn[5] * 2.0 * TAU).sin() * 0.2) * squeal * 0.05;
            // shoes on the wheels in the last metres
            let shoe = if s.effort < -0.1 { ((4.5 - speed) / 3.0).clamp(0.0, 1.0) * (speed * 2.0).min(1.0) } else { 0.0 };
            x += v.f[4].run(n[0], 1450.0 * dt, 9.0)[1] * shoe * 0.05;
            // the brakes let go
            let moving = (far.doors - v.was_doors).abs() > 1e-6;
            if moving && v.doors.is_none_or(|d| d.0 > 2.5) {
                v.doors = Some((0.0, far.doors > v.was_doors));
                v.air = 1.0;
            }
            v.was_doors = far.doors;
            v.air *= 1.0 - dt / 0.35;
            x += v.f[5].run(n[1], 5200.0 * dt, 0.8)[1] * v.air * 0.12;
            // doors: two notes before they close, leaves running, and the stop
            let mut chime = 0.0;
            if let Some((t, opens)) = &mut v.doors {
                *t += dt;
                let bell = |t: f32, f: f32| if t > 0.0 { ((t * f * TAU).sin() + 0.35 * (t * f * 2.76 * TAU).sin() * (-t * 9.0).exp()) * (-t * 3.6).exp() * (t * 400.0).min(1.0) } else { 0.0 };
                if !*opens {
                    chime = bell(*t, 698.5) + bell(*t - 0.42, 554.4);
                }
                x += n[0] * 0.02 * f32::from(u8::from(*t < 1.7)) + if (*t - 1.72).abs() < 0.03 { n[1] * 0.25 } else { 0.0 };
            }
            // from inside, walls and floor keep the high part out
            let gain = if own { 0.75 } else { s.near * (1.0 - 0.72 * self.aboard) * (0.25 + 0.75 * self.under) };
            x = x * gain + chime * 0.055 * if own { 1.0 } else { s.near * 0.6 };
            let side = if own { 0.0 } else { s.side };
            dry += Vec2::new(1.0 - side * 0.6, 1.0 + side * 0.6) * x;
            wet += x;
        }
        // fans in the ceiling of the car, and the hum of the lamps on the platform
        let n = [self.noise(), self.noise(), self.noise()];
        let fan = self.f[0].run(n[0], 420.0 * dt, 0.7)[0] * 0.075 * self.aboard;
        let still = self.under * (1.0 - self.aboard);
        let hum = ((self.clock * 120.0 * TAU).sin() * 0.6 + (self.clock * 240.0 * TAU).sin() * 0.4) * 0.0035 * still;
        let draught = self.f[1].run(n[1], 130.0 * dt, 0.8)[0] * 0.05 * still;
        // the city: tyres on stone far and near, now and then a horn
        let open = 1.0 - self.under;
        let swell = 0.7 + 0.3 * (self.clock * 0.21).sin() * (self.clock * 0.083).cos();
        let town = (self.f[2].run(n[2], 90.0 * dt, 0.7)[0] * 0.17 + self.f[3].run(n[0], 700.0 * dt, 0.6)[1] * 0.022 * swell) * (open + 0.06 * still);
        self.horn.0 += dt;
        if self.horn.0 > 14.0 + 20.0 * self.horn.2 {
            self.horn = (0.0, 330.0 + 90.0 * n[0], n[1].abs());
        }
        let (t, f) = (self.horn.0, self.horn.1);
        let horn = if t < 0.55 { ((t * f * TAU).sin() + (t * f * 1.26 * TAU).sin()).tanh() * (t * 40.0).min(1.0) * ((0.55 - t) * 20.0).min(1.0) * 0.010 * open } else { 0.0 };
        // a sole on stone, or on the floor of a car
        let (t, how) = self.step;
        self.step.0 += dt;
        let heel = n[1] * (-t * 190.0).exp() + n[2] * 0.5 * if t > 0.075 { (-(t - 0.075) * 120.0).exp() } else { 0.0 };
        let floor = if self.scene.hollow { 150.0 } else { 320.0 };
        let b = self.f[4].run(heel, floor * dt, 1.8);
        let foot = (b[1] * 0.5 + self.f[5].run(heel, 2100.0 * dt, 1.1)[1] * 0.13) * how * 0.5;
        dry += Vec2::splat(fan + hum + draught + town + horn + foot);
        wet += foot * 1.5 + horn;

        // echo: eight lines that feed each other, so that no tone stands out
        let hold = 0.80 * self.under * (1.0 - 0.65 * self.aboard) + 0.42 * (1.0 - self.under);
        let ends: [f32; 8] = std::array::from_fn(|i| self.echo[i].0[self.echo[i].1]);
        let mean = ends.iter().sum::<f32>() * 0.25;
        for (i, (line, at, damp)) in self.echo.iter_mut().enumerate() {
            *damp += (ends[i] - mean - *damp) * 0.42;
            line[*at] = wet * 0.35 + *damp * hold;
            *at = (*at + 1) % line.len();
        }
        let amount = 0.30 * self.under * (1.0 - 0.7 * self.aboard) + 0.05 * open;
        dry += Vec2::new(ends[0] + ends[2] - ends[5] + ends[6], ends[1] + ends[3] - ends[4] + ends[7]) * amount;
        dry * 3.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_passing_train_is_loud_and_dies_away() {
        let mut s = Sound::new(24_000.0);
        let mut play = |near: f32, speed: f32| {
            s.hear(Scene { under: 1.0, trains: [Heard { speed, effort: 0.6, near, ..Heard::default() }, Heard::default()], ..Scene::default() });
            let mut b = vec![0.0; 48_000];
            (0..2).for_each(|_| s.mix(&mut b));
            assert!(b.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
            (b.iter().map(|v| v * v).sum::<f32>() / b.len() as f32).sqrt()
        };
        let (far, by, after) = (play(0.02, 14.0), play(1.0, 14.0), play(0.02, 0.0));
        assert!(by > far * 4.0 && by > 0.08 && by < 0.6, "{far} {by}");
        assert!(after < by * 0.3, "{after} {by}");
    }
}
