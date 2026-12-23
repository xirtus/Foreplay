// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Voice of a steam train: the blast at the chimney four times in a turn of the drivers, steam at
//! the valves and cylinder cocks, the whistle, wheels on the rails, and the joints of the rails
//! under one bogie after the other.

use crate::island_soundscape::{Rng, Svf, place};
use crate::spatial3d::AudioListener3D;
use bevy_math::Vec3;
use std::f32::consts::TAU;

/// The train as it is now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainTelemetry {
    pub chimney: Vec3,
    /// The place of the train nearest to the ears.
    pub near: Vec3,
    /// Metres per second.
    pub speed: f32,
    /// 0 coasting, 1 pulling with all it has.
    pub effort: f32,
    /// Metres the train rolls between two beats of the chimney.
    pub beat_m: f32,
    /// Length of a rail, metres.
    pub rail_m: f32,
    /// The ears are in a carriage.
    pub inside: bool,
}

/// Seconds the whistle sounds.
const WHISTLE: f32 = 1.7;
/// Where the axles of a carriage are, metres behind its first.
const AXLES: [f32; 4] = [0.0, 2.5, 15.0, 17.5];

#[derive(Clone, Copy, Debug)]
pub(crate) struct TrainVoice {
    pub tel: TrainTelemetry,
    pub stale: u32,
    pub gain: f32,
    speed: f32,
    effort: f32,
    /// Share of the way to the next beat, and seconds since the last.
    beat: f32,
    since: f32,
    hard: f32,
    /// Metres along a rail, and seconds and strength of the last joint.
    rail: f32,
    joint: f32,
    knock: f32,
    whistle: f32,
    tone: [f32; 3],
    blast: Svf,
    thump: Svf,
    steam: Svf,
    roll: Svf,
    tick: Svf,
    wall: [Svf; 2],
}

impl TrainVoice {
    pub fn new(tel: TrainTelemetry) -> Self {
        Self { tel, stale: 0, gain: 0.0, speed: tel.speed, effort: tel.effort, beat: 0.0, since: 9.0, hard: 0.0, rail: 0.0, joint: 9.0, knock: 0.0, whistle: 9.0, tone: [0.0; 3], blast: Svf::default(), thump: Svf::default(), steam: Svf::default(), roll: Svf::default(), tick: Svf::default(), wall: [Svf::default(); 2] }
    }

    pub fn blow(&mut self) {
        self.whistle = 0.0;
    }

    pub fn render(&mut self, listener: &AudioListener3D, rng: &mut Rng, sr: f32, out: &mut [[f32; 2]]) {
        let t = self.tel;
        let (far, near) = (place(listener, t.chimney, 7.0, 700.0), place(listener, t.near, 3.0, 160.0));
        let dt = 1.0 / sr;
        let goal = if self.stale > 2 { 0.0 } else { 1.0 };
        let ease = 1.0 - (-dt / 0.08).exp();
        for o in out.iter_mut() {
            self.gain += (goal - self.gain) * dt * 6.0;
            self.speed += (t.speed - self.speed) * ease;
            self.effort += (t.effort - self.effort) * ease;
            let go = self.speed * dt;

            // the blast: harder and shorter the faster it goes, until the beats run together
            self.beat += go / t.beat_m.max(0.1);
            self.since += dt;
            if self.beat >= 1.0 {
                self.beat -= 1.0;
                self.since = 0.0;
                self.hard = (0.12 + 0.88 * self.effort) * (0.86 + 0.28 * rng.f());
            }
            let long = (0.34 / (1.0 + self.speed * 0.22)).max(0.06);
            let env = (self.since / 0.012).min(1.0) * (-self.since / long).exp() * self.hard;
            let (_, puff, _) = self.blast.run(rng.n(), 330.0 + 520.0 * self.effort, 0.8, sr);
            let (low, _, _) = self.thump.run(rng.n(), 105.0, 1.6, sr);
            // steam that blows off, loudest when it stands
            let (_, _, hiss) = self.steam.run(rng.n(), 3600.0, 0.7, sr);
            let mut engine = (puff * 1.5 + low * 2.4) * env + hiss * (0.012 + 0.03 / (1.0 + self.speed));

            // a chime of three pipes that rises as the steam comes
            if self.whistle < WHISTLE {
                self.whistle += dt;
                let e = (self.whistle / 0.09).min(1.0) * ((WHISTLE - self.whistle) / 0.25).clamp(0.0, 1.0);
                let bend = 0.94 + 0.06 * (self.whistle / 0.16).min(1.0);
                for (p, f) in self.tone.iter_mut().zip([392.0f32, 494.0, 587.0]) {
                    *p = (*p + TAU * f * bend * dt) % TAU;
                    engine += (p.sin() * 0.13 + (*p * 2.0).sin() * 0.03) * e;
                }
                engine += hiss * 0.10 * e;
            }

            // wheels: a low roar, and a knock as each axle crosses a joint
            let was = self.rail;
            self.rail += go;
            for a in AXLES {
                let a = a % t.rail_m;
                if was < a && self.rail >= a || (self.rail >= t.rail_m && a < self.rail - t.rail_m) {
                    self.joint = 0.0;
                    self.knock = (self.speed / 14.0).min(1.0).sqrt() * (0.8 + 0.4 * rng.f());
                }
            }
            if self.rail >= t.rail_m {
                self.rail -= t.rail_m;
            }
            self.joint += dt;
            let (roar, _, _) = self.roll.run(rng.n(), if t.inside { 150.0 } else { 420.0 }, 0.8, sr);
            let k = (-self.joint / 0.035).exp() * self.knock;
            let (body, _, _) = self.tick.run(rng.n() * k, if t.inside { 260.0 } else { 900.0 }, 2.2, sr);
            let wheels = roar * (self.speed / 18.0).min(1.3) * 0.55 + body * 1.5;

            let mut s = [engine * far.l + wheels * near.l, engine * far.r + wheels * near.r];
            if t.inside {
                // wood, plush and glass keep the engine out, and the wheels are felt from below
                for (c, w) in s.iter_mut().zip(&mut self.wall) {
                    *c = w.run(*c, 620.0, 0.7, sr).0 * 0.75;
                }
            }
            o[0] += s[0] * self.gain;
            o[1] += s[1] * self.gain;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn play(speed: f32, effort: f32, inside: bool, whistle: bool) -> Vec<f32> {
        let mut v = TrainVoice::new(TrainTelemetry { chimney: Vec3::new(0.0, 0.0, -9.0), near: Vec3::new(2.0, 0.0, -2.0), speed, effort, beat_m: 1.6, rail_m: 12.0, inside });
        if whistle {
            v.blow();
        }
        v.gain = 1.0;
        let ears = AudioListener3D { position: Vec3::ZERO, forward: Vec3::NEG_Z, up: Vec3::Y, velocity: Vec3::ZERO };
        let mut out = vec![[0.0; 2]; 96_000];
        v.render(&ears, &mut Rng::new(7), 48_000.0, &mut out);
        out.iter().map(|o| o[0] + o[1]).collect()
    }

    fn loud(s: &[f32]) -> f32 {
        (s.iter().map(|x| x * x).sum::<f32>() / s.len() as f32).sqrt()
    }

    #[test]
    fn the_chimney_beats_with_the_wheels() {
        let s = play(3.2, 1.0, false, false);
        // loudness every 10 ms has a peak at each beat: twice a second at 3.2 m/s
        let e: Vec<f32> = s.chunks(480).map(loud).collect();
        let mid = e.iter().sum::<f32>() / e.len() as f32;
        let beats = e.windows(6).filter(|w| w[0] < mid && w[1] < mid && w[2] >= mid && w[4] > mid * 1.2).count();
        assert!((3..=5).contains(&beats), "{beats} beats in two seconds");
    }

    #[test]
    fn it_is_louder_at_work_and_softer_from_a_carriage() {
        let (stand, work, inside, whistle) = (loud(&play(0.0, 0.0, false, false)), loud(&play(10.0, 1.0, false, false)), loud(&play(10.0, 1.0, true, false)), loud(&play(0.0, 0.0, false, true)));
        eprintln!("standing {stand}, working {work}, inside {inside}, whistle {whistle}");
        assert!(stand > 1e-4 && work > stand * 4.0 && inside < work * 0.7 && inside > stand && whistle > stand * 3.0);
        assert!(play(17.0, 1.0, false, true).iter().all(|x| x.is_finite() && x.abs() < 4.0));
    }
}
