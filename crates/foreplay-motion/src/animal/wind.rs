// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The wind, with its gusts, and what these do to a bird in the air.
//!
//! [`Wind::at`] is the air at a place and a time: the mean wind, less near the
//! ground, and gusts that drift along with it. It keeps no state, so all birds
//! of a flock meet the same gust one after the other.
//!
//! [`Buffet`] is how a bird takes it. Its wings give first: a gust from below
//! lifts them about the shoulders while the trunk hardly moves, and then they
//! turn their front edges down and let the rest of it go. What is left heaves
//! and rolls the trunk, which it steers against.
//!
//! Measured, unless a constant says "a guess":
//! * how strong the gusts are and how long, by height: the Dryden spectra of
//!   MIL-F-8785C for low altitude, as aircraft are tested with.
//! * the wings lift by 20 degrees in a gust of 5.2 m/s from below at 7.7 m/s,
//!   the trunk stays for the first 80 ms, the wings then pitch down by about
//!   half of that, and about half of the gust never reaches the bird: barn
//!   owl, Cheney and others 2020 (doi 10.1098/rspb.2020.1748).

use bevy_math::{Vec3, vec3};
use std::f32::consts::{PI, TAU};

const FOOT: f32 = 0.3048;

/// How rough open water is, and grass, in metres: what slows the wind down
/// near them (Davenport's classes).
pub const SEA: f32 = 0.0002;
pub const GRASS: f32 = 0.03;

#[derive(Clone, Copy, Debug)]
pub struct Wind {
    /// Where it blows to and how fast, in metres a second, 6 m up.
    pub blows: Vec3,
    /// How rough the ground is and how high it lies, in metres.
    pub rough: f32,
    pub ground: f32,
    /// Seconds: whoever lets birds fly in it sets the same for all of them.
    pub time: f32,
}

/// No wind at all.
pub const CALM: Wind = Wind {
    blows: Vec3::ZERO,
    rough: SEA,
    ground: 0.0,
    time: 0.0,
};

/// How many waves the gusts are made of, and the longest and the shortest of
/// them in radians a metre.
const WAVES: usize = 14;
const LONG: f32 = 0.003;
const SHORT: f32 = 4.0;

impl Wind {
    #[must_use]
    pub fn calm(&self) -> bool {
        self.blows.length_squared() < 1e-4
    }

    /// The wind without its gusts at this height.
    #[must_use]
    pub fn mean(&self, y: f32) -> Vec3 {
        if !y.is_finite() || !self.ground.is_finite() || !self.blows.is_finite() {
            return Vec3::ZERO;
        }
        let rough = if self.rough.is_finite() && self.rough > 1e-6 {
            self.rough
        } else {
            SEA
        };
        let denom = (20.0 * FOOT / rough).ln();
        if !denom.is_finite() || denom.abs() < 1e-6 {
            return Vec3::ZERO;
        }
        let up = (y - self.ground).max(0.3);
        self.blows * ((up / rough).ln() / denom)
    }

    /// The gusts alone.
    #[must_use]
    pub fn gust(&self, at: Vec3) -> Vec3 {
        if self.calm()
            || !at.is_finite()
            || !self.blows.is_finite()
            || !self.ground.is_finite()
            || !self.time.is_finite()
        {
            return Vec3::ZERO;
        }
        let ahead = self.blows.with_y(0.0).normalize_or(Vec3::Z);
        let side = vec3(ahead.z, 0.0, -ahead.x);
        let feet = ((at.y - self.ground) / FOOT).clamp(2.0, 1000.0);
        let k = 0.177 + 0.000_823 * feet;
        // How long the gusts are along the ground and upward, in metres, and
        // how strong.
        let (flat, up) = (feet * FOOT / k.powf(1.2), feet * FOOT);
        let hard = 0.1 * self.blows.length();
        let wide = hard / k.powf(0.4);
        // They drift as fast as the wind that carries them.
        let off = at - self.blows * self.time;
        let step = (SHORT / LONG).ln() / WAVES as f32;
        let mut sum = Vec3::ZERO;
        for i in 0..WAVES {
            let wave = LONG * ((i as f32 + 0.5) * step).exp();
            let band = wave * step;
            let along = |long: f32| 2.0 * long / PI / (1.0 + (long * wave).powi(2));
            let across = |long: f32| {
                let q = (long * wave).powi(2);
                long / PI * (1.0 + 3.0 * q) / (1.0 + q).powi(2)
            };
            let sizes = [
                wide * (2.0 * band * along(flat)).max(0.0).sqrt(),
                hard * (2.0 * band * across(up)).max(0.0).sqrt(),
                wide * (2.0 * band * across(flat)).max(0.0).sqrt(),
            ];
            let mut one = Vec3::ZERO;
            for (c, size) in sizes.into_iter().enumerate() {
                // Every wave runs its own way. A line cuts most of them at a
                // slant, where they are longer: so they are made shorter.
                let n = (3 * i + c) as f32;
                let turn = 2.399_963 * n + 0.4;
                let on = vec3(turn.cos(), 0.35 * (1.7 * n).sin(), turn.sin());
                one[c] = size * (0.45 * PI * wave * on.dot(off) + 1.9 * n * n).sin();
            }
            sum += ahead * one.x + Vec3::Y * one.y + side * one.z;
        }
        sum
    }

    #[must_use]
    pub fn at(&self, at: Vec3) -> Vec3 {
        self.mean(at.y) + self.gust(at)
    }

    /// How fast one gets on over the ground that way, whose own speed through
    /// the air is this and who holds against the wind from the side. It flies
    /// harder where it would not get on at all.
    #[must_use]
    pub fn makes(&self, way: Vec3, y: f32, speed: f32) -> f32 {
        if !speed.is_finite() {
            return 0.0;
        }
        let speed = speed.max(0.0);
        let way = way.with_y(0.0).normalize_or(Vec3::Z);
        let wind = self.mean(y).with_y(0.0);
        let wind = if wind.is_finite() { wind } else { Vec3::ZERO };
        let with = wind.dot(way);
        let aside = (wind - way * with).length();
        let own = speed.max(1.15 * aside);
        let across = (own * own - aside * aside).max(0.0).sqrt();
        (with + across).max(0.3 * speed)
    }
}

/// A line that follows another one softly, without a kink.
#[derive(Clone, Copy, Debug, Default)]
struct Soft {
    is: f32,
    goes: f32,
}

impl Soft {
    /// On by `dt` towards `to`; `quick` in radians a second.
    fn step(&mut self, dt: f32, to: f32, quick: f32) {
        let off = self.is - to;
        let push = self.goes + quick * off;
        let fades = (-quick * dt).exp();
        self.goes = (self.goes - quick * push * dt) * fades;
        self.is = to + (off + push * dt) * fades;
    }
}

/// How gusts move one bird.
#[derive(Clone, Copy, Debug, Default)]
pub struct Buffet {
    wings: [Soft; 2],
    pitch: Soft,
    load: Soft,
    tilt: Soft,
    /// What it has got used to.
    slow: [f32; 2],
    heave: Soft,
    roll: f32,
}

/// How far the wings lift for each degree that a gust turns the air, and how
/// much of that they then pitch down.
const LIFTS: f32 = 0.59;
const PITCHES: f32 = 0.5;
/// How much of the gust reaches the trunk.
const LEFT: f32 = 0.5;
/// How fast the wings give and how fast they pitch, in radians a second, for a
/// barn owl of 0.9 m from tip to tip; larger birds are slower, as pendulums
/// are.
const GIVES: f32 = 45.0;
const TURNS: f32 = 18.0;
const OWL: f32 = 0.9;
/// The angle of the air that carries a bird on its way, in radians: a lift
/// coefficient of 0.7 at 4.7 to the radian. A guess for each kind alone.
const CARRIES: f32 = 0.15;
/// How fast it steers back up or down, and level again, a second: a guess.
const RETURNS: f32 = 2.2;
const RIGHTS: f32 = 3.0;

impl Buffet {
    /// On by `dt` for a bird of so many metres from tip to tip that goes
    /// through the air so fast. `air` is the gust at its left and its right
    /// wing: from ahead, and from below.
    pub fn step(&mut self, dt: f32, span: f32, speed: f32, air: [[f32; 2]; 2]) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let span = if span.is_finite() { span.max(1e-4) } else { OWL };
        let speed = if speed.is_finite() { speed.max(3.0) } else { 3.0 };
        let size = (OWL / span).sqrt();
        let mut fast = [0.0; 2];
        for (k, [ahead, below]) in air.into_iter().enumerate() {
            let ahead = if ahead.is_finite() { ahead } else { 0.0 };
            let below = if below.is_finite() { below } else { 0.0 };
            // More speed carries like more angle.
            let angle = below.atan2(speed) + 2.0 * CARRIES * ahead / speed;
            self.slow[k] += (angle - self.slow[k]) * (1.0 - (-dt / 1.5).exp());
            fast[k] = angle - self.slow[k];
            self.wings[k].step(dt, LIFTS * fast[k].clamp(-0.8, 0.8), GIVES * size);
        }
        let both = 0.5 * (fast[0] + fast[1]);
        self.pitch
            .step(dt, PITCHES * LIFTS * both.clamp(-0.8, 0.8), TURNS * size);
        self.load
            .step(dt, LEFT * (both / CARRIES).clamp(-1.0, 1.3), TURNS * size);
        // Up and down with it, and softly back.
        let push = 9.81 * self.load.is
            - 2.0 * RETURNS * self.heave.goes
            - RETURNS * RETURNS * self.heave.is;
        self.heave.goes += push * dt;
        self.heave.is += self.heave.goes * dt;
        // One wing goes up until it meets the air as the other does.
        let turns = LEFT * 0.5 * (fast[1] - fast[0]) * speed / (0.3 * span);
        self.tilt.step(dt, turns.clamp(-1.5, 1.5), TURNS * size);
        self.roll += (self.tilt.is - RIGHTS * self.roll) * dt;
    }

    /// How far the left and the right wing are lifted about the shoulder.
    #[must_use]
    pub fn lifts(&self) -> [f32; 2] {
        self.wings.map(|w| w.is)
    }

    /// How far the front edges of the wings are turned down.
    #[must_use]
    pub fn nose(&self) -> f32 {
        self.pitch.is
    }

    /// How far the trunk is above its way, in metres.
    #[must_use]
    pub fn heave(&self) -> f32 {
        self.heave.is
    }

    /// How far it leans to its left.
    #[must_use]
    pub fn roll(&self) -> f32 {
        self.roll
    }

    /// How much more or less than its weight the air carries now.
    #[must_use]
    pub fn load(&self) -> f32 {
        self.load.is
    }
}

/// How a line of beats goes that are never all alike: a number for each beat,
/// about 1 off nothing either way.
#[must_use]
pub fn draw(beat: u32, own: f32) -> f32 {
    let own = if own.is_finite() { own } else { 0.0 };
    (0..3)
        .map(|k| {
            let n = (beat % 4096) as f32 * 0.754_877 + own + k as f32 * 0.569_84;
            2.0 * ((n * TAU).sin() * 437.585).rem_euclid(1.0) - 1.0
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    const BREEZE: Wind = Wind {
        blows: Vec3::new(0.0, 0.0, 8.0),
        ..CALM
    };

    /// As strong and as long as the norm says, whichever way one flies.
    #[test]
    fn gusts_are_as_strong_as_measured() {
        const N: usize = 60_000;
        for (up, way) in [
            (6.0f32, Vec3::X),
            (6.0, Vec3::Z),
            (30.0, vec3(0.6, 0.0, 0.8)),
        ] {
            let step = 0.25;
            let all: Vec<Vec3> = (0..N)
                .map(|i| BREEZE.gust(way * (i as f32 * step) + Vec3::Y * up))
                .collect();
            let feet = up / FOOT;
            let k = 0.177 + 0.000_823 * feet;
            let hard = 0.8;
            for (c, wants, long) in [
                (0, hard / k.powf(0.4), up / k.powf(1.2)),
                (1, hard, up),
                (2, hard / k.powf(0.4), up / k.powf(1.2)),
            ] {
                let mean = all.iter().map(|v| v[c]).sum::<f32>() / N as f32;
                let is = (all.iter().map(|v| (v[c] - mean).powi(2)).sum::<f32>() / N as f32).sqrt();
                // How far apart two places are that share half of a gust.
                let half = (1..4000)
                    .find(|&lag| {
                        let sum: f32 = (0..N - lag).map(|i| all[i][c] * all[i + lag][c]).sum();
                        sum / (N - lag) as f32 / (is * is) < 0.5
                    })
                    .unwrap_or(4000) as f32
                    * step;
                println!("{up} m, {c}: {is:.2} of {wants:.2}, half {half:.1} of {long:.1}");
                assert!((is / wants - 1.0).abs() < 0.2, "{up} {c}: {is} {wants}");
                assert!(half > 0.2 * long && half < 1.1 * long, "{half} {long}");
            }
        }
    }

    /// The owl in the laboratory.
    #[test]
    fn a_gust_lifts_the_wings_first() {
        let mut one = Buffet::default();
        let dt = 1.0 / 1000.0;
        let (mut top, mut early) = (0.0f32, 0.0);
        for i in 0..200 {
            one.step(dt, 0.9, 7.7, [[0.0, 5.2]; 2]);
            top = top.max(one.lifts()[0]);
            if i == 79 {
                early = one.heave();
            }
        }
        let top = top.to_degrees();
        println!("{top} {early} {} {}", one.nose().to_degrees(), one.heave());
        assert!((top - 20.0).abs() < 3.0, "{top}");
        assert!((one.nose().to_degrees() - 10.0).abs() < 3.0);
        assert!(early < 0.02, "the trunk has moved {early} m");
        assert!(one.heave() > 2.0 * early);
        assert!(one.roll().abs() < 1e-6);
    }

    /// Up on its left side the wind leans it to the right, and it comes back.
    #[test]
    fn it_steers_back() {
        let mut one = Buffet::default();
        for i in 0..600 {
            let gust = if i < 30 { 2.0 } else { 0.0 };
            one.step(1.0 / 60.0, 1.4, 11.0, [[0.0, gust], [0.0, 0.0]]);
            if i == 30 {
                assert!(one.roll() < -0.05, "{}", one.roll());
                assert!(one.heave() > 0.01);
            }
        }
        assert!(one.roll().abs() < 0.02 && one.heave().abs() < 0.02);
    }

    /// In a wind from the side it holds its line and loses a bit of its speed.
    #[test]
    fn it_makes_way() {
        let is = |way| BREEZE.makes(way, 20.0 * FOOT, 10.0);
        assert!((is(Vec3::X) - 6.0).abs() < 0.01);
        assert!((is(Vec3::Z) - 18.0).abs() < 0.01);
        assert!(is(-Vec3::Z) > 1.9);
        assert_eq!(CALM.makes(Vec3::X, 3.0, 10.0), 10.0);
        assert_eq!(CALM.gust(Vec3::ONE), Vec3::ZERO);
    }

    #[test]
    fn beats_differ_by_about_one() {
        let all: Vec<f32> = (0..3000).map(|i| draw(i, 0.3)).collect();
        let mean = all.iter().sum::<f32>() / 3000.0;
        let wide = (all.iter().map(|a| a * a).sum::<f32>() / 3000.0).sqrt();
        assert!(
            mean.abs() < 0.08 && (wide - 1.0).abs() < 0.1,
            "{mean} {wide}"
        );
    }

    #[test]
    fn guards_degenerate_wind_and_buffet_inputs() {
        for rough in [0.0, -1.0, f32::NAN, 20.0 * FOOT, SEA] {
            let w = Wind {
                blows: Vec3::new(3.0, 0.0, 8.0),
                rough,
                ground: 0.0,
                time: 1.0,
            };
            assert!(w.mean(10.0).is_finite());
            assert!(w.gust(Vec3::new(1.0, 10.0, 2.0)).is_finite());
            assert!(w.makes(Vec3::X, 10.0, 10.0).is_finite());
        }
        assert_eq!(BREEZE.makes(Vec3::X, 10.0, f32::NAN), 0.0);
        assert!(BREEZE.makes(Vec3::X, f32::NAN, 10.0).is_finite());
        assert_eq!(BREEZE.gust(Vec3::splat(f32::NAN)), Vec3::ZERO);

        let mut b = Buffet::default();
        for span in [0.0, -1.0, f32::NAN, f32::INFINITY, 1e-8, 1.0] {
            for dt in [0.0, -1.0, f32::NAN, 1.0 / 120.0, 0.25] {
                b.step(dt, span, f32::NAN, [[f32::NAN, f32::INFINITY], [0.0, 2.0]]);
                assert!(b.lifts().iter().all(|v| v.is_finite()));
                assert!(b.nose().is_finite() && b.heave().is_finite() && b.roll().is_finite() && b.load().is_finite());
            }
        }
        assert!(draw(7, f32::NAN).is_finite());
    }
}
