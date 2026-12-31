// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Those that swim with what others walk or steer with: rays on their wings
//! ([`Wing`]) or on the waves along their rim ([`Rim`]), turtles and sea lions
//! on their fore flippers ([`Oar`]).
//!
//! None of them goes evenly. Each stroke throws the body on and lifts it, and
//! between strokes it slows and sinks back ([`Ride`]).
//!
//! Measured, unless a constant says "a guess":
//! * manta: 0.189 + 0.223 beats a second for each body length a second; the
//!   tips go 0.82 body lengths from top to bottom at any speed, higher above
//!   the back than below the belly; the way down is 0.43 of a beat; the wing
//!   is twisted by 30 degrees at three quarters of its reach; it glides at the
//!   top of a stroke, mostly when it is slow: Fish and others 2016 (doi
//!   10.3390/aerospace3030020).
//! * cownose ray, half a metre wide: about one beat a second at 0.6 m/s:
//!   Heine 1992, as told by Clark and Smits 2006 (doi
//!   10.1017/s0022112006001297).
//! * waves on the fin at once, from 0.4 (cownose ray) to 1.3 (two stingrays of
//!   the sand): Rosenberger 2001 (doi 10.1242/jeb.204.2.379).
//! * blue-spotted ray: fewer waves the faster it goes, 1.8 - 0.24 for each
//!   disc length a second: Rosenberger and Westneat 1999 (doi
//!   10.1242/jeb.202.24.3523).
//! * a river stingray: its waves run back 1 / 0.7 as fast as it swims, the rim
//!   goes 0.13 of the disc's width from top to bottom at any speed, nearly
//!   nothing in front, all of it from the middle on; its midline is still:
//!   Blevins and Lauder 2012 (doi 10.1242/jeb.068981).
//! * wild green turtles: 4.2 s for a beat of a shell of 0.61 m, its five parts
//!   and the twist in two of them; the rear flippers are tucked in: van der
//!   Geest and others 2022 (doi 10.1038/s41598-022-21459-y). Thrust in the
//!   first 0.3 to 0.4 of it, 0.71 m/s at best for 0.60 on average: the same
//!   group's swimming model, 2023 (doi 10.1038/s41598-023-37904-5). Grown
//!   ones: 0.18 to 0.21 beats a second at 0.52 to 0.60 shells a second: Yasuda
//!   and Arai 2009 (doi 10.3354/meps08084).
//! * California sea lion: a pull takes about as long at any speed, but it goes
//!   further and comes more often; it pushes all the way, most at the end:
//!   Feldkamp 1987 (doi 10.1111/j.1469-7998.1987.tb05113.x). About 0.42 pulls
//!   a second on the way up from a dive, near 1 when it starts: Tift and
//!   others 2017 (doi 10.1242/jeb.152314).

use bevy_math::{FloatExt as _, Vec3, vec3};
use std::f32::consts::PI;

#[inline]
fn safe_finite(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let span = b - a;
    if !span.is_finite() || span.abs() < 1e-6 || !x.is_finite() {
        return 0.0;
    }
    let t = ((x - a) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// What the strokes do to the body that rides on them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ride {
    ahead: f32,
    first: f32,
    then: f32,
}

impl Ride {
    /// On by `dt` seconds. `push` is how hard it pushes now, from 0 to 1, and
    /// `usual` that on average; `high` is where the wings or flippers are,
    /// from 1 at the top to -1. `rate` is in beats a second.
    pub fn step(&mut self, dt: f32, push: f32, usual: f32, high: f32, rate: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let push = safe_finite(push);
        let usual = safe_finite(usual);
        let high = safe_finite(high);
        let rate = safe_finite(rate).max(0.0);
        let soft = |k: f32| 1.0 - (-k * dt).exp();
        self.ahead += (push - usual - self.ahead) * soft(2.0 + 3.0 * rate);
        self.first += (high - self.first) * soft(3.0 + 14.0 * rate);
        self.then += (self.first - self.then) * soft(3.0 + 14.0 * rate);
    }

    /// How much faster it goes now than on average, about -0.5 to 0.5.
    #[must_use]
    pub fn surge(&self) -> f32 {
        self.ahead
    }

    /// How far the body is up, from -1 to 1: it rises as the wings go down.
    #[must_use]
    pub fn up(&self) -> f32 {
        -self.then
    }

    /// How far the head is up, about -0.5 to 0.5: it nods with the stroke.
    #[must_use]
    pub fn nod(&self) -> f32 {
        self.then - self.first
    }
}

/// How a ray beats its wings.
#[derive(Clone, Copy, Debug)]
pub struct Wing {
    /// Beats a second when it hangs, and how many more for each body length a
    /// second.
    pub beats: [f32; 2],
    /// How long its body is, in spans.
    pub long: f32,
    /// How much of a beat is the way down.
    pub down: f32,
    /// How far a tip goes from top to bottom, and how far the middle of that
    /// is above the back, in spans.
    pub tips: [f32; 2],
    /// Waves on its body at once, from front to rear.
    pub waves: f32,
    /// How much of a beat a tip comes after its shoulder: a guess.
    pub late: f32,
    /// Beats from one glide to the next, and how many seconds it takes, when
    /// it is in no hurry: a guess.
    pub glides: [f32; 2],
    /// How much a beat drives it on, in shares of its speed, and lifts it, in
    /// spans: guesses.
    pub ride: [f32; 2],
}

/// The giant manta.
pub const MANTA: Wing = Wing {
    beats: [0.189, 0.223],
    long: 0.53,
    down: 0.43,
    tips: [0.44, 0.06],
    waves: 0.35,
    late: 0.17,
    glides: [4.0, 2.6],
    ride: [0.10, 0.020],
};

/// The bat ray: nobody has counted its beats. They lie between those of the
/// cownose ray, half as wide, and of the manta.
pub const BAT_RAY: Wing = Wing {
    beats: [0.28, 0.24],
    long: 0.50,
    tips: [0.40, 0.05],
    waves: 0.45,
    late: 0.15,
    glides: [6.0, 1.5],
    ..MANTA
};

impl Wing {
    /// Beats a second at `speed` body lengths a second.
    #[must_use]
    pub fn rate(&self, speed: f32) -> f32 {
        let speed = safe_finite(speed).max(0.0);
        self.beats[0] + self.beats[1] * speed
    }

    /// Where a wing is at `phase`, from 1 at the top to -1, and how fast it
    /// goes there, for each whole beat.
    #[must_use]
    pub fn high(&self, phase: f32) -> (f32, f32) {
        let p = safe_finite(phase).rem_euclid(1.0);
        let down = self.down.clamp(1e-4, 1.0 - 1e-4);
        let (a, k) = if p < down {
            (p / down * PI, PI / down)
        } else {
            let up = 1.0 - down;
            (PI + (p - down) / up * PI, PI / up)
        };
        (a.cos(), -a.sin() * k)
    }

    /// How hard it pushes at `phase`: 1.4 times as hard down as up.
    #[must_use]
    pub fn push(&self, phase: f32) -> f32 {
        let (_, fast) = self.high(phase);
        let most = PI / self.down.clamp(1e-4, 1.0 - 1e-4);
        let hard = (fast / most).abs().min(1.0).powi(2);
        if fast < 0.0 { hard } else { hard * 1.25 }
    }

    /// The same on average.
    #[must_use]
    pub fn usual(&self) -> f32 {
        let down = self.down.clamp(1e-4, 1.0 - 1e-4);
        let up = 1.0 - down;
        0.5 * down + 0.625 * down * down / up
    }

    /// How far each fold of a left wing is raised against the one before it,
    /// and turned with its front edge down, in radians. `folds` are the places
    /// of the folds, in spans from the middle, `full` is how much it beats.
    #[must_use]
    pub fn folds<const N: usize>(&self, folds: [f32; N], phase: f32, full: f32) -> [[f32; 2]; N] {
        let phase = safe_finite(phase);
        let full = safe_finite(full);
        let long = if self.long.is_finite() {
            self.long.max(1e-4)
        } else {
            0.5
        };
        // Stiff inner shoulder and more compliant wingtip whip weighted by u^1.6.
        let span_left = (0.5 - folds[0]).max(1e-4);
        let weight = |s: f32| {
            let u = ((s - folds[0]) / span_left).clamp(0.0, 1.0);
            0.65 + 0.70 * u.powf(1.6)
        };
        let rest_sum: f32 = folds.iter().map(|s| 0.5 - s).sum::<f32>().max(1e-4);
        let flex_sum: f32 = folds
            .iter()
            .map(|&s| (0.5 - s) * weight(s))
            .sum::<f32>()
            .max(1e-4);
        // The outer ones come late, which takes from the height of the tip.
        let bend = 0.5 * self.tips[0] / flex_sum * (1.0 + 4.3 * self.late * self.late);
        let rest = self.tips[1] / rest_sum;
        let mut all = [[0.0; 2]; N];
        let mut was = 0.0;
        for (k, s) in folds.into_iter().enumerate() {
            let u = ((s - folds[0]) / span_left).clamp(0.0, 1.0);
            let whip = u.powf(1.6);
            let late = self.late * whip;
            let (high, fast) = self.high(phase - late);
            let up = rest + full * bend * weight(s) * high;
            // The rear does what the front did a moment ago: that is how a
            // wave runs back, and it lies as steep as it runs slowly.
            let out: f32 = folds.iter().map(|f| (s + 0.06 - f).max(0.0)).sum();
            let steep = -full * bend * weight(s) * out * fast * self.waves / long;
            let twist = steep.atan();
            all[k] = [up, twist - was];
            was = twist;
        }
        all
    }
}

/// How a ray of the sand sends waves back along its rim.
#[derive(Clone, Copy, Debug)]
pub struct Rim {
    /// Waves on the disc at once when it is slow, how many fewer for each disc
    /// length a second, and the fewest.
    pub waves: [f32; 3],
    /// Its speed over that of its waves.
    pub slip: f32,
    /// How far the rim goes from top to bottom, in widths of the disc.
    pub reach: f32,
    /// Waves a second when it hangs over its place: a guess.
    pub idle: f32,
}

/// Stingrays of the sand.
pub const STINGRAY: Rim = Rim {
    waves: [1.55, 0.24, 1.0],
    slip: 0.7,
    reach: 0.15,
    idle: 0.55,
};

impl Rim {
    /// Waves on the disc at `speed` disc lengths a second.
    #[must_use]
    pub fn waves(&self, speed: f32) -> f32 {
        let speed = safe_finite(speed).max(0.0);
        let [most, less, least] = self.waves;
        // Without a corner where it reaches the fewest.
        let over = most - less * speed - least;
        least + 0.5 * (over + (over * over + 0.02).sqrt())
    }

    /// Waves a second at that speed.
    #[must_use]
    pub fn rate(&self, speed: f32) -> f32 {
        let speed = safe_finite(speed).max(0.0);
        let slip = self.slip.max(1e-4);
        self.idle.hypot(self.waves(speed) * speed / slip)
    }

    /// How far the rim is raised at `x`, 0 in front and 1 at the rear of the
    /// disc, in widths of the disc.
    #[must_use]
    pub fn high(&self, x: f32, phase: f32, speed: f32) -> f32 {
        let x = safe_finite(x);
        let phase = safe_finite(phase);
        let speed = safe_finite(speed).max(0.0);
        let much = 0.12 + 0.88 * smooth(0.18, 0.55, x);
        let wave = ((phase - self.waves(speed) * (x - 0.5)) * 2.0 * PI).sin();
        0.5 * self.reach * much * wave
    }
}

/// A moment of a stroke: when, from 0 to 1, and where the left flipper is
/// then: raised, swept back, and turned with its front edge down, in radians.
pub type Key = (f32, Vec3);

/// How a kind rows with its fore flippers.
#[derive(Clone, Copy, Debug)]
pub struct Oar {
    pub keys: &'static [Key],
    /// It comes to rest between two strokes.
    pub rests: bool,
    /// When it pushes: from, most, until.
    pub pushes: [f32; 3],
    /// Strokes a second at its ease and at the most, and the speeds they
    /// belong to in body lengths a second.
    pub beats: [f32; 2],
    pub speeds: [f32; 2],
    /// Seconds for a stroke, if that does not change with the speed.
    pub takes: Option<f32>,
    /// How much a stroke drives it on, in shares of its speed, and lifts it,
    /// in lengths: the second one is a guess.
    pub ride: [f32; 2],
}

/// The green turtle. Down, back, forward again on edge, up, and turned over
/// at the top. How far it goes up, down and back was drawn from films.
pub const GREEN_TURTLE: Oar = Oar {
    keys: &[
        (0.0, vec3(0.84, -0.12, 1.18)),
        (0.10, vec3(0.36, -0.04, 1.27)),
        (0.197, vec3(-0.32, 0.12, 1.20)),
        (0.29, vec3(-0.60, 0.50, 0.75)),
        (0.387, vec3(-0.62, 0.78, 0.15)),
        (0.577, vec3(-0.38, 0.38, -0.40)),
        (0.72, vec3(0.20, 0.06, -0.49)),
        (0.857, vec3(0.80, -0.08, -0.40)),
        (0.93, vec3(0.90, -0.12, 0.40)),
    ],
    rests: false,
    pushes: [0.0, 0.20, 0.40],
    beats: [0.20, 0.75],
    speeds: [0.56, 2.60],
    takes: None,
    ride: [0.30, 0.022],
};

/// The California sea lion. From its sides out and up over its head, down
/// with force, and flat against the belly: the clap. Then it glides. The
/// places were drawn from films.
pub const SEA_LION: Oar = Oar {
    keys: &[
        (0.0, vec3(-0.50, 0.86, 0.12)),
        (0.14, vec3(-0.20, 0.46, -0.25)),
        (0.28, vec3(0.62, -0.02, -0.36)),
        (0.40, vec3(1.16, -0.24, 0.02)),
        (0.54, vec3(0.50, -0.12, 0.72)),
        (0.68, vec3(-0.46, 0.12, 0.88)),
        (0.84, vec3(-0.94, 0.58, 0.50)),
        (1.0, vec3(-0.50, 0.86, 0.12)),
    ],
    rests: true,
    pushes: [0.25, 0.78, 1.0],
    beats: [0.42, 0.95],
    speeds: [0.75, 2.4],
    takes: Some(1.0),
    ride: [0.40, 0.016],
};

impl Oar {
    /// Strokes a second at `speed` body lengths a second.
    #[must_use]
    pub fn rate(&self, speed: f32) -> f32 {
        if !speed.is_finite() {
            return self.beats[0];
        }
        let [slow, fast] = self.speeds;
        let t = (speed - slow) / (fast - slow).max(1e-4);
        self.beats[0].lerp(self.beats[1], t.clamp(-0.12, 1.0))
    }

    /// How long it glides after a stroke, in seconds.
    #[must_use]
    pub fn glide(&self, speed: f32) -> f32 {
        let takes = self.takes.unwrap_or(f32::MAX);
        (1.0 / self.rate(speed).max(1e-4) - takes).max(0.0)
    }

    /// Where the flipper is at `phase`: through all its keys without a jerk.
    #[must_use]
    pub fn at(&self, phase: f32) -> Vec3 {
        let phase = safe_finite(phase);
        let n = self.keys.len() as i32;
        if n == 0 {
            return Vec3::ZERO;
        }
        // One that never rests goes round and round.
        let (round, phase) = if self.rests {
            ((n - 1).max(1), phase.clamp(0.0, 1.0))
        } else {
            (n, phase.rem_euclid(1.0))
        };
        let key = |k: i32| {
            let (t, v) = self.keys[k.rem_euclid(round) as usize];
            (t + k.div_euclid(round) as f32, v)
        };
        let k = (0..round).rfind(|&k| key(k).0 <= phase).unwrap_or(0);
        let ((a, from), (b, to)) = (key(k), key(k + 1));
        let run = |k: i32| {
            if self.rests && k.rem_euclid(round) == 0 {
                return Vec3::ZERO;
            }
            let ((t0, v0), (t1, v1), (t2, v2)) = (key(k - 1), key(k), key(k + 1));
            let dt0 = (t1 - t0).max(1e-5);
            let dt1 = (t2 - t1).max(1e-5);
            let dt2 = (t2 - t0).max(1e-5);
            let (d0, d1) = ((v1 - v0) / dt0, (v2 - v1) / dt1);
            (d0 * dt1 + d1 * dt0) / dt2
        };
        let long = (b - a).max(1e-5);
        let t = (phase - a) / long;
        let (t2, t3) = (t * t, t * t * t);
        from * (2.0 * t3 - 3.0 * t2 + 1.0)
            + run(k) * long * (t3 - 2.0 * t2 + t)
            + to * (3.0 * t2 - 2.0 * t3)
            + run(k + 1) * long * (t3 - t2)
    }

    /// Where the flipper is at `phase`, modulating power-clap excursion versus
    /// tucked recovery smoothly by `speed` (in body lengths a second).
    #[must_use]
    pub fn at_with_speed(&self, phase: f32, speed: f32) -> Vec3 {
        let base = self.at(phase);
        let speed = safe_finite(speed);
        let [slow, fast] = self.speeds;
        let u = ((speed - slow) / (fast - slow).max(1e-3)).clamp(0.0, 1.0);
        let power = self.push(phase);
        let lift_scale = 1.0 + u * (0.12 * power - 0.06 * (1.0 - power));
        let sweep_scale = 1.0 + 0.08 * u * power;
        vec3(base.x * lift_scale, base.y * sweep_scale, base.z)
    }

    /// How hard it pushes at `phase`, from 0 to 1.
    #[must_use]
    pub fn push(&self, phase: f32) -> f32 {
        let [from, most, until] = self.pushes;
        smooth(from, most, phase) * smooth(until, most, phase)
    }

    /// The same on average over its strokes and glides.
    #[must_use]
    pub fn usual(&self, speed: f32) -> f32 {
        let one = 0.5 * (self.pushes[2] - self.pushes[0]);
        one * self.takes.map_or(1.0, |t| (t * self.rate(speed)).min(1.0))
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod kintsugi_tests {
    use super::*;

    #[test]
    fn wing_folds_whip_nonlinearly_from_stiff_shoulder() {
        let folds = [0.105, 0.21, 0.31, 0.405];
        let f = MANTA.folds(folds, 0.0, 1.0);
        // Inner shoulder fold should bend less than outer wingtip fold.
        assert!(f[3][0] > f[0][0], "outer {} <= inner {}", f[3][0], f[0][0]);
        // Tip twist lag is finite and smooth across the cycle.
        for i in 0..100 {
            let g = MANTA.folds(folds, i as f32 / 100.0, 1.0);
            assert!(g.iter().flatten().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn oar_at_with_speed_scales_power_over_recovery() {
        let slow_pow = SEA_LION.at_with_speed(0.75, SEA_LION.speeds[0]);
        let fast_pow = SEA_LION.at_with_speed(0.75, SEA_LION.speeds[1]);
        assert!(fast_pow.length() > slow_pow.length(), "fast {fast_pow:?} slow {slow_pow:?}");
        // Rest endpoints remain strictly closed at any speed.
        assert_eq!(
            SEA_LION.at_with_speed(0.0, SEA_LION.speeds[1]),
            SEA_LION.at_with_speed(1.0, SEA_LION.speeds[1])
        );
    }

    #[test]
    fn guards_degenerate_dt_scale_and_phase_across_all_fin_presets() {
        for dt in [0.0, -1.0, f32::NAN, f32::INFINITY, 0.25] {
            for scale in [0.0, -1.0, f32::NAN, 1e-8, 1.0] {
                for wing in [&MANTA, &BAT_RAY] {
                    let rate = wing.rate(1.2 * scale);
                    assert!(rate.is_finite() && rate > 0.0);
                    let folds = wing.folds([0.1, 0.25, 0.42], dt, scale);
                    assert!(folds.iter().flatten().all(|v| v.is_finite()));
                    let mut ride = Ride::default();
                    ride.step(dt, wing.push(dt), wing.usual(), 0.2 * scale, rate);
                    assert!(ride.surge().is_finite() && ride.up().is_finite() && ride.nod().is_finite());
                }
                assert!(STINGRAY.waves(scale).is_finite());
                assert!(STINGRAY.rate(scale).is_finite());
                assert!(STINGRAY.high(dt, dt, scale).is_finite());
                for oar in [&GREEN_TURTLE, &SEA_LION] {
                    assert!(oar.rate(scale).is_finite());
                    assert!(oar.glide(scale).is_finite());
                    assert!(oar.at_with_speed(dt, scale).is_finite());
                    assert!(oar.push(dt).is_finite());
                    assert!(oar.usual(scale).is_finite());
                }
            }
        }
    }
}
