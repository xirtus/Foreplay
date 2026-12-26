// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! How a dog or a cat sits down on its haunches.
//!
//! Its forefeet stay where they are. The hind feet step up behind them, the
//! rump goes down to the ground, and the heels come down flat.
//!
//! Measured by us on side-on photos of a sitting house cat and a red fox
//! (iNaturalist 101713268 and 66876821), in heights of the shoulder: the hind
//! toes 0.13 to 0.23 behind the front ones, the rump's end 0.85 to 0.95 behind
//! them, the back from the withers to the loin 25 to 27 degrees up, the
//! pelvis close to upright.
//!
//! Known: the knee folds much further than in any step (Labradors, X-ray film:
//! the kneecap turns by 92 degrees in a sit, 51 in a trot, 33 in a walk; Moore
//! and others 2016, 10.1186/s12917-016-0889-z), and it all goes in one
//! movement, without phases (beagles; Yoshikawa and others 2023,
//! 10.1016/j.rvsc.2023.104944).
//!
//! Guessed: the seconds, near those a greyhound takes from its belly to its
//! feet (1.14 s, see [`rest`](super::rest)), and that they go with the root of
//! size.

/// The way one kind sits.
#[derive(Debug, PartialEq)]
pub struct Sits {
    /// How far the hind toes stay behind the front ones at least, in heights of the hips.
    pub toes: f32,
    /// How far the chest and the pelvis bend away from the loin, in radians.
    /// How far the loin comes up follows: until the rump is on the ground.
    pub rounds: [f32; 2],
    /// How far the shoulders come down and ahead over the forefeet, in heights of
    /// the hips.
    pub lets: [f32; 2],
    /// Seconds for one with hips 0.62 m high.
    pub time: f32,
}

pub const CAT: Sits = Sits { toes: 0.20, rounds: [0.50, 0.62], lets: [0.0, 0.10], time: 1.0 };
pub const DOG: Sits = Sits { toes: 0.11, rounds: [0.48, 0.36], lets: [0.06, 0.03], time: 1.0 };

/// How far one animal sits. It may change its mind on the way.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sit {
    /// 0 on its feet, 1 on its haunches.
    pub part: f32,
    /// Where that is on its way to: a body has weight.
    follows: f32,
}

impl Sit {
    /// One that has been sitting for a while.
    pub fn settled() -> Self {
        Self { part: 1.0, follows: 1.0 }
    }

    /// `to` is how far down it may go by now; `hip` in metres.
    pub fn step(&mut self, dt: f32, by: &Sits, to: f32, hip: f32, hurry: f32) {
        // Nine tenths of the way in that time. Up it waits for its forefeet to step ahead.
        let quick = 3.9 / by.time * if to < self.part { 0.60 } else { 1.0 } * (0.62 / hip).sqrt() * (1.0 + 1.5 * hurry);
        // Both exactly, however long the step.
        let gone = (-quick * dt).exp();
        let (a, b) = (self.follows - to, self.part - to);
        self.follows = to + a * gone;
        self.part = to + (b + quick * dt * a) * gone;
        if (self.part - to).abs().max((self.follows - to).abs()) < 5e-4 && (to == 0.0 || to == 1.0) {
            (self.part, self.follows) = (to, to);
        }
    }
}

/// How often a cat's tongue goes over its fur, a second (1.4 ± 0.6; high-speed film,
/// Noel and Hu 2018, 10.1073/pnas.1809544115).
pub const LICKS: f32 = 1.4;

/// A cat that washes its face: it licks a forepaw, wipes it over ear, eye and cheek
/// a few times, and licks it again. The order is what cats do; how many licks and
/// wipes there are, and how long one wipe takes, is a guess.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wash {
    /// How far the paw is up.
    pub up: Sit,
    clock: f32,
}

/// Where the paw is in it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wipes {
    /// 0 at the tongue, 1 at the face.
    pub face: f32,
    /// 0 behind the ear, 1 at the nose.
    pub along: f32,
    /// How far the paw is off the face, on its way back to the ear.
    pub off: f32,
    /// The head goes down and up with each lick, -1 to 1.
    pub nods: f32,
}

const TIMES: [f32; 3] = [4.0, 3.0, 0.9];

impl Wash {
    /// `up`: whether it washes. `quick`: how much faster than a house cat it is, by size.
    pub fn step(&mut self, dt: f32, washes: bool, quick: f32) {
        let by = Sits { time: 0.7, ..CAT };
        self.up.step(dt, &by, if washes { 1.0 } else { 0.0 }, 0.62 / (quick * quick), 0.0);
        self.clock = if self.up.part == 0.0 { 0.0 } else { self.clock + dt * quick };
    }

    pub fn now(&self) -> Wipes {
        let [licks, wipes, one] = TIMES;
        let (wets, all) = (licks / LICKS, licks / LICKS + wipes * one);
        let t = self.clock % all;
        let soft = |x: f32| {
            let x = x.clamp(0.0, 1.0);
            x * x * (3.0 - 2.0 * x)
        };
        // From the tongue to the ear, and back at the end of the last wipe.
        let face = soft((t - wets + 0.35) / 0.55) * (1.0 - soft((t - all + 0.29) / 0.29));
        // Forward slowly, on the skin; back quickly, off it.
        let s = ((t - wets) / one).max(0.0).fract();
        let goes = t > wets;
        let along = if !goes { 0.0 } else if s < 0.68 { soft(s / 0.68) } else { 1.0 - soft((s - 0.68) / 0.32) };
        let last = t > all - one && s > 0.68;
        let off = if goes && s > 0.68 { (std::f32::consts::PI * (s - 0.68) / 0.32).sin().powi(2) } else { 0.0 };
        let nods = (1.0 - face) * (std::f32::consts::TAU * LICKS * t).sin();
        Wipes { face, along: if last { 1.0 } else { along }, off: if last { 0.0 } else { off }, nods }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_sits_down_in_its_time_and_the_same_at_any_rate() {
        let at = |dt: f32| {
            let mut s = Sit::default();
            for _ in 0..(1.0 / dt).round() as usize {
                s.step(dt, &CAT, 1.0, 0.62, 0.0);
            }
            s.part
        };
        assert!((0.88..0.92).contains(&at(0.005)), "{}", at(0.005));
        assert!((at(0.005) - at(0.05)).abs() < 1e-3);
        let mut s = Sit::settled();
        // (Up is slower: it waits for its forefeet.)
        for _ in 0..500 {
            let was = s.part;
            s.step(0.01, &DOG, 0.0, 0.62, 0.0);
            assert!(s.part <= was);
        }
        assert!(s.part == 0.0);
    }
}
