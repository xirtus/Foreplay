// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What people on skis do while they stand about: they rest their hands on their poles, change over from one way
//! to another, look at whoever talks, nod, and point down the hill.
//!
//! Where the hands are, and how one of them swings out to point, is read off a clip of two skiers who talk on a
//! piste: a skeleton was fitted to every third picture (ten a second), and hands were measured from the shoulders in
//! lengths of the trunk, 0.50 m. How far a hand is ahead of the body is a guess, except in the way seen from the
//! side. On film two of the hands lie on top of poles that stand higher than ours; here they are as high as the
//! pole allows.
//!
//! How much they look at each other is measured by others: 75% of the time while they listen and 41% while they
//! talk (Argyle and Ingham 1972). How long somebody keeps a way to stand, 4 to 11 s, is a guess: the clip shows
//! two changes in four seconds, and then it is cut.

use crate::Vec3;

/// Somebody who has nowhere to go just now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Waits {
    /// Whom or what they look at.
    pub looks: Vec3,
    /// It is their turn to talk.
    pub talks: bool,
}

/// One way to stand: hands from their shoulders (out, up, ahead; metres on somebody of 1.75 m), whether each one's
/// pole stands in the snow, and how much further the trunk is folded.
#[derive(Clone, Copy, Debug)]
struct Way {
    hands: [[f32; 3]; 2],
    set: [bool; 2],
    folds: f32,
}

const WAYS: [Way; 5] = [
    // One hand well out on its pole, the other by the hip.
    Way { hands: [[0.36, -0.33, 0.14], [0.14, -0.40, 0.14]], set: [true; 2], folds: 0.0 },
    // Both wide apart.
    Way { hands: [[0.33, -0.22, 0.18], [0.36, -0.22, 0.18]], set: [true; 2], folds: 0.0 },
    // Bent over one pole, with the hand on its top before the chest.
    Way { hands: [[-0.16, -0.24, 0.32], [0.16, -0.40, 0.14]], set: [true; 2], folds: 0.16 },
    // Both before the belly, off the picture from the side.
    Way { hands: [[0.05, -0.28, 0.29], [0.07, -0.28, 0.27]], set: [true; 2], folds: 0.06 },
    // One arm hangs, the other one is free to point.
    Way { hands: [[0.30, -0.30, 0.20], [0.09, -0.46, 0.08]], set: [false, true], folds: 0.0 },
];

/// The hand that points: out and up, ten a second. It goes up past the shoulder, sweeps out along the slope, and
/// stays there half open.
const POINTS: [[f32; 2]; 18] = [
    [0.05, -0.55], [0.18, -0.51], [0.31, -0.35], [0.35, -0.12], [0.28, 0.06], [0.22, 0.14], [0.26, 0.14], [0.34, 0.07], [0.39, -0.01],
    [0.40, -0.04], [0.41, -0.06], [0.42, -0.11], [0.43, -0.16], [0.45, -0.21], [0.41, -0.24], [0.35, -0.25], [0.31, -0.26], [0.30, -0.28],
];

/// What they are at right now.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stance {
    /// Hands as in [`Way`], the left one first.
    pub hands: [Vec3; 2],
    pub set: [bool; 2],
    pub folds: f32,
    /// How far the hips have gone over one foot, to the left, metres.
    pub shift: f32,
    /// Their eyes are on whom they are with; else they look out over the hill.
    pub meets: bool,
    /// The head goes down by this much, radians.
    pub nod: f32,
}

/// Keeps somebody busy who stands about.
#[derive(Clone, Debug)]
pub struct Lounge {
    seed: u32,
    way: usize,
    other: bool,
    /// Seconds in this way to stand, and until the next one.
    at: [f32; 2],
    gaze: [f32; 2],
    meets: bool,
    nods: f32,
    shift: f32,
    to: f32,
}

impl Lounge {
    #[must_use]
    pub fn new(seed: u32) -> Self {
        let mut l = Self { seed: seed.wrapping_mul(2_654_435_761) | 1, way: 0, other: false, at: [0.0; 2], gaze: [0.0; 2], meets: true, nods: 9.0, shift: 0.0, to: 0.0 };
        l.way = (l.dice() * 4.0) as usize;
        l.other = l.dice() < 0.5;
        l.at[1] = 2.0 + 6.0 * l.dice();
        l
    }

    fn dice(&mut self) -> f32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        (self.seed >> 8) as f32 / 16_777_216.0
    }

    pub fn step(&mut self, dt: f32, talks: bool) -> Stance {
        self.at[0] += dt;
        // Whoever has the word points before long; whoever has lost it lets the arm sink.
        let points = self.way == 4;
        if talks && !points {
            self.at[1] = self.at[1].min(self.at[0] + 1.5);
        }
        if points && !talks {
            self.at[1] = self.at[1].min(2.2);
        }
        if self.at[0] > self.at[1] {
            let was = self.way;
            self.way = if talks && !points { 4 } else { (was + 1 + (self.dice() * 3.0) as usize) % 4 };
            if self.way != 4 {
                self.other = self.dice() < 0.5;
            }
            self.at = [0.0, if self.way == 4 { 2.4 + 1.6 * self.dice() } else { 4.0 + 7.0 * self.dice() }];
            // Their weight goes over to a foot with it.
            self.to = (self.dice() * 2.0 - 1.0) * 0.035;
        }
        self.gaze[0] += dt;
        if self.gaze[0] > self.gaze[1] {
            let share = if talks { 0.41 } else { 0.75 };
            self.meets = !self.meets;
            // Looks at somebody last about three seconds.
            let long = 3.0 * if self.meets { 1.0 } else { (1.0 - share) / share };
            self.gaze = [0.0, long * (0.6 + 0.8 * self.dice())];
            if self.meets && !talks && self.dice() < 0.5 {
                self.nods = -0.3;
            }
        }
        self.nods += dt;
        self.shift += (self.to - self.shift) * (1.0 - (-2.5 * dt).exp());

        let way = WAYS[self.way];
        let mut hands = way.hands.map(Vec3::from);
        if self.way == 4 {
            let k = (self.at[0] * 10.0).min(POINTS.len() as f32 - 1.0);
            let i = (k as usize).min(POINTS.len() - 2);
            let [a, b] = [POINTS[i], POINTS[i + 1]];
            let f = k - i as f32;
            hands[0] = Vec3::new(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, 0.05 + 0.03 * k.min(4.0));
        }
        let mut set = way.set;
        if self.other {
            hands.swap(0, 1);
            set.swap(0, 1);
        }
        hands[1].x = -hands[1].x;
        // Two nods, the second one smaller.
        let nod = if (0.0..0.9).contains(&self.nods) { 0.13 * (1.0 - self.nods / 0.9) * (self.nods / 0.45 * std::f32::consts::PI).sin().abs() } else { 0.0 };
        Stance { hands, set, folds: way.folds, shift: self.shift, meets: self.meets, nod }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn they_look_as_much_as_measured_and_point_when_they_talk() {
        for (talks, share) in [(false, 0.75), (true, 0.41)] {
            let (mut met, mut pointed, n) = (0, 0, 60 * 1200);
            let mut l = Lounge::new(7);
            for _ in 0..n {
                let s = l.step(1.0 / 60.0, talks);
                met += usize::from(s.meets);
                pointed += usize::from(s.set.contains(&false));
                assert!(s.hands.iter().all(|h| h.length() < 0.57));
            }
            let is = met as f32 / n as f32;
            assert!((is - share).abs() < 0.05, "{is} for {share}");
            assert_eq!(pointed > 0, talks);
        }
    }
}
