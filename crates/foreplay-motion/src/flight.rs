// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What somebody on skis does between a cliff and the snow under it.
//!
//! Two of them. The first is read frame by frame, 12.5 a second, off one filmed drop of 1.4 s (a freeride contest, seen from the side
//! and below): they crouch, spring up with both arms flung wide, fold over their knees, stay there with one
//! arm high before them and the other by the knee, one leg ahead and one trailing, then both arms go wide
//! again and the legs reach for the snow. Angles and places in the picture are read by eye, so within 10
//! degrees and 5 cm; how far a hand is towards the camera or away from it is a guess.

use bevy_math::Vec3;

/// Where they are in a flight.
#[derive(Clone, Copy, Debug, Default)]
pub struct Flight {
    /// 0 where they leave the snow, 1 where they are back on it; a little below 0 when they spring.
    pub at: f32,
    /// How much of all this there is time for, 0 to 1.
    pub big: f32,
    /// The arm that goes up: 1 the left one, -1 the right one.
    pub high: f32,
    /// 0 they fold over their knees, as at speed; 1 they stay long, arms over their head, as off a shelf
    /// they had hardly any speed for.
    pub tall: f32,
}

/// One moment: the hand that goes high and the other one, from their shoulders (out to its side, up, ahead;
/// metres on somebody of 1.78 m), how far the trunk is folded forward (radians), and how far the feet are
/// apart, one ahead and one behind (0 to 1).
#[derive(Clone, Copy, Debug)]
pub struct Moment {
    pub hands: [Vec3; 2],
    pub fold: f32,
    pub split: f32,
}

const fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

const FILM: [(f32, Moment); 10] = [
    (-0.10, Moment { hands: [v(0.50, -0.06, 0.08), v(0.48, -0.16, 0.06)], fold: 0.20, split: 0.0 }),
    (0.06, Moment { hands: [v(0.46, -0.16, 0.04), v(0.22, -0.44, 0.20)], fold: 0.62, split: 0.05 }),
    (0.18, Moment { hands: [v(0.34, -0.22, 0.12), v(0.26, -0.34, 0.16)], fold: 0.88, split: 0.20 }),
    (0.30, Moment { hands: [v(0.24, 0.06, 0.46), v(0.34, -0.36, 0.02)], fold: 0.85, split: 0.45 }),
    (0.42, Moment { hands: [v(0.22, 0.36, 0.34), v(0.26, -0.46, 0.08)], fold: 0.60, split: 0.90 }),
    (0.54, Moment { hands: [v(0.20, 0.42, 0.26), v(0.18, -0.46, 0.20)], fold: 0.50, split: 1.0 }),
    (0.66, Moment { hands: [v(0.24, 0.12, 0.44), v(0.20, -0.44, 0.18)], fold: 0.58, split: 0.85 }),
    (0.77, Moment { hands: [v(0.36, -0.26, 0.34), v(0.44, -0.08, 0.10)], fold: 0.66, split: 0.50 }),
    (0.89, Moment { hands: [v(0.48, -0.16, 0.20), v(0.48, 0.02, 0.18)], fold: 0.56, split: 0.18 }),
    (1.00, Moment { hands: [v(0.50, -0.20, 0.14), v(0.48, -0.08, 0.12)], fold: 0.44, split: 0.05 }),
];

/// Slowly off a shelf into deep snow, 0.65 s of air, 60 pictures a second from behind: both arms swing up from
/// the hips and stand highest a third of the way down, one hand over the helmet's height on each side, the body
/// long all the time; then one arm stays out, the other hand comes to its shoulder, and both sink before the
/// snow. Out and up are measured from the middle of
/// the shoulder in the picture, about 7 cm over the joint of a raised arm (a guess); ahead cannot be seen from there and is a guess.
const LONG: [(f32, Moment); 10] = [
    (-0.20, Moment { hands: [v(0.25, -0.24, 0.10), v(0.24, -0.26, 0.10)], fold: 0.16, split: 0.0 }),
    (-0.05, Moment { hands: [v(0.34, -0.08, 0.10), v(0.33, -0.10, 0.10)], fold: 0.04, split: 0.0 }),
    (0.05, Moment { hands: [v(0.38, 0.06, 0.08), v(0.38, 0.05, 0.08)], fold: 0.0, split: 0.0 }),
    (0.16, Moment { hands: [v(0.36, 0.29, 0.08), v(0.36, 0.28, 0.08)], fold: 0.0, split: 0.0 }),
    (0.30, Moment { hands: [v(0.33, 0.39, 0.10), v(0.32, 0.38, 0.10)], fold: 0.02, split: 0.03 }),
    (0.47, Moment { hands: [v(0.35, 0.29, 0.14), v(0.28, 0.28, 0.14)], fold: 0.06, split: 0.05 }),
    (0.60, Moment { hands: [v(0.42, 0.10, 0.16), v(0.22, 0.12, 0.20)], fold: 0.08, split: 0.05 }),
    (0.76, Moment { hands: [v(0.46, 0.0, 0.18), v(0.20, -0.02, 0.24)], fold: 0.10, split: 0.04 }),
    (0.90, Moment { hands: [v(0.45, -0.10, 0.20), v(0.20, -0.12, 0.28)], fold: 0.14, split: 0.02 }),
    (1.00, Moment { hands: [v(0.41, -0.20, 0.24), v(0.20, -0.22, 0.30)], fold: 0.20, split: 0.0 }),
];

impl Flight {
    #[must_use]
    pub fn moment(&self) -> Moment {
        let (a, b, t) = (self.of(&FILM), self.of(&LONG), self.tall.clamp(0.0, 1.0));
        Moment {
            hands: [a.hands[0].lerp(b.hands[0], t), a.hands[1].lerp(b.hands[1], t)],
            fold: a.fold + (b.fold - a.fold) * t,
            split: a.split + (b.split - a.split) * t,
        }
    }

    fn of(&self, film: &[(f32, Moment)]) -> Moment {
        let i = film.partition_point(|k| k.0 <= self.at).clamp(1, film.len() - 1);
        let ((a, p), (b, q)) = (film[i - 1], film[i]);
        let t = ((self.at - a) / (b - a)).clamp(0.0, 1.0);
        Moment {
            hands: [p.hands[0].lerp(q.hands[0], t), p.hands[1].lerp(q.hands[1], t)],
            fold: p.fold + (q.fold - p.fold) * t,
            split: p.split + (q.split - p.split) * t,
        }
    }
}
