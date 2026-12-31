// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Going on four legs: how long a stride is, how long a foot stands, and how
//! the body leads into a turn, a start and a stop.
//!
//! All lengths are in hip heights and all speeds in `sqrt(g * hip)`, so one
//! line of numbers holds for a kind at any size. The numbers come from
//! animals that were measured; where nobody has, the constant says so.
//! Sources and guesses: `docs/design/instinct-animals.md`.

/// How a kind goes. Each kind has its own, and no two share a number by
/// reference: change one and the others stay as they are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Way {
    /// Length of a stride: at no speed, and more for each unit of speed. Two
    /// lines, and the shorter holds: the second is a gallop at its top, which
    /// takes quicker strides instead of longer ones.
    pub stride: [[f32; 2]; 2],
    /// Part of the stride a foot stands: at speed 1, and less for each time
    /// the speed grows by `e`. Two lines, and the longer holds.
    pub stands: [[f32; 2]; 2],
    /// How far the trunk bends into a turn as tight as its own length, in
    /// radians.
    pub bends: f32,
    /// How far the body tips when it speeds up by one `g`, in radians: back on
    /// its haunches at a start, down in front when it brakes.
    pub squats: f32,
}

/// Dogs of 28 kg, 0.4 to 10 m/s (Maes and others 2008).
pub const DOG: Way = Way {
    stride: [[0.80, 1.19], [0.80, 1.19]],
    stands: [[0.464, 0.210], [0.398, 0.126]],
    bends: 0.55,
    squats: 0.42,
};

/// Lion, tiger, cougar, lynx, leopard and cheetah at a walk (Day and Jayne
/// 2007): long strides for their bent legs. Faster than a trot a cat goes like
/// a dog here, only longer; that is a guess, but the cheetah too takes longer
/// strides than a greyhound (Hudson and others 2012). Its back gives more than
/// a dog's.
pub const CAT: Way = Way {
    stride: [[0.91, 2.27], [1.76, 1.19]],
    stands: [[0.456, 0.179], [0.398, 0.126]],
    bends: 0.75,
    squats: 0.50,
};

/// Trot after horses of 86 to 714 kg (Bullimore and Burn 2006) and Heglund and
/// Taylor's rule, gallop after racehorses at 9 to 17 m/s (Witte and others
/// 2006).
pub const HORSE: Way = Way {
    stride: [[0.80, 1.20], [1.23, 0.90]],
    stands: [[0.440, 0.220], [0.398, 0.126]],
    bends: 0.28,
    squats: 0.26,
};

/// Between the dog and the horse: nobody we found has measured a deer.
pub const DEER: Way = Way {
    stride: [[0.80, 1.19], [1.05, 1.05]],
    stands: [[0.450, 0.210], [0.398, 0.126]],
    bends: 0.42,
    squats: 0.36,
};

/// Its trot-like speeds after Heglund and Taylor's rule for its weight.
/// It stands longer on its broad feet; how much is a guess.
pub const BEAR: Way = Way {
    stride: [[0.85, 1.35], [1.20, 1.10]],
    stands: [[0.500, 0.210], [0.398, 0.126]],
    bends: 0.45,
    squats: 0.30,
};

/// Low and crouched: long strides for its legs, by Heglund and Taylor's rule
/// for its weight.
pub const RACCOON: Way = Way {
    stride: [[0.95, 1.65], [0.95, 1.65]],
    stands: [[0.500, 0.210], [0.398, 0.126]],
    bends: 0.70,
    squats: 0.35,
};

/// The same rule; at a gallop 7 to 9 strides a second.
pub const MOUSE: Way = Way {
    stride: [[1.30, 2.25], [1.30, 2.25]],
    stands: [[0.500, 0.210], [0.398, 0.126]],
    bends: 0.80,
    squats: 0.30,
};

/// The same rule for 1.4 kg. It hops on its hind feet, and at full speed one
/// bound is two metres and more. How long a foot stands is a guess, and so is
/// how far it bends and tips: a hare throws its body about before its feet
/// follow.
pub const HARE: Way = Way {
    stride: [[0.70, 1.60], [0.70, 1.60]],
    stands: [[0.400, 0.250], [0.300, 0.060]],
    bends: 0.75,
    squats: 0.40,
};

/// The same rule for 0.23 kg; the rest is a guess after the hare.
pub const SQUIRREL: Way = Way {
    stride: [[0.90, 1.95], [0.90, 1.95]],
    stands: [[0.420, 0.250], [0.300, 0.060]],
    bends: 0.80,
    squats: 0.35,
};

/// The strides our dromedary has had from the start; its pace lets go of the
/// ground early.
pub const CAMEL: Way = Way {
    stride: [[0.70, 1.18], [1.30, 0.90]],
    stands: [[0.400, 0.230], [0.398, 0.126]],
    bends: 0.24,
    squats: 0.22,
};

/// After 32 filmed hippos (Hutchinson and Pringle 2024): 1.2 strides a second
/// when a foot stands for 0.65 of the stride, 2.2 at 0.42. Nobody has measured
/// how fast they went then; that is taken from how long the feet stand.
pub const HIPPO: Way = Way {
    stride: [[0.88, 0.91], [0.88, 0.91]],
    stands: [[0.500, 0.210], [0.398, 0.126]],
    bends: 0.25,
    squats: 0.18,
};

/// After crocodiles at their fastest strides (Hutchinson and others 2019): at
/// 1.3 times `sqrt(g * leg)` a foot stands for 0.42 of the stride and they take
/// 0.45 strides in `sqrt(leg / g)`. That the bent leg holds the hip at 0.7 of
/// its length, the slow walk and the back are guesses. Its fast strides are
/// a third shorter than theirs, for ours has no longer reach.
pub const CROCODILE: Way = Way {
    stride: [[0.90, 2.05], [1.95, 0.46]],
    stands: [[0.474, 0.119], [0.398, 0.100]],
    bends: 0.45,
    squats: 0.18,
};

/// The same study's alligators and caimans trot and never gallop: at 1.8 times
/// `sqrt(g * leg)` a foot still stands for 0.49 of the stride. Its strides too are cut to its reach.
pub const ALLIGATOR: Way = Way {
    stride: [[0.90, 2.05], [1.50, 0.42]],
    stands: [[0.557, 0.086], [0.440, 0.080]],
    bends: 0.40,
    squats: 0.18,
};

/// African elephants from a walk to their fastest (Hutchinson and others 2006). A
/// foot stands long, and they never leave the ground.
pub const ELEPHANT: Way = Way {
    stride: [[0.80, 1.60], [1.23, 0.73]],
    stands: [[0.530, 0.139], [0.530, 0.139]],
    bends: 0.16,
    squats: 0.12,
};

/// Heglund and Taylor's rule for 600 kg; a heavy trunk that hardly bends and a
/// slow start are guesses.
pub const OX: Way = Way {
    stride: [[0.80, 1.25], [1.23, 0.95]],
    stands: [[0.460, 0.220], [0.398, 0.126]],
    bends: 0.26,
    squats: 0.24,
};

/// Giraffes filmed at a walk (Basu and others 2019): a foot stands for 0.70 of
/// the stride at 1 m/s, and each m/s more makes the stride 1.2 m longer. And
/// galloping, from a drone (Basu and others 2019): 1.43 m and 0.55 m more for
/// each m/s, a foot standing for 0.39 at 5 m/s. The length of the slowest
/// stride, the back and the start are guesses.
pub const GIRAFFE: Way = Way {
    stride: [[0.34, 2.75], [0.77, 1.26]],
    stands: [[0.415, 0.194], [0.398, 0.126]],
    bends: 0.20,
    squats: 0.16,
};

/// The same rule for 200 kg: long strides for its short legs. How far a stiff,
/// round trunk bends is a guess.
pub const PIG: Way = Way {
    stride: [[0.90, 1.50], [1.25, 1.35]],
    stands: [[0.460, 0.210], [0.398, 0.126]],
    bends: 0.30,
    squats: 0.24,
};

/// Below this speed it takes shorter strides, not slower ones.
const CREEP: f32 = 0.16;

#[inline]
fn safe_speed(speed: f32) -> f32 {
    if speed.is_finite() {
        speed.max(0.0)
    } else {
        0.0
    }
}

impl Way {
    /// Length of a stride at this speed.
    #[must_use]
    pub fn stride(&self, speed: f32) -> f32 {
        let s = safe_speed(speed);
        let at = |v: f32| {
            let [a, b] = self.stride.map(|[still, more]| still + more * v);
            a.min(b)
        };
        at(s.max(CREEP)) * (s / CREEP).clamp(0.05, 1.0)
    }

    /// The part of a stride a foot stands on the ground at this speed.
    #[must_use]
    pub fn stands(&self, speed: f32) -> f32 {
        let s = safe_speed(speed);
        let [a, b] = self
            .stands
            .map(|[one, less]| one - less * s.max(0.01).ln());
        a.max(b).clamp(0.12, 0.78)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Speed in m/s of an animal with hips this high, in its own units.
    fn own(v: f32, hip: f32) -> f32 {
        v / (9.81 * hip).sqrt()
    }

    #[test]
    fn a_dog_goes_as_measured() {
        for (v, stride, stands) in [
            (0.8, 0.73, 0.70),
            (2.0, 1.08, 0.51),
            (3.2, 1.44, 0.41),
            (7.0, 2.57, 0.24),
        ] {
            let u = own(v, 0.61);
            assert!(
                (DOG.stride(u) * 0.61 - stride).abs() < 0.05,
                "{v} m/s: {}",
                DOG.stride(u) * 0.61
            );
            assert!(
                (DOG.stands(u) - stands).abs() < 0.03,
                "{v} m/s: {}",
                DOG.stands(u)
            );
            // A leg swings in the same time at every speed.
            let swing = DOG.stride(u) * 0.61 / v * (1.0 - DOG.stands(u));
            assert!((0.23..0.31).contains(&swing), "{v} m/s: {swing} s");
        }
    }

    #[test]
    fn a_horse_goes_as_measured() {
        // Trot, then two gallops: strides a second, and how long a foot stands.
        for (v, beats, stands) in [(4.4, 1.48, 0.40), (9.0, 2.02, 0.28), (17.0, 2.41, 0.20)] {
            let u = own(v, 1.26);
            let ours = v / (HORSE.stride(u) * 1.26);
            assert!(
                (ours / beats - 1.0).abs() < 0.09,
                "{v} m/s: {ours} a second"
            );
            assert!(
                (HORSE.stands(u) - stands).abs() < 0.03,
                "{v} m/s: {}",
                HORSE.stands(u)
            );
        }
    }

    /// Preferred trot: 1.09 M^0.222 m/s at 3.35 M^-0.130 strides a second.
    #[test]
    fn small_ones_go_quicker() {
        for (way, mass, hip) in [
            (MOUSE, 0.0224f32, 0.0245),
            (RACCOON, 7.27, 0.195),
            (DOG, 44.7, 0.65),
            (BEAR, 212.4, 0.73),
            (HORSE, 538.5, 1.26),
            (OX, 600.0, 1.25),
            (PIG, 200.0, 0.62),
        ] {
            let (v, beats) = (1.09 * mass.powf(0.222), 3.35 * mass.powf(-0.130));
            let ours = v / (way.stride(own(v, hip)) * hip);
            assert!(
                (ours / beats - 1.0).abs() < 0.15,
                "{mass} kg: {ours}, measured {beats}"
            );
        }
    }

    /// Stride in hip heights and how long a foot stands, at a walk.
    #[test]
    fn cats_walk_as_filmed() {
        for (name, u, stride, stands) in [
            ("lion", 0.316f32, 1.65, 0.66),
            ("tiger", 0.300, 1.65, 0.665),
            ("cougar", 0.332, 1.64, 0.665),
            ("lynx", 0.400, 1.67, 0.675),
            ("cheetah", 0.400, 1.80, 0.645),
        ] {
            let (s, d) = (CAT.stride(u), CAT.stands(u));
            assert!((s / stride - 1.0).abs() < 0.10, "{name} {s}, filmed {stride}");
            assert!((d - stands).abs() < 0.06, "{name} {d}, filmed {stands}");
        }
    }

    /// Their curves: a stride of 2.0 u^0.35, a foot stands 0.53 - 0.32 log u.
    #[test]
    fn an_elephant_goes_as_measured() {
        for u in [0.2f32, 0.3, 0.5, 0.8, 1.1, 1.5] {
            let (s, d) = (ELEPHANT.stride(u), ELEPHANT.stands(u));
            assert!((s / (2.0 * u.powf(0.35)) - 1.0).abs() < 0.07, "at {u}: {s}");
            assert!((d - (0.53 - 0.32 * u.log10())).abs() < 0.02, "at {u}: {d}");
        }
    }

    #[test]
    fn guards_degenerate_speeds_and_non_finite_inputs() {
        let ways = [
            DOG, CAT, HORSE, DEER, BEAR, RACCOON, MOUSE, HARE, SQUIRREL, CAMEL, HIPPO, CROCODILE,
            ALLIGATOR, ELEPHANT, OX, GIRAFFE, PIG,
        ];
        for way in ways {
            for speed in [
                0.0f32,
                -1.0,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                1e-8,
                0.25,
                1.0,
                5.0,
            ] {
                let s = way.stride(speed);
                let d = way.stands(speed);
                assert!(s.is_finite() && s >= 0.0, "stride({speed})={s}");
                assert!(d.is_finite() && (0.12..=0.78).contains(&d), "stands({speed})={d}");
            }
        }
    }
}
