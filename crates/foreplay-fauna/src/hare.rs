//! The snowshoe hare: a kilogram and a half on feet as long as its head and a
//! half. Brown in summer, white in winter, and in patches between.
//!
//! Every place here is in millimetres of the living animal, coat and all, read
//! off side views whose scale the head gives (`tools/marks/hare.json`).

use crate::paws::{On, Paw, Row, Sheet, Skull};
use crate::plan::{Gait, Plan, bone::*};
use crate::wild_coat::Wild;
use On::{Fore, Hind, Mid, Side};
use bevy_math::Vec3;
use foreplay_eyes::AnimalEye;

/// Drawn at four times its size: the length of one millimetre.
pub(crate) const MM: f32 = 0.004;

const fn at([x, y, z]: [f32; 3]) -> [f32; 3] {
    [x * MM, y * MM, z * MM]
}

const fn row(on: On, a: [f32; 3], b: [f32; 3], ra: f32, rb: f32, wide: f32, soft: f32) -> Row {
    (on, at(a), at(b), ra * MM, rb * MM, wide, soft * MM)
}

#[rustfmt::skip]
const FLESH: &[Row] = &[
    // The trunk: a small chest that hangs between the shoulders, and a loin
    // that rises behind it to the highest point of the back.
    row(Mid(CHEST), [0.0, 116.0, 56.0], [0.0, 112.0, -4.0], 40.0, 47.0, 0.84, 14.0),
    row(Mid(CHEST), [0.0, 104.0, 74.0], [0.0, 88.0, 28.0], 30.0, 32.0, 0.95, 14.0),
    row(Mid(CHEST), [0.0, 136.0, 40.0], [0.0, 143.0, 0.0], 25.0, 26.0, 1.05, 16.0),
    row(Mid(LOIN), [0.0, 112.0, -4.0], [0.0, 110.0, -82.0], 48.0, 58.0, 0.90, 10.0),
    row(Mid(LOIN), [0.0, 143.0, 0.0], [0.0, 146.0, -78.0], 26.0, 28.0, 1.20, 16.0),
    row(Mid(PELVIS), [0.0, 113.0, -82.0], [0.0, 84.0, -132.0], 55.0, 48.0, 0.96, 10.0),
    row(Mid(PELVIS), [0.0, 134.0, -96.0], [0.0, 78.0, -152.0], 33.0, 28.0, 1.15, 16.0),
    // A puff, carried up against the rump.
    row(Mid(TAIL), [0.0, 86.0, -170.0], [0.0, 92.0, -190.0], 12.0, 13.0, 1.00, 6.0),
    // A short neck that comes up out of the breast.
    row(Mid(CHEST), [0.0, 118.0, 48.0], [0.0, 130.0, 62.0], 36.0, 30.0, 0.88, 14.0),
    row(Mid(NECK), [0.0, 128.0, 58.0], [0.0, 142.0, 69.0], 30.0, 25.0, 0.92, 10.0),
    row(Mid(NAPE), [0.0, 142.0, 69.0], [0.0, 156.0, 79.0], 25.0, 18.0, 1.00, 8.0),
    // Thin forelegs, folded under the breast.
    row(Fore(0), [15.0, 148.0, 44.0], [25.0, 112.0, 72.0], 24.0, 24.0, 0.60, 14.0),
    row(Fore(1), [25.0, 112.0, 72.0], [28.0, 80.0, 34.0], 23.0, 17.0, 0.76, 12.0),
    row(Fore(2), [28.0, 82.0, 33.0], [23.0, 26.0, 60.0], 14.0, 8.5, 0.90, 8.0),
    row(Fore(3), [23.0, 26.0, 60.0], [21.0, 11.0, 70.0], 8.2, 7.6, 1.10, 3.0),
    // The great thigh, and a shin nearly as long as the back.
    row(Hind(1), [27.0, 104.0, -112.0], [39.0, 84.0, -56.0], 50.0, 36.0, 0.56, 9.0),
    row(Hind(1), [27.0, 78.0, -130.0], [35.0, 56.0, -96.0], 37.0, 29.0, 0.66, 10.0),
    row(Hind(2), [38.0, 78.0, -56.0], [34.0, 40.0, -112.0], 28.0, 19.0, 0.72, 12.0),
    row(Hind(2), [34.0, 40.0, -112.0], [31.0, 21.0, -137.0], 19.0, 10.5, 0.90, 4.0),
];

/// The head, solved from fourteen photographs of living hares as one shape
/// with an error under a millimetre round the eye. A hare's skull is 78 mm
/// long; the coat adds two or three on the face and ten on the cheeks.
#[rustfmt::skip]
pub(crate) const SKULL: Skull = Skull {
    big: MM,
    tip: [4.0, 13.0],
    nose: [128.0 * MM, 150.0 * MM],
    lean: 0.34,
    rows: &[
    // The brain case, small and round, and the forehead that runs on from it.
    (Mid(HEAD), [0.0, -72.0, 29.0], [0.0, -50.0, 30.5], 17.5, 16.5, 1.12, 8.0),
    (Mid(HEAD), [0.0, -52.0, 34.0], [0.0, -27.0, 28.5], 13.0, 10.5, 1.32, 7.0),
    // The bridge of the nose, one bow from the ears to the tip.
    (Mid(HEAD), [0.0, -27.0, 28.5], [0.0, -5.5, 17.5], 9.5, 7.4, 1.20, 6.0),
    // The muzzle: deep, blunt and as wide as the cheeks begin.
    (Mid(HEAD), [0.0, -28.0, 12.0], [0.0, -7.0, 8.0], 13.8, 8.8, 1.00, 8.0),
    // Full lips on both sides of the cleft, where the whiskers grow.
    (Side(HEAD), [4.6, -3.5, 5.0], [7.2, -16.0, 5.5], 5.6, 7.4, 1.0, 4.0),
    // A small chin far behind them, and the deep jaw.
    (Mid(HEAD), [0.0, -9.0, -3.5], [0.0, -28.0, -4.5], 4.5, 10.0, 1.35, 5.0),
    (Side(HEAD), [6.0, -26.0, -1.0], [9.5, -58.0, 0.0], 10.0, 14.2, 1.0, 8.0),
    (Side(HEAD), [6.5, -36.0, 10.0], [11.0, -66.0, 12.0], 9.5, 14.5, 1.0, 8.0),
    // The rim of the orbit stands out like a shelf over the eye, and the
    // cheekbone under it.
    (Side(HEAD), [9.2, -30.0, 33.0], [13.5, -54.0, 37.5], 4.0, 5.5, 1.0, 6.0),
    (Side(HEAD), [8.6, -26.0, 15.0], [14.5, -54.0, 15.0], 5.0, 7.0, 1.0, 6.0),
    // The fur of the cheeks and the throat.
    (Side(HEAD), [12.6, -68.0, 8.0], [13.0, -82.0, 13.0], 14.2, 16.4, 1.0, 10.0),
    (Mid(HEAD), [0.0, -36.0, -1.0], [0.0, -64.0, 1.0], 13.0, 17.0, 1.20, 10.0),
    // The nose, with a fold of skin over each nostril.
    (Mid(HEAD), [0.0, -3.0, 13.5], [0.0, 0.5, 11.8], 4.6, 3.8, 1.45, 3.0),
    ],
};

/// The middle of the pupil on the skull, for the rings of the coat round it.
pub(crate) const PUPIL: Vec3 = Vec3::new(20.0, 28.0, -41.0);

impl Plan {
    /// A snowshoe hare. `white` is how much of the winter coat is through: 0
    /// brown, 1 white, and in between in patches, from the feet and the ears
    /// up to the back, as they moult.
    pub fn hare(seed: u64, white: f32) -> Self {
        let white = (white.clamp(0.0, 1.0) * 100.0) as u8;
        let mut hare = Self::pawed(
            seed,
            Sheet {
                name: "snowshoe hare",
                coat: Wild::Hare { white },
                sight: AnimalEye::Hare,
                spine: [
                    at([0.0, 152.0, -86.0]),
                    at([0.0, 150.0, -2.0]),
                    at([0.0, 132.0, 50.0]),
                    at([0.0, 148.0, 68.0]),
                    SKULL.at([0.0, -74.0, 32.0]),
                    SKULL.at([0.0, 4.0, 13.0]),
                ],
                rump: at([0.0, 104.0, -148.0]),
                ear: [
                    SKULL.at([11.0, -79.0, 38.0]),
                    SKULL.at([18.0, -113.0, 103.0]),
                ],
                ear_cup: [0.215, 2.85],
                tail: [at([0.0, 86.0, -164.0]), at([0.0, 94.0, -202.0])],
                fore: [
                    at([14.0, 154.0, 34.0]),
                    at([24.0, 114.0, 78.0]),
                    at([28.0, 82.0, 30.0]),
                    at([23.0, 25.0, 60.0]),
                    at([21.0, 9.0, 70.0]),
                    at([21.0, 0.0, 88.0]),
                ],
                hind: [
                    at([22.0, 112.0, -108.0]),
                    at([38.0, 90.0, -42.0]),
                    at([31.0, 17.0, -140.0]),
                    at([32.0, 9.0, -58.0]),
                    at([34.0, 0.0, -14.0]),
                ],
                sole: true,
                paws: [
                    Paw {
                        toes: 4,
                        wide: 26.0 * MM,
                        toe: 4.8 * MM,
                        claw: 4.5 * MM,
                    },
                    // The snowshoe: four long toes that spread, in thick fur.
                    Paw {
                        toes: 4,
                        wide: 41.0 * MM,
                        toe: 7.0 * MM,
                        claw: 5.0 * MM,
                    },
                ],
                flesh: FLESH,
                head: SKULL.head(),
                mask: None,
                cuts: Vec::new(),
                mouth: SKULL.at([0.0, -4.0, -3.0]),
                nostril: (SKULL.at([3.4, 2.5, 12.6]), 0.75 * MM),
                lips: (
                    [SKULL.at([0.0, -5.0, 0.2]), SKULL.at([0.0, -8.5, -0.4])],
                    0.20 * MM,
                ),
                eye: SKULL.at([14.0, -41.0, 28.0]),
                eye_radius: 8.7 * MM,
                gaze: [0.955, 0.06, 0.265],
                // At the size it is drawn.
                mass: 1.5 * 64.0,
                lean: 0.0,
                ribs: 12,
                whiskers: (SKULL.at([0.0, -11.0, 7.0]), 62.0 * MM),
                easy: [0.05, 0.05, -0.24],
                graze: [0.95, 0.15, -0.20],
                bow: 4.0,
                flag: 0.30,
                gaits: vec![
                    // It has no walk to speak of: slow, one end after the other.
                    Gait {
                        name: "amble",
                        from: 0.0,
                        lands: [0.44, 0.56, 0.0, 0.04],
                        duty: 0.60,
                        lift: 0.06,
                        bob: [0.012, 1.0, 0.30],
                        rock: [0.030, 1.0, 0.10],
                        arch: [0.10, 0.95],
                        sway: 0.0,
                        rush: 0.0,
                        stride: 0.8,
                        tip: 0.35,
                    },
                    // The hop: both hind feet land ahead of where the front were.
                    Gait {
                        name: "hop",
                        from: 0.60,
                        lands: [0.50, 0.40, 0.02, 0.0],
                        duty: 0.25,
                        lift: 0.13,
                        bob: [0.045, 1.0, 0.34],
                        rock: [0.060, 1.0, 0.10],
                        arch: [0.18, 0.93],
                        sway: 0.0,
                        rush: 0.4,
                        stride: 1.15,
                        tip: 0.45,
                    },
                    Gait {
                        name: "bound",
                        from: 2.40,
                        lands: [0.52, 0.38, 0.03, 0.0],
                        duty: 0.18,
                        lift: 0.17,
                        bob: [0.075, 1.0, 0.34],
                        rock: [0.110, 1.0, 0.10],
                        arch: [0.30, 0.93],
                        sway: 0.0,
                        rush: 0.8,
                        stride: 1.5,
                        tip: 0.40,
                    },
                ],
                size: 0.001 / MM,
                dog: None,
            },
        );
        hare.undress(0.0100);
        hare
    }
}
