//! The lynx: sixty-five centimetres at the shoulder and higher behind, with
//! feet like snowshoes, ear tufts, a ruff and hardly any tail.

use crate::paws::{On, Paw, Row, Sheet, Skull};
use crate::plan::{Gait, Plan, bone::*};
use crate::wild_coat::Wild;
use On::{Fore, Hind, Mid, Side};
use foreplay_eyes::AnimalEye;

#[rustfmt::skip]
const FLESH: &[Row] = &[
    // One even trunk: its height at every place is that of a standing lynx
    // photographed from the side, less the hair.
    (Mid(CHEST), [0.0, 0.435, 0.214], [0.0, 0.441, 0.169], 0.113, 0.126, 0.70, 0.020),
    (Mid(CHEST), [0.0, 0.441, 0.169], [0.0, 0.441, 0.117], 0.126, 0.128, 0.71, 0.020),
    (Mid(CHEST), [0.0, 0.441, 0.117], [0.0, 0.435, 0.065], 0.128, 0.123, 0.73, 0.020),
    (Mid(CHEST), [0.0, 0.435, 0.065], [0.0, 0.435, 0.013], 0.123, 0.118, 0.77, 0.020),
    (Mid(CHEST), [0.0, 0.435, 0.013], [0.0, 0.437, -0.039], 0.118, 0.114, 0.79, 0.020),
    (Mid(LOIN), [0.0, 0.437, -0.039], [0.0, 0.442, -0.091], 0.114, 0.110, 0.80, 0.020),
    (Mid(LOIN), [0.0, 0.442, -0.091], [0.0, 0.450, -0.143], 0.110, 0.107, 0.80, 0.020),
    (Mid(LOIN), [0.0, 0.450, -0.143], [0.0, 0.458, -0.195], 0.107, 0.102, 0.81, 0.020),
    (Mid(LOIN), [0.0, 0.458, -0.195], [0.0, 0.464, -0.234], 0.102, 0.095, 0.85, 0.020),
    (Mid(PELVIS), [0.0, 0.464, -0.234], [0.0, 0.469, -0.263], 0.095, 0.080, 0.90, 0.020),
    (Mid(PELVIS), [0.0, 0.469, -0.263], [0.0, 0.470, -0.279], 0.080, 0.068, 0.94, 0.020),
    // The neck, as thick as the chest is deep, runs into the ruff.
    (Mid(CHEST), [0.0, 0.458, 0.201], [0.0, 0.500, 0.250], 0.107, 0.097, 0.72, 0.030),
    (Mid(NECK), [0.0, 0.500, 0.250], [0.0, 0.569, 0.276], 0.097, 0.086, 0.76, 0.030),
    (Mid(NAPE), [0.0, 0.569, 0.276], [0.0, 0.647, 0.309], 0.086, 0.070, 0.84, 0.030),
    // Shoulder blade, upper arm and forearm.
    (Fore(0), [0.040, 0.536, 0.149], [0.060, 0.416, 0.231], 0.038, 0.042, 0.62, 0.060),
    (Fore(1), [0.058, 0.416, 0.231], [0.060, 0.322, 0.169], 0.042, 0.042, 0.64, 0.060),
    (Fore(1), [0.052, 0.432, 0.149], [0.060, 0.315, 0.156], 0.043, 0.038, 0.60, 0.040),
    (Fore(2), [0.062, 0.302, 0.183], [0.060, 0.198, 0.186], 0.043, 0.033, 0.88, 0.022),
    (Fore(2), [0.060, 0.198, 0.186], [0.057, 0.101, 0.186], 0.033, 0.026, 0.96, 0.004),
    (Fore(3), [0.057, 0.101, 0.186], [0.056, 0.039, 0.194], 0.026, 0.026, 1.04, 0.004),
    // Thigh, shin and the long foot.
    (Hind(1), [0.050, 0.471, -0.237], [0.068, 0.367, -0.189], 0.065, 0.047, 0.72, 0.070),
    (Hind(1), [0.050, 0.445, -0.279], [0.066, 0.319, -0.244], 0.055, 0.039, 0.74, 0.050),
    (Hind(2), [0.070, 0.348, -0.172], [0.067, 0.260, -0.231], 0.038, 0.034, 0.80, 0.040),
    (Hind(2), [0.067, 0.260, -0.231], [0.062, 0.189, -0.304], 0.035, 0.026, 0.88, 0.006),
    (Hind(3), [0.062, 0.182, -0.305], [0.060, 0.042, -0.279], 0.027, 0.025, 1.02, 0.006),
    // A stub of a tail.
    (Mid(TAIL), [0.0, 0.484, -0.326], [0.0, 0.419, -0.348], 0.023, 0.019, 1.00, 0.020),
];

/// The head on the skull of a male Canada lynx: 118 mm long at the base, 92 mm
/// across the cheekbones, 29 mm between the orbits, 58 mm across the brain case
/// and 35 mm across the canines (means at zenodo.org/record/4616782).
#[rustfmt::skip]
pub(crate) const SKULL: Skull = Skull {
    big: 0.00122,
    tip: [8.0, 21.0],
    nose: [0.637, 0.445],
    lean: 0.48,
    rows: &[
    // A high round brain case and a forehead that falls evenly to the nose.
    (Mid(HEAD), [0.0, -100.0, 34.0], [0.0, -66.0, 36.0], 26.0, 25.0, 1.15, 14.0),
    (Mid(HEAD), [0.0, -66.0, 42.0], [0.0, -44.0, 37.0], 17.0, 14.0, 1.35, 14.0),
    (Side(HEAD), [14.0, -38.0, 41.0], [26.0, -52.0, 43.0], 6.0, 7.0, 1.0, 10.0),
    // The short bridge and the square muzzle.
    (Mid(HEAD), [0.0, -36.0, 32.0], [0.0, -6.0, 17.5], 11.0, 8.5, 1.60, 8.0),
    (Mid(HEAD), [0.0, -36.0, 14.0], [0.0, -10.0, 10.0], 17.0, 12.5, 1.30, 8.0),
    // The pads that the whiskers grow from.
    (Side(HEAD), [8.5, 0.0, 5.0], [18.0, -18.0, 4.0], 11.5, 13.5, 1.0, 6.0),
    (Side(HEAD), [16.0, -20.0, 6.0], [24.0, -40.0, 10.0], 11.0, 11.5, 1.0, 7.0),
    // A firm chin and the lower jaw.
    (Mid(HEAD), [0.0, -5.0, -11.0], [0.0, -32.0, -13.0], 9.5, 12.0, 1.45, 3.0),
    (Side(HEAD), [12.0, -30.0, -9.0], [27.0, -66.0, -4.0], 10.0, 13.0, 1.0, 14.0),
    // Wide cheekbones and the jaw muscle.
    (Side(HEAD), [26.0, -32.0, 24.0], [39.0, -54.0, 28.0], 8.0, 9.0, 1.0, 12.0),
    (Side(HEAD), [39.0, -54.0, 28.0], [36.0, -78.0, 32.0], 9.0, 10.0, 1.0, 12.0),
    (Side(HEAD), [32.0, -66.0, 16.0], [25.0, -46.0, 4.0], 17.0, 14.0, 0.95, 14.0),
    // The fur that makes the face as broad as it looks: 125 mm at the eyes,
    // two and three quarter times as far as from eye to eye, and the ruff
    // that hangs from the jaw (from photographs).
    (Mid(HEAD), [0.0, -92.0, 49.0], [0.0, -66.0, 47.0], 22.0, 20.0, 1.50, 16.0),
    (Side(HEAD), [33.0, -70.0, 43.0], [41.0, -94.0, 41.0], 17.0, 22.0, 1.0, 16.0),
    (Side(HEAD), [39.0, -57.0, 17.0], [48.0, -82.0, 12.0], 15.0, 24.0, 1.0, 16.0),
    (Side(HEAD), [31.0, -56.0, -8.0], [40.0, -80.0, -24.0], 13.0, 21.0, 1.0, 16.0),
    (Mid(HEAD), [0.0, -40.0, -13.0], [0.0, -76.0, -20.0], 13.0, 26.0, 1.30, 12.0),
    // The nose.
    (Mid(HEAD), [0.0, -4.0, 18.5], [0.0, 3.0, 15.5], 7.6, 6.0, 1.65, 5.0),
    ],
};

impl Plan {
    /// A lynx, spotted red brown in summer light.
    pub fn lynx(seed: u64) -> Self {
        Self::pawed(
            seed,
            Sheet {
                name: "lynx",
                coat: Wild::Lynx,
                sight: AnimalEye::Lynx,
                spine: [
                    [0.0, 0.539, -0.240],
                    [0.0, 0.536, -0.006],
                    [0.0, 0.484, 0.208],
                    [0.0, 0.569, 0.273],
                    [0.0, 0.660, 0.305],
                    [0.0, 0.637, 0.445],
                ],
                rump: [0.0, 0.487, -0.326],
                ear: [
                    SKULL.at([39.0, -86.0, 62.0]),
                    SKULL.at([54.0, -89.0, 113.0]),
                ],
                ear_cup: [0.38, 2.40],
                tail: [[0.0, 0.484, -0.326], [0.0, 0.406, -0.351]],
                fore: [
                    [0.036, 0.562, 0.140],
                    [0.060, 0.400, 0.257],
                    [0.062, 0.302, 0.149],
                    [0.057, 0.091, 0.182],
                    [0.056, 0.031, 0.198],
                    [0.056, 0.0, 0.273],
                ],
                hind: [
                    [0.048, 0.497, -0.279],
                    [0.074, 0.361, -0.136],
                    [0.062, 0.182, -0.315],
                    [0.060, 0.028, -0.276],
                    [0.060, 0.0, -0.195],
                ],
                sole: false,
                paws: [
                    Paw {
                        toes: 4,
                        wide: 0.096,
                        toe: 0.0146,
                        claw: 0.0,
                    },
                    Paw {
                        toes: 4,
                        wide: 0.088,
                        toe: 0.0138,
                        claw: 0.0,
                    },
                ],
                flesh: FLESH,
                head: SKULL.head(),
                mask: None,
                cuts: Vec::new(),
                mouth: SKULL.at([0.0, -6.0, -4.0]),
                nostril: (SKULL.at([4.4, 6.5, 13.0]), 0.0024),
                lips: (
                    [SKULL.at([0.0, -10.0, -3.5]), SKULL.at([0.0, -28.0, -7.0])],
                    0.0011,
                ),
                eye: SKULL.at([23.0, -42.5, 32.0]),
                eye_radius: 0.0112,
                gaze: [0.40, 0.04, 0.92],
                mass: 11.0,
                lean: 0.20,
                ribs: 13,
                whiskers: (SKULL.at([0.0, -14.0, 8.0]), 0.095),
                easy: [0.12, 0.06, -0.10],
                graze: [1.30, 0.70, -1.00],
                bow: 4.2,
                flag: 0.50,
                gaits: vec![
                    Gait {
                        name: "walk",
                        from: 0.0,
                        lands: [0.18, 0.68, 0.0, 0.5],
                        duty: 0.66,
                        lift: 0.08,
                        bob: [0.008, 2.0, 0.32],
                        rock: [-0.012, 2.0, 0.05],
                        arch: [0.0, 0.0],
                        sway: 0.030,
                        rush: 0.0,
                        stride: 1.0,
                        tip: 1.0,
                    },
                    Gait {
                        name: "trot",
                        from: 0.50,
                        lands: [0.5, 1.0, 0.0, 0.5],
                        duty: 0.45,
                        lift: 0.13,
                        bob: [0.020, 2.0, 0.21],
                        rock: [0.0, 2.0, 0.0],
                        arch: [0.0, 0.0],
                        sway: 0.0,
                        rush: 0.05,
                        stride: 1.0,
                        tip: 1.0,
                    },
                    // Long leaps off both hind feet.
                    Gait {
                        name: "bound",
                        from: 1.9,
                        lands: [0.46, 0.55, 0.06, 0.0],
                        duty: 0.23,
                        lift: 0.21,
                        bob: [0.050, 1.0, 0.34],
                        rock: [0.085, 1.0, 0.10],
                        arch: [0.38, 0.93],
                        sway: 0.0,
                        rush: 0.8,
                        stride: 1.0,
                        tip: 1.0,
                    },
                ],
                size: 1.0,
                dog: None,
            },
        )
    }
}
