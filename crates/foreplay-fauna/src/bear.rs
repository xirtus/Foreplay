//! The brown bear: about a metre at the hump, on the whole sole behind.
//!
//! Its gaits are those measured on grizzly bears (Shine et al. 2015, Journal
//! of Experimental Biology 218, 3102-3109): a walk, a running walk that never
//! leaves the ground altogether, a canter, and the gallop. Bears do not trot.

use crate::paws::{On, Paw, Row, Sheet, Skull};
use crate::plan::{Gait, Plan, bone::*};
use crate::wild_coat::Wild;
use On::{Fore, Hind, Mid, Side};
use foreplay_eyes::AnimalEye;

#[rustfmt::skip]
const FLESH: &[Row] = &[
    // The body without its fur. Fifty five male grizzlies of Yellowstone were
    // 95 cm at the shoulder and 193 kg, 130 cm round the chest and 79 cm round
    // the neck (Pasitschniak-Arts 1993); this one is a twentieth larger.
    (Mid(CHEST), [0.0, 0.690, 0.300], [0.0, 0.690, 0.020], 0.200, 0.232, 0.84, 0.08),
    (Mid(CHEST), [0.0, 0.900, 0.260], [0.0, 0.838, -0.020], 0.098, 0.080, 1.30, 0.12),
    (Mid(CHEST), [0.0, 0.640, 0.400], [0.0, 0.590, 0.200], 0.128, 0.118, 1.00, 0.10),
    (Mid(LOIN), [0.0, 0.680, 0.020], [0.0, 0.680, -0.340], 0.232, 0.205, 0.88, 0.04),
    (Mid(LOIN), [0.0, 0.830, 0.040], [0.0, 0.790, -0.320], 0.082, 0.086, 1.20, 0.08),
    (Mid(PELVIS), [0.0, 0.680, -0.340], [0.0, 0.660, -0.530], 0.205, 0.150, 1.00, 0.05),
    (Mid(PELVIS), [0.0, 0.745, -0.360], [0.0, 0.650, -0.545], 0.110, 0.080, 1.35, 0.09),
    (Mid(TAIL), [0.0, 0.715, -0.620], [0.0, 0.660, -0.690], 0.032, 0.022, 1.10, 0.04),
    // The neck, slim under a deep ruff.
    (Mid(CHEST), [0.0, 0.760, 0.330], [0.0, 0.770, 0.480], 0.172, 0.150, 0.84, 0.10),
    (Mid(NECK), [0.0, 0.765, 0.420], [0.0, 0.805, 0.620], 0.158, 0.142, 0.90, 0.07),
    (Mid(NAPE), [0.0, 0.805, 0.620], [0.0, 0.840, 0.760], 0.140, 0.126, 0.98, 0.06),
    // Shoulder and arm, as heavy as the haunch.
    (Fore(0), [0.070, 0.868, 0.265], [0.130, 0.720, 0.390], 0.074, 0.092, 0.62, 0.10),
    (Fore(0), [0.105, 0.760, 0.200], [0.140, 0.580, 0.260], 0.080, 0.080, 0.66, 0.09),
    (Fore(1), [0.138, 0.690, 0.420], [0.160, 0.480, 0.285], 0.092, 0.082, 0.80, 0.09),
    (Fore(2), [0.164, 0.480, 0.262], [0.162, 0.300, 0.300], 0.080, 0.060, 0.92, 0.08),
    (Fore(2), [0.162, 0.300, 0.300], [0.156, 0.150, 0.330], 0.060, 0.048, 1.00, 0.02),
    (Fore(3), [0.156, 0.145, 0.330], [0.152, 0.062, 0.390], 0.050, 0.046, 1.25, 0.02),
    // Thigh, shin and heel.
    (Hind(1), [0.090, 0.690, -0.450], [0.148, 0.440, -0.400], 0.150, 0.098, 0.70, 0.10),
    (Hind(1), [0.095, 0.650, -0.570], [0.142, 0.430, -0.480], 0.090, 0.066, 0.78, 0.11),
    (Hind(2), [0.154, 0.420, -0.410], [0.153, 0.250, -0.490], 0.092, 0.060, 0.90, 0.09),
    (Hind(2), [0.153, 0.250, -0.490], [0.150, 0.100, -0.560], 0.060, 0.050, 0.96, 0.02),
];

/// The head on a brown bear's skull 360 mm long and 230 mm across the
/// cheekbones (measured at skullsite.co.uk), with flesh and lips laid on.
#[rustfmt::skip]
pub(crate) const SKULL: Skull = Skull {
    big: 0.00094,
    tip: [24.0, 55.0],
    nose: [0.757, 1.088],
    lean: 0.16,
    rows: &[
    // The brain case under its muscles, and a forehead that rises from the
    // bridge.
    (Mid(HEAD), [0.0, -320.0, 105.0], [0.0, -235.0, 108.0], 62.0, 60.0, 1.25, 45.0),
    (Mid(HEAD), [0.0, -250.0, 140.0], [0.0, -192.0, 130.0], 46.0, 40.0, 1.40, 34.0),
    (Side(HEAD), [38.0, -170.0, 132.0], [74.0, -204.0, 134.0], 17.0, 20.0, 1.0, 28.0),
    // The bridge and the deep blunt muzzle.
    (Mid(HEAD), [0.0, -160.0, 104.0], [0.0, -30.0, 62.0], 31.0, 24.0, 1.35, 26.0),
    (Mid(HEAD), [0.0, -165.0, 55.0], [0.0, -38.0, 36.0], 44.0, 34.0, 1.20, 22.0),
    (Side(HEAD), [24.0, -20.0, 20.0], [36.0, -90.0, 16.0], 24.0, 27.0, 1.0, 22.0),
    (Side(HEAD), [36.0, -90.0, 16.0], [50.0, -175.0, 22.0], 27.0, 30.0, 1.0, 20.0),
    // Lower jaw.
    (Mid(HEAD), [0.0, -34.0, -27.0], [0.0, -130.0, -32.0], 24.0, 34.0, 1.45, 8.0),
    (Side(HEAD), [28.0, -120.0, -20.0], [58.0, -250.0, -10.0], 28.0, 40.0, 1.0, 34.0),
    // Cheekbones and the jaw muscle.
    (Side(HEAD), [62.0, -165.0, 58.0], [94.0, -215.0, 68.0], 20.0, 24.0, 1.0, 32.0),
    (Side(HEAD), [90.0, -215.0, 68.0], [86.0, -285.0, 78.0], 24.0, 24.0, 1.0, 30.0),
    (Side(HEAD), [72.0, -262.0, 48.0], [56.0, -205.0, 12.0], 46.0, 38.0, 0.95, 38.0),
    // The fur that makes the head as broad as it looks: a round crown, full
    // cheeks and a ruff under them (from photographs).
    (Mid(HEAD), [0.0, -318.0, 158.0], [0.0, -246.0, 148.0], 70.0, 56.0, 1.55, 46.0),
    (Side(HEAD), [82.0, -240.0, 132.0], [104.0, -306.0, 138.0], 46.0, 58.0, 1.0, 44.0),
    (Side(HEAD), [84.0, -228.0, 56.0], [102.0, -292.0, 46.0], 44.0, 62.0, 1.0, 44.0),
    (Side(HEAD), [74.0, -222.0, -6.0], [100.0, -294.0, -30.0], 42.0, 66.0, 1.0, 44.0),
    (Mid(HEAD), [0.0, -170.0, -28.0], [0.0, -265.0, -46.0], 36.0, 76.0, 1.30, 34.0),
    // The nose.
    (Mid(HEAD), [0.0, -20.0, 60.0], [0.0, 2.0, 57.0], 27.0, 21.0, 1.60, 14.0),
    (Mid(HEAD), [0.0, -18.0, 42.0], [0.0, -2.0, 40.0], 22.0, 19.0, 1.40, 12.0),
    ],
};

impl Plan {
    /// A brown bear, dark or honey coloured, with a grizzled hump.
    pub fn bear(seed: u64) -> Self {
        let paw = |claw: f32, wide: f32| Paw {
            toes: 5,
            wide,
            toe: 0.021,
            claw,
        };
        Self::pawed(
            seed,
            Sheet {
                name: "brown bear",
                coat: Wild::Bear,
                sight: AnimalEye::Bear,
                spine: [
                    [0.0, 0.820, -0.360],
                    [0.0, 0.850, 0.020],
                    [0.0, 0.800, 0.420],
                    [0.0, 0.855, 0.620],
                    [0.0, 0.900, 0.780],
                    [0.0, 0.735, 1.120],
                ],
                rump: [0.0, 0.750, -0.620],
                ear: [
                    SKULL.at([122.0, -312.0, 196.0]),
                    SKULL.at([183.0, -343.0, 298.0]),
                ],
                ear_cup: [0.485, 0.60],
                tail: [[0.0, 0.725, -0.635], [0.0, 0.655, -0.710]],
                fore: [
                    [0.070, 0.990, 0.220],
                    [0.145, 0.700, 0.440],
                    [0.170, 0.440, 0.260],
                    [0.156, 0.135, 0.330],
                    [0.150, 0.045, 0.400],
                    [0.150, 0.0, 0.490],
                ],
                hind: [
                    [0.110, 0.700, -0.500],
                    [0.165, 0.390, -0.350],
                    [0.150, 0.095, -0.555],
                    [0.150, 0.036, -0.410],
                    [0.155, 0.0, -0.315],
                ],
                sole: true,
                paws: [paw(0.060, 0.150), paw(0.034, 0.138)],
                flesh: FLESH,
                head: SKULL.head(),
                mask: None,
                cuts: Vec::new(),
                mouth: SKULL.at([0.0, -14.0, -12.0]),
                nostril: (SKULL.at([18.0, 19.0, 52.0]), 0.0110),
                lips: (
                    [SKULL.at([0.0, -30.0, -5.0]), SKULL.at([0.0, -92.0, -21.0])],
                    0.0026,
                ),
                eye: SKULL.at([60.0, -170.0, 107.0]),
                eye_radius: 0.0125,
                gaze: [0.54, 0.04, 0.84],
                mass: 190.0,
                lean: 0.25,
                ribs: 14,
                whiskers: (SKULL.at([0.0, -50.0, 25.0]), 0.045),
                easy: [0.16, 0.05, -0.05],
                graze: [1.00, 0.63, -0.65],
                bow: 1.5,
                flag: 0.0,
                gaits: vec![
                    Gait {
                        name: "walk",
                        from: 0.0,
                        lands: [0.18, 0.68, 0.0, 0.5],
                        duty: 0.68,
                        lift: 0.09,
                        bob: [0.012, 2.0, 0.30],
                        rock: [-0.012, 2.0, 0.05],
                        arch: [0.0, 0.0],
                        sway: 0.050,
                        rush: 0.0,
                        stride: 1.0,
                        tip: 1.0,
                    },
                    Gait {
                        name: "running walk",
                        from: 0.60,
                        lands: [0.24, 0.74, 0.0, 0.5],
                        duty: 0.55,
                        lift: 0.13,
                        bob: [0.018, 2.0, 0.26],
                        rock: [-0.012, 2.0, 0.05],
                        arch: [0.0, 0.0],
                        sway: 0.030,
                        rush: 0.1,
                        stride: 1.0,
                        tip: 1.0,
                    },
                    Gait {
                        name: "canter",
                        from: 1.35,
                        lands: [0.56, 0.32, 0.28, 0.0],
                        duty: 0.37,
                        lift: 0.17,
                        bob: [0.040, 1.0, 0.42],
                        rock: [0.085, 1.0, 0.10],
                        arch: [0.12, 0.95],
                        sway: 0.0,
                        rush: 0.3,
                        stride: 1.0,
                        tip: 1.0,
                    },
                    Gait {
                        name: "gallop",
                        from: 3.0,
                        lands: [0.50, 0.37, 0.10, 0.0],
                        duty: 0.24,
                        lift: 0.21,
                        bob: [0.040, 1.0, 0.34],
                        rock: [0.075, 1.0, 0.10],
                        arch: [0.24, 0.93],
                        sway: 0.0,
                        rush: 0.8,
                        stride: 1.0,
                        tip: 1.0,
                    },
                ],
                size: 1.0,
                dog: None,
            }
            // Its trunk against its height, from a photograph of one that walks.
            .shorter(0.86),
        )
    }
}
