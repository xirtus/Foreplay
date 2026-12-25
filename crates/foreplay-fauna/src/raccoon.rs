//! The raccoon: seven kilograms, high behind, on the soles of its hind feet.
//!
//! Drawn at over three times its size. It walks with the hind foot beside the
//! opposite forefoot, trots a little, and bounds when it is in a hurry.

use crate::paws::{On, Paw, Row, Sheet, Skull};
use crate::plan::{Gait, Plan, bone::*};
use crate::wild_coat::Wild;
use On::{Fore, Hind, Mid, Side};
use foreplay_eyes::AnimalEye;

#[rustfmt::skip]
const FLESH: &[Row] = &[
    // A pear: narrow shoulders, a round back, a heavy rump.
    (Mid(CHEST), [0.0, 0.600, 0.300], [0.0, 0.620, 0.020], 0.185, 0.235, 0.84, 0.10),
    (Mid(CHEST), [0.0, 0.765, 0.330], [0.0, 0.826, -0.060], 0.112, 0.120, 1.05, 0.16),
    (Mid(CHEST), [0.0, 0.555, 0.390], [0.0, 0.510, 0.220], 0.120, 0.120, 1.00, 0.12),
    (Mid(LOIN), [0.0, 0.620, 0.020], [0.0, 0.640, -0.340], 0.238, 0.262, 0.94, 0.06),
    (Mid(LOIN), [0.0, 0.828, 0.080], [0.0, 0.822, -0.320], 0.118, 0.126, 1.15, 0.16),
    (Mid(PELVIS), [0.0, 0.640, -0.340], [0.0, 0.640, -0.530], 0.262, 0.205, 1.00, 0.06),
    (Mid(PELVIS), [0.0, 0.770, -0.340], [0.0, 0.670, -0.570], 0.155, 0.120, 1.25, 0.11),
    // The brush.
    (Mid(TAIL), [0.0, 0.660, -0.640], [0.0, 0.540, -0.810], 0.072, 0.112, 1.00, 0.08),
    (Mid(TAIL), [0.0, 0.540, -0.810], [0.0, 0.300, -1.130], 0.112, 0.092, 1.00, 0.04),
    (Mid(TAIL), [0.0, 0.300, -1.130], [0.0, 0.225, -1.230], 0.088, 0.030, 1.00, 0.03),
    // A short neck into wide ruffs.
    (Mid(CHEST), [0.0, 0.640, 0.330], [0.0, 0.650, 0.440], 0.205, 0.195, 0.92, 0.10),
    (Mid(NECK), [0.0, 0.655, 0.400], [0.0, 0.690, 0.520], 0.195, 0.185, 0.98, 0.07),
    (Mid(NAPE), [0.0, 0.690, 0.520], [0.0, 0.720, 0.620], 0.185, 0.165, 1.05, 0.06),
    // Slim legs under the fur.
    (Fore(0), [0.070, 0.720, 0.230], [0.110, 0.570, 0.350], 0.086, 0.090, 0.66, 0.10),
    (Fore(0), [0.090, 0.600, 0.200], [0.115, 0.440, 0.240], 0.080, 0.076, 0.74, 0.09),
    (Fore(1), [0.112, 0.560, 0.350], [0.122, 0.390, 0.245], 0.078, 0.064, 0.86, 0.08),
    (Fore(2), [0.122, 0.400, 0.235], [0.116, 0.230, 0.280], 0.064, 0.047, 0.94, 0.07),
    (Fore(2), [0.116, 0.230, 0.280], [0.110, 0.095, 0.315], 0.047, 0.036, 1.00, 0.02),
    (Fore(3), [0.110, 0.095, 0.315], [0.108, 0.042, 0.365], 0.036, 0.029, 1.15, 0.02),
    (Hind(1), [0.085, 0.640, -0.400], [0.130, 0.420, -0.350], 0.172, 0.112, 0.76, 0.12),
    (Hind(1), [0.095, 0.580, -0.530], [0.125, 0.420, -0.450], 0.120, 0.086, 0.82, 0.12),
    (Hind(2), [0.135, 0.400, -0.370], [0.130, 0.240, -0.490], 0.090, 0.055, 0.90, 0.10),
    (Hind(2), [0.130, 0.240, -0.490], [0.125, 0.085, -0.575], 0.055, 0.038, 0.95, 0.03),
];

/// The head on a skull 111 mm long and 67.5 mm across the cheekbones
/// (measured at skullsite.co.uk), with flesh and lips laid on. The broad cheeks
/// of a raccoon are fur.
#[rustfmt::skip]
pub(crate) const SKULL: Skull = Skull {
    big: 0.0031,
    tip: [9.0, 15.0],
    nose: [0.592, 0.904],
    lean: 0.38,
    rows: &[
    // The brain case, wide and round, and the forehead.
    (Mid(HEAD), [0.0, -98.0, 30.0], [0.0, -72.0, 32.0], 21.0, 20.0, 1.22, 12.0),
    (Mid(HEAD), [0.0, -74.0, 38.0], [0.0, -54.0, 33.0], 13.0, 10.0, 1.35, 12.0),
    (Side(HEAD), [10.0, -48.0, 31.0], [23.0, -59.0, 32.0], 5.5, 6.0, 1.0, 9.0),
    // A short straight bridge and a narrow muzzle.
    (Mid(HEAD), [0.0, -48.0, 25.5], [0.0, -6.0, 15.5], 9.5, 6.8, 1.45, 8.0),
    (Mid(HEAD), [0.0, -46.0, 15.0], [0.0, -9.0, 9.5], 12.5, 8.8, 1.50, 6.0),
    (Side(HEAD), [8.0, -5.0, 5.0], [13.0, -26.0, 4.5], 6.6, 7.6, 1.0, 6.0),
    (Side(HEAD), [13.0, -26.0, 4.5], [19.0, -50.0, 6.5], 7.6, 8.6, 1.0, 6.0),
    // Lower jaw.
    (Mid(HEAD), [0.0, -11.0, -4.0], [0.0, -38.0, -6.5], 5.2, 8.0, 1.45, 2.5),
    (Side(HEAD), [8.5, -36.0, -5.5], [16.0, -68.0, -3.0], 7.5, 9.5, 1.0, 10.0),
    // Cheekbones and the jaw muscle between them.
    (Side(HEAD), [20.0, -46.0, 14.0], [30.0, -64.0, 18.0], 5.0, 6.5, 1.0, 9.0),
    (Side(HEAD), [30.0, -64.0, 18.5], [28.0, -84.0, 23.0], 6.5, 6.5, 1.0, 8.0),
    (Side(HEAD), [21.0, -76.0, 14.0], [16.0, -58.0, 3.0], 12.0, 10.0, 0.95, 11.0),
    // The fur that makes the face as broad as it looks: 145 mm at the cheeks,
    // 3.4 times as far as from eye to eye (from photographs).
    (Mid(HEAD), [0.0, -98.0, 38.0], [0.0, -74.0, 36.0], 20.0, 17.0, 1.75, 14.0),
    (Side(HEAD), [28.0, -76.0, 30.0], [41.0, -100.0, 26.0], 13.0, 19.0, 1.0, 13.0),
    (Side(HEAD), [29.0, -69.0, 9.0], [47.0, -96.0, 1.0], 12.0, 21.0, 1.0, 13.0),
    (Side(HEAD), [27.0, -76.0, -10.0], [40.0, -102.0, -22.0], 11.0, 21.0, 1.0, 13.0),
    (Mid(HEAD), [0.0, -54.0, -9.0], [0.0, -92.0, -24.0], 11.0, 29.0, 1.30, 12.0),
    // A nose that stands out past the lip.
    (Mid(HEAD), [0.0, -4.0, 15.5], [0.0, 3.6, 14.8], 6.8, 5.6, 2.0, 4.0),
    (Mid(HEAD), [0.0, -5.0, 8.5], [0.0, 2.0, 8.0], 5.0, 4.6, 1.80, 3.0),
    ],
};

impl Plan {
    /// A raccoon: mask, ringed tail, grizzled grey coat.
    pub fn raccoon(seed: u64) -> Self {
        let paw = |claw: f32, wide: f32, toe: f32| Paw {
            toes: 5,
            wide,
            toe,
            claw,
        };
        Self::pawed(
            seed,
            Sheet {
                name: "raccoon",
                coat: Wild::Raccoon,
                sight: AnimalEye::Raccoon,
                spine: [
                    [0.0, 0.850, -0.330],
                    [0.0, 0.830, 0.010],
                    [0.0, 0.690, 0.390],
                    [0.0, 0.735, 0.520],
                    [0.0, 0.780, 0.625],
                    [0.0, 0.592, 0.952],
                ],
                rump: [0.0, 0.725, -0.580],
                ear: [
                    SKULL.at([43.0, -97.0, 43.0]),
                    SKULL.at([59.0, -110.0, 80.0]),
                ],
                ear_cup: [0.47, 2.00],
                tail: [[0.0, 0.690, -0.620], [0.0, 0.240, -1.210]],
                fore: [
                    [0.055, 0.780, 0.180],
                    [0.108, 0.565, 0.375],
                    [0.122, 0.375, 0.235],
                    [0.110, 0.095, 0.315],
                    [0.108, 0.034, 0.375],
                    [0.108, 0.0, 0.480],
                ],
                hind: [
                    [0.085, 0.640, -0.470],
                    [0.135, 0.380, -0.310],
                    [0.125, 0.080, -0.575],
                    [0.120, 0.028, -0.375],
                    [0.122, 0.0, -0.265],
                ],
                sole: true,
                paws: [paw(0.034, 0.105, 0.0135), paw(0.030, 0.095, 0.0135)],
                flesh: FLESH,
                head: SKULL.head(),
                mask: None,
                cuts: Vec::new(),
                mouth: SKULL.at([0.0, -4.0, -3.5]),
                nostril: (SKULL.at([6.6, 6.8, 13.4]), 0.0058),
                lips: (
                    [SKULL.at([0.0, -9.0, -1.0]), SKULL.at([0.0, -42.0, 0.5])],
                    0.0026,
                ),
                eye: SKULL.at([21.5, -51.0, 25.0]),
                eye_radius: 0.0190,
                gaze: [0.50, -0.14, 0.855],
                mass: 6.5 / 0.027,
                lean: 0.38,
                ribs: 14,
                whiskers: (SKULL.at([0.0, -16.0, 7.0]), 0.170),
                easy: [0.12, 0.06, -0.06],
                graze: [1.10, 0.63, -0.70],
                bow: 2.0,
                flag: 0.35,
                gaits: vec![
                    Gait {
                        name: "walk",
                        from: 0.0,
                        lands: [0.05, 0.55, 0.0, 0.5],
                        duty: 0.64,
                        lift: 0.10,
                        bob: [0.014, 2.0, 0.30],
                        rock: [-0.012, 2.0, 0.05],
                        arch: [0.0, 0.0],
                        sway: 0.055,
                        rush: 0.0,
                        stride: 1.0,
                        tip: 1.0,
                    },
                    Gait {
                        name: "trot",
                        from: 0.60,
                        lands: [0.5, 1.0, 0.0, 0.5],
                        duty: 0.46,
                        lift: 0.15,
                        bob: [0.030, 2.0, 0.22],
                        rock: [0.0, 2.0, 0.0],
                        arch: [0.0, 0.0],
                        sway: 0.015,
                        rush: 0.1,
                        stride: 1.0,
                        tip: 1.0,
                    },
                    Gait {
                        name: "bound",
                        from: 1.90,
                        lands: [0.50, 0.40, 0.05, 0.0],
                        duty: 0.27,
                        lift: 0.22,
                        bob: [0.050, 1.0, 0.34],
                        rock: [0.100, 1.0, 0.10],
                        arch: [0.32, 0.93],
                        sway: 0.0,
                        rush: 0.7,
                        stride: 1.0,
                        tip: 1.0,
                    },
                ],
                size: 0.30,
                dog: None,
            }
            // Its trunk against its height, from a photograph of one that walks.
            .shorter(0.86),
        )
    }
}
