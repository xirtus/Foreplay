//! The brown rat, 264 grams, 207 mm from nose to tail and 191 mm of tail: the
//! mean of 120 wild ones (PMC8388387), whose skulls are 46.8 mm long and
//! 22.4 mm wide, ears 18.9 mm. Hind foot 41 mm (PMC7460190). Laid out like the
//! [mouse](crate::mouse), in units of 139 mm.
//!
//! What sets it apart from one: a long deep muzzle with a blunt end, a flatter
//! crown, small ears and eyes, a thick tail shorter than the body. How deep
//! its muzzle is, and how thick its tail, is read off photographs.

use crate::paws::{On, Paw, Row, Sheet, Skull};
use crate::plan::{Gait, Plan, bone::*};
use crate::wild_coat::Wild;
use On::{Fore, Hind, Mid, Side};
use foreplay_eyes::AnimalEye;

#[rustfmt::skip]
const FLESH: &[Row] = &[
    // The trunk without its fur, laid out as in the mouse.
    (Mid(CHEST), [0.0, 0.330, 0.300], [0.0, 0.345, 0.040], 0.134, 0.168, 0.88, 0.10),
    (Mid(CHEST), [0.0, 0.280, 0.360], [0.0, 0.250, 0.180], 0.090, 0.092, 1.00, 0.10),
    // The back, one part from the withers to the tail, so that it runs in one
    // bow.
    (Mid(CHEST), [0.0, 0.385, 0.300], [0.0, 0.430, 0.060], 0.066, 0.084, 1.10, 0.10),
    (Mid(LOIN), [0.0, 0.430, 0.060], [0.0, 0.456, -0.150], 0.084, 0.094, 1.10, -0.10),
    (Mid(LOIN), [0.0, 0.456, -0.150], [0.0, 0.444, -0.300], 0.094, 0.094, 1.12, -0.10),
    (Mid(PELVIS), [0.0, 0.444, -0.300], [0.0, 0.336, -0.540], 0.094, 0.066, 1.15, -0.09),
    (Mid(LOIN), [0.0, 0.345, 0.040], [0.0, 0.346, -0.300], 0.162, 0.172, 0.98, 0.05),
    (Mid(PELVIS), [0.0, 0.346, -0.300], [0.0, 0.322, -0.500], 0.172, 0.122, 1.02, 0.05),
    (Mid(TAIL), [0.0, 0.320, -0.590], [0.0, 0.200, -0.800], 0.042, 0.032, 1.00, 0.05),
    (Mid(TAIL), [0.0, 0.200, -0.800], [0.0, 0.055, -1.910], 0.032, 0.011, 1.00, 0.01),
    (Mid(CHEST), [0.0, 0.340, 0.300], [0.0, 0.350, 0.420], 0.120, 0.108, 0.96, 0.09),
    (Mid(NECK), [0.0, 0.348, 0.380], [0.0, 0.352, 0.500], 0.122, 0.114, 1.00, 0.06),
    (Mid(NAPE), [0.0, 0.352, 0.500], [0.0, 0.356, 0.600], 0.114, 0.110, 1.12, 0.08),
    (Fore(0), [0.055, 0.418, 0.285], [0.090, 0.310, 0.358], 0.052, 0.055, 0.70, 0.08),
    (Fore(1), [0.094, 0.302, 0.352], [0.110, 0.207, 0.215], 0.048, 0.040, 0.90, 0.07),
    (Fore(2), [0.110, 0.207, 0.210], [0.098, 0.060, 0.330], 0.036, 0.020, 1.00, 0.05),
    (Fore(3), [0.098, 0.058, 0.345], [0.096, 0.028, 0.385], 0.020, 0.018, 1.15, 0.01),
    (Hind(1), [0.080, 0.350, -0.360], [0.130, 0.235, -0.230], 0.112, 0.070, 0.76, 0.10),
    (Hind(2), [0.138, 0.230, -0.240], [0.133, 0.130, -0.380], 0.058, 0.036, 0.92, 0.07),
    (Hind(2), [0.133, 0.130, -0.380], [0.130, 0.055, -0.480], 0.036, 0.024, 1.00, 0.02),
];

/// The head in millimetres from the tip of its nose, bare skin on the bone.
#[rustfmt::skip]
pub(crate) const SKULL: Skull = Skull {
    big: 1.0 / 139.0,
    tip: [-1.5, 1.8],
    nose: [0.300, 0.881],
    lean: 0.495,
    rows: &[
    // Brain case, flat forehead and a long straight bridge.
    (Mid(HEAD), [0.0, -47.0, -3.4], [0.0, -33.0, -2.6], 10.6, 10.2, 1.12, 3.0),
    (Mid(HEAD), [0.0, -33.0, -2.6], [0.0, -20.0, -2.3], 10.2, 7.9, 0.98, 2.6),
    (Mid(HEAD), [0.0, -20.0, -2.1], [0.0, -8.5, -2.0], 7.7, 5.1, 0.92, 2.4),
    // The blunt end of the snout.
    (Mid(HEAD), [0.0, -8.5, -1.9], [0.0, -3.8, -1.5], 5.1, 3.9, 1.18, 1.6),
    // The pads the whiskers grow from, and the lip under them.
    (Side(HEAD), [2.5, -5.4, -4.0], [3.6, -13.0, -5.8], 2.9, 4.5, 1.0, 1.7),
    (Side(HEAD), [3.2, -13.5, -3.6], [4.8, -24.0, -4.0], 3.7, 5.6, 1.0, 2.5),
    // Chin and lower jaw.
    (Mid(HEAD), [0.0, -10.5, -8.4], [0.0, -28.0, -10.0], 2.5, 7.6, 1.00, 2.4),
    (Mid(HEAD), [0.0, -28.0, -9.8], [0.0, -47.0, -11.2], 7.5, 9.2, 1.22, 3.4),
    // The jaw muscle, over the cheekbone.
    (Side(HEAD), [6.0, -27.0, -5.0], [7.6, -42.0, -5.2], 6.2, 7.6, 1.0, 3.6),
    // The small bare nose, low in the front of the snout.
    (Mid(HEAD), [0.0, -2.5, -1.8], [0.0, -1.1, -1.8], 1.6, 1.3, 1.35, 0.9),
    ],
};

impl Plan {
    /// A brown rat: grizzled brown, grey below, a scaly tail.
    pub fn rat(seed: u64) -> Self {
        Self::pawed(
            seed,
            Sheet {
                name: "brown rat",
                coat: Wild::Rat,
                sight: AnimalEye::Mouse,
                spine: [
                    [0.0, 0.505, -0.280],
                    [0.0, 0.482, 0.020],
                    [0.0, 0.385, 0.370],
                    [0.0, 0.400, 0.490],
                    [0.0, 0.415, 0.590],
                    [0.0, 0.300, 0.950],
                ],
                rump: [0.0, 0.385, -0.540],
                ear: [
                    SKULL.at([10.0, -40.5, 2.2]),
                    SKULL.at([17.6, -46.0, 18.8]),
                ],
                ear_cup: [0.40, 0.48],
                tail: [[0.0, 0.350, -0.570], [0.0, 0.055, -1.910]],
                // Humerus 27, femur 35 and shin 38 mm, those of a light one
                // among 27 rats (Prodinger and others 2018, PMC5813325).
                fore: [
                    [0.045, 0.437, 0.276],
                    [0.096, 0.300, 0.370],
                    [0.114, 0.204, 0.197],
                    [0.098, 0.056, 0.330],
                    [0.096, 0.022, 0.380],
                    [0.096, 0.0, 0.450],
                ],
                hind: [
                    [0.080, 0.370, -0.420],
                    [0.145, 0.230, -0.190],
                    [0.130, 0.050, -0.485],
                    [0.126, 0.020, -0.270],
                    [0.128, 0.0, -0.165],
                ],
                sole: true,
                paws: [
                    Paw {
                        toes: 4,
                        wide: 0.058,
                        toe: 0.0095,
                        claw: 0.016,
                    },
                    Paw {
                        toes: 5,
                        wide: 0.072,
                        toe: 0.0105,
                        claw: 0.018,
                    },
                ],
                flesh: FLESH,
                head: SKULL.head(),
                mask: None,
                cuts: Vec::new(),
                mouth: SKULL.at([0.0, -7.4, -8.4]),
                nostril: (SKULL.at([1.35, -1.6, -0.5]), 0.0034),
                lips: (
                    [
                        SKULL.at([0.0, -7.2, -6.6]),
                        SKULL.at([0.0, -15.6, -8.6]),
                    ],
                    0.0030,
                ),
                eye: SKULL.at([9.0, -25.5, 4.3]),
                eye_radius: 0.0238,
                gaze: [0.88, 0.30, 0.37],
                mass: 0.264 / (0.139 * 0.139 * 0.139),
                lean: 0.0,
                ribs: 13,
                whiskers: (SKULL.at([0.0, -8.0, 0.2]), 0.360),
                easy: [0.05, 0.05, -0.04],
                graze: [0.55, 0.35, -0.10],
                bow: 0.35,
                flag: 0.10,
                gaits: vec![
                    Gait {
                        name: "walk",
                        from: 0.0,
                        lands: [0.25, 0.75, 0.0, 0.5],
                        duty: 0.64,
                        lift: 0.10,
                        bob: [0.010, 2.0, 0.32],
                        rock: [-0.012, 2.0, 0.05],
                        arch: [0.0, 0.0],
                        sway: 0.030,
                        rush: 0.0,
                        stride: 1.0,
                        tip: 1.0,
                    },
                    Gait {
                        name: "trot",
                        from: 0.45,
                        lands: [0.5, 1.0, 0.0, 0.5],
                        duty: 0.46,
                        lift: 0.14,
                        bob: [0.022, 2.0, 0.22],
                        rock: [0.0, 2.0, 0.0],
                        arch: [0.0, 0.0],
                        sway: 0.010,
                        rush: 0.1,
                        stride: 1.0,
                        tip: 1.0,
                    },
                    Gait {
                        name: "bound",
                        from: 1.70,
                        lands: [0.48, 0.42, 0.02, 0.0],
                        duty: 0.21,
                        lift: 0.22,
                        bob: [0.060, 1.0, 0.34],
                        rock: [0.100, 1.0, 0.10],
                        arch: [0.34, 0.93],
                        sway: 0.0,
                        rush: 0.6,
                        stride: 1.0,
                        tip: 1.0,
                    },
                ],
                size: 0.139,
                dog: None,
            }
            // Its trunk against its height, from a photograph from the side.
            .shorter_behind(0.20, 0.72),
        )
    }
}
