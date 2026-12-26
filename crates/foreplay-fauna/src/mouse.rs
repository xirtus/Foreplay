//! The house mouse: twenty grams. Drawn at sixteen times its size.
//!
//! Legs folded under a round body, long hind soles, a bare ringed tail. It
//! walks, trots and bounds; at this size every gait starts at a creep.

use crate::paws::{On, Paw, Row, Sheet, Skull};
use crate::plan::{Gait, Plan, bone::*};
use crate::wild_coat::Wild;
use On::{Fore, Hind, Mid, Side};
use foreplay_eyes::AnimalEye;

#[rustfmt::skip]
const FLESH: &[Row] = &[
    // The trunk without its fur: twenty grams of it, back and belly each a few
    // millimetres inside the outline that a photograph shows.
    (Mid(CHEST), [0.0, 0.330, 0.300], [0.0, 0.345, 0.040], 0.134, 0.168, 0.88, 0.10),
    (Mid(CHEST), [0.0, 0.280, 0.360], [0.0, 0.250, 0.180], 0.090, 0.092, 1.00, 0.10),
    // The back, one part from the withers to the tail, so that it runs in one
    // bow.
    (Mid(CHEST), [0.0, 0.400, 0.300], [0.0, 0.430, 0.060], 0.066, 0.084, 1.10, 0.10),
    (Mid(LOIN), [0.0, 0.430, 0.060], [0.0, 0.442, -0.120], 0.084, 0.092, 1.10, -0.10),
    (Mid(LOIN), [0.0, 0.442, -0.120], [0.0, 0.424, -0.290], 0.092, 0.092, 1.12, -0.10),
    (Mid(PELVIS), [0.0, 0.424, -0.290], [0.0, 0.330, -0.540], 0.092, 0.066, 1.15, -0.09),
    (Mid(LOIN), [0.0, 0.345, 0.040], [0.0, 0.342, -0.300], 0.168, 0.180, 0.98, 0.05),
    (Mid(PELVIS), [0.0, 0.342, -0.300], [0.0, 0.318, -0.500], 0.180, 0.122, 1.02, 0.05),
    (Mid(TAIL), [0.0, 0.320, -0.590], [0.0, 0.200, -0.800], 0.036, 0.029, 1.00, 0.05),
    (Mid(TAIL), [0.0, 0.200, -0.800], [0.0, 0.060, -2.150], 0.029, 0.010, 1.00, 0.01),
    (Mid(CHEST), [0.0, 0.335, 0.300], [0.0, 0.345, 0.420], 0.126, 0.116, 0.96, 0.09),
    (Mid(NECK), [0.0, 0.340, 0.380], [0.0, 0.340, 0.500], 0.134, 0.130, 1.00, 0.06),
    (Mid(NAPE), [0.0, 0.340, 0.500], [0.0, 0.345, 0.600], 0.130, 0.122, 1.12, 0.08),
    (Fore(0), [0.055, 0.418, 0.285], [0.090, 0.310, 0.358], 0.052, 0.055, 0.70, 0.08),
    (Fore(1), [0.094, 0.302, 0.352], [0.106, 0.216, 0.245], 0.048, 0.040, 0.90, 0.07),
    (Fore(2), [0.106, 0.216, 0.240], [0.098, 0.060, 0.345], 0.036, 0.020, 1.00, 0.05),
    (Fore(3), [0.098, 0.058, 0.345], [0.096, 0.028, 0.385], 0.020, 0.018, 1.15, 0.01),
    (Hind(1), [0.080, 0.350, -0.360], [0.130, 0.235, -0.230], 0.112, 0.070, 0.76, 0.10),
    (Hind(2), [0.138, 0.230, -0.240], [0.133, 0.130, -0.380], 0.058, 0.036, 0.92, 0.07),
    (Hind(2), [0.133, 0.130, -0.380], [0.130, 0.055, -0.480], 0.036, 0.024, 1.00, 0.02),
];

/// The head in millimetres of a living mouse, from the tip of its nose: bare
/// skin on the bone as a scan of a whole mouse of 28 g shows it (Digimouse,
/// University of Southern California), and that skull laid over photographs of
/// wild ones. The fur comes on top.
#[rustfmt::skip]
pub(crate) const SKULL: Skull = Skull {
    big: 0.016,
    tip: [-0.70, 0.84],
    nose: [0.300, 0.881],
    lean: 0.495,
    rows: &[
    // Brain case under half a millimetre of skin, forehead and a straight bridge.
    (Mid(HEAD), [0.0, -22.0, -1.6], [0.0, -14.5, -1.4], 5.7, 5.4, 1.12, 1.6),
    (Mid(HEAD), [0.0, -14.5, -1.4], [0.0, -9.0, -1.1], 5.4, 4.1, 0.98, 1.3),
    (Mid(HEAD), [0.0, -9.0, -0.9], [0.0, -4.0, -0.75], 3.9, 2.05, 0.92, 1.2),
    // The blunt end of the snout, furred all over.
    (Mid(HEAD), [0.0, -4.0, -0.7], [0.0, -1.7, -0.45], 2.05, 1.45, 1.30, 0.8),
    // The pads the whiskers grow from, and the lip under them.
    (Side(HEAD), [1.02, -2.4, -1.55], [1.45, -5.8, -2.45], 1.10, 1.85, 1.0, 0.8),
    (Side(HEAD), [1.35, -6.0, -1.5], [2.1, -11.0, -1.6], 1.50, 2.45, 1.0, 1.2),
    // Chin and lower jaw.
    (Mid(HEAD), [0.0, -4.8, -3.5], [0.0, -13.0, -4.3], 1.00, 3.45, 1.00, 1.1),
    (Mid(HEAD), [0.0, -13.0, -4.2], [0.0, -22.0, -5.0], 3.4, 4.2, 1.25, 1.6),
    // The jaw muscle, over the cheekbone.
    (Side(HEAD), [3.0, -12.5, -2.0], [4.0, -20.0, -2.2], 2.9, 3.7, 1.0, 1.7),
    // The small bare nose, low in the front of the snout.
    (Mid(HEAD), [0.0, -1.1, -0.70], [0.0, -0.45, -0.70], 0.62, 0.50, 1.35, 0.4),
    ],
};

/// The same head in the measure its colours were laid out in.
pub(crate) const PAINT: Skull = Skull {
    big: 0.02019,
    tip: [0.0, 0.0],
    nose: SKULL.nose,
    lean: 0.30,
    rows: &[],
};

impl Plan {
    /// A house mouse, brown grey with a paler belly.
    pub fn mouse(seed: u64) -> Self {
        Self::pawed(
            seed,
            Sheet {
                name: "house mouse",
                coat: Wild::Mouse,
                sight: AnimalEye::Mouse,
                spine: [
                    [0.0, 0.490, -0.280],
                    [0.0, 0.475, 0.020],
                    [0.0, 0.385, 0.370],
                    [0.0, 0.400, 0.490],
                    [0.0, 0.415, 0.590],
                    [0.0, 0.300, 0.950],
                ],
                rump: [0.0, 0.385, -0.540],
                ear: [
                    SKULL.at([6.00, -22.60, 0.40]),
                    SKULL.at([10.95, -30.90, 11.30]),
                ],
                ear_cup: [0.43, 0.50],
                tail: [[0.0, 0.350, -0.570], [0.0, 0.060, -2.150]],
                // Shoulder blade 11, humerus 10.5, forearm 12.5, femur 14 and
                // shin 17.5 mm from joint to joint: Digimouse again.
                fore: [
                    [0.045, 0.437, 0.276],
                    [0.096, 0.300, 0.370],
                    [0.112, 0.213, 0.225],
                    [0.098, 0.056, 0.345],
                    [0.096, 0.022, 0.390],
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
                mouth: SKULL.at([0.00, -3.26, -3.75]),
                nostril: (SKULL.at([0.53, -0.64, -0.11]), 0.0034),
                lips: (
                    [
                        SKULL.at([0.00, -3.15, -2.95]),
                        SKULL.at([0.00, -7.07, -3.85]),
                    ],
                    0.0030,
                ),
                eye: SKULL.at([4.30, -13.0, 1.90]),
                eye_radius: 0.0265,
                gaze: [0.88, 0.30, 0.37],
                mass: 0.020 * 4096.0,
                lean: 0.0,
                ribs: 13,
                whiskers: (SKULL.at([0.00, -3.50, 0.10]), 0.340),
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
                size: 1.0 / 16.0,
                dog: None,
            }
            // Its trunk against its height, from a photograph from the side.
            .shorter_behind(0.20, 0.72),
        )
    }
}
