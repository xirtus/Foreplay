//! The lynx: fifty-two centimetres at the shoulder and higher behind, with
//! feet like snowshoes, ear tufts, a ruff and hardly any tail.

use crate::cat_coat::Cat;
use crate::cats::{LYNX, Worn};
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
    (Mid(CHEST), [0.0, 0.458, 0.201], [0.0, 0.497, 0.251], 0.107, 0.097, 0.72, 0.030),
    (Mid(NECK), [0.0, 0.497, 0.251], [0.0, 0.549, 0.295], 0.097, 0.086, 0.76, 0.030),
    (Mid(NAPE), [0.0, 0.549, 0.295], [0.0, 0.602, 0.358], 0.086, 0.070, 0.84, 0.030),
    // Shoulder blade, upper arm and forearm.
    (Fore(0), [0.040, 0.536, 0.149], [0.060, 0.416, 0.231], 0.038, 0.042, 0.62, 0.060),
    (Fore(1), [0.058, 0.416, 0.231], [0.060, 0.322, 0.169], 0.042, 0.042, 0.64, 0.060),
    (Fore(1), [0.052, 0.432, 0.149], [0.060, 0.315, 0.156], 0.043, 0.038, 0.60, 0.040),
    (Fore(2), [0.062, 0.302, 0.183], [0.060, 0.198, 0.186], 0.043, 0.033, 0.88, 0.022),
    (Fore(2), [0.060, 0.198, 0.186], [0.057, 0.101, 0.186], 0.033, 0.026, 0.96, 0.004),
    (Fore(3), [0.057, 0.101, 0.186], [0.056, 0.039, 0.194], 0.026, 0.026, 1.04, 0.004),
    // Thigh, shin and the long foot.
    (Hind(1), [0.048, 0.450, -0.273], [0.062, 0.367, -0.189], 0.052, 0.047, 0.68, 0.060),
    (Hind(1), [0.050, 0.445, -0.279], [0.066, 0.319, -0.244], 0.055, 0.039, 0.74, 0.050),
    (Hind(2), [0.063, 0.348, -0.172], [0.064, 0.260, -0.231], 0.036, 0.034, 0.76, 0.040),
    (Hind(2), [0.064, 0.260, -0.231], [0.060, 0.189, -0.304], 0.035, 0.026, 0.86, 0.006),
    (Hind(3), [0.062, 0.182, -0.305], [0.060, 0.042, -0.279], 0.027, 0.025, 1.02, 0.006),
    // A stub of a tail.
    (Mid(TAIL), [0.0, 0.484, -0.326], [0.0, 0.419, -0.348], 0.023, 0.019, 1.00, 0.020),
];

/// The skin under the ruff, in the face's millimetres: wide behind the cheeks,
/// and drawn down to a point on either side of the throat.
#[rustfmt::skip]
const RUFF: &[Row] = &[
    (Side(HEAD), [42.0, -100.0, 72.0], [50.0, -94.0, 44.0], 17.0, 20.0, 1.0, 16.0),
    (Side(HEAD), [50.0, -94.0, 44.0], [53.0, -88.0, 6.0], 20.0, 21.0, 1.0, 14.0),
    (Side(HEAD), [53.0, -88.0, 6.0], [49.0, -78.0, -34.0], 21.0, 14.0, 1.0, 12.0),
    (Side(HEAD), [49.0, -78.0, -34.0], [45.0, -73.0, -62.0], 14.0, 5.0, 1.0, 10.0),
];

/// Its head on the body as that is drawn, how far the nose points down, and
/// where the tip of the nose is carried, up and ahead.
const BIG: f32 = 1.30;
const LEAN: f32 = 0.26;
const NOSE: [f32; 2] = [0.547, 0.483];

impl Plan {
    /// A lynx, spotted red brown in summer light.
    pub fn lynx(seed: u64) -> Self {
        // Its face is solved in its own millimetres; the body is drawn larger.
        let skull = Skull {
            rows: &[],
            big: 0.001 * BIG,
            tip: [LYNX.tip[1], LYNX.tip[2]],
            nose: NOSE,
            lean: LEAN,
        };
        let head = Worn::new(Cat::Lynx, Cat::Lynx.face(), &skull, BIG);
        let back = skull.at(Self::poll(&LYNX));
        Self::pawed(
            seed,
            Sheet {
                name: "lynx",
                coat: Wild::Cat(Cat::Lynx),
                sight: AnimalEye::Lynx,
                spine: [
                    [0.0, 0.539, -0.240],
                    [0.0, 0.536, -0.006],
                    [0.0, 0.484, 0.208],
                    [0.0, 0.550, 0.292],
                    back,
                    skull.at(LYNX.tip),
                ],
                rump: [0.0, 0.487, -0.326],
                ear: head.ear,
                ear_cup: LYNX.cup,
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
                    [0.066, 0.361, -0.136],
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
                head: head.nose.into_iter().chain(skull.place(RUFF)).collect(),
                mask: Some(head.mask),
                cuts: head.cuts,
                mouth: skull.at([0.0, LYNX.lip[1] - 14.0, LYNX.lip[2] - 6.0]),
                nostril: head.nostril,
                lips: head.lips,
                eye: head.eye,
                eye_radius: LYNX.ball * skull.big,
                gaze: [0.40, 0.04, 0.92],
                mass: 16.0,
                lean: 0.20,
                ribs: 13,
                whiskers: head.whiskers,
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
                size: 0.88,
                dog: None,
            },
        )
    }
}
