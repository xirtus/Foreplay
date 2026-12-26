//! The American red squirrel: two hundred and thirty grams of fur and temper,
//! with long fingers, curved claws and a tail as long as its trunk.
//!
//! Places are in millimetres of the living animal, coat and all, read off side
//! views whose scale the head gives (`tools/marks/squirrel.json`).

use crate::paws::{On, Paw, Row, Sheet, Skull};
use crate::plan::{Flesh, Gait, Plan, bone::*};
use crate::wild_coat::Wild;
use On::{Fore, Hind, Mid, Side};
use bevy_math::Vec3;
use foreplay_eyes::AnimalEye;

/// Drawn at eight times its size: the length of one millimetre.
pub(crate) const MM: f32 = 0.008;

const fn at([x, y, z]: [f32; 3]) -> [f32; 3] {
    [x * MM, y * MM, z * MM]
}

const fn row(on: On, a: [f32; 3], b: [f32; 3], ra: f32, rb: f32, wide: f32, soft: f32) -> Row {
    (on, at(a), at(b), ra * MM, rb * MM, wide, soft * MM)
}

#[rustfmt::skip]
const FLESH: &[Row] = &[
    // The trunk: a narrow chest and a back that rises in one bow to the loin.
    row(Mid(CHEST), [0.0, 52.0, 30.0], [0.0, 50.0, 2.0], 18.0, 20.5, 0.86, 7.0),
    row(Mid(CHEST), [0.0, 45.0, 38.0], [0.0, 39.0, 14.0], 13.0, 14.0, 0.95, 7.0),
    row(Mid(CHEST), [0.0, 60.0, 20.0], [0.0, 65.0, 0.0], 12.5, 13.0, 1.05, 8.0),
    row(Mid(LOIN), [0.0, 51.0, 2.0], [0.0, 53.0, -30.0], 21.0, 25.5, 0.92, 6.0),
    row(Mid(LOIN), [0.0, 66.0, 0.0], [0.0, 71.0, -28.0], 13.0, 14.0, 1.20, 8.0),
    row(Mid(PELVIS), [0.0, 53.0, -29.0], [0.0, 38.0, -53.0], 25.0, 21.0, 0.98, 6.0),
    row(Mid(PELVIS), [0.0, 63.0, -36.0], [0.0, 36.0, -62.0], 15.5, 13.0, 1.15, 8.0),
    // The tail rises behind the back, and its end curls away again.
    row(Mid(TAIL), [0.0, 34.0, -66.0], [0.0, 40.0, -85.0], 8.0, 5.4, 1.00, 5.0),
    row(Mid(TAIL), [0.0, 40.0, -85.0], [0.0, 58.0, -99.0], 5.4, 4.6, 1.00, 2.0),
    row(Mid(TAIL), [0.0, 58.0, -99.0], [0.0, 82.0, -100.0], 4.6, 4.0, 1.00, 2.0),
    row(Mid(TAIL), [0.0, 82.0, -100.0], [0.0, 104.0, -89.0], 4.0, 3.4, 1.00, 2.0),
    row(Mid(TAIL), [0.0, 104.0, -89.0], [0.0, 119.0, -91.0], 3.4, 2.8, 1.00, 2.0),
    row(Mid(TAIL), [0.0, 119.0, -91.0], [0.0, 127.0, -103.0], 2.8, 2.0, 1.00, 2.0),
    // A short, thick neck.
    row(Mid(CHEST), [0.0, 55.0, 26.0], [0.0, 62.0, 34.0], 18.0, 17.0, 0.90, 7.0),
    row(Mid(NECK), [0.0, 60.0, 30.0], [0.0, 67.0, 37.0], 19.0, 18.5, 0.95, 5.0),
    row(Mid(NAPE), [0.0, 67.0, 37.0], [0.0, 73.0, 42.0], 18.5, 16.0, 1.00, 4.0),
    // Strong forelegs that climb.
    row(Fore(0), [7.5, 67.0, 18.0], [12.5, 51.0, 34.0], 10.5, 11.0, 0.62, 7.0),
    row(Fore(1), [12.5, 51.0, 34.0], [15.0, 38.0, 14.0], 10.5, 8.5, 0.78, 6.0),
    row(Fore(2), [15.0, 38.0, 14.0], [13.5, 12.5, 30.0], 7.4, 4.0, 0.92, 4.0),
    row(Fore(3), [13.5, 12.5, 30.0], [13.0, 5.0, 36.0], 3.8, 3.4, 1.15, 1.6),
    // The thigh that throws it from tree to tree.
    row(Hind(1), [13.0, 48.0, -44.0], [19.0, 39.0, -16.0], 21.5, 15.5, 0.58, 5.0),
    row(Hind(1), [13.0, 36.0, -52.0], [17.0, 27.0, -36.0], 16.0, 12.5, 0.68, 5.0),
    row(Hind(2), [18.5, 36.0, -16.0], [17.0, 20.0, -39.0], 12.0, 8.0, 0.74, 5.0),
    row(Hind(2), [17.0, 20.0, -39.0], [16.0, 10.0, -50.0], 8.0, 4.6, 0.90, 2.0),
];

/// The head, solved from sixteen photographs of living squirrels as one shape
/// with a mean miss of 4 pixels, its outline from six side views.
#[rustfmt::skip]
pub(crate) const SKULL: Skull = Skull {
    big: 0.92 * MM,
    tip: [3.5, 9.0],
    nose: [69.0 * MM, 90.0 * MM],
    lean: 0.34,
    rows: &[
    // The brain case, and the flat broad forehead.
    (Mid(HEAD), [0.0, -47.0, 17.8], [0.0, -30.0, 20.6], 11.2, 10.4, 1.16, 7.0),
    (Mid(HEAD), [0.0, -38.0, 22.5], [0.0, -17.0, 19.6], 9.0, 7.7, 1.30, 7.0),
    // The bridge falls in one bow to the nose.
    (Mid(HEAD), [0.0, -17.0, 19.6], [0.0, -2.5, 11.4], 7.6, 5.0, 1.18, 4.0),
    // The muzzle: short, deep and blunt.
    (Mid(HEAD), [0.0, -16.0, 8.5], [0.0, -4.0, 7.6], 7.4, 5.1, 1.04, 5.0),
    (Side(HEAD), [2.6, -3.0, 4.8], [3.7, -10.5, 4.4], 3.4, 4.2, 1.0, 2.5),
    // A small chin well behind the lip, and a deep jaw.
    (Mid(HEAD), [0.0, -7.0, -1.0], [0.0, -18.0, -3.0], 3.1, 6.6, 1.35, 3.0),
    (Side(HEAD), [3.8, -17.0, 0.0], [7.6, -37.0, 0.5], 6.4, 10.4, 1.0, 5.0),
    (Side(HEAD), [5.0, -24.0, 7.0], [7.8, -42.0, 7.6], 7.0, 9.4, 1.0, 5.0),
    // The rim of the orbit and the cheekbone under the eye.
    (Side(HEAD), [6.0, -14.5, 19.2], [9.6, -27.0, 21.8], 2.0, 3.6, 1.0, 4.0),
    (Side(HEAD), [6.2, -12.0, 9.0], [11.0, -28.0, 8.6], 3.6, 5.0, 1.0, 4.0),
    // The fur of the cheeks and the throat.
    (Side(HEAD), [8.8, -41.0, 3.2], [8.8, -48.0, 6.0], 9.6, 10.4, 1.0, 6.0),
    (Mid(HEAD), [0.0, -22.0, -2.0], [0.0, -40.0, -1.0], 8.5, 12.0, 1.20, 6.0),
    // The nose: a bare tip between two commas.
    (Mid(HEAD), [0.0, -1.4, 9.8], [0.0, 0.4, 8.8], 3.3, 2.7, 1.40, 2.0),
    ],
};

/// The middle of the pupil on the skull, for the white ring of the coat.
pub(crate) const PUPIL: Vec3 = Vec3::new(15.1, 16.4, -19.6);

impl Plan {
    /// An American red squirrel.
    pub fn squirrel(seed: u64) -> Self {
        let mut plan = Self::pawed(
            seed,
            Sheet {
                name: "red squirrel",
                coat: Wild::Squirrel,
                sight: AnimalEye::Squirrel,
                spine: [
                    at([0.0, 73.0, -34.0]),
                    at([0.0, 69.0, -2.0]),
                    at([0.0, 61.0, 26.0]),
                    at([0.0, 67.0, 38.0]),
                    SKULL.at([0.0, -46.0, 20.0]),
                    SKULL.at([0.0, 3.5, 9.0]),
                ],
                rump: at([0.0, 48.0, -61.0]),
                ear: [SKULL.at([11.6, -46.0, 20.0]), SKULL.at([11.6, -51.0, 37.0])],
                ear_cup: [0.36, 2.60],
                tail: [at([0.0, 34.0, -66.0]), at([0.0, 127.0, -99.0])],
                fore: [
                    at([7.0, 71.0, 13.0]),
                    at([12.0, 53.0, 36.0]),
                    at([15.0, 39.0, 11.0]),
                    at([13.5, 12.0, 30.0]),
                    at([13.0, 4.6, 36.0]),
                    at([13.0, 0.0, 50.0]),
                ],
                hind: [
                    at([10.5, 51.0, -44.0]),
                    at([19.0, 41.0, -10.0]),
                    at([16.0, 8.5, -51.0]),
                    at([17.0, 4.6, -20.0]),
                    at([18.0, 0.0, -2.0]),
                ],
                sole: true,
                paws: [
                    Paw {
                        toes: 4,
                        wide: 16.0 * MM,
                        toe: 1.5 * MM,
                        claw: 5.0 * MM,
                    },
                    Paw {
                        toes: 5,
                        wide: 19.5 * MM,
                        toe: 1.65 * MM,
                        claw: 5.0 * MM,
                    },
                ],
                flesh: FLESH,
                head: SKULL.head(),
                mask: None,
                cuts: Vec::new(),
                mouth: SKULL.at([0.0, -4.0, -1.5]),
                nostril: (SKULL.at([2.3, 2.2, 8.4]), 0.62 * MM),
                lips: (
                    [SKULL.at([0.0, -3.6, 1.0]), SKULL.at([0.0, -5.4, 0.6])],
                    0.18 * MM,
                ),
                eye: SKULL.at([10.6, -22.4, 15.9]),
                eye_radius: 5.1 * MM,
                gaze: [0.830, 0.10, 0.55],
                // At the size it is drawn.
                mass: 0.23 * 512.0,
                lean: 0.0,
                ribs: 13,
                whiskers: (SKULL.at([0.0, -7.5, 5.5]), 60.0 * MM),
                easy: [0.05, 0.05, -0.36],
                graze: [0.95, 0.15, -0.20],
                bow: 4.0,
                flag: 0.25,
                gaits: vec![
                    Gait {
                        name: "walk",
                        from: 0.0,
                        lands: [0.25, 0.75, 0.0, 0.5],
                        duty: 0.62,
                        lift: 0.09,
                        bob: [0.012, 2.0, 0.10],
                        rock: [0.020, 2.0, 0.10],
                        arch: [0.06, 0.95],
                        sway: 0.05,
                        rush: 0.0,
                        stride: 0.95,
                        tip: 0.45,
                    },
                    // It goes in bounds: both hands, then both feet beyond them.
                    Gait {
                        name: "bound",
                        from: 0.50,
                        lands: [0.50, 0.44, 0.02, 0.0],
                        duty: 0.27,
                        lift: 0.14,
                        bob: [0.050, 1.0, 0.34],
                        rock: [0.070, 1.0, 0.10],
                        arch: [0.22, 0.93],
                        sway: 0.0,
                        rush: 0.4,
                        stride: 1.15,
                        tip: 0.45,
                    },
                    Gait {
                        name: "gallop",
                        from: 2.40,
                        lands: [0.52, 0.40, 0.04, 0.0],
                        duty: 0.18,
                        lift: 0.17,
                        bob: [0.080, 1.0, 0.34],
                        rock: [0.110, 1.0, 0.10],
                        arch: [0.32, 0.93],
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
        plan.undress(0.0022);
        // The tail runs in one smooth bow through the places of its rows.
        let rows: Vec<Flesh> = plan.flesh.extract_if(.., |f| f.bone == TAIL).collect();
        let mut line: Vec<([f32; 3], f32)> = rows.iter().map(|f| (f.a.to_array(), f.ra)).collect();
        line.extend(rows.last().map(|f| (f.b.to_array(), f.rb)));
        for w in crate::elk::curve(&line, 5).windows(2) {
            let ((a, ra), (b, rb)) = (w[0], w[1]);
            plan.flesh.push(Flesh {
                bone: TAIL,
                a,
                b,
                ra,
                rb,
                wide: 1.0,
                soft: 0.6 * MM,
                flush: false,
            });
        }
        plan
    }
}
