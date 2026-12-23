// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What real adults of one height and weight measure.
//!
//! The scan basis gives heavy people round bellies on thin legs, and women
//! wide hips and waists. These slider amounts bring its average body to the
//! average of the 1,986 women and 4,082 men of the 2012 US Army survey
//! (ANSUR II, public domain) of the same height and weight: tape sizes,
//! breadths and depths of trunk and limbs. Soldiers are fitter than most, so
//! the waist aims 1.5 cm wider than theirs and strong corrections are held
//! back.

use crate::body_shape::{BodyArea as A, BodyShape};

/// Body mass index of each column below.
const INDEX: [f32; 6] = [19.0, 22.0, 25.0, 28.0, 32.0, 36.0];

type Row = (A, [f32; 6]);

const WOMEN: [Row; 13] = [
    (A::ShoulderWidth, [-1.0, -0.8, -0.5, -0.2, 0.0, 0.2]),
    (A::Neck, [0.3, 0.6, 0.8, 1.0, 1.2, 1.4]),
    (A::Ribcage, [0.1, -0.1, -0.3, -0.4, -0.7, -0.9]),
    (A::Back, [0.2, 0.1, -0.1, -0.3, -0.5, -0.6]),
    (A::Waist, [-0.4, -0.7, -0.9, -1.0, -1.1, -1.1]),
    (A::Belly, [-0.1, -0.3, -0.4, -0.5, -0.7, -0.7]),
    (A::Hips, [-1.4, -1.5, -1.5, -1.4, -1.4, -1.4]),
    (A::Buttocks, [0.1, 0.0, 0.1, 0.2, 0.3, 0.5]),
    (A::Thighs, [-0.2, -0.1, 0.1, 0.1, 0.3, 0.6]),
    (A::Calves, [0.3, 0.3, 0.3, 0.3, 0.3, 0.3]),
    (A::UpperArms, [-0.8, -0.8, -0.8, -0.6, -0.5, -0.3]),
    (A::Forearms, [0.5, 0.6, 0.6, 0.6, 0.5, 0.5]),
    (A::LegLength, [-0.1, -0.2, -0.3, -0.5, -0.6, -0.8]),
];

const MEN: [Row; 13] = [
    (A::ShoulderWidth, [-0.8, -0.4, 0.0, 0.5, 1.0, 1.3]),
    (A::Neck, [-1.6, -1.2, -0.8, -0.2, 0.3, 0.7]),
    (A::Ribcage, [-0.3, -0.1, -0.2, -0.2, -0.3, -0.4]),
    (A::Back, [0.2, 0.5, 0.5, 0.4, 0.4, 0.3]),
    (A::Waist, [0.5, 0.2, 0.0, -0.1, -0.2, -0.2]),
    (A::Belly, [0.1, 0.1, -0.1, -0.2, -0.4, -0.6]),
    (A::Hips, [0.6, 0.4, 0.2, 0.1, 0.0, -0.3]),
    (A::Buttocks, [0.0, 0.1, 0.1, 0.1, 0.1, 0.1]),
    (A::Thighs, [0.7, 0.5, 0.5, 0.7, 0.9, 0.9]),
    (A::Calves, [0.3, 0.3, 0.3, 0.3, 0.3, 0.3]),
    (A::UpperArms, [0.8, 0.1, 0.0, 0.1, 0.1, 0.1]),
    (A::Forearms, [0.2, 0.0, 0.0, 0.1, 0.1, 0.0]),
    (A::LegLength, [0.3, 0.3, 0.3, 0.3, 0.2, 0.1]),
];

/// What the scan body has to weigh so that it weighs right afterwards.
const MASS: [[f32; 6]; 2] = [
    [1.034, 1.034, 1.025, 1.030, 1.040, 1.040],
    [0.960, 0.968, 0.972, 0.970, 0.976, 0.988],
];

fn read(row: &[f32; 6], index: f32) -> f32 {
    let i = INDEX[1..5].iter().filter(|&&x| index >= x).count();
    let t = ((index - INDEX[i]) / (INDEX[i + 1] - INDEX[i])).clamp(0.0, 1.0);
    row[i] + (row[i + 1] - row[i]) * t
}

/// The amounts for this sex (0 woman to 1 man), height (metres) and mass
/// (kg), and the factor on the mass of the scan body under them.
pub(crate) fn correction(sex: f32, height_m: f32, mass_kg: f32) -> (BodyShape, f32) {
    let index = mass_kg / height_m.powi(2);
    let sex = sex.clamp(0.0, 1.0);
    let mut shape = BodyShape::SCAN;
    for (rows, share) in [(&WOMEN, 1.0 - sex), (&MEN, sex)] {
        for (area, row) in rows {
            let amount = share * read(row, index);
            shape.set(*area, shape.get(*area) + amount);
        }
    }
    let mass = (1.0 - sex) * read(&MASS[0], index) + sex * read(&MASS[1], index);
    (shape, mass)
}
