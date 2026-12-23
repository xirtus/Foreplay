// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! How a face follows the body it sits on: estrogen, testosterone, age, body
//! fat and muscle.
//!
//! A [`FaceBuild`] says how someone is built. [`FaceBuild::shift_to`] gives
//! the change from one build to another as a [`FaceShift`], which goes on top
//! of a finished face. The person stays themselves, and a face at its own
//! build does not change at all.
//!
//! Half of the way between the average scanned woman and man
//! ([`FaceRange`](crate::face_range::FaceRange)) belongs to each hormone, and
//! each has effects of its own on top: testosterone builds the brow ridge,
//! jaw, chin, nose, larynx and beard, estrogen fills the lips and cheeks and
//! keeps the eyes open and the chin small.

use bevy_math::Vec3;
use foreplay_people::scan_face::IDENTITY;
use foreplay_people::basis::Basis;
use foreplay_people::{Person, PersonRecipe, ScanFaces};

use crate::face_control::FaceControls;
use crate::face_range::FaceRange;
use crate::face_sculpt::{MEAN_HEIGHT_CM, SCULPT_CONTROLS};
use crate::face_space::FaceParams;

/// Typical levels, 0 .. 1.
const WOMAN: (f32, f32) = (0.80, 0.15);
const MAN: (f32, f32) = (0.20, 0.80);
/// Typical body fat.
const FAT: (f32, f32) = (0.27, 0.18);

/// What testosterone alone does from none to a full dose.
const TESTOSTERONE: [(&str, f32); 14] = [
    ("brow_ridge", 0.9),
    ("brow_up", -0.35),
    ("brow_thick", 0.5),
    ("brow_dense", 0.3),
    ("eye_open", -0.15),
    ("jaw_width", 0.45),
    ("jaw_corner", 0.45),
    ("jaw_height", 0.35),
    ("chin_width", 0.4),
    ("nose_scale", 0.3),
    ("upper_lip_height", -0.25),
    ("lower_lip_height", -0.25),
    ("adams_apple", 1.0),
    ("neck_width", 0.15),
];

/// What estrogen alone does from none to a full dose.
const ESTROGEN: [(&str, f32); 13] = [
    ("upper_lip_height", 0.35),
    ("lower_lip_height", 0.35),
    ("cheek_front", 0.35),
    ("cheek_apple", 0.35),
    ("cheek_up", 0.25),
    ("eye_open", 0.1),
    ("eye_scale", 0.12),
    ("brow_up", 0.3),
    ("brow_arch", 0.35),
    ("brow_thick", -0.2),
    ("forehead_round", 0.35),
    ("jaw_corner", -0.25),
    ("chin_width", -0.35),
];

/// What a strong build does: chewing muscles and neck.
const MUSCLE: [(&str, f32); 3] = [("jaw_corner", 0.4), ("neck_width", 0.7), ("jaw_back", 0.3)];

/// How a person is built, as far as their face shows it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceBuild {
    /// 0 .. 1; a typical woman has 0.80, a typical man 0.20.
    pub estrogen: f32,
    /// 0 .. 1; a typical woman has 0.15, a typical man 0.80.
    pub testosterone: f32,
    /// Adults only: 18 .. 95.
    pub age_years: f32,
    /// Body fat fraction, 0.05 .. 0.5.
    pub body_fat: f32,
    /// Muscle mass against the average (1).
    pub muscle: f32,
}

/// The change from one build to another.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceShift {
    /// Change of the scanned head's numbers ([`ScanFaces`]).
    pub scan: [f32; IDENTITY],
    /// Change of the sliders.
    pub controls: FaceControls,
    /// Change towards a man's skin and hair, -1 .. 1.
    pub sex: f32,
    /// Change of the beard's stubble.
    pub stubble: f32,
    /// Change of the lips' colour.
    pub lip_colour: f32,
    /// Change of the age, years.
    pub years: f32,
}

impl FaceBuild {
    /// The average adult of a sex (0 woman .. 1 man), 30 years old.
    #[must_use]
    pub fn typical(sex: f32) -> Self {
        let mix = |(w, m): (f32, f32)| w + (m - w) * sex.clamp(0.0, 1.0);
        Self {
            estrogen: mix((WOMAN.0, MAN.0)),
            testosterone: mix((WOMAN.1, MAN.1)),
            age_years: 30.0,
            body_fat: mix(FAT),
            muscle: 1.0,
        }
    }

    /// The build a recipe's own face already has.
    #[must_use]
    pub fn of(recipe: &PersonRecipe) -> Self {
        Self {
            age_years: crate::people_bridge::natural_age(recipe),
            body_fat: recipe.body_fat,
            muscle: recipe.muscle,
            ..Self::typical(recipe.sex)
        }
    }

    /// Where the hormones put this face between the average woman (0) and man
    /// (1). Both low or both high end up between the two.
    #[must_use]
    pub fn sex(&self) -> f32 {
        let t = (self.testosterone - WOMAN.1) / (MAN.1 - WOMAN.1);
        let e = (self.estrogen - WOMAN.0) / (MAN.0 - WOMAN.0);
        0.5 * (t + e)
    }

    fn age_step(&self) -> f32 {
        ((self.age_years.clamp(18.0, 95.0) - 32.0) / 43.0).clamp(-0.25, 1.2)
    }

    /// Fat in the face beyond what is typical for these hormones.
    fn weight(&self) -> f32 {
        let typical = FAT.0 + (FAT.1 - FAT.0) * self.sex().clamp(0.0, 1.0);
        (0.9 * (self.body_fat - typical) / 0.2).clamp(-0.7, 1.2)
    }

    /// What turns a face of this build into the same person's at `to`.
    #[must_use]
    pub fn shift_to(&self, to: &Self) -> FaceShift {
        let sex = to.sex() - self.sex();
        let woman = FaceRange::default().face();
        let man = FaceRange { sex: 1.0, ..FaceRange::default() }.face();
        let mut scan = [0.0; IDENTITY];
        if let (Some(w), Some(m)) = (&woman.scan, &man.scan) {
            scan = std::array::from_fn(|i| (m[i] - w[i]) * sex);
        }
        // A heavy build is about ten points of body mass index up.
        for (s, w) in scan.iter_mut().zip(&ScanFaces::builtin().weight) {
            *s += w * 9.0 * (to.weight() - self.weight());
        }
        let mut controls = FaceControls::default();
        for name in SCULPT_CONTROLS {
            let at = |f: &crate::face_form::FormMix| f.sculpt.get(name).unwrap_or(0.0);
            controls.add(name, (at(&man) - at(&woman)) * sex);
        }
        let mut add = |table: &[(&'static str, f32)], amount: f32| {
            for (name, v) in table {
                controls.add(name, v * amount);
            }
        };
        let t = to.testosterone - self.testosterone;
        add(&TESTOSTERONE, t);
        add(&ESTROGEN, to.estrogen - self.estrogen);
        add(&MUSCLE, to.muscle.clamp(0.4, 2.0) - self.muscle.clamp(0.4, 2.0));
        add(&crate::face_range::AGED, to.age_step() - self.age_step());
        add(&crate::face_range::HEAVY, to.weight() - self.weight());
        FaceShift {
            scan,
            controls,
            sex,
            stubble: 0.7 * t,
            lip_colour: 0.35 * (to.estrogen - self.estrogen),
            years: to.age_years - self.age_years,
        }
    }
}

impl FaceShift {
    /// No change.
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.controls.is_neutral() && self.years == 0.0 && self.scan.iter().all(|s| *s == 0.0)
    }

    /// The scanned head's part of the change per vertex of the people basis,
    /// metres at the scan's mean height. Carry it to other meshes with
    /// [`HeadCarry`](crate::people_bridge::HeadCarry).
    #[must_use]
    pub fn head_offsets(&self) -> Vec<[f32; 3]> {
        let mut out = vec![[0.0; 3]; Basis::builtin().base.len()];
        ScanFaces::builtin().identity.add_into(&mut out, &self.scan, 1.0);
        out
    }

    /// Changes a game person's face. Use it once, when the rest of the person
    /// is made.
    ///
    /// # Errors
    /// If the face rig cannot be built.
    pub fn apply(&self, person: &mut Person) -> Result<(), crate::FaceRigError> {
        if self.is_none() {
            return Ok(());
        }
        let k = person.rest_height() / (MEAN_HEIGHT_CM * 0.01);
        let head: Vec<[f32; 3]> =
            self.head_offsets().iter().map(|&d| (Vec3::from(d) * k).to_array()).collect();
        person.add_rest_offsets(&head);
        self.controls.apply(person)
    }

    /// Changes skin, brows, beard and lips to match.
    pub fn apply_params(&self, params: &mut FaceParams) {
        params.sex_spectrum = (params.sex_spectrum + self.sex).clamp(0.0, 1.0);
        params.stubble = (params.stubble + self.stubble).clamp(0.0, 1.0);
        params.lip_colour = (params.lip_colour + self.lip_colour).max(0.0);
        params.age_years = (params.age_years + self.years).clamp(18.0, 95.0);
        self.controls.apply_params(params);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_name_real_controls() {
        for (name, _) in TESTOSTERONE.iter().chain(&ESTROGEN).chain(&MUSCLE) {
            assert!(FaceControls::default().set(name, 1.0), "{name}");
        }
    }

    #[test]
    fn a_face_at_its_own_build_stays_as_it_is() {
        for sex in [0.0, 0.4, 1.0] {
            let b = FaceBuild::typical(sex);
            assert!((b.sex() - sex).abs() < 1e-5);
            assert!(b.shift_to(&b).is_none());
        }
    }

    #[test]
    fn there_and_back_is_no_change() {
        let (w, m) = (FaceBuild::typical(0.0), FaceBuild::typical(1.0));
        let (there, back) = (w.shift_to(&m), m.shift_to(&w));
        for (a, b) in there.scan.iter().zip(&back.scan) {
            assert!((a + b).abs() < 1e-5);
        }
        let mut sum = there.controls.clone();
        sum.add_from(&back.controls, 1.0);
        for c in crate::face_control::controls() {
            assert!(sum.get(c.name)[0].abs() < 1e-4, "{}", c.name);
        }
    }

    #[test]
    fn a_game_person_follows() {
        let recipe = PersonRecipe::woman(7, 1.66, 60.0);
        let mut p = crate::people_bridge::persona_person(&recipe).unwrap();
        let before = p.body.rest_positions.clone();
        let own = FaceBuild::of(&recipe);
        own.shift_to(&FaceBuild { testosterone: 1.0, age_years: 70.0, ..own }).apply(&mut p).unwrap();
        let mut most = 0.0_f32;
        for ((a, b), m) in p.body.rest_positions.iter().zip(&before).zip(&Basis::builtin().base) {
            let d = Vec3::from(*a).distance(Vec3::from(*b));
            assert!(d < 0.03 && (m[1] > 1.36 || d == 0.0), "{d} m at {m:?}");
            most = most.max(d);
        }
        assert!(most > 0.004);
    }

    #[test]
    fn small_steps_give_small_changes() {
        let mut last = FaceBuild::typical(0.0);
        for i in 1..=40 {
            let t = i as f32 / 40.0;
            let next = FaceBuild {
                testosterone: 0.15 + 0.65 * t,
                estrogen: 0.8 - 0.6 * t,
                age_years: 20.0 + 70.0 * t,
                body_fat: 0.1 + 0.35 * t,
                muscle: 0.6 + t,
            };
            let step = last.shift_to(&next);
            let most = crate::face_control::controls()
                .map(|c| step.controls.get(c.name)[0].abs())
                .fold(0.0, f32::max);
            assert!(i == 1 || most < 0.12, "step {i} jumps {most}");
            last = next;
        }
    }
}
