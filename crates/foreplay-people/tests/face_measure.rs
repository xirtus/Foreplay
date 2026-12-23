// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The midsagittal landmarks a generated Person can be measured with, and the
//! `ScanFeature` sliders that move them. The reference numbers these mirror
//! live in `docs/people/reference-face-measurements.md`.

use foreplay_people::{FaceLandmark, FaceMeasure, Person, PersonRecipe, ScanFaces, ScanFeature};

fn scan_recipe(sex: f32) -> PersonRecipe {
    PersonRecipe {
        seed: 1,
        sex,
        face_variety: 0.0,
        sculpted_head: 0.0,
        head_size: 0.0,
        scan_face: 1.0,
        ..PersonRecipe::woman(1, 1.70, 62.0)
    }
}

fn mean_scanned(sex: f32) -> Person {
    let face = ScanFaces::builtin().average(sex, [1.0; 4]);
    Person::with_scan_face(&scan_recipe(sex), &face).unwrap()
}


#[test]
fn midsagittal_landmarks_are_ordered_and_plausible() {
    for sex in [0.0f32, 1.0] {
        let p = mean_scanned(sex);
        let m = FaceMeasure::of_person(&p).unwrap();
        assert_eq!(
            m,
            FaceMeasure::measure(&p.body.rest_positions, p.triangles()).unwrap()
        );
        // Top to bottom, each next landmark lower than the one before.
        for w in FaceLandmark::ALL.windows(2) {
            let a = m.point(w[0])[1];
            let b = m.point(w[1])[1];
            assert!(a > b, "{:?} must be above {:?}", w[0], w[1]);
        }
        // The nose tip is the most forward landmark; the chin is forward of
        // the nasion plane and of the lip groove.
        let z = |l| m.point(l)[2];
        for l in FaceLandmark::ALL {
            assert!(
                z(FaceLandmark::Pronasale) > z(l) - 1e-6,
                "{l:?} pokes ahead of the tip"
            );
        }
        assert!(z(FaceLandmark::Pogonion) > z(FaceLandmark::Sublabiale));
        assert!(z(FaceLandmark::Glabella) > z(FaceLandmark::Nasion));
        assert!(z(FaceLandmark::Pronasale) > z(FaceLandmark::Subnasale));
        // Population-scale sanity: adult face height and nose length in mm.
        assert!(
            (110.0..140.0).contains(&m.facial_height_mm()),
            "{}",
            m.facial_height_mm()
        );
        assert!(
            (45.0..62.0).contains(&m.nasal_length_mm()),
            "{}",
            m.nasal_length_mm()
        );
        assert!(m.face_width_m > 0.11 && m.face_width_m < 0.16);
        assert!(m.jaw_width_m > 0.08 && m.jaw_width_m < 0.15);
        assert!(m.face_width_m > m.jaw_width_m);
        assert!(m.alar_base_width_m > 0.015 && m.alar_base_width_m < 0.055);
    }
}

#[test]
fn the_measurement_is_neutral_and_deterministic() {
    let mut p = mean_scanned(0.0);
    let before = FaceMeasure::of_person(&p).unwrap();
    assert_eq!(before, FaceMeasure::of_person(&p).unwrap());
    p.set_face(&foreplay_people::Expression::BigSmile.muscles());
    assert_ne!(
        p.rest_skin(),
        p.body.rest_positions,
        "expression must move the skin"
    );
    assert_eq!(
        FaceMeasure::of_person(&p).unwrap(),
        before,
        "measurements are on the neutral rest skin"
    );
    let other = mean_scanned(1.0);
    assert!(
        FaceMeasure::of_person(&other).unwrap() != before,
        "the method tells woman and man apart"
    );
}

#[test]
fn scan_feature_sliders_move_the_measured_profile() {
    use ScanFeature as F;
    use foreplay_people::basis::Basis;
    let faces = ScanFaces::builtin();
    let mean = faces.average(0.0, [1.0; 4]);
    let basis = Basis::builtin();
    // Measure the basis head directly with the scan face added: the same
    // geometry a scanned Person starts from, without building its body.
    let at = |c: &[f32]| {
        let mut v = basis.base.clone();
        faces.add_into(&mut v, c, 1.0);
        FaceMeasure::measure(&v, &basis.triangles).unwrap()
    };
    let base = at(&mean);
    let delta = |f: F, pick: fn(&FaceMeasure) -> f32| -> f32 {
        let mut c = mean.clone();
        faces.shape(&mut c, &[(f, 2.0)]);
        pick(&at(&c)) - pick(&base)
    };
    // Each slider moves its own measured target. Thresholds are half of the
    // +2 SD changes recorded in the reference report's slider table.
    assert!(delta(F::FaceWidth, |m| m.face_width_m * 1000.0).abs() > 2.0);
    assert!(delta(F::JawWidth, |m| m.jaw_width_m * 1000.0) > 1.0);
    assert!(delta(F::NoseTip, |m| m.nose_tip_projection_mm()) > 1.5);
    assert!(delta(F::NoseWidth, |m| m.nose_width_m * 1000.0) > 1.5);
}
