// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The six fitted reference-face presets: text form, FaceWarp validation and
//! FaceMeasure after a full `BodyPreset::person` build.

use foreplay_people::body_fit::BodyPreset;
use foreplay_people::face_measure::FaceMeasure;
use foreplay_people::scan_face::FaceWarp;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/people/presets");
// (file stem, facial height in mm of the built Person — see reference-face-fits.json)
// 2026-12-23 sculpted-body refits (no wrap; from_text ignores the .fpwrap).
const PRESETS: [(&str, f32); 6] = [
    ("vicky", 122.75),
    ("mandy", 128.5),
    ("nicole", 128.5),
    ("jason", 145.5),
    ("james", 127.75),
    ("halloween", 118.5),
];

#[test]
fn six_reference_face_presets_load_and_measure() {
    for (name, facial_mm) in PRESETS {
        let text = std::fs::read_to_string(format!("{DIR}/{name}.fpbody")).expect("preset text");
        let preset = BodyPreset::from_text(&text);
        let face = preset.face.expect("fitted face vector");
        assert_eq!(face.len(), 170, "{name}");
        let warp = preset.face_warp.as_ref().expect("dense face warp");
        assert_eq!(warp.offsets.len(), FaceWarp::len(), "{name}");
        warp.validate().expect("valid warp");
        assert_eq!(
            BodyPreset::from_text(&preset.to_text()),
            preset,
            "{name}: text round trip"
        );

        let person = preset.person(1).expect("build person");
        let m = FaceMeasure::of_person(&person).expect("face landmarks");
        assert!(
            (m.facial_height_mm() - facial_mm).abs() < 1.0,
            "{name}: facial {:.1}, expected {facial_mm}",
            m.facial_height_mm()
        );
        assert!(m.face_width_m > 0.10 && m.face_width_m < 0.16, "{name}: face width");
    }
}

#[test]
fn a_warp_of_the_wrong_length_is_rejected() {
    let warp = FaceWarp {
        offsets: vec![[0.0; 3]; 3],
    };
    let err = FaceWarp::validate(&warp).expect_err("wrong length must fail");
    assert!(err.contains("expected"));
}
