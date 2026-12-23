// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Build the six fitted reference presets and print their FaceMeasure.
//!
//!     cargo run --release -p foreplay-people --example face_reference_fit
//!
//! These are the shipped `.fpbody` presets (body scan + face + dense face
//! warp). The companion numbers for reference and fits are in
//! `docs/people/reference-face-fits.json`; this example shows what the Rust
//! `FaceMeasure` sees after the preset is reloaded.

use foreplay_people::body_fit::BodyPreset;
use foreplay_people::face_measure::FaceMeasure;

fn main() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/people/presets");
    for name in ["vicky", "mandy", "nicole", "jason", "james", "halloween"] {
        let path = format!("{root}/{name}.fpbody");
        let text = std::fs::read_to_string(&path).expect("preset text");
        let preset = BodyPreset::from_text(&text);
        assert!(preset.face.is_some(), "{name}: preset has no fitted face");
        assert!(preset.face_warp.is_some(), "{name}: preset has no warp");
        let person = preset.person(1).expect("build person");
        let m = FaceMeasure::of_person(&person).expect("face landmarks");
        println!(
            "{name}: facial {:.1} · upper/lower {:.2} · nasal {:.1} · tip {:.1} · brow {:.1} · chin {:.1} · nasofrontal {:.1}° · nasolabial {:.1}° · convexity {:.1}° · mentolabial {:.1}° · faceW {:.1} · jawW {:.1} · alar {:.1} · noseW {:.1} · bridgeW {:.1} · bridgeP {:.1}",
            m.facial_height_mm(),
            m.upper_face_to_lower_ratio(),
            m.nasal_length_mm(),
            m.nose_tip_projection_mm(),
            m.brow_ridge_mm(),
            m.chin_projection_mm(),
            m.nasofrontal_angle_deg(),
            m.nasolabial_angle_deg(),
            m.facial_convexity_deg(),
            m.mentolabial_angle_deg(),
            m.face_width_m * 1000.0,
            m.jaw_width_m * 1000.0,
            m.alar_base_width_m * 1000.0,
            m.nose_width_m * 1000.0,
            m.nasal_bridge_width_m * 1000.0,
            m.nasal_bridge_projection_m * 1000.0
        );

        // Landmark points relative to the nasion: up, forward (mm). Used by the
        // gate check in docs/people/reference-face-fits.md.
        let n = m.point(foreplay_people::face_measure::FaceLandmark::Nasion);
        print!("{name} landmarks:");
        for l in foreplay_people::face_measure::FaceLandmark::ALL {
            let p = m.point(l);
            print!(" {:.2},{:.2}", (p[1] - n[1]) * 1000.0, (p[2] - n[2]) * 1000.0);
        }
        println!();
    }
}
