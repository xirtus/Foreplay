// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Eye-socket benchmark: Persona's eyeballs on the six fitted face presets.
//!
//!     cargo run --release -p foreplay-persona --example face_socket_check
//!
//! Prints, per reference preset, the globe centres relative to the nasion
//! (from FaceMeasure), IPD, globe radius and the eyelid-opening extents of
//! Persona's eyeballs (people_face). Reference targets come from the
//! reference eye meshes (sphere fit) and are in `docs/people/reference-face-fits.json`.

use foreplay_people::body_fit::BodyPreset;
use foreplay_people::face_measure::{FaceLandmark, FaceMeasure};
use foreplay_persona::people_bridge::people_face;

fn main() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/people/presets");
    for name in ["vicky", "mandy", "nicole", "jason", "james", "halloween"] {
        let text = std::fs::read_to_string(format!("{root}/{name}.fpbody")).expect("preset");
        let preset = BodyPreset::from_text(&text);
        let person = preset.person(1).expect("build");
        let skin = person.rest_skin();
        let m = FaceMeasure::of_person(&person).expect("face");
        let nasion = m.point(FaceLandmark::Nasion);
        let face = match people_face(&person, &skin, [0.0, nasion[1], 3.0]) {
            Ok(f) => f,
            Err(e) => {
                println!("{name}: people_face failed: {e:?}");
                continue;
            }
        };
        let [l, r] = &face.eyes;
        let ipd = (l.centre.x - r.centre.x).abs() * 1000.0;
        let up = (l.centre.y + r.centre.y) * 0.5 - nasion[1];
        let fwd = (l.centre.z + r.centre.z) * 0.5 - nasion[2];
        let rad = (l.radius + r.radius) * 0.5 * 1000.0;
        // Eyelid opening: all margin points of both eyes.
        let mut xmin = f32::INFINITY;
        let mut xmax = f32::NEG_INFINITY;
        let mut wmax = 0.0f32;
        let mut hmax = 0.0f32;
        for eye in [l, r] {
            for p in eye.upper_margin.iter().chain(eye.lower_margin.iter()) {
                xmin = xmin.min(p.x);
                xmax = xmax.max(p.x);
            }
            let w = eye
                .upper_margin
                .iter()
                .chain(eye.lower_margin.iter())
                .map(|p| p.x)
                .fold(f32::NEG_INFINITY, f32::max)
                - eye
                    .upper_margin
                    .iter()
                    .chain(eye.lower_margin.iter())
                    .map(|p| p.x)
                    .fold(f32::INFINITY, f32::min);
            let h = eye
                .upper_margin
                .iter()
                .map(|p| p.y)
                .fold(f32::NEG_INFINITY, f32::max)
                - eye
                    .lower_margin
                    .iter()
                    .map(|p| p.y)
                    .fold(f32::INFINITY, f32::min);
            wmax = wmax.max(w);
            hmax = hmax.max(h);
        }
        println!(
            "{name}: ipd {ipd:.1} · globe up/nasion {:.1} · fwd/nasion {:.1} · radius {rad:.1} · opening w {:.1} h {:.1} · centre_up {:.1} · centre_fwd {:.1}",
            up * 1000.0, fwd * 1000.0, wmax * 1000.0, hmax * 1000.0,
            (l.centre.y.min(r.centre.y) * 1000.0), (l.centre.z * 1000.0).min(r.centre.z * 1000.0)
        );
    }
}
