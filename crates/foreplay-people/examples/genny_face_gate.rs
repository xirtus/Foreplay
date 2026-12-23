// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Absolute face size and landmark-likeness gate, measured on the shipped presets.
//!
//! `cargo run --release -p foreplay-people --example genny_face_gate [-- --out FILE]`
//!
//! This is the companion to `genny_body_gate`: the body gate compares body
//! silhouettes, this one asks whether the face is the right *absolute* size
//! (facial height, bizygomatic width, bigonial jaw, nasal length ...), and
//! recomputes the scale-free 10-landmark likeness from the reference numbers
//! in `docs/people/reference-face-measurements.json`.
//!
//! The `FaceMeasure` is taken from `BodyPreset::load(...).person(1)` — the
//! actual shipped thing.  No reference mesh is needed: the reference
//! measurements are the documented numbers from the local reference sets.

use foreplay_people::body_fit::BodyPreset;
use foreplay_people::face::FaceMuscles;
use foreplay_people::face_measure::{FaceLandmark, FaceMeasure};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/people");
const NAMES: [(&str, &str); 6] = [
    ("vicky", "vicki"),
    ("mandy", "mandy"),
    ("nicole", "nicole"),
    ("jason", "jason"),
    ("james", "james"),
    ("halloween", "halloween"),
];

fn mean2(v: &[[f64; 2]]) -> [f64; 2] {
    let mut s = [0.0; 2];
    for p in v {
        s[0] += p[0];
        s[1] += p[1];
    }
    [s[0] / v.len() as f64, s[1] / v.len() as f64]
}

/// RMS landmark residual after the best scale + translation (no rotation),
/// exactly the reference-face-fits gate's similarity.
fn similarity_rms(refp: &[[f64; 2]], build: &[[f64; 2]]) -> (f64, f64) {
    let (mr, mb) = (mean2(refp), mean2(build));
    let dec = |a: &[f64; 2], m: [f64; 2]| [a[0] - m[0], a[1] - m[1]];
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (r, b) in refp.iter().zip(build) {
        let (dr, db) = (dec(r, mr), dec(b, mb));
        num += dr[0] * db[0] + dr[1] * db[1];
        den += dr[0] * dr[0] + dr[1] * dr[1];
    }
    let s = num / den;
    let mut sum = 0.0;
    for (r, b) in refp.iter().zip(build) {
        let dr = dec(r, mr);
        let e = [b[0] - (mr[0] + s * dr[0] + (mb[0] - mr[0])), b[1] - (mr[1] + s * dr[1] + (mb[1] - mr[1]))];
        sum += e[0] * e[0] + e[1] * e[1];
    }
    ((sum / refp.len() as f64).sqrt(), s)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = args.iter().position(|a| a == "--out").and_then(|i| args.get(i + 1));
    // One-off diagnostic: how much does the preset head_size move the
    // absolute facial height and widths?
    if let Some(i) = args.iter().position(|a| a == "--sweep-head-size") {
        let name = &args[i + 1];
        let path = format!("{ROOT}/presets/{name}.fpbody");
        for hs in [0.0f32, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5] {
            let mut preset = BodyPreset::load(std::path::Path::new(&path))?;
            preset.head_size = hs;
            let person = preset.person(1)?;
            let m = FaceMeasure::of_person(&person).expect("face");
            println!("head_size {hs:.2}: facial {:.2} faceW {:.2} jawW {:.2}", m.facial_height_mm(), m.face_width_m * 1000.0, m.jaw_width_m * 1000.0);
        }
        return Ok(());
    }
    let fits: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{ROOT}/reference-face-fits.json"))?)?;
    let meas: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{ROOT}/reference-face-measurements.json"))?)?;
    let mut json = String::new();
    json.push_str("{\n  \"schema\": \"genny.face-absolute-gate.v1\",\n  \"cases\": [\n");
    let mut all_shape_ok = true;
    println!("| ref | facial H ref→built (err mm) | face W ref→built (err) | jaw W ref→built (err) | nasal L ref→built (err) | alar ref→built (err) | landmark RMS mm | likeness % | shape gate |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---|");
    for (ci, (name, key)) in NAMES.iter().enumerate() {
        let path = format!("{ROOT}/presets/{name}.fpbody");
        let preset = BodyPreset::load(std::path::Path::new(&path))?;
        let mut person = if args.iter().any(|a| a == "--no-wrap") {
            preset.without_wrap().person(1)?
        } else {
            preset.person(1)?
        };
        if args.iter().any(|a| a == "--neutral") {
            // FaceMeasure target is the neutral rest skin. Since the resting
            // face commit the as-built Person carries a per-seed resting
            // expression; zero the face weights to compare with the gate.
            person.set_face(&FaceMuscles::default());
        }
        let m = FaceMeasure::of_person(&person).expect("face landmarks");
        let r = &fits["references"][key];
        let rm = &r["reference_metrics"];
        let n = m.point(FaceLandmark::Nasion);
        let ref_h = rm["facial_height_mm"].as_f64().unwrap();
        let lm_opt = meas["references"]
            .get(r["display_name"].as_str().unwrap())
            .map(|x| &x["landmarks_rel_nasion_mm"]);
        let (rms, likeness, shape_ok) = if let Some(lm) = lm_opt {
            let (mut refp, mut build) = (Vec::new(), Vec::new());
            for l in FaceLandmark::ALL {
                let v = &lm[l.name()];
                refp.push([v[0].as_f64().unwrap(), v[1].as_f64().unwrap()]);
                let p = m.point(l);
                build.push([((p[1] - n[1]) * 1000.0) as f64, ((p[2] - n[2]) * 1000.0) as f64]);
            }
            let rms = similarity_rms(&refp, &build).0;
            let likeness = 100.0 * (1.0 - rms / ref_h);
            (rms, likeness, likeness >= 99.0)
        } else {
            // Halloween is not in reference-face-measurements.json: its
            // reference landmarks were never published. Do not invent them.
            (f64::NAN, f64::NAN, false)
        };
        if shape_ok {
            all_shape_ok &= true;
        }
        let pairs: [(&str, f64, f64); 5] = [
            ("facial_height_mm", ref_h, m.facial_height_mm() as f64),
            ("face_width_bizygomatic_mm", rm["face_width_bizygomatic_mm"].as_f64().unwrap(), (m.face_width_m * 1000.0) as f64),
            ("jaw_width_bigonial_mm", rm["jaw_width_bigonial_mm"].as_f64().unwrap(), (m.jaw_width_m * 1000.0) as f64),
            ("nasal_length_mm", rm["nasal_length_mm"].as_f64().unwrap(), m.nasal_length_mm() as f64),
            ("alar_base_width_mm", rm["alar_base_width_mm"].as_f64().unwrap(), (m.alar_base_width_m * 1000.0) as f64),
        ];
        let errs: Vec<f64> = pairs.iter().map(|(_, a, b)| b - a).collect();
        println!(
            "| {} | {:.2}→{:.2} ({:+.2}) | {:.2}→{:.2} ({:+.2}) | {:.2}→{:.2} ({:+.2}) | {:.2}→{:.2} ({:+.2}) | {:.2}→{:.2} ({:+.2}) | {} | {} | {} |",
            name, pairs[0].1, pairs[0].2, errs[0], pairs[1].1, pairs[1].2, errs[1], pairs[2].1, pairs[2].2, errs[2],
            pairs[3].1, pairs[3].2, errs[3], pairs[4].1, pairs[4].2, errs[4],
            if rms.is_nan() { "n/a".to_string() } else { format!("{rms:.3}") },
            if likeness.is_nan() { "n/a".to_string() } else { format!("{likeness:.2}") },
            if rms.is_nan() { "n/a (no ref landmarks)".to_string() } else if shape_ok { "PASS".to_string() } else { "FAIL".to_string() }
        );
        if ci > 0 { json.push_str(",\n"); }
        let lm_json = |v: f64| if v.is_nan() { "null".to_string() } else { format!("{v:.4}") };
        json.push_str(&format!(
            "    {{\"name\": \"{name}\", \"landmark_rms_mm\": {}, \"landmark_likeness_pct\": {}, \"shape_gate_pass\": {}, \"facial_height_ref_mm\": {:.2}, \"facial_height_built_mm\": {:.2}, \"facial_height_err_mm\": {:+.2}, \"face_width_ref_mm\": {:.2}, \"face_width_built_mm\": {:.2}, \"face_width_err_mm\": {:+.2}, \"jaw_width_ref_mm\": {:.2}, \"jaw_width_built_mm\": {:.2}, \"jaw_width_err_mm\": {:+.2}, \"nasal_length_err_mm\": {:+.2}, \"alar_base_err_mm\": {:+.2}}}",
            lm_json(rms), lm_json(likeness), shape_ok,
            pairs[0].1, pairs[0].2, errs[0], pairs[1].1, pairs[1].2, errs[1], pairs[2].1, pairs[2].2, errs[2], errs[3], errs[4]
        ));
    }
    json.push_str("\n  ],\n  \"shape_gate_all\": ");
    json.push_str(if all_shape_ok { "true" } else { "false" });
    json.push_str("\n}\n");
    if let Some(p) = out {
        std::fs::write(p, &json)?;
        println!("\nwrote {p}");
    }
    Ok(())
}
