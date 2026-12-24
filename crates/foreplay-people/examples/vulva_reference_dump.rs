// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Dump the built vulva layer (plus the two bed patches) for the reference
//! distance measurement.
//!
//! `cargo run --release -p foreplay-people --example vulva_reference_dump -- OUT.txt`
//!
//! Same recipe / pose as `vulva_review` (PersonRecipe::woman(12, 1.66, 60.0),
//! nude, `animate(Idle, 0)`), neutral state. Geometry is written in the Rust
//! rest/world frame (metres). Env vars read by `pelvic.rs` (e.g.
//! `VR_PRESET_SCALE`) still apply, so the Python scorer can sweep knobs via
//! env without rebuilding. The dump is derived candidate geometry, never a
//! reference mesh.

use std::fmt::Write as _;

use foreplay_anatomy::pose::bone_index;
use foreplay_people::{Hair, Motion, Person, PersonRecipe, Sleeves};

fn add_part(out: &mut String, name: &str, pos: &[[f32; 3]], tris: &[[u32; 3]]) {
    let _ = writeln!(out, "PART {name}");
    let _ = writeln!(out, "NV {}", pos.len());
    for q in pos {
        let _ = writeln!(out, "V {:.7} {:.7} {:.7}", q[0], q[1], q[2]);
    }
    let _ = writeln!(out, "NT {}", tris.len());
    for t in tris {
        let _ = writeln!(out, "T {} {} {}", t[0], t[1], t[2]);
    }
}

fn main() {
    let out_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "vulva-reference-candidate.txt".into());
    let recipe = PersonRecipe::woman(12, 1.66, 60.0);
    let mut p = Person::new(&recipe).expect("person");

    // `vulva_review::nude` recipe.
    let skin_col = p.skin_albedo();
    let mut o = p.outfit.clone();
    o.top = skin_col;
    o.bottom = skin_col;
    o.shoes = skin_col;
    o.hair_color = [0.05, 0.035, 0.025];
    o.hair = Hair::Shaved;
    o.sleeves = Sleeves::Short;
    o.barefoot = true;
    p.set_outfit(o);
    p.real_hands = false;

    let skin = p.animate(Motion::Idle, 0.0).expect("animate");
    let h = p.rest_height();
    let li = bone_index(&p.anatomy, "pubis.L").unwrap();
    let ri = bone_index(&p.anatomy, "pubis.R").unwrap();
    let y_pubis = 0.5 * (p.anatomy.bones()[li].tail[1] + p.anatomy.bones()[ri].tail[1]);
    let z_pubis = 0.5 * (p.anatomy.bones()[li].tail[2] + p.anatomy.bones()[ri].tail[2]);

    let g = &p.pelvic;
    let (gp, _gn) = g.place(&skin);
    let layer_tris = g.triangles.clone();

    let bed = p.skin_bed.as_ref();
    let bed_placed = bed.map(|b| b.place(&skin));
    let pbed = p.perineum_bed.as_ref();
    let pbed_placed = pbed.map(|b| b.place(&skin));

    // Same visibility filter `vulva_review::build` uses for the two beds:
    // drop triangles hidden under the sheet / under the layer aperture.
    let mut bed_tris: Vec<[u32; 3]> = Vec::new();
    if let (Some(b), Some((_bp, _bn))) = (bed, bed_placed.as_ref()) {
        let bed_mask = g.occlusion_mask(&b.rest_positions, &b.triangles);
        let bed_occ: std::collections::HashSet<u32> =
            bed_mask.hidden.iter().copied().collect();
        let bed_hidden: std::collections::HashSet<u32> =
            b.hidden.iter().copied().collect();
        for (ti, t) in b.triangles.iter().enumerate() {
            if !bed_hidden.contains(&(ti as u32)) && !bed_occ.contains(&(ti as u32)) {
                bed_tris.push(*t);
            }
        }
    }
    let mut pbed_tris: Vec<[u32; 3]> = Vec::new();
    if let Some(b) = pbed {
        let hidden: std::collections::HashSet<u32> = b.hidden.iter().copied().collect();
        for (ti, t) in b.triangles.iter().enumerate() {
            if !hidden.contains(&(ti as u32)) {
                pbed_tris.push(*t);
            }
        }
    }

    let mut out = String::new();
    let _ = writeln!(
        out,
        "VULVA_REFERENCE_DUMP 1\nMETA h {h:.7} y_pubis {y_pubis:.7} z_pubis {z_pubis:.7} z_centre 0.0230"
    );
    add_part(&mut out, "layer", &gp, &layer_tris);
    if let Some((bp, _)) = bed_placed.as_ref() {
        add_part(&mut out, "skin_bed", bp, &bed_tris);
    }
    if let Some((pp, _)) = pbed_placed.as_ref() {
        add_part(&mut out, "perineum_bed", pp, &pbed_tris);
    }
    std::fs::write(&out_path, out).expect("write dump");
    eprintln!(
        "WROTE {out_path}: layer {}v/{}t, skin_bed {}v/{}t, perineum_bed {}v/{}t, h={h:.5}",
        gp.len(),
        layer_tris.len(),
        bed_placed.as_ref().map_or(0, |b| b.0.len()),
        bed_tris.len(),
        pbed_placed.as_ref().map_or(0, |b| b.0.len()),
        pbed_tris.len()
    );
}
