// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Reload check for the six wrapped reference presets:
//! `BodyPreset::load`, `.person(1)` twice, same rest skin and same vertex
//! count; print one line per name. (Does not refit: a fixed preset is exact.)
use foreplay_people::body_fit::BodyPreset;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut ok = 0;
    for p in &std::env::args().skip(1).collect::<Vec<_>>() {
        let path = Path::new(p);
        let preset = BodyPreset::load(path)?;
        let n = preset.wrap.as_ref().map_or(0, |w| w.len());
        let a = preset.person(1)?;
        let b = preset.person(1)?;
        let ar = a.rest_skin();
        let br = b.rest_skin();
        let same = ar.len() == br.len() && ar.iter().zip(&br).all(|(x, y)| x == y);
        let face = preset.face.is_some();
        // A wrapped body must not silently ship without its vulva layer: the
        // post-wrap pelvic rebuild can fail and keep the previous layer, but
        // an empty layer would mean no external anatomy at all.
        let pelvic_verts = a.pelvic.vertex_count();
        println!("CHECK {:?} wrap_offsets={} rest_verts={} same_twice={} face={} sculpt={:.1} measured={:.1} pelvic_verts={}", 
            path.file_stem().and_then(|s| s.to_str()).unwrap_or("?"), n, ar.len(), same, face, preset.sculpt, preset.measured, pelvic_verts);
        if pelvic_verts == 0 {
            eprintln!("MISSING PELVIC LAYER for {:?}: the wrapped body has no vulva/shaft geometry", path.file_stem().and_then(|s| s.to_str()).unwrap_or("?"));
        }
        if same && n == ar.len() && pelvic_verts > 0 { ok += 1; }
    }
    println!("CHECKED {ok} presets with a matching wrap of their own rest-skin length");
    Ok(())
}
