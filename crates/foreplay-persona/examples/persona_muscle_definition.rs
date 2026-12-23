// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Renders a body before and after sculpting muscle definition (front,
//! three-quarter, back).
//!
//! `cargo run --release -p foreplay-persona --example persona_muscle_definition -- \
//!     BODY.pssp BODY.psrig OUT_DIR [statue_m|statue_f|statue_a|PRESET] [AMOUNT] [TAG]`
//!
//! Writes PPM images; convert with any image tool.

#[path = "common/closeup_raster.rs"]
mod raster;

use bevy_math::Vec3;
use foreplay_persona::anatomy::{sculpt_definition, DefinitionParams, PersonaRig};
use foreplay_persona::{BodyRecipe, PersonaBodyPreset, PersonaShapeSpace};
use raster::{write_ppm, Camera, Frame, Look, Mesh};

const W: usize = 900;
const H: usize = 1200;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let space = PersonaShapeSpace::from_bytes(&std::fs::read(&a[1]).expect("pssp")).expect("valid pssp");
    let rig = PersonaRig::from_bytes(&std::fs::read(&a[2]).expect("psrig")).expect("valid psrig");
    let out = std::path::Path::new(&a[3]);
    std::fs::create_dir_all(out).expect("out dir");
    let which = a.get(4).map_or("statue_m", String::as_str);
    let amount: f32 = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let tag = a.get(6).cloned().unwrap_or_default();
    let recipe = match which {
        "statue_m" => Some(BodyRecipe::statuesque_male()),
        "statue_f" => Some(BodyRecipe::statuesque_female()),
        "statue_a" => Some(BodyRecipe::statuesque_athletic_female()),
        _ => None,
    };
    let (body, fat, female) = match &recipe {
        Some(r) => (space.make_body(r), r.targets.body_fat, 1.0 - r.targets.sex_spectrum),
        None => (space.preset_body(PersonaBodyPreset::ALL[which.parse::<usize>().unwrap_or(1)]), 0.15, 0.0),
    };
    let faces = &space.faces;
    let joints = rig.fit_joints(&space.mean, &body);
    let mut after = body.clone();
    let t0 = std::time::Instant::now();
    let relief = sculpt_definition(&mut after, faces, &rig, &joints, DefinitionParams { body_fat: fat, amount, female, ..Default::default() });
    let (lo, hi) = relief.iter().fold((0.0_f32, 0.0_f32), |(l, h), r| (l.min(*r), h.max(*r)));
    println!("{which}: fat {fat:.2}, relief {:.1}..{:.1} mm in {:.1} s", lo * 1000.0, hi * 1000.0, t0.elapsed().as_secs_f32());
    let idx: Vec<u32> = faces.iter().flatten().copied().collect();
    let top = body.iter().map(|p| p.y).fold(0.0, f32::max);
    let c = Vec3::new(0.0, top * 0.66, 0.0);
    let shots = [
        ("front", c + Vec3::new(0.0, 0.10, 1.25)),
        ("threequarter", c + Vec3::new(0.85, 0.12, 0.95)),
        ("back", c + Vec3::new(-0.15, 0.12, -1.25)),
    ];
    for (name, eye) in shots {
        for (state, v) in [("before", &body), ("after", &after)] {
            let mut fr = Frame::new(W, H, Camera::look(eye, c, 38.0), c, 0.6);
            fr.add(&Mesh { pos: v, idx: &idx, look: Look::Skin });
            let path = out.join(format!("{tag}{which}_{name}_{state}.ppm"));
            write_ppm(&path.to_string_lossy(), W, H, &fr.resolve());
        }
    }
}
