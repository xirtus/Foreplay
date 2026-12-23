// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Bake eyeball maps for a generic PBR eyeball (front-projection UVs).
//!
//! `cargo run --release -p foreplay-eyes --example eye_bake -- OUT_PREFIX [colour] [size] [limbus_uv]`
//! writes OUT_PREFIX_albedo.png, _normal.png, _occlusion.png, _roughness.png.

use foreplay_eyes::{EyeRecipe, IrisPreset, UvLayout};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let prefix = a.get(1).cloned().unwrap_or_else(|| "eye".into());
    let colour = IrisPreset::ALL
        .iter()
        .copied()
        .find(|p| {
            p.name().to_lowercase().replace(' ', "_") == a.get(2).map_or("hazel", |s| s.as_str())
        })
        .unwrap_or(IrisPreset::Hazel);
    let size: u32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let limbus_uv: f32 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.167);
    let (eye, _) = EyeRecipe::preset(colour, 21).build_pair();
    let t = eye.bake(
        &UvLayout {
            limbus_uv,
            ..UvLayout::default()
        },
        size,
        1.0,
    );
    for (name, data) in [
        ("albedo", &t.albedo),
        ("normal", &t.normal),
        ("occlusion", &t.occlusion),
        ("roughness", &t.roughness),
    ] {
        image::save_buffer(
            format!("{prefix}_{name}.png"),
            data,
            size,
            size,
            image::ColorType::Rgba8,
        )
        .expect("save");
    }
}
