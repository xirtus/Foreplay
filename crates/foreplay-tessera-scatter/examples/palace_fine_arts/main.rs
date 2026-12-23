// SPDX-License-Identifier: MPL-2.0
//! Draws the Palace of Fine Arts, built by `foreplay_polyamour::fair_palace_of_fine_arts`, on its
//! lagoon with trees grown by Flora.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example palace_fine_arts -- [--view
//!  lagoon|across|match|dome|priestess|portal|cluster|maiden|capital|colonnade|podium|attic|all] [--size WxH] [--samples S] [--out DIR]`
//!
//! +z looks east over the lagoon, +x north; the sun stands in the south-east.

#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
mod land;
#[path = "../iron_glass/render.rs"]
mod render;

use std::time::Instant;

use foreplay_polyamour::building_model::Stuff;
use foreplay_polyamour::fair_palace_of_fine_arts::{PalaceSpec, palace, planters};
use house::Scene;
use render::{Options, Res, View, draw, look};

/// Numbers used in `material.wgsl`.
fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Plaster => 1,
        Stuff::Stucco => 2,
        Stuff::Paving => 11,
        _ => 0,
    }
}

fn main() -> Res<()> {
    let opt = Options::from_args("palace_fine_arts")?;
    let size = opt.size;
    let t = Instant::now();
    let spec = PalaceSpec::default();
    let m = palace(&spec)?;
    println!("palace: {} pieces, {} shapes, {} triangles, built in {:.2} s", m.pieces.len(), m.shapes.len(), m.triangles(0), t.elapsed().as_secs_f32());
    let mut solid = Scene::default();
    solid.model(&m, material);
    let mut clear = Scene::default();
    let ground = land::ground(&mut solid)?;
    land::water(&mut clear);
    if std::env::var("PALACE_BARE").is_err() {
        land::plant(&mut solid, &ground, &spec.colonnade, &planters(&spec.rotunda));
    }
    println!("scene: {} pieces, {:.1} s", solid.instances.len(), t.elapsed().as_secs_f32());
    let eye = |x: f32, z: f32, up: f32| [x, ground.at(f64::from(x), f64::from(z)) as f32 + up, z];
    let away = ([1.0e6, 1.0e6, 1.0e6], [1.0e6 + 1.0, 1.0e6 + 1.0, 1.0e6 + 1.0]);
    let l = spec.rotunda.lines();
    // light thrown about under the dome
    let r = l.inner as f32 + 1.0;
    let dome = ([-r, 0.0, -r], [r, l.ceiling as f32 + 14.0, r]);
    let col = spec.colonnade.close_up();
    let c = |k: usize| col[k].as_vec3().to_array();
    let view = |name, eye: [f32; 3], target: [f32; 3], fov: f32, rise: f32, sun: ([f32; 3], f32), exposure: f32, hall| View {
        name,
        cam: look(size, eye, target, fov, rise, 0.15, 1500.0),
        sun,
        reach: 160.0,
        exposure,
        mirror: land::WATER,
        hall,
        haze: 0.0,
    };
    let whole = ([0.0, 15.0, 20.0], 110.0);
    let views = [
        view("palace_lagoon", eye(-14.0, 119.0, 1.7), [0.0, 17.0, 0.0], 42.0, 0.0, whole, 0.44, away),
        view("palace_across", eye(-62.0, 112.0, 1.7), [12.0, 13.0, 0.0], 52.0, 0.0, whole, 0.44, away),
        // the camera fitted to "Palace of Fine Arts - March 2018 (1460)"
        view("palace_match", [135.66 * (0.3927f32 - 0.12).sin(), 1.3, 135.66 * (0.12f32 - 0.3927).cos()], [0.0, 1.3 + 135.66 * 0.1409, 0.0], 25.77, 0.0, ([0.0, 20.0, 5.0], 48.0), 0.44, away),
        view("palace_dome", [0.6, 1.6, 5.2], [0.0, 30.0, -0.6], 84.0, 0.0, ([0.0, 20.0, 0.0], 40.0), 1.0, dome),
        view("palace_priestess", [-2.5, 1.7, -5.0], [4.9, 20.6, 11.8], 34.0, 0.0, ([4.9, 20.0, 11.8], 16.0), 1.0, dome),
        view("palace_portal", [2.6, 1.7, 36.5], [0.0, 17.0, 10.0], 62.0, 0.0, ([0.0, 18.0, 14.0], 38.0), 0.56, away),
        view("palace_capital", [-6.5, 13.5, 34.0], [-9.0, 24.6, 21.0], 24.0, 0.0, ([-9.0, 24.0, 21.0], 12.0), 0.44, away),
        view("palace_podium", [-13.0, 1.7, 33.0], [-5.5, 5.4, 21.0], 52.0, 0.0, ([-7.0, 8.0, 21.0], 22.0), 0.44, away),
        view("palace_attic", [-15.0, 22.0, 52.0], [-7.0, 32.0, 19.0], 26.0, 0.0, ([-7.0, 32.0, 17.0], 24.0), 0.44, away),
        view("palace_cluster", c(0), c(1), 34.0, 0.0, (c(1), 16.0), 0.44, away),
        view("palace_colonnade", c(2), c(3), 58.0, 0.0, (c(3), 60.0), 0.46, away),
        view("palace_maiden", c(4), c(5), 34.0, 0.0, (c(5), 9.0), 0.44, away),
    ];
    let wanted: Vec<View> = views.into_iter().filter(|v| opt.view == "all" || opt.view.split(',').any(|n| v.name.ends_with(n))).collect();
    let opt = Options { view: "all".into(), ..opt };
    draw(&solid, &clear, include_str!("material.wgsl"), &wanted, &opt)?;
    Ok(())
}
