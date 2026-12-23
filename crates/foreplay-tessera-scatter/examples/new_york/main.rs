// SPDX-License-Identifier: MPL-2.0
//! Draws the New York landmarks: the Statue of Liberty on her island, and the historic buildings.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example new_york -- [--view liberty|...|all]
//!  [--size WxH] [--samples S] [--out DIR]`

#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
#[path = "../washington/mall.rs"]
mod mall;
#[path = "../townhouse/render.rs"]
mod render;

use std::time::Instant;

use bevy_math::DVec2;
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::nyc_statue_of_liberty::{LibertySpec, statue_of_liberty};
use house::Scene;
use mall::mat;
use render::{Options, Res, View, draw, look};

fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Marble => mat::WHITE_MARBLE,
        Stuff::Stucco | Stuff::Plaster => mat::PAINTED,
        Stuff::PaintedWood => mat::JOINERY,
        Stuff::Glass => mat::GLASS,
        Stuff::WroughtIron | Stuff::CastIron | Stuff::Steel | Stuff::PaintedSteel | Stuff::Aluminium | Stuff::Stainless => mat::IRON,
        Stuff::Lead | Stuff::Zinc => mat::LEAD,
        Stuff::Verdigris => mat::VERDIGRIS,
        Stuff::Slate => mat::SLATE,
        Stuff::Terracotta => mat::CLAY,
        Stuff::Paving | Stuff::Granite | Stuff::Concrete => mat::PAVING,
        Stuff::Limestone | Stuff::Travertine | Stuff::Sandstone => mat::LIMESTONE,
        Stuff::Bronze | Stuff::Gilt => mat::BRASS,
        Stuff::Timber => mat::BARK,
        _ => mat::DARK,
    }
}

fn load(m: &BuildingModel, name: &str, t: Instant) -> Scene {
    println!("{name}: {} pieces, {} shapes, {} triangles at full detail, built in {:.2} s", m.pieces.len(), m.shapes.len(), m.triangles(0), t.elapsed().as_secs_f32());
    let mut s = Scene::default();
    s.model(m, material);
    s
}

fn main() -> Res<()> {
    let opt = Options::from_args("new_york")?;
    let wants = |v: &View| opt.view == "all" || v.name.ends_with(&opt.view);
    let cam = |eye, target, fov, rise, near, far| look(opt.size, eye, target, fov, rise, near, far);
    let shader = include_str!("../washington/material.wgsl");

    let views = [
        View { name: "liberty", cam: cam([95.0, 2.0, 330.0], [0.0, 47.0, 0.0], 30.0, 0.0, 0.5, 4000.0), sun: ([0.0, 45.0, 0.0], 75.0), reach: 300.0, exposure: 0.5 },
        View { name: "liberty_close", cam: cam([30.0, 22.0, 95.0], [0.0, 62.0, 0.0], 38.0, 0.0, 0.5, 3000.0), sun: ([0.0, 60.0, 0.0], 40.0), reach: 200.0, exposure: 0.5 },
        View { name: "liberty_head", cam: cam([10.0, 82.0, 30.0], [0.0, 80.0, 0.0], 40.0, 0.0, 0.3, 3000.0), sun: ([0.0, 82.0, 0.0], 18.0), reach: 200.0, exposure: 0.5 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut s = load(&statue_of_liberty(&LibertySpec::default())?, "statue of liberty", t);
        mall::island(&mut s, [95.0, 330.0], DVec2::new(-0.28, -0.96));
        draw(&s, shader, &views, &opt)?;
    }
    Ok(())
}
