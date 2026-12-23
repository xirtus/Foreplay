// SPDX-License-Identifier: MPL-2.0
//! Draws London, Paris and Berlin: their landmarks and their ordinary streets, built piece by piece.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example cities -- [--view brandenburg|brandenburg_close|all]
//!  [--size WxH] [--samples S] [--out DIR]`

#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
#[allow(dead_code)]
#[path = "../classical/land.rs"]
mod land;
#[allow(dead_code)]
#[path = "../townhouse/render.rs"]
mod render;

use std::time::Instant;

use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::city_berlin::{GateSpec, brandenburg_gate};
use foreplay_polyamour::city_eiffel::{EiffelSpec, eiffel_tower};
use foreplay_polyamour::city_london::{ClockTowerSpec, elizabeth_tower};
use foreplay_polyamour::city_paris::{RowSpec, haussmann_row};
use house::Scene;
use land::mat;
use render::{Options, Res, View, draw, look};

/// Materials of the city shader beyond the classical ones.
const DOOR_PAINT: u32 = 5;
const ZINC: u32 = 12;
const PLASTER: u32 = 14;
const EIFFEL_PAINT: u32 = 15;

fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Marble => mat::MARBLE,
        Stuff::Stucco => mat::PAINTED,
        Stuff::Plaster => PLASTER,
        Stuff::PaintedWood => mat::JOINERY,
        Stuff::Glass => mat::GLASS,
        Stuff::WroughtIron | Stuff::CastIron | Stuff::Steel => mat::IRON,
        Stuff::PaintedSteel => EIFFEL_PAINT,
        Stuff::Lead => mat::LEAD,
        Stuff::Zinc => ZINC,
        Stuff::Slate => mat::SLATE,
        Stuff::Terracotta => mat::CLAY,
        Stuff::Paving | Stuff::Granite => mat::PAVING,
        Stuff::Limestone | Stuff::Travertine | Stuff::Sandstone => mat::LIMESTONE,
        Stuff::Bronze | Stuff::Gilt | Stuff::Verdigris => mat::BRASS,
        Stuff::Timber => DOOR_PAINT,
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
    let opt = Options::from_args("cities")?;
    let wants = |v: &View| opt.view == "all" || v.name == opt.view;
    let cam = |eye, target, fov, rise, near, far| look(opt.size, eye, target, fov, rise, near, far);
    let shader = include_str!("material.wgsl");

    let views = [
        View { name: "brandenburg", cam: cam([-14.0, 1.7, 78.0], [-1.0, 9.0, 0.0], 44.0, 0.30, 0.5, 900.0), sun: ([0.0, 10.0, 0.0], 42.0), reach: 120.0, exposure: 0.50 },
        View { name: "brandenburg_close", cam: cam([-6.5, 1.7, 21.0], [-2.0, 11.0, 4.0], 50.0, 0.0, 0.3, 400.0), sun: ([-3.7, 9.0, 5.0], 12.0), reach: 60.0, exposure: 0.50 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut s = load(&brandenburg_gate(&GateSpec::default())?, "brandenburg gate", t);
        land::square(&mut s);
        draw(&s, shader, &views, &opt)?;
    }
    let views = [
        View { name: "paris_row", cam: cam([30.0, 1.7, 26.0], [36.0, 10.0, 0.0], 62.0, 0.30, 0.3, 600.0), sun: ([36.0, 10.0, 0.0], 40.0), reach: 80.0, exposure: 0.50 },
        View { name: "paris_close", cam: cam([33.0, 1.7, 9.0], [40.0, 9.0, 0.0], 55.0, 0.0, 0.3, 400.0), sun: ([38.0, 9.0, 0.0], 14.0), reach: 50.0, exposure: 0.50 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let row = haussmann_row(&RowSpec::default())?;
        let mut s = load(&row, "haussmann row", t);
        land::square(&mut s);
        draw(&s, shader, &views, &opt)?;
    }
    let views = [
        View { name: "eiffel", cam: cam([-120.0, 1.7, 250.0], [0.0, 150.0, 0.0], 62.0, 0.16, 1.0, 3000.0), sun: ([0.0, 140.0, 0.0], 190.0), reach: 400.0, exposure: 0.50 },
        View { name: "eiffel_under", cam: cam([-30.0, 1.7, 75.0], [0.0, 45.0, 0.0], 62.0, 0.1, 0.5, 2000.0), sun: ([0.0, 40.0, 0.0], 90.0), reach: 250.0, exposure: 0.50 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut s = load(&eiffel_tower(&EiffelSpec::default())?, "eiffel tower", t);
        land::square(&mut s);
        draw(&s, shader, &views, &opt)?;
    }
    let views = [
        View { name: "bigben", cam: cam([-38.0, 1.7, 70.0], [0.0, 50.0, 0.0], 62.0, 0.0, 0.5, 900.0), sun: ([0.0, 48.0, 0.0], 60.0), reach: 150.0, exposure: 0.50 },
        View { name: "bigben_clock", cam: cam([-12.0, 44.0, 30.0], [0.0, 58.0, 6.0], 42.0, 0.0, 0.5, 400.0), sun: ([0.0, 60.0, 0.0], 18.0), reach: 60.0, exposure: 0.50 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut s = load(&elizabeth_tower(&ClockTowerSpec::default())?, "elizabeth tower", t);
        land::square(&mut s);
        draw(&s, shader, &views, &opt)?;
    }
    // a London terrace: the townhouse kit as it is, side by side, with its own materials
    let views = [View { name: "london_street", cam: cam([9.0, 1.7, 15.5], [15.0, 6.0, 0.0], 64.0, 0.35, 0.1, 300.0), sun: ([15.0, 6.5, 0.0], 24.0), reach: 60.0, exposure: 0.70 }];
    if views.iter().any(wants) {
        let mut s = Scene::default();
        let shared = house::Shared::new(&mut s);
        let mut x = 0.0;
        let mut gaps = Vec::new();
        for i in 0..7u32 {
            let modules = [18, 21, 18, 19, 21, 18, 20][i as usize];
            let w = f64::from(modules) * 0.3375 + 0.215;
            let bays = vec![w * 0.2, w * 0.5, w * 0.8];
            let h = house::House { x0: x, modules, bays, door_bay: [0, 1, 2, 0, 1, 2, 0][i as usize], up: [0.0, 0.3, -0.2, 0.15, 0.0, -0.3, 0.2][i as usize], tint: (i % 3) as f32, seed: 100 + u64::from(i) * 37 };
            house::build(&mut s, &shared, &h)?;
            x += w + 1.05;
            gaps.push((x - 1.05, x));
        }
        house::ground(&mut s, &gaps, -8.0, x + 8.0)?;
        draw(&s, include_str!("../townhouse/material.wgsl"), &views, &opt)?;
    }
    Ok(())
}
