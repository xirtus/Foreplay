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
use foreplay_polyamour::city_arc::{ArcSpec, arc_de_triomphe};
use foreplay_polyamour::city_berlin::{GateSpec, brandenburg_gate};
use foreplay_polyamour::city_eiffel::{EiffelSpec, eiffel_tower};
use foreplay_polyamour::city_london::{ClockTowerSpec, elizabeth_tower};
use foreplay_polyamour::city_paris::{RowSpec, haussmann_row};
use foreplay_polyamour::city_reichstag::{ReichstagSpec, reichstag};
use house::Scene;
use land::mat;
use render::{Options, Res, View, draw, look};

/// Materials of the city shader beyond the classical ones.
const DOOR_PAINT: u32 = 5;
const ZINC: u32 = 12;
const PLASTER: u32 = 14;
const EIFFEL_PAINT: u32 = 15;
/// Clear float glass seen from outside (and the mirrors of the Reichstag cone, tint 1), and steel
/// painted white-grey. Ids 40 and 41: 20-23 were already taken by the classical materials.
const CLEAR_GLASS: u32 = 40;
const WHITE_STEEL: u32 = 41;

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

/// Glass and steel of a modern building: clear panes, white steel, white concrete.
fn modern(s: Stuff) -> u32 {
    match s {
        Stuff::Glass => CLEAR_GLASS,
        Stuff::PaintedSteel | Stuff::Stainless => WHITE_STEEL,
        Stuff::Concrete => mat::PAINTED,
        _ => material(s),
    }
}

fn load(m: &BuildingModel, name: &str, t: Instant) -> Scene {
    load_with(m, name, t, material)
}

fn load_with(m: &BuildingModel, name: &str, t: Instant, material: fn(Stuff) -> u32) -> Scene {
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
        View { name: "arc", cam: cam([-30.0, 1.7, 98.0], [0.0, 24.0, 0.0], 44.0, 0.22, 0.5, 900.0), sun: ([0.0, 24.0, 0.0], 40.0), reach: 120.0, exposure: 0.50 },
        View { name: "arc_close", cam: cam([-6.0, 1.7, 30.0], [-15.0, 13.0, 11.0], 58.0, 0.0, 0.3, 400.0), sun: ([-14.0, 12.0, 10.0], 18.0), reach: 80.0, exposure: 0.50 },
        View { name: "arc_vault", cam: cam([2.0, 1.7, 14.0], [0.0, 24.0, -2.0], 70.0, 0.0, 0.3, 400.0), sun: ([0.0, 20.0, 0.0], 30.0), reach: 80.0, exposure: 0.60 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut s = load(&arc_de_triomphe(&ArcSpec::default())?, "arc de triomphe", t);
        land::square(&mut s);
        draw(&s, shader, &views, &opt)?;
    }
    // the Reichstag stands 40 m back, clear of the trees of the square
    let views = [
        View { name: "reichstag", cam: cam([-75.0, 1.7, 215.0], [0.0, 18.0, 60.0], 50.0, 0.2, 1.0, 1500.0), sun: ([0.0, 20.0, 40.0], 110.0), reach: 160.0, exposure: 0.50 },
        View { name: "reichstag_portico", cam: cam([-16.0, 1.7, 128.0], [0.0, 15.0, 94.0], 52.0, 0.12, 0.5, 900.0), sun: ([0.0, 15.0, 90.0], 40.0), reach: 100.0, exposure: 0.50 },
        View { name: "reichstag_dome", cam: cam([-24.0, 25.8, 74.0], [0.0, 34.0, 40.0], 62.0, 0.0, 0.3, 600.0), sun: ([0.0, 34.0, 40.0], 34.0), reach: 80.0, exposure: 0.50 },
        View { name: "reichstag_inside", cam: cam([0.0, 25.9, 24.0], [0.0, 36.0, 44.0], 80.0, 0.0, 0.2, 400.0), sun: ([0.0, 34.0, 40.0], 30.0), reach: 60.0, exposure: 0.65 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut m = BuildingModel::default();
        m.append(&reichstag(&ReichstagSpec::default())?, bevy_math::DVec3::new(0.0, 0.0, 40.0), 0.0);
        let mut s = load_with(&m, "reichstag", t, modern);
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
