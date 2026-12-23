// SPDX-License-Identifier: MPL-2.0
//! Draws two iron-and-glass landmarks: the Sutro Baths of San Francisco and a great exposition
//! hall after the one of 1893 in Chicago.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example iron_glass -- [--view
//!  sutro_inside|sutro_outside|fair_hall_inside|all] [--size WxH] [--samples S] [--out DIR]`

#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
mod render;
mod site;

use std::time::Instant;

use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::iron_glass_landmarks::*;
use house::Scene;
use render::{Options, Res, View, draw, look};

/// Numbers used in `material.wgsl`.
fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Concrete | Stuff::Mortar => 0,
        Stuff::Marble | Stuff::Limestone | Stuff::Travertine | Stuff::Sandstone | Stuff::Granite | Stuff::Stucco => 1,
        Stuff::Timber => 2,
        Stuff::PaintedWood => 3,
        Stuff::CastIron => 4,
        Stuff::WroughtIron | Stuff::Steel => 5,
        Stuff::Paving => 7,
        Stuff::Lead | Stuff::Verdigris | Stuff::Slate => 8,
        Stuff::StainedGlass => 9,
        Stuff::Earth => 10,
        Stuff::Terracotta | Stuff::Brick => 11,
        Stuff::Glass => 20,
        Stuff::Water => 21,
        _ => 13,
    }
}

/// Glass and water go into a layer of their own: they never darken the shadow maps, and the
/// picture behind them stays whole.
fn layers(m: &BuildingModel) -> [Scene; 2] {
    let clear = |s: Stuff| matches!(s, Stuff::Glass | Stuff::Water);
    [false, true].map(|want| {
        let mut part = BuildingModel::default();
        let mut slot = vec![u32::MAX; m.shapes.len()];
        for p in &m.pieces {
            let s = &m.shapes[p.shape as usize];
            if clear(s.stuff) != want {
                continue;
            }
            let id = &mut slot[p.shape as usize];
            if *id == u32::MAX {
                *id = part.shapes.len() as u32;
                part.shapes.push(s.clone());
            }
            part.pieces.push(foreplay_polyamour::building_model::ModelPiece { shape: *id, ..*p });
        }
        let mut s = Scene::default();
        s.model(&part, material);
        s
    })
}

fn report(name: &str, m: &BuildingModel, t: Instant) {
    println!("{name}: {} pieces, {} shapes, {} triangles, cooked in {:.2} s", m.pieces.len(), m.shapes.len(), m.triangles(0), t.elapsed().as_secs_f32());
}

fn main() -> Res<()> {
    let opt = Options::from_args("iron_glass")?;
    let wants = |n: &str| opt.view == "all" || n.ends_with(&opt.view);
    let size = opt.size;
    if wants("sutro_inside") || wants("sutro_outside") {
        let t = Instant::now();
        let (mut m, f) = sutro_baths(&SutroSpec::default())?;
        report("sutro baths", &m, t);
        println!("  {:.1} x {:.1} m, glass {:.0} m2, water {:.0} m3, {} seats", f.hall.length, f.hall.width, f.hall.glass_area, f.water, f.seats);
        site::shore(&mut m, f.hall.length, &f.hall.lines);
        let [solid, clear] = layers(&m);
        let hall = ([-76.2, -3.0, -38.8], [76.2, 14.0, 38.8]);
        let views = [
            View {
                name: "sutro_inside",
                cam: look(size, [72.3, 7.15, 4.2], [0.0, 5.2, -5.0], 64.0, -0.03, 0.15, 900.0),
                sun: ([0.0, 6.0, 0.0], 88.0),
                reach: 90.0,
                exposure: 0.76,
                mirror: WATER_LEVEL as f32,
                hall,
                haze: 0.0022,
            },
            View {
                name: "sutro_outside",
                cam: look(size, [-122.0, 25.0, 118.0], [2.0, 9.0, -6.0], 46.0, 0.04, 0.5, 1500.0),
                sun: ([0.0, 6.0, 0.0], 130.0),
                reach: 130.0,
                exposure: 0.50,
                mirror: site::SEA as f32,
                hall,
                haze: 0.0006,
            },
        ];
        draw(&solid, &clear, include_str!("material.wgsl"), &views, &opt)?;
    }
    if wants("fair_hall_inside") {
        let t = Instant::now();
        let (mut m, f) = exposition_hall(&FairSpec { shown: 22, ..FairSpec::default() })?;
        report("exposition hall (22 bays)", &m, t);
        site::fair(&mut m, f.length);
        let h = (f.length * 0.5) as f32;
        let w = (f.width * 0.5) as f32;
        let [solid, clear] = layers(&m);
        let views = [View {
            name: "fair_hall_inside",
            cam: look(size, [h - 6.0, 13.5, 21.0], [-60.0, 21.0, -5.0], 64.0, 0.0, 0.2, 1500.0),
            sun: ([0.0, 25.0, 0.0], 190.0),
            reach: 190.0,
            exposure: 0.60,
            mirror: -100.0,
            hall: ([-h, -1.0, -w], [h, 40.0, w]),
            haze: 0.0005,
        }];
        draw(&solid, &clear, include_str!("material.wgsl"), &views, &opt)?;
    }
    Ok(())
}
