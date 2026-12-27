// SPDX-License-Identifier: MPL-2.0
//! Draws the Washington landmarks: the Monument on its knoll and the memorials of the Mall.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example washington -- [--view monument|...|all]
//!  [--size WxH] [--samples S] [--out DIR]`

#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
mod mall;
#[path = "../townhouse/render.rs"]
mod render;

use std::time::Instant;

use bevy_math::DVec2;
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::dc_lincoln_memorial::{LincolnSpec, lincoln_memorial};
use foreplay_polyamour::dc_supreme_court::{CourtSpec, supreme_court};
use foreplay_polyamour::dc_capitol::{CapitolSpec, capitol};
use foreplay_polyamour::dc_jefferson_memorial::{JeffersonSpec, jefferson_memorial};
use foreplay_polyamour::dc_washington_monument::{MonumentSpec, washington_monument};
use house::Scene;
use mall::mat;
use render::{Options, Res, View, draw, look};

fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Marble => mat::WHITE_MARBLE,
        Stuff::Stucco | Stuff::Plaster => mat::PAINTED,
        Stuff::PaintedWood => mat::JOINERY,
        Stuff::Glass => mat::GLASS,
        Stuff::CastIron => mat::PAINTED,
        Stuff::WroughtIron | Stuff::Steel | Stuff::PaintedSteel | Stuff::Aluminium | Stuff::Stainless => mat::IRON,
        Stuff::Lead | Stuff::Zinc => mat::LEAD,
        Stuff::Slate => mat::SLATE,
        Stuff::Terracotta => mat::CLAY,
        Stuff::GlazedTile => mat::GLAZED,
        Stuff::Water => mat::WATER,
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
    let opt = Options::from_args("washington")?;
    let wants = |v: &View| opt.view == "all" || v.name.ends_with(&opt.view);
    let cam = |eye, target, fov, rise, near, far| look(opt.size, eye, target, fov, rise, near, far);
    let shader = include_str!("material.wgsl");

    let views = [
        View { name: "monument", cam: cam([-120.0, 1.6, 235.0], [-8.0, 75.0, 0.0], 34.0, 0.0, 0.5, 2000.0), sun: ([0.0, 85.0, 0.0], 120.0), reach: 260.0, exposure: 0.48 },
        View { name: "monument_foot", cam: cam([-26.0, 1.7, 42.0], [0.0, 22.0, 0.0], 48.0, 0.0, 0.3, 1500.0), sun: ([0.0, 20.0, 0.0], 45.0), reach: 200.0, exposure: 0.48 },
        View { name: "monument_top", cam: cam([-38.0, 150.0, 60.0], [0.0, 158.0, 0.0], 30.0, 0.0, 0.5, 1500.0), sun: ([0.0, 158.0, 0.0], 16.0), reach: 200.0, exposure: 0.48 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut s = load(&washington_monument(&MonumentSpec::default())?, "washington monument", t);
        mall::knoll(&mut s, [-120.0, 235.0], DVec2::new(0.45, -0.89));
        draw(&s, shader, &views, &opt)?;
    }
    let views = [
        View { name: "lincoln", cam: cam([-34.0, 3.2, 112.0], [0.0, 10.0, 0.0], 36.0, 0.18, 0.5, 2000.0), sun: ([0.0, 12.0, 10.0], 60.0), reach: 160.0, exposure: 0.48 },
        View { name: "lincoln_steps", cam: cam([-12.0, 6.0, 46.0], [0.0, 16.0, 8.0], 50.0, 0.0, 0.3, 1500.0), sun: ([0.0, 15.0, 10.0], 40.0), reach: 120.0, exposure: 0.48 },
        View { name: "lincoln_inside", cam: cam([0.0, 10.5, 9.5], [0.0, 13.5, -8.0], 74.0, 0.0, 0.2, 500.0), sun: ([0.0, 15.0, 0.0], 40.0), reach: 100.0, exposure: 0.95 },
        View { name: "lincoln_statue", cam: cam([0.0, 12.0, 9.0], [0.0, 15.2, -6.0], 46.0, 0.0, 0.2, 500.0), sun: ([0.0, 15.0, 0.0], 40.0), reach: 100.0, exposure: 1.5 },
        View { name: "lincoln_gettysburg", cam: cam([-3.0, 10.8, 7.5], [24.0, 12.8, -1.0], 46.0, 0.0, 0.2, 500.0), sun: ([0.0, 15.0, 0.0], 40.0), reach: 100.0, exposure: 0.95 },
        View { name: "lincoln_bust", cam: cam([0.0, 17.6, -1.2], [0.0, 16.8, -6.0], 40.0, 0.0, 0.2, 500.0), sun: ([0.0, 15.0, 0.0], 40.0), reach: 100.0, exposure: 1.5 },
        View { name: "lincoln_statue_side", cam: cam([6.5, 14.0, 1.5], [0.0, 15.0, -6.0], 50.0, 0.0, 0.2, 500.0), sun: ([0.0, 15.0, 0.0], 40.0), reach: 100.0, exposure: 1.5 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut s = load(&lincoln_memorial(&LincolnSpec::default())?, "lincoln memorial", t);
        mall::west_end(&mut s, [-34.0, 112.0], DVec2::new(0.29, -0.96));
        draw(&s, shader, &views, &opt)?;
    }

    let views = [
        View { name: "court", cam: cam([-70.0, 1.7, 175.0], [0.0, 18.0, 30.0], 40.0, 0.0, 0.5, 2000.0), sun: ([0.0, 15.0, 0.0], 110.0), reach: 220.0, exposure: 0.48 },
        View { name: "court_steps", cam: cam([-5.0, 2.0, 95.0], [0.0, 17.0, 55.0], 50.0, 0.0, 0.3, 1500.0), sun: ([0.0, 15.0, 40.0], 50.0), reach: 140.0, exposure: 0.48 },
        View { name: "court_air", cam: cam([-150.0, 95.0, 160.0], [0.0, 5.0, 0.0], 38.0, 0.0, 0.5, 3000.0), sun: ([0.0, 15.0, 0.0], 130.0), reach: 600.0, exposure: 0.48 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut s = load(&supreme_court(&CourtSpec::default())?, "supreme court", t);
        mall::hill_street(&mut s, [-70.0, 175.0], DVec2::new(0.37, -0.93));
        draw(&s, shader, &views, &opt)?;
    }

    let views = [
        View { name: "capitol", cam: cam([-170.0, 45.0, 250.0], [0.0, 22.0, 0.0], 40.0, 0.0, 0.5, 3000.0), sun: ([0.0, 40.0, 0.0], 220.0), reach: 400.0, exposure: 0.48 },
        View { name: "capitol_front", cam: cam([25.0, 1.7, 112.0], [0.0, 24.0, 20.0], 56.0, 0.0, 0.5, 2000.0), sun: ([0.0, 30.0, 40.0], 150.0), reach: 260.0, exposure: 0.48 },
        View { name: "capitol_rotunda", cam: cam([0.0, 8.4, 13.0], [0.0, 24.0, -14.0], 76.0, 0.0, 0.2, 500.0), sun: ([0.0, 30.0, 0.0], 40.0), reach: 80.0, exposure: 1.1 },
        View { name: "capitol_dome", cam: cam([30.0, 30.0, 95.0], [0.0, 55.0, 0.0], 42.0, 0.0, 0.5, 2000.0), sun: ([0.0, 50.0, 0.0], 70.0), reach: 160.0, exposure: 0.48 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut s = load(&capitol(&CapitolSpec::default())?, "capitol", t);
        mall::hill_street(&mut s, [-60.0, 330.0], DVec2::new(0.18, -0.98));
        draw(&s, shader, &views, &opt)?;
    }

    let views = [
        View { name: "jefferson", cam: cam([-40.0, 1.5, 150.0], [0.0, 17.0, 0.0], 34.0, 0.0, 0.5, 2000.0), sun: ([0.0, 15.0, 0.0], 90.0), reach: 220.0, exposure: 0.48 },
        View { name: "jefferson_steps", cam: cam([-10.0, 1.8, 60.0], [0.0, 16.0, 20.0], 52.0, 0.0, 0.3, 1500.0), sun: ([0.0, 15.0, 20.0], 55.0), reach: 140.0, exposure: 0.48 },
        View { name: "jefferson_inside", cam: cam([0.0, 7.4, 11.5], [0.0, 16.0, -10.0], 70.0, 0.0, 0.2, 500.0), sun: ([0.0, 15.0, 0.0], 40.0), reach: 100.0, exposure: 0.95 },
        View { name: "jefferson_statue", cam: cam([1.5, 9.0, 9.5], [0.0, 10.3, 0.0], 42.0, 0.0, 0.2, 500.0), sun: ([0.0, 15.0, 0.0], 40.0), reach: 100.0, exposure: 0.95 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut s = load(&jefferson_memorial(&JeffersonSpec::default())?, "jefferson memorial", t);
        mall::basin(&mut s, [-40.0, 150.0], DVec2::new(0.26, -0.97));
        draw(&s, shader, &views, &opt)?;
    }
    Ok(())
}
