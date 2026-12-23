// SPDX-License-Identifier: MPL-2.0
//! Draws the historic New York buildings: Brooklyn Bridge, Federal Hall, City Hall, the Public
//! Library and Grand Central.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example new_york_historic -- [--view bridge|...|all]
//!  [--size WxH] [--samples S] [--out DIR]`

#[allow(dead_code)]
mod city;
#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
#[path = "../washington/mall.rs"]
mod mall;
#[path = "../townhouse/render.rs"]
mod render;

use std::time::Instant;

use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::nyc_brooklyn_bridge::{BrooklynSpec, brooklyn_bridge};
use foreplay_polyamour::nyc_city_hall::{CityHallSpec, city_hall};
use foreplay_polyamour::nyc_federal_hall::{FederalHallSpec, federal_hall};
use foreplay_polyamour::nyc_library::{LibrarySpec, public_library};
use house::Scene;
use mall::mat;
use render::{Options, Res, View, draw, look};

fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Granite => city::mat::GRANITE,
        Stuff::Marble | Stuff::Limestone | Stuff::Travertine | Stuff::Sandstone => city::mat::STONE,
        Stuff::PaintedSteel | Stuff::CastIron | Stuff::WroughtIron => city::mat::STEEL,
        Stuff::Steel | Stuff::Stainless => city::mat::ROPE,
        Stuff::Paving => city::mat::PAVING,
        Stuff::Timber => city::mat::BOARDS,
        Stuff::Cloth => mat::FLAG,
        Stuff::Stucco | Stuff::Plaster => mat::PAINTED,
        Stuff::PaintedWood => mat::JOINERY,
        Stuff::Glass => mat::GLASS,
        Stuff::Lead | Stuff::Zinc => mat::LEAD,
        Stuff::Verdigris => mat::VERDIGRIS,
        Stuff::Slate => mat::SLATE,
        Stuff::GlazedTile => city::mat::ENAMEL,
        Stuff::Terracotta | Stuff::Brick => mat::CLAY,
        Stuff::Concrete => mat::PAVING,
        Stuff::Bronze | Stuff::Gilt => mat::BRASS,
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
    let opt = Options::from_args("new_york_historic")?;
    let wants = |v: &View| opt.view == "all" || v.name.ends_with(&opt.view);
    let cam = |eye, target, fov, rise, near, far| look(opt.size, eye, target, fov, rise, near, far);
    // the shared stones, with ours put in before the last case
    let shader = include_str!("../washington/material.wgsl").replacen("default:", include_str!("stone.wgsl"), 1);

    let views = [
        View { name: "bridge", cam: cam([60.0, 26.0, 420.0], [-70.0, 44.0, 0.0], 48.0, 0.0, 1.0, 6000.0), sun: ([-60.0, 40.0, 0.0], 380.0), reach: 700.0, exposure: 0.5 },
        View { name: "bridge_tower", cam: cam([150.0, 9.0, 92.0], [243.0, 45.0, 0.0], 50.0, 0.0, 1.0, 5000.0), sun: ([243.0, 40.0, 0.0], 75.0), reach: 300.0, exposure: 0.5 },
        View { name: "bridge_walk", cam: cam([165.0, 46.6, 0.3], [243.0, 57.0, 0.0], 62.0, 0.0, 0.1, 5000.0), sun: ([225.0, 50.0, 0.0], 75.0), reach: 300.0, exposure: 0.5 },
        View { name: "bridge_deck", cam: cam([205.0, 52.0, 30.0], [240.0, 40.0, 4.0], 55.0, 0.0, 0.2, 5000.0), sun: ([235.0, 45.0, 0.0], 50.0), reach: 300.0, exposure: 0.5 },
        View { name: "bridge_shore", cam: cam([352.0, 5.0, 96.0], [262.0, 41.0, 0.0], 58.0, 0.0, 0.5, 5000.0), sun: ([270.0, 30.0, 0.0], 110.0), reach: 400.0, exposure: 0.5 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let spec = BrooklynSpec::default();
        let (m, facts) = brooklyn_bridge(&spec)?;
        println!("{facts:?}");
        let mut s = load(&m, "brooklyn bridge", t);
        city::river(&mut s, spec.main_span * 0.5);
        draw(&s, &shader, &views, &opt)?;
    }

    let views = [
        View { name: "federal_front", cam: cam([7.5, 1.75, 62.0], [0.0, 8.2, 20.0], 58.0, 0.0, 0.2, 2000.0), sun: ([0.0, 9.0, 10.0], 42.0), reach: 120.0, exposure: 0.44 },
        View { name: "federal_corner", cam: cam([-33.0, 1.9, 47.0], [-2.0, 8.4, 6.0], 62.0, 0.0, 0.2, 2000.0), sun: ([0.0, 9.0, 0.0], 42.0), reach: 120.0, exposure: 0.44 },
        View { name: "federal_porch", cam: cam([-15.5, 4.9, 31.0], [1.0, 7.5, 24.0], 62.0, 0.0, 0.1, 2000.0), sun: ([-4.0, 9.0, 24.0], 18.0), reach: 80.0, exposure: 0.44 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let spec = FederalHallSpec::default();
        let mut s = load(&federal_hall(&spec)?, "federal hall", t);
        city::wall_street(&mut s, bevy_math::DVec2::new(spec.width, spec.length) * 0.5, 6.0, spec.pine_street);
        draw(&s, &shader, &views, &opt)?;
    }

    let views = [
        View { name: "cityhall_front", cam: cam([-6.0, 1.75, 68.0], [0.0, 11.5, 0.0], 52.0, 0.0, 0.2, 2000.0), sun: ([0.0, 12.0, 6.0], 46.0), reach: 120.0, exposure: 0.40 },
        View { name: "cityhall_wing", cam: cam([-46.0, 2.6, 44.0], [-8.0, 9.5, 8.0], 56.0, 0.0, 0.2, 2000.0), sun: ([-6.0, 12.0, 8.0], 40.0), reach: 120.0, exposure: 0.40 },
        View { name: "cityhall_cupola", cam: cam([-13.0, 21.0, 34.0], [0.0, 24.6, 6.0], 46.0, 0.0, 0.2, 2000.0), sun: ([0.0, 20.0, 6.0], 20.0), reach: 90.0, exposure: 0.40 },
        View { name: "cityhall_porch", cam: cam([-15.0, 1.7, 29.0], [0.0, 6.2, 10.0], 60.0, 0.0, 0.1, 2000.0), sun: ([0.0, 8.0, 10.0], 20.0), reach: 80.0, exposure: 0.40 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let spec = CityHallSpec::default();
        let mut s = load(&city_hall(&spec)?, "city hall", t);
        city::city_hall_park(&mut s, bevy_math::DVec2::new(spec.width, spec.depth) * 0.5, 22.0);
        draw(&s, &shader, &views, &opt)?;
    }

    let views = [
        View { name: "library_front", cam: cam([-9.0, 4.2, 108.0], [0.0, 13.0, 30.0], 50.0, 0.0, 0.2, 2500.0), sun: ([0.0, 12.0, 34.0], 60.0), reach: 160.0, exposure: 0.40 },
        View { name: "library_corner", cam: cam([-92.0, 15.0, 92.0], [-8.0, 10.0, 4.0], 58.0, 0.0, 0.2, 2500.0), sun: ([-14.0, 12.0, 20.0], 78.0), reach: 220.0, exposure: 0.40 },
        View { name: "library_portico", cam: cam([-15.0, 5.0, 62.0], [2.0, 13.5, 36.0], 62.0, 0.0, 0.1, 2500.0), sun: ([0.0, 12.0, 40.0], 26.0), reach: 100.0, exposure: 0.40 },
        View { name: "library_lion", cam: cam([-21.4, 3.3, 66.5], [-16.6, 3.3, 56.0], 40.0, 0.0, 0.1, 2500.0), sun: ([-15.0, 5.0, 54.0], 16.0), reach: 80.0, exposure: 0.40 },
        View { name: "library_back", cam: cam([72.0, 11.0, -112.0], [4.0, 14.0, -30.0], 56.0, 0.0, 0.2, 2500.0), sun: ([0.0, 14.0, -30.0], 74.0), reach: 200.0, exposure: 0.55 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let spec = LibrarySpec::default();
        let mut s = load(&public_library(&spec)?, "public library", t);
        city::fifth_avenue(&mut s, bevy_math::DVec2::new(spec.width, spec.depth) * 0.5);
        draw(&s, &shader, &views, &opt)?;
    }
    let views = [
        View { name: "test_group", cam: cam([1.0, -4.0, 26.0], [0.0, 3.2, 0.0], 32.0, 0.0, 0.2, 500.0), sun: ([0.0, 3.0, 0.0], 12.0), reach: 60.0, exposure: 0.44 },
    ];
    if views.iter().any(wants) {
        let mut m = BuildingModel::default();
        let at = bevy_math::DVec3::ZERO;
        m.tint = 1.0;
        let st = Stuff::Limestone;
        foreplay_polyamour::nyc_commerce::glory_of_commerce(&mut m, at, 1.0, st)?;
        foreplay_polyamour::nyc_commerce::tower_clock(&mut m, at, 1.98, st);
        foreplay_polyamour::nyc_commerce::broken_arch(&mut m, at, 7.0, 2.05, 0.75, 1.9, 0.35, st);
        draw(&load(&m, "group", Instant::now()), &shader, &views, &opt)?;
    }
    Ok(())
}
