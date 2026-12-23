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
use foreplay_polyamour::nyc_grand_central::{GrandCentralSpec, grand_central};
use foreplay_polyamour::nyc_library::{LibrarySpec, public_library};
use house::Scene;
use mall::mat;
use render::{Options, Quality, Renderer, Res, Sun, View, look};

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
        Stuff::Gilt => city::mat::GOLD,
        Stuff::Bronze => mat::BRASS,
        _ => mat::DARK,
    }
}

fn load(m: &BuildingModel, name: &str, t: Instant) -> Scene {
    println!("{name}: {} pieces, {} shapes, {} triangles at full detail, built in {:.2} s", m.pieces.len(), m.shapes.len(), m.triangles(0), t.elapsed().as_secs_f32());
    let mut s = Scene::default();
    s.model(m, material);
    s
}

/// Haze over a city street, per metre.
const HAZE: f32 = 0.0009;

fn paint(s: &Scene, material: &str, views: &[View], haze: f32, opt: &Options) -> Res<()> {
    let mut r = Renderer::new(&s.protos, &s.instances, &[], material, Quality::still(opt.size, opt.samples))?;
    r.distance_haze(haze);
    for v in views.iter().filter(|v| opt.view == "all" || v.name.ends_with(&opt.view)) {
        let (img, [shadow, ms]) = r.frame(v, &Sun::default(), &s.streaks, &s.instances, |_| true)?;
        img.save(opt.out.join(format!("{}.png", v.name)))?;
        println!("{}: {} pieces in the scene; shadow maps {shadow:.0} ms, picture {ms:.0} ms", v.name, s.instances.len());
    }
    Ok(())
}

/// Views of what is inside a building: the names on `_cut` and `_section` open it along the middle,
/// the others stand in its rotunda, in the light of `light`.
fn inside(views: &[View], m: &BuildingModel, name: &str, light: &str, shader: &str, opt: &Options) -> Res<()> {
    for v in views.iter().filter(|v| opt.view == "all" || v.name.ends_with(&opt.view)) {
        if v.name.ends_with("_cut") || v.name.ends_with("_section") {
            let mut half = m.clone();
            let mut b = m.boxes().into_iter();
            half.pieces.retain(|_| b.next().is_some_and(|b| b.center.x > -0.35));
            let mut s = load(&half, name, Instant::now());
            // on a plain floor under the footings, which are in the earth
            city::sheet(&mut s, bevy_math::DVec2::splat(-150.0), bevy_math::DVec2::splat(150.0), [60, 60], city::mat::PAVING, 5.0, &|_, _| -3.25);
            paint(&s, shader, std::slice::from_ref(v), 0.0, opt)?;
        } else {
            let mut s = Scene::default();
            s.model(m, |s| if s == Stuff::Glass { city::mat::LIGHT } else { material(s) });
            let lit = shader.replacen("    let l = normalize(SUN);", "    if (dist < 60.0) { return rotunda_light(s, k, n0, p, v); }\n    let l = normalize(SUN);", 1) + light;
            assert!(lit.contains("rotunda_light(s, k, n0, p, v); }"), "the light of the rotunda found its place");
            paint(&s, &lit, std::slice::from_ref(v), 0.0, opt)?;
        }
    }
    Ok(())
}

fn main() -> Res<()> {
    let opt = Options::from_args("new_york_historic")?;
    let wants = |v: &View| opt.view == "all" || v.name.ends_with(&opt.view);
    let cam = |eye, target, fov, rise, near, far| look(opt.size, eye, target, fov, rise, near, far);
    // the shared stones, with ours put in before the last case
    let shader = include_str!("../washington/material.wgsl").replacen("default:", include_str!("stone.wgsl"), 1)
        // streets between tall blocks get light back from the walls round them
        .replacen("    amb *= k.occ;", "    amb = (amb * 1.25 + vec3f(0.055, 0.052, 0.046)) * k.occ;", 1);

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
        paint(&s, &shader, &views, 0.00035, &opt)?;
    }

    let views = [
        View { name: "federal_front", cam: cam([6.5, 2.4, 58.0], [0.0, 9.6, 20.0], 47.0, 0.0, 0.2, 2000.0), sun: ([0.0, 9.0, 10.0], 42.0), reach: 120.0, exposure: 0.44 },
        View { name: "federal_corner", cam: cam([-27.0, 2.6, 50.0], [-1.5, 9.6, 12.0], 52.0, 0.0, 0.2, 2000.0), sun: ([0.0, 9.0, 0.0], 42.0), reach: 120.0, exposure: 0.44 },
        View { name: "federal_porch", cam: cam([-15.5, 4.9, 31.0], [1.0, 7.5, 24.0], 62.0, 0.0, 0.1, 2000.0), sun: ([-4.0, 9.0, 24.0], 18.0), reach: 80.0, exposure: 0.44 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let spec = FederalHallSpec::default();
        let mut s = load(&federal_hall(&spec)?, "federal hall", t);
        city::wall_street(&mut s, bevy_math::DVec2::new(spec.width, spec.length) * 0.5, 6.0, spec.pine_street);
        paint(&s, &shader, &views, HAZE, &opt)?;
    }

    let views = [
        View { name: "federal_cut", cam: cam([-48.0, 27.0, 36.0], [1.0, 6.8, 2.0], 35.0, 0.0, 1.0, 2000.0), sun: ([0.0, 9.0, 0.0], 42.0), reach: 160.0, exposure: 0.44 },
        View { name: "federal_section", cam: cam([-62.0, 9.5, 1.0], [0.0, 7.9, 1.0], 37.0, 0.0, 1.0, 2000.0), sun: ([0.0, 9.0, 0.0], 42.0), reach: 160.0, exposure: 0.44 },
        View { name: "federal_rotunda", cam: cam([0.6, 4.6, 8.4], [-0.8, 9.0, -6.0], 74.0, 0.0, 0.05, 400.0), sun: ([0.0, 9.0, 0.0], 30.0), reach: 60.0, exposure: 0.62 },
        View { name: "federal_dome", cam: cam([0.0, 3.6, 6.5], [0.0, 16.0, -1.0], 80.0, 0.0, 0.05, 400.0), sun: ([0.0, 9.0, 0.0], 30.0), reach: 60.0, exposure: 0.62 },
    ];
    if views.iter().any(wants) {
        inside(&views, &federal_hall(&FederalHallSpec::default())?, "federal hall, cut open", include_str!("rotunda.wgsl"), &shader, &opt)?;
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
        paint(&s, &shader, &views, HAZE, &opt)?;
    }
    let views = [
        View { name: "cityhall_cut", cam: cam([-44.0, 27.0, 34.0], [2.0, 8.0, 0.0], 40.0, 0.0, 1.0, 2000.0), sun: ([0.0, 9.0, 0.0], 48.0), reach: 160.0, exposure: 0.40 },
        View { name: "cityhall_section", cam: cam([-60.0, 10.5, 0.0], [0.0, 10.5, 0.0], 36.0, 0.0, 1.0, 2000.0), sun: ([0.0, 9.0, 0.0], 48.0), reach: 160.0, exposure: 0.40 },
        View { name: "cityhall_rotunda", cam: cam([0.35, 3.9, -4.6], [-0.1, 7.0, -11.0], 88.0, 0.0, 0.05, 400.0), sun: ([0.0, 9.0, -9.0], 30.0), reach: 60.0, exposure: 0.62 },
        View { name: "cityhall_gallery", cam: cam([2.6, 9.6, -4.9], [-1.2, 9.9, -11.0], 86.0, 0.0, 0.05, 400.0), sun: ([0.0, 9.0, -9.0], 30.0), reach: 60.0, exposure: 0.62 },
    ];
    if views.iter().any(wants) {
        inside(&views, &city_hall(&CityHallSpec::default())?, "city hall, cut open", include_str!("city_rotunda.wgsl"), &shader, &opt)?;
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
        paint(&s, &shader, &views, HAZE, &opt)?;
    }
    let view = |name, cam, sun, reach, exposure| View { name, cam, sun, reach, exposure };
    let views = [
        View { name: "library_cut", cam: cam([-105.0, 62.0, 62.0], [4.0, 8.0, 0.0], 40.0, 0.0, 1.0, 2500.0), sun: ([0.0, 12.0, 0.0], 90.0), reach: 300.0, exposure: 0.40 },
        View { name: "library_section", cam: cam([-125.0, 16.0, 2.0], [0.0, 14.0, 2.0], 38.0, 0.0, 1.0, 2500.0), sun: ([0.0, 12.0, 0.0], 90.0), reach: 300.0, exposure: 0.40 },
    ];
    if views.iter().any(wants) {
        inside(&views, &public_library(&LibrarySpec::default())?, "public library, cut open", include_str!("city_rotunda.wgsl"), &shader, &opt)?;
    }
    // the main reading room, in its own paints and light
    let views = [
        view("library_reading", cam([-41.0, 18.8, -27.35], [40.0, 21.4, -27.35], 74.0, 0.0, 0.1, 400.0), ([0.0, 20.0, -27.0], 60.0), 90.0, 0.62),
        view("library_tables", cam([-13.0, 16.7, -20.6], [-36.0, 18.2, -36.5], 66.0, 0.0, 0.05, 400.0), ([0.0, 20.0, -27.0], 60.0), 90.0, 0.62),
        view("library_ceiling", cam([-30.0, 16.6, -27.35], [-14.0, 29.0, -27.0], 74.0, 0.0, 0.05, 400.0), ([0.0, 20.0, -27.0], 60.0), 90.0, 0.62),
        view("library_desk", cam([-16.0, 17.0, -31.0], [0.0, 17.6, -25.5], 62.0, 0.0, 0.05, 400.0), ([0.0, 20.0, -27.0], 60.0), 90.0, 0.62),
    ];
    if views.iter().any(wants) {
        let mut s = Scene::default();
        s.model(&public_library(&LibrarySpec::default())?, |s| match s {
            Stuff::Travertine | Stuff::Marble => city::mat::HALL,
            Stuff::Timber => 54,
            Stuff::Cloth => 55,
            Stuff::Terracotta => 56,
            Stuff::Plaster => 57,
            Stuff::Bronze => 58,
            Stuff::Glass => 59,
            Stuff::StainedGlass => city::mat::LIGHT,
            s => material(s),
        });
        let lit = shader.replacen("    let l = normalize(SUN);", "    if (dist < 400.0) { return reading_light(s, k, n0, p, v, dist); }\n    let l = normalize(SUN);", 1) + include_str!("reading_room.wgsl");
        assert!(lit.contains("return reading_light("), "the light of the reading room found its place");
        paint(&s, &lit, &views, 0.0, &opt)?;
    }

    let views = [
        view("terminal_front", cam([0.0, 7.6, 150.0], [0.0, 25.0, 52.0], 42.0, 0.0, 0.3, 2500.0), ([0.0, 20.0, 58.0], 62.0), 180.0, 0.46),
        view("terminal_street", cam([-37.0, 1.7, 100.0], [3.0, 21.5, 52.0], 66.0, 0.0, 0.2, 2500.0), ([0.0, 20.0, 58.0], 62.0), 180.0, 0.46),
        view("terminal_clock", cam([5.0, 21.0, 122.0], [0.0, 44.4, 53.0], 19.0, 0.0, 1.0, 2500.0), ([0.0, 43.5, 53.0], 15.0), 120.0, 0.46),
        view("terminal_above", cam([-120.0, 62.0, 165.0], [0.0, 14.0, 0.0], 42.0, 0.0, 1.0, 2500.0), ([0.0, 20.0, 0.0], 130.0), 260.0, 0.46),
        view("terminal_hall", cam([31.2, 4.6, 0.8], [-41.0, 11.0, 0.0], 76.0, 0.0, 0.1, 400.0), ([0.0, 10.0, 0.0], 60.0), 90.0, 0.62),
        view("terminal_booth", cam([2.9, -0.35, 3.3], [0.0, 0.18, 0.0], 30.0, 0.0, 0.05, 400.0), ([0.0, 10.0, 0.0], 60.0), 90.0, 0.62),
        view("terminal_sky", cam([20.0, -2.4, 3.0], [-8.0, 29.0, -1.0], 74.0, 0.0, 0.05, 400.0), ([0.0, 10.0, 0.0], 60.0), 90.0, 0.62),
        view("terminal_zodiac", cam([0.0, 1.2, 0.4], [0.0, 30.0, 0.0], 75.0, 0.0, 0.05, 400.0), ([0.0, 10.0, 0.0], 60.0), 90.0, 0.62),
        view("terminal_stairs", cam([-12.0, -2.4, 9.0], [-40.0, 2.5, -2.0], 62.0, 0.0, 0.05, 400.0), ([0.0, 10.0, 0.0], 60.0), 90.0, 0.62),
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let spec = GrandCentralSpec::default();
        let m = grand_central(&spec)?;
        let mut s = Scene::default();
        println!("grand central: {} pieces, {} shapes, {} triangles at full detail, built in {:.2} s", m.pieces.len(), m.shapes.len(), m.triangles(0), t.elapsed().as_secs_f32());
        s.model(&m, |s| match s {
            // the hall's own stones and lights
            Stuff::Travertine | Stuff::Marble | Stuff::Plaster => city::mat::HALL,
            Stuff::StainedGlass => city::mat::LIGHT,
            Stuff::Cloth => city::mat::CANVAS,
            s => material(s),
        });
        let front = 52.5 + 50.0 * 0.3048;
        city::forty_second_street(&mut s, spec.width * 0.5, front, front - spec.length);
        let inside = shader.replacen("    let l = normalize(SUN);", "    if (in_hall(p)) { return hall_light(s, k, n0, p, v); }\n    let l = normalize(SUN);", 1) + include_str!("hall.wgsl");
        assert!(inside.contains("hall_light(s, k"), "the light of the hall found its place");
        paint(&s, &inside, &views, HAZE, &opt)?;
    }
    Ok(())
}
