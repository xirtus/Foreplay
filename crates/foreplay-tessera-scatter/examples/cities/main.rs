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
/// The iron-and-glass renderer: glass in a layer of its own that dims the sun instead of stopping it.
#[allow(dead_code)]
#[path = "../iron_glass/render.rs"]
mod glass;

use std::time::Instant;

use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::city_arc::{ArcSpec, arc_de_triomphe};
use foreplay_polyamour::city_berlin::{GateSpec, brandenburg_gate};
use foreplay_polyamour::city_crystal_palace::{CrystalPalaceSpec, crystal_palace};
use foreplay_polyamour::city_eiffel::{EiffelSpec, eiffel_tower};
use foreplay_polyamour::city_london::{ClockTowerSpec, elizabeth_tower};
use foreplay_polyamour::city_paris::{RowSpec, haussmann_row};
use foreplay_polyamour::city_reichstag::{ReichstagSpec, reichstag};
use foreplay_polyamour::city_tower_bridge::{TowerBridgeSpec, tower_bridge};
use bevy_math::DVec3;
use house::Scene;
use land::mat;
use render::{Options, Res, View, draw, look};

/// Materials of the city shader beyond the classical ones.
const DOOR_PAINT: u32 = 5;
const ZINC: u32 = 12;
const PLASTER: u32 = 14;
const EIFFEL_PAINT: u32 = 15;
/// Paint on iron and steel by the piece's tint: Tower Bridge blue and white, Owen Jones's blue,
/// red and yellow, bare deal boards.
const PAINT: u32 = 16;
/// Clear float glass seen from outside (and the mirrors of the Reichstag cone, tint 1), and steel
/// painted white-grey. Ids 40 and 41: 20-23 were already taken by the classical materials.
const CLEAR_GLASS: u32 = 40;
const WHITE_STEEL: u32 = 41;
/// Copper weathered green.
const VERDIGRIS: u32 = 42;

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
        Stuff::Water => 22,
        _ => mat::DARK,
    }
}

/// Old copper roofs gone green, gilt where it is gilt.
fn copper(s: Stuff) -> u32 {
    match s {
        Stuff::Verdigris => VERDIGRIS,
        _ => material(s),
    }
}

/// Tower Bridge: its steel is painted by tint.
fn bridge_material(s: Stuff) -> u32 {
    match s {
        Stuff::PaintedSteel => PAINT,
        Stuff::Concrete => mat::DARK,
        _ => material(s),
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

/// The Crystal Palace, drawn with the iron-and-glass shader: cast and wrought iron in Owen Jones's
/// colours, cream joinery, deal floors.
fn palace_material(s: Stuff) -> u32 {
    match s {
        Stuff::CastIron | Stuff::WroughtIron | Stuff::Timber => PAINT,
        Stuff::PaintedWood => 3,
        Stuff::Steel => 5,
        Stuff::Glass => 20,
        Stuff::Water => 21,
        _ => 1,
    }
}

/// What the iron-and-glass shader lacks for the Crystal Palace: Owen Jones's paint and a lawn.
const PALACE_CASES: &str = "        case 16u: {                                            // Owen Jones's paint by tone: 2 blue, 3 red, 4 yellow; 5 bare deal boards
            var c = vec3f(0.030, 0.080, 0.30);
            if (tone == 3.0) { c = vec3f(0.42, 0.040, 0.030); }
            if (tone == 4.0) { c = vec3f(0.64, 0.46, 0.09); }
            o.rough = 0.40; o.f0 = 0.05;
            if (tone == 5.0) {
                let grain = vnoise(vec3f(w.x * 0.4, w.y * 30.0, w.z * 30.0) + r * 13.0);
                c = mix(vec3f(0.36, 0.25, 0.14), vec3f(0.50, 0.37, 0.22), r) * (0.82 + 0.3 * grain);
                o.rough = 0.65;
            }
            c *= 0.90 + 0.16 * fbm3(w * 1.3) + 0.04 * r;
            o.albedo = c;
        }
        case 17u: {                                            // mown lawn of the park
            let stripe = smoothstep(-0.25, 0.25, sin((w.x + w.z * 0.35) * 0.35));
            var c = mix(vec3f(0.070, 0.110, 0.025), vec3f(0.115, 0.150, 0.040), stripe * 0.7);
            c *= 0.75 + 0.5 * fbm3(w * 0.4);
            o.albedo = c; o.rough = 0.9;
            o.n = bump(w * vec3f(1.0, 0.0, 1.0), n0, 30.0, 0.15 * smoothstep(60.0, 8.0, dist));
        }
";

/// Solid pieces, and glass and water apart, for the iron-and-glass renderer.
fn layers(m: &BuildingModel, material: fn(Stuff) -> u32) -> [Scene; 2] {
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

/// Like [`draw`], with the air of a clear city day: far views over hundreds of metres keep their
/// outline instead of fading into the sky.
fn draw_clear(s: &Scene, material: &str, views: &[View], opt: &Options) -> Res<()> {
    let mut r = render::Renderer::new(&s.protos, &s.instances, &[], material, render::Quality::still(opt.size, opt.samples))?;
    r.distance_haze(0.0004);
    for v in views.iter().filter(|v| opt.view == "all" || v.name.ends_with(&opt.view)) {
        let (img, [shadow_ms, ms]) = r.frame(v, &render::Sun::default(), &s.streaks, &s.instances, |_| true)?;
        img.save(opt.out.join(format!("{}.png", v.name)))?;
        println!("{}: {} pieces; shadow maps {shadow_ms:.0} ms, picture {ms:.0} ms", v.name, s.instances.len());
    }
    Ok(())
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
        draw_clear(&s, shader, &views, &opt)?;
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
        draw_clear(&s, shader, &views, &opt)?;
    }
    let views = [
        View { name: "zwinger", cam: cam([-40.0, 1.7, -30.0], [80.0, 9.0, 20.0], 62.0, 0.12, 0.5, 1500.0), sun: ([30.0, 10.0, 0.0], 120.0), reach: 220.0, exposure: 0.50 },
        View { name: "zwinger_crown", cam: cam([-14.0, 1.7, -20.0], [0.0, 16.0, -62.0], 58.0, 0.0, 0.5, 900.0), sun: ([0.0, 15.0, -60.0], 30.0), reach: 120.0, exposure: 0.50 },
        View { name: "zwinger_wall", cam: cam([60.0, 1.7, 8.0], [104.0, 11.0, -8.0], 60.0, 0.0, 0.5, 900.0), sun: ([95.0, 10.0, 20.0], 40.0), reach: 120.0, exposure: 0.50 },
        View { name: "zwinger_moat", cam: cam([-70.0, 3.0, -125.0], [0.0, 12.0, -62.0], 56.0, 0.1, 0.5, 1500.0), sun: ([0.0, 12.0, -62.0], 90.0), reach: 200.0, exposure: 0.50 },
        View { name: "zwinger_garden", cam: cam([-62.0, 2.2, -40.0], [10.0, 6.0, 10.0], 62.0, 0.1, 0.5, 1500.0), sun: ([0.0, 10.0, 0.0], 120.0), reach: 220.0, exposure: 0.50 },
    ];
    // eye and target on the ground of each view, for the grass near it
    let spots = [("zwinger", [-40.0, -30.0], [80.0, 20.0]), ("zwinger_crown", [-14.0, -20.0], [0.0, -62.0]), ("zwinger_wall", [60.0, 8.0], [104.0, -8.0]), ("zwinger_moat", [-70.0, -125.0], [0.0, -62.0]), ("zwinger_garden", [-62.0, -40.0], [10.0, 10.0])];
    for v in views.iter().filter(|v| wants(v)) {
        let t = Instant::now();
        // the Zwinger with the opera house across the Theaterplatz, its curved front to the south-east
        let mut m = foreplay_polyamour::city_dresden::zwinger(&Default::default())?;
        m.append(&foreplay_polyamour::city_dresden::semperoper(&Default::default())?, bevy_math::DVec3::new(-40.0, 0.0, 178.0), -std::f64::consts::FRAC_PI_2);
        let mut s = load_with(&m, "zwinger", t, copper);
        let (eye, to) = spots.iter().find(|q| q.0 == v.name).map_or(([0.0, 0.0], [0.0, 1.0]), |q| (q.1, q.2));
        let look = bevy_math::DVec2::new(to[0] - eye[0], to[1] - eye[1]).normalize();
        land::zwinger_garden(&mut s, eye, look);
        draw_clear(&s, shader, std::slice::from_ref(v), &opt)?;
    }
    let views = [
        View { name: "semperoper", cam: cam([-62.0, 1.7, -118.0], [0.0, 17.0, -10.0], 56.0, 0.12, 0.5, 1500.0), sun: ([0.0, 15.0, 0.0], 110.0), reach: 200.0, exposure: 0.50 },
        View { name: "semperoper_exedra", cam: cam([-10.0, 1.7, -66.0], [0.0, 19.0, -36.0], 60.0, 0.0, 0.5, 900.0), sun: ([0.0, 18.0, -34.0], 30.0), reach: 100.0, exposure: 0.50 },
        View { name: "semperoper_back", cam: cam([95.0, 1.7, 120.0], [0.0, 20.0, 30.0], 56.0, 0.12, 0.5, 1500.0), sun: ([0.0, 20.0, 20.0], 110.0), reach: 200.0, exposure: 0.50 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut s = load_with(&foreplay_polyamour::city_dresden::semperoper(&Default::default())?, "semperoper", t, copper);
        land::plain(&mut s, 500.0);
        draw_clear(&s, shader, &views, &opt)?;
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
        draw_clear(&s, shader, &views, &opt)?;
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
        draw_clear(&s, shader, &views, &opt)?;
    }
    let views = [
        View { name: "eiffel", cam: cam([-120.0, 1.7, 250.0], [0.0, 150.0, 0.0], 62.0, 0.16, 1.0, 3000.0), sun: ([0.0, 140.0, 0.0], 190.0), reach: 400.0, exposure: 0.50 },
        View { name: "eiffel_under", cam: cam([-30.0, 1.7, 75.0], [0.0, 45.0, 0.0], 62.0, 0.1, 0.5, 2000.0), sun: ([0.0, 40.0, 0.0], 90.0), reach: 250.0, exposure: 0.50 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut s = load(&eiffel_tower(&EiffelSpec::default())?, "eiffel tower", t);
        land::square(&mut s);
        draw_clear(&s, shader, &views, &opt)?;
    }
    // the near version for breaking, with one leg pulled apart member by member
    let views = [View { name: "eiffel_apart", cam: cam([-12.0, 1.7, 112.0], [42.0, 22.0, 40.0], 60.0, 0.05, 0.5, 2000.0), sun: ([40.0, 25.0, 40.0], 60.0), reach: 140.0, exposure: 0.50 }];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut m = foreplay_polyamour::city_eiffel::eiffel_tower_pieces(&EiffelSpec::default())?;
        let centre = DVec3::new(42.0, 24.0, 42.0);
        for p in &mut m.pieces {
            let at = DVec3::new(f64::from(p.m[0][3]), f64::from(p.m[1][3]), f64::from(p.m[2][3]));
            if at.x > 8.0 && at.z > 8.0 && at.y < 62.0 {
                let to = at + (at - centre) * 0.22;
                for r in 0..3 {
                    p.m[r][3] = to[r] as f32;
                }
            }
        }
        println!("eiffel_apart: {} pieces", m.pieces.len());
        let mut s = load(&m, "eiffel tower taken apart", t);
        land::square(&mut s);
        draw_clear(&s, shader, &views, &opt)?;
    }
    let views = [
        View { name: "bigben", cam: cam([-38.0, 1.7, 70.0], [0.0, 50.0, 0.0], 62.0, 0.0, 0.5, 900.0), sun: ([0.0, 48.0, 0.0], 60.0), reach: 150.0, exposure: 0.50 },
        View { name: "bigben_clock", cam: cam([-12.0, 44.0, 30.0], [0.0, 58.0, 6.0], 42.0, 0.0, 0.5, 400.0), sun: ([0.0, 60.0, 0.0], 18.0), reach: 60.0, exposure: 0.50 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut s = load(&elizabeth_tower(&ClockTowerSpec::default())?, "elizabeth tower", t);
        land::square(&mut s);
        draw_clear(&s, shader, &views, &opt)?;
    }
    let views = [
        View { name: "towerbridge", cam: cam([95.0, 4.0, 245.0], [0.0, 26.0, 0.0], 48.0, 0.12, 1.0, 3000.0), sun: ([0.0, 25.0, 0.0], 170.0), reach: 300.0, exposure: 0.50 },
        View { name: "towerbridge_close", cam: cam([-22.0, 9.0, 66.0], [38.0, 33.0, 0.0], 58.0, 0.0, 0.5, 1500.0), sun: ([40.0, 30.0, 0.0], 50.0), reach: 120.0, exposure: 0.50 },
    ];
    if views.iter().any(wants) {
        let t = Instant::now();
        let mut s = load_with(&tower_bridge(&TowerBridgeSpec::default())?, "tower bridge", t, bridge_material);
        thames(&mut s, 133.9);
        draw_clear(&s, shader, &views, &opt)?;
    }
    if ["crystalpalace", "crystalpalace_inside"].iter().any(|n| opt.view == "all" || opt.view == *n) {
        let t = Instant::now();
        let m = crystal_palace(&CrystalPalaceSpec::default())?;
        println!("crystal palace: {} pieces, {} shapes, {} triangles at full detail, built in {:.2} s", m.pieces.len(), m.shapes.len(), m.triangles(0), t.elapsed().as_secs_f32());
        let (lo, hi) = m.bounds().ok_or("empty")?;
        let [mut solid, clear] = layers(&m, palace_material);
        // Hyde Park: lawn all round
        solid.block(DVec3::new(-700.0, -0.6, -700.0), DVec3::new(700.0, -0.04, 700.0), 0.0, 17, 0.0);
        let hall = ([lo.x as f32, -1.0, lo.z as f32], [hi.x as f32, hi.y as f32, hi.z as f32]);
        let gcam = |eye, target, fov, rise, near, far| glass::look(opt.size, eye, target, fov, rise, near, far);
        let views = [
            glass::View { name: "crystalpalace", cam: gcam([-95.0, 1.7, 150.0], [-5.0, 14.0, 0.0], 52.0, 0.12, 0.5, 2000.0), sun: ([0.0, 15.0, 0.0], 110.0), reach: 220.0, exposure: 0.50, mirror: -100.0, hall, haze: 0.0003 },
            glass::View { name: "crystalpalace_inside", cam: gcam([-62.0, 1.7, 3.0], [0.0, 13.0, 0.0], 66.0, 0.0, 0.2, 800.0), sun: ([0.0, 15.0, 0.0], 110.0), reach: 220.0, exposure: 0.60, mirror: -100.0, hall, haze: 0.0006 },
        ];
        let views: Vec<glass::View> = views.into_iter().filter(|v| opt.view == "all" || v.name == opt.view).collect();
        let shader = include_str!("../iron_glass/material.wgsl");
        let anchor = "        case 4u: {";
        if !shader.contains(anchor) {
            return Err("the iron-and-glass shader has changed: no place for the palace's paint".into());
        }
        let shader = shader.replacen(anchor, &format!("{PALACE_CASES}{anchor}"), 1);
        let gopt = glass::Options { size: opt.size, samples: opt.samples, out: opt.out.clone(), view: opt.view.clone() };
        glass::draw(&solid, &clear, &shader, &views, &gopt)?;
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

/// The Thames at high water between granite embankments at `bank`, the banks with their roads
/// down from the bridge and plain warehouses along them.
fn thames(s: &mut Scene, bank: f64) {
    let v3 = DVec3::new;
    s.block(v3(-bank - 2.0, -8.0, -900.0), v3(bank + 2.0, -0.6, 900.0), 0.0, mat::WATER, 0.0);
    for side in [-1.0f64, 1.0] {
        let x = side * bank;
        let (a, b) = (x, x + side * 3.0);
        s.block(v3(a.min(b), -8.0, -900.0), v3(a.max(b), 4.6, 900.0), 0.02, mat::PAVING, 0.0);
        let (a, b) = (x + side * 3.0, x + side * 700.0);
        s.block(v3(a.min(b), -2.0, -900.0), v3(a.max(b), 4.4, 900.0), 0.0, mat::PAVING, 0.0);
        // the approach falls from the road on the bridge to the bank
        let x0 = side * (bank + 14.0);
        for i in 0..16 {
            let t = f64::from(i) / 16.0;
            let y = 10.4 - (10.4 - 4.4) * t;
            let (a, b) = (x0 + side * 120.0 * t, x0 + side * 120.0 * (t + 1.0 / 16.0));
            s.block(v3(a.min(b), 4.4, -9.15), v3(a.max(b), y, 9.15), 0.02, mat::LIMESTONE, 0.0);
        }
        // warehouses along the river, upstream and downstream of the bridge
        for k in 0..10 {
            let z = -400.0 + 80.0 * f64::from(k) + if k >= 5 { 60.0 } else { 0.0 };
            if z.abs() < 40.0 {
                continue;
            }
            let h = 14.0 + 6.0 * f64::from((k * 7 + if side > 0.0 { 3 } else { 0 }) % 4);
            let (a, b) = (x + side * 18.0, x + side * 48.0);
            s.block(v3(a.min(b), 4.4, z), v3(a.max(b), 4.4 + h, z + 60.0), 0.05, mat::CLAY, 0.0);
        }
    }
}
