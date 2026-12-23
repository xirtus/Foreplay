// SPDX-License-Identifier: MPL-2.0
//! Draws the hand-built set on TerrainForge land: the log cabin in the woods, inside and out.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example vernacular -- [--view cabin|cabin_inside|all]
//!  [--size WxH] [--samples S] [--out DIR]`

mod ground;
#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
#[allow(dead_code)]
#[path = "../townhouse/render.rs"]
mod render;

use std::time::Instant;

use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::woods_cabin::{CabinSpec, cabin_on};
use foreplay_terrain::landform::MapPlace;
use ground::{Land, mat};
use house::Scene;
use render::{Options, Quality, Renderer, Res, Sun, View, look};

fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Bark => mat::LOGS,
        Stuff::Timber | Stuff::PaintedWood => mat::BOARDS,
        Stuff::Mortar => mat::DAUB,
        Stuff::Granite | Stuff::Sandstone | Stuff::Limestone => mat::FIELDSTONE,
        Stuff::Glass => mat::GLASS,
        Stuff::Cloth | Stuff::Rope => mat::TEXTILE,
        Stuff::GlazedTile => mat::ZELLIGE,
        Stuff::Adobe | Stuff::Earth => mat::EARTH_WALL,
        Stuff::Plaster | Stuff::Stucco => mat::PLASTER,
        Stuff::Terracotta | Stuff::Brick => mat::CLAY,
        Stuff::CastIron | Stuff::WroughtIron | Stuff::Steel => mat::IRON,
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

/// `sun` is the direction towards the sun; `room` is light inside, haze per metre, 1 = inside, 0.
struct Light {
    sun: [f32; 3],
    room: [f32; 4],
    spots: Vec<[f32; 4]>,
}

fn paint(s: &Scene, v: &View, l: &Light, opt: &Options) -> Res<()> {
    let n = l.sun.iter().map(|x| x * x).sum::<f32>().sqrt();
    let sun = Sun { dir: l.sun.map(|x| x / n), ..Default::default() };
    let mut lights = vec![l.room];
    lights.extend_from_slice(&l.spots);
    let mut r = Renderer::new(&s.protos, &s.instances, &[], include_str!("material.wgsl"), Quality::still(opt.size, opt.samples))?;
    let (img, [shadow, ms]) = r.frame(v, &sun, &lights, &s.instances, |_| true)?;
    img.save(opt.out.join(format!("{}.png", v.name)))?;
    println!("{}: {} pieces in the scene; shadow maps {shadow:.0} ms, picture {ms:.0} ms", v.name, s.instances.len());
    Ok(())
}

fn main() -> Res<()> {
    let opt = Options::from_args("vernacular")?;
    let wants = |v: &str| opt.view == "all" || opt.view == v;
    let cam = |eye, target, fov, rise, near, far| look(opt.size, eye, target, fov, rise, near, far);

    if wants("cabin") || wants("cabin_inside") {
        let t = Instant::now();
        let land = Land::grow(MapPlace::Highland, 11, 320.0, 1280, 12.0)?;
        println!("land grown in {:.1} s", t.elapsed().as_secs_f32());
        let spec = CabinSpec::default();
        let t = Instant::now();
        let model = cabin_on(&spec, &|x, z| land.h(x, z))?;
        let kinds = |s: &mut Scene| ground::hornbeams(s, &[1337, 77, 9], 14.0);
        if wants("cabin") {
            let mut s = load(&model, "log cabin", t);
            let eye = [-7.8, land.h(-7.8, 10.5) + 1.65, 10.5];
            land.sheet(&mut s, [eye[0], eye[2]], 150.0, 0.25, 0.0);
            let k = kinds(&mut s)?;
            let view_line = |x: f64, z: f64| {
                // keep the cabin and the view to it clear
                let (dx, dz) = (x - eye[0], z - eye[2]);
                let to = (0.0 - eye[0], 0.0 - eye[2]);
                let along = (dx * to.0 + dz * to.1) / (to.0 * to.0 + to.1 * to.1);
                let off = (dx * to.1 - dz * to.0).abs() / (to.0 * to.0 + to.1 * to.1).sqrt();
                (x.abs() > 6.5 || z.abs() > 6.0) && !(along > -0.2 && along < 1.2 && off < 3.5)
            };
            ground::wood(&mut s, &land, &k, 260, 70.0, &view_line, 3);
            ground::undergrowth(&mut s, &land, [eye[0], eye[2]], 26.0, &|x, z| x.abs() > 4.2 || z.abs() > 5.5);
            let v = View { name: "cabin", cam: cam(eye.map(|x| x as f32), [0.3, (spec.floor() * 0.0 + 1.6) as f32, -0.4], 52.0, 0.0, 0.2, 900.0), sun: ([0.0, 2.0, 0.0], 18.0), reach: 60.0, exposure: 0.55 };
            paint(&s, &v, &Light { sun: [0.55, 0.62, 0.45], room: [0.0, 0.0030, 0.0, 0.0], spots: vec![] }, &opt)?;
        }
        if wants("cabin_inside") {
            let t = Instant::now();
            let mut s = load(&model, "log cabin", t);
            land.sheet(&mut s, [0.0, 0.0], 150.0, 0.5, 0.0);
            let floor = model.storeys[0].elevation as f32;
            let eye = [2.15f32, floor + 1.55, 0.9];
            let v = View { name: "cabin_inside", cam: cam(eye, [-2.4, floor + 0.9, -0.5], 68.0, 0.0, 0.05, 200.0), sun: ([0.0, 2.0, 0.0], 10.0), reach: 30.0, exposure: 0.7 };
            // fire light from the hearth and daylight from the door
            let fire = [-2.75f32, floor + 0.3, 0.0];
            paint(&s, &v, &Light { sun: [0.55, 0.62, 0.45], room: [0.035, 0.0, 1.0, 0.0], spots: vec![[fire[0], fire[1], fire[2], 14.0], [-0.6, floor + 1.0, 2.3, 9.0]] }, &opt)?;
        }
    }
    Ok(())
}
