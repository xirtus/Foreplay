// SPDX-License-Identifier: MPL-2.0
//! Draws the hand-built set on TerrainForge land: the log cabin in the woods, inside and out.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example vernacular -- [--view cabin|cabin_inside|tent|tent_inside|tent_cloth|tent_felt|camp|riad|riad_court|riad_room|koutoubia|koutoubia_hall|koutoubia_court|kasbah|all]
//!  [--size WxH] [--samples S] [--out DIR]`

mod carpet;
mod fabric;
mod ground;
#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
#[allow(dead_code)]
#[path = "../townhouse/render.rs"]
mod render;

use std::time::Instant;

use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::caravan_tent::{CampSpec, TentSpec, camp_on, tent_on};
use foreplay_polyamour::morocco_riad::{RiadSpec, riad_on};
use foreplay_polyamour::morocco_mosque::{MosqueSpec, koutoubia_on};
use foreplay_polyamour::morocco_kasbah::{KasbahSpec, tighremt_on};
use foreplay_polyamour::woods_cabin::{CabinSpec, cabin_on};
use foreplay_terrain::landform::MapPlace;
use ground::{Land, mat};
use house::Scene;
use render::{Options, Quality, Renderer, Res, Sun, View, look};

fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Bark => mat::LOGS,
        Stuff::Timber => mat::BOARDS,
        Stuff::PaintedWood => mat::CEDAR,
        Stuff::Water => mat::WATER,
        Stuff::Marble => mat::MARBLE,
        Stuff::Mortar => mat::DAUB,
        Stuff::Granite | Stuff::Limestone => mat::FIELDSTONE,
        Stuff::Sandstone => mat::SANDSTONE,
        Stuff::Glass => mat::GLASS,
        Stuff::Cloth | Stuff::Rope => mat::TEXTILE,
        Stuff::GlazedTile => mat::ZELLIGE,
        Stuff::Adobe | Stuff::Earth => mat::EARTH_WALL,
        Stuff::Plaster | Stuff::Stucco => mat::PLASTER,
        Stuff::Terracotta => mat::CLAY,
        Stuff::Brick => mat::BRICKWORK,
        Stuff::CastIron | Stuff::WroughtIron | Stuff::Steel => mat::IRON,
        Stuff::Bronze | Stuff::Gilt => mat::BRASS,
        _ => mat::DARK,
    }
}

fn load(m: &BuildingModel, name: &str, t: Instant) -> Scene {
    println!("{name}: {} pieces, {} shapes, {} triangles at full detail, built in {:.2} s", m.pieces.len(), m.shapes.len(), m.triangles(0), t.elapsed().as_secs_f32());
    let mut s = Scene::default();
    s.model(m, material);
    carpet::mark(&mut s, m, 0);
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
    let t = Instant::now();
    let (sizes, pages) = carpet::pages();
    if pages.layers.len() > 1 || pages.size[0] > 4 {
        println!("{}: {} carpet pages woven in {:.1} s", v.name, pages.layers.len(), t.elapsed().as_secs_f32());
    }
    let look = [&sizes, matsynth::solid::TOOLS_WGSL, &matsynth::cloth::cloth_wgsl(), include_str!("carpet.wgsl"), include_str!("material.wgsl")].join("\n");
    let mut r = Renderer::with_pages(&s.protos, &s.instances, &[], &look, Quality::still(opt.size, opt.samples), &[&pages])?;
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
    if wants("tent") || wants("tent_inside") || wants("tent_cloth") || wants("tent_felt") || wants("camp") {
        let t = Instant::now();
        let land = Land::grow(MapPlace::Canyon, 5, 400.0, 1600, 34.0)?;
        println!("land grown in {:.1} s", t.elapsed().as_secs_f32());
        let names = ["Nova", "Kwame", "Yuki", "Amara"];
        if wants("tent") || wants("tent_inside") || wants("tent_cloth") || wants("tent_felt") {
            let spec = TentSpec::default();
            let t = Instant::now();
            let model = tent_on(&spec, &|x, z| land.h(x, z))?;
            if wants("tent") {
                let mut s = load(&model, "black tent", t);
                let eye = [-5.5, land.h(-5.5, 11.0) + 1.6, 11.0];
                land.sheet(&mut s, [eye[0], eye[2]], 170.0, 0.25, 1.0);
                ground::crowd(&mut s, &[(ground::v3(1.6, land.h(1.6, 3.6), 3.6), 2.6), (ground::v3(2.6, land.h(2.6, 4.2), 4.2), -2.3)], &names)?;
                let v = View { name: "tent", cam: cam(eye.map(|x| x as f32), [0.6, 1.2, -0.3], 50.0, 0.0, 0.2, 1200.0), sun: ([0.0, 1.5, 0.0], 14.0), reach: 60.0, exposure: 0.42 };
                paint(&s, &v, &Light { sun: [-0.45, 0.55, 0.62], room: [0.0, 0.0012, 0.0, 0.0], spots: vec![] }, &opt)?;
            }
            if wants("tent_inside") {
                let mut s = load(&model, "black tent", t);
                land.sheet(&mut s, [0.0, 0.0], 170.0, 0.25, 1.0);
                let eye = [-0.2f32, land.h(-0.2, 2.2) as f32 + 1.25, 2.2];
                fabric::dress(&mut s, eye, 7.0);
                let v = View { name: "tent_inside", cam: cam(eye, [3.5, 0.55, -1.0], 66.0, 0.0, 0.05, 600.0), sun: ([2.0, 1.0, 0.0], 9.0), reach: 30.0, exposure: 0.95 };
                paint(&s, &v, &Light { sun: [-0.45, 0.55, 0.62], room: [0.22, 0.0012, 0.0, 0.0], spots: vec![[3.2, 0.3, 1.0, 6.0]] }, &opt)?;
            }
            if wants("tent_felt") {
                // the felt mat on the carpet, from a hand's breadth or two away
                let mut s = load(&model, "black tent", t);
                land.sheet(&mut s, [2.4, 1.0], 170.0, 0.1, 1.0);
                let at = |x: f32, up: f32, z: f32| [x, land.h(f64::from(x), f64::from(z)) as f32 + up, z];
                let eye = at(1.83, 0.21, 1.02);
                fabric::dress(&mut s, eye, 1.2);
                let v = View { name: "tent_felt", cam: cam(eye, at(1.98, 0.035, 0.80), 40.0, 0.0, 0.01, 600.0), sun: ([2.0, 0.0, 0.0], 4.5), reach: 30.0, exposure: 0.40 };
                paint(&s, &v, &Light { sun: [-0.45, 0.55, 0.62], room: [0.18, 0.0012, 0.0, 0.0], spots: vec![] }, &opt)?;
            }
            if wants("tent_cloth") {
                // on one's knees at the edge of the rugs: felt, flatweave and band weave at arm's length
                let mut s = load(&model, "black tent", t);
                land.sheet(&mut s, [2.4, 1.0], 170.0, 0.1, 1.0);
                let at = |x: f32, up: f32, z: f32| [x, land.h(f64::from(x), f64::from(z)) as f32 + up, z];
                let eye = at(0.92, 0.36, 1.22);
                fabric::dress(&mut s, eye, 1.6);
                let v = View { name: "tent_cloth", cam: cam(eye, at(1.42, 0.0, 0.50), 42.0, 0.0, 0.02, 600.0), sun: ([1.3, 0.0, 0.0], 4.5), reach: 30.0, exposure: 0.8 };
                paint(&s, &v, &Light { sun: [-0.45, 0.55, 0.62], room: [0.18, 0.0012, 0.0, 0.0], spots: vec![] }, &opt)?;
            }
        }
        if wants("camp") {
            let t = Instant::now();
            let model = camp_on(&CampSpec::default(), &|x, z| land.h(x, z))?;
            let mut s = load(&model, "caravan camp", t);
            let eye = [-9.0, land.h(-9.0, 27.0) + 2.4, 27.0];
            land.sheet(&mut s, [eye[0], eye[2]], 170.0, 0.3, 1.0);
            let spots: Vec<(bevy_math::DVec3, f64)> = [(-1.5, 11.0, 0.8), (1.0, 12.5, 2.6), (2.2, 10.4, -2.0), (-3.0, 13.0, 1.2), (4.0, 6.0, 0.3)].iter().map(|&(x, z, a)| (ground::v3(x, land.h(x, z), z), a)).collect();
            ground::crowd(&mut s, &spots, &names)?;
            let v = View { name: "camp", cam: cam(eye.map(|x| x as f32), [1.5, land.h(1.5, 0.0) as f32 + 1.0, 0.0], 60.0, 0.0, 0.3, 1200.0), sun: ([0.0, 1.5, 0.0], 30.0), reach: 90.0, exposure: 0.42 };
            paint(&s, &v, &Light { sun: [-0.5, 0.35, 0.75], room: [0.0, 0.0010, 0.0, 0.0], spots: vec![] }, &opt)?;
        }
    }
    if wants("riad") || wants("riad_court") || wants("riad_room") || wants("riad_bones") {
        let t = Instant::now();
        let land = Land::grow(MapPlace::Canyon, 9, 400.0, 1600, 20.0)?;
        println!("land grown in {:.1} s", t.elapsed().as_secs_f32());
        // the near version: brickwork walls under plaster panels, ready to be demolished
        let spec = RiadSpec { near: true, ..RiadSpec::default() };
        let t = Instant::now();
        let model = riad_on(&spec, &|x, z| land.h(x, z))?;
        let floor = model.storeys[0].elevation as f32;
        let names = ["Amara", "Luca", "Yuki", "Kwame"];
        if wants("riad") {
            let mut s = load(&model, "Fes house", t);
            let eye = [1.5, land.h(1.5, 15.5) + 1.65, 15.5];
            land.sheet(&mut s, [eye[0], eye[2]], 170.0, 0.25, 2.0);
            ground::crowd(&mut s, &[(ground::v3(4.2, land.h(4.2, 10.4), 10.4), 2.8), (ground::v3(7.6, land.h(7.6, 11.2), 11.2), -1.9)], &names)?;
            let v = View { name: "riad", cam: cam(eye.map(|x| x as f32), [5.2, floor + 3.6, 8.2], 64.0, 0.0, 0.2, 1200.0), sun: ([0.0, 5.0, 0.0], 22.0), reach: 70.0, exposure: 0.45 };
            paint(&s, &v, &Light { sun: [0.45, 0.62, 0.55], room: [0.0, 0.0012, 0.0, 0.0], spots: vec![] }, &opt)?;
        }
        if wants("riad_bones") {
            // the same house with its plaster, tiles and carving taken off: the brickwork
            let mut s = load(&model, "Fes house", t);
            let skin = [mat::PLASTER, mat::ZELLIGE];
            let keep: Vec<_> = s.instances.iter().filter(|i| !skin.contains(&s.protos[i.proto as usize].material)).cloned().collect();
            s.instances = keep;
            let eye = [17.0, land.h(17.0, 19.0) + 9.0, 19.0];
            land.sheet(&mut s, [eye[0], eye[2]], 170.0, 0.25, 2.0);
            let v = View { name: "riad_bones", cam: cam(eye.map(|x| x as f32), [0.0, floor + 3.0, 0.0], 55.0, 0.0, 0.2, 1200.0), sun: ([0.0, 5.0, 0.0], 24.0), reach: 70.0, exposure: 0.45 };
            paint(&s, &v, &Light { sun: [0.45, 0.62, 0.55], room: [0.0, 0.0012, 0.0, 0.0], spots: vec![] }, &opt)?;
        }
        if wants("riad_court") {
            let mut s = load(&model, "Fes house", t);
            land.sheet(&mut s, [0.0, 0.0], 170.0, 0.5, 2.0);
            let c = (spec.court * 0.5) as f32;
            let court = floor - 0.14;
            ground::crowd(&mut s, &[(ground::v3(-1.6, court as f64, -1.2), 0.6), (ground::v3(-0.6, court as f64, -2.4), -2.4)], &names)?;
            let eye = [c - 1.5, court + 1.6, c - 1.0];
            let v = View { name: "riad_court", cam: cam(eye, [-1.2, floor + 3.4, -c], 72.0, 0.0, 0.05, 400.0), sun: ([0.0, 5.0, 0.0], 14.0), reach: 40.0, exposure: 0.55 };
            paint(&s, &v, &Light { sun: [0.35, 0.85, 0.25], room: [0.025, 0.0, 0.0, 0.0], spots: vec![] }, &opt)?;
        }
        if wants("riad_room") {
            let mut s = load(&model, "Fes house", t);
            land.sheet(&mut s, [0.0, 0.0], 170.0, 0.5, 2.0);
            let c = (spec.court * 0.5) as f32;
            let back = c + (spec.wall + spec.room) as f32;
            // inside the salon on the far side of the court, looking along it to one end
            let eye = [3.4f32, floor + 1.5, -(c + spec.wall as f32 + 0.9)];
            let v = View { name: "riad_room", cam: cam(eye, [-3.6, floor + 1.7, -(back - 1.1)], 76.0, 0.0, 0.05, 200.0), sun: ([0.0, 5.0, 0.0], 12.0), reach: 30.0, exposure: 0.6 };
            paint(&s, &v, &Light { sun: [0.35, 0.85, 0.25], room: [0.05, 0.0, 1.0, 0.0], spots: vec![[0.0, floor + 2.3, -(c + spec.wall as f32 + spec.room as f32 * 0.5), 5.0], [0.0, floor + 2.5, -c + 0.5, 10.0]] }, &opt)?;
        }
    }
    if wants("koutoubia") || wants("koutoubia_hall") || wants("koutoubia_court") {
        let t = Instant::now();
        let land = Land::grow(MapPlace::Canyon, 23, 640.0, 1600, 95.0)?;
        println!("land grown in {:.1} s", t.elapsed().as_secs_f32());
        let spec = MosqueSpec { near: true, ..MosqueSpec::default() };
        let t = Instant::now();
        let model = koutoubia_on(&spec, &|x, z| land.h(x, z))?;
        let floor = model.storeys[0].elevation as f32;
        let names = ["Amara", "Luca", "Yuki", "Kwame", "Nova", "Finn"];
        let (hw, hd) = ((spec.width * 0.5) as f32, (spec.depth * 0.5) as f32);
        if wants("koutoubia") {
            let mut s = load(&model, "Koutoubia", t);
            let eye = [95.0, land.h(95.0, 105.0) + 1.7, 105.0];
            land.sheet(&mut s, [eye[0], eye[2]], 300.0, 0.4, 2.0);
            let spots: Vec<(bevy_math::DVec3, f64)> = [(70.0, 80.0, 2.4), (74.0, 84.0, -2.0), (60.0, 76.0, 1.0)].iter().map(|&(x, z, a)| (ground::v3(x, land.h(x, z), z), a)).collect();
            ground::crowd(&mut s, &spots, &names)?;
            let v = View { name: "koutoubia", cam: cam(eye.map(|x| x as f32), [8.0, floor + 26.0, 10.0], 52.0, 0.0, 0.5, 3000.0), sun: ([0.0, 20.0, 0.0], 110.0), reach: 260.0, exposure: 0.45 };
            paint(&s, &v, &Light { sun: [0.6, 0.5, 0.45], room: [0.0, 0.0008, 0.0, 0.0], spots: vec![] }, &opt)?;
        }
        if wants("koutoubia_hall") {
            let mut s = load(&model, "Koutoubia", t);
            land.sheet(&mut s, [0.0, 0.0], 300.0, 0.6, 2.0);
            let qz = -hd + spec.wall as f32;
            let spots: Vec<(bevy_math::DVec3, f64)> = [(-1.5f64, f64::from(qz) + 2.2, 3.1f64), (1.2, f64::from(qz) + 3.6, 3.3)].iter().map(|&(x, z, a)| (ground::v3(x, f64::from(floor), z), a)).collect();
            ground::crowd(&mut s, &spots, &names)?;
            let eye = [-17.0f32, floor + 1.6, qz + 9.5];
            let v = View { name: "koutoubia_hall", cam: cam(eye, [2.0, floor + 4.2, qz + 1.0], 74.0, 0.0, 0.1, 600.0), sun: ([0.0, 10.0, 0.0], 50.0), reach: 80.0, exposure: 0.75 };
            paint(&s, &v, &Light { sun: [0.6, 0.75, 0.45], room: [0.05, 0.0, 1.0, 0.0], spots: vec![[0.0, floor + 4.0, qz + 2.0, 40.0], [-10.0, floor + 4.0, qz + 2.0, 30.0], [10.0, floor + 4.0, qz + 2.0, 30.0]] }, &opt)?;
        }
        if wants("koutoubia_court") {
            let mut s = load(&model, "Koutoubia", t);
            land.sheet(&mut s, [0.0, 0.0], 300.0, 0.6, 2.0);
            let spots: Vec<(bevy_math::DVec3, f64)> = [(-6.0, 15.0, 2.0), (-4.5, 16.0, -1.4), (5.0, 22.0, 0.3)].iter().map(|&(x, z, a)| (ground::v3(x, floor as f64 - 0.15, z), a)).collect();
            ground::crowd(&mut s, &spots, &names)?;
            let eye = [-19.0f32, floor + 1.5, hd - 3.0];
            let v = View { name: "koutoubia_court", cam: cam(eye, [18.0, floor + 14.0, hd - 9.0], 72.0, 0.0, 0.1, 1200.0), sun: ([0.0, 20.0, 0.0], 70.0), reach: 140.0, exposure: 0.5 };
            paint(&s, &v, &Light { sun: [-0.4, 0.62, -0.55], room: [0.0, 0.0006, 0.0, 0.0], spots: vec![] }, &opt)?;
        }
        let _ = hw;
    }
    if wants("kasbah") {
        let t = Instant::now();
        let land = Land::grow(MapPlace::Canyon, 31, 400.0, 1600, 16.0)?;
        println!("land grown in {:.1} s", t.elapsed().as_secs_f32());
        let spec = KasbahSpec::default();
        let t = Instant::now();
        let model = tighremt_on(&spec, &|x, z| land.h(x, z))?;
        let mut s = load(&model, "tighremt", t);
        let eye = [16.0, land.h(16.0, 24.0) + 1.7, 24.0];
        land.sheet(&mut s, [eye[0], eye[2]], 170.0, 0.25, 1.0);
        let spots: Vec<(bevy_math::DVec3, f64)> = [(2.0, 9.5, 2.8), (3.2, 10.6, -2.2)].iter().map(|&(x, z, a)| (ground::v3(x, land.h(x, z), z), a)).collect();
        ground::crowd(&mut s, &spots, &["Amara", "Kwame"])?;
        let v = View { name: "kasbah", cam: cam(eye.map(|x| x as f32), [0.0, model.storeys[0].elevation as f32 + 7.0, 0.0], 56.0, 0.0, 0.2, 1500.0), sun: ([0.0, 6.0, 0.0], 30.0), reach: 90.0, exposure: 0.45 };
        paint(&s, &v, &Light { sun: [0.55, 0.45, 0.6], room: [0.0, 0.0010, 0.0, 0.0], spots: vec![] }, &opt)?;
    }
    Ok(())
}
