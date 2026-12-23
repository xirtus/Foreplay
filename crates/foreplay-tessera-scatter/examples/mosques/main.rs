// SPDX-License-Identifier: MPL-2.0
//! Draws the Süleymaniye in Istanbul and the Shah Mosque in Isfahan, inside and out.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example mosques -- [--view su_outside|su_court|su_inside|su_dome|
//!  su_mihrab|sh_court|sh_outside|sh_portal|sh_inside|sh_dome|all] [--size WxH] [--samples S] [--out DIR]`

mod ground;
#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
#[allow(dead_code)]
#[path = "../golden_gate/land.rs"]
mod land;
#[allow(dead_code)]
#[path = "../townhouse/render.rs"]
mod render;

use std::time::Instant;

use foreplay_polyamour::building_model::Stuff;
use foreplay_polyamour::landmark_set::landmark;
use house::Scene;
use render::{Options, Quality, Renderer, Res, Sun, View, look};

/// Numbers used in `material.wgsl`.
fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Limestone | Stuff::Sandstone | Stuff::Travertine => 20,
        Stuff::Marble => 33,
        Stuff::Granite => 40,
        Stuff::Plaster | Stuff::Stucco => 35,
        Stuff::GlazedTile => 41,
        Stuff::Gilt => 42,
        Stuff::StainedGlass | Stuff::Glass => GLASS,
        Stuff::Cloth => 44,
        Stuff::Brick => 45,
        Stuff::Lead => 8,
        Stuff::Bronze => 9,
        Stuff::WroughtIron | Stuff::CastIron => 7,
        Stuff::Paving => ground::PAVING,
        Stuff::Water => 22,
        Stuff::Timber => 32,
        _ => 13,
    }
}
const GLASS: u32 = 43;

#[derive(Clone, Copy)]
struct Shot {
    name: &'static str,
    id: &'static str,
    inside: bool,
    eye: [f32; 3],
    target: [f32; 3],
    fov: f32,
    rise: f32,
    /// Direction towards the sun, and its strength.
    sun: [f32; 3],
    bright: f32,
    exposure: f32,
    /// Middle and half width of the shadow maps.
    around: ([f32; 3], f32),
    haze: f32,
}

const SHOTS: &[Shot] = &[
    Shot { name: "su_outside", id: "suleymaniye", inside: false, eye: [-112.0, 47.0, 141.0], target: [2.0, 20.0, 14.0], fov: 38.0, rise: 0.0, sun: [-0.80, 0.52, 0.22], bright: 1.0, exposure: 0.44, around: ([0.0, 10.0, 20.0], 125.0), haze: 0.0006 },
    Shot { name: "su_court", id: "suleymaniye", inside: false, eye: [-13.0, 1.75, 69.5], target: [2.5, 1.75, 31.0], fov: 68.0, rise: 0.62, sun: [-0.62, 0.62, 0.55], bright: 1.0, exposure: 0.46, around: ([0.0, 14.0, 30.0], 68.0), haze: 0.0009 },
    Shot { name: "su_inside", id: "suleymaniye", inside: true, eye: [-1.6, 2.4, 27.6], target: [0.6, 14.0, -6.0], fov: 84.0, rise: 0.0, sun: [0.66, 0.60, 0.20], bright: 1.7, exposure: 0.74, around: ([0.0, 14.0, 0.0], 42.0), haze: 0.0 },
    Shot { name: "su_dome", id: "suleymaniye", inside: true, eye: [0.5, 1.7, 4.0], target: [0.0, 44.0, -4.0], fov: 88.0, rise: 0.0, sun: [0.66, 0.60, 0.20], bright: 1.7, exposure: 0.74, around: ([0.0, 14.0, 0.0], 42.0), haze: 0.0 },
    Shot { name: "su_mihrab", id: "suleymaniye", inside: true, eye: [-3.0, 2.2, -12.5], target: [2.0, 6.4, -28.0], fov: 60.0, rise: 0.0, sun: [0.66, 0.60, 0.20], bright: 1.7, exposure: 0.74, around: ([0.0, 14.0, 0.0], 42.0), haze: 0.0 },
    Shot { name: "sh_court", id: "shah_mosque", inside: false, eye: [-9.0, 2.2, 88.0], target: [0.8, 2.2, 30.0], fov: 62.0, rise: 0.42, sun: [-0.60, 0.62, 0.52], bright: 1.0, exposure: 0.46, around: ([0.0, 14.0, 42.0], 78.0), haze: 0.0006 },
    Shot { name: "sh_outside", id: "shah_mosque", inside: false, eye: [92.0, 50.0, 212.0], target: [1.0, 13.0, 62.0], fov: 40.0, rise: 0.0, sun: [0.10, 0.60, 0.70], bright: 1.0, exposure: 0.40, around: ([0.0, 10.0, 55.0], 115.0), haze: 0.0005 },
    Shot { name: "sh_portal", id: "shah_mosque", inside: false, eye: [35.0, 2.0, 146.0], target: [6.4, 14.0, 127.5], fov: 62.0, rise: 0.0, sun: [0.15, 0.62, 0.72], bright: 1.0, exposure: 0.46, around: ([6.0, 14.0, 125.0], 45.0), haze: 0.0006 },
    Shot { name: "sh_inside", id: "shah_mosque", inside: true, eye: [2.5, 1.8, 11.0], target: [-0.6, 13.0, -9.0], fov: 88.0, rise: 0.0, sun: [0.45, 0.55, 0.62], bright: 1.7, exposure: 0.95, around: ([0.0, 14.0, 4.0], 32.0), haze: 0.0 },
    Shot { name: "sh_dome", id: "shah_mosque", inside: true, eye: [0.3, 1.7, 2.0], target: [0.0, 40.0, -1.0], fov: 78.0, rise: 0.0, sun: [0.45, 0.55, 0.62], bright: 1.7, exposure: 0.95, around: ([0.0, 14.0, 4.0], 32.0), haze: 0.0 },
];

/// Height over the middle of the maps from which the soft light of a hall falls, so that piers, arches and galleries
/// shade it and the domes do not.
const OPEN: f32 = 9.0;

fn main() -> Res<()> {
    let opt = Options::from_args("mosques")?;
    // read at run time, so that a look can be changed without building again
    let shader = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/mosques/material.wgsl"))?;
    let wanted: Vec<&Shot> = SHOTS.iter().filter(|s| opt.view == "all" || opt.view.split(',').any(|v| v == s.name)).collect();
    for (id, inside) in [("suleymaniye", false), ("suleymaniye", true), ("shah_mosque", false), ("shah_mosque", true)] {
        let shots: Vec<&&Shot> = wanted.iter().filter(|s| s.id == id && s.inside == inside).collect();
        if shots.is_empty() {
            continue;
        }
        let t = Instant::now();
        let model = (landmark(id).ok_or("no such landmark")?.build)()?;
        println!("{id}: {} pieces, {} shapes, {} triangles, built in {:.2} s", model.pieces.len(), model.shapes.len(), model.triangles(0), t.elapsed().as_secs_f32());
        let mut s = Scene::default();
        s.model(&model, material);
        if inside {
            // the carved screens outside would keep the sun out: their holes are only drawn
            let protos = &s.protos;
            s.instances.retain(|i| protos[i.proto as usize].material != GLASS || !(4.5..6.5).contains(&i.a));
        } else {
            if id == "suleymaniye" { ground::hill(&mut s)? } else { ground::plain(&mut s)? }
        }
        let mut r = Renderer::new(&s.protos, &s.instances, &[], &shader, Quality::still(opt.size, opt.samples))?;
        // the shader does its own haze
        r.distance_haze(0.0);
        for (k, v) in shots.iter().enumerate() {
            let n = v.sun.iter().map(|x| x * x).sum::<f32>().sqrt();
            let mut sun = Sun { dir: v.sun.map(|x| x / n), ..Default::default() };
            sun.color = [5.7, 4.75, 3.75].map(|c| c * v.bright);
            let (centre, radius) = v.around;
            let reach = radius * 1.6;
            let cut = if inside { OPEN } else { reach };
            let mut lights = vec![[if inside { 0.40 } else { 0.0 }, v.haze, if inside { 1.0 } else { 0.0 }, 40.0], [cut, reach, radius * 1.12, 0.0]];
            if inside && id == "shah_mosque" {
                lights.extend([[0.0, 25.0, 0.0, -60.0], [0.0, 6.0, 22.0, -75.0]]);
            } else if inside {
                // rings of lamps, and the great walls of windows at the sides
                lights.extend([[0.0, 4.5, 0.0, 22.0], [0.0, 4.5, 20.5, 9.0], [0.0, 4.5, -20.5, 9.0], [21.0, 4.5, 0.0, 7.0], [-21.0, 4.5, 0.0, 7.0]]);
                lights.extend([[13.0, 24.0, 0.0, -60.0], [-13.0, 24.0, 0.0, -45.0], [0.0, 42.0, 0.0, -70.0], [0.0, 12.0, -27.0, -20.0]]);
            }
            let view = |reach, cam| View { name: v.name, cam, sun: (centre, radius), reach, exposure: v.exposure };
            if inside && k == 0 {
                // the soft light first, with the domes cut away; the camera sees nothing
                let away = look(opt.size, [0.0, 900.0, 0.0], [0.0, 1000.0, 1.0], 20.0, 0.0, 0.1, 10.0);
                r.frame(&view(cut, away), &sun, &lights, &s.instances, |_| true)?;
            }
            // TEMP
            let e: Vec<f32> = std::env::var("EYE").unwrap_or_default().split(',').filter_map(|x| x.parse().ok()).collect();
            let mut v2: Shot = ***v;
            if e.len() == 7 { v2.eye = [e[0], e[1], e[2]]; v2.target = [e[3], e[4], e[5]]; v2.fov = e[6]; v2.rise = 0.0; }
            let v = &v2;
            let cam = look(opt.size, v.eye, v.target, v.fov, v.rise, 0.1, if inside { 300.0 } else { 5000.0 });
            let (img, [shadow, ms]) = r.frame(&view(reach, cam), &sun, &lights, &s.instances, |_| !inside)?;
            img.save(opt.out.join(format!("{}.png", v.name)))?;
            println!("{}: {} pieces in the scene; shadow maps {shadow:.0} ms, picture {ms:.0} ms", v.name, s.instances.len());
        }
    }
    Ok(())
}
