// SPDX-License-Identifier: MPL-2.0
//! Draws St Paul's, the cathedral of Berlin and the dome of Florence, built stone by stone.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example domes -- [--view st_pauls_west|st_pauls_far|berlin|florence|all]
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
use foreplay_polyamour::dome_landmarks::*;
use ground::mat;
use house::Scene;
use render::{Options, Quality, Renderer, Res, Sun, View, look};

fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Limestone => mat::PORTLAND,
        Stuff::Sandstone => mat::SANDSTONE,
        Stuff::Granite => mat::GRANITE,
        Stuff::Marble => mat::TUSCAN,
        Stuff::Plaster => mat::PLASTER,
        Stuff::Lead | Stuff::Slate => mat::LEAD,
        Stuff::Verdigris => mat::COPPER,
        Stuff::Terracotta => mat::CLAY,
        Stuff::Paving => mat::PAVING,
        Stuff::Gilt | Stuff::Bronze => mat::BRASS,
        Stuff::Glass | Stuff::StainedGlass => mat::GLASS,
        Stuff::CastIron | Stuff::WroughtIron => mat::IRON,
        _ => mat::DARK,
    }
}

fn load(m: &BuildingModel, name: &str, t: Instant) -> Scene {
    println!("{name}: {} pieces, {} shapes, {} triangles at full detail, built in {:.2} s", m.pieces.len(), m.shapes.len(), m.triangles(0), t.elapsed().as_secs_f32());
    let mut s = Scene::default();
    s.model(m, material);
    s
}

/// `sun` is the direction towards the sun, `haze` per metre.
fn paint(s: &Scene, v: &View, sun: [f32; 3], haze: f32, opt: &Options) -> Res<()> {
    let n = sun.iter().map(|x| x * x).sum::<f32>().sqrt();
    let sun = Sun { dir: sun.map(|x| x / n), color: [5.7, 4.75, 3.65], ..Default::default() };
    let mut r = Renderer::new(&s.protos, &s.instances, &[], include_str!("material.wgsl"), Quality::still(opt.size, opt.samples))?;
    r.distance_haze(0.0);
    let (img, [shadow, ms]) = r.frame(v, &sun, &[[0.0, haze, 0.0, 0.0]], &s.instances, |_| true)?;
    img.save(opt.out.join(format!("{}.png", v.name)))?;
    println!("{}: {} pieces in the scene; shadow maps {shadow:.0} ms, picture {ms:.0} ms", v.name, s.instances.len());
    Ok(())
}

fn main() -> Res<()> {
    let opt = Options::from_args("domes")?;
    let wants = |v: &str| opt.view == "all" || opt.view == v;
    let f = |v: [f32; 3]| [f64::from(v[0]), f64::from(v[2])];
    // eye, target, field of view, rise; middle and radius of the sun map; towards the sun, haze
    for (name, eye, target, fov, rise, at, radius, sun, haze) in [
        ("st_pauls_west", [-19.0, 1.4, 176.0], [-1.5, 1.4, 60.0], 47.0, 0.72, [0.0, 30.0, 20.0], 128.0, [0.62, 0.62, 0.52], 0.0006),
        ("st_pauls_far", [592.0, 23.0, 225.0], [0.0, 27.0, 14.0], 22.5, 0.0, [70.0, 10.0, 20.0], 230.0, [0.45, 0.55, 0.75], 0.00010),
        ("berlin", [-40.0, 1.7, 158.0], [-2.0, 1.7, 0.0], 44.0, 0.66, [0.0, 25.0, 25.0], 112.0, [0.42, 0.58, 0.72], 0.0006),
        ("florence", [168.0, 46.0, 178.0], [-4.0, 48.0, 8.0], 38.0, 0.0, [0.0, 20.0, 30.0], 190.0, [0.85, 0.60, 0.15], 0.00018),
    ] {
        if !wants(name) {
            continue;
        }
        let t = Instant::now();
        let model = match name {
            "berlin" => berlin_cathedral(&BerlinSpec::default())?,
            "florence" => florence_dome(&FlorenceSpec::default())?,
            _ => st_pauls(&StPaulsSpec::default())?,
        };
        let mut s = load(&model, name, t);
        match name {
            "berlin" => ground::park(&mut s, f(eye), BerlinSpec::default().width * 0.36),
            "florence" => ground::florence(&mut s, f(eye)),
            "st_pauls_far" => ground::london(&mut s, f(eye), [330.0, 60.0], true),
            _ => ground::london(&mut s, f(eye), [-14.0, 150.0], false),
        }
        let v = View { name, cam: look(opt.size, eye, target, fov, rise, 0.4, 4000.0), sun: (at, radius), reach: 170.0, exposure: 0.40 };
        paint(&s, &v, sun, haze, &opt)?;
    }
    Ok(())
}
