// SPDX-License-Identifier: MPL-2.0
//! Draws the Colosseum, the Pantheon, an aqueduct and a triumphal arch, built stone by stone.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example roman -- [--view colosseum|colosseum_inside|pantheon|pantheon_inside|aqueduct|arch|all]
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
use foreplay_polyamour::roman_landmarks::*;
use ground::mat;
use house::Scene;
use render::{Options, Quality, Renderer, Res, Sun, View, look};

fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Travertine | Stuff::Limestone | Stuff::Sandstone => mat::TRAVERTINE,
        Stuff::Marble | Stuff::Granite => mat::MARBLE,
        Stuff::Brick => mat::BRICK,
        Stuff::Concrete | Stuff::Mortar => mat::RUBBLE,
        Stuff::Timber => mat::BOARDS,
        Stuff::Lead => mat::LEAD,
        Stuff::Terracotta => mat::CLAY,
        Stuff::Paving => mat::PAVING,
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

/// `sun` is the direction towards the sun; `room` is light inside, haze per metre, 1 = inside, radius of an
/// opening over the origin that lets a beam in.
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
    let opt = Options::from_args("roman")?;
    let wants = |v: &str| opt.view == "all" || opt.view == v;
    let cam = |eye, target, fov, rise, near, far| look(opt.size, eye, target, fov, rise, near, far);
    let f = |v: [f32; 3]| [f64::from(v[0]), f64::from(v[2])];

    for (name, eye, target, fov, rise, sun_at, radius, dir) in [
        ("colosseum", [-196.0, 9.0, -66.0], [-21.0, 17.5, -5.5], 32.5, 0.15, [-24.0, 10.0, -10.0], 122.0, [-0.80, 0.50, -0.06]),
        ("colosseum_inside", [66.0, 30.0, 26.0], [-20.0, 6.0, -13.0], 52.0, 0.0, [0.0, 8.0, 0.0], 100.0, [0.10, 0.72, 0.68]),
    ] {
        if wants(name) {
            let t = Instant::now();
            let spec = ColosseumSpec::default();
            let mut s = load(&colosseum(&spec)?, name, t);
            let focus = if name == "colosseum" { [-140.0, -40.0] } else { [0.0, 0.0] };
            let arena = spec.half - bevy_math::DVec2::splat(spec.depth);
            ground::valley_of_the_games(&mut s, spec.half.to_array(), arena.to_array(), spec.cellar, f(eye), focus);
            if name == "colosseum" {
                ground::crowd(&mut s, &ground::groups([-172.0, -78.0], [-104.0, 6.0], 60, 4, &|x, z| ((x / 97.0).hypot(z / 81.0) > 1.0).then(|| ground::games_height(&spec.half.to_array(), x, z))))?;
            }
            let v = View { name, cam: cam(eye, target, fov, rise, 0.5, 1500.0), sun: (sun_at, radius), reach: 160.0, exposure: 0.42 };
            paint(&s, &v, &Light { sun: dir, room: [0.0, 0.0007, 0.0, 0.0], spots: vec![] }, &opt)?;
        }
    }
    if wants("pantheon") {
        let t = Instant::now();
        let mut s = load(&pantheon(&PantheonSpec::default())?, "pantheon", t);
        let eye = [-15.5, 2.6, 103.0];
        ground::piazza(&mut s, f(eye));
        ground::crowd(&mut s, &ground::groups([-20.0, 58.0], [18.0, 88.0], 46, 5, &|x, z| Some(ground::square_height(x, z) + 0.01)))?;
        let v = View { name: "pantheon", cam: cam(eye, [-1.0, 2.6, 40.0], 36.0, 0.52, 0.3, 900.0), sun: ([0.0, 12.0, 34.0], 72.0), reach: 120.0, exposure: 0.46 };
        paint(&s, &v, &Light { sun: [-0.52, 0.62, 0.62], room: [0.0, 0.0010, 0.0, 0.0], spots: vec![] }, &opt)?;
    }
    if wants("pantheon_inside") {
        let t = Instant::now();
        let spec = PantheonSpec::default();
        let mut s = load(&pantheon(&spec)?, "pantheon", t);
        ground::crowd(&mut s, &ground::groups([-14.0, -16.0], [14.0, 6.0], 26, 9, &|x, z| (x.hypot(z) < 17.0).then_some(0.0)))?;
        // where the sun through the opening meets the floor
        let sun = [12.0f32, 43.0, 9.0];
        let v = View { name: "pantheon_inside", cam: cam([1.5, 4.4, 20.6], [-0.6, 14.0, 0.0], 82.0, 0.0, 0.2, 200.0), sun: ([0.0, 20.0, 0.0], 36.0), reach: 70.0, exposure: 1.0 };
        paint(&s, &v, &Light { sun, room: [0.33, 0.0, 1.0, spec.oculus as f32 * 0.5], spots: vec![[-sun[0], 0.8, -sun[2], 150.0]] }, &opt)?;
    }
    if wants("aqueduct") {
        let t = Instant::now();
        let spec = AqueductSpec::default();
        let mut s = load(&aqueduct(&spec)?, "aqueduct", t);
        let eye = [27.0, 3.4, 122.0];
        ground::gorge(&mut s, &|x| spec.ground_at(x), f(eye));
        let v = View { name: "aqueduct", cam: cam(eye, [5.0, 17.0, 0.0], 36.0, 0.12, 0.4, 1500.0), sun: ([12.0, 16.0, 30.0], 135.0), reach: 160.0, exposure: 0.46 };
        paint(&s, &v, &Light { sun: [-0.62, 0.52, 0.58], room: [0.0, 0.0008, 0.0, 0.0], spots: vec![] }, &opt)?;
    }
    if wants("arch") {
        let t = Instant::now();
        let mut s = load(&triumphal_arch(&TriumphSpec::default())?, "triumphal arch", t);
        let eye = [-11.5, 1.75, 37.0];
        ground::via(&mut s, f(eye));
        ground::crowd(&mut s, &ground::groups([-8.0, 6.0], [9.0, 22.0], 13, 3, &|x, _| (x.abs() < 9.0).then_some(-0.05)))?;
        let v = View { name: "arch", cam: cam(eye, [0.2, 1.75, 0.0], 39.0, 0.68, 0.3, 900.0), sun: ([0.0, 9.0, 2.0], 34.0), reach: 80.0, exposure: 0.46 };
        paint(&s, &v, &Light { sun: [-0.66, 0.60, 0.50], room: [0.0, 0.0012, 0.0, 0.0], spots: vec![] }, &opt)?;
    }
    Ok(())
}
