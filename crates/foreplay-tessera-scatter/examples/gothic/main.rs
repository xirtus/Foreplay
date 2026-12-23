// SPDX-License-Identifier: MPL-2.0
//! Draws a Gothic cathedral built stone by stone: from the square, over the river, inside, and close to a door.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example gothic -- [--view west|east|inside|vault|aisle|glass|rose|chapel|carving|passion|passion-2|portal|ivy|twin|all]
//!  [--size WxH] [--samples S] [--out DIR]`
//!
//! `GOTHIC_VAULT=stone|angels|day|vine|gilded|night` chooses what is painted on the high vaults inside, angels
//! if not set. `GOTHIC_AISLE` does it for the lower vaults, day if not set.

mod glazing;
mod ground;
mod paint;
#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
#[allow(dead_code)]
#[path = "../townhouse/render.rs"]
mod render;

use std::time::Instant;

use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::gothic_landmarks::*;
use foreplay_polyamour::ivy::{Ivy, IvySpec};
use foreplay_polyamour::touch_index::TouchIndex;
use foreplay_polyamour::weather::{Weather, weather};
use bevy_math::DVec3;
use ground::mat;
use house::Scene;
use matsynth::ceiling::Ground;
use matsynth::mural::Style;
use paint::Art;
use render::{Options, Pages, Quality, Renderer, Res, Sun, View, look};

fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Limestone => mat::STONE,
        Stuff::Marble => mat::MARBLE,
        Stuff::Timber => mat::BOARDS,
        Stuff::Lead => mat::LEAD,
        Stuff::Slate => mat::SLATE,
        Stuff::Paving => mat::PAVING,
        Stuff::StainedGlass => mat::PANE,
        Stuff::WroughtIron => mat::IRON,
        Stuff::Verdigris => mat::VERDIGRIS,
        Stuff::Leaf => mat::IVY,
        Stuff::Bark => mat::BARK,
        _ => mat::DARK,
    }
}

fn load(spec: &CathedralSpec) -> Res<BuildingModel> {
    let t = Instant::now();
    let m = notre_dame(spec)?;
    println!("{} pieces, {} shapes, {} triangles at full detail, built in {:.2} s", m.pieces.len(), m.shapes.len(), m.triangles(0), t.elapsed().as_secs_f32());
    Ok(m)
}

/// Where nothing is painted.
const BARE: &str = "fn painted(s: ScatterSurface, o: Look, n0: vec3f, dist: f32) -> Look { return o; }";

/// Keeps only the faces of the panes that look inwards. The maps of the light then see no glass, and the material
/// colours the light instead.
fn open_panes(m: &mut BuildingModel) {
    for s in m.shapes.iter_mut().filter(|s| s.stuff == Stuff::StainedGlass) {
        for l in &mut s.lods {
            let v = &l.mesh.vertices;
            l.mesh.indices = l.mesh.indices.chunks_exact(3).filter(|t| v[t[0] as usize].normal[2] < 0.0).flatten().copied().collect();
        }
    }
}

fn main() -> Res<()> {
    let opt = Options::from_args("gothic")?;
    let wants = |v: &str| opt.view == "all" || opt.view == v;
    let cam = |eye, target, fov, rise, near, far| look(opt.size, eye, target, fov, rise, near, far);
    let f = |v: [f32; 3]| [f64::from(v[0]), f64::from(v[2])];
    let (glass, passion) = (glazing::panels(), glazing::passion()?);
    // `room`: light inside, haze per metre, 1 = inside
    let draw = |s: &Scene, v: &View, dir: [f32; 3], lights: &[[f32; 4]], art: Option<&(Pages, String)>| -> Res<()> {
        let n = dir.iter().map(|x| x * x).sum::<f32>().sqrt();
        let sun = Sun { dir: dir.map(|x| x / n), color: [5.7, 4.7, 3.6], drift: 0.0 };
        let look = include_str!("material.wgsl");
        let look = match art {
            Some((_, known)) => format!("{known}\n{}\n{look}", include_str!("paint.wgsl")),
            None => format!("{BARE}\n{look}"),
        };
        // the pages take two slots each, from 4 on
        let slot = if art.is_some() { 8 } else { 6 };
        let look = look.replace("PASSION_SLOT_SMOOTH", &(slot + 1).to_string()).replace("PASSION_SLOT", &slot.to_string());
        let mut r = Renderer::with_pages(&s.protos, &s.instances, &[], &look, Quality::still(opt.size, opt.samples), &std::iter::once(&glass).chain(art.map(|a| &a.0)).chain([&passion]).collect::<Vec<_>>())?;
        r.distance_haze(0.0);
        let (img, [shadow, ms]) = r.frame(v, &sun, lights, &s.instances, |_| true)?;
        img.save(opt.out.join(format!("{}.png", v.name)))?;
        println!("{}: {} pieces in the scene; shadow maps {shadow:.0} ms, picture {ms:.0} ms", v.name, s.instances.len());
        Ok(())
    };
    let spec = CathedralSpec::default();
    let style = |name: &str, usual| match std::env::var(name).as_deref() {
        Ok("stone") => None,
        Ok("vine") => Some(Art::Mural(Style::Vine)),
        Ok("night") => Some(Art::Mural(Style::Night)),
        Ok("angels") => Some(Art::Angels(Ground::Night)),
        Ok("day") => Some(Art::Angels(Ground::Day)),
        Ok("gilded") => Some(Art::Mural(Style::Gilded)),
        _ => Some(usual),
    };
    let (high, low) = (style("GOTHIC_VAULT", Art::Angels(Ground::Night)), style("GOTHIC_AISLE", Art::Angels(Ground::Day)));
    let art = |m: &mut BuildingModel| (high.is_some() || low.is_some()).then(|| paint::paint(m, &spec, high, low));
    if wants("west") {
        let mut s = Scene::default();
        s.model(&load(&spec)?, material);
        let eye = [-9.0, 2.6, 106.0];
        ground::parvis(&mut s, f(eye), true);
        let v = View { name: "west", cam: cam(eye, [2.0, 2.6, 0.0], 41.0, 0.78, 0.4, 1500.0), sun: ([0.0, 25.0, 0.0], 78.0), reach: 190.0, exposure: 0.46 };
        draw(&s, &v, [0.80, 0.52, 0.46], &[[0.0, 0.0010, 0.0, 0.0]], None)?;
    }
    if wants("east") {
        let mut s = Scene::default();
        s.model(&load(&spec)?, material);
        let eye = [66.0, 5.0, -262.0];
        ground::garden(&mut s, f(eye));
        let v = View { name: "east", cam: cam(eye, [2.0, 26.0, -92.0], 28.5, 0.30, 0.5, 1500.0), sun: ([14.0, 20.0, -105.0], 92.0), reach: 190.0, exposure: 0.46 };
        draw(&s, &v, [0.80, 0.55, -0.32], &[[0.0, 0.0004, 0.0, 0.0]], None)?;
    }
    if wants("inside") {
        let mut s = Scene::default();
        let mut m = load(&spec)?;
        open_panes(&mut m);
        let art = art(&mut m);
        s.model(&m, material);
        ground::chairs(&mut s, [-33.0, -58.0]);
        let v = View { name: "inside", cam: cam([1.9, 3.6, -18.7], [-1.0, 13.0, -70.0], 66.0, 0.12, 0.15, 260.0), sun: ([0.0, 16.0, -66.0], 66.0), reach: 110.0, exposure: 1.55 };
        draw(&s, &v, [0.56, 0.82, -0.24], &[[0.50, 0.0004, 1.0, 0.0]], art.as_ref())?;
    }
    // the painted vault close to, the glass from the floor of the gallery, and the chapels from the aisle
    for (name, eye, target, fov, at) in [("aisle", [9.3f32, 1.7, -22.5], [10.6f32, 7.6, -40.0], 68.0, [10.0f32, 8.0, -40.0]), ("vault", [3.4f32, 17.0, -27.0], [-1.2f32, 32.0, -43.0], 58.0, [0.0f32, 26.0, -42.0]), ("glass", [-5.2f32, 21.0, -35.6], [6.5f32, 25.4, -40.6], 52.0, [0.0f32, 22.0, -44.0]), ("rose", [-9.0, 9.0, -66.4], [24.0, 24.0, -67.5], 33.0, [18.0, 14.0, -67.0]), ("chapel", [8.6, 2.2, -28.0], [20.0, 5.6, -45.0], 62.0, [12.0, 8.0, -40.0]), ("passion", [13.6, 3.0, -46.8], [23.5, 5.2, -46.8], 50.0, [18.0, 6.0, -46.0]), ("passion-2", [13.6, 3.0, -41.2], [23.5, 5.2, -41.2], 50.0, [18.0, 6.0, -42.0]), ("carving", [20.3, 2.7, -39.7], [21.5, 3.9, -43.2], 80.0, [18.0, 6.0, -42.0])] {
        if !wants(name) {
            continue;
        }
        let mut s = Scene::default();
        let mut m = load(&spec)?;
        open_panes(&mut m);
        let art = art(&mut m);
        s.model(&m, material);
        let v = View { name, cam: cam(eye, target, fov, 0.0, 0.1, 200.0), sun: (at, 40.0), reach: 90.0, exposure: 1.25 };
        draw(&s, &v, [0.56, 0.82, -0.24], &[[0.44, 0.0006, 1.0, 0.0]], art.as_ref())?;
    }
    if wants("ivy") {
        let mut m = load(&spec)?;
        let t = Instant::now();
        let t0 = Instant::now();
        let age = Weather { eye: Some(DVec3::new(35.5, 1.75, -26.5)), amount: std::env::var("GOTHIC_AGE").ok().and_then(|a| a.parse().ok()).unwrap_or(0.45), ..Weather::default() };
        let n = weather(&mut m, DVec3::new(19.5, -1.0, -58.0), DVec3::new(34.0, 13.0, -25.0), &age);
        println!("{n} stones aged to {} triangles in {:.1} s", m.shapes.iter().rev().take(n).map(|s| s.lods[0].mesh.indices.len() / 3).sum::<usize>(), t0.elapsed().as_secs_f32());
        let touch = TouchIndex::new(&m, DVec3::new(19.0, -0.9, -56.0), DVec3::new(31.0, 13.0, -25.0), 0.15);
        let roots: Vec<DVec3> = [-52.6, -50.9, -45.3, -43.9, -41.8, -39.6, -38.4, -36.9, -33.2, -31.0, -29.5]
            .iter()
            .filter_map(|z| touch.ray(DVec3::new(30.5, -0.2, *z), -DVec3::X, 11.0).map(|t| t.at + t.normal * 0.05))
            .collect();
        let grow = IvySpec { reach: 11.0, most: 120_000, ..IvySpec::default() };
        let ivy = Ivy::grow(&touch, &roots, &grow);
        ivy.put(&mut m, &grow, ivy.age());
        println!("ivy: {} roots, {} joints, grown in {:.2} s", roots.len(), ivy.nodes.len(), t.elapsed().as_secs_f32());
        let mut s = Scene::default();
        s.model(&m, material);
        let eye = [35.5, 1.75, -26.5];
        ground::garden(&mut s, f(eye));
        let v = View { name: "ivy", cam: cam(eye, [23.5, 4.6, -40.0], 52.0, 0.10, 0.1, 400.0), sun: ([24.0, 6.0, -38.0], 26.0), reach: 60.0, exposure: 0.52 };
        draw(&s, &v, [0.62, 0.66, 0.42], &[[0.0, 0.0006, 0.0, 0.0]], None)?;
    }
    if wants("portal") {
        let mut s = Scene::default();
        s.model(&load(&spec)?, material);
        let eye = [-5.4, 2.0, 15.5];
        ground::parvis(&mut s, f(eye), true);
        let v = View { name: "portal", cam: cam(eye, [-0.2, 7.0, -2.0], 49.0, 0.05, 0.2, 900.0), sun: ([0.0, 9.0, 0.0], 24.0), reach: 120.0, exposure: 0.50 };
        draw(&s, &v, [0.62, 0.62, 0.62], &[[0.0, 0.0010, 0.0, 0.0]], None)?;
    }
    if wants("twin") {
        let mut s = Scene::default();
        s.model(&load(&CathedralSpec::twin_spires())?, material);
        let eye = [-40.0, 2.6, 186.0];
        ground::parvis(&mut s, f(eye), false);
        let v = View { name: "twin", cam: cam(eye, [-4.0, 2.6, -20.0], 46.0, 0.84, 0.4, 1800.0), sun: ([0.0, 60.0, -30.0], 135.0), reach: 240.0, exposure: 0.46 };
        draw(&s, &v, [0.80, 0.52, 0.46], &[[0.0, 0.0010, 0.0, 0.0]], None)?;
    }
    Ok(())
}
