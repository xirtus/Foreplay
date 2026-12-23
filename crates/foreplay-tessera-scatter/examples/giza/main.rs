// SPDX-License-Identifier: MPL-2.0
//! Draws the pyramids of Giza, laid block by block by `foreplay_polyamour::giza_*`, on a desert
//! plateau grown by TerrainForge.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example giza -- [--view
//!  hill|hill_new|foot|entrance|corner|section|rooms|all] [--size WxH] [--samples S] [--out DIR]`
//!
//! North is -z, east +x. The land is a plain stand-in for the real plateau: level where the
//! monuments stand, a slope down to the valley in the east and a hill in the south to look from.

#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
mod land;
#[path = "../iron_glass/render.rs"]
mod render;

use bevy_math::DVec3;
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::giza_khafre::{PyramidSpec, khafre, menkaure};
use foreplay_polyamour::giza_khufu::{AXIS, KING, KhufuSpec, khufu};
<<<<<<< HEAD
use foreplay_polyamour::giza_plateau::{KHAFRE, KHUFU, MENKAURE, PLACES, SPHINX};
use foreplay_polyamour::giza_pyramid::{Age, Detail, kind};
use foreplay_polyamour::giza_sphinx::{SphinxSpec, sphinx};
=======
use foreplay_polyamour::giza_plateau::{KHAFRE, KHUFU, MENKAURE, PLACES};
use foreplay_polyamour::giza_pyramid::{Age, Detail, kind};
>>>>>>> origin/master
use foreplay_terrain::landform::{MapConfig, MapPlace};
use house::Scene;
use render::{Options, Res, View, draw, look};

fn material(s: Stuff) -> u32 {
    if s == Stuff::Granite { 2 } else { 1 }
}

fn ease(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn wave(x: f64, z: f64, a: f64, b: f64, c: f64) -> f64 {
    ((x * a + z * b + c).sin() + (x * b * 1.3 - z * a * 0.7 + c * 2.1).sin()) * 0.5
}

/// Height of the land before TerrainForge works on it.
fn shape(x: f64, z: f64) -> f64 {
    // the shelf climbs to the south-west and breaks off to the valley in the east
    let mut y = 8.0 * ease(60.0, 380.0, z - x * 0.6) + 4.0 * ease(500.0, 900.0, z - x * 0.4);
    y += 1.6 * wave(x, z, 0.006, 0.004, 1.0) + 0.8 * wave(x, z, 0.021, 0.013, 4.0);
    y -= 42.0 * ease(170.0, 420.0, x + 0.10 * (z - 300.0) + 30.0 * wave(x, z, 0.004, 0.009, 2.0));
    // the hill in the south-west, over the wadi, to look from
    y += 42.0 * ease(1150.0, 1600.0, z - 0.35 * x) - 9.0 * ease(300.0, 60.0, (z - 0.2 * x - 1080.0).abs());
    // wide dunes out in the west
    y + 6.0 * ease(-750.0, -1500.0, x) * (1.0 + wave(x, z, 0.012, 0.007, 0.5))
}

/// The ground is level where the monuments stand, and nowhere far from the shape above.
fn settle(x: f64, z: f64, grown: f64) -> f64 {
    let plan = shape(x, z);
    let mut y = plan + 5.0 * ((grown - plan) / 5.0).tanh();
    for p in PLACES {
        let d = (x - p.at.x).abs().max((z - p.at.z).abs()) - p.half;
        y += (p.at.y - 0.12 - y) * ease(70.0, 0.0, d);
    }
    y
}

/// Only the pieces that `keep` wants.
fn part(m: &BuildingModel, keep: impl Fn(DVec3, f32) -> bool) -> BuildingModel {
    let mut out = m.clone();
    let boxes = m.boxes();
    out.pieces = m.pieces.iter().zip(&boxes).filter(|(p, b)| keep(b.center, p.tint)).map(|(p, _)| *p).collect();
    out
}

fn main() -> Res<()> {
    let opt = Options::from_args("giza")?;
    let size = opt.size;
    let away = ([1.0e6, 1.0e6, 1.0e6], [1.0e6 + 1.0, 1.0e6 + 1.0, 1.0e6 + 1.0]);
    let all = opt.view == "all";
<<<<<<< HEAD
    for name in ["hill", "hill_new", "foot", "corner", "entrance", "section", "rooms", "sphinx", "sphinx_side", "sphinx_face", "sphinx_new", "sphinx_face_new"] {
        if !all && opt.view != name {
            continue;
        }
        let new = name.ends_with("_new");
        let lion = name.starts_with("sphinx");
        let dawn = lion && (new || name == "sphinx_face");
        let age = if new || name == "section" || name == "rooms" { Age::New } else { Age::Today };
        let near = matches!(name, "foot" | "corner" | "entrance" | "section" | "rooms");
        let detail = if lion { Detail::Far } else if near && name != "section" { Detail::Full } else { Detail::Near };
        let mut scene = Scene::default();
        let cut = matches!(name, "section" | "rooms");
=======
    for name in ["hill", "hill_new", "foot", "corner", "entrance", "section", "rooms"] {
        if !all && opt.view != name {
            continue;
        }
        let new = name == "hill_new";
        let age = if new || name == "section" || name == "rooms" { Age::New } else { Age::Today };
        let near = matches!(name, "foot" | "corner" | "entrance" | "section" | "rooms");
        let detail = if near && name != "section" { Detail::Full } else { Detail::Near };
        let mut scene = Scene::default();
>>>>>>> origin/master
        let mut big = khufu(&KhufuSpec { age, detail, ..Default::default() })?;
        if matches!(name, "section" | "rooms") {
            // cut along the passages; the west half stays
            big = part(&big, |c, _| c.x < AXIS + 0.35);
        }
        println!("{name}: great pyramid {} pieces, {} triangles", big.pieces.len(), big.triangles(0));
        let mut whole = BuildingModel::default();
        whole.append(&big, KHUFU.at, 0.0);
<<<<<<< HEAD
        if dawn {
            whole.pieces.clear();
        }
        'others: {
            if cut {
                break 'others;
            }
            let d = if lion { Detail::Full } else { Detail::Near };
            // the sun of the example stands in the south-west; turned round, the face has its morning light
            let turn = if dawn { std::f64::consts::PI } else { 0.0 };
            whole.append(&sphinx(&SphinxSpec { age, detail: d, ..Default::default() })?, SPHINX.at, turn);
            let d = if near || lion { Detail::Far } else { Detail::Near };
            if dawn {
                break 'others;
            }
=======
        if !matches!(name, "section" | "rooms") {
            let d = if near { Detail::Far } else { Detail::Near };
>>>>>>> origin/master
            whole.append(&khafre(&PyramidSpec { age, detail: d, ..PyramidSpec::khafre() })?, KHAFRE.at, 0.0);
            whole.append(&menkaure(&PyramidSpec { age, detail: d, ..PyramidSpec::menkaure() })?, MENKAURE.at, 0.0);
        }
        if age == Age::Today {
            // the shader weathers casing with a tint of one and a half
<<<<<<< HEAD
            whole.pieces.iter_mut().filter(|p| p.tint == kind::CASING || p.tint == kind::LINING && lion).for_each(|p| p.tint += 0.5);
=======
            whole.pieces.iter_mut().filter(|p| p.tint == kind::CASING).for_each(|p| p.tint += 0.5);
>>>>>>> origin/master
        }
        if matches!(name, "section" | "rooms") {
            // the living rock behind the passages below the ground
            whole.tint = kind::ROCK;
            let (back, cut) = (-118.0, AXIS - 1.1);
            for (y, z, x) in [
                ([-46.0, -32.8], [-150.0, 150.0], cut),
                ([-32.8, -25.6], [-150.0, -0.4], cut),
                ([-32.8, -25.6], [11.0, 150.0], cut),
                ([-32.8, -25.6], [-0.4, 11.0], -9.0), // behind the unfinished room
                ([-25.6, -0.02], [-150.0, 150.0], cut),
            ] {
                whole.block(DVec3::new(back, y[0], z[0]), DVec3::new(x, y[1], z[1]), 0.0, Stuff::Limestone);
            }
        }
        scene.model(&whole, material);
        let mut config = MapConfig { seed: 2560, roads: 1, ..MapConfig::new(MapPlace::Highland) };
        // streams stop at the valley floor, trails keep off the monuments
        config.paths.sea_m = Some(-45.0);
        config.paths.obstacles.extend(PLACES.map(|p| [p.at.x as f32, p.at.z as f32, p.half as f32 * 1.3]));
<<<<<<< HEAD
        let ground = if cut { None } else { Some(land::grown(&mut scene, config, 5200.0, 1025, shape, settle)?) };
        let eye = |x: f64, z: f64, up: f64| [x as f32, (ground.as_ref().map_or(0.0, |g| g.at(x, z)) + up) as f32, z as f32];
        let sun = |x: f32, y: f32, z: f32, r: f32| ([x, y, z], r);
        let way = if dawn { -1.0 } else { 1.0 };
        let by = |x: f32, y: f32, z: f32| [SPHINX.at.x as f32 + x * way, SPHINX.at.y as f32 + y, SPHINX.at.z as f32 + z * way];
        let lamp = |r: f32| (by(0.0, 8.0, 0.0), r);
        let (cam, sun, reach) = match name {
            "sphinx" | "sphinx_new" => (look(size, by(66.0, 3.2, 38.0), by(6.0, 8.6, 0.0), 42.0, 0.0, 0.2, 6000.0), lamp(55.0), 200.0),
            "sphinx_side" => (look(size, by(2.0, 7.0, 82.0), by(1.0, 8.6, 0.0), 46.0, 0.0, 0.2, 6000.0), lamp(55.0), 200.0),
            "sphinx_face" | "sphinx_face_new" => (look(size, by(44.0, 10.0, 9.0), by(17.5, 15.6, 0.0), 24.0, 0.0, 0.2, 6000.0), (by(17.0, 14.0, 0.0), 14.0), 60.0),
=======
        let cut = matches!(name, "section" | "rooms");
        let ground = if cut { None } else { Some(land::grown(&mut scene, config, 5200.0, 1025, shape, settle)?) };
        let eye = |x: f64, z: f64, up: f64| [x as f32, (ground.as_ref().map_or(0.0, |g| g.at(x, z)) + up) as f32, z as f32];
        let sun = |x: f32, y: f32, z: f32, r: f32| ([x, y, z], r);
        let (cam, sun, reach) = match name {
>>>>>>> origin/master
            "hill" | "hill_new" => (look(size, eye(120.0, 1500.0, 5.0), [-330.0, 24.0, 560.0], 42.0, 0.0, 1.0, 9000.0), sun(-290.0, 40.0, 420.0, 900.0), 900.0),
            "foot" => (look(size, eye(118.5, 132.0, 1.7), [60.0, 34.0, 96.0], 62.0, 0.0, 0.1, 6000.0), sun(60.0, 40.0, 70.0, 110.0), 300.0),
            "corner" => (look(size, eye(215.0, 205.0, 1.7), [10.0, 54.0, 20.0], 50.0, 0.0, 0.2, 6000.0), sun(40.0, 50.0, 40.0, 190.0), 300.0),
            "entrance" => (look(size, eye(15.0, -132.0, 1.7), [5.2, 15.5, -98.0], 50.0, 0.0, 0.1, 6000.0), sun(5.0, 30.0, -90.0, 90.0), 300.0),
            "section" => (look(size, [330.0, 62.0, 0.0], [0.0, 50.0, 0.0], 44.0, 0.0, 1.0, 6000.0), sun(0.0, 50.0, 0.0, 190.0), 300.0),
            _ => (look(size, [88.0, 46.0, -8.0], [0.0, 42.0, -8.0], 40.0, 0.0, 0.5, 4000.0), sun(0.0, 45.0, -8.0, 70.0), 300.0),
        };
        let label: &'static str = match name {
            "hill" => "giza_hill",
            "hill_new" => "giza_hill_new",
            "foot" => "giza_foot",
            "corner" => "giza_corner",
            "entrance" => "giza_entrance",
            "section" => "giza_section",
<<<<<<< HEAD
            "rooms" => "giza_rooms",
            "sphinx" => "giza_sphinx",
            "sphinx_side" => "giza_sphinx_side",
            "sphinx_new" => "giza_sphinx_new",
            "sphinx_face" => "giza_sphinx_face",
            _ => "giza_sphinx_face_new",
=======
            _ => "giza_rooms",
>>>>>>> origin/master
        };
        println!("  king's chamber {KING:.2} m up");
        let v = View { name: label, cam, sun, reach, exposure: match name { "rooms" => 1.3, "section" => 0.8, "entrance" => 0.75, _ => 0.34 }, mirror: -1.0e5, hall: away, haze: if cut { 0.0 } else { 0.00016 } };
        let mut clear = Scene::default();
        // the clear layer may not be empty: a sheet far below the ground
        let mut m = BuildingModel::default();
        m.block(DVec3::new(-1.0, -5000.0, -1.0), DVec3::new(1.0, -4999.0, 1.0), 0.0, Stuff::Glass);
        clear.model(&m, |_| 20);
        draw(&scene, &clear, include_str!("material.wgsl"), &[v], &opt)?;
    }
    Ok(())
}
