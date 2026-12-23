// SPDX-License-Identifier: MPL-2.0
//! Draws the landmarks of the great fairs: the Ferris Wheel of 1893 on the Midway, built
//! member by member by `foreplay_polyamour::fair_ferris_wheel`, on ground grown by TerrainForge.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example world_fair -- [--view
//!  wheel_midway|wheel_below|all] [--size WxH] [--samples S] [--out DIR]`

#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
#[allow(dead_code)]
#[path = "../golden_gate/land.rs"]
mod land;
#[path = "../iron_glass/render.rs"]
mod render;

use std::time::Instant;

use foreplay_polyamour::building_model::{BuildingModel, ModelPiece, Stuff};
use foreplay_polyamour::fair_ferris_wheel::{FerrisSpec, ferris_wheel};
use foreplay_terrain::landform::{MapConfig, MapPlace};
use house::Scene;
use render::{Options, Res, View, draw, look};

/// Numbers used in `material.wgsl`.
fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Concrete | Stuff::Mortar => 0,
        Stuff::Granite | Stuff::Stucco | Stuff::Limestone | Stuff::Marble => 1,
        Stuff::Timber => 2,
        Stuff::PaintedWood => 3,
        Stuff::CastIron | Stuff::WroughtIron => 33,
        Stuff::Zinc | Stuff::Lead => 8,
        Stuff::Glass => 20,
        Stuff::Water => 21,
        _ => 13,
    }
}

fn layers(m: &BuildingModel) -> [Scene; 2] {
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
            part.pieces.push(ModelPiece { shape: *id, ..*p });
        }
        let mut s = Scene::default();
        s.model(&part, material);
        s
    })
}

fn hash(i: i64, j: i64) -> f64 {
    let mut h = (i as u32).wrapping_mul(0x8da6_b343) ^ (j as u32).wrapping_mul(0xd816_3841);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    f64::from((h ^ (h >> 15)) & 0xff_ffff) / 16_777_215.0
}
fn noise(x: f64, y: f64) -> f64 {
    let (cx, cy) = (x.floor(), y.floor());
    let (fx, fy) = (x - cx, y - cy);
    let (fx, fy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let (i, j) = (cx as i64, cy as i64);
    let a = hash(i, j) + (hash(i + 1, j) - hash(i, j)) * fx;
    let b = hash(i, j + 1) + (hash(i + 1, j + 1) - hash(i, j + 1)) * fx;
    a + (b - a) * fy
}

/// The Midway: a long, gently rolling lawn with low dunes of the old lake shore, the wheel's
/// ground levelled round its piers.
fn midway(x: f64, z: f64) -> f64 {
    let roll = 3.5 * (noise(x * 0.004, z * 0.004) - 0.5) + 1.6 * (noise(x * 0.015 + 7.0, z * 0.015) - 0.5) + 0.5 * (noise(x * 0.06, z * 0.06 + 3.0) - 0.5);
    let near = ((x / 70.0).powi(2) + (z / 40.0).powi(2)).sqrt();
    let t = ((near - 1.0) / 1.5).clamp(0.0, 1.0);
    roll * t * t * (3.0 - 2.0 * t) + 0.25 * (noise(x * 0.2, z * 0.2) - 0.5)
}

fn main() -> Res<()> {
    let opt = Options::from_args("world_fair")?;
    let size = opt.size;
    let t = Instant::now();
    let spec = FerrisSpec::default();
    let (m, f) = ferris_wheel(&spec)?;
    println!(
        "ferris wheel: {} pieces, {} shapes, {} triangles, {} contacts, built in {:.2} s; {:.1} m high, {} cars, {} riders",
        m.pieces.len(),
        m.shapes.len(),
        m.triangles(0),
        m.contacts.len(),
        t.elapsed().as_secs_f32(),
        f.height,
        f.cars,
        f.riders
    );
    let [mut solid, clear] = layers(&m);
    let mut config = MapConfig { seed: 1893, roads: 2, ..MapConfig::new(MapPlace::Highland) };
    config.paths.obstacles.push([0.0, 0.0, 60.0]);
    land::grown(&mut solid, config, 1600.0, 1025, midway)?;
    let away = ([1.0e6, 1.0e6, 1.0e6], [1.0e6 + 1.0, 1.0e6 + 1.0, 1.0e6 + 1.0]);
    let views = [
        View {
            name: "wheel_midway",
            cam: look(size, [-150.0, 6.0, 95.0], [0.0, 38.0, 0.0], 46.0, 0.08, 0.5, 4000.0),
            sun: ([0.0, 40.0, 0.0], 90.0),
            reach: 200.0,
            exposure: 0.52,
            mirror: -100.0,
            hall: away,
            haze: 0.0004,
        },
        View {
            name: "wheel_below",
            cam: look(size, [-26.0, 1.7, 22.0], [2.0, 30.0, 0.0], 70.0, 0.0, 0.2, 3000.0),
            sun: ([0.0, 40.0, 0.0], 70.0),
            reach: 200.0,
            exposure: 0.52,
            mirror: -100.0,
            hall: away,
            haze: 0.0003,
        },
    ];
    let wanted: Vec<View> = views.into_iter().filter(|v| opt.view == "all" || v.name.ends_with(&opt.view)).collect();
    draw(&solid, &clear, include_str!("material.wgsl"), &wanted, &opt)?;
    Ok(())
}
