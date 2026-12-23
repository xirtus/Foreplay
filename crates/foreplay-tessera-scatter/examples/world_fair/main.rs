// SPDX-License-Identifier: MPL-2.0
//! Draws the landmarks of the great fairs: the Ferris Wheel of 1893 on the Midway, built
//! member by member by `foreplay_polyamour::fair_ferris_wheel`, on ground grown by TerrainForge.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example world_fair -- [--view
//!  wheel_side|wheel_near|wheel_midway|wheel_end|wheel_hub|wheel_rim|wheel_decks|all] [--size WxH] [--samples S] [--out DIR]`

#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
#[allow(dead_code)]
#[path = "../golden_gate/land.rs"]
mod land;
#[allow(dead_code)]
#[path = "../palace_fine_arts/land.rs"]
mod planting;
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
        Stuff::Cloth => 9,
        Stuff::Steel => 34,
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

/// Elms and oaks round the ground, as the Midway had them, with gaps where the pictures are taken.
fn trees(s: &mut Scene, y: &dyn Fn(f64, f64) -> f64) {
    use foreplay_flora::species::{OAK, Species};
    let kinds = [Species { height: (9.0, 13.0), ..OAK }, Species { height: (13.0, 18.0), crown_radius: 0.34, ..OAK }];
    let ids: Vec<[u32; 2]> = kinds.iter().enumerate().map(|(i, k)| { let t = foreplay_flora::grow::grow(k, 1893 + i as u64); planting::tree(s, &t, 0) }).collect();
    let mut stood = 0;
    for i in 0..900i64 {
        let (a, d) = (hash(i, 1) * std::f64::consts::TAU, 62.0 + 330.0 * hash(i, 2).powf(1.3));
        let (x, z) = (d * a.cos(), d * a.sin());
        // the street of the Midway runs along x; keep it and the lines of sight open
        let open = z.abs() < 24.0 || [(53.0, 191.0), (-70.0, 44.0), (-135.0, 95.0), (-26.0, 19.0)].iter().any(|&(ex, ez): &(f64, f64)| {
            let l = ex.hypot(ez);
            let along = (x * ex + z * ez) / l;
            along > 0.0 && along < l + 12.0 && ((x * ez - z * ex) / l).abs() < 42.0 * (1.0 - 0.75 * along / (l + 12.0))
        });
        if open || noise(x * 0.02 + 3.0, z * 0.02) < 0.42 {
            continue;
        }
        let k = 0.8 + 0.4 * hash(i, 3);
        for id in ids[(i % 2) as usize] {
            planting::put(s, id, bevy_math::DVec3::new(x, y(x, z) - 0.1, z), hash(i, 4) * 6.28, bevy_math::DVec3::splat(k), 0.0);
        }
        stood += 1;
    }
    println!("{stood} trees");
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
    let mut config = MapConfig { seed: 1893, roads: 0, ..MapConfig::new(MapPlace::Highland) };
    config.paths.sea_m = Some(-2.2);
    for x in [-450.0, -300.0, -150.0, 0.0, 150.0, 300.0, 450.0] {
        for z in [-450.0, -300.0, -150.0, 0.0, 150.0, 300.0, 450.0] {
            config.paths.obstacles.push([x, z, 110.0]);
        }
    }
    let ground = land::grown(&mut solid, config, 1600.0, 1025, midway)?;
    trees(&mut solid, &|x, z| ground.at(x, z));
    let away = ([1.0e6, 1.0e6, 1.0e6], [1.0e6 + 1.0, 1.0e6 + 1.0, 1.0e6 + 1.0]);
    let f = |name, eye: [f32; 3], to: [f32; 3], fov: f32, rise: f32, sun: ([f32; 3], f32), exposure: f32| View {
        name,
        cam: look(size, eye, to, fov, rise, 0.2, 4000.0),
        sun,
        reach: 200.0,
        exposure,
        mirror: -100.0,
        hall: away,
        haze: 0.0002,
    };
    let whole = ([0.0, 40.0, 0.0], 75.0);
    let views = [
        // the stand of B. L. Singley's photograph of 1893
        f("wheel_side", [53.0, 6.0, 191.0], [3.0, 6.0, 0.0], 27.5, 0.62, whole, 0.52),
        // the stand of B. W. Kilburn's "Near view"
        f("wheel_near", [-70.0, 1.7, 44.0], [-25.0, 17.0, 0.0], 38.0, 0.0, whole, 0.52),
        f("wheel_midway", [-135.0, 4.0, 95.0], [0.0, 40.0, 0.0], 40.0, 0.0, whole, 0.52),
        f("wheel_end", [-230.0, 2.0, 12.0], [0.0, 40.0, 0.0], 24.0, 0.0, whole, 0.52),
        f("wheel_hub", [-11.0, 47.0, 13.0], [0.0, 42.0, 4.3], 42.0, 0.0, ([0.0, 42.0, 0.0], 22.0), 0.52),
        f("wheel_rim", [-47.0, 38.0, 12.0], [-34.0, 41.0, 1.0], 46.0, 0.0, ([-34.0, 40.0, 0.0], 24.0), 0.52),
        f("wheel_decks", [-26.0, 1.7, 19.0], [-3.0, 6.0, 1.0], 62.0, 0.0, ([0.0, 15.0, 0.0], 45.0), 0.56),
    ];
    let wanted: Vec<View> = views.into_iter().filter(|v| opt.view == "all" || opt.view.split(',').any(|w| v.name.ends_with(w))).collect();
    draw(&solid, &clear, include_str!("material.wgsl"), &wanted, &opt)?;
    Ok(())
}
