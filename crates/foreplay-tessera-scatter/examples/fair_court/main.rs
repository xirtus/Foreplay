// SPDX-License-Identifier: MPL-2.0
//! Draws the Court of Honor of the World's Columbian Exposition, Chicago 1893, set out on its
//! real plan by `foreplay_polyamour::fair_court_of_honor`, on ground grown by TerrainForge.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example fair_court -- [--view NAME|all]
//!  [--size WxH] [--samples S] [--out DIR]`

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
use foreplay_polyamour::fair_court_kit::FT;
use foreplay_polyamour::fair_court_of_honor::{WATER, court};
use foreplay_terrain::landform::{MapConfig, MapPlace};
use house::Scene;
use render::{Options, Res, View, draw, look};

/// Numbers used in `material.wgsl`.
fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Stucco => 1,
        Stuff::Timber => 2,
        Stuff::PaintedWood => 3,
        Stuff::Lead => 8,
        Stuff::Glass => 20,
        Stuff::Water => 21,
        Stuff::CastIron | Stuff::WroughtIron | Stuff::Steel => 33,
        Stuff::Earth => 40,
        Stuff::Paving => 41,
        Stuff::Thatch => 42,
        Stuff::Gilt => 43,
        Stuff::Cloth => 44,
        Stuff::Slate | Stuff::Zinc => 45,
        Stuff::Marble => 46,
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

/// Jackson Park round the court: the floor of the court lies on it, the basin and the canals are
/// cut into it, the lake is east. Heights are over the water.
fn park(x: f64, z: f64) -> f64 {
    let ease = |a: f64, b: f64, v: f64| {
        let t = ((v - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let f = |v: f64| v * FT;
    let grade = -WATER;
    let roll = 2.4 * (noise(x * 0.006, z * 0.006) - 0.42) + 1.1 * (noise(x * 0.021 + 7.0, z * 0.021) - 0.5) + 0.4 * (noise(x * 0.07, z * 0.07 + 3.0) - 0.5);
    // flat under the court, free outside
    let out = (x.max(f(140.0)) - f(140.0)).max(f(-2350.0) - x).max(z.abs() - f(860.0)).max(0.0);
    // Manufactures reaches far north of the court; under the floors of both halls the ground is
    // dug out
    let hall = (x - f(-402.0)).max(f(-1190.0) - x).max(z - f(-326.0)).max(f(-2013.0) - z);
    let machines = (x - f(-1506.0)).max(f(-2346.0) - x).max(z - f(840.0)).max(f(354.0) - z);
    let hall = hall.min(machines);
    let out = out.min(hall.max(0.0));
    let mut y = grade - 0.75 + (roll + 0.4) * ease(10.0, 160.0, out) - 1.2 * ease(-2.0, -8.0, hall);
    // the lake with its beach outside the quay
    let shore = f(150.0) + 40.0 * (noise(z * 0.008, 5.0) - 0.5) * ease(200.0, 400.0, z.abs());
    y += (-3.2 - y) * ease(shore - 28.0 * ease(190.0, 300.0, z.abs()) - 1.0, shore + 1.0, x);
    // basin, channel, canals
    let cut = |d: f64| ease(0.6, -0.9, d);
    let basin = (z.abs() - f(155.0)).max(x - f(-297.0)).max(f(-1519.0) - x);
    let round = ((x - f(-297.0)).powi(2) + z * z).sqrt() - f(155.0);
    let gate = (z.abs() - f(20.0)).max(f(-200.0) - x);
    let lawn = (z.abs() - f(289.0)).max(x - f(-324.0)).max(f(-1269.0) - x);
    let canal = (x - f(-1269.0)).max(f(-1422.0) - x);
    y -= (y - (grade - 5.0 * FT - 1.6).min(y)) * cut(lawn - 2.0);
    let water = basin.min(round).min(gate).min(canal);
    // the round basin of the fountain, half of it in the plaza
    let fountain = ((x - f(-1519.0) + 1.0).powi(2) + z * z).sqrt() - f(85.0);
    y + (-3.4 - y) * cut(water.min(fountain) - 1.6)
}

fn main() -> Res<()> {
    let opt = Options::from_args("fair_court")?;
    let size = opt.size;
    let lift = -WATER;
    let mut solid = Scene::default();
    let mut clear = Scene::default();
    // `COURT=court_basin,court_peristyle` draws only some parts
    let only = std::env::var("COURT").unwrap_or_default();
    for p in court() {
        if !only.is_empty() && !only.split(',').any(|o| o == p.id) {
            continue;
        }
        let t = Instant::now();
        let part = (p.build)()?;
        println!("{}: {} pieces, {} shapes, {} triangles, {:.2} s", p.id, part.pieces.len(), part.shapes.len(), part.triangles(0), t.elapsed().as_secs_f32());
        let mut m = BuildingModel::default();
        m.append(&part, p.at + bevy_math::DVec3::Y * lift, p.yaw);
        let [a, b] = layers(&m);
        merge(&mut solid, a);
        merge(&mut clear, b);
    }
    let mut config = MapConfig { seed: 1893, roads: 0, ..MapConfig::new(MapPlace::Highland) };
    config.paths.sea_m = Some(0.0);
    for i in 0..9 {
        for z in [-300.0, -150.0, 0.0, 150.0, 300.0] {
            config.paths.obstacles.push([-90.0 * i as f32, z, 110.0]);
        }
    }
    let land = land::grown(&mut solid, config, 2400.0, 1537, park)?;
    land::sea(&mut clear, &land);
    let away = ([1.0e6; 3], [1.0e6 + 1.0; 3]);
    let h = lift as f32;
    let f = |x: f32| x * FT as f32;
    let v = |name, eye: [f32; 3], to: [f32; 3], fov: f32, rise: f32, sun: ([f32; 3], f32), exposure: f32| View {
        name,
        cam: look(size, [f(eye[0]), f(eye[1]) + h, f(eye[2])], [f(to[0]), f(to[1]) + h, f(to[2])], fov, rise, 0.25, 6000.0),
        sun: ([f(sun.0[0]), f(sun.0[1]) + h, f(sun.0[2])], f(sun.1)),
        reach: 420.0,
        exposure,
        mirror: 0.0,
        hall: away,
        haze: 0.00010,
    };
    // eyes and targets in feet over the ground of the court
    let views = [
        v("water_gate", [-262.0, 21.0, -112.0], [0.0, 36.0, 2.0], 50.0, 0.10, ([-60.0, 20.0, 20.0], 330.0), 0.44),
        v("peristyle_close", [-74.0, 5.6, 92.0], [-20.0, 30.0, 136.0], 58.0, 0.10, ([-10.0, 30.0, 130.0], 130.0), 0.44),
        v("peristyle_cornice", [-62.0, 34.0, 100.0], [-24.0, 55.0, 128.0], 34.0, 0.0, ([-20.0, 40.0, 130.0], 90.0), 0.44),
        v("arch_close", [-105.0, 5.6, 40.0], [0.0, 42.0, 14.0], 58.0, 0.12, ([-10.0, 40.0, 0.0], 170.0), 0.44),
        v("under_walk", [-14.0, 5.6, 62.0], [2.0, 17.0, 260.0], 62.0, 0.10, ([0.0, 30.0, 170.0], 190.0), 0.62),
        v("casino", [-420.0, 24.0, 160.0], [-120.0, 26.0, 380.0], 46.0, 0.05, ([-120.0, 20.0, 330.0], 300.0), 0.44),
        v("quay", [-1235.0, 8.0, -330.0], [-1400.0, 2.0, -200.0], 60.0, 0.0, ([-1330.0, 10.0, -260.0], 220.0), 0.44),
        v("quay_wall", [-1180.0, -4.0, -70.0], [-1290.0, -3.0, -160.0], 60.0, 0.0, ([-1260.0, 0.0, -150.0], 160.0), 0.44),
        v("water_stairs", [-815.0, 4.0, -70.0], [-780.0, -6.0, -165.0], 62.0, 0.0, ([-796.0, 0.0, -165.0], 120.0), 0.44),
        v("lawn_walk", [-1000.0, 0.8, 175.0], [-700.0, -2.0, 160.0], 55.0, 0.0, ([-900.0, 10.0, 170.0], 260.0), 0.44),
        v("looking_west", [-40.0, 90.0, 46.0], [-1840.0, 52.0, -100.0], 27.0, 0.0, ([-900.0, 40.0, 0.0], 1000.0), 0.44),
        v("looking_east", [-1784.0, 100.0, -4.0], [-300.0, 22.0, 0.0], 60.0, 0.0, ([-900.0, 40.0, 0.0], 1000.0), 0.44),
        v("agriculture", [-796.0, 5.0, -292.0], [-796.0, 36.0, 340.0], 66.0, 0.06, ([-796.0, 30.0, 400.0], 480.0), 0.62),
        v("agriculture_close", [-872.0, 5.6, 262.0], [-792.0, 34.0, 345.0], 62.0, 0.12, ([-800.0, 30.0, 350.0], 170.0), 0.62),
        v("administration", [-1500.0, 14.0, 150.0], [-1920.0, 112.0, 0.0], 52.0, 0.10, ([-1900.0, 90.0, 0.0], 330.0), 0.44),
        v("administration_close", [-1735.0, 5.6, 60.0], [-1800.0, 38.0, 20.0], 62.0, 0.12, ([-1800.0, 60.0, 0.0], 190.0), 0.44),
        v("machinery", [-1240.0, 14.0, 560.0], [-1503.0, 66.0, 600.0], 66.0, 0.10, ([-1600.0, 60.0, 580.0], 480.0), 0.55),
        v("mechanic_arts", [-1300.0, 12.0, 610.0], [-1503.0, 88.0, 597.0], 62.0, 0.10, ([-1540.0, 90.0, 597.0], 260.0), 0.5),
        v("manufactures", [-215.0, 78.0, 300.0], [-760.0, 56.0, -400.0], 50.0, 0.08, ([-760.0, 60.0, -500.0], 800.0), 0.44),
    ];
    let mut views = views.to_vec();
    // inside Manufactures, from the stand of W. H. Jackson's "Columbia Avenue"
    let hall = ([f(-1188.0), h - 1.0, f(-2010.0)], [f(-404.0), h + f(230.0), f(-327.0)]);
    for (name, eye, to, fov) in [
        ("hall_inside", [-796.0, 45.0, -560.0], [-796.0, 45.0, -1700.0], 66.0),
        ("hall_rib", [-640.0, 5.6, -760.0], [-600.0, 60.0, -860.0], 62.0),
        ("hall_gallery", [-560.0, 31.0, -900.0], [-660.0, 60.0, -1060.0], 66.0),
    ] {
        views.push(View { hall, ..v(name, eye, to, fov, 0.0, ([-796.0, 60.0, -1000.0], 700.0), 0.9) });
    }
    // inside Machinery Hall
    let hall = ([f(-2350.0), h - 1.0, f(350.0)], [f(-1502.0), h + f(100.0), f(844.0)]);
    for (name, eye, to, fov) in [
        ("sheds", [-1560.0, 32.0, 612.0], [-2300.0, 40.0, 592.0], 62.0),
        ("crane", [-1880.0, 6.0, 566.0], [-1946.0, 28.0, 612.0], 66.0),
        ("shed_gallery", [-1700.0, 28.5, 814.0], [-1900.0, 40.0, 740.0], 64.0),
    ] {
        views.push(View { hall, ..v(name, eye, to, fov, 0.0, ([-1926.0, 50.0, 597.0], 520.0), 1.5) });
    }
    // inside the Agricultural Building
    let hall = ([f(-1194.0), h - 1.0, f(348.0)], [f(-398.0), h + f(140.0), f(842.0)]);
    for (name, eye, to, fov) in [
        ("rotunda", [-790.0, 12.2, 373.0], [-798.0, 58.0, 430.0], 84.0),
        ("nave", [-1150.0, 40.0, 604.0], [-500.0, 38.0, 594.0], 62.0),
        ("aisles", [-900.0, 41.0, 528.0], [-1060.0, 44.0, 640.0], 66.0),
    ] {
        views.push(View { hall, ..v(name, eye, to, fov, 0.0, ([-796.0, 60.0, 560.0], 480.0), 1.2) });
    }
    // inside the Administration Building
    let hall = ([f(-2060.0), h - 1.0, f(-134.0)], [f(-1792.0), h + f(290.0), f(134.0)]);
    for (name, eye, to, fov) in [
        ("admin_rotunda", [-1880.0, 6.5, 8.0], [-1960.0, 72.0, -6.0], 86.0),
        ("admin_dome", [-1918.0, 6.0, 10.0], [-1928.0, 120.0, 0.0], 80.0),
        ("admin_door", [-1950.0, 6.0, 8.0], [-1800.0, 28.0, 0.0], 70.0),
        ("admin_offices", [-1818.0, 47.0, 118.0], [-1880.0, 44.0, 50.0], 76.0),
    ] {
        views.push(View { hall, ..v(name, eye, to, fov, 0.0, ([-1926.0, 90.0, 0.0], 300.0), 1.2) });
    }
    // inside the Music Hall
    let hall = ([f(-215.0), h - 1.0, f(-432.0)], [f(45.0), h + f(90.0), f(-282.0)]);
    for (name, eye, to, fov) in [
        ("music_hall", [-150.0, 6.0, -340.0], [40.0, 34.0, -366.0], 74.0),
        ("music_hall_gallery", [-140.0, 29.0, -306.0], [0.0, 40.0, -390.0], 74.0),
    ] {
        views.push(View { hall, ..v(name, eye, to, fov, 0.0, ([-85.0, 40.0, -357.0], 200.0), 1.7) });
    }
    let wanted: Vec<View> = views.into_iter().filter(|v| opt.view == "all" || opt.view.split(',').any(|w| w == v.name)).collect();
    draw(&solid, &clear, include_str!("material.wgsl"), &wanted, &opt)?;
    Ok(())
}

fn merge(s: &mut Scene, o: Scene) {
    let base = s.protos.len() as u32;
    s.protos.extend(o.protos);
    s.instances.extend(o.instances.into_iter().map(|mut i| {
        i.proto += base;
        i
    }));
}
