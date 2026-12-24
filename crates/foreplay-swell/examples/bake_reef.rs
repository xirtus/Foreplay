// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Grows the sea floor of the dive with TerrainForge and writes it small:
//! `cargo run --release -p foreplay-swell --example bake_reef -- crates/foreplay-swell/assets/reef.swell [picture.png]`
//!
//! A coral coast: reef ridges ("spurs") run out to sea with sand channels
//! between them, coral heads stand on the sand inshore, a basin holds the
//! wreck, and the shelf ends at a wall that drops to 35 m.
use bevy_math::Vec2;
use foreplay_terrain::field::HeightField;
use foreplay_terrain::landform::{MapConfig, MapPlace, PathNetwork};
use foreplay_terrain::noise::{NoiseBasis, NoiseConfig, NoiseMode, fbm_2d};

const CELLS: u32 = 768;
const SIZE: f32 = 288.0;
const FROM: Vec2 = Vec2::new(-144.0, -144.0);

fn ease(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn luck(k: u32, s: u32) -> f32 {
    let v = ((k as f32 * 12.9898 + s as f32 * 78.233).sin() * 43758.547).fract();
    if v < 0.0 { v + 1.0 } else { v }
}

fn main() {
    let out = std::env::args().nth(1).expect("where to write");
    let noise = |seed, period: f32, octaves| NoiseConfig { seed, basis: NoiseBasis::Gradient, mode: NoiseMode::Fbm, frequency: 1.0 / period, octaves, amplitude: 1.0, ..Default::default() };
    let (wide, mid, fine, bend) = (noise(3, 70.0, 3), noise(9, 17.0, 4), noise(14, 5.5, 4), noise(21, 52.0, 3));
    let cell = SIZE / CELLS as f32;
    let heads: Vec<(Vec2, f32, f32)> = (0..26).map(|k| (Vec2::new(-125.0 + 250.0 * luck(k, 1), 40.0 + 80.0 * luck(k, 2)), 2.2 + 4.5 * luck(k, 3).powi(2), 1.4 + 2.4 * luck(k, 4))).collect();
    let mut ground = HeightField::new(CELLS, CELLS, FROM, cell).expect("a grid");
    let mut reef = vec![0.0f32; (CELLS * CELLS) as usize];
    for z in 0..CELLS {
        for x in 0..CELLS {
            let p = ground.cell_world_pos(x, z);
            let (w, m, f) = (fbm_2d(p, &wide), fbm_2d(p, &mid), fbm_2d(p, &fine));
            let edge = -62.0 + 34.0 * fbm_2d(Vec2::new(p.x, 0.0), &bend) + 9.0 * m;
            // sand: down from the beach to the lip of the wall, and on below it
            let shelf = -(2.6 + 5.2 * ease(140.0, 60.0, p.y) + 5.2 * ease(70.0, -40.0, p.y)) + 1.5 * w;
            let past = edge - p.y;
            let deep = -31.0 - 0.10 * past.max(0.0) + 2.2 * w;
            let sand = shelf + (deep - shelf) * ease(-2.0, 13.0, past);
            // ridges out to sea, never straight, broken by passes
            let across = p.x + 0.22 * p.y + 30.0 * fbm_2d(Vec2::new(p.x * 0.6, p.y), &bend) + 26.0 * fbm_2d(p * 0.8 + Vec2::splat(77.0), &wide) + 6.0 * m;
            // wide ones and narrow ones, some that fork and some that meet
            let ridge = ((across / 38.0 * std::f32::consts::TAU).cos() + 0.7 * (across / 23.0 * std::f32::consts::TAU + 1.3).cos()) / 3.4 + 0.5;
            let pass = ease(-0.50, -0.12, fbm_2d(p + Vec2::splat(200.0), &wide) * 1.8 + 0.5 * m);
            let start = 48.0 + 60.0 * fbm_2d(Vec2::new(p.x * 1.3, 40.0), &bend);
            let along = ease(start + 9.0, start - 12.0, p.y) * ease(-7.0, 1.0, p.y - edge);
            let basin = 1.0 - ease(0.75, 1.15, ((p - Vec2::new(-56.0, 2.0)) / Vec2::new(25.0, 38.0)).length() + 0.25 * m);
            let spur = ease(0.40, 0.66, ridge + 0.34 * m + 0.10 * f) * along * pass * (1.0 - basin);
            let mut up = spur * (4.4 + 3.4 * w + 2.2 * m + 1.1 * f);
            for (at, r, h) in &heads {
                let d = p.distance(*at) / r + 0.75 * m + 0.35 * f;
                up = up.max(h * (1.0 - ease(0.55, 1.0, d)) * (1.0 + 0.5 * m + 0.6 * f));
            }
            // the wall is reef from lip to foot, with ledges
            let wall = ease(-3.0, 1.0, past) * (1.0 - ease(11.0, 17.0, past));
            let h = sand - 3.4 * basin + up + wall * (1.6 * m + 0.8 * f);
            ground.set(x, z, h);
            reef[(z * CELLS + x) as usize] = ease(0.35, 1.1, up).max(wall);
        }
    }
    let mut map = MapConfig { seed: 11, size_m: SIZE, cells: CELLS, origin: FROM, roads: 0, plants: 0.0, ..MapConfig::new(MapPlace::Highland) };
    map.paths = PathNetwork { tracks: 0.0, bikes: 0.0, animals: 0.0, climbs: 0.0, shelves: 0.0, jumps: None, ..map.paths };
    let grown = map.grow_on(&ground).expect("a sea floor");
    let carved = grown.height_field();
    let mut bytes = b"REEF01\0\0".to_vec();
    bytes.extend(CELLS.to_le_bytes());
    for v in [FROM.x, FROM.y, cell] {
        bytes.extend(v.to_le_bytes());
    }
    // rock is cut by TerrainForge's beds and gullies; sand has filled its hollows again
    let h: Vec<f32> = (0..reef.len()).map(|i| { let (a, b, r) = (ground.data[i], carved.data[i], reef[i]); a + (b - a).clamp(-1.8, 1.2) * r }).collect();
    let (lo, hi) = h.iter().fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
    let cut = ground.data.iter().zip(&carved.data).map(|(a, b)| (a - b).abs()).sum::<f32>() / h.len() as f32;
    println!("{lo} to {hi} m, cut {cut} m");
    for v in &h {
        bytes.extend(((((v + 50.0) / 60.0).clamp(0.0, 1.0) * 65535.0).round() as u16).to_le_bytes());
    }
    bytes.extend(reef.iter().map(|r| (r * 255.0) as u8));
    std::fs::write(&out, &bytes).expect("the reef is written");
    println!("{} bytes", bytes.len());
    if let Some(p) = std::env::args().nth(2) {
        let n = CELLS as usize;
        let img = image::RgbImage::from_fn(CELLS, CELLS, |x, y| {
            let (x, y) = (x as usize, y as usize);
            let g = |x: usize, y: usize| h[y.min(n - 1) * n + x.min(n - 1)];
            let s = (0.55 + 0.9 * (g(x + 1, y) - g(x, y) + g(x, y + 1) - g(x, y))).clamp(0.05, 1.3);
            let d = (-g(x, y) / 38.0).clamp(0.0, 1.0);
            let r = reef[y * n + x];
            image::Rgb([(1.0 - d) * (0.75 + 0.2 * r), 0.85 - 0.6 * d - 0.35 * r, 0.75 - 0.35 * r].map(|c: f32| (c * s * 220.0).clamp(0.0, 255.0) as u8))
        });
        img.save(p).expect("the picture");
    }
}
