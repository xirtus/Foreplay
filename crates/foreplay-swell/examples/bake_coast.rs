// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Grows the coast behind the wave with TerrainForge and writes it small:
//! `cargo run --release -p foreplay-swell --example bake_coast -- crates/foreplay-swell/assets/coast.swell`
use bevy_math::{Vec2, Vec3};
use foreplay_terrain::field::HeightField;
use foreplay_terrain::landform::{MapConfig, MapPlace};
use foreplay_terrain::noise::{NoiseBasis, NoiseConfig, NoiseMode, fbm_2d};

const CELLS: u32 = 800;
const SIZE: f32 = 4000.0;
const FROM: Vec2 = Vec2::new(-1300.0, -1300.0);
/// Every how many cells one is kept.
const KEEP: usize = 2;

fn ease(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn main() {
    let out = std::env::args().nth(1).expect("where to write");
    let noise = |seed, period: f32, octaves, mode| NoiseConfig { seed, basis: NoiseBasis::Gradient, mode, frequency: 1.0 / period, octaves, amplitude: 1.0, ..Default::default() };
    let (bays, peaks, flutes) = (noise(5, 700.0, 3, NoiseMode::Fbm), noise(11, 620.0, 5, NoiseMode::Fbm), noise(17, 190.0, 4, NoiseMode::Fbm));
    let cell = SIZE / CELLS as f32;
    let mut ground = HeightField::new(CELLS, CELLS, FROM, cell).expect("a grid");
    for z in 0..CELLS {
        for x in 0..CELLS {
            let p = ground.cell_world_pos(x, z);
            // a bay: the beach lies ahead of the wave, and curls out to sea into a headland far down the coast
            let shore = 250.0 + 90.0 * fbm_2d(p, &bays) - 1250.0 * ease(1250.0, 2350.0, p.x);
            let slant = 1.0 + 1.1 * (ease(1250.0, 1700.0, p.x) - ease(2000.0, 2500.0, p.x));
            let inland = (p.y - shore) / slant;
            // knife-edged ridges that run down to the sea, as rain cuts them into old volcanoes
            let edge = 1.0 - (fbm_2d(p, &peaks) * 2.1).abs().min(1.0);
            let flute = 1.0 - (fbm_2d(Vec2::new(p.x, p.y * 0.35), &flutes) * 2.2).abs().min(1.0);
            let wall = ease(70.0, 760.0, inland);
            let h = if inland < 0.0 { inland * 0.045 } else { 5.0 * ease(0.0, 45.0, inland) + 9.0 * ease(60.0, 200.0, inland) + wall * (170.0 + 430.0 * edge.powf(1.4)) + ease(90.0, 420.0, inland) * 85.0 * flute * (0.4 + 0.6 * wall) };
            ground.set(x, z, h.max(-30.0));
        }
    }
    let mut map = MapConfig { seed: 7, size_m: SIZE, cells: CELLS, origin: FROM, roads: 1, plants: 1.8, ..MapConfig::new(MapPlace::Highland) };
    map.paths.sea_m = Some(0.0);
    let grown = map.grow_on(&ground).expect("a coast");
    let field = grown.height_field();
    let n = CELLS as usize / KEEP;
    let mut bytes = b"COAST01\0".to_vec();
    bytes.extend((n as u32).to_le_bytes());
    for v in [FROM.x, FROM.y, cell * KEEP as f32] {
        bytes.extend(v.to_le_bytes());
    }
    let at = |x: usize, z: usize| z * KEEP * CELLS as usize + x * KEEP;
    for z in 0..n {
        for x in 0..n {
            let h = field.data[at(x, z)];
            bytes.extend(((((h + 50.0) / 1000.0).clamp(0.0, 1.0) * 65535.0) as u16).to_le_bytes());
        }
    }
    for z in 0..n {
        for x in 0..n {
            let i = at(x, z);
            let (h, green) = (field.data[i], grown.ground.grass.get_f32((x * KEEP) as u32, (z * KEEP) as u32).max(grown.ground.trees.get_f32((x * KEEP) as u32, (z * KEEP) as u32)));
            let rock = grown.ground.rock.get_f32((x * KEEP) as u32, (z * KEEP) as u32);
            // wet jungle on all but the steepest rock, pale sand along the water
            let jungle = Vec3::new(0.030, 0.085, 0.018).lerp(Vec3::new(0.085, 0.150, 0.026), green);
            let c = grown.ground.albedo[i].lerp(jungle, 0.86 * (1.0 - 0.75 * rock * rock));
            let c = Vec3::new(0.62, 0.53, 0.38).lerp(c, ease(4.0, 7.5, h));
            bytes.extend(c.to_array().map(|v| (v.clamp(0.0, 1.0).sqrt() * 255.0) as u8));
        }
    }
    std::fs::write(&out, &bytes).expect("the coast is written");
    println!("{} bytes", bytes.len());
}
