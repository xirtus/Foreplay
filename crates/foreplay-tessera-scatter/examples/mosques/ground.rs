// SPDX-License-Identifier: MPL-2.0
//! The land round the mosques, grown by TerrainForge, with trees grown by Flora.

use bevy_math::{DVec3, Vec3};
use foreplay_flora::hornbeam::{HornbeamLod, HornbeamSurface, grow_hornbeam};
use foreplay_ir::flora_recipe::FloraRecipe;
use foreplay_polyamour::building_trim::soft_box;
use foreplay_terrain::landform::{MapConfig, MapPlace};
use foreplay_tessera_scatter::{ScatterLod, ScatterPrototype, ScatterVertex};
use std::collections::HashMap;

use crate::house::Scene;
use crate::land::{self, Land};
use crate::render::Res;

pub const PAVING: u32 = 11;
const LEAF: u32 = 17;
const BARK: u32 = 26;
const SEA: u32 = 46;

/// Level of the Golden Horn under the floor of the Süleymaniye.
const WATER: f64 = -46.0;

pub fn own(i: u32) -> f64 {
    let h = i.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    f64::from((h >> 22) ^ h) / f64::from(u32::MAX)
}
fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Bark and leaves of two trees about 11 m high.
fn trees(s: &mut Scene) -> Res<[[u32; 2]; 2]> {
    let mut out = [[0; 2]; 2];
    for (k, seed) in [4107u64, 58].into_iter().enumerate() {
        let tree = grow_hornbeam(&FloraRecipe { height_m: 11.5, crown_radius_m: 4.4, wind: [0.1, 0.0, 0.1], ..FloraRecipe::hornbeam(seed) })?;
        let wood = tree.mesh(HornbeamLod::Far);
        let mut map = HashMap::new();
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        for t in wood.indices.as_chunks::<3>().0 {
            if t.iter().any(|&i| wood.vertices[i as usize].surface == HornbeamSurface::Lamina) {
                continue;
            }
            for &i in t {
                indices.push(*map.entry(i).or_insert_with(|| {
                    let v = &wood.vertices[i as usize];
                    vertices.push(ScatterVertex { pos: v.position, normal: v.normal, uv: v.uv, aux: 0.0 });
                    vertices.len() as u32 - 1
                }));
            }
        }
        s.protos.push(ScatterPrototype { lods: vec![ScatterLod { vertices, indices, min_px: 0.0 }], material: BARK, two_sided: false });
        // fewer and larger leaves further away
        let lods = [(3u32, 2.2f32, 330.0f32), (9, 3.6, 120.0), (30, 6.0, 0.0)].map(|(every, grow, min_px)| {
            let (mut vertices, mut indices) = (Vec::new(), Vec::new());
            for (_, l) in tree.leaves.iter().enumerate().filter(|(i, _)| own(*i as u32 * 7 + 1) * f64::from(every) <= 1.0) {
                let across = l.axis.cross(l.normal).normalize_or(Vec3::X);
                let (len, w) = (l.length_m * grow, l.width_m * grow * 0.5);
                let ball = l.base - Vec3::Y * 6.5;
                let round = ball.normalize_or(Vec3::Y);
                let up = if l.normal.dot(round) < 0.0 { -l.normal } else { l.normal };
                let normal = (up * 0.6 + round * 0.7 + Vec3::Y * 0.15).normalize().to_array();
                let aux = (ball.length() / 4.6).clamp(0.35, 1.0);
                let b = vertices.len() as u32;
                for (p, u) in [(l.base, 0.5), (l.base + l.axis * len * 0.42 + across * w + up * len * 0.05, 1.0), (l.base + l.axis * len, 0.5), (l.base + l.axis * len * 0.42 - across * w + up * len * 0.05, 0.0)] {
                    vertices.push(ScatterVertex { pos: p.to_array(), normal, uv: [u, 0.0], aux });
                }
                indices.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
            }
            ScatterLod { vertices, indices, min_px }
        });
        s.protos.push(ScatterPrototype { lods: lods.into(), material: LEAF, two_sided: true });
        out[k] = [s.protos.len() as u32 - 2, s.protos.len() as u32 - 1];
    }
    Ok(out)
}

/// Plants trees where `keep` allows, `n` tries over a square of `half` metres.
fn wood(s: &mut Scene, land: &Land, half: f64, n: u32, keep: &dyn Fn(f64, f64, f64) -> bool) -> Res<()> {
    let kinds = trees(s)?;
    for i in 0..n {
        let (x, z) = ((own(i * 4) * 2.0 - 1.0) * half, (own(i * 4 + 1) * 2.0 - 1.0) * half);
        let y = land.at(x, z);
        if !keep(x, z, y) {
            continue;
        }
        let k = 0.75 + 0.6 * own(i * 4 + 2);
        for id in kinds[(i % 2) as usize] {
            s.put(id, DVec3::new(x, y - 0.1, z), own(i * 4 + 3) * 6.28, DVec3::new(k * 1.1, k, k * 1.1), 0.0);
        }
    }
    Ok(())
}

/// Slabs of a walk round a rectangle, `wide` metres, each a little out of level.
fn walk(s: &mut Scene, lo: [f64; 2], hi: [f64; 2], wide: f64, y: f64) {
    let unit = s.proto(&soft_box(DVec3::new(-0.5, -1.0, -0.5), DVec3::new(0.5, 0.0, 0.5), 0.012), PAVING);
    let (dx, dz) = (1.25, 0.85);
    let mut k = 9000;
    let (nx, nz) = (((hi[0] - lo[0] + 2.0 * wide) / dx) as i32, ((hi[1] - lo[1] + 2.0 * wide) / dz) as i32);
    for j in 0..nz {
        for i in 0..nx {
            let x = lo[0] - wide + dx * (f64::from(i) + 0.5 + 0.5 * f64::from(j % 2));
            let z = lo[1] - wide + dz * (f64::from(j) + 0.5);
            if x > lo[0] && x < hi[0] && z > lo[1] && z < hi[1] {
                continue;
            }
            k += 1;
            s.put(unit, DVec3::new(x, y + 0.012 * own(k), z), 0.0, DVec3::new(dx - 0.012, 1.0, dz - 0.012), 0.0);
        }
    }
}

/// The third hill of Istanbul over the Golden Horn, which lies towards -Z.
pub fn hill(s: &mut Scene) -> Res<()> {
    let config = MapConfig { seed: 1557, roads: 1, ..MapConfig::new(MapPlace::Highland) };
    let shape = |x: f64, z: f64| {
        let d = ((x.abs() - 62.0).max(0.0)).hypot((z - 25.0).abs() - 85.0f64.min((z - 25.0).abs()));
        let shore = smooth(-150.0, -520.0, z + 0.12 * x);
        let far = smooth(-1050.0, -1500.0, z + 0.2 * x) * (70.0 + 25.0 * (x * 0.004).sin());
        -1.5 - 9.0 * smooth(15.0, 160.0, d) - 58.0 * shore + far + 5.0 * smooth(40.0, 200.0, d) * ((x * 0.021).sin() * (z * 0.017 + 1.0).cos())
    };
    let l = land::grown(s, config, 3200.0, 1281, shape)?;
    let sea = s.protos.len() as u32;
    s.protos.push(ScatterPrototype { lods: vec![l.water.clone()], material: SEA, two_sided: false });
    s.put(sea, DVec3::Y * WATER, 0.0, DVec3::ONE, 0.0);
    walk(s, [-34.0, -36.0], [34.0, 82.0], 9.0, -1.35);
    wood(s, &l, 640.0, 4200, &|x, z, y| y > WATER + 2.0 && !(x.abs() < 50.0 && (-52.0..150.0).contains(&z)) && !(z > 60.0 && x < -20.0 && x > -130.0 && z < 190.0))
}

/// The plain of Isfahan round the Shah Mosque: gardens, dry ground and hills far off.
pub fn plain(s: &mut Scene) -> Res<()> {
    let config = MapConfig { seed: 1611, roads: 2, ..MapConfig::new(MapPlace::Highland) };
    let shape = |x: f64, z: f64| {
        let d = (x.abs() - 80.0).max(0.0).hypot(((z - 60.0).abs() - 110.0).max(0.0));
        let far = smooth(700.0, 1500.0, x.hypot(z - 50.0));
        -0.9 + smooth(20.0, 160.0, d) * 2.0 * (x * 0.013).sin() * (z * 0.011).cos() + far * (90.0 + 60.0 * (x * 0.0061 + 1.0).sin() * (z * 0.005).cos())
    };
    let l = land::grown(s, config, 3200.0, 1281, shape)?;
    walk(s, [-51.0, -18.0], [51.0, 108.5], 7.0, -0.55);
    // the square before the portal
    let unit = s.proto(&soft_box(DVec3::new(-0.5, -1.0, -0.5), DVec3::new(0.5, 0.0, 0.5), 0.012), PAVING);
    for i in 0..60i32 {
        for j in 0..60i32 {
            let (x, z) = (f64::from(i) * 1.5 - 30.0, 108.5 + 7.6 + f64::from(j) * 1.05);
            s.put(unit, DVec3::new(x + 0.75 * f64::from(j % 2), -0.05 - 0.012 * own((i * 61 + j) as u32), z), 0.0, DVec3::new(1.488, 1.0, 1.038), 0.0);
        }
    }
    wood(s, &l, 520.0, 3600, &|x, z, _| !(x.abs() < 64.0 && (-34.0..190.0).contains(&z)) && !(z > 90.0 && x < 40.0 && z < 240.0))
}
