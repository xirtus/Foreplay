// SPDX-License-Identifier: MPL-2.0
//! The land round the mosques, grown by TerrainForge, with trees grown by Flora.

use bevy_math::{DVec2, DVec3, Vec3};
use foreplay_flora::hornbeam::{HornbeamLod, HornbeamSurface, grow_hornbeam};
use foreplay_ir::flora_recipe::FloraRecipe;
use foreplay_polyamour::building_model::Stuff;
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
const SKY: u32 = 47;

/// Numbers used in `material.wgsl`.
pub fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Limestone | Stuff::Sandstone | Stuff::Travertine => 20,
        Stuff::Marble => 33,
        Stuff::Granite => 40,
        Stuff::Plaster | Stuff::Stucco => 35,
        Stuff::GlazedTile => 41,
        Stuff::Gilt => 42,
        Stuff::StainedGlass | Stuff::Glass => GLASS,
        Stuff::Cloth => 44,
        Stuff::Brick => 45,
        Stuff::Lead => 8,
        Stuff::Bronze => 9,
        Stuff::WroughtIron | Stuff::CastIron => 7,
        Stuff::Paving => PAVING,
        Stuff::Water => 22,
        Stuff::Timber => 32,
        _ => 13,
    }
}
pub const GLASS: u32 = 43;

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

/// A clear sky with small clouds on a great ball round everything.
fn sky(s: &mut Scene) {
    let (nu, nv) = (48u32, 24u32);
    let mut l = ScatterLod::default();
    for j in 0..=nv {
        for i in 0..=nu {
            let a = std::f32::consts::TAU * i as f32 / nu as f32;
            let b = -0.35 + (std::f32::consts::FRAC_PI_2 + 0.35) * j as f32 / nv as f32;
            let d = Vec3::new(b.cos() * a.sin(), b.sin(), b.cos() * a.cos());
            l.vertices.push(ScatterVertex { pos: (d * 4300.0).to_array(), normal: (-d).to_array(), uv: [0.0; 2], aux: 0.0 });
        }
    }
    let w = nu + 1;
    for k in (0..nv).flat_map(|j| (0..nu).map(move |i| j * w + i)) {
        l.indices.extend([k, k + 1, k + w + 1, k, k + w + 1, k + w]);
    }
    let id = s.protos.len() as u32;
    s.protos.push(ScatterPrototype { lods: vec![l], material: SKY, two_sided: true });
    s.put(id, DVec3::ZERO, 0.0, DVec3::ONE, 0.0);
}

/// The third hill of Istanbul over the Golden Horn, which lies towards -Z.
pub fn hill(s: &mut Scene) -> Res<()> {
    sky(s);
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
    sky(s);
    let config = MapConfig { seed: 1611, roads: 2, plants: 0.35, ..MapConfig::new(MapPlace::Highland) };
    let shape = |x: f64, z: f64| {
        let d = (x.abs() - 80.0).max(0.0).hypot(((z - 60.0).abs() - 110.0).max(0.0));
        let far = smooth(700.0, 1500.0, x.hypot(z - 50.0));
        -0.9 + smooth(20.0, 160.0, d) * 2.0 * (x * 0.013).sin() * (z * 0.011).cos() + far * (90.0 + 60.0 * (x * 0.0061 + 1.0).sin() * (z * 0.005).cos())
    };
    let first = s.protos.len();
    let mut l = land::grown(s, config, 3200.0, 1281, shape)?;
    settle(s, first, &mut l, &shape);
    walk(s, [-51.0, -18.0], [51.0, 108.5], 7.0, -0.55);
    // the square before the portal
    let unit = s.proto(&soft_box(DVec3::new(-0.5, -1.0, -0.5), DVec3::new(0.5, 0.0, 0.5), 0.012), PAVING);
    for i in 0..60i32 {
        for j in 0..60i32 {
            let (x, z) = (f64::from(i) * 1.5 - 30.0, 108.5 + 7.6 + f64::from(j) * 1.05);
            s.put(unit, DVec3::new(x + 0.75 * f64::from(j % 2), -0.05 - 0.012 * own((i * 61 + j) as u32), z), 0.0, DVec3::new(1.488, 1.0, 1.038), 0.0);
        }
    }
    let taken = |x: f64, z: f64| (x.abs() < 60.0 && (-28.0..118.0).contains(&z)) || (z > 112.0 && z < 330.0 && x > -45.0 && x < 90.0);
    town(s, &l, &taken);
    let gardens = |x: f64, z: f64| ((x * 0.021 + 2.0).sin() + (z * 0.017).sin()) > 0.75;
    wood(s, &l, 560.0, 3800, &|x, z, _| !taken(x, z) && (gardens(x, z) || x.hypot(z - 50.0) > 330.0))
}

/// Lays the carved land down to a gently rolling plain round the town, and dries its colours.
fn settle(s: &mut Scene, first: usize, land: &mut Land, shape: &dyn Fn(f64, f64) -> f64) {
    let share = |x: f64, z: f64| smooth(620.0, 380.0, x.hypot(z - 50.0));
    let low = |x: f64, z: f64| shape(x, z) + 0.25 * (x * 0.19).sin() * (z * 0.23 + 0.6).cos() * smooth(70.0, 110.0, x.abs().max((z - 50.0).abs()));
    let (cells, cell, from) = (land.height.width, f64::from(land.height.cell_size), land.height.bounds_min);
    for (i, y) in land.height.data.iter_mut().enumerate() {
        let (x, z) = (f64::from(from.x) + f64::from(i as u32 % cells) * cell, f64::from(from.y) + f64::from(i as u32 / cells) * cell);
        *y += (low(x, z) - f64::from(*y)) as f32 * share(x, z) as f32;
    }
    for v in s.protos[first..].iter_mut().flat_map(|p| &mut p.lods).flat_map(|l| &mut l.vertices) {
        let (x, z) = (f64::from(v.pos[0]), f64::from(v.pos[2]));
        let k = share(x, z) as f32;
        v.pos[1] += (low(x, z) as f32 - v.pos[1]) * k;
        let e = 1.0;
        let flat = Vec3::new((low(x - e, z) - low(x + e, z)) as f32, 2.0, (low(x, z - e) - low(x, z + e)) as f32).normalize();
        v.normal = Vec3::from(v.normal).lerp(flat, k).normalize().to_array();
        // dust and dry grass
        let c = [v.uv[0], v.uv[1], v.aux];
        let light = 0.3 * c[0] + 0.6 * c[1] + 0.1 * c[2];
        let dry = [1.30, 1.0, 0.66].map(|h: f32| h * (light * 0.8 + 0.035));
        let k = 0.65 + 0.25 * k;
        let c = [0, 1, 2].map(|i| c[i] + (dry[i] - c[i]) * k);
        (v.uv, v.aux) = ([c[0], c[1]], c[2]);
    }
}

/// Brick houses and vaulted shops of a bazaar: low blocks with a parapet and one or more low domes.
fn town(s: &mut Scene, land: &Land, taken: &dyn Fn(f64, f64) -> bool) {
    const BRICK: u32 = 45;
    let block = s.proto(&soft_box(DVec3::new(-0.5, -1.0, -0.5), DVec3::new(0.5, 0.0, 0.5), 0.02), BRICK);
    let dome: Vec<DVec2> = (0..=10).map(|i| {
        let a = std::f64::consts::FRAC_PI_2 * f64::from(i) / 10.0;
        DVec2::new(a.cos(), a.sin() * 0.62)
    }).collect();
    let dome = s.proto(&foreplay_polyamour::building_trim::lathe(&dome, DVec3::ZERO, 24), BRICK);
    let dark = s.proto(&soft_box(DVec3::new(-0.5, 0.0, -0.5), DVec3::new(0.5, 1.0, 0.5), 0.01), 13);
    let cell = 9.0;
    for i in -36..36i32 {
        for j in -32..42i32 {
            let k = (i * 131 + j) as u32;
            let (x, z) = (f64::from(i) * cell + 4.0, f64::from(j) * cell + 1.0);
            let lane = i.rem_euclid(5) == 0 || j.rem_euclid(6) == 0;
            let garden = ((x * 0.021 + 2.0).sin() + (z * 0.017).sin()) > 0.75;
            if lane || garden || x.hypot(z - 50.0) > 330.0 || taken(x, z) || taken(x + 5.0, z) || taken(x - 5.0, z) || taken(x, z + 5.0) || taken(x, z - 5.0) {
                continue;
            }
            let g = land.at(x, z);
            let h = 3.6 + 3.8 * own(k * 5 + 1).powi(2) + 0.8 * own(k * 5 + 2);
            // each house in a clay of its own
            let hue = 2.0 + own(k * 5 + 4) as f32;
            s.put(block, DVec3::new(x, g + h, z), 0.0, DVec3::new(cell - 0.02, h + 4.0, cell - 0.02), hue);
            for (dx, dz, w, d) in [(0.0, 0.5, cell, 0.3), (0.0, -0.5, cell, 0.3), (0.5, 0.0, 0.3, cell), (-0.5, 0.0, 0.3, cell)] {
                s.put(block, DVec3::new(x + dx * (cell - 0.3), g + h + 0.7, z + dz * (cell - 0.3)), 0.0, DVec3::new(w, 0.8, d), hue);
            }
            if own(k * 5 + 3) < 0.55 {
                s.put(dome, DVec3::new(x, g + h - 0.1, z), 0.0, DVec3::splat(3.5), hue);
            } else {
                // a yard sunk into the roof
                s.put(dark, DVec3::new(x, g + h - 0.02, z), 0.0, DVec3::new(3.4, 0.05, 2.8), 0.0);
            }
            for e in 0..3 {
                let t = (f64::from(e) - 1.0) * 2.7;
                for sx in [-1.0, 1.0] {
                    s.put(dark, DVec3::new(x + sx * 0.5 * cell, g + 1.2, z + t), 0.0, DVec3::new(0.06, 1.5, 0.9), 0.0);
                    s.put(dark, DVec3::new(x + t, g + 1.2, z + sx * 0.5 * cell), 0.0, DVec3::new(0.9, 1.5, 0.06), 0.0);
                }
            }
        }
    }
}
