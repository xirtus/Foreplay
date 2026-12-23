// SPDX-License-Identifier: MPL-2.0
//! The Golden Gate strait grown by TerrainForge: steep headlands on the Marin side (-x), the
//! lower bluffs of the Presidio on the San Francisco side (+x), the strait between them with
//! the bay towards -z and the ocean towards +z. The bridge runs along x.
//!
//! The shape of the shores and hills is drawn here from the map of the strait (shore lines,
//! heights of the headlands and of the bluff by Fort Point, read off published maps); the rock
//! layers, gullies, trails, ledges and the colour of the ground come from
//! `foreplay_terrain::landform`.

use bevy_math::{DVec3, Vec2};
use foreplay_polyamour::suspension_bridge::SuspensionSpec;
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};
use foreplay_terrain::HeightField;
use foreplay_terrain::landform::{MapConfig, MapPlace};

use crate::house::Scene;

pub const GROUND: u32 = 30;
pub const WATER: u32 = 21;

fn hash(x: i64, y: i64) -> f64 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    f64::from(h & 0xff_ffff) / 16_777_215.0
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
fn fbm(x: f64, y: f64, octaves: u32) -> f64 {
    let (mut s, mut a, mut t, mut p) = (0.0, 0.5, 0.0, (x, y));
    for _ in 0..octaves {
        s += a * noise(p.0, p.1);
        t += a;
        a *= 0.5;
        p = (p.0 * 1.62 - p.1 * 1.21 + 7.3, p.0 * 1.21 + p.1 * 1.62 + 1.9);
    }
    s / t
}
fn ease(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Shore lines: the Marin shore is at x < marin(z), the city shore at x > city(z).
fn marin(z: f64) -> f64 {
    -655.0 - 0.00011 * z * z - 120.0 * ease(300.0, 2200.0, -z) + 70.0 * (fbm(z * 0.004, 3.0, 4) - 0.5)
}
fn city(z: f64) -> f64 {
    985.0 + 0.00008 * z * z + 160.0 * ease(500.0, 2500.0, -z) + 50.0 * (fbm(z * 0.005, 9.0, 4) - 0.5)
}

/// The smooth land before TerrainForge carves it.
fn shape(x: f64, z: f64, s: &SuspensionSpec) -> f64 {
    let (m, c) = (marin(z), city(z));
    let rough = fbm(x * 0.0025, z * 0.0025, 6) - 0.5;
    let fine = fbm(x * 0.012 + 40.0, z * 0.012, 4) - 0.5;
    let mut y = if x < m {
        // Marin: sea cliffs, then ridges up to 250 m
        let d = m - x;
        let ridge = 1.0 - (2.0 * fbm(x * 0.0011 + 3.0, z * 0.0016, 4) - 1.0).abs();
        45.0 * ease(0.0, 40.0, d) + 150.0 * ease(20.0, 650.0, d) + 110.0 * ridge * ease(200.0, 1400.0, d) + 60.0 * rough + 10.0 * fine
    } else if x > c {
        // the city: a bluff above Fort Point, the Presidio rising behind
        let d = x - c;
        22.0 * ease(0.0, 25.0, d) + 70.0 * ease(40.0, 1300.0, d) + 30.0 * rough * ease(0.0, 300.0, d) + 6.0 * fine
    } else {
        // the strait: deep in the middle, a shelf by each shore
        let d = (x - m).min(c - x);
        -1.5 - 14.0 * ease(0.0, 70.0, d) - 80.0 * ease(60.0, 600.0, d) + 10.0 * rough * ease(80.0, 300.0, d)
    };
    // the bridge comes off the land at the height of its roadway, in a cut at each end
    let end = s.half();
    let road = s.road_at(end) - 1.2;
    for side in [-1.0, 1.0] {
        let along = x * side - end;
        if along > -60.0 {
            // only ever cut down: where the land is lower the anchorage stands on it
            let cut = ease(55.0, 22.0, z.abs()) * ease(-60.0, 40.0, along);
            if y > road {
                y += (road - y) * cut;
            }
        }
    }
    y
}

pub struct Land {
    pub height: HeightField,
    /// The sea, a sheet for the clear layer.
    pub water: ScatterLod,
}

impl Land {
    pub fn at(&self, x: f64, z: f64) -> f64 {
        f64::from(self.height.sample_bilinear(Vec2::new(x as f32, z as f32)))
    }
}

/// Grows the strait and adds its ground to the scene; its water is in [`Land::water`].
pub fn strait(scene: &mut Scene, s: &SuspensionSpec, size: f32, cells: u32) -> Result<Land, Box<dyn std::error::Error>> {
    let mut config = MapConfig { seed: 1937, roads: 3, ..MapConfig::new(MapPlace::Highland) };
    config.paths.sea_m = Some(0.0);
    // keep trails off the piers, pylons and anchorages of the bridge
    let end = s.half() + s.anchor_back;
    for x in [-end, -s.half(), s.half(), end] {
        config.paths.obstacles.push([x as f32, 0.0, 70.0]);
    }
    // a trail out to the lookout above the north end
    config.paths.places.push([-1150.0, -330.0]);
    grown(scene, config, size, cells, |x, z| shape(x, z, s))
}

/// Grows land of the given shape with TerrainForge, centred on the origin, and adds it to the
/// scene in tiles. `cells` along a side.
pub fn grown(scene: &mut Scene, mut config: MapConfig, size: f32, cells: u32, shape: impl Fn(f64, f64) -> f64) -> Result<Land, Box<dyn std::error::Error>> {
    let half = size * 0.5;
    let cell = size / (cells - 1) as f32;
    let low = Vec2::new(-half, -half);
    let mut ground = HeightField::new(cells, cells, low, cell)?;
    for j in 0..cells {
        for i in 0..cells {
            let (x, z) = (f64::from(low.x + i as f32 * cell), f64::from(low.y + j as f32 * cell));
            ground.data[(j * cells + i) as usize] = shape(x, z) as f32;
        }
    }
    (config.size_m, config.cells, config.origin) = (size, cells, low);
    let t = std::time::Instant::now();
    let map = config.grow_on(&ground)?;
    println!("land: {cells} x {cells} cells over {size} m grown in {:.1} s", t.elapsed().as_secs_f32());
    let height = map.height_field().clone();
    // ground in tiles, each with a coarse level for far away
    let tile = 64u32;
    let albedo = &map.ground.albedo;
    let pos = |i: u32, j: u32| {
        let k = (j * cells + i) as usize;
        let y = height.data[k];
        [low.x + i as f32 * cell, y, low.y + j as f32 * cell]
    };
    let normal = |i: u32, j: u32| {
        let g = |a: u32, b: u32| height.data[(b.min(cells - 1) * cells + a.min(cells - 1)) as usize];
        let dx = g(i + 1, j) - g(i.saturating_sub(1), j);
        let dz = g(i, j + 1) - g(i, j.saturating_sub(1));
        let n = bevy_math::Vec3::new(-dx, 2.0 * cell, -dz).normalize();
        n.to_array()
    };
    let mesh = |i0: u32, j0: u32, step: u32| {
        let (i1, j1) = ((i0 + tile).min(cells - 1), (j0 + tile).min(cells - 1));
        let (nx, nz) = ((i1 - i0) / step + 1, (j1 - j0) / step + 1);
        let mut l = ScatterLod { min_px: 0.0, ..Default::default() };
        for b in 0..nz {
            for a in 0..nx {
                let (i, j) = ((i0 + a * step).min(i1), (j0 + b * step).min(j1));
                let c = albedo[(j * cells + i) as usize];
                l.vertices.push(ScatterVertex { pos: pos(i, j), normal: normal(i, j), uv: [c.x, c.y], aux: c.z });
            }
        }
        for b in 0..nz - 1 {
            for a in 0..nx - 1 {
                let q = [b * nx + a, b * nx + a + 1, (b + 1) * nx + a + 1, (b + 1) * nx + a];
                l.indices.extend([q[0], q[2], q[1], q[0], q[3], q[2]]);
            }
        }
        l
    };
    let mut j0 = 0;
    while j0 < cells - 1 {
        let mut i0 = 0;
        while i0 < cells - 1 {
            let mut fine = mesh(i0, j0, 1);
            fine.min_px = 700.0;
            let coarse = mesh(i0, j0, 4);
            // skip tiles wholly under deep water
            let top = fine.vertices.iter().map(|v| v.pos[1]).fold(f32::MIN, f32::max);
            if top > -1.0e4 {
                scene.protos.push(ScatterPrototype { lods: vec![fine, coarse], material: GROUND, two_sided: false });
                instance(scene, DVec3::ZERO, 0.0);
            }
            i0 += tile;
        }
        j0 += tile;
    }
    // the sea: one big sheet in tiles
    let mut l = ScatterLod::default();
    let n = 64u32;
    for b in 0..=n {
        for a in 0..=n {
            let (x, z) = (-half + size * a as f32 / n as f32, -half + size * b as f32 / n as f32);
            l.vertices.push(ScatterVertex { pos: [x, 0.0, z], normal: [0.0, 1.0, 0.0], uv: [x, z], aux: 0.0 });
        }
    }
    for b in 0..n {
        for a in 0..n {
            let w = n + 1;
            let q = [b * w + a, b * w + a + 1, (b + 1) * w + a + 1, (b + 1) * w + a];
            l.indices.extend([q[0], q[2], q[1], q[0], q[3], q[2]]);
        }
    }
    Ok(Land { height, water: l })
}

/// Adds the sea to the clear layer.
pub fn sea(clear: &mut Scene, land: &Land) {
    clear.protos.push(ScatterPrototype { lods: vec![land.water.clone()], material: WATER, two_sided: false });
    instance(clear, DVec3::ZERO, 1.0);
}

fn instance(s: &mut Scene, at: DVec3, a: f32) {
    let proto = (s.protos.len() - 1) as u32;
    s.instances.push(ScatterInstance {
        m: [[1.0, 0.0, 0.0, at.x as f32], [0.0, 1.0, 0.0, at.y as f32], [0.0, 0.0, 1.0, at.z as f32]],
        proto,
        seed: proto.wrapping_mul(2_654_435_761),
        a,
        sat: 0.0,
    });
}
