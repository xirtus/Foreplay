// SPDX-License-Identifier: MPL-2.0
//! The desert round the pyramids, grown by TerrainForge (after `golden_gate/land.rs`). The land
//! keeps the shape it is given; the rock layers, gullies and trails move it a few metres at most.

use bevy_math::{DVec3, Vec2};
use foreplay_terrain::HeightField;
use foreplay_terrain::landform::MapConfig;
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};

use crate::house::Scene;

const GROUND: u32 = 30;

pub struct Land {
    pub height: HeightField,
}

impl Land {
    pub fn at(&self, x: f64, z: f64) -> f64 {
        f64::from(self.height.sample_bilinear(Vec2::new(x as f32, z as f32)))
    }
}

/// Grows land of the given shape with TerrainForge, centred on the origin, and adds it to the
/// scene in tiles. `cells` along a side. `settle` has the last word on every height.
pub fn grown(scene: &mut Scene, mut config: MapConfig, size: f32, cells: u32, shape: impl Fn(f64, f64) -> f64, settle: impl Fn(f64, f64, f64) -> f64) -> Result<Land, Box<dyn std::error::Error>> {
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
    let mut height = map.height_field().clone();
    for j in 0..cells {
        for i in 0..cells {
            let k = (j * cells + i) as usize;
            let (x, z) = (f64::from(low.x + i as f32 * cell), f64::from(low.y + j as f32 * cell));
            height.data[k] = settle(x, z, f64::from(height.data[k])) as f32;
        }
    }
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
    Ok(Land { height })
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
