// SPDX-License-Identifier: MPL-2.0
//! Weathered rock outcrops and boulders, from the engine's shared
//! [`foreplay_core::weathered_rock`] (the Threadline rock): jointed blocks
//! with tilted bedding, a mineral channel and a deposition channel (where
//! moss, litter and snow settle). A few unit archetypes are built once at two
//! detail levels; the world scatters scaled, rotated, half-buried instances
//! of them in clusters on slopes and ridges.

use crate::rng::{Rng, vnoise};
use crate::world::Terrain;
use bevy_math::{Vec2, Vec3};
use foreplay_core::weathered_rock::WeatheredRock;

/// Unit archetypes (radius 1, height 1).
pub const ARCHS: usize = 8;
/// Subdivisions of the near and far meshes (10·n² triangles each).
pub const HI_N: u32 = 24;
pub const LO_N: u32 = 6;
/// Vertices of one unindexed near / far mesh.
pub const HI_VERTS: u32 = HI_N * HI_N * 30;
pub const LO_VERTS: u32 = LO_N * LO_N * 30;

/// One rock in the world.
#[derive(Clone, Copy, Debug)]
pub struct Rock {
    /// Base datum (the archetype's y = 0) in world space.
    pub pos: Vec3,
    pub yaw: f32,
    pub radius: f32,
    pub height: f32,
    pub arch: u8,
}

/// GPU vertex: position + mineral, normal + deposition.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RockVertexGpu {
    pub pos_mineral: [f32; 4],
    pub normal_dep: [f32; 4],
}

fn unindexed(n: u32, seed: u64) -> Vec<RockVertexGpu> {
    let m = WeatheredRock { seed, radius: 1.0, height: 1.0, subdivisions: n as u8, pin_front: false }.build().expect("rock params are valid");
    m.indices
        .iter()
        .map(|&i| {
            let v = m.vertices[i as usize];
            RockVertexGpu { pos_mineral: v.position.extend(v.mineral).to_array(), normal_dep: v.normal.extend(v.deposition).to_array() }
        })
        .collect()
}

/// Every archetype, near mesh then far mesh, back to back.
#[must_use]
pub fn archetype_vertices(seed: u64) -> Vec<RockVertexGpu> {
    let parts: Vec<Vec<RockVertexGpu>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..ARCHS as u64)
            .map(|a| {
                s.spawn(move || {
                    let sd = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(a * 7919 + 17);
                    let mut v = unindexed(HI_N, sd);
                    v.extend(unindexed(LO_N, sd));
                    v
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("rock thread")).collect()
    });
    parts.concat()
}

/// Scatter rocks over the terrain: outcrops cluster on slopes and ridges,
/// loose boulders lie everywhere, sunk so they read as bedrock poking out.
#[must_use]
pub fn scatter(t: &Terrain, seed: u64) -> Vec<Rock> {
    let mut rng = Rng::new(seed ^ 0x0C0C_7A11);
    let s = seed as u32 ^ 0x5157;
    let cell = 9.0;
    let n = (t.size / cell) as i32;
    let half = t.size * 0.5;
    let mut out = Vec::new();
    for gz in 0..n {
        for gx in 0..n {
            let c = Vec2::new(gx as f32 * cell - half + rng.f() * cell, gz as f32 * cell - half + rng.f() * cell);
            let nrm = t.normal(c.x, c.y);
            let slope = 1.0 - nrm.y;
            // outcrop fields: patchy, favouring slopes and dry ground
            let field = vnoise(c.x / 120.0, c.y / 120.0, s) * 0.65 + vnoise(c.x / 37.0, c.y / 37.0, s ^ 9) * 0.35;
            let outcrop = ((field - 0.52) * 5.0 + slope * 4.0 - t.moisture(c.x, c.y) * 0.4).clamp(0.0, 1.0);
            let boulder = 0.09;
            let p = outcrop * 0.9 + boulder;
            if rng.f() > p {
                continue;
            }
            let big = rng.f() < outcrop * 0.7;
            let radius = if big { rng.range(1.6, 4.5) } else { rng.range(0.35, 1.3) };
            let height = radius * rng.range(0.45, 0.95) * if big { 0.9 + slope } else { 0.8 };
            // sit on the lowest ground under the footprint, sunk a little
            let mut low = f32::MAX;
            for k in 0..6 {
                let a = k as f32 * std::f32::consts::TAU / 6.0;
                low = low.min(t.height(c.x + a.cos() * radius * 0.8, c.y + a.sin() * radius * 0.8));
            }
            let sink = height * rng.range(0.05, 0.3);
            out.push(Rock { pos: Vec3::new(c.x, low - sink, c.y), yaw: rng.f() * std::f32::consts::TAU, radius, height, arch: rng.below(ARCHS) as u8 });
            // a cluster: a couple of broken-off neighbours around a big block
            if big {
                for _ in 0..rng.below(3) {
                    let a = rng.f() * std::f32::consts::TAU;
                    let d = radius * rng.range(0.9, 1.6);
                    let q = c + Vec2::new(a.cos(), a.sin()) * d;
                    let r = radius * rng.range(0.25, 0.55);
                    let h = r * rng.range(0.5, 0.9);
                    out.push(Rock { pos: Vec3::new(q.x, t.height(q.x, q.y) - h * 0.2, q.y), yaw: rng.f() * std::f32::consts::TAU, radius: r, height: h, arch: rng.below(ARCHS) as u8 });
                }
            }
        }
    }
    out
}

/// Rock instance for the GPU: position + yaw, (radius, height, arch + 256·lod, tint).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RockInstGpu {
    pub pos_yaw: [f32; 4],
    pub size: [f32; 4],
}

/// Rocks near `eye` for this frame: near ones get the fine mesh.
/// Returns (instances, how many of them are near).
#[must_use]
pub fn select(rocks: &[Rock], eye: Vec3, max: usize) -> (Vec<RockInstGpu>, u32) {
    let (mut near, mut far) = (Vec::new(), Vec::new());
    for (i, r) in rocks.iter().enumerate() {
        let d = r.pos.distance(eye) - r.radius;
        // bigger rocks stay longer
        let far_lim = 160.0 + r.radius * 70.0;
        if d > far_lim {
            continue;
        }
        let tint = ((i as u32).wrapping_mul(2_654_435_761) >> 8) as f32 / 16_777_216.0;
        let inst = |lod: u32| RockInstGpu { pos_yaw: r.pos.extend(r.yaw).to_array(), size: [r.radius, r.height, (u32::from(r.arch) + lod * 256) as f32, tint] };
        if d < 18.0 + r.radius * 6.0 {
            near.push((d, inst(0)));
        } else {
            far.push((d, inst(1)));
        }
    }
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    far.sort_by(|a, b| a.0.total_cmp(&b.0));
    near.truncate(max / 4);
    let nn = near.len() as u32;
    let mut out: Vec<RockInstGpu> = near.into_iter().map(|x| x.1).collect();
    out.extend(far.into_iter().map(|x| x.1).take(max - out.len()));
    (out, nn)
}
