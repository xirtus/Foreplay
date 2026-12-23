// SPDX-License-Identifier: MPL-2.0
//! Where the forest's rocks lie: outcrops in clusters on slopes and ridges, loose boulders
//! everywhere, each half buried. Their shapes are quarried in [`crate::stones`].

use crate::rng::{Rng, vnoise};
use crate::world::Terrain;
use bevy_math::{Vec2, Vec3};

/// Shapes the rocks are made from.
pub const ARCHS: usize = 8;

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
