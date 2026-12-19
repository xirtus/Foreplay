//! Small upstream helpers the prop builders import from modules that belong to
//! the terrain port (`terrainGeometry.js`, `headwaters.js`, `valley.js`).
//! Faithful copies, kept here so the props worker does not depend on the
//! terrain worker's files. The lead may replace these with the terrain
//! worker's versions when both land (they must stay numerically identical).
//!
//! Ported from Ultra Water (MIT, (c) 2026 Humpalumps).

use super::js_math::{hypot3, sin};
use super::noise::{fbm, value_noise};

/// `computeVertexNormals(positions, indices, terrain = false)`
/// (`src/scene/terrainGeometry.js`): area-weighted smooth normals, accumulated
/// in `f32` like the upstream `Float32Array`. `positions` is a `Float32Array`
/// for most callers but a plain JS array (`f64`) for the reef.
pub fn compute_vertex_normals<P: Copy + Into<f64>>(positions: &[P], indices: &[u32], terrain: bool) -> Vec<f32> {
    let positions: Vec<f64> = positions.iter().map(|&p| p.into()).collect();
    let n = positions.len() / 3;
    let mut normals = vec![0.0f32; n * 3];
    for t in indices.chunks_exact(3) {
        let (ia, ib, ic) = (t[0] as usize * 3, t[1] as usize * 3, t[2] as usize * 3);
        let (ax, ay, az) = (positions[ia], positions[ia + 1], positions[ia + 2]);
        let abx = positions[ib] - ax;
        let aby = positions[ib + 1] - ay;
        let abz = positions[ib + 2] - az;
        let acx = positions[ic] - ax;
        let acy = positions[ic + 1] - ay;
        let acz = positions[ic + 2] - az;
        let mut nx = aby * acz - abz * acy;
        let mut ny = abz * acx - abx * acz;
        let mut nz = abx * acy - aby * acx;
        if terrain
            && ax.abs() > 160.0
            && az > 55.0
            && ay.min(positions[ib + 1]).min(positions[ic + 1]) > 17.0
        {
            let slope = ny / (nx * nx + ny * ny + nz * nz).sqrt();
            nx *= slope;
            ny *= slope;
            nz *= slope;
        }
        for i in [ia, ib, ic] {
            normals[i] = (normals[i] as f64 + nx) as f32;
            normals[i + 1] = (normals[i + 1] as f64 + ny) as f32;
            normals[i + 2] = (normals[i + 2] as f64 + nz) as f32;
        }
    }
    for o in (0..n).map(|i| i * 3) {
        let len = hypot3(normals[o] as f64, normals[o + 1] as f64, normals[o + 2] as f64);
        if len > 1e-8 {
            let inv = 1.0 / len;
            for d in 0..3 {
                normals[o + d] = (normals[o + d] as f64 * inv) as f32;
            }
        } else {
            normals[o] = 0.0;
            normals[o + 1] = 1.0;
            normals[o + 2] = 0.0;
        }
    }
    normals
}

/// `UPPER_REACH` (`src/scene/headwaters.js`).
pub const UPPER_REACH: f64 = 224.0;
/// `LIP_LEVEL` (`src/scene/headwaters.js`).
pub const LIP_LEVEL: f64 = 16.25;
/// `LIP_HALF_WIDTH` (`src/scene/headwaters.js`).
pub const LIP_HALF_WIDTH: f64 = 4.0;
const STEPS: [[f64; 3]; 8] = [
    [4.8, 8.3, 3.7], [12.3, 15.6, 6.6], [23.0, 29.0, 2.5], [34.0, 40.0, 8.1],
    [61.0, 70.0, 7.2], [92.0, 107.0, 10.9], [133.0, 147.0, 8.6], [172.0, 186.0, 7.3],
];

fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let u = ((x - a) / (b - a)).clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Result of [`channel`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Channel {
    pub center: f64,
    pub level: f64,
    pub width: f64,
    pub grade: f64,
    pub foam: f64,
    pub speed: f64,
}

/// `channel(s)` (`src/scene/headwaters.js`): the upper river cross section
/// at distance `s` upstream of the lip.
pub fn channel(s: f64) -> Channel {
    let bend = smooth(0.0, 9.0, s);
    let center = bend
        * (1.32 * sin(s * 0.39 - 1.85)
            + 6.3 * sin(s * 0.096 - 1.14) * smooth(9.0, 32.0, s)
            + 9.8 * sin(s * 0.048 + 0.67) * smooth(27.0, 77.0, s));
    let mut level = LIP_LEVEL + 0.034 * s;
    let mut grade = 0.034;
    let mut foam = 0.09;
    for [foot, top, h] in STEPS {
        if s >= top {
            level += h;
            continue;
        }
        let t = ((s - foot) / (top - foot)).max(0.0);
        let drop = t * t * (3.0 - 2.0 * t);
        let slope = 6.0 * t * (1.0 - t) * h / (top - foot);
        grade += slope;
        level += h * drop;
        let toe = smooth(foot - 3.8, foot + 0.2, s) * (1.0 - smooth(0.08, 0.58, t));
        let white = smooth(0.0, 0.28, t) * (1.0 - smooth(0.44, 1.0, t));
        foam += 0.86 * toe + 0.54 * white * (1.0 - toe);
        break;
    }
    let width = LIP_HALF_WIDTH
        + smooth(0.0, 4.0, s) * (0.52 * sin(s * 0.61) + 0.59 * sin(s * 0.32) - 0.76 * smooth(0.3, 1.4, grade));
    Channel { center, level, width, grade, foam, speed: 2.0 + 4.6 * smooth(0.06, 1.55, grade) }
}

/// `riverCenter(z)` (`src/scene/valley.js`).
pub fn river_center(z: f64) -> f64 {
    let t = (z - 20.0).max(0.0);
    6.0 * sin(t * 0.105) + 4.0 * sin(t * 0.053)
}

/// `riverHalfWidth(z)` (`src/scene/valley.js`).
pub fn river_half_width(z: f64) -> f64 {
    let pool = 15.8 + 1.3 * value_noise(z * 0.12, 2.0, 802);
    let run = 7.95 + 1.21 * sin(z * 0.173) + 0.82 * fbm(z * 0.23, 0.5, 3, 54);
    let t = smooth(17.0, 30.0, z);
    pool + (run - pool) * t
}
