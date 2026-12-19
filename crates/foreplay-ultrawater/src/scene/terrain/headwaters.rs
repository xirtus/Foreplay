//! Port of `src/scene/headwaters.js`: the upper river above the falls. Distance
//! upstream `s` is positive; at `s = 0` the section is the sill the free-falling
//! sheets leave from.

use super::js::{self, smooth};
use crate::scene::js_math::sin;

pub const LIP_LEVEL: f64 = 16.25;
pub const LIP_BED: f64 = 15.5;
pub const LIP_HALF_WIDTH: f64 = 4.0;
pub const UPPER_REACH: f64 = 224.0;
/// Distances to the foot and rim of each bedrock step, then its rise.
const STEPS: [[f64; 3]; 8] = [
    [4.8, 8.3, 3.7], [12.3, 15.6, 6.6], [23.0, 29.0, 2.5], [34.0, 40.0, 8.1],
    [61.0, 70.0, 7.2], [92.0, 107.0, 10.9], [133.0, 147.0, 8.6], [172.0, 186.0, 7.3],
];

/// `channel(s)` result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Channel {
    pub center: f64,
    pub level: f64,
    pub width: f64,
    pub grade: f64,
    pub foam: f64,
    pub speed: f64,
}

/// `channel(s)`: centreline, water level, half width, grade, foam and speed.
pub fn channel(s: f64) -> Channel {
    let bend = smooth(0.0, 9.0, s);
    let center = bend
        * (1.32 * sin(s * 0.39 - 1.85)
            + 6.3 * sin(s * 0.096 - 1.14) * smooth(9.0, 32.0, s)
            + 9.8 * sin(s * 0.048 + 0.67) * smooth(27.0, 77.0, s));
    let mut level = LIP_LEVEL + 0.034 * s;
    let (mut grade, mut foam) = (0.034, 0.09);
    for [foot, top, h] in STEPS {
        if s >= top {
            level += h;
            continue;
        }
        let t = js::max(0.0, (s - foot) / (top - foot));
        let drop = t * t * (3.0 - 2.0 * t);
        let slope = 6.0 * t * (1.0 - t) * h / (top - foot);
        grade += slope;
        level += h * drop;
        let toe = smooth(foot - 3.8, foot + 0.2, s) * (1.0 - smooth(0.08, 0.58, t));
        let white = smooth(0.0, 0.28, t) * (1.0 - smooth(0.44, 1.0, t));
        foam += 0.86 * toe + 0.54 * white * (1.0 - toe);
        break;
    }
    let width = LIP_HALF_WIDTH + smooth(0.0, 4.0, s) * (0.52 * sin(s * 0.61) + 0.59 * sin(s * 0.32) - 0.76 * smooth(0.3, 1.4, grade));
    Channel { center, level, width, grade, foam, speed: 2.0 + 4.6 * smooth(0.06, 1.55, grade) }
}

/// `streamSection(s, x, c)`: each cascade cuts the strata at its own angle.
pub fn stream_section(s: f64, x: f64, c: &Channel) -> Channel {
    if !(0.7..=66.0).contains(&s) || (x - c.center).abs() > 13.0 {
        return *c;
    }
    let warp = 0.51 * (0.69 * x + 0.35 * s).sin() + 0.19 * (1.4 * x - 0.13 * s).sin() + 0.064 * (2.71 * x + 0.48 * s).sin();
    let bank = 1.0 - smooth(1.55, 4.2, (x - c.center).abs());
    let offset = bank * warp * smooth(0.7, 4.2, s) * (1.0 - smooth(45.0, 66.0, s));
    channel(s + offset)
}

/// `buildHeadwaters(north)` result: 8 floats per vertex (x, level, z, across,
/// travel, grade, cross slope, foam), u16 indices.
pub struct Headwaters {
    pub vertices: Vec<f32>,
    pub indices: Vec<u16>,
    pub columns: usize,
    pub rows: usize,
}

/// A seated stone for `splitHeadwaters` (`{ x, y, z, r, sy }`).
#[derive(Clone, Copy, Debug)]
pub struct Stone {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub r: f64,
    pub sy: f64,
}

/// `splitHeadwaters({ vertices, columns, rows }, rocks)`: bake each stone's
/// dividing streamline, slack pocket and aerated tongues into the flow.
pub fn split_headwaters(h: &mut Headwaters, rocks: &[Stone]) {
    let stride = 8 * (h.columns + 1);
    let v = &mut h.vertices;
    for &Stone { x, y, z, r, sy } in rocks {
        if z >= 0.0 {
            continue;
        }
        let c = channel(-z);
        let at = stream_section(-z, x, &c);
        if y + sy < at.level - 0.12 || (c.center - x).abs() > c.width + r + 0.5 {
            continue;
        }
        let radius = js::max(0.24, r * js::max(0.16, 1.0 - ((y - at.level) / sy).powi(2)).sqrt());
        for k in (0..h.rows * stride).step_by(stride) {
            let along = (v[k + 2] as f64 - z) / radius;
            if !(-1.9..=5.0).contains(&along) {
                continue;
            }
            let wake = smooth(-1.9, -0.26, along) * (1.0 - smooth(0.4, 5.0, along));
            for i in (k..k + stride).step_by(8) {
                let across = (v[i] as f64 - x) / radius;
                if across.abs() > 2.7 {
                    continue;
                }
                let split = wake * (-0.84 * across * across).exp();
                let flank = wake * (-4.0 * (across.abs() - 1.09).powi(2)).exp();
                v[i + 3] = (v[i + 3] as f64 - 0.19 * across * split) as f32;
                v[i + 7] = js::min(1.0, v[i + 7] as f64 * (1.0 - 0.79 * split) + 0.48 * flank) as f32;
            }
        }
    }
}

/// `buildHeadwaters(north)`: the river surface on the exact terrain rows upstream of the lip.
pub fn build_headwaters(north: &[f32]) -> Headwaters {
    let rows = north.iter().position(|&z| z == 0.0).unwrap_or(0);
    assert!(rows >= 1 && north[0] as f64 == -UPPER_REACH, "Missing upstream river section");
    let (columns, stride) = (88usize, 8usize);
    let mut vertices = vec![0.0f32; (rows + 1) * (columns + 1) * stride];
    let mut indices = vec![0u16; rows * columns * 6];
    let (mut n, mut k) = (0usize, 0usize);
    let (mut previous_margin, mut previous_skirt) = (0.0f64, 0.0f64);
    for j in 0..=rows {
        let z = north[j] as f64;
        let c = channel(-z);
        let margin = 1.65 * smooth(0.2, 2.6, -z);
        let skirt = if j == rows { 0.0 } else { js::max(0.0, 0.72 - margin) };
        let extent = c.width + margin + 0.92 * smooth(74.0, 100.0, -z);
        let margin_delta = previous_margin - margin;
        let skirt_delta = previous_skirt - skirt;
        previous_margin = margin;
        previous_skirt = skirt;
        for i in 0..=columns {
            let across = 2.0 * i as f64 / columns as f64 - 1.0;
            let edge = js::sign(across) * js::max(0.0, 1.0 - 0.5 * (i.min(columns - i)) as f64);
            let x = extent * across + skirt * edge;
            let local = stream_section(-z, c.center + x, &c);
            let travel = if j > 0 {
                let prev = n - (columns + 1) * stride;
                let padding_delta = margin_delta * across + skirt_delta * edge;
                vertices[prev + 4] as f64
                    + js::hypot3(z - vertices[prev + 2] as f64, vertices[prev + 1] as f64 - local.level, vertices[prev] as f64 - c.center - x - padding_delta) / local.speed
            } else {
                0.0
            };
            let vals = [c.center + x, local.level, z, x / c.width, travel, local.grade, 0.0, local.foam];
            for val in vals {
                vertices[n] = val as f32;
                n += 1;
            }
            if i == columns || j == rows {
                continue;
            }
            let v = j * (columns + 1) + i;
            let below = v + columns + 1;
            for idx in [v, below, v + 1, below, below + 1, v + 1] {
                indices[k] = idx as u16;
                k += 1;
            }
        }
    }
    for j in 0..=rows {
        for i in 0..=columns {
            let p = (j * (columns + 1) + i) * stride;
            let anchor = vertices[(rows * (columns + 1) + i) * stride + 4];
            vertices[p + 4] = (vertices[p + 4] as f64 - anchor as f64) as f32;
            let l = if i > 0 { p - stride } else { p };
            let r = if i < columns { p + stride } else { p };
            let near = if j < rows { p + (columns + 1) * stride } else { p };
            let far = if j > 0 { p - (columns + 1) * stride } else { p };
            let vv = |q: usize| vertices[q] as f64;
            let dx = (vv(r + 1) - vv(l + 1)) / (vv(r) - vv(l));
            let height_change = vv(near + 1) - vv(far + 1) - dx * (vv(near) - vv(far));
            vertices[p + 5] = (-height_change / (vv(near + 2) - vv(far + 2))) as f32;
            vertices[p + 6] = dx as f32;
        }
    }
    Headwaters { vertices, indices, columns, rows }
}
