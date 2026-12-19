//! The live build's `src/scene/shoal.js` (Ultra Water, MIT, (c) 2026
//! Humpalumps), as transformed by the web stages `reef-fish`, `fish-light`
//! and `reef-squid` (`scripts/island/*.mjs`, see `tools/live/transform.mjs`):
//! a finer fish with rayed fins and a seated cornea, reef species (blue
//! tangs, yellow snappers, butterflyfish) picked in the shader by lane, a
//! surging orbit, and one squid hovering over the reef.

// Faithful translation of the JS (constants, loops and NaN-sensitive comparisons).
#![allow(clippy::approx_constant, clippy::excessive_precision)]
use super::js_math::{cos, hypot3, sin};
use super::shoal::{FishMesh, School, COUNT};
use std::f64::consts::PI;

/// Live `SHOAL_WGSL` (adds `cmpSmp`, `sunShadowTex`, `floatShadowTex` at
/// bindings 4-6 and the reef species).
pub const SHOAL_WGSL: &str = include_str!("../../shaders/live/shoal.wgsl");
/// Live `SQUID_WGSL` (`squidVS` / `squidFS`, same bind group as the fish).
pub const SQUID_WGSL: &str = include_str!("../../shaders/live/squid.wgsl");

/// Live `buildFish()`: 18 stations of 16 sides, a lifted gill plate, rayed
/// fins (`rays(rows, tag, side)`) and a corneal dome on each side (tag -1).
pub fn build_fish() -> FishMesh {
    let mut verts: Vec<f64> = Vec::new();
    let mut indices: Vec<u16> = Vec::new();
    fn vertex(verts: &mut Vec<f64>, x: f64, y: f64, z: f64, nx: f64, ny: f64, nz: f64, fin: f64) -> u16 {
        let k = 1.0 / hypot3(nx, ny, nz);
        verts.extend([x, y, z, fin, nx * k, ny * k, nz * k]);
        (verts.len() / 7 - 1) as u16
    }
    let profile: [[f64; 4]; 18] = [
        [0.46, -0.014, 0.013, 0.014], [0.447, -0.012, 0.025, 0.026], [0.412, -0.003, 0.06, 0.041],
        [0.391, 0.001, 0.072, 0.047], [0.367, 0.003, 0.08, 0.052], [0.333, 0.005, 0.094, 0.057],
        [0.302, 0.006, 0.105, 0.061], [0.249, 0.008, 0.119, 0.067], [0.225, 0.008, 0.124, 0.073],
        [0.214, 0.008, 0.125, 0.066], [0.19, 0.009, 0.128, 0.07], [0.05, 0.006, 0.127, 0.065],
        [-0.086, 0.007, 0.103, 0.048], [-0.163, 0.005, 0.078, 0.035], [-0.21, 0.003, 0.058, 0.027],
        [-0.278, 0.001, 0.032, 0.019], [-0.312, 0.0, 0.022, 0.014], [-0.36, 0.0, 0.023, 0.009],
    ];
    let n: u16 = 16;
    for (j, &[x, y, h, w]) in profile.iter().enumerate() {
        let a = profile[j.saturating_sub(1)];
        let b = profile[(j + 1).min(profile.len() - 1)];
        for i in 0..n {
            let t = 2.0 * PI * i as f64 / n as f64;
            let c = cos(t);
            let s = sin(t);
            let ny = c / h;
            let nz = s / w;
            let nx = (ny * (b[1] - a[1] + c * (b[2] - a[2])) + nz * s * (b[3] - a[3])) / (a[0] - b[0]);
            let line = y + h * c + 0.004;
            let plate = 0f64.max(1.0 - (x - 0.219).abs() / 0.11);
            let lift = 4.34 * line * line * plate;
            let p = vertex(&mut verts, x + lift, y + h * c, w * s, nx, ny - nx * 8.68 * line * plate, nz, 0.0);
            if j != 0 {
                let q = j as u16 * n + (i + 1) % n;
                indices.extend([p - n, p, q, p - n, q, q - n]);
            }
        }
    }
    let end = (profile.len() as u16 - 1) * n;
    for i in 1..n - 1 {
        indices.extend([0, i, i + 1, end, end + i + 1, end + i]);
    }
    // `membranes(vertex, indices)` / `rays(rows, tag, side = 1)`.
    let rays = |verts: &mut Vec<f64>, indices: &mut Vec<u16>, rows: &[[f64; 6]], tag: f64, side: f64| {
        let mut rows: Vec<[f64; 6]> = rows.to_vec();
        if tag != 1.0 {
            let mut curved = vec![rows[0]];
            for i in 1..rows.len() {
                let p = if i >= 2 { rows[i - 2] } else { rows[i - 1] };
                let a = rows[i - 1];
                let b = rows[i];
                let q = if i + 1 < rows.len() { rows[i + 1] } else { b };
                curved.push(std::array::from_fn(|k| (9.0 * (a[k] + b[k]) - p[k] - q[k]) / 16.0));
                curved.push(b);
            }
            rows = curved;
        }
        let mut previous: Option<u16> = None;
        for &[x, y, z, a, b, c] in &rows {
            let splay = if z != 0.0 || c != 0.0 { 0.36 } else { 0.0 };
            let k = vertex(verts, x, y, z * side, splay, 0.13, side, tag);
            if tag != 1.0 {
                vertex(verts, (x + a) * 0.5, (y + b) * 0.5, side * ((z + c) * 0.5 + 0.004), splay + 0.04, -0.01, side, tag);
            }
            vertex(verts, a, b, c * side, splay - 0.09, -0.16, side, tag);
            if let Some(previous) = previous {
                for j in 0..k - previous - 1 {
                    let u = previous + j;
                    let v = k + j;
                    indices.extend([u, v, u + 1, u + 1, v, v + 1]);
                }
            }
            previous = Some(k);
        }
    };
    rays(&mut verts, &mut indices, &[
        [0.206, 0.102, 0.0, 0.168, 0.139, 0.0], [0.143, 0.114, 0.0, 0.082, 0.194, 0.0], [0.085, 0.118, 0.0, 0.042, 0.182, 0.0],
        [0.028, 0.115, 0.0, -0.004, 0.157, 0.0], [-0.013, 0.111, 0.0, -0.044, 0.148, 0.0], [-0.048, 0.095, 0.0, -0.087, 0.165, 0.0],
        [-0.089, 0.085, 0.0, -0.165, 0.143, 0.0], [-0.145, 0.064, 0.0, -0.244, 0.107, 0.0], [-0.208, 0.043, 0.0, -0.276, 0.068, 0.0],
        [-0.243, 0.026, 0.0, -0.284, 0.041, 0.0],
    ], 0.54, 1.0);
    rays(&mut verts, &mut indices, &[
        [-0.01, -0.096, 0.0, -0.048, -0.124, 0.0], [-0.053, -0.087, 0.0, -0.122, -0.142, 0.0], [-0.117, -0.069, 0.0, -0.194, -0.117, 0.0],
        [-0.172, -0.051, 0.0, -0.251, -0.082, 0.0], [-0.242, -0.022, 0.0, -0.281, -0.047, 0.0],
    ], 0.65, 1.0);
    for s in [-1.0f64, 1.0] {
        rays(&mut verts, &mut indices, &[
            [-0.346, 0.0, 0.0, -0.433, 0.0, 0.0], [-0.346, 0.005 * s, 0.0, -0.443, 0.022 * s, 0.0],
            [-0.346, 0.009 * s, 0.0, -0.467, 0.055 * s, 0.0], [-0.346, 0.013 * s, 0.0, -0.505, 0.105 * s, 0.0],
            [-0.346, 0.016 * s, 0.0, -0.54, 0.158 * s, 0.0], [-0.346, 0.019 * s, 0.0, -0.5, 0.148 * s, 0.0],
            [-0.346, 0.022 * s, 0.0, -0.419, 0.112 * s, 0.0],
        ], 1.0, s);
        rays(&mut verts, &mut indices, &[
            [0.205, 0.017, 0.063, 0.028, -0.006, 0.122], [0.209, 0.009, 0.064, -0.006, -0.038, 0.146],
            [0.212, 0.0, 0.064, -0.002, -0.054, 0.143], [0.216, -0.014, 0.064, 0.072, -0.063, 0.122],
            [0.217, -0.029, 0.061, 0.141, -0.056, 0.087],
        ], 0.4, s);
        rays(&mut verts, &mut indices, &[
            [0.093, -0.099, 0.024, -0.014, -0.125, 0.064], [0.116, -0.1, 0.025, -0.026, -0.142, 0.058],
            [0.14, -0.1, 0.028, 0.031, -0.147, 0.042], [0.156, -0.1, 0.029, 0.087, -0.132, 0.035],
        ], 0.72, s);
        // The cornea seats into the cheek (tag -1).
        let centre = vertex(&mut verts, 0.339, 0.028, s * 0.068, 0.18, 0.16, s, -1.0);
        let ring: u16 = 12;
        for j in 1..=3u16 {
            for i in 0..ring {
                let a = i as f64 * 2.0 * PI / ring as f64;
                let r = j as f64 / 3.0;
                let x = r * cos(a);
                let y = r * sin(a);
                let z = 0.068 - 0.02 * r * r - 0.0058 * x - 0.005 * y;
                let k = vertex(&mut verts, 0.339 + 0.034 * x, 0.028 + 0.034 * y, s * z, 0.18 + 1.15 * x, 0.16 + 1.15 * y, s, -1.0);
                let q = if i == ring - 1 { k + 1 - ring } else { k + 1 };
                if j == 1 {
                    indices.extend([centre, k, q]);
                } else {
                    indices.extend([k - ring, k, q, q, q - ring, k - ring]);
                }
            }
        }
    }
    FishMesh { vertices: verts.iter().map(|&v| v as f32).collect(), indices }
}

#[derive(Clone, Copy)]
struct Member {
    spread: f64,
    lift: f64,
    length: f64,
    reef_length: f64,
    cadence: f64,
}

fn members() -> [Member; COUNT] {
    std::array::from_fn(|i| {
        let f = i as f64;
        Member {
            spread: 0.024 * sin(f * 5.26),
            lift: 0.214 * sin(f * 2.39996 * 1.12),
            length: 0.312 + 0.056 * cos(f * 5.06),
            reef_length: if i == 8 || i == 10 { 0.231 + 0.018 * cos(f) } else { 0.306 + 0.048 * cos(f * 5.06) },
            cadence: 14.1 + 2.96 * sin(f * 3.28),
        }
    })
}

/// Live `sampleShoal(school, time, data, encodeLivery = false)`: a common
/// surge, wider lanes and separate reef body lengths.
pub fn sample_shoal(school: &School, time: f64, data: &mut [f32], encode_livery: bool) -> usize {
    let members = members();
    let angle = (time - school.phase) * school.rate;
    let sign = if encode_livery && school.reef { -1.0 } else { 1.0 };
    for (i, fish) in members.iter().enumerate() {
        let fi = i as f64;
        let u = fi * 2.39996;
        let lane = (i % 3) as f64 - 1.0;
        let drift = time * 1.22 + u;
        let surge = time * 0.93 - 0.12 * fi;
        let theta = angle + 0.056 * sin(surge) + (fi - 7.0) * 0.168 + 0.025 * sin(u + time * 0.71) + fish.spread;
        let a = theta - 0.142 * sin(2.0 * theta);
        let rate = (school.rate + 0.05208 * cos(surge) + 0.01775 * cos(u + time * 0.71)) * (1.0 - 0.284 * cos(2.0 * theta));
        let sr = sin(drift);
        let cr = cos(drift);
        let sa = sin(a);
        let ca = cos(a);
        let r = school.radius + 0.535 * lane + 0.043 * sr;
        let d = 1.27 + 0.535 * lane + 0.043 * sr;
        let x = school.x + r * sa;
        let z = school.z + d * ca;
        let depth = 0f64.max(z - 245.62);
        let dive = school.dive * depth * depth * 0.52;
        let bob = 1.53 * time + fi * 4.97;
        let y = school.y + fish.lift + 0.12 * cos(bob) - dive;
        let vx = rate * r * ca + 0.043 * 1.22 * cr * sa;
        let vz = -rate * d * sa + 0.043 * 1.22 * cr * ca;
        let off = i * 8;
        data[off] = x as f32;
        data[off + 1] = y as f32;
        data[off + 2] = z as f32;
        data[off + 3] = (sign * if school.reef { fish.reef_length } else { fish.length }) as f32;
        data[off + 4] = vx as f32;
        data[off + 5] = (-0.1836 * sin(bob) - 1.04 * school.dive * depth * vz) as f32;
        data[off + 6] = vz as f32;
        data[off + 7] = (u + time * fish.cadence + 1.15 * sr + 2.2 * sin(2.0 * a)) as f32;
    }
    COUNT
}

/// `buildSquid()` result: 10 floats per vertex (`x, y, z, kind, nx, ny, nz,
/// flex, u, v`) and 16-bit indices.
pub type SquidMesh = FishMesh;

/// `buildSquid()`: mantle, head, funnel, eyes, eight arms, two clubbed
/// tentacles and the two fin webs.
pub fn build_squid() -> SquidMesh {
    let mut verts: Vec<f64> = Vec::new();
    let mut ix: Vec<u16> = Vec::new();
    let tau = PI * 2.0;
    #[allow(clippy::too_many_arguments)]
    fn point(verts: &mut Vec<f64>, x: f64, y: f64, z: f64, kind: f64, nx: f64, ny: f64, nz: f64, flex: f64, u: f64, v: f64) -> u16 {
        let s = 1.0 / hypot3(nx, ny, nz);
        verts.extend([x, y, z, kind, nx * s, ny * s, nz * s, flex, u, v]);
        (verts.len() / 10 - 1) as u16
    }
    fn join(ix: &mut Vec<u16>, i: u16, row: u16) {
        ix.extend([i - row - 1, i - row, i, i - row - 1, i, i - 1]);
    }
    // `sweep(kind, stations, n, axis = 0)`: stations are `[x, y, z, h, w, flex = 0]`.
    let sweep = |verts: &mut Vec<f64>, ix: &mut Vec<u16>, kind: usize, stations: &[[f64; 6]], n: u16, axis: f64| {
        let scale = [0.031, 0.022, 0.015, 0.005, 0.002, 0.005][kind];
        for j in 0..stations.len() {
            let [x, y, z, h, w, flex] = stations[j];
            let a = stations[j.saturating_sub(1)];
            let b = stations[(j + 1).min(stations.len() - 1)];
            for i in 0..=n {
                let angle = tau * (i as f64 / n as f64 - 0.5);
                let c = cos(angle + axis);
                let s = sin(angle + axis);
                let ny = c / h;
                let nz = s / w;
                let nx = -(ny * (b[1] - a[1] + c * (b[3] - a[3])) + nz * (b[2] - a[2] + s * (b[4] - a[4]))) / (b[0] - a[0]);
                let p = point(verts, x, y + h * c, z + w * s, kind as f64, nx, ny, nz, flex, x, angle * scale);
                if i != 0 && j != 0 {
                    join(ix, p, n + 1);
                }
            }
        }
        for end in [0, stations.len() - 1] {
            let k = (verts.len() / 10 - (stations.len() - end) * (n as usize + 1)) as u16;
            for i in 1..n.saturating_sub(1) {
                ix.extend([k, k + i, k + i + 1]);
            }
        }
    };
    let st = |v: &[f64]| -> [f64; 6] { [v[0], v[1], v[2], v[3], v[4], if v.len() > 5 { v[5] } else { 0.0 }] };
    let mut mantle = Vec::new();
    for i in 0..=40 {
        let t = i as f64 / 40.0;
        let x = -0.196 + 0.196 * t * t;
        let r = 0.0328 * (0.00008 + 1.0 - libm::pow(1.0 - t * t, 1.57)).sqrt() * (1.0 - 0.095 * libm::pow(t, 10.0));
        mantle.push([x, 0.003 + 0.009 * (1.0 - t * t), 0.0, r * 0.925, r, 0.0]);
    }
    for v in [[0.001, 0.003, 0.0, 0.0278, 0.0301], [0.002, 0.002, 0.0, 0.027, 0.0298], [0.003, 0.001, 0.0, 0.025, 0.028], [0.0035, 0.0, 0.0, 0.018, 0.02]] {
        mantle.push(st(&v));
    }
    sweep(&mut verts, &mut ix, 0, &mantle, 44, 0.0);
    let head: Vec<[f64; 6]> = [
        [-0.016, 0.0, 0.0, 0.018, 0.021], [0.005, 0.0, 0.0, 0.022, 0.025], [0.015, 0.0, 0.0, 0.024, 0.029],
        [0.026, 0.0006, 0.0, 0.024, 0.03], [0.037, 0.0, 0.0, 0.022, 0.028], [0.047, -0.001, 0.0, 0.019, 0.022],
        [0.055, -0.002, 0.0, 0.017, 0.017], [0.067, -0.002, 0.0, 0.011, 0.012], [0.076, -0.002, 0.0, 0.001, 0.001],
    ].iter().map(|v| st(v)).collect();
    sweep(&mut verts, &mut ix, 1, &head, 32, 0.0);
    let funnel: Vec<[f64; 6]> = [
        [-0.006, -0.019, 0.0, 0.005, 0.008], [0.008, -0.021, 0.0, 0.008, 0.009], [0.021, -0.024, 0.0, 0.005, 0.0055],
        [0.028, -0.026, 0.0, 0.004, 0.0042], [0.029, -0.026, 0.0, 0.003, 0.0033],
    ].iter().map(|v| st(v)).collect();
    sweep(&mut verts, &mut ix, 5, &funnel, 16, 0.0);
    for side in [-1.0f64, 1.0] {
        let mut eye = Vec::new();
        for i in 0..=22 {
            let t = (i as f64 + 0.025) / 22.05 * PI;
            eye.push([0.028 - 0.0157 * cos(t), 0.0023, side * 0.022, 0.0142 * sin(t), 0.0122 * sin(t), 0.0]);
        }
        sweep(&mut verts, &mut ix, 2, &eye, 36, 0.0);
    }
    for j in 0..10 {
        let jf = j as f64;
        let club = j >= 8;
        let theta = if club { if j == 8 { 2.1 } else { -2.1 } } else { tau * (jf + 0.5) / 8.0 };
        let c = cos(theta);
        let s = sin(theta);
        let len = if club { 0.124 } else { 0.099 + 0.018 * cos(2.0 * theta + 0.6) + 0.012 * sin(7.0 * jf) };
        let mut arm = Vec::new();
        for i in 0..=24 {
            let t = i as f64 / 24.0;
            let spread = (if club { 0.009 } else { 0.014 }) * (1.0 - 0.85 * t * t) + 0.0048 * sin(5.6 * t + jf * 1.3) * t;
            let hook = libm::pow(t, 4.0);
            let y = -0.001 + c * spread - 0.009 * t * t + hook * (0.006 + 0.014 * sin(jf * 2.4));
            let z = s * spread + 0.005 * t * sin(4.0 * t + jf) + hook * 0.009 * s;
            let r = if club { 0.0021 + 0.0027 * libm::exp(-libm::pow(t - 0.875, 2.0) / 0.004) } else { 0.0068 * (1.0 - 0.81 * t) };
            let tip = 1.0 - 0.89 * libm::pow(t, 18.0);
            arm.push([0.036 + len * t, y, z, r * tip, 0.93 * r * tip, t]);
        }
        sweep(&mut verts, &mut ix, if club { 4 } else { 3 }, &arm, 12, theta);
    }
    for side in [-1.0f64, 1.0] {
        for j in 0..=54 {
            let t = j as f64 / 54.0;
            let q = 0.006 + 0.932 * t;
            let root = 0.0328 * (1.0 - libm::pow(1.0 - q, 1.57)).sqrt() * (1.0 - 0.095 * libm::pow(q, 5.0));
            let span = (0.0006 + 0.048 * (4.0 * t * (1.0 - t)).sqrt()) * (1.16 - 0.54 * t);
            for i in 0..=10 {
                let a = i as f64 / 10.0;
                let x = -0.196 + 0.196 * q - 0.021 * a * (1.0 - t) * t.sqrt();
                let y = 0.003 + 0.009 * (1.0 - q) + 0.005 * a * (1.0 - a);
                let z = side * (root * 0.92 + span * a);
                let p = point(&mut verts, x, y, z, 6.0, 0.0, 1.0, 0.0, a, x, z);
                if i != 0 && j != 0 {
                    join(&mut ix, p, 11);
                }
            }
        }
    }
    FishMesh { vertices: verts.iter().map(|&v| v as f32).collect(), indices: ix }
}

/// `squidPose(time, out)`: position, jet pulse, velocity and time.
pub fn squid_pose(time: f64) -> [f32; 8] {
    let t = time - 1.65;
    let phase = 0.86 * t;
    let a = 0.214 * t - 0.169 * sin(phase) + 0.012 * sin(2.0 * phase);
    let s = sin(a);
    let c = cos(a);
    let jet = libm::pow(1.0 - cos(phase), 4.0) / 16.0;
    [
        (-1.11 + 0.54 * s) as f32,
        (-2.18 + 0.032 * sin(0.94 * t) + 0.009 * sin(2.7 * t)) as f32,
        (242.7 + 0.38 * c) as f32,
        jet as f32,
        (0.54 * c) as f32,
        (0.032 * cos(0.94 * t)) as f32,
        (-0.38 * s + 0.04 * sin(0.83 * t + 0.82)) as f32,
        time as f32,
    ]
}
