//! Port of `src/scene/valley.js`: the inland gorge below the falls (river
//! flowing +Z), its headwall, sawtooth ridges and the incised upper channel.

use super::geometry::compute_vertex_normals;
use super::headwaters::{build_headwaters, channel, stream_section, Channel, Headwaters, LIP_BED, LIP_HALF_WIDTH, LIP_LEVEL, UPPER_REACH};
use super::js::{self, mix, smooth};
use crate::scene::js_math::sin;
use crate::scene::noise::{fbm, ridged, value_noise};

/// `riverCenter(z)`: the current shader uses the same centreline.
pub fn river_center(z: f64) -> f64 {
    let t = js::max(0.0, z - 20.0);
    6.0 * sin(t * 0.105) + 4.0 * sin(t * 0.053)
}

/// `riverHalfWidth(z)`.
pub fn river_half_width(z: f64) -> f64 {
    let pool = 15.8 + 1.3 * value_noise(z * 0.12, 2.0, 802);
    let run = 7.95 + 1.21 * sin(z * 0.173) + 0.82 * fbm(z * 0.23, 0.5, 3, 54);
    mix(pool, run, smooth(17.0, 30.0, z))
}

/// `ridge(a, b, span)`: smooth union without a seam in the saddle.
fn ridge(a: f64, b: f64, span: f64) -> f64 {
    let overlap = js::max(0.0, span - (a - b).abs());
    js::max(a, b) + overlap * overlap / (4.0 * span)
}

/// `headwall(x, z, raw, fold, tooth, floor)`.
fn headwall(x: f64, z: f64, raw: f64, fold: f64, tooth: f64, floor: f64) -> f64 {
    let shoulder = smooth(4.0, 10.6 + 1.5 * fold, raw);
    let wrap = smooth(10.0, 26.0, raw);
    let inlet = smooth(0.0, 16.0, -z);
    let buttress = ridged(x * 0.22, z * 0.08, 3, 286);
    let crest = 16.0 + shoulder * (12.4 + 12.0 * buttress + 2.2 * fold + 0.85 * tooth) + 6.5 * wrap + inlet * (1.1 + 1.35 * fold);
    let mut run = 0.52;
    if z > 0.0 && z < 1.0 && raw < LIP_HALF_WIDTH {
        let rib = value_noise(x * 1.11, 0.0, 208);
        let cut = value_noise(x * 2.13, 0.0, 998);
        run += (1.0 - smooth(LIP_HALF_WIDTH - 0.6, LIP_HALF_WIDTH, raw)) * (0.12 + 0.19 * rib + 0.16 * cut);
    }
    let mut chute = mix(crest - (16.0 - LIP_BED) * (1.0 - shoulder), floor, smooth(0.0, run, z));
    if z > 0.0 && z < 1.0 && raw > 1.6 && raw < 4.34 {
        let joint = value_noise(x * 1.47, 0.0, 103);
        let seam = value_noise(x * 2.04, 1.0, 37);
        let edge = smooth(1.6, 2.64, raw) * (1.0 - smooth(4.0, 4.34, raw));
        let high = 10.7 + 2.1 * joint + 0.83 * seam;
        let low = 4.8 + 1.9 * seam;
        let face = 0.36 + 0.13 * joint - 0.09 * seam;
        let foot = 0.78 + 0.10 * seam + 0.07 * joint;
        let mut rock = mix(LIP_BED, high, smooth(0.0, 0.17 + 0.05 * seam, z));
        rock = mix(rock, low, smooth(face - 0.08, face + 0.11, z));
        rock = mix(rock, floor, smooth(foot - 0.14, foot + 0.05, z));
        chute = mix(chute, rock, edge);
    }
    if raw <= 4.0 || z < -5.0 {
        return chute;
    }
    let fracture = x + 0.13 * z + 0.37 * fold + 0.09 * tooth;
    let pillar = fbm(fracture * 0.31, z * 0.084, 3, 302);
    let joint = 1.0 - smooth(0.01, 0.29, value_noise(fracture * 0.74, z * 0.17, 719).abs());
    let rib = 1.34 * pillar + 0.53 * fold + 0.19 * tooth - 0.74 * joint;
    let face = z - wrap * (8.2 + 1.6 * fold) - rib;
    let seam = value_noise(x * 0.18, z * 0.09, 358);
    let cant = 0.092 * x + 1.45 * fold;
    let chipped = 0.19 * tooth - 0.23 * joint;
    let upper = js::min(crest - 1.0, 16.8 + cant + 2.9 * seam + chipped);
    let lower = js::min(upper - 1.0, 6.35 + cant - 2.1 * seam + chipped);
    let upper_cut = smooth(-2.25 + 0.5 * seam, -1.05 - 0.21 * seam, face);
    let middle_cut = smooth(-0.38 - 0.52 * seam, 0.85 - 0.26 * seam, face + 0.33 * tooth);
    let foot = smooth(1.35 + 0.44 * seam, 2.57 + 0.37 * seam, face - 0.29 * fold);
    let mut cliff = mix(crest, upper, upper_cut);
    cliff = mix(cliff, lower, middle_cut);
    cliff = mix(cliff, floor, foot);
    let column = mix(crest, floor, smooth(-1.4, 2.5, face));
    cliff = mix(cliff, column, 0.85 * smooth(0.05, 0.59, seam - 0.38 * pillar));
    mix(chute, js::max(floor, cliff), smooth(4.0, 6.25, raw))
}

/// `valleySection(x, z, center, width, upper)`.
fn valley_section(x: f64, z: f64, center: f64, width: f64, upper: Option<&Channel>) -> f64 {
    let raw = x.abs();
    let u = x - center;
    let side = if u < 0.0 { -1.0 } else { 1.0 };
    let tooth = fbm(x * 0.83, z * 0.87, 2, 442);
    let fold = fbm(x * 0.16, z * 0.17, 3, 153);
    let pool = 1.0 - smooth(17.0, 31.0, z);
    let edge = u.abs() - width + 0.87 * value_noise(z * 0.39, side, 10) + 0.52 * tooth;
    let outward = js::max(0.0, edge);
    let plunge = 2.2 + 2.16 * (-0.019 * (x * x + (z - 3.0).powi(2))).exp();
    let bar = smooth(0.12, 0.78, -u / width * (0.105 * (z - 20.0)).sin());
    let riffle = 1.59 + 0.38 * (z * 0.39 + u * 0.26).sin() + 0.48 * fold - 0.77 * bar;
    let depth = mix(js::max(0.48, riffle), plunge, pool) + 0.16 * tooth;
    let mut floor = -depth * (1.0 - smooth(-width * 0.51, 0.0, edge));
    if edge > 0.0 {
        let across = z + side * x * 0.34 + fold * 1.3;
        let rib = ridged(across * 0.095, x * 0.034, 3, 733);
        let bank = smooth(0.0, 1.0, outward);
        let grade = 0.24 + 0.085 * pool + 0.16 * rib - 0.12 * bar;
        let apron = js::min(outward, 5.3) * grade;
        let cut = smooth(0.92, 3.4, outward + 1.18 * fold);
        let slope = smooth(4.8, 11.0, outward + 2.4 * fold);
        let wall = smooth(9.5, 29.0 - 5.0 * pool, outward + 5.0 * rib + 2.0 * fold);
        let gravel = 0.21 * tooth + 0.22 * fold + 0.11 * value_noise(x * 1.12, z * 1.43, 881);
        floor = js::max(0.085 * outward, apron + bank * (gravel + cut * (0.56 - 0.32 * bar)));
        floor += slope * (2.1 + 4.9 * rib + 0.14 * outward);
        floor += wall * (10.0 + pool * 13.0 + 19.0 * rib + 3.1 * fold + 1.25 * tooth);
    } else if z > 10.0 {
        return floor;
    }
    if z < 16.0 {
        floor = headwall(x, z, raw, fold, tooth, floor);
    }
    let range = js::max_of(&[raw - 26.0, -z, z - 132.0]);
    if range > 18.0 {
        let peaks = ridged(x * 0.014, z * 0.012, 4, 968);
        let basin = fbm(x * 0.006, z * 0.009, 3, 75);
        let far = smooth(57.0, 132.0, range);
        let height = 11.0 + 12.0 * basin + peaks * 36.0 + far * (34.0 + 23.0 * peaks);
        floor = mix(floor, ridge(floor, height, 7.0), smooth(18.0, 54.0, range));
    }
    if let Some(upper) = upper {
        let side = (x - upper.center).abs();
        let distance = side - upper.width;
        let wear = smooth(0.0, 2.4, -z);
        let bank = distance + wear * (0.34 * fold + 0.12 * tooth);
        let level = stream_section(-z, x, upper).level;
        let depth = 0.75 + wear * (0.14 * fold + 0.12 * tooth + 0.23 * (-z * 0.78).sin()) + 0.53 * smooth(64.0, 110.0, -z);
        let shelf = smooth(1.12, 3.22, (x - upper.center) * (if z < -10.0 { -1.0 } else { 1.0 }) + 0.22 * fold)
            * (1.0 - smooth(0.65, 2.05, js::min((z + 14.3 + 0.22 * x).abs(), (z + 6.5 - 0.31 * x).abs())));
        let rib = smooth(-1.08, 0.46, bank) * smooth(0.0, 0.44, x - upper.center) * (1.0 - smooth(0.52, 2.18, (z + 7.56).abs()));
        let apron = level - depth + smooth(-0.45, 1.18, bank) * (depth + 0.68 + 0.22 * fold) + rib * (1.64 + 0.35 * tooth) + shelf * (1.96 + 0.73 * tooth + 0.55 * fold);
        let wall = level + 1.3 + smooth(1.2, 13.0, bank) * (11.0 + 4.5 * fold + 1.4 * tooth);
        let valley = mix(apron, js::max(floor, wall), smooth(1.15, 6.9, bank));
        return mix(floor, valley, smooth(0.0, 0.16, -z) * (1.0 - smooth(13.0, 31.0, bank)));
    }
    floor
}

/// `valleyHeight(x, z)`.
pub fn valley_height(x: f64, z: f64) -> f64 {
    let upper = if z < 0.0 { Some(channel(-z)) } else { None };
    valley_section(x, z, river_center(z), river_half_width(z), upper.as_ref())
}

/// `axis(start, sections)`: grid lines with fixed lines on the sill and plunge face.
fn axis(mut start: f64, sections: &[(f64, usize)]) -> Vec<f32> {
    let mut points = vec![start];
    for &(end, steps) in sections {
        for i in 1..=steps {
            points.push(start + (end - start) * i as f64 / steps as f64);
        }
        start = end;
    }
    points.into_iter().map(|p| p as f32).collect()
}

/// `lower(points, value)`.
fn lower(points: &[f32], value: f64) -> usize {
    let (mut i, mut j) = (0usize, points.len() - 1);
    while j - i > 1 {
        let mid = (i + j) >> 1;
        if value < points[mid] as f64 {
            j = mid;
        } else {
            i = mid;
        }
    }
    i
}

/// `writeRow(indices, k, start, end, cols)`.
fn write_row(indices: &mut [u32], mut k: usize, start: usize, end: usize, cols: usize) -> usize {
    for a in start..end {
        let c = a + cols;
        for v in [a, c, a + 1, a + 1, c, c + 1] {
            indices[k] = v as u32;
            k += 1;
        }
    }
    k
}

/// A valley draw tile (`{ bounds, firstIndex, indexCount }`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValleyTile {
    pub bounds: [f64; 6],
    pub first_index: u32,
    pub index_count: u32,
}

/// `tileValley(east, north, positions, indices)`: rewrites `indices` in tile order.
fn tile_valley(east: &[f32], north: &[f32], positions: &[f32], indices: &mut [u32]) -> Vec<ValleyTile> {
    let (cols, rows) = (east.len(), north.len());
    let (tile_w, tile_h) = (17, 16);
    let mut tiles = Vec::new();
    let mut k = 0;
    let mut z = 0;
    while z < rows - 1 {
        let z1 = (z + tile_h).min(rows - 1);
        let mut x = 0;
        while x < cols - 1 {
            let x1 = (x + tile_w).min(cols - 1);
            let first = k;
            let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
            for j in z..=z1 {
                let start = j * cols + x;
                let end = j * cols + x1;
                if j < z1 {
                    k = write_row(indices, k, start, end, cols);
                }
                for a in start..=end {
                    let y = positions[a * 3 + 1] as f64;
                    min_y = js::min(min_y, y);
                    max_y = js::max(max_y, y);
                }
            }
            tiles.push(ValleyTile {
                bounds: [east[x] as f64, min_y, north[z] as f64, east[x1] as f64, max_y, north[z1] as f64],
                first_index: first as u32,
                index_count: (k - first) as u32,
            });
            x += tile_w;
        }
        z += tile_h;
    }
    tiles
}

/// `buildValley()` heightAt: samples the rendered triangles (same diagonal).
pub struct ValleyHeight {
    east: Vec<f32>,
    north: Vec<f32>,
    positions: Vec<f32>,
}

impl ValleyHeight {
    pub fn height_at(&self, x: f64, z: f64) -> f64 {
        let (east, north) = (&self.east, &self.north);
        let (cols, rows) = (east.len(), north.len());
        if x < east[0] as f64 || x > east[cols - 1] as f64 || z < north[0] as f64 || z > north[rows - 1] as f64 {
            return valley_height(x, z);
        }
        let i = lower(east, x);
        let j = lower(north, z);
        let u = (x - east[i] as f64) / (east[i + 1] as f64 - east[i] as f64);
        let v = (z - north[j] as f64) / (north[j + 1] as f64 - north[j] as f64);
        let p = (j * cols + i) * 3 + 1;
        let q = |k: usize| self.positions[k] as f64;
        let (a, b, c, d) = (q(p), q(p + 3), q(p + cols * 3), q(p + cols * 3 + 3));
        if u + v <= 1.0 {
            a * (1.0 - u - v) + b * u + c * v
        } else {
            d * (u + v - 1.0) + b * (1.0 - v) + c * (1.0 - u)
        }
    }
}

/// `buildValley()` result.
pub struct Valley {
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub colors: Vec<f32>,
    pub indices: Vec<u32>,
    pub height: ValleyHeight,
    pub tiles: Vec<ValleyTile>,
    pub headwaters: Headwaters,
}

/// `buildValley()`.
pub fn build_valley() -> Valley {
    let east = axis(-256.0, &[(-100.0, 8), (-38.0, 16), (-20.0, 18), (-4.0, 46), (4.0, 20), (20.0, 46), (38.0, 18), (100.0, 16), (256.0, 8)]);
    let north = axis(
        -UPPER_REACH,
        &[(-100.0, 26), (-56.0, 14), (-29.0, 18), (-12.0, 29), (-3.0, 24), (0.0, 18), (1.0, 10), (8.0, 40), (24.0, 32), (105.0, 135), (130.0, 16), (224.0, 18)],
    );
    let (cols, rows) = (east.len(), north.len());
    let mut positions = vec![0.0f32; cols * rows * 3];
    let mut colors = vec![0.0f32; positions.len()];
    let mut indices = vec![0u32; (cols - 1) * (rows - 1) * 6];
    let mut k = 0;
    for j in 0..rows {
        let z = north[j] as f64;
        let (center, width) = (river_center(z), river_half_width(z));
        let upper = if z < 0.0 { Some(channel(-z)) } else { None };
        for i in 0..cols {
            let x = east[i] as f64;
            let p = 3 * (j * cols + i);
            let h = valley_section(x, z, center, width, upper.as_ref());
            positions[p] = x as f32;
            positions[p + 1] = h as f32;
            positions[p + 2] = z as f32;
            if z <= 0.0 && (x - upper.map_or(0.0, |u| u.center)).abs() <= 8.0 {
                let water = match &upper {
                    Some(u) => stream_section(-z, x, u).level,
                    None => LIP_LEVEL,
                };
                colors[p + 2] = (1.0 - smooth(-0.12, 0.94, h - water)) as f32;
            } else if z > 0.0 && z < 1.0 && h > -0.6 && x.abs() < LIP_HALF_WIDTH + 1.0 {
                let edge = x.abs() + 0.22 * value_noise(x * 0.75, h * 0.33, 302);
                colors[p + 2] = ((1.0 - smooth(LIP_HALF_WIDTH - 0.4, LIP_HALF_WIDTH + 0.68, edge)) * smooth(-0.6, 0.5, h) * (1.0 - smooth(LIP_BED, LIP_LEVEL, h))) as f32;
            }
        }
        if j < rows - 1 {
            k = write_row(&mut indices, k, j * cols, (j + 1) * cols - 1, cols);
        }
    }
    let normals = compute_vertex_normals(&positions, &indices, false);
    let tiles = tile_valley(&east, &north, &positions, &mut indices);
    for i in (0..positions.len()).step_by(3) {
        let h = positions[i + 1] as f64;
        let foliage = smooth(0.43, 0.81, normals[i + 1] as f64) * smooth(0.54, 2.23, h);
        let bed = smooth(-1.43, -0.14, -h);
        colors[i] = mix(0.14 + 0.21 * bed, 0.052, foliage) as f32;
        colors[i + 1] = mix(0.127 + 0.19 * bed, 0.132, foliage) as f32;
    }
    let headwaters = build_headwaters(&north);
    Valley { height: ValleyHeight { east, north, positions: positions.clone() }, positions, normals, colors, indices, tiles, headwaters }
}
