//! Port of the live build's gulls (Ultra Water, MIT, (c) 2026 Humpalumps):
//! `scripts/island/gulls.mjs` (`gullMesh`, `createGulls`), `gull-body.mjs`
//! (`buildGullBody`), `gull-wing.mjs` (`buildGullWings`) and `gull-flight.mjs`
//! (`writeGulls`). The web build injects them into `main.js` (stage `gulls`
//! of `scripts/island-web.mjs`); they are not in `src/`.
//!
//! One shared double-sided mesh quantised to 16 bits (20-byte vertices), nine
//! birds instanced per draw, separate uniform frames for the main view and the
//! mirror. `shaders/gull.wgsl` is `gullShader(LIT_WATER_WGSL, gullWingWGSL,
//! gullLightWGSL, gullCount)`.

// Faithful translation of the JS (constants, loops and NaN-sensitive comparisons).
#![allow(clippy::needless_range_loop)]
use super::js_math::{acos, atan, cos, hypot, hypot2, pow, round, sin, Lcg};
use crate::engine::frustum::aabb_in_frustum;
use crate::engine::samplers::Samplers;
use std::collections::HashMap;
use std::f64::consts::PI;

/// The composed gull shader (exact upstream text).
pub const GULL_WGSL: &str = include_str!("../../shaders/gull.wgsl");

const TAU: f64 = 2.0 * PI;
/// Bytes per vertex: `sint16x4` position+material, `snorm16x4` normal+seed, `unorm16x2` uv.
pub const STRIDE: usize = 20;
/// Floats per bird record.
pub const INSTANCE_FLOATS: usize = 16;
/// Floats before the bird records: `vp` (16) and `eyeTime` (4).
pub const HEADER: usize = 20;
const BUDGET: usize = (0.60 * 1024.0 * 1024.0) as usize;

fn clamp01(v: f64) -> f64 {
    0f64.max(1f64.min(v))
}

// ---------------------------------------------------------------- gullMesh

/// `gullMesh(buildBody, buildWings)` result.
#[derive(Clone, Debug, PartialEq)]
pub struct GullMesh {
    /// `count * 20` bytes.
    pub vertices: Vec<u8>,
    /// 16-bit corners, padded to an even count.
    pub corners: Vec<u16>,
    /// Real index count (`indices`).
    pub indices: u32,
}

/// The `vertex` / `triangle` sink handed to the builders.
pub struct MeshSink {
    raw: Vec<u8>,
    corners: Vec<u16>,
    count: usize,
}

impl MeshSink {
    fn new() -> Self {
        MeshSink { raw: vec![0; BUDGET & !3], corners: Vec::new(), count: 0 }
    }
    /// `vertex(x, y, z, nx, ny, nz, material, u, v, seed)`.
    #[allow(clippy::too_many_arguments)]
    pub fn vertex(&mut self, x: f64, y: f64, z: f64, nx: f64, ny: f64, nz: f64, material: u32, u: f64, v: f64, seed: f64) -> u16 {
        let finite = (x + y + z + nx + ny + nz + material as f64 + u + v + seed).is_finite();
        if !finite || x.abs().max(y.abs()).max(z.abs()) > 1.0 || material > 255 || (self.count + 1) * STRIDE > self.raw.len() {
            panic!("Invalid gull vertex {}", self.count);
        }
        let quant = |v: f64| 32767f64.min((-32767f64).max(round(v * 32767.0))) as i16;
        let unit = |v: f64| 65535f64.min(0f64.max(round(v * 65535.0))) as u16;
        let o = self.count * STRIDE;
        let words: [u16; 10] = [
            quant(x) as u16, quant(y) as u16, quant(z) as u16, material as u16,
            quant(nx) as u16, quant(ny) as u16, quant(nz) as u16, quant(seed) as u16,
            unit(u), unit(v),
        ];
        for (k, w) in words.iter().enumerate() {
            self.raw[o + 2 * k..o + 2 * k + 2].copy_from_slice(&w.to_le_bytes());
        }
        self.count += 1;
        (self.count - 1) as u16
    }
    /// `triangle(i, j, k)`.
    pub fn triangle(&mut self, i: u16, j: u16, k: u16) {
        if i.max(j).max(k) as usize >= self.count || self.corners.len() + 3 > BUDGET >> 1 {
            panic!("Invalid gull triangle {}", self.corners.len() / 3);
        }
        self.corners.extend([i, j, k]);
    }
}

/// `gullMesh(buildGullBody, buildGullWings)`.
pub fn gull_mesh() -> GullMesh {
    let mut sink = MeshSink::new();
    build_gull_body(&mut sink);
    build_gull_wings(&mut sink);
    assert!(sink.count > 0 && !sink.corners.is_empty(), "Empty gull mesh");
    let indices = sink.corners.len() as u32;
    let mut corners = sink.corners;
    corners.resize((indices as usize + 1) & !1, 0);
    sink.raw.truncate(STRIDE * sink.count);
    GullMesh { vertices: sink.raw, corners, indices }
}

// ---------------------------------------------------------------- gull-body.mjs

type V3 = [f64; 3];
fn add(a: V3, b: V3, k: f64) -> V3 {
    [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]]
}
fn sub(a: V3, b: V3) -> V3 {
    add(a, b, -1.0)
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn unit(v: V3) -> V3 {
    let m = hypot(&v);
    v.map(|x| x / m)
}

const BODY: [[f64; 4]; 27] = [
    [-218.0, 1.0, 1.0, 2.0], [-207.0, 1.0, 6.0, 14.0], [-187.0, 1.0, 12.0, 25.0], [-161.0, 0.0, 19.0, 34.0],
    [-135.0, -1.0, 29.0, 42.0], [-109.0, -2.0, 42.0, 51.0], [-88.0, -3.0, 53.0, 59.0], [-62.0, -5.0, 63.0, 65.0],
    [-31.0, -6.0, 70.0, 69.0], [0.0, -7.0, 73.0, 71.0], [28.0, -8.0, 72.0, 69.0], [52.0, -9.0, 69.0, 65.0],
    [73.0, -9.0, 64.0, 60.0], [87.0, -8.0, 59.0, 55.0], [100.0, -4.0, 53.0, 49.0], [112.0, 5.0, 46.0, 43.0],
    [121.0, 16.0, 43.0, 39.0], [130.0, 27.0, 42.0, 37.5], [141.0, 35.0, 42.5, 39.0], [152.0, 41.0, 42.6, 40.0],
    [164.0, 44.0, 41.0, 39.0], [176.0, 45.0, 38.0, 35.5], [187.0, 45.0, 32.0, 30.0], [197.0, 45.0, 24.0, 23.0],
    [205.0, 44.0, 16.0, 15.0], [210.0, 43.0, 8.0, 7.0], [212.0, 43.0, 1.0, 1.0],
];
const UPPER: [[f64; 4]; 12] = [
    [191.0, 43.0, 10.0, 12.0], [202.0, 42.8, 8.6, 10.7], [210.0, 42.6, 7.7, 9.8],
    [220.0, 41.5, 6.0, 8.4], [232.0, 40.9, 5.6, 7.3], [241.0, 40.0, 5.7, 6.6],
    [247.0, 38.6, 6.0, 5.6], [252.0, 36.0, 6.4, 4.3], [255.0, 32.5, 6.4, 3.3],
    [257.2, 29.2, 5.1, 2.1], [258.0, 27.0, 2.8, 1.0], [258.2, 26.2, 0.7, 0.43],
];
const LOWER: [[f64; 4]; 9] = [
    [192.0, 29.0, 6.1, 11.6], [204.0, 29.5, 5.4, 10.4], [215.0, 30.5, 4.8, 9.3],
    [227.0, 30.1, 4.9, 7.8], [234.0, 28.4, 6.1, 7.4], [240.0, 27.7, 6.4, 6.5],
    [245.0, 28.0, 5.2, 5.8], [250.0, 28.5, 3.4, 4.2], [254.0, 28.7, 1.1, 2.0],
];
const SEAM: [[f64; 4]; 8] = [
    [193.0, 34.0, 0.81, 11.8], [205.0, 34.5, 0.84, 10.7], [216.0, 35.4, 0.81, 9.36],
    [228.0, 35.14, 0.76, 7.94], [237.0, 34.4, 0.73, 7.22], [244.0, 33.55, 0.68, 6.27],
    [250.0, 31.79, 0.67, 4.68], [254.0, 29.6, 0.39, 2.45],
];

/// `section(rows, x)`: local cubic Hermite loft.
fn section(rows: &[[f64; 4]], x: f64) -> [f64; 3] {
    let mut k = 1;
    while k < rows.len() - 1 && rows[k][0] < x {
        k += 1;
    }
    let (a, b) = (rows[k - 1], rows[k]);
    let l = rows[k.saturating_sub(2)];
    let r = rows[(k + 1).min(rows.len() - 1)];
    let h = b[0] - a[0];
    let t = clamp01((x - a[0]) / h);
    let s = 1.0 - t;
    [1, 2, 3].map(|i| a[i] + (b[i] - a[i]) * t * t * (3.0 - 2.0 * t) + h * t * s * ((b[i] - l[i]) * s / (b[0] - l[0]) - (r[i] - a[i]) * t / (r[0] - a[0])))
}
fn surface(rows: &[[f64; 4]], x: f64, a: f64) -> V3 {
    let [y, ry, rz] = section(rows, x);
    [x, y + ry * cos(a), rz * sin(a)]
}
fn skin(rows: &[[f64; 4]], x: f64, a: f64) -> (V3, V3) {
    let [_, ry, rz] = section(rows, x);
    let v = [0.0, -ry * sin(a), rz * cos(a)];
    let last = rows[rows.len() - 1][0];
    let u = sub(surface(rows, last.min(x + 0.12), a), surface(rows, rows[0][0].max(x - 0.12), a));
    (surface(rows, x, a), unit(cross(v, u)))
}
fn profile(rows: &[[f64; 4]], x: f64, y: f64, side: f64) -> (V3, V3) {
    let [cy, h, _] = section(rows, x);
    skin(rows, x, side * acos((-1f64).max(1f64.min((y - cy) / h))))
}

struct Body<'a> {
    sink: &'a mut MeshSink,
    rand: Lcg,
}

impl Body<'_> {
    fn emit(&mut self, p: V3, n: V3, id: u32, u: f64, v: f64, tone: f64) -> u16 {
        self.sink.vertex(p[0] * 0.001, p[1] * 0.001, p[2] * 0.001, n[0], n[1], n[2], id, clamp01(u), clamp01(v), tone)
    }
    fn quad(&mut self, a: u16, b: u16, c: u16, d: u16) {
        self.sink.triangle(a, b, c);
        self.sink.triangle(a, c, d);
    }
    fn loft(&mut self, rows: &[[f64; 4]], count: usize, id: u32) {
        let is_body = rows.len() == BODY.len();
        let mut cache: HashMap<usize, u16> = HashMap::new();
        let first = rows[0][0];
        let last = rows[rows.len() - 1][0];
        let tone = self.rand.next();
        let mut point = |s: &mut Self, i: usize, j: usize, material: u32| -> u16 {
            let key = (i * 64 + j) * 32 + material as usize;
            if let Some(&v) = cache.get(&key) {
                return v;
            }
            let x = rows[i][0];
            let mut a = TAU * j as f64 / count as f64;
            if is_body {
                let reach = 0.23 + 1.22 * clamp01((107.0 - x) / 52.0) * clamp01((x + 206.0) / 60.0);
                let k = j.min(count - j) as f64;
                let half = count as f64 / 2.0;
                a = (if j as f64 > half { -1.0 } else { 1.0 }) * if k <= 6.0 { reach * k / 6.0 } else { reach + (PI - reach) * (k - 6.0) / (half - 6.0) };
            }
            let (p, n) = skin(rows, x, a);
            let u = (x - first) / (last - first);
            let index = s.emit(p, n, material, if is_body { 1.0 - u } else { u }, j as f64 / count as f64, tone);
            cache.insert(key, index);
            index
        };
        for i in 1..rows.len() {
            for j in 0..count {
                let x = rows[i][0];
                let mantle = x > -187.0 && x <= 100.0 && (j < 6 || j >= count - 6);
                let m = if is_body { if mantle { 1 } else if x > 100.0 { 12 } else { 0 } } else { id };
                let a = point(self, i - 1, j, m);
                let b = point(self, i - 1, j + 1, m);
                let c = point(self, i, j + 1, m);
                let d = point(self, i, j, m);
                self.quad(a, b, c, d);
            }
        }
        for i in [0, rows.len() - 1] {
            let (x, y) = (rows[i][0], rows[i][1]);
            let m = if is_body { if i != 0 { 12 } else { 0 } } else { id };
            let cap = self.emit([x, y, 0.0], [if i != 0 { 1.0 } else { -1.0 }, 0.0, 0.0], m, if i != 0 { 1.0 } else { 0.0 }, 0.5, tone);
            for j in 0..count {
                let a = point(self, i, j, m);
                let b = point(self, i, j + 1, m);
                if i != 0 {
                    self.sink.triangle(cap, a, b);
                } else {
                    self.sink.triangle(cap, b, a);
                }
            }
        }
    }

    /// `oval(rows, side, x, y, w, h, tilt, material, r0, r1, lift, bulge, count = 16)`.
    #[allow(clippy::too_many_arguments)]
    fn oval(&mut self, rows: &[[f64; 4]], side: f64, x: f64, y: f64, w: f64, h: f64, tilt: f64, material: u32, r0: f64, r1: f64, lift: f64, bulge: f64, count: usize) {
        let tone = self.rand.next();
        let sample = |s: &mut Self, a: f64, r: f64| {
            let dx = w * r * cos(a);
            let dy = h * r * sin(a);
            let (p, n) = profile(rows, x + dx, y + dy + tilt * dx, side);
            let normal = unit(add(n, [r * cos(a), r * sin(a), 0.0], bulge * 0.32));
            s.emit(add(p, n, lift + bulge * (1.0 - r * r)), normal, material, 0.5 + 0.5 * r * cos(a), 0.5 + 0.5 * r * sin(a), tone)
        };
        let inside: Option<Vec<u16>> = if r0 != 0.0 { Some((0..count).map(|j| sample(self, side * TAU * j as f64 / count as f64, r0)).collect()) } else { None };
        let outside: Vec<u16> = (0..count).map(|j| sample(self, side * TAU * j as f64 / count as f64, r1)).collect();
        let centre = if inside.is_none() { Some(sample(self, 0.0, 0.0)) } else { None };
        for i in 0..count {
            let k = (i + 1) % count;
            match (&inside, centre) {
                (Some(inside), _) => self.quad(inside[i], outside[i], outside[k], inside[k]),
                (None, Some(c)) => self.sink.triangle(c, outside[i], outside[k]),
                _ => unreachable!(),
            }
        }
    }

    /// `sheet(stops, across, material, sample)`.
    fn sheet(&mut self, stops: &[f64], across: usize, material: u32, sample: &dyn Fn(f64, f64) -> V3) {
        let tone = self.rand.next();
        let points: Vec<Vec<V3>> = stops.iter().map(|&t| (0..=across).map(|j| sample(t, 2.0 * j as f64 / across as f64 - 1.0)).collect()).collect();
        let mut grid: Vec<Vec<u16>> = Vec::with_capacity(points.len());
        for (i, row) in points.iter().enumerate() {
            let mut out = Vec::with_capacity(row.len());
            for (j, &p) in row.iter().enumerate() {
                let along = sub(points[(i + 1).min(stops.len() - 1)][j], points[i.saturating_sub(1)][j]);
                let span = sub(row[(j + 1).min(across)], row[j.saturating_sub(1)]);
                out.push(self.emit(p, unit(cross(along, span)), material, stops[i], j as f64 / across as f64, tone));
            }
            grid.push(out);
        }
        for i in 1..grid.len() {
            for j in 1..=across {
                self.quad(grid[i - 1][j - 1], grid[i][j - 1], grid[i][j], grid[i - 1][j]);
            }
        }
    }

    /// `toe(path, material, count = 6)`.
    fn toe(&mut self, path: &[[f64; 4]], material: u32, count: usize) {
        let tone = self.rand.next();
        let xyz = |p: [f64; 4]| [p[0], p[1], p[2]];
        let mut rings: Vec<Vec<u16>> = Vec::new();
        for (i, &[x, y, z, r]) in path.iter().enumerate() {
            let axis = unit(sub(xyz(path[(i + 1).min(path.len() - 1)]), xyz(path[i.saturating_sub(1)])));
            let s = unit(cross(axis, [0.0, 1.0, 0.0]));
            let t = cross(axis, s);
            let ring = (0..count)
                .map(|j| {
                    let a = TAU * j as f64 / count as f64;
                    let n = add(s.map(|v| v * cos(a)), t, sin(a));
                    self.emit(add([x, y, z], n, r), n, material, i as f64 / (path.len() - 1) as f64, j as f64 / count as f64, tone)
                })
                .collect();
            rings.push(ring);
        }
        for i in 1..rings.len() {
            for j in 0..count {
                let k = (j + 1) % count;
                self.quad(rings[i - 1][j], rings[i - 1][k], rings[i][k], rings[i][j]);
            }
        }
    }
}

/// `buildGullBody(vertex, triangle)`.
pub fn build_gull_body(sink: &mut MeshSink) {
    let mut b = Body { sink, rand: Lcg::new(0xa0641) };
    b.loft(&BODY, 32, 0);
    b.loft(&UPPER, 16, 6);
    b.loft(&LOWER, 14, 6);
    b.loft(&SEAM, 10, 5);
    for side in [-1.0f64, 1.0] {
        let eye = |b: &mut Body, m: u32, r0: f64, r1: f64| b.oval(&BODY, side, 173.6, 53.2, 7.46, 6.77, -0.018, m, r0, r1, 0.74, 1.51, 20);
        eye(&mut b, 5, 0.91, 1.0);
        eye(&mut b, 3, 0.763, 0.91);
        eye(&mut b, 2, 0.453, 0.763);
        eye(&mut b, 4, 0.0, 0.453);
        b.oval(&BODY, side, 174.72, 54.83, 0.96, 1.16, 0.0, 9, 0.0, 1.0, 2.56, 0.23, 9);
        b.oval(&UPPER, side, 215.9, 42.3, 4.27, 1.13, -0.077, 5, 0.0, 1.0, 0.24, 0.11, 16);
        b.oval(&LOWER, side, 240.9, 26.19, 6.51, 3.44, 0.14, 7, 0.0, 1.0, 0.31, 0.38, 16);
    }
    for i in 0..12 {
        let span = (i as f64 - 5.5) / 5.5;
        let outer = span.abs();
        let width = 10.78 + 1.28 * b.rand.next();
        let reach = 181.0 - 21.0 * pow(outer, 1.65) + 2.62 * b.rand.next();
        let rise = 3.05 * b.rand.next() - 1.24;
        b.sheet(&[0.0, 0.19, 0.46, 0.71, 0.87, 0.946, 0.986, 1.0], 6, 10, &|u, v| {
            let shaft = span * (16.0 + u * (71.0 + 2.61 * sin(PI * u)));
            let shape = 0.48 + 0.52 * sin(0.23 + 1.94 * u) - 0.60 * clamp01((u - 0.94) / 0.06);
            let edge = v * width * shape;
            let x = -149.0 - reach * u + 0.23 * edge * span;
            let y = 3.6 - 6.4 * outer - 7.13 * u + 4.2 * outer * u * u + rise * u + (1.15 - 1.92 * v * v + 0.53 * v * span) * u;
            [x, y, shaft + edge]
        });
    }
    for face in [-1.0f64, 1.0] {
        for i in -4..=4 {
            let span = i as f64 / 4.0;
            let outer = span.abs();
            let reach = 112.0 + 14.0 * b.rand.next() - 17.0 * outer;
            b.sheet(&[0.0, 0.43, 0.76, 0.93, 1.0], 4, 14, &|u, v| {
                let z = span * (23.0 + 23.0 * u) + face * v * (7.0 + 2.4 * sin(u * PI) - 5.0 * clamp01((u - 0.86) / 0.14));
                let y = face * (16.0 + 6.4 * (1.0 - u) - 11.0 * u + 1.9 * (1.0 - v * v) - 4.1 * outer) - 1.1;
                [-132.0 - u * reach, y, z]
            });
        }
    }
    for side in [-1.0f64, 1.0] {
        for layer in 0..5 {
            let root = 76.0 - 41.0 * layer as f64;
            for j in 0..10 {
                let jf = j as f64;
                let angle = 0.105 + 0.259 * jf + 0.042 * (b.rand.next() - 0.5);
                let start = root - 12.6 * b.rand.next() + 7.4 * sin(jf * 1.53 + layer as f64);
                let length = 48.0 + 19.0 * b.rand.next() + 9.0 * (1.0 - jf / 10.0);
                let span = 0.161 + 0.041 * b.rand.next();
                let material = if j < 5 && layer < 4 { 13 } else { 14 };
                b.sheet(&[0.0, 0.54, 0.86, 1.0], 3, material, &|u, v| {
                    let w = span * (0.66 + 0.34 * sin(u * PI) - 0.37 * clamp01((u - 0.82) / 0.18));
                    let a = side * (angle + 0.058 * u - 0.084 * u * u) + w * v;
                    let (p, n) = skin(&BODY, start - length * u, a);
                    let nap = if j < 5 { 1.0 } else { 0.45 };
                    add(p, n, -1.96 * (1.0 - u) + nap * u * (1.13 + 0.83 * (1.0 - v * v)))
                });
            }
        }
    }
    for side in [-1.0f64, 1.0] {
        b.toe(&[[-78.0, -33.0, side * 25.0, 7.5], [-111.0, -40.0, side * 24.0, 5.4], [-127.0, -38.0, side * 23.0, 4.45], [-155.0, -32.0, side * 21.0, 3.49], [-168.0, -29.0, side * 20.0, 4.08]], 8, 8);
        let mut tips: Vec<[f64; 4]> = Vec::new();
        for j in -1..=1 {
            let jf = j as f64;
            let end = -213.0 + 7.0 * jf.abs() + 2.0 * jf;
            let p = [-164.0, -29.3, side * 20.0, 2.49];
            let q = [-186.0, -27.4, side * (20.0 + 6.6 * jf), 1.97];
            let r = [end, -24.0 + jf, side * (20.0 + 10.5 * jf), 1.42];
            b.toe(&[p, q, r], 8, 6);
            b.toe(&[[end + 1.8, r[1], r[2], 1.29], [end - 2.0, r[1] - 0.48, r[2], 0.87], [end - 4.1, r[1] - 2.04, r[2], 0.26]], 11, 5);
            tips.push(r);
        }
        for j in 0..2 {
            let jf = j as f64;
            let (t0, t1) = (tips[j], tips[j + 1]);
            b.sheet(&[0.0, 0.51, 1.0], 3, 15, &|u, v| {
                let f = 0.5 + 0.5 * side * v;
                let x = t0[0] * (1.0 - f) + f * t1[0] + 3.0 + 4.0 * (1.0 - v * v);
                [-169.0 + (x + 169.0) * u, -29.4 + u * (4.35 + jf + f - 2.0 * (1.0 - v * v)), side * (20.0 + (jf - 1.0 + f) * (1.55 + 8.63 * u))]
            });
        }
    }
}

// ---------------------------------------------------------------- gull-wing.mjs

const BONES: [[f64; 4]; 14] = [
    [0.024, 0.095, -0.095, 0.021], [0.064, 0.089, -0.088, 0.021],
    [0.114, 0.074, -0.079, 0.020], [0.163, 0.066, -0.071, 0.018],
    [0.204, 0.070, -0.062, 0.016], [0.255, 0.087, -0.053, 0.014],
    [0.316, 0.116, -0.039, 0.013], [0.365, 0.135, -0.026, 0.011],
    [0.401, 0.141, -0.012, 0.010], [0.442, 0.132, -0.004, 0.008],
    [0.487, 0.112, 0.002, 0.006], [0.534, 0.083, 0.007, 0.004],
    [0.578, 0.049, 0.010, 0.0022], [0.609, 0.018, 0.013, 0.001],
];
fn mix(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}
fn chord(z: f64) -> [f64; 3] {
    let mut i = 1;
    while i < BONES.len() - 1 && z > BONES[i][0] {
        i += 1;
    }
    let (a, b) = (BONES[i - 1], BONES[i]);
    let t = clamp01((z - a[0]) / (b[0] - a[0]));
    [mix(a[1], b[1], t), mix(a[2], b[2], t), mix(a[3], b[3], t)]
}
fn arch(x: f64, z: f64, side: f64) -> f64 {
    let rise = 0.020 + 0.056 * sin(PI * z / 0.756);
    let twist = 0.089 - 0.17 * clamp01((z - 0.37) * 3.05);
    rise + twist * x + side * 0.0031 * sin(6.39 * z) + 0.008 * sin(2.0 * PI * z / 0.79)
}
fn thickness(t: f64, h: f64) -> f64 {
    0.0003 + h * 0f64.max(4.0 * t * (1.0 - t)).sqrt() * (1.18 - 0.46 * t)
}
const HANDS: [[f64; 4]; 10] = [
    [-0.015, 0.328, -0.127, 0.423], [0.006, 0.341, -0.133, 0.452],
    [0.022, 0.353, -0.142, 0.486], [0.038, 0.365, -0.149, 0.522],
    [0.054, 0.377, -0.153, 0.565], [0.070, 0.390, -0.152, 0.611],
    [0.087, 0.401, -0.144, 0.657], [0.103, 0.412, -0.122, 0.696],
    [0.115, 0.424, -0.087, 0.714], [0.124, 0.436, -0.048, 0.703],
];
fn cross4(a: V3, b: V3, c: V3, d: V3) -> V3 {
    let (x, y, z) = (b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    let (i, j, k) = (d[0] - c[0], d[1] - c[1], d[2] - c[2]);
    [y * k - z * j, z * i - x * k, x * j - y * i]
}

/// `shell(mat, seed, nu, nv, sample)`: a closed vane, upper and lower skins.
fn shell(sink: &mut MeshSink, mat: u32, seed: f64, nu: usize, nv: usize, sample: &dyn Fn(f64, f64, f64) -> V3) {
    let along = |j: usize| {
        let t = j as f64 / (nv - 1) as f64;
        if mat == 16 { t } else { t * (2.0 - t) }
    };
    let mut reversed = false;
    let mut faces: Vec<Vec<u16>> = Vec::new();
    for top in [1.0f64, -1.0] {
        let mut pts = Vec::with_capacity(nu * nv);
        for j in 0..nv {
            for i in 0..nu {
                pts.push(sample(i as f64 / (nu - 1) as f64, along(j), top));
            }
        }
        let mut idx = Vec::with_capacity(nu * nv);
        for j in 0..nv {
            for i in 0..nu {
                let k = j * nu + i;
                let n = cross4(
                    pts[if i != 0 { k - 1 } else { k }],
                    pts[if i == nu - 1 { k } else { k + 1 }],
                    pts[if j != 0 { k - nu } else { k }],
                    pts[if j == nv - 1 { k } else { k + nu }],
                );
                if i == 0 && j == 0 && top == 1.0 {
                    reversed = n[1] < 0.0;
                }
                let s = (if n[1] < 0.0 { -top } else { top }) / hypot(&n);
                let p = pts[k];
                idx.push(sink.vertex(p[0], p[1], p[2], n[0] * s, n[1] * s, n[2] * s, mat, i as f64 / (nu - 1) as f64, along(j), seed));
            }
        }
        faces.push(idx);
    }
    let (a, b) = (&faces[0], &faces[1]);
    let mut quad = |i: u16, j: u16, k: u16, l: u16| {
        if reversed {
            sink.triangle(i, k, j);
            sink.triangle(i, l, k);
        } else {
            sink.triangle(i, j, k);
            sink.triangle(i, k, l);
        }
    };
    for j in 0..nv {
        for i in 0..nu {
            let k = j * nu + i;
            if i != 0 && j != 0 {
                quad(a[k - nu - 1], a[k - nu], a[k], a[k - 1]);
                quad(b[k - nu - 1], b[k - 1], b[k], b[k - nu]);
            }
            if i != 0 && j == 0 {
                quad(a[k], a[k - 1], b[k - 1], b[k]);
            }
            if i != 0 && j == nv - 1 {
                quad(a[k - 1], a[k], b[k], b[k - 1]);
            }
            if j != 0 && i == 0 {
                quad(a[k - nu], a[k], b[k], b[k - nu]);
            }
            if j != 0 && i == nu - 1 {
                quad(a[k], a[k - nu], b[k - nu], b[k]);
            }
        }
    }
}

/// `feather(mat, seed, x0, z0, x1, z1, width, curve, layer, steps)` for one side.
#[allow(clippy::too_many_arguments)]
fn feather(sink: &mut MeshSink, side: f64, mat: u32, seed: f64, x0: f64, z0: f64, x1: f64, z1: f64, width: f64, curve: f64, layer: f64, steps: usize) {
    let length = hypot2(x1 - x0, z1 - z0);
    let dx = (z1 - z0) / length;
    let dz = (x0 - x1) / length;
    let nick = 0.0017 * sin(seed * 53.8 + side * 2.1);
    let hand = mat == 19;
    let covert = mat == 18 || mat == 20;
    let outer = if hand { clamp01((seed - 0.3) * 1.45) } else { 0.0 };
    let wear = sin(34.3 * seed + 0.63 * side);
    let blunt = mix(if covert { 0.15 } else { 0.275 }, 0.086, outer) + 0.045 * wear;
    let tip_shape = mix(9.7, 6.9, outer) + 1.14 * wear;
    shell(sink, mat, seed, 3, steps, &|u, v, top| {
        let span = 2.0 * u - 1.0;
        let tip = blunt + (1.0 - blunt) * 0f64.max(1.0 - pow(v, tip_shape)).sqrt();
        let breadth = (0.63 + 0.37 * 1f64.min(3.0 * v)) * tip;
        let offset = width * breadth * span * (1.0 - span * if hand { 0.18 } else { 0.09 });
        let x = mix(x0, x1, v) + 4.0 * curve * v * (1.0 - v) + dx * offset;
        let z = mix(z0, z1, v) + nick * v * v + dz * offset;
        let mut y = arch(x, z, side) + layer + nick * v * v;
        if covert {
            let [f, r, h] = chord(z);
            y += thickness(clamp01((f - x) / (f - r)), h) - (layer + 0.005) * (1.0 - v) * (1.0 - v);
        }
        let arch_rib = (1.0 - span * span) * (0.0018 + 0.0014 * (1.0 - v));
        let shaft = 0.00023 + 0.00091 * (1.0 - span.abs()) * (1.0 - v * v);
        [x, y + arch_rib + shaft * top, side * z]
    });
}

/// `buildGullWings(vertex, triangle)`.
pub fn build_gull_wings(sink: &mut MeshSink) {
    for side in [-1.0f64, 1.0] {
        shell(sink, 16, 0.5, 9, 23, &|u, v, top| {
            let z = mix(0.024, 0.609, v);
            let [front, rear, h] = chord(z);
            let t = 0.5 - 0.5 * cos(PI * u);
            let x = mix(front, rear, t);
            [x, arch(x, z, side) + top * thickness(t, h), side * z]
        });
        for (i, &[x, z, a, b]) in HANDS.iter().enumerate() {
            let t = i as f64 / 9.0;
            feather(sink, side, 19, t, x, z, a, b, 0.025 - 0.004 * t, 0.005 + 0.035 * t * t, 0.0018 * t, 10);
        }
        for i in 0..14 {
            let fi = i as f64;
            let t = fi / 13.0;
            let z = 0.045 + 0.278 * t;
            let [front, rear, _] = chord(z);
            let wear = cos(fi * 2.11 + 0.33 * side);
            let end_z = 0.053 + 0.348 * t + 0.0028 * sin(fi * 1.76 + 0.48 * side);
            let back = -0.161 - 0.022 * sin(PI * t) + 0.037 * t * t + 0.0018 * wear;
            feather(sink, side, 17, t, mix(front, rear, 0.36), z, back, end_z, 0.025 + 0.0014 * wear, -0.002, 0.0015 * (1.0 - t), 7);
        }
        for i in 0..21 {
            let t = i as f64 / 20.0;
            let z = 0.041 + 0.411 * t;
            let [front, rear, _] = chord(z);
            let sweep = clamp01((z - 0.275) / 0.17);
            feather(sink, side, 18, t, mix(front, rear, 0.23), z, rear - 0.022 - 0.009 * sweep, z + 0.012 + 0.053 * sweep, 0.019, 0.002, 0.0017, 6);
        }
        for i in 0..15 {
            let t = i as f64 / 14.0;
            let z = 0.041 + 0.399 * t;
            let [front, rear, _] = chord(z);
            feather(sink, side, 18, t, mix(front, rear, 0.043), z, mix(front, rear, 0.63), z + 0.016, 0.0195, 0.001, 0.0038, 5);
        }
        for i in 0..3 {
            let fi = i as f64;
            feather(sink, side, 20, fi / 2.0, 0.134 - 0.009 * fi, 0.382, 0.104 - 0.015 * fi, 0.469 + 0.012 * fi, 0.011, 0.009, 0.0037 + fi * 0.0008, 6);
        }
    }
}

// ---------------------------------------------------------------- gull-flight.mjs

/// `flights`: midpoint XYZ, radii, signed rate, phase, speed bias, climb,
/// flap cycle length and origin, wingbeat Hz, body scale.
const FLIGHTS: [[f64; 13]; 9] = [
    [24.02, 8.13, 161.03, 17.2, 11.1, 0.386, PI - 0.386 * 1.7, 0.96, 0.58, 5.18, 2.995, 2.72, 1.00],
    [-17.0, 5.74, 150.0, 19.0, 11.4, -0.425, 3.85, 0.23, 0.58, 4.78, 0.16, 2.91, 0.94],
    [-5.0, 12.25, 158.0, 24.0, 15.5, 0.372, -1.83, 0.21, 0.93, 6.21, -1.18, 2.63, 1.02],
    [35.0, 5.40, 147.0, 9.0, 8.0, 0.657, -1.68, 0.27, 0.25, 4.31, 2.13, 2.93, 0.98],
    [-63.0, 10.15, 182.0, 18.0, 13.0, -0.438, 1.34, 0.37, 0.72, 6.03, 3.81, 2.74, 1.01],
    [55.0, 7.12, 196.0, 15.2, 20.4, 0.471, -1.18, 0.25, 0.74, 5.32, 0.43, 2.64, 0.96],
    [3.0, 6.53, 363.0, 32.0, 14.0, 0.349, -2.6, 0.25, 0.71, 5.51, 1.74, 2.63, 1.02],
    [-54.0, 9.22, 372.0, 21.0, 14.0, -0.415, 1.08, 0.20, 0.87, 5.14, -0.83, 2.83, 0.97],
    [56.0, 10.14, 405.0, 14.8, 18.0, 0.468, 2.18, 0.22, 0.93, 5.77, 3.46, 2.77, 0.94],
];
/// `gullCount`.
pub const GULL_COUNT: usize = FLIGHTS.len();

/// `writeGulls(time, out)`: 16 floats per bird (position/scale,
/// forward/phase, up/power, lateral/bank).
pub fn write_gulls(time: f64, out: &mut [f32]) {
    for (i, p) in FLIGHTS.iter().enumerate() {
        let fi = i as f64;
        let k = i * 16;
        let t = p[5] * time + p[6];
        let a = t + p[7] * sin(t);
        let rate = p[5] * (1.0 + p[7] * cos(t));
        let s = sin(a);
        let c = cos(a);
        let vx = p[3] * c * rate;
        let vz = -p[4] * s * rate;
        let speed = (vx * vx + vz * vz).sqrt();
        let cycle = TAU * (time - p[10]) / p[9];
        let breath = sin(cycle);
        let effort = cos(cycle);
        let u = 0f64.max((effort - 0.32) * 1.82).min(1.0);
        let power = u * u * (3.0 - 2.0 * u);
        let lift = a + 1.31 * fi;
        let climb = 0.093 * (1.0 - 0.91 * pow(p[7], 6.0));
        let y = p[1] + p[8] * sin(lift) + climb * (breath + 1.0);
        let vy = p[8] * rate * cos(lift) + climb * effort * TAU / p[9];
        let length = (speed * speed + vy * vy).sqrt();
        let flat_x = vx / speed;
        let flat_z = vz / speed;
        let fy = vy / length;
        let up_y = speed / length;
        let turn = -p[3] * p[4] * rate * rate * rate / speed;
        let bank = atan(turn / 9.81) + 0.026 * sin(1.62 * time + 3.47 * fi);
        let roll = sin(bank);
        let level = cos(bank);
        let rec = [
            p[0] + p[3] * s, y, p[2] + p[4] * c, p[12],
            vx / length, fy, vz / length, TAU * (p[11] * time + 0.196 + fi * 0.391) + 0.17 * breath,
            -flat_x * fy * level - flat_z * roll, up_y * level, -flat_z * fy * level + flat_x * roll, power,
            -flat_z * level + flat_x * fy * roll, -up_y * roll, flat_x * level + flat_z * fy * roll, bank,
        ];
        for (d, v) in rec.iter().enumerate() {
            out[k + d] = *v as f32;
        }
    }
}

// ---------------------------------------------------------------- createGulls

/// One camera's uniform frame (`camera(label)`): `uw-gull-main` / `uw-gull-mirror`.
pub struct GullCamera {
    buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
    frame: Vec<f32>,
    visible: usize,
}

impl GullCamera {
    /// Birds selected by the last `select` (`visible`).
    pub fn visible(&self) -> usize {
        self.visible
    }
}

/// `createGulls(device, sharedBuf, sky, samplers, parts)`.
pub struct Gulls {
    pub main: GullCamera,
    pub mirror: GullCamera,
    one: wgpu::RenderPipeline,
    four: wgpu::RenderPipeline,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    flights: Vec<f32>,
    /// GPU bytes of the mesh and both frames (`bytes`).
    pub bytes: usize,
}

impl Gulls {
    /// `createGulls`: needs the shared water uniform buffer, the sky cube and
    /// irradiance cube views (`sky.cube`, `sky.irrCube`) and the shared samplers.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, shared: &wgpu::Buffer, sky_cube: &wgpu::TextureView, sky_irr_cube: &wgpu::TextureView, samplers: &Samplers) -> Self {
        let frame_length = HEADER + INSTANCE_FLOATS * GULL_COUNT;
        let mesh = gull_mesh();
        let bytes = mesh.vertices.len() + mesh.corners.len() * 2 + 2 * frame_length * 4;
        assert!(bytes <= BUDGET, "Gull mesh exceeds its GPU budget at {bytes} bytes");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("uw-gull-flight"), source: wgpu::ShaderSource::Wgsl(crate::uw_wgsl!("gull.wgsl").into()) /* uw4-live */ });
        let uniform = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let cube = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::Cube, multisampled: false },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("uw-gull"),
            entries: &[
                uniform(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT),
                uniform(1, wgpu::ShaderStages::FRAGMENT),
                cube(2),
                cube(3),
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let common = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("uw-gull"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let compile = |count: u32| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(&format!("uw-gull-{count}")),
                layout: Some(&common),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_gull"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: STRIDE as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Sint16x4, 1 => Snorm16x4, 2 => Unorm16x2],
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_gull"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count, ..Default::default() },
                multiview_mask: None,
                cache: None,
            })
        };
        let (one, four) = (compile(1), compile(4));
        let upload = |label: &str, data: &[u8], usage: wgpu::BufferUsages| {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: data.len() as u64, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            queue.write_buffer(&buffer, 0, data);
            buffer
        };
        let vertices = upload("uw-gull-form", &mesh.vertices, wgpu::BufferUsages::VERTEX);
        let indices = upload("uw-gull-facets", bytemuck::cast_slice(&mesh.corners), wgpu::BufferUsages::INDEX);
        let camera = |label: &str| {
            let frame = vec![0.0f32; frame_length];
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (frame_length * 4) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: shared.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(sky_cube) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(sky_irr_cube) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&samplers.lin_clamp) },
                ],
            });
            GullCamera { buffer, group, frame, visible: 0 }
        };
        let main = camera("uw-gull-main");
        let mirror = camera("uw-gull-mirror");
        Gulls { main, mirror, one, four, vertices, indices, index_count: mesh.indices, flights: vec![0.0; INSTANCE_FLOATS * GULL_COUNT], bytes }
    }

    /// `sample(time)`: pose every bird (`writeGulls`).
    pub fn sample(&mut self, time: f64) {
        write_gulls(time, &mut self.flights);
    }

    /// `main.select(planes, prewarm)` / `mirror.select(...)`: compact the
    /// visible bird records into the camera frame. Returns `visible > 0`.
    pub fn select(&mut self, mirror: bool, planes: &[f32; 24], prewarm: bool) -> bool {
        let cam = if mirror { &mut self.mirror } else { &mut self.main };
        cam.visible = 0;
        for rec in self.flights.chunks_exact(INSTANCE_FLOATS) {
            let (x, y, z, r) = (rec[0], rec[1], rec[2], 0.98 * rec[3]);
            if !prewarm && !aabb_in_frustum(planes, x - r, y - r, z - r, x + r, y + r, z + r) {
                continue;
            }
            let start = HEADER + INSTANCE_FLOATS * cam.visible;
            cam.visible += 1;
            cam.frame[start..start + INSTANCE_FLOATS].copy_from_slice(rec);
        }
        cam.visible > 0
    }

    /// `main.draw(pass, matrix, eye, time, msaa)` / `mirror.draw(...)`.
    /// Returns the number of birds drawn.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&mut self, mirror: bool, queue: &wgpu::Queue, pass: &mut wgpu::RenderPass<'_>, matrix: &[f32; 16], eye: [f64; 3], time: f64, msaa: u32) -> u32 {
        let cam = if mirror { &mut self.mirror } else { &mut self.main };
        if cam.visible == 0 {
            return 0;
        }
        cam.frame[..16].copy_from_slice(matrix);
        cam.frame[16] = eye[0] as f32;
        cam.frame[17] = eye[1] as f32;
        cam.frame[18] = eye[2] as f32;
        cam.frame[19] = time as f32;
        queue.write_buffer(&cam.buffer, 0, bytemuck::cast_slice(&cam.frame[..HEADER + INSTANCE_FLOATS * cam.visible]));
        pass.set_pipeline(if msaa == 4 { &self.four } else { &self.one });
        pass.set_bind_group(0, &cam.group, &[]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..self.index_count, 0, 0..cam.visible as u32);
        cam.visible as u32
    }
}
