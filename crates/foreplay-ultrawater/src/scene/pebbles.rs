//! Port of `src/scene/pebbles.js` (Ultra Water, MIT, (c) 2026 Humpalumps):
//! shingle, cobbles, coral rubble and shell fragments as one indexed world-space
//! mesh, split into culling tiles, plus their baked contact shading in the
//! rock-field atlas (`shoreContact`, `contact`).

// Faithful translation of the JS (constants, loops and NaN-sensitive comparisons).
#![allow(clippy::manual_range_contains, clippy::collapsible_if)]
use super::js_math::{atan, pow, sin, cos, Lcg};
use super::terrain::geometry::compute_vertex_normals;
use super::terrain::valley::{river_center, river_half_width};
use crate::water::coastal_memory::{cove_piles, cove_rocks};
use std::collections::HashMap;
use std::f64::consts::PI;

/// `heightAt(x, z)` of the rendered terrain.
pub type HeightAt<'a> = &'a dyn Fn(f64, f64) -> f64;

const TAU: f64 = 2.0 * PI;
const MINERALS: [[f64; 3]; 6] = [
    [0.10, 0.11, 0.12], [0.25, 0.26, 0.24], [0.36, 0.30, 0.22],
    [0.53, 0.42, 0.29], [0.24, 0.165, 0.12], [0.73, 0.67, 0.55],
];
const SHELL_TINTS: [[f64; 3]; 4] = [[0.71, 0.565, 0.405], [0.54, 0.315, 0.21], [0.77, 0.716, 0.62], [0.48, 0.41, 0.345]];
const PIER: [f64; 2] = [18.0, 165.0];
const REEF: [f64; 2] = [0.0, 243.0];
const SPAN: f64 = 12.0;
const BEACH: [f64; 4] = [-37.0, 126.25, 26.0, 12.0];
const LAGOON: [f64; 4] = [-35.0, 138.25, 18.5, 26.0];
/// `CONTACT_SIZE`: side of each rock-field contact layer.
pub const CONTACT_SIZE: usize = 256;

/// `PEBBLE_AO_WGSL`: exact upstream text (`shaders/pebble_ao.wgsl`).
pub const PEBBLE_AO_WGSL: &str = include_str!("../../shaders/pebble_ao.wgsl");

/// An elliptical footprint for [`shore_contact`] (`{ x, z, r, width, cos, sin }`).
#[derive(Clone, Copy, Debug)]
pub struct ContactFootprint {
    pub x: f64,
    pub z: f64,
    pub r: f64,
    pub width: f64,
    pub cos: f64,
    pub sin: f64,
}

/// `shoreContact(layer, { x, z, r, width, cos, sin })`: integrate the stone's
/// coverage into layer 4 of the rock field (RG beach strips, BA lagoon).
pub fn shore_contact(layer: &mut [f32], s: ContactFootprint) {
    let lagoon = s.z >= LAGOON[1];
    let [left, top, span_x, span_z] = if lagoon { LAGOON } else { BEACH };
    let n = CONTACT_SIZE as f64;
    let stride = n - 2.0;
    let dx = span_x / stride;
    let dz = span_z / n;
    let cx = (s.x - left) / dx + 0.5;
    let cz = (s.z - top) / dz - 0.5;
    let spread = if lagoon { 2.32 } else { 2.56 - 0.68 * 1f64.min(0f64.max((s.r - 0.04) / 0.055)) };
    let radius = spread * s.r;
    let rx = radius / dx + 0.5;
    let rz = radius / dz + 0.5;
    let margin = (cx - rx).min(2.0 * stride + 1.0 - cx - rx).min(cz - rz).min(n - 1.0 - cz - rz);
    if margin <= 0.0 {
        return;
    }
    let strength = 0.78 * 1f64.min(margin / 3.0);
    let channel = if lagoon { 2 } else { 0 };
    let mut j = (cz - rz).ceil();
    while j <= cz + rz {
        let mut i = (cx - rx).ceil();
        while i <= cx + rx {
            let mut sum = 0.0;
            let mut b = -0.375;
            while b < 0.5 {
                let mut a = -0.375;
                while a < 0.5 {
                    let u = (i - cx + a) * dx;
                    let v = (j - cz + b) * dz;
                    let east = (u * s.cos + v * s.sin) / radius;
                    let north = (v * s.cos - u * s.sin) / (spread * s.width);
                    let shade = 0f64.max(1.0 - east * east - north * north);
                    sum += shade * shade * if lagoon { 1.0 } else { 3.0 - 2.0 * shade };
                    a += 0.25;
                }
                b += 0.25;
            }
            let value = strength * sum / 16.0;
            let k = 4 * (j as usize * CONTACT_SIZE + i as usize) + channel;
            if i < n {
                layer[k] = (layer[k] as f64).max(value) as f32;
            }
            if i >= stride {
                let m = k - 4 * stride as usize + 1;
                layer[m] = (layer[m] as f64).max(value) as f32;
            }
            i += 1.0;
        }
        j += 1.0;
    }
}

/// `contact(field, size, stone)`: soft contact of a submerged stone in the
/// pier (layer 2) or reef (layer 3) alpha channel.
fn contact(field: &mut [f32], size: f64, s: &Stone) {
    let reef = s.z > 200.0;
    let centre = if reef { REEF } else { PIER };
    let scale = size / SPAN;
    let cx = (s.x - centre[0]) * scale + (size - 1.0) / 2.0;
    let cz = (s.z - centre[1]) * scale + (size - 1.0) / 2.0;
    let rx = s.r * scale;
    let rz = s.width * scale;
    let reach = 2.08 * rx;
    let margin = cx.min(cz).min(size - 1.0 - cx).min(size - 1.0 - cz) - reach;
    if margin < 0.0 {
        return;
    }
    let strength = 0.82 * 1f64.min(margin / 9.0).min(rz);
    let offset = (if reef { 3.0 } else { 2.0 }) * size * size;
    let mut j = (cz - reach).ceil();
    while j <= cz + reach {
        let mut i = (cx - reach).ceil();
        while i <= cx + reach {
            let u = ((i - cx) * s.cos + (j - cz) * s.sin) / rx;
            let v = ((j - cz) * s.cos - (i - cx) * s.sin) / rz;
            let shade = 0f64.max(1.0 - (u * u + v * v) / pow(2.08, 2.0));
            let k = ((offset + j * size + i) * 4.0 + 3.0) as usize;
            field[k] = (field[k] as f64).max(shade * shade * (3.0 - 2.0 * shade) * strength) as f32;
            i += 1.0;
        }
        j += 1.0;
    }
}

/// Profile templates (`makeProfile(sides, rings)`), compared by identity upstream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    GritChip,
    Grain,
    Splinter,
    Fluted,
    Chip,
    Pebble,
    Shingle,
    Cobble,
    CloseCobble,
    PierCobble,
}

struct Profile {
    outline: Vec<(f64, f64, f64)>, // (u, v, a)
    rings: &'static [[f64; 2]],
    vertices: usize,
    indices: Vec<u32>,
}

fn make_profile(sides: usize, rings: &'static [[f64; 2]]) -> Profile {
    let outline = (0..sides)
        .map(|i| {
            let a = TAU * i as f64 / sides as f64;
            (sin(a), cos(a), a)
        })
        .collect();
    let mut indices = Vec::new();
    let crown = (1 + sides * rings.len()) as u32;
    let s = sides as u32;
    for i in 0..s {
        let j = (i + 1) % s;
        indices.extend([0, 1 + j, 1 + i]);
        let mut base = 1;
        for _ in 1..rings.len() {
            let next = base + s;
            indices.extend([base + i, base + j, next + j, base + i, next + j, next + i]);
            base = next;
        }
        indices.extend([base + i, base + j, crown]);
    }
    Profile { outline, rings, vertices: crown as usize + 1, indices }
}

fn profiles() -> Vec<Profile> {
    vec![
        make_profile(5, &[[0.92, -0.25], [0.74, 0.68]]),
        make_profile(5, &[[1.0, -0.19]]),
        make_profile(7, &[[0.96, -0.21], [0.82, 0.75]]),
        make_profile(18, &[[0.91, -0.25], [1.0, 0.28], [0.94, 0.86], [0.53, 0.53]]),
        make_profile(6, &[[0.92, -0.25], [0.74, 0.68]]),
        make_profile(8, &[[0.90, -0.25], [1.0, 0.24], [0.71, 0.78]]),
        make_profile(12, &[[0.91, -0.25], [1.0, 0.21], [0.87, 0.59], [0.63, 0.88]]),
        make_profile(11, &[[0.91, -0.25], [1.0, 0.19], [0.86, 0.58], [0.54, 0.89]]),
        make_profile(16, &[[0.91, -0.25], [1.0, 0.16], [0.93, 0.49], [0.72, 0.75], [0.42, 0.93]]),
        make_profile(28, &[[0.92, -0.25], [1.0, 0.09], [0.98, 0.34], [0.88, 0.60], [0.71, 0.81], [0.42, 0.95]]),
    ]
}

/// `profile(r, x, z, inland)`: detail level by size and viewing distance.
fn profile(r: f64, x: f64, z: f64, inland: bool) -> Shape {
    if !inland && (x - 18.0) * (x - 18.0) + (z - 165.0) * (z - 165.0) < pow(2.4, 2.0) {
        return if r > 0.075 { Shape::PierCobble } else if r > 0.038 { Shape::CloseCobble } else { Shape::Cobble };
    }
    if !inland && x.abs() < 3.75 && (z - 243.0).abs() < 3.7 && r > 0.075 {
        return Shape::CloseCobble;
    }
    let diving = !inland && z > 157.0 && (x > 8.0 || z > 200.0);
    if diving && r > 0.125 {
        return Shape::CloseCobble;
    }
    if r > (if diving { 0.075 } else { 0.13 }) {
        return Shape::Cobble;
    }
    if r > (if diving { 0.038 } else { 0.05 }) {
        return Shape::Pebble;
    }
    Shape::Chip
}

#[derive(Clone, Copy, Debug)]
struct Extra {
    shape: Shape,
    width: f64,
    dark: bool,
    seed: Option<u32>,
}

#[derive(Clone, Copy, Debug)]
struct Stone {
    x: f64,
    y: f64,
    z: f64,
    r: f64,
    width: f64,
    cos: f64,
    sin: f64,
    dx: f64,
    dz: f64,
    tile: i64,
    shape: Shape,
    base: Shape,
    beach: bool,
    shell: bool,
    extra: Option<Extra>,
}

struct Deposits<'a> {
    height_at: HeightAt<'a>,
    inland: bool,
    obstacles: Vec<[f64; 3]>,
    stones: Vec<Stone>,
    cells: HashMap<i64, Vec<usize>>,
}

impl Deposits<'_> {
    /// `place(x, z, r, angle, extra = null)`.
    fn place(&mut self, rand: &mut Lcg, x: f64, z: f64, r: f64, angle: f64, extra: Option<Extra>) {
        let h = self.height_at;
        let y = h(x, z);
        if y > (if self.inland { 0.72 } else { 1.12 }) {
            return;
        }
        let beach = !self.inland && z >= BEACH[1] && z < LAGOON[1];
        if extra.is_some() && beach && y <= 0.02 {
            return;
        }
        for o in &self.obstacles {
            if (o[0] - x) * (o[0] - x) + (o[1] - z) * (o[1] - z) < (o[2] + r) * (o[2] + r) {
                return;
            }
        }
        let cx = x.floor() as i64;
        let cz = z.floor() as i64;
        for j in cz - 1..=cz + 1 {
            for i in cx - 1..=cx + 1 {
                let Some(nearby) = self.cells.get(&(j * 1024 + i)) else { continue };
                for &k in nearby {
                    let p = &self.stones[k];
                    if (p.x - x) * (p.x - x) + (p.z - z) * (p.z - z) < pow(1.07 * (p.r + r), 2.0) {
                        return;
                    }
                }
            }
        }
        let dx = (h(x + r, z) - h(x - r, z)) / (2.0 * r);
        let dz = (h(x, z + r) - h(x, z - r)) / (2.0 * r);
        if dx * dx + dz * dz > pow(0.57, 2.0) {
            return;
        }
        let column = (x / 10.0).floor();
        let strip = if beach && extra.is_some_and(|e| e.seed.is_some()) { 1.0 + ((x / 10.0 - column) * 8.0).floor() } else { 0.0 };
        let tile = (9.0 * (128.0 * (z / 10.0).floor() + column) + strip) as i64;
        let base = profile(r, x, z, self.inland);
        let shell = match extra {
            Some(e) => beach && (e.shape == Shape::Chip || e.shape == Shape::Fluted),
            None => beach && x > -36.0 && x < -6.0 && y > 0.15 && y < 0.4 && r > 0.016 && r < 0.032 && sin(19.0 * x - 63.0 * z) > 0.62,
        };
        let mut shape = base;
        if beach && r < 0.014 {
            shape = Shape::GritChip;
        }
        if beach && x > -19.0 && x < -9.0 && r > 0.012 {
            shape = if r > 0.026 { Shape::Shingle } else { Shape::Pebble };
        }
        if let Some(e) = extra {
            shape = e.shape;
        }
        let width = r * match extra {
            Some(e) => e.width,
            None => 0.75 + rand.vary(0.21),
        };
        let stone = Stone { x, y, z, r, width, cos: cos(angle), sin: sin(angle), dx, dz, tile, shape, base, beach, shell, extra };
        self.stones.push(stone);
        self.cells.entry(cz * 1024 + cx).or_default().push(self.stones.len() - 1);
    }

    /// `bar(x, z, extent, spread, angle, count, radius)`.
    #[allow(clippy::too_many_arguments)]
    fn bar(&mut self, rand: &mut Lcg, x: f64, z: f64, extent: f64, spread: f64, angle: f64, count: usize, radius: f64) {
        let c = cos(angle);
        let s = sin(angle);
        for _ in 0..count {
            let t = rand.vary(1.0);
            let u = t * extent;
            let v1 = rand.vary(0.62);
            let v2 = rand.vary(0.53);
            let v = spread * (v1 + v2 + 0.23 * sin(4.0 * t));
            let r = radius * (0.21 + 0.79 * pow(rand.next(), 2.0)) * (1.0 - 0.26 * t);
            let a = angle + rand.vary(1.25);
            self.place(rand, x + u * c - v * s, z + u * s + v * c, r, a, None);
        }
    }
}

/// `tideMarks(heightAt, place)`: three broken tide lines of shell and grit.
fn tide_marks(d: &mut Deposits, rand: &mut Lcg) {
    let h = d.height_at;
    let mut seed = Lcg::new(0xc671a4);
    let contour = |x: f64, height: f64| {
        let (mut lo, mut hi) = (127.0f64, 138.0f64);
        for _ in 0..10 {
            let z = (lo + hi) * 0.5;
            if h(x, z) > height {
                lo = z;
            } else {
                hi = z;
            }
        }
        (lo + hi) * 0.5
    };
    for level in [0.41, 0.27, 0.105] {
        let mut x = -35.6 + seed.next();
        while x < 12.0 {
            let y = level + seed.vary(0.044);
            let length = 0.54 + seed.next() * 0.88;
            let left = contour(x - length, y);
            let right = contour(x + length, y);
            let slope = (right - left) / (2.0 * length);
            let bend = seed.vary(0.29);
            let phase = seed.next() * TAU;
            let spread = 0.07 + seed.next() * 0.19;
            let dark = seed.next() < 0.66;
            let count = 38 + (44.0 * seed.next()).floor() as usize;
            for i in 0..count {
                let valve = i < 2;
                let coarse = i < 18;
                let t = seed.vary(1.0);
                let taper = 1.0 - 0.42 * t.abs();
                let u = x + length * t;
                let strand = (left + right) * 0.5 + slope * length * t + bend * (1.0 - t * t) + 0.04 * sin(7.0 * t + phase);
                let scatter = if coarse {
                    let a = seed.vary(1.0);
                    let b = seed.vary(1.0);
                    spread * (a + b - 0.45)
                } else {
                    let a = seed.vary(0.058);
                    let b = seed.vary(0.043);
                    a + b + if seed.next() < 0.23 { seed.vary(spread) } else { 0.0 }
                };
                let z = strand + scatter * taper;
                if !(127.0..=137.8).contains(&z) {
                    continue;
                }
                let r = if valve {
                    0.024 + 0.022 * seed.next()
                } else if coarse {
                    0.015 + 0.015 * seed.next() * taper
                } else {
                    0.009 + 0.008 * seed.next() * taper
                };
                let angle = atan(slope) + seed.vary(if valve { PI } else { 1.17 });
                let shape = if valve { Shape::Fluted } else if coarse { Shape::Splinter } else { Shape::Grain };
                let width = 0.75 + seed.vary(if valve { 0.13 } else { 0.18 });
                let extra = Extra { shape, width, dark: dark && !coarse, seed: Some(seed.0) };
                d.place(rand, u, z, r, angle, Some(extra));
            }
            x += 1.04 + seed.next() * 1.27;
        }
    }
}

/// `deposits(heightAt, inland, rand)`: every stone, sorted by tile.
fn deposits(height_at: HeightAt, inland: bool, rand: &mut Lcg) -> Vec<Stone> {
    let obstacles = if inland {
        Vec::new()
    } else {
        cove_piles().into_iter().chain(cove_rocks()).map(|f| [f.x, f.z, f.r]).collect()
    };
    let mut d = Deposits { height_at, inland, obstacles, stones: Vec::new(), cells: HashMap::new() };
    if inland {
        for i in 0..60 {
            let z = 9.0 + rand.next() * 71.0;
            let side = if i % 2 == 1 { -1.0 } else { 1.0 };
            let x = river_center(z) + side * (river_half_width(z) - 1.13 + rand.vary(1.81));
            let angle = PI / 2.0 + rand.vary(0.56);
            d.bar(rand, x, z, 2.48, 0.92, angle, 24, 0.153);
        }
        d.bar(rand, -9.1, 71.4, 4.9, 1.8, 1.22, 340, 0.168);
        d.bar(rand, -5.6, 72.9, 4.7, 1.74, 1.12, 229, 0.20);
        d.bar(rand, 8.3, 18.6, 5.8, 2.7, 1.3, 182, 0.23);
    } else {
        for pile in cove_piles() {
            if pile.z > 152.0 {
                d.bar(rand, pile.x, pile.z + 0.46, 1.36, 0.67, 1.12, 43, 0.125);
            }
        }
        d.bar(rand, 18.1, 164.8, 8.6, 6.3, 0.23, 540, 0.20);
        d.bar(rand, 17.1, 167.4, 4.8, 0.89, 0.51, 316, 0.137);
        d.bar(rand, 16.8, 163.4, 4.4, 1.45, -0.54, 231, 0.12);
        d.bar(rand, 20.6, 165.5, 3.5, 0.85, 1.17, 184, 0.15);
        d.bar(rand, 0.0, 242.0, 6.9, 5.3, 1.26, 325, 0.211);
        d.bar(rand, -0.46, 245.5, 2.56, 0.92, 0.35, 156, 0.146);
        d.bar(rand, 1.23, 243.5, 3.65, 0.75, 1.31, 143, 0.17);
        for _ in 0..22 {
            let x = -15.0 + rand.vary(17.0);
            let z = 152.0 + rand.vary(9.0);
            let a = rand.vary(0.76);
            d.bar(rand, x, z, 3.7, 1.35, a, 32, 0.222);
        }
        for o in cove_rocks() {
            let a = rand.vary(0.44);
            d.bar(rand, o.x, o.z - o.r, 1.26 * o.r + 0.64, 0.61, a, 20, 0.114);
        }
        for i in 0..50 {
            let x = -9.0 + rand.vary(31.0);
            let y = (if i % 3 != 0 { 0.24 } else { 0.58 }) + rand.vary(0.088);
            let (mut left, mut right) = (124.0f64, 142.0f64);
            for _ in 0..9 {
                let m = (left + right) / 2.0;
                if height_at(x, m) > y {
                    left = m;
                } else {
                    right = m;
                }
            }
            let a = rand.vary(0.34);
            d.bar(rand, x, left, 1.18, 0.39, a, 10, 0.046);
        }
        let mut tide = Lcg::new(0x318f);
        for [x, z, slope] in [[-32.7, 132.38, 0.04], [-14.72, 132.9, -0.12], [-10.84, 132.2, -0.53]] {
            for _ in 0..9 {
                let t = tide.next();
                let u = t * t * 1.53;
                let v = (tide.next() - 0.5) * (0.22 + t * 0.34);
                let r = (0.019 + 0.012 * tide.next()) * (1.0 - 0.58 * t);
                let angle = TAU * tide.next();
                d.place(rand, x + u, z + slope * u + v + 0.13 * sin(3.0 * u), r, angle, Some(Extra { shape: Shape::Chip, width: 0.78, dark: false, seed: None }));
            }
        }
        tide_marks(&mut d, rand);
    }
    let mut drift = Lcg::new(0x59c3);
    let pockets: [[f64; 2]; 4] = if inland {
        [[56.4, -1.6], [58.6, -0.47], [60.8, -1.03], [62.1, 0.16]]
    } else {
        [[162.8, 16.97], [163.83, 17.8], [164.53, 17.2], [164.89, 18.48]]
    };
    for [head, offset] in pockets {
        for _ in 0..(if inland { 52 } else { 21 }) {
            let t = pow(drift.next(), 1.4);
            let z = head + t * if inland { 1.64 } else { 0.46 };
            let bank = if inland { river_center(z) + river_half_width(z) } else { 0.0 };
            let x = bank + offset + (drift.next() - 0.5) * (if inland { 1.27 } else { 0.47 }) * (0.58 + t);
            let r = (0.015 + 0.025 * drift.next()) * (1.0 - 0.33 * t) * if inland { 2.63 } else { 1.0 };
            let angle = 0.72 + 1.67 * drift.next();
            let width = 0.57 + 0.35 * drift.next();
            d.place(rand, x, z, r, angle, Some(Extra { shape: Shape::Chip, width, dark: false, seed: Some(drift.0) }));
        }
    }
    let mut stones = d.stones;
    stones.sort_by_key(|s| s.tile);
    stones
}

/// A culling tile: an index range and its world AABB
/// (`[minX, minY, minZ, maxX, maxY, maxZ]`).
#[derive(Clone, Debug, PartialEq)]
pub struct Tile {
    pub first_index: u32,
    pub index_count: u32,
    pub bounds: [f64; 6],
}

/// An indexed world-space mesh with culling tiles (pebbles, wrack,
/// intertidal colonies).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TiledMesh {
    pub positions: Vec<f32>,
    pub colors: Vec<f32>,
    pub normals: Vec<f32>,
    pub indices: Vec<u32>,
    pub tiles: Vec<Tile>,
}

const EMPTY_BOUNDS: [f64; 6] = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];

/// `buildPebbles(heightAt, inland = false, rockField = null)`. When given,
/// `rock_field` (the 4- or 5-layer `bakeRockField` output, RGBA f32) receives
/// the stones' contact shading in place.
pub fn build_pebbles(height_at: HeightAt, inland: bool, mut rock_field: Option<&mut [f32]>) -> TiledMesh {
    let mut rand = Lcg::new(if inland { 0x61a7 } else { 0xdeb1 });
    let stones = deposits(height_at, inland, &mut rand);
    let profiles = profiles();
    let prof = |s: Shape| &profiles[s as usize];
    let layer_size = CONTACT_SIZE * CONTACT_SIZE * 4;
    let has_shore = rock_field.as_ref().is_some_and(|f| f.len() == 5 * layer_size);
    let size = match &rock_field {
        Some(_) if has_shore => CONTACT_SIZE as f64,
        Some(f) => (f.len() as f64 / 16.0).sqrt(),
        None => 0.0,
    };
    let vertex_count: usize = stones.iter().map(|s| prof(s.shape).vertices).sum();
    let mut positions = vec![0.0f32; vertex_count * 3];
    let mut colors = vec![0.0f32; positions.len()];
    let mut indices = vec![0u32; stones.iter().map(|s| prof(s.shape).indices.len()).sum()];
    let mut tiles: Vec<Tile> = Vec::new();
    let mut edge = vec![0.0f32; prof(Shape::PierCobble).outline.len()];
    let (mut next_vertex, mut next_index) = (0usize, 0usize);
    let mut cell: Option<i64> = None;
    for stone in &stones {
        let Stone { x, y, z, r, width, cos: sc, sin: ss, dx, dz, shape, base, beach, shell, extra, .. } = *stone;
        let stone_seed = rand.0;
        if let Some(Extra { seed: Some(s), .. }) = extra {
            rand.0 = s;
        }
        if cell != Some(stone.tile) {
            cell = Some(stone.tile);
            tiles.push(Tile { first_index: next_index as u32, index_count: 0, bounds: EMPTY_BOUNDS });
        }
        if let Some(field) = rock_field.as_deref_mut() {
            if !inland {
                contact(field, size, stone);
                if has_shore {
                    shore_contact(&mut field[4 * layer_size..], ContactFootprint { x, z, r, width, cos: sc, sin: ss });
                }
            }
        }
        let tile = tiles.last_mut().unwrap();
        let depth = width * (0.82 + rand.vary(0.32));
        let height = if shell { r } else if beach { 0.24 * r + 0.37 * depth } else { 0.18 * r + 0.86 * depth };
        let phase = rand.next() * TAU;
        let tilt = rand.vary(0.18);
        let shift = rand.vary(0.14);
        let tones: &[[f64; 3]] = if shell { &SHELL_TINTS } else { &MINERALS };
        let dark = extra.is_some_and(|e| e.dark);
        let color = tones[(rand.next() * if dark { 3.0 } else { tones.len() as f64 }).floor() as usize];
        let light = 0.97 + rand.vary(0.2);
        let detail_seed = rand.0;
        let split = sin(phase);
        let axis = cos(phase);
        let wear = 0.5 + 0.5 * sin(2.7 * phase + shift * 5.0);
        let p = prof(shape);
        for &local in &p.indices {
            indices[next_index] = next_vertex as u32 + local;
            next_index += 1;
        }
        for (i, &(_, _, a)) in p.outline.iter().enumerate() {
            edge[i] = (1.0 + 0.069 * sin(3.0 * a + phase) + 0.041 * sin(2.0 * a - phase)) as f32;
            if beach {
                let end = 0f64.max(sin(a + phase) - 0.57);
                edge[i] = 1.05f64.min(edge[i] as f64 - 0.49 * end + 0.047 * sin(4.0 * a + shift * 9.0)) as f32;
                if shape == Shape::Fluted {
                    edge[i] = (0.42 + 0.58 * edge[i] as f64) as f32;
                }
            } else {
                let end = 0f64.max(sin(a + phase) - 0.54);
                let side = 0f64.max(-cos(a + phase) - 0.66);
                edge[i] = (edge[i] as f64 - ((0.56 - 0.30 * wear) * end + 0.38 * side)) as f32;
            }
        }
        let mut vertex = |rand: &mut Lcg, u: f64, v: f64, h: f64, rib: f64| {
            let a = u * r;
            let b = v * width * if shell { 0.8 + 0.19 * u } else { 1.0 };
            let px = a * sc - b * ss;
            let pz = a * ss + b * sc;
            let along = u * axis + v * split;
            let across = v * axis - u * split;
            let mut exposure = h + tilt * u;
            if shell {
                let lip = 0.135 + 0.24 * (u * u + v * v) + 0.075 * u + tilt * v * 0.33;
                exposure = if h < 0.0 { h } else if h < 0.4 { 0.075 } else { lip + 0.038 * rib };
            } else if beach {
                let plane = 0.86 + 0.16 * wear + 0.26 * tilt - (0.19 + 0.23 * wear) * along;
                exposure = plane.min(exposure + 0.11 * wear * h * (1.0 - h)) - 0.174;
            } else {
                let crown = 0.76 + 0.31 * wear - (0.46 - 0.23 * wear) * along;
                let shoulder = 0.97 + 0.19 * shift + 0.39 * across + 0.18 * along;
                exposure = crown.min(shoulder).min(exposure) - 0.055 - 0.078 * wear;
            }
            let py = y + dx * px + dz * pz + exposure * height;
            let k = next_vertex * 3;
            next_vertex += 1;
            positions[k] = (x + px) as f32;
            positions[k + 2] = (z + pz) as f32;
            positions[k + 1] = if h < 0.0 && h > -0.5 {
                py.min(height_at(positions[k] as f64, positions[k + 2] as f64) - 0.06 * height)
            } else {
                py
            } as f32;
            let mut shade = light
                * (1.0 + 0.13 * rib)
                * if beach {
                    0.09 + 0.91 * 1f64.min(0f64.max(exposure + 0.022) * if shell { 3.2 } else { 2.21 }) + rand.vary(0.065)
                } else {
                    0.15 + 0.84 * 1f64.min(0f64.max(exposure + 0.066) * 1.93) + rand.vary(0.065)
                };
            let seam = if beach { 0f64.max(1.0 - 4.1 * (along - 0.29 * h + shift).abs()) } else { 0.0 };
            let mut quartz = if shell { 0.45 * 0f64.max(u) } else { seam * seam * wear * 0.21 };
            if !beach && h > 0.0 {
                let band = along + 0.37 * h + 0.12 * across * across + 3.1 * shift;
                let vein = 0f64.max(1.0 - 4.8 * band.abs());
                let stain = 0f64.max(1.0 - 4.1 * (band + 0.18).abs());
                quartz = vein * vein * (0.09 + 0.49 * wear);
                shade *= 0.91 + 0.14 * sin(band * 6.7 + phase) - 0.24 * stain;
            }
            for d in 0..3 {
                let pv = positions[k + d] as f64;
                tile.bounds[d] = tile.bounds[d].min(pv);
                tile.bounds[d + 3] = tile.bounds[d + 3].max(pv);
                colors[k + d] = 1f64.min((color[d] + (MINERALS[5][d] - color[d]) * quartz) * shade) as f32;
            }
        };
        let grit = match shape {
            Shape::PierCobble => 0.23,
            Shape::CloseCobble | Shape::Shingle => 0.53,
            _ => 1.0,
        };
        vertex(&mut rand, 0.0, 0.0, -0.69, 0.0);
        for &[radius, level] in p.rings {
            for (i, &(u, v, _)) in p.outline.iter().enumerate() {
                let lip = if shell && shape == Shape::Chip && level > 0.0 { 0.95 } else { radius };
                let d = lip * (edge[i] as f64 + grit * rand.vary(0.018));
                let rib = if shape == Shape::Fluted && level > 0.4 { (if i % 2 == 1 { 1.0 } else { -1.0 }) * (0.73 + 0.27 * u) } else { 0.0 };
                let hinge = if shape == Shape::Fluted && level == 0.53 { -0.065 } else { 0.0 };
                let h = level + grit * rand.vary(0.034);
                vertex(&mut rand, d * u + shift * level + hinge, d * v, h, rib);
            }
        }
        vertex(&mut rand, shift, 0.0, 1.0, 0.0);
        tile.index_count += p.indices.len() as u32;
        if extra.is_some() {
            rand.0 = stone_seed;
        } else if shape != base {
            rand.0 = detail_seed;
            for _ in 0..2 + 3 * (prof(base).vertices - 2) {
                rand.next();
            }
        }
    }
    let normals = compute_vertex_normals(&positions, &indices, false);
    TiledMesh { positions, colors, normals, indices, tiles }
}
