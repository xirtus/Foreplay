//! Port of `src/scene/intertidal.js` (Ultra Water, MIT, (c) 2026 Humpalumps):
//! barnacle and mussel colonies grown on the splash-zone faces of two placed
//! boulders, found by horizontal rays against the actual rock triangles.

// Faithful translation of the JS (constants, loops and NaN-sensitive comparisons).
#![allow(clippy::approx_constant)]
use super::js_math::{cos, hypot2, hypot3, sin, Lcg};
use super::pebbles::{Tile, TiledMesh};
use super::terrain::geometry::compute_vertex_normals;
use std::collections::HashMap;
use std::f64::consts::PI;

/// A rock mesh (`{ positions, indices }`).
#[derive(Clone, Copy, Debug)]
pub struct RockMeshRef<'a> {
    pub positions: &'a [f32],
    pub indices: &'a [u32],
}

#[derive(Clone, Copy, Debug)]
struct Hit {
    x: f64,
    y: f64,
    z: f64,
    nx: f64,
    ny: f64,
    nz: f64,
    radius: f64,
}

/// `rockFace({ positions, indices }, models, slot)`: the boulder in world
/// space (as `Float32Array`), its triangles binned by 10 cm height rows and the
/// per-direction strip cache of the returned closure.
struct RockFace<'a> {
    p: Vec<f32>,
    indices: &'a [u32],
    rows: Vec<Vec<usize>>,
    strips: Vec<Vec<usize>>,
    previous: Option<(f64, f64)>,
    tx: f64,
    tz: f64,
}

impl<'a> RockFace<'a> {
    fn new(mesh: RockMeshRef<'a>, models: &[f32], slot: usize) -> Self {
        let m = slot * 16;
        let md = |i: usize| models[i] as f64;
        let mut p = vec![0.0f32; mesh.positions.len()];
        for i in (0..p.len()).step_by(3) {
            let (x, y, z) = (mesh.positions[i] as f64, mesh.positions[i + 1] as f64, mesh.positions[i + 2] as f64);
            for d in 0..3 {
                let j = m + d;
                p[i + d] = (md(j) * x + md(j + 4) * y + md(j + 8) * z) as f32;
            }
            p[i + 1] = (p[i + 1] as f64 + md(m + 13)) as f32;
        }
        let indices = mesh.indices;
        let mut rows: Vec<Vec<usize>> = vec![Vec::new(); 13];
        for i in (0..indices.len()).step_by(3) {
            let y = |k: usize| p[3 * indices[k] as usize + 1] as f64;
            let (a, b, c) = (y(i), y(i + 1), y(i + 2));
            let hi = (rows.len() as f64 - 1.0).min((10.0 * a.max(b).max(c)).floor());
            let mut k = 0f64.max((10.0 * a.min(b).min(c)).floor());
            while k <= hi {
                rows[k as usize].push(i);
                k += 1.0;
            }
        }
        RockFace { p, indices, rows, strips: vec![Vec::new(); 13], previous: None, tx: md(m + 12), tz: md(m + 14) }
    }

    /// The closure `(dx, dz, offset, height) => hit | null`.
    fn surface(&mut self, dx: f64, dz: f64, offset: f64, height: f64) -> Option<Hit> {
        if self.previous != Some((dx, dz)) {
            for s in &mut self.strips {
                s.clear();
            }
            self.previous = Some((dx, dz));
        }
        let p = &self.p;
        let pf = |i: usize| p[i] as f64;
        let idx = self.indices;
        let row = (height * 10.0).floor() as usize;
        if self.strips[row].is_empty() {
            for &i in &self.rows[row] {
                let (a, b, c) = (3 * idx[i] as usize, 3 * idx[i + 1] as usize, 3 * idx[i + 2] as usize);
                let ax = dx * pf(a + 2) - dz * pf(a);
                let bx = dx * pf(b + 2) - dz * pf(b);
                let cx = dx * pf(c + 2) - dz * pf(c);
                if ax.min(bx).min(cx) > 0.38 || ax.max(bx).max(cx) < -0.38 {
                    continue;
                }
                if (dx * pf(a) + dz * pf(a + 2)).max(dx * pf(b) + dz * pf(b + 2)).max(dx * pf(c) + dz * pf(c + 2)) > 0.0 {
                    self.strips[row].push(i);
                }
            }
        }
        let (mut best, mut face) = (0.0f64, None);
        for &i in &self.strips[row] {
            let (a, b, c) = (3 * idx[i] as usize, 3 * idx[i + 1] as usize, 3 * idx[i + 2] as usize);
            let (ay, by, cy) = (pf(a + 1), pf(b + 1), pf(c + 1));
            if height < ay.min(by).min(cy) || height > ay.max(by).max(cy) {
                continue;
            }
            let ax = dx * pf(a + 2) - dz * pf(a);
            let bx = dx * pf(b + 2) - dz * pf(b);
            let cx = dx * pf(c + 2) - dz * pf(c);
            if offset < ax.min(bx).min(cx) || offset > ax.max(bx).max(cx) {
                continue;
            }
            let det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
            if det.abs() < 1e-10 {
                continue;
            }
            let u = ((offset - ax) * (cy - ay) - (cx - ax) * (height - ay)) / det;
            let v = ((bx - ax) * (height - ay) - (offset - ax) * (by - ay)) / det;
            if u < 0.0 || v < 0.0 || u + v > 1.0 {
                continue;
            }
            let r = (1.0 - u - v) * (dx * pf(a) + dz * pf(a + 2)) + u * (dx * pf(b) + dz * pf(b + 2)) + v * (dx * pf(c) + dz * pf(c + 2));
            if r > best {
                best = r;
                face = Some(i);
            }
        }
        let face = face?;
        let (a, b, c) = (3 * idx[face] as usize, 3 * idx[face + 1] as usize, 3 * idx[face + 2] as usize);
        let (ux, uy, uz) = (pf(b) - pf(a), pf(b + 1) - pf(a + 1), pf(b + 2) - pf(a + 2));
        let (vx, vy, vz) = (pf(c) - pf(a), pf(c + 1) - pf(a + 1), pf(c + 2) - pf(a + 2));
        let nx = uy * vz - uz * vy;
        let ny = uz * vx - ux * vz;
        let nz = ux * vy - uy * vx;
        let length = hypot3(nx, ny, nz);
        if nx * dx + nz * dz < 0.32 * length || ny < -0.37 * length {
            return None;
        }
        Some(Hit {
            x: self.tx + best * dx - offset * dz,
            y: height,
            z: self.tz + best * dz + offset * dx,
            nx: nx / length,
            ny: ny / length,
            nz: nz / length,
            radius: 0.0,
        })
    }
}

/// `buildIntertidal(high, models, slots)`: one tile of shells per rock slot
/// (`models` holds 16-float column-major matrices).
pub fn build_intertidal(high: RockMeshRef, models: &[f32], slots: &[usize]) -> TiledMesh {
    let mut positions: Vec<f32> = Vec::new();
    let mut colors: Vec<f64> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut tiles = Vec::new();
    for &slot in slots {
        let mut surface = RockFace::new(high, models, slot);
        let large = hypot3(models[16 * slot] as f64, models[16 * slot + 1] as f64, models[16 * slot + 2] as f64) > 4.0;
        let goal = if large { 435 } else { 925 };
        let mut random = Lcg::new(if large { 409 } else { 8199 });
        let spread = |r: &mut Lcg| r.next() + r.next() - 1.0;
        let first_index = indices.len();
        let start = positions.len();
        let mut occupied: HashMap<i64, Vec<Hit>> = HashMap::new();
        let mut count = 0;
        let mut k = 0;
        while k < 140 && count < goal {
            let a = k as f64 * 2.39996323 + spread(&mut random) * 0.38;
            k += 1;
            let dx = cos(a);
            let dz = sin(a);
            let bed = random.next() < 0.29;
            let h = if bed { 0.29 + 0.13 * spread(&mut random) } else { 0.61 + 0.43 * spread(&mut random) };
            let slope = spread(&mut random) * 0.67;
            let span = 0.10 + 0.27 * random.next();
            let breadth = 0.048 + 0.11 * random.next();
            let heading = 1.36 + spread(&mut random) * 1.25;
            let size = 0.8 + 0.36 * random.next();
            let attempts = 24 + (random.next() * 78.0).floor() as usize;
            let mut j = 0;
            while j < attempts && count < goal {
                j += 1;
                let d = spread(&mut random) * span;
                let y = h + slope * d + spread(&mut random) * breadth;
                if !(0.115..=1.22).contains(&y) {
                    continue;
                }
                let Some(mut p) = surface.surface(dx, dz, d, y) else { continue };
                let mussel = y < 0.61 && random.next() < (if bed { 0.81 } else { 0.09 });
                let r = size * if mussel { 0.023 + 0.022 * random.next() } else { 0.009 + 0.015 * random.next() };
                let radius = r * if mussel { 0.63 } else { 0.92 };
                let key = (p.x * 5.0).floor() as i64 + (p.z * 5.0).floor() as i64 * 1024;
                if occupied.get(&key).is_some_and(|cell| {
                    cell.iter().any(|q| (q.x - p.x) * (q.x - p.x) + (q.y - y) * (q.y - y) + (q.z - p.z) * (q.z - p.z) < (radius + q.radius) * (radius + q.radius))
                }) {
                    continue;
                }
                p.radius = radius;
                let mut u = ((p.x - 0.07) * 5.0).floor();
                while u <= (p.x + 0.07) * 5.0 {
                    let mut v = ((p.z - 0.07) * 5.0).floor();
                    while v <= (p.z + 0.07) * 5.0 {
                        occupied.entry(u as i64 + v as i64 * 1024).or_default().push(p);
                        v += 1.0;
                    }
                    u += 1.0;
                }
                count += 1;
                let turn = if mussel { heading + spread(&mut random) * 0.78 } else { random.next() * 6.2831853 };
                shell(&mut positions, &mut colors, &mut indices, p, mussel, r, turn, &mut random);
            }
        }
        if indices.len() == first_index {
            continue;
        }
        let mut bounds = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for (i, &v) in positions.iter().enumerate().skip(start) {
            let k = i % 3;
            bounds[k] = bounds[k].min(v as f64);
            bounds[k + 3] = bounds[k + 3].max(v as f64);
        }
        tiles.push(Tile { first_index: first_index as u32, index_count: (indices.len() - first_index) as u32, bounds });
    }
    let normals = compute_vertex_normals(&positions, &indices, false);
    TiledMesh { positions, normals, colors: colors.iter().map(|&c| c as f32).collect(), indices, tiles }
}

/// `shell({ x, y, z, nx, ny, nz }, mussel, r, turn, random)`.
#[allow(clippy::too_many_arguments)]
fn shell(positions: &mut Vec<f32>, colors: &mut Vec<f64>, indices: &mut Vec<u32>, h: Hit, mussel: bool, r: f64, turn: f64, random: &mut Lcg) {
    let Hit { x, y, z, nx, ny, nz, .. } = h;
    let q = hypot2(nx, nz);
    let ux = nz / q;
    let uz = -nx / q;
    let ct = cos(turn);
    let st = sin(turn);
    let warmth = random.next();
    let red = if mussel { 0.027 + 0.032 * warmth } else { 0.43 + 0.23 * warmth };
    let green = if mussel { 0.035 + 0.011 * warmth } else { 0.40 + 0.16 * warmth };
    let blue = if mussel { 0.061 - 0.024 * warmth } else { 0.35 + 0.064 * warmth };
    let base = (positions.len() / 3) as u32;
    let mut vertex = |u: f64, v: f64, hh: f64, light: f64| {
        let along = r * (ct * u - st * v);
        let up = r * (st * u + ct * v);
        let out = r * hh;
        positions.extend([
            (x + ux * along + uz * ny * up + nx * out) as f32,
            (y + q * up + ny * out) as f32,
            (z + uz * along - ux * ny * up + nz * out) as f32,
        ]);
        colors.extend([red * light, green * light, blue * light]);
    };
    let n: u32 = if mussel { 8 } else { 6 };
    vertex(0.0, 0.0, 0.0, 0.15);
    let height = 0.67 + 0.53 * random.next();
    let width = 0.73 + 0.26 * random.next();
    for i in 0..n {
        let angle = i as f64 * (2.0 * PI / n as f64);
        let c = cos(angle);
        let s = sin(angle);
        if mussel {
            let side = 0.44 * s * (1.0 + 0.38 * c);
            vertex(0.95 * c, side, -0.21, 0.15);
            vertex(c, side, 0.12, 0.55);
            let light = 1.23 + 0.41 * random.next();
            vertex(0.72 * c + 0.11, side * 0.58, (0.27 + 0.12 * c) * height, light);
        } else {
            let f = 0.89 + 0.19 * random.next();
            let lip = height * (0.74 + 0.25 * random.next());
            vertex(c * f, width * s * f, -0.41, 0.29);
            let light = 0.74 + 0.5 * random.next();
            vertex(c * 0.64 * f, width * s * 0.64 * f, lip, light);
            vertex(c * 0.36, width * s * 0.36, lip * 0.89, 0.39);
        }
    }
    vertex(if mussel { 0.16 } else { 0.0 }, 0.0, height * if mussel { 0.43 } else { 0.31 }, if mussel { 0.75 } else { 0.055 });
    let top = base + n * 3 + 1;
    for i in 0..n {
        let a = base + 1 + i * 3;
        let b = base + 1 + ((i + 1) % n) * 3;
        indices.extend([base, b, a, a, b, b + 1, a, b + 1, a + 1, a + 1, b + 1, b + 2, a + 1, b + 2, a + 2, a + 2, b + 2, top]);
    }
}
