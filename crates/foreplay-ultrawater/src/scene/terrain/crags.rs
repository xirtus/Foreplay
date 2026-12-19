//! Port of `src/scene/crags.js`: basalt plates on the valley walls beside the
//! falls. The valley grid holds one elevation per XZ; these faces use XY so
//! rock can overhang an eroded seam or a deep alcove.

use super::js::{self, mix};
use crate::scene::noise::value_noise as noise;

#[inline]
fn saturate(x: f64) -> f64 {
    js::max(0.0, js::min(1.0, x))
}

const ACROSS: [f64; 9] = [0.0, 0.054, 0.137, 0.25, 0.47, 0.72, 0.84, 0.927, 1.0];
const UP: [f64; 10] = [0.0, 0.05, 0.121, 0.205, 0.38, 0.61, 0.78, 0.88, 0.947, 1.0];

/// `profile(heightAt, x, y)`: where the valley mesh crosses this contour.
fn profile(height_at: &dyn Fn(f64, f64) -> f64, x: f64, y: f64) -> Option<(f64, f64, f64)> {
    let r = x.abs();
    let back = -0.88 - 3.91 * saturate((r - 7.1) / 1.45);
    let front = 6.48 + 4.9 * saturate((r - 19.0) / 8.0) + 1.89 * saturate((y - 12.0) / 8.0);
    if y < 0.53 || y > height_at(x, back) - 0.09 || y < height_at(x, front) + 0.12 {
        return None;
    }
    let (mut lo, mut hi) = (back, front);
    for _ in 0..11 {
        let z = (lo + hi) * 0.5;
        if height_at(x, z) >= y {
            lo = z;
        } else {
            hi = z;
        }
    }
    Some((back, front, lo))
}

/// A tile of cliff plates (`{ firstIndex, indexCount, bounds }`, bounds f32-rounded).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CragTile {
    pub first_index: u32,
    pub index_count: u32,
    pub bounds: [f32; 6],
}

/// A fern anchor on an upward ledge (pushed into the river groves' scrub).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CragAnchor {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub yaw: f64,
    pub size: f64,
    pub height: f64,
}

/// `buildCrags(heightAt)` result.
pub struct Crags {
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub colors: Vec<f32>,
    pub indices: Vec<u32>,
    pub tiles: Vec<CragTile>,
    pub anchors: Vec<CragAnchor>,
}

#[derive(Clone)]
struct Cell {
    x: f64,
    y: f64,
    z: f64,
    bed: f64,
    join: bool,
    ao: f64,
    tint: f64,
    fans: Vec<([f64; 3], usize)>,
}

struct Ledge {
    x: f64,
    y: f64,
    z: f64,
    yaw: f64,
    area: f64,
}

/// A JS `mix(a, b, lcg())` stream (`stream(seed)`).
struct Stream(js::Lcg);
impl Stream {
    fn at(&mut self, a: f64, b: f64) -> f64 {
        mix(a, b, self.0.next())
    }
}

struct Builder<'a> {
    height_at: &'a dyn Fn(f64, f64) -> f64,
    positions: Vec<f64>,
    normals: Vec<f64>,
    colors: Vec<f64>,
    indices: Vec<u32>,
    anchors: Vec<CragAnchor>,
    range: Stream,
    plant: Stream,
}

impl Builder<'_> {
    /// `emit(p, nx, ny, nz)`: share a vertex with a fan of similar normal.
    fn emit(&mut self, p: &mut Cell, nx: f64, ny: f64, nz: f64) {
        for &(f, id) in &p.fans {
            if nx * f[0] + ny * f[1] + nz * f[2] < 0.76 {
                continue;
            }
            let j = id * 3;
            self.normals[j] += nx;
            self.normals[j + 1] += ny;
            self.normals[j + 2] += nz;
            self.indices.push(id as u32);
            return;
        }
        let id = self.positions.len() / 3;
        self.positions.extend_from_slice(&[p.x, p.y, p.z]);
        self.normals.extend_from_slice(&[nx, ny, nz]);
        self.colors.extend_from_slice(&[p.ao * p.tint, p.ao, p.ao * (2.0 - p.tint)]);
        self.indices.push(id as u32);
        p.fans.push(([nx, ny, nz], id));
    }

    /// `face(a, b, c, ledges)`.
    fn face(&mut self, cells: &mut [Option<Cell>], ia: usize, ib: usize, ic: usize, ledges: &mut Vec<Ledge>) {
        let (Some(a), Some(b), Some(c)) = (&cells[ia], &cells[ib], &cells[ic]) else { return };
        if a.join && b.join && c.join {
            return;
        }
        let (mut ib, mut ic) = (ib, ic);
        let (ax, ay, az) = (b.x - a.x, b.y - a.y, b.z - a.z);
        let (bx, by, bz) = (c.x - a.x, c.y - a.y, c.z - a.z);
        let (mut x, mut y, mut z) = (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx);
        let length = js::hypot3(x, y, z);
        if length < 1e-7 {
            return;
        }
        if z < 0.0 {
            std::mem::swap(&mut ib, &mut ic);
            x = -x;
            y = -y;
            z = -z;
        }
        x /= length;
        y /= length;
        z /= length;
        for i in [ia, ib, ic] {
            let mut p = cells[i].take().unwrap();
            self.emit(&mut p, x, y, z);
            cells[i] = Some(p);
        }
        if y > 0.68 && length > 0.07 {
            let (a, b, c) = (cells[ia].as_ref().unwrap(), cells[ib].as_ref().unwrap(), cells[ic].as_ref().unwrap());
            let u = (a.x + b.x + c.x) / 3.0;
            let h = (a.y + b.y + c.y) / 3.0;
            let v = (a.z + b.z + c.z) / 3.0;
            if u.abs() > 5.92 && h > 2.5 && h < 28.0 && h > (self.height_at)(u, v) + 0.3 {
                ledges.push(Ledge { x: u, y: h, z: v, yaw: x.atan2(z), area: length });
            }
        }
    }

    /// `slab(side, start, width, bottom, height, column)`.
    fn slab(&mut self, side: f64, start: f64, width: f64, bottom: f64, height: f64, column: f64) {
        let mut cells: Vec<Option<Cell>> = Vec::new();
        let mut ledges = Vec::new();
        let cols = ACROSS.len();
        let strike = self.range.at(-0.23, 0.31);
        let dip = self.range.at(-0.43, 0.41);
        let cleft = self.range.at(0.16, 0.43);
        let shelf = self.range.at(0.16, 0.39);
        let cant = self.range.at(-0.31, 0.25);
        let tint = self.range.at(0.91, 1.06);
        let thickness = column * self.range.at(0.35, 1.22);
        let cap = self.range.at(0.70, 1.07);
        let chip_left = self.range.at(-0.18, 0.32);
        let chip_right = self.range.at(-0.22, 0.37);
        for v in UP {
            for u in ACROSS {
                let left = js::max_of(&[0.0, chip_left - v, -chip_left - 1.0 + v]);
                let right = js::max_of(&[0.0, chip_right - 1.0 + v, -chip_right - v]);
                let r = start + width * mix(left, 1.0 - right, u);
                let h = bottom + height * v;
                let bend = 0.57 * noise(r * 0.23, h * 0.23, 79) + 0.17 * noise(r * 0.77, h * 1.26, 82) + 0.93 * (0.26 * h + 0.19 * r).sin();
                let x = side * (r + bend * saturate((r - 4.16) / 3.5) + 0.18 * noise(h, r, 94));
                let y = h + 0.82 * noise(x * 0.29, h * 0.12, 93) + 0.24 * noise(x * 0.99, h * 0.41, 65) + 0.16 * x + strike * (r - start - 0.5 * width);
                let Some((back, front, wall)) = profile(self.height_at, x, y) else {
                    cells.push(None);
                    continue;
                };
                let chip = noise(x * 2.6, y * 2.8, 163);
                let weather = noise(x * 0.93, y * 1.12, 251);
                let end = js::min(u, 1.0 - u) / cleft;
                let lip = js::min(1.0 - v, v * 0.77) / shelf;
                let cut = js::min_of(&[1.0, 0.12 + end, 0.18 + lip, -0.13 + 0.76 * end + 0.75 * lip]);
                let tip = saturate(cut + 0.15 * chip + 0.24 * weather);
                let pitch = dip * (u - 0.5) * width + cant * (v - 0.43) * height;
                let foot = saturate((y - 0.8 - 1.55 * noise(x * 0.35, 0.0, 213)) * 0.47);
                let depth = foot * (0.62 + 0.38 * saturate((r - 4.4) / 3.0)) * js::max(0.04, thickness * tip + pitch * tip + 0.34 * weather + 0.116 * chip) - 0.25 * (1.0 - foot);
                let join = u == 0.0 || v == 0.0 || u == 1.0 || v == 1.0;
                let ao = cap * (0.47 + 0.48 * tip + 0.09 * chip + 0.12 * v);
                cells.push(Some(Cell {
                    x,
                    y,
                    z: js::max(back, wall + js::min((front - wall) * 0.93, depth)),
                    bed: js::max(back, wall - 0.17),
                    join,
                    ao,
                    tint,
                    fans: Vec::new(),
                }));
            }
        }
        let n = cells.len();
        let exists = |cells: &[Option<Cell>], i: isize| i >= 0 && (i as usize) < n && cells[i as usize].is_some();
        for i in 0..n {
            if cells[i].is_none() {
                continue;
            }
            let ii = i as isize;
            let rim = cells[i].as_ref().unwrap().join
                || !exists(&cells, ii - 1)
                || !exists(&cells, ii + 1)
                || !exists(&cells, ii - cols as isize)
                || !exists(&cells, ii + cols as isize);
            if rim {
                let p = cells[i].as_mut().unwrap();
                p.join = true;
                p.z = p.bed;
                p.ao = 0.29;
            }
        }
        for step in [1isize, -1] {
            let mut i: isize = if step > 0 { 0 } else { n as isize - 1 };
            while i >= 0 && (i as usize) < n {
                let iu = i as usize;
                if let Some(p) = &cells[iu] {
                    if !p.join {
                        let (px, py, mut pz) = (p.x, p.y, p.z);
                        for q in [i - step, i - step * cols as isize] {
                            let q = cells[q as usize].as_ref().expect("interior plate cell has neighbours");
                            let rise = js::hypot2(3.6 * (px - q.x), 2.65 * (py - q.y));
                            pz = js::min(pz, q.z + 0.08 + rise);
                        }
                        cells[iu].as_mut().unwrap().z = pz;
                    }
                }
                i += step;
            }
        }
        for j in 1..UP.len() {
            for i in 1..cols {
                let k = j * cols + i;
                let (a, b, c, d) = (k - cols - 1, k - cols, k, k - 1);
                let diag = match (&cells[a], &cells[b], &cells[c], &cells[d]) {
                    (Some(ca), cb, Some(cc), cd) => match (cb, cd) {
                        (Some(cb), Some(cd)) => (ca.z - cc.z).abs() < (cb.z - cd.z).abs(),
                        _ => true,
                    },
                    _ => false,
                };
                if diag {
                    self.face(&mut cells, a, b, c, &mut ledges);
                    self.face(&mut cells, a, c, d, &mut ledges);
                } else {
                    self.face(&mut cells, a, b, d, &mut ledges);
                    self.face(&mut cells, b, c, d, &mut ledges);
                }
            }
        }
        if !ledges.is_empty() && self.plant.at(0.0, 1.0) < 0.76 {
            let p = ledges.iter().skip(1).fold(&ledges[0], |a, b| if a.z + a.area > b.z + b.area { a } else { b });
            let size = js::min(0.96, 0.24 + p.area.sqrt() * 0.64) * self.plant.at(0.74, 1.22);
            let yaw = p.yaw * 0.56 + self.plant.at(-0.41, 0.41);
            let height = size * self.plant.at(0.67, 1.15);
            self.anchors.push(CragAnchor { x: p.x, y: p.y, z: p.z, yaw, size, height });
        }
    }
}

/// `buildCrags(heightAt)`.
pub fn build_crags(height_at: &dyn Fn(f64, f64) -> f64) -> Crags {
    let mut bd = Builder {
        height_at,
        positions: Vec::new(),
        normals: Vec::new(),
        colors: Vec::new(),
        indices: Vec::new(),
        anchors: Vec::new(),
        range: Stream(js::Lcg(58712)),
        plant: Stream(js::Lcg(22611)),
    };
    let mut tiles = Vec::new();
    for side in [-1.0f64, 1.0] {
        let mut x = 4.34;
        while x < 28.0 {
            let first_index = bd.indices.len();
            let begin = bd.positions.len();
            let mut j = 0;
            while j < 3 && x < 28.0 {
                let width = bd.range.at(0.76, 3.2);
                let column = bd.range.at(0.81, 2.72);
                let mut y = -0.62 - 0.16 * side * x;
                while y < 44.0 {
                    let a = bd.range.at(1.4, 7.4);
                    let height = a * if bd.range.at(0.0, 1.0) < 0.22 { 0.42 } else { 1.0 };
                    bd.slab(side, x, width, y, height, column);
                    y += height;
                }
                x += width;
                j += 1;
            }
            if first_index == bd.indices.len() {
                continue;
            }
            let mut b = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            for i in (begin..bd.positions.len()).step_by(3) {
                let n = js::hypot3(bd.normals[i], bd.normals[i + 1], bd.normals[i + 2]);
                for k in 0..3 {
                    bd.normals[i + k] /= n;
                    b[k] = js::min(b[k], bd.positions[i + k]);
                    b[k + 3] = js::max(b[k + 3], bd.positions[i + k]);
                }
            }
            tiles.push(CragTile { first_index: first_index as u32, index_count: (bd.indices.len() - first_index) as u32, bounds: b.map(|v| v as f32) });
        }
    }
    let Builder { positions, normals, colors, indices, anchors, .. } = bd;
    // headroom(p): drop pockets right beneath a low projecting ceiling.
    let headroom = |p: &CragAnchor| {
        for t in &tiles {
            let bb = t.bounds.map(|v| v as f64);
            if p.x < bb[0] || p.x > bb[3] || p.z < bb[2] || p.z > bb[5] {
                continue;
            }
            for i in (t.first_index as usize..(t.first_index + t.index_count) as usize).step_by(3) {
                let (a, b, c) = (indices[i] as usize * 3, indices[i + 1] as usize * 3, indices[i + 2] as usize * 3);
                if p.x > js::max_of(&[positions[a], positions[b], positions[c]]) || p.x < js::min_of(&[positions[a], positions[b], positions[c]]) {
                    continue;
                }
                let (ux, uz) = (positions[b] - positions[a], positions[b + 2] - positions[a + 2]);
                let (vx, vz) = (positions[c] - positions[a], positions[c + 2] - positions[a + 2]);
                let det = ux * vz - uz * vx;
                if det.abs() < 1e-8 {
                    continue;
                }
                let (x, z) = (p.x - positions[a], p.z - positions[a + 2]);
                let u = (x * vz - z * vx) / det;
                let v = (ux * z - uz * x) / det;
                if u < 0.0 || v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let above = (1.0 - u - v) * positions[a + 1] + u * positions[b + 1] + v * positions[c + 1] - p.y;
                if above > 0.001 && above < p.height * 1.35 {
                    return false;
                }
            }
        }
        true
    };
    let anchors: Vec<CragAnchor> = anchors.into_iter().filter(|a| headroom(a)).collect();
    let f = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect::<Vec<f32>>();
    Crags { positions: f(positions), normals: f(normals), colors: f(colors), indices, tiles, anchors }
}
