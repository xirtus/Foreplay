//! Port of `src/scene/terrainGeometry.js`: the island mesh. The grid is
//! concentrated on the caldera with a coarser outer shelf; the horns, the
//! caldera rim, the western escarpment and the cove beach are refined by edge
//! splits; the deep seabed below -34 m is culled. Positions are `f32` like the
//! JS `Float32Array`, maths in `f64`.

use std::collections::HashMap;

use super::js;
use crate::scene::island_height::{island_height, ISLAND_SIZE};
use crate::scene::noise::value_noise;

/// `beachRelief(x, z, h)`: wash ridges, backwash cuts and dry ripples on the cove beach.
pub fn beach_relief(x: f64, z: f64, h: f64) -> f64 {
    let weight = js::min_of(&[(h - 0.09) * 4.0, (1.75 - h) * 2.0, (x + 43.0) * 0.4, (8.0 - x) * 0.4, (z - 124.0) * 0.5, (139.0 - z) * 0.5]);
    let weight = js::min(1.0, weight);
    if weight <= 0.0 {
        return 0.0;
    }
    let bar = value_noise(0.36 * x, 0.58 * z, 821);
    let wash = z + 0.74 * value_noise(0.21 * x, 0.15 * z, 822) + 0.21 * bar;
    let ridge = value_noise(0.4 * x, 1.7 * wash, 823);
    let cut = value_noise(1.21 * x + 0.38 * bar, 0.21 * z, 824);
    let notch = js::max(0.0, 1.0 - 3.1 * (cut + 0.11 * ridge).abs());
    let fan = js::max(0.0, 0.8 - 0.72 * bar);
    let dry = value_noise(2.3 * x - 0.49 * z, 0.73 * x + 1.9 * z, 825);
    weight * weight * (3.0 - 2.0 * weight) * (0.031 * bar + 0.023 * ridge - 0.034 * notch * fan + 0.011 * dry)
}

/// `computeVertexNormals(positions, indices, terrain = false)`: area-weighted
/// normals accumulated in a `Float32Array` (each `+=` rounds to f32).
/// `positions` is a `Float32Array` for most callers but a plain JS array
/// (`f64`) for the reef.
pub fn compute_vertex_normals<P: Copy + Into<f64>>(positions: &[P], indices: &[u32], terrain: bool) -> Vec<f32> {
    let n = positions.len() / 3;
    let mut normals = vec![0.0f32; n * 3];
    let p = |i: usize| -> f64 { positions[i].into() };
    for t in indices.chunks_exact(3) {
        let (ia, ib, ic) = (t[0] as usize * 3, t[1] as usize * 3, t[2] as usize * 3);
        let (ax, ay, az) = (p(ia), p(ia + 1), p(ia + 2));
        let (abx, aby, abz) = (p(ib) - ax, p(ib + 1) - ay, p(ib + 2) - az);
        let (acx, acy, acz) = (p(ic) - ax, p(ic + 1) - ay, p(ic + 2) - az);
        let mut nx = aby * acz - abz * acy;
        let mut ny = abz * acx - abx * acz;
        let mut nz = abx * acy - aby * acx;
        if terrain && ax.abs() > 160.0 && az > 55.0 && js::min_of(&[ay, p(ib + 1), p(ic + 1)]) > 17.0 {
            let slope = ny / (nx * nx + ny * ny + nz * nz).sqrt();
            nx *= slope;
            ny *= slope;
            nz *= slope;
        }
        for i in [ia, ib, ic] {
            js::add_f32(&mut normals[i], nx);
            js::add_f32(&mut normals[i + 1], ny);
            js::add_f32(&mut normals[i + 2], nz);
        }
    }
    for o in (0..n * 3).step_by(3) {
        let len = js::hypot3(normals[o] as f64, normals[o + 1] as f64, normals[o + 2] as f64);
        if len > 1e-8 {
            let inv = 1.0 / len;
            for k in 0..3 {
                normals[o + k] = (normals[o + k] as f64 * inv) as f32;
            }
        } else {
            normals[o] = 0.0;
            normals[o + 1] = 1.0;
            normals[o + 2] = 0.0;
        }
    }
    normals
}

/// One culling tile of the island mesh (`{ firstIndex, indexCount, aabb }`).
#[derive(Clone, Debug)]
pub struct TerrainTile {
    pub first_index: u32,
    pub index_count: u32,
    /// `[minX, minY, minZ, maxX, maxY, maxZ]`.
    pub aabb: [f64; 6],
}

/// The ground sampler returned with the mesh (`heightAt` + `heightAt.upperBound`).
/// It queries the rendered triangles, so roots never hover on steep slopes.
pub struct TerrainHeight {
    segments: usize,
    half: f64,
    east: Vec<f32>,
    north: Vec<f32>,
    positions: Vec<f32>,
    indices: Vec<u32>,
    refined: HashMap<usize, (usize, usize)>,
    ceiling: Vec<f32>,
}

/// `floaters.heightAt` = `terrain.heightAt` (with `heightAt.upperBound`).
impl crate::scene::floaters::HeightField for std::sync::Arc<TerrainHeight> {
    fn height_at(&self, x: f64, z: f64) -> f64 {
        TerrainHeight::height_at(self, x, z)
    }
    fn upper_bound(&self, x: f64, z: f64, radius: f64) -> Option<f64> {
        Some(TerrainHeight::upper_bound(self, x, z, radius))
    }
    fn has_upper_bound(&self) -> bool {
        true
    }
}

impl TerrainHeight {
    pub(crate) fn ray_geometry(&self) -> (&[f32], &[u32]) {
        (&self.positions, &self.indices)
    }


    /// `lower(axis, v)`: last grid line at or below `v`.
    fn lower(&self, axis: &[f32], v: f64) -> usize {
        let (mut lo, mut hi) = (0usize, self.segments);
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1;
            if axis[mid] as f64 <= v {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// `heightAt(x, z)`.
    pub fn height_at(&self, x: f64, z: f64) -> f64 {
        if js::max(x.abs(), z.abs()) > self.half {
            return island_height(x, z);
        }
        let cols = self.segments + 1;
        let i = self.lower(&self.east, x);
        let j = self.lower(&self.north, z);
        let pos = |k: usize| self.positions[k] as f64;
        if let Some(&(r0, r1)) = self.refined.get(&(j * cols + i)) {
            for t in (r0..r1).step_by(3) {
                let a = self.indices[t] as usize * 3;
                let b = self.indices[t + 1] as usize * 3;
                let c = self.indices[t + 2] as usize * 3;
                let bx = pos(b) - pos(a);
                let bz = pos(b + 2) - pos(a + 2);
                let cx = pos(c) - pos(a);
                let cz = pos(c + 2) - pos(a + 2);
                let px = x - pos(a);
                let pz = z - pos(a + 2);
                let area = cx * bz - bx * cz;
                let u = cx * pz - px * cz;
                let v = px * bz - bx * pz;
                if u >= -1e-9 && v >= -1e-9 && u + v <= area + 1e-9 {
                    return pos(a + 1) + (u * (pos(b + 1) - pos(a + 1)) + v * (pos(c + 1) - pos(a + 1))) / area;
                }
            }
        }
        let u = (x - self.east[i] as f64) / (self.east[i + 1] as f64 - self.east[i] as f64);
        let v = (z - self.north[j] as f64) / (self.north[j + 1] as f64 - self.north[j] as f64);
        let k = (j * cols + i) * 3 + 1;
        let a = pos(k);
        let b = pos(k + 3);
        let c = pos(k + 3 * cols);
        let d = pos(k + 3 * cols + 3);
        if u + v <= 1.0 {
            a * (1.0 - u - v) + b * u + c * v
        } else {
            d * (u + v - 1.0) + b * (1.0 - v) + c * (1.0 - u)
        }
    }

    /// `heightAt.upperBound(x, z, radius)`: highest vertex of every cell touching the square.
    pub fn upper_bound(&self, x: f64, z: f64, radius: f64) -> f64 {
        if js::max(x.abs(), z.abs()) + radius > self.half {
            return f64::INFINITY;
        }
        let cols = self.segments + 1;
        let x0 = self.lower(&self.east, x - radius);
        let x1 = self.lower(&self.east, x + radius) + 1;
        let z0 = self.lower(&self.north, z - radius);
        let z1 = self.lower(&self.north, z + radius) + 1;
        let mut top = f64::NEG_INFINITY;
        for j in z0..=z1 {
            for i in x0..=x1 {
                top = js::max(top, self.ceiling[j * cols + i] as f64);
            }
        }
        top
    }
}

/// `buildTerrain(segments)` result.
pub struct TerrainMesh {
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub indices: Vec<u32>,
    pub tiles: Vec<TerrainTile>,
    /// `aabb`: bounds of every kept triangle.
    pub aabb: [f64; 6],
    /// `aboveAabb`: bounds of the tiles that reach above -0.5 m (min y forced to -0.5).
    pub above_aabb: [f64; 6],
    pub height: TerrainHeight,
}

/// Recursion state of `buildTerrain` (the closures over `positions`, `strand`, ...).
struct Builder {
    count: usize,
    positions: Vec<f32>,
    strand: HashMap<usize, f64>,
    ridge: Vec<u8>,
    ceiling: Vec<f32>,
    midpoints: HashMap<u64, usize>,
    keep: Vec<u32>,
    cell: usize,
    min: [f64; 3],
    max: [f64; 3],
}

impl Builder {
    fn midpoint(&mut self, a: usize, b: usize, beach: bool) -> usize {
        let stride = 64 * self.count as u64;
        let key = a.min(b) as u64 * stride + a.max(b) as u64;
        if let Some(&id) = self.midpoints.get(&key) {
            return id;
        }
        let id = self.positions.len() / 3;
        let p = &self.positions;
        let x = ((p[a * 3] as f64 + p[b * 3] as f64) * 0.5) as f32;
        let z = ((p[a * 3 + 2] as f64 + p[b * 3 + 2] as f64) * 0.5) as f32;
        let y = if beach {
            let y = 0.5 * (self.strand[&a] + self.strand[&b]);
            self.strand.insert(id, y);
            y + beach_relief(x as f64, z as f64, y)
        } else {
            island_height(x as f64, z as f64)
        };
        self.positions.extend_from_slice(&[x, y as f32, z]);
        self.midpoints.insert(key, id);
        id
    }

    fn expand(&mut self, vi: usize) {
        let o = vi * 3;
        let v = [self.positions[o] as f64, self.positions[o + 1] as f64, self.positions[o + 2] as f64];
        if vi >= self.count {
            self.ceiling[self.cell] = js::max(self.ceiling[self.cell] as f64, v[1]) as f32;
        }
        for k in 0..3 {
            if v[k] < self.min[k] {
                self.min[k] = v[k];
            }
            if v[k] > self.max[k] {
                self.max[k] = v[k];
            }
        }
    }

    /// `cliff(id)`: the western escarpment facing the inner beach.
    fn cliff(&self, id: usize) -> u8 {
        let p = id * 3;
        let (x, y, z) = (self.positions[p], self.positions[p + 1], self.positions[p + 2]);
        (x > -195.0 && x < -172.0 && y > 21.0 && z > 101.0 && z < 174.0) as u8
    }

    fn detail(&self, id: usize, depth: u32, beach: bool) -> u8 {
        if beach {
            return (depth < 3 && self.strand.contains_key(&id)) as u8;
        }
        match depth {
            0 => self.ridge[id],
            1 => self.cliff(id),
            _ => 0,
        }
    }

    /// `emit(a, b, c, depth = 0, beach = false)`.
    fn emit(&mut self, mut a: usize, mut b: usize, mut c: usize, depth: u32, mut beach: bool) {
        if depth == 0 {
            beach = self.strand.contains_key(&a) || self.strand.contains_key(&b) || self.strand.contains_key(&c);
        }
        let ra = self.detail(a, depth, beach);
        let rb = self.detail(b, depth, beach);
        let rc = self.detail(c, depth, beach);
        let selected = ra + rb + rc;
        if selected < 2 {
            self.expand(a);
            self.expand(b);
            self.expand(c);
            self.keep.extend_from_slice(&[a as u32, b as u32, c as u32]);
            return;
        }
        if selected == 2 {
            if ra == 0 {
                (a, b, c) = (b, c, a);
            } else if rb == 0 {
                (a, b, c) = (c, a, b);
            }
            let m = self.midpoint(a, b, beach);
            self.emit(a, m, c, depth + 1, beach);
            self.emit(m, b, c, depth + 1, beach);
            return;
        }
        let ab = self.midpoint(a, b, beach);
        let bc = self.midpoint(b, c, beach);
        let ca = self.midpoint(c, a, beach);
        self.emit(a, ab, ca, depth + 1, beach);
        self.emit(ab, b, bc, depth + 1, beach);
        self.emit(ca, bc, c, depth + 1, beach);
        self.emit(ab, bc, ca, depth + 1, beach);
    }
}

/// `shoreAxis(p, focus)`: halve the grid step across the 64 m contact field.
fn shore_axis(p: f64, focus: f64) -> f64 {
    if p.abs() >= 450.0 {
        return p;
    }
    if p < focus - 64.0 {
        return p + 32.0 * (p + 450.0) / (450.0 + focus - 64.0);
    }
    if p > focus + 64.0 {
        return p - 32.0 * (450.0 - p) / (450.0 - focus - 64.0);
    }
    (p + focus) / 2.0
}

/// `buildTerrain(segments = 320)`.
pub fn build_terrain(segments: usize) -> TerrainMesh {
    let cols = segments + 1;
    let count = cols * cols;
    let half = ISLAND_SIZE * 0.5;
    let mut east = vec![0.0f32; cols];
    let mut north = vec![0.0f32; cols];
    for i in 0..cols {
        let t = 2.0 * i as f64 / segments as f64 - 1.0;
        let shelf = js::max(0.0, t.abs() * 4.0 - 3.0);
        let p = half * 0.5 * (t + js::sign(t) * shelf * shelf);
        east[i] = shore_axis(p, 0.0) as f32;
        north[i] = shore_axis(p, 144.0) as f32;
    }

    let mut positions = vec![0.0f32; count * 3];
    let mut ridge = vec![0u8; count];
    let mut strand: HashMap<usize, f64> = HashMap::new();
    let mut ceiling = vec![0.0f32; count];
    for j in 0..cols {
        let z = north[j] as f64;
        for i in 0..cols {
            let x = east[i] as f64;
            let id = j * cols + i;
            let o = id * 3;
            positions[o] = x as f32;
            positions[o + 1] = island_height(x, z) as f32;
            if x > -45.0 && x < 10.0 && z > 122.0 && z < 141.0 && segments == 320 {
                let h = positions[o + 1] as f64;
                strand.insert(id, h);
                positions[o + 1] = (h + beach_relief(x, z, h)) as f32;
            }
            positions[o + 2] = z as f32;
            ceiling[id] = positions[o + 1];
            let y = positions[o + 1];
            let horn = z > -20.0 && x.abs() > 150.0 && x.abs() < 235.0 && y > 11.0;
            let rim = z > -95.0 && z < 60.0 && x.abs() <= 150.0 && y > 35.0;
            if horn || rim {
                ridge[id] = 1;
            }
        }
    }

    let mut bd = Builder {
        count,
        positions,
        strand,
        ridge,
        ceiling,
        midpoints: HashMap::new(),
        keep: Vec::new(),
        cell: 0,
        min: [0.0; 3],
        max: [0.0; 3],
    };
    let mut refined: HashMap<usize, (usize, usize)> = HashMap::new();
    const TILE_N: usize = 8;
    let tile_size = segments.div_ceil(TILE_N);
    let mut tiles = Vec::new();
    let mut world = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let mut above = world;
    for tj in 0..TILE_N {
        let j0 = tj * tile_size;
        let j1 = segments.min(j0 + tile_size);
        for ti in 0..TILE_N {
            let i0 = ti * tile_size;
            let i1 = segments.min(i0 + tile_size);
            let first_index = bd.keep.len();
            bd.min = [f64::INFINITY; 3];
            bd.max = [f64::NEG_INFINITY; 3];
            for j in j0..j1 {
                for i in i0..i1 {
                    let a = j * cols + i;
                    bd.cell = a;
                    let b = a + 1;
                    let c = a + cols;
                    let d = c + 1;
                    let y = |v: usize| bd.positions[v * 3 + 1] as f64;
                    let (ya, yb, yc, yd) = (y(a), y(b), y(c), y(d));
                    let start = bd.keep.len();
                    if js::max_of(&[ya, yc, yb]) > -34.0 {
                        bd.emit(a, c, b, 0, false);
                    }
                    if js::max_of(&[yb, yc, yd]) > -34.0 {
                        bd.emit(b, c, d, 0, false);
                    }
                    if bd.keep.len() - start > 6 {
                        refined.insert(a, (start, bd.keep.len()));
                    }
                }
            }
            let index_count = bd.keep.len() - first_index;
            if index_count > 0 {
                let (mn, mx) = (bd.min, bd.max);
                tiles.push(TerrainTile { first_index: first_index as u32, index_count: index_count as u32, aabb: [mn[0], mn[1], mn[2], mx[0], mx[1], mx[2]] });
                for k in 0..3 {
                    if mn[k] < world[k] {
                        world[k] = mn[k];
                    }
                    if mx[k] > world[k + 3] {
                        world[k + 3] = mx[k];
                    }
                }
                if mx[1] > -0.5 {
                    if mn[0] < above[0] {
                        above[0] = mn[0];
                    }
                    if 0.0 < above[1] {
                        above[1] = -0.5;
                    }
                    if mn[2] < above[2] {
                        above[2] = mn[2];
                    }
                    if mx[0] > above[3] {
                        above[3] = mx[0];
                    }
                    if mx[1] > above[4] {
                        above[4] = mx[1];
                    }
                    if mx[2] > above[5] {
                        above[5] = mx[2];
                    }
                }
            }
        }
    }
    let Builder { positions, keep: indices, ceiling, .. } = bd;
    let normals = compute_vertex_normals(&positions, &indices, true);
    let height = TerrainHeight { segments, half, east, north, positions: positions.clone(), indices: indices.clone(), refined, ceiling };
    TerrainMesh { positions, normals, indices, tiles, aabb: world, above_aabb: above, height }
}
