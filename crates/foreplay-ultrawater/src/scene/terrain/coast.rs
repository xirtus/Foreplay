//! The island mesh's vertex/index preparation in `src/scene/terrain.js`:
//! `interleavePNCA`, `markCausticVertices`, `bakeRidgeVisibility`,
//! `copyAboveSea`, `coastRange`, `coastIndices`.

use super::derivatives::compute_surface_derivatives;
use super::geometry::{TerrainMesh, TerrainTile};
use super::js;
use super::ridge_runoff::ridge_runoff_visibility;

/// `interleavePNCA(positions, normals, colors = null)`: 9 floats per vertex
/// (position, normal, colour; white when no colours).
pub fn interleave_pnca(positions: &[f32], normals: &[f32], colors: Option<&[f32]>) -> Vec<f32> {
    let n = positions.len() / 3;
    let mut out = vec![0.0f32; n * 9];
    for i in 0..n {
        let (s, d) = (i * 3, i * 9);
        out[d..d + 3].copy_from_slice(&positions[s..s + 3]);
        out[d + 3..d + 6].copy_from_slice(&normals[s..s + 3]);
        match colors {
            Some(c) => out[d + 6..d + 9].copy_from_slice(&c[s..s + 3]),
            None => out[d + 6..d + 9].fill(1.0),
        }
    }
    out
}

/// `markCausticVertices({ positions, indices }, packed)`: green = 1 on every
/// corner of a triangle within the first 12 m of water (the coast caustic band).
pub fn mark_caustic_vertices(positions: &[f32], indices: &[u32], packed: &mut [f32]) {
    for g in (7..packed.len()).step_by(9) {
        packed[g] = 0.0;
    }
    for t in indices.chunks_exact(3) {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        let (x, y, z) = (positions[3 * a + 1] as f64, positions[3 * b + 1] as f64, positions[3 * c + 1] as f64);
        if js::min_of(&[x, y, z]) > 0.5 || js::max_of(&[x, y, z]) < -12.5 {
            continue;
        }
        packed[9 * a + 7] = 1.0;
        packed[9 * b + 7] = 1.0;
        packed[9 * c + 7] = 1.0;
    }
}

/// `bakeRidgeVisibility({ positions, indices }, packed)`: highland sky
/// visibility (Gelatin cavity over the dry mesh + baked runoff) into red.
pub fn bake_ridge_visibility(positions: &[f32], indices: &[u32], packed: &mut [f32]) {
    let nv = positions.len() / 3;
    let mut remap = vec![-1i32; nv];
    let mut n = 0usize;
    for i in 0..nv {
        if positions[3 * i + 1] > 0.0 {
            remap[i] = n as i32;
            n += 1;
        }
    }
    let mut land = vec![0.0f32; 3 * n];
    for i in 0..nv {
        if remap[i] < 0 {
            continue;
        }
        let v = 3 * remap[i] as usize;
        land[v..v + 3].copy_from_slice(&positions[3 * i..3 * i + 3]);
    }
    let mut faces = Vec::with_capacity(indices.len());
    for t in indices.chunks_exact(3) {
        let (a, b, c) = (remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]);
        if a < 0 || b < 0 || c < 0 {
            continue;
        }
        faces.extend_from_slice(&[a as u32, b as u32, c as u32]);
    }
    let attrs = compute_surface_derivatives(&land, None, &faces);
    for i in 0..nv {
        let y = positions[3 * i + 1] as f64;
        if y <= 5.0 {
            continue;
        }
        let cavity = 1.0 - attrs[4 * remap[i] as usize + 1] as f64;
        let sky = 1.0 - 0.64 * cavity * js::min((y - 5.0) / 7.0, 1.0);
        packed[9 * i + 6] = ridge_runoff_visibility(positions[3 * i] as f64, y, positions[3 * i + 2] as f64, sky) as f32;
    }
}

/// `copyAboveSea(src, first, count, heights, dst, cursor)`: keep the
/// triangles that reach above -2 cm (the mirror pass clips at sea level).
pub fn copy_above_sea(src: &[u32], first: usize, count: usize, heights: &[f32], dst: &mut [u32], mut cursor: usize) -> usize {
    for i in (first..first + count).step_by(3) {
        let (a, b, c) = (src[i], src[i + 1], src[i + 2]);
        if js::max_of(&[heights[a as usize] as f64, heights[b as usize] as f64, heights[c as usize] as f64]) < -0.02 {
            continue;
        }
        dst[cursor] = a;
        dst[cursor + 1] = b;
        dst[cursor + 2] = c;
        cursor += 3;
    }
    cursor
}

/// A sub-range of a coast tile's index stream with its own bounds (`coastRange`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoastRange {
    pub first: u32,
    pub end: u32,
    pub bounds: [f64; 6],
}

/// `coastRange(positions, packed, first, end)`.
pub fn coast_range(positions: &[f32], packed: &[u32], first: usize, end: usize) -> CoastRange {
    let mut b = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for &v in &packed[first..end] {
        let k = 3 * v as usize;
        for d in 0..3 {
            let p = positions[k + d] as f64;
            b[d] = js::min(b[d], p);
            b[d + 3] = js::max(b[d + 3], p);
        }
    }
    CoastRange {
        first: first as u32,
        end: end as u32,
        bounds: [b[0] - 0.02, b[1] - 0.02, b[2] - 0.02, b[3] + 0.02, b[4] + 0.02, b[5] + 0.02],
    }
}

/// A coast tile with its 1024-triangle sub-ranges (`main[]` / `mirror[]` of `coastIndices`).
#[derive(Clone, Debug)]
pub struct CoastTile {
    pub first_index: u32,
    pub index_count: u32,
    pub aabb: [f64; 6],
    pub ranges: Vec<CoastRange>,
}

/// `coastIndices(ter)` result.
pub struct CoastIndices {
    /// Original indices followed by the above-sea copies.
    pub packed: Vec<u32>,
    pub main: Vec<CoastTile>,
    pub mirror: Vec<CoastTile>,
}

/// `coastIndices({ positions, indices, tiles })`.
pub fn coast_indices(positions: &[f32], indices: &[u32], tiles: &[TerrainTile]) -> CoastIndices {
    let heights: Vec<f32> = positions.chunks_exact(3).map(|p| p[1]).collect();
    let mut packed = vec![0u32; indices.len() * 2];
    packed[..indices.len()].copy_from_slice(indices);
    let mut cursor = indices.len();
    let (mut main, mut mirror) = (Vec::new(), Vec::new());
    let stride = 3 * 1024;
    for t in tiles {
        let first_index = cursor;
        let (mut ranges, mut reflected) = (Vec::new(), Vec::new());
        let end = (t.first_index + t.index_count) as usize;
        let mut first = t.first_index as usize;
        while first < end {
            let stop = end.min(first + stride);
            ranges.push(coast_range(positions, &packed, first, stop));
            let start = cursor;
            cursor = copy_above_sea(indices, first, stop - first, &heights, &mut packed, cursor);
            if cursor > start {
                reflected.push(coast_range(positions, &packed, start, cursor));
            }
            first += stride;
        }
        main.push(CoastTile { first_index: t.first_index, index_count: t.index_count, aabb: t.aabb, ranges });
        if cursor > first_index {
            mirror.push(CoastTile { first_index: first_index as u32, index_count: (cursor - first_index) as u32, aabb: t.aabb, ranges: reflected });
        }
    }
    packed.truncate(cursor);
    CoastIndices { packed, main, mirror }
}

/// The island vertex buffer as the constructor builds it: interleaved, with
/// the caustic band in green and ridge visibility in red.
pub fn terrain_vertices(ter: &TerrainMesh) -> Vec<f32> {
    let mut v = interleave_pnca(&ter.positions, &ter.normals, None);
    mark_caustic_vertices(&ter.positions, &ter.indices, &mut v);
    bake_ridge_visibility(&ter.positions, &ter.indices, &mut v);
    v
}
