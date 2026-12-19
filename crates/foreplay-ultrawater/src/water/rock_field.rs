//! Port of `src/water/rockField.js`: two 64 m waterline tiles (hero rock and
//! cove) baked from the rendered rock meshes. `bake_rock_field` intersects the
//! transformed triangles with the sea plane and stores outward normal, signed
//! distance (m) and lee per texel; `bake_wave_paths` smooths them and adds the
//! detour (eikonal excess path) and its slope. Upstream this feeds the
//! `uw-rock-boundaries` texture (`shore.rockField`), built in `src/scene/terrain.js`.
//!
//! Precision follows the JS (f64 maths, f32 where upstream stores into a
//! `Float32Array`). Parity: `tests/shore.rs`.

// Index loops and min/max chains mirror the JS line by line (and keep its
// NaN behaviour, which `clamp` would not).
#![allow(clippy::manual_clamp, clippy::needless_range_loop)]

use std::collections::HashMap;

const EXTENT: f64 = 64.0;
/// Incoming wave bearings of the hero tile and the cove tile.
pub const BEARINGS: [[f64; 2]; 2] = [[-0.966, 0.259], [-0.122, -0.993]];

#[derive(Clone, Copy, Debug)]
struct Edge {
    x: f64,
    z: f64,
    dx: f64,
    dz: f64,
    inv: f64,
    distance: f64,
}

/// `section(vertices, indices)`: waterline segments of a triangle mesh (y = 0 crossing).
fn section(v: &[f64], indices: &[u32]) -> Vec<Edge> {
    let mut edges = Vec::new();
    for tri in indices.chunks_exact(3) {
        let (mut a, mut b, mut c) = (tri[0] as usize * 3, tri[1] as usize * 3, tri[2] as usize * 3);
        let (above_a, above_b, above_c) = (v[a + 1] > 0.0, v[b + 1] > 0.0, v[c + 1] > 0.0);
        if above_a == above_b && above_b == above_c {
            continue;
        }
        // Put the lone vertex on one side of the plane first.
        if above_a == above_b {
            (a, b, c) = (c, a, b);
        } else if above_a == above_c {
            (a, b, c) = (b, c, a);
        }
        let (x, y, z) = (v[a], v[a + 1], v[a + 2]);
        if y <= 0.0 {
            std::mem::swap(&mut b, &mut c);
        }
        // Symmetric interpolation keeps shared endpoints bit-identical.
        let (yb, yc) = (v[b + 1], v[c + 1]);
        let x0 = (y * v[b] - yb * x) / (y - yb);
        let z0 = (y * v[b + 2] - yb * z) / (y - yb);
        let dx = (y * v[c] - yc * x) / (y - yc) - x0;
        let dz = (y * v[c + 2] - yc * z) / (y - yc) - z0;
        let length2 = dx * dx + dz * dz;
        if length2 > 1e-12 {
            edges.push(Edge { x: x0, z: z0, dx, dz, inv: 1.0 / length2, distance: 0.0 });
        }
    }
    edges
}

struct Rock {
    edges: Vec<Edge>,
    xmin: f64,
    xmax: f64,
    zmin: f64,
    zmax: f64,
}

fn num_cmp(a: &f64, b: &f64) -> std::cmp::Ordering {
    a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
}

/// `exposedEdges(rocks)`: clip away the parts of each outline covered by other rocks.
fn exposed_edges(rocks: &[Rock]) -> Vec<Edge> {
    let mut result = Vec::new();
    let mut cuts: Vec<f64> = Vec::new();
    let mut covered: Vec<[f64; 2]> = Vec::new();
    for (ri, rock) in rocks.iter().enumerate() {
        for edge in &rock.edges {
            let Edge { x, z, dx, dz, .. } = *edge;
            covered.clear();
            for (oi, other) in rocks.iter().enumerate() {
                if oi == ri
                    || x.max(x + dx) < other.xmin
                    || x.min(x + dx) > other.xmax
                    || z.max(z + dz) < other.zmin
                    || z.min(z + dz) > other.zmax
                {
                    continue;
                }
                cuts.clear();
                for e in &other.edges {
                    let u = e.x - x;
                    let v = e.z - z;
                    let side = dx * v - dz * u;
                    let delta = dx * e.dz - dz * e.dx;
                    if (side > 1e-9) != (side + delta > 1e-9) {
                        cuts.push((u * e.dz - v * e.dx) / delta);
                    }
                }
                cuts.sort_by(num_cmp);
                let mut k = 1;
                while k < cuts.len() {
                    let start = cuts[k - 1].max(0.0);
                    let end = cuts[k].min(1.0);
                    if end > start {
                        covered.push([start, end]);
                    }
                    k += 2;
                }
            }
            if covered.is_empty() {
                result.push(*edge);
                continue;
            }
            covered.sort_by(|a, b| num_cmp(&a[0], &b[0]));
            let mut t = 0.0f64;
            covered.push([1.0, 1.0]);
            for &[start, end] in &covered {
                let length = start - t;
                if length > 1e-8 {
                    result.push(Edge { x: x + t * dx, z: z + t * dz, dx: length * dx, dz: length * dz, inv: edge.inv / (length * length), distance: 0.0 });
                }
                t = t.max(end);
            }
        }
    }
    result
}

#[inline]
fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).min(1.0).max(0.0);
    t * t * (3.0 - 2.0 * t)
}

/// `rasterize(edges, size, inside, field, fx, fz)`: even/odd fill + lee fan (alpha).
fn rasterize(edges: &[Edge], size: usize, inside: &mut [u8], field: &mut [f32], fx: f64, fz: f64) {
    let mut rows: HashMap<i64, Vec<f64>> = HashMap::new();
    let (mut left, mut right, mut front, mut back) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for &Edge { x, z, dx, dz, .. } in edges {
        let start = 0f64.max(z.min(z + dz).ceil()) as i64;
        let end = (size as f64).min(z.max(z + dz).ceil()) as i64;
        for j in start..end {
            rows.entry(j).or_default().push(x + dx * ((j as f64 - z) / dz));
        }
        let cross = fx * z - fz * x;
        let along = fx * x + fz * z;
        let cross_end = cross + fx * dz - fz * dx;
        let along_end = along + fx * dx + fz * dz;
        left = left.min(cross).min(cross_end);
        right = right.max(cross).max(cross_end);
        front = front.min(along).min(along_end);
        back = back.max(along).max(along_end);
    }
    for (j, cuts) in rows.iter_mut() {
        cuts.sort_by(num_cmp);
        let mut k = 1;
        while k < cuts.len() {
            let l = 0f64.max(cuts[k - 1].ceil()) as i64;
            let r = (size as f64).min(cuts[k].ceil()) as i64;
            if r > l {
                let base = *j as usize * size;
                inside[base + l as usize..base + r as usize].fill(1);
            }
            k += 2;
        }
    }

    // Project the waterline onto the incoming wave tangent. The shadow fans
    // out and recovers over three obstacle widths downstream of the lee face.
    let radius = (right - left) / 2.0;
    let centre = (left + right) / 2.0;
    if radius < 1e-5 || back - front < 1e-5 {
        return;
    }
    let reach = radius * 6.0;
    let width = radius + 0.14 * reach;
    let mid = 0.5 * (front + back);
    let half_length = 0.5 * (back + reach - mid);
    let cx = fx * (mid + half_length) - fz * centre;
    let cz = fz * (mid + half_length) + fx * centre;
    let rx = fx.abs() * half_length + fz.abs() * width;
    let rz = fz.abs() * half_length + fx.abs() * width;
    let hi = (size - 1) as f64;
    let mut j = 0f64.max((cz - rz).ceil());
    while j <= hi.min(cz + rz) {
        let mut i = 0f64.max((cx - rx).ceil());
        while i <= hi.min(cx + rx) {
            let along = fx * i + fz * j;
            let behind = along - back;
            if !(along <= mid || behind > reach) {
                let side = (fx * j - fz * i - centre).abs();
                let half_width = radius + 0.14 * behind.max(0.0);
                let lee = smooth(mid, back, along) * (1.0 - smooth(radius * 0.5, reach, behind)) * (1.0 - smooth(0.43 * half_width, half_width, side));
                let k = 4 * (j as usize * size + i as usize) + 3;
                field[k] = (field[k] as f64).max(lee) as f32;
            }
            i += 1.0;
        }
        j += 1.0;
    }
}

/// `distance2(edge, x, z)`: squared distance to a segment.
#[inline]
fn distance2(e: &Edge, x: f64, z: f64) -> f64 {
    let u = x - e.x;
    let v = z - e.z;
    let t = ((u * e.dx + v * e.dz) * e.inv).min(1.0).max(0.0);
    let dx = u - e.dx * t;
    let dz = v - e.dz * t;
    dx * dx + dz * dz
}

/// JS `Math.min` (NaN-propagating).
#[inline]
fn jmin(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
}

/// `writeDistances(edges, size, inside, field)`: signed distance (m) + Sobel normal.
fn write_distances(edges: &mut [Edge], size: usize, inside: &[u8], field: &mut [f32]) {
    let cell = EXTENT / size as f64;
    let mut dist = vec![f32::INFINITY; size * size];
    let tile = 12usize;
    for j in (0..size).step_by(tile) {
        for i in (0..size).step_by(tile) {
            let end_x = size.min(i + tile);
            let end_z = size.min(j + tile);
            let x = (i + end_x - 1) as f64 / 2.0;
            let z = (j + end_z - 1) as f64 / 2.0;
            let mut nearest = f64::INFINITY;
            let mut rf = 0usize;
            for (n, edge) in edges.iter_mut().enumerate() {
                edge.distance = distance2(edge, x, z);
                if edge.distance < nearest {
                    nearest = edge.distance;
                    rf = n;
                }
            }
            let r = edges[rf];
            let t = (((x - r.x) * r.dx + (z - r.z) * r.dz) * r.inv).min(1.0).max(0.0);
            let px = r.x + r.dx * t;
            let pz = r.z + r.dz * t;
            for edge in edges.iter() {
                let ax = edge.x - px;
                let az = edge.z - pz;
                let bound = (ax.abs() + az.abs()).max((ax + edge.dx).abs() + (az + edge.dz).abs());
                if edge.distance - nearest > (tile - 1) as f64 * bound {
                    continue;
                }
                for row in j..end_z {
                    for col in i..end_x {
                        let k = row * size + col;
                        dist[k] = jmin(dist[k] as f64, distance2(edge, col as f64, row as f64)) as f32;
                    }
                }
            }
        }
    }
    for k in 0..dist.len() {
        dist[k] = ((dist[k] as f64).sqrt() * if inside[k] != 0 { -cell } else { cell }) as f32;
    }
    // Sobel smooths facet-to-facet changes without moving the zero contour.
    for j in 0..size {
        for i in 0..size {
            let k = j * size + i;
            let l = if i > 0 { k - 1 } else { k };
            let r = if i + 1 < size { k + 1 } else { k };
            let u: isize = if j > 0 { -(size as isize) } else { 0 };
            let d: isize = if j + 1 < size { size as isize } else { 0 };
            let g = |p: usize, o: isize| dist[(p as isize + o) as usize] as f64;
            let dx = g(r, u) + 2.0 * g(r, 0) + g(r, d) - g(l, u) - 2.0 * g(l, 0) - g(l, d);
            let dz = g(l, d) + 2.0 * g(k, d) + g(r, d) - g(l, u) - 2.0 * g(k, u) - g(r, u);
            let len = (dx * dx + dz * dz).sqrt();
            let ok = len != 0.0 && !len.is_nan();
            field[4 * k] = if ok { (dx / len) as f32 } else { 1.0 };
            field[4 * k + 1] = if ok { (dz / len) as f32 } else { 0.0 };
            field[4 * k + 2] = dist[k];
        }
    }
}

/// One rock mesh (`{ positions, indices }`).
#[derive(Clone, Copy)]
pub struct RockMesh<'a> {
    pub positions: &'a [f32],
    pub indices: &'a [u32],
}

/// Arguments of `bakeRockField({ positions, indices, meshes, models, spots, heroRock, size })`.
pub struct RockFieldInput<'a> {
    /// Shared mesh (`rockMesh`) used when `meshes` is `None`.
    pub base: RockMesh<'a>,
    /// Per-spot meshes (`meshes[s]`), if the terrain varies them.
    pub meshes: Option<&'a [RockMesh<'a>]>,
    /// Column-major 4x4 model matrices; spot `s` uses `models[(s + 1) * 16..]`.
    pub models: &'a [f32],
    /// `spots.length` (only the count is read).
    pub spot_count: usize,
    pub hero_rock: (f64, f64),
    /// Tile resolution (256 in the island).
    pub size: usize,
}

/// `bakeRockField(...)`: 2 layers x size² x RGBA (normal.xz, signed distance m, lee).
pub fn bake_rock_field(input: &RockFieldInput) -> Vec<f32> {
    let size = input.size;
    let stride = size * size * 4;
    let mut out = vec![0.0f32; stride * 2];
    let vlen = match input.meshes {
        Some(m) => m.iter().map(|m| m.positions.len()).max().unwrap_or(0),
        None => input.base.positions.len(),
    };
    let mut vertices = vec![0.0f64; vlen];
    let scale = size as f64 / EXTENT;
    let offset = (size as f64 - 1.0) * 0.5;
    let tiles = [
        [input.hero_rock.0, input.hero_rock.1, BEARINGS[0][0], BEARINGS[0][1]],
        [0.0, 144.0, BEARINGS[1][0], BEARINGS[1][1]],
    ];
    let models = input.models;
    let md = |i: usize| models[i] as f64;
    for (layer, &[cx, cz, fx, fz]) in tiles.iter().enumerate() {
        let field = &mut out[layer * stride..(layer + 1) * stride];
        let mut inside = vec![0u8; size * size];
        let mut rocks: Vec<Rock> = Vec::new();
        let length = fx.hypot(fz);
        for s in 0..input.spot_count {
            let mesh = match input.meshes {
                Some(m) => m[s],
                None => input.base,
            };
            let m = (s + 1) * 16;
            let (mut xmin, mut zmin, mut xmax, mut zmax) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            for k in (0..mesh.positions.len()).step_by(3) {
                let (x, y, z) = (mesh.positions[k] as f64, mesh.positions[k + 1] as f64, mesh.positions[k + 2] as f64);
                let tx = md(m) * x + md(m + 4) * y + md(m + 8) * z + md(m + 12);
                let tz = md(m + 2) * x + md(m + 6) * y + md(m + 10) * z + md(m + 14);
                vertices[k] = (tx - cx) * scale + offset;
                vertices[k + 1] = md(m + 1) * x + md(m + 5) * y + md(m + 9) * z + md(m + 13);
                vertices[k + 2] = (tz - cz) * scale + offset;
                xmin = jmin(xmin, vertices[k]);
                xmax = xmax.max(vertices[k]);
                zmin = jmin(zmin, vertices[k + 2]);
                zmax = zmax.max(vertices[k + 2]);
            }
            let lim = size as f64 - 0.5;
            if xmin > lim || zmin > lim || xmax < -0.5 || zmax < -0.5 {
                continue;
            }
            let contour = section(&vertices, mesh.indices);
            if contour.is_empty() {
                continue;
            }
            rasterize(&contour, size, &mut inside, field, fx / length, fz / length);
            rocks.push(Rock { edges: contour, xmin, xmax, zmin, zmax });
        }
        let mut edges = exposed_edges(&rocks);
        if !edges.is_empty() {
            write_distances(&mut edges, size, &inside, field);
        } else {
            for k in (2..stride).step_by(4) {
                field[k] = EXTENT as f32;
            }
        }
    }
    out
}

#[inline]
fn sign(x: f64) -> f64 {
    if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { x }
}

/// `detour(field, size, [vx, vz])`: excess eikonal path (m, 0..6) behind solids.
fn detour(field: &[f32], size: usize, [vx, vz]: [f64; 2]) -> Vec<f32> {
    let inv = 1.0 / vx.hypot(vz);
    let fx = vx * inv;
    let fz = vz * inv;
    let start_x = if vx < 0.0 { size - 1 } else { 0 };
    let start_z = if vz < 0.0 { size - 1 } else { 0 };
    let mut cost = vec![f32::INFINITY; size * size];
    for z in 0..size {
        for x in 0..size {
            let k = z * size + x;
            if (x == start_x || z == start_z) && field[k * 4 + 2] >= 0.0 {
                cost[k] = (fx * x as f64 + fz * z as f64) as f32;
            }
        }
    }
    for pass in 0..12 {
        let dx = (if pass & 1 != 0 { -1.0 } else { 1.0 }) * sign(vx);
        let dz = (if pass & 2 != 0 { -1.0 } else { 1.0 }) * sign(vz);
        let mut changed = false;
        for zi in 0..size {
            let z = if dz < 0.0 { size - 1 - zi } else { zi };
            for xi in 0..size {
                let x = if dx < 0.0 { size - 1 - xi } else { xi };
                let k = z * size + x;
                if field[k * 4 + 2] < 0.0 || x == start_x || z == start_z {
                    continue;
                }
                let a = (if x > 0 { cost[k - 1] } else { f32::INFINITY }).min(if x + 1 < size { cost[k + 1] } else { f32::INFINITY }) as f64;
                let b = (if z > 0 { cost[k - size] } else { f32::INFINITY }).min(if z + 1 < size { cost[k + size] } else { f32::INFINITY }) as f64;
                let d = (a - b).abs();
                let step = if d < 1.0 { 0.5 * (a + b + (2.0 - d * d).sqrt()) } else { a.min(b) + 1.0 };
                if step + 1e-5 < cost[k] as f64 {
                    cost[k] = step as f32;
                    changed = true;
                }
            }
        }
        if pass >= 3 && !changed {
            break;
        }
    }
    for k in 0..cost.len() {
        let excess = (cost[k] as f64 - fx * (k % size) as f64 - fz * (k / size) as f64) * EXTENT / size as f64;
        cost[k] = if excess.is_finite() { 6f64.min(0f64.max(excess - 0.001)) as f32 } else { 0.0 };
    }
    cost
}

/// `bakeWavePaths(raw, size = 256, layers = 4)`: layers 0..1 = smoothed
/// normal.xz, sdf, lee; layers 2..3 = detour (m), d(detour)/dx, d/dz; the rest
/// zero (reserved for static shading fields). Panics like the JS `RangeError`
/// when `layers < 4`.
pub fn bake_wave_paths(raw: &[f32], size: usize, layers: usize) -> Vec<f32> {
    let stride = 4 * size * size;
    assert!(layers >= 4, "Wave paths require four array layers");
    let mut result = vec![0.0f32; layers * stride];
    let kernel = [1.0f64, 4.0, 6.0, 4.0, 1.0];
    let ext_scale = size as f64 / EXTENT;
    for layer in 0..2 {
        let offset = layer * stride;
        let field = &raw[offset..offset + stride];
        let delay = detour(field, size, BEARINGS[layer]);
        for z in 0..size {
            for x in 0..size {
                let k = 4 * (z * size + x);
                let (mut nx, mut nz, mut lee, mut lag, mut sea) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for j in -2isize..=2 {
                    let row = (z as isize + j).clamp(0, size as isize - 1) as usize * size;
                    for i in -2isize..=2 {
                        let p = row + (x as isize + i).clamp(0, size as isize - 1) as usize;
                        let w = kernel[(i + 2) as usize] * kernel[(j + 2) as usize] / 256.0;
                        nx += field[p * 4] as f64 * w;
                        nz += field[p * 4 + 1] as f64 * w;
                        lee += field[p * 4 + 3] as f64 * w;
                        if field[p * 4 + 2] >= 0.0 {
                            lag += delay[p] as f64 * w;
                            sea += w;
                        }
                    }
                }
                result[offset + k] = nx as f32;
                result[offset + k + 1] = nz as f32;
                result[offset + k + 2] = field[k + 2];
                result[offset + k + 3] = lee as f32;
                result[offset + 2 * stride + k] = (lag / sea.max(0.06)) as f32;
            }
        }
        // The spatial derivative of the excess path rotates the local wave front.
        let path = offset + 2 * stride;
        for z in 2..size.saturating_sub(2) {
            for x in 2..size - 2 {
                let k = 4 * (z * size + x);
                if field[k + 2] < 0.0 {
                    continue;
                }
                for axis in 1..=2usize {
                    let step = if axis == 1 { 8 } else { 8 * size };
                    let a = if field[k - step + 2] < 0.0 { k } else { k - step };
                    let b = if field[k + step + 2] < 0.0 { k } else { k + step };
                    if a == b {
                        continue;
                    }
                    let slope = (result[path + b] as f64 - result[path + a] as f64) * ext_scale * step as f64 / (2.0 * (b as f64 - a as f64));
                    result[path + k + axis] = slope.min(1.0).max(-1.0) as f32;
                }
            }
        }
    }
    result
}

/// Terrain's `uw-rock-boundaries` texture (256² x 6 rgba16float): uploads the
/// wave-path layers (`bakeWavePaths(..., 256, 5)` in `TerrainSystem`) into the
/// first layers; layer 5 is left for the grove contacts (`uploadGroveContact`,
/// not ported here). Returns the texture and its `2d-array` view (`shore.rockField`).
pub fn upload_rock_boundaries(device: &wgpu::Device, queue: &wgpu::Queue, paths: &[f32], size: u32) -> (wgpu::Texture, wgpu::TextureView) {
    upload_rock_boundaries_layers(device, queue, paths, size, 6)
}

/// uw5-canopy: the same with `array_layers` layers (the live build allocates
/// 16: layers 6..16 hold the near pebble/wrack contact strip that the live
/// `TERRAIN_WGSL` `closeContact` samples; left zero until that bake is ported).
pub fn upload_rock_boundaries_layers(device: &wgpu::Device, queue: &wgpu::Queue, paths: &[f32], size: u32, array_layers: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("uw-rock-boundaries"),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: array_layers },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let layers = (paths.len() / (size as usize * size as usize * 4)) as u32;
    let half = crate::water::shore_map::f32_to_f16_array(paths);
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        bytemuck::cast_slice(&half),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size * 8), rows_per_image: Some(size) },
        wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
    (tex, view)
}
