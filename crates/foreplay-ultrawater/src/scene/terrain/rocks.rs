//! The basalt boulders of `src/scene/terrain.js`: the procedural rock mesh
//! (`buildRockGeometry`, `refineJoints`, `buildForegroundRock`), its LOD
//! chain (`buildRockLevels`, `rockLevel`), placement (`placeRocks`,
//! `composeTRS`, `bankRockSink`), the swash shelter maps (`buildRockMaps`) and
//! the per-patch index ranges (`rockIndices`, `copyRockViews`, `rockEyeCells`,
//! `rockEyeRange`).

use std::collections::HashMap;

use crate::scene::routes::{surf_rock_eye, track_bounds, track_pose};
use super::geometry::compute_vertex_normals;
use super::js::{self, Lcg};
use super::{derivatives::compute_surface_derivatives, Mesh};
use crate::scene::island_height::{hero_rock, island_height};
use crate::scene::noise::fbm;
use crate::water::coastal_memory::cove_rocks;

/// JS `Math.round` (half rounds up), as an integer.
#[inline]
fn js_round(x: f64) -> i64 {
    let r = x.floor();
    (if x - r >= 0.5 { r + 1.0 } else { r }) as i64
}

/// `refineJoints(verts, tris)`: split the triangles that cross a bed joint on
/// the two close-up rocks, sharing new edge midpoints across faces.
fn refine_joints(verts: &mut Vec<[f64; 3]>, tris: &[[usize; 3]]) -> Vec<[usize; 3]> {
    let split: Vec<bool> = verts
        .iter()
        .map(|&[x, y, z]| {
            let n = fbm(x * 1.4 + 3.0, z * 1.4 + y * 0.7, 5, 21);
            let bed = y + 0.24 * x - 0.17 * z + 0.11 * n;
            let joint = 0.89 * x + 0.51 * z + 0.11 * y + 0.08 * n;
            js::min_of(&[(bed - 0.56).abs(), (bed - 0.23).abs(), (bed + 0.22).abs(), (joint + 0.29).abs(), (joint - 0.41).abs()]) < 0.062
        })
        .collect();
    let base = split.len();
    let is_split = |i: usize| i < base && split[i];
    let mut edges: HashMap<usize, usize> = HashMap::new();
    let mut faces = Vec::new();
    let mut mid = |a: usize, b: usize, verts: &mut Vec<[f64; 3]>| -> usize {
        let key = a.min(b) * base + a.max(b);
        if let Some(&m) = edges.get(&key) {
            return m;
        }
        let (u, v) = (verts[a], verts[b]);
        let (x, y, z) = (u[0] + v[0], u[1] + v[1], u[2] + v[2]);
        let s = 1.0 / js::hypot3(x, y, z);
        let m = verts.len();
        verts.push([x * s, y * s, z * s]);
        edges.insert(key, m);
        m
    };
    for &tri in tris {
        let [i, j, k] = tri;
        let n = is_split(i) as u32 + is_split(j) as u32 + is_split(k) as u32;
        if n < 2 {
            faces.push(tri);
            continue;
        }
        let a = if !is_split(i) { j } else if !is_split(j) { k } else { i };
        let b = if !is_split(i) { k } else if !is_split(j) { i } else { j };
        let c = if !is_split(i) { i } else if !is_split(j) { j } else { k };
        let ab = mid(a, b, verts);
        if n == 2 {
            faces.push([a, ab, c]);
            faces.push([ab, b, c]);
            continue;
        }
        let bc = mid(b, c, verts);
        let ca = mid(c, a, verts);
        faces.extend_from_slice(&[[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]);
    }
    faces
}

/// `buildRockGeometry(detail = 19, weathered = false, refine = false)`: a
/// subdivided icosahedron displaced by fbm, with eroded bed joints when
/// weathered and baked cavity/ridge tint in the vertex colours.
pub fn build_rock_geometry(detail: usize, weathered: bool, refine: bool) -> Mesh {
    build_rock_geometry_for(detail, weathered, refine, crate::build::Build::Src)
}

/// uw5-rocks: `buildRockGeometry` of either upstream build. The live build
/// (native/realism/rocks.mjs) replaces the vertex loop with `weatherBasalt`
/// and `computeVertexNormals` with `basaltNormals`.
pub fn build_rock_geometry_for(detail: usize, weathered: bool, refine: bool, build: crate::build::Build) -> Mesh {
    let t = (1.0 + 5f64.sqrt()) / 2.0;
    let base_verts: [[f64; 3]; 12] = [
        [-1.0, t, 0.0], [1.0, t, 0.0], [-1.0, -t, 0.0], [1.0, -t, 0.0],
        [0.0, -1.0, t], [0.0, 1.0, t], [0.0, -1.0, -t], [0.0, 1.0, -t],
        [t, 0.0, -1.0], [t, 0.0, 1.0], [-t, 0.0, -1.0], [-t, 0.0, 1.0],
    ];
    let base_faces: [[usize; 3]; 20] = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    let cols = detail + 1;
    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut weld: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut add_vert = |x: f64, y: f64, z: f64, verts: &mut Vec<[f64; 3]>| -> usize {
        let l = js::hypot3(x, y, z);
        let l = if l == 0.0 { 1.0 } else { l };
        let (ux, uy, uz) = (x / l, y / l, z / l);
        let key = (js_round(ux * 1e4), js_round(uy * 1e4), js_round(uz * 1e4));
        *weld.entry(key).or_insert_with(|| {
            verts.push([ux, uy, uz]);
            verts.len() - 1
        })
    };
    let mut tris: Vec<[usize; 3]> = Vec::new();
    for [ia, ib, ic] in base_faces {
        let (a, b, c) = (base_verts[ia], base_verts[ib], base_verts[ic]);
        let mut grid: Vec<Vec<usize>> = Vec::new();
        for i in 0..=cols {
            let mut row = Vec::new();
            let u = i as f64 / cols as f64;
            let aj = [a[0] + (c[0] - a[0]) * u, a[1] + (c[1] - a[1]) * u, a[2] + (c[2] - a[2]) * u];
            let bj = [b[0] + (c[0] - b[0]) * u, b[1] + (c[1] - b[1]) * u, b[2] + (c[2] - b[2]) * u];
            let row_cols = cols - i;
            for j in 0..=row_cols {
                if j == 0 && i == cols {
                    row.push(add_vert(aj[0], aj[1], aj[2], &mut verts));
                } else {
                    let w = j as f64 / row_cols as f64;
                    row.push(add_vert(aj[0] + (bj[0] - aj[0]) * w, aj[1] + (bj[1] - aj[1]) * w, aj[2] + (bj[2] - aj[2]) * w, &mut verts));
                }
            }
            grid.push(row);
        }
        for i in 0..cols {
            for j in 0..2 * (cols - i) - 1 {
                let k = j >> 1;
                if j % 2 == 0 {
                    tris.push([grid[i][k + 1], grid[i + 1][k], grid[i][k]]);
                } else {
                    tris.push([grid[i][k + 1], grid[i + 1][k + 1], grid[i + 1][k]]);
                }
            }
        }
    }
    if refine {
        tris = refine_joints(&mut verts, &tris);
    }
    let count = verts.len();
    let mut positions = vec![0.0f32; count * 3];
    let mut colors = vec![0.0f32; count * 3];
    let pi = std::f64::consts::PI;
    if build.is_live() {
        weather_basalt(&verts, &mut positions, &mut colors, weathered, refine); // uw5-rocks
    } else {
    for i in 0..count {
        let [mut vx, mut vy, mut vz] = verts[i];
        let n = fbm(vx * 1.4 + 3.0, vz * 1.4 + vy * 0.7, 5, 21);
        let facet = fbm(vx * 3.1, vy * 3.1 + vz, 3, 5).abs();
        let crack = fbm(vx * 5.7 + vz * 1.9, vy * 5.7 - vz * 1.3, 2, 9).abs();
        let mut d = 1.0 + 0.38 * n - 0.12 * facet - (0.06 * js::max(0.12 - crack, 0.0)) / 0.12;
        let mut pocket = 0.0;
        if weathered {
            let grit = fbm(11.0 * vx - 5.0 * vz, 13.0 * vy + 4.0 * vz, 2, 123);
            let bed = vy + 0.24 * vx - 0.17 * vz + 0.11 * n + 0.018 * grit;
            let joint = 0.89 * vx + 0.51 * vz + 0.11 * vy + 0.08 * n + 0.016 * grit;
            let layer = js::min_of(&[(bed - 0.56).abs(), (bed - 0.23).abs(), (bed + 0.22).abs()]);
            let split = js::min((joint + 0.29).abs(), (joint - 0.41).abs());
            let seam = js::max(0.0, 1.0 - layer / 0.067);
            let cleft = js::max(0.0, 1.0 - split / 0.053);
            pocket = js::max(seam * (0.58 + 0.42 * facet), cleft * (0.64 + 0.36 * crack));
            d += 0.018 * grit - 0.045 * seam * seam - 0.056 * cleft * cleft;
            if refine {
                let chip = fbm(37.0 * vx + 17.0 * vz, 39.0 * vy - 13.0 * vz, 2, 72);
                let notch = js::min(1.0, js::max(0.0, (js::max(seam, cleft) - 0.46 + 0.32 * chip) * 3.5));
                let wear = js::max(seam, cleft);
                d -= notch * (0.014 + 0.019 * js::max(0.0, grit) + 0.018 * js::min(seam, cleft));
                d += wear * (0.012 * chip - 0.008 * grit.abs());
                pocket += notch * 0.44;
                let course = ((bed + 0.22) * 2.5).floor();
                let rake = 0.19 * (course * 3.7 + 0.8).sin();
                let cut = js::max_of(&[(vx + rake * vz - 0.21 * vy).abs(), (vz - 0.16 * vx + rake * vy).abs(), 0.96 * vy - 0.13 * vx]);
                let edge = (0.75 + 0.05 * (6.0 * joint + course).cos() + 0.021 * grit) / js::max(0.3, cut);
                let excess = js::max(0.0, d - edge);
                let bench = js::max(0.0, 1.0 - (bed + 0.095 + 0.043 * grit).abs() / 0.14);
                let voids = js::max(0.0, 0.46 - (grit + 0.28 * chip).abs());
                d -= 0.66 * excess + bench * (0.044 + 0.068 * voids) + 0.016 * chip.abs();
                pocket += bench * (0.18 + 0.46 * voids);
            }
        }
        vx *= d;
        vy *= d;
        vz *= d;
        vy -= (0.7 * (vy * 8.0 * pi).sin()) / (8.0 * pi);
        if vy < -0.2 {
            vy = -0.2 + (vy + 0.2) * 0.4;
        }
        positions[i * 3] = vx as f32;
        positions[i * 3 + 1] = vy as f32;
        positions[i * 3 + 2] = vz as f32;
        let c = js::min(js::max(0.78 + 0.9 * (d - 1.0), 0.42), 1.0) * (0.65 + 0.35 * js::min(crack / 0.12, 1.0)) * (1.0 - 0.25 * pocket);
        colors[i * 3] = c as f32;
        colors[i * 3 + 1] = c as f32;
        colors[i * 3 + 2] = c as f32;
    }
    }
    let indices: Vec<u32> = tris.iter().flat_map(|t| t.iter().map(|&v| v as u32)).collect();
    let normals = if build.is_live() { basalt_normals(&positions, &indices) } else { compute_vertex_normals(&positions, &indices, false) };
    let attrs = compute_surface_derivatives(&positions, Some(&normals), &indices);
    for i in 0..count {
        let edge = attrs[4 * i] as f64;
        let cavity = attrs[4 * i + 1] as f64;
        let base = colors[3 * i] as f64 * (0.52 + 0.48 * cavity);
        let salt = edge * edge * cavity * 0.16;
        colors[3 * i] = (base + salt) as f32;
        colors[3 * i + 1] = (base + salt * 0.93) as f32;
        colors[3 * i + 2] = (base + salt * 0.79) as f32;
    }
    Mesh { positions, normals, colors, indices }
}

/// `buildForegroundRock()`: the refined, weathered cut used by the surf rock
/// and the main Beach walk boulder.
pub fn build_foreground_rock() -> Mesh {
    build_rock_geometry(44, true, true)
}

/// uw5-rocks: `buildForegroundRock()` of either build.
pub fn build_foreground_rock_for(build: crate::build::Build) -> Mesh {
    build_rock_geometry_for(44, true, true, build)
}

// ---- uw5-rocks: native/realism/rocks.mjs (live build) ----

/// rocks.mjs `roundedMin(a, b, width)`: smooth minimum.
#[inline]
pub fn rounded_min(a: f64, b: f64, width: f64) -> f64 {
    let t = js::max(0.0, width - (a - b).abs());
    js::min(a, b) - 0.25 * t * t / width
}

/// rocks.mjs `weatherBasalt(verts, positions, colors, weathered, refine)`
/// as the web stage `shingle` extends it: an uneven core cut by cleaved
/// sides and a dipping cap, eased joints, broken exposed tops and a
/// continuous sole. Writes `positions` / `colors` (f32 like the JS arrays).
pub fn weather_basalt(verts: &[[f64; 3]], positions: &mut [f32], colors: &mut [f32], weathered: bool, refine: bool) {
    let groove = |distance: f64, width: f64| {
        let x = distance / width;
        let w = js::max(0.0, 1.0 - x * x);
        w * w
    };
    for (i, &[x, y, z]) in verts.iter().enumerate() {
        let n = fbm(x * 1.4 + 3.0, z * 1.4 + y * 0.7, 2, 21);
        let grain = fbm(x * 2.45 - 0.72 * z, y * 2.1 + 0.6 * z, 2, 5);
        let facet = (grain * grain + 0.026).sqrt();
        let crack = fbm(x * 5.7 + z * 1.9, y * 5.7 - z * 1.3, 2, 9).abs();
        let bed = y + 0.24 * x - 0.17 * z + 0.09 * n + 0.023 * grain;
        let joint = 0.89 * x + 0.51 * z + 0.11 * y + 0.06 * n - 0.017 * grain;
        let rake = 0.125 * crate::scene::js_math::sin(5.8 * bed + 0.9);
        let flank = (x + rake * z - 0.18 * y + 0.025).abs();
        let end = (z - 0.17 * x + 0.09 * y - 0.016).abs();
        let crown = 0.96 * y - 0.13 * x + 0.084 * z;
        let sides = -rounded_min(-flank, -end, 0.27);
        let plane = -rounded_min(-sides, -crown, 0.29);
        let width = (if refine { 0.768 } else { 0.948 }) + 0.064 * (x - z) * y + 0.036 * crate::scene::js_math::cos(5.0 * joint + 2.0 * bed);
        let core = 0.984 + 0.3 * n - 0.068 * facet + 0.025 * grain;
        let cut = rounded_min(core, width / js::max(0.35, plane), 0.19);
        let mut d = core + 0.65 * (cut - core);
        let mut pocket = 0.0;
        if weathered {
            let seam = groove(js::min_of(&[(bed - 0.56).abs(), (bed - 0.23).abs(), (bed + 0.22).abs()]), 0.085);
            let cleft = groove(js::min((joint + 0.29).abs(), (joint - 0.41).abs()), 0.074);
            let wear = fbm(5.0 * x - 2.0 * z, 6.0 * y + 2.0 * z, 2, 123);
            let bench = if refine { groove(bed + 0.095 + 0.032 * grain, 0.163) } else { 0.0 };
            d -= (0.036 + 0.012 * wear) * seam + (0.043 - 0.01 * wear) * cleft + 0.009 * seam * cleft + (0.047 + 0.014 * wear) * bench;
            pocket = js::max(seam * (0.58 + 0.42 * facet), cleft * (0.64 + 0.36 * crack)) + 0.24 * seam * cleft + 0.25 * bench;
        }
        // Web stage `shingle` (scripts/island/shingle.mjs): exposed tops break
        // along rake, cross and shoulder beds; faults and undercuts.
        let exposed = js::max(0.0, js::min(1.0, (y + 0.27) * 2.17));
        let cut_weight = exposed * exposed * (3.0 - 2.0 * exposed);
        let rake_bed = 0.84 * y - 0.36 * x + 0.35 * z;
        let cross_bed = 0.71 * x + 0.43 * y + 0.48 * z;
        let shoulder = 0.42 * x + 0.78 * y - 0.41 * z;
        let ribbed = if refine { 0.74 } else { 0.85 };
        let floor_cap = rounded_min((0.726 + 0.05 * grain) / js::max(0.31, rake_bed), (ribbed + 0.077 * grain) / js::max(0.31, cross_bed), 0.093);
        let dropped = rounded_min(floor_cap, (0.81 + 0.056 * n) / js::max(0.31, shoulder), 0.18);
        let release = groove(bed - 0.32 - 0.29 * joint + 0.077 * n, if refine { 0.069 } else { 0.14 }) * js::max(0.0, js::min(1.0, (0.32 - joint) * 1.46));
        let undercut = groove(bed + 0.11 - 0.024 * grain, 0.154) * js::max(0.0, 0.51 - 0.37 * joint + 0.31 * n);
        let slip = 0.122 * libm::tanh(5.47 * (joint - 0.15)) * js::max(0.0, bed);
        d += cut_weight * (0.89 * (rounded_min(d, dropped, 0.115) - d) + 0.051 * grain + 0.64 * slip - 0.08 * release - 0.095 * undercut);
        pocket += cut_weight * (0.56 * release + 0.47 * undercut);
        let h = y * d;
        positions[3 * i] = (x * d) as f32;
        positions[3 * i + 1] = (h - 0.6 * rounded_min(0.0, h + 0.2, 0.12)) as f32;
        positions[3 * i + 2] = (z * d) as f32;
        let c = (js::min(js::max(0.78 + 0.9 * (d - 1.0), 0.42), 1.0) * (0.65 + 0.35 * js::min(crack / 0.12, 1.0)) * (1.0 - 0.25 * pocket)) as f32;
        colors[3 * i] = c;
        colors[3 * i + 1] = c;
        colors[3 * i + 2] = c;
    }
}

/// rocks.mjs `basaltNormals(p, indices)`: Max's inverse-edge weighting,
/// accumulated in a `Float32Array` like the JS.
pub fn basalt_normals(p: &[f32], indices: &[u32]) -> Vec<f32> {
    let mut normals = vec![0.0f32; p.len()];
    for t in indices.chunks_exact(3) {
        let (a, b, c) = (3 * t[0] as usize, 3 * t[1] as usize, 3 * t[2] as usize);
        let g = |k: usize| p[k] as f64;
        let (x, y, z) = (g(b) - g(a), g(b + 1) - g(a + 1), g(b + 2) - g(a + 2));
        let (u, v, w) = (g(c) - g(a), g(c + 1) - g(a + 1), g(c + 2) - g(a + 2));
        let ab = x * x + y * y + z * z;
        let ac = u * u + v * v + w * w;
        let bc = (u - x) * (u - x) + (v - y) * (v - y) + (w - z) * (w - z);
        let scale = 1.0 / (ab * ac * bc);
        let nx = (y * w - z * v) * scale;
        let ny = (z * u - x * w) * scale;
        let nz = (x * v - y * u) * scale;
        for (k, wt) in [(a, bc), (b, ac), (c, ab)] {
            normals[k] = (normals[k] as f64 + nx * wt) as f32;
            normals[k + 1] = (normals[k + 1] as f64 + ny * wt) as f32;
            normals[k + 2] = (normals[k + 2] as f64 + nz * wt) as f32;
        }
    }
    for n in normals.chunks_exact_mut(3) {
        let k = 1.0 / js::hypot3(n[0] as f64, n[1] as f64, n[2] as f64);
        n[0] = (n[0] as f64 * k) as f32;
        n[1] = (n[1] as f64 * k) as f32;
        n[2] = (n[2] as f64 * k) as f32;
    }
    normals
}

/// One LOD level of the shared rock index pool (`{ firstIndex, count, error }`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RockLevel {
    pub first_index: u32,
    pub count: u32,
    pub error: f64,
}

/// `buildRockLevels(mesh, options)` result: `{ pool, levels, backend }`.
pub struct RockLevels {
    pub pool: Vec<u32>,
    pub levels: Vec<RockLevel>,
    pub backend: &'static str,
}

/// `buildRockLevels(mesh, options)`. Upstream this runs Gelatin's
/// `buildMeshletHierarchy` (a QEM cluster-LOD DAG, `@gelatin/engine/meshlet`)
/// and keeps whole levels of its triangle pool so the rock instances can
/// switch detail by projected error.
///
/// TODO(uw2-terrain): port `buildMeshletHierarchy` (clod.mjs + meshlet-js.mjs,
/// ~1900 lines). Until then this returns a single full-detail level holding
/// the source indices in their original order; `rockLevel` then always picks
/// level 0. Level 0 is the full mesh upstream too (asserted there), so only the
/// distant-rock triangle count differs, not the silhouette.
pub fn build_rock_levels(mesh: &Mesh) -> RockLevels {
    RockLevels {
        pool: mesh.indices.clone(),
        levels: vec![RockLevel { first_index: 0, count: mesh.indices.len() as u32, error: 0.0 }],
        backend: "full-detail (meshlet LOD not ported)",
    }
}

/// `rockLevel(levels, projectedScale, previous = -1)`: LOD with 1.35..1.8 px hysteresis.
pub fn rock_level(levels: &[RockLevel], projected_scale: f64, previous: i32) -> i32 {
    let mut k = if previous < 0 { 0 } else { previous as usize };
    while k > 0 && levels[k].error * projected_scale > 1.8 {
        k -= 1;
    }
    while k + 1 < levels.len() && levels[k + 1].error * projected_scale <= 1.35 {
        k += 1;
    }
    k as i32
}

/// A scattered rock spot from `placeRocks` (`{ x, z, y, s }`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacedRock {
    pub x: f64,
    pub z: f64,
    pub y: f64,
    pub s: f64,
}

/// `placeRocks(count, rand)`: groups of one boulder and up to three satellites
/// along the coast, keeping the cove beach clear.
pub fn place_rocks(count: usize, rand: &mut Lcg) -> Vec<PlacedRock> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < count * 6 && out.len() < count {
        i += 1;
        let a = rand.next() * std::f64::consts::PI * 2.0;
        let mut r = 150.0;
        while r < 700.0 && island_height(a.cos() * r, a.sin() * r) > 0.0 {
            r += 4.0;
        }
        r += (rand.next() - 0.6) * 40.0;
        let (x, z) = (a.cos() * r, a.sin() * r);
        let h = island_height(x, z);
        if x.abs() < 65.0 && (z - 144.0).abs() < 57.0 {
            continue;
        }
        if !(-5.0..=6.0).contains(&h) {
            continue;
        }
        let s = 1.5 + rand.next().powf(2.2) * 9.0;
        out.push(PlacedRock { x, z, y: h - s * 0.15, s });
        let mut k = 0;
        while k < 3 && out.len() < count {
            let ox = x + (rand.next() - 0.5) * s * 4.0;
            let oz = z + (rand.next() - 0.5) * s * 4.0;
            let ss = s * (0.25 + rand.next() * 0.35);
            out.push(PlacedRock { x: ox, z: oz, y: island_height(ox, oz) - ss * 0.2, s: ss });
            k += 1;
        }
    }
    out
}

/// `composeTRS(pos, eulerXYZ, scale, out, off)`: column-major TRS (intrinsic XYZ Euler).
pub fn compose_trs(pos: [f64; 3], e: [f64; 3], scale: [f64; 3], out: &mut [f32], off: usize) {
    let (cx, sx) = (e[0].cos(), e[0].sin());
    let (cy, sy) = (e[1].cos(), e[1].sin());
    let (cz, sz) = (e[2].cos(), e[2].sin());
    let (r00, r01, r02) = (cy * cz, -cy * sz, sy);
    let (r10, r11, r12) = (cx * sz + sx * sy * cz, cx * cz - sx * sy * sz, -sx * cy);
    let (r20, r21, r22) = (sx * sz - cx * sy * cz, sx * cz + cx * sy * sz, cx * cy);
    let m = [
        r00 * scale[0], r10 * scale[0], r20 * scale[0], 0.0,
        r01 * scale[1], r11 * scale[1], r21 * scale[1], 0.0,
        r02 * scale[2], r12 * scale[2], r22 * scale[2], 0.0,
        pos[0], pos[1], pos[2], 1.0,
    ];
    for (k, v) in m.iter().enumerate() {
        out[off + k] = *v as f32;
    }
}

/// `bankRockSink(heightAt, positions, model, r, sy)`: how far to sink a bank
/// stone so each eighth of its underside touches the bed; `None` when it
/// would have to swallow most of its crown.
pub fn bank_rock_sink(height_at: &dyn Fn(f64, f64) -> f64, positions: &[f32], model: &[f32], r: f64, sy: f64) -> Option<f64> {
    let mut drop = [f64::INFINITY; 8];
    let inner = (0.46 * r).powi(2);
    let outer = (0.65 * r).powi(2);
    let m = |i: usize| model[i] as f64;
    for p in positions.chunks_exact(3) {
        let (x, y, z) = (p[0] as f64, p[1] as f64, p[2] as f64);
        if y > -0.26 {
            continue;
        }
        let u = m(0) * x + m(4) * y + m(8) * z;
        let v = m(2) * x + m(6) * y + m(10) * z;
        let d = u * u + v * v;
        if d < inner || d > outer {
            continue;
        }
        let k = ((v.atan2(u) * 4.0 / std::f64::consts::PI + 0.5).floor() as i64 & 7) as usize;
        if drop[k] <= 0.0 {
            continue;
        }
        let h = m(1) * x + m(5) * y + m(9) * z + m(13);
        let bed = height_at(m(12) + u, m(14) + v);
        drop[k] = js::min(drop[k], h + 0.055 * sy - bed);
    }
    let sink = js::max(0.0, js::max_of(&drop));
    if sink <= 0.34 * sy { Some(sink) } else { None }
}

/// A circular rock footprint for the swash shelter maps (`{ x, z, r }`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShoreRock {
    pub x: f64,
    pub z: f64,
    pub r: f64,
}

/// `buildRockMaps(rocks, extent, size = 512)` result: `rg16sint` nearest two
/// rock indices per texel and the `vec4f` rock buffer `(x, z, r, 0)`.
pub struct RockMaps {
    pub idx: Vec<i16>,
    pub data: Vec<f32>,
    pub size: usize,
}

/// `buildRockMaps(rocks, extent, size)`.
pub fn build_rock_maps(rocks: &[ShoreRock], extent: f64, size: usize) -> RockMaps {
    let mut data = vec![0.0f32; rocks.len().max(1) * 4];
    for (i, r) in rocks.iter().enumerate() {
        data[i * 4] = r.x as f32;
        data[i * 4 + 1] = r.z as f32;
        data[i * 4 + 2] = r.r as f32;
    }
    let mut idx = vec![-1i16; size * size * 2];
    let texel = extent / size as f64;
    let half = size as f64 / 2.0;
    let last = size as f64 - 1.0;
    for (i, r) in rocks.iter().enumerate() {
        let reach = 4.5 * r.r + 2.0 + texel;
        let i0 = js::max(0.0, ((r.x - reach) / texel + half).floor()) as usize;
        let i1 = js::min(last, ((r.x + reach) / texel + half).ceil());
        let j0 = js::max(0.0, ((r.z - reach) / texel + half).floor()) as usize;
        let j1 = js::min(last, ((r.z + reach) / texel + half).ceil());
        if i1 < 0.0 || j1 < 0.0 {
            continue;
        }
        let (i1, j1) = (i1 as usize, j1 as usize);
        for j in j0..=j1 {
            for ii in i0..=i1 {
                let x = (ii as f64 + 0.5 - half) * texel;
                let z = (j as f64 + 0.5 - half) * texel;
                let d = js::hypot2(x - r.x, z - r.z);
                if d > reach {
                    continue;
                }
                let k = (j * size + ii) * 2;
                let q = d / r.r;
                let rank = |idx: &[i16], m: usize| {
                    if idx[k + m] < 0 {
                        f64::INFINITY
                    } else {
                        let o = rocks[idx[k + m] as usize];
                        js::hypot2(x - o.x, z - o.z) / o.r
                    }
                };
                if q < rank(&idx, 0) {
                    idx[k + 1] = idx[k];
                    idx[k] = i as i16;
                } else if q < rank(&idx, 1) {
                    idx[k + 1] = i as i16;
                }
            }
        }
    }
    RockMaps { idx, data, size }
}

/// An index range `{ firstIndex, count }`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexRange {
    pub first_index: u32,
    pub count: u32,
}

/// `rockEyeCells(hero)`: eye boxes along a fixed camera path for which the
/// back-facing triangles of a rigid close-up rock are dropped.
#[derive(Clone, Debug)]
pub struct EyeCells {
    pub start: f64,
    pub width: f64,
    pub y: f64,
    pub z: f64,
    pub cells: usize,
    pub flanks: Vec<EyeCells>,
    pub main: Vec<IndexRange>,
    pub mirror: Vec<IndexRange>,
}

impl EyeCells {
    fn new(start: f64, width: f64, y: f64, z: f64, cells: usize) -> Self {
        EyeCells { start, width, y, z, cells, flanks: Vec::new(), main: Vec::new(), mirror: Vec::new() }
    }
}

/// `rockEyeCells(hero)`.
pub fn rock_eye_cells(hero: bool) -> EyeCells {
    if hero {
        let (hx, hz) = hero_rock();
        let [x, y, z] = surf_rock_eye((hx, hz));
        return EyeCells::new(x - 1.0, 2.0, y, z, 1);
    }
    let [lo, south, hi, north] = track_bounds("Beach walk", None, 1.0).expect("Beach walk bounds");
    let rock = cove_rocks()[0];
    let mut cells = EyeCells::new(lo - 0.5, (hi - lo + 1.0) / 6.0, track_pose("Beach walk", 0.0, None, 1.0).expect("Beach walk pose").eye[1], (south + north) * 0.5, 6);
    cells.flanks = vec![
        EyeCells::new(rock.x - 1.5, 3.0, 2.8, rock.z + 6.0, 1),
        EyeCells::new(rock.x - 6.0, 3.0, 1.25, rock.z - 4.0, 1),
        EyeCells::new(rock.x + 5.0, 4.0, 1.5, rock.z - 5.0, 1),
    ];
    cells
}

/// `copyRockViews(world, pool, cursor, source, cells, mirrored)`: per eye box,
/// copy the triangles that can face some point of the (padded) box.
fn copy_rock_views(world: &[f64], pool: &mut [u16], mut cursor: usize, source: IndexRange, cells: &mut EyeCells, mirrored: bool) -> usize {
    let mut ranges = Vec::new();
    for k in 0..cells.cells {
        let first_index = cursor;
        let x = cells.start + k as f64 * cells.width;
        let y = if mirrored { -cells.y } else { cells.y };
        let end = (source.first_index + source.count) as usize;
        for i in (source.first_index as usize..end).step_by(3) {
            let (a, b, c) = (pool[i] as usize * 3, pool[i + 1] as usize * 3, pool[i + 2] as usize * 3);
            let (ax, ay, az) = (world[a], world[a + 1], world[a + 2]);
            let (bx, by, bz) = (world[b] - ax, world[b + 1] - ay, world[b + 2] - az);
            let (cx, cy, cz) = (world[c] - ax, world[c + 1] - ay, world[c + 2] - az);
            let nx = by * cz - bz * cy;
            let ny = bz * cx - bx * cz;
            let nz = bx * cy - by * cx;
            let dx = x - ax + if nx > 0.0 { cells.width + 0.25 } else { -0.25 };
            let dy = y - ay + if ny > 0.0 { 0.75 } else { -0.75 };
            let dz = cells.z - az + if nz > 0.0 { 0.75 } else { -0.75 };
            if nx * dx + ny * dy + nz * dz < 0.0 {
                continue;
            }
            pool[cursor] = pool[i];
            pool[cursor + 1] = pool[i + 1];
            pool[cursor + 2] = pool[i + 2];
            cursor += 3;
        }
        ranges.push(IndexRange { first_index: first_index as u32, count: (cursor - first_index) as u32 });
    }
    if mirrored {
        cells.mirror = ranges;
    } else {
        cells.main = ranges;
    }
    let mut flanks = std::mem::take(&mut cells.flanks);
    for flank in &mut flanks {
        cursor = copy_rock_views(world, pool, cursor, source, flank, mirrored);
    }
    cells.flanks = flanks;
    cursor
}

/// `rockEyeRange(cells, eye, seaClip, fallback)`.
pub fn rock_eye_range(cells: &EyeCells, eye: [f64; 3], sea_clip: bool, fallback: Option<IndexRange>) -> Option<IndexRange> {
    let y = if sea_clip { -cells.y } else { cells.y };
    if (eye[1] - y).abs() > 0.5 || (eye[2] - cells.z).abs() > 0.5 {
        for flank in &cells.flanks {
            if let Some(r) = rock_eye_range(flank, eye, sea_clip, None) {
                return Some(r);
            }
        }
        return fallback;
    }
    let k = ((eye[0] - cells.start) / cells.width).floor();
    let list = if sea_clip { &cells.mirror } else { &cells.main };
    if k < 0.0 {
        return fallback;
    }
    list.get(k as usize).copied().or(fallback)
}

/// Source range of a patch: a level plus the vertex span of its mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RockRange {
    pub first_index: u32,
    pub count: u32,
    pub vertex_start: usize,
    pub vertex_end: usize,
}

/// One instanced run of rocks (`rockPatches[]` upstream).
#[derive(Clone, Debug)]
pub struct RockPatch {
    pub first: usize,
    pub count: usize,
    pub scale: f64,
    /// Current LOD of the main / mirror view (-1 = none yet).
    pub main: i32,
    pub mirror: i32,
    /// Cove and surf rocks: never trade away the silhouette.
    pub fixed_surface: bool,
    pub range: RockRange,
    pub views: Option<EyeCells>,
    pub bounds: [f64; 6],
    pub mirror_range: IndexRange,
    pub track_depth: Option<f64>,
}

/// `rockIndices(positions, pool, models, patches)`: the u16 rock index buffer
/// (shared LOD pool, plus per fixed patch the above-sea copy and the eye-cell
/// copies). Fills each fixed patch's `bounds`, `mirror_range` and `views`.
pub fn rock_indices(positions: &[f32], pool: &[u32], models: &[f32], patches: &mut [RockPatch]) -> Vec<u16> {
    let nverts = positions.len() / 3;
    assert!(nverts <= 65536, "Rock vertex range exceeds uint16");
    let mut heights = vec![0.0f32; nverts];
    let mut world = vec![0.0f64; positions.len()];
    let extra: usize = patches
        .iter()
        .filter(|p| p.fixed_surface)
        .map(|p| {
            let cells = p.views.as_ref().map_or(0, |v| v.cells + v.flanks.iter().map(|f| f.cells).sum::<usize>());
            p.range.count as usize * (1 + 2 * cells)
        })
        .sum();
    let mut packed = vec![0u16; pool.len() + extra + 1];
    for (d, &s) in packed.iter_mut().zip(pool) {
        *d = s as u16;
    }
    let mut cursor = pool.len();
    for patch in patches.iter_mut().filter(|p| p.fixed_surface) {
        let r = patch.range;
        heights.fill(f32::NEG_INFINITY);
        let mut b = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for j in patch.first..patch.first + patch.count {
            let o = (j + 1) * 16;
            for k in r.vertex_start..r.vertex_end {
                let (x, y, z) = (positions[3 * k] as f64, positions[3 * k + 1] as f64, positions[3 * k + 2] as f64);
                for d in 0..3 {
                    let a = o + d;
                    let v = models[a] as f64 * x + models[a + 4] as f64 * y + models[a + 8] as f64 * z + models[a + 12] as f64;
                    if patch.views.is_some() {
                        world[k * 3 + d] = v;
                    }
                    b[d] = js::min(b[d], v - 0.02);
                    b[d + 3] = js::max(b[d + 3], v + 0.02);
                    if d == 1 {
                        heights[k] = js::max(heights[k] as f64, v) as f32;
                    }
                }
            }
        }
        patch.bounds = b;
        let first_index = cursor;
        // copyAboveSea(pool, ...): read the u32 source pool, write the u16 buffer.
        for i in (r.first_index as usize..(r.first_index + r.count) as usize).step_by(3) {
            let (a, b, c) = (pool[i] as usize, pool[i + 1] as usize, pool[i + 2] as usize);
            if js::max_of(&[heights[a] as f64, heights[b] as f64, heights[c] as f64]) < -0.02 {
                continue;
            }
            packed[cursor] = pool[i] as u16;
            packed[cursor + 1] = pool[i + 1] as u16;
            packed[cursor + 2] = pool[i + 2] as u16;
            cursor += 3;
        }
        patch.mirror_range = IndexRange { first_index: first_index as u32, count: (cursor - first_index) as u32 };
        if patch.count == 1 {
            if let Some(views) = patch.views.as_mut() {
                let main = IndexRange { first_index: r.first_index, count: r.count };
                cursor = copy_rock_views(&world, &mut packed, cursor, main, views, false);
                cursor = copy_rock_views(&world, &mut packed, cursor, patch.mirror_range, views, true);
            }
        }
    }
    packed.truncate(cursor + (cursor & 1));
    packed
}

/// `nearDepth(vp, b)`: clip W of the nearest box corner (forward depth, m).
pub fn near_depth(vp: Option<&[f32; 16]>, b: &[f64; 6]) -> f64 {
    let Some(vp) = vp else { return 0.0 };
    let v = |i: usize| vp[i] as f64;
    v(15) + v(3) * b[if v(3) < 0.0 { 3 } else { 0 }] + v(7) * b[if v(7) < 0.0 { 4 } else { 1 }] + v(11) * b[if v(11) < 0.0 { 5 } else { 2 }]
}
