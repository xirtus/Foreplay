// SPDX-License-Identifier: MPL-2.0
//! Rays House static-sun tier: Matsynth sun-time maps for static geometry.
//!
//! A point on static geometry under a sun that moves along its real path is lit from the
//! moment the sun rises above whatever is behind it until it sets behind something else, with
//! at most one gap while some object passes in front. Matsynth's object bake
//! (`matsynth::object::SunPath`) stores those four hour angles per season row (5 rows), so the
//! sun's shadow on any static receiver, at any time of day or year, is a table lookup with a
//! soft penumbra: **zero shadow rays per frame**, no shadow map, no aliasing, no cascades.
//! The same bake gives cosine-weighted sky visibility and a bent normal for sky light.
//!
//! Where it beats rays: static-on-static sun shadows and sky occlusion (most of a level).
//! Where rays still win: anything that moves (characters, vehicles, splats in wind), and
//! lights that are not the sun. Use [`StaticSunBake::sun_visibility`] for static receivers whose
//! sun occluders are all static, and keep Rays House shadow rays for the rest.

use foreplay_matsynth::bvh::Ray as MsRay;
use foreplay_matsynth::mesh::{v3, Mesh as MsMesh, V3};
use foreplay_matsynth::object::{cosine_dir, hammersley, Scene as MsScene, SunPath, SunTimes};
use bevy_math::Vec3;

use crate::gpu_pathtracer::GpuPathTriangle;

/// Baked sun and sky terms for a set of sample points on static geometry.
#[derive(Clone, Debug)]
pub struct StaticSunBake {
    /// Site latitude (degrees).
    pub lat_deg: f32,
    /// Sample positions (world space).
    pub points: Vec<Vec3>,
    /// Sample normals (unit).
    pub normals: Vec<Vec3>,
    /// Cosine-weighted sky visibility, `0..=1`.
    pub sky_vis: Vec<f32>,
    /// Bent normal (mean unoccluded direction, unit).
    pub bent: Vec<Vec3>,
    /// Sun-time rows per point: `[on, off, gap_on, gap_off]` hour angles for each of
    /// [`SunPath::SEASONS`] declinations.
    pub sun_times: Vec<SunTimes>,
    /// Shadow/sky rays spent once, at bake time.
    pub bake_rays: u64,
}

/// Bake settings.
#[derive(Clone, Copy, Debug)]
pub struct StaticSunBakeParams {
    /// Site latitude (degrees, north positive).
    pub lat_deg: f32,
    /// Cosine-weighted sky rays per point.
    pub sky_rays: u32,
    /// Offset along the normal before tracing (metres).
    pub bias_m: f32,
}

impl Default for StaticSunBakeParams {
    fn default() -> Self {
        Self { lat_deg: 45.0, sky_rays: 64, bias_m: 1e-3 }
    }
}

#[inline]
fn to_ms(v: Vec3) -> V3 {
    v3(v.x, v.y, v.z)
}

#[inline]
fn from_ms(v: V3) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

/// Build Matsynth's BVH scene from Rays House triangles (world space, unwelded).
#[must_use]
pub fn matsynth_scene_from_triangles(triangles: &[GpuPathTriangle]) -> MsScene {
    let mut mesh = MsMesh::default();
    for t in triangles {
        let base = mesh.pos.len() as u32;
        for (p, n) in [(t.p0, t.n0), (t.p1, t.n1), (t.p2, t.n2)] {
            mesh.pos.push(v3(p[0], p[1], p[2]));
            mesh.nrm.push(v3(n[0], n[1], n[2]).norm());
            mesh.uv.push([0.0, 0.0]);
        }
        mesh.tris.push([base, base + 1, base + 2]);
    }
    MsScene::new(vec![mesh])
}

/// Bake sky visibility, bent normal and sun-time rows at `samples` (`(position, normal)`)
/// against every triangle in `occluders`.
#[must_use]
pub fn bake_static_sun(
    occluders: &[GpuPathTriangle],
    samples: &[(Vec3, Vec3)],
    params: StaticSunBakeParams,
) -> StaticSunBake {
    let scene = matsynth_scene_from_triangles(occluders);
    let path = SunPath::new(params.lat_deg);
    let mut rays = 0u64;
    let mut out = StaticSunBake {
        lat_deg: params.lat_deg,
        points: Vec::with_capacity(samples.len()),
        normals: Vec::with_capacity(samples.len()),
        sky_vis: Vec::with_capacity(samples.len()),
        bent: Vec::with_capacity(samples.len()),
        sun_times: Vec::with_capacity(samples.len()),
        bake_rays: 0,
    };
    for (i, &(p, n)) in samples.iter().enumerate() {
        let n = n.normalize_or_zero();
        let o = to_ms(p + n * params.bias_m);
        let nm = to_ms(n);
        let mut open = 0u32;
        let mut bent = V3::default();
        let rot = ((i as f32 * 0.618_034).fract(), (i as f32 * 0.414_214).fract());
        for k in 0..params.sky_rays {
            let (u1, u2) = hammersley(k, params.sky_rays, rot.0, rot.1);
            let d = cosine_dir(nm, u1, u2);
            rays += 1;
            if scene.trace(&MsRay { o, d }, 1e4).is_none() {
                open += 1;
                bent += d;
            }
        }
        let vis = open as f32 / params.sky_rays.max(1) as f32;
        let bent = if open > 0 { from_ms(bent).normalize_or(n) } else { n };

        let mut times: SunTimes = [0.0; 4 * SunPath::SEASONS];
        for (row, &dec) in SunPath::DECS.iter().enumerate() {
            let mut lit = |s: V3| {
                rays += 1;
                scene.trace(&MsRay { o, d: s }, 1e4).is_none()
            };
            let (t, _) = path.times(dec, &mut lit);
            times[4 * row..4 * row + 4].copy_from_slice(&t);
        }

        out.points.push(p);
        out.normals.push(n);
        out.sky_vis.push(vis);
        out.bent.push(bent);
        out.sun_times.push(times);
    }
    out.bake_rays = rays;
    out
}

impl StaticSunBake {
    /// Direction to the sun at declination `dec` and hour angle `hour` (radians) for this site.
    #[must_use]
    pub fn sun_dir(&self, dec: f32, hour: f32) -> Vec3 {
        from_ms(SunPath::new(self.lat_deg).dir(dec, hour))
    }

    /// Sun visibility (`0..=1`, soft-edged) of sample `i`: no rays.
    #[must_use]
    pub fn sun_visibility(&self, i: usize, dec: f32, hour: f32) -> f32 {
        SunPath::lookup(&self.sun_times[i], dec, hour)
    }

    /// Bytes per sample at full `f32` precision (sun rows + sky vis + bent normal).
    #[must_use]
    pub const fn bytes_per_sample() -> usize {
        (4 * SunPath::SEASONS + 1 + 3) * 4
    }
}

// ---------------------------------------------------------------------------------------------
// Live renderer tier: a sparse world grid of baked cells the GPU can look up per pixel.

/// Empty-slot marker in [`StaticSunCellGpu::key`]`[3]`.
pub const STATIC_SUN_EMPTY: u32 = 0xFFFF_FFFF;
/// Linear-probe limit (CPU insert and GPU lookup use the same bound).
pub const STATIC_SUN_MAX_PROBE: u32 = 32;

/// One baked cell as the GPU reads it (128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct StaticSunCellGpu {
    /// `[ix, iy, iz, normal_bin]` (cell coords as `i32` bits); `[3] == STATIC_SUN_EMPTY` = empty.
    pub key: [u32; 4],
    /// Baked sample point (world) in `xyz`.
    pub rep_point: [f32; 4],
    /// Sun-time rows `[on, off, gap_on, gap_off]` per season.
    pub rows: [[f32; 4]; SunPath::SEASONS],
    /// `[sky_vis, bent.x, bent.y, bent.z]`.
    pub sky_bent: [f32; 4],
}

/// Dominant-axis normal bin (`axis * 2 + negative`), so the two faces of a thin wall bake apart.
#[must_use]
pub fn normal_bin(n: Vec3) -> u32 {
    let a = n.abs();
    let (axis, c) = if a.x >= a.y && a.x >= a.z {
        (0, n.x)
    } else if a.y >= a.z {
        (1, n.y)
    } else {
        (2, n.z)
    };
    axis * 2 + u32::from(c < 0.0)
}

/// Hash shared by the CPU insert and the WGSL lookup.
#[must_use]
pub fn static_sun_hash(k: [i32; 3], bin: u32) -> u32 {
    let mut h = (k[0] as u32).wrapping_mul(73_856_093)
        ^ (k[1] as u32).wrapping_mul(19_349_663)
        ^ (k[2] as u32).wrapping_mul(83_492_791)
        ^ bin.wrapping_mul(2_654_435_761);
    // murmur3 finaliser: spreads structured keys across the low (masked) bits.
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^ (h >> 16)
}

/// Sparse grid of baked static-sun cells for [`super::pipeline::RayPipeline`].
///
/// Each occupied cell (cell coords + normal bin) holds one baked sample on the static surface
/// nearest the cell centre. The renderer blends the 8 surrounding cells' sun visibility
/// (trilinear, renormalised over cells that exist and lie on the pixel's surface plane), so
/// shadows are soft at the cell scale. Pick `cell_m` for the far field (0.25-1 m).
#[derive(Clone, Debug)]
pub struct StaticSunGrid {
    /// Cell edge (metres).
    pub cell_m: f32,
    /// Site latitude (degrees).
    pub lat_deg: f32,
    /// Open-addressed table, power-of-two length.
    pub table: Vec<StaticSunCellGpu>,
    /// Occupied cells.
    pub cells: usize,
    /// Rays spent once at bake time.
    pub bake_rays: u64,
}

/// World-space triangles of draw items (their `model_matrix` applied) for baking.
#[must_use]
pub fn triangles_from_draw_items(items: &[crate::wgpu_backend::HardwareDrawItem3D]) -> Vec<GpuPathTriangle> {
    let mut out = Vec::new();
    for it in items {
        let m = it.model_matrix;
        let nm = m.inverse().transpose();
        for tri in it.indices.chunks_exact(3) {
            let (Some(a), Some(b), Some(c)) = (
                it.vertices.get(tri[0] as usize),
                it.vertices.get(tri[1] as usize),
                it.vertices.get(tri[2] as usize),
            ) else {
                continue;
            };
            let p = |v: &crate::wgpu_backend::HardwareVertex3D| {
                let w = m.transform_point3(Vec3::from_array(v.position));
                [w.x, w.y, w.z, 1.0]
            };
            let n = |v: &crate::wgpu_backend::HardwareVertex3D| {
                let w = nm.transform_vector3(Vec3::from_array(v.normal)).normalize_or_zero();
                [w.x, w.y, w.z, 0.0]
            };
            out.push(GpuPathTriangle {
                p0: p(a),
                p1: p(b),
                p2: p(c),
                n0: n(a),
                n1: n(b),
                n2: n(c),
                albedo: it.albedo_color,
                ..Default::default()
            });
        }
    }
    out
}

impl StaticSunGrid {
    /// Bake the grid over `static_tris` (they are both receivers and occluders).
    #[must_use]
    pub fn bake(static_tris: &[GpuPathTriangle], cell_m: f32, params: StaticSunBakeParams) -> Self {
        use std::collections::HashMap;
        let cell_m = cell_m.max(1e-3);
        let inv = 1.0 / cell_m;
        // Per key: (distance to cell centre, point, face normal).
        let mut best: HashMap<([i32; 3], u32), (f32, Vec3, Vec3)> = HashMap::new();
        for t in static_tris {
            let a = Vec3::new(t.p0[0], t.p0[1], t.p0[2]);
            let b = Vec3::new(t.p1[0], t.p1[1], t.p1[2]);
            let c = Vec3::new(t.p2[0], t.p2[1], t.p2[2]);
            let cr = (b - a).cross(c - a);
            let area = 0.5 * cr.length();
            if area <= 1e-10 {
                continue;
            }
            let n = cr / (2.0 * area);
            let bin = normal_bin(n);
            // ~16 samples per cell face so every touched cell gets one close to its centre.
            let count = ((area * inv * inv * 16.0).ceil() as u32).clamp(3, 1 << 16);
            for k in 0..count {
                let (mut u, mut v) = hammersley(k, count, 0.0, 0.0);
                if u + v > 1.0 {
                    u = 1.0 - u;
                    v = 1.0 - v;
                }
                let p = a + (b - a) * u + (c - a) * v;
                let g = p * inv;
                let key = [g.x.floor() as i32, g.y.floor() as i32, g.z.floor() as i32];
                let centre = (Vec3::new(key[0] as f32, key[1] as f32, key[2] as f32) + 0.5) * cell_m;
                let d = (p - centre).length_squared();
                let e = best.entry((key, bin)).or_insert((f32::MAX, p, n));
                if d < e.0 {
                    *e = (d, p, n);
                }
            }
        }
        let mut keys: Vec<_> = best.into_iter().collect();
        keys.sort_by_key(|(k, _)| *k);
        let samples: Vec<(Vec3, Vec3)> = keys.iter().map(|(_, (_, p, n))| (*p, *n)).collect();
        let baked = bake_static_sun(static_tris, &samples, params);

        let cap = (keys.len() * 2).next_power_of_two().max(64);
        let mask = (cap - 1) as u32;
        let empty = StaticSunCellGpu { key: [0, 0, 0, STATIC_SUN_EMPTY], ..Default::default() };
        let mut table = vec![empty; cap];
        for (i, ((k, bin), _)) in keys.iter().enumerate() {
            let mut slot = static_sun_hash(*k, *bin) & mask;
            let mut placed = false;
            for _ in 0..STATIC_SUN_MAX_PROBE {
                if table[slot as usize].key[3] == STATIC_SUN_EMPTY {
                    let mut rows = [[0.0; 4]; SunPath::SEASONS];
                    for (r, row) in rows.iter_mut().enumerate() {
                        row.copy_from_slice(&baked.sun_times[i][4 * r..4 * r + 4]);
                    }
                    let p = baked.points[i];
                    let bn = baked.bent[i];
                    table[slot as usize] = StaticSunCellGpu {
                        key: [k[0] as u32, k[1] as u32, k[2] as u32, *bin],
                        rep_point: [p.x, p.y, p.z, 0.0],
                        rows,
                        sky_bent: [baked.sky_vis[i], bn.x, bn.y, bn.z],
                    };
                    placed = true;
                    break;
                }
                slot = (slot + 1) & mask;
            }
            assert!(placed, "static sun table probe overflow");
        }
        Self { cell_m, lat_deg: params.lat_deg, table, cells: keys.len(), bake_rays: baked.bake_rays }
    }

    /// Direction to the sun (unit) at declination `dec`, hour angle `hour`.
    #[must_use]
    pub fn sun_dir(&self, dec: f32, hour: f32) -> Vec3 {
        from_ms(SunPath::new(self.lat_deg).dir(dec, hour))
    }

    /// GPU table bytes.
    #[must_use]
    pub fn gpu_bytes(&self) -> usize {
        self.table.len() * std::mem::size_of::<StaticSunCellGpu>()
    }

    fn find(&self, k: [i32; 3], bin: u32) -> Option<&StaticSunCellGpu> {
        let mask = (self.table.len() - 1) as u32;
        let mut slot = static_sun_hash(k, bin) & mask;
        for _ in 0..STATIC_SUN_MAX_PROBE {
            let c = &self.table[slot as usize];
            if c.key[3] == STATIC_SUN_EMPTY {
                return None;
            }
            if c.key == [k[0] as u32, k[1] as u32, k[2] as u32, bin] {
                return Some(c);
            }
            slot = (slot + 1) & mask;
        }
        None
    }

    /// CPU mirror of the GPU lookup: blended sun visibility at a surface point, or `None` where
    /// no baked cell covers it (the renderer then traces a shadow ray).
    #[must_use]
    pub fn visibility(&self, p: Vec3, n: Vec3, dec: f32, hour: f32) -> Option<f32> {
        let n = n.normalize_or_zero();
        let bin = normal_bin(n);
        let g = p / self.cell_m - Vec3::splat(0.5);
        let base = g.floor();
        let f = g - base;
        let (mut acc, mut wsum) = (0.0f32, 0.0f32);
        for c in 0..8u32 {
            let o = [c & 1, (c >> 1) & 1, (c >> 2) & 1];
            let k = [base.x as i32 + o[0] as i32, base.y as i32 + o[1] as i32, base.z as i32 + o[2] as i32];
            let Some(cell) = self.find(k, bin) else { continue };
            let rp = Vec3::new(cell.rep_point[0], cell.rep_point[1], cell.rep_point[2]);
            if (p - rp).dot(n).abs() > 0.75 * self.cell_m {
                continue;
            }
            let w = [f.x, f.y, f.z]
                .iter()
                .zip(o)
                .map(|(&fa, oa)| if oa == 1 { fa } else { 1.0 - fa })
                .product::<f32>();
            let mut t: SunTimes = [0.0; 4 * SunPath::SEASONS];
            for (r, row) in cell.rows.iter().enumerate() {
                t[4 * r..4 * r + 4].copy_from_slice(row);
            }
            acc += w * SunPath::lookup(&t, dec, hour);
            wsum += w;
        }
        (wsum >= 0.05).then(|| acc / wsum)
    }
}

/// WGSL pre-pass: writes baked sun visibility for eligible pixels into `denoiser_in` for M1 to
/// use instead of a shadow ray (`diffuse.xyz` = sun dir, `diffuse.w` = visibility,
/// `specular.w = -2` marker). Sun-dynamic receivers (moving casters, or instances added after
/// the bake) and pixels nearer than `far_dist` are left alone (they keep exact rays).
pub(crate) const WGSL_STATIC_SUN_PREPASS: &str = r#"
struct SunU {
    dims: vec4<u32>,     // tw, th, table_mask, 0
    p0: vec4<f32>,       // cell_m, inv_cell, far_dist, dec
    p1: vec4<f32>,       // hour, cam.xyz
    sun: vec4<f32>,      // dir to sun.xyz
};
struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};
struct SunCell {
    key: vec4<u32>,
    rep: vec4<f32>,
    rows: array<vec4<f32>, 5>,
    sky_bent: vec4<f32>,
};
struct DenoiserPixelInput {
    diffuse_rgb_refl_dist: vec4<f32>,
    specular_rgb_reactive: vec4<f32>,
    emissive_pad: vec4<f32>,
};
@group(0) @binding(0) var<uniform> su: SunU;
@group(0) @binding(1) var<storage, read> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(2) var<storage, read> cells: array<SunCell>;
@group(0) @binding(3) var<storage, read_write> denoiser_in: array<DenoiserPixelInput>;

const SOFT: f32 = 0.012;
const DEC0: f32 = -0.408407;
const DSTEP: f32 = 0.204204;

fn win(h: f32, a: f32, b: f32) -> f32 {
    return clamp((h - a) / (2.0 * SOFT) + 0.5, 0.0, 1.0) * clamp((b - h) / (2.0 * SOFT) + 0.5, 0.0, 1.0);
}
fn eval_row(r: vec4<f32>, h: f32) -> f32 {
    if (r.x <= r.y) {
        var g = 0.0;
        if (r.z <= r.w) { g = win(h, r.z, r.w); }
        return win(h, r.x, r.y) * (1.0 - g);
    }
    return 0.0;
}
fn lookup(ci: u32, dec: f32, h: f32) -> f32 {
    let f = clamp((dec - DEC0) / DSTEP, 0.0, 4.0);
    let s0 = min(u32(f), 3u);
    let w = f - f32(s0);
    let r0 = cells[ci].rows[s0];
    let r1 = cells[ci].rows[s0 + 1u];
    let same = ((r0.x <= r0.y) == (r1.x <= r1.y)) && ((r0.z <= r0.w) == (r1.z <= r1.w));
    if (same && r0.x <= r0.y) { return eval_row(mix(r0, r1, w), h); }
    return eval_row(r0, h) * (1.0 - w) + eval_row(r1, h) * w;
}
fn hash_key(k: vec3<i32>, bin: u32) -> u32 {
    var h = (bitcast<u32>(k.x) * 73856093u) ^ (bitcast<u32>(k.y) * 19349663u)
        ^ (bitcast<u32>(k.z) * 83492791u) ^ (bin * 2654435761u);
    h = h ^ (h >> 16u);
    h = h * 0x85ebca6bu;
    h = h ^ (h >> 13u);
    h = h * 0xc2b2ae35u;
    return h ^ (h >> 16u);
}
fn find_cell(k: vec3<i32>, bin: u32) -> i32 {
    let mask = su.dims.z;
    var slot = hash_key(k, bin) & mask;
    let want = vec4<u32>(bitcast<vec3<u32>>(k), bin);
    for (var i = 0u; i < 32u; i = i + 1u) {
        let c = cells[slot].key;
        if (c.w == 0xFFFFFFFFu) { return -1; }
        if (all(c == want)) { return i32(slot); }
        slot = (slot + 1u) & mask;
    }
    return -1;
}
fn normal_bin(n: vec3<f32>) -> u32 {
    let a = abs(n);
    if (a.x >= a.y && a.x >= a.z) { return select(0u, 1u, n.x < 0.0); }
    if (a.y >= a.z) { return 2u + select(0u, 1u, n.y < 0.0); }
    return 4u + select(0u, 1u, n.z < 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = su.dims.x;
    if (gid.x >= tw || gid.y >= su.dims.y) { return; }
    let tidx = gid.y * tw + gid.x;
    let surf = trace_surf[tidx];
    var d = denoiser_in[tidx];
    d.specular_rgb_reactive.w = 0.0;
    var ok = surf.pos_depth.w >= 0.0;
    let flags = bitcast<u32>(surf.motion_flags_id.z);
    ok = ok && (flags & 18u) == 0u; // moving casters and other sun-dynamic receivers keep rays
    let p = surf.pos_depth.xyz;
    ok = ok && distance(p, su.p1.yzw) >= su.p0.z;
    if (ok) {
        let n = normalize(surf.normal_roughness.xyz);
        let bin = normal_bin(n);
        let g = p * su.p0.y - vec3<f32>(0.5);
        let b = floor(g);
        let f = g - b;
        var acc = 0.0;
        var wsum = 0.0;
        for (var c = 0u; c < 8u; c = c + 1u) {
            let o = vec3<u32>(c & 1u, (c >> 1u) & 1u, (c >> 2u) & 1u);
            let k = vec3<i32>(b) + vec3<i32>(o);
            let s = find_cell(k, bin);
            if (s < 0) { continue; }
            if (abs(dot(p - cells[u32(s)].rep.xyz, n)) > 0.75 * su.p0.x) { continue; }
            let wv = select(vec3<f32>(1.0) - f, f, o == vec3<u32>(1u));
            let w = wv.x * wv.y * wv.z;
            acc = acc + w * lookup(u32(s), su.p0.w, su.p1.x);
            wsum = wsum + w;
        }
        if (wsum >= 0.05) {
            d.diffuse_rgb_refl_dist = vec4<f32>(su.sun.xyz, acc / wsum);
            d.specular_rgb_reactive.w = -2.0;
        }
    }
    denoiser_in[tidx] = d;
}
"#;

fn static_sun_prepass_packed_wgsl() -> String {
    const STRUCT_END: &str = "struct RaysHouseSurface {\n    pos_depth: vec4<f32>,\n    normal_roughness: vec4<f32>,\n    albedo_metallic: vec4<f32>,\n    motion_flags_id: vec4<f32>,\n};\n";
    let mut out = WGSL_STATIC_SUN_PREPASS.to_string();
    assert!(out.contains(STRUCT_END), "static sun surface struct changed");
    out = out.replacen(
        STRUCT_END,
        &format!(
            "{STRUCT_END}\n{}\n{}\n",
            super::packed_surface::WGSL_PACKED_RAYS_HOUSE_SURFACE,
            super::packed_surface::WGSL_PACKED_RAYS_HOUSE_SURFACE_CODEC,
        ),
        1,
    );
    out = out.replace(
        "var<storage, read> trace_surf: array<RaysHouseSurface>;",
        "var<storage, read> trace_surf: array<PackedRaysHouseSurface>;",
    );
    out = out.replace(
        "let surf = trace_surf[tidx];",
        "let surf = rh_unpack_surface(trace_surf[tidx]);",
    );
    out
}

// ---------------------------------------------------------------------------------------------
// GPU side of the tier, owned by `RayPipeline`.

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct StaticSunUniforms {
    dims: [u32; 4],
    p0: [f32; 4],
    p1: [f32; 4],
    sun: [f32; 4],
}

/// Live static-sun tier state inside the ray pipeline.
#[derive(Debug, Default)]
pub(crate) struct StaticSunTier {
    grid: Option<StaticSunGrid>,
    dec: f32,
    hour: f32,
    far_dist: f32,
    table_dirty: bool,
    gpu: Option<(wgpu::BindGroupLayout, wgpu::ComputePipeline)>,
}

impl StaticSunTier {
    pub(crate) fn set(&mut self, grid: StaticSunGrid, dec: f32, hour: f32, far_dist: f32) {
        self.grid = Some(grid);
        self.dec = dec;
        self.hour = hour;
        self.far_dist = far_dist.max(0.0);
        self.table_dirty = true;
    }

    pub(crate) fn set_time(&mut self, dec: f32, hour: f32) {
        self.dec = dec;
        self.hour = hour;
    }

    pub(crate) fn clear(&mut self) {
        self.grid = None;
    }

    pub(crate) fn is_active(&self) -> bool {
        self.grid.is_some()
    }

    /// Unit direction to the sun for the current time, if a grid is attached.
    pub(crate) fn sun_dir(&self) -> Option<Vec3> {
        self.grid.as_ref().map(|g| g.sun_dir(self.dec, self.hour))
    }

    pub(crate) fn vram_bytes(&self) -> u64 {
        self.grid.as_ref().map_or(0, |g| g.gpu_bytes() as u64)
    }

    /// Upload the table (when changed) and this frame's uniforms; build the bind group.
    /// Call after `rh_trace_surf` and `rh_denoiser_in` exist.
    pub(crate) fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &mut crate::gpu_scratch::GpuBufferPool,
        tw: u32,
        th: u32,
        cam_pos: Vec3,
    ) {
        use crate::gpu_scratch::{create_compute_bgl, ComputeBinding as CB};
        let Some(grid) = &self.grid else { return };
        if self.gpu.is_none() {
            let bgl = create_compute_bgl(
                device,
                "rh_sun_bgl",
                &[CB::Uniform, CB::StorageRo, CB::StorageRo, CB::StorageRw],
            );
            let sun_wgsl = static_sun_prepass_packed_wgsl();
            let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rh_static_sun_prepass"),
                source: wgpu::ShaderSource::Wgsl(sun_wgsl.into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rh_static_sun_prepass"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("rh_static_sun_prepass"),
                layout: Some(&pl),
                module: &sm,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            self.gpu = Some((bgl, pipe));
        }
        if self.table_dirty {
            pool.write_slice(device, queue, "rh_sun_table", &grid.table, wgpu::BufferUsages::STORAGE);
            self.table_dirty = false;
        }
        let s = grid.sun_dir(self.dec, self.hour);
        let u = StaticSunUniforms {
            dims: [tw, th, (grid.table.len() - 1) as u32, 0],
            p0: [grid.cell_m, 1.0 / grid.cell_m, self.far_dist, self.dec],
            p1: [self.hour, cam_pos.x, cam_pos.y, cam_pos.z],
            sun: [s.x, s.y, s.z, 0.0],
        };
        pool.write_pod(device, queue, "rh_sun_u", &u, wgpu::BufferUsages::UNIFORM);
        let (bgl, _) = self.gpu.as_ref().expect("sun gpu");
        let _ = pool.ensure_buffer_bind_group(
            device,
            "bg_rh_sun",
            bgl,
            &["rh_sun_u", "rh_trace_surf", "rh_sun_table", "rh_denoiser_in"],
        );
    }

    /// Encode the pre-pass into an open compute pass (right before M1/M2).
    pub(crate) fn encode_into_pass(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        pool: &crate::gpu_scratch::GpuBufferPool,
        tw: u32,
        th: u32,
    ) -> bool {
        let (Some(_), Some((_, pipe))) = (&self.grid, &self.gpu) else {
            return false;
        };
        let (wx, wy) = super::backend::compute_image_dispatch_dims(tw, th);
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, pool.bind_group("bg_rh_sun"), &[]);
        pass.dispatch_workgroups(wx, wy, 1);
        true
    }

    /// Encode the pre-pass (right before M1).
    #[allow(dead_code)]
    pub(crate) fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        pool: &crate::gpu_scratch::GpuBufferPool,
        tw: u32,
        th: u32,
    ) {
        if self.grid.is_none() || self.gpu.is_none() {
            return;
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("rh_static_sun_prepass"),
            timestamp_writes: None,
        });
        let _ = self.encode_into_pass(&mut pass, pool, tw, th);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rays_house::backend::{Cwbvh8ComputeBackend, RayBackend, RayQueryDesc};
    use crate::rays_house::scene_contract::{ContractMeshAsset, GpuMaterialDesc, GpuSceneContract};
    use crate::WgpuRenderDevice;
    use bevy_math::Mat4;

    fn tri(a: Vec3, b: Vec3, c: Vec3) -> GpuPathTriangle {
        let n = (b - a).cross(c - a).normalize();
        let nn = [n.x, n.y, n.z, 0.0];
        GpuPathTriangle {
            p0: [a.x, a.y, a.z, 1.0],
            p1: [b.x, b.y, b.z, 1.0],
            p2: [c.x, c.y, c.z, 1.0],
            n0: nn,
            n1: nn,
            n2: nn,
            albedo: [0.6, 0.6, 0.6, 1.0],
            ..Default::default()
        }
    }

    /// Axis-aligned box as 12 outward-facing triangles.
    fn boxed(lo: Vec3, hi: Vec3) -> Vec<GpuPathTriangle> {
        let c = |x: usize, y: usize, z: usize| {
            Vec3::new([lo.x, hi.x][x], [lo.y, hi.y][y], [lo.z, hi.z][z])
        };
        let quads = [
            [c(0, 0, 1), c(1, 0, 1), c(1, 1, 1), c(0, 1, 1)], // +z
            [c(1, 0, 0), c(0, 0, 0), c(0, 1, 0), c(1, 1, 0)], // -z
            [c(1, 0, 1), c(1, 0, 0), c(1, 1, 0), c(1, 1, 1)], // +x
            [c(0, 0, 0), c(0, 0, 1), c(0, 1, 1), c(0, 1, 0)], // -x
            [c(0, 1, 1), c(1, 1, 1), c(1, 1, 0), c(0, 1, 0)], // +y
            [c(0, 0, 0), c(1, 0, 0), c(1, 0, 1), c(0, 0, 1)], // -y
        ];
        quads
            .iter()
            .flat_map(|q| [tri(q[0], q[1], q[2]), tri(q[0], q[2], q[3])])
            .collect()
    }

    fn courtyard() -> Vec<GpuPathTriangle> {
        let mut t = vec![
            tri(Vec3::new(-4.0, 0.0, -4.0), Vec3::new(-4.0, 0.0, 4.0), Vec3::new(4.0, 0.0, 4.0)),
            tri(Vec3::new(-4.0, 0.0, -4.0), Vec3::new(4.0, 0.0, 4.0), Vec3::new(4.0, 0.0, -4.0)),
        ];
        t.extend(boxed(Vec3::new(-0.3, 0.0, -0.3), Vec3::new(0.3, 2.0, 0.3))); // pillar
        t.extend(boxed(Vec3::new(-2.5, 0.0, -2.4), Vec3::new(2.5, 1.5, -2.1))); // wall
        t.extend(boxed(Vec3::new(1.4, 1.2, 0.8), Vec3::new(2.6, 1.3, 2.0))); // canopy slab
        t.extend(boxed(Vec3::new(1.45, 0.0, 0.85), Vec3::new(1.55, 1.2, 0.95))); // its post
        t
    }

    /// Sun-time bake agrees with Rays House GPU shadow rays for static geometry over a whole
    /// year of sun positions, while costing zero rays per frame.
    #[test]
    fn sun_time_bake_matches_gpu_shadow_rays_over_a_year_with_zero_frame_rays() {
        let tris = courtyard();
        let mut samples = Vec::new();
        let g = 28;
        for iz in 0..g {
            for ix in 0..g {
                let x = -3.6 + 7.2 * (ix as f32 + 0.5) / g as f32;
                let z = -3.6 + 7.2 * (iz as f32 + 0.5) / g as f32;
                samples.push((Vec3::new(x, 0.0, z), Vec3::Y));
            }
        }
        // Points on the wall's sunny (+z) face too.
        for iy in 0..6 {
            for ix in 0..12 {
                let x = -2.3 + 4.6 * (ix as f32 + 0.5) / 12.0;
                let y = 0.1 + 1.3 * (iy as f32 + 0.5) / 6.0;
                samples.push((Vec3::new(x, y, -2.1), Vec3::Z));
            }
        }

        let t0 = std::time::Instant::now();
        let bake = bake_static_sun(&tris, &samples, StaticSunBakeParams::default());
        let bake_ms = t0.elapsed().as_secs_f64() * 1e3;

        let rd = WgpuRenderDevice::new_or_fallback();
        let mut scene = GpuSceneContract::new();
        let mid = scene.alloc_mesh_id();
        let mat = scene.alloc_material_id();
        let iid = scene.alloc_instance_id();
        scene.upsert_material(mat, GpuMaterialDesc::pbr([0.6, 0.6, 0.6], 0.8, 0.0));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(mid, tris.clone(), None));
        scene.upsert_instance(iid, mid, mat, Mat4::IDENTITY, 0);
        let mut backend = Cwbvh8ComputeBackend::new(&rd);
        backend.sync_scene(&mut scene).expect("sync");

        let (mut agree, mut total, mut frames) = (0usize, 0usize, 0usize);
        let (mut gpu_ms, mut lookup_ms) = (0.0f64, 0.0f64);
        let mut frame_rays = 0usize;
        for &dec in &SunPath::DECS {
            for k in 0..15 {
                let hour = -2.0 + 4.0 * k as f32 / 14.0;
                let s = bake.sun_dir(dec, hour);
                if s.y < 0.08 {
                    continue;
                }
                frames += 1;
                let rays: Vec<RayQueryDesc> = bake
                    .points
                    .iter()
                    .zip(&bake.normals)
                    .map(|(p, n)| {
                        let o = *p + *n * 1e-3;
                        RayQueryDesc {
                            origin_tmin: [o.x, o.y, o.z, 1e-4],
                            dir_tmax: [s.x, s.y, s.z, 1e4],
                            flags_mask_tag: [1, 0xFF, 0, 0],
                        }
                    })
                    .collect();
                frame_rays += rays.len();
                let tg = std::time::Instant::now();
                let hits = backend.trace_rays(&rays).expect("gpu shadow rays");
                gpu_ms += tg.elapsed().as_secs_f64() * 1e3;
                let tl = std::time::Instant::now();
                let baked: Vec<f32> =
                    (0..bake.points.len()).map(|i| bake.sun_visibility(i, dec, hour)).collect();
                lookup_ms += tl.elapsed().as_secs_f64() * 1e3;
                for (i, h) in hits.iter().enumerate() {
                    if bake.normals[i].dot(s) <= 0.0 {
                        continue; // back-facing: both answers are "no sun".
                    }
                    let gpu_lit = !h.is_hit();
                    let v = baked[i];
                    // Inside the soft penumbra both answers are fine.
                    if (0.2..=0.8).contains(&v) {
                        continue;
                    }
                    total += 1;
                    if (v > 0.5) == gpu_lit {
                        agree += 1;
                    }
                }
            }
        }
        let agreement = agree as f64 / total.max(1) as f64;
        let occluded_sky = bake.sky_vis.iter().filter(|&&v| v < 0.9).count();
        println!(
            "[SunTimeBake] points={} bake={:.1} ms ({} rays once) | {} sun positions: agreement {:.2}% of {} \
             decided samples | per frame: baked 0 rays ({:.3} ms CPU lookup) vs GPU {} shadow rays ({:.3} ms) \
             | {} B/point | sky-occluded points {}",
            bake.points.len(),
            bake_ms,
            bake.bake_rays,
            frames,
            agreement * 100.0,
            total,
            lookup_ms / frames as f64,
            frame_rays / frames.max(1),
            gpu_ms / frames as f64,
            StaticSunBake::bytes_per_sample(),
            occluded_sky,
        );
        assert!(frames >= 40, "too few sun positions above the horizon: {frames}");
        assert!(total > 20_000, "too few decided samples: {total}");
        assert!(agreement >= 0.985, "sun-time bake disagrees with GPU shadow rays: {agreement}");
        assert!(occluded_sky > 50, "sky visibility should see the pillar, wall and canopy");
    }

    fn sun_scene() -> Vec<crate::wgpu_backend::HardwareDrawItem3D> {
        use crate::wgpu_backend::HardwareDrawItem3D;
        vec![
            HardwareDrawItem3D::new_cube(
                1.0,
                Mat4::from_translation(Vec3::new(0.0, -0.1, 0.0)) * Mat4::from_scale(Vec3::new(8.0, 0.2, 8.0)),
                [0.8, 0.8, 0.8, 1.0],
                0.8,
                0.0,
            ),
            HardwareDrawItem3D::new_cube(
                1.0,
                Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0)) * Mat4::from_scale(Vec3::new(0.6, 2.0, 0.6)),
                [0.5, 0.5, 0.55, 1.0],
                0.7,
                0.0,
            ),
        ]
    }

    const SUN_DEC: f32 = 0.2;
    const SUN_HOUR: f32 = -0.9;

    /// The sparse grid (what the GPU reads) agrees with exact per-point sun-time bakes.
    #[test]
    fn static_sun_grid_lookup_matches_exact_bake_on_floor() {
        let tris = triangles_from_draw_items(&sun_scene());
        let grid = StaticSunGrid::bake(&tris, 0.25, StaticSunBakeParams { sky_rays: 8, ..Default::default() });
        assert!(grid.cells > 500, "cells {}", grid.cells);
        let mut pts = Vec::new();
        for k in 0..400u32 {
            let (u, v) = hammersley(k, 400, 0.31, 0.17);
            pts.push((Vec3::new(-3.5 + 7.0 * u, 0.0, -3.5 + 7.0 * v), Vec3::Y));
        }
        let exact = bake_static_sun(&tris, &pts, StaticSunBakeParams { sky_rays: 1, ..Default::default() });
        let (mut agree, mut n, mut shadowed) = (0, 0, 0);
        for (i, (p, nrm)) in pts.iter().enumerate() {
            let e = exact.sun_visibility(i, SUN_DEC, SUN_HOUR);
            let g = grid.visibility(*p, *nrm, SUN_DEC, SUN_HOUR).expect("floor covered");
            n += 1;
            shadowed += usize::from(e < 0.5);
            agree += usize::from((e < 0.5) == (g < 0.5));
        }
        let rate = agree as f32 / n as f32;
        eprintln!(
            "static sun grid: {} cells, {} KiB, bake rays {}, agreement {:.2}% ({} shadowed of {n})",
            grid.cells,
            grid.gpu_bytes() / 1024,
            grid.bake_rays,
            rate * 100.0,
            shadowed
        );
        assert!(shadowed > 5, "pillar shadow must reach sample points");
        assert!(rate >= 0.95, "grid vs exact agreement {rate}");
    }

    /// Live renderer: M1 with the baked sun (zero sun rays on static receivers) matches M1 with
    /// shadow rays; with `far_dist` beyond the scene it is the ray image exactly.
    #[test]
    fn static_sun_grid_in_live_m1_matches_shadow_rays() {
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig, UnifiedSceneRenderer};
        use crate::clustered_lighting::ClusteredLight3D;
        use crate::unified_pipeline::UnifiedRenderFrameInput;
        use crate::PerspectiveCamera3D;
        let device = WgpuRenderDevice::new_or_fallback();
        if !device.is_hardware_accelerated() {
            return;
        }
        let items = sun_scene();
        let tris = triangles_from_draw_items(&items);
        let t0 = std::time::Instant::now();
        let grid = StaticSunGrid::bake(&tris, 0.2, StaticSunBakeParams { sky_rays: 8, ..Default::default() });
        let bake_ms = t0.elapsed().as_secs_f64() * 1e3;
        let sun = grid.sun_dir(SUN_DEC, SUN_HOUR);
        assert!(sun.y > 0.3);

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 8.0, 6.0), 55.0, 1.0);
        cam.look_at(Vec3::new(-1.0, 0.0, 0.0), Vec3::Y);
        let (w, h) = (96u32, 96u32);
        let render = |mode: Option<f32>| {
            let mut renderer = UnifiedSceneRenderer::new(Some(&device));
            if let Some(far) = mode {
                renderer.ray_pipeline_mut().set_static_sun_grid(grid.clone(), SUN_DEC, SUN_HOUR, far);
            }
            let mut input = UnifiedRenderFrameInput::new(w, h, cam);
            input.draw_items = items.clone();
            input.lights = vec![ClusteredLight3D::directional((-sun).to_array(), [1.0, 0.97, 0.9], 4.0, false)];
            let mut cfg = UnifiedPipelineConfig::default();
            cfg.enable_occlusion_culling = false;
            cfg.enable_decals = false;
            cfg.enable_ssgi = false;
            cfg.enable_ssr = false;
            cfg.enable_sss = false;
            cfg.enable_volumetric_fog = false;
            cfg.enable_taa = false;
            cfg.scene.gi.ambient_energy = 0.02;
            cfg.rays = UnifiedRayConfig { enable_rt_shadows: true, ..Default::default() };
            input.config = cfg;
            renderer.capture_frame_with_blocking_readback(Some(&device), &input).expect("render").hdr_rgba32f
        };
        let rays = render(None);
        let baked = render(Some(0.0));
        let near_only = render(Some(1e6));
        let luma = |img: &[f32], i: usize| 0.2126 * img[4 * i] + 0.7152 * img[4 * i + 1] + 0.0722 * img[4 * i + 2];
        let px = (w * h) as usize;
        let (mut sum_d, mut sum_r, mut flips, mut lit, mut dark, mut max_near) = (0.0f64, 0.0f64, 0usize, 0usize, 0usize, 0.0f32);
        let mean = (0..px).map(|i| luma(&rays, i)).sum::<f32>() / px as f32;
        for i in 0..px {
            let (r, b) = (luma(&rays, i), luma(&baked, i));
            sum_d += f64::from((r - b).abs());
            sum_r += f64::from(r);
            let (rl, bl) = (r > 0.5 * mean, b > 0.5 * mean);
            flips += usize::from(rl != bl);
            lit += usize::from(rl);
            dark += usize::from(!rl && r > 0.0);
            max_near = max_near.max((r - luma(&near_only, i)).abs());
        }
        let rel = sum_d / sum_r.max(1e-9);
        let flip_rate = flips as f32 / px as f32;
        eprintln!(
            "live static sun: bake {bake_ms:.0} ms ({} cells, {} KiB), mean |rays-baked|/mean {rel:.4}, lit/dark flips {:.2}% (lit {lit}, dark {dark}), far-only max diff {max_near:.2e}",
            grid.cells,
            grid.gpu_bytes() / 1024,
            flip_rate * 100.0
        );
        assert!(dark > 50 && lit > 50, "scene must show both sun and pillar shadow");
        assert!(rel > 0.0, "the baked path must actually replace sun rays");
        assert!(rel < 0.06, "baked vs rays relative difference {rel}");
        assert!(flip_rate < 0.03, "lit/shadow flips {flip_rate}");
        assert!(max_near < 1e-4, "far_dist beyond scene must leave the ray image unchanged ({max_near})");
    }

    /// Draw-item scene renderer for the live tests: one persistent renderer, one frame per
    /// entry of `frames`; returns the HDR of the last frame.
    fn render_frames(
        device: &crate::WgpuRenderDevice,
        frames: &[Vec<crate::wgpu_backend::HardwareDrawItem3D>],
        grid: Option<(&StaticSunGrid, f32)>,
        restir: bool,
        backend: crate::rays_house::RayBackendKind,
    ) -> Vec<f32> {
        use crate::clustered_lighting::ClusteredLight3D;
        use crate::unified_pipeline::{
            UnifiedPipelineConfig, UnifiedRayConfig, UnifiedRenderFrameInput, UnifiedSceneRenderer,
        };
        use crate::PerspectiveCamera3D;
        let sun = frames_sun_dir(grid);
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 8.0, 6.0), 55.0, 1.0);
        cam.look_at(Vec3::new(-1.0, 0.0, 0.0), Vec3::Y);
        let mut renderer = UnifiedSceneRenderer::new(Some(device));
        if let Some((g, far)) = grid {
            renderer.ray_pipeline_mut().set_static_sun_grid(g.clone(), SUN_DEC, SUN_HOUR, far);
        }
        let mut out = Vec::new();
        for items in frames {
            let mut input = UnifiedRenderFrameInput::new(LIVE_W, LIVE_H, cam);
            input.draw_items = items.clone();
            input.lights = vec![ClusteredLight3D::directional((-sun).to_array(), [1.0, 0.97, 0.9], 4.0, false)];
            let mut cfg = UnifiedPipelineConfig::default();
            cfg.enable_occlusion_culling = false;
            cfg.enable_decals = false;
            cfg.enable_ssgi = false;
            cfg.enable_ssr = false;
            cfg.enable_sss = false;
            cfg.enable_volumetric_fog = false;
            cfg.enable_taa = false;
            cfg.scene.gi.ambient_energy = 0.02;
            cfg.rays = UnifiedRayConfig {
                enable_rt_shadows: !restir,
                enable_restir_di: restir,
                backend,
                ..Default::default()
            };
            input.config = cfg;
            out = renderer
                .capture_frame_with_blocking_readback(Some(device), &input)
                .expect("render")
                .hdr_rgba32f;
        }
        out
    }

    /// Sun direction used by the live tests (the scene's light matches the bake's sun).
    fn frames_sun_dir(grid: Option<(&StaticSunGrid, f32)>) -> Vec3 {
        let lat = grid.map_or(StaticSunBakeParams::default().lat_deg, |(g, _)| g.lat_deg);
        from_ms(SunPath::new(lat).dir(SUN_DEC, SUN_HOUR))
    }

    const LIVE_W: u32 = 96;
    const LIVE_H: u32 = 96;

    /// Relative mean |a-b| over the image (luma), normalised by mean luma of `a`.
    fn rel_diff(a: &[f32], b: &[f32]) -> f64 {
        let luma = |img: &[f32], i: usize| 0.2126 * img[4 * i] + 0.7152 * img[4 * i + 1] + 0.0722 * img[4 * i + 2];
        let (mut d, mut r) = (0.0f64, 0.0f64);
        for i in 0..(LIVE_W * LIVE_H) as usize {
            d += f64::from((luma(a, i) - luma(b, i)).abs());
            r += f64::from(luma(a, i));
        }
        d / r.max(1e-9)
    }

    fn live_backends(device: &crate::WgpuRenderDevice) -> Vec<crate::rays_house::RayBackendKind> {
        use crate::rays_house::RayBackendKind;
        let mut b = vec![RayBackendKind::ComputeCwbvh8];
        if device.hardware_capabilities().has_ray_query {
            b.push(RayBackendKind::WgpuRayQuery);
        }
        b
    }

    /// M2 (ReSTIR DI) with the baked sun matches M2 with shadow rays, on both backends.
    #[test]
    fn static_sun_grid_in_live_m2_restir_matches_shadow_rays() {
        let device = crate::WgpuRenderDevice::new_or_fallback();
        if !device.is_hardware_accelerated() {
            return;
        }
        let items = sun_scene();
        let grid = StaticSunGrid::bake(&triangles_from_draw_items(&items), 0.2, StaticSunBakeParams { sky_rays: 8, ..Default::default() });
        for backend in live_backends(&device) {
            let rays = render_frames(&device, &[items.clone()], None, true, backend);
            let baked = render_frames(&device, &[items.clone()], Some((&grid, 0.0)), true, backend);
            let near_only = render_frames(&device, &[items.clone()], Some((&grid, 1e6)), true, backend);
            let rel = rel_diff(&rays, &baked);
            let near = rel_diff(&rays, &near_only);
            eprintln!("M2 static sun {backend:?}: baked vs rays {rel:.4}, far-only {near:.2e}");
            assert!(rel > 0.0, "{backend:?}: the baked path must replace sun rays in M2");
            assert!(rel < 0.06, "{backend:?}: M2 baked vs rays {rel}");
            assert!(near < 1e-4, "{backend:?}: far_dist beyond scene must leave M2 unchanged ({near})");
        }
    }

    /// A caster that is not in the bake (added after the grid was attached) shadows baked
    /// receivers, in M1 and M2, on both backends; and it is not double counted.
    #[test]
    fn caster_missing_from_bake_shadows_baked_receivers() {
        use crate::wgpu_backend::HardwareDrawItem3D;
        let device = crate::WgpuRenderDevice::new_or_fallback();
        if !device.is_hardware_accelerated() {
            return;
        }
        let base = sun_scene();
        let grid = StaticSunGrid::bake(&triangles_from_draw_items(&base), 0.2, StaticSunBakeParams { sky_rays: 8, ..Default::default() });
        let mut with_box = base.clone();
        with_box.push(HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(-2.0, 0.6, 1.5)) * Mat4::from_scale(Vec3::new(1.0, 1.2, 1.0)),
            [0.7, 0.3, 0.3, 1.0],
            0.6,
            0.0,
        ));
        for backend in live_backends(&device) {
            for restir in [false, true] {
                let rays_box = render_frames(&device, &[with_box.clone()], None, restir, backend);
                let rays_base = render_frames(&device, &[base.clone()], None, restir, backend);
                // Bake captured on frame 1 (base only); the box arrives on frame 2.
                let baked = render_frames(&device, &[base.clone(), with_box.clone()], Some((&grid, 0.0)), restir, backend);
                let box_effect = rel_diff(&rays_box, &rays_base);
                let rel = rel_diff(&rays_box, &baked);
                let vs_no_box = rel_diff(&rays_base, &baked);
                eprintln!(
                    "spawned caster {backend:?} restir={restir}: box changes image {box_effect:.4}, baked vs rays {rel:.4}, baked vs no-box rays {vs_no_box:.4}"
                );
                assert!(box_effect > 0.02, "scene must show the box and its shadow ({box_effect})");
                assert!(rel < 0.3 * box_effect, "{backend:?} restir={restir}: spawned caster on baked receivers {rel}");
                assert!(vs_no_box > 0.7 * box_effect, "{backend:?} restir={restir}: box shadow missing on baked floor ({vs_no_box})");
            }
        }
    }

    #[test]
    fn static_sun_prepass_packed_wgsl_validates_in_naga() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        let src = static_sun_prepass_packed_wgsl();
        let module = wgpu::naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|err| panic!("Naga parse failed:\n{}", err.emit_to_string(&src)));
        Validator::new(
            ValidationFlags::all(),
            Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&module)
        .expect("static_sun_prepass_packed_wgsl must validate in Naga");
    }
}
