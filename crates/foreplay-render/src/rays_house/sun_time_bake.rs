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
/// Storage buffers bound by the static-sun pre-pass (`trace_surf`, `cells`, `denoiser_in`).
/// Strictly within WebGPU core `max_storage_buffers_per_shader_stage == 8`.
pub const STATIC_SUN_PREPASS_STORAGE_BUFFERS: u32 = 3;

const _: () = assert!(STATIC_SUN_PREPASS_STORAGE_BUFFERS <= 8);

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
        if !self.cell_m.is_finite()
            || self.cell_m <= 0.0
            || !p.is_finite()
            || !n.is_finite()
            || !dec.is_finite()
            || !hour.is_finite()
        {
            return None;
        }
        let n_len_sq = n.length_squared();
        if !n_len_sq.is_finite() || n_len_sq <= 1e-12 {
            return None;
        }
        let n = n / n_len_sq.sqrt();
        let bin = normal_bin(n);
        let g = p / self.cell_m - Vec3::splat(0.5);
        if !g.is_finite() {
            return None;
        }
        let base = g.floor();
        let f = g - base;
        let (mut acc, mut wsum) = (0.0f32, 0.0f32);
        for c in 0..8u32 {
            let o = [c & 1, (c >> 1) & 1, (c >> 2) & 1];
            let k = [base.x as i32 + o[0] as i32, base.y as i32 + o[1] as i32, base.z as i32 + o[2] as i32];
            let Some(cell) = self.find(k, bin) else { continue };
            let rp = Vec3::new(cell.rep_point[0], cell.rep_point[1], cell.rep_point[2]);
            if !rp.is_finite() {
                continue;
            }
            let plane_dist = (p - rp).dot(n).abs();
            if !plane_dist.is_finite() || plane_dist > 0.75 * self.cell_m {
                continue;
            }
            let w = [f.x, f.y, f.z]
                .iter()
                .zip(o)
                .map(|(&fa, oa)| if oa == 1 { fa } else { 1.0 - fa })
                .product::<f32>();
            if !w.is_finite() || w <= 0.0 {
                continue;
            }
            let mut t: SunTimes = [0.0; 4 * SunPath::SEASONS];
            for (r, row) in cell.rows.iter().enumerate() {
                t[4 * r..4 * r + 4].copy_from_slice(row);
            }
            let lv = SunPath::lookup(&t, dec, hour);
            let lv = if lv.is_finite() { lv.clamp(0.0, 1.0) } else { 0.0 };
            acc += w * lv;
            wsum += w;
        }
        (wsum.is_finite() && wsum >= 0.05 && acc.is_finite()).then(|| (acc / wsum).clamp(0.0, 1.0))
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

fn sun_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7F800000u) != 0x7F800000u;
}
fn sun_is_finite3(v: vec3<f32>) -> bool {
    return sun_is_finite(v.x) && sun_is_finite(v.y) && sun_is_finite(v.z);
}
fn sun_finite_or_zero(v: f32) -> f32 {
    return select(0.0, v, sun_is_finite(v));
}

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
    let depth = surf.pos_depth.w;
    var ok = sun_is_finite(depth) && depth >= 0.0;
    let flags = bitcast<u32>(surf.motion_flags_id.z);
    ok = ok && (flags & 18u) == 0u; // moving casters and other sun-dynamic receivers keep rays
    let p = surf.pos_depth.xyz;
    let n_raw = surf.normal_roughness.xyz;
    let n_len_sq = dot(n_raw, n_raw);
    ok = ok
        && sun_is_finite3(p)
        && sun_is_finite3(n_raw)
        && sun_is_finite(n_len_sq)
        && n_len_sq > 1e-12
        && sun_is_finite(su.p0.x) && su.p0.x > 0.0
        && sun_is_finite(su.p0.y) && su.p0.y > 0.0
        && sun_is_finite(su.p0.z)
        && sun_is_finite(su.p0.w)
        && sun_is_finite(su.p1.x)
        && sun_is_finite3(su.p1.yzw)
        && sun_is_finite3(su.sun.xyz);
    ok = ok && distance(p, su.p1.yzw) >= su.p0.z;
    if (ok) {
        let n = n_raw * inverseSqrt(n_len_sq);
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
            let rep = cells[u32(s)].rep.xyz;
            if (!sun_is_finite3(rep)) { continue; }
            let plane_dist = abs(dot(p - rep, n));
            if (!sun_is_finite(plane_dist) || plane_dist > 0.75 * su.p0.x) { continue; }
            let wv = select(vec3<f32>(1.0) - f, f, o == vec3<u32>(1u));
            let w = wv.x * wv.y * wv.z;
            let lv = clamp(sun_finite_or_zero(lookup(u32(s), su.p0.w, su.p1.x)), 0.0, 1.0);
            acc = acc + w * lv;
            wsum = wsum + w;
        }
        if (sun_is_finite(wsum) && wsum >= 0.05 && sun_is_finite(acc)) {
            d.diffuse_rgb_refl_dist = vec4<f32>(su.sun.xyz, clamp(acc / wsum, 0.0, 1.0));
            d.specular_rgb_reactive.w = -2.0;
        }
    }
    denoiser_in[tidx] = d;
}
"#;

/// Native `enable f16;` dual-path variant of [`WGSL_STATIC_SUN_PREPASS`]: uses native `f16`
/// trilinear weights and windowing/season-row blends while keeping discrete `normal_bin`,
/// `acc`/`wsum` accumulation, coordinates, and `denoiser_in` output strictly in `f32`
/// (`0 B` extra VRAM, `3/8` storage buffers, gated on `wgpu::Features::SHADER_F16`).
pub(crate) const WGSL_STATIC_SUN_PREPASS_F16: &str = r#"enable f16;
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

const INV_2SOFT: f32 = 41.666668; // 1.0 / (2.0 * 0.012)
const DEC0: f32 = -0.408407;
const INV_DSTEP: f32 = 4.8970637; // 1.0 / 0.204204

fn sun_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7F800000u) != 0x7F800000u;
}
fn sun_is_finite3(v: vec3<f32>) -> bool {
    return sun_is_finite(v.x) && sun_is_finite(v.y) && sun_is_finite(v.z);
}
fn sun_finite_or_zero(v: f32) -> f32 {
    return select(0.0, v, sun_is_finite(v));
}

fn win_f16(h: f32, a: f32, b: f32) -> f16 {
    let lo = clamp(f16((h - a) * INV_2SOFT + 0.5), 0.0h, 1.0h);
    let hi = clamp(f16((b - h) * INV_2SOFT + 0.5), 0.0h, 1.0h);
    return lo * hi;
}
fn eval_row_f16(r: vec4<f32>, h: f32) -> f16 {
    if (r.x <= r.y) {
        var g: f16 = 0.0h;
        if (r.z <= r.w) { g = win_f16(h, r.z, r.w); }
        return win_f16(h, r.x, r.y) * (1.0h - g);
    }
    return 0.0h;
}
fn lookup_f16(ci: u32, s0: u32, w: f32, wh: f16, h: f32) -> f32 {
    let r0 = cells[ci].rows[s0];
    let r1 = cells[ci].rows[s0 + 1u];
    let same = ((r0.x <= r0.y) == (r1.x <= r1.y)) && ((r0.z <= r0.w) == (r1.z <= r1.w));
    if (same && r0.x <= r0.y) { return f32(eval_row_f16(mix(r0, r1, w), h)); }
    return f32(eval_row_f16(r0, h) * (1.0h - wh) + eval_row_f16(r1, h) * wh);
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
    let depth = surf.pos_depth.w;
    var ok = sun_is_finite(depth) && depth >= 0.0;
    let flags = bitcast<u32>(surf.motion_flags_id.z);
    ok = ok && (flags & 18u) == 0u;
    let p = surf.pos_depth.xyz;
    let n_raw = surf.normal_roughness.xyz;
    let n_len_sq = dot(n_raw, n_raw);
    ok = ok
        && sun_is_finite3(p)
        && sun_is_finite3(n_raw)
        && sun_is_finite(n_len_sq)
        && n_len_sq > 1e-12
        && sun_is_finite(su.p0.x) && su.p0.x > 0.0
        && sun_is_finite(su.p0.y) && su.p0.y > 0.0
        && sun_is_finite(su.p0.z)
        && sun_is_finite(su.p0.w)
        && sun_is_finite(su.p1.x)
        && sun_is_finite3(su.p1.yzw)
        && sun_is_finite3(su.sun.xyz);
    ok = ok && distance(p, su.p1.yzw) >= su.p0.z;
    if (ok) {
        let n = n_raw * inverseSqrt(n_len_sq);
        let bin = normal_bin(n);
        let g = p * su.p0.y - vec3<f32>(0.5);
        let b = floor(g);
        let f16_frac = vec3<f16>(g - b);
        let inv_f16 = vec3<f16>(1.0h) - f16_frac;
        let dec_f = clamp((su.p0.w - DEC0) * INV_DSTEP, 0.0, 4.0);
        let s0 = min(u32(dec_f), 3u);
        let sw = dec_f - f32(s0);
        let swh = f16(sw);
        let hour = su.p1.x;
        let max_plane = 0.75 * su.p0.x;
        var acc: f32 = 0.0;
        var wsum: f32 = 0.0;
        for (var c = 0u; c < 8u; c = c + 1u) {
            let o = vec3<u32>(c & 1u, (c >> 1u) & 1u, (c >> 2u) & 1u);
            let k = vec3<i32>(b) + vec3<i32>(o);
            let s = find_cell(k, bin);
            if (s < 0) { continue; }
            let rep = cells[u32(s)].rep.xyz;
            if (!sun_is_finite3(rep)) { continue; }
            let plane_dist = abs(dot(p - rep, n));
            if (!sun_is_finite(plane_dist) || plane_dist > max_plane) { continue; }
            let wv = select(inv_f16, f16_frac, o == vec3<u32>(1u));
            let w = f32(wv.x * wv.y * wv.z);
            let lv = clamp(sun_finite_or_zero(lookup_f16(u32(s), s0, sw, swh, hour)), 0.0, 1.0);
            acc = acc + w * lv;
            wsum = wsum + w;
        }
        if (sun_is_finite(wsum) && wsum >= 0.05 && sun_is_finite(acc)) {
            d.diffuse_rgb_refl_dist = vec4<f32>(su.sun.xyz, clamp(acc / wsum, 0.0, 1.0));
            d.specular_rgb_reactive.w = -2.0;
        }
    }
    denoiser_in[tidx] = d;
}
"#;

fn inject_packed_surface_codec(base_wgsl: &str) -> String {
    const STRUCT_END: &str = "struct RaysHouseSurface {\n    pos_depth: vec4<f32>,\n    normal_roughness: vec4<f32>,\n    albedo_metallic: vec4<f32>,\n    motion_flags_id: vec4<f32>,\n};\n";
    let mut out = base_wgsl.to_string();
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

fn static_sun_prepass_packed_wgsl() -> String {
    inject_packed_surface_codec(WGSL_STATIC_SUN_PREPASS)
}

fn static_sun_prepass_packed_f16_wgsl() -> String {
    inject_packed_surface_codec(WGSL_STATIC_SUN_PREPASS_F16)
}

/// Errors returned by `map_readback_pod_into`.
#[derive(Debug)]
pub enum SunTimeBakeGpuError {
    /// The map-async callback channel closed before reporting a status.
    MapCancelled,
    /// `wgpu::Device::poll` returned an error before the readback completed.
    PollFailed(wgpu::PollError),
    /// `wgpu::BufferSlice::map_async` returned an error.
    BufferAsync(wgpu::BufferAsyncError),
    /// `wgpu::BufferSlice::get_mapped_range` returned an error.
    MapRange(wgpu::MapRangeError),
    /// The staging buffer size does not match `count * size_of::<T>()`.
    SizeMismatch { expected_bytes: usize, actual_bytes: usize },
}

impl std::fmt::Display for SunTimeBakeGpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MapCancelled => f.write_str("static sun readback map_async channel closed"),
            Self::PollFailed(err) => write!(f, "static sun readback device.poll failed: {err}"),
            Self::BufferAsync(err) => write!(f, "static sun readback map_async failed: {err}"),
            Self::MapRange(err) => write!(f, "static sun readback get_mapped_range failed: {err}"),
            Self::SizeMismatch { expected_bytes, actual_bytes } => write!(
                f,
                "static sun readback size mismatch: expected {expected_bytes} B, got {actual_bytes} B"
            ),
        }
    }
}

impl std::error::Error for SunTimeBakeGpuError {}

/// Alignment-safe, wgpu-30 Idle-safe staging buffer readback into `out`.
///
/// Calls `staging.unmap()` strictly on the `Ok(Ok(()))` path so failed or cancelled maps never
/// trigger wgpu 30's "Buffer is not mapped" panic.
#[cfg(test)]
pub(crate) fn map_readback_pod_into<T: bytemuck::Pod>(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    count: usize,
    out: &mut Vec<T>,
) -> Result<(), SunTimeBakeGpuError> {
    let expected_bytes = count * std::mem::size_of::<T>();
    let actual_bytes = staging.size() as usize;
    if actual_bytes < expected_bytes {
        return Err(SunTimeBakeGpuError::SizeMismatch { expected_bytes, actual_bytes });
    }
    let slice = staging.slice(0..expected_bytes as u64);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    if let Err(poll_err) = device.poll(wgpu::PollType::wait_indefinitely()) {
        // Non-blocking drain: if the map actually completed before the poll error, unmap cleanly.
        if matches!(rx.try_recv(), Ok(Ok(()))) {
            staging.unmap();
        }
        return Err(SunTimeBakeGpuError::PollFailed(poll_err));
    }
    match rx.recv() {
        Ok(Ok(())) => {
            let res = match slice.get_mapped_range() {
                Ok(mapped) => {
                    out.resize(count, T::zeroed());
                    bytemuck::cast_slice_mut::<T, u8>(out).copy_from_slice(&mapped);
                    drop(mapped);
                    Ok(())
                }
                Err(err) => Err(SunTimeBakeGpuError::MapRange(err)),
            };
            staging.unmap();
            res
        }
        Ok(Err(err)) => Err(SunTimeBakeGpuError::BufferAsync(err)),
        Err(_) => Err(SunTimeBakeGpuError::MapCancelled),
    }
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

#[derive(Debug)]
struct StaticSunGpuPipelines {
    bgl: wgpu::BindGroupLayout,
    pipe_f32: wgpu::ComputePipeline,
    pipe_f16: Option<wgpu::ComputePipeline>,
}

/// Live static-sun tier state inside the ray pipeline.
#[derive(Debug, Default)]
pub(crate) struct StaticSunTier {
    grid: Option<StaticSunGrid>,
    dec: f32,
    hour: f32,
    far_dist: f32,
    table_dirty: bool,
    /// Opt-in override for the native `enable f16;` kernel (`None` = default policy).
    f16_override: Option<bool>,
    use_f16: bool,
    gpu: Option<StaticSunGpuPipelines>,
}

impl StaticSunTier {
    /// Whether the native `enable f16;` pre-pass pipeline was compiled on this device.
    #[allow(dead_code)]
    pub(crate) fn has_native_f16(&self) -> bool {
        self.gpu.as_ref().is_some_and(|g| g.pipe_f16.is_some())
    }

    /// Whether the native `enable f16;` pre-pass pipeline is currently selected for dispatch.
    #[allow(dead_code)]
    pub(crate) fn is_f16_enabled(&self) -> bool {
        self.has_native_f16() && self.use_f16
    }

    /// Enable or disable the native `enable f16;` pre-pass path (takes effect only when the
    /// active `wgpu::Device` exposes `wgpu::Features::SHADER_F16`).
    #[allow(dead_code)]
    pub(crate) fn set_f16_enabled(&mut self, enabled: bool) {
        self.f16_override = Some(enabled);
        self.use_f16 = enabled && self.has_native_f16();
    }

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
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rh_static_sun_prepass"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let sun_wgsl = static_sun_prepass_packed_wgsl();
            let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rh_static_sun_prepass"),
                source: wgpu::ShaderSource::Wgsl(sun_wgsl.into()),
            });
            let pipe_f32 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("rh_static_sun_prepass"),
                layout: Some(&pl),
                module: &sm,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            let pipe_f16 = if device.features().contains(wgpu::Features::SHADER_F16) {
                let sun_f16_wgsl = static_sun_prepass_packed_f16_wgsl();
                let sm_f16 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("rh_static_sun_prepass_f16"),
                    source: wgpu::ShaderSource::Wgsl(sun_f16_wgsl.into()),
                });
                Some(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("rh_static_sun_prepass_f16"),
                    layout: Some(&pl),
                    module: &sm_f16,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                }))
            } else {
                None
            };
            let has_f16 = pipe_f16.is_some();
            self.gpu = Some(StaticSunGpuPipelines { bgl, pipe_f32, pipe_f16 });
            // Default-off until benchmark confirms > 1.05x M5 Metal speedup; opt-in via `set_f16_enabled(true)`.
            self.use_f16 = has_f16 && self.f16_override.unwrap_or(false);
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
        let gpu = self.gpu.as_ref().expect("sun gpu");
        let _ = pool.ensure_buffer_bind_group(
            device,
            "bg_rh_sun",
            &gpu.bgl,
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
        let (Some(_), Some(gpu)) = (&self.grid, &self.gpu) else {
            return false;
        };
        let pipe = if self.use_f16 {
            gpu.pipe_f16.as_ref().unwrap_or(&gpu.pipe_f32)
        } else {
            &gpu.pipe_f32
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

        assert_eq!(STATIC_SUN_PREPASS_STORAGE_BUFFERS, 3);
        assert!(STATIC_SUN_PREPASS_STORAGE_BUFFERS <= 8);

        // Raw f32 kernel validates under WebGPU core Capabilities::empty().
        let raw_mod = wgpu::naga::front::wgsl::parse_str(WGSL_STATIC_SUN_PREPASS)
            .expect("raw WGSL_STATIC_SUN_PREPASS parse");
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&raw_mod)
            .expect("raw WGSL_STATIC_SUN_PREPASS must validate under Capabilities::empty()");

        // Packed f32 kernel uses unpack2x16float (Capabilities::SHADER_FLOAT16_IN_FLOAT32).
        let src = static_sun_prepass_packed_wgsl();
        let module = wgpu::naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|err| panic!("Naga parse failed:\n{}", err.emit_to_string(&src)));
        Validator::new(
            ValidationFlags::all(),
            Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&module)
        .expect("static_sun_prepass_packed_wgsl must validate in Naga");

        // Native enable f16; kernels validate ONLY with Capabilities::SHADER_FLOAT16.
        let raw_f16_mod = wgpu::naga::front::wgsl::parse_str(WGSL_STATIC_SUN_PREPASS_F16)
            .expect("raw WGSL_STATIC_SUN_PREPASS_F16 parse");
        Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16)
            .validate(&raw_f16_mod)
            .expect("raw WGSL_STATIC_SUN_PREPASS_F16 must validate under SHADER_FLOAT16");
        assert!(
            Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&raw_f16_mod)
                .is_err(),
            "native f16 kernel must be rejected without SHADER_FLOAT16"
        );

        let packed_f16 = static_sun_prepass_packed_f16_wgsl();
        let packed_f16_mod = wgpu::naga::front::wgsl::parse_str(&packed_f16)
            .unwrap_or_else(|err| panic!("Naga f16 parse failed:\n{}", err.emit_to_string(&packed_f16)));
        Validator::new(
            ValidationFlags::all(),
            Capabilities::SHADER_FLOAT16 | Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&packed_f16_mod)
        .expect("static_sun_prepass_packed_f16_wgsl must validate under SHADER_FLOAT16");
        assert!(
            Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16_IN_FLOAT32)
                .validate(&packed_f16_mod)
                .is_err(),
            "packed native f16 kernel must be rejected without SHADER_FLOAT16"
        );
    }

    #[test]
    fn static_sun_grid_cpu_rejects_non_finite_and_zero_normal() {
        let tris = triangles_from_draw_items(&sun_scene());
        let grid = StaticSunGrid::bake(
            &tris,
            0.25,
            StaticSunBakeParams { sky_rays: 4, ..Default::default() },
        );
        let valid = grid
            .visibility(Vec3::new(1.5, 0.0, 1.5), Vec3::Y, SUN_DEC, SUN_HOUR)
            .expect("valid floor point must hit baked grid");
        assert!(valid.is_finite() && (0.0..=1.0).contains(&valid));

        // Non-finite positions, normals, dec, hour, and zero normal must cleanly return None.
        assert!(grid.visibility(Vec3::new(f32::NAN, 0.0, 1.5), Vec3::Y, SUN_DEC, SUN_HOUR).is_none());
        assert!(grid.visibility(Vec3::new(f32::INFINITY, 0.0, 1.5), Vec3::Y, SUN_DEC, SUN_HOUR).is_none());
        assert!(grid.visibility(Vec3::new(1.5, 0.0, 1.5), Vec3::ZERO, SUN_DEC, SUN_HOUR).is_none());
        assert!(grid.visibility(Vec3::new(1.5, 0.0, 1.5), Vec3::new(f32::NAN, 1.0, 0.0), SUN_DEC, SUN_HOUR).is_none());
        assert!(grid.visibility(Vec3::new(1.5, 0.0, 1.5), Vec3::Y, f32::NAN, SUN_HOUR).is_none());
        assert!(grid.visibility(Vec3::new(1.5, 0.0, 1.5), Vec3::Y, SUN_DEC, f32::INFINITY).is_none());
    }

    fn request_strict_default_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok()?;
        let limits = wgpu::Limits::default();
        assert_eq!(limits.max_storage_buffers_per_shader_stage, 8);
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sun_time_bake_strict_default"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            ..Default::default()
        }))
        .ok()
    }

    fn request_hardware_f16_device() -> Option<(wgpu::Device, wgpu::Queue, wgpu::AdapterInfo)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok()?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu
            || !adapter.features().contains(wgpu::Features::SHADER_F16)
        {
            return None;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sun_time_bake_hw_f16"),
            required_features: wgpu::Features::SHADER_F16,
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue, info))
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
    struct TestDenoiserPixelInput {
        diffuse_rgb_refl_dist: [f32; 4],
        specular_rgb_reactive: [f32; 4],
        emissive_pad: [f32; 4],
    }

    #[test]
    fn static_sun_tier_strict_default_limits_and_non_finite_gpu_guard() {
        use crate::gpu_scratch::GpuBufferPool;
        use crate::rays_house::packed_surface::PackedRaysHouseSurface;
        use crate::rays_house::RaysHouseSurface;

        let Some((device, queue)) = request_strict_default_device() else {
            return;
        };
        let tris = triangles_from_draw_items(&sun_scene());
        let grid = StaticSunGrid::bake(
            &tris,
            0.25,
            StaticSunBakeParams { sky_rays: 4, ..Default::default() },
        );

        let (tw, th) = (8u32, 8u32);
        let n_px = (tw * th) as usize;
        let mut surfaces = Vec::with_capacity(n_px);
        for i in 0..n_px {
            let x = -2.8 + 5.6 * ((i % tw as usize) as f32 + 0.5) / tw as f32;
            let z = -2.8 + 5.6 * ((i / tw as usize) as f32 + 0.5) / th as f32;
            surfaces.push(PackedRaysHouseSurface::from_surface(&RaysHouseSurface {
                pos_depth: [x, 0.0, z, 5.0],
                normal_roughness: [0.0, 1.0, 0.0, 0.8],
                albedo_metallic: [0.8, 0.8, 0.8, 0.0],
                motion_flags_id: [0.0, 0.0, 0.0, 1.0],
            }));
        }
        // Inject poisoned inputs directly into PackedRaysHouseSurface:
        // pixel 0: NaN world pos
        surfaces[0].pos = [f32::NAN, 0.0, 0.0];
        // pixel 1: +Inf world pos
        surfaces[1].pos = [f32::INFINITY, 0.0, 0.0];
        // pixel 2: +Inf f16 depth (0x7C00 in low 16 bits)
        surfaces[2].depth_f16_instance_u16 = 0x0000_7C00;
        // pixel 3: NaN f16 depth (0x7E00 in low 16 bits)
        surfaces[3].depth_f16_instance_u16 = 0x0000_7E00;

        let init_den = vec![
            TestDenoiserPixelInput {
                diffuse_rgb_refl_dist: [0.0, 0.0, 0.0, 0.0],
                specular_rgb_reactive: [0.0, 0.0, 0.0, f32::NAN],
                emissive_pad: [0.0; 4],
            };
            n_px
        ];
        let mut pool = GpuBufferPool::new();
        pool.write_slice(&device, &queue, "rh_trace_surf", &surfaces, wgpu::BufferUsages::STORAGE);
        pool.write_slice(
            &device,
            &queue,
            "rh_denoiser_in",
            &init_den,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );

        let mut tier = StaticSunTier::default();
        tier.set(grid.clone(), SUN_DEC, SUN_HOUR, 0.0);
        tier.prepare_frame(&device, &queue, &mut pool, tw, th, Vec3::new(0.0, 8.0, 6.0));
        assert!(!tier.has_native_f16(), "Features::empty() must not compile native f16 pipeline");
        assert!(!tier.is_f16_enabled());
        tier.set_f16_enabled(true);
        assert!(!tier.is_f16_enabled(), "set_f16_enabled(true) must remain off without SHADER_F16");

        let byte_len = (n_px * std::mem::size_of::<TestDenoiserPixelInput>()) as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sun_strict_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        tier.encode(&mut enc, &pool, tw, th);
        enc.copy_buffer_to_buffer(pool.buffer("rh_denoiser_in"), 0, &staging, 0, byte_len);
        queue.submit(Some(enc.finish()));

        // Verify size mismatch guard first (no unmap panic).
        let mut too_big = Vec::<TestDenoiserPixelInput>::new();
        assert!(matches!(
            map_readback_pod_into(&device, &staging, n_px + 1, &mut too_big),
            Err(SunTimeBakeGpuError::SizeMismatch { .. })
        ));

        let mut out: Vec<TestDenoiserPixelInput> = Vec::new();
        map_readback_pod_into(&device, &staging, n_px, &mut out).expect("readback");
        assert_eq!(out.len(), n_px);

        // Zero non-finite outputs anywhere.
        let mut non_finite = 0usize;
        for px in &out {
            for v in px
                .diffuse_rgb_refl_dist
                .iter()
                .chain(&px.specular_rgb_reactive)
                .chain(&px.emissive_pad)
            {
                if !v.is_finite() {
                    non_finite += 1;
                }
            }
        }
        assert_eq!(non_finite, 0, "GPU static-sun prepass leaked non-finite values");

        // Poisoned pixels 0..=3 must NOT receive the -2.0 baked marker.
        for idx in 0..4 {
            assert_eq!(
                out[idx].specular_rgb_reactive[3], 0.0,
                "poisoned pixel {idx} must fall back to rays (marker 0.0)"
            );
        }

        // Valid floor pixels must match CPU visibility.
        let mut matched = 0usize;
        let mut max_err = 0.0f32;
        for i in 4..n_px {
            let x = -2.8 + 5.6 * ((i % tw as usize) as f32 + 0.5) / tw as f32;
            let z = -2.8 + 5.6 * ((i / tw as usize) as f32 + 0.5) / th as f32;
            if let Some(cpu_v) = grid.visibility(Vec3::new(x, 0.0, z), Vec3::Y, SUN_DEC, SUN_HOUR) {
                assert_eq!(out[i].specular_rgb_reactive[3], -2.0);
                let gpu_v = out[i].diffuse_rgb_refl_dist[3];
                max_err = max_err.max((gpu_v - cpu_v).abs());
                matched += 1;
            }
        }
        assert!(matched >= 32, "expected >= 32 floor pixels matched, got {matched}");
        assert!(max_err <= 2e-3, "GPU vs CPU visibility max_err={max_err}");
    }

    #[test]
    fn static_sun_tier_live_f16_parity_and_m5_benchmark() {
        use crate::gpu_scratch::GpuBufferPool;
        use crate::rays_house::packed_surface::PackedRaysHouseSurface;
        use crate::rays_house::RaysHouseSurface;

        let Some((device, queue, info)) = request_hardware_f16_device() else {
            return;
        };
        let tris = triangles_from_draw_items(&sun_scene());
        let grid = StaticSunGrid::bake(
            &tris,
            0.25,
            StaticSunBakeParams { sky_rays: 4, ..Default::default() },
        );

        let (tw, th) = (1920u32, 1080u32);
        let n_px = (tw * th) as usize;
        let mut surfaces = Vec::with_capacity(n_px);
        for iy in 0..th {
            let z = -3.4 + 6.8 * (iy as f32 + 0.5) / th as f32;
            for ix in 0..tw {
                let x = -3.4 + 6.8 * (ix as f32 + 0.5) / tw as f32;
                surfaces.push(PackedRaysHouseSurface::from_surface(&RaysHouseSurface {
                    pos_depth: [x, 0.0, z, 6.0],
                    normal_roughness: [0.0, 1.0, 0.0, 0.8],
                    albedo_metallic: [0.8, 0.8, 0.8, 0.0],
                    motion_flags_id: [0.0, 0.0, 0.0, 1.0],
                }));
            }
        }
        let init_den = vec![TestDenoiserPixelInput::default(); n_px];
        let mut pool = GpuBufferPool::new();
        pool.write_slice(&device, &queue, "rh_trace_surf", &surfaces, wgpu::BufferUsages::STORAGE);
        pool.write_slice(
            &device,
            &queue,
            "rh_denoiser_in",
            &init_den,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );

        let mut tier = StaticSunTier::default();
        tier.set(grid, SUN_DEC, SUN_HOUR, 0.0);
        tier.prepare_frame(&device, &queue, &mut pool, tw, th, Vec3::new(0.0, 8.0, 6.0));
        assert!(tier.has_native_f16(), "SHADER_F16 device must compile native f16 pipeline");

        let byte_len = (n_px * std::mem::size_of::<TestDenoiserPixelInput>()) as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sun_f16_parity_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let run_once = |tier: &mut StaticSunTier, use_f16: bool, dst: &mut Vec<TestDenoiserPixelInput>| {
            tier.set_f16_enabled(use_f16);
            assert_eq!(tier.is_f16_enabled(), use_f16);
            let mut enc = device.create_command_encoder(&Default::default());
            tier.encode(&mut enc, &pool, tw, th);
            enc.copy_buffer_to_buffer(pool.buffer("rh_denoiser_in"), 0, &staging, 0, byte_len);
            queue.submit(Some(enc.finish()));
            map_readback_pod_into(&device, &staging, n_px, dst).expect("readback");
        };

        let mut out_f32 = Vec::new();
        let mut out_f16 = Vec::new();
        run_once(&mut tier, false, &mut out_f32);
        run_once(&mut tier, true, &mut out_f16);

        let mut max_err = 0.0f32;
        let mut non_finite = 0usize;
        let mut marker_mismatches = 0usize;
        let mut covered = 0usize;
        for (a, b) in out_f32.iter().zip(&out_f16) {
            if !a.diffuse_rgb_refl_dist[3].is_finite()
                || !b.diffuse_rgb_refl_dist[3].is_finite()
                || !a.specular_rgb_reactive[3].is_finite()
                || !b.specular_rgb_reactive[3].is_finite()
            {
                non_finite += 1;
            }
            if a.specular_rgb_reactive[3] != b.specular_rgb_reactive[3] {
                marker_mismatches += 1;
            }
            if a.specular_rgb_reactive[3] == -2.0 {
                covered += 1;
                max_err = max_err.max((a.diffuse_rgb_refl_dist[3] - b.diffuse_rgb_refl_dist[3]).abs());
            }
        }
        assert_eq!(non_finite, 0, "non-finite outputs in f32/f16 static-sun prepass");
        assert_eq!(marker_mismatches, 0, "f16 marker mismatch count: {marker_mismatches}");
        assert!(covered > n_px / 2, "expected >50% 1080p pixels covered, got {covered}");
        assert!(max_err <= 2e-3, "f16 vs f32 max_abs_err={max_err} > 2e-3");

        // Honest batched p50 GPU timing (8 dispatches/submit x 11 runs after 2 warmups).
        const BATCH: usize = 8;
        const RUNS: usize = 11;
        let bench = |tier: &mut StaticSunTier, use_f16: bool| -> f64 {
            tier.set_f16_enabled(use_f16);
            for _ in 0..2 {
                let mut enc = device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    for _ in 0..BATCH {
                        let _ = tier.encode_into_pass(&mut pass, &pool, tw, th);
                    }
                }
                queue.submit(Some(enc.finish()));
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
            }
            let mut samples = Vec::with_capacity(RUNS);
            for _ in 0..RUNS {
                let t0 = std::time::Instant::now();
                let mut enc = device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    for _ in 0..BATCH {
                        let _ = tier.encode_into_pass(&mut pass, &pool, tw, th);
                    }
                }
                queue.submit(Some(enc.finish()));
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                samples.push(t0.elapsed().as_secs_f64() * 1e3 / BATCH as f64);
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            samples[RUNS / 2]
        };

        let p50_f32 = bench(&mut tier, false);
        let p50_f16 = bench(&mut tier, true);
        let speedup = p50_f32 / p50_f16.max(1e-9);
        eprintln!(
            "[SunTimeBake-F16] adapter={} ({:?}) 1080p ({covered}/{n_px} covered) | f32={p50_f32:.3} ms vs f16={p50_f16:.3} ms ({speedup:.2}x) | max_abs_err={max_err:.6} | non_finite={non_finite}",
            info.name, info.backend,
        );
    }

    /// Regression test for discrete `normal_bin` tie-breaking in `WGSL_STATIC_SUN_PREPASS_F16`:
    /// a normal proportional to `(1.0, 1.0002, 0.0)` selects bin `2` (`+Y`) in `f32`, whereas
    /// rounding to `f16` before bin selection collapses `x == y` into bin `0` (`+X`) and misses
    /// the baked `+Y` floor cells.
    #[test]
    fn static_sun_tier_f16_normal_bin_tiebreak_matches_f32() {
        use crate::gpu_scratch::GpuBufferPool;
        use crate::rays_house::packed_surface::PackedRaysHouseSurface;
        use crate::rays_house::RaysHouseSurface;

        let n_tie = Vec3::new(1.0, 1.0002, 0.0).normalize();
        assert_eq!(normal_bin(n_tie), 2, "f32 normal_bin must select +Y bin 2");
        let packed = PackedRaysHouseSurface::from_surface(&RaysHouseSurface {
            pos_depth: [1.5, 0.0, 1.5, 6.0],
            normal_roughness: [n_tie.x, n_tie.y, n_tie.z, 0.8],
            albedo_metallic: [0.8, 0.8, 0.8, 0.0],
            motion_flags_id: [0.0, 0.0, 0.0, 1.0],
        });
        let unpacked = packed.to_surface();
        let n_unpacked = Vec3::new(
            unpacked.normal_roughness[0],
            unpacked.normal_roughness[1],
            unpacked.normal_roughness[2],
        )
        .normalize();
        assert_eq!(
            normal_bin(n_unpacked),
            2,
            "packed snorm16x2 octahedral normal must preserve +Y bin 2 tie-break"
        );
        // Confirm that f16 quantization WOULD have collapsed x == y and flipped the bin to 0.
        let xy_f16 = crate::gaussian_causal_splats::pack_f16x2(n_unpacked.x, n_unpacked.y);
        assert_eq!(
            xy_f16 & 0xFFFF,
            xy_f16 >> 16,
            "test normal must sit inside the f16 rounding tie-break boundary"
        );

        let Some((device, queue, _info)) = request_hardware_f16_device() else {
            return;
        };
        let tris = triangles_from_draw_items(&sun_scene());
        let grid = StaticSunGrid::bake(
            &tris,
            0.25,
            StaticSunBakeParams { sky_rays: 4, ..Default::default() },
        );
        let expected_vis = grid
            .visibility(Vec3::new(1.5, 0.0, 1.5), n_unpacked, SUN_DEC, SUN_HOUR)
            .expect("floor cell (+Y bin 2) must cover (1.5, 0.0, 1.5)");

        let surfaces = vec![packed];
        let init_den = vec![TestDenoiserPixelInput::default(); 1];
        let mut pool = GpuBufferPool::new();
        pool.write_slice(&device, &queue, "rh_trace_surf", &surfaces, wgpu::BufferUsages::STORAGE);
        pool.write_slice(
            &device,
            &queue,
            "rh_denoiser_in",
            &init_den,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );

        let mut tier = StaticSunTier::default();
        tier.set(grid, SUN_DEC, SUN_HOUR, 0.0);
        tier.prepare_frame(&device, &queue, &mut pool, 1, 1, Vec3::new(0.0, 8.0, 6.0));
        assert!(tier.has_native_f16());

        let byte_len = std::mem::size_of::<TestDenoiserPixelInput>() as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sun_f16_tiebreak_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut run = |use_f16: bool| -> TestDenoiserPixelInput {
            tier.set_f16_enabled(use_f16);
            let mut enc = device.create_command_encoder(&Default::default());
            tier.encode(&mut enc, &pool, 1, 1);
            enc.copy_buffer_to_buffer(pool.buffer("rh_denoiser_in"), 0, &staging, 0, byte_len);
            queue.submit(Some(enc.finish()));
            let mut out: Vec<TestDenoiserPixelInput> = Vec::new();
            map_readback_pod_into(&device, &staging, 1, &mut out).expect("readback");
            out[0]
        };

        let out_f32 = run(false);
        let out_f16 = run(true);
        assert_eq!(out_f32.specular_rgb_reactive[3], -2.0, "f32 path must hit bin 2");
        assert_eq!(out_f16.specular_rgb_reactive[3], -2.0, "f16 path must also hit bin 2");
        let vis_f32 = out_f32.diffuse_rgb_refl_dist[3];
        let vis_f16 = out_f16.diffuse_rgb_refl_dist[3];
        assert!(vis_f32.is_finite() && vis_f16.is_finite());
        assert!(
            (vis_f32 - expected_vis).abs() <= 2e-3 && (vis_f16 - vis_f32).abs() <= 2e-3,
            "tie-break visibility mismatch: cpu={expected_vis}, f32={vis_f32}, f16={vis_f16}"
        );
    }
}
