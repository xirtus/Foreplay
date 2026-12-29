// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pure-Rust high-to-low UV surface-truth baker for transferring albedo,
//! tangent-space normal, roughness/cavity (`SRMF`), and 16-bit signed
//! displacement from a scan or generated GLB mesh onto a target UV layout
//! (typically [`Person`]'s [`Basis::builtin`] UVs).
//!
//! All rasterization runs directly over target UV triangles' bounding boxes
//! (`O(covered texels)`) with multi-ring frontier seam dilation so UV borders
//! never bleed black or pinch to zero displacement under bilinear sampling.

use crate::basis::Basis;
use crate::body_wrap::TriGrid;
use crate::person::Person;
use std::f32::consts::SQRT_2;

/// An RGBA8 image buffer stored in row-major top-down order (`v = 0` at row 0).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BakedImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl BakedImage {
    /// Allocates a `width × height` image filled with `fill`.
    #[must_use]
    pub fn new(width: u32, height: u32, fill: [u8; 4]) -> Self {
        let count = (width as usize).saturating_mul(height as usize);
        let mut rgba = Vec::with_capacity(count.saturating_mul(4));
        for _ in 0..count {
            rgba.extend_from_slice(&fill);
        }
        Self { width, height, rgba }
    }

    /// Bilinear sample at normalized UV coordinates `(u, v)` clamped to `[0, 1]`,
    /// returning linear-range channels in `[0.0, 1.0]`.
    #[must_use]
    pub fn sample_bilinear(&self, u: f32, v: f32) -> [f32; 4] {
        let expected_len = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|px| px.checked_mul(4));
        if self.width == 0 || self.height == 0 || expected_len.is_none_or(|n| self.rgba.len() < n) {
            return [0.0, 0.0, 0.0, 1.0];
        }
        let w = self.width as i32;
        let h = self.height as i32;
        let fx = u.clamp(0.0, 1.0) * w as f32 - 0.5;
        let fy = v.clamp(0.0, 1.0) * h as f32 - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let cx0 = x0.clamp(0, w - 1) as usize;
        let cy0 = y0.clamp(0, h - 1) as usize;
        let cx1 = (x0 + 1).clamp(0, w - 1) as usize;
        let cy1 = (y0 + 1).clamp(0, h - 1) as usize;
        let ws = self.width as usize;
        let px = |x: usize, y: usize| -> [f32; 4] {
            let o = (y * ws + x) * 4;
            [
                f32::from(self.rgba[o]) / 255.0,
                f32::from(self.rgba[o + 1]) / 255.0,
                f32::from(self.rgba[o + 2]) / 255.0,
                f32::from(self.rgba[o + 3]) / 255.0,
            ]
        };
        let p00 = px(cx0, cy0);
        let p10 = px(cx1, cy0);
        let p01 = px(cx0, cy1);
        let p11 = px(cx1, cy1);
        let mut out = [0.0f32; 4];
        for c in 0..4 {
            let top = p00[c] + (p10[c] - p00[c]) * tx;
            let bot = p01[c] + (p11[c] - p01[c]) * tx;
            out[c] = top + (bot - top) * ty;
        }
        out
    }

    /// Multi-ring isotropic seam dilation over uncovered pixels (`!mask[i]`)
    /// up to `radius_px` rings outward from valid UV island texels.
    pub fn dilate_padding(&mut self, mask: &[bool], radius_px: u32) {
        let w = self.width as usize;
        let h = self.height as usize;
        let total = w.saturating_mul(h);
        if total == 0 || radius_px == 0 || mask.len() != total || self.rgba.len() != total * 4 {
            return;
        }
        let mut filled = mask.to_vec();
        let mut queued = vec![false; total];
        let mut frontier = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if filled[idx] {
                    continue;
                }
                if has_filled_neighbor(&filled, w, h, x, y) {
                    queued[idx] = true;
                    frontier.push(idx);
                }
            }
        }
        let mut updates: Vec<(usize, [u8; 4])> = Vec::new();
        let mut next_frontier = Vec::new();
        for _ in 0..radius_px {
            if frontier.is_empty() {
                break;
            }
            updates.clear();
            next_frontier.clear();
            for &idx in &frontier {
                let x = idx % w;
                let y = idx / w;
                let mut acc = [0.0f32; 4];
                let mut wsum = 0.0f32;
                for (dx, dy, wt) in NEIGHBORS_8 {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                        continue;
                    }
                    let nidx = ny as usize * w + nx as usize;
                    if !filled[nidx] {
                        continue;
                    }
                    let o = nidx * 4;
                    for c in 0..4 {
                        acc[c] += f32::from(self.rgba[o + c]) * wt;
                    }
                    wsum += wt;
                }
                if wsum > 0.0 {
                    let inv = 1.0 / wsum;
                    updates.push((
                        idx,
                        [
                            (acc[0] * inv).round().clamp(0.0, 255.0) as u8,
                            (acc[1] * inv).round().clamp(0.0, 255.0) as u8,
                            (acc[2] * inv).round().clamp(0.0, 255.0) as u8,
                            (acc[3] * inv).round().clamp(0.0, 255.0) as u8,
                        ],
                    ));
                }
            }
            for &(idx, px) in &updates {
                let o = idx * 4;
                self.rgba[o..o + 4].copy_from_slice(&px);
                filled[idx] = true;
            }
            for &(idx, _) in &updates {
                let x = idx % w;
                let y = idx / w;
                for (dx, dy, _) in NEIGHBORS_8 {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                        continue;
                    }
                    let nidx = ny as usize * w + nx as usize;
                    if !filled[nidx] && !queued[nidx] {
                        queued[nidx] = true;
                        next_frontier.push(nidx);
                    }
                }
            }
            std::mem::swap(&mut frontier, &mut next_frontier);
        }
    }
}

/// High-resolution source surface (e.g. Tripo GLB or 3D scan) aligned to the
/// target mesh's coordinate frame.
#[derive(Clone, Debug, Default)]
pub struct SourceSurface {
    pub positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// Optional per-vertex normals aligned with `positions`; computed from
    /// triangle area weights when empty or length-mismatched.
    pub normals: Vec<[f32; 3]>,
    /// Optional per-vertex UVs aligned with `positions` for sampling source maps.
    pub uvs: Vec<[f32; 2]>,
    pub albedo_rgba: Option<BakedImage>,
    /// Optional source tangent-space normal map in OpenGL convention (`+Y` up,
    /// `[0.5, 0.5, 1.0]` flat, sampled with top-left UV origin `+V` down).
    pub normal_rgba: Option<BakedImage>,
    /// Optional roughness map. Reads the Green channel so both glTF
    /// `metallicRoughnessTexture` images and grayscale roughness maps work.
    pub roughness_rgba: Option<BakedImage>,
}

/// Configuration for [`bake_surface_maps`] and [`bake_person_surface_maps`].
#[derive(Clone, Copy, Debug)]
pub struct BakeOptions {
    /// Output square texture resolution in pixels (e.g. `256`, `512`, `1024`).
    pub size: u32,
    /// Maximum closest-point capture radius in metres.
    pub max_dist_m: f32,
    /// Seam dilation radius in pixels outside valid UV islands.
    pub pad_px: u32,
    /// Minimum dot product between target and source normals for valid hits.
    pub normal_dot_min: f32,
}

impl Default for BakeOptions {
    fn default() -> Self {
        Self {
            size: 512,
            max_dist_m: 0.025,
            pad_px: 8,
            normal_dot_min: 0.25,
        }
    }
}

/// Baked UV surface-truth maps ready for GPU upload (`persona_gpu.rs`).
///
/// `normal` uses OpenGL tangent-space convention (`+Y` up, `[0.5, 0.5, 1.0]` flat)
/// matching `persona_gpu.rs` (`map_n.y = -map_raw.y` over cotangent `+dP/dv`).
///
/// Channel contract for `srmf` matches `persona_gpu.rs` (`t_srmf`) and
/// `foreplay-persona::skin_optics`:
/// - **R**: Specular (`F0` scalar, neutral `128`)
/// - **G**: Roughness (GGX microfacet roughness, neutral `150`)
/// - **B**: Cavity/AO derived from local displacement concavity and normal
///   divergence (`255` = unoccluded)
/// - **A**: Vascular flush mask (neutral `128`, evaluated as `srmf.a * 2.0`)
#[derive(Clone, Debug)]
pub struct BakedSurfaceMaps {
    pub size: u32,
    pub albedo: BakedImage,
    pub normal: BakedImage,
    pub srmf: BakedImage,
    /// Signed normal displacement in `0.01 mm` units (`±327.67 mm` range at 10 µm precision).
    pub disp_mm_i16: Vec<i16>,
    /// Fraction of texels directly hit by the target UV rasterizer and matched to source.
    pub coverage: f32,
    /// Mean absolute displacement in millimetres over directly covered texels.
    pub mean_abs_disp_mm: f32,
    /// Maximum absolute displacement in millimetres over directly covered texels.
    pub max_abs_disp_mm: f32,
}

const NEIGHBORS_8: [(isize, isize, f32); 8] = [
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, 1.0 / SQRT_2),
    (1, -1, 1.0 / SQRT_2),
    (-1, 1, 1.0 / SQRT_2),
    (1, 1, 1.0 / SQRT_2),
];

/// Flat tangent-space normal `[0.5, 0.5, 1.0]`.
const FLAT_NORMAL_RGBA: [u8; 4] = [128, 128, 255, 255];
/// Neutral SRMF fallback matching `persona_gpu.rs` (`[128, 150, 255, 128]`).
const NEUTRAL_SRMF_RGBA: [u8; 4] = [128, 150, 255, 128];

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn mul3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l2 = dot3(v, v);
    if l2 > 1e-18 {
        let inv = l2.sqrt().recip();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        fallback
    }
}

fn vertex_normals(positions: &[[f32; 3]], tris: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let mut vn = vec![[0.0f32; 3]; positions.len()];
    for t in tris {
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }
        let f = cross3(sub3(positions[i1], positions[i0]), sub3(positions[i2], positions[i0]));
        for i in [i0, i1, i2] {
            vn[i][0] += f[0];
            vn[i][1] += f[1];
            vn[i][2] += f[2];
        }
    }
    for n in &mut vn {
        *n = normalize_or(*n, [0.0, 0.0, 1.0]);
    }
    vn
}

/// Raw UV-space tangent and bitangent vectors for a triangle.
#[inline]
fn tri_tangent_frame(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    uv0: [f32; 2],
    uv1: [f32; 2],
    uv2: [f32; 2],
) -> Option<([f32; 3], [f32; 3])> {
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let du1 = uv1[0] - uv0[0];
    let dv1 = uv1[1] - uv0[1];
    let du2 = uv2[0] - uv0[0];
    let dv2 = uv2[1] - uv0[1];
    let det = du1 * dv2 - du2 * dv1;
    if det.abs() <= 1e-12 {
        return None;
    }
    let inv = det.recip();
    let t = mul3(sub3(mul3(e1, dv2), mul3(e2, dv1)), inv);
    let b = mul3(sub3(mul3(e2, du1), mul3(e1, du2)), inv);
    Some((t, b))
}

/// Non-orthogonal cotangent basis aligned with unit normal `n`, matching
/// `foreplay_render::persona_gpu::eval_cotangent_basis` verbatim.
#[inline]
fn cotangent_tbn(n: [f32; 3], raw: Option<([f32; 3], [f32; 3])>) -> ([f32; 3], [f32; 3], [f32; 3]) {
    if let Some((t_raw, b_raw)) = raw {
        let t_proj = sub3(t_raw, mul3(n, dot3(n, t_raw)));
        let b_proj = sub3(b_raw, mul3(n, dot3(n, b_raw)));
        let t_len2 = dot3(t_proj, t_proj);
        let b_len2 = dot3(b_proj, b_proj);
        if t_len2 > 1e-12 && b_len2 > 1e-12 {
            let t = mul3(t_proj, t_len2.sqrt().recip());
            let b = mul3(b_proj, b_len2.sqrt().recip());
            let c = dot3(t, b);
            if 1.0 - c * c > 1e-6 {
                return (t, b, n);
            }
        }
    }
    let up = if n[1].abs() > 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let t = normalize_or(cross3(up, n), [1.0, 0.0, 0.0]);
    let b = cross3(n, t);
    (t, b, n)
}

/// Projects world normal `src_n` into the inverse of `(t, b, n)` (where `t ⊥ n`, `b ⊥ n`,
/// and `t`/`b` may be non-orthogonal), returning OpenGL (+Y up) tangent coordinates matching
/// `persona_gpu.rs`'s `tbn[0]*x + tbn[1]*(-y) + n*z` reconstruction.
#[inline]
fn encode_in_cotangent_basis(
    src_n: [f32; 3],
    t: [f32; 3],
    b: [f32; 3],
    n: [f32; 3],
) -> [f32; 3] {
    let c = dot3(t, b);
    let det = 1.0 - c * c;
    let u = dot3(src_n, t);
    let v = dot3(src_n, b);
    let (mx, my_gpu) = if det > 1e-6 {
        let inv = det.recip();
        ((u - c * v) * inv, (v - c * u) * inv)
    } else {
        (u, v)
    };
    let mz = dot3(src_n, n);
    normalize_or([mx, -my_gpu, mz], [0.0, 0.0, 1.0])
}

/// Orthonormal TBN basis aligned with unit normal `n`, preserving UV handedness.
#[inline]
fn orthonormal_tbn(n: [f32; 3], raw: Option<([f32; 3], [f32; 3])>) -> ([f32; 3], [f32; 3], [f32; 3]) {
    if let Some((t_raw, b_raw)) = raw {
        let t_proj = sub3(t_raw, mul3(n, dot3(n, t_raw)));
        let t_len2 = dot3(t_proj, t_proj);
        if t_len2 > 1e-12 {
            let t = mul3(t_proj, t_len2.sqrt().recip());
            let b_orth = cross3(n, t);
            let handed = if dot3(b_orth, b_raw) < 0.0 { -1.0 } else { 1.0 };
            return (t, mul3(b_orth, handed), n);
        }
    }
    let up = if n[1].abs() > 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let t = normalize_or(cross3(up, n), [1.0, 0.0, 0.0]);
    let b = cross3(n, t);
    (t, b, n)
}

#[inline]
fn has_filled_neighbor(filled: &[bool], w: usize, h: usize, x: usize, y: usize) -> bool {
    for (dx, dy, _) in NEIGHBORS_8 {
        let nx = x as isize + dx;
        let ny = y as isize + dy;
        if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
            if filled[ny as usize * w + nx as usize] {
                return true;
            }
        }
    }
    false
}

/// Dilates scalar displacement values over uncovered pixels using the same
/// multi-ring frontier BFS as [`BakedImage::dilate_padding`].
fn dilate_scalar_f32(values: &mut [f32], mask: &[bool], size: usize, radius_px: u32) {
    let total = size.saturating_mul(size);
    if total == 0 || radius_px == 0 || values.len() != total || mask.len() != total {
        return;
    }
    let mut filled = mask.to_vec();
    let mut queued = vec![false; total];
    let mut frontier = Vec::new();
    for y in 0..size {
        for x in 0..size {
            let idx = y * size + x;
            if !filled[idx] && has_filled_neighbor(&filled, size, size, x, y) {
                queued[idx] = true;
                frontier.push(idx);
            }
        }
    }
    let mut updates: Vec<(usize, f32)> = Vec::new();
    let mut next_frontier = Vec::new();
    for _ in 0..radius_px {
        if frontier.is_empty() {
            break;
        }
        updates.clear();
        next_frontier.clear();
        for &idx in &frontier {
            let x = idx % size;
            let y = idx / size;
            let mut acc = 0.0f32;
            let mut wsum = 0.0f32;
            for (dx, dy, wt) in NEIGHBORS_8 {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx < 0 || ny < 0 || nx >= size as isize || ny >= size as isize {
                    continue;
                }
                let nidx = ny as usize * size + nx as usize;
                if filled[nidx] {
                    acc += values[nidx] * wt;
                    wsum += wt;
                }
            }
            if wsum > 0.0 {
                updates.push((idx, acc / wsum));
            }
        }
        for &(idx, v) in &updates {
            values[idx] = v;
            filled[idx] = true;
        }
        for &(idx, _) in &updates {
            let x = idx % size;
            let y = idx / size;
            for (dx, dy, _) in NEIGHBORS_8 {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx < 0 || ny < 0 || nx >= size as isize || ny >= size as isize {
                    continue;
                }
                let nidx = ny as usize * size + nx as usize;
                if !filled[nidx] && !queued[nidx] {
                    queued[nidx] = true;
                    next_frontier.push(nidx);
                }
            }
        }
        std::mem::swap(&mut frontier, &mut next_frontier);
    }
}

#[inline]
fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Bakes high-resolution source surface maps onto a target mesh's UV atlas.
#[must_use]
pub fn bake_surface_maps(
    target_positions: &[[f32; 3]],
    target_tris: &[[u32; 3]],
    target_uvs: &[[f32; 2]],
    target_uv_tris: &[[u32; 3]],
    source: &SourceSurface,
    opts: BakeOptions,
) -> BakedSurfaceMaps {
    let size = opts.size;
    let total = (size as usize).saturating_mul(size as usize);
    let mut albedo = BakedImage::new(size, size, [0, 0, 0, 0]);
    let mut normal = BakedImage::new(size, size, FLAT_NORMAL_RGBA);
    let mut srmf = BakedImage::new(size, size, NEUTRAL_SRMF_RGBA);
    if size == 0
        || target_positions.is_empty()
        || target_tris.is_empty()
        || target_uvs.is_empty()
        || target_uv_tris.is_empty()
        || source.positions.is_empty()
        || source.triangles.is_empty()
    {
        return BakedSurfaceMaps {
            size,
            albedo,
            normal,
            srmf,
            disp_mm_i16: vec![0; total],
            coverage: 0.0,
            mean_abs_disp_mm: 0.0,
            max_abs_disp_mm: 0.0,
        };
    }

    let max_dist = opts.max_dist_m.max(1e-5);
    let cell = (max_dist * 0.35).clamp(0.004, 0.04);
    let grid = TriGrid::new(&source.positions, &source.triangles, cell);
    let target_normals = vertex_normals(target_positions, target_tris);
    let owned_src_normals;
    let src_normals: &[[f32; 3]] = if source.normals.len() == source.positions.len() {
        &source.normals
    } else {
        owned_src_normals = vertex_normals(&source.positions, &source.triangles);
        &owned_src_normals
    };
    let has_src_uvs = source.uvs.len() == source.positions.len();
    let sample_src_normal_map = has_src_uvs && source.normal_rgba.is_some();

    let mut covered = vec![false; total];
    let mut disp_m = vec![0.0f32; total];
    let mut world_normals = vec![[0.0f32; 3]; total];
    let mut covered_count = 0usize;
    let mut abs_disp_sum_mm = 0.0f64;
    let mut max_abs_disp_mm = 0.0f32;
    let size_f = size as f32;
    let max_px = (size - 1) as i32;
    let inv_size = size_f.recip();

    for (tri, uv_tri) in target_tris.iter().zip(target_uv_tris) {
        let (p0i, p1i, p2i) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (u0i, u1i, u2i) = (uv_tri[0] as usize, uv_tri[1] as usize, uv_tri[2] as usize);
        if p0i >= target_positions.len()
            || p1i >= target_positions.len()
            || p2i >= target_positions.len()
            || u0i >= target_uvs.len()
            || u1i >= target_uvs.len()
            || u2i >= target_uvs.len()
        {
            continue;
        }
        let p0 = target_positions[p0i];
        let p1 = target_positions[p1i];
        let p2 = target_positions[p2i];
        let n0 = target_normals[p0i];
        let n1 = target_normals[p1i];
        let n2 = target_normals[p2i];
        let uv0 = target_uvs[u0i];
        let uv1 = target_uvs[u1i];
        let uv2 = target_uvs[u2i];

        // Triangle area in UV space; skip degenerate slivers.
        let e1u = uv1[0] - uv0[0];
        let e1v = uv1[1] - uv0[1];
        let e2u = uv2[0] - uv0[0];
        let e2v = uv2[1] - uv0[1];
        let uv_area = e1u * e2v - e2u * e1v;
        if uv_area.abs() <= 1e-12 {
            continue;
        }
        let inv_area = uv_area.recip();
        let raw_tgt_tb = tri_tangent_frame(p0, p1, p2, uv0, uv1, uv2);

        let min_u = uv0[0].min(uv1[0]).min(uv2[0]);
        let max_u = uv0[0].max(uv1[0]).max(uv2[0]);
        let min_v = uv0[1].min(uv1[1]).min(uv2[1]);
        let max_v = uv0[1].max(uv1[1]).max(uv2[1]);
        let x0 = (min_u * size_f - 0.5).floor().clamp(0.0, max_px as f32) as i32;
        let x1 = (max_u * size_f - 0.5).ceil().clamp(0.0, max_px as f32) as i32;
        let y0 = (min_v * size_f - 0.5).floor().clamp(0.0, max_px as f32) as i32;
        let y1 = (max_v * size_f - 0.5).ceil().clamp(0.0, max_px as f32) as i32;

        for py in y0..=y1 {
            let v = (py as f32 + 0.5) * inv_size;
            let row = py as usize * size as usize;
            for px in x0..=x1 {
                let idx = row + px as usize;
                if covered[idx] {
                    continue;
                }
                let u = (px as f32 + 0.5) * inv_size;
                let du = u - uv0[0];
                let dv = v - uv0[1];
                let b1 = (du * e2v - e2u * dv) * inv_area;
                let b2 = (e1u * dv - du * e1v) * inv_area;
                let b0 = 1.0 - b1 - b2;
                const EDGE_EPS: f32 = -1e-4;
                if b0 < EDGE_EPS || b1 < EDGE_EPS || b2 < EDGE_EPS {
                    continue;
                }
                let tgt_pos = [
                    p0[0] * b0 + p1[0] * b1 + p2[0] * b2,
                    p0[1] * b0 + p1[1] * b1 + p2[1] * b2,
                    p0[2] * b0 + p1[2] * b1 + p2[2] * b2,
                ];
                let tgt_n = normalize_or(
                    [
                        n0[0] * b0 + n1[0] * b1 + n2[0] * b2,
                        n0[1] * b0 + n1[1] * b1 + n2[1] * b2,
                        n0[2] * b0 + n1[2] * b1 + n2[2] * b2,
                    ],
                    [0.0, 0.0, 1.0],
                );

                let Some(hit) = grid.closest_hit_facing(tgt_pos, max_dist, tgt_n, opts.normal_dot_min)
                else {
                    continue;
                };
                let st = source.triangles[hit.tri as usize];
                let (s0, s1, s2) = (st[0] as usize, st[1] as usize, st[2] as usize);
                let [sb0, sb1, sb2] = hit.bary;
                let sn0 = src_normals[s0];
                let sn1 = src_normals[s1];
                let sn2 = src_normals[s2];
                let mut src_n = normalize_or(
                    [
                        sn0[0] * sb0 + sn1[0] * sb1 + sn2[0] * sb2,
                        sn0[1] * sb0 + sn1[1] * sb1 + sn2[1] * sb2,
                        sn0[2] * sb0 + sn1[2] * sb1 + sn2[2] * sb2,
                    ],
                    hit.normal,
                );
                let src_uv = if has_src_uvs {
                    let su0 = source.uvs[s0];
                    let su1 = source.uvs[s1];
                    let su2 = source.uvs[s2];
                    Some([
                        su0[0] * sb0 + su1[0] * sb1 + su2[0] * sb2,
                        su0[1] * sb0 + su1[1] * sb1 + su2[1] * sb2,
                    ])
                } else {
                    None
                };

                if sample_src_normal_map
                    && let (Some(nmap), Some(suv)) = (source.normal_rgba.as_ref(), src_uv)
                {
                    let sampled = nmap.sample_bilinear(suv[0], suv[1]);
                    // OpenGL / glTF 2.0 tangent-space normal maps (+Y up) sampled with
                    // top-left UV origin (+V down) negate Y before projecting onto +dP/dv.
                    let tn = normalize_or(
                        [
                            sampled[0] * 2.0 - 1.0,
                            -(sampled[1] * 2.0 - 1.0),
                            sampled[2] * 2.0 - 1.0,
                        ],
                        [0.0, 0.0, 1.0],
                    );
                    let raw_src_tb = tri_tangent_frame(
                        source.positions[s0],
                        source.positions[s1],
                        source.positions[s2],
                        source.uvs[s0],
                        source.uvs[s1],
                        source.uvs[s2],
                    );
                    let (st_v, sb_v, sn_v) = orthonormal_tbn(src_n, raw_src_tb);
                    src_n = normalize_or(
                        add3(add3(mul3(st_v, tn[0]), mul3(sb_v, tn[1])), mul3(sn_v, tn[2])),
                        src_n,
                    );
                }

                let (tt, tb, tn) = cotangent_tbn(tgt_n, raw_tgt_tb);
                // Encode in the inverse of persona_gpu::eval_cotangent_basis (OpenGL +Y up:
                // renderer evaluates normalize(tbn[0]*x + tbn[1]*(-y) + n*z)).
                let tan_n = encode_in_cotangent_basis(src_n, tt, tb, tn);
                let o = idx * 4;
                normal.rgba[o] = to_u8(tan_n[0] * 0.5 + 0.5);
                normal.rgba[o + 1] = to_u8(tan_n[1] * 0.5 + 0.5);
                normal.rgba[o + 2] = to_u8(tan_n[2] * 0.5 + 0.5);
                normal.rgba[o + 3] = 255;

                let alb = if let (Some(amap), Some(suv)) = (source.albedo_rgba.as_ref(), src_uv) {
                    let c = amap.sample_bilinear(suv[0], suv[1]);
                    [to_u8(c[0]), to_u8(c[1]), to_u8(c[2]), 255]
                } else {
                    [204, 158, 134, 255]
                };
                albedo.rgba[o..o + 4].copy_from_slice(&alb);

                let rough_u8 = if let (Some(rmap), Some(suv)) = (source.roughness_rgba.as_ref(), src_uv) {
                    to_u8(rmap.sample_bilinear(suv[0], suv[1])[1])
                } else {
                    NEUTRAL_SRMF_RGBA[1]
                };
                // Specular (R), Roughness (G), Cavity/AO (B filled below), Flush (A neutral 128).
                srmf.rgba[o] = NEUTRAL_SRMF_RGBA[0];
                srmf.rgba[o + 1] = rough_u8;
                srmf.rgba[o + 2] = 255;
                srmf.rgba[o + 3] = NEUTRAL_SRMF_RGBA[3];

                let d = dot3(sub3(hit.point, tgt_pos), tgt_n);
                disp_m[idx] = d;
                world_normals[idx] = src_n;
                covered[idx] = true;
                covered_count += 1;
                let abs_mm = d.abs() * 1000.0;
                abs_disp_sum_mm += f64::from(abs_mm);
                if abs_mm > max_abs_disp_mm {
                    max_abs_disp_mm = abs_mm;
                }
            }
        }
    }

    // Derive micro-cavity / AO in `srmf.B` from local displacement concavity
    // and neighbor normal divergence over directly covered texels.
    let s = size as usize;
    for y in 0..s {
        for x in 0..s {
            let idx = y * s + x;
            if !covered[idx] {
                continue;
            }
            let d0 = disp_m[idx];
            let n0 = world_normals[idx];
            let mut d_sum = 0.0f32;
            let mut div_sum = 0.0f32;
            let mut w_sum = 0.0f32;
            for (dx, dy, wt) in NEIGHBORS_8 {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx < 0 || ny < 0 || nx >= s as isize || ny >= s as isize {
                    continue;
                }
                let nidx = ny as usize * s + nx as usize;
                if !covered[nidx] {
                    continue;
                }
                d_sum += disp_m[nidx] * wt;
                div_sum += (1.0 - dot3(n0, world_normals[nidx]).clamp(-1.0, 1.0)) * wt;
                w_sum += wt;
            }
            let ao = if w_sum > 0.0 {
                // Positive laplacian (neighbors protrude farther than center) indicates a crease/pit.
                let concavity = ((d_sum / w_sum - d0) * 180.0).max(0.0);
                let normal_div = (div_sum / w_sum) * 0.45;
                (1.0 - concavity - normal_div).clamp(0.25, 1.0)
            } else {
                1.0
            };
            srmf.rgba[idx * 4 + 2] = to_u8(ao);
        }
    }

    if opts.pad_px > 0 {
        albedo.dilate_padding(&covered, opts.pad_px);
        normal.dilate_padding(&covered, opts.pad_px);
        srmf.dilate_padding(&covered, opts.pad_px);
        dilate_scalar_f32(&mut disp_m, &covered, s, opts.pad_px);
    }

    let disp_mm_i16 = disp_m
        .into_iter()
        .map(|d| (d * 100_000.0).round().clamp(-32_767.0, 32_767.0) as i16)
        .collect();
    let coverage = if total > 0 {
        covered_count as f32 / total as f32
    } else {
        0.0
    };
    let mean_abs_disp_mm = if covered_count > 0 {
        (abs_disp_sum_mm / covered_count as f64) as f32
    } else {
        0.0
    };

    BakedSurfaceMaps {
        size,
        albedo,
        normal,
        srmf,
        disp_mm_i16,
        coverage,
        mean_abs_disp_mm,
        max_abs_disp_mm,
    }
}

/// Convenience wrapper baking `source` (aligned in Genny T-pose space, metres)
/// onto `person`'s [`Basis::builtin`] UV atlas.
#[must_use]
pub fn bake_person_surface_maps(
    person: &Person,
    source: &SourceSurface,
    opts: BakeOptions,
) -> BakedSurfaceMaps {
    let basis = Basis::builtin();
    bake_surface_maps(
        &person.body.rest_positions,
        &basis.triangles,
        &basis.uvs,
        &basis.uv_triangles,
        source,
        opts,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::person::PersonRecipe;
    use std::time::Instant;

    fn make_quad(z: f32, normal_offset_fn: impl Fn(f32, f32) -> f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<[f32; 2]>) {
        let positions = vec![
            [-0.1, -0.1, z + normal_offset_fn(0.0, 0.0)],
            [0.1, -0.1, z + normal_offset_fn(1.0, 0.0)],
            [0.1, 0.1, z + normal_offset_fn(1.0, 1.0)],
            [-0.1, 0.1, z + normal_offset_fn(0.0, 1.0)],
        ];
        let uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let tris = vec![[0, 1, 2], [0, 2, 3]];
        (positions, tris, uvs)
    }

    fn make_inset_quad(z: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<[f32; 2]>) {
        let positions = vec![
            [-0.1, -0.1, z],
            [0.1, -0.1, z],
            [0.1, 0.1, z],
            [-0.1, 0.1, z],
        ];
        let uvs = vec![[0.15, 0.15], [0.85, 0.15], [0.85, 0.85], [0.15, 0.85]];
        let tris = vec![[0, 1, 2], [0, 2, 3]];
        (positions, tris, uvs)
    }

    #[test]
    fn albedo_checkerboard_transfer_and_seam_dilation() {
        let src_sz = 128u32;
        let mut albedo = BakedImage::new(src_sz, src_sz, [0, 0, 0, 255]);
        for y in 0..src_sz {
            for x in 0..src_sz {
                let cx = (x / 16) % 2;
                let cy = (y / 16) % 2;
                let color = if (cx ^ cy) == 0 {
                    [220, 64, 48, 255]
                } else {
                    [40, 180, 210, 255]
                };
                let o = ((y * src_sz + x) * 4) as usize;
                albedo.rgba[o..o + 4].copy_from_slice(&color);
            }
        }
        let (sp, st, suv) = make_quad(0.0, |_, _| 0.0);
        let (tp, tt, tuv) = make_inset_quad(0.0);
        let source = SourceSurface {
            positions: sp,
            triangles: st,
            uvs: suv,
            albedo_rgba: Some(albedo.clone()),
            ..Default::default()
        };
        let opts = BakeOptions {
            size: 128,
            max_dist_m: 0.02,
            pad_px: 8,
            normal_dot_min: 0.25,
        };
        let baked = bake_surface_maps(&tp, &tt, &tuv, &tt, &source, opts);
        let mut mse = 0.0f64;
        let mut n = 0usize;
        let lo = (0.15 * 128.0_f32).ceil() as u32 + 1;
        let hi = (0.85 * 128.0_f32).floor() as u32 - 1;
        for py in lo..hi {
            for px in lo..hi {
                let v = (py as f32 + 0.5) / 128.0;
                let u = (px as f32 + 0.5) / 128.0;
                // Map target inset UV [0.15, 0.85] back to source UV [0, 1].
                let su = (u - 0.15) / 0.70;
                let sv = (v - 0.15) / 0.70;
                let expected = albedo.sample_bilinear(su, sv);
                let o = ((py * 128 + px) * 4) as usize;
                for c in 0..3 {
                    let got = f64::from(baked.albedo.rgba[o + c]);
                    let exp = f64::from(expected[c]) * 255.0;
                    mse += (got - exp) * (got - exp);
                    n += 1;
                }
            }
        }
        mse /= n.max(1) as f64;
        let psnr = if mse <= 1e-9 {
            99.0
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        };
        eprintln!("scan_bake albedo checkerboard: mse={mse:.4} psnr={psnr:.2} dB coverage={:.3}", baked.coverage);
        assert!(psnr > 35.0, "expected PSNR > 35 dB, got {psnr:.2} dB");

        // Verify seam-dilated ring immediately outside [0.15, 0.85] has zero black bleed.
        let seam_x = (0.15 * 128.0_f32).floor() as u32 - 3;
        let seam_y = 64;
        let o = ((seam_y * 128 + seam_x) * 4) as usize;
        let lum = u32::from(baked.albedo.rgba[o])
            + u32::from(baked.albedo.rgba[o + 1])
            + u32::from(baked.albedo.rgba[o + 2]);
        assert!(lum > 100 && baked.albedo.rgba[o + 3] == 255, "black seam bleed detected at ({seam_x},{seam_y}): {:?}", &baked.albedo.rgba[o..o+4]);
    }

    #[test]
    fn tangent_space_normal_transfer_within_two_degrees() {
        let (tp, tt, tuv) = make_quad(0.0, |_, _| 0.0);
        // Source plane tilted by 25° around +Y, plus explicit smooth normals.
        let angle = 25.0_f32.to_radians();
        let (s, c) = angle.sin_cos();
        let tilt_n = [s, 0.0, c];
        let sp = vec![
            [-0.12 * c, -0.12, 0.12 * s],
            [0.12 * c, -0.12, -0.12 * s],
            [0.12 * c, 0.12, -0.12 * s],
            [-0.12 * c, 0.12, 0.12 * s],
        ];
        let source = SourceSurface {
            positions: sp,
            triangles: tt.clone(),
            normals: vec![tilt_n; 4],
            uvs: tuv.clone(),
            ..Default::default()
        };
        let baked = bake_surface_maps(
            &tp,
            &tt,
            &tuv,
            &tt,
            &source,
            BakeOptions {
                size: 64,
                max_dist_m: 0.08,
                pad_px: 4,
                normal_dot_min: 0.25,
            },
        );
        let o = ((32 * 64 + 32) * 4) as usize;
        let dec = normalize_or(
            [
                f32::from(baked.normal.rgba[o]) / 255.0 * 2.0 - 1.0,
                f32::from(baked.normal.rgba[o + 1]) / 255.0 * 2.0 - 1.0,
                f32::from(baked.normal.rgba[o + 2]) / 255.0 * 2.0 - 1.0,
            ],
            [0.0, 0.0, 1.0],
        );
        let err_deg = dot3(dec, tilt_n).clamp(-1.0, 1.0).acos().to_degrees();
        eprintln!("scan_bake normal tilt: expected={tilt_n:?} got={dec:?} err={err_deg:.3} deg");
        assert!(err_deg < 2.0, "angular error {err_deg:.3}° exceeded 2°");
        // Verify SRMF contract: neutral specular (128), neutral roughness (150), neutral flush (128).
        assert_eq!(baked.srmf.rgba[o], 128);
        assert_eq!(baked.srmf.rgba[o + 1], 150);
        assert_eq!(baked.srmf.rgba[o + 3], 128);
    }

    #[test]
    fn signed_displacement_16bit_accuracy() {
        let (tp, tt, tuv) = make_quad(0.0, |_, _| 0.0);
        for expected_mm in [2.5f32, -1.8f32] {
            let z = expected_mm * 0.001;
            let (sp, st, suv) = make_quad(z, |_, _| 0.0);
            let source = SourceSurface {
                positions: sp,
                triangles: st,
                uvs: suv,
                ..Default::default()
            };
            let baked = bake_surface_maps(
                &tp,
                &tt,
                &tuv,
                &tt,
                &source,
                BakeOptions {
                    size: 64,
                    max_dist_m: 0.01,
                    pad_px: 2,
                    normal_dot_min: 0.5,
                },
            );
            let got_mm = f32::from(baked.disp_mm_i16[32 * 64 + 32]) * 0.01;
            let err_mm = (got_mm - expected_mm).abs();
            eprintln!("scan_bake disp: expected={expected_mm:.3}mm got={got_mm:.3}mm err={err_mm:.4}mm");
            assert!(err_mm < 0.05, "displacement error {err_mm:.4} mm >= 0.05 mm");
        }
    }

    #[test]
    fn person_self_and_perturbed_bake_round_trip() {
        let person = Person::new(&PersonRecipe::default()).unwrap();
        let basis = Basis::builtin();
        let mut src_pos = person.body.rest_positions.clone();
        let self_source = SourceSurface {
            positions: src_pos.clone(),
            triangles: basis.triangles.clone(),
            ..Default::default()
        };
        let t256 = Instant::now();
        let self_256 = bake_person_surface_maps(
            &person,
            &self_source,
            BakeOptions {
                size: 256,
                max_dist_m: 0.025,
                pad_px: 8,
                normal_dot_min: 0.25,
            },
        );
        let ms_256 = t256.elapsed().as_secs_f64() * 1000.0;
        let t512 = Instant::now();
        let self_512 = bake_person_surface_maps(
            &person,
            &self_source,
            BakeOptions {
                size: 512,
                max_dist_m: 0.025,
                pad_px: 8,
                normal_dot_min: 0.25,
            },
        );
        let ms_512 = t512.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "scan_bake Person self-bake: 256^2={ms_256:.1}ms (cov={:.3}, mean_disp={:.4}mm) 512^2={ms_512:.1}ms (cov={:.3}, mean_disp={:.4}mm)",
            self_256.coverage,
            self_256.mean_abs_disp_mm,
            self_512.coverage,
            self_512.mean_abs_disp_mm
        );
        assert!(self_256.coverage > 0.35, "low coverage {}", self_256.coverage);
        assert!(self_256.mean_abs_disp_mm < 0.2, "self mean disp {} mm", self_256.mean_abs_disp_mm);
        assert!(self_512.coverage > 0.35, "low 512 coverage {}", self_512.coverage);

        // Perturb outward along vertex normals by +2.0 mm and verify baked displacement picks it up.
        let vn = vertex_normals(&src_pos, &basis.triangles);
        for (p, n) in src_pos.iter_mut().zip(&vn) {
            for k in 0..3 {
                p[k] += n[k] * 0.002;
            }
        }
        let pert_source = SourceSurface {
            positions: src_pos,
            triangles: basis.triangles.clone(),
            ..Default::default()
        };
        let pert_256 = bake_person_surface_maps(
            &person,
            &pert_source,
            BakeOptions {
                size: 256,
                max_dist_m: 0.025,
                pad_px: 8,
                normal_dot_min: 0.25,
            },
        );
        eprintln!(
            "scan_bake Person perturbed +2mm: cov={:.3} mean_abs_disp={:.3}mm max_abs_disp={:.3}mm",
            pert_256.coverage, pert_256.mean_abs_disp_mm, pert_256.max_abs_disp_mm
        );
        assert!(
            pert_256.mean_abs_disp_mm > 1.2 && pert_256.mean_abs_disp_mm < 2.5,
            "unexpected perturbed mean disp {} mm",
            pert_256.mean_abs_disp_mm
        );
    }

    #[test]
    fn source_normal_map_and_roughness_map_transfer() {
        let (tp, tt, tuv) = make_quad(0.0, |_, _| 0.0);
        // Source carries a tilted tangent-space normal (~20° toward +X) and roughness = 90/255 in G.
        let angle = 20.0_f32.to_radians();
        let tn = [angle.sin(), 0.0, angle.cos()];
        let nmap = BakedImage::new(
            16,
            16,
            [
                to_u8(tn[0] * 0.5 + 0.5),
                to_u8(tn[1] * 0.5 + 0.5),
                to_u8(tn[2] * 0.5 + 0.5),
                255,
            ],
        );
        let rmap = BakedImage::new(16, 16, [0, 90, 0, 255]);
        let source = SourceSurface {
            positions: tp.clone(),
            triangles: tt.clone(),
            uvs: tuv.clone(),
            normal_rgba: Some(nmap),
            roughness_rgba: Some(rmap),
            ..Default::default()
        };
        let baked = bake_surface_maps(
            &tp,
            &tt,
            &tuv,
            &tt,
            &source,
            BakeOptions {
                size: 32,
                max_dist_m: 0.01,
                pad_px: 2,
                normal_dot_min: 0.5,
            },
        );
        let o = ((16 * 32 + 16) * 4) as usize;
        let dec = normalize_or(
            [
                f32::from(baked.normal.rgba[o]) / 255.0 * 2.0 - 1.0,
                f32::from(baked.normal.rgba[o + 1]) / 255.0 * 2.0 - 1.0,
                f32::from(baked.normal.rgba[o + 2]) / 255.0 * 2.0 - 1.0,
            ],
            [0.0, 0.0, 1.0],
        );
        let err_deg = dot3(dec, tn).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(err_deg < 2.0, "source normal map transfer error {err_deg:.3}° >= 2°");
        assert_eq!(baked.srmf.rgba[o + 1], 90, "expected roughness G=90");
    }

    #[test]
    fn opengl_normal_map_vertical_tilt_matches_persona_gpu_top_left_uv() {
        // Top-left UV origin matching mhr_people.fpb and glTF 2.0: v=0 at top (+Y), v=1 at bottom (-Y).
        let tp = vec![
            [-0.1, 0.1, 0.0],
            [0.1, 0.1, 0.0],
            [0.1, -0.1, 0.0],
            [-0.1, -0.1, 0.0],
        ];
        let tuv = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let tt = vec![[0, 3, 2], [0, 2, 1]];
        let target_n = [0.0, 0.0, 1.0];
        let raw_tb = tri_tangent_frame(tp[0], tp[3], tp[2], tuv[0], tuv[3], tuv[2]);
        let (tt_v, tb_v, tn_v) = orthonormal_tbn(target_n, raw_tb);

        // Case 1: geometry normal tilted +25 deg upward toward +Y.
        let angle = 25.0_f32.to_radians();
        let (s, c) = angle.sin_cos();
        let expected_up = [0.0, s, c];
        let src_geom = SourceSurface {
            positions: tp.clone(),
            triangles: tt.clone(),
            normals: vec![expected_up; 4],
            uvs: tuv.clone(),
            ..Default::default()
        };
        let opts = BakeOptions {
            size: 64,
            max_dist_m: 0.02,
            pad_px: 2,
            normal_dot_min: 0.25,
        };
        let baked_geom = bake_surface_maps(&tp, &tt, &tuv, &tt, &src_geom, opts);
        let o = ((32 * 64 + 32) * 4) as usize;
        let decode_persona_gpu = |img: &BakedImage| {
            let map_raw = [
                f32::from(img.rgba[o]) / 255.0 * 2.0 - 1.0,
                f32::from(img.rgba[o + 1]) / 255.0 * 2.0 - 1.0,
                f32::from(img.rgba[o + 2]) / 255.0 * 2.0 - 1.0,
            ];
            // Exact persona_gpu.rs:2044 + perturb_normal_cotangent formula (tbn[1] = +dP/dv).
            normalize_or(
                add3(
                    add3(mul3(tt_v, map_raw[0]), mul3(tb_v, -map_raw[1])),
                    mul3(tn_v, map_raw[2]),
                ),
                [0.0, 0.0, 1.0],
            )
        };
        assert!(
            baked_geom.normal.rgba[o + 1] > 128,
            "expected OpenGL +Y green > 128, got {}",
            baked_geom.normal.rgba[o + 1]
        );
        let dec_geom = decode_persona_gpu(&baked_geom.normal);
        let err_geom = dot3(dec_geom, expected_up).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            err_geom < 2.0,
            "top-left UV vertical geometry tilt error {err_geom:.3}° >= 2° (got {dec_geom:?})"
        );

        // Case 2: base surface tilted +10 deg in +Y + OpenGL normal map tilted +15 deg in +Y -> +25 deg.
        let base_a = 10.0_f32.to_radians();
        let detail_a = 15.0_f32.to_radians();
        let base_n = [0.0, base_a.sin(), base_a.cos()];
        let detail_n = [0.0, detail_a.sin(), detail_a.cos()];
        let combined_expected = [0.0, (base_a + detail_a).sin(), (base_a + detail_a).cos()];
        let src_nmap = BakedImage::new(
            16,
            16,
            [
                to_u8(detail_n[0] * 0.5 + 0.5),
                to_u8(detail_n[1] * 0.5 + 0.5),
                to_u8(detail_n[2] * 0.5 + 0.5),
                255,
            ],
        );
        let src_combined = SourceSurface {
            positions: tp.clone(),
            triangles: tt.clone(),
            normals: vec![base_n; 4],
            uvs: tuv.clone(),
            normal_rgba: Some(src_nmap),
            ..Default::default()
        };
        let baked_combined = bake_surface_maps(&tp, &tt, &tuv, &tt, &src_combined, opts);
        let dec_combined = decode_persona_gpu(&baked_combined.normal);
        let err_combined = dot3(dec_combined, combined_expected)
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        eprintln!(
            "scan_bake top-left UV +Y: geom_err={err_geom:.3}° combined_err={err_combined:.3}°"
        );
        assert!(
            err_combined < 2.0,
            "top-left UV combined OpenGL normal map error {err_combined:.3}° >= 2° (got {dec_combined:?}, expected {combined_expected:?})"
        );
    }

    #[test]
    fn skewed_uv_chart_matches_persona_gpu_cotangent_basis() {
        // Skewed parallelogram UVs create a 45° non-orthogonal cotangent basis (|T·B| = 1/sqrt(2)).
        let tp = vec![
            [-0.1, 0.1, 0.0],
            [0.1, 0.1, 0.0],
            [0.1, -0.1, 0.0],
            [-0.1, -0.1, 0.0],
        ];
        let tuv = vec![[0.0, 0.0], [0.5, 0.0], [1.0, 1.0], [0.5, 1.0]];
        let tt = vec![[0, 3, 2], [0, 2, 1]];
        let target_n = [0.0, 0.0, 1.0];
        let raw_tb = tri_tangent_frame(tp[0], tp[3], tp[2], tuv[0], tuv[3], tuv[2]);
        let (tt_v, tb_v, tn_v) = cotangent_tbn(target_n, raw_tb);
        assert!(
            dot3(tt_v, tb_v).abs() > 0.65,
            "expected skewed non-orthogonal tangent basis, got T·B={}",
            dot3(tt_v, tb_v)
        );

        let expected = normalize_or([0.0, 0.5, 0.866], [0.0, 0.0, 1.0]);
        let src = SourceSurface {
            positions: tp.clone(),
            triangles: tt.clone(),
            normals: vec![expected; 4],
            uvs: tuv.clone(),
            ..Default::default()
        };
        let opts = BakeOptions {
            size: 64,
            max_dist_m: 0.02,
            pad_px: 2,
            normal_dot_min: 0.25,
        };
        let baked = bake_surface_maps(&tp, &tt, &tuv, &tt, &src, opts);
        // Sample interior texel inside the parallelogram chart (center u=0.5, v=0.5 -> px=(32, 32)).
        let o = ((32 * 64 + 32) * 4) as usize;
        let map_raw = [
            f32::from(baked.normal.rgba[o]) / 255.0 * 2.0 - 1.0,
            f32::from(baked.normal.rgba[o + 1]) / 255.0 * 2.0 - 1.0,
            f32::from(baked.normal.rgba[o + 2]) / 255.0 * 2.0 - 1.0,
        ];
        // Reconstruct with persona_gpu::perturb_normal_cotangent using non-orthogonal (tt_v, tb_v, tn_v).
        let reconstructed = normalize_or(
            add3(
                add3(mul3(tt_v, map_raw[0]), mul3(tb_v, -map_raw[1])),
                mul3(tn_v, map_raw[2]),
            ),
            [0.0, 0.0, 1.0],
        );
        let err_deg = dot3(reconstructed, expected).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            err_deg < 2.0,
            "skewed UV normal round-trip error {err_deg:.3}° >= 2° (got {reconstructed:?}, expected {expected:?})"
        );
    }
}
