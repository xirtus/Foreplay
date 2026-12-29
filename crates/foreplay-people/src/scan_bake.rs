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
use crate::scan_face::ScanFaces;
use bevy_math::{DMat3, DQuat, DVec3};
use std::f32::consts::SQRT_2;
use std::sync::OnceLock;

/// Exact IEC 61966-2-1 sRGB-to-linear transfer for a normalized channel in `[0, 1]`.
#[inline]
#[must_use]
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Exact IEC 61966-2-1 linear-to-sRGB transfer for a normalized channel in `[0, 1]`.
#[inline]
#[must_use]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn srgb_u8_to_linear(b: u8) -> f32 {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    let lut = LUT.get_or_init(|| std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0)));
    lut[b as usize]
}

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
    /// returning raw normalized channels in `[0.0, 1.0]` (use for linear maps such
    /// as normals and roughness).
    #[must_use]
    pub fn sample_bilinear(&self, u: f32, v: f32) -> [f32; 4] {
        self.sample_bilinear_inner(u, v, false)
    }

    /// Bilinear sample for sRGB-encoded color textures (albedo): converts RGB bytes
    /// to linear `f32` before filtering, then encodes RGB back to sRGB so high-contrast
    /// pore/freckle/lip edges never acquire dark gamma-space fringes. Alpha stays linear.
    #[must_use]
    pub fn sample_bilinear_srgb(&self, u: f32, v: f32) -> [f32; 4] {
        self.sample_bilinear_inner(u, v, true)
    }

    fn sample_bilinear_inner(&self, u: f32, v: f32, srgb: bool) -> [f32; 4] {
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
            if srgb {
                [
                    srgb_u8_to_linear(self.rgba[o]),
                    srgb_u8_to_linear(self.rgba[o + 1]),
                    srgb_u8_to_linear(self.rgba[o + 2]),
                    f32::from(self.rgba[o + 3]) / 255.0,
                ]
            } else {
                [
                    f32::from(self.rgba[o]) / 255.0,
                    f32::from(self.rgba[o + 1]) / 255.0,
                    f32::from(self.rgba[o + 2]) / 255.0,
                    f32::from(self.rgba[o + 3]) / 255.0,
                ]
            }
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
        if srgb {
            out[0] = linear_to_srgb(out[0]);
            out[1] = linear_to_srgb(out[1]);
            out[2] = linear_to_srgb(out[2]);
        }
        out
    }

    /// Multi-ring isotropic seam dilation over uncovered pixels (`!mask[i]`)
    /// up to `radius_px` rings outward from valid UV island texels.
    pub fn dilate_padding(&mut self, mask: &[bool], radius_px: u32) {
        self.dilate_padding_inner(mask, radius_px, false);
    }

    /// Multi-ring isotropic seam dilation averaging sRGB RGB channels in linear space.
    pub fn dilate_padding_srgb(&mut self, mask: &[bool], radius_px: u32) {
        self.dilate_padding_inner(mask, radius_px, true);
    }

    fn dilate_padding_inner(&mut self, mask: &[bool], radius_px: u32, srgb: bool) {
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
                    if srgb {
                        acc[0] += srgb_u8_to_linear(self.rgba[o]) * wt;
                        acc[1] += srgb_u8_to_linear(self.rgba[o + 1]) * wt;
                        acc[2] += srgb_u8_to_linear(self.rgba[o + 2]) * wt;
                    } else {
                        acc[0] += f32::from(self.rgba[o]) * wt;
                        acc[1] += f32::from(self.rgba[o + 1]) * wt;
                        acc[2] += f32::from(self.rgba[o + 2]) * wt;
                    }
                    acc[3] += f32::from(self.rgba[o + 3]) * wt;
                    wsum += wt;
                }
                if wsum > 0.0 {
                    let inv = 1.0 / wsum;
                    let px = if srgb {
                        [
                            to_u8(linear_to_srgb(acc[0] * inv)),
                            to_u8(linear_to_srgb(acc[1] * inv)),
                            to_u8(linear_to_srgb(acc[2] * inv)),
                            (acc[3] * inv).round().clamp(0.0, 255.0) as u8,
                        ]
                    } else {
                        [
                            (acc[0] * inv).round().clamp(0.0, 255.0) as u8,
                            (acc[1] * inv).round().clamp(0.0, 255.0) as u8,
                            (acc[2] * inv).round().clamp(0.0, 255.0) as u8,
                            (acc[3] * inv).round().clamp(0.0, 255.0) as u8,
                        ]
                    };
                    updates.push((idx, px));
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
    let mut texel_world_m = vec![0.0f32; total];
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
        let world_area_2 = {
            let c = cross3(sub3(p1, p0), sub3(p2, p0));
            dot3(c, c).sqrt()
        };
        let uv_area_px_2 = uv_area.abs() * size_f * size_f;
        let tri_texel_m = (world_area_2 / uv_area_px_2.max(1e-12)).sqrt().max(1e-5);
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
                    let c = amap.sample_bilinear_srgb(suv[0], suv[1]);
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
                texel_world_m[idx] = tri_texel_m;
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

    // Derive world-space-normalized micro-cavity / AO in `srmf.B` using a fixed
    // physical kernel radius (~3 mm) scaled by each texel's UV-to-world spacing so
    // cavity response stays physically consistent across 256²..2048² atlases and
    // uneven UV island densities.
    const CAVITY_RADIUS_M: f32 = 0.003;
    const CAVITY_DISP_SCALE_M: f32 = 0.0032;
    const CAVITY_NORM_SCALE_M: f32 = 0.0018;
    let s = size as usize;
    for y in 0..s {
        for x in 0..s {
            let idx = y * s + x;
            if !covered[idx] {
                continue;
            }
            let d0 = disp_m[idx];
            let n0 = world_normals[idx];
            let h0 = texel_world_m[idx].max(1e-5);
            let step_px = ((CAVITY_RADIUS_M / h0).round() as isize).clamp(1, 24);
            let mut curv_sum = 0.0f32;
            let mut ncurv_sum = 0.0f32;
            let mut w_sum = 0.0f32;
            let sample_ring = |step: isize, c_sum: &mut f32, nc_sum: &mut f32, ws: &mut f32| {
                for (dx, dy, wt) in NEIGHBORS_8 {
                    let nx = x as isize + dx * step;
                    let ny = y as isize + dy * step;
                    if nx < 0 || ny < 0 || nx >= s as isize || ny >= s as isize {
                        continue;
                    }
                    let nidx = ny as usize * s + nx as usize;
                    if !covered[nidx] {
                        continue;
                    }
                    let dist_px = if dx != 0 && dy != 0 { SQRT_2 } else { 1.0 };
                    let r_m = (step as f32 * dist_px * 0.5 * (h0 + texel_world_m[nidx])).max(1e-5);
                    // Curvature proxy κ = 2 * (d_n - d_0) / r² (positive = concave crease/pit).
                    let kappa_d = 2.0 * (disp_m[nidx] - d0) / (r_m * r_m);
                    // Normal-divergence curvature proxy κ_n = θ / r with θ ≈ sqrt(2 * (1 - cos θ)).
                    let cos_t = dot3(n0, world_normals[nidx]).clamp(-1.0, 1.0);
                    let angle_rad = (2.0 * (1.0 - cos_t)).max(0.0).sqrt();
                    let kappa_n = angle_rad / r_m;
                    *c_sum += kappa_d * wt;
                    *nc_sum += kappa_n * wt;
                    *ws += wt;
                }
            };
            sample_ring(step_px, &mut curv_sum, &mut ncurv_sum, &mut w_sum);
            if w_sum == 0.0 && step_px > 1 {
                sample_ring(1, &mut curv_sum, &mut ncurv_sum, &mut w_sum);
            }
            let ao = if w_sum > 0.0 {
                let concavity = ((curv_sum / w_sum) * CAVITY_DISP_SCALE_M).max(0.0);
                let normal_div = (ncurv_sum / w_sum) * CAVITY_NORM_SCALE_M;
                (1.0 - concavity - normal_div).clamp(0.25, 1.0)
            } else {
                1.0
            };
            srmf.rgba[idx * 4 + 2] = to_u8(ao);
        }
    }

    if opts.pad_px > 0 {
        albedo.dilate_padding_srgb(&covered, opts.pad_px);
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

// ---------------------------------------------------------------- head pre-alignment

/// Rigid-plus-uniform-scale transform aligning a rotated/scaled/translated head
/// mesh onto [`Basis::builtin`]'s canonical head frame (`+Y` up, facing `+Z`).
#[derive(Clone, Copy, Debug)]
pub struct HeadAlignment {
    pub scale: f32,
    /// Unit quaternion `[x, y, z, w]` rotating source directions into basis space.
    pub rotation: [f32; 4],
    /// Applied after scaling and rotation: `p_basis = scale * (R * p_src) + translation`.
    pub translation: [f32; 3],
    /// Mean surface-to-surface residual in metres over the final ICP sample set.
    pub residual_m: f32,
}

impl Default for HeadAlignment {
    fn default() -> Self {
        Self {
            scale: 1.0,
            rotation: [0.0, 0.0, 0.0, 1.0],
            translation: [0.0; 3],
            residual_m: 0.0,
        }
    }
}

impl HeadAlignment {
    #[inline]
    fn quat(&self) -> DQuat {
        DQuat::from_xyzw(
            f64::from(self.rotation[0]),
            f64::from(self.rotation[1]),
            f64::from(self.rotation[2]),
            f64::from(self.rotation[3]),
        )
        .normalize()
    }

    /// Transforms a source vertex position into canonical basis head space.
    #[must_use]
    pub fn transform_point(&self, p: [f32; 3]) -> [f32; 3] {
        let r = self.quat() * DVec3::from(p.map(f64::from)) * f64::from(self.scale);
        [
            r.x as f32 + self.translation[0],
            r.y as f32 + self.translation[1],
            r.z as f32 + self.translation[2],
        ]
    }

    /// Rotates a source surface normal into canonical basis head space.
    #[must_use]
    pub fn transform_normal(&self, n: [f32; 3]) -> [f32; 3] {
        let r = (self.quat() * DVec3::from(n.map(f64::from))).normalize_or(DVec3::Z);
        [r.x as f32, r.y as f32, r.z as f32]
    }

    /// Returns a cloned [`SourceSurface`] transformed into canonical basis head space.
    #[must_use]
    pub fn apply(&self, source: &SourceSurface) -> SourceSurface {
        let q = self.quat();
        let s = f64::from(self.scale);
        let t = DVec3::from(self.translation.map(f64::from));
        let positions = source
            .positions
            .iter()
            .map(|p| {
                let v = q * DVec3::from(p.map(f64::from)) * s + t;
                [v.x as f32, v.y as f32, v.z as f32]
            })
            .collect();
        let normals = source
            .normals
            .iter()
            .map(|n| {
                let v = (q * DVec3::from(n.map(f64::from))).normalize_or(DVec3::Z);
                [v.x as f32, v.y as f32, v.z as f32]
            })
            .collect();
        SourceSurface {
            positions,
            triangles: source.triangles.clone(),
            normals,
            uvs: source.uvs.clone(),
            albedo_rgba: source.albedo_rgba.clone(),
            normal_rgba: source.normal_rgba.clone(),
            roughness_rgba: source.roughness_rgba.clone(),
        }
    }
}

/// Cyclic Jacobi eigensolver for a real symmetric `N × N` matrix.
/// Returns `(eigenvalues, eigenvectors_as_columns)`.
fn jacobi_sym<const N: usize>(mut a: [[f64; N]; N]) -> ([f64; N], [[f64; N]; N]) {
    let mut v = [[0.0f64; N]; N];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..64 {
        let mut max_off = 0.0f64;
        let (mut p, mut q) = (0usize, 1usize);
        for (i, row) in a.iter().enumerate() {
            for (j, &val) in row.iter().enumerate().skip(i + 1) {
                let av = val.abs();
                if av > max_off {
                    max_off = av;
                    p = i;
                    q = j;
                }
            }
        }
        if !max_off.is_finite() || max_off < 1e-15 {
            break;
        }
        let diff = a[q][q] - a[p][p];
        let t = if a[p][q].abs() < diff.abs() * 1e-18 {
            a[p][q] / diff
        } else {
            let phi = diff / (2.0 * a[p][q]);
            let root = (phi * phi + 1.0).sqrt();
            if phi >= 0.0 {
                1.0 / (phi + root)
            } else {
                -1.0 / (-phi + root)
            }
        };
        let c = (1.0 + t * t).sqrt().recip();
        let s = t * c;
        if !t.is_finite() || !c.is_finite() || !s.is_finite() {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..N {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[p][k] = a[k][p];
                a[k][q] = s * akp + c * akq;
                a[q][k] = a[k][q];
            }
            let vkp = v[k][p];
            let vkq = v[k][q];
            v[k][p] = c * vkp - s * vkq;
            v[k][q] = s * vkp + c * vkq;
        }
    }
    let vals = std::array::from_fn(|i| a[i][i]);
    (vals, v)
}

/// Computes area-weighted centroid, RMS radius, and right-handed PCA basis columns
/// sorted by descending variance.
fn mesh_pca(positions: &[[f32; 3]], tris: &[[u32; 3]]) -> (DVec3, f64, DMat3) {
    let mut sum = DVec3::ZERO;
    let mut w_total = 0.0f64;
    for t in tris {
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }
        let a = DVec3::from(positions[i0].map(f64::from));
        let b = DVec3::from(positions[i1].map(f64::from));
        let c = DVec3::from(positions[i2].map(f64::from));
        if !a.is_finite() || !b.is_finite() || !c.is_finite() {
            continue;
        }
        let w = (b - a).cross(c - a).length();
        if w.is_finite() && w > 0.0 {
            sum += (a + b + c) * (w / 3.0);
            w_total += w;
        }
    }
    if !w_total.is_finite() || w_total <= 1e-18 || !sum.is_finite() {
        return (DVec3::ZERO, 0.0, DMat3::IDENTITY);
    }
    let mean = sum / w_total;
    let mut cov = [[0.0f64; 3]; 3];
    let mut r2_sum = 0.0f64;
    for t in tris {
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }
        let a = DVec3::from(positions[i0].map(f64::from));
        let b = DVec3::from(positions[i1].map(f64::from));
        let c = DVec3::from(positions[i2].map(f64::from));
        if !a.is_finite() || !b.is_finite() || !c.is_finite() {
            continue;
        }
        let w = (b - a).cross(c - a).length();
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        let d = (a + b + c) / 3.0 - mean;
        if !d.is_finite() {
            continue;
        }
        r2_sum += w * d.length_squared();
        let arr = d.to_array();
        for r in 0..3 {
            for col in 0..3 {
                cov[r][col] += w * arr[r] * arr[col];
            }
        }
    }
    if !r2_sum.is_finite() || r2_sum <= 1e-18 {
        return (mean, 0.0, DMat3::IDENTITY);
    }
    let rms_r = (r2_sum / w_total).sqrt();
    for row in &mut cov {
        for val in row {
            *val /= w_total;
            if !val.is_finite() {
                return (mean, 0.0, DMat3::IDENTITY);
            }
        }
    }
    let (vals, vecs) = jacobi_sym(cov);
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| vals[b].total_cmp(&vals[a]));
    let col = |idx: usize| DVec3::new(vecs[0][idx], vecs[1][idx], vecs[2][idx]).normalize_or(DVec3::X);
    let c0 = col(order[0]);
    let c1 = col(order[1]);
    let mut c2 = c0.cross(c1).normalize_or(col(order[2]));
    if c2.dot(col(order[2])) < 0.0 {
        c2 = -c2;
    }
    let c1_orth = c2.cross(c0).normalize_or(c1);
    (mean, rms_r, DMat3::from_cols(c0, c1_orth, c2))
}

/// Horn's 1987 closed-form proper rotation + uniform scale + translation minimizing
/// `sum w_i ||q_i - (s * R * p_i + t)||^2` over `SO(3)`.
fn horn_similarity(pairs: &[(DVec3, DVec3, f64)], s_min: f64, s_max: f64) -> Option<(f64, DQuat, DVec3)> {
    let mut wsum = 0.0f64;
    let mut valid_pairs = 0usize;
    let (mut mp, mut mq) = (DVec3::ZERO, DVec3::ZERO);
    for &(p, q, w) in pairs {
        if !p.is_finite() || !q.is_finite() || !w.is_finite() || w <= 0.0 {
            continue;
        }
        mp += p * w;
        mq += q * w;
        wsum += w;
        valid_pairs += 1;
    }
    if valid_pairs < 3 || !wsum.is_finite() || wsum <= 1e-18 {
        return None;
    }
    mp /= wsum;
    mq /= wsum;
    if !mp.is_finite() || !mq.is_finite() {
        return None;
    }
    let (mut sxx, mut sxy, mut sxz) = (0.0, 0.0, 0.0);
    let (mut syx, mut syy, mut syz) = (0.0, 0.0, 0.0);
    let (mut szx, mut szy, mut szz) = (0.0, 0.0, 0.0);
    let mut p_var = 0.0f64;
    for &(p, q, w) in pairs {
        if !p.is_finite() || !q.is_finite() || !w.is_finite() || w <= 0.0 {
            continue;
        }
        let dp = p - mp;
        let dq = q - mq;
        p_var += w * dp.length_squared();
        sxx += w * dp.x * dq.x;
        sxy += w * dp.x * dq.y;
        sxz += w * dp.x * dq.z;
        syx += w * dp.y * dq.x;
        syy += w * dp.y * dq.y;
        syz += w * dp.y * dq.z;
        szx += w * dp.z * dq.x;
        szy += w * dp.z * dq.y;
        szz += w * dp.z * dq.z;
    }
    if !p_var.is_finite() || p_var <= 1e-18 {
        return None;
    }
    let n_mat = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    if n_mat.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let (evals, evecs) = jacobi_sym(n_mat);
    let best = (0..4)
        .max_by(|&a, &b| evals[a].total_cmp(&evals[b]))
        .unwrap_or(0);
    let q_raw = DQuat::from_xyzw(
        evecs[1][best],
        evecs[2][best],
        evecs[3][best],
        evecs[0][best],
    );
    if !q_raw.is_finite() || q_raw.length_squared() <= 1e-24 {
        return None;
    }
    let q_rot = q_raw.normalize();
    let mut cross = 0.0f64;
    for &(p, q, w) in pairs {
        if p.is_finite() && q.is_finite() && w.is_finite() && w > 0.0 {
            cross += w * (q_rot * (p - mp)).dot(q - mq);
        }
    }
    if !cross.is_finite() || cross <= 1e-12 {
        return None;
    }
    let scale = (cross / p_var).clamp(s_min, s_max);
    let t = mq - q_rot * mp * scale;
    if !scale.is_finite() || scale <= 0.0 || !t.is_finite() {
        return None;
    }
    Some((scale, q_rot, t))
}

/// Samples up to `max_samples` triangle centroids and outward normals deterministically,
/// stratified by cumulative surface area.
fn area_sample_surface(
    positions: &[[f32; 3]],
    tris: &[[u32; 3]],
    max_samples: usize,
) -> Vec<(DVec3, DVec3)> {
    let mut cumulative = Vec::with_capacity(tris.len());
    let mut total_area = 0.0f64;
    for t in tris {
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }
        let a = DVec3::from(positions[i0].map(f64::from));
        let b = DVec3::from(positions[i1].map(f64::from));
        let c = DVec3::from(positions[i2].map(f64::from));
        if !a.is_finite() || !b.is_finite() || !c.is_finite() {
            continue;
        }
        let cross = (b - a).cross(c - a);
        let area = cross.length();
        if area.is_finite() && area > 1e-12 {
            total_area += area;
            cumulative.push((total_area, (a + b + c) / 3.0, cross / area));
        }
    }
    if cumulative.is_empty() || max_samples == 0 {
        return Vec::new();
    }
    let count = max_samples.min(cumulative.len());
    let mut samples = Vec::with_capacity(count);
    let mut cursor = 0usize;
    for i in 0..count {
        let target = total_area * ((i as f64 + 0.5) / count as f64);
        while cursor + 1 < cumulative.len() && cumulative[cursor].0 < target {
            cursor += 1;
        }
        samples.push((cumulative[cursor].1, cumulative[cursor].2));
    }
    samples
}

struct CanonicalHeadData {
    positions: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    center: DVec3,
    rms_r: f64,
    axes: DMat3,
}

fn canonical_head_data() -> &'static CanonicalHeadData {
    static DATA: OnceLock<CanonicalHeadData> = OnceLock::new();
    DATA.get_or_init(|| {
        let basis = Basis::builtin();
        let faces = ScanFaces::builtin();
        let mut remap = vec![u32::MAX; basis.base.len()];
        let mut positions = Vec::with_capacity(faces.identity.index.len());
        for (li, &vi) in faces.identity.index.iter().enumerate() {
            remap[vi as usize] = li as u32;
            positions.push(basis.base[vi as usize]);
        }
        let triangles: Vec<[u32; 3]> = basis
            .triangles
            .iter()
            .filter_map(|t| {
                let a = remap[t[0] as usize];
                let b = remap[t[1] as usize];
                let c = remap[t[2] as usize];
                if a != u32::MAX && b != u32::MAX && c != u32::MAX {
                    Some([a, b, c])
                } else {
                    None
                }
            })
            .collect();
        let (center, rms_r, axes) = mesh_pca(&positions, &triangles);
        CanonicalHeadData {
            positions,
            triangles,
            center,
            rms_r,
            axes,
        }
    })
}

fn canonical_head_grid() -> &'static TriGrid<'static> {
    static GRID: OnceLock<TriGrid<'static>> = OnceLock::new();
    GRID.get_or_init(|| {
        let head = canonical_head_data();
        TriGrid::new(&head.positions, &head.triangles, 0.015)
    })
}

/// Proper right-handed rotation matrices mapping `src_axes` onto all 24 signed
/// permutations of `ref_axes` (plus identity for near-upright meshes).
fn candidate_rotations(src_axes: DMat3, ref_axes: DMat3) -> Vec<DQuat> {
    let mut out = Vec::with_capacity(25);
    let mut push_unique = |q: DQuat| {
        let q = q.normalize();
        if !out.iter().any(|&prev: &DQuat| prev.dot(q).abs() > 0.996) {
            out.push(q);
        }
    };
    push_unique(DQuat::IDENTITY);
    let perms = [
        [0usize, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let signs = [
        [1.0f64, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, -1.0],
        [-1.0, -1.0, -1.0],
    ];
    let s_t = src_axes.transpose();
    for p in perms {
        for s in signs {
            let r_cols = DMat3::from_cols(
                ref_axes.col(p[0]) * s[0],
                ref_axes.col(p[1]) * s[1],
                ref_axes.col(p[2]) * s[2],
            );
            let m = r_cols * s_t;
            if m.determinant() > 0.5 {
                push_unique(DQuat::from_mat3(&m));
            }
        }
    }
    out
}

/// Pure-Rust PCA + anatomical orientation + multi-round Horn similarity ICP
/// aligning a rotated/scaled/translated head mesh (e.g. Tripo or photogrammetry
/// output with `±35°` or larger tilt) onto [`Basis::builtin`]'s canonical head frame.
#[must_use]
pub fn align_head_pose_for_fit(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> HeadAlignment {
    let failed = HeadAlignment {
        residual_m: f32::INFINITY,
        ..HeadAlignment::default()
    };
    let finite_count = positions
        .iter()
        .filter(|p| p.iter().all(|v| v.is_finite()))
        .count();
    if finite_count < 3 || triangles.is_empty() {
        return failed;
    }
    let filtered_tris: Vec<[u32; 3]>;
    let tris: &[[u32; 3]] = if finite_count != positions.len() {
        filtered_tris = triangles
            .iter()
            .copied()
            .filter(|t| {
                t.iter().all(|&idx| {
                    positions
                        .get(idx as usize)
                        .is_some_and(|p| p.iter().all(|v| v.is_finite()))
                })
            })
            .collect();
        if filtered_tris.is_empty() {
            return failed;
        }
        &filtered_tris
    } else {
        triangles
    };

    let head = canonical_head_data();
    let grid = canonical_head_grid();
    let (src_c, src_r, src_axes) = mesh_pca(positions, tris);
    if !src_c.is_finite() || !src_r.is_finite() || src_r <= 1e-6 || !head.rms_r.is_finite() {
        return failed;
    }
    let s0 = head.rms_r / src_r;
    if !s0.is_finite() || s0 <= 0.0 {
        return failed;
    }
    let s_min = s0 * 0.45;
    let s_max = s0 * 2.2;
    let coarse = area_sample_surface(positions, tris, 128);
    let fine = area_sample_surface(positions, tris, 360);
    if coarse.len() < 6 {
        return failed;
    }

    let score_pose = |scale: f64, q: DQuat, t: DVec3, samples: &[(DVec3, DVec3)], reach: f32, ndot_min: f32| -> f64 {
        let mut cost = 0.0f64;
        let miss = f64::from(reach) * f64::from(reach) * 1.4;
        for &(p, n) in samples {
            let tp = q * p * scale + t;
            let tn = (q * n).normalize_or(DVec3::Z);
            if let Some(hit) = grid.closest_hit_facing(
                [tp.x as f32, tp.y as f32, tp.z as f32],
                reach,
                [tn.x as f32, tn.y as f32, tn.z as f32],
                ndot_min,
            ) {
                let d = f64::from(hit.dist);
                let align_bonus = 1.0 - f64::from(dot3(hit.normal, [tn.x as f32, tn.y as f32, tn.z as f32])).clamp(0.0, 1.0);
                cost += d * d + 0.000_04 * align_bonus;
            } else {
                cost += miss;
            }
        }
        cost / samples.len() as f64
    };

    let run_icp = |mut scale: f64, mut q: DQuat, mut t: DVec3, samples: &[(DVec3, DVec3)], rounds: usize, reach_start: f32, reach_end: f32| -> (f64, DQuat, DVec3, f64) {
        let mut pairs = Vec::with_capacity(samples.len());
        let mut last_mean_dist = f64::INFINITY;
        for round in 0..rounds {
            let frac = if rounds <= 1 {
                1.0
            } else {
                round as f32 / (rounds - 1) as f32
            };
            let reach = reach_start + (reach_end - reach_start) * frac;
            let ndot_min = 0.25 + 0.25 * frac;
            pairs.clear();
            let mut dist_sum = 0.0f64;
            for &(p, n) in samples {
                let tp = q * p * scale + t;
                let tn = (q * n).normalize_or(DVec3::Z);
                if let Some(hit) = grid.closest_hit_facing(
                    [tp.x as f32, tp.y as f32, tp.z as f32],
                    reach,
                    [tn.x as f32, tn.y as f32, tn.z as f32],
                    ndot_min,
                ) {
                    let hq = DVec3::from(hit.point.map(f64::from));
                    let hn = DVec3::from(hit.normal.map(f64::from));
                    let d = f64::from(hit.dist);
                    let w = tn.dot(hn).max(0.0) / (1.0 + (d / 0.015).powi(2));
                    if w.is_finite() && w > 0.01 {
                        pairs.push((p, hq, w));
                        dist_sum += d;
                    }
                }
            }
            if pairs.len() < 6 {
                break;
            }
            last_mean_dist = dist_sum / pairs.len() as f64;
            if let Some((ns, nq, nt)) = horn_similarity(&pairs, s_min, s_max) {
                scale = ns;
                q = nq;
                t = nt;
            }
        }
        let penalty = score_pose(scale, q, t, samples, reach_end.max(0.045), 0.35);
        (scale, q, t, if last_mean_dist.is_finite() { penalty } else { f64::INFINITY })
    };

    let cands = candidate_rotations(src_axes, head.axes);
    let mut scored: Vec<(f64, DQuat, DVec3)> = cands
        .into_iter()
        .map(|q| {
            let t = head.center - q * src_c * s0;
            let cost = score_pose(s0, q, t, &coarse, 0.075, 0.15);
            (cost, q, t)
        })
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut best = (f64::INFINITY, s0, DQuat::IDENTITY, head.center - src_c * s0);
    for &(_, q0, t0) in scored.iter().take(6) {
        let (s, q, t, cost) = run_icp(s0, q0, t0, &coarse, 8, 0.075, 0.030);
        if cost < best.0 {
            best = (cost, s, q, t);
        }
    }
    let (scale, q, t, _) = run_icp(best.1, best.2, best.3, &fine, 22, 0.050, 0.015);
    if !scale.is_finite() || scale <= 0.0 || !q.is_finite() || !t.is_finite() {
        return failed;
    }
    let mut err_sum = 0.0f64;
    let mut err_n = 0usize;
    for &(p, n) in &fine {
        let tp = q * p * scale + t;
        let tn = (q * n).normalize_or(DVec3::Z);
        if let Some(hit) = grid.closest_hit_facing(
            [tp.x as f32, tp.y as f32, tp.z as f32],
            0.03,
            [tn.x as f32, tn.y as f32, tn.z as f32],
            0.3,
        ) {
            let d = f64::from(hit.dist);
            if d.is_finite() {
                err_sum += d;
                err_n += 1;
            }
        }
    }
    let residual_m = if err_n > 0 && err_sum.is_finite() {
        (err_sum / err_n as f64) as f32
    } else {
        f32::INFINITY
    };
    HeadAlignment {
        scale: scale as f32,
        rotation: [q.x as f32, q.y as f32, q.z as f32, q.w as f32],
        translation: [t.x as f32, t.y as f32, t.z as f32],
        residual_m,
    }
}

/// Aligns a rotated/scaled/translated head [`SourceSurface`] onto
/// [`Basis::builtin`]'s canonical head frame before face fitting or UV baking.
#[must_use]
pub fn align_rotated_head_to_basis(source: &SourceSurface) -> (SourceSurface, HeadAlignment) {
    let alignment = align_head_pose_for_fit(&source.positions, &source.triangles);
    (alignment.apply(source), alignment)
}

// ---------------------------------------------------------------- visual proof sheet

/// Encodes `disp_mm_i16` (signed `0.01 mm` units) into a diverging cool-blue /
/// neutral-slate / warm-ivory RGBA heightmap for visual inspection.
#[must_use]
pub fn encode_disp16_visual(disp_mm_i16: &[i16], size: u32) -> BakedImage {
    let total = (size as usize).saturating_mul(size as usize);
    let mut img = BakedImage::new(size, size, [128, 128, 128, 255]);
    if total == 0 || disp_mm_i16.len() < total {
        return img;
    }
    let max_abs_mm = disp_mm_i16[..total]
        .iter()
        .fold(0.0f32, |m, &v| m.max(f32::from(v.unsigned_abs()) * 0.01))
        .max(1.0);
    for (i, &raw) in disp_mm_i16[..total].iter().enumerate() {
        let norm = (f32::from(raw) * 0.01 / max_abs_mm).clamp(-1.0, 1.0);
        let (r, g, b) = if norm >= 0.0 {
            let t = norm;
            (
                124.0 + 131.0 * t,
                126.0 + 110.0 * t,
                128.0 + 70.0 * t - 26.0 * t * t,
            )
        } else {
            let t = -norm;
            (124.0 - 92.0 * t, 126.0 - 46.0 * t, 128.0 + 96.0 * t)
        };
        let o = i * 4;
        img.rgba[o] = r.round().clamp(0.0, 255.0) as u8;
        img.rgba[o + 1] = g.round().clamp(0.0, 255.0) as u8;
        img.rgba[o + 2] = b.round().clamp(0.0, 255.0) as u8;
        img.rgba[o + 3] = 255;
    }
    img
}

/// Minimal uppercase 5×7 bitmap glyphs for crisp dependency-free contact-sheet labels.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x10, 0x1E, 0x01, 0x01, 0x1E],
        '6' => [0x0E, 0x10, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        _ => [0x00; 7],
    }
}

fn draw_label_pill(sheet: &mut BakedImage, ox: u32, oy: u32, text: &str, scale: u32) {
    let sc = scale.max(1);
    let pad = 4 * sc;
    let char_w = 6 * sc;
    let w = (text.chars().count() as u32)
        .saturating_mul(char_w)
        .saturating_sub(sc)
        .saturating_add(pad * 2);
    let h = 7 * sc + pad * 2;
    let sw = sheet.width;
    let sh = sheet.height;
    for y in oy..oy.saturating_add(h).min(sh) {
        for x in ox..ox.saturating_add(w).min(sw) {
            let o = ((y * sw + x) * 4) as usize;
            // Semi-opaque dark slate pill for crisp legibility over any map color.
            sheet.rgba[o] = ((u32::from(sheet.rgba[o]) + 22 * 4) / 5) as u8;
            sheet.rgba[o + 1] = ((u32::from(sheet.rgba[o + 1]) + 26 * 4) / 5) as u8;
            sheet.rgba[o + 2] = ((u32::from(sheet.rgba[o + 2]) + 34 * 4) / 5) as u8;
            sheet.rgba[o + 3] = 255;
        }
    }
    for (ci, ch) in text.chars().enumerate() {
        let rows = glyph_5x7(ch);
        let gx = ox + pad + ci as u32 * char_w;
        let gy = oy + pad;
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5u32 {
                if (bits & (1 << (4 - rx))) == 0 {
                    continue;
                }
                for sy in 0..sc {
                    let py = gy + ry as u32 * sc + sy;
                    if py >= sh {
                        continue;
                    }
                    for sx in 0..sc {
                        let px = gx + rx * sc + sx;
                        if px >= sw {
                            continue;
                        }
                        let o = ((py * sw + px) * 4) as usize;
                        sheet.rgba[o..o + 4].copy_from_slice(&[246, 248, 252, 255]);
                    }
                }
            }
        }
    }
}

/// Renders a crisp `2*size × 2*size` 2×2 RGBA contact sheet combining:
/// - Top-left: `ALBEDO` (composited over a subtle dark checker where `alpha == 0`)
/// - Top-right: `NORMAL GL`
/// - Bottom-left: `SRMF (R:S G:R B:AO)` (opaque RGB preview)
/// - Bottom-right: `DISP16` signed heightmap (`+/- max mm`)
#[must_use]
pub fn render_bake_contact_sheet(maps: &BakedSurfaceMaps) -> BakedImage {
    let s = maps.size;
    let sw = s.saturating_mul(2);
    let sh = s.saturating_mul(2);
    let mut sheet = BakedImage::new(sw, sh, [24, 28, 36, 255]);
    if s == 0 {
        return sheet;
    }
    let disp_vis = encode_disp16_visual(&maps.disp_mm_i16, s);
    let copy_panel = |dst: &mut BakedImage, src: &BakedImage, qx: u32, qy: u32, force_opaque: bool, checker: bool| {
        if src.width != s || src.height != s || src.rgba.len() < (s as usize * s as usize * 4) {
            return;
        }
        for y in 0..s {
            let dy = qy + y;
            for x in 0..s {
                let dx = qx + x;
                let si = ((y * s + x) * 4) as usize;
                let di = ((dy * sw + dx) * 4) as usize;
                if checker && src.rgba[si + 3] < 255 {
                    let bg = if ((x / 16) ^ (y / 16)) & 1 == 0 { 36.0 } else { 54.0 };
                    let a = f32::from(src.rgba[si + 3]) / 255.0;
                    for c in 0..3 {
                        dst.rgba[di + c] =
                            (f32::from(src.rgba[si + c]) * a + bg * (1.0 - a)).round() as u8;
                    }
                    dst.rgba[di + 3] = 255;
                } else {
                    dst.rgba[di] = src.rgba[si];
                    dst.rgba[di + 1] = src.rgba[si + 1];
                    dst.rgba[di + 2] = src.rgba[si + 2];
                    dst.rgba[di + 3] = if force_opaque { 255 } else { src.rgba[si + 3] };
                }
            }
        }
    };
    copy_panel(&mut sheet, &maps.albedo, 0, 0, true, true);
    copy_panel(&mut sheet, &maps.normal, s, 0, true, false);
    copy_panel(&mut sheet, &maps.srmf, 0, s, true, false);
    copy_panel(&mut sheet, &disp_vis, s, s, true, false);

    // Crisp 2 px divider cross between quadrants + 2 px outer frame.
    let border = [208u8, 214, 224, 255];
    for x in 0..sw {
        for y in [0, 1, s - 1, s, sh - 2, sh - 1] {
            let o = ((y * sw + x) * 4) as usize;
            sheet.rgba[o..o + 4].copy_from_slice(&border);
        }
    }
    for y in 0..sh {
        for x in [0, 1, s - 1, s, sw - 2, sw - 1] {
            let o = ((y * sw + x) * 4) as usize;
            sheet.rgba[o..o + 4].copy_from_slice(&border);
        }
    }

    let font_scale = (s / 256).clamp(1, 3);
    let inset = 8 * font_scale.max(1);
    let disp_range = maps.max_abs_disp_mm.max(1.0);
    draw_label_pill(
        &mut sheet,
        inset,
        inset,
        &format!("ALBEDO {:.0}%", maps.coverage * 100.0),
        font_scale,
    );
    draw_label_pill(&mut sheet, s + inset, inset, "NORMAL GL", font_scale);
    draw_label_pill(&mut sheet, inset, s + inset, "SRMF R:S G:R B:AO", font_scale);
    draw_label_pill(
        &mut sheet,
        s + inset,
        s + inset,
        &format!("DISP16 +-{disp_range:.1}MM"),
        font_scale,
    );
    sheet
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
                let expected = albedo.sample_bilinear_srgb(su, sv);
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

    #[test]
    fn srgb_albedo_bilinear_avoids_dark_edge_fringes() {
        let mut img = BakedImage::new(2, 2, [0, 0, 0, 255]);
        // Left column pure white (255), right column pure black (0).
        for y in 0..2u32 {
            let o_left = ((y * 2) * 4) as usize;
            img.rgba[o_left..o_left + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
        let lin_sample = img.sample_bilinear_srgb(0.5, 0.5);
        let gamma_sample = img.sample_bilinear(0.5, 0.5);
        let expected_srgb = linear_to_srgb(0.5);
        assert!(
            (lin_sample[0] - expected_srgb).abs() < 0.01,
            "expected linear-filtered midpoint {expected_srgb:.3}, got {:.3}",
            lin_sample[0]
        );
        assert!(
            lin_sample[0] > gamma_sample[0] + 0.2,
            "linear midpoint ({:.3}) should be substantially brighter than gamma midpoint ({:.3})",
            lin_sample[0],
            gamma_sample[0]
        );

        // Dilating between white and black texels must also average in linear space.
        let mut pad_img = BakedImage::new(3, 1, [0, 0, 0, 255]);
        pad_img.rgba[0..4].copy_from_slice(&[255, 255, 255, 255]);
        pad_img.rgba[8..12].copy_from_slice(&[0, 0, 0, 255]);
        pad_img.dilate_padding_srgb(&[true, false, true], 1);
        let mid_u8 = pad_img.rgba[4];
        assert!(
            (184..=192).contains(&mid_u8),
            "expected sRGB-correct dilated midpoint ~188, got {mid_u8}"
        );
    }

    #[test]
    fn world_space_cavity_consistent_across_resolutions() {
        // Smooth concave Gaussian pit of 4 mm depth and 16 mm sigma on a 20 cm quad.
        let nx = 64usize;
        let mut sp = Vec::with_capacity((nx + 1) * (nx + 1));
        let mut suv = Vec::with_capacity((nx + 1) * (nx + 1));
        let mut st = Vec::with_capacity(nx * nx * 2);
        for iy in 0..=nx {
            let v = iy as f32 / nx as f32;
            let y = (v - 0.5) * 0.2;
            for ix in 0..=nx {
                let u = ix as f32 / nx as f32;
                let x = (u - 0.5) * 0.2;
                let r2 = x * x + y * y;
                let z = -0.004 * (-r2 / (2.0 * 0.016 * 0.016)).exp();
                sp.push([x, y, z]);
                suv.push([u, v]);
            }
        }
        let stride = (nx + 1) as u32;
        for iy in 0..nx as u32 {
            for ix in 0..nx as u32 {
                let a = iy * stride + ix;
                st.push([a, a + 1, a + stride + 1]);
                st.push([a, a + stride + 1, a + stride]);
            }
        }
        let (tp, tt, tuv) = make_quad(0.0, |_, _| 0.0);
        let source = SourceSurface {
            positions: sp,
            triangles: st,
            uvs: suv,
            ..Default::default()
        };
        let mut aos = Vec::new();
        for res in [256u32, 512, 1024, 2048] {
            let t = Instant::now();
            let baked = bake_surface_maps(
                &tp,
                &tt,
                &tuv,
                &tt,
                &source,
                BakeOptions {
                    size: res,
                    max_dist_m: 0.02,
                    pad_px: 2,
                    normal_dot_min: 0.25,
                },
            );
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            let c = (res / 2) as usize;
            let ao = f32::from(baked.srmf.rgba[(c * res as usize + c) * 4 + 2]) / 255.0;
            eprintln!("scan_bake cavity res={res}: center_ao={ao:.3} ({ms:.1}ms)");
            assert!(ao < 0.92, "expected concavity darkening at center for res={res}, got {ao:.3}");
            aos.push(ao);
        }
        let min_ao = aos.iter().copied().fold(f32::INFINITY, f32::min);
        let max_ao = aos.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (max_ao - min_ao) < 0.08,
            "cavity AO drifted across 256..2048: {aos:?} (spread {:.3})",
            max_ao - min_ao
        );
    }

    #[test]
    fn align_rotated_head_snaps_within_one_half_degrees() {
        let head = canonical_head_data();
        let yaw = 28.0_f64.to_radians();
        let pitch = (-18.0_f64).to_radians();
        let roll = 9.0_f64.to_radians();
        let true_rot = DQuat::from_euler(bevy_math::EulerRot::YXZ, yaw, pitch, roll).normalize();
        let true_scale = 1.38_f64;
        let true_t = DVec3::new(0.45, -0.22, 0.87);

        let mut rotated_pos = Vec::with_capacity(head.positions.len());
        for (idx, p) in head.positions.iter().enumerate() {
            let mut v = DVec3::from(p.map(f64::from));
            // Add slight deterministic organic perturbation (+/- 0.8 mm) so it behaves like a real scan.
            let h = ((idx * 2_654_435_761) & 0xFF) as f64 / 255.0 - 0.5;
            v.z += h * 0.0016;
            let tp = true_rot * v * true_scale + true_t;
            rotated_pos.push([tp.x as f32, tp.y as f32, tp.z as f32]);
        }
        let source = SourceSurface {
            positions: rotated_pos,
            triangles: head.triangles.clone(),
            ..Default::default()
        };
        let t = Instant::now();
        let (aligned, xf) = align_rotated_head_to_basis(&source);
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let expected_inv = true_rot.inverse();
        let recovered = xf.quat();
        let dot = expected_inv.dot(recovered).abs().clamp(0.0, 1.0);
        let err_deg = (2.0 * dot.acos()).to_degrees();
        let scale_err = (f64::from(xf.scale) - 1.0 / true_scale).abs();
        eprintln!(
            "scan_bake head pre-align (+28° yaw, -18° pitch, +9° roll, 1.38x): rot_err={err_deg:.3}° scale_err={scale_err:.4} residual={:.3}mm ({ms:.1}ms)",
            xf.residual_m * 1000.0
        );
        assert_eq!(aligned.positions.len(), head.positions.len());
        assert!(err_deg < 1.5, "head alignment angular error {err_deg:.3}° >= 1.5°");
        assert!(scale_err < 0.03, "head alignment scale error {scale_err:.4} >= 0.03");
        assert!(xf.residual_m < 0.004, "head alignment residual {:.3}mm >= 4mm", xf.residual_m * 1000.0);
    }

    #[test]
    fn align_head_pose_handles_non_finite_and_degenerate_inputs() {
        let assert_identity_inf = |label: &str, xf: HeadAlignment| {
            assert!(
                xf.scale.is_finite() && xf.scale == 1.0,
                "{label}: expected scale=1.0, got {}",
                xf.scale
            );
            assert!(
                xf.rotation.iter().all(|v| v.is_finite()) && xf.rotation == [0.0, 0.0, 0.0, 1.0],
                "{label}: expected identity rotation, got {:?}",
                xf.rotation
            );
            assert!(
                xf.translation.iter().all(|v| v.is_finite()) && xf.translation == [0.0; 3],
                "{label}: expected zero translation, got {:?}",
                xf.translation
            );
            assert!(
                xf.residual_m.is_infinite(),
                "{label}: expected infinite residual, got {}",
                xf.residual_m
            );
        };

        let tris: Vec<[u32; 3]> = (0..8).map(|i| [0, i + 1, i + 2]).collect();
        assert_identity_inf("empty", align_head_pose_for_fit(&[], &[]));

        let all_nan = vec![[f32::NAN; 3]; 10];
        assert_identity_inf("all_nan", align_head_pose_for_fit(&all_nan, &tris));

        let mut mixed_nan = vec![[f32::NAN; 3]; 10];
        mixed_nan[0] = [0.0, 0.0, 0.0];
        mixed_nan[1] = [1.0, 0.0, 0.0];
        mixed_nan[2] = [0.0, f32::INFINITY, 0.0];
        assert_identity_inf("mixed_nan_lt3", align_head_pose_for_fit(&mixed_nan, &tris));

        let all_zero = vec![[0.0; 3]; 10];
        assert_identity_inf("all_zero", align_head_pose_for_fit(&all_zero, &tris));

        let collinear: Vec<[f32; 3]> = (0..10).map(|i| [i as f32 * 0.01, 0.0, 0.0]).collect();
        assert_identity_inf("collinear", align_head_pose_for_fit(&collinear, &tris));
    }

    #[test]
    fn contact_sheet_dimensions_and_opaque_labels() {
        let person = Person::new(&PersonRecipe::default()).unwrap();
        let basis = Basis::builtin();
        let mut src_pos = person.body.rest_positions.clone();
        let vn = vertex_normals(&src_pos, &basis.triangles);
        for (p, n) in src_pos.iter_mut().zip(&vn) {
            for k in 0..3 {
                p[k] += n[k] * 0.0015;
            }
        }
        let source = SourceSurface {
            positions: src_pos,
            triangles: basis.triangles.clone(),
            ..Default::default()
        };
        let maps = bake_person_surface_maps(
            &person,
            &source,
            BakeOptions {
                size: 128,
                max_dist_m: 0.02,
                pad_px: 6,
                normal_dot_min: 0.25,
            },
        );
        let sheet = render_bake_contact_sheet(&maps);
        assert_eq!(sheet.width, 256);
        assert_eq!(sheet.height, 256);
        assert_eq!(sheet.rgba.len(), 256 * 256 * 4);
        // Every pixel of the exported contact sheet must be opaque for clean PNG viewing.
        assert!(sheet.rgba.chunks_exact(4).all(|px| px[3] == 255));
    }

    #[test]
    fn synthetic_human_proof_sheet_and_timings() {
        let person = Person::new(&PersonRecipe::default()).unwrap();
        let basis = Basis::builtin();
        let vn = vertex_normals(&person.body.rest_positions, &basis.triangles);
        let nasion = person.body.rest_positions[crate::face_fit::NASION];
        let chin = person.body.rest_positions[crate::face_fit::CHIN];
        let face_h = (nasion[1] - chin[1]).abs().max(0.08);
        let head_cx = 0.0f32;
        let head_z = nasion[2];

        // Build UV-split source surface with organic +2.5 mm facial relief and folds.
        let mut src_pos = Vec::with_capacity(basis.triangles.len() * 3);
        let mut src_uv = Vec::with_capacity(basis.triangles.len() * 3);
        let mut src_tri = Vec::with_capacity(basis.triangles.len());
        let src_sz = 1024u32;
        let mut src_albedo = BakedImage::new(src_sz, src_sz, [206, 158, 132, 255]);
        let mut src_normal = BakedImage::new(src_sz, src_sz, FLAT_NORMAL_RGBA);
        let mut src_rough = BakedImage::new(src_sz, src_sz, [0, 148, 0, 255]);

        let hash2 = |x: i32, y: i32| -> f32 {
            let mut h = (x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263)) as u32;
            h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
            ((h ^ (h >> 16)) & 0xFFFF) as f32 / 65535.0
        };

        let eval_face_surface = |p: [f32; 3], u: f32, v: f32| -> ([u8; 4], [u8; 4], u8, f32) {
            let px = (u * src_sz as f32) as i32;
            let py = (v * src_sz as f32) as i32;
            let pore = hash2(px, py) * 0.5 + hash2(px >> 1, py >> 1) * 0.5 - 0.5;
            let dx = (p[0] - head_cx) / face_h;
            let dy = (p[1] - chin[1]) / face_h;
            let dz = (p[2] - head_z) / face_h;
            let on_front_face = dz > -0.35 && dy > -0.25 && dy < 1.65 && dx.abs() < 0.85;

            // Base warm skin with gentle height & pore modulation.
            let body_grad = (p[1] / 1.75).clamp(0.0, 1.0);
            let mut r = 205.0 + 10.0 * body_grad + 7.0 * pore;
            let mut g = 152.0 + 8.0 * body_grad + 5.0 * pore;
            let mut b = 126.0 + 6.0 * body_grad + 4.0 * pore;
            let mut rough = 0.58 + 0.05 * pore;
            let mut disp_mm = 0.18 * pore;
            let mut nx = pore * 0.14;
            let mut ny = (hash2(px + 17, py + 9) - 0.5) * 0.14;

            if on_front_face {
                let cheek_l = ((dx - 0.34).powi(2) / 0.045 + (dy - 0.55).powi(2) / 0.032).exp_neg_safe();
                let cheek_r = ((dx + 0.34).powi(2) / 0.045 + (dy - 0.55).powi(2) / 0.032).exp_neg_safe();
                let cheek = (cheek_l + cheek_r).min(1.0);
                // Rosy cheek blush + subtle cheekbone highlight (+1.8 mm relief).
                r += 18.0 * cheek;
                g -= 8.0 * cheek;
                b -= 6.0 * cheek;
                disp_mm += 1.8 * cheek;
                rough -= 0.08 * cheek;

                // Nose bridge & tip (+2.5 mm peak relief + oilier T-zone roughness).
                let nose_bridge = ((dx / 0.10).powi(2) + ((dy - 0.78) / 0.24).powi(2)).exp_neg_safe();
                let nose_tip = ((dx / 0.11).powi(2) + ((dy - 0.58) / 0.10).powi(2)).exp_neg_safe();
                let nose = (nose_bridge * 0.75 + nose_tip).clamp(0.0, 1.0);
                r += 12.0 * nose_tip;
                g -= 5.0 * nose_tip;
                b -= 5.0 * nose_tip;
                disp_mm += 2.5 * nose;
                rough -= 0.20 * nose;
                nx += (dx / 0.11) * nose * 0.28;

                // Forehead T-zone subtle sheen + arched brows.
                let forehead = ((dx / 0.42).powi(2) + ((dy - 1.24) / 0.20).powi(2)).exp_neg_safe();
                rough -= 0.12 * forehead;
                disp_mm += 0.9 * forehead;
                let brow_arch = |cx: f32| {
                    let bx = (dx.abs() - cx) / 0.18;
                    let arc = 1.01 - 0.06 * bx * bx;
                    let by = (dy - arc) / 0.038;
                    (bx * bx + by * by).exp_neg_safe()
                };
                let brow = brow_arch(0.28) * (0.72 + 0.28 * (hash2(px, py * 3) - 0.5));
                r = r * (1.0 - 0.68 * brow) + 64.0 * 0.68 * brow;
                g = g * (1.0 - 0.68 * brow) + 46.0 * 0.68 * brow;
                b = b * (1.0 - 0.68 * brow) + 36.0 * 0.68 * brow;
                disp_mm += 1.2 * brow;
                rough += 0.12 * brow;
                ny -= 0.24 * brow;

                // Eye sockets / lashline depth (-1.0 mm concavity for crisp AO).
                let eye_l = (((dx - 0.27) / 0.12).powi(2) + ((dy - 0.88) / 0.055).powi(2)).exp_neg_safe();
                let eye_r = (((dx + 0.27) / 0.12).powi(2) + ((dy - 0.88) / 0.055).powi(2)).exp_neg_safe();
                let eye = (eye_l + eye_r).min(1.0);
                r *= 1.0 - 0.22 * eye;
                g *= 1.0 - 0.28 * eye;
                b *= 1.0 - 0.24 * eye;
                disp_mm -= 1.0 * eye;

                // Lip vermilion tint + Cupid's bow + lip crease cavity.
                let cupid = 0.025 * (1.0 - (dx / 0.07).abs()).max(0.0);
                let mouth_y = 0.30 + cupid * 0.5;
                let lip_outer = ((dx / 0.20).powi(2) + ((dy - mouth_y) / 0.068).powi(2)).exp_neg_safe();
                let lip_line = ((dx / 0.19).powi(2) + ((dy - 0.295) / 0.011).powi(2)).exp_neg_safe();
                let lip = lip_outer.clamp(0.0, 1.0);
                r = r * (1.0 - 0.72 * lip) + 176.0 * 0.72 * lip;
                g = g * (1.0 - 0.72 * lip) + 74.0 * 0.72 * lip;
                b = b * (1.0 - 0.72 * lip) + 84.0 * 0.72 * lip;
                disp_mm += 1.45 * lip - 1.15 * lip_line;
                rough = rough * (1.0 - 0.55 * lip) + 0.28 * 0.55 * lip;
                ny += ((dy - mouth_y) / 0.068) * lip * 0.30;

                // Nasolabial folds (-0.85 mm concavity).
                let fold_l = (((dx - 0.17 - (0.58 - dy) * 0.35) / 0.032).powi(2) + ((dy - 0.44) / 0.18).powi(2)).exp_neg_safe();
                let fold_r = (((dx + 0.17 + (0.58 - dy) * 0.35) / 0.032).powi(2) + ((dy - 0.44) / 0.18).powi(2)).exp_neg_safe();
                let fold = (fold_l + fold_r).min(1.0);
                disp_mm -= 0.85 * fold;
                r *= 1.0 - 0.08 * fold;
                g *= 1.0 - 0.11 * fold;
                b *= 1.0 - 0.10 * fold;

                // Freckles across nose bridge and upper cheeks.
                let freckle_zone = (nose_bridge * 0.9 + cheek * 0.85).clamp(0.0, 1.0);
                let cell = hash2((dx * 55.0).floor() as i32, (dy * 55.0).floor() as i32);
                if freckle_zone > 0.25 && cell > 0.82 {
                    let fx = (dx * 55.0).fract().abs() - 0.5;
                    let fy = (dy * 55.0).fract().abs() - 0.5;
                    let f = ((fx * fx + fy * fy) / 0.07).exp_neg_safe() * freckle_zone;
                    r = r * (1.0 - 0.55 * f) + 126.0 * 0.55 * f;
                    g = g * (1.0 - 0.55 * f) + 74.0 * 0.55 * f;
                    b = b * (1.0 - 0.55 * f) + 48.0 * 0.55 * f;
                }
            }

            let nvec = normalize_or([nx, ny, 1.0], [0.0, 0.0, 1.0]);
            let alb = [
                r.round().clamp(0.0, 255.0) as u8,
                g.round().clamp(0.0, 255.0) as u8,
                b.round().clamp(0.0, 255.0) as u8,
                255,
            ];
            let nrm = [
                to_u8(nvec[0] * 0.5 + 0.5),
                to_u8(nvec[1] * 0.5 + 0.5),
                to_u8(nvec[2] * 0.5 + 0.5),
                255,
            ];
            (alb, nrm, to_u8(rough), disp_mm)
        };

        // Helper trait inline via local closure for exp(-x).
        trait ExpNegSafe {
            fn exp_neg_safe(self) -> f32;
        }
        impl ExpNegSafe for f32 {
            fn exp_neg_safe(self) -> f32 {
                if self > 20.0 { 0.0 } else { (-self).exp() }
            }
        }

        // Rasterize procedural skin features into the 1024^2 source atlas directly in UV space.
        let size_f = src_sz as f32;
        for (tri, uv_tri) in basis.triangles.iter().zip(&basis.uv_triangles) {
            let p0 = person.body.rest_positions[tri[0] as usize];
            let p1 = person.body.rest_positions[tri[1] as usize];
            let p2 = person.body.rest_positions[tri[2] as usize];
            let uv0 = basis.uvs[uv_tri[0] as usize];
            let uv1 = basis.uvs[uv_tri[1] as usize];
            let uv2 = basis.uvs[uv_tri[2] as usize];
            let e1u = uv1[0] - uv0[0];
            let e1v = uv1[1] - uv0[1];
            let e2u = uv2[0] - uv0[0];
            let e2v = uv2[1] - uv0[1];
            let area = e1u * e2v - e2u * e1v;
            if area.abs() > 1e-12 {
                let inv = area.recip();
                let x0 = (uv0[0].min(uv1[0]).min(uv2[0]) * size_f - 1.0).floor().clamp(0.0, size_f - 1.0) as i32;
                let x1 = (uv0[0].max(uv1[0]).max(uv2[0]) * size_f + 1.0).ceil().clamp(0.0, size_f - 1.0) as i32;
                let y0 = (uv0[1].min(uv1[1]).min(uv2[1]) * size_f - 1.0).floor().clamp(0.0, size_f - 1.0) as i32;
                let y1 = (uv0[1].max(uv1[1]).max(uv2[1]) * size_f + 1.0).ceil().clamp(0.0, size_f - 1.0) as i32;
                for py in y0..=y1 {
                    let v = (py as f32 + 0.5) / size_f;
                    for px in x0..=x1 {
                        let u = (px as f32 + 0.5) / size_f;
                        let du = u - uv0[0];
                        let dv = v - uv0[1];
                        let b1 = (du * e2v - e2u * dv) * inv;
                        let b2 = (e1u * dv - du * e1v) * inv;
                        let b0 = 1.0 - b1 - b2;
                        if b0 < -0.02 || b1 < -0.02 || b2 < -0.02 {
                            continue;
                        }
                        let pos = [
                            p0[0] * b0 + p1[0] * b1 + p2[0] * b2,
                            p0[1] * b0 + p1[1] * b1 + p2[1] * b2,
                            p0[2] * b0 + p1[2] * b1 + p2[2] * b2,
                        ];
                        let (alb, nrm, rough, _) = eval_face_surface(pos, u, v);
                        let o = ((py as u32 * src_sz + px as u32) * 4) as usize;
                        src_albedo.rgba[o..o + 4].copy_from_slice(&alb);
                        src_normal.rgba[o..o + 4].copy_from_slice(&nrm);
                        src_rough.rgba[o..o + 4].copy_from_slice(&[0, rough, 0, 255]);
                    }
                }
            }
            let base_v = src_pos.len() as u32;
            for k in 0..3 {
                let pi = tri[k] as usize;
                let ui = uv_tri[k] as usize;
                let p = person.body.rest_positions[pi];
                let n = vn[pi];
                let uv = basis.uvs[ui];
                let (_, _, _, disp_mm) = eval_face_surface(p, uv[0], uv[1]);
                let d_m = disp_mm * 0.001;
                src_pos.push([p[0] + n[0] * d_m, p[1] + n[1] * d_m, p[2] + n[2] * d_m]);
                src_uv.push(uv);
            }
            src_tri.push([base_v, base_v + 1, base_v + 2]);
        }

        let source = SourceSurface {
            positions: src_pos,
            triangles: src_tri,
            uvs: src_uv,
            albedo_rgba: Some(src_albedo),
            normal_rgba: Some(src_normal),
            roughness_rgba: Some(src_rough),
            ..Default::default()
        };

        let t512 = Instant::now();
        let maps_512 = bake_person_surface_maps(
            &person,
            &source,
            BakeOptions {
                size: 512,
                max_dist_m: 0.025,
                pad_px: 8,
                normal_dot_min: 0.25,
            },
        );
        let ms_512 = t512.elapsed().as_secs_f64() * 1000.0;

        let t1024 = Instant::now();
        let maps_1024 = bake_person_surface_maps(
            &person,
            &source,
            BakeOptions {
                size: 1024,
                max_dist_m: 0.025,
                pad_px: 12,
                normal_dot_min: 0.25,
            },
        );
        let ms_1024 = t1024.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "scan_bake proof bench: 512^2={ms_512:.1}ms (cov={:.3}, mean={:.3}mm, max={:.3}mm) | 1024^2={ms_1024:.1}ms (cov={:.3}, mean={:.3}mm, max={:.3}mm)",
            maps_512.coverage,
            maps_512.mean_abs_disp_mm,
            maps_512.max_abs_disp_mm,
            maps_1024.coverage,
            maps_1024.mean_abs_disp_mm,
            maps_1024.max_abs_disp_mm
        );
        assert!(maps_512.coverage > 0.35);
        assert!(maps_512.max_abs_disp_mm >= 1.5, "expected visible relief >= 1.5 mm, got {}", maps_512.max_abs_disp_mm);
        assert!(maps_1024.coverage > 0.35);

        if std::env::var_os("AMOK_WRITE_PROOF_SHEET").is_some() {
            let sheet = render_bake_contact_sheet(&maps_512);
            assert_eq!(sheet.width, 1024);
            assert_eq!(sheet.height, 1024);
            let out_path = std::path::Path::new("/tmp/amok-photoreal-assets/scan_bake_proof_sheet.png");
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            image::RgbaImage::from_raw(sheet.width, sheet.height, sheet.rgba)
                .unwrap()
                .save(out_path)
                .unwrap();
            eprintln!("wrote proof sheet -> {}", out_path.display());
        }
    }
}
