// SPDX-License-Identifier: MPL-2.0
//! Canonical `MPL-2.0` GPU/CPU POD primitives shared by `foreplay-flora` and `foreplay-render`:
//! - [`SoftwareOmm256`] (`32 B`, `align(4)`): `16×16` = `256`-micro-triangle 2-state opacity bitmask,
//!   bijective barycentric-to-micro-triangle mapping (`n`-grid helpers for both `8×8` and `16×16`),
//!   CPU baker, and [`WGSL_SOFTWARE_OMM_256`].
//! - [`ImpostorSilhouetteStrip`] (`16 B`, `align(16)`) and [`ImpostorOutlineLut`] (`16×18 × 8` =
//!   `2,304` strips, `36,864 B`): tight horizontal impostor silhouette strip lookup table eliminating
//!   empty-sky overdraw, plus [`WGSL_IMPOSTOR_SILHOUETTE_STRIP`].
//!
//! Zero `unsafe` code; single source of truth preventing layout or index-mapping drift between
//! Flora (`#944`) and Render (`#945`).

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};

// ============================================================================
// 1. SoftwareOmm256 (32 B POD, align 4 = 16×16 = 256-Micro-Triangle Bitmask)
// ============================================================================

/// Number of micro-triangles per [`SoftwareOmm256`] triangle (`16×16` barycentric grid).
pub const SOFTWARE_OMM_256_MICROTRIS: usize = 256;

/// 2-state `Software-OMM` opacity micromap bitmask (`32` bytes = `256` micro-triangles, `16×16` grid).
///
/// Bit `i` (`0..256`): `1` = opaque (accept / skip alpha test), `0` = transparent (early reject).
/// Halves micro-triangle edge length relative to `SoftwareOmm64`, pushing sparse conifer needle
/// and compound twig air pre-rejection well above `SoftwareOmm64`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct SoftwareOmm256 {
    /// `8 × u32` bitmask covering micro-triangles `0..256`.
    pub words: [u32; 8],
}

const _: () = assert!(std::mem::size_of::<SoftwareOmm256>() == 32);
const _: () = assert!(std::mem::align_of::<SoftwareOmm256>() == 4);

impl Default for SoftwareOmm256 {
    fn default() -> Self {
        Self::all_opaque()
    }
}

impl SoftwareOmm256 {
    /// All 256 micro-triangles marked opaque.
    #[inline]
    #[must_use]
    pub const fn all_opaque() -> Self {
        Self {
            words: [u32::MAX; 8],
        }
    }

    /// All 256 micro-triangles marked transparent.
    #[inline]
    #[must_use]
    pub const fn all_transparent() -> Self {
        Self { words: [0; 8] }
    }

    /// Construct from `[u32; 8]`.
    #[inline]
    #[must_use]
    pub const fn from_words(words: [u32; 8]) -> Self {
        Self { words }
    }

    /// Returns `true` if micro-triangle `micro_idx` (`0..256`) is marked opaque.
    #[inline]
    #[must_use]
    pub const fn is_opaque(self, micro_idx: u32) -> bool {
        if micro_idx >= 256 {
            return false;
        }
        let w = self.words[(micro_idx >> 5) as usize];
        ((w >> (micro_idx & 31)) & 1) != 0
    }

    /// Set the opacity bit for micro-triangle `micro_idx` (`0..256`).
    #[inline]
    pub fn set_opaque(&mut self, micro_idx: u32, opaque: bool) {
        if micro_idx >= 256 {
            return;
        }
        let w = &mut self.words[(micro_idx >> 5) as usize];
        let bit = 1u32 << (micro_idx & 31);
        if opaque {
            *w |= bit;
        } else {
            *w &= !bit;
        }
    }

    /// Number of opaque micro-triangles (`0..=256`).
    #[inline]
    #[must_use]
    pub const fn opaque_count(self) -> u32 {
        self.words[0].count_ones()
            + self.words[1].count_ones()
            + self.words[2].count_ones()
            + self.words[3].count_ones()
            + self.words[4].count_ones()
            + self.words[5].count_ones()
            + self.words[6].count_ones()
            + self.words[7].count_ones()
    }

    /// Number of transparent micro-triangles (`0..=256`) eligible for early skip.
    #[inline]
    #[must_use]
    pub const fn transparent_count(self) -> u32 {
        256 - self.opaque_count()
    }

    /// Fraction of micro-triangles early-rejected as transparent (`[0.0, 1.0]`).
    #[inline]
    #[must_use]
    pub fn skip_ratio(self) -> f32 {
        self.transparent_count() as f32 / 256.0
    }
}

/// Returns `(iu, iv, upper)` for micro-triangle `idx` in an `n×n` barycentric grid (`n >= 1`).
#[inline]
#[must_use]
pub fn microtri_grid_cell(idx: u32, n: u32) -> (u32, u32, bool) {
    let n = n.max(1);
    let total = n * n;
    let clamped = idx.min(total - 1);
    let mut iv = 0u32;
    let mut row_start = 0u32;
    for r in 0..n {
        let next_start = (r + 1) * (2 * n - (r + 1));
        if clamped < next_start {
            iv = r;
            row_start = r * (2 * n - r);
            break;
        }
    }
    let offset = clamped - row_start;
    (offset >> 1, iv, (offset & 1) == 1)
}

/// Returns the barycentric `(w, u, v)` centroid of micro-triangle `idx` in an `n×n` grid (`n >= 1`).
#[inline]
#[must_use]
pub fn microtri_grid_center(idx: u32, n: u32) -> [f32; 3] {
    let n = n.max(1);
    let (iu, iv, upper) = microtri_grid_cell(idx, n);
    let nf = n as f32;
    let (uc, vc) = if !upper {
        ((iu as f32 + 1.0 / 3.0) / nf, (iv as f32 + 1.0 / 3.0) / nf)
    } else {
        ((iu as f32 + 2.0 / 3.0) / nf, (iv as f32 + 2.0 / 3.0) / nf)
    };
    [(1.0 - uc - vc).max(0.0), uc, vc]
}

/// Returns 7 conservative barycentric points strictly inside micro-triangle `idx` of an `n×n` grid.
#[must_use]
pub fn microtri_grid_subsamples(idx: u32, n: u32) -> [[f32; 3]; 7] {
    let n = n.max(1);
    let (iu, iv, upper) = microtri_grid_cell(idx, n);
    let nf = n as f32;
    let (v0, v1, v2) = if !upper {
        (
            [iu as f32 / nf, iv as f32 / nf],
            [(iu + 1) as f32 / nf, iv as f32 / nf],
            [iu as f32 / nf, (iv + 1) as f32 / nf],
        )
    } else {
        (
            [(iu + 1) as f32 / nf, iv as f32 / nf],
            [(iu + 1) as f32 / nf, (iv + 1) as f32 / nf],
            [iu as f32 / nf, (iv + 1) as f32 / nf],
        )
    };
    let from_uv = |u: f32, v: f32| -> [f32; 3] { [(1.0 - u - v).max(0.0), u, v] };
    let c = [(v0[0] + v1[0] + v2[0]) / 3.0, (v0[1] + v1[1] + v2[1]) / 3.0];
    let lerp = |a: [f32; 2], b: [f32; 2], t: f32| -> [f32; 2] {
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
    };
    let inset = 0.08f32;
    let p0 = lerp(v0, c, inset);
    let p1 = lerp(v1, c, inset);
    let p2 = lerp(v2, c, inset);
    let e01 = lerp(p0, p1, 0.5);
    let e12 = lerp(p1, p2, 0.5);
    let e20 = lerp(p2, p0, 0.5);
    [
        from_uv(c[0], c[1]),
        from_uv(p0[0], p0[1]),
        from_uv(p1[0], p1[1]),
        from_uv(p2[0], p2[1]),
        from_uv(e01[0], e01[1]),
        from_uv(e12[0], e12[1]),
        from_uv(e20[0], e20[1]),
    ]
}

/// Bijective `16×16` barycentric-to-micro-triangle index (`0..256`), matching WGSL `bary_to_microtri_256`.
#[inline]
#[must_use]
pub fn bary_to_microtri_256_cpu(bary: [f32; 3]) -> u32 {
    let u = bary[1].clamp(0.0, 1.0);
    let v = bary[2].clamp(0.0, 1.0);
    let su = u * 16.0;
    let sv = v * 16.0;
    let iv = (sv.floor() as u32).min(15);
    let max_iu = 15 - iv;
    let iu = (su.floor() as u32).min(max_iu);
    let fu = su - (iu as f32);
    let fv = sv - (iv as f32);
    let upper = u32::from((fu + fv > 1.0) && (iu + iv < 15));
    let row_start = iv * (32 - iv);
    (row_start + 2 * iu + upper).min(255)
}

/// Returns `(iu, iv, upper)` for `16×16` micro-triangle `idx` in `0..256`.
#[inline]
#[must_use]
pub fn microtri_256_cell(idx: u32) -> (u32, u32, bool) {
    microtri_grid_cell(idx, 16)
}

/// Returns the barycentric `(w, u, v)` centroid of `16×16` micro-triangle `idx` in `0..256`.
#[must_use]
pub fn microtri_256_index_to_bary_center(idx: u32) -> [f32; 3] {
    microtri_grid_center(idx, 16)
}

/// Returns 7 conservative barycentric points strictly inside `16×16` micro-triangle `idx` (`0..256`).
#[must_use]
pub fn microtri_256_subsamples(idx: u32) -> [[f32; 3]; 7] {
    microtri_grid_subsamples(idx, 16)
}

/// Evaluate 2-state [`SoftwareOmm256`] at barycentric coordinates `bary`.
#[inline]
#[must_use]
pub fn eval_software_omm_256(omm: SoftwareOmm256, bary: [f32; 3]) -> bool {
    omm.is_opaque(bary_to_microtri_256_cpu(bary))
}

/// Bake a [`SoftwareOmm256`] (`16×16` = 256-micro-triangle mask) from an alpha closure.
#[must_use]
pub fn bake_software_omm_256<F: Fn([f32; 3]) -> f32>(cutoff: f32, alpha_fn: F) -> SoftwareOmm256 {
    let mut omm = SoftwareOmm256::all_transparent();
    for idx in 0..256u32 {
        let samples = microtri_256_subsamples(idx);
        if samples.iter().any(|&b| alpha_fn(b) >= cutoff) {
            omm.set_opaque(idx, true);
        }
    }
    omm
}

/// WGSL `SoftwareOmm256` (`16×16` 256-micro-triangle) lookup helpers (`bary_to_microtri_256` + `eval_software_omm_256`).
pub const WGSL_SOFTWARE_OMM_256: &str = r#"
struct SoftwareOmm256 {
    words: array<u32, 8>,
};

fn bary_to_microtri_256(bary: vec3<f32>) -> u32 {
    let u = clamp(bary.y, 0.0, 1.0);
    let v = clamp(bary.z, 0.0, 1.0);
    let su = u * 16.0;
    let sv = v * 16.0;
    let iv = min(u32(floor(sv)), 15u);
    let max_iu = 15u - iv;
    let iu = min(u32(floor(su)), max_iu);
    let fu = su - f32(iu);
    let fv = sv - f32(iv);
    let upper = select(0u, 1u, (fu + fv > 1.0) && (iu + iv < 15u));
    let row_start = iv * (32u - iv);
    return min(row_start + 2u * iu + upper, 255u);
}

fn eval_software_omm_256(omm: SoftwareOmm256, bary: vec3<f32>) -> bool {
    let idx = bary_to_microtri_256(bary);
    let word = omm.words[idx >> 5u];
    return ((word >> (idx & 31u)) & 1u) != 0u;
}
"#;

// ============================================================================
// 2. ImpostorSilhouetteStrip & ImpostorOutlineLut (16×18 × 8 LUT)
// ============================================================================

/// Number of horizontal silhouette strips per direction in [`ImpostorOutlineLut`].
pub const IMPOSTOR_OUTLINE_STRIPS: usize = 8;
/// Azimuth bins in the `16×18` impostor silhouette direction LUT (`impostor-outline.js`).
pub const IMPOSTOR_OUTLINE_TURNS: usize = 16;
/// Elevation bins in the `16×18` impostor silhouette direction LUT (`impostor-outline.js`).
pub const IMPOSTOR_OUTLINE_ROWS: usize = 18;
/// Perspective near-radius parallax factor (`outlineNear` in `impostor-outline.js`).
pub const IMPOSTOR_OUTLINE_NEAR: f32 = 0.2;
/// Fitted card reach in units of capture radius (`1.021` accounts for 2% perspective growth).
pub const IMPOSTOR_OUTLINE_REACH: f32 = 1.021;

/// `16`-byte tight horizontal silhouette strip `[left, right, low, high]` for distant impostor quads
/// (`#[repr(C, align(16))]` `Pod + Zeroable`).
///
/// Empty strips store `[9.0, -9.0, 9.0, -9.0]` (`left > right`) and collapse to zero-area triangles
/// in the vertex shader so empty sky pixels never enter rasterization.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ImpostorSilhouetteStrip {
    /// `[left, right, low, high]` in `[-IMPOSTOR_OUTLINE_REACH, IMPOSTOR_OUTLINE_REACH]`.
    pub bounds: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<ImpostorSilhouetteStrip>() == 16);
const _: () = assert!(std::mem::align_of::<ImpostorSilhouetteStrip>() == 16);

impl Default for ImpostorSilhouetteStrip {
    fn default() -> Self {
        Self::empty()
    }
}

impl ImpostorSilhouetteStrip {
    /// Empty strip sentinel (`left > right`, collapsed in vertex shader).
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            bounds: [9.0, -9.0, 9.0, -9.0],
        }
    }

    /// Construct a strip from explicit `[left, right, low, high]` bounds.
    #[inline]
    #[must_use]
    pub const fn from_bounds(left: f32, right: f32, low: f32, high: f32) -> Self {
        Self {
            bounds: [left, right, low, high],
        }
    }

    /// True if this horizontal strip contains no occupied tree silhouette texels.
    #[inline]
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.bounds[1] <= self.bounds[0] || self.bounds[3] <= self.bounds[2]
    }

    /// Area of the strip in normalized `[-1, 1]^2` card units (`4.0` = full square).
    #[inline]
    #[must_use]
    pub fn area(self) -> f32 {
        if self.is_empty() {
            0.0
        } else {
            (self.bounds[1] - self.bounds[0]) * (self.bounds[3] - self.bounds[2])
        }
    }
}

/// `16×18` direction lookup table of tight `8`-strip impostor bounds (`2,304` strips = `36,864 B`).
///
/// Mirrors `ProcThreeTree`'s `impostor-outline.js` (`measureOutline` + `outlineTable`) to eliminate
/// empty-sky overdraw before fragment shading on distant impostor quads.
#[derive(Clone, Debug)]
pub struct ImpostorOutlineLut {
    /// Row-major `(row * IMPOSTOR_OUTLINE_TURNS + turn) * IMPOSTOR_OUTLINE_STRIPS + strip_idx`.
    pub strips: Vec<ImpostorSilhouetteStrip>,
}

impl Default for ImpostorOutlineLut {
    fn default() -> Self {
        Self::full_square()
    }
}

impl ImpostorOutlineLut {
    /// Unculled fallback table (`8` full-width horizontal strips spanning `[-1.021, 1.021]`).
    #[must_use]
    pub fn full_square() -> Self {
        let step = (2.0 * IMPOSTOR_OUTLINE_REACH) / IMPOSTOR_OUTLINE_STRIPS as f32;
        let total = IMPOSTOR_OUTLINE_ROWS * IMPOSTOR_OUTLINE_TURNS * IMPOSTOR_OUTLINE_STRIPS;
        let mut strips = Vec::with_capacity(total);
        for _ in 0..(IMPOSTOR_OUTLINE_ROWS * IMPOSTOR_OUTLINE_TURNS) {
            for s in 0..IMPOSTOR_OUTLINE_STRIPS {
                let low = s as f32 * step - IMPOSTOR_OUTLINE_REACH;
                let high = (s + 1) as f32 * step - IMPOSTOR_OUTLINE_REACH;
                strips.push(ImpostorSilhouetteStrip::from_bounds(
                    -IMPOSTOR_OUTLINE_REACH,
                    IMPOSTOR_OUTLINE_REACH,
                    low,
                    high,
                ));
            }
        }
        Self { strips }
    }

    /// Construct a `16×18 × 8` strip LUT fitted tightly to a canopy ellipsoid `[half_w, half_h]`.
    #[must_use]
    pub fn tight_ellipsoid(half_w: f32, half_h: f32) -> Self {
        let hw = half_w.clamp(0.15, IMPOSTOR_OUTLINE_REACH);
        let hh = half_h.clamp(0.15, IMPOSTOR_OUTLINE_REACH);
        let step = (2.0 * IMPOSTOR_OUTLINE_REACH) / IMPOSTOR_OUTLINE_STRIPS as f32;
        let total = IMPOSTOR_OUTLINE_ROWS * IMPOSTOR_OUTLINE_TURNS * IMPOSTOR_OUTLINE_STRIPS;
        let mut strips = Vec::with_capacity(total);
        for _ in 0..(IMPOSTOR_OUTLINE_ROWS * IMPOSTOR_OUTLINE_TURNS) {
            for s in 0..IMPOSTOR_OUTLINE_STRIPS {
                let lo = s as f32 * step - IMPOSTOR_OUTLINE_REACH;
                let hi = (s + 1) as f32 * step - IMPOSTOR_OUTLINE_REACH;
                let y_mid = ((lo + hi) * 0.5).clamp(-hh, hh);
                if lo > hh || hi < -hh {
                    strips.push(ImpostorSilhouetteStrip::empty());
                } else {
                    let span = (1.0 - (y_mid / hh).powi(2)).max(0.0).sqrt() * hw;
                    strips.push(ImpostorSilhouetteStrip::from_bounds(
                        -span.max(0.12),
                        span.max(0.12),
                        lo.max(-hh),
                        hi.min(hh),
                    ));
                }
            }
        }
        Self { strips }
    }

    /// Bake a `16×18 × 8` tight silhouette LUT directly from captured `grid×grid` impostor RGBA + depth
    /// atlases (`impostor-outline.js` `measureOutline` + `outlineTable`).
    ///
    /// - `rgba`: `grid*tile × grid*tile × 4` RGBA8 coverage/pigment atlas.
    /// - `depth_rgba`: `grid*tile × grid*tile × 4` details atlas where `.b` (`offset+2`) stores normalized depth.
    #[must_use]
    pub fn from_atlas_views(rgba: &[u8], depth_rgba: &[u8], grid: u32, tile: u32) -> Self {
        let grid_usize = grid.max(1) as usize;
        let tile_usize = tile.max(1) as usize;
        let atlas_w = grid_usize * tile_usize;
        if rgba.len() < atlas_w * atlas_w * 4 || depth_rgba.len() < atlas_w * atlas_w * 4 {
            return Self::full_square();
        }

        let step_px = tile_usize.div_ceil(32).max(1);
        let across = tile_usize.div_ceil(step_px).max(1);
        let half = step_px as f32 / tile_usize as f32;
        let n_views = grid_usize * grid_usize;

        struct ViewOutline {
            blocks: Vec<[f32; 4]>, // x, y, near_z, far_z
            rows: Vec<[f32; 3]>,   // left, right, y
        }
        let place = |v: f32| -> f32 { ((v + 0.5) * step_px as f32 * 2.0) / tile_usize as f32 - 1.0 };

        let mut views = Vec::with_capacity(n_views);
        let mut low = vec![2.0f32; across * across];
        let mut high = vec![-2.0f32; across * across];

        for id in 0..n_views {
            low.fill(2.0);
            high.fill(-2.0);
            let left_px = (id % grid_usize) * tile_usize;
            let bottom_px = (id / grid_usize) * tile_usize;
            for y in 0..tile_usize {
                let row = (y / step_px) * across;
                for x in 0..tile_usize {
                    let at = 4 * ((bottom_px + y) * atlas_w + left_px + x);
                    let a = f32::from(rgba[at + 3]);
                    if a < 6.0 {
                        continue;
                    }
                    let d_norm = f32::from(depth_rgba[at + 2]) / a.max(1.0);
                    let z = (1.0 - 2.0 * d_norm).clamp(-1.0, 1.0);
                    let cell = row + (x / step_px);
                    low[cell] = low[cell].min(z);
                    high[cell] = high[cell].max(z);
                }
            }
            let mut rows = Vec::new();
            for j in 0..across {
                let mut first = None;
                let mut last = 0usize;
                for i in 0..across {
                    let cell = j * across + i;
                    if high[cell] >= low[cell] {
                        if first.is_none() {
                            first = Some(i);
                        }
                        last = i;
                    }
                }
                if let Some(f) = first {
                    rows.push([place(f as f32), place(last as f32), place(j as f32)]);
                }
            }
            let mut blocks = Vec::new();
            for j in (0..across).step_by(2) {
                for i in (0..across).step_by(2) {
                    let mut near = 2.0f32;
                    let mut far = -2.0f32;
                    for k in 0..4usize {
                        let ix = i + (k & 1);
                        let iy = j + (k >> 1);
                        if ix < across && iy < across {
                            let cell = iy * across + ix;
                            near = near.min(low[cell]);
                            far = far.max(high[cell]);
                        }
                    }
                    if far >= near {
                        blocks.push([place(i as f32 + 0.5), place(j as f32 + 0.5), near, far]);
                    }
                }
            }
            views.push(ViewOutline { blocks, rows });
        }

        let frame_of = |d: Vec3| -> (Vec3, Vec3) {
            let up = if d.y > 0.999 {
                Vec3::new(0.0, 0.0, -1.0)
            } else {
                Vec3::Y
            };
            let right = up.cross(d).normalize_or(Vec3::X);
            (right, d.cross(right))
        };
        let mut axes = Vec::with_capacity(n_views);
        let g_max = (grid_usize - 1).max(1) as f32;
        for gy in 0..grid_usize {
            for gx in 0..grid_usize {
                let ex = gx as f32 / g_max * 2.0 - 1.0;
                let ey = gy as f32 / g_max * 2.0 - 1.0;
                let px = (ex + ey) * 0.5;
                let pz = (ex - ey) * 0.5;
                let d = Vec3::new(px, 1.0 - px.abs() - pz.abs(), pz).normalize_or(Vec3::Y);
                let (r, u) = frame_of(d);
                axes.push((r, u, d));
            }
        }

        let dir_at = |turn: f32, row: f32| -> Vec3 {
            let a = TAU * turn / IMPOSTOR_OUTLINE_TURNS as f32;
            let e = PI * row / IMPOSTOR_OUTLINE_ROWS as f32 - FRAC_PI_2;
            Vec3::new(a.sin() * e.cos(), e.sin(), a.cos() * e.cos()).normalize()
        };
        let shown_views = |d: Vec3| -> [usize; 4] {
            let y = d.y.max(0.0);
            let l = (d.x.abs() + y + d.z.abs()).max(1e-6);
            let ex = d.x / l;
            let ez = d.z / l;
            let u = (0.5 + 0.5 * (ex + ez)).clamp(0.0, 1.0) * g_max;
            let v = (0.5 + 0.5 * (ex - ez)).clamp(0.0, 1.0) * g_max;
            let a = (u.floor() as usize).min(grid_usize.saturating_sub(2));
            let b = (v.floor() as usize).min(grid_usize.saturating_sub(2));
            [
                a + grid_usize * b,
                (a + 1).min(grid_usize - 1) + grid_usize * b,
                a + grid_usize * (b + 1).min(grid_usize - 1),
                (a + 1).min(grid_usize - 1) + grid_usize * (b + 1).min(grid_usize - 1),
            ]
        };

        let pad = half + 1.5 / tile_usize as f32 + 0.012;
        let strip_step = (2.0 * IMPOSTOR_OUTLINE_REACH) / IMPOSTOR_OUTLINE_STRIPS as f32;
        let total = IMPOSTOR_OUTLINE_ROWS * IMPOSTOR_OUTLINE_TURNS * IMPOSTOR_OUTLINE_STRIPS;
        let mut strips = vec![ImpostorSilhouetteStrip::empty(); total];

        for row in 0..IMPOSTOR_OUTLINE_ROWS {
            for turn in 0..IMPOSTOR_OUTLINE_TURNS {
                let at = (row * IMPOSTOR_OUTLINE_TURNS + turn) * IMPOSTOR_OUTLINE_STRIPS;
                let eyes = [
                    dir_at(
                        turn as f32,
                        (row as f32).clamp(0.01, IMPOSTOR_OUTLINE_ROWS as f32 - 0.01),
                    ),
                    dir_at(
                        (turn + 1) as f32,
                        (row as f32).clamp(0.01, IMPOSTOR_OUTLINE_ROWS as f32 - 0.01),
                    ),
                    dir_at(
                        turn as f32,
                        ((row + 1) as f32).clamp(0.01, IMPOSTOR_OUTLINE_ROWS as f32 - 0.01),
                    ),
                    dir_at(
                        (turn + 1) as f32,
                        ((row + 1) as f32).clamp(0.01, IMPOSTOR_OUTLINE_ROWS as f32 - 0.01),
                    ),
                ];
                let eye_axes: Vec<(Vec3, Vec3)> = eyes.iter().map(|&e| frame_of(e)).collect();

                let mut taps = Vec::with_capacity(16);
                let mut far = false;
                for &eye in eyes
                    .iter()
                    .chain(std::iter::once(&dir_at(turn as f32 + 0.5, row as f32 + 0.5)))
                {
                    for id in shown_views(eye) {
                        if !taps.contains(&id) {
                            taps.push(id);
                        }
                        if axes[id].2.dot(eye) < 0.72 {
                            far = true;
                        }
                    }
                }
                if far {
                    for s in 0..IMPOSTOR_OUTLINE_STRIPS {
                        let lo_y = s as f32 * strip_step - IMPOSTOR_OUTLINE_REACH;
                        let hi_y = (s + 1) as f32 * strip_step - IMPOSTOR_OUTLINE_REACH;
                        strips[at + s] = ImpostorSilhouetteStrip::from_bounds(
                            -IMPOSTOR_OUTLINE_REACH,
                            IMPOSTOR_OUTLINE_REACH,
                            lo_y,
                            hi_y,
                        );
                    }
                    continue;
                }

                let mut put_rect = |left_in: f32, right_in: f32, low_in: f32, high_in: f32| {
                    let lo_y = (low_in - pad).max(-IMPOSTOR_OUTLINE_REACH);
                    let hi_y = (high_in + pad).min(IMPOSTOR_OUTLINE_REACH);
                    let lf_x = (left_in - pad).max(-IMPOSTOR_OUTLINE_REACH);
                    let rt_x = (right_in + pad).min(IMPOSTOR_OUTLINE_REACH);
                    if rt_x <= lf_x || hi_y <= lo_y {
                        return;
                    }
                    let s0 = (((lo_y + IMPOSTOR_OUTLINE_REACH) / strip_step).floor() as isize)
                        .clamp(0, IMPOSTOR_OUTLINE_STRIPS as isize - 1)
                        as usize;
                    let s1 = (((hi_y + IMPOSTOR_OUTLINE_REACH) / strip_step).floor() as isize)
                        .clamp(0, IMPOSTOR_OUTLINE_STRIPS as isize - 1)
                        as usize;
                    for s in s0..=s1 {
                        let bottom = s as f32 * strip_step - IMPOSTOR_OUTLINE_REACH;
                        let cur = &mut strips[at + s].bounds;
                        cur[0] = cur[0].min(lf_x);
                        cur[1] = cur[1].max(rt_x);
                        cur[2] = cur[2].min(lo_y.max(bottom));
                        cur[3] = cur[3].max(hi_y.min(bottom + strip_step));
                    }
                };

                for &id in &taps {
                    let (r, up, d) = axes[id];
                    let v_out = &views[id];
                    let mut lay = [[0.0f32; 4]; 4];
                    for (c, &(u, v)) in eye_axes.iter().enumerate() {
                        let a = r.dot(u);
                        let b = r.dot(v);
                        let e = up.dot(u);
                        let f = up.dot(v);
                        let det = (a * f - b * e).max(0.5);
                        lay[c] = [f / det, -b / det, -e / det, a / det];
                    }
                    for row_span in &v_out.rows {
                        let mut lf = 9.0f32;
                        let mut rt = -9.0f32;
                        let mut lo = 9.0f32;
                        let mut hi = -9.0f32;
                        for mat in &lay {
                            for e in 0..2 {
                                let rx = row_span[e];
                                let ry = row_span[2];
                                let x = rx * mat[0] + ry * mat[1];
                                let y = rx * mat[2] + ry * mat[3];
                                lf = lf.min(x);
                                rt = rt.max(x);
                                lo = lo.min(y);
                                hi = hi.max(y);
                            }
                        }
                        put_rect(lf, rt, lo, hi);
                    }
                    for blk in &v_out.blocks {
                        let mut lf = 9.0f32;
                        let mut rt = -9.0f32;
                        let mut lo = 9.0f32;
                        let mut hi = -9.0f32;
                        let px = blk[0];
                        let py = blk[1];
                        for (c, &(u, v)) in eye_axes.iter().enumerate() {
                            let eye = eyes[c];
                            for z in [blk[2], blk[3]] {
                                let mut x = px * r.dot(u) + py * up.dot(u) + z * d.dot(u);
                                let mut y = px * r.dot(v) + py * up.dot(v) + z * d.dot(v);
                                let denom = (1.0
                                    - IMPOSTOR_OUTLINE_NEAR
                                        * (px * r.dot(eye) + py * up.dot(eye) + z * d.dot(eye)))
                                .max(0.2);
                                let zoom = 1.0 / denom;
                                lf = lf.min(x).min(x * zoom);
                                rt = rt.max(x).max(x * zoom);
                                lo = lo.min(y).min(y * zoom);
                                hi = hi.max(y).max(y * zoom);
                                x *= zoom;
                                y *= zoom;
                                lf = lf.min(x);
                                rt = rt.max(x);
                                lo = lo.min(y);
                                hi = hi.max(y);
                            }
                        }
                        put_rect(lf - half, rt + half, lo - half, hi + half);
                    }
                }
            }
        }
        Self { strips }
    }

    /// Bake a tight `16×18 × 8` silhouette LUT from world/model-space surface points by projecting
    /// them onto an `8×8` hemi-octahedral software coverage/depth atlas (`64×64` cells).
    #[must_use]
    pub fn bake_from_points(points: &[Vec3], centre: Vec3, radius: f32) -> Self {
        let grid = 8u32;
        let tile = 64u32;
        let atlas_w = (grid * tile) as usize;
        let mut rgba = vec![0u8; atlas_w * atlas_w * 4];
        let mut depth_rgba = vec![0u8; atlas_w * atlas_w * 4];
        let rad = radius.max(0.5);

        for gy in 0..grid {
            for gx in 0..grid {
                let ex = gx as f32 / (grid - 1) as f32 * 2.0 - 1.0;
                let ey = gy as f32 / (grid - 1) as f32 * 2.0 - 1.0;
                let px = (ex + ey) * 0.5;
                let pz = (ex - ey) * 0.5;
                let d = Vec3::new(px, 1.0 - px.abs() - pz.abs(), pz).normalize_or(Vec3::Y);
                let up = if d.y > 0.999 {
                    Vec3::new(0.0, 0.0, -1.0)
                } else {
                    Vec3::Y
                };
                let right = up.cross(d).normalize_or(Vec3::X);
                let upv = d.cross(right);

                for &pt in points {
                    let p = pt - centre;
                    let u = (p.dot(right) / rad) * 0.5 + 0.5;
                    let v = (p.dot(upv) / rad) * 0.5 + 0.5;
                    let z = (0.5 - p.dot(d) / (2.0 * rad)).clamp(0.0, 1.0);
                    let tx = (u * tile as f32).floor() as i32;
                    let ty = (v * tile as f32).floor() as i32;
                    if tx >= 0 && ty >= 0 && tx < tile as i32 && ty < tile as i32 {
                        let ax = (gx * tile) as usize + tx as usize;
                        let ay = (gy * tile) as usize + ty as usize;
                        let off = (ay * atlas_w + ax) * 4;
                        let z_u8 = (z * 255.0).round() as u8;
                        if rgba[off + 3] == 0 || z_u8 < depth_rgba[off + 2] {
                            rgba[off] = 90;
                            rgba[off + 1] = 150;
                            rgba[off + 2] = 60;
                            rgba[off + 3] = 255;
                            depth_rgba[off + 2] = z_u8;
                            depth_rgba[off + 3] = 255;
                        }
                    }
                }
            }
        }

        Self::from_atlas_views(&rgba, &depth_rgba, grid, tile)
    }

    /// Lookup the `8` horizontal silhouette strips for normalized camera-from-tree direction `view_dir`.
    #[must_use]
    pub fn lookup_strips(&self, view_dir: Vec3) -> [ImpostorSilhouetteStrip; IMPOSTOR_OUTLINE_STRIPS] {
        let d = view_dir.normalize_or(Vec3::Z);
        let az = d.x.atan2(d.z).rem_euclid(TAU);
        let el = d.y.clamp(-1.0, 1.0).asin();
        let turn = ((az / TAU) * IMPOSTOR_OUTLINE_TURNS as f32).floor() as usize
            % IMPOSTOR_OUTLINE_TURNS;
        let row = (((el + FRAC_PI_2) / PI) * IMPOSTOR_OUTLINE_ROWS as f32)
            .floor()
            .clamp(0.0, (IMPOSTOR_OUTLINE_ROWS - 1) as f32) as usize;
        let base = (row * IMPOSTOR_OUTLINE_TURNS + turn) * IMPOSTOR_OUTLINE_STRIPS;
        let mut out = [ImpostorSilhouetteStrip::empty(); IMPOSTOR_OUTLINE_STRIPS];
        out.copy_from_slice(&self.strips[base..base + IMPOSTOR_OUTLINE_STRIPS]);
        out
    }

    /// Average fraction of the square card covered across all `16×18` directions (`< 1.0` eliminates empty-sky overdraw).
    #[must_use]
    pub fn average_coverage(&self) -> f32 {
        if self.strips.is_empty() {
            return 1.0;
        }
        let sum: f32 = self.strips.iter().map(|s| s.area()).sum();
        (sum / (IMPOSTOR_OUTLINE_TURNS as f32 * IMPOSTOR_OUTLINE_ROWS as f32 * 4.0)).clamp(0.0, 1.0)
    }

    /// Average fraction of the square card covered across all azimuths at `elevation_rad` (`outlineCover`).
    #[must_use]
    pub fn average_coverage_at(&self, elevation_rad: f32) -> f32 {
        let row = (((elevation_rad + FRAC_PI_2) / PI) * IMPOSTOR_OUTLINE_ROWS as f32)
            .floor()
            .clamp(0.0, (IMPOSTOR_OUTLINE_ROWS - 1) as f32) as usize;
        let mut sum = 0.0f32;
        for turn in 0..IMPOSTOR_OUTLINE_TURNS {
            let base = (row * IMPOSTOR_OUTLINE_TURNS + turn) * IMPOSTOR_OUTLINE_STRIPS;
            for s in 0..IMPOSTOR_OUTLINE_STRIPS {
                sum += self.strips[base + s].area();
            }
        }
        (sum / IMPOSTOR_OUTLINE_TURNS as f32 / 4.0).clamp(0.0, 1.0)
    }
}

/// WGSL `ImpostorSilhouetteStrip` (`16×18` LUT 8-strip vertex puller + iterative depth-parallax
/// view reconstruction), eliminating empty-sky overdraw on distant impostor quads.
pub const WGSL_IMPOSTOR_SILHOUETTE_STRIP: &str = r#"
struct ImpostorSilhouetteStrip {
    bounds: vec4<f32>, // left, right, low, high
};

fn impostor_lut_index(view_dir: vec3<f32>, strip_idx: u32) -> u32 {
    let d = normalize(view_dir);
    let pi = 3.14159265;
    let tau = 6.28318530;
    var az = atan2(d.x, d.z);
    if (az < 0.0) {
        az = az + tau;
    }
    let el = asin(clamp(d.y, -1.0, 1.0));
    let turn = u32(floor((az / tau) * 16.0)) % 16u;
    let row = min(u32(floor(((el + pi * 0.5) / pi) * 18.0)), 17u);
    return (row * 16u + turn) * 8u + min(strip_idx, 7u);
}

fn impostor_strip_corner(strip: ImpostorSilhouetteStrip, corner: u32) -> vec2<f32> {
    if (strip.bounds.y <= strip.bounds.x || strip.bounds.w <= strip.bounds.z) {
        return vec2<f32>(0.0, 0.0);
    }
    let x = select(strip.bounds.x, strip.bounds.y, (corner == 1u) || (corner == 3u) || (corner == 4u));
    let y = select(strip.bounds.z, strip.bounds.w, (corner == 2u) || (corner == 4u) || (corner == 5u));
    return vec2<f32>(x, y);
}

fn impostor_parallax_uv_step(uv: vec2<f32>, view_local: vec3<f32>, sampled_depth: f32, steps: u32) -> vec2<f32> {
    let vz = max(abs(view_local.z), 0.25);
    let ray_step = vec2<f32>(view_local.x / vz, -view_local.y / vz);
    let delta = (0.5 - sampled_depth) * 0.65 / f32(max(steps, 1u));
    return clamp(uv + ray_step * delta, vec2<f32>(0.0), vec2<f32>(1.0));
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn omm256_and_strip_layouts_match_gpu_abi() {
        assert_eq!(std::mem::size_of::<SoftwareOmm256>(), 32);
        assert_eq!(std::mem::align_of::<SoftwareOmm256>(), 4);
        assert_eq!(std::mem::size_of::<ImpostorSilhouetteStrip>(), 16);
        assert_eq!(std::mem::align_of::<ImpostorSilhouetteStrip>(), 16);

        let mut omm = SoftwareOmm256::all_transparent();
        assert_eq!(omm.opaque_count(), 0);
        assert_eq!(omm.transparent_count(), 256);
        assert_eq!(omm.skip_ratio(), 1.0);
        omm.set_opaque(0, true);
        omm.set_opaque(255, true);
        assert!(omm.is_opaque(0));
        assert!(omm.is_opaque(255));
        assert!(!omm.is_opaque(128));
        assert!(!omm.is_opaque(256));
        assert_eq!(omm.opaque_count(), 2);
        let bytes = bytemuck::bytes_of(&omm);
        let round_trip: SoftwareOmm256 = *bytemuck::from_bytes(bytes);
        assert_eq!(round_trip, omm);
        assert_eq!(SoftwareOmm256::from_words(omm.words), omm);

        let empty = ImpostorSilhouetteStrip::empty();
        assert!(empty.is_empty());
        assert_eq!(empty.area(), 0.0);
        let strip = ImpostorSilhouetteStrip::from_bounds(-0.5, 0.5, -0.25, 0.75);
        assert!(!strip.is_empty());
        assert!((strip.area() - 1.0).abs() < 1e-6);
        let s_rt: ImpostorSilhouetteStrip = *bytemuck::from_bytes(bytemuck::bytes_of(&strip));
        assert_eq!(s_rt, strip);
    }

    #[test]
    fn microtri_grid_8_and_16_bijections_hold() {
        let mut seen8 = [false; 64];
        for idx in 0..64u32 {
            let (iu, iv, upper) = microtri_grid_cell(idx, 8);
            assert!(iu + iv < 8);
            let reconstructed = iv * (16 - iv) + 2 * iu + u32::from(upper);
            assert_eq!(reconstructed, idx);
            seen8[idx as usize] = true;
            let _ = microtri_grid_center(idx, 8);
            let _ = microtri_grid_subsamples(idx, 8);
        }
        assert!(seen8.iter().all(|&v| v));

        let mut seen256 = [false; 256];
        for idx in 0..256u32 {
            let c = microtri_256_index_to_bary_center(idx);
            let mapped = bary_to_microtri_256_cpu(c);
            assert_eq!(mapped, idx);
            seen256[mapped as usize] = true;
            for sub in microtri_256_subsamples(idx) {
                assert_eq!(bary_to_microtri_256_cpu(sub), idx);
            }
        }
        assert!(seen256.iter().all(|&v| v));

        let baked = bake_software_omm_256(0.5, |b| if b[1] > 0.5 { 1.0 } else { 0.0 });
        assert!(baked.opaque_count() > 0 && baked.transparent_count() > 0);
        assert_eq!(
            eval_software_omm_256(baked, [0.1, 0.8, 0.1]),
            baked.is_opaque(bary_to_microtri_256_cpu([0.1, 0.8, 0.1]))
        );
    }

    #[test]
    fn impostor_outline_lut_constructors_and_coverage() {
        let full = ImpostorOutlineLut::full_square();
        assert_eq!(
            full.strips.len(),
            IMPOSTOR_OUTLINE_ROWS * IMPOSTOR_OUTLINE_TURNS * IMPOSTOR_OUTLINE_STRIPS
        );
        assert!(full.average_coverage() > 0.99);
        assert!(full.average_coverage_at(0.0) > 0.99);

        let ell = ImpostorOutlineLut::tight_ellipsoid(0.60, 0.88);
        assert_eq!(
            ell.strips.len(),
            IMPOSTOR_OUTLINE_ROWS * IMPOSTOR_OUTLINE_TURNS * IMPOSTOR_OUTLINE_STRIPS
        );
        assert!(ell.average_coverage() < 0.70);
        assert!((ell.average_coverage() - ell.average_coverage_at(0.0)).abs() < 1e-5);
        assert_eq!(ell.lookup_strips(Vec3::Z).len(), IMPOSTOR_OUTLINE_STRIPS);

        let pts = [
            Vec3::new(0.0, -0.8, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.3, 0.4, 0.0),
            Vec3::new(-0.3, 0.4, 0.2),
            Vec3::new(0.0, 0.9, -0.1),
        ];
        let baked = ImpostorOutlineLut::bake_from_points(&pts, Vec3::ZERO, 1.0);
        assert_eq!(baked.strips.len(), full.strips.len());
        assert!(baked.average_coverage_at(0.0) > 0.0);
    }
}
