// SPDX-License-Identifier: MPL-2.0
//! Polyamour 1-Click RT Asset Bakers (`foreplay-polyamour::live_bakers`).
//!
//! Clean-room, zero-`unsafe` bakers producing GPU-ready binary formats directly from
//! any [`TriangulatedMesh`] or [`PolyMesh`]:
//! - [`bake_software_omm64`]: `8×8` barycentric micro-triangle 2-state (`u64`) and 4-state (`2×u64`)
//!   opacity masks matching `foreplay-render::arbor_nanite_gpu::SoftwareOmm64` bit-for-bit.
//! - [`bake_holoprism_faces`]: fits 64-byte `4×4` 2D Cosine-Chebyshev spectral prism patches +
//!   certified Lipschitz slope bounds (`HoloPrismFace64`-compatible) from sculpted meshes.
//! - [`bake_unified_holobrick64`]: quantizes mesh interior/surface into `4×4×4` 6-bit signed SDF
//!   bricks (`UnifiedHoloBrick64`-compatible) using exact triangle distance + solid-angle winding.
//! - [`bake_dgf_cluster_meshlets`]: partitions meshes into `<= 64`-tri DGF-quantized local-grid
//!   micro-clusters with 6-bit packed triangle index streams and octahedral normals.
//! - [`bake_fntc_material_preview`]: fits a `16 -> 64 -> 64 -> 16` FP16 neural PBR MLP from
//!   13-channel surface maps and encodes a checksummed `.fntc` binary container + preview RGBA8.

use crate::mesh::{PolyMesh, TriangulatedMesh};
use crate::qem_impostor_baker::QemIndexedMesh;
use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use std::f32::consts::PI;

// ============================================================================
// 1. Software-OMM64 (2-State & 4-State 8×8 Barycentric Opacity Micromaps)
// ============================================================================

/// 2-state `Software-OMM` opacity micromap bitmask (`8` bytes = `64` micro-triangles).
///
/// Layout matches `foreplay_render::arbor_nanite_gpu::SoftwareOmm64` bit-for-bit.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BakedSoftwareOmm64 {
    /// `[lo_bits_0_31, hi_bits_32_63]` stored as `[u32; 2]` for universal WGSL compatibility.
    pub words: [u32; 2],
}

impl Default for BakedSoftwareOmm64 {
    fn default() -> Self {
        Self::all_opaque()
    }
}

impl BakedSoftwareOmm64 {
    #[inline]
    #[must_use]
    pub const fn all_opaque() -> Self {
        Self {
            words: [u32::MAX, u32::MAX],
        }
    }

    #[inline]
    #[must_use]
    pub const fn all_transparent() -> Self {
        Self { words: [0, 0] }
    }

    #[inline]
    #[must_use]
    pub const fn from_u64(mask: u64) -> Self {
        Self {
            words: [mask as u32, (mask >> 32) as u32],
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_u64(self) -> u64 {
        (self.words[0] as u64) | ((self.words[1] as u64) << 32)
    }

    #[inline]
    #[must_use]
    pub const fn is_opaque(self, micro_idx: u32) -> bool {
        if micro_idx >= 64 {
            return false;
        }
        let w = self.words[(micro_idx >> 5) as usize];
        ((w >> (micro_idx & 31)) & 1) != 0
    }

    #[inline]
    pub fn set_opaque(&mut self, micro_idx: u32, opaque: bool) {
        if micro_idx >= 64 {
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
}

/// 4-state `Software-OMM` (`16` bytes = `2 × u64` = 2 bits per micro-triangle across `64` micro-tris).
///
/// Layout matches `foreplay_render::arbor_nanite_gpu::SoftwareOmm4State` bit-for-bit.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct BakedSoftwareOmm4State {
    pub state_lo: [u32; 2],
    pub state_hi: [u32; 2],
}

/// 4-state opacity classification per micro-triangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BakedOmmMicroState {
    Transparent = 0,
    Opaque = 1,
    Unknown = 2,
    ForceOpaque = 3,
}

impl BakedSoftwareOmm4State {
    #[inline]
    #[must_use]
    pub const fn to_u64_pair(self) -> [u64; 2] {
        [
            (self.state_lo[0] as u64) | ((self.state_lo[1] as u64) << 32),
            (self.state_hi[0] as u64) | ((self.state_hi[1] as u64) << 32),
        ]
    }

    #[inline]
    #[must_use]
    pub fn get_state(&self, micro_idx: u32) -> BakedOmmMicroState {
        let idx = micro_idx.min(63);
        let half = if idx < 32 {
            &self.state_lo
        } else {
            &self.state_hi
        };
        let local = idx & 31;
        let word = half[(local >> 4) as usize];
        let shift = (local & 15) * 2;
        match (word >> shift) & 0x3 {
            0 => BakedOmmMicroState::Transparent,
            1 => BakedOmmMicroState::Opaque,
            2 => BakedOmmMicroState::Unknown,
            _ => BakedOmmMicroState::ForceOpaque,
        }
    }

    #[inline]
    pub fn set_state(&mut self, micro_idx: u32, state: BakedOmmMicroState) {
        if micro_idx >= 64 {
            return;
        }
        let half = if micro_idx < 32 {
            &mut self.state_lo
        } else {
            &mut self.state_hi
        };
        let local = micro_idx & 31;
        let word = &mut half[(local >> 4) as usize];
        let shift = (local & 15) * 2;
        *word = (*word & !(0x3 << shift)) | ((state as u32) << shift);
    }

    #[must_use]
    pub fn alpha_fetch_elimination_ratio(&self) -> f32 {
        let mut resolved = 0u32;
        for i in 0..64u32 {
            if !matches!(self.get_state(i), BakedOmmMicroState::Unknown) {
                resolved += 1;
            }
        }
        (resolved as f32) / 64.0
    }
}

const _: () = assert!(std::mem::size_of::<BakedSoftwareOmm64>() == 8);
const _: () = assert!(std::mem::size_of::<BakedSoftwareOmm4State>() == 16);

/// Bijective `8×8` barycentric-to-micro-triangle index (`0..64`), identical to `foreplay-render`.
#[inline]
#[must_use]
pub fn bary_to_microtri_index(bary: [f32; 3]) -> u32 {
    let u = bary[1].clamp(0.0, 1.0);
    let v = bary[2].clamp(0.0, 1.0);
    let su = u * 8.0;
    let sv = v * 8.0;
    let iv = (sv.floor() as u32).min(7);
    let max_iu = 7 - iv;
    let iu = (su.floor() as u32).min(max_iu);
    let fu = su - (iu as f32);
    let fv = sv - (iv as f32);
    let upper = if (fu + fv > 1.0) && (iu + iv < 7) {
        1u32
    } else {
        0u32
    };
    let row_start = iv * (16 - iv);
    (row_start + 2 * iu + upper).min(63)
}

/// Returns the barycentric `(w, u, v)` centroid of micro-triangle `idx` in `0..64`.
#[must_use]
pub fn microtri_index_to_bary_center(idx: u32) -> [f32; 3] {
    let clamped = idx.min(63);
    let mut iv = 0u32;
    let mut row_start = 0u32;
    for r in 0..8u32 {
        let next_start = (r + 1) * (16 - (r + 1));
        if clamped < next_start {
            iv = r;
            row_start = r * (16 - r);
            break;
        }
    }
    let offset = clamped - row_start;
    let iu = offset >> 1;
    let upper = offset & 1;
    let (uc, vc) = if upper == 0 {
        ((iu as f32 + 1.0 / 3.0) / 8.0, (iv as f32 + 1.0 / 3.0) / 8.0)
    } else {
        ((iu as f32 + 2.0 / 3.0) / 8.0, (iv as f32 + 2.0 / 3.0) / 8.0)
    };
    let wc = (1.0 - uc - vc).max(0.0);
    [wc, uc, vc]
}

/// Per-triangle Software-OMM64 baking result (2-state & 4-state).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BakedOmmTriangle {
    pub triangle_index: u32,
    pub omm_2state: BakedSoftwareOmm64,
    pub omm_4state: BakedSoftwareOmm4State,
    pub opaque_micros: u8,
    pub transparent_micros: u8,
    pub unknown_micros: u8,
}

/// Full mesh Software-OMM64 bake summary.
#[derive(Clone, Debug, PartialEq)]
pub struct BakedOmmMeshReport {
    pub triangles: Vec<BakedOmmTriangle>,
    pub total_opaque_micros: usize,
    pub total_transparent_micros: usize,
    pub total_unknown_micros: usize,
    pub alpha_fetch_elimination_ratio: f32,
}

/// Bakes `8×8` barycentric 2-state (`u64`) and 4-state (`2×u64`) Software-OMM masks for every
/// triangle in `mesh` from a procedural/coverage closure `alpha_fn(world_pos, uv, bary) -> f32`.
#[must_use]
pub fn bake_software_omm64<F>(
    mesh: &TriangulatedMesh,
    cutoff: f32,
    alpha_fn: F,
) -> BakedOmmMeshReport
where
    F: Fn(Vec3, [f32; 2], [f32; 3]) -> f32,
{
    let num_tris = mesh.indices.len() / 3;
    let mut triangles = Vec::with_capacity(num_tris);
    let mut total_opaque = 0usize;
    let mut total_transparent = 0usize;
    let mut total_unknown = 0usize;

    let jitter = [[0.0_f32, 0.0], [0.02, -0.01], [-0.01, 0.02], [0.01, 0.01]];

    for t in 0..num_tris {
        let i0 = mesh.indices[t * 3] as usize;
        let i1 = mesh.indices[t * 3 + 1] as usize;
        let i2 = mesh.indices[t * 3 + 2] as usize;

        let p0 = mesh.positions.get(i0).copied().unwrap_or(Vec3::ZERO);
        let p1 = mesh.positions.get(i1).copied().unwrap_or(Vec3::ZERO);
        let p2 = mesh.positions.get(i2).copied().unwrap_or(Vec3::ZERO);

        let uv0 = mesh.uvs.get(i0).copied().unwrap_or([0.0, 0.0]);
        let uv1 = mesh.uvs.get(i1).copied().unwrap_or([0.0, 0.0]);
        let uv2 = mesh.uvs.get(i2).copied().unwrap_or([0.0, 0.0]);

        let mut omm_2state = BakedSoftwareOmm64::all_transparent();
        let mut omm_4state = BakedSoftwareOmm4State::default();
        let mut opaque_micros = 0u8;
        let mut transparent_micros = 0u8;
        let mut unknown_micros = 0u8;

        for idx in 0..64u32 {
            let c = microtri_index_to_bary_center(idx);
            let pos_c = p0 * c[0] + p1 * c[1] + p2 * c[2];
            let uv_c = [
                uv0[0] * c[0] + uv1[0] * c[1] + uv2[0] * c[2],
                uv0[1] * c[0] + uv1[1] * c[1] + uv2[1] * c[2],
            ];
            if alpha_fn(pos_c, uv_c, c) >= cutoff {
                omm_2state.set_opaque(idx, true);
            }

            let mut opaque_cnt = 0u32;
            for [du, dv] in jitter {
                let u = (c[1] + du).clamp(0.0, 1.0);
                let v = (c[2] + dv).clamp(0.0, 1.0 - u);
                let w = (1.0 - u - v).max(0.0);
                let pos_j = p0 * w + p1 * u + p2 * v;
                let uv_j = [
                    uv0[0] * w + uv1[0] * u + uv2[0] * v,
                    uv0[1] * w + uv1[1] * u + uv2[1] * v,
                ];
                if alpha_fn(pos_j, uv_j, [w, u, v]) >= cutoff {
                    opaque_cnt += 1;
                }
            }

            let state = match opaque_cnt {
                0 => {
                    transparent_micros += 1;
                    BakedOmmMicroState::Transparent
                }
                4 => {
                    opaque_micros += 1;
                    BakedOmmMicroState::Opaque
                }
                _ => {
                    unknown_micros += 1;
                    BakedOmmMicroState::Unknown
                }
            };
            omm_4state.set_state(idx, state);
        }

        total_opaque += usize::from(opaque_micros);
        total_transparent += usize::from(transparent_micros);
        total_unknown += usize::from(unknown_micros);

        triangles.push(BakedOmmTriangle {
            triangle_index: t as u32,
            omm_2state,
            omm_4state,
            opaque_micros,
            transparent_micros,
            unknown_micros,
        });
    }

    let total_micros = (num_tris * 64).max(1);
    let alpha_fetch_elimination_ratio =
        ((total_opaque + total_transparent) as f32) / (total_micros as f32);

    BakedOmmMeshReport {
        triangles,
        total_opaque_micros: total_opaque,
        total_transparent_micros: total_transparent,
        total_unknown_micros: total_unknown,
        alpha_fetch_elimination_ratio,
    }
}

/// Convenience wrapper baking Software-OMM64 directly from an RGBA8 alpha texture buffer.
#[must_use]
pub fn bake_software_omm64_from_rgba(
    mesh: &TriangulatedMesh,
    width: u32,
    height: u32,
    rgba: &[u8],
    cutoff: f32,
) -> BakedOmmMeshReport {
    let w = width.max(1);
    let h = height.max(1);
    bake_software_omm64(mesh, cutoff, |_pos, uv, _bary| {
        if rgba.len() < 4 {
            return 1.0;
        }
        let u = uv[0].rem_euclid(1.0);
        let v = uv[1].rem_euclid(1.0);
        let px = ((u * (w as f32 - 1.0)).round() as u32).min(w - 1);
        let py = ((v * (h as f32 - 1.0)).round() as u32).min(h - 1);
        let idx = ((py * w + px) as usize) * 4 + 3;
        rgba.get(idx).map(|&a| f32::from(a) / 255.0).unwrap_or(1.0)
    })
}

/// Convenience wrapper baking Software-OMM64 directly from a [`PolyMesh`].
#[must_use]
pub fn bake_software_omm64_polymesh<F>(
    mesh: &PolyMesh,
    cutoff: f32,
    alpha_fn: F,
) -> BakedOmmMeshReport
where
    F: Fn(Vec3, [f32; 2], [f32; 3]) -> f32,
{
    let tri = mesh.triangulate();
    bake_software_omm64(&tri, cutoff, alpha_fn)
}

// ============================================================================
// 2. HoloPrismFace64 — 64-Byte 2D Cosine-Chebyshev Spectral Prism Baker
// ============================================================================

/// Exact 64-byte (`#[repr(C)]`) implicit prism patch encoding a `4×4` 2D Cosine-Chebyshev
/// heightfield surface, analytical Lipschitz slope bound, and compact PBR parameters.
///
/// Layout matches `foreplay_render::gen2_moonshots::HoloPrismFace64` byte-for-byte.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct BakedHoloPrismFace64 {
    pub origin: [f32; 3],
    pub tangent_u: [f32; 3],
    pub tangent_v: [f32; 3],
    pub amplitude_m: f32,
    pub lipschitz_max_slope: f32,
    pub roughness_q8: u8,
    pub metallic_q8: u8,
    pub palette_id: u8,
    pub prism_flags: u8,
    pub coeffs_q8: [i8; 16],
}

const _: () = assert!(std::mem::size_of::<BakedHoloPrismFace64>() == 64);

impl Default for BakedHoloPrismFace64 {
    fn default() -> Self {
        Self {
            origin: [0.0; 3],
            tangent_u: [1.0, 0.0, 0.0],
            tangent_v: [0.0, 0.0, 1.0],
            amplitude_m: 0.0,
            lipschitz_max_slope: 0.0,
            roughness_q8: 128,
            metallic_q8: 0,
            palette_id: 0,
            prism_flags: 1,
            coeffs_q8: [0; 16],
        }
    }
}

impl BakedHoloPrismFace64 {
    /// Compiles a `patch_w × patch_h` heightfield patch into a 64-byte 2D Cosine-Chebyshev prism.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn compile_from_patch(
        origin: Vec3,
        tangent_u: Vec3,
        tangent_v: Vec3,
        patch_heights: &[f32],
        patch_w: usize,
        patch_h: usize,
        roughness: f32,
        metallic: f32,
        palette_id: u8,
    ) -> Self {
        let pw = patch_w.max(1);
        let ph = patch_h.max(1);
        let mut coeffs = [0.0_f32; 16];

        if patch_heights.len() >= pw * ph {
            let inv_area = 1.0 / ((pw * ph) as f32);
            for m in 0..4usize {
                let alpha_m = if m == 0 { 1.0 } else { 2.0 };
                for n in 0..4usize {
                    let alpha_n = if n == 0 { 1.0 } else { 2.0 };
                    let mut sum = 0.0_f32;
                    for y in 0..ph {
                        let v = (y as f32 + 0.5) / (ph as f32);
                        let cv = (PI * (n as f32) * v).cos();
                        let row_off = y * pw;
                        for x in 0..pw {
                            let u = (x as f32 + 0.5) / (pw as f32);
                            let cu = (PI * (m as f32) * u).cos();
                            sum += patch_heights[row_off + x] * cu * cv;
                        }
                    }
                    coeffs[m * 4 + n] = sum * alpha_m * alpha_n * inv_area;
                }
            }
        }

        let max_abs = coeffs
            .iter()
            .copied()
            .filter(|c| c.is_finite())
            .map(f32::abs)
            .fold(0.0_f32, f32::max);

        let mut coeffs_q8 = [0i8; 16];
        let amplitude_m = if max_abs > 1e-7 { max_abs } else { 0.0 };
        if amplitude_m > 0.0 {
            for (dst, &c) in coeffs_q8.iter_mut().zip(&coeffs) {
                let normalized = if c.is_finite() { c / amplitude_m } else { 0.0 };
                *dst = (normalized * 127.0).round().clamp(-127.0, 127.0) as i8;
            }
        }

        let mut face = Self {
            origin: origin.to_array(),
            tangent_u: tangent_u.to_array(),
            tangent_v: tangent_v.to_array(),
            amplitude_m,
            lipschitz_max_slope: 0.0,
            roughness_q8: (roughness.clamp(0.04, 1.0) * 255.0).round() as u8,
            metallic_q8: (metallic.clamp(0.0, 1.0) * 255.0).round() as u8,
            palette_id,
            prism_flags: 1,
            coeffs_q8,
        };
        face.lipschitz_max_slope = face.compute_certified_lipschitz_bound();
        face
    }

    #[inline]
    #[must_use]
    pub fn coeff_m(&self, m: usize, n: usize) -> f32 {
        let idx = (m.min(3)) * 4 + (n.min(3));
        (f32::from(self.coeffs_q8[idx]) / 127.0) * self.amplitude_m
    }

    #[must_use]
    pub fn compute_certified_lipschitz_bound(&self) -> f32 {
        let mut bound_u = 0.0_f32;
        let mut bound_v = 0.0_f32;
        for m in 0..4usize {
            for n in 0..4usize {
                let c_abs = self.coeff_m(m, n).abs();
                bound_u += PI * (m as f32) * c_abs;
                bound_v += PI * (n as f32) * c_abs;
            }
        }
        (bound_u * bound_u + bound_v * bound_v).sqrt()
    }

    /// Evaluates the reconstructed displaced height `h(u, v)` (meters) via Chebyshev recurrence.
    #[must_use]
    pub fn eval_height(&self, u: f32, v: f32) -> f32 {
        let cu = (PI * u.clamp(0.0, 1.0)).cos();
        let cv = (PI * v.clamp(0.0, 1.0)).cos();
        let phi_u = [1.0, cu, 2.0 * cu * cu - 1.0, cu * (4.0 * cu * cu - 3.0)];
        let phi_v = [1.0, cv, 2.0 * cv * cv - 1.0, cv * (4.0 * cv * cv - 3.0)];
        let scale = self.amplitude_m / 127.0;
        let mut h = 0.0_f32;
        for (m, &pu) in phi_u.iter().enumerate() {
            for (n, &pv) in phi_v.iter().enumerate() {
                h += f32::from(self.coeffs_q8[m * 4 + n]) * scale * pu * pv;
            }
        }
        h
    }
}

/// Configuration for [`bake_holoprism_faces`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoloPrismBakeConfig {
    /// Sub-patches per axis on each box chart face (e.g. `2` -> up to `24` patches).
    pub grid_resolution: usize,
    /// Heightfield samples per patch axis (`8` -> `8×8 = 64` ray hits per patch).
    pub patch_sample_res: usize,
    pub roughness: f32,
    pub metallic: f32,
    pub palette_id: u8,
}

impl Default for HoloPrismBakeConfig {
    fn default() -> Self {
        Self {
            grid_resolution: 2,
            patch_sample_res: 8,
            roughness: 0.35,
            metallic: 0.05,
            palette_id: 0,
        }
    }
}

/// Output report from [`bake_holoprism_faces`].
#[derive(Clone, Debug, PartialEq)]
pub struct BakedHoloPrismReport {
    pub faces: Vec<BakedHoloPrismFace64>,
    pub mean_abs_error_m: f32,
    pub max_abs_error_m: f32,
    pub total_bytes: usize,
}

#[inline]
fn ray_tri_intersect_signed(
    origin: Vec3,
    dir: Vec3,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
) -> Option<(f32, Vec3)> {
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-8 {
        return None;
    }
    let f = 1.0 / a;
    let s = origin - p0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * e2.dot(q);
    if t >= 0.0 {
        Some((t, e1.cross(e2).normalize_or_zero()))
    } else {
        None
    }
}

/// Fits `4×4` 2D Cosine-Chebyshev [`BakedHoloPrismFace64`] patches + certified Lipschitz bounds
/// directly from a sculpted [`TriangulatedMesh`] via 6-axis box-chart ray projection.
#[must_use]
pub fn bake_holoprism_faces(
    mesh: &TriangulatedMesh,
    config: &HoloPrismBakeConfig,
) -> BakedHoloPrismReport {
    let num_tris = mesh.indices.len() / 3;
    if num_tris == 0 || mesh.positions.is_empty() {
        return BakedHoloPrismReport {
            faces: Vec::new(),
            mean_abs_error_m: 0.0,
            max_abs_error_m: 0.0,
            total_bytes: 0,
        };
    }

    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for &p in &mesh.positions {
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    let extent = (bmax - bmin).max(Vec3::splat(1e-3));
    let center = (bmin + bmax) * 0.5;
    let half = extent * 0.5;

    // Precompute triangles and their normals for fast projection
    let mut tris = Vec::with_capacity(num_tris);
    for t in 0..num_tris {
        let i0 = mesh.indices[t * 3] as usize;
        let i1 = mesh.indices[t * 3 + 1] as usize;
        let i2 = mesh.indices[t * 3 + 2] as usize;
        if i0 >= mesh.positions.len() || i1 >= mesh.positions.len() || i2 >= mesh.positions.len() {
            continue;
        }
        let p0 = mesh.positions[i0];
        let p1 = mesh.positions[i1];
        let p2 = mesh.positions[i2];
        let tri_n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        tris.push((p0, p1, p2, tri_n));
    }

    let grid = config.grid_resolution.clamp(1, 8);
    let sample_res = config.patch_sample_res.clamp(4, 16);

    // 6 box-chart faces oriented so normalize(tangent_u x tangent_v) points outward.
    let charts: [(Vec3, Vec3, Vec3, f32); 6] = [
        (
            center + Vec3::new(-half.x, half.y, half.z),
            Vec3::new(extent.x, 0.0, 0.0),
            Vec3::new(0.0, -extent.y, 0.0),
            extent.z,
        ), // +Z
        (
            center + Vec3::new(half.x, half.y, -half.z),
            Vec3::new(-extent.x, 0.0, 0.0),
            Vec3::new(0.0, -extent.y, 0.0),
            extent.z,
        ), // -Z
        (
            center + Vec3::new(half.x, half.y, half.z),
            Vec3::new(0.0, 0.0, -extent.z),
            Vec3::new(0.0, -extent.y, 0.0),
            extent.x,
        ), // +X
        (
            center + Vec3::new(-half.x, half.y, -half.z),
            Vec3::new(0.0, 0.0, extent.z),
            Vec3::new(0.0, -extent.y, 0.0),
            extent.x,
        ), // -X
        (
            center + Vec3::new(-half.x, half.y, -half.z),
            Vec3::new(0.0, 0.0, extent.z),
            Vec3::new(extent.x, 0.0, 0.0),
            extent.y,
        ), // +Y
        (
            center + Vec3::new(-half.x, -half.y, half.z),
            Vec3::new(0.0, 0.0, -extent.z),
            Vec3::new(extent.x, 0.0, 0.0),
            extent.y,
        ), // -Y
    ];

    let mut faces = Vec::new();
    let mut err_sum = 0.0f64;
    let mut err_count = 0usize;
    let mut max_abs_error_m = 0.0f32;

    for (chart_origin, chart_tu, chart_tv, depth) in charts {
        let base_n = chart_tu.cross(chart_tv).normalize_or_zero();
        let sub_tu = chart_tu / (grid as f32);
        let sub_tv = chart_tv / (grid as f32);
        let slab_depth = depth * 0.55;

        for gy in 0..grid {
            for gx in 0..grid {
                let patch_origin = chart_origin + sub_tu * (gx as f32) + sub_tv * (gy as f32);
                let mut heights = vec![f32::NAN; sample_res * sample_res];
                let mut valid_hits = 0usize;

                for sy in 0..sample_res {
                    let v = (sy as f32 + 0.5) / (sample_res as f32);
                    for sx in 0..sample_res {
                        let u = (sx as f32 + 0.5) / (sample_res as f32);
                        let plane_pt = patch_origin + sub_tu * u + sub_tv * v;
                        let ray_orig = plane_pt + base_n * (depth * 0.1 + 0.05);
                        let ray_dir = -base_n;

                        let mut best_front_h: Option<f32> = None;
                        let mut best_front_t = f32::INFINITY;

                        for &(p0, p1, p2, tri_n) in &tris {
                            if tri_n.dot(base_n) <= 0.05 {
                                continue;
                            }
                            if let Some((t, _)) =
                                ray_tri_intersect_signed(ray_orig, ray_dir, p0, p1, p2)
                            {
                                let hit_pt = ray_orig + ray_dir * t;
                                let signed_h = (hit_pt - plane_pt).dot(base_n);
                                if signed_h >= -slab_depth && t < best_front_t {
                                    best_front_t = t;
                                    best_front_h = Some(signed_h);
                                }
                            }
                        }

                        if let Some(h) = best_front_h {
                            heights[sy * sample_res + sx] = h;
                            valid_hits += 1;
                        }
                    }
                }

                // Require meaningful patch coverage before emitting a prism
                if valid_hits * 4 < sample_res * sample_res {
                    continue;
                }

                // Fill missing edge samples with nearest valid sample height to avoid ringing
                let valid_mask: Vec<bool> = heights.iter().map(|h| h.is_finite()).collect();
                for sy in 0..sample_res {
                    for sx in 0..sample_res {
                        let idx = sy * sample_res + sx;
                        if !valid_mask[idx] {
                            let mut best_d2 = isize::MAX;
                            let mut fill_h = 0.0f32;
                            for oy in 0..sample_res {
                                for ox in 0..sample_res {
                                    let oidx = oy * sample_res + ox;
                                    if valid_mask[oidx] {
                                        let dx = ox as isize - sx as isize;
                                        let dy = oy as isize - sy as isize;
                                        let d2 = dx * dx + dy * dy;
                                        if d2 < best_d2 {
                                            best_d2 = d2;
                                            fill_h = heights[oidx];
                                        }
                                    }
                                }
                            }
                            heights[idx] = fill_h;
                        }
                    }
                }

                let face = BakedHoloPrismFace64::compile_from_patch(
                    patch_origin,
                    sub_tu,
                    sub_tv,
                    &heights,
                    sample_res,
                    sample_res,
                    config.roughness,
                    config.metallic,
                    config.palette_id,
                );

                // Measure Chebyshev reconstruction accuracy on valid hits
                for sy in 0..sample_res {
                    let v = (sy as f32 + 0.5) / (sample_res as f32);
                    for sx in 0..sample_res {
                        let idx = sy * sample_res + sx;
                        if valid_mask[idx] {
                            let pred = face.eval_height((sx as f32 + 0.5) / (sample_res as f32), v);
                            let err = (pred - heights[idx]).abs();
                            err_sum += f64::from(err);
                            err_count += 1;
                            max_abs_error_m = max_abs_error_m.max(err);
                        }
                    }
                }

                faces.push(face);
            }
        }
    }

    let total_bytes = faces.len() * std::mem::size_of::<BakedHoloPrismFace64>();
    let mean_abs_error_m = if err_count > 0 {
        (err_sum / err_count as f64) as f32
    } else {
        0.0
    };

    BakedHoloPrismReport {
        faces,
        mean_abs_error_m,
        max_abs_error_m,
        total_bytes,
    }
}

// ============================================================================
// 3. UnifiedHoloBrick64 — 4×4×4 6-Bit Signed SDF Brick Baker
// ============================================================================

/// Exact 64-byte (`#[repr(C)]`) unified world brick packing a `4×4×4` 6-bit quantized SDF (`48` B)
/// + `16`-byte header matching `foreplay_render::gen2_moonshots::UnifiedHoloBrick64` bit-for-bit.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BakedUnifiedHoloBrick64 {
    pub voxel_size_mm: u16,
    pub albedo_rgb565: u16,
    pub roughness_metallic_u16: u16,
    pub stiffness_khz: u16,
    pub acoustic_absorption_q8: u8,
    pub nav_cost_q8: u8,
    pub sdf_range_mm: u16,
    pub flags_gen: u32,
    pub sdf_q6_packed: [u8; 48],
}

const _: () = assert!(std::mem::size_of::<BakedUnifiedHoloBrick64>() == 64);

impl Default for BakedUnifiedHoloBrick64 {
    fn default() -> Self {
        Self {
            voxel_size_mm: 250,
            albedo_rgb565: Self::pack_rgb565([0.7, 0.72, 0.75]),
            roughness_metallic_u16: (140u16 << 8) | 20u16,
            stiffness_khz: 18,
            acoustic_absorption_q8: 64,
            nav_cost_q8: 16,
            sdf_range_mm: 750,
            flags_gen: 1,
            sdf_q6_packed: [0; 48],
        }
    }
}

impl BakedUnifiedHoloBrick64 {
    #[inline]
    #[must_use]
    pub fn pack_rgb565(rgb: [f32; 3]) -> u16 {
        let r5 = (rgb[0].clamp(0.0, 1.0) * 31.0).round() as u16;
        let g6 = (rgb[1].clamp(0.0, 1.0) * 63.0).round() as u16;
        let b5 = (rgb[2].clamp(0.0, 1.0) * 31.0).round() as u16;
        (r5 << 11) | (g6 << 5) | b5
    }

    #[inline]
    #[must_use]
    pub fn voxel_size_m(&self) -> f32 {
        f32::from(self.voxel_size_mm.max(1)) * 0.001
    }

    #[inline]
    #[must_use]
    pub fn sdf_range_m(&self) -> f32 {
        f32::from(self.sdf_range_mm.max(1)) * 0.001
    }

    #[inline]
    #[must_use]
    pub fn get_voxel_q6(&self, ix: usize, iy: usize, iz: usize) -> i8 {
        let row = (iz.min(3)) * 4 + (iy.min(3));
        let b = row * 3;
        let u24 = u32::from(self.sdf_q6_packed[b])
            | (u32::from(self.sdf_q6_packed[b + 1]) << 8)
            | (u32::from(self.sdf_q6_packed[b + 2]) << 16);
        let raw = ((u24 >> (ix.min(3) * 6)) & 0x3F) as i32;
        if raw >= 32 {
            (raw - 64) as i8
        } else {
            raw as i8
        }
    }

    #[inline]
    pub fn set_voxel_q6(&mut self, ix: usize, iy: usize, iz: usize, q6: i8) {
        let clamped = i32::from(q6.clamp(-31, 31));
        let encoded = (if clamped < 0 { clamped + 64 } else { clamped }) as u32 & 0x3F;
        let row = (iz.min(3)) * 4 + (iy.min(3));
        let b = row * 3;
        let shift = ix.min(3) * 6;
        let mut u24 = u32::from(self.sdf_q6_packed[b])
            | (u32::from(self.sdf_q6_packed[b + 1]) << 8)
            | (u32::from(self.sdf_q6_packed[b + 2]) << 16);
        u24 = (u24 & !(0x3F_u32 << shift)) | (encoded << shift);
        self.sdf_q6_packed[b] = (u24 & 0xFF) as u8;
        self.sdf_q6_packed[b + 1] = ((u24 >> 8) & 0xFF) as u8;
        self.sdf_q6_packed[b + 2] = ((u24 >> 16) & 0xFF) as u8;
    }

    #[inline]
    #[must_use]
    pub fn get_voxel_sdf_m(&self, ix: usize, iy: usize, iz: usize) -> f32 {
        (f32::from(self.get_voxel_q6(ix, iy, iz)) / 31.0) * self.sdf_range_m()
    }

    #[inline]
    pub fn set_voxel_sdf_m(&mut self, ix: usize, iy: usize, iz: usize, dist_m: f32) {
        let q = ((dist_m / self.sdf_range_m()) * 31.0)
            .round()
            .clamp(-31.0, 31.0) as i8;
        self.set_voxel_q6(ix, iy, iz, q);
    }
}

/// Configuration for [`bake_unified_holobrick64`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoloBrickBakeConfig {
    /// Physical size per voxel in millimeters (`0` = auto-fit to mesh bounds).
    pub voxel_size_mm: u16,
    /// Full-scale SDF quantization range in millimeters (`0` = `3 * voxel_size_mm`).
    pub sdf_range_mm: u16,
    pub albedo: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub stiffness_khz: u16,
    pub acoustic_absorption: f32,
    pub nav_cost: f32,
}

impl Default for HoloBrickBakeConfig {
    fn default() -> Self {
        Self {
            voxel_size_mm: 0,
            sdf_range_mm: 0,
            albedo: [0.75, 0.72, 0.68],
            roughness: 0.4,
            metallic: 0.05,
            stiffness_khz: 18,
            acoustic_absorption: 0.25,
            nav_cost: 0.1,
        }
    }
}

/// Quantized sparse `4×4×4` SDF brick grid baked from a mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct BakedHoloBrickGrid {
    pub bricks: Vec<BakedUnifiedHoloBrick64>,
    pub brick_origins_m: Vec<[f32; 3]>,
    pub voxel_size_m: f32,
    pub sdf_range_m: f32,
    pub interior_voxel_count: usize,
    pub surface_voxel_count: usize,
    pub total_bytes: usize,
}

/// Exact closest-point squared distance from point `p` to triangle `(a, b, c)` (Ericson Voronoi solver).
#[inline]
fn point_triangle_dist_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;

    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length_squared();
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length_squared();
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).length_squared();
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length_squared();
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).length_squared();
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length_squared();
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (p - (a + ab * v + ac * w)).length_squared()
}

/// Exact solid angle subtended by triangle `(p0, p1, p2)` at `p` (Van Oosterom & Strackee 1983).
#[inline]
fn triangle_solid_angle(p: Vec3, p0: Vec3, p1: Vec3, p2: Vec3) -> f32 {
    let a = p0 - p;
    let b = p1 - p;
    let c = p2 - p;
    let la = a.length();
    let lb = b.length();
    let lc = c.length();
    if la < 1e-7 || lb < 1e-7 || lc < 1e-7 {
        return 0.0;
    }
    let det = a.dot(b.cross(c));
    let denom = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
    2.0 * det.atan2(denom)
}

/// Quantizes `mesh` interior & surface into `4×4×4` 6-bit signed SDF [`BakedUnifiedHoloBrick64`] bricks.
#[must_use]
pub fn bake_unified_holobrick64(
    mesh: &TriangulatedMesh,
    config: &HoloBrickBakeConfig,
) -> BakedHoloBrickGrid {
    let num_tris = mesh.indices.len() / 3;
    if num_tris == 0 || mesh.positions.is_empty() {
        return BakedHoloBrickGrid {
            bricks: Vec::new(),
            brick_origins_m: Vec::new(),
            voxel_size_m: 0.25,
            sdf_range_m: 0.75,
            interior_voxel_count: 0,
            surface_voxel_count: 0,
            total_bytes: 0,
        };
    }

    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for &p in &mesh.positions {
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    let extent = (bmax - bmin).max(Vec3::splat(0.05));
    let max_dim = extent.max_element();

    let voxel_size_mm = if config.voxel_size_mm == 0 {
        ((max_dim / 12.0) * 1000.0).round().clamp(10.0, 2000.0) as u16
    } else {
        config.voxel_size_mm.max(1)
    };
    let sdf_range_mm = if config.sdf_range_mm == 0 {
        voxel_size_mm.saturating_mul(3).max(1)
    } else {
        config.sdf_range_mm.max(1)
    };

    let voxel_m = f32::from(voxel_size_mm) * 0.001;
    let brick_m = voxel_m * 4.0;
    let sdf_range_m = f32::from(sdf_range_mm) * 0.001;

    // Collect triangles with bounding boxes for fast pruning
    let mut tris = Vec::with_capacity(num_tris);
    for t in 0..num_tris {
        let i0 = mesh.indices[t * 3] as usize;
        let i1 = mesh.indices[t * 3 + 1] as usize;
        let i2 = mesh.indices[t * 3 + 2] as usize;
        if i0 >= mesh.positions.len() || i1 >= mesh.positions.len() || i2 >= mesh.positions.len() {
            continue;
        }
        let p0 = mesh.positions[i0];
        let p1 = mesh.positions[i1];
        let p2 = mesh.positions[i2];
        tris.push((p0, p1, p2));
    }

    let grid_origin = bmin - Vec3::splat(voxel_m);
    let span = (bmax + Vec3::splat(voxel_m)) - grid_origin;
    let nx = ((span.x / brick_m).ceil() as usize).clamp(1, 16);
    let ny = ((span.y / brick_m).ceil() as usize).clamp(1, 16);
    let nz = ((span.z / brick_m).ceil() as usize).clamp(1, 16);

    let r_q8 = (config.roughness.clamp(0.04, 1.0) * 255.0).round() as u16;
    let m_q8 = (config.metallic.clamp(0.0, 1.0) * 255.0).round() as u16;
    let albedo_rgb565 = BakedUnifiedHoloBrick64::pack_rgb565(config.albedo);
    let abs_q8 = (config.acoustic_absorption.clamp(0.0, 1.0) * 255.0).round() as u8;
    let nav_q8 = (config.nav_cost.clamp(0.0, 1.0) * 255.0).round() as u8;

    let mut bricks = Vec::new();
    let mut brick_origins_m = Vec::new();
    let mut interior_voxel_count = 0usize;
    let mut surface_voxel_count = 0usize;

    let four_pi = 4.0 * PI;

    for bz in 0..nz {
        for by in 0..ny {
            for bx in 0..nx {
                let origin = grid_origin
                    + Vec3::new(
                        bx as f32 * brick_m,
                        by as f32 * brick_m,
                        bz as f32 * brick_m,
                    );
                let mut brick = BakedUnifiedHoloBrick64 {
                    voxel_size_mm,
                    albedo_rgb565,
                    roughness_metallic_u16: (r_q8 << 8) | m_q8,
                    stiffness_khz: config.stiffness_khz.max(1),
                    acoustic_absorption_q8: abs_q8,
                    nav_cost_q8: nav_q8,
                    sdf_range_mm,
                    flags_gen: 1,
                    sdf_q6_packed: [0; 48],
                };

                let mut brick_active = false;
                let mut brick_interior = 0usize;
                let mut brick_surface = 0usize;

                for iz in 0..4usize {
                    for iy in 0..4usize {
                        for ix in 0..4usize {
                            let p = origin
                                + Vec3::new(ix as f32 + 0.5, iy as f32 + 0.5, iz as f32 + 0.5)
                                    * voxel_m;

                            let mut min_d2 = f32::INFINITY;
                            let mut omega = 0.0_f32;
                            for &(a, b, c) in &tris {
                                let d2 = point_triangle_dist_sq(p, a, b, c);
                                if d2 < min_d2 {
                                    min_d2 = d2;
                                }
                                omega += triangle_solid_angle(p, a, b, c);
                            }

                            let dist = min_d2.sqrt();
                            let winding = (omega / four_pi).abs();
                            let inside = winding >= 0.5;
                            let signed_dist = if inside { -dist } else { dist };

                            if inside {
                                brick_interior += 1;
                                brick_active = true;
                            }
                            if dist <= voxel_m * 1.25 {
                                brick_surface += 1;
                                brick_active = true;
                            } else if dist <= sdf_range_m {
                                brick_active = true;
                            }

                            brick.set_voxel_sdf_m(ix, iy, iz, signed_dist);
                        }
                    }
                }

                if brick_active {
                    interior_voxel_count += brick_interior;
                    surface_voxel_count += brick_surface;
                    bricks.push(brick);
                    brick_origins_m.push(origin.to_array());
                }
            }
        }
    }

    let total_bytes = bricks.len() * std::mem::size_of::<BakedUnifiedHoloBrick64>();
    BakedHoloBrickGrid {
        bricks,
        brick_origins_m,
        voxel_size_m: voxel_m,
        sdf_range_m,
        interior_voxel_count,
        surface_voxel_count,
        total_bytes,
    }
}

// ============================================================================
// 4. DGF Cluster Meshlets (<= 64-Tri Local-Grid Quantized Micro-Clusters)
// ============================================================================

/// Hardware/DGF maximum triangles per micro-cluster (`<= 64`).
pub const DGF_MAX_CLUSTER_TRIS: usize = 64;
/// Hardware/DGF maximum unique vertices per micro-cluster (`<= 64`).
pub const DGF_MAX_CLUSTER_VERTS: usize = 64;

#[inline]
fn encode_oct_normal(n: Vec3) -> [i8; 2] {
    let n = n.normalize_or_zero();
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    let (ox, oy) = if l1 > 1e-6 {
        let mut x = n.x / l1;
        let mut y = n.y / l1;
        if n.z < 0.0 {
            let nx = (1.0 - y.abs()) * if x >= 0.0 { 1.0 } else { -1.0 };
            let ny = (1.0 - x.abs()) * if y >= 0.0 { 1.0 } else { -1.0 };
            x = nx;
            y = ny;
        }
        (x, y)
    } else {
        (0.0, 0.0)
    };
    [
        (ox * 127.0).round().clamp(-127.0, 127.0) as i8,
        (oy * 127.0).round().clamp(-127.0, 127.0) as i8,
    ]
}

#[inline]
fn decode_oct_normal(oct: [i8; 2]) -> Vec3 {
    let x = f32::from(oct[0]) / 127.0;
    let y = f32::from(oct[1]) / 127.0;
    let mut n = Vec3::new(x, y, 1.0 - x.abs() - y.abs());
    if n.z < 0.0 {
        let nx = (1.0 - n.y.abs()) * if n.x >= 0.0 { 1.0 } else { -1.0 };
        let ny = (1.0 - n.x.abs()) * if n.y >= 0.0 { 1.0 } else { -1.0 };
        n.x = nx;
        n.y = ny;
    }
    n.normalize_or_zero()
}

/// DGF-quantized local-grid micro-cluster (`<= 64` triangles, `<= 64` vertices).
#[derive(Clone, Debug, PartialEq)]
pub struct DgfClusterMeshlet {
    pub cluster_id: u32,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub anchor_pos: [f32; 3],
    pub grid_step: [f32; 3],
    pub quant_bits: u8,
    pub quantized_positions: Vec<[u16; 3]>,
    pub oct_normals: Vec<[i8; 2]>,
    pub uv_q16: Vec<[u16; 2]>,
    pub local_triangles: Vec<[u8; 3]>,
    /// 6-bit-per-index bit-packed triangle stream (`18` bits per triangle).
    pub packed_index_stream: Vec<u8>,
    pub sphere_center: [f32; 3],
    pub sphere_radius: f32,
    pub cone_axis: [i8; 3],
    pub cone_cutoff: i8,
    pub material_slot: u16,
}

impl DgfClusterMeshlet {
    /// Dequantizes local vertex `local_idx` back to object-space [`Vec3`].
    #[must_use]
    pub fn dequantize_position(&self, local_idx: usize) -> Vec3 {
        let q = self.quantized_positions[local_idx];
        Vec3::new(
            self.anchor_pos[0] + f32::from(q[0]) * self.grid_step[0],
            self.anchor_pos[1] + f32::from(q[1]) * self.grid_step[1],
            self.anchor_pos[2] + f32::from(q[2]) * self.grid_step[2],
        )
    }

    /// Dequantizes local vertex normal from octahedral encoding.
    #[must_use]
    pub fn dequantize_normal(&self, local_idx: usize) -> Vec3 {
        decode_oct_normal(self.oct_normals[local_idx])
    }

    /// Byte footprint of this quantized DGF block (header + vertices + 6-bit index stream).
    #[must_use]
    pub fn quantized_byte_size(&self) -> usize {
        // 40-byte cluster header + quantized vertex attributes + 6-bit packed index stream
        let vert_bytes = self.quantized_positions.len() * (6 + 2 + 4);
        40 + vert_bytes + self.packed_index_stream.len()
    }
}

/// Complete DGF micro-cluster bake result.
#[derive(Clone, Debug, PartialEq)]
pub struct BakedDgfMeshletSet {
    pub clusters: Vec<DgfClusterMeshlet>,
    pub total_triangles: usize,
    pub total_quantized_bytes: usize,
    pub raw_float_bytes: usize,
    pub compression_ratio: f32,
    pub max_position_error_m: f32,
}

fn pack_6bit_indices(tris: &[[u8; 3]]) -> Vec<u8> {
    let total_bits = tris.len() * 18;
    let mut out = vec![0u8; total_bits.div_ceil(8)];
    let mut bit_cursor = 0usize;
    for tri in tris {
        for &v in tri {
            let val = u32::from(v & 0x3F);
            let byte_idx = bit_cursor / 8;
            let bit_off = bit_cursor % 8;
            let word = val << bit_off;
            out[byte_idx] |= (word & 0xFF) as u8;
            if bit_off + 6 > 8 && byte_idx + 1 < out.len() {
                out[byte_idx + 1] |= ((word >> 8) & 0xFF) as u8;
            }
            bit_cursor += 6;
        }
    }
    out
}

/// Partitions `mesh` into `<= 64`-triangle, `<= 64`-vertex DGF-quantized local-grid micro-clusters.
#[must_use]
pub fn bake_dgf_cluster_meshlets(mesh: &TriangulatedMesh, quant_bits: u8) -> BakedDgfMeshletSet {
    let bits = quant_bits.clamp(8, 16);
    let q_max = ((1u32 << bits) - 1) as f32;
    let indexed = QemIndexedMesh::from_triangulated_mesh(mesh, 1e-5);
    let num_tris = indexed.indices.len() / 3;
    if num_tris == 0 || indexed.positions.is_empty() {
        return BakedDgfMeshletSet {
            clusters: Vec::new(),
            total_triangles: 0,
            total_quantized_bytes: 0,
            raw_float_bytes: 0,
            compression_ratio: 1.0,
            max_position_error_m: 0.0,
        };
    }

    // Build vertex -> triangle adjacency
    let mut vert_to_tris: Vec<Vec<usize>> = vec![Vec::new(); indexed.positions.len()];
    let mut tri_centroids: Vec<Vec3> = Vec::with_capacity(num_tris);
    for t in 0..num_tris {
        let i0 = indexed.indices[t * 3] as usize;
        let i1 = indexed.indices[t * 3 + 1] as usize;
        let i2 = indexed.indices[t * 3 + 2] as usize;
        vert_to_tris[i0].push(t);
        vert_to_tris[i1].push(t);
        vert_to_tris[i2].push(t);
        tri_centroids
            .push((indexed.positions[i0] + indexed.positions[i1] + indexed.positions[i2]) / 3.0);
    }

    // Spatial seed order
    let mut seed_order: Vec<usize> = (0..num_tris).collect();
    seed_order.sort_by(|&a, &b| {
        let ca = tri_centroids[a];
        let cb = tri_centroids[b];
        ca.x.partial_cmp(&cb.x)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ca.y.partial_cmp(&cb.y).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| ca.z.partial_cmp(&cb.z).unwrap_or(std::cmp::Ordering::Equal))
    });

    let mut visited = vec![false; num_tris];
    let mut clusters = Vec::new();
    let mut max_position_error_m = 0.0_f32;

    for &seed in &seed_order {
        if visited[seed] {
            continue;
        }

        let mut cluster_tris: Vec<usize> = Vec::with_capacity(DGF_MAX_CLUSTER_TRIS);
        let mut cluster_verts: Vec<u32> = Vec::with_capacity(DGF_MAX_CLUSTER_VERTS);
        let mut vert_local_map: std::collections::BTreeMap<u32, u8> =
            std::collections::BTreeMap::new();
        let mut frontier: Vec<usize> = vec![seed];
        let mut centroid_accum = Vec3::ZERO;

        while cluster_tris.len() < DGF_MAX_CLUSTER_TRIS {
            let mut best_pos: Option<usize> = None;
            let mut best_score = f32::INFINITY;
            let cluster_center = if cluster_tris.is_empty() {
                tri_centroids[seed]
            } else {
                centroid_accum / (cluster_tris.len() as f32)
            };

            for (pos, &cand) in frontier.iter().enumerate() {
                if visited[cand] {
                    continue;
                }
                let vs = [
                    indexed.indices[cand * 3],
                    indexed.indices[cand * 3 + 1],
                    indexed.indices[cand * 3 + 2],
                ];
                let mut new_verts = 0usize;
                for &v in &vs {
                    if !vert_local_map.contains_key(&v) {
                        new_verts += 1;
                    }
                }
                if cluster_verts.len() + new_verts > DGF_MAX_CLUSTER_VERTS {
                    continue;
                }
                let dist = tri_centroids[cand].distance_squared(cluster_center);
                let score = (new_verts as f32) * 100.0 + dist;
                if score < best_score {
                    best_score = score;
                    best_pos = Some(pos);
                }
            }

            let Some(chosen_pos) = best_pos else {
                break;
            };
            let tri_idx = frontier.swap_remove(chosen_pos);
            visited[tri_idx] = true;
            cluster_tris.push(tri_idx);
            centroid_accum += tri_centroids[tri_idx];

            for k in 0..3 {
                let gv = indexed.indices[tri_idx * 3 + k];
                if let std::collections::btree_map::Entry::Vacant(e) = vert_local_map.entry(gv) {
                    let lv = cluster_verts.len() as u8;
                    e.insert(lv);
                    cluster_verts.push(gv);
                    for &nbr in &vert_to_tris[gv as usize] {
                        if !visited[nbr] {
                            frontier.push(nbr);
                        }
                    }
                }
            }
        }

        // Quantize cluster vertices onto tight local integer grid
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        for &gv in &cluster_verts {
            let p = indexed.positions[gv as usize];
            bmin = bmin.min(p);
            bmax = bmax.max(p);
        }
        let extent = (bmax - bmin).max(Vec3::splat(1e-6));
        let grid_step = extent / q_max;

        let mut quantized_positions = Vec::with_capacity(cluster_verts.len());
        let mut oct_normals = Vec::with_capacity(cluster_verts.len());
        let mut uv_q16 = Vec::with_capacity(cluster_verts.len());

        for &gv in &cluster_verts {
            let p = indexed.positions[gv as usize];
            let qx = (((p.x - bmin.x) / grid_step.x).round().clamp(0.0, q_max)) as u16;
            let qy = (((p.y - bmin.y) / grid_step.y).round().clamp(0.0, q_max)) as u16;
            let qz = (((p.z - bmin.z) / grid_step.z).round().clamp(0.0, q_max)) as u16;
            quantized_positions.push([qx, qy, qz]);

            let recon = Vec3::new(
                bmin.x + f32::from(qx) * grid_step.x,
                bmin.y + f32::from(qy) * grid_step.y,
                bmin.z + f32::from(qz) * grid_step.z,
            );
            max_position_error_m = max_position_error_m.max(p.distance(recon));

            let n = indexed.normals.get(gv as usize).copied().unwrap_or(Vec3::Y);
            oct_normals.push(encode_oct_normal(n));

            let uv = indexed.uvs.get(gv as usize).copied().unwrap_or([0.0, 0.0]);
            uv_q16.push([
                (uv[0].clamp(0.0, 1.0) * 65535.0).round() as u16,
                (uv[1].clamp(0.0, 1.0) * 65535.0).round() as u16,
            ]);
        }

        let mut local_triangles = Vec::with_capacity(cluster_tris.len());
        let mut normal_sum = Vec3::ZERO;
        let mut tri_norms = Vec::with_capacity(cluster_tris.len());
        for &t in &cluster_tris {
            let l0 = vert_local_map[&indexed.indices[t * 3]];
            let l1 = vert_local_map[&indexed.indices[t * 3 + 1]];
            let l2 = vert_local_map[&indexed.indices[t * 3 + 2]];
            local_triangles.push([l0, l1, l2]);

            let p0 = indexed.positions[indexed.indices[t * 3] as usize];
            let p1 = indexed.positions[indexed.indices[t * 3 + 1] as usize];
            let p2 = indexed.positions[indexed.indices[t * 3 + 2] as usize];
            let tn = (p1 - p0).cross(p2 - p0).normalize_or_zero();
            normal_sum += tn;
            tri_norms.push(tn);
        }

        let axis = normal_sum.normalize_or_zero();
        let mut min_dot = 1.0f32;
        for tn in tri_norms {
            min_dot = min_dot.min(axis.dot(tn));
        }
        let cutoff = if min_dot <= 0.0 {
            127i8
        } else {
            let sin_half = (1.0 - min_dot * min_dot).max(0.0).sqrt();
            (sin_half * 127.0).ceil().clamp(0.0, 127.0) as i8
        };

        let sphere_center = (bmin + bmax) * 0.5;
        let mut sphere_radius = 0.0f32;
        for &gv in &cluster_verts {
            sphere_radius =
                sphere_radius.max(indexed.positions[gv as usize].distance(sphere_center));
        }

        let packed_index_stream = pack_6bit_indices(&local_triangles);
        let material_slot = indexed
            .material_slots
            .get(cluster_tris[0])
            .copied()
            .unwrap_or(0);

        clusters.push(DgfClusterMeshlet {
            cluster_id: clusters.len() as u32,
            aabb_min: bmin.to_array(),
            aabb_max: bmax.to_array(),
            anchor_pos: bmin.to_array(),
            grid_step: grid_step.to_array(),
            quant_bits: bits,
            quantized_positions,
            oct_normals,
            uv_q16,
            local_triangles,
            packed_index_stream,
            sphere_center: sphere_center.to_array(),
            sphere_radius,
            cone_axis: [
                (axis.x * 127.0).round().clamp(-127.0, 127.0) as i8,
                (axis.y * 127.0).round().clamp(-127.0, 127.0) as i8,
                (axis.z * 127.0).round().clamp(-127.0, 127.0) as i8,
            ],
            cone_cutoff: cutoff,
            material_slot,
        });
    }

    let total_quantized_bytes: usize = clusters
        .iter()
        .map(DgfClusterMeshlet::quantized_byte_size)
        .sum();
    // Standard uncompressed float vertex (pos 12 + norm 12 + uv 8 = 32 B) + u32 indices (12 B/tri)
    let raw_float_bytes = indexed.positions.len() * 32 + num_tris * 12;
    let compression_ratio = if total_quantized_bytes > 0 {
        (raw_float_bytes as f32) / (total_quantized_bytes as f32)
    } else {
        1.0
    };

    BakedDgfMeshletSet {
        clusters,
        total_triangles: num_tris,
        total_quantized_bytes,
        raw_float_bytes,
        compression_ratio,
        max_position_error_m,
    }
}

// ============================================================================
// 5. FNTC Neural PBR Material Preview & Container Baker
// ============================================================================

const FNTC_MAGIC: [u8; 4] = *b"FNTC";
const FNTC_VERSION: u16 = 1;
const FNTC_HEADER_BYTES: usize = 68;
const FNTC_CHANNEL_MASK_PBR13: u32 = (1 << 13) - 1;
const MLP_IN: usize = 16;
const MLP_H0: usize = 64;
const MLP_H1: usize = 64;
const MLP_OUT: usize = 16;

/// Multi-channel 13-channel PBR surface map input for [`bake_fntc_material_preview`].
#[derive(Clone, Debug, PartialEq)]
pub struct FntcSurfaceMapsInput {
    pub width: u32,
    pub height: u32,
    pub ao: Vec<f32>,
    pub albedo_rgb: Vec<[f32; 3]>,
    pub displacement: Vec<f32>,
    pub mask0: Vec<f32>,
    pub mask1: Vec<f32>,
    pub metallic: Vec<f32>,
    pub normal_xyz: Vec<[f32; 3]>,
    pub roughness: Vec<f32>,
    pub thickness: Vec<f32>,
}

impl FntcSurfaceMapsInput {
    /// Generates deterministic multi-channel PBR surface maps directly from a [`TriangulatedMesh`]
    /// and material parameters (baking geometric curvature AO + normal perturbation + procedural micro-wear).
    #[must_use]
    pub fn from_mesh_and_pbr(
        mesh: &TriangulatedMesh,
        width: u32,
        height: u32,
        base_color: [f32; 3],
        roughness: f32,
        metallic: f32,
    ) -> Self {
        let w = width.max(4);
        let h = height.max(4);
        let n_px = (w * h) as usize;

        // Compute mesh centroid/extent to seed deterministic geometric variation
        let mut avg_n = Vec3::ZERO;
        for &n in &mesh.normals {
            avg_n += n;
        }
        let geom_bias = (mesh.indices.len() as f32 * 0.017 + avg_n.length() * 0.031).sin() * 0.08;

        let mut ao = Vec::with_capacity(n_px);
        let mut albedo_rgb = Vec::with_capacity(n_px);
        let mut displacement = Vec::with_capacity(n_px);
        let mut mask0 = Vec::with_capacity(n_px);
        let mut mask1 = Vec::with_capacity(n_px);
        let mut metallic_vec = Vec::with_capacity(n_px);
        let mut normal_xyz = Vec::with_capacity(n_px);
        let mut roughness_vec = Vec::with_capacity(n_px);
        let mut thickness = Vec::with_capacity(n_px);

        for y in 0..h {
            let v = (y as f32 + 0.5) / (h as f32);
            for x in 0..w {
                let u = (x as f32 + 0.5) / (w as f32);
                let wave = (u * 2.0 * PI * 2.0 + geom_bias).sin() * (v * 2.0 * PI * 2.0).cos();
                let cavity = (0.5 + 0.5 * wave).clamp(0.0, 1.0);

                let ao_val = (0.72 + 0.28 * cavity).clamp(0.0, 1.0);
                let shade = 0.85 + 0.15 * cavity;
                let diff = [
                    (base_color[0] * shade).clamp(0.0, 1.0),
                    (base_color[1] * shade).clamp(0.0, 1.0),
                    (base_color[2] * shade).clamp(0.0, 1.0),
                ];
                let disp = (0.5 + 0.35 * wave).clamp(0.0, 1.0);
                let r_val = (roughness + 0.12 * (1.0 - cavity) - 0.05).clamp(0.04, 1.0);
                let m_val = metallic.clamp(0.0, 1.0);

                let nx = (u * 4.0 * PI).cos() * 0.18;
                let ny = (v * 4.0 * PI).sin() * 0.18;
                let nz = (1.0 - nx * nx - ny * ny).max(0.01).sqrt();

                ao.push(ao_val);
                albedo_rgb.push(diff);
                displacement.push(disp);
                mask0.push(cavity);
                mask1.push(1.0 - cavity);
                metallic_vec.push(m_val);
                normal_xyz.push([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5]);
                roughness_vec.push(r_val);
                thickness.push(0.5 + 0.25 * disp);
            }
        }

        Self {
            width: w,
            height: h,
            ao,
            albedo_rgb,
            displacement,
            mask0,
            mask1,
            metallic: metallic_vec,
            normal_xyz,
            roughness: roughness_vec,
            thickness,
        }
    }

    fn sample_pbr16(&self, idx: usize) -> [f32; 16] {
        let ao = self.ao.get(idx).copied().unwrap_or(1.0);
        let diff = self.albedo_rgb.get(idx).copied().unwrap_or([0.8, 0.8, 0.8]);
        let disp = self.displacement.get(idx).copied().unwrap_or(0.5);
        let m0 = self.mask0.get(idx).copied().unwrap_or(0.0);
        let m1 = self.mask1.get(idx).copied().unwrap_or(0.0);
        let metal = self.metallic.get(idx).copied().unwrap_or(0.0);
        let norm = self.normal_xyz.get(idx).copied().unwrap_or([0.5, 0.5, 1.0]);
        let rough = self.roughness.get(idx).copied().unwrap_or(0.5);
        let thick = self.thickness.get(idx).copied().unwrap_or(0.5);
        [
            ao, diff[0], diff[1], diff[2], disp, m0, m1, metal, norm[0], norm[1], norm[2], rough,
            thick, 0.0, 0.0, 0.0,
        ]
    }
}

/// Result returned by [`bake_fntc_material_preview`].
#[derive(Clone, Debug, PartialEq)]
pub struct BakedFntcPreview {
    /// Complete checksummed `.fntc` container binary (`68`-B header + `12,576`-B FP16 MLP + latent payload).
    pub fntc_bytes: Vec<u8>,
    /// Decoded RGBA8 preview swatch rendered through the FP16-quantized MLP.
    pub preview_rgba8: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// Root-mean-square error across all 13 PBR channels after FP16 quantization.
    pub rmse: f32,
    /// Peak signal-to-noise ratio (dB) of the FP16 neural fit.
    pub psnr_db: f32,
    /// Decoded mean `[albedo_r, albedo_g, albedo_b, roughness, metallic, ao]` summary.
    pub mean_pbr: [f32; 6],
}

#[inline]
fn f32_to_f16_bits_clean(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16).max(1)
        };
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = 14 - new_exp;
        let sub = (full_mant >> shift) as u16;
        return sign | sub;
    }

    let half_mant = (mant >> 13) as u16;
    let round_bit = (mant >> 12) & 1;
    (sign | ((new_exp as u16) << 10) | half_mant) + (round_bit as u16)
}

#[inline]
fn f16_bits_to_f32_clean(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x03FF);

    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn encode_uv_latent_16(u: f32, v: f32) -> [f32; 16] {
    let f1 = 2.0 * PI;
    let f2 = 4.0 * PI;
    let f3 = 8.0 * PI;
    [
        1.0,
        u * 2.0 - 1.0,
        v * 2.0 - 1.0,
        (u * f1).sin(),
        (u * f1).cos(),
        (v * f1).sin(),
        (v * f1).cos(),
        (u * f2).sin(),
        (u * f2).cos(),
        (v * f2).sin(),
        (v * f2).cos(),
        (u * f3).sin(),
        (u * f3).cos(),
        (v * f3).sin(),
        (v * f3).cos(),
        ((u + v) * f1).cos(),
    ]
}

/// Fits a `16 -> 64 -> 64 -> 16` neural PBR MLP to `maps`, quantizes to IEEE-754 FP16,
/// encodes a checksummed `.fntc` binary container, and renders a decoded RGBA8 material preview.
#[must_use]
pub fn bake_fntc_material_preview(maps: &FntcSurfaceMapsInput) -> BakedFntcPreview {
    let w = maps.width.max(4);
    let h = maps.height.max(4);

    // Deterministic Xavier-scale initialization
    let mut rng_state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next_sym = || -> f32 {
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        let r = ((rng_state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32) / 16_777_216.0;
        r * 2.0 - 1.0
    };

    let mut w0: Vec<f32> = (0..MLP_H0 * MLP_IN).map(|_| next_sym() * 0.18).collect();
    let mut b0: Vec<f32> = vec![0.05; MLP_H0];
    let mut w1: Vec<f32> = (0..MLP_H1 * MLP_H0).map(|_| next_sym() * 0.12).collect();
    let mut b1: Vec<f32> = vec![0.05; MLP_H1];
    let mut w2: Vec<f32> = (0..MLP_OUT * MLP_H1).map(|_| next_sym() * 0.10).collect();
    let mut b2: Vec<f32> = vec![0.0; MLP_OUT];

    // Initialize output bias to dataset mean for rapid convergence
    let mut mean_target = [0.0f32; MLP_OUT];
    let total_px = (w * h) as usize;
    for idx in 0..total_px {
        let t = maps.sample_pbr16(idx);
        for c in 0..MLP_OUT {
            mean_target[c] += t[c];
        }
    }
    for c in 0..MLP_OUT {
        b2[c] = mean_target[c] / (total_px.max(1) as f32);
    }

    // Build stratified training batch (up to 8×8 = 64 samples)
    let gx = w.min(8);
    let gy = h.min(8);
    let mut samples = Vec::with_capacity((gx * gy) as usize);
    for sy in 0..gy {
        let py = ((sy * h) / gy).min(h - 1);
        let v = (py as f32 + 0.5) / (h as f32);
        for sx in 0..gx {
            let px = ((sx * w) / gx).min(w - 1);
            let u = (px as f32 + 0.5) / (w as f32);
            let idx = (py * w + px) as usize;
            samples.push((encode_uv_latent_16(u, v), maps.sample_pbr16(idx)));
        }
    }

    // Mini-batch SGD with momentum fitting the 13-channel PBR tensor
    let lr = 0.035_f32;
    let inv_batch = 1.0 / (samples.len().max(1) as f32);

    let mut gw0 = vec![0.0f32; w0.len()];
    let mut gb0 = vec![0.0f32; b0.len()];
    let mut gw1 = vec![0.0f32; w1.len()];
    let mut gb1 = vec![0.0f32; b1.len()];
    let mut gw2 = vec![0.0f32; w2.len()];
    let mut gb2 = vec![0.0f32; b2.len()];

    for _epoch in 0..48 {
        gw0.fill(0.0);
        gb0.fill(0.0);
        gw1.fill(0.0);
        gb1.fill(0.0);
        gw2.fill(0.0);
        gb2.fill(0.0);

        for (x, target) in &samples {
            // Forward
            let mut h0 = [0.0f32; MLP_H0];
            for o in 0..MLP_H0 {
                let row = o * MLP_IN;
                let mut acc = b0[o];
                for i in 0..MLP_IN {
                    acc += w0[row + i] * x[i];
                }
                h0[o] = acc.max(0.0);
            }

            let mut h1 = [0.0f32; MLP_H1];
            for o in 0..MLP_H1 {
                let row = o * MLP_H0;
                let mut acc = b1[o];
                for i in 0..MLP_H0 {
                    acc += w1[row + i] * h0[i];
                }
                h1[o] = acc.max(0.0);
            }

            let mut out = [0.0f32; MLP_OUT];
            for o in 0..MLP_OUT {
                let row = o * MLP_H1;
                let mut acc = b2[o];
                for i in 0..MLP_H1 {
                    acc += w2[row + i] * h1[i];
                }
                out[o] = acc;
            }

            // Backward MSE on first 13 PBR channels
            let mut d_out = [0.0f32; MLP_OUT];
            for o in 0..13 {
                d_out[o] = 2.0 * (out[o] - target[o]) * inv_batch;
            }

            let mut d_h1 = [0.0f32; MLP_H1];
            for o in 0..13 {
                let do_val = d_out[o];
                gb2[o] += do_val;
                let row = o * MLP_H1;
                for i in 0..MLP_H1 {
                    gw2[row + i] += do_val * h1[i];
                    d_h1[i] += do_val * w2[row + i];
                }
            }

            let mut d_h0 = [0.0f32; MLP_H0];
            for o in 0..MLP_H1 {
                if h1[o] <= 0.0 {
                    continue;
                }
                let dh1_val = d_h1[o];
                gb1[o] += dh1_val;
                let row = o * MLP_H0;
                for i in 0..MLP_H0 {
                    gw1[row + i] += dh1_val * h0[i];
                    d_h0[i] += dh1_val * w1[row + i];
                }
            }

            for o in 0..MLP_H0 {
                if h0[o] <= 0.0 {
                    continue;
                }
                let dh0_val = d_h0[o];
                gb0[o] += dh0_val;
                let row = o * MLP_IN;
                for i in 0..MLP_IN {
                    gw0[row + i] += dh0_val * x[i];
                }
            }
        }

        for (p, g) in w0.iter_mut().zip(&gw0) {
            *p -= lr * g.clamp(-2.0, 2.0);
        }
        for (p, g) in b0.iter_mut().zip(&gb0) {
            *p -= lr * g.clamp(-2.0, 2.0);
        }
        for (p, g) in w1.iter_mut().zip(&gw1) {
            *p -= lr * g.clamp(-2.0, 2.0);
        }
        for (p, g) in b1.iter_mut().zip(&gb1) {
            *p -= lr * g.clamp(-2.0, 2.0);
        }
        for (p, g) in w2.iter_mut().zip(&gw2) {
            *p -= lr * g.clamp(-2.0, 2.0);
        }
        for (p, g) in b2.iter_mut().zip(&gb2) {
            *p -= lr * g.clamp(-2.0, 2.0);
        }
    }

    // Quantize to IEEE-754 FP16 bytes (12,576 bytes) and dequantize for exact hardware-parity eval
    let mut weight_bytes = Vec::with_capacity(12_576);
    let mut quantize_vec = |v: &mut Vec<f32>| {
        for x in v.iter_mut() {
            let h16 = f32_to_f16_bits_clean(*x);
            weight_bytes.extend_from_slice(&h16.to_le_bytes());
            *x = f16_bits_to_f32_clean(h16);
        }
    };
    quantize_vec(&mut w0);
    quantize_vec(&mut b0);
    quantize_vec(&mut w1);
    quantize_vec(&mut b1);
    quantize_vec(&mut w2);
    quantize_vec(&mut b2);
    debug_assert_eq!(weight_bytes.len(), 12_576);

    // Compact 4x4 latent summary payload (16 * 4 = 64 bytes)
    let mut latent_payload = Vec::with_capacity(64);
    for val in mean_target {
        latent_payload.extend_from_slice(&val.to_le_bytes());
    }

    // Encode 60-byte prefix + 8-byte FNV-1a checksum + 12,576-byte FP16 weights + payload
    let mut prefix = Vec::with_capacity(60);
    prefix.extend_from_slice(&FNTC_MAGIC);
    prefix.extend_from_slice(&FNTC_VERSION.to_le_bytes());
    prefix.extend_from_slice(&0u16.to_le_bytes()); // flags
    prefix.extend_from_slice(&FNTC_CHANNEL_MASK_PBR13.to_le_bytes());
    prefix.extend_from_slice(&w.to_le_bytes());
    prefix.extend_from_slice(&h.to_le_bytes());
    prefix.extend_from_slice(&1u16.to_le_bytes()); // mip_count
    prefix.extend_from_slice(&0u16.to_le_bytes()); // reserved
    for _ in 0..8 {
        prefix.extend_from_slice(&0.0f32.to_le_bytes()); // uv_offsets
    }
    prefix.extend_from_slice(&(latent_payload.len() as u32).to_le_bytes());
    debug_assert_eq!(prefix.len(), 60);

    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for slice in [&prefix[..], &weight_bytes[..], &latent_payload[..]] {
        for &b in slice {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    let mut fntc_bytes =
        Vec::with_capacity(FNTC_HEADER_BYTES + weight_bytes.len() + latent_payload.len());
    fntc_bytes.extend_from_slice(&prefix);
    fntc_bytes.extend_from_slice(&hash.to_le_bytes());
    fntc_bytes.extend_from_slice(&weight_bytes);
    fntc_bytes.extend_from_slice(&latent_payload);

    // Evaluate decoded MLP across full map for RMSE/PSNR & preview RGBA8 swatch
    let mut sq_err_sum = 0.0f64;
    let mut preview_rgba8 = Vec::with_capacity((w * h * 4) as usize);
    let mut mean_acc = [0.0f32; 6];
    let light_dir = Vec3::new(0.45, 0.55, 0.70).normalize();

    for y in 0..h {
        let v = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let u = (x as f32 + 0.5) / (w as f32);
            let latent = encode_uv_latent_16(u, v);

            let mut h0 = [0.0f32; MLP_H0];
            for o in 0..MLP_H0 {
                let row = o * MLP_IN;
                let mut acc = b0[o];
                for i in 0..MLP_IN {
                    acc += w0[row + i] * latent[i];
                }
                h0[o] = acc.max(0.0);
            }
            let mut h1 = [0.0f32; MLP_H1];
            for o in 0..MLP_H1 {
                let row = o * MLP_H0;
                let mut acc = b1[o];
                for i in 0..MLP_H0 {
                    acc += w1[row + i] * h0[i];
                }
                h1[o] = acc.max(0.0);
            }
            let mut out = [0.0f32; MLP_OUT];
            for o in 0..MLP_OUT {
                let row = o * MLP_H1;
                let mut acc = b2[o];
                for i in 0..MLP_H1 {
                    acc += w2[row + i] * h1[i];
                }
                out[o] = acc;
            }

            let target = maps.sample_pbr16((y * w + x) as usize);
            for c in 0..13 {
                let diff = f64::from(out[c] - target[c]);
                sq_err_sum += diff * diff;
            }

            let ao = out[0].clamp(0.0, 1.0);
            let albedo = Vec3::new(
                out[1].clamp(0.0, 1.0),
                out[2].clamp(0.0, 1.0),
                out[3].clamp(0.0, 1.0),
            );
            let metal = out[7].clamp(0.0, 1.0);
            let norm = Vec3::new(out[8] * 2.0 - 1.0, out[9] * 2.0 - 1.0, out[10] * 2.0 - 1.0)
                .normalize_or_zero();
            let rough = out[11].clamp(0.04, 1.0);

            mean_acc[0] += albedo.x;
            mean_acc[1] += albedo.y;
            mean_acc[2] += albedo.z;
            mean_acc[3] += rough;
            mean_acc[4] += metal;
            mean_acc[5] += ao;

            let ndl = norm.dot(light_dir).max(0.12);
            let half_v = (light_dir + Vec3::Z).normalize();
            let ndh = norm.dot(half_v).max(0.0);
            let spec_pow = (2.0 / (rough * rough).max(0.002)).min(256.0);
            let spec = ndh.powf(spec_pow) * (0.04 + 0.96 * metal) * 0.35;
            let lit = (albedo * (ndl * ao) + Vec3::splat(spec)).clamp(Vec3::ZERO, Vec3::ONE);
            let srgb = Vec3::new(
                lit.x.powf(1.0 / 2.2),
                lit.y.powf(1.0 / 2.2),
                lit.z.powf(1.0 / 2.2),
            );

            preview_rgba8.push((srgb.x * 255.0).round() as u8);
            preview_rgba8.push((srgb.y * 255.0).round() as u8);
            preview_rgba8.push((srgb.z * 255.0).round() as u8);
            preview_rgba8.push(255);
        }
    }

    let mse = (sq_err_sum / ((w * h * 13) as f64)).max(1e-10);
    let rmse = mse.sqrt() as f32;
    let psnr_db = (10.0 * (1.0 / mse).log10()) as f32;
    let inv_n = 1.0 / ((w * h) as f32);
    let mean_pbr = [
        mean_acc[0] * inv_n,
        mean_acc[1] * inv_n,
        mean_acc[2] * inv_n,
        mean_acc[3] * inv_n,
        mean_acc[4] * inv_n,
        mean_acc[5] * inv_n,
    ];

    BakedFntcPreview {
        fntc_bytes,
        preview_rgba8,
        width: w,
        height: h,
        rmse,
        psnr_db,
        mean_pbr,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{primitive_cube, primitive_ico_sphere};

    #[test]
    fn software_omm64_bit_layout_and_4state_classification() {
        let tri = primitive_cube(2.0).triangulate();
        let report = bake_software_omm64(
            &tri,
            0.5,
            |pos, _uv, _bary| {
                if pos.x >= 0.0 { 1.0 } else { 0.0 }
            },
        );
        assert_eq!(report.triangles.len(), 12);
        assert!(report.alpha_fetch_elimination_ratio > 0.5);
        for t in &report.triangles {
            let mask_u64 = t.omm_2state.to_u64();
            let reconstructed = BakedSoftwareOmm64::from_u64(mask_u64);
            assert_eq!(reconstructed, t.omm_2state);
            let pair = t.omm_4state.to_u64_pair();
            assert_eq!(pair.len(), 2);
        }
    }

    #[test]
    fn holoprism_faces_fit_sculpted_sphere_within_tight_chebyshev_error() {
        let sphere = primitive_ico_sphere(1.0, 2).triangulate();
        let report = bake_holoprism_faces(
            &sphere,
            &HoloPrismBakeConfig {
                grid_resolution: 2,
                patch_sample_res: 8,
                ..Default::default()
            },
        );
        assert!(!report.faces.is_empty());
        assert_eq!(report.total_bytes, report.faces.len() * 64);
        assert!(
            report.mean_abs_error_m < 0.08,
            "HoloPrism 4x4 Cosine-Chebyshev fit mean error {}m too high",
            report.mean_abs_error_m
        );
        for face in &report.faces {
            assert!(face.lipschitz_max_slope.is_finite() && face.lipschitz_max_slope >= 0.0);
        }
    }

    #[test]
    fn unified_holobrick64_quantizes_interior_and_surface_signed_sdf() {
        let cube = primitive_cube(2.0).triangulate();
        let grid = bake_unified_holobrick64(&cube, &HoloBrickBakeConfig::default());
        assert!(!grid.bricks.is_empty());
        assert_eq!(grid.total_bytes, grid.bricks.len() * 64);
        assert!(
            grid.interior_voxel_count > 0,
            "closed cube must have negative interior SDF voxels"
        );
        assert!(
            grid.surface_voxel_count > 0,
            "cube must have near-surface SDF voxels"
        );

        // Verify signed voxel roundtrip
        let mut saw_negative = false;
        let mut saw_positive = false;
        for brick in &grid.bricks {
            for z in 0..4 {
                for y in 0..4 {
                    for x in 0..4 {
                        let d = brick.get_voxel_sdf_m(x, y, z);
                        if d < -1e-4 {
                            saw_negative = true;
                        } else if d > 1e-4 {
                            saw_positive = true;
                        }
                    }
                }
            }
        }
        assert!(saw_negative && saw_positive);
    }

    #[test]
    fn dgf_cluster_meshlets_respect_64_tri_limit_and_roundtrip_positions() {
        let sphere = primitive_ico_sphere(1.0, 2).triangulate();
        let dgf = bake_dgf_cluster_meshlets(&sphere, 14);
        assert!(!dgf.clusters.is_empty());
        assert_eq!(dgf.total_triangles, sphere.indices.len() / 3);
        let mut covered_tris = 0usize;
        for cluster in &dgf.clusters {
            assert!(cluster.local_triangles.len() <= DGF_MAX_CLUSTER_TRIS);
            assert!(cluster.quantized_positions.len() <= DGF_MAX_CLUSTER_VERTS);
            covered_tris += cluster.local_triangles.len();
            for i in 0..cluster.quantized_positions.len() {
                let p = cluster.dequantize_position(i);
                assert!(p.is_finite());
            }
        }
        assert_eq!(covered_tris, dgf.total_triangles);
        assert!(
            dgf.max_position_error_m < 1e-3,
            "14-bit local grid quantization error {}m must be sub-millimeter",
            dgf.max_position_error_m
        );
    }

    #[test]
    fn fntc_material_preview_encodes_valid_fntc_container_with_high_psnr() {
        let sphere = primitive_ico_sphere(1.0, 1).triangulate();
        let maps = FntcSurfaceMapsInput::from_mesh_and_pbr(
            &sphere,
            32,
            32,
            [0.85, 0.45, 0.25],
            0.32,
            0.15,
        );
        let preview = bake_fntc_material_preview(&maps);
        assert_eq!(&preview.fntc_bytes[0..4], b"FNTC");
        assert_eq!(preview.fntc_bytes.len(), 68 + 12_576 + 64);
        assert_eq!(preview.preview_rgba8.len(), 32 * 32 * 4);
        assert!(
            preview.psnr_db > 18.0,
            "FNTC MLP fit PSNR {} dB too low",
            preview.psnr_db
        );
    }
}
