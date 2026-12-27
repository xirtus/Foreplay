// SPDX-License-Identifier: MPL-2.0
//! Software Opacity Micromaps (`SoftwareOmm64` & `SoftwareOmm4State`) for Flora leaf cards.
//!
//! Bakes `64`-micro-triangle (`8×8` barycentric subdivision) opacity bitmasks directly from
//! procedural [`LeafShape`] SDFs or RGBA alpha textures at species/asset bake time, matching
//! `foreplay-render`'s `SoftwareOmm64` (`8 B`) and `SoftwareOmm4State` (`16 B`) bit-for-bit.
//!
//! Enables Rays House CWBVH8/ray-query AnyHit and fragment shaders to early-reject transparent
//! micro-triangles and early-accept interior opaque micro-triangles without texture/SDF fetches.

use crate::species::LeafShape;
use bytemuck::{Pod, Zeroable};
use std::f32::consts::PI;

/// Number of micro-triangles per `SoftwareOmm64` / `SoftwareOmm4State` triangle (`8×8` barycentric grid).
pub const SOFTWARE_OMM_MICROTRIS: usize = 64;

/// 2-state `Software-OMM` opacity micromap bitmask (`8` bytes = `64` micro-triangles).
///
/// Bit `i` (`0..64`): `1` = opaque (accept / skip alpha test), `0` = transparent (early reject).
/// Layout matches `foreplay_render::arbor_nanite_gpu::SoftwareOmm64` bit-for-bit.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct SoftwareOmm64 {
    /// `[lo_bits_0_31, hi_bits_32_63]` stored as `[u32; 2]` for universal WGSL compatibility.
    pub words: [u32; 2],
}

impl Default for SoftwareOmm64 {
    fn default() -> Self {
        Self::all_opaque()
    }
}

impl SoftwareOmm64 {
    /// All 64 micro-triangles marked opaque (`u64::MAX`).
    #[inline]
    #[must_use]
    pub const fn all_opaque() -> Self {
        Self {
            words: [u32::MAX, u32::MAX],
        }
    }

    /// All 64 micro-triangles marked transparent (`0`).
    #[inline]
    #[must_use]
    pub const fn all_transparent() -> Self {
        Self { words: [0, 0] }
    }

    /// Construct from a little-endian `u64` bitmask.
    #[inline]
    #[must_use]
    pub const fn from_u64(mask: u64) -> Self {
        Self {
            words: [mask as u32, (mask >> 32) as u32],
        }
    }

    /// Convert to a `u64` bitmask.
    #[inline]
    #[must_use]
    pub const fn to_u64(self) -> u64 {
        (self.words[0] as u64) | ((self.words[1] as u64) << 32)
    }

    /// Returns `true` if micro-triangle `micro_idx` (`0..64`) is marked opaque.
    #[inline]
    #[must_use]
    pub const fn is_opaque(self, micro_idx: u32) -> bool {
        if micro_idx >= 64 {
            return false;
        }
        let w = self.words[(micro_idx >> 5) as usize];
        ((w >> (micro_idx & 31)) & 1) != 0
    }

    /// Set the opacity bit for micro-triangle `micro_idx` (`0..64`).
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

    /// Number of opaque micro-triangles (`0..=64`).
    #[inline]
    #[must_use]
    pub const fn opaque_count(self) -> u32 {
        self.words[0].count_ones() + self.words[1].count_ones()
    }

    /// Number of transparent micro-triangles (`0..=64`) eligible for early skip.
    #[inline]
    #[must_use]
    pub const fn transparent_count(self) -> u32 {
        64 - self.opaque_count()
    }

    /// Fraction of micro-triangles early-rejected as transparent (`[0.0, 1.0]`).
    #[inline]
    #[must_use]
    pub fn skip_ratio(self) -> f32 {
        self.transparent_count() as f32 / 64.0
    }
}

const _: () = assert!(std::mem::size_of::<SoftwareOmm64>() == 8);

/// 4-state `Software-OMM` micro-triangle classification (`2` bits per micro-triangle).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum OmmMicroState {
    /// Known transparent (`00`): reject immediately without SDF/texture fetch.
    Transparent = 0,
    /// Known opaque (`01`): accept immediately without SDF/texture fetch.
    Opaque = 1,
    /// Mixed / boundary (`10`): evaluate SDF or alpha texture at fragment/hit point.
    Unknown = 2,
    /// Reserved / force opaque (`11`).
    ForceOpaque = 3,
}

/// 4-state `Software-OMM` (`16` bytes = `[u64; 2]` = 2 bits per micro-triangle across `64` micro-tris).
///
/// Layout matches `foreplay_render::arbor_nanite_gpu::SoftwareOmm4State` bit-for-bit.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SoftwareOmm4State {
    /// Micro-triangles `0..=31` (`2` bits each = `64` bits).
    pub state_lo: [u32; 2],
    /// Micro-triangles `32..=63` (`2` bits each = `64` bits).
    pub state_hi: [u32; 2],
}

impl SoftwareOmm4State {
    /// Construct from `[lo_u64, hi_u64]`.
    #[inline]
    #[must_use]
    pub const fn from_u64_pair(pair: [u64; 2]) -> Self {
        Self {
            state_lo: [pair[0] as u32, (pair[0] >> 32) as u32],
            state_hi: [pair[1] as u32, (pair[1] >> 32) as u32],
        }
    }

    /// Convert to `[lo_u64, hi_u64]`.
    #[inline]
    #[must_use]
    pub const fn to_u64_pair(self) -> [u64; 2] {
        [
            (self.state_lo[0] as u64) | ((self.state_lo[1] as u64) << 32),
            (self.state_hi[0] as u64) | ((self.state_hi[1] as u64) << 32),
        ]
    }

    /// Read the 2-bit state for micro-triangle `micro_idx` (`0..64`).
    #[inline]
    #[must_use]
    pub fn get_state(&self, micro_idx: u32) -> OmmMicroState {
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
            0 => OmmMicroState::Transparent,
            1 => OmmMicroState::Opaque,
            2 => OmmMicroState::Unknown,
            _ => OmmMicroState::ForceOpaque,
        }
    }

    /// Write the 2-bit state for micro-triangle `micro_idx` (`0..64`).
    #[inline]
    pub fn set_state(&mut self, micro_idx: u32, state: OmmMicroState) {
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

    /// Count `(transparent, opaque, unknown)` micro-triangles across the 64 sub-triangles.
    #[must_use]
    pub fn state_counts(&self) -> (u32, u32, u32) {
        let (mut trans, mut opq, mut unk) = (0u32, 0u32, 0u32);
        for i in 0..64u32 {
            match self.get_state(i) {
                OmmMicroState::Transparent => trans += 1,
                OmmMicroState::Opaque | OmmMicroState::ForceOpaque => opq += 1,
                OmmMicroState::Unknown => unk += 1,
            }
        }
        (trans, opq, unk)
    }

    /// Fraction of micro-triangles resolved without alpha-test/SDF fetches (`Transparent` or `Opaque`).
    #[must_use]
    pub fn alpha_fetch_elimination_ratio(&self) -> f32 {
        let (trans, opq, _) = self.state_counts();
        (trans + opq) as f32 / 64.0
    }
}

const _: () = assert!(std::mem::size_of::<SoftwareOmm4State>() == 16);

/// Baked Opacity Micromap pair for a 2-triangle Flora leaf quad (`48 B`, GPU-aligned).
///
/// Triangle 0 covers `(-1,0) -> (1,0) -> (-1,1)`; Triangle 1 covers `(1,0) -> (1,1) -> (-1,1)`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct LeafQuadOmmGpu {
    /// 2-state `SoftwareOmm64` bitmasks for `[tri0, tri1]`.
    pub omm2: [SoftwareOmm64; 2],
    /// 4-state `SoftwareOmm4State` bitmasks for `[tri0, tri1]`.
    pub omm4: [SoftwareOmm4State; 2],
}

const _: () = assert!(std::mem::size_of::<LeafQuadOmmGpu>() == 48);

impl LeafQuadOmmGpu {
    /// Fraction of the 128 quad micro-triangles whose alpha test is completely eliminated
    /// (either known transparent or known opaque).
    #[must_use]
    pub fn alpha_elimination_ratio(&self) -> f32 {
        0.5 * (self.omm4[0].alpha_fetch_elimination_ratio()
            + self.omm4[1].alpha_fetch_elimination_ratio())
    }

    /// Fraction of the 128 quad micro-triangles early-rejected as transparent (`2-state`).
    #[must_use]
    pub fn early_reject_ratio(&self) -> f32 {
        0.5 * (self.omm2[0].skip_ratio() + self.omm2[1].skip_ratio())
    }

    /// Evaluate 2-state `SoftwareOmm64` at leaf quad UV `(u in [-1, 1], v in [0, 1])`.
    /// Returns `true` if the micro-triangle is transparent and should be skipped/discarded.
    #[inline]
    #[must_use]
    pub fn alpha_skip_uv(&self, uv: [f32; 2]) -> bool {
        let (tri, bary) = quad_uv_to_tri_bary(uv);
        !eval_software_omm(self.omm2[tri as usize], bary)
    }

    /// Evaluate 4-state `SoftwareOmm4State` at leaf quad UV `(u in [-1, 1], v in [0, 1])`.
    #[inline]
    #[must_use]
    pub fn eval_4state_uv(&self, uv: [f32; 2]) -> OmmMicroState {
        let (tri, bary) = quad_uv_to_tri_bary(uv);
        self.omm4[tri as usize].get_state(bary_to_microtri_index(bary))
    }
}

/// Bijective `8×8` barycentric-to-micro-triangle index (`0..64`), matching WGSL `bary_to_microtri_index`.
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
    let upper = u32::from((fu + fv > 1.0) && (iu + iv < 7));
    let row_start = iv * (16 - iv);
    (row_start + 2 * iu + upper).min(63)
}

/// Returns `(iu, iv, upper)` grid cell coordinates for micro-triangle `idx` in `0..64`.
#[inline]
fn microtri_cell(idx: u32) -> (u32, u32, bool) {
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
    let upper = (offset & 1) != 0;
    (iu, iv, upper)
}

/// Returns the barycentric `(w, u, v)` centroid of micro-triangle `idx` in `0..64`.
#[must_use]
pub fn microtri_index_to_bary_center(idx: u32) -> [f32; 3] {
    let (iu, iv, upper) = microtri_cell(idx);
    let (uc, vc) = if !upper {
        ((iu as f32 + 1.0 / 3.0) / 8.0, (iv as f32 + 1.0 / 3.0) / 8.0)
    } else {
        ((iu as f32 + 2.0 / 3.0) / 8.0, (iv as f32 + 2.0 / 3.0) / 8.0)
    };
    let wc = (1.0 - uc - vc).max(0.0);
    [wc, uc, vc]
}

/// Returns 7 barycentric points (centroid, 3 inset vertices, 3 edge midpoints) inside
/// micro-triangle `idx` (`0..64`) with configurable `corner_inset` in `(0.0, 1.0)`.
#[must_use]
pub fn microtri_subsamples_with_inset(idx: u32, corner_inset: f32) -> [[f32; 3]; 7] {
    let (iu, iv, upper) = microtri_cell(idx);
    let (v0, v1, v2) = if !upper {
        (
            [iu as f32 / 8.0, iv as f32 / 8.0],
            [(iu + 1) as f32 / 8.0, iv as f32 / 8.0],
            [iu as f32 / 8.0, (iv + 1) as f32 / 8.0],
        )
    } else {
        (
            [(iu + 1) as f32 / 8.0, iv as f32 / 8.0],
            [(iu + 1) as f32 / 8.0, (iv + 1) as f32 / 8.0],
            [iu as f32 / 8.0, (iv + 1) as f32 / 8.0],
        )
    };
    let from_uv = |u: f32, v: f32| -> [f32; 3] { [(1.0 - u - v).max(0.0), u, v] };
    let c = [(v0[0] + v1[0] + v2[0]) / 3.0, (v0[1] + v1[1] + v2[1]) / 3.0];
    let lerp = |a: [f32; 2], b: [f32; 2], t: f32| -> [f32; 2] {
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
    };
    let inset = corner_inset.clamp(0.02, 0.95);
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

/// Returns 7 conservative barycentric points strictly inside micro-triangle `idx` (`0..64`).
#[must_use]
pub fn microtri_subsamples(idx: u32) -> [[f32; 3]; 7] {
    microtri_subsamples_with_inset(idx, 0.08)
}

/// Convert leaf quad UV (`u in [-1, 1]`, `v in [0, 1]`) to `(tri_idx, [w, u, v])`, matching
/// `draw.wgsl::vs_leaf` and `common.wgsl::quad_uv_to_tri_bary`.
#[inline]
#[must_use]
pub fn quad_uv_to_tri_bary(uv: [f32; 2]) -> (u32, [f32; 3]) {
    let s = ((uv[0] + 1.0) * 0.5).clamp(0.0, 1.0);
    let t = uv[1].clamp(0.0, 1.0);
    if s + t <= 1.0 {
        (0, [(1.0 - s - t).max(0.0), s, t])
    } else {
        let u = (s + t - 1.0).clamp(0.0, 1.0);
        let v = (1.0 - s).clamp(0.0, 1.0);
        let w = (1.0 - u - v).max(0.0);
        (1, [w, u, v])
    }
}

/// Convert `(tri_idx, bary)` back to leaf quad UV (`u in [-1, 1]`, `v in [0, 1]`).
#[inline]
#[must_use]
pub fn tri_bary_to_quad_uv(tri_idx: u32, bary: [f32; 3]) -> [f32; 2] {
    let (s, t) = if tri_idx == 0 {
        (bary[1], bary[2])
    } else {
        (1.0 - bary[2], bary[1] + bary[2])
    };
    [s * 2.0 - 1.0, t]
}

/// Evaluate 2-state `SoftwareOmm64` at barycentric coordinates `bary`.
#[inline]
#[must_use]
pub fn eval_software_omm(omm: SoftwareOmm64, bary: [f32; 3]) -> bool {
    omm.is_opaque(bary_to_microtri_index(bary))
}

/// Bake a 2-state [`SoftwareOmm64`] from an alpha mask closure `alpha_fn(bary) -> f32`.
///
/// Marks a micro-triangle opaque if its centroid or any conservative sub-sample exceeds `cutoff`
/// (conservative opaque over-approximation so 2-state OMM never clips valid silhouette pixels).
#[must_use]
pub fn bake_software_omm_64<F: Fn([f32; 3]) -> f32>(cutoff: f32, alpha_fn: F) -> SoftwareOmm64 {
    let mut omm = SoftwareOmm64::all_transparent();
    for idx in 0..64u32 {
        let samples = microtri_subsamples(idx);
        if samples.iter().any(|&b| alpha_fn(b) >= cutoff) {
            omm.set_opaque(idx, true);
        }
    }
    omm
}

/// Bake a 4-state [`SoftwareOmm4State`] from an alpha mask closure `alpha_fn(bary) -> f32`.
#[must_use]
pub fn bake_software_omm_4state<F: Fn([f32; 3]) -> f32>(
    cutoff: f32,
    alpha_fn: F,
) -> SoftwareOmm4State {
    let mut omm = SoftwareOmm4State::default();
    for idx in 0..64u32 {
        let samples = microtri_subsamples_with_inset(idx, 0.35);
        let mut opaque_cnt = 0u32;
        for b in samples {
            if alpha_fn(b) >= cutoff {
                opaque_cnt += 1;
            }
        }
        let state = match opaque_cnt {
            0 => OmmMicroState::Transparent,
            7 => OmmMicroState::Opaque,
            _ => OmmMicroState::Unknown,
        };
        omm.set_state(idx, state);
    }
    omm
}

#[inline]
fn wgsl_smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn wgsl_fract(x: f32) -> f32 {
    x - x.floor()
}

/// Procedural signed-distance leaf outline matching `common.wgsl::leaf_sdf` bit-for-bit.
///
/// `uv[0]` is across `[-1, 1]`, `uv[1]` is along `[0, 1]` (negative inside the blade).
#[must_use]
pub fn leaf_sdf_cpu(shape: LeafShape, uv: [f32; 2], _aspect: f32) -> f32 {
    let v = uv[1];
    let u = uv[0].abs();
    if !(0.0..=1.0).contains(&v) {
        return 1.0;
    }
    match shape {
        LeafShape::Oval => {
            let w = (PI * v.powf(0.85)).sin().max(0.0).powf(0.75) * (1.0 - 0.15 * v);
            u - w * (1.0 + 0.03 * (v * 70.0).sin())
        }
        LeafShape::OakLobed => {
            let lobes = 0.62 + 0.38 * (v * PI * 4.5 + 0.6).sin().abs();
            let w = (PI * (v * 1.05).min(1.0)).sin().max(0.0).powf(0.6) * lobes;
            u - w
        }
        LeafShape::Palmate => {
            let cx = uv[0] * 0.5;
            let cy = v - 0.48;
            let r = (cx * cx + cy * cy).sqrt();
            let th = cx.atan2(cy);
            let lobe = (th * 2.5).cos().abs().powf(0.55);
            let rr =
                0.18 + 0.32 * lobe * wgsl_smoothstep(PI, 0.4, th.abs()) + 0.02 * (th * 30.0).sin();
            (r - rr) * 2.0
        }
        LeafShape::Birch => {
            let w = (PI * v.powf(0.65)).sin().max(0.0).powf(0.9)
                * (1.0 + 0.07 * (v * 55.0).sin().abs());
            u - w
        }
        LeafShape::SpruceShoot => {
            let env = (1.0 - v * v * v * 0.6) * wgsl_smoothstep(0.0, 0.08, v);
            if u > env {
                return u - env;
            }
            let k = wgsl_fract(v * 26.0 - u * 1.6);
            let needle = (k - 0.5).abs() - 0.17;
            (needle * 0.6).min(u - 0.05)
        }
        LeafShape::PineTuft => {
            let ang = (uv[0] * 0.6).atan2(v + 0.05);
            if ang.abs() > 0.55 || v > 0.98 {
                return 0.1;
            }
            let k = wgsl_fract(ang * 7.0 + 0.5);
            ((k - 0.5).abs() - 0.13) * (v + 0.15) * 0.8
        }
        LeafShape::FernFrond => {
            let w = 0.95 - 0.2 * v;
            if u > w {
                return u - w;
            }
            let k = wgsl_fract(v * 9.0 - u * 1.1);
            let leaflet = (k - 0.5).abs() - 0.34 * (1.0 - u * 0.6);
            (leaflet * 0.5).min(u - 0.04)
        }
        LeafShape::Hazel => {
            let w = (PI * v.powf(0.8)).sin().max(0.0).powf(0.55)
                * (1.0 - 0.25 * v * v)
                * (1.0 + 0.04 * (v * 60.0).sin());
            u - w
        }
    }
}

/// Bake a [`LeafQuadOmmGpu`] (both 2-state and 4-state masks) for a procedural [`LeafShape`].
#[must_use]
pub fn bake_leaf_shape_omm(shape: LeafShape, aspect: f32) -> LeafQuadOmmGpu {
    let eval_tri = |tri: u32, bary: [f32; 3]| -> f32 {
        let uv = tri_bary_to_quad_uv(tri, bary);
        let d = leaf_sdf_cpu(shape, uv, aspect);
        if d <= 0.0 { 1.0 } else { 0.0 }
    };
    LeafQuadOmmGpu {
        omm2: [
            bake_software_omm_64(0.5, |b| eval_tri(0, b)),
            bake_software_omm_64(0.5, |b| eval_tri(1, b)),
        ],
        omm4: [
            bake_software_omm_4state(0.5, |b| eval_tri(0, b)),
            bake_software_omm_4state(0.5, |b| eval_tri(1, b)),
        ],
    }
}

/// Bake a [`LeafQuadOmmGpu`] directly from an RGBA8 alpha leaf card texture.
#[must_use]
pub fn bake_alpha_card_omm(rgba: &[u8], width: u32, height: u32, cutoff: f32) -> LeafQuadOmmGpu {
    if width == 0 || height == 0 || rgba.len() < (width as usize) * (height as usize) * 4 {
        return LeafQuadOmmGpu::default();
    }
    let sample_alpha = |tri: u32, bary: [f32; 3]| -> f32 {
        let uv = tri_bary_to_quad_uv(tri, bary);
        let tx = ((uv[0] * 0.5 + 0.5).clamp(0.0, 1.0) * (width - 1) as f32).round() as usize;
        let ty = ((1.0 - uv[1].clamp(0.0, 1.0)) * (height - 1) as f32).round() as usize;
        let idx = (ty * width as usize + tx) * 4 + 3;
        f32::from(rgba[idx]) / 255.0
    };
    LeafQuadOmmGpu {
        omm2: [
            bake_software_omm_64(cutoff, |b| sample_alpha(0, b)),
            bake_software_omm_64(cutoff, |b| sample_alpha(1, b)),
        ],
        omm4: [
            bake_software_omm_4state(cutoff, |b| sample_alpha(0, b)),
            bake_software_omm_4state(cutoff, |b| sample_alpha(1, b)),
        ],
    }
}

/// Bake one [`LeafQuadOmmGpu`] for every species in [`crate::species::ALL`].
#[must_use]
pub fn bake_all_species_omm() -> Vec<LeafQuadOmmGpu> {
    crate::species::ALL
        .iter()
        .map(|sp| bake_leaf_shape_omm(sp.leaf, sp.leaf_aspect))
        .collect()
}

/// Bake one `2×2` [`LeafCardOmmGrid`] for every species in [`crate::species::ALL`].
#[must_use]
pub fn bake_all_species_card_omm() -> Vec<LeafCardOmmGrid> {
    crate::species::ALL
        .iter()
        .map(|sp| LeafCardOmmGrid::bake_leaf_shape(sp.leaf, sp.leaf_aspect))
        .collect()
}

/// `2×2` tiled leaf-card Opacity Micromap grid (`4 × LeafQuadOmmGpu` = `192 B`, `512` micro-triangles).
///
/// Subdividing a leaf card into `2×2` quads halves micro-triangle width (`1/16` card span),
/// shrinking the `Unknown` silhouette band so `>= 85%` of AnyHit / fragment SDF evaluations
/// are resolved directly by OMM (`Transparent` early-reject or `Opaque` early-accept).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct LeafCardOmmGrid {
    /// Sub-quads in row-major `(qx, qy)` order: `[0=(0,0), 1=(1,0), 2=(0,1), 3=(1,1)]`.
    pub cells: [LeafQuadOmmGpu; 4],
}

const _: () = assert!(std::mem::size_of::<LeafCardOmmGrid>() == 192);

impl LeafCardOmmGrid {
    /// Bake a `2×2` [`LeafCardOmmGrid`] from an arbitrary quad UV alpha closure
    /// `alpha_fn([u_in_neg1_1, v_in_0_1]) -> f32`.
    #[must_use]
    pub fn bake_from_uv<F: Fn([f32; 2]) -> f32>(cutoff: f32, alpha_fn: F) -> Self {
        let mut cells = [LeafQuadOmmGpu::default(); 4];
        for qy in 0..2u32 {
            for qx in 0..2u32 {
                let cell_idx = (qy * 2 + qx) as usize;
                let eval_tri = |tri: u32, bary: [f32; 3]| -> f32 {
                    let local_uv = tri_bary_to_quad_uv(tri, bary);
                    let s_local = (local_uv[0] + 1.0) * 0.5;
                    let t_local = local_uv[1];
                    let s_full = (qx as f32 + s_local) * 0.5;
                    let t_full = (qy as f32 + t_local) * 0.5;
                    alpha_fn([s_full * 2.0 - 1.0, t_full])
                };
                cells[cell_idx] = LeafQuadOmmGpu {
                    omm2: [
                        bake_software_omm_64(cutoff, |b| eval_tri(0, b)),
                        bake_software_omm_64(cutoff, |b| eval_tri(1, b)),
                    ],
                    omm4: [
                        bake_software_omm_4state(cutoff, |b| eval_tri(0, b)),
                        bake_software_omm_4state(cutoff, |b| eval_tri(1, b)),
                    ],
                };
            }
        }
        Self { cells }
    }

    /// Bake a `2×2` [`LeafCardOmmGrid`] for a procedural [`LeafShape`].
    #[must_use]
    pub fn bake_leaf_shape(shape: LeafShape, aspect: f32) -> Self {
        Self::bake_from_uv(0.5, |uv| {
            if leaf_sdf_cpu(shape, uv, aspect) <= 0.0 {
                1.0
            } else {
                0.0
            }
        })
    }

    /// Bake a `2×2` [`LeafCardOmmGrid`] directly from an RGBA8 alpha leaf card texture.
    #[must_use]
    pub fn bake_alpha_card(rgba: &[u8], width: u32, height: u32, cutoff: f32) -> Self {
        if width == 0 || height == 0 || rgba.len() < (width as usize) * (height as usize) * 4 {
            return Self::default();
        }
        Self::bake_from_uv(cutoff, |uv| {
            let tx = ((uv[0] * 0.5 + 0.5).clamp(0.0, 1.0) * (width - 1) as f32).round() as usize;
            let ty = ((1.0 - uv[1].clamp(0.0, 1.0)) * (height - 1) as f32).round() as usize;
            f32::from(rgba[(ty * width as usize + tx) * 4 + 3]) / 255.0
        })
    }

    /// Fraction of all `512` micro-triangles resolved without alpha/SDF evaluation.
    #[must_use]
    pub fn alpha_elimination_ratio(&self) -> f32 {
        self.cells
            .iter()
            .map(LeafQuadOmmGpu::alpha_elimination_ratio)
            .sum::<f32>()
            * 0.25
    }

    /// Returns `true` if the 2-state OMM marks `uv` (`[-1,1] × [0,1]`) transparent (skip AnyHit).
    #[inline]
    #[must_use]
    pub fn alpha_skip_uv(&self, uv: [f32; 2]) -> bool {
        let s = ((uv[0] + 1.0) * 0.5).clamp(0.0, 1.0);
        let t = uv[1].clamp(0.0, 1.0);
        let qx = usize::from(s >= 0.5);
        let qy = usize::from(t >= 0.5);
        let local_s = (s * 2.0 - qx as f32).clamp(0.0, 1.0);
        let local_t = (t * 2.0 - qy as f32).clamp(0.0, 1.0);
        self.cells[qy * 2 + qx].alpha_skip_uv([local_s * 2.0 - 1.0, local_t])
    }

    /// Evaluate 4-state OMM classification at `uv` (`[-1,1] × [0,1]`).
    #[inline]
    #[must_use]
    pub fn eval_4state_uv(&self, uv: [f32; 2]) -> OmmMicroState {
        let s = ((uv[0] + 1.0) * 0.5).clamp(0.0, 1.0);
        let t = uv[1].clamp(0.0, 1.0);
        let qx = usize::from(s >= 0.5);
        let qy = usize::from(t >= 0.5);
        let local_s = (s * 2.0 - qx as f32).clamp(0.0, 1.0);
        let local_t = (t * 2.0 - qy as f32).clamp(0.0, 1.0);
        self.cells[qy * 2 + qx].eval_4state_uv([local_s * 2.0 - 1.0, local_t])
    }
}

// ============================================================================
// SoftwareOmm256 (32 B POD = 16×16 = 256-Micro-Triangle Bitmask)
// ============================================================================

/// Number of micro-triangles per [`SoftwareOmm256`] triangle (`16×16` barycentric grid).
pub const SOFTWARE_OMM_256_MICROTRIS: usize = 256;

/// 2-state `Software-OMM` opacity micromap bitmask (`32` bytes = `256` micro-triangles, `16×16` grid).
///
/// Bit `i` (`0..256`): `1` = opaque (accept / skip alpha test), `0` = transparent (early reject).
/// Halves micro-triangle edge length relative to [`SoftwareOmm64`], pushing sparse conifer
/// needle and compound twig air pre-rejection well above `SoftwareOmm64`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct SoftwareOmm256 {
    /// `8 × u32` bitmask covering micro-triangles `0..256`.
    pub words: [u32; 8],
}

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

const _: () = assert!(std::mem::size_of::<SoftwareOmm256>() == 32);

/// Baked `SoftwareOmm256` pair for a 2-triangle Flora leaf quad (`64 B`, `512` micro-triangles).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct LeafQuadOmm256Gpu {
    /// 2-state `SoftwareOmm256` bitmasks for `[tri0, tri1]`.
    pub omm256: [SoftwareOmm256; 2],
}

const _: () = assert!(std::mem::size_of::<LeafQuadOmm256Gpu>() == 64);

impl LeafQuadOmm256Gpu {
    /// Fraction of the `512` quad micro-triangles early-rejected as transparent.
    #[inline]
    #[must_use]
    pub fn early_reject_ratio(&self) -> f32 {
        0.5 * (self.omm256[0].skip_ratio() + self.omm256[1].skip_ratio())
    }

    /// Returns `true` if leaf quad UV `(u in [-1, 1], v in [0, 1])` falls in a transparent micro-triangle.
    #[inline]
    #[must_use]
    pub fn alpha_skip_uv(&self, uv: [f32; 2]) -> bool {
        let (tri, bary) = quad_uv_to_tri_bary(uv);
        !eval_software_omm_256(self.omm256[tri as usize], bary)
    }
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

#[inline]
fn microtri_256_cell(idx: u32) -> (u32, u32, bool) {
    let clamped = idx.min(255);
    let mut iv = 0u32;
    let mut row_start = 0u32;
    for r in 0..16u32 {
        let next_start = (r + 1) * (32 - (r + 1));
        if clamped < next_start {
            iv = r;
            row_start = r * (32 - r);
            break;
        }
    }
    let offset = clamped - row_start;
    let iu = offset >> 1;
    let upper = (offset & 1) != 0;
    (iu, iv, upper)
}

/// Returns the barycentric `(w, u, v)` centroid of `16×16` micro-triangle `idx` in `0..256`.
#[must_use]
pub fn microtri_256_index_to_bary_center(idx: u32) -> [f32; 3] {
    let (iu, iv, upper) = microtri_256_cell(idx);
    let (uc, vc) = if !upper {
        (
            (iu as f32 + 1.0 / 3.0) / 16.0,
            (iv as f32 + 1.0 / 3.0) / 16.0,
        )
    } else {
        (
            (iu as f32 + 2.0 / 3.0) / 16.0,
            (iv as f32 + 2.0 / 3.0) / 16.0,
        )
    };
    let wc = (1.0 - uc - vc).max(0.0);
    [wc, uc, vc]
}

/// Returns 7 conservative barycentric points strictly inside `16×16` micro-triangle `idx` (`0..256`).
#[must_use]
pub fn microtri_256_subsamples(idx: u32) -> [[f32; 3]; 7] {
    let (iu, iv, upper) = microtri_256_cell(idx);
    let (v0, v1, v2) = if !upper {
        (
            [iu as f32 / 16.0, iv as f32 / 16.0],
            [(iu + 1) as f32 / 16.0, iv as f32 / 16.0],
            [iu as f32 / 16.0, (iv + 1) as f32 / 16.0],
        )
    } else {
        (
            [(iu + 1) as f32 / 16.0, iv as f32 / 16.0],
            [(iu + 1) as f32 / 16.0, (iv + 1) as f32 / 16.0],
            [iu as f32 / 16.0, (iv + 1) as f32 / 16.0],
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

/// Bake a [`LeafQuadOmm256Gpu`] for a procedural [`LeafShape`].
#[must_use]
pub fn bake_leaf_shape_omm_256(shape: LeafShape, aspect: f32) -> LeafQuadOmm256Gpu {
    let eval_tri = |tri: u32, bary: [f32; 3]| -> f32 {
        let uv = tri_bary_to_quad_uv(tri, bary);
        let d = leaf_sdf_cpu(shape, uv, aspect);
        if d <= 0.0 { 1.0 } else { 0.0 }
    };
    LeafQuadOmm256Gpu {
        omm256: [
            bake_software_omm_256(0.5, |b| eval_tri(0, b)),
            bake_software_omm_256(0.5, |b| eval_tri(1, b)),
        ],
    }
}

/// Bake a [`LeafQuadOmm256Gpu`] directly from an RGBA8 alpha leaf card texture.
#[must_use]
pub fn bake_alpha_card_omm_256(
    rgba: &[u8],
    width: u32,
    height: u32,
    cutoff: f32,
) -> LeafQuadOmm256Gpu {
    let Some(min_len) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
    else {
        return LeafQuadOmm256Gpu::default();
    };
    if width == 0 || height == 0 || rgba.len() < min_len {
        return LeafQuadOmm256Gpu::default();
    }
    let sample_alpha = |tri: u32, bary: [f32; 3]| -> f32 {
        let uv = tri_bary_to_quad_uv(tri, bary);
        let tx = ((uv[0] * 0.5 + 0.5).clamp(0.0, 1.0) * (width - 1) as f32).round() as usize;
        let ty = ((1.0 - uv[1].clamp(0.0, 1.0)) * (height - 1) as f32).round() as usize;
        let idx = (ty * width as usize + tx) * 4 + 3;
        f32::from(rgba[idx]) / 255.0
    };
    LeafQuadOmm256Gpu {
        omm256: [
            bake_software_omm_256(cutoff, |b| sample_alpha(0, b)),
            bake_software_omm_256(cutoff, |b| sample_alpha(1, b)),
        ],
    }
}

/// Bake one [`LeafQuadOmm256Gpu`] for every species in [`crate::species::ALL`].
#[must_use]
pub fn bake_all_species_omm_256() -> Vec<LeafQuadOmm256Gpu> {
    crate::species::ALL
        .iter()
        .map(|sp| bake_leaf_shape_omm_256(sp.leaf, sp.leaf_aspect))
        .collect()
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::species;

    #[test]
    fn omm_struct_sizes_match_render_abi() {
        assert_eq!(std::mem::size_of::<SoftwareOmm64>(), 8);
        assert_eq!(std::mem::size_of::<SoftwareOmm4State>(), 16);
        assert_eq!(std::mem::size_of::<LeafQuadOmmGpu>(), 48);
        assert_eq!(std::mem::size_of::<LeafCardOmmGrid>(), 192);
        assert_eq!(std::mem::size_of::<SoftwareOmm256>(), 32);
        assert_eq!(std::mem::size_of::<LeafQuadOmm256Gpu>(), 64);
    }

    #[test]
    fn bary_to_microtri_256_is_bijective_and_naga_valid() {
        let mut seen = [false; 256];
        for idx in 0..256u32 {
            let center = microtri_256_index_to_bary_center(idx);
            let mapped = bary_to_microtri_256_cpu(center);
            assert_eq!(mapped, idx, "center mismatch for 256-cell {idx}");
            assert!(!seen[mapped as usize], "duplicate 256-cell {mapped}");
            seen[mapped as usize] = true;
            for sub in microtri_256_subsamples(idx) {
                assert_eq!(
                    bary_to_microtri_256_cpu(sub),
                    idx,
                    "256-subsample escaped cell {idx}"
                );
            }
        }
        assert!(seen.iter().all(|&v| v));

        // Verify SoftwareOmm256 pushes sparse needle/twig rejection higher than SoftwareOmm64
        for shape in [
            LeafShape::SpruceShoot,
            LeafShape::PineTuft,
            LeafShape::FernFrond,
            LeafShape::OakLobed,
        ] {
            let omm64 = bake_leaf_shape_omm(shape, 0.55);
            let omm256 = bake_leaf_shape_omm_256(shape, 0.55);
            assert!(
                omm256.early_reject_ratio() >= omm64.early_reject_ratio(),
                "SoftwareOmm256 ({}) must meet or exceed SoftwareOmm64 ({}) skip ratio for {shape:?}",
                omm256.early_reject_ratio(),
                omm64.early_reject_ratio(),
            );
        }

        // Parse and validate WGSL_SOFTWARE_OMM_256 via Naga
        let module = naga::front::wgsl::parse_str(WGSL_SOFTWARE_OMM_256)
            .unwrap_or_else(|e| panic!("WGSL_SOFTWARE_OMM_256 parse failed: {}", e.emit_to_string(WGSL_SOFTWARE_OMM_256)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("WGSL_SOFTWARE_OMM_256 validation failed: {}", e.emit_to_string(WGSL_SOFTWARE_OMM_256)));
    }

    #[test]
    fn bary_to_microtri_index_is_bijective_over_all_64_cells() {
        let mut seen = [false; 64];
        for idx in 0..64u32 {
            let center = microtri_index_to_bary_center(idx);
            let mapped = bary_to_microtri_index(center);
            assert_eq!(mapped, idx, "center mismatch for cell {idx}");
            assert!(!seen[mapped as usize], "duplicate cell {mapped}");
            seen[mapped as usize] = true;
            for sub in microtri_subsamples(idx) {
                assert_eq!(
                    bary_to_microtri_index(sub),
                    idx,
                    "subsample escaped cell {idx}"
                );
            }
        }
        assert!(seen.iter().all(|&v| v));
    }

    #[test]
    fn quad_uv_round_trip_and_species_bake_eliminate_over_85_percent_broadleaf() {
        for &(u, v) in &[
            (-0.9, 0.05),
            (-0.2, 0.3),
            (0.0, 0.5),
            (0.7, 0.2),
            (0.8, 0.85),
        ] {
            let (tri, bary) = quad_uv_to_tri_bary([u, v]);
            let uv2 = tri_bary_to_quad_uv(tri, bary);
            assert!((uv2[0] - u).abs() < 1e-5);
            assert!((uv2[1] - v).abs() < 1e-5);
        }

        let bakes = bake_all_species_omm();
        assert_eq!(bakes.len(), species::ALL.len());
        for (sp, omm) in species::ALL.iter().zip(bakes.iter()) {
            let elim_quad = omm.alpha_elimination_ratio();
            assert!(
                elim_quad > 0.05,
                "{} had unexpected low quad elimination: {elim_quad}",
                sp.name
            );
            let grid = LeafCardOmmGrid::bake_leaf_shape(sp.leaf, sp.leaf_aspect);
            let elim_grid = grid.alpha_elimination_ratio();
            if matches!(
                sp.leaf,
                LeafShape::Oval | LeafShape::Birch | LeafShape::Hazel
            ) {
                assert!(
                    elim_grid >= 0.85,
                    "{} expected >= 0.85 grid elimination, got {elim_grid}",
                    sp.name
                );
            } else if matches!(sp.leaf, LeafShape::OakLobed | LeafShape::Palmate) {
                assert!(
                    elim_grid >= 0.80,
                    "{} expected >= 0.80 grid elimination, got {elim_grid}",
                    sp.name
                );
            } else {
                assert!(
                    elim_grid >= 0.10,
                    "{} expected >= 0.10 grid elimination, got {elim_grid}",
                    sp.name
                );
            }
            // Verify 2-state OMM never rejects an opaque interior point
            let center_uv = [0.0, 0.5];
            if leaf_sdf_cpu(sp.leaf, center_uv, sp.leaf_aspect) < -0.05 {
                assert!(
                    !omm.alpha_skip_uv(center_uv),
                    "{} skipped opaque center!",
                    sp.name
                );
                assert!(
                    !grid.alpha_skip_uv(center_uv),
                    "{} grid skipped opaque center!",
                    sp.name
                );
            }
            // Outer corner (-0.98, 0.98) must always be skipped on leaf shapes
            assert!(
                omm.alpha_skip_uv([-0.98, 0.98]),
                "{} did not skip empty corner",
                sp.name
            );
            assert!(
                grid.alpha_skip_uv([-0.98, 0.98]),
                "{} grid did not skip empty corner",
                sp.name
            );
        }
    }

    #[test]
    fn alpha_card_texture_bake_eliminates_85_percent_waste() {
        let w = 64u32;
        let h = 64u32;
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let u = (x as f32 / (w - 1) as f32) * 2.0 - 1.0;
                let v = 1.0 - (y as f32 / (h - 1) as f32);
                let inside = leaf_sdf_cpu(LeafShape::Oval, [u, v], 0.6) <= 0.0;
                rgba[((y * w + x) * 4) as usize + 3] = if inside { 255 } else { 0 };
            }
        }
        let card_quad = bake_alpha_card_omm(&rgba, w, h, 0.5);
        assert!(card_quad.alpha_elimination_ratio() > 0.60);
        let card_grid = LeafCardOmmGrid::bake_alpha_card(&rgba, w, h, 0.5);
        assert!(
            card_grid.alpha_elimination_ratio() >= 0.85,
            "alpha card 2x2 4-state elimination was {}, expected >= 0.85",
            card_grid.alpha_elimination_ratio()
        );
    }
}
