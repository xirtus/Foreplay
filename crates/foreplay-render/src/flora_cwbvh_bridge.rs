// SPDX-License-Identifier: MPL-2.0
//! Flora CWBVH8 Bridge: 48-byte anisotropic splat nodes, 256-micro-triangle 2-bit OMM masks,
//! and monotonic distance-based LOD morph weights (`MPL-2.0`).
//!
//! Pure-Rust CPU reference routines mirror [`WGSL_FLORA_CWBVH_BRIDGE`] bit-for-bit so host-side
//! BVH validation and GPU CWBVH8 compute shaders agree on layout, opacity-micromap state, peak
//! Gaussian intersection, and tier transitions.

use std::mem::{align_of, size_of};

use bevy_math::{Quat, Vec3};
use bytemuck::{Pod, Zeroable};

use crate::gaussian_causal_splats::{
    pack_f16x2, pack_oct_normal_snorm16x2, pack_pbr_u8x4, pack_quat_spz_10_10_10_2, pack_rg11b10f,
    unpack_f16x2, unpack_oct_normal_snorm16x2, unpack_quat_spz_10_10_10_2,
};

/// Number of micro-triangles addressed by [`FloraOmm256Mask64`] (`16`-row subdivision = `256`).
pub const FLORA_OMM256_MICROTRI_COUNT: usize = 256;

/// Number of `u32` words in [`FloraOmm256Mask64`] (`256 * 2 bits = 512 bits = 64 B`).
pub const FLORA_OMM256_WORD_COUNT: usize = 16;

/// Exact GPU byte size of [`FloraCwbvhSplatNode48`].
pub const FLORA_CWBVH_SPLAT_NODE_BYTES: usize = 48;

/// Exact GPU byte size of [`FloraOmm256Mask64`].
pub const FLORA_OMM256_MASK_BYTES: usize = 64;

/// Default start distance (meters) for stochastic rank pruning before morphing to splats.
pub const DEFAULT_RANK_PRUNE_START_M: f32 = 60.0;

/// Default start distance (meters) for mesh-to-splat morphing (matches `arbor_nanite_gpu`).
pub const DEFAULT_SPLAT_MORPH_START_M: f32 = 140.0;

/// Default end distance (meters) for mesh-to-splat morphing (matches `arbor_nanite_gpu`).
pub const DEFAULT_SPLAT_MORPH_END_M: f32 = 200.0;

/// Default start distance (meters) for splat-to-far-aggregate transition.
pub const DEFAULT_FAR_AGGREGATE_START_M: f32 = 350.0;

/// Default early-out transmittance floor for front-to-back splat bundle tracing.
pub const DEFAULT_MIN_TRANSMITTANCE: f32 = 0.02;

/// Minimum sanitized Gaussian axis radius (meters) to avoid degenerate divisions.
const MIN_SPLAT_RADIUS_M: f32 = 1e-4;

/// 3-sigma whitened Gaussian support radius squared (`3.0^2 = 9.0`).
const GAUSSIAN_SUPPORT_RADIUS_SQ: f32 = 9.0;

/// Minimum effective hit opacity considered visible after Gaussian falloff.
const MIN_HIT_OPACITY: f32 = 0.01;

// ============================================================================
// 1. ABI-Locked GPU POD Structs & State Types
// ============================================================================

/// ABI-locked `48 B` anisotropic flora splat node stored in CWBVH8 leaves.
///
/// Field layout is byte-for-byte compatible with `RelightableFloraSplat48` and keeps WGSL
/// `vec3<f32>` (align 16) and `vec2<u32>` (align 8) strictly aligned with zero padding:
/// - `pos`: `[f32; 3]` (`0..12`)
/// - `quat_spz_1010102`: `KHR_spz` smallest-3 quaternion (`12..16`)
/// - `scale_opacity_fp16`: `[fp16x2(sx, sy), fp16x2(sz, opacity)]` (`16..24`)
/// - `albedo_r11g11b10f`: linear HDR albedo (`24..28`)
/// - `normal_oct_snorm16x2`: octahedral unit normal (`28..32`)
/// - `pbr_u8x4`: packed PBR `[roughness, metallic/translucency, wetness/porosity, ao/coat]` (`32..36`)
/// - `cluster_binding_idx`: `CausalClusterBinding16` / field index (`36..40`)
/// - `emissive_r11g11b10f`: linear HDR emissive radiance (`40..44`)
/// - `flags_lod`: packed species/LOD/flags/stochastic-rank word (`44..48`)
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FloraCwbvhSplatNode48 {
    pub pos: [f32; 3],
    pub quat_spz_1010102: u32,
    pub scale_opacity_fp16: [u32; 2],
    pub albedo_r11g11b10f: u32,
    pub normal_oct_snorm16x2: u32,
    pub pbr_u8x4: u32,
    pub cluster_binding_idx: u32,
    pub emissive_r11g11b10f: u32,
    pub flags_lod: u32,
}

const _: () = assert!(size_of::<FloraCwbvhSplatNode48>() == FLORA_CWBVH_SPLAT_NODE_BYTES);
const _: () = assert!(align_of::<FloraCwbvhSplatNode48>() == 16);

impl FloraCwbvhSplatNode48 {
    /// Pack geometric and PBR attributes into a `48 B` [`FloraCwbvhSplatNode48`].
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        pos: Vec3,
        quat: Quat,
        scale: Vec3,
        opacity: f32,
        albedo_rgb: [f32; 3],
        normal: Vec3,
        pbr_rgba: [f32; 4],
        cluster_binding_idx: u32,
        emissive_rgb: [f32; 3],
        flags_lod: u32,
    ) -> Self {
        Self {
            pos: pos.to_array(),
            quat_spz_1010102: pack_quat_spz_10_10_10_2(quat),
            scale_opacity_fp16: [
                pack_f16x2(
                    scale.x.max(MIN_SPLAT_RADIUS_M),
                    scale.y.max(MIN_SPLAT_RADIUS_M),
                ),
                pack_f16x2(scale.z.max(MIN_SPLAT_RADIUS_M), opacity.clamp(0.0, 1.0)),
            ],
            albedo_r11g11b10f: pack_rg11b10f(albedo_rgb),
            normal_oct_snorm16x2: pack_oct_normal_snorm16x2(normal),
            pbr_u8x4: pack_pbr_u8x4(pbr_rgba[0], pbr_rgba[1], pbr_rgba[2], pbr_rgba[3]),
            cluster_binding_idx,
            emissive_r11g11b10f: pack_rg11b10f(emissive_rgb),
            flags_lod,
        }
    }
}

/// Decoded 2-bit opacity micromap state for one of the 256 micro-triangles.
///
/// Raw 2-bit encodings in [`FloraOmm256Mask64`] are:
/// `0 = Transparent`, `1 = Opaque`, `2 = AlphaTest`, `3 = Unknown` (conservatively mapped to
/// [`FloraOmm256State::AlphaTest`]).
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FloraOmm256State {
    #[default]
    Transparent = 0,
    Opaque = 1,
    AlphaTest = 2,
}

/// ABI-locked `64 B` 2-bit Opacity Micromap mask covering `256` micro-triangles (`16×[u32]`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct FloraOmm256Mask64 {
    pub words: [u32; FLORA_OMM256_WORD_COUNT],
}

const _: () = assert!(size_of::<FloraOmm256Mask64>() == FLORA_OMM256_MASK_BYTES);
const _: () = assert!(align_of::<FloraOmm256Mask64>() == 16);

impl FloraOmm256Mask64 {
    /// Mask with all `256` micro-triangles marked `Transparent` (`0b00`).
    #[must_use]
    pub const fn all_transparent() -> Self {
        Self {
            words: [0; FLORA_OMM256_WORD_COUNT],
        }
    }

    /// Mask with all `256` micro-triangles marked `Opaque` (`0b01`).
    #[must_use]
    pub const fn all_opaque() -> Self {
        Self {
            words: [0x5555_5555; FLORA_OMM256_WORD_COUNT],
        }
    }

    /// Mask with all `256` micro-triangles marked `AlphaTest` (`0b10`).
    #[must_use]
    pub const fn all_alpha_test() -> Self {
        Self {
            words: [0xAAAA_AAAA; FLORA_OMM256_WORD_COUNT],
        }
    }

    /// Read raw 2-bit value (`0..=3`) for micro-triangle `idx` (clamped to `0..256`).
    #[inline]
    #[must_use]
    pub fn get_raw(&self, idx: u32) -> u32 {
        let clamped = idx.min(255);
        let word = self.words[(clamped >> 4) as usize];
        (word >> ((clamped & 15) * 2)) & 0x3
    }

    /// Read decoded [`FloraOmm256State`] for micro-triangle `idx` (`3` folds to `AlphaTest`).
    #[inline]
    #[must_use]
    pub fn get_state(&self, idx: u32) -> FloraOmm256State {
        match self.get_raw(idx) {
            0 => FloraOmm256State::Transparent,
            1 => FloraOmm256State::Opaque,
            _ => FloraOmm256State::AlphaTest,
        }
    }

    /// Write raw 2-bit value (`bits & 0x3`) for micro-triangle `idx` (clamped to `0..256`).
    #[inline]
    pub fn set_raw(&mut self, idx: u32, bits: u32) {
        let clamped = idx.min(255);
        let word_idx = (clamped >> 4) as usize;
        let shift = (clamped & 15) * 2;
        self.words[word_idx] = (self.words[word_idx] & !(0x3 << shift)) | ((bits & 0x3) << shift);
    }

    /// Write [`FloraOmm256State`] for micro-triangle `idx` (clamped to `0..256`).
    #[inline]
    pub fn set_state(&mut self, idx: u32, state: FloraOmm256State) {
        self.set_raw(idx, state as u32);
    }
}

/// Distance-band and transmittance configuration for the Flora CWBVH8 bridge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloraCwbvhBridgeConfig {
    pub rank_prune_start_m: f32,
    pub splat_morph_start_m: f32,
    pub splat_morph_end_m: f32,
    pub far_aggregate_start_m: f32,
    pub min_transmittance: f32,
}

impl Default for FloraCwbvhBridgeConfig {
    fn default() -> Self {
        Self {
            rank_prune_start_m: DEFAULT_RANK_PRUNE_START_M,
            splat_morph_start_m: DEFAULT_SPLAT_MORPH_START_M,
            splat_morph_end_m: DEFAULT_SPLAT_MORPH_END_M,
            far_aggregate_start_m: DEFAULT_FAR_AGGREGATE_START_M,
            min_transmittance: DEFAULT_MIN_TRANSMITTANCE,
        }
    }
}

/// Result of intersecting a ray with a [`FloraCwbvhSplatNode48`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FloraSplatHit {
    pub t: f32,
    pub opacity: f32,
    pub normal: Vec3,
}

// ============================================================================
// 2. Pure-Rust CPU Reference Functions (Bit-Exact Mirror of WGSL)
// ============================================================================

/// Map barycentric `(u, v)` coordinates to a `16`-row triangular micro-triangle index (`0..256`).
///
/// Mirrors `foreplay_core::omm_impostor::bary_to_microtri_256_cpu` and WGSL
/// `flora_bary_to_microtri_256` bit-for-bit.
#[inline]
#[must_use]
pub fn bary_to_microtri_256(u: f32, v: f32) -> u32 {
    let u_c = if u.is_nan() { 0.0 } else { u.clamp(0.0, 1.0) };
    let v_c = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
    let su = u_c * 16.0;
    let sv = v_c * 16.0;
    let iv = (sv.floor() as u32).min(15);
    let max_iu = 15 - iv;
    let iu = (su.floor() as u32).min(max_iu);
    let fu = su - (iu as f32);
    let fv = sv - (iv as f32);
    let upper = u32::from((fu + fv > 1.0) && (iu + iv < 15));
    let row_start = iv * (32 - iv);
    (row_start + 2 * iu + upper).min(255)
}

/// Look up the 2-bit opacity micromap state at barycentric `(u, v)` (folds `3` to `AlphaTest`).
#[inline]
#[must_use]
pub fn omm256_lookup(mask: &FloraOmm256Mask64, u: f32, v: f32) -> FloraOmm256State {
    mask.get_state(bary_to_microtri_256(u, v))
}

/// Return the fraction of the `256` micro-triangles that bypass full alpha-test evaluation
/// (i.e. marked `Transparent` = `0` or `Opaque` = `1`).
#[must_use]
pub fn omm256_skip_ratio(mask: &FloraOmm256Mask64) -> f32 {
    let mut skipped = 0u32;
    for word in mask.words {
        for slot in 0..16u32 {
            let bits = (word >> (slot * 2)) & 0x3;
            if bits == 0 || bits == 1 {
                skipped += 1;
            }
        }
    }
    skipped as f32 / FLORA_OMM256_MICROTRI_COUNT as f32
}

/// Decode `(center, radii_xyz, opacity)` from a [`FloraCwbvhSplatNode48`].
#[must_use]
pub fn decode_splat_sphere_and_opacity(node: &FloraCwbvhSplatNode48) -> (Vec3, Vec3, f32) {
    let center = Vec3::from_array(node.pos);
    let [sx, sy] = unpack_f16x2(node.scale_opacity_fp16[0]);
    let [sz, raw_opacity] = unpack_f16x2(node.scale_opacity_fp16[1]);
    let clean_radius = |r: f32| -> f32 {
        if r.is_finite() {
            r.max(MIN_SPLAT_RADIUS_M)
        } else {
            MIN_SPLAT_RADIUS_M
        }
    };
    let radii = Vec3::new(clean_radius(sx), clean_radius(sy), clean_radius(sz));
    let opacity = if raw_opacity.is_finite() {
        raw_opacity.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (center, radii, opacity)
}

/// Intersect ray `(ro, rd)` with an anisotropic [`FloraCwbvhSplatNode48`] at Gaussian peak density.
///
/// Returns `None` for non-finite inputs, behind-camera splats, rays outside the 3-sigma ellipsoid
/// support, or hits whose Gaussian-attenuated opacity falls below `0.01`.
#[must_use]
pub fn intersect_anisotropic_splat48(
    ro: Vec3,
    rd: Vec3,
    node: &FloraCwbvhSplatNode48,
) -> Option<FloraSplatHit> {
    if !ro.is_finite() || !rd.is_finite() {
        return None;
    }
    let (center, scale, opacity) = decode_splat_sphere_and_opacity(node);
    if !center.is_finite() || opacity < 1e-4 {
        return None;
    }
    let q_inv = unpack_quat_spz_10_10_10_2(node.quat_spz_1010102).conjugate();
    let inv_scale = Vec3::new(1.0 / scale.x, 1.0 / scale.y, 1.0 / scale.z);

    let o_local = (q_inv * (ro - center)) * inv_scale;
    let d_local = (q_inv * rd) * inv_scale;
    let dd = d_local.length_squared();
    if !dd.is_finite() || dd < 1e-8 {
        return None;
    }
    let t_star = -o_local.dot(d_local) / dd;
    if !t_star.is_finite() || t_star <= 0.0 {
        return None;
    }
    let closest = o_local + d_local * t_star;
    let dist_sq = closest.length_squared();
    if !dist_sq.is_finite() || dist_sq > GAUSSIAN_SUPPORT_RADIUS_SQ {
        return None;
    }
    let hit_opacity = opacity * (-0.5 * dist_sq).exp();
    if !hit_opacity.is_finite() || hit_opacity < MIN_HIT_OPACITY {
        return None;
    }
    let raw_normal = unpack_oct_normal_snorm16x2(node.normal_oct_snorm16x2);
    let unit_normal = if raw_normal.is_finite() && raw_normal.length_squared() > 1e-8 {
        raw_normal.normalize()
    } else {
        -rd.normalize_or(Vec3::Z)
    };
    let normal = if unit_normal.dot(rd) > 0.0 {
        -unit_normal
    } else {
        unit_normal
    };
    Some(FloraSplatHit {
        t: t_star,
        opacity: hit_opacity,
        normal,
    })
}

#[inline]
fn smoothstep_safe(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge0 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Compute normalized LOD blend weights `[mesh_w, splat_w, far_w]` summing to `1.0`.
///
/// `mesh_w` is monotonically non-increasing and `far_w` is monotonically non-decreasing with
/// distance `dist_m`, even if `far_aggregate_start_m < splat_morph_end_m`.
#[must_use]
pub fn morph_tier_weights(cfg: &FloraCwbvhBridgeConfig, dist_m: f32) -> [f32; 3] {
    let d = if dist_m.is_finite() {
        dist_m.max(0.0)
    } else {
        cfg.far_aggregate_start_m.max(0.0)
    };
    let to_splat = smoothstep_safe(cfg.splat_morph_start_m, cfg.splat_morph_end_m, d);
    let far_start = cfg.far_aggregate_start_m.max(cfg.splat_morph_end_m);
    let far_span = (cfg.splat_morph_end_m - cfg.splat_morph_start_m).max(1.0);
    let to_far = smoothstep_safe(far_start, far_start + far_span, d);
    let mesh_w = 1.0 - to_splat;
    let splat_w = to_splat * (1.0 - to_far);
    let far_w = to_splat * to_far;
    [mesh_w, splat_w, far_w]
}

/// Trace ray `(ro, rd)` across a splat bundle up to `t_max` with front-to-back transmittance.
///
/// Returns `(nearest_t, accumulated_opacity)` where `accumulated_opacity = 1.0 - T`. When no splat
/// is hit inside `(0, t_max]`, returns `(t_max.max(0.0), 0.0)`.
#[must_use]
pub fn trace_splat_bundle(
    ro: Vec3,
    rd: Vec3,
    t_max: f32,
    nodes: &[FloraCwbvhSplatNode48],
    min_transmittance: f32,
) -> (f32, f32) {
    if !t_max.is_finite() || t_max <= 0.0 || nodes.is_empty() {
        return (if t_max.is_finite() { t_max.max(0.0) } else { 0.0 }, 0.0);
    }
    let min_t = if min_transmittance.is_finite() {
        min_transmittance.clamp(0.0, 1.0)
    } else {
        DEFAULT_MIN_TRANSMITTANCE
    };

    let mut hits: Vec<(f32, f32)> = Vec::new();
    for node in nodes {
        if let Some(hit) = intersect_anisotropic_splat48(ro, rd, node)
            && hit.t <= t_max
        {
            hits.push((hit.t, hit.opacity));
        }
    }
    if hits.is_empty() {
        return (t_max, 0.0);
    }
    hits.sort_by(|a, b| a.0.total_cmp(&b.0));

    let nearest_t = hits[0].0;
    let mut transmittance = 1.0_f32;
    for &(_t, opacity) in &hits {
        transmittance *= 1.0 - opacity.clamp(0.0, 1.0);
        if transmittance <= min_t {
            transmittance = transmittance.max(0.0);
            break;
        }
    }
    (nearest_t, (1.0 - transmittance).clamp(0.0, 1.0))
}

// ============================================================================
// 3. Embeddable Standalone WGSL Bridge Module
// ============================================================================

/// Pure, self-contained WGSL library safe for direct concatenation into CWBVH8 compute shaders.
///
/// Declares zero `@group`/`@binding` resources and prefixes internal helpers with `flora_` to
/// avoid symbol collisions.
pub const WGSL_FLORA_CWBVH_BRIDGE: &str = r#"
struct FloraCwbvhSplatNode48 {
    pos: vec3<f32>,
    quat_spz_1010102: u32,
    scale_opacity_fp16: vec2<u32>,
    albedo_r11g11b10f: u32,
    normal_oct_snorm16x2: u32,
    pbr_u8x4: u32,
    cluster_binding_idx: u32,
    emissive_r11g11b10f: u32,
    flags_lod: u32,
};

struct FloraOmm256Mask64 {
    words: array<u32, 16>,
};

struct FloraSplatHitResult {
    hit: u32,
    t: f32,
    opacity: f32,
    normal: vec3<f32>,
};

fn flora_bary_to_microtri_256(u: f32, v: f32) -> u32 {
    let uc = clamp(u, 0.0, 1.0);
    let vc = clamp(v, 0.0, 1.0);
    let su = uc * 16.0;
    let sv = vc * 16.0;
    let iv = min(u32(floor(sv)), 15u);
    let max_iu = 15u - iv;
    let iu = min(u32(floor(su)), max_iu);
    let fu = su - f32(iu);
    let fv = sv - f32(iv);
    let upper = select(0u, 1u, (fu + fv > 1.0) && (iu + iv < 15u));
    let row_start = iv * (32u - iv);
    return min(row_start + 2u * iu + upper, 255u);
}

fn flora_cwbvh_omm256_test(mask: FloraOmm256Mask64, u: f32, v: f32) -> u32 {
    let idx = flora_bary_to_microtri_256(u, v);
    var local_words = mask.words;
    let word = local_words[idx >> 4u];
    let bits = (word >> ((idx & 15u) * 2u)) & 3u;
    return select(bits, 2u, bits == 3u);
}

fn flora_unpack_quat_spz_10_10_10_2(packed: u32) -> vec4<f32> {
    let sqrt1_2 = 0.70710678;
    let largest_idx = (packed >> 30u) & 3u;
    let c0 = ((f32(packed & 0x3FFu) - 511.0) / 511.0) * sqrt1_2;
    let c1 = ((f32((packed >> 10u) & 0x3FFu) - 511.0) / 511.0) * sqrt1_2;
    let c2 = ((f32((packed >> 20u) & 0x3FFu) - 511.0) / 511.0) * sqrt1_2;
    let rem_sq = c0 * c0 + c1 * c1 + c2 * c2;
    let largest = sqrt(max(0.0, 1.0 - rem_sq));
    var out = vec4<f32>(c0, c1, c2, largest);
    if (largest_idx == 0u) {
        out = vec4<f32>(largest, c0, c1, c2);
    } else if (largest_idx == 1u) {
        out = vec4<f32>(c0, largest, c1, c2);
    } else if (largest_idx == 2u) {
        out = vec4<f32>(c0, c1, largest, c2);
    }
    let len_sq = dot(out, out);
    if (len_sq > 1e-12) {
        return out * inverseSqrt(len_sq);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}

fn flora_unpack_oct_normal_snorm16x2(packed: u32) -> vec3<f32> {
    let o = unpack2x16snorm(packed);
    let nz = 1.0 - abs(o.x) - abs(o.y);
    var x = o.x;
    var y = o.y;
    if (nz < 0.0) {
        let sx = select(-1.0, 1.0, o.x >= 0.0);
        let sy = select(-1.0, 1.0, o.y >= 0.0);
        x = (1.0 - abs(o.y)) * sx;
        y = (1.0 - abs(o.x)) * sy;
    }
    let v = vec3<f32>(x, y, nz);
    let len_sq = dot(v, v);
    if (len_sq > 1e-12) {
        return v * inverseSqrt(len_sq);
    }
    return vec3<f32>(0.0, 1.0, 0.0);
}

fn flora_quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn flora_cwbvh_intersect_splat48(
    ro: vec3<f32>,
    rd: vec3<f32>,
    node: FloraCwbvhSplatNode48,
) -> FloraSplatHitResult {
    var res: FloraSplatHitResult;
    res.hit = 0u;
    res.t = 0.0;
    res.opacity = 0.0;
    res.normal = vec3<f32>(0.0, 1.0, 0.0);

    let sx_sy = unpack2x16float(node.scale_opacity_fp16.x);
    let sz_op = unpack2x16float(node.scale_opacity_fp16.y);
    let opacity = clamp(sz_op.y, 0.0, 1.0);
    if (opacity < 1e-4) {
        return res;
    }

    let inv_scale = vec3<f32>(
        1.0 / max(sx_sy.x, 1e-4),
        1.0 / max(sx_sy.y, 1e-4),
        1.0 / max(sz_op.x, 1e-4),
    );
    let q = flora_unpack_quat_spz_10_10_10_2(node.quat_spz_1010102);
    let q_inv = vec4<f32>(-q.xyz, q.w);

    let o_local = flora_quat_rotate(q_inv, ro - node.pos) * inv_scale;
    let d_local = flora_quat_rotate(q_inv, rd) * inv_scale;
    let dd = dot(d_local, d_local);
    if (dd < 1e-8) {
        return res;
    }
    let t_star = -dot(o_local, d_local) / dd;
    if (t_star <= 0.0) {
        return res;
    }
    let closest = o_local + d_local * t_star;
    let dist_sq = dot(closest, closest);
    if (dist_sq > 9.0) {
        return res;
    }
    let hit_opacity = opacity * exp(-0.5 * dist_sq);
    if (hit_opacity < 0.01) {
        return res;
    }
    var normal = flora_unpack_oct_normal_snorm16x2(node.normal_oct_snorm16x2);
    if (dot(normal, rd) > 0.0) {
        normal = -normal;
    }
    res.hit = 1u;
    res.t = t_star;
    res.opacity = hit_opacity;
    res.normal = normal;
    return res;
}

fn flora_smoothstep_safe(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 <= edge0) {
        return select(0.0, 1.0, x >= edge0);
    }
    let t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn flora_morph_tier_weights(
    splat_morph_start_m: f32,
    splat_morph_end_m: f32,
    far_aggregate_start_m: f32,
    dist_m: f32,
) -> vec3<f32> {
    let d = max(dist_m, 0.0);
    let to_splat = flora_smoothstep_safe(splat_morph_start_m, splat_morph_end_m, d);
    let far_start = max(far_aggregate_start_m, splat_morph_end_m);
    let far_span = max(splat_morph_end_m - splat_morph_start_m, 1.0);
    let to_far = flora_smoothstep_safe(far_start, far_start + far_span, d);
    let mesh_w = 1.0 - to_splat;
    let splat_w = to_splat * (1.0 - to_far);
    let far_w = to_splat * to_far;
    return vec3<f32>(mesh_w, splat_w, far_w);
}
"#;

// ============================================================================
// 4. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;
    use std::mem::offset_of;
    use wgpu::naga::{
        TypeInner,
        front::wgsl as naga_wgsl,
        proc::{GlobalCtx, Layouter},
        valid::{Capabilities, ValidationFlags, Validator},
    };

    fn make_test_splat(pos: Vec3, quat: Quat, scale: Vec3, opacity: f32, normal: Vec3) -> FloraCwbvhSplatNode48 {
        FloraCwbvhSplatNode48::new(
            pos,
            quat,
            scale,
            opacity,
            [0.2, 0.45, 0.12],
            normal,
            [0.55, 0.0, 0.15, 0.85],
            7,
            [0.0, 0.0, 0.0],
            0x0010_0201,
        )
    }

    fn wgsl_struct_layout(module: &wgpu::naga::Module, name: &str) -> (u32, Vec<(String, u32)>) {
        let mut layouter = Layouter::default();
        let gctx = GlobalCtx {
            types: &module.types,
            constants: &module.constants,
            overrides: &module.overrides,
            global_expressions: &module.global_expressions,
        };
        layouter.update(gctx).expect("naga layouter update");
        for (handle, ty) in module.types.iter() {
            if ty.name.as_deref() == Some(name)
                && let TypeInner::Struct { members, .. } = &ty.inner
            {
                let offsets = members
                    .iter()
                    .map(|m| (m.name.clone().unwrap_or_default(), m.offset))
                    .collect();
                return (layouter[handle].size, offsets);
            }
        }
        panic!("WGSL struct `{name}` not found");
    }

    #[test]
    fn abi_sizes_match_48b_and_64b() {
        assert_eq!(size_of::<FloraCwbvhSplatNode48>(), 48);
        assert_eq!(align_of::<FloraCwbvhSplatNode48>(), 16);
        assert_eq!(offset_of!(FloraCwbvhSplatNode48, pos), 0);
        assert_eq!(offset_of!(FloraCwbvhSplatNode48, quat_spz_1010102), 12);
        assert_eq!(offset_of!(FloraCwbvhSplatNode48, scale_opacity_fp16), 16);
        assert_eq!(offset_of!(FloraCwbvhSplatNode48, albedo_r11g11b10f), 24);
        assert_eq!(offset_of!(FloraCwbvhSplatNode48, normal_oct_snorm16x2), 28);
        assert_eq!(offset_of!(FloraCwbvhSplatNode48, pbr_u8x4), 32);
        assert_eq!(offset_of!(FloraCwbvhSplatNode48, cluster_binding_idx), 36);
        assert_eq!(offset_of!(FloraCwbvhSplatNode48, emissive_r11g11b10f), 40);
        assert_eq!(offset_of!(FloraCwbvhSplatNode48, flags_lod), 44);

        assert_eq!(size_of::<FloraOmm256Mask64>(), 64);
        assert_eq!(align_of::<FloraOmm256Mask64>(), 16);
        assert_eq!(offset_of!(FloraOmm256Mask64, words), 0);
    }

    #[test]
    fn omm256_lookup_and_skip_ratio_on_sparse_mask() {
        // Bijectivity & exact agreement with foreplay_core::omm_impostor::bary_to_microtri_256_cpu
        let mut seen = [false; FLORA_OMM256_MICROTRI_COUNT];
        for idx in 0..256u32 {
            let bary = foreplay_core::omm_impostor::microtri_256_index_to_bary_center(idx);
            let mapped = bary_to_microtri_256(bary[1], bary[2]);
            let core_mapped = foreplay_core::omm_impostor::bary_to_microtri_256_cpu(bary);
            assert_eq!(mapped, idx);
            assert_eq!(mapped, core_mapped);
            assert!(!seen[mapped as usize]);
            seen[mapped as usize] = true;
        }
        assert!(seen.iter().all(|&v| v));

        // Build a realistic sparse leaf mask: 140 Transparent, 48 Opaque, 60 AlphaTest, 8 Unknown(3)
        let mut mask = FloraOmm256Mask64::all_transparent();
        for idx in 140..188u32 {
            mask.set_raw(idx, 1);
        }
        for idx in 188..248u32 {
            mask.set_raw(idx, 2);
        }
        for idx in 248..256u32 {
            mask.set_raw(idx, 3);
        }

        // Exact 0 / 1 / 2 / 3->2 state recovery
        for &(idx, expected) in &[
            (0u32, FloraOmm256State::Transparent),
            (139, FloraOmm256State::Transparent),
            (140, FloraOmm256State::Opaque),
            (187, FloraOmm256State::Opaque),
            (188, FloraOmm256State::AlphaTest),
            (247, FloraOmm256State::AlphaTest),
            (248, FloraOmm256State::AlphaTest), // raw 3 folds to AlphaTest
            (255, FloraOmm256State::AlphaTest), // raw 3 folds to AlphaTest
        ] {
            let bary = foreplay_core::omm_impostor::microtri_256_index_to_bary_center(idx);
            assert_eq!(omm256_lookup(&mask, bary[1], bary[2]), expected);
        }

        // Sparse skip ratio: (140 + 48) / 256 = 0.734375 > 0.50
        let skip = omm256_skip_ratio(&mask);
        assert!(skip > 0.50, "expected sparse leaf skip ratio > 0.50, got {skip}");
        assert!((skip - (188.0 / 256.0)).abs() < 1e-6);

        // NaN / out-of-range coordinates remain safe
        let _ = omm256_lookup(&mask, f32::NAN, f32::NEG_INFINITY);
        let _ = omm256_lookup(&mask, f32::INFINITY, 2.0);
    }

    #[test]
    fn anisotropic_splat_hit_miss_and_transmittance() {
        let splat = make_test_splat(
            Vec3::new(0.0, 0.0, -10.0),
            Quat::IDENTITY,
            Vec3::new(1.0, 1.0, 1.0),
            0.6,
            Vec3::Z,
        );
        let (center, radii, opacity) = decode_splat_sphere_and_opacity(&splat);
        assert!((center - Vec3::new(0.0, 0.0, -10.0)).length() < 1e-5);
        assert!((radii - Vec3::ONE).length() < 1e-2);
        assert!((opacity - 0.6).abs() < 1e-2);

        let hit = intersect_anisotropic_splat48(Vec3::ZERO, Vec3::NEG_Z, &splat)
            .expect("center ray should hit");
        assert!((hit.t - 10.0).abs() < 1e-4);
        assert!((hit.opacity - 0.6).abs() < 1e-2);
        assert!(hit.normal.dot(Vec3::NEG_Z) <= 0.0);

        // Behind camera and NaN rays miss cleanly
        assert!(intersect_anisotropic_splat48(Vec3::new(0.0, 0.0, -20.0), Vec3::NEG_Z, &splat).is_none());
        assert!(intersect_anisotropic_splat48(Vec3::NAN, Vec3::NEG_Z, &splat).is_none());
        assert!(intersect_anisotropic_splat48(Vec3::ZERO, Vec3::NAN, &splat).is_none());

        // Anisotropic rotation check: long axis (X=2.0) rotated +90 deg around Y -> Z axis
        let aniso = make_test_splat(
            Vec3::ZERO,
            Quat::from_rotation_y(FRAC_PI_2),
            Vec3::new(2.0, 0.25, 0.25),
            0.8,
            Vec3::Y,
        );
        assert!(intersect_anisotropic_splat48(Vec3::new(0.0, 5.0, 1.0), Vec3::NEG_Y, &aniso).is_some());
        assert!(intersect_anisotropic_splat48(Vec3::new(1.0, 5.0, 0.0), Vec3::NEG_Y, &aniso).is_none());

        // Unsorted bundle transmittance accumulation + early-out
        let bundle = [
            make_test_splat(Vec3::new(0.0, 0.0, -12.0), Quat::IDENTITY, Vec3::ONE, 0.5, Vec3::Z),
            make_test_splat(Vec3::new(0.0, 0.0, -4.0), Quat::IDENTITY, Vec3::ONE, 0.5, Vec3::Z),
            make_test_splat(Vec3::new(0.0, 0.0, -8.0), Quat::IDENTITY, Vec3::ONE, 0.5, Vec3::Z),
        ];
        let (nearest_t, acc_alpha) = trace_splat_bundle(Vec3::ZERO, Vec3::NEG_Z, 50.0, &bundle, 0.01);
        assert!((nearest_t - 4.0).abs() < 1e-4);
        assert!((acc_alpha - 0.875).abs() < 1e-2, "expected 1 - 0.5^3 = 0.875, got {acc_alpha}");

        let (_, early_alpha) = trace_splat_bundle(Vec3::ZERO, Vec3::NEG_Z, 50.0, &bundle, 0.30);
        assert!((early_alpha - 0.75).abs() < 1e-2, "expected early-out 1 - 0.5^2 = 0.75, got {early_alpha}");

        let (miss_t, miss_alpha) = trace_splat_bundle(Vec3::ZERO, Vec3::NEG_Z, 25.0, &[], 0.02);
        assert!((miss_t - 25.0).abs() < 1e-5);
        assert_eq!(miss_alpha, 0.0);
    }

    #[test]
    fn morph_tier_weights_sum_to_one_and_are_monotonic() {
        let cfg = FloraCwbvhBridgeConfig::default();
        let mut prev = morph_tier_weights(&cfg, 0.0);
        assert!((prev[0] - 1.0).abs() < 1e-6);
        assert_eq!(prev[1], 0.0);
        assert_eq!(prev[2], 0.0);

        for step in 1..=100 {
            let d = step as f32 * 5.0;
            let w = morph_tier_weights(&cfg, d);
            for c in w {
                assert!(c.is_finite() && (0.0..=1.0).contains(&c));
            }
            let sum = w[0] + w[1] + w[2];
            assert!((sum - 1.0).abs() < 1e-5, "weights at {d}m summed to {sum}");
            assert!(w[0] <= prev[0] + 1e-6, "mesh weight increased at {d}m");
            assert!(w[2] >= prev[2] - 1e-6, "far weight decreased at {d}m");
            prev = w;
        }

        let mid = morph_tier_weights(&cfg, 250.0);
        assert!((mid[1] - 1.0).abs() < 1e-5);
        assert!((prev[2] - 1.0).abs() < 1e-5);

        let nan_w = morph_tier_weights(&cfg, f32::NAN);
        assert!(((nan_w[0] + nan_w[1] + nan_w[2]) - 1.0).abs() < 1e-5);

        let deg_cfg = FloraCwbvhBridgeConfig {
            splat_morph_start_m: 100.0,
            splat_morph_end_m: 100.0,
            far_aggregate_start_m: 50.0,
            ..cfg
        };
        let deg_w = morph_tier_weights(&deg_cfg, 120.0);
        assert!(((deg_w[0] + deg_w[1] + deg_w[2]) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn wgsl_bridge_parses_with_naga_or_wgpu() {
        let module = naga_wgsl::parse_str(WGSL_FLORA_CWBVH_BRIDGE)
            .unwrap_or_else(|e| panic!("WGSL_FLORA_CWBVH_BRIDGE parse failed: {e}"));
        // `flora_cwbvh_intersect_splat48` calls core WGSL `unpack2x16float`; wgpu enables
        // `SHADER_FLOAT16_IN_FLOAT32` for pipelines, matching `causal_matsynth` / `gpu_visbuf_3dgs_sr`.
        Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16_IN_FLOAT32)
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL_FLORA_CWBVH_BRIDGE validation failed: {e:?}"));

        let (node_size, node_offsets) = wgsl_struct_layout(&module, "FloraCwbvhSplatNode48");
        assert_eq!(node_size, 48);
        assert_eq!(
            node_offsets,
            vec![
                ("pos".to_string(), 0),
                ("quat_spz_1010102".to_string(), 12),
                ("scale_opacity_fp16".to_string(), 16),
                ("albedo_r11g11b10f".to_string(), 24),
                ("normal_oct_snorm16x2".to_string(), 28),
                ("pbr_u8x4".to_string(), 32),
                ("cluster_binding_idx".to_string(), 36),
                ("emissive_r11g11b10f".to_string(), 40),
                ("flags_lod".to_string(), 44),
            ]
        );

        let (mask_size, mask_offsets) = wgsl_struct_layout(&module, "FloraOmm256Mask64");
        assert_eq!(mask_size, 64);
        assert_eq!(mask_offsets, vec![("words".to_string(), 0)]);
    }
}
