// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Deferred G-Buffer Octahedral Impostor Baker & `< 1%` Brightness-Matched
//! Runtime Shader (`foreplay-render::crowd_impostor`, `MPL-2.0`, `xirtus/Foreplay#1056`).
//!
//! Provides `#![forbid(unsafe_code)]` GPU primitives ready for `S4` to compose
//! directly into a unified depth-tested Metal / Vulkan / DX12 / WebGPU render pass:
//! - [`CROWD_SHARED_LIGHTING_WGSL`] & [`CrowdLightingUniforms`]: single source of
//!   truth `shade_crowd_surface(...)` shared identically by both 3D skinned tiers
//!   (`HeroLod0` / `NearLod1` / `CrowdLod2`) and octahedral impostors (`ImpostorLod3`),
//!   guaranteeing `< 1%` brightness parity by construction.
//! - [`CROWD_BLUE_NOISE_WGSL`]: R2 low-discrepancy stochastic LOD cross-fade masks
//!   matching [`crate::arbor_nanite_gpu::blue_noise_lod_transition`] and
//!   `foreplay_persona::crowd_lod::blue_noise_lod_transition` with complementary
//!   `[0..blend_t)` vs `[blend_t..1)` partitions.
//! - [`CrowdImpostorAtlas`]: hardware GPU deferred G-buffer baker producing two
//!   `512×512` `RGBA8Unorm` `Texture2DArray`s (`albedo_alpha_tex` and `normal_mat_tex`)
//!   with `8×8 = 64` upper-hemisphere octahedral views (`64×64` px/tile) × `4` stride
//!   phases per archetype, `4×4` supersampled anti-aliased coverage (`2048×2048` scratch),
//!   and tile-clamped `2 px` edge dilation for zero dark-edge filtering bleed.
//! - [`CrowdImpostorPipeline`] & [`CrowdImpostorInstanceGpu`]: single-draw instanced
//!   and GPU indirect-draw billboard pipeline with AccuTile-style conservative tight
//!   silhouette quads, `48 B` `fp16`-packed instance payloads, pre-blended single-shade
//!   G-buffer evaluation with tap-weight pruning, per-instance `GENNY` skin/hair/cloth
//!   tinting, and exact shared relighting.

#![forbid(unsafe_code)]

use std::mem::size_of;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use foreplay_persona::crowd_archetype::{
    CrowdLodMesh, CrowdMaterialKind, CrowdPoseAtlas, FinishedArchetypeBank,
};
use foreplay_persona::crowd_lod::CrowdPersonDescriptor;

// ============================================================================
// Atlas Geometry & Baking Constants
// ============================================================================

/// Octahedral grid resolution per atlas layer (`8×8 = 64` upper-hemisphere views).
pub const OCT_GRID: u32 = 8;

/// Pixel resolution of each octahedral view tile (`64×64` px).
pub const CELL_PX: u32 = 64;

/// Pixel width and height of one `Texture2DArray` atlas layer (`8 × 64 = 512` px).
pub const ATLAS_LAYER_PX: u32 = OCT_GRID * CELL_PX;

/// Number of evenly-spaced stride phases baked per archetype across the walk cycle.
pub const ATLAS_PHASES: u32 = 4;

/// Default alpha cutoff threshold for impostor silhouette discard (`0.517`,
/// to which [`keep_coverage`] fits the alpha of every baked tile, so that each view keeps its area).
pub const DEFAULT_IMPOSTOR_ALPHA_CUTOFF: f32 = 0.517;

/// Supersampling factor used during the offscreen bake pass (`4×4` -> `2048×2048` scratch).
const BAKE_SUPERSAMPLE: u32 = 4;

/// Scratch texture dimension used temporarily during [`CrowdImpostorAtlas::bake`].
const BAKE_SCRATCH_PX: u32 = ATLAS_LAYER_PX * BAKE_SUPERSAMPLE;

// ============================================================================
// 1. Shared Relighting & Blue-Noise WGSL Core
// ============================================================================

/// `64`-byte 16-byte-aligned lighting uniform block shared between 3D crowd
/// skinned shaders (`S4`) and deferred octahedral impostors (`S3`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CrowdLightingUniforms {
    /// `xyz` = normalized direction toward the sun, `w` = sun radiance intensity.
    pub sun_dir_intensity: [f32; 4],
    /// `xyz` = linear-RGB sun color, `w` = ambient sky/ground hemisphere multiplier.
    pub sun_color_ambient: [f32; 4],
    /// `xyz` = linear-RGB sky zenith/hemisphere color, `w` = linear exposure multiplier.
    pub sky_color_exposure: [f32; 4],
    /// `xyz` = linear-RGB warm ground bounce color, `w` = reserved padding.
    pub ground_color_pad: [f32; 4],
}

const _: () = assert!(size_of::<CrowdLightingUniforms>() == 64);

impl Default for CrowdLightingUniforms {
    fn default() -> Self {
        let sun = normalize3([0.46, 0.72, 0.52]);
        Self {
            sun_dir_intensity: [sun[0], sun[1], sun[2], 1.15],
            sun_color_ambient: [1.0, 0.95, 0.88, 0.42],
            sky_color_exposure: [0.46, 0.62, 0.84, 1.0],
            ground_color_pad: [0.26, 0.22, 0.18, 0.0],
        }
    }
}

/// Shared WGSL relighting core combining Foreplay's real skin wrap/SSS + warm
/// sky bounce (`skin_light.wgsl`), dual-lobe anisotropic hair sun/sheen
/// (`hair_light.wgsl`), matte/velvet cloth shading with gait `cloth_fold`
/// normal modulation, and crisp corneal eye specular.
///
/// Exported `pub` so `S4`'s 3D skinned shader and `S3`'s deferred octahedral
/// impostor shader invoke the exact same `shade_crowd_surface(...)` function,
/// guaranteeing `< 1%` brightness parity by construction.
pub const CROWD_SHARED_LIGHTING_WGSL: &str = r#"
struct CrowdLightingUniforms {
    sun_dir_intensity: vec4<f32>,
    sun_color_ambient: vec4<f32>,
    sky_color_exposure: vec4<f32>,
    ground_color_pad: vec4<f32>,
};

fn crowd_skin_sun_nl(dye: vec3<f32>, nl: f32, open: f32) -> vec3<f32> {
    let far = vec3<f32>(0.34, 0.18, 0.12);
    let face = clamp((vec3<f32>(nl) + far) / (vec3<f32>(1.0) + far), vec3<f32>(0.0), vec3<f32>(1.0));
    let into = pow(vec3<f32>(clamp(open, 0.0, 1.0)), vec3<f32>(0.74, 0.97, 1.08));
    return dye * face * face / mix(vec3<f32>(1.0), face, 0.55) * into;
}

fn crowd_skin_sun(dye: vec3<f32>, n: vec3<f32>, l: vec3<f32>, open: f32) -> vec3<f32> {
    return crowd_skin_sun_nl(dye, dot(n, l), open);
}

fn crowd_skin_sky(dye: vec3<f32>, sky: vec3<f32>) -> vec3<f32> {
    let grey = vec3<f32>(dot(sky, vec3<f32>(0.30, 0.55, 0.15)));
    return dye * (mix(sky, grey, 0.45) * vec3<f32>(1.10, 0.98, 0.92) + vec3<f32>(0.17, 0.125, 0.10));
}

fn crowd_hair_sun_nl(dye: vec3<f32>, nl: f32, v: vec3<f32>, l: vec3<f32>, open: f32) -> vec3<f32> {
    let face = pow(clamp((nl + 0.45) / 1.45, 0.0, 1.0), 1.3);
    let deep = pow(max(dye, vec3<f32>(1e-4)), vec3<f32>(1.25));
    let through = 0.42 * (0.55 + 0.45 * clamp(nl + 0.4, 0.0, 1.0));
    let behind = 0.55 * pow(max(dot(-v, l), 0.0), 4.0) * open;
    return mix(deep * through, dye * face, open) + deep * behind;
}

fn crowd_hair_sun(dye: vec3<f32>, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, open: f32) -> vec3<f32> {
    return crowd_hair_sun_nl(dye, dot(n, l), v, l, open);
}

fn crowd_hair_shine(dye: vec3<f32>, along: vec3<f32>, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    let h = normalize(l + v);
    let a = dot(normalize(along - n * 0.10), h);
    let b = dot(normalize(along + n * 0.18), h);
    let seen = smoothstep(-0.25, 0.45, dot(n, l));
    let white = pow(max(1.0 - a * a, 0.0), 60.0) * 0.10;
    let own = pow(max(1.0 - b * b, 0.0), 12.0) * 0.45;
    return (vec3<f32>(white) + sqrt(max(dye, vec3<f32>(0.0))) * dye * own) * seen;
}

fn crowd_toksvig_spec(nh: f32, power: f32, r_coherence: f32) -> f32 {
    // Energy-conserving Toksvig Phong/Blinn-Phong normal-variance filtering:
    // spreads the specular lobe when r < 1 while preserving integrated lobe energy.
    let r = clamp(r_coherence, 0.15, 1.0);
    let sigma_factor = (1.0 - r) / r;
    let eff_power = power / (1.0 + power * sigma_factor);
    let norm_ratio = (eff_power + 2.0) / (power + 2.0);
    return pow(max(nh, 0.0), eff_power) * norm_ratio;
}

fn crowd_eval_sun_lobe(
    albedo: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    h: vec3<f32>,
    nl: f32,
    r_coherence: f32,
    mat_kind: u32,
    cloth_fold: f32,
    sun_rad: vec3<f32>,
) -> vec3<f32> {
    if (mat_kind == 0u) {
        let sun_term = crowd_skin_sun_nl(albedo, nl, 1.0) * sun_rad;
        let spec_vis = smoothstep(-0.1, 0.35, nl);
        let skin_spec = crowd_toksvig_spec(dot(n, h), 28.0, r_coherence) * 0.06 * spec_vis * sun_rad;
        return sun_term + skin_spec;
    } else if (mat_kind == 1u) {
        let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.92);
        let tang_raw = cross(cross(n, up_ref), n);
        let tang_len = length(tang_raw);
        let along = select(vec3<f32>(0.0, -1.0, 0.0), tang_raw / tang_len, tang_len > 1e-4);
        return (crowd_hair_sun_nl(albedo, nl, v, l, 1.0)
            + crowd_hair_shine(albedo, along, n, v, l) * mix(0.65, 1.0, r_coherence)) * sun_rad;
    } else if (mat_kind == 2u) {
        let nl_pos = max(nl, 0.0);
        let wrap = clamp((nl + 0.14) / 1.14, 0.0, 1.0);
        let nv_eff = clamp(dot(n, v), 0.0, 1.0);
        let grazing = pow(1.0 - nv_eff, 3.0);
        let cloth_sheen = (albedo * 0.55 + vec3<f32>(0.45)) * grazing * 0.10 * (0.25 + 0.75 * wrap);
        return (albedo * mix(nl_pos, wrap, 0.35) + cloth_sheen) * sun_rad;
    } else {
        let nl_pos = max(nl, 0.0);
        let cornea_spec = crowd_toksvig_spec(dot(n, h), 96.0, r_coherence) * 0.65 * smoothstep(-0.05, 0.25, nl);
        return (albedo * nl_pos + vec3<f32>(cornea_spec)) * sun_rad;
    }
}

fn shade_crowd_surface(
    albedo: vec3<f32>,
    world_n: vec3<f32>,
    view_dir: vec3<f32>,
    mat_kind: u32,
    cloth_fold: f32,
    light: CrowdLightingUniforms,
) -> vec3<f32> {
    let r_raw = length(world_n);
    let r = clamp(r_raw, 1e-4, 1.0);
    let n_unit = select(vec3<f32>(0.0, 1.0, 0.0), world_n / r_raw, r_raw > 1e-5);
    let v = normalize(view_dir);
    let l = normalize(light.sun_dir_intensity.xyz);
    let sun_rad = light.sun_color_ambient.xyz * max(light.sun_dir_intensity.w, 0.0);
    let amb_scale = max(light.sun_color_ambient.w, 0.0);
    let sky_col = light.sky_color_exposure.xyz * amb_scale;
    let ground_col = light.ground_color_pad.xyz * amb_scale;
    let h = normalize(l + v);

    // Deterministic cloth fold normal tilt applied identically for 3D and impostors.
    var n_eff = n_unit;
    if (mat_kind == 2u && abs(cloth_fold) > 1e-4) {
        let fold = clamp(cloth_fold, -0.35, 0.35);
        let ref_axis = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n_unit.y) > 0.90);
        let fold_tan = normalize(cross(ref_axis, n_unit));
        let fold_wave = sin(n_unit.x * 9.0 + n_unit.y * 13.0 + n_unit.z * 7.0) * fold;
        n_eff = normalize(n_unit + fold_tan * (fold_wave * 0.45));
    }

    // Hemisphere ambient uses the exact expected normal Y (`E[n_i.y] = r * n_eff.y`).
    let hemi = clamp((n_eff.y * r) * 0.5 + 0.5, 0.0, 1.0);
    let ambient_hemi = mix(ground_col, sky_col, hemi);
    let nv = clamp(dot(n_eff, v) * r, 0.0, 1.0);

    // Exact 3-point Gauss-Hermite vMF/Toksvig quadrature over the filtered normal distribution.
    // For unit 3D normals (`r >= 0.998`), `sigma == 0` and this executes a single zero-overhead eval.
    let nl_unit = dot(n_eff, l);
    var sun_lit = vec3<f32>(0.0);
    if (r >= 0.998) {
        sun_lit = crowd_eval_sun_lobe(albedo, n_eff, v, l, h, nl_unit, 1.0, mat_kind, cloth_fold, sun_rad);
    } else {
        // Compensate the ~1.2% 1-texel bilinear curvature shortening on smooth cylinders
        // while preserving true sub-texel micro-facet normal variance.
        let r_micro = min(r * 1.012, 1.0);
        let mu = r_micro * nl_unit;
        let variance = max(1.0 - r_micro * r_micro, 0.0);
        let sigma = sqrt(0.5 * variance * max(1.0 - nl_unit * nl_unit, 0.0));
        let spread = 1.7320508 * sigma;
        let s0 = crowd_eval_sun_lobe(albedo, n_eff, v, l, h, clamp(mu, -1.0, 1.0), r_micro, mat_kind, cloth_fold, sun_rad);
        let s1 = crowd_eval_sun_lobe(albedo, n_eff, v, l, h, clamp(mu - spread, -1.0, 1.0), r_micro, mat_kind, cloth_fold, sun_rad);
        let s2 = crowd_eval_sun_lobe(albedo, n_eff, v, l, h, clamp(mu + spread, -1.0, 1.0), r_micro, mat_kind, cloth_fold, sun_rad);
        sun_lit = s0 * (4.0 / 6.0) + (s1 + s2) * (1.0 / 6.0);
    }

    var sky_lit = vec3<f32>(0.0);
    if (mat_kind == 0u) {
        sky_lit = crowd_skin_sky(albedo, ambient_hemi);
    } else if (mat_kind == 1u) {
        sky_lit = albedo * (ambient_hemi * 0.85 + vec3<f32>(0.09, 0.08, 0.07));
    } else if (mat_kind == 2u) {
        sky_lit = albedo * (ambient_hemi + vec3<f32>(0.04, 0.038, 0.035));
    } else {
        let fresnel = pow(1.0 - nv, 4.0) * 0.14;
        sky_lit = albedo * (ambient_hemi + vec3<f32>(0.05)) + sky_col * fresnel;
    }

    let exposure = max(light.sky_color_exposure.w, 0.0);
    return max((sun_lit + sky_lit) * exposure, vec3<f32>(0.0));
}
"#;

/// Shared WGSL R2 blue-noise stochastic LOD cross-fade helpers matching
/// [`crate::arbor_nanite_gpu::blue_noise_lod_transition`] and
/// `foreplay_persona::crowd_lod::blue_noise_lod_transition`.
///
/// Complementary partition contract across any tier boundary `blend_t in [0, 1]`:
/// - Outgoing finer 3D tier (`S4`) keeps pixels where `crowd_dither_keep_primary(frag_xy, blend_t)`
///   is true (`r2 >= blend_t`, coverage `1 - blend_t`).
/// - Incoming coarser tier or impostor (`S3`) keeps pixels where
///   `crowd_dither_keep_secondary(frag_xy, blend_t)` (equivalently
///   `crowd_dither_keep_alpha(frag_xy, blend_t)`) is true (`r2 < blend_t`, coverage `blend_t`).
pub const CROWD_BLUE_NOISE_WGSL: &str = r#"
fn crowd_r2_blue_noise(px: vec2<u32>) -> f32 {
    return fract(f32(px.x) * 0.7548777 + f32(px.y) * 0.5698403);
}

fn blue_noise_lod_transition(px: vec2<u32>, blend_t: f32) -> bool {
    let t = clamp(blend_t, 0.0, 1.0);
    if (t <= 0.0) {
        return false;
    }
    if (t >= 1.0) {
        return true;
    }
    return t > crowd_r2_blue_noise(px);
}

fn crowd_dither_keep_primary(frag_xy: vec2<f32>, blend_t: f32) -> bool {
    if (blend_t <= 0.001) {
        return true;
    }
    if (blend_t >= 0.999) {
        return false;
    }
    return !blue_noise_lod_transition(vec2<u32>(frag_xy), blend_t);
}

fn crowd_dither_keep_secondary(frag_xy: vec2<f32>, blend_t: f32) -> bool {
    if (blend_t >= 0.999) {
        return true;
    }
    if (blend_t <= 0.001) {
        return false;
    }
    return blue_noise_lod_transition(vec2<u32>(frag_xy), blend_t);
}

fn crowd_dither_keep_alpha(frag_xy: vec2<f32>, lod_blend_alpha: f32) -> bool {
    if (lod_blend_alpha >= 0.999) {
        return true;
    }
    if (lod_blend_alpha <= 0.001) {
        return false;
    }
    return blue_noise_lod_transition(vec2<u32>(frag_xy), lod_blend_alpha);
}
"#;

// ============================================================================
// Upper-Hemisphere Y-Up Octahedral Mapping (CPU + WGSL Exact Parity)
// ============================================================================

/// Encodes an upper-hemisphere unit direction (`y >= 0`, clamped smoothly at the
/// horizon) into `[0, 1]^2` hemi-octahedral coordinates with 100% tile utilization.
#[inline]
#[must_use]
pub fn encode_hemi_octahedral_y_up(dir: [f32; 3]) -> [f32; 2] {
    let mut d = normalize3(dir);
    if d[1] < 0.0 {
        d[1] = 0.0;
        let xz_len = (d[0] * d[0] + d[2] * d[2]).sqrt();
        if xz_len > 1e-6 {
            d[0] /= xz_len;
            d[2] /= xz_len;
        } else {
            d = [0.0, 0.0, 1.0];
        }
    }
    let l1 = (d[0].abs() + d[1] + d[2].abs()).max(1e-8);
    let px = d[0] / l1;
    let pz = d[2] / l1;
    let u = ((px + pz) * 0.5 + 0.5).clamp(0.0, 1.0);
    let v = ((px - pz) * 0.5 + 0.5).clamp(0.0, 1.0);
    [u, v]
}

/// Decodes `[0, 1]^2` hemi-octahedral coordinates back into an upper-hemisphere
/// unit direction (`y >= 0`), exact inverse of [`encode_hemi_octahedral_y_up`].
#[inline]
#[must_use]
pub fn decode_hemi_octahedral_y_up(uv: [f32; 2]) -> [f32; 3] {
    let sx = uv[0].clamp(0.0, 1.0) * 2.0 - 1.0;
    let sy = uv[1].clamp(0.0, 1.0) * 2.0 - 1.0;
    let px = 0.5 * (sx + sy);
    let pz = 0.5 * (sx - sy);
    let py = (1.0 - px.abs() - pz.abs()).max(0.0);
    normalize3([px, py, pz])
}

/// Full-sphere Y-up octahedral encoding matching [`crate::arbor_nanite_gpu`] (`encode_octahedral_y_up`).
#[inline]
#[must_use]
pub fn encode_octahedral_y_up(dir: [f32; 3]) -> [f32; 2] {
    let d = normalize3(dir);
    let l1 = (d[0].abs() + d[1].abs() + d[2].abs()).max(1e-8);
    let mut ox = d[0] / l1;
    let mut oz = d[2] / l1;
    if d[1] < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sz = if oz >= 0.0 { 1.0 } else { -1.0 };
        let fx = (1.0 - oz.abs()) * sx;
        let fz = (1.0 - ox.abs()) * sz;
        ox = fx;
        oz = fz;
    }
    [(ox * 0.5 + 0.5).clamp(0.0, 1.0), (oz * 0.5 + 0.5).clamp(0.0, 1.0)]
}

// ============================================================================
// 2. Hardware Metal Deferred G-Buffer Octahedral Impostor Baker
// ============================================================================

/// Per-archetype framing and base albedo metadata recorded during [`CrowdImpostorAtlas::bake`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrowdImpostorArchetypeMeta {
    /// Vertical center of the bounding sphere in standing character space (meters above feet).
    pub center_y: f32,
    /// Bounding sphere radius enclosing all baked stride phases (meters).
    pub bounding_radius: f32,
    /// Conservative horizontal (XZ) silhouette radius across all baked stride phases (meters),
    /// used by the AccuTile-style tight impostor quad to eliminate empty-sky fragment overdraw.
    pub tight_xz_radius: f32,
    /// Conservative vertical half-height across all baked stride phases (meters).
    pub tight_y_radius: f32,
    /// Area-weighted mean unlit linear-RGB skin albedo baked into the atlas.
    pub base_skin_rgb: [f32; 3],
    /// Area-weighted mean unlit linear-RGB hair albedo baked into the atlas.
    pub base_hair_rgb: [f32; 3],
    /// Area-weighted mean unlit linear-RGB cloth albedo baked into the atlas.
    pub base_cloth_rgb: [f32; 3],
}

impl CrowdImpostorArchetypeMeta {
    /// Computes a safe multiplicative RGB tint factor mapping `base_rgb` to `target_rgb`.
    ///
    /// Returns `[1.0, 1.0, 1.0]` when `target_rgb == base_rgb`, clamping ratios safely
    /// to avoid amplification blowup on very dark source channels.
    #[inline]
    #[must_use]
    pub fn relative_tint(target_rgb: [f32; 3], base_rgb: [f32; 3]) -> [f32; 3] {
        [
            (target_rgb[0] / base_rgb[0].max(0.04)).clamp(0.18, 3.2),
            (target_rgb[1] / base_rgb[1].max(0.04)).clamp(0.18, 3.2),
            (target_rgb[2] / base_rgb[2].max(0.04)).clamp(0.18, 3.2),
        ]
    }
}

/// Compact `16`-byte GPU-side archetype bounding metadata uploaded for the runtime vertex shader.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct CrowdImpostorArchetypeGpu {
    /// `x = center_y`, `y = bounding_radius`, `z = tight_xz_radius`, `w = tight_y_radius`.
    center_y_radius_pad: [f32; 4],
}

const _: () = assert!(size_of::<CrowdImpostorArchetypeGpu>() == 16);

/// Packed `40`-byte vertex uploaded to the baker's reusable staging VBO.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct BakeVertexGpu {
    position: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
    mat_kind: u32,
}

const _: () = assert!(size_of::<BakeVertexGpu>() == 40);

/// `64`-byte orthographic octahedral camera descriptor for one of the `64` tiles.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct BakeViewGpu {
    right_pad: [f32; 4],
    up_pad: [f32; 4],
    view_pad: [f32; 4],
    center_radius: [f32; 4],
}

const _: () = assert!(size_of::<BakeViewGpu>() == 64);

/// Baked deferred G-buffer octahedral impostor atlas (`albedo_alpha_tex` + `normal_mat_tex`).
#[derive(Debug)]
pub struct CrowdImpostorAtlas {
    /// `Texture2DArray` (`512×512`, `layers = archetypes.len() * ATLAS_PHASES`, `Rgba8Unorm`):
    /// `rgb = unlit linear albedo` (2-px dilated), `a = antialiased silhouette coverage`.
    pub albedo_alpha_tex: wgpu::Texture,
    /// `D2Array` view over [`Self::albedo_alpha_tex`].
    pub albedo_alpha_view: wgpu::TextureView,
    /// `Texture2DArray` (`512×512`, `layers = archetypes.len() * ATLAS_PHASES`, `Rgba8Unorm`):
    /// `rgb = local-space unit normal * 0.5 + 0.5` (2-px dilated), `a = material_kind / 3.0`.
    pub normal_mat_tex: wgpu::Texture,
    /// `D2Array` view over [`Self::normal_mat_tex`].
    pub normal_mat_view: wgpu::TextureView,
    /// Cached CPU RGBA8 texels for layer 0 (`albedo_alpha_width × albedo_alpha_height × 4` bytes),
    /// populated during [`Self::bake`] after coverage fitting.
    pub albedo_alpha_rgba: Vec<u8>,
    /// Pixel width of [`Self::albedo_alpha_rgba`] (`ATLAS_LAYER_PX` = `512`).
    pub albedo_alpha_width: u32,
    /// Pixel height of [`Self::albedo_alpha_rgba`] (`ATLAS_LAYER_PX` = `512`).
    pub albedo_alpha_height: u32,
    /// Per-archetype framing and base albedo metadata.
    pub archetypes: Vec<CrowdImpostorArchetypeMeta>,
    /// GPU storage buffer holding [`CrowdImpostorArchetypeGpu`] entries.
    archetype_meta_buffer: wgpu::Buffer,
    /// Total array layers (`archetypes.len() * ATLAS_PHASES`).
    pub layer_count: u32,
    /// Gait cycle baked into the `ATLAS_PHASES` layers.
    pub gait_cycle: u8,
    /// Total persistent GPU VRAM consumed by both `Texture2DArray`s + metadata buffer (bytes).
    pub vram_bytes: u64,
    /// Measured wall-clock bake time (milliseconds) including GPU queue submission & completion.
    pub bake_ms: f64,
}

impl CrowdImpostorAtlas {
    /// Bakes all archetypes in `bank` across `ATLAS_PHASES` evenly-spaced stride phases
    /// of `gait_cycle` into hardware `Texture2DArray` deferred G-buffers (`albedo_alpha_tex`
    /// + `normal_mat_tex`) with `4×4` supersampled coverage (`2048×2048` scratch) and
    /// `2 px` tile-clamped edge dilation, batching all phases per archetype into one submit.
    #[must_use]
    pub fn bake(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bank: &FinishedArchetypeBank,
        pose_atlas: &CrowdPoseAtlas,
        gait_cycle: u8,
    ) -> Self {
        assert!(
            !bank.archetypes.is_empty(),
            "CrowdImpostorAtlas::bake requires at least one archetype in FinishedArchetypeBank"
        );
        let t_start = Instant::now();

        let arch_count = bank.archetypes.len();
        let layer_count = (arch_count as u32) * ATLAS_PHASES;

        let array_extent = wgpu::Extent3d {
            width: ATLAS_LAYER_PX,
            height: ATLAS_LAYER_PX,
            depth_or_array_layers: layer_count,
        };
        let array_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC;

        let albedo_alpha_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("crowd_impostor_albedo_alpha_array"),
            size: array_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: array_usage,
            view_formats: &[],
        });
        let normal_mat_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("crowd_impostor_normal_mat_array"),
            size: array_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: array_usage,
            view_formats: &[],
        });

        let albedo_alpha_view = albedo_alpha_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("crowd_impostor_albedo_alpha_array_view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let normal_mat_view = normal_mat_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("crowd_impostor_normal_mat_array_view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        // Temporary 4x4 supersampled scratch targets + 512x512 pre-dilation pair dropped at end of bake().
        let scratch_extent = wgpu::Extent3d {
            width: BAKE_SCRATCH_PX,
            height: BAKE_SCRATCH_PX,
            depth_or_array_layers: 1,
        };
        let resolved_extent = wgpu::Extent3d {
            width: ATLAS_LAYER_PX,
            height: ATLAS_LAYER_PX,
            depth_or_array_layers: 1,
        };
        let scratch_albedo = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("crowd_impostor_scratch_albedo"),
            size: scratch_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let scratch_normal = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("crowd_impostor_scratch_normal"),
            size: scratch_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let scratch_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("crowd_impostor_scratch_depth"),
            size: scratch_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let mid_albedo = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("crowd_impostor_mid_albedo"),
            size: resolved_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let mid_normal = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("crowd_impostor_mid_normal"),
            size: resolved_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let scratch_albedo_view = scratch_albedo.create_view(&wgpu::TextureViewDescriptor::default());
        let scratch_normal_view = scratch_normal.create_view(&wgpu::TextureViewDescriptor::default());
        let scratch_depth_view = scratch_depth.create_view(&wgpu::TextureViewDescriptor::default());
        let mid_albedo_view = mid_albedo.create_view(&wgpu::TextureViewDescriptor::default());
        let mid_normal_view = mid_normal.create_view(&wgpu::TextureViewDescriptor::default());

        // Create temporary bake & downsample+dilate pipelines.
        let bake_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("crowd_impostor_bake_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CROWD_IMPOSTOR_BAKE_WGSL.into()),
        });
        let dilate_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("crowd_impostor_dilate_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CROWD_IMPOSTOR_DILATE_WGSL.into()),
        });

        let bake_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("crowd_impostor_bake_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bake_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("crowd_impostor_bake_pl"),
            bind_group_layouts: &[Some(&bake_bgl)],
            immediate_size: 0,
        });
        let bake_vbo_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<BakeVertexGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 36,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Uint32,
                },
            ],
        };
        let bake_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("crowd_impostor_bake_pipeline"),
            layout: Some(&bake_pl),
            vertex: wgpu::VertexState {
                module: &bake_sm,
                entry_point: Some("vs_bake"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(bake_vbo_layout)],
            },
            fragment: Some(wgpu::FragmentState {
                module: &bake_sm,
                entry_point: Some("fs_bake"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let dilate_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("crowd_impostor_dilate_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let dilate_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("crowd_impostor_dilate_pl"),
            bind_group_layouts: &[Some(&dilate_bgl)],
            immediate_size: 0,
        });
        let downsample_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("crowd_impostor_downsample_pipeline"),
            layout: Some(&dilate_pl),
            vertex: wgpu::VertexState {
                module: &dilate_sm,
                entry_point: Some("vs_fullscreen"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &dilate_sm,
                entry_point: Some("fs_downsample_4x4"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let dilate_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("crowd_impostor_dilate_pipeline"),
            layout: Some(&dilate_pl),
            vertex: wgpu::VertexState {
                module: &dilate_sm,
                entry_point: Some("vs_fullscreen"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &dilate_sm,
                entry_point: Some("fs_dilate_2px"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let downsample_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("crowd_impostor_downsample_bg"),
            layout: &dilate_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&scratch_albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&scratch_normal_view),
                },
            ],
        });
        let dilate_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("crowd_impostor_dilate_bg"),
            layout: &dilate_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&mid_albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&mid_normal_view),
                },
            ],
        });

        // Reusable staging buffers sized to the largest archetype mesh in the bank.
        let max_verts = bank
            .archetypes
            .iter()
            .map(|a| a.near_lod1.vertices.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let max_indices = bank
            .archetypes
            .iter()
            .map(|a| a.near_lod1.indices.len())
            .max()
            .unwrap_or(3)
            .max(3);

        let vbo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_impostor_bake_vbo"),
            size: (max_verts * ATLAS_PHASES as usize * size_of::<BakeVertexGpu>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ibo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_impostor_bake_ibo"),
            size: (max_indices * size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let views_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_impostor_bake_views"),
            size: ((OCT_GRID * OCT_GRID) as usize * size_of::<BakeViewGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bake_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("crowd_impostor_bake_bg"),
            layout: &bake_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: views_buf.as_entire_binding(),
            }],
        });

        let mut archetypes = Vec::with_capacity(arch_count);
        let mut gpu_meta = Vec::with_capacity(arch_count);
        let mut staging_verts = Vec::with_capacity(max_verts);
        let tile_scratch_px = CELL_PX * BAKE_SUPERSAMPLE;

        for (arch_idx, arch) in bank.archetypes.iter().enumerate() {
            let mesh = &arch.near_lod1;
            let [base_skin_rgb, base_hair_rgb, base_cloth_rgb] = compute_base_material_albedos(mesh);

            // Skin all ATLAS_PHASES first so center_y and bounding_radius tightly enclose every stride pose.
            let mut skinned_phases: Vec<(Vec<[f32; 3]>, Vec<[f32; 3]>)> =
                Vec::with_capacity(ATLAS_PHASES as usize);
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for phase_idx in 0..ATLAS_PHASES {
                let phase = phase_idx as f32 / ATLAS_PHASES as f32;
                let (pos, nrm) = pose_atlas.skin_mesh_cpu(mesh, gait_cycle, phase);
                for p in &pos {
                    min_y = min_y.min(p[1]);
                    max_y = max_y.max(p[1]);
                }
                skinned_phases.push((pos, nrm));
            }
            if !min_y.is_finite() || !max_y.is_finite() {
                min_y = 0.0;
                max_y = arch.height_m.max(1.7);
            }
            let center_y = 0.5 * (min_y + max_y);
            let mut max_r_sq = 0.0_f32;
            let mut max_xz_r_sq = 0.0_f32;
            let mut max_y_abs = 0.0_f32;
            for (pos, _) in &skinned_phases {
                for p in pos {
                    let dx = p[0];
                    let dy = p[1] - center_y;
                    let dz = p[2];
                    let xz_sq = dx * dx + dz * dz;
                    max_xz_r_sq = max_xz_r_sq.max(xz_sq);
                    max_y_abs = max_y_abs.max(dy.abs());
                    max_r_sq = max_r_sq.max(xz_sq + dy * dy);
                }
            }
            // Small 3% margin keeps toes & crown strictly inside [1..CELL_PX-1] of every tile.
            let bounding_radius = (max_r_sq.sqrt() * 1.03).max(0.25);
            // Conservative tight cylinder bounds + 3.5%R slack covering 2-px dilation & bilinear filter.
            let tight_xz_radius = (max_xz_r_sq.sqrt() * 1.06 + 0.035 * bounding_radius)
                .clamp(0.25, bounding_radius);
            let tight_y_radius = (max_y_abs * 1.05 + 0.035 * bounding_radius)
                .clamp(0.25, bounding_radius);

            archetypes.push(CrowdImpostorArchetypeMeta {
                center_y,
                bounding_radius,
                tight_xz_radius,
                tight_y_radius,
                base_skin_rgb,
                base_hair_rgb,
                base_cloth_rgb,
            });
            gpu_meta.push(CrowdImpostorArchetypeGpu {
                center_y_radius_pad: [center_y, bounding_radius, tight_xz_radius, tight_y_radius],
            });

            // Upload the 64 upper-hemisphere octahedral camera frames for this archetype.
            let views = build_octahedral_bake_views(center_y, bounding_radius);
            queue.write_buffer(&views_buf, 0, bytemuck::cast_slice(&views));
            queue.write_buffer(&ibo, 0, bytemuck::cast_slice(&mesh.indices));

            let index_count = mesh.indices.len() as u32;
            let vert_count = mesh.vertices.len();
            staging_verts.clear();
            staging_verts.reserve(vert_count * ATLAS_PHASES as usize);
            for (positions, normals) in &skinned_phases {
                for ((v, &pos), &nrm) in mesh.vertices.iter().zip(positions).zip(normals) {
                    staging_verts.push(BakeVertexGpu {
                        position: pos,
                        normal: normalize3(nrm),
                        color: v.color,
                        mat_kind: v.material_kind.min(3),
                    });
                }
            }
            queue.write_buffer(&vbo, 0, bytemuck::cast_slice(&staging_verts));

            // Batch all ATLAS_PHASES passes for this archetype into one single CommandEncoder & submit.
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("crowd_impostor_bake_arch_encoder"),
            });
            for phase_idx in 0..ATLAS_PHASES {
                let base_vertex = (phase_idx as usize * vert_count) as i32;
                let layer = (arch_idx as u32) * ATLAS_PHASES + phase_idx;
                let dst_albedo_view = albedo_alpha_tex.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("crowd_impostor_dst_albedo_layer"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                });
                let dst_normal_view = normal_mat_tex.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("crowd_impostor_dst_normal_layer"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                });

                // Pass 1: Render 64 orthographic upper-hemisphere views into 2048x2048 scratch.
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("crowd_impostor_bake_64views_pass"),
                        color_attachments: &[
                            Some(wgpu::RenderPassColorAttachment {
                                view: &scratch_albedo_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: &scratch_normal_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color {
                                        r: 0.5,
                                        g: 1.0,
                                        b: 0.5,
                                        a: 0.0,
                                    }),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                        ],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &scratch_depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                store: wgpu::StoreOp::Discard,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(&bake_pipeline);
                    pass.set_bind_group(0, &bake_bg, &[]);
                    pass.set_vertex_buffer(0, vbo.slice(..));
                    pass.set_index_buffer(ibo.slice(..), wgpu::IndexFormat::Uint32);

                    for view_idx in 0..(OCT_GRID * OCT_GRID) {
                        let ix = view_idx % OCT_GRID;
                        let iy = view_idx / OCT_GRID;
                        let vx = ix * tile_scratch_px;
                        let vy = iy * tile_scratch_px;
                        pass.set_viewport(
                            vx as f32,
                            vy as f32,
                            tile_scratch_px as f32,
                            tile_scratch_px as f32,
                            0.0,
                            1.0,
                        );
                        pass.set_scissor_rect(vx, vy, tile_scratch_px, tile_scratch_px);
                        pass.draw_indexed(0..index_count, base_vertex, view_idx..(view_idx + 1));
                    }
                }

                // Pass 2a: 4x4 antialiased downsample (2048 -> 512) preserving sub-texel normal coherence.
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("crowd_impostor_downsample_4x4_pass"),
                        color_attachments: &[
                            Some(wgpu::RenderPassColorAttachment {
                                view: &mid_albedo_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: &mid_normal_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color {
                                        r: 0.5,
                                        g: 1.0,
                                        b: 0.5,
                                        a: 0.0,
                                    }),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                        ],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(&downsample_pipeline);
                    pass.set_bind_group(0, &downsample_bg, &[]);
                    pass.draw(0..3, 0..1);
                }

                // Pass 2b: 2-px tile-clamped edge dilation into final 512x512 atlas layer.
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("crowd_impostor_dilate_2px_pass"),
                        color_attachments: &[
                            Some(wgpu::RenderPassColorAttachment {
                                view: &dst_albedo_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: &dst_normal_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color {
                                        r: 0.5,
                                        g: 1.0,
                                        b: 0.5,
                                        a: 0.0,
                                    }),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                        ],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(&dilate_pipeline);
                    pass.set_bind_group(0, &dilate_bg, &[]);
                    pass.draw(0..3, 0..1);
                }
            }
            queue.submit(Some(encoder.finish()));
        }

        // Wait for GPU completion so `bake_ms` reflects true hardware Metal bake time.
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });

        // (A web page cannot wait for the GPU to hand memory back.)
        #[cfg(not(target_arch = "wasm32"))]
        let albedo_alpha_rgba = keep_coverage(device, queue, &albedo_alpha_tex, layer_count);
        #[cfg(target_arch = "wasm32")]
        let albedo_alpha_rgba = Vec::new();

        let meta_bytes = (gpu_meta.len() * size_of::<CrowdImpostorArchetypeGpu>()) as u64;
        let archetype_meta_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_impostor_archetype_meta_buf"),
            size: meta_bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&archetype_meta_buffer, 0, bytemuck::cast_slice(&gpu_meta));

        let tex_bytes_each =
            u64::from(ATLAS_LAYER_PX) * u64::from(ATLAS_LAYER_PX) * 4 * u64::from(layer_count);
        let vram_bytes = tex_bytes_each * 2 + meta_bytes;
        let bake_ms = t_start.elapsed().as_secs_f64() * 1_000.0;

        Self {
            albedo_alpha_tex,
            albedo_alpha_view,
            normal_mat_tex,
            normal_mat_view,
            albedo_alpha_rgba,
            albedo_alpha_width: ATLAS_LAYER_PX,
            albedo_alpha_height: ATLAS_LAYER_PX,
            archetypes,
            archetype_meta_buffer,
            layer_count,
            gait_cycle,
            vram_bytes,
            bake_ms,
        }
    }

    /// Number of baked archetypes in this atlas.
    #[inline]
    #[must_use]
    pub fn archetype_count(&self) -> u32 {
        self.archetypes.len() as u32
    }

    /// Builds a coverage-preserving RGBA8 mipmap pyramid from the baked layer-0
    /// albedo/coverage atlas ([`Self::albedo_alpha_rgba`]) via
    /// [`crate::coverage_mips::build_coverage_preserving_mips`].
    pub fn build_albedo_coverage_mips(
        &self,
        cfg: &crate::coverage_mips::CoverageMipConfig,
    ) -> Result<Vec<crate::coverage_mips::MipLevelRgba8>, String> {
        if self.albedo_alpha_rgba.is_empty() {
            return Err("CrowdImpostorAtlas has no CPU RGBA8 albedo buffer".to_owned());
        }
        crate::coverage_mips::build_coverage_preserving_mips(
            &self.albedo_alpha_rgba,
            self.albedo_alpha_width,
            self.albedo_alpha_height,
            cfg,
        )
    }
}

/// Share of a tile that is drawn when its alpha, read between texels as the sampler does, is cut
/// at `cut`.
#[cfg(not(target_arch = "wasm32"))]
fn drawn_share(alpha: &[f32], cut: f32) -> f32 {
    const FINE: usize = 4;
    let n = CELL_PX as usize;
    let mut many = 0usize;
    for y in 0..n - 1 {
        for x in 0..n - 1 {
            let [a, b, c, d] = [alpha[y * n + x], alpha[y * n + x + 1], alpha[(y + 1) * n + x], alpha[(y + 1) * n + x + 1]];
            if a.max(b).max(c).max(d) < cut {
                continue;
            }
            if a.min(b).min(c).min(d) >= cut {
                many += FINE * FINE;
                continue;
            }
            for k in 0..FINE * FINE {
                let (u, v) = (((k % FINE) as f32 + 0.5) / FINE as f32, ((k / FINE) as f32 + 0.5) / FINE as f32);
                many += usize::from((a + (b - a) * u) * (1.0 - v) + (c + (d - c) * u) * v >= cut);
            }
        }
    }
    many as f32 / (FINE * FINE * n * n) as f32
}

/// A table for the alpha of one tile, after which the cut leaves as much of the body standing as
/// the tile really covers. Small tiles fill the gaps between arms and trunk from some sides and
/// thin the limbs from others, so one cut for all draws some views too wide and some too narrow.
#[cfg(not(target_arch = "wasm32"))]
fn coverage_table(alpha: &[f32]) -> Option<[u8; 256]> {
    let covers = alpha.iter().sum::<f32>() / alpha.len() as f32;
    if covers < 1e-3 {
        return None;
    }
    let (mut low, mut high) = (0.25f32, 0.75f32);
    for _ in 0..10 {
        let mid = 0.5 * (low + high);
        if drawn_share(alpha, mid) > covers { low = mid } else { high = mid }
    }
    let (cut, to) = (0.5 * (low + high), DEFAULT_IMPOSTOR_ALPHA_CUTOFF);
    Some(std::array::from_fn(|i| {
        let a = i as f32 / 255.0;
        let a = if a < cut { a / cut * to } else { to + (a - cut) / (1.0 - cut) * (1.0 - to) };
        (a * 255.0 + 0.5) as u8
    }))
}

/// Sets the alpha of every tile so that its outline keeps its area: see [`coverage_table`].
#[cfg(not(target_arch = "wasm32"))]
fn keep_coverage(device: &wgpu::Device, queue: &wgpu::Queue, tex: &wgpu::Texture, layers: u32) -> Vec<u8> {
    // (Rows of 512 texels are 2048 bytes, a multiple of what copies ask for.)
    let row = ATLAS_LAYER_PX * 4;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("crowd_impostor_coverage_readback"),
        size: u64::from(row * ATLAS_LAYER_PX),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let extent = wgpu::Extent3d { width: ATLAS_LAYER_PX, height: ATLAS_LAYER_PX, depth_or_array_layers: 1 };
    let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(ATLAS_LAYER_PX) };
    let (cell, grid) = (CELL_PX as usize, OCT_GRID as usize);
    let mut layer0_rgba = Vec::new();
    for z in 0..layers {
        let place = wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: 0, z }, aspect: wgpu::TextureAspect::All };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("crowd_impostor_coverage_enc") });
        encoder.copy_texture_to_buffer(place, wgpu::TexelCopyBufferInfo { buffer: &staging, layout }, extent);
        queue.submit(Some(encoder.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        if !matches!(rx.try_recv(), Ok(Ok(()))) {
            return layer0_rgba;
        }
        let Ok(mut texels) = staging.slice(..).get_mapped_range().map(|r| r.to_vec()) else {
            return layer0_rgba;
        };
        staging.unmap();
        let at = |tile: usize, i: usize| ((tile / grid * cell + i / cell) * ATLAS_LAYER_PX as usize + tile % grid * cell + i % cell) * 4 + 3;
        for tile in 0..grid * grid {
            let alpha: Vec<f32> = (0..cell * cell).map(|i| f32::from(texels[at(tile, i)]) / 255.0).collect();
            if let Some(table) = coverage_table(&alpha) {
                for i in 0..cell * cell {
                    let a = &mut texels[at(tile, i)];
                    *a = table[usize::from(*a)];
                }
            }
        }
        queue.write_texture(place, &texels, layout, extent);
        if z == 0 {
            layer0_rgba = texels;
        }
    }
    layer0_rgba
}

// ============================================================================
// 3. Runtime Deferred Octahedral Impostor Pipeline
// ============================================================================

/// Pure-Rust IEEE-754 `f32 -> f16` bit conversion (zero extra deps, `#![forbid(unsafe_code)]`),
/// matching WGSL `pack2x16float` semantics for bounded crowd instance attributes.
#[inline]
pub(crate) fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - exp);
        let rounded = (m + 0x0000_1000) >> 13;
        return sign | (rounded as u16);
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    let rounded = (mant + 0x0000_1000) >> 13;
    if rounded == 0x0400 {
        if exp + 1 >= 31 {
            return sign | 0x7C00;
        }
        return sign | (((exp + 1) as u16) << 10);
    }
    sign | ((exp as u16) << 10) | (rounded as u16)
}

#[inline]
pub(crate) fn pack_f16x2(a: f32, b: f32) -> u32 {
    u32::from(f32_to_f16_bits(a)) | (u32::from(f32_to_f16_bits(b)) << 16)
}

/// Compact HiGS-style `48`-byte (`-40%` vs `80 B`) per-instance GPU payload for one
/// octahedral crowd impostor billboard. Dead `instance_seed` removed; bounded tints,
/// scales, blend alpha, and cloth fold are packed in IEEE-754 `f16` matching WGSL
/// `unpack2x16float`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CrowdImpostorInstanceGpu {
    /// `[world_x, world_y_feet, world_z, yaw_rad]` (full `f32` precision).
    pub world_pos_yaw: [f32; 4],
    /// `[pack2x16f(height_scale, width_scale), gait_phase.to_bits(), arch_id_u16 | (f16(lod_blend_alpha) << 16), pack2x16f(cloth_fold_amp, cloth_b)]`.
    pub scale_phase_arch_blend: [u32; 4],
    /// `[pack2x16f(skin_r, skin_g), pack2x16f(skin_b, hair_r), pack2x16f(hair_g, hair_b), pack2x16f(cloth_r, cloth_g)]`.
    pub tints_packed: [u32; 4],
}

const _: () = assert!(size_of::<CrowdImpostorInstanceGpu>() == 48);

impl CrowdImpostorInstanceGpu {
    /// Builds an unmodified (identity-tinted `[1, 1, 1]`) impostor instance at `world_pos`.
    #[inline]
    #[must_use]
    pub fn identity(
        world_pos: [f32; 3],
        yaw_rad: f32,
        gait_phase: f32,
        archetype_id: u32,
    ) -> Self {
        Self {
            world_pos_yaw: [world_pos[0], world_pos[1], world_pos[2], yaw_rad],
            scale_phase_arch_blend: [
                pack_f16x2(1.0, 1.0),
                gait_phase.to_bits(),
                (archetype_id & 0xFFFF) | (u32::from(f32_to_f16_bits(1.0)) << 16),
                pack_f16x2(0.0, 1.0),
            ],
            tints_packed: [
                pack_f16x2(1.0, 1.0),
                pack_f16x2(1.0, 1.0),
                pack_f16x2(1.0, 1.0),
                pack_f16x2(1.0, 1.0),
            ],
        }
    }

    /// Converts a [`CrowdPersonDescriptor`] into a tint-matched [`CrowdImpostorInstanceGpu`]
    /// relative to the baked archetype's [`CrowdImpostorArchetypeMeta`] base albedos.
    #[inline]
    #[must_use]
    pub fn from_person_descriptor(
        person: &CrowdPersonDescriptor,
        archetype_id: u32,
        meta: &CrowdImpostorArchetypeMeta,
        gait_phase: f32,
        lod_blend_alpha: f32,
        cloth_fold_amp: f32,
    ) -> Self {
        let skin_tint = CrowdImpostorArchetypeMeta::relative_tint(person.skin_tint, meta.base_skin_rgb);
        let hair_tint = CrowdImpostorArchetypeMeta::relative_tint(person.hair_tint, meta.base_hair_rgb);
        let cloth_tint =
            CrowdImpostorArchetypeMeta::relative_tint(person.cloth_tint, meta.base_cloth_rgb);
        Self {
            world_pos_yaw: [
                person.position[0],
                person.position[1],
                person.position[2],
                person.yaw_rad,
            ],
            scale_phase_arch_blend: [
                pack_f16x2(person.height_scale, person.width_scale),
                gait_phase.to_bits(),
                (archetype_id & 0xFFFF)
                    | (u32::from(f32_to_f16_bits(lod_blend_alpha.clamp(0.0, 1.0))) << 16),
                pack_f16x2(cloth_fold_amp, cloth_tint[2]),
            ],
            tints_packed: [
                pack_f16x2(skin_tint[0], skin_tint[1]),
                pack_f16x2(skin_tint[2], hair_tint[0]),
                pack_f16x2(hair_tint[1], hair_tint[2]),
                pack_f16x2(cloth_tint[0], cloth_tint[1]),
            ],
        }
    }
}

/// `96`-byte camera and atlas uniform block consumed by [`CrowdImpostorPipeline`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CrowdImpostorCameraUniforms {
    /// Column-major 4×4 view-projection matrix (`Mat4::to_cols_array_2d()`).
    pub view_proj: [[f32; 4]; 4],
    /// `[cam_x, cam_y, cam_z, alpha_cutoff]`.
    pub cam_pos_alpha_cutoff: [f32; 4],
    /// `[archetype_count, oct_grid, atlas_phases, cell_px]`.
    pub atlas_params: [u32; 4],
}

const _: () = assert!(size_of::<CrowdImpostorCameraUniforms>() == 96);

impl CrowdImpostorCameraUniforms {
    /// Constructs camera uniforms for `atlas` using [`DEFAULT_IMPOSTOR_ALPHA_CUTOFF`].
    #[inline]
    #[must_use]
    pub fn new(
        view_proj: [[f32; 4]; 4],
        cam_pos: [f32; 3],
        atlas: &CrowdImpostorAtlas,
    ) -> Self {
        Self {
            view_proj,
            cam_pos_alpha_cutoff: [cam_pos[0], cam_pos[1], cam_pos[2], DEFAULT_IMPOSTOR_ALPHA_CUTOFF],
            atlas_params: [atlas.archetype_count(), OCT_GRID, ATLAS_PHASES, CELL_PX],
        }
    }
}

/// Hardware runtime render pipeline for deferred octahedral crowd impostors.
///
/// Renders thousands of people in a single GPU draw call (`encode_draw_instanced` or
/// `encode_draw_indirect`) directly inside `S4`'s unified depth-tested render pass.
#[derive(Debug)]
pub struct CrowdImpostorPipeline {
    pipeline: wgpu::RenderPipeline,
    atlas_bind_group: wgpu::BindGroup,
    frame_bind_group_layout: wgpu::BindGroupLayout,
}

impl CrowdImpostorPipeline {
    /// Returns the complete concatenated WGSL source compiled by [`Self::new`]
    /// (`CROWD_SHARED_LIGHTING_WGSL` + `CROWD_BLUE_NOISE_WGSL` + runtime octahedral impostor shader).
    #[must_use]
    pub fn runtime_wgsl() -> String {
        format!(
            "{CROWD_SHARED_LIGHTING_WGSL}\n{CROWD_BLUE_NOISE_WGSL}\n{CROWD_IMPOSTOR_RUNTIME_WGSL}"
        )
    }

    /// Creates a [`CrowdImpostorPipeline`] targeting `color_format` and optional `depth_format`
    /// with standard `wgpu::CompareFunction::Less` depth testing.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        atlas: &CrowdImpostorAtlas,
        color_format: wgpu::TextureFormat,
        depth_format: Option<wgpu::TextureFormat>,
    ) -> Self {
        Self::new_with_depth_compare(
            device,
            atlas,
            color_format,
            depth_format,
            wgpu::CompareFunction::Less,
        )
    }

    /// Creates a [`CrowdImpostorPipeline`] with an explicit depth compare function
    /// (e.g. `Less` for standard depth or `Greater` for reverse-Z passes).
    #[must_use]
    pub fn new_with_depth_compare(
        device: &wgpu::Device,
        atlas: &CrowdImpostorAtlas,
        color_format: wgpu::TextureFormat,
        depth_format: Option<wgpu::TextureFormat>,
        depth_compare: wgpu::CompareFunction,
    ) -> Self {
        let wgsl_src = Self::runtime_wgsl();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("crowd_impostor_runtime_wgsl"),
            source: wgpu::ShaderSource::Wgsl(wgsl_src.into()),
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("crowd_impostor_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("crowd_impostor_nearest_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let atlas_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("crowd_impostor_atlas_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let frame_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("crowd_impostor_frame_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let atlas_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("crowd_impostor_atlas_bg"),
            layout: &atlas_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&atlas.albedo_alpha_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&atlas.normal_mat_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&nearest_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: atlas.archetype_meta_buffer.as_entire_binding(),
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("crowd_impostor_runtime_pl"),
            bind_group_layouts: &[Some(&atlas_bgl), Some(&frame_bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("crowd_impostor_runtime_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_impostor"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_impostor"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: depth_format.map(|format| wgpu::DepthStencilState {
                format,
                depth_write_enabled: Some(true),
                depth_compare: Some(depth_compare),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            atlas_bind_group,
            frame_bind_group_layout,
        }
    }

    /// Bind group layout for group `1` (`camera_uniforms`, `lighting_uniforms`, `instances_storage`).
    #[inline]
    #[must_use]
    pub fn frame_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.frame_bind_group_layout
    }

    /// Immutable bind group `0` holding the baked `Texture2DArray`s, samplers, and archetype bounds.
    #[inline]
    #[must_use]
    pub fn atlas_bind_group(&self) -> &wgpu::BindGroup {
        &self.atlas_bind_group
    }

    /// Creates bind group `1` binding per-frame camera uniforms, shared lighting uniforms,
    /// and the storage buffer of [`CrowdImpostorInstanceGpu`] entries.
    #[must_use]
    pub fn create_frame_bind_group(
        &self,
        device: &wgpu::Device,
        camera_uniform_buf: &wgpu::Buffer,
        lighting_uniform_buf: &wgpu::Buffer,
        instances_storage_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("crowd_impostor_frame_bg"),
            layout: &self.frame_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lighting_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: instances_storage_buf.as_entire_binding(),
                },
            ],
        })
    }

    /// Encodes a single instanced draw call rendering `instance_count` impostor billboards.
    pub fn encode_draw_instanced<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        frame_bind_group: &'a wgpu::BindGroup,
        instance_count: u32,
    ) {
        if instance_count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.atlas_bind_group, &[]);
        pass.set_bind_group(1, frame_bind_group, &[]);
        pass.draw(0..6, 0..instance_count);
    }

    /// Encodes a single GPU-driven indirect draw call (`DrawIndirectArgs` with `vertex_count = 6`)
    /// so `S4` can render 10,000 impostors from a GPU-compacted instance stream in one command.
    pub fn encode_draw_indirect<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        frame_bind_group: &'a wgpu::BindGroup,
        indirect_buffer: &'a wgpu::Buffer,
        indirect_offset: u64,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.atlas_bind_group, &[]);
        pass.set_bind_group(1, frame_bind_group, &[]);
        pass.draw_indirect(indirect_buffer, indirect_offset);
    }
}

// ============================================================================
// Internal CPU Math Helpers
// ============================================================================

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-6 && len.is_finite() {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn build_octahedral_bake_views(center_y: f32, bounding_radius: f32) -> Vec<BakeViewGpu> {
    let mut views = Vec::with_capacity((OCT_GRID * OCT_GRID) as usize);
    let denom = (OCT_GRID - 1) as f32;
    for iy in 0..OCT_GRID {
        for ix in 0..OCT_GRID {
            let u = ix as f32 / denom;
            let v = iy as f32 / denom;
            let view_dir = decode_hemi_octahedral_y_up([u, v]);
            let up_ref = if view_dir[1].abs() > 0.995 {
                [0.0, 0.0, -1.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let right = normalize3(cross3(up_ref, view_dir));
            let cam_up = normalize3(cross3(view_dir, right));
            views.push(BakeViewGpu {
                right_pad: [right[0], right[1], right[2], 0.0],
                up_pad: [cam_up[0], cam_up[1], cam_up[2], 0.0],
                view_pad: [view_dir[0], view_dir[1], view_dir[2], 0.0],
                center_radius: [0.0, center_y, 0.0, bounding_radius],
            });
        }
    }
    views
}

fn compute_base_material_albedos(mesh: &CrowdLodMesh) -> [[f32; 3]; 3] {
    let mut rgb_sum = [[0.0_f64; 3]; 3];
    let mut area_sum = [0.0_f64; 3];
    for tri in mesh.indices.chunks_exact(3) {
        let a = &mesh.vertices[tri[0] as usize];
        let b = &mesh.vertices[tri[1] as usize];
        let c = &mesh.vertices[tri[2] as usize];
        let mat = match a.material() {
            CrowdMaterialKind::Skin => 0usize,
            CrowdMaterialKind::Hair => 1usize,
            CrowdMaterialKind::Cloth => 2usize,
            CrowdMaterialKind::EyeOrDetail => continue,
        };
        let ab = [
            b.position[0] - a.position[0],
            b.position[1] - a.position[1],
            b.position[2] - a.position[2],
        ];
        let ac = [
            c.position[0] - a.position[0],
            c.position[1] - a.position[1],
            c.position[2] - a.position[2],
        ];
        let cr = cross3(ab, ac);
        let area = 0.5 * f64::from((cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt());
        if area <= 1e-12 || !area.is_finite() {
            continue;
        }
        for k in 0..3 {
            let avg = (f64::from(a.color[k]) + f64::from(b.color[k]) + f64::from(c.color[k])) / 3.0;
            rgb_sum[mat][k] += area * avg;
        }
        area_sum[mat] += area;
    }

    let defaults = [[0.55_f32, 0.36, 0.25], [0.14, 0.10, 0.08], [0.35, 0.35, 0.38]];
    let mut out = defaults;
    for m in 0..3 {
        if area_sum[m] > 1e-9 {
            for k in 0..3 {
                out[m][k] = (rgb_sum[m][k] / area_sum[m]).clamp(0.02, 1.0) as f32;
            }
        }
    }
    out
}

// ============================================================================
// Embedded Bake, Edge-Dilation & Runtime WGSL Shaders
// ============================================================================

const CROWD_IMPOSTOR_BAKE_WGSL: &str = r#"
struct BakeViewGpu {
    right_pad: vec4<f32>,
    up_pad: vec4<f32>,
    view_pad: vec4<f32>,
    center_radius: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> bake_views: array<BakeViewGpu>;

struct BakeVertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) mat_kind: u32,
};

struct BakeVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_normal: vec3<f32>,
    @location(1) albedo: vec3<f32>,
    @location(2) @interpolate(flat) mat_kind: u32,
};

struct BakeFragmentOut {
    @location(0) albedo_alpha: vec4<f32>,
    @location(1) normal_mat: vec4<f32>,
};

@vertex
fn vs_bake(in: BakeVertexIn, @builtin(instance_index) view_idx: u32) -> BakeVertexOut {
    let view = bake_views[view_idx];
    let d = in.position - view.center_radius.xyz;
    let inv_r = 1.0 / max(view.center_radius.w, 1e-4);
    let ndc_x = dot(d, view.right_pad.xyz) * inv_r;
    let ndc_y = dot(d, view.up_pad.xyz) * inv_r;
    let ndc_z = 0.5 - dot(d, view.view_pad.xyz) * (0.45 * inv_r);

    var out: BakeVertexOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, ndc_z, 1.0);
    out.local_normal = in.normal;
    out.albedo = in.color;
    out.mat_kind = in.mat_kind;
    return out;
}

@fragment
fn fs_bake(in: BakeVertexOut) -> BakeFragmentOut {
    let n_len = length(in.local_normal);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), in.local_normal / n_len, n_len > 1e-5);
    var out: BakeFragmentOut;
    out.albedo_alpha = vec4<f32>(clamp(in.albedo, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    out.normal_mat = vec4<f32>(n * 0.5 + 0.5, f32(min(in.mat_kind, 3u)) / 3.0);
    return out;
}
"#;

const CROWD_IMPOSTOR_DILATE_WGSL: &str = r#"
@group(0) @binding(0) var t_src_albedo: texture_2d<f32>;
@group(0) @binding(1) var t_src_normal: texture_2d<f32>;

struct FullscreenOut {
    @builtin(position) clip_pos: vec4<f32>,
};

struct DilateOut {
    @location(0) albedo_alpha: vec4<f32>,
    @location(1) normal_mat: vec4<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: FullscreenOut;
    out.clip_pos = vec4<f32>(pos[vid], 0.0, 1.0);
    return out;
}

@fragment
fn fs_downsample_4x4(@builtin(position) frag_pos: vec4<f32>) -> DilateOut {
    let base = vec2<i32>(frag_pos.xy) * 4;
    var rgb_sum = vec3<f32>(0.0);
    var n_sum = vec3<f32>(0.0);
    var count = 0u;
    var m0 = 0u;
    var m1 = 0u;
    var m2 = 0u;
    var m3 = 0u;

    for (var dy = 0; dy < 4; dy = dy + 1) {
        for (var dx = 0; dx < 4; dx = dx + 1) {
            let sp = base + vec2<i32>(dx, dy);
            let a = textureLoad(t_src_albedo, sp, 0);
            if (a.a > 0.5) {
                let nm = textureLoad(t_src_normal, sp, 0);
                rgb_sum += a.rgb;
                n_sum += nm.rgb * 2.0 - 1.0;
                let mk = u32(round(nm.a * 3.0));
                if (mk == 0u) {
                    m0 += 1u;
                } else if (mk == 1u) {
                    m1 += 1u;
                } else if (mk == 2u) {
                    m2 += 1u;
                } else {
                    m3 += 1u;
                }
                count += 1u;
            }
        }
    }

    var out: DilateOut;
    if (count == 0u) {
        out.albedo_alpha = vec4<f32>(0.0);
        out.normal_mat = vec4<f32>(0.5, 1.0, 0.5, 0.0);
        return out;
    }

    let inv_c = 1.0 / f32(count);
    // Preserve unnormalized mean normal (length <= 1.0) so runtime shading knows exact sub-texel normal variance.
    let n_mean = clamp(n_sum * inv_c, vec3<f32>(-1.0), vec3<f32>(1.0));
    var best_mk = 0u;
    var best_cnt = m0;
    if (m1 > best_cnt) {
        best_mk = 1u;
        best_cnt = m1;
    }
    if (m2 > best_cnt) {
        best_mk = 2u;
        best_cnt = m2;
    }
    if (m3 > best_cnt) {
        best_mk = 3u;
    }

    out.albedo_alpha = vec4<f32>(rgb_sum * inv_c, f32(count) * (1.0 / 16.0));
    out.normal_mat = vec4<f32>(n_mean * 0.5 + 0.5, f32(best_mk) / 3.0);
    return out;
}

@fragment
fn fs_dilate_2px(@builtin(position) frag_pos: vec4<f32>) -> DilateOut {
    let px = vec2<i32>(frag_pos.xy);
    let c_alb = textureLoad(t_src_albedo, px, 0);
    let c_nrm = textureLoad(t_src_normal, px, 0);
    var out: DilateOut;
    if (c_alb.a > 0.0) {
        out.albedo_alpha = c_alb;
        out.normal_mat = c_nrm;
        return out;
    }

    // 2-px edge dilation strictly clamped inside this 64x64 octahedral tile.
    let tile = px / 64;
    let tile_min = tile * 64;
    let tile_max = tile_min + vec2<i32>(63, 63);

    var best_d2 = 999;
    var rgb_acc = vec3<f32>(0.0);
    var n_acc = vec3<f32>(0.0);
    var w_acc = 0.0;
    var best_mat = 0.0;
    var best_mat_score = -1.0;

    for (var dy = -2; dy <= 2; dy = dy + 1) {
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let np = px + vec2<i32>(dx, dy);
            if (np.x < tile_min.x || np.x > tile_max.x || np.y < tile_min.y || np.y > tile_max.y) {
                continue;
            }
            let nb_a = textureLoad(t_src_albedo, np, 0);
            if (nb_a.a > 0.0) {
                let nb_n = textureLoad(t_src_normal, np, 0);
                let d2 = dx * dx + dy * dy;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    rgb_acc = nb_a.rgb * nb_a.a;
                    n_acc = (nb_n.rgb * 2.0 - 1.0) * nb_a.a;
                    w_acc = nb_a.a;
                    best_mat = nb_n.a;
                    best_mat_score = nb_a.a;
                } else if (d2 == best_d2) {
                    rgb_acc += nb_a.rgb * nb_a.a;
                    n_acc += (nb_n.rgb * 2.0 - 1.0) * nb_a.a;
                    w_acc += nb_a.a;
                    if (nb_a.a > best_mat_score) {
                        best_mat = nb_n.a;
                        best_mat_score = nb_a.a;
                    }
                }
            }
        }
    }

    if (w_acc > 0.0) {
        let inv_w = 1.0 / w_acc;
        let n_dil = clamp(n_acc * inv_w, vec3<f32>(-1.0), vec3<f32>(1.0));
        out.albedo_alpha = vec4<f32>(rgb_acc * inv_w, 0.0);
        out.normal_mat = vec4<f32>(n_dil * 0.5 + 0.5, best_mat);
    } else {
        out.albedo_alpha = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        out.normal_mat = vec4<f32>(0.5, 1.0, 0.5, 0.0);
    }
    return out;
}
"#;

const CROWD_IMPOSTOR_RUNTIME_WGSL: &str = r#"
struct CrowdImpostorArchetypeGpu {
    center_y_radius_pad: vec4<f32>,
};

struct CrowdImpostorCameraUniforms {
    view_proj: mat4x4<f32>,
    cam_pos_alpha_cutoff: vec4<f32>,
    atlas_params: vec4<u32>,
};

struct CrowdImpostorInstanceGpu {
    world_pos_yaw: vec4<f32>,
    scale_phase_arch_blend: vec4<u32>,
    tints_packed: vec4<u32>,
};

@group(0) @binding(0) var t_impostor_albedo: texture_2d_array<f32>;
@group(0) @binding(1) var t_impostor_normal: texture_2d_array<f32>;
@group(0) @binding(2) var s_impostor_linear: sampler;
@group(0) @binding(3) var s_impostor_nearest: sampler;
@group(0) @binding(4) var<storage, read> archetype_meta: array<CrowdImpostorArchetypeGpu>;

@group(1) @binding(0) var<uniform> u_cam: CrowdImpostorCameraUniforms;
@group(1) @binding(1) var<uniform> u_light: CrowdLightingUniforms;
@group(1) @binding(2) var<storage, read> instances: array<CrowdImpostorInstanceGpu>;

struct ImpostorVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) tile_uv: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) @interpolate(flat) local_view_dir: vec3<f32>,
    @location(3) @interpolate(flat) yaw_phase_arch_blend: vec4<f32>,
    @location(4) @interpolate(flat) skin_tint: vec3<f32>,
    @location(5) @interpolate(flat) hair_tint: vec3<f32>,
    @location(6) @interpolate(flat) cloth_tint_fold: vec4<f32>,
};

fn rotate_y_vec(v: vec3<f32>, angle: f32) -> vec3<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return vec3<f32>(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

fn encode_hemi_octahedral_y_up(dir: vec3<f32>) -> vec2<f32> {
    var d = normalize(dir);
    if (d.y < 0.0) {
        d.y = 0.0;
        let xz_len = length(d.xz);
        if (xz_len > 1e-6) {
            d.x /= xz_len;
            d.z /= xz_len;
        } else {
            d = vec3<f32>(0.0, 0.0, 1.0);
        }
    }
    let l1 = max(abs(d.x) + d.y + abs(d.z), 1e-8);
    let px = d.x / l1;
    let pz = d.z / l1;
    return clamp(vec2<f32>((px + pz) * 0.5 + 0.5, (px - pz) * 0.5 + 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

@vertex
fn vs_impostor(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> ImpostorVertexOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let corner = corners[vid % 6u];
    let inst = instances[iid];

    let hw = unpack2x16float(inst.scale_phase_arch_blend.x);
    let gait_phase = bitcast<f32>(inst.scale_phase_arch_blend.y);
    let arch_raw = inst.scale_phase_arch_blend.z & 0xFFFFu;
    let blend_alpha = unpack2x16float(inst.scale_phase_arch_blend.z).y;
    let fold_cloth_b = unpack2x16float(inst.scale_phase_arch_blend.w);
    let skin_rg = unpack2x16float(inst.tints_packed.x);
    let skin_b_hair_r = unpack2x16float(inst.tints_packed.y);
    let hair_gb = unpack2x16float(inst.tints_packed.z);
    let cloth_rg = unpack2x16float(inst.tints_packed.w);

    let arch_count = max(u_cam.atlas_params.x, 1u);
    let arch_id = arch_raw % arch_count;
    let arch_bounds = archetype_meta[arch_id].center_y_radius_pad;
    let center_y = arch_bounds.x;
    let radius = arch_bounds.y;
    let tight_xz = clamp(arch_bounds.z, 0.25, radius);
    let tight_y = clamp(arch_bounds.w, 0.25, radius);

    let height_scale = max(hw.x, 0.1);
    let width_scale = max(hw.y, 0.1);
    let world_center = vec3<f32>(
        inst.world_pos_yaw.x,
        inst.world_pos_yaw.y + center_y * height_scale,
        inst.world_pos_yaw.z,
    );

    let to_cam = normalize(u_cam.cam_pos_alpha_cutoff.xyz - world_center);
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, -1.0), abs(to_cam.y) > 0.995);
    let bb_right = normalize(cross(up_ref, to_cam));
    let bb_up = normalize(cross(to_cam, bb_right));

    let elev_sq = clamp(to_cam.y * to_cam.y, 0.0, 1.0);
    let cos_elev = sqrt(max(1.0 - elev_sq, 0.0));
    let sin_elev = abs(to_cam.y);
    let zenith_blend = elev_sq * elev_sq;
    // AccuTile-inspired conservative tight billboard quad (eliminates ~45-55% empty-sky overdraw).
    let inv_r = 1.0 / max(radius, 1e-4);
    let aspect_x = mix(clamp(tight_xz * inv_r, 0.28, 1.0), 1.0, zenith_blend);
    let aspect_y = mix(
        clamp((tight_y * cos_elev + tight_xz * sin_elev) * inv_r + 0.05, 0.35, 1.0),
        1.0,
        zenith_blend,
    );

    let max_scale = max(height_scale, width_scale);
    let half_w = radius * aspect_x * mix(width_scale, max_scale, elev_sq);
    let half_h = radius * aspect_y * mix(height_scale, max_scale, elev_sq);

    let world_pos = world_center + bb_right * (corner.x * half_w) + bb_up * (corner.y * half_h);
    let yaw = inst.world_pos_yaw.w;
    let local_view_dir = rotate_y_vec(to_cam, -yaw);

    var out: ImpostorVertexOut;
    out.clip_pos = u_cam.view_proj * vec4<f32>(world_pos, 1.0);
    out.tile_uv = vec2<f32>(
        0.5 + corner.x * 0.5 * aspect_x,
        0.5 - corner.y * 0.5 * aspect_y,
    );
    out.world_pos = world_pos;
    out.local_view_dir = local_view_dir;
    out.yaw_phase_arch_blend = vec4<f32>(yaw, gait_phase, f32(arch_id), blend_alpha);
    out.skin_tint = vec3<f32>(skin_rg.x, skin_rg.y, skin_b_hair_r.x);
    out.hair_tint = vec3<f32>(skin_b_hair_r.y, hair_gb.x, hair_gb.y);
    out.cloth_tint_fold = vec4<f32>(cloth_rg.x, cloth_rg.y, fold_cloth_b.y, fold_cloth_b.x);
    return out;
}

struct OctGbufAccum {
    alb_m: array<vec3<f32>, 4>,
    nrm_m: array<vec3<f32>, 4>,
    mat_weights: vec4<f32>,
    alpha_sum: f32,
    kept_w_sum: f32,
};

fn decode_hemi_octahedral_y_up(uv: vec2<f32>) -> vec3<f32> {
    let sx = clamp(uv.x, 0.0, 1.0) * 2.0 - 1.0;
    let sy = clamp(uv.y, 0.0, 1.0) * 2.0 - 1.0;
    let px = 0.5 * (sx + sy);
    let pz = 0.5 * (sx - sy);
    let py = max(1.0 - abs(px) - abs(pz), 0.0);
    return normalize(vec3<f32>(px, py, pz));
}

fn aligned_tile_uv_for_view(
    tile_uv: vec2<f32>,
    half_texel: f32,
    view_cos_elev: f32,
    grid_vert: vec2<u32>,
    grid_max: f32,
) -> vec2<f32> {
    let d_tile = decode_hemi_octahedral_y_up(vec2<f32>(grid_vert) / grid_max);
    let tile_cos_elev = sqrt(max(1.0 - d_tile.y * d_tile.y, 0.0));
    // Align vertical silhouette height across differing elevation views without zenith blowup.
    let y_scale = select(1.0, clamp(tile_cos_elev / max(view_cos_elev, 0.35), 0.78, 1.15), view_cos_elev > 0.35);
    let aligned_y = 0.5 + (tile_uv.y - 0.5) * y_scale;
    return clamp(vec2<f32>(tile_uv.x, aligned_y), vec2<f32>(half_texel), vec2<f32>(1.0 - half_texel));
}

fn tint_crowd_albedo(
    albedo: vec3<f32>,
    mat_kind: u32,
    skin_tint: vec3<f32>,
    hair_tint: vec3<f32>,
    cloth_tint: vec3<f32>,
) -> vec3<f32> {
    if (mat_kind == 0u) {
        return clamp(albedo * skin_tint, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (mat_kind == 1u) {
        return clamp(albedo * hair_tint, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (mat_kind == 2u) {
        return clamp(albedo * cloth_tint, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return albedo;
}

fn accum_single_oct_tap(
    layer: i32,
    uv: vec2<f32>,
    weight: f32,
    skin_tint: vec3<f32>,
    hair_tint: vec3<f32>,
    cloth_tint: vec3<f32>,
    acc: ptr<function, OctGbufAccum>,
) {
    (*acc).kept_w_sum += weight;
    let alb = textureSampleLevel(t_impostor_albedo, s_impostor_linear, uv, layer, 0.0);
    if (alb.a <= 1e-4) {
        return;
    }
    let n_tex = textureSampleLevel(t_impostor_normal, s_impostor_linear, uv, layer, 0.0);
    let m_tex = textureSampleLevel(t_impostor_normal, s_impostor_nearest, uv, layer, 0.0);
    let mat_kind = min(u32(round(m_tex.a * 3.0)), 3u);
    let local_n = n_tex.rgb * 2.0 - 1.0;
    let n_len = length(local_n);
    let safe_local_n = select(vec3<f32>(0.0, 1.0, 0.0), local_n, n_len > 1e-5);
    let tinted = tint_crowd_albedo(alb.rgb, mat_kind, skin_tint, hair_tint, cloth_tint);
    let wa = weight * alb.a;
    (*acc).alb_m[mat_kind] += tinted * wa;
    (*acc).nrm_m[mat_kind] += safe_local_n * wa;
    (*acc).mat_weights[mat_kind] += wa;
    (*acc).alpha_sum += wa;
}

fn accum_oct_phase_gbuf(
    layer: i32,
    phase_w: f32,
    tile_uv: vec2<f32>,
    half_texel: f32,
    view_cos_elev: f32,
    oct_grid_f: f32,
    v0: vec2<u32>,
    w0: f32,
    v1: vec2<u32>,
    w1: f32,
    v2: vec2<u32>,
    w2: f32,
    skin_tint: vec3<f32>,
    hair_tint: vec3<f32>,
    cloth_tint: vec3<f32>,
    acc: ptr<function, OctGbufAccum>,
) {
    let inv_grid = 1.0 / oct_grid_f;
    let grid_max = max(oct_grid_f - 1.0, 1.0);
    // Prune negligible barycentric taps (< 1%) to skip dead texture fetches without shifting parity.
    if (w0 >= 0.01) {
        let tuv0 = aligned_tile_uv_for_view(tile_uv, half_texel, view_cos_elev, v0, grid_max);
        let uv0 = (vec2<f32>(v0) + tuv0) * inv_grid;
        accum_single_oct_tap(layer, uv0, phase_w * w0, skin_tint, hair_tint, cloth_tint, acc);
    }
    if (w1 >= 0.01) {
        let tuv1 = aligned_tile_uv_for_view(tile_uv, half_texel, view_cos_elev, v1, grid_max);
        let uv1 = (vec2<f32>(v1) + tuv1) * inv_grid;
        accum_single_oct_tap(layer, uv1, phase_w * w1, skin_tint, hair_tint, cloth_tint, acc);
    }
    if (w2 >= 0.01) {
        let tuv2 = aligned_tile_uv_for_view(tile_uv, half_texel, view_cos_elev, v2, grid_max);
        let uv2 = (vec2<f32>(v2) + tuv2) * inv_grid;
        accum_single_oct_tap(layer, uv2, phase_w * w2, skin_tint, hair_tint, cloth_tint, acc);
    }
}

@fragment
fn fs_impostor(in: ImpostorVertexOut) -> @location(0) vec4<f32> {
    if (!crowd_dither_keep_alpha(in.clip_pos.xy, in.yaw_phase_arch_blend.w)) {
        discard;
    }

    let oct_grid = max(u_cam.atlas_params.y, 2u);
    let atlas_phases = max(u_cam.atlas_params.z, 1u);
    let cell_px = max(u_cam.atlas_params.w, 4u);
    let oct_grid_f = f32(oct_grid);

    // Clamp tile UV to interior texel centers so linear taps never cross into neighbor tiles.
    let half_texel = 0.5 / f32(cell_px);
    let view_y_clamped = clamp(in.local_view_dir.y, 0.0, 1.0);
    let view_cos_elev = sqrt(max(1.0 - view_y_clamped * view_y_clamped, 0.0));

    // Upper-hemisphere octahedral barycentric 3-view lookup aligned with octahedral fold axes.
    let oct_uv = encode_hemi_octahedral_y_up(in.local_view_dir);
    let grid_max = f32(oct_grid - 1u);
    let grid_f = oct_uv * grid_max;
    let cell = min(vec2<u32>(floor(grid_f)), vec2<u32>(oct_grid - 2u));
    let f = clamp(grid_f - vec2<f32>(cell), vec2<f32>(0.0), vec2<f32>(1.0));

    let same_quadrant_diag = (oct_uv.x >= 0.5) == (oct_uv.y >= 0.5);
    var v0: vec2<u32>;
    var v1: vec2<u32>;
    var v2: vec2<u32>;
    var w0: f32;
    var w1: f32;
    var w2: f32;

    if (same_quadrant_diag) {
        if (f.x >= f.y) {
            v0 = cell;
            v1 = cell + vec2<u32>(1u, 0u);
            v2 = cell + vec2<u32>(1u, 1u);
            w0 = 1.0 - f.x;
            w1 = f.x - f.y;
            w2 = f.y;
        } else {
            v0 = cell;
            v1 = cell + vec2<u32>(0u, 1u);
            v2 = cell + vec2<u32>(1u, 1u);
            w0 = 1.0 - f.y;
            w1 = f.y - f.x;
            w2 = f.x;
        }
    } else {
        if (f.x + f.y <= 1.0) {
            v0 = cell;
            v1 = cell + vec2<u32>(1u, 0u);
            v2 = cell + vec2<u32>(0u, 1u);
            w0 = 1.0 - f.x - f.y;
            w1 = f.x;
            w2 = f.y;
        } else {
            v0 = cell + vec2<u32>(1u, 0u);
            v1 = cell + vec2<u32>(0u, 1u);
            v2 = cell + vec2<u32>(1u, 1u);
            w0 = 1.0 - f.y;
            w1 = 1.0 - f.x;
            w2 = f.x + f.y - 1.0;
        }
    }

    let arch_id = u32(in.yaw_phase_arch_blend.z + 0.5);
    let layer_base = arch_id * atlas_phases;
    let phase_wrap = fract(in.yaw_phase_arch_blend.y);
    let p_scaled = phase_wrap * f32(atlas_phases);
    let p0 = u32(floor(p_scaled)) % atlas_phases;
    let p1 = (p0 + 1u) % atlas_phases;
    let pt = fract(p_scaled);
    let yaw = in.yaw_phase_arch_blend.x;
    let view_dir = normalize(u_cam.cam_pos_alpha_cutoff.xyz - in.world_pos);

    var acc: OctGbufAccum;
    acc.alb_m = array<vec3<f32>, 4>(
        vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
    );
    acc.nrm_m = array<vec3<f32>, 4>(
        vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
    );
    acc.mat_weights = vec4<f32>(0.0);
    acc.alpha_sum = 0.0;
    acc.kept_w_sum = 0.0;

    let use_p1 = (pt > 0.01) && (atlas_phases > 1u);
    let pw0 = select(1.0, 1.0 - pt, use_p1);
    accum_oct_phase_gbuf(
        i32(layer_base + p0),
        pw0,
        in.tile_uv,
        half_texel,
        view_cos_elev,
        oct_grid_f,
        v0,
        w0,
        v1,
        w1,
        v2,
        w2,
        in.skin_tint,
        in.hair_tint,
        in.cloth_tint_fold.xyz,
        &acc,
    );
    if (use_p1) {
        accum_oct_phase_gbuf(
            i32(layer_base + p1),
            pt,
            in.tile_uv,
            half_texel,
            view_cos_elev,
            oct_grid_f,
            v0,
            w0,
            v1,
            w1,
            v2,
            w2,
            in.skin_tint,
            in.hair_tint,
            in.cloth_tint_fold.xyz,
            &acc,
        );
    }

    let final_alpha = acc.alpha_sum / max(acc.kept_w_sum, 1e-5);
    if (final_alpha < u_cam.cam_pos_alpha_cutoff.w || acc.alpha_sum <= 1e-5) {
        discard;
    }

    // Exact per-material pre-blended shading: 1 BRDF eval on pure interior pixels (~95%),
    // zero extra texture fetches and exact BRDF lobes on skin/hair/cloth seams.
    var lit_acc = vec3<f32>(0.0);
    for (var m = 0u; m < 4u; m = m + 1u) {
        let wm = acc.mat_weights[m];
        if (wm > 1e-5) {
            let inv_wm = 1.0 / wm;
            let world_n = rotate_y_vec(acc.nrm_m[m] * inv_wm, yaw);
            lit_acc += shade_crowd_surface(
                acc.alb_m[m] * inv_wm,
                world_n,
                view_dir,
                m,
                in.cloth_tint_fold.w,
                u_light,
            ) * wm;
        }
    }
    return vec4<f32>(lit_acc / acc.alpha_sum, 1.0);
}
"#;

// ============================================================================
// Hardware Metal Verification Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PerspectiveCamera3D;
    use crate::wgpu_backend::WgpuRenderDevice;
    use bevy_math::Vec3;
    use foreplay_persona::crowd_lod::GAIT_STROLL;

    const TEST_REF_3D_WGSL: &str = r#"
struct RefCameraUniforms {
    view_proj: mat4x4<f32>,
    cam_pos_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_ref_cam: RefCameraUniforms;
@group(0) @binding(1) var<uniform> u_ref_light: CrowdLightingUniforms;

struct RefVertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) mat_kind: u32,
};

struct RefVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_n: vec3<f32>,
    @location(2) albedo: vec3<f32>,
    @location(3) @interpolate(flat) mat_kind: u32,
};

@vertex
fn vs_ref3d(in: RefVertexIn) -> RefVertexOut {
    var out: RefVertexOut;
    out.clip_pos = u_ref_cam.view_proj * vec4<f32>(in.position, 1.0);
    out.world_pos = in.position;
    out.world_n = in.normal;
    out.albedo = in.color;
    out.mat_kind = in.mat_kind;
    return out;
}

@fragment
fn fs_ref3d(in: RefVertexOut) -> @location(0) vec4<f32> {
    let view_dir = normalize(u_ref_cam.cam_pos_pad.xyz - in.world_pos);
    let lit = shade_crowd_surface(
        in.albedo,
        normalize(in.world_n),
        view_dir,
        in.mat_kind,
        0.0,
        u_ref_light,
    );
    return vec4<f32>(lit, 1.0);
}
"#;

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct RefCameraUniforms {
        view_proj: [[f32; 4]; 4],
        cam_pos_pad: [f32; 4],
    }

    fn readback_rgba8_layer(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        width: u32,
        height: u32,
        layer: u32,
    ) -> Vec<u8> {
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let unpadded = width * 4;
        let padded = (unpadded + align - 1) & !(align - 1);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_impostor_test_readback"),
            size: u64::from(padded * height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("crowd_impostor_test_readback_enc"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("device poll should succeed");
        rx.recv()
            .expect("map callback channel")
            .expect("map_async readback");

        let mapped = slice.get_mapped_range().expect("mapped staging buffer range");
        let mut out = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height as usize {
            let start = row * padded as usize;
            out.extend_from_slice(&mapped[start..start + unpadded as usize]);
        }
        drop(mapped);
        staging.unmap();
        out
    }

    fn pixel_luminance_stats(rgba8: &[u8]) -> (f64, f64, usize) {
        let mut fg_sum = 0.0_f64;
        let mut full_sum = 0.0_f64;
        let mut fg_count = 0usize;
        let total_px = rgba8.len() / 4;
        for px in rgba8.chunks_exact(4) {
            let r = f64::from(px[0]) / 255.0;
            let g = f64::from(px[1]) / 255.0;
            let b = f64::from(px[2]) / 255.0;
            let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            full_sum += lum;
            if px[3] > 0 {
                fg_sum += lum;
                fg_count += 1;
            }
        }
        let fg_mean = if fg_count > 0 {
            fg_sum / fg_count as f64
        } else {
            0.0
        };
        let full_mean = if total_px > 0 {
            full_sum / total_px as f64
        } else {
            0.0
        };
        (fg_mean, full_mean, fg_count)
    }

    #[test]
    fn crowd_impostor_wgsl_validates_and_bakes_real_genny_archetype() {
        let render_dev = WgpuRenderDevice::new_or_fallback();
        let (device, queue) = match (render_dev.device(), render_dev.queue()) {
            (Some(d), Some(q)) => (d, q),
            _ => panic!("hardware Metal/wgpu device required for crowd_impostor test"),
        };

        // Verify hemi-octahedral CPU bijection across grid samples.
        for iy in 0..OCT_GRID {
            for ix in 0..OCT_GRID {
                let uv = [ix as f32 / (OCT_GRID - 1) as f32, iy as f32 / (OCT_GRID - 1) as f32];
                let d = decode_hemi_octahedral_y_up(uv);
                assert!(d[1] >= -1e-6, "upper-hemisphere y must be >= 0: {d:?}");
                let uv2 = encode_hemi_octahedral_y_up(d);
                assert!(
                    (uv[0] - uv2[0]).abs() < 1e-4 && (uv[1] - uv2[1]).abs() < 1e-4,
                    "octahedral roundtrip drift: {uv:?} -> {d:?} -> {uv2:?}"
                );
            }
        }

        // Validate runtime WGSL via wgpu/Naga and bake a real GENNY archetype.
        let bank = FinishedArchetypeBank::build(1);
        let pose_atlas = CrowdPoseAtlas::build_default();
        let atlas = CrowdImpostorAtlas::bake(device, queue, &bank, &pose_atlas, GAIT_STROLL);
        let _pipeline = CrowdImpostorPipeline::new(
            device,
            &atlas,
            wgpu::TextureFormat::Rgba8Unorm,
            Some(wgpu::TextureFormat::Depth32Float),
        );

        assert_eq!(atlas.archetype_count(), 1);
        assert_eq!(atlas.layer_count, ATLAS_PHASES);
        assert!(atlas.vram_bytes > 0);
        let meta = atlas.archetypes[0];
        assert!(meta.center_y > 0.5 && meta.center_y < 1.3);
        assert!(meta.bounding_radius > 0.7 && meta.bounding_radius < 1.6);

        // Read back layer 0 albedo + normal and confirm non-empty coverage & finite normals in all 64 views.
        let albedo_px = readback_rgba8_layer(
            device,
            queue,
            &atlas.albedo_alpha_tex,
            ATLAS_LAYER_PX,
            ATLAS_LAYER_PX,
            0,
        );
        let normal_px = readback_rgba8_layer(
            device,
            queue,
            &atlas.normal_mat_tex,
            ATLAS_LAYER_PX,
            ATLAS_LAYER_PX,
            0,
        );

        let mut min_tile_coverage = usize::MAX;
        let mut normal_len_sum = 0.0_f64;
        let mut normal_len_cnt = 0usize;
        for ty in 0..OCT_GRID as usize {
            for tx in 0..OCT_GRID as usize {
                let mut covered = 0usize;
                for ly in 0..CELL_PX as usize {
                    for lx in 0..CELL_PX as usize {
                        let gx = tx * CELL_PX as usize + lx;
                        let gy = ty * CELL_PX as usize + ly;
                        let idx = (gy * ATLAS_LAYER_PX as usize + gx) * 4;
                        let alpha = albedo_px[idx + 3];
                        if alpha > 0 {
                            covered += 1;
                            let nx = (f32::from(normal_px[idx]) / 255.0) * 2.0 - 1.0;
                            let ny = (f32::from(normal_px[idx + 1]) / 255.0) * 2.0 - 1.0;
                            let nz = (f32::from(normal_px[idx + 2]) / 255.0) * 2.0 - 1.0;
                            let len = (nx * nx + ny * ny + nz * nz).sqrt();
                            assert!(
                                len.is_finite() && len >= 0.0 && len < 1.15,
                                "invalid Toksvig mean normal ({nx}, {ny}, {nz}) len={len} at tile ({tx},{ty})"
                            );
                            normal_len_sum += f64::from(len);
                            normal_len_cnt += 1;
                        }
                    }
                }
                assert!(
                    covered >= 40,
                    "octahedral tile ({tx},{ty}) has too little alpha coverage ({covered} px)"
                );
                min_tile_coverage = min_tile_coverage.min(covered);
            }
        }
        let mean_normal_len = normal_len_sum / normal_len_cnt.max(1) as f64;
        assert!(
            mean_normal_len > 0.75 && mean_normal_len <= 1.02,
            "unexpected mean normal coherence length: {mean_normal_len:.4}"
        );

        println!(
            "[S3] crowd_impostor bake OK: archetype={} layers={} bake_ms={:.2}ms vram_bytes={} ({:.2} MiB) min_tile_coverage={}px center_y={:.3}m radius={:.3}m",
            bank.archetypes[0].name,
            atlas.layer_count,
            atlas.bake_ms,
            atlas.vram_bytes,
            atlas.vram_bytes as f64 / (1024.0 * 1024.0),
            min_tile_coverage,
            meta.center_y,
            meta.bounding_radius,
        );
    }

    /// A thin bar and a narrow gap, which a plain cut at the usual place gets wrong.
    #[test]
    fn every_tile_keeps_the_area_that_it_covers() {
        let n = CELL_PX as usize;
        let shape = |inside: &dyn Fn(f32, f32) -> bool| -> Vec<f32> {
            (0..n * n)
                .map(|i| (0..16).filter(|k| inside((i % n) as f32 + (k % 4) as f32 / 4.0, (i / n) as f32 + (k / 4) as f32 / 4.0)).count() as f32 / 16.0)
                .collect()
        };
        let bar = shape(&|x, y| (x - 30.0 - 0.2 * y).abs() < 0.8 && (8.0..56.0).contains(&y));
        let gap = shape(&|x, y| (12.0..52.0).contains(&x) && (8.0..56.0).contains(&y) && (x - 26.0 - 0.2 * y).abs() > 0.8);
        for (name, alpha) in [("bar", bar), ("gap", gap)] {
            let covers = alpha.iter().sum::<f32>() / alpha.len() as f32;
            let table = coverage_table(&alpha).expect("something is there");
            let after: Vec<f32> = alpha.iter().map(|a| f32::from(table[(a * 255.0) as usize]) / 255.0).collect();
            let [was, is] = [&alpha, &after].map(|a| (drawn_share(a, DEFAULT_IMPOSTOR_ALPHA_CUTOFF) / covers - 1.0).abs());
            println!("{name}: {:.2} % off before, {:.2} % after", was * 100.0, is * 100.0);
            assert!(is < 0.02 && is <= was, "{name}: {was} {is}");
            assert!(table[0] == 0 && table[255] == 255 && table.is_sorted());
        }
        assert!(coverage_table(&vec![0.0; n * n]).is_none());
    }

    #[test]
    fn crowd_impostor_matches_3d_brightness_within_1_percent() {
        let render_dev = WgpuRenderDevice::new_or_fallback();
        let (device, queue) = match (render_dev.device(), render_dev.queue()) {
            (Some(d), Some(q)) => (d, q),
            _ => panic!("hardware Metal/wgpu device required for brightness parity test"),
        };

        let bank = FinishedArchetypeBank::build(1);
        let pose_atlas = CrowdPoseAtlas::build_default();
        let atlas = CrowdImpostorAtlas::bake(device, queue, &bank, &pose_atlas, GAIT_STROLL);
        let impostor_pipeline = CrowdImpostorPipeline::new(
            device,
            &atlas,
            wgpu::TextureFormat::Rgba8Unorm,
            Some(wgpu::TextureFormat::Depth32Float),
        );

        // Build identical-lighting 3D reference pipeline using CROWD_SHARED_LIGHTING_WGSL.
        let ref_wgsl = format!("{CROWD_SHARED_LIGHTING_WGSL}\n{TEST_REF_3D_WGSL}");
        let ref_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("crowd_impostor_test_ref3d_wgsl"),
            source: wgpu::ShaderSource::Wgsl(ref_wgsl.into()),
        });
        let ref_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("crowd_impostor_test_ref3d_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let ref_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("crowd_impostor_test_ref3d_pl"),
            bind_group_layouts: &[Some(&ref_bgl)],
            immediate_size: 0,
        });
        let vbo_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<BakeVertexGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 36,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Uint32,
                },
            ],
        };
        let ref_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("crowd_impostor_test_ref3d_pipeline"),
            layout: Some(&ref_pl),
            vertex: wgpu::VertexState {
                module: &ref_sm,
                entry_point: Some("vs_ref3d"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(vbo_layout)],
            },
            fragment: Some(wgpu::FragmentState {
                module: &ref_sm,
                entry_point: Some("fs_ref3d"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Skin archetype near_lod1 at phase = 0.0 (matching baked phase 0).
        let arch = &bank.archetypes[0];
        let (positions, normals) = pose_atlas.skin_mesh_cpu(&arch.near_lod1, GAIT_STROLL, 0.0);
        let ref_verts: Vec<BakeVertexGpu> = arch
            .near_lod1
            .vertices
            .iter()
            .zip(&positions)
            .zip(&normals)
            .map(|((v, &pos), &nrm)| BakeVertexGpu {
                position: pos,
                normal: normalize3(nrm),
                color: v.color,
                mat_kind: v.material_kind.min(3),
            })
            .collect();

        let ref_vbo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_impostor_test_ref_vbo"),
            size: (ref_verts.len() * size_of::<BakeVertexGpu>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ref_ibo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_impostor_test_ref_ibo"),
            size: (arch.near_lod1.indices.len() * size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&ref_vbo, 0, bytemuck::cast_slice(&ref_verts));
        queue.write_buffer(&ref_ibo, 0, bytemuck::cast_slice(&arch.near_lod1.indices));

        let lighting = CrowdLightingUniforms::default();
        let light_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_impostor_test_light_buf"),
            size: size_of::<CrowdLightingUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&light_buf, 0, bytemuck::bytes_of(&lighting));

        let ref_cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_impostor_test_ref_cam_buf"),
            size: size_of::<RefCameraUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let imp_cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_impostor_test_imp_cam_buf"),
            size: size_of::<CrowdImpostorCameraUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let instance = CrowdImpostorInstanceGpu::identity([0.0, 0.0, 0.0], 0.0, 0.0, 0);
        let imp_inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_impostor_test_imp_inst_buf"),
            size: size_of::<CrowdImpostorInstanceGpu>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&imp_inst_buf, 0, bytemuck::bytes_of(&instance));

        let ref_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("crowd_impostor_test_ref_bg"),
            layout: &ref_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ref_cam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: light_buf.as_entire_binding(),
                },
            ],
        });
        let imp_bg = impostor_pipeline.create_frame_bind_group(
            device,
            &imp_cam_buf,
            &light_buf,
            &imp_inst_buf,
        );

        let size = 256u32;
        let extent = wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        };
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("crowd_impostor_test_color"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("crowd_impostor_test_depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let center = Vec3::new(0.0, atlas.archetypes[0].center_y, 0.0);
        let dist_m = 55.0_f32;
        let elev_rad = 1.5_f32.to_radians();
        let azimuths_deg = [0.0_f32, 45.0, 135.0, 240.0];

        for az_deg in azimuths_deg {
            let az = az_deg.to_radians();
            let cam_offset = Vec3::new(
                dist_m * elev_rad.cos() * az.sin(),
                dist_m * elev_rad.sin(),
                dist_m * elev_rad.cos() * az.cos(),
            );
            let cam_pos = center + cam_offset;
            // Telephoto 3.2 deg vFOV frames the 1.72 m person sharply at 55 m inside 256x256.
            let mut cam = PerspectiveCamera3D::new(cam_pos, 3.2, 1.0);
            cam.near = 1.0;
            cam.far = 200.0;
            cam.look_at(center, Vec3::Y);
            let vp = cam.view_projection_matrix().to_cols_array_2d();

            let ref_cam_u = RefCameraUniforms {
                view_proj: vp,
                cam_pos_pad: [cam_pos.x, cam_pos.y, cam_pos.z, 0.0],
            };
            let imp_cam_u = CrowdImpostorCameraUniforms::new(
                vp,
                [cam_pos.x, cam_pos.y, cam_pos.z],
                &atlas,
            );
            queue.write_buffer(&ref_cam_buf, 0, bytemuck::bytes_of(&ref_cam_u));
            queue.write_buffer(&imp_cam_buf, 0, bytemuck::bytes_of(&imp_cam_u));

            // Render 3D reference
            {
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("crowd_impostor_test_ref_enc"),
                });
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("crowd_impostor_test_ref_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&ref_pipeline);
                pass.set_bind_group(0, &ref_bg, &[]);
                pass.set_vertex_buffer(0, ref_vbo.slice(..));
                pass.set_index_buffer(ref_ibo.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..arch.near_lod1.indices.len() as u32, 0, 0..1);
                drop(pass);
                queue.submit(Some(encoder.finish()));
            }
            let ref_rgba = readback_rgba8_layer(device, queue, &color_tex, size, size, 0);
            let (ref_fg, ref_full, ref_px) = pixel_luminance_stats(&ref_rgba);

            // Render octahedral impostor
            {
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("crowd_impostor_test_imp_enc"),
                });
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("crowd_impostor_test_imp_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                impostor_pipeline.encode_draw_instanced(&mut pass, &imp_bg, 1);
                drop(pass);
                queue.submit(Some(encoder.finish()));
            }
            let imp_rgba = readback_rgba8_layer(device, queue, &color_tex, size, size, 0);
            let (imp_fg, imp_full, imp_px) = pixel_luminance_stats(&imp_rgba);

            let fg_rel_pct = ((imp_fg - ref_fg).abs() / ref_fg.max(1e-6)) * 100.0;
            let full_rel_pct = ((imp_full - ref_full).abs() / ref_full.max(1e-6)) * 100.0;

            println!(
                "[S3] az={az_deg:>5.1}deg @55m: 3D(fg={ref_fg:.5}, full={ref_full:.5}, px={ref_px}) vs IMP(fg={imp_fg:.5}, full={imp_full:.5}, px={imp_px}) | fg_delta={fg_rel_pct:.3}% full_delta={full_rel_pct:.3}%"
            );

            assert!(
                ref_px > 1000 && imp_px > 1000,
                "expected solid foreground coverage at 55 m"
            );
            assert!(
                fg_rel_pct < 1.0,
                "foreground brightness drift at {az_deg}deg exceeded 1.0%: {fg_rel_pct:.3}% (3D={ref_fg:.5}, IMP={imp_fg:.5})"
            );
            assert!(
                full_rel_pct < 1.0,
                "full-frame brightness drift at {az_deg}deg exceeded 1.0%: {full_rel_pct:.3}% (3D={ref_full:.5}, IMP={imp_full:.5})"
            );
        }
    }

    fn build_synthetic_hemi_octahedral_atlas_rgba(width: u32, height: u32) -> Vec<u8> {
        let mut rgba = vec![0_u8; (width as usize) * (height as usize) * 4];
        let tile_w = (width / OCT_GRID).max(1);
        let tile_h = (height / OCT_GRID).max(1);
        for ty in 0..OCT_GRID {
            for tx in 0..OCT_GRID {
                let u = (tx as f32 + 0.5) / OCT_GRID as f32;
                let v = (ty as f32 + 0.5) / OCT_GRID as f32;
                let dir = decode_hemi_octahedral_y_up([u, v]);
                let view_horiz = (1.0 - dir[1] * dir[1]).sqrt().max(0.2);
                let torso_rx = (0.14 + 0.08 * dir[2].abs()) * view_horiz + 0.08;
                let limb_rx = 0.045;
                for ly in 0..tile_h {
                    let py = ((ly as f32 + 0.5) / tile_h as f32) * 2.0 - 1.0;
                    for lx in 0..tile_w {
                        let px = ((lx as f32 + 0.5) / tile_w as f32) * 2.0 - 1.0;
                        // Smooth SDF silhouette: head, torso, and two thin limbs.
                        let d_head = ((px / 0.12).powi(2) + ((py + 0.56) / 0.14).powi(2)).sqrt() - 1.0;
                        let d_torso = ((px / torso_rx).powi(2) + ((py + 0.10) / 0.34).powi(2)).sqrt() - 1.0;
                        let d_leg_l = (((px + 0.10) / limb_rx).powi(2) + ((py - 0.48) / 0.32).powi(2)).sqrt() - 1.0;
                        let d_leg_r = (((px - 0.10) / limb_rx).powi(2) + ((py - 0.48) / 0.32).powi(2)).sqrt() - 1.0;
                        let sdf = d_head.min(d_torso).min(d_leg_l).min(d_leg_r);
                        let cov = (0.5 - sdf * 6.0).clamp(0.0, 1.0);
                        let gx = (tx * tile_w + lx) as usize;
                        let gy = (ty * tile_h + ly) as usize;
                        let idx = (gy * width as usize + gx) * 4;
                        if cov > 0.0 {
                            rgba[idx] = if py < -0.35 { 196 } else { 88 };
                            rgba[idx + 1] = if py < -0.35 { 142 } else { 124 };
                            rgba[idx + 2] = if py < -0.35 { 118 } else { 164 };
                            rgba[idx + 3] = (cov * 255.0).round().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            }
        }
        rgba
    }

    #[test]
    fn crowd_impostor_atlas_preserves_albedo_coverage_across_mips_1_to_3() {
        let render_dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (render_dev.device(), render_dev.queue()) else {
            return;
        };

        let width = ATLAS_LAYER_PX;
        let height = ATLAS_LAYER_PX;
        let synthetic_rgba = build_synthetic_hemi_octahedral_atlas_rgba(width, height);

        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let tex_desc = |label| wgpu::TextureDescriptor {
            label: Some(label),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        };
        let albedo_alpha_tex = device.create_texture(&tex_desc("synthetic_impostor_albedo"));
        let normal_mat_tex = device.create_texture(&tex_desc("synthetic_impostor_normal"));
        queue.write_texture(
            albedo_alpha_tex.as_image_copy(),
            &synthetic_rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            extent,
        );
        let albedo_alpha_view = albedo_alpha_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let normal_mat_view = normal_mat_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let archetype_meta_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("synthetic_impostor_meta"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let atlas = CrowdImpostorAtlas {
            albedo_alpha_tex,
            albedo_alpha_view,
            normal_mat_tex,
            normal_mat_view,
            albedo_alpha_rgba: synthetic_rgba,
            albedo_alpha_width: width,
            albedo_alpha_height: height,
            archetypes: Vec::new(),
            archetype_meta_buffer,
            layer_count: 1,
            gait_cycle: GAIT_STROLL,
            vram_bytes: 0,
            bake_ms: 0.0,
        };

        let cfg = crate::coverage_mips::CoverageMipConfig {
            alpha_cutoff: DEFAULT_IMPOSTOR_ALPHA_CUTOFF,
            srgb_color: false,
            dilation_passes: 2,
            max_alpha_scale: 4.0,
        };
        let mips = atlas
            .build_albedo_coverage_mips(&cfg)
            .expect("build_albedo_coverage_mips should succeed");
        assert!(mips.len() >= 4, "expected at least 4 mip levels, got {}", mips.len());
        assert_eq!((mips[0].width, mips[0].height), (width, height));
        let base_cov = mips[0].coverage_fraction;
        assert!(base_cov > 0.05 && base_cov < 0.80, "unexpected base_cov={base_cov}");

        for level in 1..=3 {
            let mip = &mips[level];
            let exp_dim = ATLAS_LAYER_PX >> level;
            assert_eq!((mip.width, mip.height), (exp_dim, exp_dim));
            assert_eq!(mip.rgba.len(), (exp_dim * exp_dim * 4) as usize);
            let cov_err = (mip.coverage_fraction - base_cov).abs();
            assert!(
                cov_err < 0.03,
                "mip {level} coverage drift {cov_err:.4} exceeded 0.03 (base={base_cov:.4}, mip={:.4})",
                mip.coverage_fraction
            );
        }
    }
}
