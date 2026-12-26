// SPDX-License-Identifier: MPL-2.0
//! Causal-Driven Matsynth + Analytical `HoloPrism` Micro-Relief + Deformation-Tensor
//! Micro-BRDF + Structural `ChebyshevBrdf64` Glints + Optical->Causal Radiative Feedback
//! (`foreplay-render::rays_house::causal_matsynth`, `MPL-2.0`, zero `unsafe`, `wgpu 30`).
//!
//! Integrates directly into [`super::pipeline::RayPipeline`] with zero steady-state GPU
//! allocations and zero frame-loop CPU readbacks:
//!
//! 1. **Causal-Driven [`MatsynthCausalTile`] + Fissure Hydro-Porosity + Combustion:**
//!    Couples a `16×16` `#[repr(C)]` material tile (`height_m`, `albedo_rgb`, `roughness`,
//!    `ao`, `grain_dir_oct`, `size_m`) to [`WorldFieldCell32`] and [`ResponseCardGpu128`].
//!    Water pools strictly inside low-height fissures (`height_m < water_level`), driving
//!    `clearcoat_strength -> 1.0`, `clearcoat_roughness -> 0.02`, and `porosity_darken`,
//!    while raised crests stay dry and porous. Burning cells (`temperature_c > ignition_temp_c`
//!    and `fuel > 0`) char fissures, emit blackbody crack glow, and inject dynamic
//!    [`RaysHouseLight`] point lights via [`extract_combustion_lights`] into `GpuSceneContract`
//!    and the GPU `LightTree`.
//! 2. **Analytical [`HoloPrismFace64`] Micro-Relief + Safeguarded Halley Self-Shadowing:**
//!    [`compile_matsynth_height_to_holoprism`] compiles `height_m` into a `4×4` 2D
//!    Cosine-Chebyshev patch with a certified Lipschitz slope bound; [`WGSL_CAUSAL_MATSYNTH_EVAL`]
//!    performs safeguarded Halley intersection + horizon occlusion so rays observe true
//!    micro-relief and fissure shadows with zero extra triangles.
//! 3. **`ClusterProjectionDelta` $F$ Deformation-Tensor Micro-BRDF & $F^{-1}$ Dynamic Ruts:**
//!    Transforms rays through $F^{-1}$, samples rest-pose `Matsynth` heightfields, pushes
//!    normals back via $F^{-T}$, and deforms GGX roughness covariance ($F \Sigma F^T$) so
//!    compacted ruts (`compaction ↑`, `looseness ↓`) become glossy and anisotropic along
//!    shear while loose churned edges stay rough.
//! 4. **Micro-Facet Glint & Structural-Color [`ChebyshevBrdf64`]:**
//!    [`extract_matsynth_chebyshev_brdf`] fits directional slope variance, grain orientation,
//!    and `FabricOptics` `Charlie` sheen + anisotropic GGX into [`ChebyshevBrdf64`], paired
//!    with stochastic micro-glint NDF and thin-film structural iridescence in WGSL.
//! 5. **Bidirectional Optical->Causal Radiative Drying ([`WGSL_RADIATIVE_DRYING_FEEDBACK`]):**
//!    Feeds absorbed linear-HDR irradiance `(1 - albedo) * radiance` back into
//!    [`WorldFieldCell32`] on the GPU so sunlit puddles evaporate while shaded canopy floors
//!    retain dampness and grow `moss_affinity`.

#![forbid(unsafe_code)]

pub mod rock_material;

use std::f32::consts::PI;

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use foreplay_core::causal_field::{
    ClusterProjectionDelta, ResponseCardGpu128, ResponseEnv, WorldFieldCell32,
};
use serde::{Deserialize, Serialize};

use crate::fabric_optics::{FabricWeavePreset, charlie_directional_albedo};
use crate::gen2_moonshots::HoloPrismFace64;
use crate::gpu_scratch::{
    ComputeBinding, GpuBufferPool, create_compute_bgl, f16_bits_to_f32, f32_to_f16_bits,
};
use crate::neural_wavelet_gi::ChebyshevBrdf64;
use crate::rays_house::RaysHouseLight;
use crate::rays_house::backend::{compute_2d_dispatch_dims, compute_image_dispatch_dims};
use crate::wgpu_backend::RenderHardwareError;

mod gaussian_relief;
mod uv_print;
pub use uv_print::{UvPrintError, UvPrintReceipt, apply_matsynth_uv_print};

pub use gaussian_relief::{
    MAX_GAUSSIAN_RELIEF_LOBES, MatsynthGaussianRelief, MatsynthGaussianReliefGpu,
    MatsynthReliefHit, MatsynthReliefQueryGpu, MatsynthReliefSample, WGSL_MATSYNTH_GAUSSIAN_RELIEF,
};

/// Resolution along each axis of a [`MatsynthCausalTile`] (`16×16` texels).
pub const MATSYNTH_TILE_DIM: usize = 16;
/// Total texels per [`MatsynthCausalTile`] (`256`).
pub const MATSYNTH_TILE_TEXELS: usize = MATSYNTH_TILE_DIM * MATSYNTH_TILE_DIM;
/// Compute workgroup dimension (`8×8×1`) for screen-space Matsynth passes.
pub const CAUSAL_MATSYNTH_WORKGROUP_DIM: u32 = 8;

/// Tile behavior bitflags packed into [`MatsynthCausalTile::cell_card_delta_flags`]`[3]`.
pub const TILE_FLAG_ACTIVE: u32 = 1 << 0;
pub const TILE_FLAG_HOLOPRISM_RELIEF: u32 = 1 << 1;
pub const TILE_FLAG_DEFORM_TENSOR: u32 = 1 << 2;
pub const TILE_FLAG_FABRIC_CHARLIE: u32 = 1 << 3;
pub const TILE_FLAG_MICRO_GLINTS: u32 = 1 << 4;
pub const TILE_FLAG_STRUCTURAL_COLOR: u32 = 1 << 5;
pub const TILE_FLAGS_DEFAULT: u32 = TILE_FLAG_ACTIVE
    | TILE_FLAG_HOLOPRISM_RELIEF
    | TILE_FLAG_DEFORM_TENSOR
    | TILE_FLAG_MICRO_GLINTS;

// ============================================================================
// GPU-Aligned Matsynth & Feedback Structs
// ============================================================================

/// Single `32 B` `#[repr(C)]` Matsynth surface texel (`albedo_rgb`, `height_m`, `roughness`,
/// `ao`, `grain_dir_oct`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct MatsynthTexel32 {
    /// `[albedo_r, albedo_g, albedo_b, height_m]`
    pub albedo_height: [f32; 4],
    /// `[roughness, ao, grain_dir_oct_x, grain_dir_oct_y]`
    pub rough_ao_grain: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<MatsynthTexel32>() == 32);
const _: () = assert!(std::mem::align_of::<MatsynthTexel32>() == 16);

/// `#[repr(C)]` GPU-compatible `16×16` Matsynth surface tile (`8,416 B`) coupled directly
/// to [`WorldFieldCell32`], [`ResponseCardGpu128`], [`ClusterProjectionDelta`],
/// [`HoloPrismFace64`], and [`ChebyshevBrdf64`].
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct MatsynthCausalTile {
    /// `[origin_x, origin_y, origin_z, size_m]` (corner `u=0, v=0` in world space + physical size).
    pub world_origin_size: [f32; 4],
    /// `[cell_index, response_card_id, cluster_delta_idx, packed_flags_preset]`
    pub cell_card_delta_flags: [u32; 4],
    /// `[normal_x, normal_y, normal_z, base_anisotropy]`
    pub base_normal_aniso: [f32; 4],
    /// `[tangent_x, tangent_y, tangent_z, porosity]`
    pub base_tangent_porosity: [f32; 4],
    /// `[slope_var_x, slope_var_y, glint_density, structural_film_nm]`
    pub glint_structural: [f32; 4],
    /// `[h_min_m, h_max_m, base_f0, sss_weight]`
    pub height_bounds_f0: [f32; 4],
    /// Analytical `4×4` 2D Cosine-Chebyshev heightfield patch + Lipschitz bound (`64 B`).
    pub holoprism: HoloPrismFace64,
    /// Degree-4 Chebyshev micro-BRDF fit (`64 B`).
    pub chebyshev_brdf: ChebyshevBrdf64,
    /// `16×16` `Matsynth` surface texels (`8,192 B`).
    pub texels: [MatsynthTexel32; MATSYNTH_TILE_TEXELS],
}

const _: () = assert!(std::mem::size_of::<MatsynthCausalTile>() == 8416);
const _: () = assert!(std::mem::align_of::<MatsynthCausalTile>() == 16);

impl Default for MatsynthCausalTile {
    fn default() -> Self {
        Self::new(Vec3::ZERO, 1.0, 0, 0, 0)
    }
}

/// Pack two `f32` scalars into a single IEEE 754 binary16 pair matching WGSL `pack2x16float`.
#[inline]
#[must_use]
fn pack_f16x2(lo: f32, hi: f32) -> u32 {
    u32::from(f32_to_f16_bits(lo)) | (u32::from(f32_to_f16_bits(hi)) << 16)
}

/// Unpack a single IEEE 754 binary16 pair matching WGSL `unpack2x16float`.
#[inline]
#[must_use]
fn unpack_f16x2(word: u32) -> [f32; 2] {
    [
        f16_bits_to_f32((word & 0xFFFF) as u16),
        f16_bits_to_f32((word >> 16) as u16),
    ]
}

/// Per-pixel GPU evaluation auxiliary buffer written by [`WGSL_CAUSAL_MATSYNTH_EVAL`]
/// and consumed by [`WGSL_CAUSAL_MATSYNTH_SHADE`] (`48 B`, `94.92 MiB` at `1080p`).
///
/// Layout (`3 × vec4<u32>`, exact IEEE 754 `f16` parity with WGSL `pack2x16float` /
/// `unpack2x16float`, exact `f32` sheared tangent, exact `u32` tile id + 1):
/// - `w0`: `[pack2x16f(diff_r, diff_g), pack2x16f(diff_b, holo_ao), pack2x16f(clearcoat_s, clearcoat_r), pack2x16f(charlie_w, charlie_r)]`
/// - `w1`: `[pack2x16f(bb_r, bb_g), pack2x16f(bb_b, glint), pack2x16f(aniso_rx, aniso_ry), pack2x16f(cheb_spec, holo_dir_shadow)]`
/// - `w2`: `[onb_t.x.to_bits(), onb_t.y.to_bits(), onb_t.z.to_bits(), tile_id_p1]`
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CausalSurfaceEvalAux {
    pub w0: [u32; 4],
    pub w1: [u32; 4],
    pub w2: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<CausalSurfaceEvalAux>() == 48);
const _: () = assert!(std::mem::size_of::<CausalSurfaceEvalAux>() <= 64);
const _: () = assert!(std::mem::align_of::<CausalSurfaceEvalAux>() == 16);

impl CausalSurfaceEvalAux {
    /// Pack unpacked surface-evaluation attributes into the `48 B` GPU representation.
    #[inline]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn pack(
        diff_albedo: [f32; 3],
        holoprism_ao: f32,
        clearcoat_strength: f32,
        clearcoat_roughness: f32,
        charlie_sheen_weight: f32,
        charlie_roughness: f32,
        onb_t: [f32; 3],
        glint_factor: f32,
        bb_emissive: [f32; 3],
        aniso_rx: f32,
        aniso_ry: f32,
        cheb_spec: f32,
        holo_dir_shadow: f32,
        tile_id_p1: u32,
    ) -> Self {
        Self {
            w0: [
                pack_f16x2(diff_albedo[0], diff_albedo[1]),
                pack_f16x2(diff_albedo[2], holoprism_ao),
                pack_f16x2(clearcoat_strength, clearcoat_roughness),
                pack_f16x2(charlie_sheen_weight, charlie_roughness),
            ],
            w1: [
                pack_f16x2(bb_emissive[0], bb_emissive[1]),
                pack_f16x2(bb_emissive[2], glint_factor),
                pack_f16x2(aniso_rx, aniso_ry),
                pack_f16x2(cheb_spec, holo_dir_shadow),
            ],
            w2: [
                onb_t[0].to_bits(),
                onb_t[1].to_bits(),
                onb_t[2].to_bits(),
                tile_id_p1,
            ],
        }
    }

    /// Unpack `[diffuse_r, diffuse_g, diffuse_b, holoprism_ao]`.
    #[inline]
    #[must_use]
    pub fn diffuse_ao(self) -> [f32; 4] {
        let rg = unpack_f16x2(self.w0[0]);
        let ba = unpack_f16x2(self.w0[1]);
        [rg[0], rg[1], ba[0], ba[1]]
    }

    /// Unpack `[clearcoat_strength, clearcoat_roughness, charlie_sheen_weight, charlie_roughness]`.
    #[inline]
    #[must_use]
    pub fn clearcoat_sheen(self) -> [f32; 4] {
        let cc = unpack_f16x2(self.w0[2]);
        let ch = unpack_f16x2(self.w0[3]);
        [cc[0], cc[1], ch[0], ch[1]]
    }

    /// Unpack `[sheared_tx, sheared_ty, sheared_tz, glint_factor]`.
    #[inline]
    #[must_use]
    pub fn aniso_t_glint(self) -> [f32; 4] {
        let bg = unpack_f16x2(self.w1[1]);
        [
            f32::from_bits(self.w2[0]),
            f32::from_bits(self.w2[1]),
            f32::from_bits(self.w2[2]),
            bg[1],
        ]
    }

    /// Unpack `[blackbody_r, blackbody_g, blackbody_b, aniso_rough_y]`.
    #[inline]
    #[must_use]
    pub fn emissive_aniso_r(self) -> [f32; 4] {
        let rg = unpack_f16x2(self.w1[0]);
        let bg = unpack_f16x2(self.w1[1]);
        let ar = unpack_f16x2(self.w1[2]);
        [rg[0], rg[1], bg[0], ar[1]]
    }

    /// Unpack `[cheb_spec_scale, holoprism_dir_shadow, aniso_rough_x, tile_hit_mask]`.
    #[inline]
    #[must_use]
    pub fn cheb_shadow_irid(self) -> [f32; 4] {
        let ar = unpack_f16x2(self.w1[2]);
        let cs = unpack_f16x2(self.w1[3]);
        [cs[0], cs[1], ar[0], self.w2[3] as f32]
    }

    /// Exact `tile_index + 1` hit id (`0` = miss).
    #[inline]
    #[must_use]
    pub const fn tile_id_p1(self) -> u32 {
        self.w2[3]
    }
}

/// GPU uniform block for Causal Matsynth & Radiative Drying passes (`64 B`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CausalMatsynthUniforms {
    /// `[trace_w, trace_h, tile_count, frame_index]`
    pub dims: [u32; 4],
    /// `[cell_count, card_count, delta_count, flags]`
    pub counts: [u32; 4],
    /// `[cam_x, cam_y, cam_z, dt_sec]`
    pub cam_pos_dt: [f32; 4],
    /// `[sun_x, sun_y, sun_z, ambient_temp_c]` (sun_dir points surface -> light).
    pub sun_dir_ambient: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<CausalMatsynthUniforms>() == 64);
const _: () = assert!(std::mem::align_of::<CausalMatsynthUniforms>() == 16);

/// Fixed-point GPU accumulation record per [`WorldFieldCell32`] (`16 B`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CausalCellAccum16 {
    pub absorbed_fp: u32,
    pub pixel_count: u32,
    pub shade_pixels: u32,
    pub pad: u32,
}

const _: () = assert!(std::mem::size_of::<CausalCellAccum16>() == 16);

/// Per-cell ecological & drying telemetry emitted on GPU by [`WGSL_RADIATIVE_DRYING_FEEDBACK`] (`16 B`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct CausalEcoFeedback {
    /// Updated local moss/lichen affinity `[0, 1]`.
    pub moss_affinity: f32,
    /// Ecological drought/thermal stress `[0, 1]`.
    pub ecological_stress: f32,
    /// Mean absorbed irradiance `(1 - albedo) * radiance` over visible cell pixels.
    pub mean_absorbed_irradiance: f32,
    /// Moisture evaporated during the last radiative step.
    pub evaporated_moisture_delta: f32,
}

const _: () = assert!(std::mem::size_of::<CausalEcoFeedback>() == 16);

// ============================================================================
// MatsynthCausalTile Construction & Analytical Compilers
// ============================================================================

/// Pack tile behavior flags, [`FabricWeavePreset`] byte, and palette id into a single `u32`.
#[inline]
#[must_use]
pub const fn pack_tile_flags_preset(
    flags: u32,
    fabric_preset: Option<FabricWeavePreset>,
    palette_id: u8,
) -> u32 {
    let preset_u8 = match fabric_preset {
        Some(p) => (p.as_u32() as u8) & 0x7F | 0x80,
        None => 0,
    };
    (flags & 0xFF) | ((preset_u8 as u32) << 8) | ((palette_id as u32) << 16)
}

/// Unpack `(flags, Option<FabricWeavePreset>, palette_id)` from packed `u32`.
#[inline]
#[must_use]
pub const fn unpack_tile_flags_preset(packed: u32) -> (u32, Option<FabricWeavePreset>, u8) {
    let flags = packed & 0xFF;
    let preset_byte = ((packed >> 8) & 0xFF) as u8;
    let preset = if (preset_byte & 0x80) != 0 {
        Some(FabricWeavePreset::from_u32((preset_byte & 0x7F) as u32))
    } else {
        None
    };
    let palette_id = ((packed >> 16) & 0xFF) as u8;
    (flags, preset, palette_id)
}

/// Compile a `Matsynth` heightfield slice into an analytical [`HoloPrismFace64`]
/// (`4×4` 2D Cosine-Chebyshev + certified Lipschitz slope bound).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn compile_matsynth_height_to_holoprism(
    origin: Vec3,
    tangent_u: Vec3,
    tangent_v: Vec3,
    heights_m: &[f32],
    grid_w: usize,
    grid_h: usize,
    roughness: f32,
    metallic: f32,
    palette_id: u8,
) -> HoloPrismFace64 {
    HoloPrismFace64::compile_from_patch(
        origin, tangent_u, tangent_v, heights_m, grid_w, grid_h, roughness, metallic, palette_id,
    )
}

#[inline]
fn pcg2d_hash_cpu(px: u32, py: u32) -> u32 {
    let mut v = px
        .wrapping_mul(1_664_525)
        .wrapping_add(py.wrapping_mul(1_013_904_223))
        .wrapping_add(374_761_393);
    v = (v ^ (v >> 16)).wrapping_mul(2_246_822_519);
    v ^ (v >> 13)
}

/// Ray-differential footprint-filtered P-NDF micro-glint evaluation matching the WGSL
/// `eval_micro_glint_ndf_filtered` helper.
///
/// Smoothly blends crisp close-up discrete sparkles (`footprint_uv` small) on the `uv * 96.0`
/// micro-facet lattice into an energy-conserving smooth GGX lobe at far footprints, suppressing
/// aliasing fireflies without altering the existing unfiltered `eval_micro_glint_ndf`.
#[inline]
#[must_use]
pub fn eval_micro_glint_ndf_filtered(
    uv: [f32; 2],
    footprint_uv: f32,
    half_vec_align: f32,
    density: f32,
    roughness: f32,
) -> f32 {
    if density <= 1e-4 || half_vec_align <= 0.0 {
        return 0.0;
    }
    let r = roughness.clamp(0.04, 1.0);
    let ndh = half_vec_align.clamp(0.0, 1.0);
    let cells_across = footprint_uv.max(0.0) * 96.0;
    let footprint_area = cells_across * cells_across;
    let blend = (footprint_area / (footprint_area + 1.0)).clamp(0.0, 1.0);

    let mut discrete = 0.0_f32;
    if blend < 0.999 {
        let cx = ((uv[0] * 96.0).floor() as i32 + 1024) as u32;
        let cy = ((uv[1] * 96.0).floor() as i32 + 1024) as u32;
        let h0 = pcg2d_hash_cpu(cx, cy);
        let h1 = pcg2d_hash_cpu(cx ^ 0x9E37, cy ^ 0x85EB);
        let gate = (h0 & 1023) as f32 / 1023.0;
        if gate <= density {
            let slope_std = (r * 0.5).max(0.06);
            let j0 = ((h0 >> 10) & 1023) as f32 / 1023.0;
            let j1 = ((h1 >> 10) & 1023) as f32 / 1023.0;
            let jitter = (j0 + j1 - 1.0) * slope_std * 0.5;
            let facet_align = ((ndh.acos() + jitter).max(0.0).cos()).clamp(0.0, 1.0);
            discrete = facet_align.powf(192.0) * (1.2 + 2.5 * density);
        }
    }

    let alpha = (r * r).max(0.0016);
    let a2 = alpha * alpha;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let ggx_d = a2 / (PI * denom * denom).max(1e-6);
    let smooth_lobe = ggx_d * density * 0.5;
    discrete * (1.0 - blend) + smooth_lobe * blend
}

/// Extract directional slope variance, grain orientation, and `FabricOptics` `Charlie` sheen /
/// anisotropic GGX into a [`ChebyshevBrdf64`] plus glint/structural parameters
/// `[slope_std_parallel, slope_std_perp, glint_density, structural_film_nm]`.
#[must_use]
pub fn extract_matsynth_chebyshev_brdf(
    tile: &MatsynthCausalTile,
    fabric_preset: Option<FabricWeavePreset>,
) -> (ChebyshevBrdf64, [f32; 4]) {
    let size_m = tile.size_m().max(1e-3);
    let step_m = size_m / (MATSYNTH_TILE_DIM as f32);

    // Compute mean grain direction and mean roughness across the 16x16 texels.
    let mut sum_gx = 0.0_f32;
    let mut sum_gy = 0.0_f32;
    let mut sum_r = 0.0_f32;
    for tex in &tile.texels {
        sum_r += tex.rough_ao_grain[0];
        sum_gx += tex.rough_ao_grain[2];
        sum_gy += tex.rough_ao_grain[3];
    }
    let inv_n = 1.0 / (MATSYNTH_TILE_TEXELS as f32);
    let mean_rough = (sum_r * inv_n).clamp(0.04, 1.0);
    let g_len = (sum_gx * sum_gx + sum_gy * sum_gy).sqrt();
    let (gx, gy) = if g_len > 1e-5 {
        (sum_gx / g_len, sum_gy / g_len)
    } else {
        (1.0, 0.0)
    };
    let (px, py) = (-gy, gx);

    // Measure directional slope variances along grain (parallel) vs across grain (perp).
    let mut var_par = 0.0_f32;
    let mut var_perp = 0.0_f32;
    for y in 0..MATSYNTH_TILE_DIM {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(MATSYNTH_TILE_DIM - 1);
        let dy_span = ((yp - ym).max(1) as f32) * step_m;
        for x in 0..MATSYNTH_TILE_DIM {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(MATSYNTH_TILE_DIM - 1);
            let dx_span = ((xp - xm).max(1) as f32) * step_m;

            let hx0 = tile.texels[y * MATSYNTH_TILE_DIM + xm].albedo_height[3];
            let hx1 = tile.texels[y * MATSYNTH_TILE_DIM + xp].albedo_height[3];
            let hy0 = tile.texels[ym * MATSYNTH_TILE_DIM + x].albedo_height[3];
            let hy1 = tile.texels[yp * MATSYNTH_TILE_DIM + x].albedo_height[3];

            let sx = (hx1 - hx0) / dx_span;
            let sy = (hy1 - hy0) / dy_span;
            let s_par = sx * gx + sy * gy;
            let s_perp = sx * px + sy * py;
            var_par += s_par * s_par;
            var_perp += s_perp * s_perp;
        }
    }
    var_par *= inv_n;
    var_perp *= inv_n;

    let geo_aniso = ((var_perp - var_par).abs() / (var_perp + var_par + 1e-4)).clamp(0.0, 0.95);
    let (eff_rough, eff_aniso, sheen_w, eff_f0) = if let Some(preset) = fabric_preset {
        let u = preset.default_uniforms();
        let sheen_max = u.sheen_color_roughness[0]
            .max(u.sheen_color_roughness[1])
            .max(u.sheen_color_roughness[2]);
        let sheen_dir = charlie_directional_albedo(u.sheen_color_roughness[3], 0.25);
        let fabric_aniso = u.weave_freq_aniso[2].abs();
        let fabric_r = u.weave_freq_aniso[3];
        (
            0.5 * (mean_rough + fabric_r),
            geo_aniso.max(fabric_aniso).clamp(0.0, 0.95),
            (sheen_max * (0.45 + 0.55 * sheen_dir)).clamp(0.0, 1.0),
            u.stitch_color_specular[3].max(tile.height_bounds_f0[2]),
        )
    } else {
        (
            mean_rough,
            geo_aniso
                .max(tile.base_normal_aniso[3].abs())
                .clamp(0.0, 0.95),
            (mean_rough * 0.14).clamp(0.0, 0.35),
            tile.height_bounds_f0[2].clamp(0.01, 0.98),
        )
    };

    let brdf = ChebyshevBrdf64::fit_pbr(
        eff_rough,
        eff_f0,
        eff_aniso,
        sheen_w,
        tile.height_bounds_f0[3].clamp(0.0, 1.0),
    );
    let glint_density = if tile.glint_structural[2] > 0.0 {
        tile.glint_structural[2]
    } else if fabric_preset == Some(FabricWeavePreset::SilkSatin) {
        0.45
    } else {
        0.25
    };
    let glint_stats = [
        var_par.sqrt(),
        var_perp.sqrt(),
        glint_density,
        tile.glint_structural[3],
    ];
    (brdf, glint_stats)
}

impl MatsynthCausalTile {
    /// Create a flat default `MatsynthCausalTile` aligned to `+Y` (`tangent = +X`, `bitangent = -Z`).
    #[must_use]
    pub fn new(
        world_origin: Vec3,
        size_m: f32,
        cell_index: u32,
        response_card_id: u16,
        cluster_delta_idx: u32,
    ) -> Self {
        let size = size_m.max(1e-3);
        let texel = MatsynthTexel32 {
            albedo_height: [0.55, 0.55, 0.55, 0.0],
            rough_ao_grain: [0.65, 1.0, 1.0, 0.0],
        };
        let mut tile = Self {
            world_origin_size: [world_origin.x, world_origin.y, world_origin.z, size],
            cell_card_delta_flags: [
                cell_index,
                u32::from(response_card_id),
                cluster_delta_idx,
                pack_tile_flags_preset(TILE_FLAGS_DEFAULT, None, response_card_id as u8),
            ],
            base_normal_aniso: [0.0, 1.0, 0.0, 0.0],
            base_tangent_porosity: [1.0, 0.0, 0.0, 0.55],
            glint_structural: [0.15, 0.15, 0.25, 0.0],
            height_bounds_f0: [-0.01, 0.01, 0.04, 0.0],
            holoprism: HoloPrismFace64::default(),
            chebyshev_brdf: ChebyshevBrdf64::default(),
            texels: [texel; MATSYNTH_TILE_TEXELS],
        };
        tile.recompile_holoprism_and_brdf(None);
        tile
    }

    /// Physical tile width/length in meters.
    #[inline]
    #[must_use]
    pub const fn size_m(&self) -> f32 {
        self.world_origin_size[3]
    }

    /// World-space tile origin `(u=0, v=0)`.
    #[inline]
    #[must_use]
    pub fn world_origin(&self) -> Vec3 {
        Vec3::new(
            self.world_origin_size[0],
            self.world_origin_size[1],
            self.world_origin_size[2],
        )
    }

    /// Unit base surface normal.
    #[inline]
    #[must_use]
    pub fn base_normal(&self) -> Vec3 {
        Vec3::new(
            self.base_normal_aniso[0],
            self.base_normal_aniso[1],
            self.base_normal_aniso[2],
        )
        .normalize_or(Vec3::Y)
    }

    /// Unit base tangent orthogonalized against `base_normal`, plus bitangent such that
    /// `tangent.cross(bitangent) == base_normal`.
    #[inline]
    #[must_use]
    pub fn tangent_frame(&self) -> (Vec3, Vec3, Vec3) {
        let n = self.base_normal();
        let raw_t = Vec3::new(
            self.base_tangent_porosity[0],
            self.base_tangent_porosity[1],
            self.base_tangent_porosity[2],
        );
        let t = (raw_t - n * raw_t.dot(n)).normalize_or(if n.y.abs() < 0.9 {
            Vec3::Y.cross(n).normalize()
        } else {
            Vec3::X
        });
        let b = n.cross(t).normalize();
        (t, b, n)
    }

    /// World-space center of the tile quad.
    #[must_use]
    pub fn world_center(&self) -> Vec3 {
        let (t, b, _) = self.tangent_frame();
        self.world_origin() + (t + b) * (0.5 * self.size_m())
    }

    /// Reposition the tile (and its compiled [`HoloPrismFace64`] origin) around `center`.
    #[must_use]
    pub fn with_world_center(mut self, center: Vec3) -> Self {
        let (t, b, _) = self.tangent_frame();
        let origin = center - (t + b) * (0.5 * self.size_m());
        self.world_origin_size[0] = origin.x;
        self.world_origin_size[1] = origin.y;
        self.world_origin_size[2] = origin.z;
        self.holoprism.origin = origin.to_array();
        self
    }

    /// Bilinearly sample `height_m` at normalized UV `(u, v) in [0, 1]^2`.
    #[must_use]
    pub fn height_m_at_uv(&self, u: f32, v: f32) -> f32 {
        let fu = u.clamp(0.0, 1.0) * ((MATSYNTH_TILE_DIM - 1) as f32);
        let fv = v.clamp(0.0, 1.0) * ((MATSYNTH_TILE_DIM - 1) as f32);
        let x0 = (fu.floor() as usize).min(MATSYNTH_TILE_DIM - 1);
        let y0 = (fv.floor() as usize).min(MATSYNTH_TILE_DIM - 1);
        let x1 = (x0 + 1).min(MATSYNTH_TILE_DIM - 1);
        let y1 = (y0 + 1).min(MATSYNTH_TILE_DIM - 1);
        let tx = fu - (x0 as f32);
        let ty = fv - (y0 as f32);
        let h00 = self.texels[y0 * MATSYNTH_TILE_DIM + x0].albedo_height[3];
        let h10 = self.texels[y0 * MATSYNTH_TILE_DIM + x1].albedo_height[3];
        let h01 = self.texels[y1 * MATSYNTH_TILE_DIM + x0].albedo_height[3];
        let h11 = self.texels[y1 * MATSYNTH_TILE_DIM + x1].albedo_height[3];
        let hx0 = h00 + (h10 - h00) * tx;
        let hx1 = h01 + (h11 - h01) * tx;
        hx0 + (hx1 - hx0) * ty
    }

    /// Set full `16×16` texel arrays and recompile [`HoloPrismFace64`] + [`ChebyshevBrdf64`].
    #[allow(clippy::too_many_arguments)]
    pub fn set_fields(
        &mut self,
        height_m: &[f32; MATSYNTH_TILE_TEXELS],
        albedo_rgb: &[[f32; 3]; MATSYNTH_TILE_TEXELS],
        roughness: &[f32; MATSYNTH_TILE_TEXELS],
        ao: &[f32; MATSYNTH_TILE_TEXELS],
        grain_dir_oct: &[[f32; 2]; MATSYNTH_TILE_TEXELS],
        fabric_preset: Option<FabricWeavePreset>,
    ) {
        for i in 0..MATSYNTH_TILE_TEXELS {
            self.texels[i] = MatsynthTexel32 {
                albedo_height: [
                    albedo_rgb[i][0],
                    albedo_rgb[i][1],
                    albedo_rgb[i][2],
                    height_m[i],
                ],
                rough_ao_grain: [
                    roughness[i].clamp(0.04, 1.0),
                    ao[i].clamp(0.0, 1.0),
                    grain_dir_oct[i][0],
                    grain_dir_oct[i][1],
                ],
            };
        }
        self.recompile_holoprism_and_brdf(fabric_preset);
    }

    /// Recompile [`HoloPrismFace64`] and [`ChebyshevBrdf64`] directly from the `16×16` texels.
    pub fn recompile_holoprism_and_brdf(&mut self, fabric_preset: Option<FabricWeavePreset>) {
        let mut heights = [0.0_f32; MATSYNTH_TILE_TEXELS];
        let mut h_min = f32::INFINITY;
        let mut h_max = f32::NEG_INFINITY;
        let mut r_sum = 0.0_f32;
        for (i, tex) in self.texels.iter().enumerate() {
            let h = tex.albedo_height[3];
            heights[i] = h;
            h_min = h_min.min(h);
            h_max = h_max.max(h);
            r_sum += tex.rough_ao_grain[0];
        }
        if !h_min.is_finite() {
            h_min = -0.01;
            h_max = 0.01;
        }
        if (h_max - h_min).abs() < 1e-5 {
            h_max = h_min + 1e-4;
        }
        self.height_bounds_f0[0] = h_min;
        self.height_bounds_f0[1] = h_max;

        let mean_r = (r_sum / (MATSYNTH_TILE_TEXELS as f32)).clamp(0.04, 1.0);
        let (t, b, _) = self.tangent_frame();
        let size = self.size_m();
        let palette_id = (self.cell_card_delta_flags[1] & 0xFF) as u8;
        self.holoprism = compile_matsynth_height_to_holoprism(
            self.world_origin(),
            t * size,
            b * size,
            &heights,
            MATSYNTH_TILE_DIM,
            MATSYNTH_TILE_DIM,
            mean_r,
            0.0,
            palette_id,
        );

        let (brdf, glint_stats) = extract_matsynth_chebyshev_brdf(self, fabric_preset);
        self.chebyshev_brdf = brdf;
        self.glint_structural[0] = glint_stats[0];
        self.glint_structural[1] = glint_stats[1];
        self.glint_structural[2] = glint_stats[2];

        let (cur_flags, _, _) = unpack_tile_flags_preset(self.cell_card_delta_flags[3]);
        let next_flags = if fabric_preset.is_some() {
            cur_flags | TILE_FLAG_FABRIC_CHARLIE
        } else {
            cur_flags
        };
        self.cell_card_delta_flags[3] =
            pack_tile_flags_preset(next_flags, fabric_preset, palette_id);
    }

    /// Procedural cracked stone / granite tile: deep low-height fissures (`height_m ~ -0.02 m`)
    /// separated by raised porous stone blocks (`height_m ~ +0.02 m`).
    #[must_use]
    pub fn procedural_stone_fissures(
        world_origin: Vec3,
        size_m: f32,
        cell_index: u32,
        response_card_id: u16,
        cluster_delta_idx: u32,
    ) -> Self {
        let mut tile = Self::new(
            world_origin,
            size_m,
            cell_index,
            response_card_id,
            cluster_delta_idx,
        );
        tile.base_tangent_porosity[3] = 0.72;
        tile.glint_structural[2] = 0.35;
        let mut heights = [0.0_f32; MATSYNTH_TILE_TEXELS];
        let mut albedos = [[0.55_f32; 3]; MATSYNTH_TILE_TEXELS];
        let mut roughs = [0.75_f32; MATSYNTH_TILE_TEXELS];
        let mut aos = [1.0_f32; MATSYNTH_TILE_TEXELS];
        let mut grains = [[1.0_f32, 0.0]; MATSYNTH_TILE_TEXELS];

        for y in 0..MATSYNTH_TILE_DIM {
            let v = (y as f32 + 0.5) / (MATSYNTH_TILE_DIM as f32);
            for x in 0..MATSYNTH_TILE_DIM {
                let u = (x as f32 + 0.5) / (MATSYNTH_TILE_DIM as f32);
                let idx = y * MATSYNTH_TILE_DIM + x;
                // Cross-grid cobblestone / granite fissures around u=0.5 and v=0.5
                let du = (u - 0.5).abs();
                let dv = (v - 0.5).abs();
                let crack_d = du.min(dv);
                let in_fissure = crack_d < 0.14;
                let ridge_wave = ((u * PI * 2.0).cos() * (v * PI * 2.0).cos()) * 0.004;
                let h = if in_fissure {
                    -0.022 + 0.04 * crack_d
                } else {
                    0.018 + ridge_wave
                };
                heights[idx] = h;
                albedos[idx] = if in_fissure {
                    [0.42, 0.41, 0.40]
                } else {
                    [0.64, 0.62, 0.59]
                };
                roughs[idx] = if in_fissure { 0.45 } else { 0.84 };
                aos[idx] = if in_fissure { 0.58 } else { 0.98 };
                let ang = u * PI;
                grains[idx] = [ang.cos(), ang.sin()];
            }
        }
        tile.set_fields(&heights, &albedos, &roughs, &aos, &grains, None);
        tile
    }

    /// Procedural corrugated wood bark / timber tile with deep combustible cracks.
    #[must_use]
    pub fn procedural_wood_bark(
        world_origin: Vec3,
        size_m: f32,
        cell_index: u32,
        response_card_id: u16,
        cluster_delta_idx: u32,
    ) -> Self {
        let mut tile = Self::new(
            world_origin,
            size_m,
            cell_index,
            response_card_id,
            cluster_delta_idx,
        );
        tile.base_tangent_porosity[3] = 0.65;
        tile.base_normal_aniso[3] = 0.55;
        let mut heights = [0.0_f32; MATSYNTH_TILE_TEXELS];
        let mut albedos = [[0.35_f32, 0.22, 0.12]; MATSYNTH_TILE_TEXELS];
        let mut roughs = [0.85_f32; MATSYNTH_TILE_TEXELS];
        let mut aos = [1.0_f32; MATSYNTH_TILE_TEXELS];
        let mut grains = [[0.0_f32, 1.0]; MATSYNTH_TILE_TEXELS];

        for y in 0..MATSYNTH_TILE_DIM {
            let v = (y as f32 + 0.5) / (MATSYNTH_TILE_DIM as f32);
            for x in 0..MATSYNTH_TILE_DIM {
                let u = (x as f32 + 0.5) / (MATSYNTH_TILE_DIM as f32);
                let idx = y * MATSYNTH_TILE_DIM + x;
                // Longitudinal bark furrows along v
                let furrow = (u * PI * 6.0).cos();
                let h = 0.025 * furrow + 0.005 * (v * PI * 4.0).sin();
                heights[idx] = h;
                let crest = (furrow * 0.5 + 0.5).clamp(0.0, 1.0);
                albedos[idx] = [
                    0.18 + 0.24 * crest,
                    0.11 + 0.15 * crest,
                    0.06 + 0.08 * crest,
                ];
                roughs[idx] = 0.72 + 0.20 * (1.0 - crest);
                aos[idx] = 0.45 + 0.55 * crest;
                grains[idx] = [0.08, 0.996];
            }
        }
        tile.set_fields(&heights, &albedos, &roughs, &aos, &grains, None);
        tile
    }

    /// Procedural anisotropic soil/snow track tile coupled to [`ClusterProjectionDelta`] $F$.
    #[must_use]
    pub fn procedural_deformable_track(
        world_origin: Vec3,
        size_m: f32,
        cell_index: u32,
        response_card_id: u16,
        cluster_delta_idx: u32,
    ) -> Self {
        let mut tile = Self::new(
            world_origin,
            size_m,
            cell_index,
            response_card_id,
            cluster_delta_idx,
        );
        tile.base_tangent_porosity[3] = 0.55;
        tile.base_normal_aniso[3] = 0.45;
        tile.glint_structural[2] = 0.55;
        let mut heights = [0.0_f32; MATSYNTH_TILE_TEXELS];
        let mut albedos = [[0.72_f32, 0.74, 0.78]; MATSYNTH_TILE_TEXELS];
        let mut roughs = [0.42_f32; MATSYNTH_TILE_TEXELS];
        let mut aos = [1.0_f32; MATSYNTH_TILE_TEXELS];
        let mut grains = [[0.0_f32, 1.0]; MATSYNTH_TILE_TEXELS];

        for y in 0..MATSYNTH_TILE_DIM {
            let v = (y as f32 + 0.5) / (MATSYNTH_TILE_DIM as f32);
            for x in 0..MATSYNTH_TILE_DIM {
                let u = (x as f32 + 0.5) / (MATSYNTH_TILE_DIM as f32);
                let idx = y * MATSYNTH_TILE_DIM + x;
                // Diagonal tread micro-ridges
                let tread = ((u * 4.0 + v * 2.0) * PI).sin();
                heights[idx] = 0.012 * tread;
                albedos[idx] = [
                    0.68 + 0.06 * tread,
                    0.70 + 0.06 * tread,
                    0.75 + 0.06 * tread,
                ];
                roughs[idx] = 0.38 + 0.14 * (1.0 - tread * 0.5);
                aos[idx] = 0.82 + 0.18 * tread;
                grains[idx] = [0.0, 1.0];
            }
        }
        tile.set_fields(&heights, &albedos, &roughs, &aos, &grains, None);
        tile
    }

    /// Procedural textile / iridescent structural-color tile powered by `FabricOptics` +
    /// [`ChebyshevBrdf64`] + micro-glints.
    #[must_use]
    pub fn procedural_fabric_patch(
        world_origin: Vec3,
        size_m: f32,
        cell_index: u32,
        response_card_id: u16,
        cluster_delta_idx: u32,
        preset: FabricWeavePreset,
        structural_film_nm: f32,
    ) -> Self {
        let mut tile = Self::new(
            world_origin,
            size_m,
            cell_index,
            response_card_id,
            cluster_delta_idx,
        );
        let u_fab = preset.default_uniforms();
        tile.base_tangent_porosity[3] = u_fab.base_albedo_porosity[3];
        tile.base_normal_aniso[3] = u_fab.weave_freq_aniso[2];
        tile.glint_structural[2] = 0.72;
        tile.glint_structural[3] = structural_film_nm.max(0.0);
        tile.height_bounds_f0[2] = u_fab.stitch_color_specular[3].max(0.04);

        let mut flags = TILE_FLAGS_DEFAULT | TILE_FLAG_FABRIC_CHARLIE;
        if structural_film_nm > 1.0 {
            flags |= TILE_FLAG_STRUCTURAL_COLOR;
        }
        tile.cell_card_delta_flags[3] =
            pack_tile_flags_preset(flags, Some(preset), response_card_id as u8);

        let mut heights = [0.0_f32; MATSYNTH_TILE_TEXELS];
        let mut albedos = [[
            u_fab.base_albedo_porosity[0],
            u_fab.base_albedo_porosity[1],
            u_fab.base_albedo_porosity[2],
        ]; MATSYNTH_TILE_TEXELS];
        let mut roughs = [u_fab.weave_freq_aniso[3]; MATSYNTH_TILE_TEXELS];
        let mut aos = [1.0_f32; MATSYNTH_TILE_TEXELS];
        let mut grains = [[1.0_f32, 0.0]; MATSYNTH_TILE_TEXELS];

        for y in 0..MATSYNTH_TILE_DIM {
            let v = (y as f32 + 0.5) / (MATSYNTH_TILE_DIM as f32);
            for x in 0..MATSYNTH_TILE_DIM {
                let u = (x as f32 + 0.5) / (MATSYNTH_TILE_DIM as f32);
                let idx = y * MATSYNTH_TILE_DIM + x;
                let warp = (u * PI * 8.0).cos();
                let weft = (v * PI * 8.0).cos();
                heights[idx] = 0.004 * (warp - weft);
                let sheen_mix = 0.5 + 0.5 * warp * weft;
                albedos[idx] = [
                    u_fab.base_albedo_porosity[0] * (0.85 + 0.20 * sheen_mix),
                    u_fab.base_albedo_porosity[1] * (0.85 + 0.20 * sheen_mix),
                    u_fab.base_albedo_porosity[2] * (0.85 + 0.20 * sheen_mix),
                ];
                roughs[idx] =
                    (u_fab.weave_freq_aniso[3] * (0.9 + 0.15 * (1.0 - sheen_mix))).clamp(0.04, 1.0);
                aos[idx] = 0.85 + 0.15 * sheen_mix;
                grains[idx] = if warp.abs() >= weft.abs() {
                    [1.0, 0.0]
                } else {
                    [0.0, 1.0]
                };
            }
        }
        tile.set_fields(&heights, &albedos, &roughs, &aos, &grains, Some(preset));
        tile
    }

    /// Procedural `HoloPrism` ridge/valley heightfield tile for analytical self-shadow verification.
    #[must_use]
    pub fn procedural_holoprism_ridges(
        world_origin: Vec3,
        size_m: f32,
        cell_index: u32,
        response_card_id: u16,
        cluster_delta_idx: u32,
        amplitude_m: f32,
    ) -> Self {
        let mut tile = Self::new(
            world_origin,
            size_m,
            cell_index,
            response_card_id,
            cluster_delta_idx,
        );
        let mut heights = [0.0_f32; MATSYNTH_TILE_TEXELS];
        let mut albedos = [[0.78_f32, 0.78, 0.78]; MATSYNTH_TILE_TEXELS];
        let mut roughs = [0.55_f32; MATSYNTH_TILE_TEXELS];
        let mut aos = [1.0_f32; MATSYNTH_TILE_TEXELS];
        let mut grains = [[0.0_f32, 1.0]; MATSYNTH_TILE_TEXELS];

        for y in 0..MATSYNTH_TILE_DIM {
            for x in 0..MATSYNTH_TILE_DIM {
                let u = (x as f32 + 0.5) / (MATSYNTH_TILE_DIM as f32);
                let idx = y * MATSYNTH_TILE_DIM + x;
                // Strong cosine ridge along u in [0, 1]: crest at u=0,1; deep valley at u=0.5
                let wave = (2.0 * PI * u).cos();
                heights[idx] = amplitude_m * wave;
                albedos[idx] = [0.80, 0.79, 0.77];
                roughs[idx] = 0.55;
                aos[idx] = 0.75 + 0.25 * (wave * 0.5 + 0.5);
                grains[idx] = [0.0, 1.0];
            }
        }
        tile.set_fields(&heights, &albedos, &roughs, &aos, &grains, None);
        tile
    }
}

// ============================================================================
// Moonshot 1 Helper: Combustion Light Extraction -> LightTree Injection
// ============================================================================

/// Extract dynamic blackbody point lights from burning [`MatsynthCausalTile`]s whose
/// coupled [`WorldFieldCell32`] exceeds [`ResponseCardGpu128`]'s `ignition_temp_c`
/// with `fuel > 0.01` (or glows as hot embers `temperature_c > 350 C`).
#[must_use]
pub fn extract_combustion_lights(
    tiles: &[MatsynthCausalTile],
    cells: &[WorldFieldCell32],
    cards: &[ResponseCardGpu128],
) -> Vec<RaysHouseLight> {
    let mut out = Vec::new();
    let env = ResponseEnv::default();

    for tile in tiles {
        let (flags, _, _) = unpack_tile_flags_preset(tile.cell_card_delta_flags[3]);
        if (flags & TILE_FLAG_ACTIVE) == 0 {
            continue;
        }
        let cell_idx = tile.cell_card_delta_flags[0] as usize;
        let card_idx = tile.cell_card_delta_flags[1] as usize;
        let (Some(cell), Some(card)) = (cells.get(cell_idx), cards.get(card_idx)) else {
            continue;
        };

        let u = cell.unpack_all();
        let ignition = card.combustion[0];
        let is_burning = u.fuel > 0.01 && u.temperature_c > ignition;
        if !is_burning && u.temperature_c <= 350.0 {
            continue;
        }

        let eval = card.evaluate(cell, &env);
        if eval.emissive_intensity <= 1e-4 {
            continue;
        }

        let size = tile.size_m().max(0.25);
        let center = tile.world_center() + tile.base_normal() * (0.14 * size);
        let gain = eval.emissive_intensity * 4.5 * size;
        let rad = [
            eval.emissive_rgb[0] * gain,
            eval.emissive_rgb[1] * gain,
            eval.emissive_rgb[2] * gain,
        ];
        let luma = (0.2126 * rad[0] + 0.7152 * rad[1] + 0.0722 * rad[2]).max(0.0);
        let radius = (3.2 * size).clamp(1.5, 10.0);
        out.push(RaysHouseLight {
            pos_radius: [center.x, center.y, center.z, radius],
            color_power: [rad[0], rad[1], rad[2], luma * 4.0 * PI],
            dir_kind: [0.0, 1.0, 0.0, 0.0],
        });
    }
    out
}

// ============================================================================
// Scene Container Attached to RayPipeline
// ============================================================================

/// Complete Causal Matsynth state attached to [`super::pipeline::RayPipeline`].
#[derive(Clone, Debug)]
pub struct CausalMatsynthScene {
    pub tiles: Vec<MatsynthCausalTile>,
    pub cells: Vec<WorldFieldCell32>,
    pub cards: Vec<ResponseCardGpu128>,
    pub deltas: Vec<ClusterProjectionDelta>,
    pub dt_sec: f32,
    pub ambient_temp_c: f32,
    pub enable_radiative_feedback: bool,
}

impl CausalMatsynthScene {
    /// Construct a scene using the curated 9-material [`ResponseCardGpu128`] palette.
    #[must_use]
    pub fn new(
        tiles: Vec<MatsynthCausalTile>,
        cells: Vec<WorldFieldCell32>,
        deltas: Vec<ClusterProjectionDelta>,
    ) -> Self {
        let palette = foreplay_core::causal_field::ResponsePalette::curated_default();
        Self {
            tiles,
            cells,
            cards: palette.gpu_cards(),
            deltas,
            dt_sec: 1.0 / 30.0,
            ambient_temp_c: 18.0,
            enable_radiative_feedback: true,
        }
    }
}

// ============================================================================
// WGSL Compute Shaders (Six Storage Bindings by Default, Eight for the Gaussian Preview)
// ============================================================================

const WGSL_CAUSAL_COMMON: &str = r#"
const PI: f32 = 3.14159265359;
const MATSYNTH_DIM: u32 = 16u;
const TILE_FLAG_ACTIVE: u32 = 1u;
const TILE_FLAG_HOLOPRISM_RELIEF: u32 = 2u;
const TILE_FLAG_DEFORM_TENSOR: u32 = 4u;
const TILE_FLAG_FABRIC_CHARLIE: u32 = 8u;
const TILE_FLAG_MICRO_GLINTS: u32 = 16u;
const TILE_FLAG_STRUCTURAL_COLOR: u32 = 32u;

struct CausalMatsynthUniforms {
    dims: vec4<u32>,
    counts: vec4<u32>,
    cam_pos_dt: vec4<f32>,
    sun_dir_ambient: vec4<f32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

struct DenoiserPixelInput {
    diffuse_rgb_refl_dist: vec4<f32>,
    specular_rgb_reactive: vec4<f32>,
    emissive_pad: vec4<f32>,
};

struct MatsynthTexel32 {
    albedo_height: vec4<f32>,
    rough_ao_grain: vec4<f32>,
};

struct ChebyshevBrdf64 {
    ggx_cheb: vec4<f32>,
    sheen_cheb: vec4<f32>,
    subsurface_cheb: vec4<f32>,
    params: vec4<f32>,
};

struct MatsynthCausalTileGpu {
    world_origin_size: vec4<f32>,
    cell_card_delta_flags: vec4<u32>,
    base_normal_aniso: vec4<f32>,
    base_tangent_porosity: vec4<f32>,
    glint_structural: vec4<f32>,
    height_bounds_f0: vec4<f32>,
    holoprism_words: array<vec4<u32>, 4>,
    chebyshev_brdf: ChebyshevBrdf64,
    texels: array<MatsynthTexel32, 256>,
};

struct WorldFieldCell32Gpu {
    words0: vec4<u32>,
    words1: vec4<u32>,
};

struct ResponseCardGpu128 {
    expert_bias: vec4<f32>,
    mech_params: vec4<f32>,
    thermo_hydro: vec4<f32>,
    combustion: vec4<f32>,
    optical_wet: vec4<f32>,
    acoustic_modal: vec4<f32>,
    eco_flora: vec4<f32>,
    expert_temp_moist_mtx: vec4<f32>,
};

struct ClusterProjectionDeltaGpu {
    words0: vec4<u32>,
    words1: vec4<u32>,
};

struct CausalSurfaceEvalAux {
    w0: vec4<u32>,
    w1: vec4<u32>,
    w2: vec4<u32>,
};

fn zero_causal_surface_aux() -> CausalSurfaceEvalAux {
    return CausalSurfaceEvalAux(vec4<u32>(0u), vec4<u32>(0u), vec4<u32>(0u));
}

fn pack_causal_surface_aux(
    diff_albedo: vec3<f32>,
    holoprism_ao: f32,
    clearcoat_strength: f32,
    clearcoat_roughness: f32,
    charlie_w: f32,
    charlie_r: f32,
    onb_t: vec3<f32>,
    glint: f32,
    bb_emissive: vec3<f32>,
    aniso_rx: f32,
    aniso_ry: f32,
    cheb_spec: f32,
    holo_dir_shadow: f32,
    tile_id_p1: u32,
) -> CausalSurfaceEvalAux {
    let w0 = vec4<u32>(
        pack2x16float(vec2<f32>(diff_albedo.x, diff_albedo.y)),
        pack2x16float(vec2<f32>(diff_albedo.z, holoprism_ao)),
        pack2x16float(vec2<f32>(clearcoat_strength, clearcoat_roughness)),
        pack2x16float(vec2<f32>(charlie_w, charlie_r)),
    );
    let w1 = vec4<u32>(
        pack2x16float(vec2<f32>(bb_emissive.x, bb_emissive.y)),
        pack2x16float(vec2<f32>(bb_emissive.z, glint)),
        pack2x16float(vec2<f32>(aniso_rx, aniso_ry)),
        pack2x16float(vec2<f32>(cheb_spec, holo_dir_shadow)),
    );
    let w2 = vec4<u32>(
        bitcast<u32>(onb_t.x),
        bitcast<u32>(onb_t.y),
        bitcast<u32>(onb_t.z),
        tile_id_p1,
    );
    return CausalSurfaceEvalAux(w0, w1, w2);
}

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-10) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn invert_mat3_safe(m: mat3x3<f32>) -> mat3x3<f32> {
    let c0 = m[0];
    let c1 = m[1];
    let c2 = m[2];
    let r0 = cross(c1, c2);
    let r1 = cross(c2, c0);
    let r2 = cross(c0, c1);
    let det = dot(c0, r0);
    if (abs(det) < 1e-4) {
        return mat3x3<f32>(
            vec3<f32>(1.0, 0.0, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
        );
    }
    let inv_det = 1.0 / det;
    return transpose(mat3x3<f32>(r0 * inv_det, r1 * inv_det, r2 * inv_det));
}

fn unpack_delta_f(d: ClusterProjectionDeltaGpu) -> mat3x3<f32> {
    let f00_10 = unpack2x16float(d.words0.x);
    let f20_det = unpack2x16float(d.words0.y);
    let f01_11 = unpack2x16float(d.words0.z);
    let f21_frac = unpack2x16float(d.words0.w);
    let f02_12 = unpack2x16float(d.words1.x);
    let f22_str = unpack2x16float(d.words1.y);
    return mat3x3<f32>(
        vec3<f32>(f00_10.x, f00_10.y, f20_det.x),
        vec3<f32>(f01_11.x, f01_11.y, f21_frac.x),
        vec3<f32>(f02_12.x, f02_12.y, f22_str.x),
    );
}

fn tile_frame(tile: MatsynthCausalTileGpu) -> mat3x3<f32> {
    let n = safe_normalize(tile.base_normal_aniso.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let raw_t = tile.base_tangent_porosity.xyz;
    let ortho_t = raw_t - n * dot(raw_t, n);
    let fb_t = select(vec3<f32>(1.0, 0.0, 0.0), normalize(cross(vec3<f32>(0.0, 1.0, 0.0), n)), abs(n.y) < 0.9);
    let t = safe_normalize(ortho_t, fb_t);
    let b = normalize(cross(n, t));
    return mat3x3<f32>(t, b, n);
}



fn holoprism_coeff(hp: array<vec4<u32>, 4>, idx: u32) -> f32 {
    let amp = bitcast<f32>(hp[2].y);
    let word = select(
        select(hp[3].x, hp[3].y, idx >= 4u),
        select(hp[3].z, hp[3].w, idx >= 12u),
        idx >= 8u,
    );
    let shift = (idx & 3u) * 8u;
    let raw = (word >> shift) & 0xFFu;
    let q = select(f32(raw), f32(raw) - 256.0, raw >= 128u);
    return (q / 127.0) * amp;
}

struct HoloJet2 {
    h: f32,
    dh_du: f32,
    dh_dv: f32,
    d2h_du2: f32,
    d2h_duv: f32,
    d2h_dv2: f32,
};

fn eval_holoprism_jet2(hp: array<vec4<u32>, 4>, uv_in: vec2<f32>) -> HoloJet2 {
    let u = clamp(uv_in.x, 0.0, 1.0);
    let v = clamp(uv_in.y, 0.0, 1.0);
    let su = sin(PI * u);
    let cu = cos(PI * u);
    let sv = sin(PI * v);
    let cv = cos(PI * v);

    let phi_u = array<f32, 4>(1.0, cu, 2.0 * cu * cu - 1.0, cu * (4.0 * cu * cu - 3.0));
    let dphi_u = array<f32, 4>(0.0, -PI * su, -4.0 * PI * cu * su, -3.0 * PI * su * (4.0 * cu * cu - 1.0));
    let d2phi_u = array<f32, 4>(0.0, -(PI * PI) * phi_u[1], -(4.0 * PI * PI) * phi_u[2], -(9.0 * PI * PI) * phi_u[3]);

    let phi_v = array<f32, 4>(1.0, cv, 2.0 * cv * cv - 1.0, cv * (4.0 * cv * cv - 3.0));
    let dphi_v = array<f32, 4>(0.0, -PI * sv, -4.0 * PI * cv * sv, -3.0 * PI * sv * (4.0 * cv * cv - 1.0));
    let d2phi_v = array<f32, 4>(0.0, -(PI * PI) * phi_v[1], -(4.0 * PI * PI) * phi_v[2], -(9.0 * PI * PI) * phi_v[3]);

    var h = 0.0;
    var dh_du = 0.0;
    var dh_dv = 0.0;
    var d2h_du2 = 0.0;
    var d2h_duv = 0.0;
    var d2h_dv2 = 0.0;
    for (var m: u32 = 0u; m < 4u; m = m + 1u) {
        let pu = phi_u[m];
        let dpu = dphi_u[m];
        let d2pu = d2phi_u[m];
        for (var n: u32 = 0u; n < 4u; n = n + 1u) {
            let c = holoprism_coeff(hp, m * 4u + n);
            let pv = phi_v[n];
            let dpv = dphi_v[n];
            let d2pv = d2phi_v[n];
            h = h + c * pu * pv;
            dh_du = dh_du + c * dpu * pv;
            dh_dv = dh_dv + c * pu * dpv;
            d2h_du2 = d2h_du2 + c * d2pu * pv;
            d2h_duv = d2h_duv + c * dpu * dpv;
            d2h_dv2 = d2h_dv2 + c * pu * d2pv;
        }
    }
    return HoloJet2(h, dh_du, dh_dv, d2h_du2, d2h_duv, d2h_dv2);
}

fn eval_chebyshev_clenshaw(c: vec4<f32>, x: f32) -> f32 {
    let xc = clamp(x, -1.0, 1.0);
    let two_x = 2.0 * xc;
    let b3 = c.w;
    let b2 = two_x * b3 + c.z;
    let b1 = two_x * b2 + (c.y - b3);
    return xc * b1 + (c.x - b2);
}

fn eval_charlie_ndf(roughness: f32, ndh: f32) -> f32 {
    let alpha = clamp(roughness, 0.02, 1.0);
    let inv_r = 1.0 / alpha;
    let ndh_c = clamp(ndh, 0.0, 1.0);
    let sin_t = sqrt(max(1.0 - ndh_c * ndh_c, 0.0));
    return (2.0 + inv_r) * pow(max(sin_t, 1e-4), inv_r) / (2.0 * PI);
}

fn charlie_l_curve(alpha: f32, x: f32) -> f32 {
    let w = (1.0 - alpha) * (1.0 - alpha);
    let a = mix(21.5473, 25.3245, w);
    let b = mix(3.82987, 3.32435, w);
    let c = mix(0.19823, 0.16801, w);
    let d = mix(-1.97760, -1.27393, w);
    let e = mix(-4.32054, -4.85967, w);
    return a / (1.0 + b * pow(max(x, 1e-4), c)) + d * x + e;
}

fn eval_charlie_lambda(roughness: f32, cos_t: f32) -> f32 {
    let alpha = clamp(roughness, 0.02, 1.0);
    let x = clamp(cos_t, 1e-4, 1.0);
    let arg = select(
        2.0 * charlie_l_curve(alpha, 0.5) - charlie_l_curve(alpha, 1.0 - x),
        charlie_l_curve(alpha, x),
        x < 0.5,
    );
    return exp(clamp(arg, -30.0, 24.0));
}

fn eval_charlie_vis(roughness: f32, ndv: f32, ndl: f32) -> f32 {
    let alpha = clamp(roughness, 0.02, 1.0);
    let v = clamp(ndv, 1e-4, 1.0);
    let l = clamp(ndl, 1e-4, 1.0);
    let lv = eval_charlie_lambda(alpha, v);
    let ll = min(pow(eval_charlie_lambda(alpha, l), 1.0 + 2.0 * pow(1.0 - l, 8.0)), 1e12);
    let denom = max(4.0 * v * l * (1.0 + lv + ll), 1e-4);
    return min(1.0 / denom, 1.0 / (4.0 * v * l));
}

fn thin_film_iridescence_rgb(film_nm: f32, ndv: f32) -> vec3<f32> {
    if (film_nm <= 1.0) { return vec3<f32>(1.0); }
    let opd = 2.0 * 1.38 * film_nm * max(ndv, 0.12);
    let wl = vec3<f32>(630.0, 532.0, 465.0);
    let phase = (2.0 * PI * opd) / wl;
    return clamp(0.55 + 0.45 * cos(phase), vec3<f32>(0.12), vec3<f32>(1.35));
}

fn pcg2d_hash(p: vec2<u32>) -> u32 {
    var v = p.x * 1664525u + p.y * 1013904223u + 374761393u;
    v = (v ^ (v >> 16u)) * 2246822519u;
    return v ^ (v >> 13u);
}

fn eval_micro_glint_ndf(uv: vec2<f32>, v_tan: vec3<f32>, l_tan: vec3<f32>, slope_std: vec2<f32>, density: f32) -> f32 {
    if (density <= 1e-4) { return 0.0; }
    let h = safe_normalize(v_tan + l_tan, vec3<f32>(0.0, 0.0, 1.0));
    if (h.z <= 0.05) { return 0.0; }
    let cell = vec2<u32>(vec2<i32>(floor(uv * 96.0)) + vec2<i32>(1024));
    let h0 = pcg2d_hash(cell);
    let h1 = pcg2d_hash(cell ^ vec2<u32>(0x9E37u, 0x85EBu));
    let gate = f32(h0 & 1023u) / 1023.0;
    if (gate > density) { return 0.0; }
    let rx = (f32((h0 >> 10u) & 1023u) / 1023.0 - 0.5) * 2.0 * max(slope_std.x, 0.12);
    let ry = (f32((h1 >> 10u) & 1023u) / 1023.0 - 0.5) * 2.0 * max(slope_std.y, 0.12);
    let facet_n = normalize(vec3<f32>(-rx, -ry, 1.0));
    let align = max(dot(facet_n, h), 0.0);
    return pow(align, 192.0) * (1.2 + 2.5 * density);
}

fn eval_micro_glint_ndf_filtered(uv: vec2<f32>, footprint_uv: f32, half_vec_align: f32, density: f32, roughness: f32) -> f32 {
    if (density <= 1e-4 || half_vec_align <= 0.0) { return 0.0; }
    let r = clamp(roughness, 0.04, 1.0);
    let ndh = clamp(half_vec_align, 0.0, 1.0);
    let cells_across = max(footprint_uv, 0.0) * 96.0;
    let footprint_area = cells_across * cells_across;
    let blend = clamp(footprint_area / (footprint_area + 1.0), 0.0, 1.0);

    // Discrete close-up glint cell evaluation (matches uv * 96.0 lattice).
    var discrete = 0.0;
    if (blend < 0.999) {
        let cell = vec2<u32>(vec2<i32>(floor(uv * 96.0)) + vec2<i32>(1024));
        let h0 = pcg2d_hash(cell);
        let h1 = pcg2d_hash(cell ^ vec2<u32>(0x9E37u, 0x85EBu));
        let gate = f32(h0 & 1023u) / 1023.0;
        if (gate <= density) {
            let slope_std = max(r * 0.5, 0.06);
            let jitter = ((f32((h0 >> 10u) & 1023u) / 1023.0) + (f32((h1 >> 10u) & 1023u) / 1023.0) - 1.0) * slope_std * 0.5;
            let facet_align = clamp(cos(max(acos(ndh) + jitter, 0.0)), 0.0, 1.0);
            discrete = pow(facet_align, 192.0) * (1.2 + 2.5 * density);
        }
    }

    // Energy-conserving smooth GGX limit at far footprints (eliminates sparkle aliasing).
    let alpha = max(r * r, 0.0016);
    let a2 = alpha * alpha;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let ggx_d = a2 / max(PI * denom * denom, 1e-6);
    let smooth_lobe = ggx_d * density * 0.5;
    return mix(discrete, smooth_lobe, blend);
}
"#;

/// Stage 1: GPU Causal Matsynth evaluation (`WGSL_CAUSAL_MATSYNTH_EVAL`).
/// Evaluates $F^{-1}$ dynamic ruts, `HoloPrism` Halley micro-relief + self-shadowing,
/// fissure hydro-porosity, combustion blackbody glow, and `ChebyshevBrdf64` + glints.
pub const WGSL_CAUSAL_MATSYNTH_EVAL: &str = r#"
@group(0) @binding(0) var<uniform> u: CausalMatsynthUniforms;
@group(0) @binding(1) var<storage, read> tiles: array<MatsynthCausalTileGpu>;
@group(0) @binding(2) var<storage, read> cells: array<WorldFieldCell32Gpu>;
@group(0) @binding(3) var<storage, read> cards: array<ResponseCardGpu128>;
@group(0) @binding(4) var<storage, read> deltas: array<ClusterProjectionDeltaGpu>;
@group(0) @binding(5) var<storage, read_write> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(6) var<storage, read_write> surface_aux: array<CausalSurfaceEvalAux>;

fn sample_matsynth_texel(tile_idx: u32, uv: vec2<f32>) -> MatsynthTexel32 {
    let u = clamp(uv.x, 0.0, 1.0) * f32(MATSYNTH_DIM - 1u);
    let v = clamp(uv.y, 0.0, 1.0) * f32(MATSYNTH_DIM - 1u);
    let x0 = min(u32(floor(u)), MATSYNTH_DIM - 1u);
    let y0 = min(u32(floor(v)), MATSYNTH_DIM - 1u);
    let x1 = min(x0 + 1u, MATSYNTH_DIM - 1u);
    let y1 = min(y0 + 1u, MATSYNTH_DIM - 1u);
    let tx = u - f32(x0);
    let ty = v - f32(y0);
    let t00 = tiles[tile_idx].texels[y0 * MATSYNTH_DIM + x0];
    let t10 = tiles[tile_idx].texels[y0 * MATSYNTH_DIM + x1];
    let t01 = tiles[tile_idx].texels[y1 * MATSYNTH_DIM + x0];
    let t11 = tiles[tile_idx].texels[y1 * MATSYNTH_DIM + x1];
    let ah0 = mix(t00.albedo_height, t10.albedo_height, tx);
    let ah1 = mix(t01.albedo_height, t11.albedo_height, tx);
    let rg0 = mix(t00.rough_ao_grain, t10.rough_ao_grain, tx);
    let rg1 = mix(t01.rough_ao_grain, t11.rough_ao_grain, tx);
    return MatsynthTexel32(mix(ah0, ah1, ty), mix(rg0, rg1, ty));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u.dims.x;
    let th = u.dims.y;
    let tile_count = u.dims.z;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    clear_gaussian_debug(tidx);
    var surf = trace_surf[tidx];
    if (surf.pos_depth.w < 0.0 || tile_count == 0u) {
        surface_aux[tidx] = zero_causal_surface_aux();
        return;
    }

    let world_p = surf.pos_depth.xyz;
    let ro = u.cam_pos_dt.xyz;
    let rd = safe_normalize(world_p - ro, vec3<f32>(0.0, -1.0, 0.0));

    var hit_tile: i32 = -1;
    var best_dist = 1e9;
    var hit_uv = vec2<f32>(0.5, 0.5);
    var hit_f_inv = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    var hit_f_mat = hit_f_inv;
    var hit_ro_rest = ro;
    var hit_rd_rest = rd;

    for (var ti: u32 = 0u; ti < tile_count; ti = ti + 1u) {
        let tile = tiles[ti];
        let flags = tile.cell_card_delta_flags.w & 0xFFu;
        if ((flags & TILE_FLAG_ACTIVE) == 0u) { continue; }
        let size_m = max(tile.world_origin_size.w, 1e-3);
        let tbn = tile_frame(tile);
        let center = tile.world_origin_size.xyz + (tbn[0] + tbn[1]) * (0.5 * size_m);

        var f_mat = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
        var rut_disp_y = 0.0;
        let d_idx = tile.cell_card_delta_flags.z;
        if ((flags & TILE_FLAG_DEFORM_TENSOR) != 0u && d_idx < u.counts.z) {
            let delta = deltas[d_idx];
            f_mat = unpack_delta_f(delta);
            rut_disp_y = unpack2x16float(delta.words1.w).y;
        }
        let f_inv = invert_mat3_safe(f_mat);
        let p_rest = center + f_inv * ((world_p - center) - vec3<f32>(0.0, rut_disp_y, 0.0));
        let rel = p_rest - tile.world_origin_size.xyz;
        let u_coord = dot(rel, tbn[0]) / size_m;
        let v_coord = dot(rel, tbn[1]) / size_m;
        let z_coord = dot(rel, tbn[2]);
        let slab = max(size_m * 0.25, 0.12);
        if (u_coord >= -0.02 && u_coord <= 1.02 && v_coord >= -0.02 && v_coord <= 1.02 && abs(z_coord) <= slab) {
            if (abs(z_coord) < best_dist) {
                best_dist = abs(z_coord);
                hit_tile = i32(ti);
                hit_uv = clamp(vec2<f32>(u_coord, v_coord), vec2<f32>(0.0), vec2<f32>(1.0));
                hit_f_inv = f_inv;
                hit_f_mat = f_mat;
                hit_ro_rest = center + f_inv * ((ro - center) - vec3<f32>(0.0, rut_disp_y, 0.0));
                hit_rd_rest = safe_normalize(f_inv * rd, rd);
            }
        }
    }

    if (hit_tile < 0) {
        surface_aux[tidx] = zero_causal_surface_aux();
        return;
    }

    let ti = u32(hit_tile);
    let tile = tiles[ti];
    let size_m = max(tile.world_origin_size.w, 1e-3);
    let tbn = tile_frame(tile);
    let tu = tbn[0] * size_m;
    let tv = tbn[1] * size_m;
    let n0 = tbn[2];
    let flags = tile.cell_card_delta_flags.w & 0xFFu;

    // 1. Analytical HoloPrism safeguarded Halley micro-relief intersection & self-shadowing
    var uv_eval = hit_uv;
    var jet = eval_holoprism_jet2(tile.holoprism_words, uv_eval);
    let basis = mat3x3<f32>(tu, tv, n0);
    let inv_basis = invert_mat3_safe(basis);
    let o_uvw = inv_basis * (hit_ro_rest - tile.world_origin_size.xyz);
    let d_uvw = inv_basis * hit_rd_rest;
    let gaussian_hit = gaussian_intersect(ti, o_uvw, d_uvw);
    let coarse_distance = length(world_p - ro);
    let metric_distance = gaussian_hit.z / max(length(hit_f_inv * rd), 1e-6);
    // Limit the local relief to a material-scale displacement of an already visible,
    // similarly oriented opaque surface. Instance tags use Rays House's GLASS_OR_WATER bit.
    let base_normal_world = safe_normalize(transpose(hit_f_inv) * n0, n0);
    let uses_gaussian = gaussian_hit.w > 0.5
        && abs(metric_distance - coarse_distance) <= 0.075
        && (bitcast<u32>(surf.motion_flags_id.z) & 8u) == 0u
        && dot(surf.normal_roughness.xyz, base_normal_world) >= 0.5;

    if (uses_gaussian) {
        uv_eval = gaussian_hit.xy;
        jet = gaussian_jet(uv_eval);
        write_gaussian_debug(tidx, vec4<f32>(coarse_distance, metric_distance, jet.h, 1.0));
    } else if ((flags & TILE_FLAG_HOLOPRISM_RELIEF) != 0u) {
        let h_env = max(bitcast<f32>(tile.holoprism_words[2].y) * 4.0, 0.01);
        var t_enter = 0.0;
        var t_exit = 1e6;
        let t_x0 = (0.0 - o_uvw.x) / select(d_uvw.x, 1e-6, abs(d_uvw.x) < 1e-6);
        let t_x1 = (1.0 - o_uvw.x) / select(d_uvw.x, 1e-6, abs(d_uvw.x) < 1e-6);
        t_enter = max(t_enter, min(t_x0, t_x1));
        t_exit = min(t_exit, max(t_x0, t_x1));
        let t_y0 = (0.0 - o_uvw.y) / select(d_uvw.y, 1e-6, abs(d_uvw.y) < 1e-6);
        let t_y1 = (1.0 - o_uvw.y) / select(d_uvw.y, 1e-6, abs(d_uvw.y) < 1e-6);
        t_enter = max(t_enter, min(t_y0, t_y1));
        t_exit = min(t_exit, max(t_y0, t_y1));
        let t_z0 = (-h_env - o_uvw.z) / select(d_uvw.z, 1e-6, abs(d_uvw.z) < 1e-6);
        let t_z1 = (h_env - o_uvw.z) / select(d_uvw.z, 1e-6, abs(d_uvw.z) < 1e-6);
        t_enter = max(t_enter, min(t_z0, t_z1));
        t_exit = min(t_exit, max(t_z0, t_z1));

        if (t_exit > t_enter) {
            let lip = max(bitcast<f32>(tile.holoprism_words[2].z), 1e-4);
            let uv_spd = sqrt(d_uvw.x * d_uvw.x + d_uvw.y * d_uvw.y);
            let lip_t = max(abs(d_uvw.z) + lip * uv_spd, 1e-4);
            let min_step = max((t_exit - t_enter) / 32.0, 1e-4);
            var t_prev = t_enter;
            var uvw_prev = o_uvw + d_uvw * t_prev;
            var j_prev = eval_holoprism_jet2(tile.holoprism_words, uvw_prev.xy);
            var f_prev = uvw_prev.z - j_prev.h;
            var found = f_prev <= 0.0;
            var t_lo = t_prev;
            var t_hi = t_prev;
            if (!found) {
                for (var s: u32 = 0u; s < 28u; s = s + 1u) {
                    let step = max(f_prev / lip_t, min_step);
                    let t_next = min(t_prev + step, t_exit);
                    let uvw_n = o_uvw + d_uvw * t_next;
                    let j_n = eval_holoprism_jet2(tile.holoprism_words, uvw_n.xy);
                    let f_n = uvw_n.z - j_n.h;
                    if (f_n <= 0.0) {
                        t_lo = t_prev;
                        t_hi = t_next;
                        found = true;
                        break;
                    }
                    if (t_next >= t_exit - 1e-5) { break; }
                    t_prev = t_next;
                    f_prev = f_n;
                }
            }
            if (found) {
                var t_r = 0.5 * (t_lo + t_hi);
                for (var k: u32 = 0u; k < 4u; k = k + 1u) {
                    let uvw_k = o_uvw + d_uvw * t_r;
                    let j_k = eval_holoprism_jet2(tile.holoprism_words, uvw_k.xy);
                    let f_k = uvw_k.z - j_k.h;
                    if (f_k >= 0.0) { t_lo = t_r; } else { t_hi = t_r; }
                    if (abs(f_k) <= 1e-5) { break; }
                    let df = d_uvw.z - (j_k.dh_du * d_uvw.x + j_k.dh_dv * d_uvw.y);
                    let d2f = -(j_k.d2h_du2 * d_uvw.x * d_uvw.x + 2.0 * j_k.d2h_duv * d_uvw.x * d_uvw.y + j_k.d2h_dv2 * d_uvw.y * d_uvw.y);
                    let denom = 2.0 * df * df - f_k * d2f;
                    let cand = select(0.5 * (t_lo + t_hi), t_r - (2.0 * f_k * df) / denom, abs(denom) > 1e-7 && abs(df) > 1e-5);
                    t_r = select(0.5 * (t_lo + t_hi), cand, cand > t_lo && cand < t_hi);
                }
                let uvw_fin = o_uvw + d_uvw * t_r;
                if (uvw_fin.x >= 0.0 && uvw_fin.x <= 1.0 && uvw_fin.y >= 0.0 && uvw_fin.y <= 1.0) {
                    uv_eval = uvw_fin.xy;
                    jet = eval_holoprism_jet2(tile.holoprism_words, uv_eval);
                }
            }
        }
    }

    // Sample Matsynth texel & fine finite-difference micro-slope at Halley-refined UV
    let tex = sample_matsynth_texel(ti, uv_eval);
    let tex_h = select(tex.albedo_height.w, jet.h, uses_gaussian);
    let eps = 1.0 / f32(MATSYNTH_DIM);
    let tex_u1 = sample_matsynth_texel(ti, uv_eval + vec2<f32>(eps, 0.0));
    let tex_v1 = sample_matsynth_texel(ti, uv_eval + vec2<f32>(0.0, eps));
    let dh_tex_du = (tex_u1.albedo_height.w - tex_h) / eps;
    let dh_tex_dv = (tex_v1.albedo_height.w - tex_h) / eps;

    let ds_du = tu + n0 * select(0.65 * jet.dh_du + 0.35 * dh_tex_du, jet.dh_du, uses_gaussian);
    let ds_dv = tv + n0 * select(0.65 * jet.dh_dv + 0.35 * dh_tex_dv, jet.dh_dv, uses_gaussian);
    var n_rest = safe_normalize(cross(ds_du, ds_dv), n0);
    if (dot(n_rest, n0) < 0.0) { n_rest = -n_rest; }

    // 2. HoloPrism horizon occlusion & directional self-shadowing along sun_dir
    let sun_dir = safe_normalize(u.sun_dir_ambient.xyz, vec3<f32>(0.4, 0.85, 0.3));
    let l_rest = safe_normalize(hit_f_inv * sun_dir, sun_dir);
    let env_amp = max(select(bitcast<f32>(tile.holoprism_words[2].y), max(abs(tile.height_bounds_f0.x), abs(tile.height_bounds_f0.y)), uses_gaussian), 1e-4);
    // `lip_s` is the certified Lipschitz bound used for conservative ray-march stepping.
    // For the Gaussian lobe sum it is additive over |amplitude| and therefore grows with the
    // lobe budget (2.568 at 24 lobes, 4.366 at 64) even though the field has the same slope
    // statistics. It must not drive the AO/crest shading heuristic: the bound is a worst-case
    // safety value, not a local surface slope, and using it as one darkened the Gaussian path
    // monotonically with budget. AO and the crest horizon instead share one representation-
    // independent measure: the local gradient magnitude of the resolved height jet at the hit.
    // Gaussian and HoloPrism both supply dh_du/dh_dv through `jet`, so the heuristic sees the
    // same local slope for the same surface. `lip_s` stays in the shadow-march step below,
    // where the conservative bound is what keeps the step from skipping an occluder.
    let lip_s = max(select(bitcast<f32>(tile.holoprism_words[2].z), gaussian_slope_bound(), uses_gaussian), 1e-4);
    let depth_def = clamp((env_amp - jet.h) / (2.0 * env_amp), 0.0, 1.0);
    let local_slope = max(sqrt(jet.dh_du * jet.dh_du + jet.dh_dv * jet.dh_dv), 1e-4);
    let slope_term = clamp(local_slope / (local_slope + 2.0), 0.0, 1.0);
    let holoprism_ao = clamp(1.0 - 0.55 * depth_def * slope_term, 0.20, 1.0) * clamp(tex.rough_ao_grain.y, 0.1, 1.0);

    var holo_dir_shadow = 1.0;
    if (uses_gaussian || ((flags & TILE_FLAG_HOLOPRISM_RELIEF) != 0u)) {
        let l_elev = dot(l_rest, n0);
        if (l_elev <= 0.0) {
            holo_dir_shadow = 0.0;
        } else {
            let l_horiz = max(sqrt(pow(dot(l_rest, tbn[0]), 2.0) + pow(dot(l_rest, tbn[1]), 2.0)), 1e-4);
            let light_slope = l_elev / l_horiz;
            // The crest horizon keeps the original 0.35/0.15 blend, now over the shared local
            // slope instead of the representation's Lipschitz bound.
            let crest_slope = depth_def * local_slope * 0.5;
            holo_dir_shadow = smoothstep(crest_slope - 0.12, crest_slope + 0.32, light_slope);

            // Safeguarded shadow march inside HoloPrism slab
            let dl_uvw = inv_basis * l_rest;
            let start_uvw = vec3<f32>(uv_eval.x, uv_eval.y, jet.h + 0.0008);
            var st = 0.02;
            for (var ms: u32 = 0u; ms < 10u; ms = ms + 1u) {
                let p_s = start_uvw + dl_uvw * st;
                if (p_s.x < 0.0 || p_s.x > 1.0 || p_s.y < 0.0 || p_s.y > 1.0 || p_s.z > env_amp * 2.5) {
                    break;
                }
                var sample_height = 0.0;
                if (uses_gaussian) {
                    sample_height = gaussian_jet(p_s.xy).h;
                } else {
                    sample_height = eval_holoprism_jet2(tile.holoprism_words, p_s.xy).h;
                }
                let fs = p_s.z - sample_height;
                if (fs < -0.0004) {
                    holo_dir_shadow = holo_dir_shadow * 0.12;
                    break;
                }
                st = st + max(fs / max(abs(dl_uvw.z) + lip_s * length(dl_uvw.xy), 0.05), 0.025);
            }
        }
    }

    // 3. Unpack coupled WorldFieldCell32 & ResponseCardGpu128
    let c_idx = min(tile.cell_card_delta_flags.x, max(u.counts.x, 1u) - 1u);
    let r_idx = min(tile.cell_card_delta_flags.y, max(u.counts.y, 1u) - 1u);
    let cell = cells[c_idx];
    let card = cards[r_idx];

    let temp_moist = unpack2x16float(cell.words0.x);
    let liq_comp = unpack2x16float(cell.words0.y);
    let fuel_char = unpack2x16float(cell.words0.z);
    let loose_rut = unpack2x16float(cell.words0.w);
    let water_flowx = unpack2x16float(cell.words1.x);

    let temp_c = temp_moist.x;
    let moisture = clamp(temp_moist.y, 0.0, 1.0);
    let liq_frac = clamp(liq_comp.x, 0.0, 1.0);
    let compaction = clamp(liq_comp.y, 0.0, 1.0);
    let fuel = clamp(fuel_char.x, 0.0, 1.0);
    let carbonization = clamp(fuel_char.y, 0.0, 1.0);
    let looseness = clamp(loose_rut.x, 0.0, 1.0);
    let water_depth_m = max(water_flowx.x, 0.0);

    // 4. Moonshot 1: Fissure Hydro-Porosity (low-height cracks pool water -> clearcoat -> 1.0, r -> 0.02)
    let h_min = tile.height_bounds_f0.x;
    let h_max = tile.height_bounds_f0.y;
    let h_norm = clamp((tex_h - h_min) / max(h_max - h_min, 1e-4), 0.0, 1.0);
    let wet_drive = clamp(moisture * 0.62 + liq_frac * 0.42 + min(water_depth_m * 6.0, 0.45), 0.0, 1.0);
    let water_level = mix(h_min - 0.002, h_max + 0.003, wet_drive);
    let fissure_submerge = select(0.0, smoothstep(water_level + 0.0025, water_level - 0.0025, tex_h), wet_drive > 0.02);
    let local_wetness = clamp(wet_drive * (0.20 + 0.80 * fissure_submerge), 0.0, 1.0);

    let porosity = clamp(tile.base_tangent_porosity.w, 0.0, 1.0);
    let sat = clamp(local_wetness * (0.35 + 0.65 * porosity), 0.0, 1.0);
    let darken_exp = 1.0 + 1.35 * sat;
    let darken_gain = 1.0 - 0.52 * sat;
    let card_darken = clamp(1.0 - card.optical_wet.x * local_wetness, 0.12, 1.0);
    var diff_albedo = pow(clamp(tex.albedo_height.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(darken_exp)) * darken_gain * card_darken;

    // Subtle moss tint in cool damp fissures
    let eco_stress = clamp(max(max(temp_c - 38.0, 0.0) / 40.0, (1.0 - moisture) * card.eco_flora.y) + carbonization, 0.0, 1.0);
    let moss_aff = clamp(card.eco_flora.x * (0.3 + 0.7 * local_wetness) * (1.0 - eco_stress * 0.85), 0.0, 1.0);
    diff_albedo = mix(diff_albedo, vec3<f32>(0.10, 0.24, 0.06), moss_aff * fissure_submerge * 0.22);

    // 5. Moonshot 1: Thermodynamic Combustion & Blackbody Fissure Glow
    let ign_temp = card.combustion.x;
    let burn_drive = clamp((temp_c - ign_temp) / 140.0, 0.0, 1.0) * fuel;
    let is_burning = (fuel > 0.01 && temp_c > ign_temp) || (temp_c > 350.0);
    let char_mask = clamp(carbonization + burn_drive * 0.65, 0.0, 1.0);
    let char_floor = clamp(card.combustion.w, 0.02, 1.0);
    diff_albedo = mix(diff_albedo, diff_albedo * char_floor, char_mask);

    var bb_emissive = vec3<f32>(0.0);
    if (is_burning) {
        let t_norm = clamp((temp_c - 300.0) / 900.0, 0.0, 1.5);
        let crack_glow = 0.25 + 1.65 * (1.0 - h_norm);
        let glow_mag = select(0.35 * t_norm, (0.45 + 2.6 * t_norm) * sqrt(max(fuel, 0.05)), fuel > 0.01 && temp_c > ign_temp);
        let bb_col = vec3<f32>(1.0, clamp(0.22 + 0.52 * t_norm, 0.15, 0.92), clamp(0.03 + 0.25 * t_norm * t_norm, 0.02, 0.70));
        bb_emissive = bb_col * glow_mag * crack_glow;
    }

    let clearcoat_strength = clamp(fissure_submerge * (1.0 - 0.65 * char_mask), 0.0, 1.0);
    let clearcoat_roughness = clamp(mix(max(card.optical_wet.y, 0.02), 0.02, fissure_submerge * (0.65 + 0.35 * liq_frac)), 0.02, 0.95);

    // Flatten micro-normal inside water-filled fissures, then push via F^{-T}
    n_rest = safe_normalize(mix(n_rest, n0, clearcoat_strength * 0.85), n0);
    let n_world = safe_normalize(transpose(hit_f_inv) * n_rest, n0);

    // 6. Moonshot 3: Deformation-Tensor F * Sigma * F^T Roughness Covariance & Compaction
    let grain_oct = tex.rough_ao_grain.zw;
    let grain_rest = safe_normalize(tbn[0] * grain_oct.x + tbn[1] * grain_oct.y, tbn[0]);
    let grain_ortho = safe_normalize(cross(n_rest, grain_rest), tbn[1]);
    let t_def = hit_f_mat * grain_rest;
    let b_def = hit_f_mat * grain_ortho;
    let t_proj = safe_normalize(t_def - n_world * dot(t_def, n_world), tbn[0]);
    let b_proj = safe_normalize(cross(n_world, t_proj), tbn[1]);

    // Project F * Sigma * F^T along deformed tangent frame
    let base_r = clamp(tex.rough_ao_grain.x, 0.04, 1.0);
    let aniso_base = clamp(tile.base_normal_aniso.w, -0.95, 0.95);
    let rx0 = clamp(base_r * (1.0 + 0.5 * aniso_base), 0.04, 1.0);
    let ry0 = clamp(base_r * (1.0 - 0.5 * aniso_base), 0.04, 1.0);
    let sig00 = rx0 * rx0;
    let sig11 = ry0 * ry0;
    let jt_00 = dot(t_proj, t_def);
    let jt_01 = dot(t_proj, b_def);
    let jt_10 = dot(b_proj, t_def);
    let jt_11 = dot(b_proj, b_def);
    let cov_xx = max(jt_00 * jt_00 * sig00 + jt_01 * jt_01 * sig11, 0.0016);
    let cov_yy = max(jt_10 * jt_10 * sig00 + jt_11 * jt_11 * sig11, 0.0016);

    // Compaction smooths & polishes ruts; looseness roughens churned margins
    let compact_smooth = clamp(compaction * 0.72 - looseness * 0.45, -0.45, 0.72);
    let aniso_rx = clamp(sqrt(cov_xx) * (1.0 - 0.65 * compact_smooth), 0.04, 1.0);
    let aniso_ry = clamp(sqrt(cov_yy) * (1.0 - 0.35 * compact_smooth), 0.04, 1.0);
    let eff_rough = clamp(0.5 * (aniso_rx + aniso_ry) * (1.0 - 0.55 * clearcoat_strength), 0.02, 1.0);

    // 7. Moonshot 5: ChebyshevBrdf64 + Charlie Sheen + Micro-Glints + Thin-Film Structural Iridescence
    let v_world = safe_normalize(ro - world_p, vec3<f32>(0.0, 1.0, 0.0));
    let ndv = clamp(dot(n_world, v_world), 0.0, 1.0);
    let h_sun = safe_normalize(v_world + sun_dir, n_world);
    let ndh = clamp(dot(n_world, h_sun), 0.0, 1.0);
    let cheb_spec = max(eval_chebyshev_clenshaw(tile.chebyshev_brdf.ggx_cheb, 2.0 * ndh - 1.0), 0.0);
    let cheb_sheen = max(eval_chebyshev_clenshaw(tile.chebyshev_brdf.sheen_cheb, 2.0 * (1.0 - ndv) - 1.0), 0.0);
    let charlie_w = select(cheb_sheen * 0.25, max(cheb_sheen, 0.35) * (1.0 - 0.7 * clearcoat_strength), (flags & TILE_FLAG_FABRIC_CHARLIE) != 0u);
    let charlie_r = clamp(tile.chebyshev_brdf.params.y, 0.08, 0.95);

    let onb_t = t_proj;
    // Derive pixel UV footprint from hit distance, vertical trace resolution (~60 deg vFOV), and tile size.
    let pixel_world_m = coarse_distance * (1.1547 / max(f32(u.dims.y), 1.0));
    let glint_footprint_uv = pixel_world_m / (size_m * max(ndv, 0.25));
    let glint = select(
        0.0,
        eval_micro_glint_ndf_filtered(uv_eval, glint_footprint_uv, ndh, tile.glint_structural.z, eff_rough),
        (flags & TILE_FLAG_MICRO_GLINTS) != 0u,
    );

    // Write back causal-modulated surface record for downstream M1/M2/M3 passes
    surf.normal_roughness = vec4<f32>(n_world, eff_rough);
    surf.albedo_metallic = vec4<f32>(diff_albedo, surf.albedo_metallic.a);
    trace_surf[tidx] = surf;

    surface_aux[tidx] = pack_causal_surface_aux(
        diff_albedo,
        holoprism_ao,
        clearcoat_strength,
        clearcoat_roughness,
        charlie_w,
        charlie_r,
        onb_t,
        glint,
        bb_emissive,
        aniso_rx,
        aniso_ry,
        cheb_spec,
        holo_dir_shadow,
        ti + 1u,
    );
}
"#;

/// Stage 2: GPU Causal Matsynth shading composition (`WGSL_CAUSAL_MATSYNTH_SHADE`).
/// Modulates `rh_denoiser_in` with `HoloPrism` directional self-shadowing & cavity AO,
/// clearcoat fissure reflections, anisotropic deformed GGX rut highlights, Charlie sheen,
/// micro-glints, thin-film structural iridescence, and blackbody crack glow.
pub const WGSL_CAUSAL_MATSYNTH_SHADE: &str = r#"
@group(0) @binding(0) var<uniform> u: CausalMatsynthUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(2) var<storage, read> surface_aux: array<CausalSurfaceEvalAux>;
@group(0) @binding(3) var<storage, read> tiles: array<MatsynthCausalTileGpu>;
@group(0) @binding(4) var<storage, read_write> denoiser_in: array<DenoiserPixelInput>;

fn eval_ggx_aniso(n: vec3<f32>, t: vec3<f32>, b: vec3<f32>, v: vec3<f32>, l: vec3<f32>, ax: f32, ay: f32) -> f32 {
    let ndl = max(dot(n, l), 0.0);
    let ndv = max(dot(n, v), 1e-4);
    if (ndl <= 0.0) { return 0.0; }
    let h = safe_normalize(v + l, n);
    let ndh = max(dot(n, h), 0.0);
    let tdh = dot(t, h) / max(ax, 0.0016);
    let bdh = dot(b, h) / max(ay, 0.0016);
    let d_term = tdh * tdh + bdh * bdh + ndh * ndh;
    let ndf = 1.0 / max(PI * ax * ay * d_term * d_term, 1e-5);
    let tdv = dot(t, v);
    let bdv = dot(b, v);
    let tdl = dot(t, l);
    let bdl = dot(b, l);
    let lv = ndl * sqrt(ax * ax * tdv * tdv + ay * ay * bdv * bdv + ndv * ndv);
    let ll = ndv * sqrt(ax * ax * tdl * tdl + ay * ay * bdl * bdl + ndl * ndl);
    let vis = 0.5 / max(lv + ll, 1e-4);
    return ndf * vis * ndl;
}

fn eval_ggx_iso(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32) -> f32 {
    let ndl = max(dot(n, l), 0.0);
    let ndv = max(dot(n, v), 1e-4);
    if (ndl <= 0.0) { return 0.0; }
    let h = safe_normalize(v + l, n);
    let ndh = max(dot(n, h), 0.0);
    let a = max(rough * rough, 0.0004);
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d = a2 / max(PI * denom * denom, 1e-6);
    let k = (rough + 1.0) * (rough + 1.0) * 0.125;
    let gv = ndv / (ndv * (1.0 - k) + k);
    let gl = ndl / (ndl * (1.0 - k) + k);
    let vdoth = max(dot(v, h), 0.0);
    let f = 0.04 + 0.96 * pow(1.0 - vdoth, 5.0);
    return (d * gv * gl * f) / max(4.0 * ndv * ndl, 1e-4) * ndl;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u.dims.x;
    let th = u.dims.y;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    let aux = surface_aux[tidx];
    let tile_id_p1 = aux.w2.w;
    if (tile_id_p1 == 0u) { return; }

    let surf = trace_surf[tidx];
    if (surf.pos_depth.w < 0.0) { return; }

    let aux_diff_rg = unpack2x16float(aux.w0.x);
    let aux_diff_b_ao = unpack2x16float(aux.w0.y);
    let aux_cc = unpack2x16float(aux.w0.z);
    let aux_ch = unpack2x16float(aux.w0.w);
    let aux_bb_rg = unpack2x16float(aux.w1.x);
    let aux_bb_b_glint = unpack2x16float(aux.w1.y);
    let aux_aniso_r = unpack2x16float(aux.w1.z);
    let aux_cheb_sh = unpack2x16float(aux.w1.w);
    let aux_diff_rgb = vec3<f32>(aux_diff_rg.x, aux_diff_rg.y, aux_diff_b_ao.x);
    let aux_bb_rgb = vec3<f32>(aux_bb_rg.x, aux_bb_rg.y, aux_bb_b_glint.x);
    let aux_t = vec3<f32>(bitcast<f32>(aux.w2.x), bitcast<f32>(aux.w2.y), bitcast<f32>(aux.w2.z));

    let n = safe_normalize(surf.normal_roughness.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let v = safe_normalize(u.cam_pos_dt.xyz - surf.pos_depth.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let l = safe_normalize(u.sun_dir_ambient.xyz, vec3<f32>(0.4, 0.85, 0.3));
    let t = safe_normalize(aux_t, vec3<f32>(1.0, 0.0, 0.0));
    let b = safe_normalize(cross(n, t), vec3<f32>(0.0, 0.0, 1.0));

    let holo_ao = aux_diff_b_ao.y;
    let holo_dir_shadow = aux_cheb_sh.y;
    let clearcoat_s = aux_cc.x;
    let clearcoat_r = aux_cc.y;
    let charlie_w = aux_ch.x;
    let charlie_r = aux_ch.y;
    let ax = max(aux_aniso_r.x * aux_aniso_r.x, 0.002);
    let ay = max(aux_aniso_r.y * aux_aniso_r.y, 0.002);

    var inp = denoiser_in[tidx];
    let shadow_mod = mix(0.22, 1.0, holo_dir_shadow) * holo_ao;
    var diff_rgb = inp.diffuse_rgb_refl_dist.rgb * shadow_mod;
    var spec_rgb = inp.specular_rgb_reactive.rgb * shadow_mod;

    // Anisotropic rut/grain GGX + Chebyshev specular + micro-glint spark + thin-film structural color
    let ndv = max(dot(n, v), 1e-4);
    let ndl = max(dot(n, l), 0.0);
    let h = safe_normalize(v + l, n);
    let ndh = max(dot(n, h), 0.0);
    let aniso_spec = eval_ggx_aniso(n, t, b, v, l, ax, ay);
    let cheb_boost = 0.35 + 0.65 * aux_cheb_sh.x;

    var irid_tint = vec3<f32>(1.0);
    if ((tile_id_p1 - 1u) < u.dims.z) {
        let hit_t = tiles[tile_id_p1 - 1u];
        let film_nm = hit_t.glint_structural.w;
        let flags_t = hit_t.cell_card_delta_flags.w & 0xFFu;
        if ((flags_t & TILE_FLAG_STRUCTURAL_COLOR) != 0u && film_nm > 1.0) {
            irid_tint = thin_film_iridescence_rgb(film_nm, ndv);
        }
    }

    let glint_rad = vec3<f32>(aux_bb_b_glint.y * ndl) * irid_tint;
    let clearcoat_lobe = eval_ggx_iso(n, v, l, clearcoat_r) * clearcoat_s * 1.35;
    let charlie_lobe = eval_charlie_ndf(charlie_r, ndh) * eval_charlie_vis(charlie_r, ndv, ndl) * ndl * charlie_w;

    spec_rgb = spec_rgb + (vec3<f32>(aniso_spec * 0.14 * cheb_boost) * irid_tint + vec3<f32>(clearcoat_lobe) + glint_rad) * holo_dir_shadow;
    diff_rgb = diff_rgb + vec3<f32>(charlie_lobe) * mix(vec3<f32>(1.0), aux_diff_rgb, 0.25) * holo_dir_shadow;

    inp.diffuse_rgb_refl_dist = vec4<f32>(diff_rgb, inp.diffuse_rgb_refl_dist.w);
    inp.specular_rgb_reactive = vec4<f32>(spec_rgb, inp.specular_rgb_reactive.w);
    inp.emissive_pad = vec4<f32>(inp.emissive_pad.rgb + aux_bb_rgb, inp.emissive_pad.w);
    denoiser_in[tidx] = inp;
}
"#;

/// Stage 3A: Accumulate absorbed linear-HDR irradiance `(1 - albedo) * radiance` per cell.
pub const WGSL_RADIATIVE_DRYING_ACCUM: &str = r#"
struct CellAccumAtomic {
    absorbed_fp: atomic<u32>,
    pixel_count: atomic<u32>,
    shade_pixels: atomic<u32>,
    pad: atomic<u32>,
};

@group(0) @binding(0) var<uniform> u: CausalMatsynthUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(2) var<storage, read> trace_hdr: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> tiles: array<MatsynthCausalTileGpu>;
@group(0) @binding(4) var<storage, read_write> cell_accum: array<CellAccumAtomic>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u.dims.x;
    let th = u.dims.y;
    let tile_count = u.dims.z;
    if (gid.x >= tw || gid.y >= th || tile_count == 0u) { return; }
    let tidx = gid.y * tw + gid.x;
    let surf = trace_surf[tidx];
    if (surf.pos_depth.w < 0.0) { return; }

    let world_p = surf.pos_depth.xyz;
    for (var ti: u32 = 0u; ti < tile_count; ti = ti + 1u) {
        let tile = tiles[ti];
        let flags = tile.cell_card_delta_flags.w & 0xFFu;
        if ((flags & TILE_FLAG_ACTIVE) == 0u) { continue; }
        let size_m = max(tile.world_origin_size.w, 1e-3);
        let tbn = tile_frame(tile);
        let rel = world_p - tile.world_origin_size.xyz;
        let uc = dot(rel, tbn[0]) / size_m;
        let vc = dot(rel, tbn[1]) / size_m;
        let zc = abs(dot(rel, tbn[2]));
        if (uc >= -0.02 && uc <= 1.02 && vc >= -0.02 && vc <= 1.02 && zc <= max(size_m * 0.25, 0.12)) {
            let cid = min(tile.cell_card_delta_flags.x, max(u.counts.x, 1u) - 1u);
            let hdr = max(trace_hdr[tidx].rgb, vec3<f32>(0.0));
            let albedo = clamp(surf.albedo_metallic.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
            let absorbed_rgb = (vec3<f32>(1.0) - albedo) * hdr;
            let absorbed_luma = 0.2126 * absorbed_rgb.x + 0.7152 * absorbed_rgb.y + 0.0722 * absorbed_rgb.z;
            let fp = u32(clamp(absorbed_luma * 1024.0, 0.0, 1048576.0));
            atomicAdd(&cell_accum[cid].absorbed_fp, fp);
            atomicAdd(&cell_accum[cid].pixel_count, 1u);
            if (absorbed_luma < 0.25) {
                atomicAdd(&cell_accum[cid].shade_pixels, 1u);
            }
            break;
        }
    }
}
"#;

/// Stage 3B: Apply optical radiative heating & moisture evaporation directly into `WorldFieldCell32`
/// and emit per-cell [`CausalEcoFeedback`] (`moss_affinity`, `ecological_stress`).
pub const WGSL_RADIATIVE_DRYING_FEEDBACK: &str = r#"
struct CellAccumRead {
    absorbed_fp: u32,
    pixel_count: u32,
    shade_pixels: u32,
    pad: u32,
};

struct CausalEcoFeedback {
    moss_affinity: f32,
    ecological_stress: f32,
    mean_absorbed_irradiance: f32,
    evaporated_moisture_delta: f32,
};

@group(0) @binding(0) var<uniform> u: CausalMatsynthUniforms;
@group(0) @binding(1) var<storage, read> cell_accum: array<CellAccumRead>;
@group(0) @binding(2) var<storage, read> cards: array<ResponseCardGpu128>;
@group(0) @binding(3) var<storage, read_write> cells: array<WorldFieldCell32Gpu>;
@group(0) @binding(4) var<storage, read_write> eco_out: array<CausalEcoFeedback>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= u.counts.x) { return; }

    let acc = cell_accum[cid];
    var cell = cells[cid];
    let temp_moist = unpack2x16float(cell.words0.x);
    let liq_comp = unpack2x16float(cell.words0.y);
    let fuel_char = unpack2x16float(cell.words0.z);
    let water_flowx = unpack2x16float(cell.words1.x);

    var temp_c = temp_moist.x;
    var moist = clamp(temp_moist.y, 0.0, 1.0);
    var liq = clamp(liq_comp.x, 0.0, 1.0);
    var water_depth = max(water_flowx.x, 0.0);
    let comp = liq_comp.y;
    let char_v = clamp(fuel_char.y, 0.0, 1.0);

    let r_idx = min(cell.words1.z & 0xFFFFu, max(u.counts.y, 1u) - 1u);
    let card = cards[r_idx];
    let dt = clamp(u.cam_pos_dt.w, 0.001, 2.0);
    let amb_t = u.sun_dir_ambient.w;

    var mean_e = 0.0;
    var evap_delta = 0.0;
    if (acc.pixel_count > 0u) {
        mean_e = (f32(acc.absorbed_fp) / 1024.0) / f32(acc.pixel_count);
        // Radiative heating vs convective ambient relaxation
        let heat_gain = mean_e * 2.4 * dt;
        temp_c = clamp(temp_c + heat_gain - (temp_c - amb_t) * 0.04 * dt, -60.0, 3200.0);

        // Evaporation proportional to absorbed irradiance above shaded threshold
        let evap_drive = max(mean_e - 0.12, 0.0);
        let evap = clamp(evap_drive * 0.085 * dt, 0.0, moist);
        evap_delta = evap;
        moist = clamp(moist - evap, 0.0, 1.0);
        liq = clamp(liq - evap * 1.15, 0.0, 1.0);
        water_depth = max(water_depth - evap_drive * 0.003 * dt, 0.0);

        cell.words0.x = pack2x16float(vec2<f32>(temp_c, moist));
        cell.words0.y = pack2x16float(vec2<f32>(liq, comp));
        cell.words1.x = pack2x16float(vec2<f32>(water_depth, water_flowx.y));
        cells[cid] = cell;
    }

    let wetness = clamp(moist * 0.72 + liq * 0.55 + min(water_depth * 2.0, 0.4), 0.0, 1.0);
    let temp_stress = clamp(max(temp_c - 38.0, 0.0) / 40.0 + max(-12.0 - temp_c, 0.0) / 30.0, 0.0, 1.0);
    let drought_stress = clamp((1.0 - moist) * card.eco_flora.y, 0.0, 1.0);
    let eco_stress = clamp(max(temp_stress, drought_stress) + char_v, 0.0, 1.0);
    let shade_frac = select(0.0, f32(acc.shade_pixels) / f32(acc.pixel_count), acc.pixel_count > 0u);
    let moss_aff = clamp(card.eco_flora.x * (0.3 + 0.7 * wetness) * (1.0 - eco_stress * 0.85) * (0.85 + 0.25 * shade_frac), 0.0, 1.0);

    eco_out[cid] = CausalEcoFeedback(moss_aff, eco_stress, mean_e, evap_delta);
}
"#;

// ============================================================================
// Resident GPU Compute Pipeline for RayPipeline Integration
// ============================================================================

const WGSL_GAUSSIAN_DISABLED: &str = r#"
fn clear_gaussian_debug(index: u32) {}
fn write_gaussian_debug(index: u32, hit: vec4<f32>) {}
fn gaussian_jet(uv: vec2<f32>) -> HoloJet2 { return HoloJet2(0.0, 0.0, 0.0, 0.0, 0.0, 0.0); }
fn gaussian_slope_bound() -> f32 { return 0.0; }
fn gaussian_intersect(tile_index: u32, o_uvw: vec3<f32>, d_uvw: vec3<f32>) -> vec4<f32> {
    return vec4<f32>(0.0);
}
"#;

fn make_compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    body: &str,
) -> wgpu::ComputePipeline {
    let src = format!("{WGSL_CAUSAL_COMMON}\n{body}");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

#[derive(Debug)]
struct CausalMatsynthGaussianEval {
    eval_bgl: wgpu::BindGroupLayout,
    eval_pipe: wgpu::ComputePipeline,
}

impl CausalMatsynthGaussianEval {
    fn compile(device: &wgpu::Device) -> Self {
        use ComputeBinding as CB;
        let eval_bgl = create_compute_bgl(
            device,
            "cm_gaussian_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
                CB::StorageRw,
                CB::StorageRo,
                CB::StorageRw,
            ],
        );
        let src = format!(
            "{}\n{}\n{WGSL_CAUSAL_MATSYNTH_EVAL}",
            gaussian_relief::WGSL_GAUSSIAN_RELIEF_COMMON,
            include_str!("causal_matsynth/gaussian_relief_live.wgsl"),
        );
        let eval_pipe = make_compute_pipeline(device, "cm_gaussian_pipe", &eval_bgl, &src);
        Self {
            eval_bgl,
            eval_pipe,
        }
    }
}

#[derive(Debug)]
struct CausalMatsynthGpuShaders {
    eval_bgl: wgpu::BindGroupLayout,
    shade_bgl: wgpu::BindGroupLayout,
    accum_bgl: wgpu::BindGroupLayout,
    feedback_bgl: wgpu::BindGroupLayout,
    eval_pipe: wgpu::ComputePipeline,
    shade_pipe: wgpu::ComputePipeline,
    accum_pipe: wgpu::ComputePipeline,
    feedback_pipe: wgpu::ComputePipeline,
}

impl CausalMatsynthGpuShaders {
    fn compile(device: &wgpu::Device) -> Self {
        use ComputeBinding as CB;
        let make_pipe = |label, bgl, body| make_compute_pipeline(device, label, bgl, body);

        let eval_bgl = create_compute_bgl(
            device,
            "cm_eval_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
                CB::StorageRw,
            ],
        );
        let shade_bgl = create_compute_bgl(
            device,
            "cm_shade_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
            ],
        );
        let accum_bgl = create_compute_bgl(
            device,
            "cm_accum_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
            ],
        );
        let feedback_bgl = create_compute_bgl(
            device,
            "cm_feedback_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
                CB::StorageRw,
            ],
        );

        let eval = format!("{WGSL_GAUSSIAN_DISABLED}\n{WGSL_CAUSAL_MATSYNTH_EVAL}");
        let eval_pipe = make_pipe("cm_eval_pipe", &eval_bgl, &eval);
        let shade_pipe = make_pipe("cm_shade_pipe", &shade_bgl, WGSL_CAUSAL_MATSYNTH_SHADE);
        let accum_pipe = make_pipe("cm_accum_pipe", &accum_bgl, WGSL_RADIATIVE_DRYING_ACCUM);
        let feedback_pipe = make_pipe(
            "cm_feedback_pipe",
            &feedback_bgl,
            WGSL_RADIATIVE_DRYING_FEEDBACK,
        );

        Self {
            eval_bgl,
            shade_bgl,
            accum_bgl,
            feedback_bgl,
            eval_pipe,
            shade_pipe,
            accum_pipe,
            feedback_pipe,
        }
    }
}

/// GPU-resident orchestrator invoked directly by [`super::pipeline::RayPipeline`].
#[derive(Debug, Default)]
pub struct CausalMatsynthPipeline {
    shaders: Option<CausalMatsynthGpuShaders>,
    gaussian_eval: Option<CausalMatsynthGaussianEval>,
    gaussian_tile: Option<MatsynthGaussianReliefGpu>,
    gaussian_debug_dimensions: [u32; 2],
    pub(crate) scene: Option<CausalMatsynthScene>,
    scene_dirty: bool,
    cells_dirty: bool,
    last_tile_count: u32,
    last_cell_count: u32,
}

impl CausalMatsynthPipeline {
    /// Construct an inactive [`CausalMatsynthPipeline`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            shaders: None,
            gaussian_eval: None,
            gaussian_tile: None,
            gaussian_debug_dimensions: [0; 2],
            scene: None,
            scene_dirty: false,
            cells_dirty: false,
            last_tile_count: 0,
            last_cell_count: 0,
        }
    }

    /// True if one or more active [`MatsynthCausalTile`]s are attached.
    #[inline]
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.scene.as_ref().is_some_and(|s| !s.tiles.is_empty())
    }

    /// Attach or replace the full [`CausalMatsynthScene`].
    pub fn set_scene(&mut self, scene: CausalMatsynthScene) {
        self.scene = Some(scene);
        self.gaussian_tile = None;
        self.gaussian_debug_dimensions = [0; 2];
        self.scene_dirty = true;
        self.cells_dirty = true;
    }

    /// Fit one selected tile for a controlled live relief comparison. A failed fit leaves the
    /// current scene intact. Devices without eight compute storage bindings use ordinary relief.
    pub fn set_gaussian_scene(
        &mut self,
        scene: CausalMatsynthScene,
        tile_index: u32,
        max_lobes: usize,
    ) -> bool {
        let Some(tile) = scene.tiles.get(tile_index as usize) else {
            return false;
        };
        let Some(gaussian) = tile
            .fit_gaussian_relief(max_lobes)
            .and_then(|relief| relief.pack_gpu())
        else {
            return false;
        };
        self.set_scene(scene);
        self.gaussian_tile = Some(gaussian.with_scene_tile_index(tile_index));
        true
    }

    /// Attach an optional rock relief approximation while retaining the source tile as fallback.
    pub fn set_rock_relief_scene(
        &mut self,
        scene: CausalMatsynthScene,
        tile_index: u32,
        max_lobes: usize,
        max_rms_error_m: f32,
    ) -> Option<rock_material::RockReliefFit> {
        let fit = scene
            .tiles
            .get(tile_index as usize)
            .and_then(|tile| rock_material::fit_rock_relief(tile, max_lobes));
        self.set_scene(scene);
        let (relief, receipt) = fit?;
        if max_rms_error_m.is_finite() && receipt.rms_error_m <= max_rms_error_m {
            self.gaussian_tile = relief
                .pack_gpu()
                .map(|gpu| gpu.with_scene_tile_index(tile_index));
        }
        Some(receipt)
    }

    /// Update only [`WorldFieldCell32`] and [`ClusterProjectionDelta`] buffers on the next frame.
    pub fn update_cells_and_deltas(
        &mut self,
        cells: Vec<WorldFieldCell32>,
        deltas: Vec<ClusterProjectionDelta>,
    ) {
        if let Some(s) = &mut self.scene {
            s.cells = cells;
            s.deltas = deltas;
            self.cells_dirty = true;
        }
    }

    /// Clear attached scene state.
    pub fn clear_scene(&mut self) {
        self.scene = None;
        self.gaussian_tile = None;
        self.gaussian_debug_dimensions = [0; 2];
        self.scene_dirty = false;
        self.cells_dirty = false;
    }

    /// Extract dynamic combustion [`RaysHouseLight`]s from the attached scene.
    #[must_use]
    pub fn combustion_lights(&self) -> Vec<RaysHouseLight> {
        let Some(s) = &self.scene else {
            return Vec::new();
        };
        extract_combustion_lights(&s.tiles, &s.cells, &s.cards)
    }

    /// Upload pending Causal Matsynth state and ensure trace-resolution buffers and bind groups
    /// inside `pool` (zero steady-state GPU allocations once resident).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &mut GpuBufferPool,
        tw: u32,
        th: u32,
        cam_pos: Vec3,
        sun_dir: Vec3,
        frame_index: u32,
    ) {
        let Some(scene) = &self.scene else {
            return;
        };
        self.gaussian_debug_dimensions = [0; 2];
        if scene.tiles.is_empty() {
            return;
        }
        if self.shaders.is_none() {
            self.shaders = Some(CausalMatsynthGpuShaders::compile(device));
        }

        let tile_count = scene.tiles.len() as u32;
        let cell_count = scene.cells.len().max(1) as u32;
        let card_count = scene.cards.len().max(1) as u32;
        let delta_count = scene.deltas.len().max(1) as u32;
        self.last_tile_count = tile_count;
        self.last_cell_count = cell_count;
        let gaussian_tile = self.gaussian_tile.as_ref().filter(|_| {
            tw > 0 && th > 0 && device.limits().max_storage_buffers_per_shader_stage >= 8
        });

        if self.scene_dirty {
            pool.write_slice(
                device,
                queue,
                "cm_tiles",
                &scene.tiles,
                wgpu::BufferUsages::STORAGE,
            );
            if let Some(tile) = gaussian_tile {
                pool.write_pod(
                    device,
                    queue,
                    "cm_gaussian_tile",
                    tile,
                    wgpu::BufferUsages::STORAGE,
                );
            }
            let fallback_card = [ResponseCardGpu128::default()];
            let cards = if scene.cards.is_empty() {
                &fallback_card[..]
            } else {
                &scene.cards[..]
            };
            pool.write_slice(
                device,
                queue,
                "cm_cards",
                cards,
                wgpu::BufferUsages::STORAGE,
            );
            self.scene_dirty = false;
        }

        if self.cells_dirty {
            let fallback_cell = [WorldFieldCell32::default()];
            let cells = if scene.cells.is_empty() {
                &fallback_cell[..]
            } else {
                &scene.cells[..]
            };
            pool.write_slice(
                device,
                queue,
                "cm_cells",
                cells,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );

            let fallback_delta = [ClusterProjectionDelta::identity()];
            let deltas = if scene.deltas.is_empty() {
                &fallback_delta[..]
            } else {
                &scene.deltas[..]
            };
            pool.write_slice(
                device,
                queue,
                "cm_deltas",
                deltas,
                wgpu::BufferUsages::STORAGE,
            );
            self.cells_dirty = false;
        }

        let trace_pixels = (tw as usize) * (th as usize);
        if gaussian_tile.is_some() {
            self.gaussian_eval
                .get_or_insert_with(|| CausalMatsynthGaussianEval::compile(device));
            let bytes = (trace_pixels * std::mem::size_of::<[f32; 4]>()) as u64;
            pool.ensure_storage(
                device,
                "cm_gaussian_depth",
                bytes,
                wgpu::BufferUsages::COPY_SRC,
            );
            self.gaussian_debug_dimensions = [tw, th];
        }
        let aux_bytes = (trace_pixels * std::mem::size_of::<CausalSurfaceEvalAux>()).max(48) as u64;
        let accum_bytes =
            ((cell_count as usize) * std::mem::size_of::<CausalCellAccum16>()).max(16) as u64;
        let eco_bytes =
            ((cell_count as usize) * std::mem::size_of::<CausalEcoFeedback>()).max(16) as u64;

        pool.ensure_storage(
            device,
            "cm_surface_aux",
            aux_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        pool.ensure_storage(
            device,
            "cm_cell_accum",
            accum_bytes,
            wgpu::BufferUsages::COPY_DST,
        );
        pool.ensure_storage(
            device,
            "cm_eco_out",
            eco_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );

        let u_data = CausalMatsynthUniforms {
            dims: [tw, th, tile_count, frame_index],
            counts: [cell_count, card_count, delta_count, 0],
            cam_pos_dt: [cam_pos.x, cam_pos.y, cam_pos.z, scene.dt_sec],
            sun_dir_ambient: [sun_dir.x, sun_dir.y, sun_dir.z, scene.ambient_temp_c],
        };
        pool.write_pod(device, queue, "cm_u", &u_data, wgpu::BufferUsages::UNIFORM);

        let shaders = self.shaders.as_ref().expect("cm shaders");
        let eval_buffers = [
            "cm_u",
            "cm_tiles",
            "cm_cells",
            "cm_cards",
            "cm_deltas",
            "rh_trace_surf",
            "cm_surface_aux",
        ];
        if self.gaussian_debug_dimensions != [0; 2]
            && let Some(gaussian) = &self.gaussian_eval
        {
            let mut gaussian_buffers = [""; 9];
            gaussian_buffers[..7].copy_from_slice(&eval_buffers);
            gaussian_buffers[7..].copy_from_slice(&["cm_gaussian_tile", "cm_gaussian_depth"]);
            let _ = pool.ensure_buffer_bind_group(
                device,
                "bg_cm_gaussian",
                &gaussian.eval_bgl,
                &gaussian_buffers,
            );
        } else {
            let _ = pool.ensure_buffer_bind_group(
                device,
                "bg_cm_eval",
                &shaders.eval_bgl,
                &eval_buffers,
            );
        }
        let _ = pool.ensure_buffer_bind_group(
            device,
            "bg_cm_shade",
            &shaders.shade_bgl,
            &[
                "cm_u",
                "rh_trace_surf",
                "cm_surface_aux",
                "cm_tiles",
                "rh_denoiser_in",
            ],
        );
        let _ = pool.ensure_buffer_bind_group(
            device,
            "bg_cm_accum",
            &shaders.accum_bgl,
            &[
                "cm_u",
                "rh_trace_surf",
                "rh_trace_hdr",
                "cm_tiles",
                "cm_cell_accum",
            ],
        );
        let _ = pool.ensure_buffer_bind_group(
            device,
            "bg_cm_feedback",
            &shaders.feedback_bgl,
            &[
                "cm_u",
                "cm_cell_accum",
                "cm_cards",
                "cm_cells",
                "cm_eco_out",
            ],
        );
    }

    /// Encode [`WGSL_CAUSAL_MATSYNTH_EVAL`] onto `enc` (runs right after `rh_prep` and before
    /// `build_guide` / M1 / M2 / M3).
    pub fn encode_eval_pass(
        &self,
        enc: &mut wgpu::CommandEncoder,
        pool: &GpuBufferPool,
        tw: u32,
        th: u32,
    ) {
        if !self.is_active() {
            return;
        }
        let Some(shaders) = &self.shaders else {
            return;
        };
        let (wx, wy) = compute_image_dispatch_dims(tw, th);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cm_eval_pass"),
            timestamp_writes: None,
        });
        if self.gaussian_debug_dimensions != [0; 2]
            && let Some(gaussian) = &self.gaussian_eval
        {
            pass.set_pipeline(&gaussian.eval_pipe);
            pass.set_bind_group(0, pool.bind_group("bg_cm_gaussian"), &[]);
        } else {
            pass.set_pipeline(&shaders.eval_pipe);
            pass.set_bind_group(0, pool.bind_group("bg_cm_eval"), &[]);
        }
        pass.dispatch_workgroups(wx, wy, 1);
    }

    pub(super) fn gaussian_debug_dimensions(&self) -> [u32; 2] {
        self.gaussian_debug_dimensions
    }

    /// Encode [`WGSL_CAUSAL_MATSYNTH_SHADE`] onto `enc` (runs after direct/GI lighting and before
    /// `ForeplayDenoiser` / `resolve_hdr`).
    pub fn encode_shade_pass(
        &self,
        enc: &mut wgpu::CommandEncoder,
        pool: &GpuBufferPool,
        tw: u32,
        th: u32,
    ) {
        if !self.is_active() {
            return;
        }
        let Some(shaders) = &self.shaders else {
            return;
        };
        let (wx, wy) = compute_image_dispatch_dims(tw, th);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cm_shade_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&shaders.shade_pipe);
        pass.set_bind_group(0, pool.bind_group("bg_cm_shade"), &[]);
        pass.dispatch_workgroups(wx, wy, 1);
    }

    /// Encode [`WGSL_RADIATIVE_DRYING_FEEDBACK`] onto `enc` (runs after `resolve_hdr`).
    pub fn encode_radiative_feedback_pass(
        &self,
        enc: &mut wgpu::CommandEncoder,
        pool: &GpuBufferPool,
        tw: u32,
        th: u32,
    ) {
        let Some(scene) = &self.scene else {
            return;
        };
        if scene.tiles.is_empty() || !scene.enable_radiative_feedback {
            return;
        }
        let Some(shaders) = &self.shaders else {
            return;
        };
        enc.clear_buffer(pool.buffer("cm_cell_accum"), 0, None);
        let (wx, wy) = compute_image_dispatch_dims(tw, th);
        let (cx, cy) = compute_2d_dispatch_dims(self.last_cell_count.max(1), 64);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cm_radiative_accum_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&shaders.accum_pipe);
            pass.set_bind_group(0, pool.bind_group("bg_cm_accum"), &[]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cm_radiative_feedback_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&shaders.feedback_pipe);
            pass.set_bind_group(0, pool.bind_group("bg_cm_feedback"), &[]);
            pass.dispatch_workgroups(cx, cy, 1);
        }
    }

    /// Live GPU VRAM bytes owned by Causal Matsynth buffers in `pool`.
    #[must_use]
    pub fn vram_bytes(&self, pool: &GpuBufferPool) -> u64 {
        if !self.is_active() {
            return 0;
        }
        [
            "cm_tiles",
            "cm_cells",
            "cm_cards",
            "cm_deltas",
            "cm_surface_aux",
            "cm_cell_accum",
            "cm_eco_out",
            "cm_u",
        ]
        .iter()
        .map(|k| pool.buffer(k).size())
        .sum()
    }

    /// Explicit blocking readback of GPU-resident [`WorldFieldCell32`] and [`CausalEcoFeedback`]
    /// for tests/tools ONLY (never invoked inside the frame loop).
    pub fn readback_cells_and_eco(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &mut GpuBufferPool,
    ) -> Result<(Vec<WorldFieldCell32>, Vec<CausalEcoFeedback>), RenderHardwareError> {
        let count = self.last_cell_count as usize;
        if count == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let c_bytes = (count * std::mem::size_of::<WorldFieldCell32>()) as u64;
        let e_bytes = (count * std::mem::size_of::<CausalEcoFeedback>()) as u64;
        pool.ensure_readback(device, "cm_cells_rb", c_bytes);
        pool.ensure_readback(device, "cm_eco_rb", e_bytes);

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cm_readback_enc"),
        });
        enc.copy_buffer_to_buffer(
            pool.buffer("cm_cells"),
            0,
            pool.buffer("cm_cells_rb"),
            0,
            c_bytes,
        );
        enc.copy_buffer_to_buffer(
            pool.buffer("cm_eco_out"),
            0,
            pool.buffer("cm_eco_rb"),
            0,
            e_bytes,
        );
        queue.submit(Some(enc.finish()));

        let cells_rb = pool.buffer("cm_cells_rb");
        let eco_rb = pool.buffer("cm_eco_rb");
        let s1 = cells_rb.slice(0..c_bytes);
        let s2 = eco_rb.slice(0..e_bytes);
        let (tx1, rx1) = std::sync::mpsc::channel();
        let (tx2, rx2) = std::sync::mpsc::channel();
        s1.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx1.send(r);
        });
        s2.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx2.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx1.recv()
            .map_err(|e| RenderHardwareError::Execution(format!("cm_cells_rb recv: {e}")))?
            .map_err(|e| RenderHardwareError::Execution(format!("cm_cells_rb map: {e}")))?;
        rx2.recv()
            .map_err(|e| RenderHardwareError::Execution(format!("cm_eco_rb recv: {e}")))?
            .map_err(|e| RenderHardwareError::Execution(format!("cm_eco_rb map: {e}")))?;

        let r1 = s1
            .get_mapped_range()
            .map_err(|e| RenderHardwareError::Execution(format!("cm_cells_rb range: {e}")))?;
        let r2 = s2
            .get_mapped_range()
            .map_err(|e| RenderHardwareError::Execution(format!("cm_eco_rb range: {e}")))?;
        let cells_out: Vec<WorldFieldCell32> = bytemuck::cast_slice(&r1).to_vec();
        let eco_out: Vec<CausalEcoFeedback> = bytemuck::cast_slice(&r2).to_vec();
        drop(r1);
        drop(r2);
        cells_rb.unmap();
        eco_rb.unmap();
        Ok((cells_out, eco_out))
    }
}

// ============================================================================
// Unit Tests (CPU Invariants & GPU Shader Parity)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_core::causal_field::{ResponseCardId, ResponsePalette, WorldFieldCellUnpacked};

    #[test]
    fn matsynth_holoprism_and_chebyshev_extract_compile_cleanly() {
        let tile = MatsynthCausalTile::procedural_stone_fissures(
            Vec3::new(-0.5, 0.0, 0.5),
            1.0,
            0,
            ResponseCardId::Granite.as_u16(),
            0,
        );
        assert!(tile.holoprism.amplitude_m > 0.0);
        assert!(tile.holoprism.lipschitz_max_slope > 0.0);
        assert!(tile.height_bounds_f0[1] > tile.height_bounds_f0[0]);

        let (silk_brdf, silk_glint) = extract_matsynth_chebyshev_brdf(
            &MatsynthCausalTile::procedural_fabric_patch(
                Vec3::ZERO,
                1.0,
                0,
                0,
                0,
                FabricWeavePreset::SilkSatin,
                420.0,
            ),
            Some(FabricWeavePreset::SilkSatin),
        );
        assert!(silk_brdf.hemispherical_albedo(0.6) <= 1.0);
        assert!(silk_glint[2] > 0.2);
        assert_eq!(silk_glint[3], 420.0);
    }

    #[test]
    fn causal_matsynth_eval_shaders_validate_with_and_without_gaussian_relief() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        // Mirror the two shader assemblies built by `CausalMatsynthGpuShaders::compile` and
        // `CausalMatsynthGaussianEval::compile`; the Gaussian pipeline needs the lobe helpers,
        // the HoloPrism-only pipeline needs the disabled Gaussian stubs.
        let disabled =
            format!("{WGSL_CAUSAL_COMMON}\n{WGSL_GAUSSIAN_DISABLED}\n{WGSL_CAUSAL_MATSYNTH_EVAL}");
        let gaussian = format!(
            "{WGSL_CAUSAL_COMMON}\n{}\n{}\n{WGSL_CAUSAL_MATSYNTH_EVAL}",
            gaussian_relief::WGSL_GAUSSIAN_RELIEF_COMMON,
            include_str!("causal_matsynth/gaussian_relief_live.wgsl"),
        );
        for (label, source) in [("holoprism-only", disabled), ("gaussian", gaussian)] {
            let module = wgpu::naga::front::wgsl::parse_str(&source).unwrap_or_else(|err| {
                panic!(
                    "[{label}] Naga WGSL parse failed:\n{}",
                    err.emit_to_string(&source)
                )
            });
            // The shared causal-matsynth prelude unpacks `2x16float` values; wgpu enables this
            // capability for the pipeline, so the standalone Naga check must request it too.
            Validator::new(
                ValidationFlags::all(),
                Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            )
            .validate(&module)
            .unwrap_or_else(|err| panic!("[{label}] Naga WGSL validation failed: {err:?}"));
        }
    }

    /// The AO/crest heuristic must use the local gradient magnitude, not the certified
    /// Lipschitz bound. That bound is additive over Gaussian lobes, so using it as a shading
    /// slope made the Gaussian path darken monotonically with budget (see
    /// `docs/design/matsynth-causal-relief-parity-sweep-v1/README.md`). The local slope term
    /// has to stay budget-flat and in the same range as the HoloPrism jet's.
    #[test]
    fn local_slope_heuristic_is_budget_flat_while_the_certified_bound_grows() {
        let tile = MatsynthCausalTile::procedural_stone_fissures(
            Vec3::new(-0.5, 0.0, 0.5),
            1.0,
            0,
            ResponseCardId::Granite.as_u16(),
            0,
        );
        use bevy_math::Vec2;

        let size_m = tile.size_m();
        const GRID: u32 = 32;
        let samples = f64::from(GRID * GRID);
        let slope_term = |slope: f32| slope / (slope + 2.0);
        let mut holo_term_sum = 0.0_f64;
        let mut holo_slope_sum = 0.0_f64;
        for y in 0..GRID {
            for x in 0..GRID {
                let uv = Vec2::new(
                    (x as f32 + 0.5) / GRID as f32,
                    (y as f32 + 0.5) / GRID as f32,
                );
                let jet = tile.holoprism.eval_jet2_nyquist(uv, 0.0);
                let local = (jet.dh_du * jet.dh_du + jet.dh_dv * jet.dh_dv).sqrt();
                holo_slope_sum += f64::from(local);
                holo_term_sum += f64::from(slope_term(local));
            }
        }
        let holo_mean_slope = holo_slope_sum / samples;
        let holo_mean_term = holo_term_sum / samples;
        let holo_bound = tile.holoprism.lipschitz_max_slope;

        let mut previous_bound_term = 0.0_f64;
        let mut min_local_term = f64::INFINITY;
        let mut max_local_term = 0.0_f64;
        for budget in [24usize, 48, 64] {
            let fit = tile
                .fit_gaussian_relief(budget)
                .expect("procedural stone tile must fit");
            let mut local_term_sum = 0.0_f64;
            let mut local_slope_sum = 0.0_f64;
            for y in 0..GRID {
                for x in 0..GRID {
                    let uv = Vec2::new(
                        (x as f32 + 0.5) / GRID as f32,
                        (y as f32 + 0.5) / GRID as f32,
                    );
                    let sample = fit
                        .sample(uv * size_m, [0.0; 3])
                        .expect("dense tile sample is in range");
                    let local = (sample.slope * size_m).length();
                    assert!(
                        local <= fit.maximum_slope() as f32 * size_m + 1e-4,
                        "sampled gradient {local} exceeds the certified bound at budget {budget}"
                    );
                    local_slope_sum += f64::from(local);
                    local_term_sum += f64::from(slope_term(local));
                }
            }
            let mean_local_slope = local_slope_sum / samples;
            let mean_local_term = local_term_sum / samples;
            let bound = (fit.maximum_slope() * f64::from(size_m)) as f32;
            let bound_term = f64::from(slope_term(bound));
            println!(
                "budget {budget}: local slope mean {mean_local_slope:.5} term {mean_local_term:.5} \
                 bound slope {bound:.5} term {bound_term:.5} | holoprism slope {holo_mean_slope:.5} \
                 term {holo_mean_term:.5} bound {holo_bound:.5} term {:.5}",
                slope_term(holo_bound)
            );
            // The old heuristic input (the certified bound) grows with lobe budget.
            assert!(
                bound_term > previous_bound_term,
                "Gaussian bound slope term must grow with budget: {bound_term} vs {previous_bound_term}"
            );
            previous_bound_term = bound_term;
            // The local heuristic stays small and roughly matches the HoloPrism local slope.
            assert!(
                mean_local_slope < f64::from(holo_mean_slope) * 3.0,
                "Gaussian local slope {mean_local_slope} diverges from HoloPrism {holo_mean_slope}"
            );
            assert!(
                mean_local_term < bound_term * 0.25,
                "local slope term {mean_local_term} should be far below the bound term {bound_term}"
            );
            min_local_term = min_local_term.min(mean_local_term);
            max_local_term = max_local_term.max(mean_local_term);
        }
        // The new heuristic is budget-flat: changing the lobe budget must not change the mean
        // local slope term like the bound term does (0.5622 at 24 lobes, 0.6858 at 64).
        assert!(
            max_local_term <= min_local_term * 1.25,
            "local slope heuristic still tracks lobe budget: {min_local_term}..{max_local_term}"
        );
        assert!(
            max_local_term < 0.2,
            "local slope term should be modest: {max_local_term}"
        );
        assert!(holo_mean_term > 0.0);
    }

    #[test]
    fn extract_combustion_lights_emits_dynamic_light_only_for_ignited_fuel() {
        let palette = ResponsePalette::curated_default();
        let cards = palette.gpu_cards();
        let dry_timber = ResponseCardId::DryTimber.as_u16();
        let tile = MatsynthCausalTile::procedural_wood_bark(
            Vec3::new(-0.5, 0.0, 0.5),
            1.0,
            0,
            dry_timber,
            0,
        );

        let cool = WorldFieldCell32::with_card(ResponseCardId::DryTimber, 24.0);
        assert!(extract_combustion_lights(&[tile], &[cool], &cards).is_empty());

        let burning = WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            temperature_c: 780.0,
            fuel: 0.85,
            response_palette_id: dry_timber,
            ..Default::default()
        });
        let lights = extract_combustion_lights(&[tile], &[burning], &cards);
        assert_eq!(lights.len(), 1);
        assert!(lights[0].color_power[0] > lights[0].color_power[2]);
        assert!(lights[0].color_power[3] > 1.0);
    }

    #[test]
    fn footprint_filtered_glint_ndf_suppresses_far_variance_and_preserves_closeup() {
        let density = 0.45_f32;
        let roughness = 0.25_f32;
        let half_vec_align = 0.998_f32;

        // Zero-density and back-facing inputs evaluate cleanly to 0.
        assert_eq!(
            eval_micro_glint_ndf_filtered([0.25, 0.75], 0.0, half_vec_align, 0.0, roughness),
            0.0
        );
        assert_eq!(
            eval_micro_glint_ndf_filtered([0.25, 0.75], 0.01, 0.0, density, roughness),
            0.0
        );

        let sample_variance = |footprint_uv: f32| -> (f64, f64) {
            const N: usize = 32;
            let mut vals = Vec::with_capacity(N * N);
            for y in 0..N {
                for x in 0..N {
                    let uv = [(x as f32 + 0.5) / N as f32, (y as f32 + 0.5) / N as f32];
                    let v = eval_micro_glint_ndf_filtered(
                        uv,
                        footprint_uv,
                        half_vec_align,
                        density,
                        roughness,
                    );
                    assert!(v.is_finite() && v >= 0.0);
                    vals.push(f64::from(v));
                }
            }
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / vals.len() as f64;
            (mean, var)
        };

        let (near_mean, near_var) = sample_variance(0.0005);
        let (_mid_mean, mid_var) = sample_variance(0.02);
        let (far_mean, far_var) = sample_variance(0.08);

        assert!(
            near_mean > 0.0 && near_var > 0.0,
            "close-up should exhibit crisp sparkles"
        );
        assert!(
            mid_var < near_var,
            "mid footprint must damp sparkle variance"
        );
        assert!(
            far_mean > 0.0,
            "far footprint must preserve energy-conserving GGX lobe"
        );
        let variance_ratio = near_var / far_var.max(1e-12);
        assert!(
            variance_ratio >= 5.0,
            "expected >= 5x lower spatial variance at far footprint, got {variance_ratio:.2}x (near_var={near_var:.6}, far_var={far_var:.6})"
        );

        // Near footprint converges cleanly to the zero-footprint discrete glint.
        let mut max_diff = 0.0_f32;
        for i in 0..16 {
            let uv = [i as f32 * 0.061, i as f32 * 0.043];
            let g0 = eval_micro_glint_ndf_filtered(uv, 0.0, half_vec_align, density, roughness);
            let gn = eval_micro_glint_ndf_filtered(uv, 1e-4, half_vec_align, density, roughness);
            max_diff = max_diff.max((g0 - gn).abs());
        }
        assert!(
            max_diff < 1e-3,
            "tiny footprint must converge to close-up discrete glint, max_diff={max_diff}"
        );
    }

    #[test]
    fn causal_surface_eval_aux_48b_roundtrip_and_bounds() {
        assert_eq!(std::mem::size_of::<CausalSurfaceEvalAux>(), 48);
        assert_eq!(std::mem::align_of::<CausalSurfaceEvalAux>(), 16);
        let at_1080p = 1920usize * 1080 * std::mem::size_of::<CausalSurfaceEvalAux>();
        assert!(at_1080p < 128 * 1024 * 1024);

        let packed = CausalSurfaceEvalAux::pack(
            [0.25, 0.5, 0.75],
            0.875,
            0.9375,
            0.03125,
            1.25,
            0.42,
            [-0.6, 0.8, 0.0],
            3.5,
            [4.25, 1.5, 0.125],
            0.125,
            0.375,
            1.75,
            0.625,
            42,
        );
        let d = packed.diffuse_ao();
        assert!((d[0] - 0.25).abs() < 1e-3 && (d[1] - 0.5).abs() < 1e-3);
        assert!((d[2] - 0.75).abs() < 1e-3 && (d[3] - 0.875).abs() < 1e-3);
        let cc = packed.clearcoat_sheen();
        assert!((cc[0] - 0.9375).abs() < 1e-3 && (cc[1] - 0.03125).abs() < 1e-3);
        assert!((cc[2] - 1.25).abs() < 1e-3 && (cc[3] - 0.42).abs() < 1e-3);
        let tg = packed.aniso_t_glint();
        assert_eq!(tg[0].to_bits(), (-0.6_f32).to_bits());
        assert_eq!(tg[1].to_bits(), 0.8_f32.to_bits());
        assert_eq!(tg[2].to_bits(), 0.0_f32.to_bits());
        assert!((tg[3] - 3.5).abs() < 1e-3);
        let ea = packed.emissive_aniso_r();
        assert!((ea[0] - 4.25).abs() < 1e-2 && (ea[1] - 1.5).abs() < 1e-2);
        assert!((ea[2] - 0.125).abs() < 1e-3 && (ea[3] - 0.375).abs() < 1e-3);
        let cs = packed.cheb_shadow_irid();
        assert!((cs[0] - 1.75).abs() < 1e-3 && (cs[1] - 0.625).abs() < 1e-3);
        assert!((cs[2] - 0.125).abs() < 1e-3 && cs[3] == 42.0);
        assert_eq!(packed.tile_id_p1(), 42);
    }
}
