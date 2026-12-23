// SPDX-License-Identifier: MPL-2.0
//! Zero-VRAM Charlie Sheen & Procedural Fabric Optics (`MPL-2.0`).
//!
//! Clean-room Rust + `wgpu 30` WGSL compute implementation providing:
//!
//! 1. **Zero-VRAM Procedural Fabric Optics (`FabricWeavePreset`, `FabricMaterialUniforms`):**
//!    - Five distinct procedural textile presets (`SilkSatin`, `LinenCrossHatch`,
//!      `DenimTwill`, `VelvetMicrofiber`, `WoolFelt`) requiring `0 bytes` of external
//!      albedo/normal/roughness textures (inspired by `tinyNeDO/shaders/render.wgsl`).
//!    - **Estevez & Kulla (2017) Charlie Microfiber Sheen BRDF:**
//!      [`charlie_ndf`], [`charlie_lambda`], [`charlie_visibility`], and
//!      [`charlie_albedo_scaling`] for energy-conserving grazing microfiber highlights.
//!    - **Anisotropic Warp/Weft GGX:** [`ggx_aniso_ndf`] and [`ggx_aniso_visibility`]
//!      aligned along the textile tangent/bitangent weave axes.
//!    - **Fluid/Rain Wetness Porosity Darkening:** [`apply_porosity_wetness`] models
//!      internal reflection trapping inside porous yarns while flattening microfiber sheen
//!      and smoothing the wet surface film.
//!    - **Strain-Tensor Micro-Wrinkle Perturbation & Seam Topstitching Trim:**
//!      high-frequency tension-aligned wrinkle normal perturbation and procedural dashed
//!      panel-boundary topstitching.
//! 2. **Garment Layer Stencil Descriptor (`GarmentStencilLayerSpec`):**
//!    - Deterministic `wgpu::DepthStencilState` descriptors (`GreaterEqual` + `Replace`,
//!      outermost rendered first) preventing z-fighting and inter-layer garment poke-through
//!      at zero simulation cost (inspired by `three-drape/src/layers.ts`).
//! 3. **Canonical Pattern-UV Square Packer (`PatternUvPanel`, `pack_pattern_uv_atlas`):**
//!    - Shelf-packs physical 2D garment pattern panels into `[0, 1]^2` with uniform texel
//!      density and seam-bleed dilation margins (inspired by `OmniFabric`).
//! 4. **Live `FABRIC_OPTICS_WGSL` Shader & `FabricOpticsGpuPipeline`:**
//!    - Compiles and executes on [`crate::wgpu_backend::WgpuRenderDevice::new_or_fallback()`]
//!      with bit-aligned CPU-vs-GPU parity (`< 1e-4`).

#![forbid(unsafe_code)]

use std::f32::consts::PI;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

use crate::wgpu_backend::{RenderHardwareError, WgpuRenderDevice};

/// Compute workgroup size for 1D fabric sample evaluation (`64` threads).
pub const FABRIC_OPTICS_WORKGROUP_SIZE: u32 = 64;

// ============================================================================
// 1. Procedural Fabric Weave Presets & 16-Byte Aligned GPU Uniforms
// ============================================================================

/// Procedural zero-VRAM fabric weave preset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum FabricWeavePreset {
    /// Fine micro-shimmer satin with smooth anisotropic specular and tight Charlie sheen.
    #[default]
    SilkSatin = 0,
    /// Orthogonal warp/weft cross-hatch thread weave with matte micro-bumps.
    LinenCrossHatch = 1,
    /// Diagonal 45-degree indigo twill rib with contrasting pale weft threads.
    DenimTwill = 2,
    /// Dense micro-pile velvet with strong grazing Charlie sheen and deep core absorption.
    VelvetMicrofiber = 3,
    /// Soft multi-frequency wool felt fibers with broad diffuse sheen.
    WoolFelt = 4,
}

impl FabricWeavePreset {
    /// All five canonical presets in enum index order.
    pub const ALL: [Self; 5] = [
        Self::SilkSatin,
        Self::LinenCrossHatch,
        Self::DenimTwill,
        Self::VelvetMicrofiber,
        Self::WoolFelt,
    ];

    /// Numeric preset identifier matching the WGSL shader `u32` selector.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Reconstruct a preset from its numeric index, clamping unknown ids to `SilkSatin`.
    #[must_use]
    pub const fn from_u32(id: u32) -> Self {
        match id {
            1 => Self::LinenCrossHatch,
            2 => Self::DenimTwill,
            3 => Self::VelvetMicrofiber,
            4 => Self::WoolFelt,
            _ => Self::SilkSatin,
        }
    }

    /// Build physically motivated zero-VRAM [`FabricMaterialUniforms`] for this preset.
    #[must_use]
    pub const fn default_uniforms(self) -> FabricMaterialUniforms {
        match self {
            Self::SilkSatin => FabricMaterialUniforms {
                base_albedo_porosity: [0.68, 0.14, 0.22, 0.35],
                sheen_color_roughness: [0.95, 0.72, 0.78, 0.24],
                weave_freq_aniso: [360.0, 360.0, 0.65, 0.26],
                wet_seam_wrinkle_preset: [0.0, 0.015, 0.45, 0.0],
                stitch_color_specular: [0.92, 0.85, 0.80, 0.055],
            },
            Self::LinenCrossHatch => FabricMaterialUniforms {
                base_albedo_porosity: [0.72, 0.66, 0.56, 0.75],
                sheen_color_roughness: [0.85, 0.82, 0.76, 0.58],
                weave_freq_aniso: [240.0, 240.0, 0.15, 0.74],
                wet_seam_wrinkle_preset: [0.0, 0.02, 0.60, 1.0],
                stitch_color_specular: [0.88, 0.84, 0.76, 0.035],
            },
            Self::DenimTwill => FabricMaterialUniforms {
                base_albedo_porosity: [0.16, 0.25, 0.44, 0.82],
                sheen_color_roughness: [0.62, 0.70, 0.86, 0.68],
                weave_freq_aniso: [280.0, 190.0, 0.38, 0.80],
                wet_seam_wrinkle_preset: [0.0, 0.025, 0.55, 2.0],
                stitch_color_specular: [0.86, 0.58, 0.22, 0.035],
            },
            Self::VelvetMicrofiber => FabricMaterialUniforms {
                base_albedo_porosity: [0.22, 0.05, 0.12, 0.65],
                sheen_color_roughness: [0.88, 0.36, 0.52, 0.32],
                weave_freq_aniso: [420.0, 420.0, 0.05, 0.78],
                wet_seam_wrinkle_preset: [0.0, 0.012, 0.35, 3.0],
                stitch_color_specular: [0.55, 0.18, 0.28, 0.03],
            },
            Self::WoolFelt => FabricMaterialUniforms {
                base_albedo_porosity: [0.34, 0.33, 0.30, 0.88],
                sheen_color_roughness: [0.76, 0.74, 0.70, 0.78],
                weave_freq_aniso: [180.0, 210.0, -0.10, 0.88],
                wet_seam_wrinkle_preset: [0.0, 0.02, 0.40, 4.0],
                stitch_color_specular: [0.52, 0.48, 0.44, 0.025],
            },
        }
    }
}

/// 16-byte aligned uniform block for procedural fabric shading (`80 bytes`, `bytemuck::Pod`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FabricMaterialUniforms {
    /// `rgb` = linear base albedo in `[0, 1]`, `a` = textile porosity in `[0, 1]`.
    pub base_albedo_porosity: [f32; 4],
    /// `rgb` = microfiber sheen tint in `[0, 1]`, `a` = Charlie sheen roughness in `(0, 1]`.
    pub sheen_color_roughness: [f32; 4],
    /// `x` = warp frequency, `y` = weft frequency, `z` = anisotropy `[-0.95, 0.95]`, `w` = base roughness.
    pub weave_freq_aniso: [f32; 4],
    /// `x` = wetness `[0, 1]`, `y` = seam stitch width `[0, 0.25]`, `z` = wrinkle intensity `[0, 1]`, `w` = preset id.
    pub wet_seam_wrinkle_preset: [f32; 4],
    /// `rgb` = topstitching thread color, `a` = dielectric specular `F0` scale.
    pub stitch_color_specular: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<FabricMaterialUniforms>() == 80);
const _: () = assert!(std::mem::align_of::<FabricMaterialUniforms>() == 16);

impl Default for FabricMaterialUniforms {
    fn default() -> Self {
        FabricWeavePreset::SilkSatin.default_uniforms()
    }
}

impl FabricMaterialUniforms {
    /// Construct uniforms from a [`FabricWeavePreset`] with explicit wetness and strain-wrinkle intensity.
    #[must_use]
    pub fn from_preset(preset: FabricWeavePreset) -> Self {
        preset.default_uniforms()
    }

    /// Return a copy with updated wetness in `[0.0, 1.0]`.
    #[must_use]
    pub fn with_wetness(mut self, wetness: f32) -> Self {
        self.wet_seam_wrinkle_preset[0] = wetness.clamp(0.0, 1.0);
        self
    }

    /// Return a copy with updated strain-wrinkle intensity in `[0.0, 1.0]`.
    #[must_use]
    pub fn with_wrinkle_intensity(mut self, intensity: f32) -> Self {
        self.wet_seam_wrinkle_preset[2] = intensity.clamp(0.0, 1.0);
        self
    }

    /// Return a copy with updated seam topstitching width in UV units.
    #[must_use]
    pub fn with_seam_stitch_width(mut self, width: f32) -> Self {
        self.wet_seam_wrinkle_preset[1] = width.clamp(0.0, 0.25);
        self
    }

    /// Return a copy with updated base linear albedo.
    #[must_use]
    pub fn with_albedo(mut self, rgb: [f32; 3]) -> Self {
        self.base_albedo_porosity[0] = rgb[0].clamp(0.0, 1.0);
        self.base_albedo_porosity[1] = rgb[1].clamp(0.0, 1.0);
        self.base_albedo_porosity[2] = rgb[2].clamp(0.0, 1.0);
        self
    }
}

/// GPU-aligned surface evaluation sample (`80 bytes`, `bytemuck::Pod`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FabricSurfaceSample {
    /// `xy` = canonical pattern UV `[0, 1]^2`, `z` = signed principal strain, `w` = unsigned seam distance.
    pub uv_strain_seam: [f32; 4],
    /// `xyz` = unit geometric surface normal, `w` = light irradiance multiplier.
    pub normal_irradiance: [f32; 4],
    /// `xyz` = unit warp tangent vector, `w` = bitangent handedness (`+1` or `-1`).
    pub tangent_sign: [f32; 4],
    /// `xyz` = unit view vector `V` (surface -> camera), `w` = ambient sky factor `[0, 1]`.
    pub view_ambient: [f32; 4],
    /// `xyz` = unit light vector `L` (surface -> light), `w` = seam tangent coordinate.
    pub light_seam_u: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<FabricSurfaceSample>() == 80);
const _: () = assert!(std::mem::align_of::<FabricSurfaceSample>() == 16);

impl Default for FabricSurfaceSample {
    fn default() -> Self {
        Self {
            uv_strain_seam: [0.5, 0.5, 0.0, 0.5],
            normal_irradiance: [0.0, 1.0, 0.0, 1.0],
            tangent_sign: [1.0, 0.0, 0.0, 1.0],
            view_ambient: [0.0, 0.707_106_77, 0.707_106_77, 0.0],
            light_seam_u: [0.353_553_38, 0.866_025_4, 0.353_553_38, 0.25],
        }
    }
}

/// GPU-aligned evaluation output matching [`FABRIC_OPTICS_WGSL`] (`48 bytes`, `bytemuck::Pod`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FabricEvalOutput {
    /// `rgb` = linear shaded fabric radiance, `a` = conservative directional albedo bound `<= 1.0`.
    pub color_energy: [f32; 4],
    /// `rgb` = wet-modulated diffuse albedo, `a` = Charlie sheen scalar contribution.
    pub albedo_wet_sheen: [f32; 4],
    /// `xyz` = weave + wrinkle perturbed world normal, `w` = procedural seam stitch mask `[0, 1]`.
    pub perturbed_normal_stitch: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<FabricEvalOutput>() == 48);
const _: () = assert!(std::mem::align_of::<FabricEvalOutput>() == 16);

// ============================================================================
// 2. Estevez & Kulla (2017) Charlie Microfiber Sheen & Anisotropic GGX
// ============================================================================

/// Estevez & Kulla (2017) Charlie microfiber normal distribution function `D_Charlie(roughness, ndh)`.
///
/// Concentrates microfacet normals near grazing half-angles (`sin(theta_h)`), producing
/// characteristic soft textile rim highlights.
#[inline]
#[must_use]
pub fn charlie_ndf(roughness: f32, ndh: f32) -> f32 {
    let alpha = roughness.clamp(0.02, 1.0);
    let inv_r = 1.0 / alpha;
    let ndh_c = ndh.clamp(0.0, 1.0);
    let sin_sq = (1.0 - ndh_c * ndh_c).max(0.0);
    let sin_theta = sin_sq.sqrt();
    (2.0 + inv_r) * sin_theta.powf(inv_r) / (2.0 * PI)
}

/// Piecewise interpolating `L(x)` helper for Estevez & Kulla (2017) Charlie `Lambda(cos_theta)`.
#[inline]
#[must_use]
fn charlie_l_curve(alpha: f32, x: f32) -> f32 {
    let w = (1.0 - alpha) * (1.0 - alpha);
    let a = 21.5473 + (25.3245 - 21.5473) * w;
    let b = 3.82987 + (3.32435 - 3.82987) * w;
    let c = 0.19823 + (0.16801 - 0.19823) * w;
    let d = -1.97760 + (-1.27393 - (-1.97760)) * w;
    let e = -4.32054 + (-4.85967 - (-4.32054)) * w;
    a / (1.0 + b * x.max(1e-4).powf(c)) + d * x + e
}

/// Estevez & Kulla (2017) Smith masking-shadowing `Lambda(roughness, cos_theta)` for Charlie NDF.
#[inline]
#[must_use]
pub fn charlie_lambda(roughness: f32, cos_theta: f32) -> f32 {
    let alpha = roughness.clamp(0.02, 1.0);
    let x = cos_theta.clamp(1e-4, 1.0);
    let exp_arg = if x < 0.5 {
        charlie_l_curve(alpha, x)
    } else {
        2.0 * charlie_l_curve(alpha, 0.5) - charlie_l_curve(alpha, 1.0 - x)
    };
    exp_arg.clamp(-30.0, 24.0).exp()
}

/// Estevez & Kulla (2017) Charlie sheen visibility term `V = G / (4 * ndv * ndl)`.
#[inline]
#[must_use]
pub fn charlie_visibility(roughness: f32, ndv: f32, ndl: f32) -> f32 {
    let alpha = roughness.clamp(0.02, 1.0);
    let v = ndv.clamp(1e-4, 1.0);
    let l = ndl.clamp(1e-4, 1.0);
    let lambda_v = charlie_lambda(alpha, v);
    let lambda_l_raw = charlie_lambda(alpha, l);
    // Softened terminator exponent (Estevez & Kulla Sec. 3) prevents abrupt black silhouettes.
    let soften = 1.0 + 2.0 * (1.0 - l).powi(8);
    let lambda_l = lambda_l_raw.powf(soften).min(1.0e12);
    let denom = (4.0 * v * l * (1.0 + lambda_v + lambda_l)).max(1e-4);
    (1.0 / denom).min(1.0 / (4.0 * v * l))
}

/// Analytic directional albedo `E_Charlie(roughness, cos_theta)` in `[0, 1]` used for energy conservation.
#[inline]
#[must_use]
pub fn charlie_directional_albedo(roughness: f32, cos_theta: f32) -> f32 {
    let alpha = roughness.clamp(0.02, 1.0);
    let mu = cos_theta.clamp(0.0, 1.0);
    let grazing = (1.0 - mu).powf(1.5 + 1.2 * (1.0 - alpha));
    let base = 0.08 * alpha * (1.0 - 0.35 * mu);
    (grazing / (1.0 + 0.65 * alpha) + base).clamp(0.0, 0.98)
}

/// Energy-conserving base-lobe albedo scaling factor (Estevez & Kulla 2017 / `KHR_materials_sheen`).
///
/// Scales down diffuse + specular lobes beneath the microfiber sheen layer so total outgoing
/// reflectance never exceeds `1.0`.
#[inline]
#[must_use]
pub fn charlie_albedo_scaling(
    sheen_color: [f32; 3],
    sheen_roughness: f32,
    ndv: f32,
    ndl: f32,
) -> f32 {
    let max_sheen = sheen_color[0]
        .max(sheen_color[1])
        .max(sheen_color[2])
        .clamp(0.0, 1.0);
    let e_v = charlie_directional_albedo(sheen_roughness, ndv);
    let e_l = charlie_directional_albedo(sheen_roughness, ndl);
    (1.0 - max_sheen * e_v.max(e_l)).clamp(0.0, 1.0)
}

/// Anisotropic GGX normal distribution function `D_GGX_aniso` along warp (`T`) and weft (`B`).
#[inline]
#[must_use]
pub fn ggx_aniso_ndf(roughness: f32, anisotropy: f32, ndh: f32, tdh: f32, bdh: f32) -> f32 {
    let r2 = (roughness.clamp(0.04, 1.0)).powi(2);
    let aniso = anisotropy.clamp(-0.95, 0.95);
    let ax = (r2 * (1.0 + aniso)).max(0.002);
    let ay = (r2 * (1.0 - aniso)).max(0.002);
    let t = tdh / ax;
    let b = bdh / ay;
    let d = t * t + b * b + ndh * ndh;
    1.0 / (PI * ax * ay * d * d).max(1e-6)
}

/// Height-correlated anisotropic Smith GGX visibility `V_GGX_aniso = G / (4 * ndv * ndl)`.
#[inline]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn ggx_aniso_visibility(
    roughness: f32,
    anisotropy: f32,
    ndv: f32,
    ndl: f32,
    tdv: f32,
    bdv: f32,
    tdl: f32,
    bdl: f32,
) -> f32 {
    let r2 = (roughness.clamp(0.04, 1.0)).powi(2);
    let aniso = anisotropy.clamp(-0.95, 0.95);
    let ax = (r2 * (1.0 + aniso)).max(0.002);
    let ay = (r2 * (1.0 - aniso)).max(0.002);
    let nv = ndv.clamp(1e-4, 1.0);
    let nl = ndl.clamp(1e-4, 1.0);
    let lambda_v = nl * (ax * ax * tdv * tdv + ay * ay * bdv * bdv + nv * nv).sqrt();
    let lambda_l = nv * (ax * ax * tdl * tdl + ay * ay * bdl * bdl + nl * nl).sqrt();
    0.5 / (lambda_v + lambda_l).max(1e-5)
}

// ============================================================================
// 3. Wetness Porosity Darkening & CPU Reference Fabric Evaluator
// ============================================================================

/// Result of fluid/rain porosity wetness modulation on a textile sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WetnessModulation {
    /// Wet-darkened linear diffuse albedo (`<= dry_albedo` monotonically).
    pub diffuse_albedo: [f32; 3],
    /// Attenuated microfiber sheen multiplier `[0, 1]`.
    pub sheen_scale: f32,
    /// Smoothed specular roughness `[0.04, 1.0]`.
    pub specular_roughness: f32,
    /// Wet film dielectric `F0`.
    pub specular_f0: f32,
}

/// Apply porous internal-reflection-trapping darkening and sheen flattening for wet cloth.
///
/// Guarantees monotonic darkening of `diffuse_albedo` and monotonic attenuation of `sheen_scale`
/// as `wetness` increases across `[0.0, 1.0]`.
#[inline]
#[must_use]
pub fn apply_porosity_wetness(
    dry_albedo: [f32; 3],
    porosity: f32,
    wetness: f32,
    dry_roughness: f32,
    dry_f0: f32,
) -> WetnessModulation {
    let w = wetness.clamp(0.0, 1.0);
    let p = porosity.clamp(0.0, 1.0);
    let sat = (w * (0.35 + 0.65 * p)).clamp(0.0, 1.0);

    let darken_exp = 1.0 + 1.35 * sat;
    let darken_gain = 1.0 - 0.52 * sat;
    let diffuse_albedo = [
        dry_albedo[0].clamp(0.0, 1.0).powf(darken_exp) * darken_gain,
        dry_albedo[1].clamp(0.0, 1.0).powf(darken_exp) * darken_gain,
        dry_albedo[2].clamp(0.0, 1.0).powf(darken_exp) * darken_gain,
    ];

    let sheen_scale = (1.0 - 0.85 * sat).clamp(0.05, 1.0);
    let wet_roughness = dry_roughness + (0.08 - dry_roughness) * (sat * 0.82);
    let wet_f0 = dry_f0 + (0.055 - dry_f0) * (sat * 0.50);

    WetnessModulation {
        diffuse_albedo,
        sheen_scale,
        specular_roughness: wet_roughness.clamp(0.04, 1.0),
        specular_f0: wet_f0.clamp(0.01, 0.12),
    }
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
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = dot3(v, v).sqrt().max(1e-6);
    [v[0] / len, v[1] / len, v[2] / len]
}

#[inline]
fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let s = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * s,
        a[1] + (b[1] - a[1]) * s,
        a[2] + (b[2] - a[2]) * s,
    ]
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// CPU reference evaluator mirroring [`FABRIC_OPTICS_WGSL`] `eval_fabric_sample` bit-for-bit.
#[must_use]
pub fn eval_fabric_sample_cpu(
    uniforms: &FabricMaterialUniforms,
    sample: &FabricSurfaceSample,
) -> FabricEvalOutput {
    let u = sample.uv_strain_seam[0];
    let v = sample.uv_strain_seam[1];
    let strain = sample.uv_strain_seam[2];
    let seam_dist = sample.uv_strain_seam[3].abs();

    let n_geom = normalize3([
        sample.normal_irradiance[0],
        sample.normal_irradiance[1],
        sample.normal_irradiance[2],
    ]);
    let irradiance = sample.normal_irradiance[3].max(0.0);

    let t_raw = [
        sample.tangent_sign[0],
        sample.tangent_sign[1],
        sample.tangent_sign[2],
    ];
    let b_sign = if sample.tangent_sign[3] < 0.0 {
        -1.0
    } else {
        1.0
    };
    let t_ortho = normalize3([
        t_raw[0] - n_geom[0] * dot3(t_raw, n_geom),
        t_raw[1] - n_geom[1] * dot3(t_raw, n_geom),
        t_raw[2] - n_geom[2] * dot3(t_raw, n_geom),
    ]);
    let b_ortho = cross3(n_geom, t_ortho);
    let b_ortho = [
        b_ortho[0] * b_sign,
        b_ortho[1] * b_sign,
        b_ortho[2] * b_sign,
    ];

    let view_dir = normalize3([
        sample.view_ambient[0],
        sample.view_ambient[1],
        sample.view_ambient[2],
    ]);
    let ambient_fill = sample.view_ambient[3].clamp(0.0, 1.0);

    let light_dir = normalize3([
        sample.light_seam_u[0],
        sample.light_seam_u[1],
        sample.light_seam_u[2],
    ]);
    let seam_u = sample.light_seam_u[3];

    let freq_u = uniforms.weave_freq_aniso[0].max(1.0);
    let freq_v = uniforms.weave_freq_aniso[1].max(1.0);
    let aniso = uniforms.weave_freq_aniso[2].clamp(-0.95, 0.95);
    let dry_rough = uniforms.weave_freq_aniso[3].clamp(0.04, 1.0);

    let wetness = uniforms.wet_seam_wrinkle_preset[0].clamp(0.0, 1.0);
    let seam_width = uniforms.wet_seam_wrinkle_preset[1].clamp(0.0, 0.25);
    let wrinkle_amp = uniforms.wet_seam_wrinkle_preset[2].clamp(0.0, 1.0);
    let preset_id = uniforms.wet_seam_wrinkle_preset[3].round() as u32;

    // 1. Zero-VRAM procedural micro-weave modulation
    let base_rgb = [
        uniforms.base_albedo_porosity[0].clamp(0.0, 1.0),
        uniforms.base_albedo_porosity[1].clamp(0.0, 1.0),
        uniforms.base_albedo_porosity[2].clamp(0.0, 1.0),
    ];

    let (mut weave_albedo, mut bump_t, mut bump_b, sheen_mod) = match preset_id {
        1 => {
            // LinenCrossHatch
            let wx = 0.5 + 0.5 * (u * freq_u).sin();
            let wy = 0.5 + 0.5 * (v * freq_v).sin();
            let grain = 0.90 + 0.16 * (0.5 * (wx + wy));
            (
                [
                    (base_rgb[0] * grain).min(1.0),
                    (base_rgb[1] * grain).min(1.0),
                    (base_rgb[2] * grain).min(1.0),
                ],
                0.08 * (u * freq_u).cos(),
                0.08 * (v * freq_v).cos(),
                0.72 + 0.28 * (wx * wy),
            )
        }
        2 => {
            // DenimTwill
            let twill = 0.5 + 0.5 * ((u + v) * freq_u).sin();
            let weft = 0.5 + 0.5 * ((u - v) * freq_v).sin();
            let grain = 0.86 + 0.20 * (twill * 0.7 + weft * 0.3);
            let denim_indigo = [0.18, 0.28, 0.48];
            let mixed = mix3(base_rgb, denim_indigo, 0.42);
            (
                [
                    (mixed[0] * grain).min(1.0),
                    (mixed[1] * grain).min(1.0),
                    (mixed[2] * grain).min(1.0),
                ],
                0.10 * ((u + v) * freq_u).cos(),
                0.06 * ((u - v) * freq_v).cos(),
                0.55 + 0.25 * twill,
            )
        }
        3 => {
            // VelvetMicrofiber
            let pile = 0.5 + 0.5 * (u * freq_u + (v * freq_v * 0.5).sin()).sin();
            let core_gain = 0.80 + 0.16 * pile;
            (
                [
                    (base_rgb[0] * core_gain).min(1.0),
                    (base_rgb[1] * core_gain).min(1.0),
                    (base_rgb[2] * core_gain).min(1.0),
                ],
                0.05 * (u * freq_u).cos(),
                0.05 * (v * freq_v).cos(),
                1.0,
            )
        }
        4 => {
            // WoolFelt
            let f1 = (u * freq_u + (v * freq_v * 0.37).sin() * 2.0).sin();
            let f2 = (v * freq_v + (u * freq_u * 0.41).cos() * 2.0).cos();
            let curl = 0.5 + 0.25 * (f1 + f2);
            let grain = 0.88 + 0.18 * curl;
            (
                [
                    (base_rgb[0] * grain).min(1.0),
                    (base_rgb[1] * grain).min(1.0),
                    (base_rgb[2] * grain).min(1.0),
                ],
                0.11 * f1,
                0.11 * f2,
                0.68 + 0.22 * curl,
            )
        }
        _ => {
            // SilkSatin
            let micro = 0.97 + 0.03 * (u * freq_u).sin() * (v * freq_v).sin();
            (
                [
                    (base_rgb[0] * micro).min(1.0),
                    (base_rgb[1] * micro).min(1.0),
                    (base_rgb[2] * micro).min(1.0),
                ],
                0.025 * (u * freq_u).cos() * (v * freq_v).sin(),
                0.025 * (u * freq_u).sin() * (v * freq_v).cos(),
                0.92 + 0.08 * micro,
            )
        }
    };

    // 2. Strain-tensor micro-wrinkle normal perturbation
    let strain_mag = (strain.abs() * wrinkle_amp).clamp(0.0, 1.0);
    let wrinkle_phase = u * 92.0 + v * 34.0 + (v * 23.0).sin() * 1.6;
    let wrinkle_slope = wrinkle_phase.cos() * 0.32 * strain_mag;
    bump_t += wrinkle_slope;
    bump_b += (wrinkle_phase * 0.7).sin() * 0.18 * strain_mag;

    // 3. Seam topstitching trim
    let mut stitch_mask = 0.0_f32;
    if seam_width > 1e-5 && seam_dist < seam_width {
        let edge_band = 1.0 - smoothstep(seam_width * 0.35, seam_width, seam_dist);
        let dash = 0.5 + 0.5 * (seam_u * 140.0).sin();
        let dash_pulse = smoothstep(0.38, 0.68, dash);
        stitch_mask = (edge_band * dash_pulse).clamp(0.0, 1.0);
        let stitch_col = [
            uniforms.stitch_color_specular[0].clamp(0.0, 1.0),
            uniforms.stitch_color_specular[1].clamp(0.0, 1.0),
            uniforms.stitch_color_specular[2].clamp(0.0, 1.0),
        ];
        weave_albedo = mix3(weave_albedo, stitch_col, stitch_mask * 0.88);
        bump_t += stitch_mask * 0.14;
    }

    let n_perturbed = normalize3([
        n_geom[0] + t_ortho[0] * bump_t + b_ortho[0] * bump_b,
        n_geom[1] + t_ortho[1] * bump_t + b_ortho[1] * bump_b,
        n_geom[2] + t_ortho[2] * bump_t + b_ortho[2] * bump_b,
    ]);

    // 4. Porosity wetness darkening & roughness/sheen modulation
    let wet = apply_porosity_wetness(
        weave_albedo,
        uniforms.base_albedo_porosity[3],
        wetness,
        dry_rough,
        uniforms.stitch_color_specular[3],
    );

    // 5. Charlie sheen + Anisotropic GGX + Lambert diffuse with energy-conserving albedo scaling
    let ndv = dot3(n_perturbed, view_dir).clamp(1e-4, 1.0);
    let ndl = dot3(n_perturbed, light_dir).max(0.0);
    let half_vec = normalize3([
        view_dir[0] + light_dir[0],
        view_dir[1] + light_dir[1],
        view_dir[2] + light_dir[2],
    ]);
    let ndh = dot3(n_perturbed, half_vec).clamp(0.0, 1.0);
    let vdh = dot3(view_dir, half_vec).clamp(0.0, 1.0);

    let sheen_col = [
        uniforms.sheen_color_roughness[0].clamp(0.0, 1.0),
        uniforms.sheen_color_roughness[1].clamp(0.0, 1.0),
        uniforms.sheen_color_roughness[2].clamp(0.0, 1.0),
    ];
    let sheen_rough = uniforms.sheen_color_roughness[3].clamp(0.02, 1.0);

    let d_charlie = charlie_ndf(sheen_rough, ndh);
    let v_charlie = charlie_visibility(sheen_rough, ndv, ndl.max(1e-4));
    let sheen_scalar = (d_charlie * v_charlie * wet.sheen_scale * sheen_mod).min(2.5);

    let tdh = dot3(t_ortho, half_vec);
    let bdh = dot3(b_ortho, half_vec);
    let tdv = dot3(t_ortho, view_dir);
    let bdv = dot3(b_ortho, view_dir);
    let tdl = dot3(t_ortho, light_dir);
    let bdl = dot3(b_ortho, light_dir);

    let d_ggx = ggx_aniso_ndf(wet.specular_roughness, aniso, ndh, tdh, bdh);
    let v_ggx = ggx_aniso_visibility(wet.specular_roughness, aniso, ndv, ndl, tdv, bdv, tdl, bdl);
    let fresnel = wet.specular_f0 + (1.0 - wet.specular_f0) * (1.0 - vdh).powi(5);
    let spec_scalar = (fresnel * d_ggx * v_ggx).min(3.5);

    let albedo_scale = charlie_albedo_scaling(sheen_col, sheen_rough, ndv, ndl);
    let base_scale = albedo_scale * (1.0 - wet.specular_f0);

    let diff_r = wet.diffuse_albedo[0] / PI;
    let diff_g = wet.diffuse_albedo[1] / PI;
    let diff_b = wet.diffuse_albedo[2] / PI;

    let direct_r = (diff_r * base_scale + spec_scalar * albedo_scale + sheen_col[0] * sheen_scalar)
        * ndl
        * irradiance;
    let direct_g = (diff_g * base_scale + spec_scalar * albedo_scale + sheen_col[1] * sheen_scalar)
        * ndl
        * irradiance;
    let direct_b = (diff_b * base_scale + spec_scalar * albedo_scale + sheen_col[2] * sheen_scalar)
        * ndl
        * irradiance;

    let amb_r = wet.diffuse_albedo[0] * base_scale * ambient_fill;
    let amb_g = wet.diffuse_albedo[1] * base_scale * ambient_fill;
    let amb_b = wet.diffuse_albedo[2] * base_scale * ambient_fill;

    // Conservative directional-albedo bound in [0, 1]
    let e_sheen =
        charlie_directional_albedo(sheen_rough, ndv) * wet.sheen_scale * sheen_mod.min(1.0);
    let max_sheen_c = sheen_col[0].max(sheen_col[1]).max(sheen_col[2]);
    let max_diff_c = wet.diffuse_albedo[0]
        .max(wet.diffuse_albedo[1])
        .max(wet.diffuse_albedo[2]);
    let energy_bound =
        (max_diff_c * base_scale + wet.specular_f0 * albedo_scale + max_sheen_c * e_sheen)
            .clamp(0.0, 1.0);

    FabricEvalOutput {
        color_energy: [
            (direct_r + amb_r).clamp(0.0, 4.0),
            (direct_g + amb_g).clamp(0.0, 4.0),
            (direct_b + amb_b).clamp(0.0, 4.0),
            energy_bound,
        ],
        albedo_wet_sheen: [
            wet.diffuse_albedo[0],
            wet.diffuse_albedo[1],
            wet.diffuse_albedo[2],
            sheen_scalar,
        ],
        perturbed_normal_stitch: [n_perturbed[0], n_perturbed[1], n_perturbed[2], stitch_mask],
    }
}

// ============================================================================
// 4. Garment Layer Stencil Descriptor (Zero-Simulation Poke-Through Prevention)
// ============================================================================

/// Deterministic `wgpu::DepthStencilState` specification for layered garments.
///
/// Outermost garments are rendered first (`draw_order` ascending, highest `stencil_reference`
/// first) using `GreaterEqual` + `Replace` so inner garments never z-fight or poke through
/// outer layers without requiring expensive inter-garment cloth collision passes.
#[derive(Clone, Debug, PartialEq)]
pub struct GarmentStencilLayerSpec {
    /// Human-readable garment layer label (e.g., `"undershirt"`, `"shirt"`, `"coat"`).
    pub label: String,
    /// `0` = innermost garment, `N - 1` = outermost garment.
    pub layer_index: u32,
    /// Stencil reference value (`layer_index + 1`, clamped to `1..=255`).
    pub stencil_reference: u32,
    /// Ascending draw submission order (`base_order + (total_layers - stencil_reference)`),
    /// ensuring outermost garment renders first.
    pub draw_order: u32,
    /// Hardware `wgpu::DepthStencilState` for this garment layer pass.
    pub depth_stencil: wgpu::DepthStencilState,
}

impl GarmentStencilLayerSpec {
    /// Build deterministic [`GarmentStencilLayerSpec`] descriptors for garments ordered
    /// **innermost to outermost** (matching `three-drape/src/layers.ts`).
    #[must_use]
    pub fn build_stack(
        layer_names: &[&str],
        depth_stencil_format: wgpu::TextureFormat,
        base_draw_order: u32,
    ) -> Vec<Self> {
        let total = layer_names.len().min(255) as u32;
        let face = wgpu::StencilFaceState {
            compare: wgpu::CompareFunction::GreaterEqual,
            fail_op: wgpu::StencilOperation::Keep,
            depth_fail_op: wgpu::StencilOperation::Keep,
            pass_op: wgpu::StencilOperation::Replace,
        };
        let depth_stencil = wgpu::DepthStencilState {
            format: depth_stencil_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState {
                front: face,
                back: face,
                read_mask: 0xFF,
                write_mask: 0xFF,
            },
            bias: wgpu::DepthBiasState::default(),
        };

        layer_names
            .iter()
            .take(255)
            .enumerate()
            .map(|(idx, &name)| {
                let rank = (idx as u32) + 1;
                let draw_order = base_draw_order + (total - rank);
                Self {
                    label: name.to_string(),
                    layer_index: idx as u32,
                    stencil_reference: rank,
                    draw_order,
                    depth_stencil: depth_stencil.clone(),
                }
            })
            .collect()
    }

    /// Sort a slice of layer specs in render submission order (`draw_order` ascending,
    /// i.e., outermost garment first).
    pub fn sort_for_render(specs: &mut [Self]) {
        specs.sort_by_key(|s| (s.draw_order, std::cmp::Reverse(s.stencil_reference)));
    }
}

// ============================================================================
// 5. Canonical Pattern-UV Square Packer (OmniFabric-Inspired)
// ============================================================================

/// 2D garment sewing pattern panel in physical meters.
#[derive(Clone, Debug, PartialEq)]
pub struct PatternUvPanel {
    pub panel_id: u32,
    pub name: String,
    pub width_m: f32,
    pub height_m: f32,
    pub allow_rotate_90: bool,
}

/// Packed panel placement inside the canonical `[0, 1]^2` UV atlas.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedUvPanel {
    pub panel_id: u32,
    pub name: String,
    /// Outer UV bounds including seam-bleed dilation margin.
    pub uv_min: [f32; 2],
    /// Outer UV bounds including seam-bleed dilation margin.
    pub uv_max: [f32; 2],
    /// Inner usable panel UV bounds excluding seam-bleed margin.
    pub inner_uv_min: [f32; 2],
    /// Inner usable panel UV bounds excluding seam-bleed margin.
    pub inner_uv_max: [f32; 2],
    pub rotated_90: bool,
    /// Uniform UV units per physical meter (`inner_uv_w / phys_w == inner_uv_h / phys_h`).
    pub uv_per_meter: f32,
}

/// Complete `[0, 1]^2` pattern UV atlas packing result.
#[derive(Clone, Debug, PartialEq)]
pub struct PatternUvAtlasLayout {
    pub panels: Vec<PackedUvPanel>,
    pub atlas_resolution_px: u32,
    pub seam_bleed_px: f32,
    pub uniform_uv_per_meter: f32,
    pub utilization: f32,
}

/// Shelf-pack 2D garment pattern panels into the canonical `[0, 1]^2` UV square with
/// uniform texel density and guaranteed seam-bleed dilation margins.
#[must_use]
pub fn pack_pattern_uv_atlas(
    panels: &[PatternUvPanel],
    atlas_resolution_px: u32,
    seam_bleed_px: f32,
) -> PatternUvAtlasLayout {
    let res = atlas_resolution_px.max(64) as f32;
    let margin_uv = (seam_bleed_px.max(0.0) / res).min(0.04);

    if panels.is_empty() {
        return PatternUvAtlasLayout {
            panels: Vec::new(),
            atlas_resolution_px: atlas_resolution_px.max(64),
            seam_bleed_px: seam_bleed_px.max(0.0),
            uniform_uv_per_meter: 0.0,
            utilization: 0.0,
        };
    }

    let valid_panels: Vec<&PatternUvPanel> = panels
        .iter()
        .filter(|p| p.width_m > 1e-5 && p.height_m > 1e-5)
        .collect();

    if valid_panels.is_empty() {
        return PatternUvAtlasLayout {
            panels: Vec::new(),
            atlas_resolution_px: atlas_resolution_px.max(64),
            seam_bleed_px: seam_bleed_px.max(0.0),
            uniform_uv_per_meter: 0.0,
            utilization: 0.0,
        };
    }

    // Upper bound on uniform UV/m scale from total physical area and max panel dimension.
    let total_phys_area: f32 = valid_panels.iter().map(|p| p.width_m * p.height_m).sum();
    let max_dim_m: f32 = valid_panels
        .iter()
        .map(|p| p.width_m.max(p.height_m))
        .fold(1e-4_f32, f32::max);
    let max_span_uv = (1.0 - 2.0 * margin_uv).max(1e-4);
    let hi_bound = (1.0 / total_phys_area.sqrt()).min(max_span_uv / max_dim_m) * 1.1;

    let try_pack = |scale: f32| -> Option<Vec<PackedUvPanel>> {
        struct Item<'a> {
            src: &'a PatternUvPanel,
            outer_w: f32,
            outer_h: f32,
            rotated: bool,
        }

        let mut items: Vec<Item<'_>> = valid_panels
            .iter()
            .map(|&p| {
                let iw = p.width_m * scale;
                let ih = p.height_m * scale;
                let (w, h, rotated) = if p.allow_rotate_90 && ih > iw {
                    (ih, iw, true)
                } else {
                    (iw, ih, false)
                };
                Item {
                    src: p,
                    outer_w: w + 2.0 * margin_uv,
                    outer_h: h + 2.0 * margin_uv,
                    rotated,
                }
            })
            .collect();

        // Sort descending by outer height, then width, then panel_id for deterministic shelves.
        items.sort_by(|a, b| {
            b.outer_h
                .total_cmp(&a.outer_h)
                .then_with(|| b.outer_w.total_cmp(&a.outer_w))
                .then_with(|| a.src.panel_id.cmp(&b.src.panel_id))
        });

        let mut cursor_x = 0.0_f32;
        let mut cursor_y = 0.0_f32;
        let mut shelf_h = 0.0_f32;
        let mut out = Vec::with_capacity(items.len());

        for item in items {
            if item.outer_w > 1.0 + 1e-6 || item.outer_h > 1.0 + 1e-6 {
                return None;
            }
            if cursor_x + item.outer_w > 1.0 + 1e-6 {
                cursor_x = 0.0;
                cursor_y += shelf_h;
                shelf_h = 0.0;
            }
            if cursor_y + item.outer_h > 1.0 + 1e-6 {
                return None;
            }
            let x0 = cursor_x;
            let y0 = cursor_y;
            let x1 = (x0 + item.outer_w).min(1.0);
            let y1 = (y0 + item.outer_h).min(1.0);
            out.push(PackedUvPanel {
                panel_id: item.src.panel_id,
                name: item.src.name.clone(),
                uv_min: [x0, y0],
                uv_max: [x1, y1],
                inner_uv_min: [x0 + margin_uv, y0 + margin_uv],
                inner_uv_max: [
                    (x1 - margin_uv).max(x0 + margin_uv),
                    (y1 - margin_uv).max(y0 + margin_uv),
                ],
                rotated_90: item.rotated,
                uv_per_meter: scale,
            });
            cursor_x = x1;
            shelf_h = shelf_h.max(item.outer_h);
        }

        Some(out)
    };

    // Binary search largest uniform uv_per_meter scale that packs cleanly into [0, 1]^2.
    let mut lo = 0.0_f32;
    let mut hi = hi_bound;
    let mut best_scale = 0.0_f32;
    let mut best_panels = Vec::new();

    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if let Some(packed) = try_pack(mid) {
            best_scale = mid;
            best_panels = packed;
            lo = mid;
        } else {
            hi = mid;
        }
    }

    best_panels.sort_by_key(|p| p.panel_id);
    let used_area: f32 = best_panels
        .iter()
        .map(|p| (p.uv_max[0] - p.uv_min[0]) * (p.uv_max[1] - p.uv_min[1]))
        .sum();

    PatternUvAtlasLayout {
        panels: best_panels,
        atlas_resolution_px: atlas_resolution_px.max(64),
        seam_bleed_px: seam_bleed_px.max(0.0),
        uniform_uv_per_meter: best_scale,
        utilization: used_area.clamp(0.0, 1.0),
    }
}

// ============================================================================
// 6. Live FABRIC_OPTICS_WGSL Shader & wgpu 30 Compute Pipeline
// ============================================================================

/// Standalone WGSL compute shader matching [`eval_fabric_sample_cpu`] bit-for-bit.
pub const FABRIC_OPTICS_WGSL: &str = r#"
const PI: f32 = 3.14159265358979323846;

struct FabricMaterialUniforms {
    base_albedo_porosity: vec4<f32>,
    sheen_color_roughness: vec4<f32>,
    weave_freq_aniso: vec4<f32>,
    wet_seam_wrinkle_preset: vec4<f32>,
    stitch_color_specular: vec4<f32>,
};

struct FabricSurfaceSample {
    uv_strain_seam: vec4<f32>,
    normal_irradiance: vec4<f32>,
    tangent_sign: vec4<f32>,
    view_ambient: vec4<f32>,
    light_seam_u: vec4<f32>,
};

struct FabricEvalOutput {
    color_energy: vec4<f32>,
    albedo_wet_sheen: vec4<f32>,
    perturbed_normal_stitch: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_mat: FabricMaterialUniforms;
@group(0) @binding(1) var<storage, read> r_samples: array<FabricSurfaceSample>;
@group(0) @binding(2) var<storage, read_write> w_outputs: array<FabricEvalOutput>;

fn charlie_ndf(roughness: f32, ndh: f32) -> f32 {
    let alpha = clamp(roughness, 0.02, 1.0);
    let inv_r = 1.0 / alpha;
    let ndh_c = clamp(ndh, 0.0, 1.0);
    let sin_sq = max(1.0 - ndh_c * ndh_c, 0.0);
    let sin_theta = sqrt(sin_sq);
    return (2.0 + inv_r) * pow(sin_theta, inv_r) / (2.0 * PI);
}

fn charlie_l_curve(alpha: f32, x: f32) -> f32 {
    let w = (1.0 - alpha) * (1.0 - alpha);
    let a = 21.5473 + (25.3245 - 21.5473) * w;
    let b = 3.82987 + (3.32435 - 3.82987) * w;
    let c = 0.19823 + (0.16801 - 0.19823) * w;
    let d = -1.97760 + (-1.27393 - (-1.97760)) * w;
    let e = -4.32054 + (-4.85967 - (-4.32054)) * w;
    return a / (1.0 + b * pow(max(x, 1.0e-4), c)) + d * x + e;
}

fn charlie_lambda(roughness: f32, cos_theta: f32) -> f32 {
    let alpha = clamp(roughness, 0.02, 1.0);
    let x = clamp(cos_theta, 1.0e-4, 1.0);
    var exp_arg: f32;
    if (x < 0.5) {
        exp_arg = charlie_l_curve(alpha, x);
    } else {
        exp_arg = 2.0 * charlie_l_curve(alpha, 0.5) - charlie_l_curve(alpha, 1.0 - x);
    }
    return exp(clamp(exp_arg, -30.0, 24.0));
}

fn charlie_visibility(roughness: f32, ndv: f32, ndl: f32) -> f32 {
    let alpha = clamp(roughness, 0.02, 1.0);
    let v = clamp(ndv, 1.0e-4, 1.0);
    let l = clamp(ndl, 1.0e-4, 1.0);
    let lambda_v = charlie_lambda(alpha, v);
    let lambda_l_raw = charlie_lambda(alpha, l);
    let onem = 1.0 - l;
    let onem2 = onem * onem;
    let onem4 = onem2 * onem2;
    let soften = 1.0 + 2.0 * (onem4 * onem4);
    let lambda_l = min(pow(lambda_l_raw, soften), 1.0e12);
    let denom = max(4.0 * v * l * (1.0 + lambda_v + lambda_l), 1.0e-4);
    return min(1.0 / denom, 1.0 / (4.0 * v * l));
}

fn charlie_directional_albedo(roughness: f32, cos_theta: f32) -> f32 {
    let alpha = clamp(roughness, 0.02, 1.0);
    let mu = clamp(cos_theta, 0.0, 1.0);
    let grazing = pow(1.0 - mu, 1.5 + 1.2 * (1.0 - alpha));
    let base = 0.08 * alpha * (1.0 - 0.35 * mu);
    return clamp(grazing / (1.0 + 0.65 * alpha) + base, 0.0, 0.98);
}

fn charlie_albedo_scaling(sheen_color: vec3<f32>, sheen_roughness: f32, ndv: f32, ndl: f32) -> f32 {
    let max_sheen = clamp(max(sheen_color.r, max(sheen_color.g, sheen_color.b)), 0.0, 1.0);
    let e_v = charlie_directional_albedo(sheen_roughness, ndv);
    let e_l = charlie_directional_albedo(sheen_roughness, ndl);
    return clamp(1.0 - max_sheen * max(e_v, e_l), 0.0, 1.0);
}

fn ggx_aniso_ndf(roughness: f32, anisotropy: f32, ndh: f32, tdh: f32, bdh: f32) -> f32 {
    let r = clamp(roughness, 0.04, 1.0);
    let r2 = r * r;
    let aniso = clamp(anisotropy, -0.95, 0.95);
    let ax = max(r2 * (1.0 + aniso), 0.002);
    let ay = max(r2 * (1.0 - aniso), 0.002);
    let t = tdh / ax;
    let b = bdh / ay;
    let d = t * t + b * b + ndh * ndh;
    return 1.0 / max(PI * ax * ay * d * d, 1.0e-6);
}

fn ggx_aniso_visibility(
    roughness: f32,
    anisotropy: f32,
    ndv: f32,
    ndl: f32,
    tdv: f32,
    bdv: f32,
    tdl: f32,
    bdl: f32,
) -> f32 {
    let r = clamp(roughness, 0.04, 1.0);
    let r2 = r * r;
    let aniso = clamp(anisotropy, -0.95, 0.95);
    let ax = max(r2 * (1.0 + aniso), 0.002);
    let ay = max(r2 * (1.0 - aniso), 0.002);
    let nv = clamp(ndv, 1.0e-4, 1.0);
    let nl = clamp(ndl, 1.0e-4, 1.0);
    let lambda_v = nl * sqrt(ax * ax * tdv * tdv + ay * ay * bdv * bdv + nv * nv);
    let lambda_l = nv * sqrt(ax * ax * tdl * tdl + ay * ay * bdl * bdl + nl * nl);
    return 0.5 / max(lambda_v + lambda_l, 1.0e-5);
}

fn safe_norm(v: vec3<f32>) -> vec3<f32> {
    let len = max(sqrt(dot(v, v)), 1.0e-6);
    return v / len;
}

fn eval_fabric_sample(sample: FabricSurfaceSample) -> FabricEvalOutput {
    let u = sample.uv_strain_seam.x;
    let v = sample.uv_strain_seam.y;
    let strain = sample.uv_strain_seam.z;
    let seam_dist = abs(sample.uv_strain_seam.w);

    let n_geom = safe_norm(sample.normal_irradiance.xyz);
    let irradiance = max(sample.normal_irradiance.w, 0.0);

    let t_raw = sample.tangent_sign.xyz;
    let b_sign = select(1.0, -1.0, sample.tangent_sign.w < 0.0);
    let t_ortho = safe_norm(t_raw - n_geom * dot(t_raw, n_geom));
    let b_ortho = cross(n_geom, t_ortho) * b_sign;

    let view_dir = safe_norm(sample.view_ambient.xyz);
    let ambient_fill = clamp(sample.view_ambient.w, 0.0, 1.0);
    let light_dir = safe_norm(sample.light_seam_u.xyz);
    let seam_u = sample.light_seam_u.w;

    let freq_u = max(u_mat.weave_freq_aniso.x, 1.0);
    let freq_v = max(u_mat.weave_freq_aniso.y, 1.0);
    let aniso = clamp(u_mat.weave_freq_aniso.z, -0.95, 0.95);
    let dry_rough = clamp(u_mat.weave_freq_aniso.w, 0.04, 1.0);

    let wetness = clamp(u_mat.wet_seam_wrinkle_preset.x, 0.0, 1.0);
    let seam_width = clamp(u_mat.wet_seam_wrinkle_preset.y, 0.0, 0.25);
    let wrinkle_amp = clamp(u_mat.wet_seam_wrinkle_preset.z, 0.0, 1.0);
    let preset_id = u32(round(u_mat.wet_seam_wrinkle_preset.w));

    var weave_albedo = clamp(u_mat.base_albedo_porosity.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    var bump_t: f32 = 0.0;
    var bump_b: f32 = 0.0;
    var sheen_mod: f32 = 1.0;

    if (preset_id == 1u) {
        let wx = 0.5 + 0.5 * sin(u * freq_u);
        let wy = 0.5 + 0.5 * sin(v * freq_v);
        let grain = 0.90 + 0.16 * (0.5 * (wx + wy));
        weave_albedo = min(weave_albedo * grain, vec3<f32>(1.0));
        bump_t = 0.08 * cos(u * freq_u);
        bump_b = 0.08 * cos(v * freq_v);
        sheen_mod = 0.72 + 0.28 * (wx * wy);
    } else if (preset_id == 2u) {
        let twill = 0.5 + 0.5 * sin((u + v) * freq_u);
        let weft = 0.5 + 0.5 * sin((u - v) * freq_v);
        let grain = 0.86 + 0.20 * (twill * 0.7 + weft * 0.3);
        let denim_indigo = vec3<f32>(0.18, 0.28, 0.48);
        let mixed = mix(weave_albedo, denim_indigo, 0.42);
        weave_albedo = min(mixed * grain, vec3<f32>(1.0));
        bump_t = 0.10 * cos((u + v) * freq_u);
        bump_b = 0.06 * cos((u - v) * freq_v);
        sheen_mod = 0.55 + 0.25 * twill;
    } else if (preset_id == 3u) {
        let pile = 0.5 + 0.5 * sin(u * freq_u + sin(v * freq_v * 0.5));
        let core_gain = 0.80 + 0.16 * pile;
        weave_albedo = min(weave_albedo * core_gain, vec3<f32>(1.0));
        bump_t = 0.05 * cos(u * freq_u);
        bump_b = 0.05 * cos(v * freq_v);
        sheen_mod = 1.0;
    } else if (preset_id == 4u) {
        let f1 = sin(u * freq_u + sin(v * freq_v * 0.37) * 2.0);
        let f2 = cos(v * freq_v + cos(u * freq_u * 0.41) * 2.0);
        let curl = 0.5 + 0.25 * (f1 + f2);
        let grain = 0.88 + 0.18 * curl;
        weave_albedo = min(weave_albedo * grain, vec3<f32>(1.0));
        bump_t = 0.11 * f1;
        bump_b = 0.11 * f2;
        sheen_mod = 0.68 + 0.22 * curl;
    } else {
        let micro = 0.97 + 0.03 * sin(u * freq_u) * sin(v * freq_v);
        weave_albedo = min(weave_albedo * micro, vec3<f32>(1.0));
        bump_t = 0.025 * cos(u * freq_u) * sin(v * freq_v);
        bump_b = 0.025 * sin(u * freq_u) * cos(v * freq_v);
        sheen_mod = 0.92 + 0.08 * micro;
    }

    let strain_mag = clamp(abs(strain) * wrinkle_amp, 0.0, 1.0);
    let wrinkle_phase = u * 92.0 + v * 34.0 + sin(v * 23.0) * 1.6;
    bump_t += cos(wrinkle_phase) * 0.32 * strain_mag;
    bump_b += sin(wrinkle_phase * 0.7) * 0.18 * strain_mag;

    var stitch_mask: f32 = 0.0;
    if (seam_width > 1.0e-5 && seam_dist < seam_width) {
        let edge_band = 1.0 - smoothstep(seam_width * 0.35, seam_width, seam_dist);
        let dash = 0.5 + 0.5 * sin(seam_u * 140.0);
        let dash_pulse = smoothstep(0.38, 0.68, dash);
        stitch_mask = clamp(edge_band * dash_pulse, 0.0, 1.0);
        let stitch_col = clamp(u_mat.stitch_color_specular.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
        weave_albedo = mix(weave_albedo, stitch_col, stitch_mask * 0.88);
        bump_t += stitch_mask * 0.14;
    }

    let n_perturbed = safe_norm(n_geom + t_ortho * bump_t + b_ortho * bump_b);

    let porosity = clamp(u_mat.base_albedo_porosity.w, 0.0, 1.0);
    let sat = clamp(wetness * (0.35 + 0.65 * porosity), 0.0, 1.0);
    let darken_exp = 1.0 + 1.35 * sat;
    let darken_gain = 1.0 - 0.52 * sat;
    let wet_diffuse = pow(clamp(weave_albedo, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(darken_exp)) * darken_gain;
    let sheen_scale = clamp(1.0 - 0.85 * sat, 0.05, 1.0);
    let wet_rough = clamp(dry_rough + (0.08 - dry_rough) * (sat * 0.82), 0.04, 1.0);
    let dry_f0 = u_mat.stitch_color_specular.w;
    let wet_f0 = clamp(dry_f0 + (0.055 - dry_f0) * (sat * 0.50), 0.01, 0.12);

    let ndv = clamp(dot(n_perturbed, view_dir), 1.0e-4, 1.0);
    let ndl = max(dot(n_perturbed, light_dir), 0.0);
    let half_vec = safe_norm(view_dir + light_dir);
    let ndh = clamp(dot(n_perturbed, half_vec), 0.0, 1.0);
    let vdh = clamp(dot(view_dir, half_vec), 0.0, 1.0);

    let sheen_col = clamp(u_mat.sheen_color_roughness.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    let sheen_rough = clamp(u_mat.sheen_color_roughness.w, 0.02, 1.0);

    let d_charlie = charlie_ndf(sheen_rough, ndh);
    let v_charlie = charlie_visibility(sheen_rough, ndv, max(ndl, 1.0e-4));
    let sheen_scalar = min(d_charlie * v_charlie * sheen_scale * sheen_mod, 2.5);

    let tdh = dot(t_ortho, half_vec);
    let bdh = dot(b_ortho, half_vec);
    let tdv = dot(t_ortho, view_dir);
    let bdv = dot(b_ortho, view_dir);
    let tdl = dot(t_ortho, light_dir);
    let bdl = dot(b_ortho, light_dir);

    let d_ggx = ggx_aniso_ndf(wet_rough, aniso, ndh, tdh, bdh);
    let v_ggx = ggx_aniso_visibility(wet_rough, aniso, ndv, ndl, tdv, bdv, tdl, bdl);
    let omv = 1.0 - vdh;
    let omv2 = omv * omv;
    let fresnel = wet_f0 + (1.0 - wet_f0) * (omv2 * omv2 * omv);
    let spec_scalar = min(fresnel * d_ggx * v_ggx, 3.5);

    let albedo_scale = charlie_albedo_scaling(sheen_col, sheen_rough, ndv, ndl);
    let base_scale = albedo_scale * (1.0 - wet_f0);

    let diff_rgb = wet_diffuse / PI;
    let direct_rgb = (diff_rgb * base_scale + vec3<f32>(spec_scalar * albedo_scale) + sheen_col * sheen_scalar) * (ndl * irradiance);
    let amb_rgb = wet_diffuse * (base_scale * ambient_fill);

    let e_sheen = charlie_directional_albedo(sheen_rough, ndv) * sheen_scale * min(sheen_mod, 1.0);
    let max_sheen_c = max(sheen_col.r, max(sheen_col.g, sheen_col.b));
    let max_diff_c = max(wet_diffuse.r, max(wet_diffuse.g, wet_diffuse.b));
    let energy_bound = clamp(
        max_diff_c * base_scale + wet_f0 * albedo_scale + max_sheen_c * e_sheen,
        0.0,
        1.0
    );

    var out: FabricEvalOutput;
    out.color_energy = vec4<f32>(clamp(direct_rgb + amb_rgb, vec3<f32>(0.0), vec3<f32>(4.0)), energy_bound);
    out.albedo_wet_sheen = vec4<f32>(wet_diffuse, sheen_scalar);
    out.perturbed_normal_stitch = vec4<f32>(n_perturbed, stitch_mask);
    return out;
}

@compute @workgroup_size(64, 1, 1)
fn cs_eval_fabric_optics(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&r_samples)) {
        return;
    }
    w_outputs[idx] = eval_fabric_sample(r_samples[idx]);
}
"#;

/// Compiled `wgpu 30` compute pipeline evaluating [`FABRIC_OPTICS_WGSL`] on hardware GPU.
#[derive(Debug)]
pub struct FabricOpticsGpuPipeline {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl FabricOpticsGpuPipeline {
    /// Compile [`FABRIC_OPTICS_WGSL`] into a `wgpu 30` compute pipeline on `device`.
    pub fn new(device: &wgpu::Device) -> Result<Self, RenderHardwareError> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fabric_optics_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FABRIC_OPTICS_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fabric_optics_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fabric_optics_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fabric_optics_cs_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_eval_fabric_optics"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(RenderHardwareError::ShaderCompilation(format!("{err}")));
        }

        Ok(Self {
            bind_group_layout,
            pipeline,
        })
    }

    /// Compile the pipeline from [`WgpuRenderDevice`] if a hardware/software `wgpu::Device` is active.
    pub fn from_render_device(
        render_device: &WgpuRenderDevice,
    ) -> Result<Option<Self>, RenderHardwareError> {
        match render_device.device() {
            Some(device) => Ok(Some(Self::new(device)?)),
            None => Ok(None),
        }
    }

    /// Evaluate a batch of [`FabricSurfaceSample`] values on the GPU and read back results.
    pub fn evaluate_samples(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &FabricMaterialUniforms,
        samples: &[FabricSurfaceSample],
    ) -> Result<Vec<FabricEvalOutput>, RenderHardwareError> {
        if samples.is_empty() {
            return Ok(Vec::new());
        }

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fabric_optics_uniforms"),
            contents: bytemuck::bytes_of(uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let sample_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fabric_optics_samples"),
            contents: bytemuck::cast_slice(samples),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let out_byte_len = std::mem::size_of_val(samples)
            / std::mem::size_of::<FabricSurfaceSample>()
            * std::mem::size_of::<FabricEvalOutput>();

        let output_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fabric_optics_outputs"),
            size: out_byte_len as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fabric_optics_readback"),
            size: out_byte_len as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fabric_optics_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sample_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fabric_optics_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fabric_optics_compute_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let groups = (samples.len() as u32).div_ceil(FABRIC_OPTICS_WORKGROUP_SIZE);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output_buf, 0, &readback_buf, 0, out_byte_len as u64);
        queue.submit(Some(encoder.finish()));

        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv().map_err(|e| {
            RenderHardwareError::Execution(format!("Readback channel closed: {e}"))
        })??;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| RenderHardwareError::Execution(format!("Map range error: {e}")))?;
        let results: Vec<FabricEvalOutput> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        readback_buf.unmap();
        Ok(results)
    }
}

// ============================================================================
// 7. Unit & Live Hardware GPU Parity Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn build_test_grid_samples() -> Vec<FabricSurfaceSample> {
        let mut samples = Vec::new();
        for iy in 0..4 {
            for ix in 0..4 {
                let u = (ix as f32 + 0.5) / 4.0;
                let v = (iy as f32 + 0.5) / 4.0;
                let cos_v = 0.18 + 0.22 * (ix as f32);
                let sin_v = (1.0 - cos_v * cos_v).sqrt();
                let strain = ((ix as f32) - 1.5) * 0.25;
                let seam_dist = if iy == 0 { 0.004 } else { 0.25 };
                samples.push(FabricSurfaceSample {
                    uv_strain_seam: [u, v, strain, seam_dist],
                    normal_irradiance: [0.0, 1.0, 0.0, 1.0],
                    tangent_sign: [1.0, 0.0, 0.0, 1.0],
                    view_ambient: [sin_v, cos_v, 0.0, 0.15],
                    light_seam_u: [0.35, 0.85, 0.39, u],
                });
            }
        }
        samples
    }

    #[test]
    fn gpu_vs_cpu_parity_and_energy_conservation_across_presets() {
        let render_device = WgpuRenderDevice::new_or_fallback();
        let gpu_pipeline = FabricOpticsGpuPipeline::from_render_device(&render_device)
            .expect("FABRIC_OPTICS_WGSL must compile without validation errors");

        let samples = build_test_grid_samples();
        let configs = [
            FabricMaterialUniforms::from_preset(FabricWeavePreset::SilkSatin),
            FabricMaterialUniforms::from_preset(FabricWeavePreset::LinenCrossHatch),
            FabricMaterialUniforms::from_preset(FabricWeavePreset::DenimTwill),
            FabricMaterialUniforms::from_preset(FabricWeavePreset::VelvetMicrofiber),
            FabricMaterialUniforms::from_preset(FabricWeavePreset::WoolFelt),
            FabricMaterialUniforms::from_preset(FabricWeavePreset::LinenCrossHatch)
                .with_wetness(0.85),
        ];

        for uniforms in &configs {
            let cpu_out: Vec<FabricEvalOutput> = samples
                .iter()
                .map(|s| eval_fabric_sample_cpu(uniforms, s))
                .collect();

            for out in &cpu_out {
                assert!(
                    out.color_energy[3] <= 1.0 + 1e-6,
                    "directional albedo energy bound violated: {}",
                    out.color_energy[3]
                );
                assert!(out.color_energy[3] >= 0.0);
                for ch in 0..3 {
                    assert!(out.color_energy[ch].is_finite());
                    assert!(out.albedo_wet_sheen[ch].is_finite());
                }
            }

            if let (Some(pipe), Some(dev), Some(q)) = (
                gpu_pipeline.as_ref(),
                render_device.device(),
                render_device.queue(),
            ) {
                let gpu_out = pipe
                    .evaluate_samples(dev, q, uniforms, &samples)
                    .expect("GPU compute pass must succeed");
                assert_eq!(gpu_out.len(), cpu_out.len());
                for (idx, (c, g)) in cpu_out.iter().zip(gpu_out.iter()).enumerate() {
                    let fields_c = [
                        c.color_energy[0],
                        c.color_energy[1],
                        c.color_energy[2],
                        c.color_energy[3],
                        c.albedo_wet_sheen[0],
                        c.albedo_wet_sheen[1],
                        c.albedo_wet_sheen[2],
                        c.albedo_wet_sheen[3],
                        c.perturbed_normal_stitch[0],
                        c.perturbed_normal_stitch[1],
                        c.perturbed_normal_stitch[2],
                        c.perturbed_normal_stitch[3],
                    ];
                    let fields_g = [
                        g.color_energy[0],
                        g.color_energy[1],
                        g.color_energy[2],
                        g.color_energy[3],
                        g.albedo_wet_sheen[0],
                        g.albedo_wet_sheen[1],
                        g.albedo_wet_sheen[2],
                        g.albedo_wet_sheen[3],
                        g.perturbed_normal_stitch[0],
                        g.perturbed_normal_stitch[1],
                        g.perturbed_normal_stitch[2],
                        g.perturbed_normal_stitch[3],
                    ];
                    for (fi, (cv, gv)) in fields_c.iter().zip(fields_g.iter()).enumerate() {
                        let diff = (cv - gv).abs();
                        assert!(
                            diff < 1e-4,
                            "CPU-vs-GPU parity mismatch at sample {idx} field {fi}: cpu={cv} gpu={gv} diff={diff}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn charlie_brdf_hemispherical_energy_conservation() {
        // Fibonacci hemisphere quadrature across presets and view angles
        const N_DIRS: usize = 256;
        let golden_angle = PI * (3.0 - 5.0_f32.sqrt());
        for preset in FabricWeavePreset::ALL {
            let u = FabricMaterialUniforms::from_preset(preset);
            for &ndv in &[0.15_f32, 0.45, 0.75, 0.98] {
                let sin_v = (1.0 - ndv * ndv).sqrt();
                let mut sum_rgb = [0.0_f32; 3];
                let d_omega = (2.0 * PI) / (N_DIRS as f32);
                for i in 0..N_DIRS {
                    let y = (i as f32 + 0.5) / (N_DIRS as f32); // cos(theta_l) in (0, 1)
                    let r = (1.0 - y * y).sqrt();
                    let phi = golden_angle * (i as f32);
                    let lx = r * phi.cos();
                    let lz = r * phi.sin();
                    let sample = FabricSurfaceSample {
                        uv_strain_seam: [0.37, 0.61, 0.0, 0.5],
                        normal_irradiance: [0.0, 1.0, 0.0, 1.0],
                        tangent_sign: [1.0, 0.0, 0.0, 1.0],
                        view_ambient: [sin_v, ndv, 0.0, 0.0],
                        light_seam_u: [lx, y, lz, 0.0],
                    };
                    let out = eval_fabric_sample_cpu(&u, &sample);
                    sum_rgb[0] += out.color_energy[0] * d_omega;
                    sum_rgb[1] += out.color_energy[1] * d_omega;
                    sum_rgb[2] += out.color_energy[2] * d_omega;
                }
                for (ch, &val) in sum_rgb.iter().enumerate() {
                    assert!(
                        val <= 1.0 + 1e-3,
                        "preset {preset:?} ndv={ndv} ch={ch} hemispherical reflectance {val} > 1.0"
                    );
                }
            }
        }
    }

    #[test]
    fn wetness_porosity_darkens_albedo_and_flattens_sheen_monotonically() {
        let dry = [0.72_f32, 0.66, 0.56];
        let wetness_steps = [0.0_f32, 0.25, 0.5, 0.75, 1.0];
        let mut prev_luma = f32::MAX;
        let mut prev_sheen = f32::MAX;

        for &w in &wetness_steps {
            let mod_res = apply_porosity_wetness(dry, 0.80, w, 0.70, 0.04);
            let luma = 0.2126 * mod_res.diffuse_albedo[0]
                + 0.7152 * mod_res.diffuse_albedo[1]
                + 0.0722 * mod_res.diffuse_albedo[2];
            assert!(
                luma < prev_luma,
                "wetness={w} diffuse luma {luma} did not strictly decrease from {prev_luma}"
            );
            assert!(
                mod_res.sheen_scale <= prev_sheen,
                "wetness={w} sheen_scale {} did not decrease from {prev_sheen}",
                mod_res.sheen_scale
            );
            prev_luma = luma;
            prev_sheen = mod_res.sheen_scale;
        }
    }

    #[test]
    fn garment_stencil_orders_outermost_first_with_greater_equal_replace() {
        let mut layers = GarmentStencilLayerSpec::build_stack(
            &["undershirt", "shirt", "coat"],
            wgpu::TextureFormat::Depth24PlusStencil8,
            10,
        );
        GarmentStencilLayerSpec::sort_for_render(&mut layers);

        assert_eq!(layers.len(), 3);
        assert_eq!(layers[0].label, "coat");
        assert_eq!(layers[0].stencil_reference, 3);
        assert_eq!(layers[0].draw_order, 10);

        assert_eq!(layers[1].label, "shirt");
        assert_eq!(layers[1].stencil_reference, 2);
        assert_eq!(layers[1].draw_order, 11);

        assert_eq!(layers[2].label, "undershirt");
        assert_eq!(layers[2].stencil_reference, 1);
        assert_eq!(layers[2].draw_order, 12);

        for layer in &layers {
            assert_eq!(
                layer.depth_stencil.stencil.front.compare,
                wgpu::CompareFunction::GreaterEqual
            );
            assert_eq!(
                layer.depth_stencil.stencil.front.pass_op,
                wgpu::StencilOperation::Replace
            );
            assert_eq!(
                layer.depth_stencil.stencil.front.fail_op,
                wgpu::StencilOperation::Keep
            );
        }
    }

    #[test]
    fn pattern_uv_packer_guarantees_non_overlap_bounds_margin_and_uniform_density() {
        let panels = vec![
            PatternUvPanel {
                panel_id: 1,
                name: "FrontBodice".into(),
                width_m: 0.45,
                height_m: 0.62,
                allow_rotate_90: true,
            },
            PatternUvPanel {
                panel_id: 2,
                name: "BackBodice".into(),
                width_m: 0.46,
                height_m: 0.64,
                allow_rotate_90: true,
            },
            PatternUvPanel {
                panel_id: 3,
                name: "LeftSleeve".into(),
                width_m: 0.34,
                height_m: 0.58,
                allow_rotate_90: true,
            },
            PatternUvPanel {
                panel_id: 4,
                name: "RightSleeve".into(),
                width_m: 0.34,
                height_m: 0.58,
                allow_rotate_90: true,
            },
            PatternUvPanel {
                panel_id: 5,
                name: "Collar".into(),
                width_m: 0.42,
                height_m: 0.11,
                allow_rotate_90: true,
            },
        ];

        let layout = pack_pattern_uv_atlas(&panels, 2048, 8.0);
        assert_eq!(layout.panels.len(), panels.len());
        assert!(layout.uniform_uv_per_meter > 0.5);
        assert!(layout.utilization > 0.4);

        let expected_margin = 8.0 / 2048.0;
        for (i, a) in layout.panels.iter().enumerate() {
            assert!(a.uv_min[0] >= 0.0 && a.uv_min[1] >= 0.0);
            assert!(a.uv_max[0] <= 1.0 + 1e-6 && a.uv_max[1] <= 1.0 + 1e-6);
            assert!((a.inner_uv_min[0] - a.uv_min[0] - expected_margin).abs() < 1e-5);
            assert!((a.uv_per_meter - layout.uniform_uv_per_meter).abs() < 1e-6);

            let src = panels.iter().find(|p| p.panel_id == a.panel_id).unwrap();
            let inner_w = a.inner_uv_max[0] - a.inner_uv_min[0];
            let inner_h = a.inner_uv_max[1] - a.inner_uv_min[1];
            let (exp_w, exp_h) = if a.rotated_90 {
                (
                    src.height_m * layout.uniform_uv_per_meter,
                    src.width_m * layout.uniform_uv_per_meter,
                )
            } else {
                (
                    src.width_m * layout.uniform_uv_per_meter,
                    src.height_m * layout.uniform_uv_per_meter,
                )
            };
            assert!((inner_w - exp_w).abs() < 1e-5);
            assert!((inner_h - exp_h).abs() < 1e-5);

            for b in &layout.panels[(i + 1)..] {
                let overlap_x =
                    a.uv_min[0] < b.uv_max[0] - 1e-6 && b.uv_min[0] < a.uv_max[0] - 1e-6;
                let overlap_y =
                    a.uv_min[1] < b.uv_max[1] - 1e-6 && b.uv_min[1] < a.uv_max[1] - 1e-6;
                assert!(
                    !(overlap_x && overlap_y),
                    "UV panels {} and {} overlap: {:?} vs {:?}",
                    a.name,
                    b.name,
                    (a.uv_min, a.uv_max),
                    (b.uv_min, b.uv_max)
                );
            }
        }
    }
}
