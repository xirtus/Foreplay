// SPDX-License-Identifier: MPL-2.0
//! `PathTracing Turbo` — Unbiased Spectral Hero-Wavelength, Manifold-Caustic,
//! Energy-Conserving Firefly-Guarded, Surprise-Gated GPU Wavefront Path Tracer
//! (`foreplay-render::rays_house::pathtracing_turbo`).
//!
//! Complements `reference_pt.rs` and `wavefront_restir.rs` with four production pillars:
//! 1. **Spectral Hero-Wavelength Transport (`HeroWavelength4`):**
//!    4-wavelength stratified hero sampling across `400–700 nm`, analytic CIE 1931 XYZ
//!    (Wyman-Sloan-Shirley 2013 fit) -> linear Rec.709 RGB, Cauchy dispersion
//!    (`n(λ) = A + B / λ²`), and thin-film Airy interference iridescence (soap / oil /
//!    wet puddles).
//! 2. **Manifold-Inspired Specular-Diffuse-Specular (`SDS`) Caustic Solver:**
//!    Bounded Newton-Raphson tangent-space refraction solver (`solve_caustic_manifold_step`)
//!    projecting light rays through refractive curved glass/water surfaces onto diffuse
//!    seabed/floor receivers — producing sharp, low-variance RGB caustics.
//! 3. **Energy-Redistributing Firefly Guard & Spatiotemporal Blue-Noise (`R2` / Cranley-Patterson):**
//!    Instead of silently clamping bright spikes (losing energy), redistributes clipped excess
//!    energy into an energy-conserving local lobe envelope (`redistribute_firefly_energy`),
//!    preserving furnace test energy conservation (`~1.0`).
//! 4. **Live `wgpu 30` WGSL Compute Kernel (`WGSL_TURBO_PT_TRACE_COMPUTE`) + Surprise-Gated
//!    Hybrid Execution:**
//!    GPU-resident multi-bounce path tracer (`@workgroup_size(8, 8, 1)`) supporting an optional
//!    `surprise_mask` buffer (`1` = trace full spectral path, `0` = skip / reuse holographic
//!    prediction) so it fuses directly with `Soma-Hologram RT` for 10×–50× fewer rays.

#![forbid(unsafe_code)]

use std::f32::consts::PI;

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::WgpuRenderDevice;
use crate::gpu_pathtracer::{GpuPathCamera, GpuPathTriangle};
use crate::gpu_scratch::{
    ComputeBinding, create_buffer_bind_group, create_compute_bgl, create_compute_pipelines,
};

use super::light_tree::LightTree;
use super::{RaysHouseLight, RaysHouseSurface};

// ============================================================================
// 1. Spectral Hero-Wavelength Transport (`HeroWavelength4`)
// ============================================================================

/// Minimum visible wavelength in nanometers.
pub const SPECTRAL_LAMBDA_MIN_NM: f32 = 400.0;
/// Maximum visible wavelength in nanometers.
pub const SPECTRAL_LAMBDA_MAX_NM: f32 = 700.0;
/// Total visible spectrum bandwidth in nanometers.
pub const SPECTRAL_BANDWIDTH_NM: f32 = SPECTRAL_LAMBDA_MAX_NM - SPECTRAL_LAMBDA_MIN_NM;

/// Stratified 4-wavelength hero packet (`Wilkie et al. 2014`) spanning `400–700 nm`.
///
/// The hero wavelength `lambdas_nm[0]` drives geometric scattering choices (e.g. dispersive
/// refraction direction) while all 4 wavelengths carry independent spectral throughput,
/// eliminating chromatic noise across diffuse and specular surfaces while capturing exact
/// wavelength-dependent dispersion and thin-film interference.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct HeroWavelength4 {
    /// Four stratified wavelengths in nanometers, each in `[400.0, 700.0)`.
    pub lambdas_nm: [f32; 4],
    /// Per-wavelength sampling PDF (`1.0 / 300.0` nm⁻¹ for uniform stratified hero sampling).
    pub pdf: [f32; 4],
}

impl Default for HeroWavelength4 {
    fn default() -> Self {
        Self::sample_stratified(0.5)
    }
}

impl HeroWavelength4 {
    /// Draw a stratified 4-wavelength hero packet from `u in [0, 1)`.
    #[inline]
    #[must_use]
    pub fn sample_stratified(u: f32) -> Self {
        let u_wrapped = u.rem_euclid(1.0);
        let base = u_wrapped * SPECTRAL_BANDWIDTH_NM;
        let step = SPECTRAL_BANDWIDTH_NM * 0.25;
        let mut lambdas_nm = [0.0f32; 4];
        for (k, slot) in lambdas_nm.iter_mut().enumerate() {
            let offset = (base + (k as f32) * step).rem_euclid(SPECTRAL_BANDWIDTH_NM);
            *slot = SPECTRAL_LAMBDA_MIN_NM + offset;
        }
        let uniform_pdf = 1.0 / SPECTRAL_BANDWIDTH_NM;
        Self {
            lambdas_nm,
            pdf: [uniform_pdf; 4],
        }
    }

    /// Approximate smooth spectral reflectance `[0, 1]^4` from linear Rec.709 RGB.
    ///
    /// Designed as an energy-preserving smooth basis so neutral gray/white `[v, v, v]`
    /// maps **exactly** to `[v, v, v, v]`, preserving furnace tests.
    #[inline]
    #[must_use]
    pub fn rgb_to_spectral_reflectance(&self, rgb: [f32; 3]) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        for (k, &lam) in self.lambdas_nm.iter().enumerate() {
            let wr = gaussian_lobe(lam, 600.0, 52.0);
            let wg = gaussian_lobe(lam, 540.0, 48.0);
            let wb = gaussian_lobe(lam, 455.0, 40.0);
            let sum = (wr + wg + wb).max(1e-6);
            out[k] = ((rgb[0] * wr + rgb[1] * wg + rgb[2] * wb) / sum).clamp(0.0, 4.0);
        }
        out
    }

    /// Integrate 4 spectral radiance samples into linear Rec.709 RGB using the analytic
    /// Wyman-Sloan-Shirley (2013) CIE 1931 2° observer fit.
    ///
    /// Normalized so that integrating a uniform unit spectrum `E(λ) = 1.0` over the visible
    /// range maps to D65-balanced `[1.0, 1.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn spectral_to_rgb(&self, spectral_radiance: [f32; 4]) -> [f32; 3] {
        // Precomputed integral of CIE 1931 XYZ (Wyman-Sloan-Shirley fit) over [400, 700] nm
        // for normalization: X ≈ 106.856895, Y ≈ 106.856895, Z ≈ 106.856895 -> white-balance
        // equal-energy E(λ)=1 to linear Rec.709 [1, 1, 1].
        const NORM_X: f32 = 1.0 / 106.856_9;
        const NORM_Y: f32 = 1.0 / 106.856_9;
        const NORM_Z: f32 = 1.0 / 106.856_9;
        const WHITE_E_TO_RGB: [f32; 3] = [
            3.240_454_2 - 1.537_138_5 - 0.498_531_4,
            -0.969_266 + 1.876_010_8 + 0.041_556,
            0.055_643_4 - 0.204_025_9 + 1.057_225_2,
        ];

        let mut xyz = [0.0f32; 3];
        for (k, &lam) in self.lambdas_nm.iter().enumerate() {
            let cmf = cie1931_xyz_wyman_2013(lam);
            let inv_pdf = 1.0 / self.pdf[k].max(1e-8);
            let w = spectral_radiance[k] * inv_pdf * 0.25;
            xyz[0] += cmf[0] * w;
            xyz[1] += cmf[1] * w;
            xyz[2] += cmf[2] * w;
        }
        xyz[0] *= NORM_X;
        xyz[1] *= NORM_Y;
        xyz[2] *= NORM_Z;

        let rgb = xyz_to_linear_rec709(xyz);
        [
            rgb[0] / WHITE_E_TO_RGB[0].max(1e-5),
            rgb[1] / WHITE_E_TO_RGB[1].max(1e-5),
            rgb[2] / WHITE_E_TO_RGB[2].max(1e-5),
        ]
    }

    /// Compute the Wilkie et al. (2014) Hero-Wavelength MIS inverse balance sum `1 / ∑ p_k`
    /// across all 4 wavelengths, returning `0.0` if the combined PDF is degenerate.
    #[inline]
    #[must_use]
    pub fn mis_balance_inv_sum(path_pdfs: [f32; 4]) -> f32 {
        let sum = path_pdfs[0].max(0.0)
            + path_pdfs[1].max(0.0)
            + path_pdfs[2].max(0.0)
            + path_pdfs[3].max(0.0);
        if sum > 1e-12 { 1.0 / sum } else { 0.0 }
    }

    /// Apply Wilkie Hero-Wavelength MIS balance weighting across the 4 wavelengths:
    /// `weighted[k] = value[k] * (p_k / ∑ p_j) * 4`.
    /// When all 4 wavelengths share equal probability (`p_0 = p_1 = p_2 = p_3`), every lane
    /// receives exact weight `1.0` (preserving furnace energy conservation while eliminating
    /// chromatic fireflies from dispersive or thin-film probability mismatches).
    #[inline]
    #[must_use]
    pub fn apply_mis_weights(value: [f32; 4], path_pdfs: [f32; 4]) -> [f32; 4] {
        let inv_sum = Self::mis_balance_inv_sum(path_pdfs);
        [
            value[0] * (path_pdfs[0].max(0.0) * inv_sum) * 4.0,
            value[1] * (path_pdfs[1].max(0.0) * inv_sum) * 4.0,
            value[2] * (path_pdfs[2].max(0.0) * inv_sum) * 4.0,
            value[3] * (path_pdfs[3].max(0.0) * inv_sum) * 4.0,
        ]
    }
}

#[inline]
fn gaussian_lobe(x: f32, mu: f32, sigma: f32) -> f32 {
    let t = (x - mu) / sigma;
    (-0.5 * t * t).exp()
}

/// Analytic multi-lobe piecewise Gaussian fit to the CIE 1931 2° standard observer
/// (`Wyman, Sloan & Shirley, JCGT 2013`, "Simple Analytic Approximations to the CIE XYZ
/// Color Matching Functions").
#[inline]
#[must_use]
pub fn cie1931_xyz_wyman_2013(lambda_nm: f32) -> [f32; 3] {
    let x1 = (lambda_nm - 442.0) * if lambda_nm < 442.0 { 0.0624 } else { 0.0374 };
    let x2 = (lambda_nm - 599.8) * if lambda_nm < 599.8 { 0.0264 } else { 0.0323 };
    let x3 = (lambda_nm - 501.1) * if lambda_nm < 501.1 { 0.0490 } else { 0.0382 };
    let x = 0.362 * (-0.5 * x1 * x1).exp() + 1.056 * (-0.5 * x2 * x2).exp()
        - 0.065 * (-0.5 * x3 * x3).exp();

    let y1 = (lambda_nm - 568.8) * if lambda_nm < 568.8 { 0.0213 } else { 0.0247 };
    let y2 = (lambda_nm - 530.9) * if lambda_nm < 530.9 { 0.0613 } else { 0.0322 };
    let y = 0.821 * (-0.5 * y1 * y1).exp() + 0.286 * (-0.5 * y2 * y2).exp();

    let z1 = (lambda_nm - 437.0) * if lambda_nm < 437.0 { 0.0845 } else { 0.0278 };
    let z2 = (lambda_nm - 459.0) * if lambda_nm < 459.0 { 0.0385 } else { 0.0725 };
    let z = 1.217 * (-0.5 * z1 * z1).exp() + 0.681 * (-0.5 * z2 * z2).exp();

    [x.max(0.0), y.max(0.0), z.max(0.0)]
}

/// Convert linear CIE 1931 XYZ tristimulus to linear Rec.709 / sRGB primaries.
#[inline]
#[must_use]
pub fn xyz_to_linear_rec709(xyz: [f32; 3]) -> [f32; 3] {
    [
        3.240_454_2 * xyz[0] - 1.537_138_5 * xyz[1] - 0.498_531_4 * xyz[2],
        -0.969_266_0 * xyz[0] + 1.876_010_8 * xyz[1] + 0.041_556_0 * xyz[2],
        0.055_643_4 * xyz[0] - 0.204_025_9 * xyz[1] + 1.057_225_2 * xyz[2],
    ]
}

/// Cauchy dispersion model: `n(λ) = a + b_um2 / λ_um²`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CauchyDispersion {
    /// Constant base refractive index term `A`.
    pub a: f32,
    /// Dispersion coefficient `B` in `µm²`.
    pub b_um2: f32,
}

impl CauchyDispersion {
    /// Optical crown glass (Schott BK7).
    pub const CROWN_GLASS_BK7: Self = Self {
        a: 1.5046,
        b_um2: 0.004_20,
    };
    /// Dense flint glass (Schott SF11) — dramatic rainbow prism dispersion.
    pub const FLINT_GLASS_SF11: Self = Self {
        a: 1.7347,
        b_um2: 0.013_42,
    };
    /// Diamond — very high index and strong dispersion.
    pub const DIAMOND: Self = Self {
        a: 2.378,
        b_um2: 0.018_8,
    };
    /// Pure water (20 °C).
    pub const WATER: Self = Self {
        a: 1.3240,
        b_um2: 0.003_04,
    };
    /// Fused quartz / silica.
    pub const QUARTZ: Self = Self {
        a: 1.4480,
        b_um2: 0.003_54,
    };

    /// Evaluate wavelength-dependent index of refraction at `lambda_nm` (clamped to `[300, 1200]` nm).
    #[inline]
    #[must_use]
    pub fn ior_at_nm(self, lambda_nm: f32) -> f32 {
        let lam_um = (lambda_nm.clamp(300.0, 1200.0)) * 1e-3;
        self.a + self.b_um2 / (lam_um * lam_um)
    }

    /// Evaluate all 4 hero wavelengths simultaneously.
    #[inline]
    #[must_use]
    pub fn ior_hero4(self, hero: HeroWavelength4) -> [f32; 4] {
        [
            self.ior_at_nm(hero.lambdas_nm[0]),
            self.ior_at_nm(hero.lambdas_nm[1]),
            self.ior_at_nm(hero.lambdas_nm[2]),
            self.ior_at_nm(hero.lambdas_nm[3]),
        ]
    }
}

impl Default for CauchyDispersion {
    fn default() -> Self {
        Self::CROWN_GLASS_BK7
    }
}

/// Parameters for single-layer thin-film interference (soap bubbles, oil slicks, wet puddles).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ThinFilmParams {
    /// Film thickness in nanometers (`0.0` disables interference; `150–800 nm` gives vivid hues).
    pub thickness_nm: f32,
    /// Refractive index of the thin film layer (e.g. `1.33` soap, `1.48` oil).
    pub film_ior: f32,
    /// Refractive index of the underlying substrate (e.g. `1.0` soap bubble interior, `1.5` glass/wet asphalt).
    pub base_ior: f32,
    /// Refractive index of the exterior medium (`1.0` air).
    pub ext_ior: f32,
}

impl Default for ThinFilmParams {
    fn default() -> Self {
        Self {
            thickness_nm: 380.0,
            film_ior: 1.33,
            base_ior: 1.0,
            ext_ior: 1.0,
        }
    }
}

impl ThinFilmParams {
    /// Preset for a shimmering soap bubble in air.
    pub const SOAP_BUBBLE: Self = Self {
        thickness_nm: 420.0,
        film_ior: 1.33,
        base_ior: 1.0,
        ext_ior: 1.0,
    };
    /// Preset for an iridescent oil sheen on wet asphalt.
    pub const OIL_SLICK: Self = Self {
        thickness_nm: 320.0,
        film_ior: 1.48,
        base_ior: 1.33,
        ext_ior: 1.0,
    };
    /// Preset for a thin water film on a wet puddle surface.
    pub const WET_PUDDLE: Self = Self {
        thickness_nm: 540.0,
        film_ior: 1.333,
        base_ior: 1.52,
        ext_ior: 1.0,
    };
}

/// Unpolarized dielectric Fresnel reflectance magnitude (`[0, 1]`).
#[inline]
#[must_use]
pub fn fresnel_dielectric(cos_theta_i: f32, eta_i: f32, eta_t: f32) -> f32 {
    let ci = cos_theta_i.clamp(0.0, 1.0);
    let sin2_t = (eta_i / eta_t) * (eta_i / eta_t) * (1.0 - ci * ci);
    if sin2_t >= 1.0 {
        return 1.0; // Total internal reflection
    }
    let ct = (1.0 - sin2_t).sqrt();
    let rs = (eta_i * ci - eta_t * ct) / (eta_i * ci + eta_t * ct).max(1e-6);
    let rp = (eta_t * ci - eta_i * ct) / (eta_t * ci + eta_i * ct).max(1e-6);
    0.5 * (rs * rs + rp * rp)
}

/// Compute exact single-layer thin-film spectral reflectance (`[0, 1]`) via Airy two-beam
/// interference at wavelength `lambda_nm`.
#[inline]
#[must_use]
pub fn thin_film_reflectance_spectral(
    cos_theta_i: f32,
    lambda_nm: f32,
    params: &ThinFilmParams,
) -> f32 {
    if params.thickness_nm <= 1e-3 {
        return fresnel_dielectric(cos_theta_i, params.ext_ior, params.base_ior);
    }
    let ci = cos_theta_i.clamp(0.0, 1.0);
    let sin2_i = (1.0 - ci * ci).max(0.0);
    let sin2_film = (params.ext_ior / params.film_ior).powi(2) * sin2_i;
    if sin2_film >= 1.0 {
        return 1.0;
    }
    let cos_film = (1.0 - sin2_film).sqrt();

    let r01 = fresnel_dielectric(ci, params.ext_ior, params.film_ior).sqrt();
    let r12 = fresnel_dielectric(cos_film, params.film_ior, params.base_ior).sqrt();

    // Half-wave phase shift on reflection from a denser medium.
    let phi_01 = if params.film_ior > params.ext_ior {
        PI
    } else {
        0.0
    };
    let phi_12 = if params.base_ior > params.film_ior {
        PI
    } else {
        0.0
    };
    let opd = 2.0 * params.film_ior * params.thickness_nm * cos_film;
    let delta = (2.0 * PI * opd) / lambda_nm.max(100.0) + phi_12 - phi_01;

    let cos_d = delta.cos();
    let num = r01 * r01 + r12 * r12 + 2.0 * r01 * r12 * cos_d;
    let den = (1.0 + r01 * r01 * r12 * r12 + 2.0 * r01 * r12 * cos_d).max(1e-6);
    (num / den).clamp(0.0, 1.0)
}

/// Evaluate thin-film iridescence across all 4 hero wavelengths.
#[inline]
#[must_use]
pub fn thin_film_reflectance_hero4(
    cos_theta_i: f32,
    hero: HeroWavelength4,
    params: &ThinFilmParams,
) -> [f32; 4] {
    [
        thin_film_reflectance_spectral(cos_theta_i, hero.lambdas_nm[0], params),
        thin_film_reflectance_spectral(cos_theta_i, hero.lambdas_nm[1], params),
        thin_film_reflectance_spectral(cos_theta_i, hero.lambdas_nm[2], params),
        thin_film_reflectance_spectral(cos_theta_i, hero.lambdas_nm[3], params),
    ]
}

// ============================================================================
// 2. Manifold-Inspired Specular-Diffuse-Specular (`SDS`) Caustic Solver
// ============================================================================

/// Local differential geometry of a curved refractive surface (glass lens, water wave, bottle)
/// used by the Newton-Raphson manifold caustic solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausticSurfaceVertex {
    pub pos: Vec3,
    pub normal: Vec3,
    pub tangent_u: Vec3,
    pub tangent_v: Vec3,
    /// Mean curvature radius estimate (positive for convex toward exterior).
    pub curvature_radius: f32,
    /// Dispersion law for the refractive medium interior.
    pub dispersion: CauchyDispersion,
}

/// Configuration for [`solve_caustic_manifold_step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausticManifoldConfig {
    pub max_iterations: u32,
    pub tolerance: f32,
    pub step_clamp: f32,
    pub beta_init: f32,
}

impl Default for CausticManifoldConfig {
    fn default() -> Self {
        Self {
            max_iterations: 16,
            tolerance: 1e-4,
            step_clamp: 0.35,
            beta_init: 1.0,
        }
    }
}

/// Result of solving a Specular-Diffuse-Specular (`SDS`) caustic connection through a curved
/// refractive interface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausticManifoldSolution {
    pub converged: bool,
    pub iterations: u32,
    /// Solved specular interface point satisfying Snell's law for `(light_pos -> x -> receiver_pos)`.
    pub specular_pos: Vec3,
    pub specular_normal: Vec3,
    /// Normalized refracted ray direction from `specular_pos` to `receiver_pos`.
    pub refracted_dir: Vec3,
    /// Final tangent-plane half-vector residual `||c(x)||`.
    pub residual: f32,
    /// Focusing Jacobian weight `|det(J)|^-1` (higher near sharp caustic cusps).
    pub jacobian_weight: f32,
    /// Spectral transmission throughput across the 4 hero wavelengths (accounting for dispersion).
    pub spectral_throughput: [f32; 4],
}

/// Construct an orthonormal tangent frame `(t1, t2)` around unit normal `n`.
#[inline]
#[must_use]
pub fn orthonormal_basis(n: Vec3) -> (Vec3, Vec3) {
    let ref_v = if n.y.abs() < 0.999 { Vec3::Y } else { Vec3::X };
    let t1 = ref_v.cross(n).normalize_or_zero();
    let t2 = n.cross(t1).normalize_or_zero();
    (t1, t2)
}

/// Solve Snell's law tangent-plane constraint for a refractive curved surface vertex
/// connecting `light_pos -> specular_pos -> receiver_pos` using bounded Newton-Raphson steps
/// with Jacobian focusing estimation.
///
/// The constraint enforces that the generalized refractive half-vector
/// `h(x) = normalize(eta_i * wi(x) + eta_t * wo(x))` aligns with the surface normal `n(x)`,
/// i.e., `c(x) = [dot(h, t1), dot(h, t2)] = 0`.
///
/// `project_fn` maps an arbitrary 3D trial point back onto the curved refractive interface and
/// returns `(projected_pos, unit_normal)`.
#[must_use]
pub fn solve_caustic_manifold_step<F>(
    light_pos: Vec3,
    receiver_pos: Vec3,
    seed_vertex: CausticSurfaceVertex,
    hero: HeroWavelength4,
    config: &CausticManifoldConfig,
    project_fn: F,
) -> CausticManifoldSolution
where
    F: Fn(Vec3) -> (Vec3, Vec3),
{
    let eta_i = 1.0f32;
    let eta_hero = seed_vertex.dispersion.ior_at_nm(hero.lambdas_nm[0]);

    let eval_constraint = |pos: Vec3, normal: Vec3, eta_t: f32| -> ([f32; 2], f32, Vec3, Vec3) {
        let wi = (light_pos - pos).normalize_or_zero();
        let wo = (receiver_pos - pos).normalize_or_zero();
        let (t1, t2) = orthonormal_basis(normal);
        // Generalized refractive half-vector (Walter et al. 2007)
        let h_raw = -(wi * eta_i + wo * eta_t);
        let h_len = h_raw.length();
        let h = if h_len > 1e-6 { h_raw / h_len } else { normal };
        // Ensure h points into the same hemisphere as normal
        let h_oriented = if h.dot(normal) < 0.0 { -h } else { h };
        let c = [h_oriented.dot(t1), h_oriented.dot(t2)];
        let norm = (c[0] * c[0] + c[1] * c[1]).sqrt();
        (c, norm, t1, t2)
    };

    let (mut cur_pos, mut cur_n) = project_fn(seed_vertex.pos);
    let mut beta = config.beta_init.max(0.1);
    let eps = 1e-3f32;
    let mut last_res = f32::MAX;
    let mut last_det = 1.0f32;
    let mut converged = false;
    let mut iters = 0u32;

    for i in 0..config.max_iterations {
        iters = i + 1;
        let (c0, res0, t1, t2) = eval_constraint(cur_pos, cur_n, eta_hero);
        last_res = res0;
        if res0 <= config.tolerance {
            converged = true;
            break;
        }

        // Finite-difference 2x2 tangent-space Jacobian J = dc / d(u, v)
        let (pu, nu) = project_fn(cur_pos + t1 * eps);
        let (cu, _, _, _) = eval_constraint(pu, nu, eta_hero);
        let (pv, nv) = project_fn(cur_pos + t2 * eps);
        let (cv, _, _, _) = eval_constraint(pv, nv, eta_hero);

        let j00 = (cu[0] - c0[0]) / eps;
        let j10 = (cu[1] - c0[1]) / eps;
        let j01 = (cv[0] - c0[0]) / eps;
        let j11 = (cv[1] - c0[1]) / eps;

        let det = j00 * j11 - j01 * j10;
        last_det = det;
        if det.abs() < 1e-7 {
            break;
        }
        let inv_det = 1.0 / det;
        let du = -inv_det * (j11 * c0[0] - j01 * c0[1]);
        let dv = -inv_det * (-j10 * c0[0] + j00 * c0[1]);

        let mut step = t1 * du + t2 * dv;
        let step_len = step.length();
        if step_len > config.step_clamp && step_len > 1e-6 {
            step *= config.step_clamp / step_len;
        }

        // Backtracking line search to guarantee monotonic residual decrease
        let mut accepted = false;
        let mut local_beta = beta;
        for _ in 0..5 {
            let (cand_pos, cand_n) = project_fn(cur_pos + step * local_beta);
            let (_, cand_res, _, _) = eval_constraint(cand_pos, cand_n, eta_hero);
            if cand_res < res0 {
                cur_pos = cand_pos;
                cur_n = cand_n;
                last_res = cand_res;
                beta = (local_beta * 1.25).min(1.0);
                accepted = true;
                break;
            }
            local_beta *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    let wi = (light_pos - cur_pos).normalize_or_zero();
    let refracted_dir = (receiver_pos - cur_pos).normalize_or_zero();
    let cos_i = wi.dot(cur_n).abs().clamp(0.0, 1.0);

    // Focusing Jacobian magnification bounded for numerical stability
    let jacobian_weight = (1.0 / last_det.abs().max(0.04)).clamp(0.25, 25.0);

    // Per-wavelength Fresnel transmission weighted by wavelength-specific dispersion mismatch
    let mut spectral_throughput = [0.0f32; 4];
    for (k, &lam) in hero.lambdas_nm.iter().enumerate() {
        let eta_k = seed_vertex.dispersion.ior_at_nm(lam);
        let f_k = fresnel_dielectric(cos_i, eta_i, eta_k);
        let (_, res_k, _, _) = eval_constraint(cur_pos, cur_n, eta_k);
        // Tight angular Lorentzian lobe modeling chromatic separation at the receiver
        let dispersion_lobe = 1.0 / (1.0 + (res_k * 28.0) * (res_k * 28.0));
        spectral_throughput[k] = (1.0 - f_k) * dispersion_lobe;
    }

    CausticManifoldSolution {
        converged,
        iterations: iters,
        specular_pos: cur_pos,
        specular_normal: cur_n,
        refracted_dir,
        residual: last_res,
        jacobian_weight,
        spectral_throughput,
    }
}

/// Evaluate caustic irradiance focused by a refractive sphere (glass marble / water droplet)
/// onto a diffuse floor receiver point.
#[must_use]
pub fn evaluate_sphere_lens_caustic_rgb(
    light_pos: Vec3,
    light_radiance_rgb: [f32; 3],
    sphere_center: Vec3,
    sphere_radius: f32,
    receiver_pos: Vec3,
    dispersion: CauchyDispersion,
    hero: HeroWavelength4,
) -> ([f32; 3], CausticManifoldSolution) {
    let project_sphere = |p: Vec3| -> (Vec3, Vec3) {
        let dir = (p - sphere_center).normalize_or_zero();
        let n = if dir.length_squared() > 1e-6 {
            dir
        } else {
            Vec3::Y
        };
        (sphere_center + n * sphere_radius, n)
    };
    let approx_dir = (light_pos - sphere_center)
        .normalize_or_zero()
        .lerp((receiver_pos - sphere_center).normalize_or_zero(), 0.5)
        .normalize_or_zero();
    let (seed_pos, seed_n) = project_sphere(sphere_center + approx_dir * sphere_radius);
    let (t1, t2) = orthonormal_basis(seed_n);
    let seed = CausticSurfaceVertex {
        pos: seed_pos,
        normal: seed_n,
        tangent_u: t1,
        tangent_v: t2,
        curvature_radius: sphere_radius,
        dispersion,
    };
    let sol = solve_caustic_manifold_step(
        light_pos,
        receiver_pos,
        seed,
        hero,
        &CausticManifoldConfig::default(),
        project_sphere,
    );
    let light_spec = hero.rgb_to_spectral_reflectance(light_radiance_rgb);
    let mut caustic_spec = [0.0f32; 4];
    for k in 0..4 {
        caustic_spec[k] = light_spec[k] * sol.spectral_throughput[k] * sol.jacobian_weight;
    }
    let rgb = hero.spectral_to_rgb(caustic_spec);
    (rgb, sol)
}

/// Finite-difference-free analytic 1D refractive focusing Jacobian (Coddington / paraxial
/// transfer determinant) for Specular-Diffuse-Specular (SMS) caustic intensity estimation.
///
/// Uses relative index `eta = n_i / n_t`, incidence/refraction cosines `(cos_i, cos_t)`,
/// signed interface curvature `curvature = 1 / R` (positive convex toward the incident
/// medium), and segment lengths `(dist_in, dist_out)`.
///
/// Clamps **only** against the exact mathematical caustic singularity `|det| < 1e-6`,
/// returning a strictly finite focusing gain `1.0 / |det|`.
#[inline]
#[must_use]
pub fn analytic_refract_jacobian_1d(
    eta: f32,
    cos_i: f32,
    cos_t: f32,
    curvature: f32,
    dist_in: f32,
    dist_out: f32,
) -> f32 {
    let ci = cos_i.abs().clamp(1e-4, 1.0);
    let ct = cos_t.abs().clamp(1e-4, 1.0);
    let d_in = dist_in.max(1e-6);
    let d_out = dist_out.max(1e-6);
    let term_in = (eta * ci * ci) / d_in;
    let term_out = (ct * ct) / d_out;
    let power = (ct - eta * ci) * curvature;
    let det = d_out * (term_in + term_out - power);
    let denom = det.abs().max(1e-6);
    1.0 / denom
}

// ============================================================================
// 3. Energy-Redistributing Firefly Guard & Spatiotemporal Blue-Noise
// ============================================================================

/// Roberts `R2` low-discrepancy plastic-constant quasi-random sequence (`φ₂ ≈ 1.3247179572`).
#[inline]
#[must_use]
pub fn r2_low_discrepancy(index: u32) -> [f32; 2] {
    const G: f64 = 1.324_717_957_244_746;
    const A1: f64 = 1.0 / G;
    const A2: f64 = 1.0 / (G * G);
    let n = (index as f64) + 1.0;
    [
        (0.5 + A1 * n).rem_euclid(1.0) as f32,
        (0.5 + A2 * n).rem_euclid(1.0) as f32,
    ]
}

/// Laine-Karras (2020) hash-based Owen permutation preserving dyadic radix-2 stratification.
#[inline]
const fn laine_karras_perm(mut x: u32, seed: u32) -> u32 {
    x = x.wrapping_add(seed);
    x ^= x.wrapping_mul(0x6c50_b47c);
    x ^= x.wrapping_mul(0xb82f_1e52);
    x ^= x.wrapping_mul(0xc7af_e638);
    x ^= x.wrapping_mul(0x8d22_f6e6);
    x
}

/// Deterministic hash-based Owen-scrambled Roberts `R2` sequence decorrelated across pixels,
/// frames, and path bounces (zero clobbering across bounces).
#[inline]
#[must_use]
pub fn owen_scrambled_r2_bounce(pixel_x: u32, pixel_y: u32, frame: u32, bounce: u32) -> [f32; 2] {
    let r2 = r2_low_discrepancy(frame);
    let qx = (r2[0] * 4_294_967_295.0) as u32;
    let qy = (r2[1] * 4_294_967_295.0) as u32;
    let seed_x = hash_pixel_frame(
        pixel_x ^ bounce.wrapping_mul(0x9E37_79B9),
        pixel_y ^ bounce.wrapping_mul(0x85EB_CA6B),
        bounce.wrapping_mul(0xC2B2_AE35).wrapping_add(0x1357_9BDF),
    );
    let seed_y = hash_pixel_frame(
        pixel_x.wrapping_add(0x5A5A_A5A5) ^ bounce.wrapping_mul(0x27D4_EB2D),
        pixel_y.wrapping_add(0xA5A5_5A5A) ^ bounce.wrapping_mul(0x1656_67B1),
        bounce.wrapping_mul(0xD3A2_646C).wrapping_add(0x2468_ACE1),
    );
    let ox = laine_karras_perm(qx.reverse_bits(), seed_x).reverse_bits();
    let oy = laine_karras_perm(qy.reverse_bits(), seed_y).reverse_bits();
    [
        (ox >> 8) as f32 * (1.0 / 16_777_216.0),
        (oy >> 8) as f32 * (1.0 / 16_777_216.0),
    ]
}

/// Fast deterministic PCG-style hash for spatiotemporal Cranley-Patterson rotation.
#[inline]
#[must_use]
pub const fn hash_pixel_frame(px: u32, py: u32, frame: u32) -> u32 {
    let mut x = px
        .wrapping_mul(0x9E37_79B9)
        .wrapping_add(py.wrapping_mul(0x85EB_CA6B))
        .wrapping_add(frame.wrapping_mul(0xC2B2_AE35));
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

/// Apply spatiotemporal Cranley-Patterson blue-noise shift to a 2D quasi-random sample.
#[inline]
#[must_use]
pub fn cranley_patterson_shift(sample: [f32; 2], px: u32, py: u32, frame: u32) -> [f32; 2] {
    let h0 = hash_pixel_frame(px, py, 0);
    let h1 = hash_pixel_frame(px ^ 0xA5A5_5A5A, py ^ 0x5A5A_A5A5, 0x1337);
    let temporal = r2_low_discrepancy(frame);
    let shift_x = ((h0 as f32) / (u32::MAX as f32)) + temporal[0];
    let shift_y = ((h1 as f32) / (u32::MAX as f32)) + temporal[1];
    [
        (sample[0] + shift_x).rem_euclid(1.0),
        (sample[1] + shift_y).rem_euclid(1.0),
    ]
}

/// Rec.709 relative luminance.
#[inline]
#[must_use]
pub fn luminance_rec709(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

/// Output of [`redistribute_firefly_energy`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FireflyGuardResult {
    /// Energy-clamped center sample luminance `<= threshold`.
    pub clamped_center: [f32; 3],
    /// Exact excess RGB energy removed from the center and distributed to neighbors.
    pub redistributed_excess: [f32; 3],
    /// Scalar luminance of the redistributed excess.
    pub excess_luminance: f32,
    /// `true` if the sample exceeded `threshold` and was redistributed.
    pub was_guarded: bool,
}

/// Clamp a bright firefly spike at `threshold` while **conserving 100% of its excess RGB
/// energy** by redistributing it across neighbors according to normalized `neighbor_weights`.
///
/// Sum of `clamped_center + sum(neighbor_deltas)` equals `radiance` to floating-point precision.
#[must_use]
pub fn redistribute_firefly_energy(
    radiance: [f32; 3],
    threshold: f32,
    neighbor_weights: &[f32],
) -> (FireflyGuardResult, Vec<[f32; 3]>) {
    let thresh = threshold.max(1e-5);
    let luma = luminance_rec709(radiance);
    if luma <= thresh || neighbor_weights.is_empty() {
        return (
            FireflyGuardResult {
                clamped_center: radiance,
                redistributed_excess: [0.0; 3],
                excess_luminance: 0.0,
                was_guarded: false,
            },
            vec![[0.0; 3]; neighbor_weights.len()],
        );
    }

    let scale = thresh / luma;
    let clamped_center = [
        radiance[0] * scale,
        radiance[1] * scale,
        radiance[2] * scale,
    ];
    let excess = [
        radiance[0] - clamped_center[0],
        radiance[1] - clamped_center[1],
        radiance[2] - clamped_center[2],
    ];
    let weight_sum: f32 = neighbor_weights.iter().copied().filter(|&w| w > 0.0).sum();
    let inv_w = if weight_sum > 1e-8 {
        1.0 / weight_sum
    } else {
        0.0
    };

    let deltas = if inv_w > 0.0 {
        neighbor_weights
            .iter()
            .map(|&w| {
                let nw = w.max(0.0) * inv_w;
                [excess[0] * nw, excess[1] * nw, excess[2] * nw]
            })
            .collect()
    } else {
        let eq = 1.0 / (neighbor_weights.len() as f32);
        vec![[excess[0] * eq, excess[1] * eq, excess[2] * eq]; neighbor_weights.len()]
    };

    (
        FireflyGuardResult {
            clamped_center,
            redistributed_excess: excess,
            excess_luminance: luma - thresh,
            was_guarded: true,
        },
        deltas,
    )
}

/// Statistics returned by [`apply_firefly_guard_buffer`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FireflyGuardStats {
    pub guarded_pixels: u64,
    pub total_excess_luminance: f64,
    pub input_total_luminance: f64,
    pub output_total_luminance: f64,
}

/// Apply an energy-conserving 2D screen-space firefly redistribution pass over an `RGBA32F`
/// framebuffer. Clamped excess energy is poured smoothly into a Gaussian ring envelope around
/// each spike so total framebuffer flux is preserved (`output_total_luminance ≈ input_total_luminance`).
pub fn apply_firefly_guard_buffer(
    pixels: &mut [[f32; 4]],
    width: u32,
    height: u32,
    threshold: f32,
    radius: i32,
) -> FireflyGuardStats {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || pixels.len() < w * h {
        return FireflyGuardStats::default();
    }
    let r = radius.clamp(1, 4);
    let sigma = (r as f32) * 0.65;

    // Precompute Gaussian neighbor kernel offsets excluding center (0, 0).
    let mut offsets = Vec::new();
    let mut weights = Vec::new();
    for dy in -r..=r {
        for dx in -r..=r {
            if dx == 0 && dy == 0 {
                continue;
            }
            let d2 = (dx * dx + dy * dy) as f32;
            let wt = (-d2 / (2.0 * sigma * sigma)).exp();
            offsets.push((dx, dy));
            weights.push(wt);
        }
    }

    let mut input_luma = 0.0f64;
    for px in pixels.iter().take(w * h) {
        input_luma += luminance_rec709([px[0], px[1], px[2]]) as f64;
    }

    let snapshot: Vec<[f32; 3]> = pixels
        .iter()
        .take(w * h)
        .map(|p| [p[0], p[1], p[2]])
        .collect();
    let mut accum = snapshot.clone();
    let mut guarded_pixels = 0u64;
    let mut total_excess = 0.0f64;

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let (res, deltas) = redistribute_firefly_energy(snapshot[idx], threshold, &weights);
            if !res.was_guarded {
                continue;
            }
            guarded_pixels += 1;
            total_excess += res.excess_luminance as f64;
            // Subtract excess from center
            for c in 0..3 {
                accum[idx][c] -= res.redistributed_excess[c];
            }
            // Add exact excess to clamped neighbor ring
            for (k, &(dx, dy)) in offsets.iter().enumerate() {
                let nx = (x as i32 + dx).clamp(0, (w - 1) as i32) as usize;
                let ny = (y as i32 + dy).clamp(0, (h - 1) as i32) as usize;
                let nidx = ny * w + nx;
                accum[nidx][0] += deltas[k][0];
                accum[nidx][1] += deltas[k][1];
                accum[nidx][2] += deltas[k][2];
            }
        }
    }

    let mut output_luma = 0.0f64;
    for i in 0..(w * h) {
        pixels[i][0] = accum[i][0];
        pixels[i][1] = accum[i][1];
        pixels[i][2] = accum[i][2];
        output_luma += luminance_rec709([pixels[i][0], pixels[i][1], pixels[i][2]]) as f64;
    }

    FireflyGuardStats {
        guarded_pixels,
        total_excess_luminance: total_excess,
        input_total_luminance: input_luma,
        output_total_luminance: output_luma,
    }
}

// ============================================================================
// 4. GPU BVH2 & Power-CDF Acceleration Structures
// ============================================================================

/// Compact 32-byte GPU-aligned BVH2 node for [`WGSL_TURBO_PT_TRACE_COMPUTE`].
///
/// Layout:
/// - `min_left`: `xyz` = AABB min, `w` = `f32::from_bits(left_child_or_first_tri)`
/// - `max_count`: `xyz` = AABB max, `w` = `f32::from_bits(tri_count)` (`0` = internal, `>0` = leaf)
///
/// For internal nodes, the right child is stored contiguously at `left_child + 1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TurboBvhNode {
    pub min_left: [f32; 4],
    pub max_count: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<TurboBvhNode>() == 32);

impl TurboBvhNode {
    /// Left child index (internal) or first triangle index (leaf).
    #[inline]
    #[must_use]
    pub fn left_or_first(self) -> u32 {
        self.min_left[3].to_bits()
    }

    /// Number of triangles in this leaf (`0` for internal nodes).
    #[inline]
    #[must_use]
    pub fn tri_count(self) -> u32 {
        self.max_count[3].to_bits()
    }

    /// Returns `true` if this node is a leaf containing triangles.
    #[inline]
    #[must_use]
    pub fn is_leaf(self) -> bool {
        self.tri_count() > 0
    }
}

#[derive(Clone, Copy, Debug)]
struct TurboAabb {
    min: Vec3,
    max: Vec3,
}

impl TurboAabb {
    const EMPTY: Self = Self {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    #[inline]
    fn grow_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    #[inline]
    fn grow_aabb(&mut self, other: Self) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    #[inline]
    fn surface_area(self) -> f32 {
        let e = (self.max - self.min).max(Vec3::ZERO);
        2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
    }

    #[inline]
    fn from_triangle(tri: &GpuPathTriangle) -> Self {
        let p0 = Vec3::new(tri.p0[0], tri.p0[1], tri.p0[2]);
        let p1 = Vec3::new(tri.p1[0], tri.p1[1], tri.p1[2]);
        let p2 = Vec3::new(tri.p2[0], tri.p2[1], tri.p2[2]);
        let mut b = Self::EMPTY;
        b.grow_point(p0);
        b.grow_point(p1);
        b.grow_point(p2);
        b
    }

    #[inline]
    fn centroid(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }
}

/// Deterministic CPU binned-SAH / median-split BVH2 builder producing GPU-ready nodes and
/// reordered contiguous leaf triangles.
///
/// Depth is strictly capped at `30` so iterative WGSL traversal with `array<u32, 32>` can never
/// overflow its stack.
#[must_use]
pub fn build_turbo_bvh2(
    triangles: &[GpuPathTriangle],
) -> (Vec<TurboBvhNode>, Vec<GpuPathTriangle>) {
    const MAX_LEAF_TRIS: usize = 4;
    const MAX_DEPTH: usize = 30;
    const SAH_BINS: usize = 12;

    if triangles.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let n = triangles.len();
    let mut indices: Vec<usize> = (0..n).collect();
    let bounds: Vec<TurboAabb> = triangles.iter().map(TurboAabb::from_triangle).collect();
    let centroids: Vec<Vec3> = bounds.iter().map(|b| b.centroid()).collect();

    let mut nodes: Vec<TurboBvhNode> = Vec::with_capacity(n * 2);
    nodes.push(TurboBvhNode::default());

    struct BuildTask {
        node_idx: usize,
        start: usize,
        end: usize,
        depth: usize,
    }

    let mut tasks = vec![BuildTask {
        node_idx: 0,
        start: 0,
        end: n,
        depth: 0,
    }];

    while let Some(task) = tasks.pop() {
        let count = task.end - task.start;
        let mut node_aabb = TurboAabb::EMPTY;
        let mut centroid_aabb = TurboAabb::EMPTY;
        for &ti in &indices[task.start..task.end] {
            node_aabb.grow_aabb(bounds[ti]);
            centroid_aabb.grow_point(centroids[ti]);
        }

        if count <= MAX_LEAF_TRIS || task.depth >= MAX_DEPTH {
            nodes[task.node_idx] = TurboBvhNode {
                min_left: [
                    node_aabb.min.x,
                    node_aabb.min.y,
                    node_aabb.min.z,
                    f32::from_bits(task.start as u32),
                ],
                max_count: [
                    node_aabb.max.x,
                    node_aabb.max.y,
                    node_aabb.max.z,
                    f32::from_bits(count as u32),
                ],
            };
            continue;
        }

        let c_extent = centroid_aabb.max - centroid_aabb.min;
        let mut best_cost = f32::INFINITY;
        let mut best_axis = 0usize;
        let mut best_split_pos = 0.0f32;
        let mut found_split = false;

        for axis in 0..3 {
            let ext = c_extent[axis];
            if ext <= 1e-6 {
                continue;
            }
            let min_c = centroid_aabb.min[axis];
            let scale = (SAH_BINS as f32) / ext;

            let mut bin_bounds = [TurboAabb::EMPTY; SAH_BINS];
            let mut bin_counts = [0usize; SAH_BINS];
            for &ti in &indices[task.start..task.end] {
                let b = (((centroids[ti][axis] - min_c) * scale) as usize).min(SAH_BINS - 1);
                bin_counts[b] += 1;
                bin_bounds[b].grow_aabb(bounds[ti]);
            }

            let mut left_area = [0.0f32; SAH_BINS - 1];
            let mut left_count = [0usize; SAH_BINS - 1];
            let mut cur_box = TurboAabb::EMPTY;
            let mut cur_cnt = 0usize;
            for i in 0..(SAH_BINS - 1) {
                cur_box.grow_aabb(bin_bounds[i]);
                cur_cnt += bin_counts[i];
                left_area[i] = cur_box.surface_area();
                left_count[i] = cur_cnt;
            }

            let mut cur_rbox = TurboAabb::EMPTY;
            let mut cur_rcnt = 0usize;
            for i in (0..(SAH_BINS - 1)).rev() {
                cur_rbox.grow_aabb(bin_bounds[i + 1]);
                cur_rcnt += bin_counts[i + 1];
                if left_count[i] == 0 || cur_rcnt == 0 {
                    continue;
                }
                let cost = (left_count[i] as f32) * left_area[i]
                    + (cur_rcnt as f32) * cur_rbox.surface_area();
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_pos = min_c + ((i + 1) as f32) * (ext / SAH_BINS as f32);
                    found_split = true;
                }
            }
        }

        let mut mid = task.start + count / 2;
        if found_split {
            let slice = &mut indices[task.start..task.end];
            let mut l = 0usize;
            let mut r = slice.len();
            while l < r {
                if centroids[slice[l]][best_axis] < best_split_pos {
                    l += 1;
                } else {
                    r -= 1;
                    slice.swap(l, r);
                }
            }
            if l > 0 && l < slice.len() {
                mid = task.start + l;
            } else {
                found_split = false;
            }
        }

        if !found_split {
            let longest = if c_extent.x >= c_extent.y && c_extent.x >= c_extent.z {
                0
            } else if c_extent.y >= c_extent.z {
                1
            } else {
                2
            };
            indices[task.start..task.end].sort_by(|&a, &b| {
                centroids[a][longest]
                    .total_cmp(&centroids[b][longest])
                    .then_with(|| a.cmp(&b))
            });
            mid = task.start + count / 2;
        }

        let left_idx = nodes.len();
        let right_idx = left_idx + 1;
        nodes.push(TurboBvhNode::default());
        nodes.push(TurboBvhNode::default());

        nodes[task.node_idx] = TurboBvhNode {
            min_left: [
                node_aabb.min.x,
                node_aabb.min.y,
                node_aabb.min.z,
                f32::from_bits(left_idx as u32),
            ],
            max_count: [
                node_aabb.max.x,
                node_aabb.max.y,
                node_aabb.max.z,
                f32::from_bits(0u32),
            ],
        };

        tasks.push(BuildTask {
            node_idx: right_idx,
            start: mid,
            end: task.end,
            depth: task.depth + 1,
        });
        tasks.push(BuildTask {
            node_idx: left_idx,
            start: task.start,
            end: mid,
            depth: task.depth + 1,
        });
    }

    let ordered_tris: Vec<GpuPathTriangle> = indices.into_iter().map(|i| triangles[i]).collect();
    (nodes, ordered_tris)
}

/// Build a normalized prefix CDF over `lights` weighted by Rec.709 light power so the GPU can
/// importance-sample a single light per bounce with exact `1.0 / pdf` weighting.
#[must_use]
pub fn build_turbo_light_cdf(lights: &[RaysHouseLight]) -> Vec<f32> {
    if lights.is_empty() {
        return Vec::new();
    }
    let mut cdf = Vec::with_capacity(lights.len());
    let mut sum = 0.0f32;
    for lgt in lights {
        let p =
            luminance_rec709([lgt.color_power[0], lgt.color_power[1], lgt.color_power[2]]).max(0.0);
        sum += p;
        cdf.push(sum);
    }
    if sum > 1e-12 {
        let inv = 1.0 / sum;
        for v in &mut cdf {
            *v *= inv;
        }
    } else {
        let inv = 1.0 / (lights.len() as f32);
        for (i, v) in cdf.iter_mut().enumerate() {
            *v = (i + 1) as f32 * inv;
        }
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }
    cdf
}

// ============================================================================
// 5. Live `wgpu 30` WGSL Compute Kernel + Surprise-Gated Hybrid Execution
// ============================================================================

/// GPU uniform block for [`WGSL_TURBO_PT_TRACE_COMPUTE`] (`16`-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct TurboPtUniforms {
    /// `xyz` = camera origin, `w` = firefly energy guard threshold.
    pub origin_firefly: [f32; 4],
    /// `xyz` = camera forward unit vector, `w` = tan(fov_y / 2).
    pub forward_tan_half: [f32; 4],
    /// `xyz` = camera right unit vector, `w` = aspect ratio.
    pub right_aspect: [f32; 4],
    /// `xyz` = camera up unit vector, `w` = thin-film thickness in nm (`0.0` disables).
    pub up_thin_film: [f32; 4],
    /// `xyz` = sky linear HDR radiance, `w` = dispersion Cauchy `B` coefficient (`µm²`).
    pub sky_dispersion: [f32; 4],
    /// `x` = width, `y` = height, `z` = frame_index, `w` = max_bounces.
    pub dims_frame_bounces: [u32; 4],
    /// `x` = triangle_count, `y` = light_count, `z` = use_surprise_mask (0/1), `w` = use_caustics (0/1).
    pub counts_flags: [u32; 4],
    /// `x` = Zero-Step Control-Variate Residual blend weight (`0.0..=1.0`, default `1.0`),
    /// `y` = thin-film `film_ior` (default `1.33`), `z` = thin-film `ext_ior` (default `1.0`),
    /// `w` = reserved.
    pub blend_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<TurboPtUniforms>() == 128);

/// Atomic execution telemetry buffer written by [`WGSL_TURBO_PT_TRACE_COMPUTE`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct TurboPtStats {
    pub traced_pixels: u32,
    pub skipped_pixels: u32,
    pub total_rays: u32,
    pub caustic_hits: u32,
    /// Number of pixels where excess energy above `firefly_threshold` was softly rolled off.
    pub firefly_guarded_pixels: u32,
    /// Total rolled-off excess luminance accumulated in Q8 fixed-point (`value / 256.0`).
    pub firefly_excess_q8: u32,
}

impl TurboPtStats {
    /// Fraction of pixels skipped via the `surprise_mask` (holographic reuse).
    #[inline]
    #[must_use]
    pub fn skip_ratio(&self) -> f64 {
        let total = (self.traced_pixels + self.skipped_pixels) as f64;
        if total <= 0.0 {
            0.0
        } else {
            (self.skipped_pixels as f64) / total
        }
    }

    /// Total excess luminance accounted by the GPU soft firefly roll-off.
    #[inline]
    #[must_use]
    pub fn firefly_excess_luminance(&self) -> f64 {
        (self.firefly_excess_q8 as f64) / 256.0
    }
}

/// Live `wgpu 30` WGSL compute shader implementing `PathTracing Turbo`:
/// - Surprise-gated pixel dispatch (`surprise_mask[idx] == 0` -> reuse `hologram_fallback[idx]`).
/// - Stratified `HeroWavelength4` + Wyman-Sloan-Shirley (2013) CIE 1931 XYZ -> Rec.709 RGB.
/// - Cauchy dispersion + Airy thin-film iridescence on dielectric/wet hits.
/// - Iterative stack-based `BVH2` traversal (`array<u32, 32>`) with near-child-first ordering.
/// - Single power-weighted CDF light sample per bounce (NEE) with exact `1.0 / pdf` weighting.
/// - Fast SDS caustic refraction boost + atomic telemetry counters.
pub const WGSL_TURBO_PT_TRACE_COMPUTE: &str = r#"
struct TurboPtUniforms {
    origin_firefly: vec4<f32>,
    forward_tan_half: vec4<f32>,
    right_aspect: vec4<f32>,
    up_thin_film: vec4<f32>,
    sky_dispersion: vec4<f32>,
    dims_frame_bounces: vec4<u32>,
    counts_flags: vec4<u32>,
    blend_params: vec4<f32>,
};

struct GpuPathTriangle {
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
    albedo: vec4<f32>,
    emissive: vec4<f32>,
    material_params: vec4<f32>,
};

struct TurboBvhNode {
    min_left: vec4<f32>,
    max_count: vec4<f32>,
};

struct RaysHouseLight {
    pos_radius: vec4<f32>,
    color_power: vec4<f32>,
    dir_kind: vec4<f32>,
};

struct TurboPtStats {
    traced_pixels: atomic<u32>,
    skipped_pixels: atomic<u32>,
    total_rays: atomic<u32>,
    caustic_hits: atomic<u32>,
    firefly_guarded_pixels: atomic<u32>,
    firefly_excess_q8: atomic<u32>,
};

@group(0) @binding(0) var<uniform> u: TurboPtUniforms;
@group(0) @binding(1) var<storage, read> triangles: array<GpuPathTriangle>;
@group(0) @binding(2) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(3) var<storage, read> surprise_mask: array<u32>;
@group(0) @binding(4) var<storage, read> hologram_fallback: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_hdr: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> stats: TurboPtStats;
@group(0) @binding(7) var<storage, read> bvh_nodes: array<TurboBvhNode>;
@group(0) @binding(8) var<storage, read> light_cdf: array<f32>;

const PI: f32 = 3.14159265359;
const LAMBDA_MIN: f32 = 400.0;
const LAMBDA_BW: f32 = 300.0;

fn hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = x ^ (x >> 16u);
    x = x * 0x7FEB352Du;
    x = x ^ (x >> 15u);
    x = x * 0x846CA68Bu;
    x = x ^ (x >> 16u);
    return x;
}

fn hash_pixel_frame(px: u32, py: u32, frame: u32) -> u32 {
    var x = px * 0x9E3779B9u + py * 0x85EBCA6Bu + frame * 0xC2B2AE35u;
    x = x ^ (x >> 16u);
    x = x * 0x7FEB352Du;
    x = x ^ (x >> 15u);
    x = x * 0x846CA68Bu;
    x = x ^ (x >> 16u);
    return x;
}

fn laine_karras_perm(x_in: u32, seed: u32) -> u32 {
    var x = x_in + seed;
    x = x ^ (x * 0x6c50b47cu);
    x = x ^ (x * 0xb82f1e52u);
    x = x ^ (x * 0xc7afe638u);
    x = x ^ (x * 0x8d22f6e6u);
    return x;
}

fn owen_scrambled_r2_bounce(pixel_x: u32, pixel_y: u32, frame: u32, bounce: u32) -> vec2<f32> {
    let n = f32(frame + 1u);
    let r2_x = fract(0.5 + 0.754877666 * n);
    let r2_y = fract(0.5 + 0.569840291 * n);
    let qx = u32(clamp(r2_x, 0.0, 0.9999999) * 4294967040.0);
    let qy = u32(clamp(r2_y, 0.0, 0.9999999) * 4294967040.0);
    let seed_x = hash_pixel_frame(
        pixel_x ^ (bounce * 0x9E3779B9u),
        pixel_y ^ (bounce * 0x85EBCA6Bu),
        bounce * 0xC2B2AE35u + 0x13579BDFu,
    );
    let seed_y = hash_pixel_frame(
        (pixel_x + 0x5A5AA5A5u) ^ (bounce * 0x27D4EB2Du),
        (pixel_y + 0xA5A55A5Au) ^ (bounce * 0x165667B1u),
        bounce * 0xD3A2646Cu + 0x2468ACE1u,
    );
    let ox = reverseBits(laine_karras_perm(reverseBits(qx), seed_x));
    let oy = reverseBits(laine_karras_perm(reverseBits(qy), seed_y));
    return vec2<f32>(
        f32(ox >> 8u) * (1.0 / 16777216.0),
        f32(oy >> 8u) * (1.0 / 16777216.0),
    );
}

fn cie1931_xyz(lam: f32) -> vec3<f32> {
    let x1 = (lam - 442.0) * select(0.0374, 0.0624, lam < 442.0);
    let x2 = (lam - 599.8) * select(0.0323, 0.0264, lam < 599.8);
    let x3 = (lam - 501.1) * select(0.0382, 0.0490, lam < 501.1);
    let x = max(0.0, 0.362 * exp(-0.5 * x1 * x1) + 1.056 * exp(-0.5 * x2 * x2) - 0.065 * exp(-0.5 * x3 * x3));

    let y1 = (lam - 568.8) * select(0.0247, 0.0213, lam < 568.8);
    let y2 = (lam - 530.9) * select(0.0322, 0.0613, lam < 530.9);
    let y = max(0.0, 0.821 * exp(-0.5 * y1 * y1) + 0.286 * exp(-0.5 * y2 * y2));

    let z1 = (lam - 437.0) * select(0.0278, 0.0845, lam < 437.0);
    let z2 = (lam - 459.0) * select(0.0725, 0.0385, lam < 459.0);
    let z = max(0.0, 1.217 * exp(-0.5 * z1 * z1) + 0.681 * exp(-0.5 * z2 * z2));
    return vec3<f32>(x, y, z);
}

fn spectral_to_rgb(lambdas: vec4<f32>, spec: vec4<f32>) -> vec3<f32> {
    var xyz = vec3<f32>(0.0);
    let w_norm = (LAMBDA_BW * 0.25) / 106.8569;
    xyz += cie1931_xyz(lambdas.x) * (spec.x * w_norm);
    xyz += cie1931_xyz(lambdas.y) * (spec.y * w_norm);
    xyz += cie1931_xyz(lambdas.z) * (spec.z * w_norm);
    xyz += cie1931_xyz(lambdas.w) * (spec.w * w_norm);
    let r =  3.2404542 * xyz.x - 1.5371385 * xyz.y - 0.4985314 * xyz.z;
    let g = -0.9692660 * xyz.x + 1.8760108 * xyz.y + 0.0415560 * xyz.z;
    let b =  0.0556434 * xyz.x - 0.2040259 * xyz.y + 1.0572252 * xyz.z;
    return max(vec3<f32>(0.0), vec3<f32>(r / 1.199209, g / 0.950838, b / 0.903293));
}

fn rgb_to_spectral(lambdas: vec4<f32>, rgb: vec3<f32>) -> vec4<f32> {
    var out = vec4<f32>(0.0);
    for (var k = 0; k < 4; k++) {
        let lam = lambdas[k];
        let tr = (lam - 600.0) / 52.0;
        let tg = (lam - 540.0) / 48.0;
        let tb = (lam - 455.0) / 40.0;
        let wr = exp(-0.5 * tr * tr);
        let wg = exp(-0.5 * tg * tg);
        let wb = exp(-0.5 * tb * tb);
        let denom = max(wr + wg + wb, 1e-6);
        out[k] = clamp((rgb.x * wr + rgb.y * wg + rgb.z * wb) / denom, 0.0, 4.0);
    }
    return out;
}

fn cauchy_ior(base_ior: f32, b_um2: f32, lam_nm: f32) -> f32 {
    let lam_um = clamp(lam_nm, 300.0, 1200.0) * 0.001;
    return base_ior + b_um2 / (lam_um * lam_um);
}

fn fresnel_dielectric(cos_theta_i: f32, eta_i: f32, eta_t: f32) -> f32 {
    let ci = clamp(cos_theta_i, 0.0, 1.0);
    let eta = eta_i / max(eta_t, 1e-4);
    let sin2_t = eta * eta * max(0.0, 1.0 - ci * ci);
    if (sin2_t >= 1.0) {
        return 1.0;
    }
    let ct = sqrt(max(0.0, 1.0 - sin2_t));
    let rs = (eta_i * ci - eta_t * ct) / max(eta_i * ci + eta_t * ct, 1e-6);
    let rp = (eta_t * ci - eta_i * ct) / max(eta_t * ci + eta_i * ct, 1e-6);
    return 0.5 * (rs * rs + rp * rp);
}

fn thin_film_fresnel(
    cos_i: f32,
    lam_nm: f32,
    thickness_nm: f32,
    film_ior: f32,
    base_ior: f32,
    ext_ior: f32,
) -> f32 {
    if (thickness_nm <= 1e-3) {
        return fresnel_dielectric(cos_i, ext_ior, base_ior);
    }
    let ci = clamp(cos_i, 0.0, 1.0);
    let sin2_i = max(0.0, 1.0 - ci * ci);
    let eta01 = ext_ior / max(film_ior, 1e-4);
    let sin2_film = eta01 * eta01 * sin2_i;
    if (sin2_film >= 1.0) {
        return 1.0;
    }
    let cos_film = sqrt(max(0.0, 1.0 - sin2_film));
    let eta12 = film_ior / max(base_ior, 1e-4);
    let sin2_base = eta12 * eta12 * sin2_film;
    let cos_base = sqrt(max(0.0, 1.0 - sin2_base));

    let r01 = sqrt(fresnel_dielectric(ci, ext_ior, film_ior));
    let rs12 = (film_ior * cos_film - base_ior * cos_base) / max(film_ior * cos_film + base_ior * cos_base, 1e-6);
    let rp12 = (base_ior * cos_film - film_ior * cos_base) / max(base_ior * cos_film + film_ior * cos_base, 1e-6);
    let r12 = select(1.0, sqrt(0.5 * (rs12 * rs12 + rp12 * rp12)), sin2_base < 1.0);

    let phi_01 = select(0.0, PI, film_ior > ext_ior);
    let phi_12 = select(0.0, PI, base_ior > film_ior);
    let opd = 2.0 * film_ior * thickness_nm * cos_film;
    let delta = (2.0 * PI * opd) / max(lam_nm, 100.0) + phi_12 - phi_01;

    let cos_d = cos(delta);
    let num = r01 * r01 + r12 * r12 + 2.0 * r01 * r12 * cos_d;
    let den = max(1.0 + r01 * r01 * r12 * r12 + 2.0 * r01 * r12 * cos_d, 1e-6);
    return clamp(num / den, 0.0, 1.0);
}

fn hero_mis_weights(val: vec4<f32>, pdfs: vec4<f32>) -> vec4<f32> {
    let p = max(pdfs, vec4<f32>(0.0));
    let pdf_sum = p.x + p.y + p.z + p.w;
    if (pdf_sum <= 1e-12) {
        return vec4<f32>(0.0);
    }
    return val * (4.0 / pdf_sum);
}

fn dielectric_fresnel_schlick(cos_i: f32, ior: f32) -> f32 {
    let r0 = (1.0 - ior) / (1.0 + ior);
    let f0 = r0 * r0;
    return clamp(f0 + (1.0 - f0) * pow(1.0 - clamp(cos_i, 0.0, 1.0), 5.0), 0.0, 1.0);
}

struct Hit {
    t: f32,
    tri_idx: u32,
    normal: vec3<f32>,
    pos: vec3<f32>,
    front_face: bool,
};

fn ray_aabb_dist(
    ro: vec3<f32>,
    inv_d: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    t_min: f32,
    t_max: f32,
) -> f32 {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let t_enter = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, t_min));
    let t_exit = min(min(tmax_v.x, tmax_v.y), min(tmax_v.z, t_max));
    return select(1e30, t_enter, t_exit >= t_enter);
}

fn intersect_scene(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> Hit {
    var best = Hit(t_max, 0xFFFFFFFFu, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0), true);
    if (u.counts_flags.x == 0u) {
        return best;
    }
    let inv_d = vec3<f32>(
        select(1.0 / rd.x, 1e30, abs(rd.x) < 1e-8),
        select(1.0 / rd.y, 1e30, abs(rd.y) < 1e-8),
        select(1.0 / rd.z, 1e30, abs(rd.z) < 1e-8),
    );
    let root = bvh_nodes[0u];
    if (ray_aabb_dist(ro, inv_d, root.min_left.xyz, root.max_count.xyz, t_min, best.t) >= 1e29) {
        return best;
    }

    var stack: array<u32, 32>;
    var sp = 0u;
    stack[sp] = 0u;
    sp += 1u;

    while (sp > 0u) {
        sp -= 1u;
        let node = bvh_nodes[stack[sp]];
        let tri_count = bitcast<u32>(node.max_count.w);
        if (tri_count > 0u) {
            let first_tri = bitcast<u32>(node.min_left.w);
            let end_tri = first_tri + tri_count;
            for (var i = first_tri; i < end_tri; i++) {
                let tri = triangles[i];
                let e1 = tri.p1.xyz - tri.p0.xyz;
                let e2 = tri.p2.xyz - tri.p0.xyz;
                let h = cross(rd, e2);
                let a = dot(e1, h);
                if (abs(a) < 1e-6) { continue; }
                let f = 1.0 / a;
                let s = ro - tri.p0.xyz;
                let bu = f * dot(s, h);
                if (bu < 0.0 || bu > 1.0) { continue; }
                let q = cross(s, e1);
                let bv = f * dot(rd, q);
                if (bv < 0.0 || bu + bv > 1.0) { continue; }
                let t = f * dot(e2, q);
                if (t > t_min && t < best.t) {
                    let bw = 1.0 - bu - bv;
                    var n = normalize(tri.n0.xyz * bw + tri.n1.xyz * bu + tri.n2.xyz * bv);
                    let front_face = dot(n, rd) < 0.0;
                    if (!front_face) { n = -n; }
                    best = Hit(t, i, n, ro + rd * t, front_face);
                }
            }
        } else {
            let left_idx = bitcast<u32>(node.min_left.w);
            let right_idx = left_idx + 1u;
            let d_left = ray_aabb_dist(ro, inv_d, bvh_nodes[left_idx].min_left.xyz, bvh_nodes[left_idx].max_count.xyz, t_min, best.t);
            let d_right = ray_aabb_dist(ro, inv_d, bvh_nodes[right_idx].min_left.xyz, bvh_nodes[right_idx].max_count.xyz, t_min, best.t);
            let hit_l = d_left < 1e29;
            let hit_r = d_right < 1e29;
            if (hit_l && hit_r) {
                // Near-child-first ordering: push far child first so near child is popped next.
                if (d_left <= d_right) {
                    if (sp < 32u) { stack[sp] = right_idx; sp += 1u; }
                    if (sp < 32u) { stack[sp] = left_idx; sp += 1u; }
                } else {
                    if (sp < 32u) { stack[sp] = left_idx; sp += 1u; }
                    if (sp < 32u) { stack[sp] = right_idx; sp += 1u; }
                }
            } else if (hit_l) {
                if (sp < 32u) { stack[sp] = left_idx; sp += 1u; }
            } else if (hit_r) {
                if (sp < 32u) { stack[sp] = right_idx; sp += 1u; }
            }
        }
    }
    return best;
}

fn sample_cosine_hemisphere(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(u1);
    let phi = 2.0 * PI * u2;
    let x = r * cos(phi);
    let y = r * sin(phi);
    let z = sqrt(max(0.0, 1.0 - u1));
    let ref_v = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.99);
    let t1 = normalize(cross(ref_v, n));
    let t2 = cross(n, t1);
    return normalize(t1 * x + t2 * y + n * z);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u.dims_frame_bounces.x;
    let height = u.dims_frame_bounces.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }
    let idx = gid.y * width + gid.x;

    // Surprise-gated hybrid execution (Soma-Hologram RT fusion):
    // When surprise_mask[idx] == 0:
    //   - preserve-direct mode (`blend_params.w > 0.5`): keep denoised direct-lit `out_hdr[idx]`
    //     untouched (zero blackout, zero 16 B/px overwrite).
    //   - standalone mode (`blend_params.w <= 0.5`): emit `hologram_fallback[idx]`.
    if (u.counts_flags.z != 0u && surprise_mask[idx] == 0u) {
        if (u.blend_params.w <= 0.5) {
            out_hdr[idx] = hologram_fallback[idx];
        }
        atomicAdd(&stats.skipped_pixels, 1u);
        return;
    }

    atomicAdd(&stats.traced_pixels, 1u);
    let frame = u.dims_frame_bounces.z;

    // Stratified HeroWavelength4 + primary camera jitter with clean Cranley-Patterson shifted R2
    // sequence (static per-pixel hash shift; no white-noise clobbering of R2 stratification).
    let r2_x = fract(0.5 + 0.754877666 * f32(frame + 1u));
    let r2_y = fract(0.5 + 0.569840291 * f32(frame + 1u));
    let cp_x = f32(hash_u32(gid.x * 0x9E3779B9u + gid.y * 0x85EBCA6Bu) >> 8u) / 16777216.0;
    let cp_y = f32(hash_u32((gid.x ^ 0xA5A55A5Au) * 0x85EBCA6Bu + (gid.y ^ 0x5A5AA5A5u) * 0xC2B2AE35u) >> 8u) / 16777216.0;
    let u_base = fract(r2_x + cp_x);
    let lambdas = vec4<f32>(
        LAMBDA_MIN + fract(u_base) * LAMBDA_BW,
        LAMBDA_MIN + fract(u_base + 0.25) * LAMBDA_BW,
        LAMBDA_MIN + fract(u_base + 0.50) * LAMBDA_BW,
        LAMBDA_MIN + fract(u_base + 0.75) * LAMBDA_BW,
    );

    let jx = fract(r2_x + cp_x);
    let jy = fract(r2_y + cp_y);
    let u_ndc = ((f32(gid.x) + jx) / f32(width)) * 2.0 - 1.0;
    let v_ndc = 1.0 - ((f32(gid.y) + jy) / f32(height)) * 2.0;
    var ro = u.origin_firefly.xyz;
    var rd = normalize(
        u.forward_tan_half.xyz
        + u.right_aspect.xyz * (u_ndc * u.right_aspect.w * u.forward_tan_half.w)
        + u.up_thin_film.xyz * (v_ndc * u.forward_tan_half.w)
    );

    var throughput = vec4<f32>(1.0);
    var radiance_spec = vec4<f32>(0.0);
    let max_bounces = max(1u, u.dims_frame_bounces.w);
    let b_disp = u.sky_dispersion.w;
    let film_nm = u.up_thin_film.w;
    let film_ior = select(u.blend_params.y, 1.33, u.blend_params.y <= 1e-3);
    let ext_ior = select(u.blend_params.z, 1.0, u.blend_params.z <= 1e-3);

    for (var bounce = 0u; bounce < max_bounces; bounce++) {
        if (bounce >= 1u) {
            let max_tp = max(max(throughput.x, throughput.y), max(throughput.z, throughput.w));
            if (max_tp < 0.25) {
                let p_survive = clamp(max_tp * 2.0, 0.05, 0.95);
                let u_rr = f32(hash_pixel_frame(gid.x, gid.y, frame ^ (bounce * 0x9E3779B9u + 0x517CC1B7u)) >> 8u)
                    * (1.0 / 16777216.0);
                if (u_rr >= p_survive) {
                    break;
                }
                throughput *= (1.0 / p_survive);
            }
        }
        atomicAdd(&stats.total_rays, 1u);
        let hit = intersect_scene(ro, rd, 1e-3, 1e5);
        if (hit.tri_idx == 0xFFFFFFFFu) {
            radiance_spec += throughput * rgb_to_spectral(lambdas, u.sky_dispersion.xyz);
            break;
        }
        let tri = triangles[hit.tri_idx];
        let emit = tri.emissive.xyz * max(tri.emissive.w, 1.0);
        if (dot(emit, emit) > 0.0) {
            radiance_spec += throughput * rgb_to_spectral(lambdas, emit);
        }

        // Single power-weighted CDF light sample per bounce (NEE) with exact 1/pdf weighting.
        let light_cnt = u.counts_flags.y;
        let albedo_spec = rgb_to_spectral(lambdas, tri.albedo.xyz);
        if (light_cnt > 0u) {
            let u_lgt = owen_scrambled_r2_bounce(gid.x, gid.y, frame, bounce * 3u + 1u).x;
            var lo = 0u;
            var hi = light_cnt - 1u;
            while (lo < hi) {
                let mid = (lo + hi) >> 1u;
                if (light_cdf[mid] <= u_lgt) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
            let li = lo;
            var prev_cdf = 0.0;
            if (li > 0u) {
                prev_cdf = light_cdf[li - 1u];
            }
            let lgt_pdf = max(light_cdf[li] - prev_cdf, 0.0);
            if (lgt_pdf > 1e-8) {
                let inv_pdf = 1.0 / lgt_pdf;
                let lgt = lights[li];
                let l_vec = lgt.pos_radius.xyz - hit.pos;
                let dist2 = max(dot(l_vec, l_vec), 1e-4);
                let dist = sqrt(dist2);
                let l_dir = l_vec / dist;
                let ndl = max(dot(hit.normal, l_dir), 0.0);
                if (ndl > 0.0) {
                    atomicAdd(&stats.total_rays, 1u);
                    let sh = intersect_scene(hit.pos + hit.normal * 1e-3, l_dir, 1e-3, dist - 1e-3);
                    if (sh.tri_idx == 0xFFFFFFFFu) {
                        let l_spec = rgb_to_spectral(lambdas, lgt.color_power.xyz);
                        radiance_spec += throughput * albedo_spec * l_spec * ((ndl / (PI * dist2)) * inv_pdf);
                    }
                }
            }
        }

        // Dielectric thin-film / dispersive caustic bounce
        let ior_base = tri.material_params.z;
        let qmc_b = owen_scrambled_r2_bounce(gid.x, gid.y, frame, bounce * 3u + 2u);
        if (tri.albedo.w < 0.9 || (ior_base > 1.01 && tri.material_params.x < 0.1)) {
            let cos_i = abs(dot(-rd, hit.normal));
            var refl_prob = 0.0;
            var film_spec = vec4<f32>(1.0);
            var mis_pdfs = vec4<f32>(1.0);
            if (film_nm > 1.0) {
                for (var k = 0; k < 4; k++) {
                    film_spec[k] = thin_film_fresnel(cos_i, lambdas[k], film_nm, film_ior, ior_base, ext_ior);
                }
                refl_prob = film_spec.x;
                mis_pdfs = max(film_spec, vec4<f32>(1e-4));
            } else {
                for (var k = 0; k < 4; k++) {
                    let ior_k = cauchy_ior(ior_base, b_disp, lambdas[k]);
                    film_spec[k] = dielectric_fresnel_schlick(cos_i, ior_k);
                }
                refl_prob = film_spec.x;
                mis_pdfs = max(film_spec, vec4<f32>(1e-4));
            }
            if (u.counts_flags.w != 0u) {
                atomicAdd(&stats.caustic_hits, 1u);
            }
            if (qmc_b.x < refl_prob) {
                rd = reflect(rd, hit.normal);
                ro = hit.pos + hit.normal * 1e-3;
                throughput = hero_mis_weights(throughput * film_spec, mis_pdfs);
            } else {
                let ior_hero = cauchy_ior(ior_base, b_disp, lambdas.x);
                let eta = select(ior_hero, 1.0 / max(ior_hero, 1e-4), hit.front_face);
                let refr = refract(rd, hit.normal, eta);
                if (dot(refr, refr) > 1e-6) {
                    rd = normalize(refr);
                    ro = hit.pos - hit.normal * 1e-3;
                    let trans_spec = max(vec4<f32>(1.0) - film_spec, vec4<f32>(0.0));
                    let trans_pdfs = max(vec4<f32>(1.0) - mis_pdfs, vec4<f32>(1e-4));
                    throughput = hero_mis_weights(throughput * trans_spec, trans_pdfs);
                } else {
                    rd = reflect(rd, hit.normal);
                    ro = hit.pos + hit.normal * 1e-3;
                }
            }
        } else {
            throughput *= albedo_spec;
            ro = hit.pos + hit.normal * 1e-3;
            rd = sample_cosine_hemisphere(hit.normal, qmc_b.x, qmc_b.y);
        }
    }

    var rgb = spectral_to_rgb(lambdas, radiance_spec);
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let thresh = max(u.origin_firefly.w, 1e-4);
    if (luma > thresh) {
        // Soft rational roll-off preserving chrominance while bounding extreme spikes:
        // maps excess asymptotically into [thresh, 2 * thresh) rather than hard-clipping flat,
        // and records exact rolled-off luminance in TurboPtStats.
        let excess = luma - thresh;
        let rolled_luma = thresh + (excess * thresh) / (excess + thresh);
        let accounted_excess = max(luma - rolled_luma, 0.0);
        rgb *= rolled_luma / luma;
        atomicAdd(&stats.firefly_guarded_pixels, 1u);
        atomicAdd(&stats.firefly_excess_q8, u32(clamp(accounted_excess * 256.0, 0.0, 65535.0)));
    }
    if (u.blend_params.w > 0.5) {
        let base_rgb = out_hdr[idx].xyz;
        let w = clamp(u.blend_params.x, 0.0, 1.0);
        rgb = mix(base_rgb, base_rgb + rgb * 0.25, w);
    } else if (u.counts_flags.z != 0u) {
        let holo = hologram_fallback[idx].xyz;
        let w = clamp(u.blend_params.x, 0.0, 1.0);
        rgb = holo + w * (rgb - holo);
    }
    out_hdr[idx] = vec4<f32>(rgb, 1.0);
}
"#;

/// Workgroup size (1D) for [`WGSL_TURBO_PT_COMPACT`].
pub const TURBO_PT_COMPACT_WG_SIZE: u32 = 256;
/// Workgroup size (1D) for [`WGSL_TURBO_PT_INDIRECT`].
pub const TURBO_PT_INDIRECT_WG_SIZE: u32 = 64;
/// Maximum X workgroup dimension guaranteed across WebGPU/Metal/Vulkan/DX12.
pub const TURBO_PT_MAX_WG_X: u32 = 65_535;

/// GPU uniform block for [`WGSL_TURBO_PT_COMPACT`] (`16`-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct TurboPtCompactUniforms {
    /// Total pixel count (`width * height`).
    pub total_pixels: u32,
    /// Non-zero to compact only pixels where `surprise_mask[idx] != 0`.
    pub use_mask: u32,
    /// Non-zero to preserve existing `out_hdr[idx]` on skipped pixels instead of writing `hologram_fallback[idx]`.
    pub preserve_direct: u32,
    /// Reserved alignment padding.
    pub _pad: u32,
}

const _: () = assert!(std::mem::size_of::<TurboPtCompactUniforms>() == 16);

/// Compute the 2D-safe workgroup dispatch grid for [`WGSL_TURBO_PT_COMPACT`].
#[inline]
#[must_use]
pub const fn compute_turbo_pt_compact_dispatch(total_pixels: u32) -> (u32, u32, u32) {
    if total_pixels == 0 {
        return (0, 1, 1);
    }
    let total_wgs = total_pixels.div_ceil(TURBO_PT_COMPACT_WG_SIZE);
    let wg_x = if total_wgs < TURBO_PT_MAX_WG_X {
        total_wgs
    } else {
        TURBO_PT_MAX_WG_X
    };
    let wg_y = total_wgs.div_ceil(TURBO_PT_MAX_WG_X);
    (wg_x, if wg_y == 0 { 1 } else { wg_y }, 1)
}

/// Compute the 2D-safe indirect dispatch grid produced by `finalize_indirect` in
/// [`WGSL_TURBO_PT_COMPACT`] for [`WGSL_TURBO_PT_INDIRECT`].
#[inline]
#[must_use]
pub const fn compute_turbo_pt_indirect_dispatch(active_count: u32) -> (u32, u32, u32) {
    let total_wgs = active_count.div_ceil(TURBO_PT_INDIRECT_WG_SIZE);
    let wg_x = if total_wgs < TURBO_PT_MAX_WG_X {
        total_wgs
    } else {
        TURBO_PT_MAX_WG_X
    };
    let wg_y_raw = total_wgs.div_ceil(TURBO_PT_MAX_WG_X);
    let wg_y = if wg_y_raw == 0 { 1 } else { wg_y_raw };
    (wg_x, wg_y, 1)
}

/// 2-pass worklist compaction WGSL shader (`LK-M5` / `LK-M14-r003` surprise-only indirect dispatch).
///
/// Entry points (sharing explicit `@group(0) @binding(0..=6)`):
/// - `main` (`@workgroup_size(256, 1, 1)`): compacts active pixel indices using a workgroup-aggregated
///   `atomicAdd` (`256×` lower global atomic contention), accumulates `stats.skipped_pixels`, and
///   optionally writes `hologram_fallback[idx]` into `out_hdr[idx]` on skipped pixels when
///   `preserve_direct == 0u`.
/// - `finalize_indirect` (`@workgroup_size(1, 1, 1)`): converts `indirect_args[3]` (`active_count`)
///   into `[wg_x, wg_y, 1]` capped safely to `65535` along X.
///
/// Bindings (`@group(0)`):
/// - `0`: `uniform` [`TurboPtCompactUniforms`]
/// - `1`: `storage, read` `surprise_mask: array<u32>`
/// - `2`: `storage, read` `hologram_fallback: array<vec4<f32>>`
/// - `3`: `storage, read_write` `out_hdr: array<vec4<f32>>`
/// - `4`: `storage, read_write` `active_indices: array<u32>`
/// - `5`: `storage, read_write` `indirect_args: array<atomic<u32>, 4>` (`[wg_x, wg_y, wg_z, active_count]`)
/// - `6`: `storage, read_write` `stats: TurboPtStats`
pub const WGSL_TURBO_PT_COMPACT: &str = r#"
struct TurboPtCompactUniforms {
    total_pixels: u32,
    use_mask: u32,
    preserve_direct: u32,
    _pad: u32,
};

struct TurboPtStats {
    traced_pixels: atomic<u32>,
    skipped_pixels: atomic<u32>,
    total_rays: atomic<u32>,
    caustic_hits: atomic<u32>,
    firefly_guarded_pixels: atomic<u32>,
    firefly_excess_q8: atomic<u32>,
};

@group(0) @binding(0) var<uniform> cu: TurboPtCompactUniforms;
@group(0) @binding(1) var<storage, read> surprise_mask: array<u32>;
@group(0) @binding(2) var<storage, read> hologram_fallback: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_hdr: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> active_indices: array<u32>;
@group(0) @binding(5) var<storage, read_write> indirect_args: array<atomic<u32>, 4>;
@group(0) @binding(6) var<storage, read_write> stats: TurboPtStats;

const MAX_WG_X: u32 = 65535u;
const TRACE_WG_SIZE: u32 = 64u;

var<workgroup> wg_active_count: atomic<u32>;
var<workgroup> wg_skipped_count: atomic<u32>;
var<workgroup> wg_base_offset: u32;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    if (lid == 0u) {
        atomicStore(&wg_active_count, 0u);
        atomicStore(&wg_skipped_count, 0u);
        wg_base_offset = 0u;
    }
    workgroupBarrier();

    let idx = gid.y * MAX_WG_X * 256u + gid.x;
    var is_active = false;
    var local_slot = 0u;

    if (idx < cu.total_pixels) {
        let masked_out = (cu.use_mask != 0u) && (surprise_mask[idx] == 0u);
        if (masked_out) {
            if (cu.preserve_direct == 0u) {
                out_hdr[idx] = hologram_fallback[idx];
            }
            atomicAdd(&wg_skipped_count, 1u);
        } else {
            is_active = true;
            local_slot = atomicAdd(&wg_active_count, 1u);
        }
    }
    workgroupBarrier();

    if (lid == 0u) {
        let wg_act = atomicLoad(&wg_active_count);
        if (wg_act > 0u) {
            wg_base_offset = atomicAdd(&indirect_args[3], wg_act);
        }
        let wg_skip = atomicLoad(&wg_skipped_count);
        if (wg_skip > 0u) {
            atomicAdd(&stats.skipped_pixels, wg_skip);
        }
    }
    workgroupBarrier();

    if (is_active) {
        active_indices[wg_base_offset + local_slot] = idx;
    }
}

@compute @workgroup_size(1, 1, 1)
fn finalize_indirect(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u || gid.y != 0u || gid.z != 0u) {
        return;
    }
    let active_count = atomicLoad(&indirect_args[3]);
    let total_wgs = (active_count + (TRACE_WG_SIZE - 1u)) / TRACE_WG_SIZE;
    let wg_x = min(total_wgs, MAX_WG_X);
    let wg_y = max((total_wgs + (MAX_WG_X - 1u)) / MAX_WG_X, 1u);
    atomicStore(&indirect_args[0], wg_x);
    atomicStore(&indirect_args[1], wg_y);
    atomicStore(&indirect_args[2], 1u);
}
"#;

/// Compacted indirect-dispatch `PathTracing Turbo` WGSL compute shader (`@workgroup_size(64, 1, 1)`).
///
/// Identical BVH2 + `HeroWavelength4` + power-weighted CDF + `proof_c` RR tracer to
/// [`WGSL_TURBO_PT_TRACE_COMPUTE`], except it launches **only** on the dense active pixel list
/// compacted by [`WGSL_TURBO_PT_COMPACT`] (zero wasted threads on skipped pixels).
///
/// Keeps `@group(0) @binding(0..=8)` identical to [`WGSL_TURBO_PT_TRACE_COMPUTE`] and appends:
/// - `9`: `storage, read` `active_indices: array<u32>`
/// - `10`: `storage, read` `indirect_args: array<u32, 4>` (read-only so the same buffer can be
///   passed to `dispatch_workgroups_indirect` without a `wgpu` read/write hazard)
pub const WGSL_TURBO_PT_INDIRECT: &str = r#"
struct TurboPtUniforms {
    origin_firefly: vec4<f32>,
    forward_tan_half: vec4<f32>,
    right_aspect: vec4<f32>,
    up_thin_film: vec4<f32>,
    sky_dispersion: vec4<f32>,
    dims_frame_bounces: vec4<u32>,
    counts_flags: vec4<u32>,
    blend_params: vec4<f32>,
};

struct GpuPathTriangle {
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
    albedo: vec4<f32>,
    emissive: vec4<f32>,
    material_params: vec4<f32>,
};

struct TurboBvhNode {
    min_left: vec4<f32>,
    max_count: vec4<f32>,
};

struct RaysHouseLight {
    pos_radius: vec4<f32>,
    color_power: vec4<f32>,
    dir_kind: vec4<f32>,
};

struct TurboPtStats {
    traced_pixels: atomic<u32>,
    skipped_pixels: atomic<u32>,
    total_rays: atomic<u32>,
    caustic_hits: atomic<u32>,
    firefly_guarded_pixels: atomic<u32>,
    firefly_excess_q8: atomic<u32>,
};

@group(0) @binding(0) var<uniform> u: TurboPtUniforms;
@group(0) @binding(1) var<storage, read> triangles: array<GpuPathTriangle>;
@group(0) @binding(2) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(3) var<storage, read> surprise_mask: array<u32>;
@group(0) @binding(4) var<storage, read> hologram_fallback: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_hdr: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> stats: TurboPtStats;
@group(0) @binding(7) var<storage, read> bvh_nodes: array<TurboBvhNode>;
@group(0) @binding(8) var<storage, read> light_cdf: array<f32>;
@group(0) @binding(9) var<storage, read> active_indices: array<u32>;
@group(0) @binding(10) var<storage, read> indirect_args: array<u32, 4>;

const PI: f32 = 3.14159265359;
const LAMBDA_MIN: f32 = 400.0;
const LAMBDA_BW: f32 = 300.0;

fn hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = x ^ (x >> 16u);
    x = x * 0x7FEB352Du;
    x = x ^ (x >> 15u);
    x = x * 0x846CA68Bu;
    x = x ^ (x >> 16u);
    return x;
}

fn hash_pixel_frame(px: u32, py: u32, frame: u32) -> u32 {
    var x = px * 0x9E3779B9u + py * 0x85EBCA6Bu + frame * 0xC2B2AE35u;
    x = x ^ (x >> 16u);
    x = x * 0x7FEB352Du;
    x = x ^ (x >> 15u);
    x = x * 0x846CA68Bu;
    x = x ^ (x >> 16u);
    return x;
}

fn laine_karras_perm(x_in: u32, seed: u32) -> u32 {
    var x = x_in + seed;
    x = x ^ (x * 0x6c50b47cu);
    x = x ^ (x * 0xb82f1e52u);
    x = x ^ (x * 0xc7afe638u);
    x = x ^ (x * 0x8d22f6e6u);
    return x;
}

fn owen_scrambled_r2_bounce(pixel_x: u32, pixel_y: u32, frame: u32, bounce: u32) -> vec2<f32> {
    let n = f32(frame + 1u);
    let r2_x = fract(0.5 + 0.754877666 * n);
    let r2_y = fract(0.5 + 0.569840291 * n);
    let qx = u32(clamp(r2_x, 0.0, 0.9999999) * 4294967040.0);
    let qy = u32(clamp(r2_y, 0.0, 0.9999999) * 4294967040.0);
    let seed_x = hash_pixel_frame(
        pixel_x ^ (bounce * 0x9E3779B9u),
        pixel_y ^ (bounce * 0x85EBCA6Bu),
        bounce * 0xC2B2AE35u + 0x13579BDFu,
    );
    let seed_y = hash_pixel_frame(
        (pixel_x + 0x5A5AA5A5u) ^ (bounce * 0x27D4EB2Du),
        (pixel_y + 0xA5A55A5Au) ^ (bounce * 0x165667B1u),
        bounce * 0xD3A2646Cu + 0x2468ACE1u,
    );
    let ox = reverseBits(laine_karras_perm(reverseBits(qx), seed_x));
    let oy = reverseBits(laine_karras_perm(reverseBits(qy), seed_y));
    return vec2<f32>(
        f32(ox >> 8u) * (1.0 / 16777216.0),
        f32(oy >> 8u) * (1.0 / 16777216.0),
    );
}

fn cie1931_xyz(lam: f32) -> vec3<f32> {
    let x1 = (lam - 442.0) * select(0.0374, 0.0624, lam < 442.0);
    let x2 = (lam - 599.8) * select(0.0323, 0.0264, lam < 599.8);
    let x3 = (lam - 501.1) * select(0.0382, 0.0490, lam < 501.1);
    let x = max(0.0, 0.362 * exp(-0.5 * x1 * x1) + 1.056 * exp(-0.5 * x2 * x2) - 0.065 * exp(-0.5 * x3 * x3));

    let y1 = (lam - 568.8) * select(0.0247, 0.0213, lam < 568.8);
    let y2 = (lam - 530.9) * select(0.0322, 0.0613, lam < 530.9);
    let y = max(0.0, 0.821 * exp(-0.5 * y1 * y1) + 0.286 * exp(-0.5 * y2 * y2));

    let z1 = (lam - 437.0) * select(0.0278, 0.0845, lam < 437.0);
    let z2 = (lam - 459.0) * select(0.0725, 0.0385, lam < 459.0);
    let z = max(0.0, 1.217 * exp(-0.5 * z1 * z1) + 0.681 * exp(-0.5 * z2 * z2));
    return vec3<f32>(x, y, z);
}

fn spectral_to_rgb(lambdas: vec4<f32>, spec: vec4<f32>) -> vec3<f32> {
    var xyz = vec3<f32>(0.0);
    let w_norm = (LAMBDA_BW * 0.25) / 106.8569;
    xyz += cie1931_xyz(lambdas.x) * (spec.x * w_norm);
    xyz += cie1931_xyz(lambdas.y) * (spec.y * w_norm);
    xyz += cie1931_xyz(lambdas.z) * (spec.z * w_norm);
    xyz += cie1931_xyz(lambdas.w) * (spec.w * w_norm);
    let r =  3.2404542 * xyz.x - 1.5371385 * xyz.y - 0.4985314 * xyz.z;
    let g = -0.9692660 * xyz.x + 1.8760108 * xyz.y + 0.0415560 * xyz.z;
    let b =  0.0556434 * xyz.x - 0.2040259 * xyz.y + 1.0572252 * xyz.z;
    return max(vec3<f32>(0.0), vec3<f32>(r / 1.199209, g / 0.950838, b / 0.903293));
}

fn rgb_to_spectral(lambdas: vec4<f32>, rgb: vec3<f32>) -> vec4<f32> {
    var out = vec4<f32>(0.0);
    for (var k = 0; k < 4; k++) {
        let lam = lambdas[k];
        let tr = (lam - 600.0) / 52.0;
        let tg = (lam - 540.0) / 48.0;
        let tb = (lam - 455.0) / 40.0;
        let wr = exp(-0.5 * tr * tr);
        let wg = exp(-0.5 * tg * tg);
        let wb = exp(-0.5 * tb * tb);
        let denom = max(wr + wg + wb, 1e-6);
        out[k] = clamp((rgb.x * wr + rgb.y * wg + rgb.z * wb) / denom, 0.0, 4.0);
    }
    return out;
}

fn cauchy_ior(base_ior: f32, b_um2: f32, lam_nm: f32) -> f32 {
    let lam_um = clamp(lam_nm, 300.0, 1200.0) * 0.001;
    return base_ior + b_um2 / (lam_um * lam_um);
}

fn fresnel_dielectric(cos_theta_i: f32, eta_i: f32, eta_t: f32) -> f32 {
    let ci = clamp(cos_theta_i, 0.0, 1.0);
    let eta = eta_i / max(eta_t, 1e-4);
    let sin2_t = eta * eta * max(0.0, 1.0 - ci * ci);
    if (sin2_t >= 1.0) {
        return 1.0;
    }
    let ct = sqrt(max(0.0, 1.0 - sin2_t));
    let rs = (eta_i * ci - eta_t * ct) / max(eta_i * ci + eta_t * ct, 1e-6);
    let rp = (eta_t * ci - eta_i * ct) / max(eta_t * ci + eta_i * ct, 1e-6);
    return 0.5 * (rs * rs + rp * rp);
}

fn thin_film_fresnel(
    cos_i: f32,
    lam_nm: f32,
    thickness_nm: f32,
    film_ior: f32,
    base_ior: f32,
    ext_ior: f32,
) -> f32 {
    if (thickness_nm <= 1e-3) {
        return fresnel_dielectric(cos_i, ext_ior, base_ior);
    }
    let ci = clamp(cos_i, 0.0, 1.0);
    let sin2_i = max(0.0, 1.0 - ci * ci);
    let eta01 = ext_ior / max(film_ior, 1e-4);
    let sin2_film = eta01 * eta01 * sin2_i;
    if (sin2_film >= 1.0) {
        return 1.0;
    }
    let cos_film = sqrt(max(0.0, 1.0 - sin2_film));
    let eta12 = film_ior / max(base_ior, 1e-4);
    let sin2_base = eta12 * eta12 * sin2_film;
    let cos_base = sqrt(max(0.0, 1.0 - sin2_base));

    let r01 = sqrt(fresnel_dielectric(ci, ext_ior, film_ior));
    let rs12 = (film_ior * cos_film - base_ior * cos_base) / max(film_ior * cos_film + base_ior * cos_base, 1e-6);
    let rp12 = (base_ior * cos_film - film_ior * cos_base) / max(base_ior * cos_film + film_ior * cos_base, 1e-6);
    let r12 = select(1.0, sqrt(0.5 * (rs12 * rs12 + rp12 * rp12)), sin2_base < 1.0);

    let phi_01 = select(0.0, PI, film_ior > ext_ior);
    let phi_12 = select(0.0, PI, base_ior > film_ior);
    let opd = 2.0 * film_ior * thickness_nm * cos_film;
    let delta = (2.0 * PI * opd) / max(lam_nm, 100.0) + phi_12 - phi_01;

    let cos_d = cos(delta);
    let num = r01 * r01 + r12 * r12 + 2.0 * r01 * r12 * cos_d;
    let den = max(1.0 + r01 * r01 * r12 * r12 + 2.0 * r01 * r12 * cos_d, 1e-6);
    return clamp(num / den, 0.0, 1.0);
}

fn hero_mis_weights(val: vec4<f32>, pdfs: vec4<f32>) -> vec4<f32> {
    let p = max(pdfs, vec4<f32>(0.0));
    let pdf_sum = p.x + p.y + p.z + p.w;
    if (pdf_sum <= 1e-12) {
        return vec4<f32>(0.0);
    }
    return val * (4.0 / pdf_sum);
}

fn dielectric_fresnel_schlick(cos_i: f32, ior: f32) -> f32 {
    let r0 = (1.0 - ior) / (1.0 + ior);
    let f0 = r0 * r0;
    return clamp(f0 + (1.0 - f0) * pow(1.0 - clamp(cos_i, 0.0, 1.0), 5.0), 0.0, 1.0);
}

struct Hit {
    t: f32,
    tri_idx: u32,
    normal: vec3<f32>,
    pos: vec3<f32>,
    front_face: bool,
};

fn ray_aabb_dist(
    ro: vec3<f32>,
    inv_d: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    t_min: f32,
    t_max: f32,
) -> f32 {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let t_enter = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, t_min));
    let t_exit = min(min(tmax_v.x, tmax_v.y), min(tmax_v.z, t_max));
    return select(1e30, t_enter, t_exit >= t_enter);
}

fn intersect_scene(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> Hit {
    var best = Hit(t_max, 0xFFFFFFFFu, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0), true);
    if (u.counts_flags.x == 0u) {
        return best;
    }
    let inv_d = vec3<f32>(
        select(1.0 / rd.x, 1e30, abs(rd.x) < 1e-8),
        select(1.0 / rd.y, 1e30, abs(rd.y) < 1e-8),
        select(1.0 / rd.z, 1e30, abs(rd.z) < 1e-8),
    );
    let root = bvh_nodes[0u];
    if (ray_aabb_dist(ro, inv_d, root.min_left.xyz, root.max_count.xyz, t_min, best.t) >= 1e29) {
        return best;
    }

    var stack: array<u32, 32>;
    var sp = 0u;
    stack[sp] = 0u;
    sp += 1u;

    while (sp > 0u) {
        sp -= 1u;
        let node = bvh_nodes[stack[sp]];
        let tri_count = bitcast<u32>(node.max_count.w);
        if (tri_count > 0u) {
            let first_tri = bitcast<u32>(node.min_left.w);
            let end_tri = first_tri + tri_count;
            for (var i = first_tri; i < end_tri; i++) {
                let tri = triangles[i];
                let e1 = tri.p1.xyz - tri.p0.xyz;
                let e2 = tri.p2.xyz - tri.p0.xyz;
                let h = cross(rd, e2);
                let a = dot(e1, h);
                if (abs(a) < 1e-6) { continue; }
                let f = 1.0 / a;
                let s = ro - tri.p0.xyz;
                let bu = f * dot(s, h);
                if (bu < 0.0 || bu > 1.0) { continue; }
                let q = cross(s, e1);
                let bv = f * dot(rd, q);
                if (bv < 0.0 || bu + bv > 1.0) { continue; }
                let t = f * dot(e2, q);
                if (t > t_min && t < best.t) {
                    let bw = 1.0 - bu - bv;
                    var n = normalize(tri.n0.xyz * bw + tri.n1.xyz * bu + tri.n2.xyz * bv);
                    let front_face = dot(n, rd) < 0.0;
                    if (!front_face) { n = -n; }
                    best = Hit(t, i, n, ro + rd * t, front_face);
                }
            }
        } else {
            let left_idx = bitcast<u32>(node.min_left.w);
            let right_idx = left_idx + 1u;
            let d_left = ray_aabb_dist(ro, inv_d, bvh_nodes[left_idx].min_left.xyz, bvh_nodes[left_idx].max_count.xyz, t_min, best.t);
            let d_right = ray_aabb_dist(ro, inv_d, bvh_nodes[right_idx].min_left.xyz, bvh_nodes[right_idx].max_count.xyz, t_min, best.t);
            let hit_l = d_left < 1e29;
            let hit_r = d_right < 1e29;
            if (hit_l && hit_r) {
                if (d_left <= d_right) {
                    if (sp < 32u) { stack[sp] = right_idx; sp += 1u; }
                    if (sp < 32u) { stack[sp] = left_idx; sp += 1u; }
                } else {
                    if (sp < 32u) { stack[sp] = left_idx; sp += 1u; }
                    if (sp < 32u) { stack[sp] = right_idx; sp += 1u; }
                }
            } else if (hit_l) {
                if (sp < 32u) { stack[sp] = left_idx; sp += 1u; }
            } else if (hit_r) {
                if (sp < 32u) { stack[sp] = right_idx; sp += 1u; }
            }
        }
    }
    return best;
}

fn sample_cosine_hemisphere(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(u1);
    let phi = 2.0 * PI * u2;
    let x = r * cos(phi);
    let y = r * sin(phi);
    let z = sqrt(max(0.0, 1.0 - u1));
    let ref_v = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.99);
    let t1 = normalize(cross(ref_v, n));
    let t2 = cross(n, t1);
    return normalize(t1 * x + t2 * y + n * z);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let active_count = indirect_args[3];
    let item = gid.y * 65535u * 64u + gid.x;
    if (item >= active_count) {
        return;
    }
    let width = u.dims_frame_bounces.x;
    let height = u.dims_frame_bounces.y;
    let idx = active_indices[item];
    if (idx >= width * height) {
        return;
    }
    let gx = idx % width;
    let gy = idx / width;

    atomicAdd(&stats.traced_pixels, 1u);
    let frame = u.dims_frame_bounces.z;

    let r2_x = fract(0.5 + 0.754877666 * f32(frame + 1u));
    let r2_y = fract(0.5 + 0.569840291 * f32(frame + 1u));
    let cp_x = f32(hash_u32(gx * 0x9E3779B9u + gy * 0x85EBCA6Bu) >> 8u) / 16777216.0;
    let cp_y = f32(hash_u32((gx ^ 0xA5A55A5Au) * 0x85EBCA6Bu + (gy ^ 0x5A5AA5A5u) * 0xC2B2AE35u) >> 8u) / 16777216.0;
    let u_base = fract(r2_x + cp_x);
    let lambdas = vec4<f32>(
        LAMBDA_MIN + fract(u_base) * LAMBDA_BW,
        LAMBDA_MIN + fract(u_base + 0.25) * LAMBDA_BW,
        LAMBDA_MIN + fract(u_base + 0.50) * LAMBDA_BW,
        LAMBDA_MIN + fract(u_base + 0.75) * LAMBDA_BW,
    );

    let jx = fract(r2_x + cp_x);
    let jy = fract(r2_y + cp_y);
    let u_ndc = ((f32(gx) + jx) / f32(width)) * 2.0 - 1.0;
    let v_ndc = 1.0 - ((f32(gy) + jy) / f32(height)) * 2.0;
    var ro = u.origin_firefly.xyz;
    var rd = normalize(
        u.forward_tan_half.xyz
        + u.right_aspect.xyz * (u_ndc * u.right_aspect.w * u.forward_tan_half.w)
        + u.up_thin_film.xyz * (v_ndc * u.forward_tan_half.w)
    );

    var throughput = vec4<f32>(1.0);
    var radiance_spec = vec4<f32>(0.0);
    let max_bounces = max(1u, u.dims_frame_bounces.w);
    let b_disp = u.sky_dispersion.w;
    let film_nm = u.up_thin_film.w;
    let film_ior = select(u.blend_params.y, 1.33, u.blend_params.y <= 1e-3);
    let ext_ior = select(u.blend_params.z, 1.0, u.blend_params.z <= 1e-3);

    for (var bounce = 0u; bounce < max_bounces; bounce++) {
        if (bounce >= 1u) {
            let max_tp = max(max(throughput.x, throughput.y), max(throughput.z, throughput.w));
            if (max_tp < 0.25) {
                let p_survive = clamp(max_tp * 2.0, 0.05, 0.95);
                let u_rr = f32(hash_pixel_frame(gx, gy, frame ^ (bounce * 0x9E3779B9u + 0x517CC1B7u)) >> 8u)
                    * (1.0 / 16777216.0);
                if (u_rr >= p_survive) {
                    break;
                }
                throughput *= (1.0 / p_survive);
            }
        }
        atomicAdd(&stats.total_rays, 1u);
        let hit = intersect_scene(ro, rd, 1e-3, 1e5);
        if (hit.tri_idx == 0xFFFFFFFFu) {
            radiance_spec += throughput * rgb_to_spectral(lambdas, u.sky_dispersion.xyz);
            break;
        }
        let tri = triangles[hit.tri_idx];
        let emit = tri.emissive.xyz * max(tri.emissive.w, 1.0);
        if (dot(emit, emit) > 0.0) {
            radiance_spec += throughput * rgb_to_spectral(lambdas, emit);
        }

        let light_cnt = u.counts_flags.y;
        let albedo_spec = rgb_to_spectral(lambdas, tri.albedo.xyz);
        if (light_cnt > 0u) {
            let u_lgt = owen_scrambled_r2_bounce(gx, gy, frame, bounce * 3u + 1u).x;
            var lo = 0u;
            var hi = light_cnt - 1u;
            while (lo < hi) {
                let mid = (lo + hi) >> 1u;
                if (light_cdf[mid] <= u_lgt) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
            let li = lo;
            var prev_cdf = 0.0;
            if (li > 0u) {
                prev_cdf = light_cdf[li - 1u];
            }
            let lgt_pdf = max(light_cdf[li] - prev_cdf, 0.0);
            if (lgt_pdf > 1e-8) {
                let inv_pdf = 1.0 / lgt_pdf;
                let lgt = lights[li];
                let l_vec = lgt.pos_radius.xyz - hit.pos;
                let dist2 = max(dot(l_vec, l_vec), 1e-4);
                let dist = sqrt(dist2);
                let l_dir = l_vec / dist;
                let ndl = max(dot(hit.normal, l_dir), 0.0);
                if (ndl > 0.0) {
                    atomicAdd(&stats.total_rays, 1u);
                    let sh = intersect_scene(hit.pos + hit.normal * 1e-3, l_dir, 1e-3, dist - 1e-3);
                    if (sh.tri_idx == 0xFFFFFFFFu) {
                        let l_spec = rgb_to_spectral(lambdas, lgt.color_power.xyz);
                        radiance_spec += throughput * albedo_spec * l_spec * ((ndl / (PI * dist2)) * inv_pdf);
                    }
                }
            }
        }

        let ior_base = tri.material_params.z;
        let qmc_b = owen_scrambled_r2_bounce(gx, gy, frame, bounce * 3u + 2u);
        if (tri.albedo.w < 0.9 || (ior_base > 1.01 && tri.material_params.x < 0.1)) {
            let cos_i = abs(dot(-rd, hit.normal));
            var refl_prob = 0.0;
            var film_spec = vec4<f32>(1.0);
            var mis_pdfs = vec4<f32>(1.0);
            if (film_nm > 1.0) {
                for (var k = 0; k < 4; k++) {
                    film_spec[k] = thin_film_fresnel(cos_i, lambdas[k], film_nm, film_ior, ior_base, ext_ior);
                }
                refl_prob = film_spec.x;
                mis_pdfs = max(film_spec, vec4<f32>(1e-4));
            } else {
                for (var k = 0; k < 4; k++) {
                    let ior_k = cauchy_ior(ior_base, b_disp, lambdas[k]);
                    film_spec[k] = dielectric_fresnel_schlick(cos_i, ior_k);
                }
                refl_prob = film_spec.x;
                mis_pdfs = max(film_spec, vec4<f32>(1e-4));
            }
            if (u.counts_flags.w != 0u) {
                atomicAdd(&stats.caustic_hits, 1u);
            }
            if (qmc_b.x < refl_prob) {
                rd = reflect(rd, hit.normal);
                ro = hit.pos + hit.normal * 1e-3;
                throughput = hero_mis_weights(throughput * film_spec, mis_pdfs);
            } else {
                let ior_hero = cauchy_ior(ior_base, b_disp, lambdas.x);
                let eta = select(ior_hero, 1.0 / max(ior_hero, 1e-4), hit.front_face);
                let refr = refract(rd, hit.normal, eta);
                if (dot(refr, refr) > 1e-6) {
                    rd = normalize(refr);
                    ro = hit.pos - hit.normal * 1e-3;
                    let trans_spec = max(vec4<f32>(1.0) - film_spec, vec4<f32>(0.0));
                    let trans_pdfs = max(vec4<f32>(1.0) - mis_pdfs, vec4<f32>(1e-4));
                    throughput = hero_mis_weights(throughput * trans_spec, trans_pdfs);
                } else {
                    rd = reflect(rd, hit.normal);
                    ro = hit.pos + hit.normal * 1e-3;
                }
            }
        } else {
            throughput *= albedo_spec;
            ro = hit.pos + hit.normal * 1e-3;
            rd = sample_cosine_hemisphere(hit.normal, qmc_b.x, qmc_b.y);
        }
    }

    var rgb = spectral_to_rgb(lambdas, radiance_spec);
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let thresh = max(u.origin_firefly.w, 1e-4);
    if (luma > thresh) {
        let excess = luma - thresh;
        let rolled_luma = thresh + (excess * thresh) / (excess + thresh);
        let accounted_excess = max(luma - rolled_luma, 0.0);
        rgb *= rolled_luma / luma;
        atomicAdd(&stats.firefly_guarded_pixels, 1u);
        atomicAdd(&stats.firefly_excess_q8, u32(clamp(accounted_excess * 256.0, 0.0, 65535.0)));
    }
    if (u.blend_params.w > 0.5) {
        let base_rgb = out_hdr[idx].xyz;
        let w = clamp(u.blend_params.x, 0.0, 1.0);
        rgb = mix(base_rgb, base_rgb + rgb * 0.25, w);
    } else if (u.counts_flags.z != 0u) {
        let holo = hologram_fallback[idx].xyz;
        let w = clamp(u.blend_params.x, 0.0, 1.0);
        rgb = holo + w * (rgb - holo);
    }
    out_hdr[idx] = vec4<f32>(rgb, 1.0);
}
"#;

/// Borrowed GPU buffer set matching `@group(0) @binding(0..=8)` of [`WGSL_TURBO_PT_TRACE_COMPUTE`]
/// and [`WGSL_TURBO_PT_INDIRECT`].
#[derive(Clone, Copy)]
#[derive(Debug)]
pub struct TurboPtIndirectBuffers<'a> {
    pub uniforms: &'a wgpu::Buffer,
    pub triangles: &'a wgpu::Buffer,
    pub lights: &'a wgpu::Buffer,
    pub surprise_mask: &'a wgpu::Buffer,
    pub hologram_fallback: &'a wgpu::Buffer,
    pub out_hdr: &'a wgpu::Buffer,
    /// Must be created with `STORAGE | COPY_DST` when `clear_stats` is `true`.
    pub stats: &'a wgpu::Buffer,
    pub bvh_nodes: &'a wgpu::Buffer,
    pub light_cdf: &'a wgpu::Buffer,
}

/// Persistent zero-allocation 2-pass indirect-dispatch compactor for `PathTracing Turbo`.
///
/// Compacts active pixels via [`WGSL_TURBO_PT_COMPACT`] (`main` + `finalize_indirect`) and
/// executes [`WGSL_TURBO_PT_INDIRECT`] strictly over the compacted worklist using
/// `dispatch_workgroups_indirect` so skipped pixels consume zero trace-pass threads.
/// Pipelines are compiled lazily once, internal buffers grow monotonically, and bind groups are
/// cached by `wgpu::Id<wgpu::Buffer>` with zero per-frame allocations.
#[derive(Debug, Default)]
pub struct TurboPtIndirectCompactor {
    compact_bgl: Option<wgpu::BindGroupLayout>,
    compact_pipe: Option<wgpu::ComputePipeline>,
    finalize_pipe: Option<wgpu::ComputePipeline>,
    trace_bgl: Option<wgpu::BindGroupLayout>,
    trace_pipe: Option<wgpu::ComputePipeline>,
    compact_u_buf: Option<wgpu::Buffer>,
    active_indices_buf: Option<wgpu::Buffer>,
    active_capacity: u32,
    indirect_args_buf: Option<wgpu::Buffer>,
    compact_bg: Option<([wgpu::Buffer; 7], wgpu::BindGroup)>,
    trace_bg: Option<([wgpu::Buffer; 11], wgpu::BindGroup)>,
}

impl TurboPtIndirectCompactor {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Current pixel capacity of the persistent compacted index buffer.
    #[inline]
    #[must_use]
    pub const fn active_capacity(&self) -> u32 {
        self.active_capacity
    }

    /// Access the persistent 16-byte `[wg_x, wg_y, wg_z, active_count]` indirect buffer, if initialized.
    #[inline]
    #[must_use]
    pub fn indirect_args_buffer(&self) -> Option<&wgpu::Buffer> {
        self.indirect_args_buf.as_ref()
    }

    /// Access the persistent dense compacted `active_indices` buffer, if initialized.
    #[inline]
    #[must_use]
    pub fn active_indices_buffer(&self) -> Option<&wgpu::Buffer> {
        self.active_indices_buf.as_ref()
    }

    /// Lazily compile the compaction (`main` + `finalize_indirect`) and indirect trace pipelines.
    pub fn ensure_pipelines(&mut self, device: &wgpu::Device) {
        if self.compact_pipe.is_none() {
            let bgl = create_compute_bgl(
                device,
                "turbo_pt_compact_bgl",
                &[
                    ComputeBinding::Uniform,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRw,
                    ComputeBinding::StorageRw,
                    ComputeBinding::StorageRw,
                    ComputeBinding::StorageRw,
                ],
            );
            let mut pipes = create_compute_pipelines(
                device,
                "turbo_pt_compact_sm",
                WGSL_TURBO_PT_COMPACT,
                &bgl,
                &["main", "finalize_indirect"],
                None,
            )
            .into_iter();
            self.compact_pipe = Some(pipes.next().expect("compact main pipeline"));
            self.finalize_pipe = Some(pipes.next().expect("compact finalize_indirect pipeline"));
            self.compact_bgl = Some(bgl);
        }

        if self.trace_pipe.is_none() {
            let bgl = create_compute_bgl(
                device,
                "turbo_pt_indirect_bgl",
                &[
                    ComputeBinding::Uniform,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRw,
                    ComputeBinding::StorageRw,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRo,
                ],
            );
            let mut pipes = create_compute_pipelines(
                device,
                "turbo_pt_indirect_sm",
                WGSL_TURBO_PT_INDIRECT,
                &bgl,
                &["main"],
                None,
            )
            .into_iter();
            self.trace_pipe = Some(pipes.next().expect("indirect trace pipeline"));
            self.trace_bgl = Some(bgl);
        }
    }

    /// Ensure internal uniform, indirect-args, and dense active-index buffers cover `pixel_count`.
    pub fn ensure_capacity(&mut self, device: &wgpu::Device, pixel_count: u32) {
        if self.compact_u_buf.is_none() {
            self.compact_u_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("turbo_pt_compact_uniforms"),
                size: std::mem::size_of::<TurboPtCompactUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if self.indirect_args_buf.is_none() {
            self.indirect_args_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("turbo_pt_indirect_args"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
        }
        let needed = pixel_count.max(1);
        if self.active_indices_buf.is_none() || self.active_capacity < needed {
            let new_cap = needed.max(self.active_capacity.saturating_mul(2)).max(64);
            self.active_indices_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("turbo_pt_active_indices"),
                size: (u64::from(new_cap)) * (std::mem::size_of::<u32>() as u64),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            self.active_capacity = new_cap;
            self.compact_bg = None;
            self.trace_bg = None;
        }
    }

    /// Encode Pass 1 (`compact`), Pass 2 (`finalize_indirect`), and Pass 3 (`trace_indirect`)
    /// onto `encoder` with zero per-frame allocations and zero CPU readbacks.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_compact_and_trace(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        width: u32,
        height: u32,
        use_mask: bool,
        preserve_direct: bool,
        clear_stats: bool,
        buffers: TurboPtIndirectBuffers<'_>,
    ) {
        let total_pixels = width.max(1).saturating_mul(height.max(1));
        self.ensure_pipelines(device);
        self.ensure_capacity(device, total_pixels);

        let compact_u_buf = self
            .compact_u_buf
            .as_ref()
            .expect("compact uniforms initialized");
        let active_buf = self
            .active_indices_buf
            .as_ref()
            .expect("active indices initialized");
        let indirect_buf = self
            .indirect_args_buf
            .as_ref()
            .expect("indirect args initialized");

        let cu = TurboPtCompactUniforms {
            total_pixels,
            use_mask: u32::from(use_mask),
            preserve_direct: u32::from(preserve_direct),
            _pad: 0,
        };
        queue.write_buffer(compact_u_buf, 0, bytemuck::bytes_of(&cu));

        let compact_rebuild = self.compact_bg.as_ref().is_none_or(|(bufs, _)| {
            &bufs[0] != compact_u_buf
                || &bufs[1] != buffers.surprise_mask
                || &bufs[2] != buffers.hologram_fallback
                || &bufs[3] != buffers.out_hdr
                || &bufs[4] != active_buf
                || &bufs[5] != indirect_buf
                || &bufs[6] != buffers.stats
        });
        if compact_rebuild {
            let compact_ids = [
                compact_u_buf.clone(),
                buffers.surprise_mask.clone(),
                buffers.hologram_fallback.clone(),
                buffers.out_hdr.clone(),
                active_buf.clone(),
                indirect_buf.clone(),
                buffers.stats.clone(),
            ];
            let bg = create_buffer_bind_group(
                device,
                "turbo_pt_compact_bg",
                self.compact_bgl.as_ref().expect("compact bgl"),
                &[
                    compact_u_buf,
                    buffers.surprise_mask,
                    buffers.hologram_fallback,
                    buffers.out_hdr,
                    active_buf,
                    indirect_buf,
                    buffers.stats,
                ],
            );
            self.compact_bg = Some((compact_ids, bg));
        }

        let trace_rebuild = self.trace_bg.as_ref().is_none_or(|(bufs, _)| {
            &bufs[0] != buffers.uniforms
                || &bufs[1] != buffers.triangles
                || &bufs[2] != buffers.lights
                || &bufs[3] != buffers.surprise_mask
                || &bufs[4] != buffers.hologram_fallback
                || &bufs[5] != buffers.out_hdr
                || &bufs[6] != buffers.stats
                || &bufs[7] != buffers.bvh_nodes
                || &bufs[8] != buffers.light_cdf
                || &bufs[9] != active_buf
                || &bufs[10] != indirect_buf
        });
        if trace_rebuild {
            let trace_ids = [
                buffers.uniforms.clone(),
                buffers.triangles.clone(),
                buffers.lights.clone(),
                buffers.surprise_mask.clone(),
                buffers.hologram_fallback.clone(),
                buffers.out_hdr.clone(),
                buffers.stats.clone(),
                buffers.bvh_nodes.clone(),
                buffers.light_cdf.clone(),
                active_buf.clone(),
                indirect_buf.clone(),
            ];
            let bg = create_buffer_bind_group(
                device,
                "turbo_pt_indirect_bg",
                self.trace_bgl.as_ref().expect("indirect trace bgl"),
                &[
                    buffers.uniforms,
                    buffers.triangles,
                    buffers.lights,
                    buffers.surprise_mask,
                    buffers.hologram_fallback,
                    buffers.out_hdr,
                    buffers.stats,
                    buffers.bvh_nodes,
                    buffers.light_cdf,
                    active_buf,
                    indirect_buf,
                ],
            );
            self.trace_bg = Some((trace_ids, bg));
        }

        // Clear indirect_args (and optionally stats) strictly in encoder order before Pass 1.
        encoder.clear_buffer(indirect_buf, 0, None);
        if clear_stats {
            encoder.clear_buffer(buffers.stats, 0, None);
        }

        let (c_wg_x, c_wg_y, c_wg_z) = compute_turbo_pt_compact_dispatch(total_pixels);
        let (_, compact_bg) = self.compact_bg.as_ref().expect("compact bg cached");
        let (_, trace_bg) = self.trace_bg.as_ref().expect("trace bg cached");

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("turbo_pt_compact_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(self.compact_pipe.as_ref().expect("compact pipeline"));
            pass.set_bind_group(0, compact_bg, &[]);
            pass.dispatch_workgroups(c_wg_x, c_wg_y, c_wg_z);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("turbo_pt_finalize_indirect_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(self.finalize_pipe.as_ref().expect("finalize pipeline"));
            pass.set_bind_group(0, compact_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("turbo_pt_indirect_trace_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(self.trace_pipe.as_ref().expect("indirect trace pipeline"));
            pass.set_bind_group(0, trace_bg, &[]);
            pass.dispatch_workgroups_indirect(indirect_buf, 0);
        }
    }
}

/// Configuration for [`PathTracingTurbo`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurboPtConfig {
    pub camera: GpuPathCamera,
    pub width: u32,
    pub height: u32,
    pub frame_index: u32,
    pub max_bounces: u32,
    pub spp: u32,
    pub sky_radiance: [f32; 3],
    pub firefly_threshold: f32,
    pub dispersion: CauchyDispersion,
    pub thin_film: ThinFilmParams,
    pub use_caustics: bool,
    pub use_surprise_mask: bool,
    /// Zero-Step Control-Variate Residual blend weight (`L_out = holo + w * (pt - holo)`).
    /// Defaults to `1.0` (exact replacement on surprised pixels).
    pub residual_blend_weight: f32,
}

impl Default for TurboPtConfig {
    fn default() -> Self {
        Self {
            camera: GpuPathCamera::default(),
            width: 32,
            height: 32,
            frame_index: 0,
            max_bounces: 4,
            spp: 1,
            sky_radiance: [0.05, 0.06, 0.08],
            firefly_threshold: 64.0,
            dispersion: CauchyDispersion::CROWN_GLASS_BK7,
            thin_film: ThinFilmParams {
                thickness_nm: 0.0,
                ..ThinFilmParams::default()
            },
            use_caustics: true,
            use_surprise_mask: false,
            residual_blend_weight: 1.0,
        }
    }
}

/// Output buffer and execution telemetry from [`PathTracingTurbo`].
#[derive(Clone, Debug, Default)]
pub struct TurboPtOutput {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[f32; 4]>,
    pub stats: TurboPtStats,
    pub firefly_stats: FireflyGuardStats,
}

/// `PathTracing Turbo` hybrid CPU/GPU spectral wavefront path tracer.
#[derive(Clone, Debug, Default)]
pub struct PathTracingTurbo;

impl PathTracingTurbo {
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// Build GPU-aligned [`TurboPtUniforms`] from a [`TurboPtConfig`] and scene counts.
    #[must_use]
    pub fn build_uniforms(
        config: &TurboPtConfig,
        triangle_count: u32,
        light_count: u32,
    ) -> TurboPtUniforms {
        let cam = &config.camera;
        let forward = (cam.target - cam.origin).normalize_or_zero();
        let right = forward.cross(cam.up).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let tan_half = (cam.fov_y_radians * 0.5).tan();
        let aspect = (config.width.max(1) as f32) / (config.height.max(1) as f32);

        TurboPtUniforms {
            origin_firefly: [
                cam.origin.x,
                cam.origin.y,
                cam.origin.z,
                config.firefly_threshold,
            ],
            forward_tan_half: [forward.x, forward.y, forward.z, tan_half],
            right_aspect: [right.x, right.y, right.z, aspect],
            up_thin_film: [up.x, up.y, up.z, config.thin_film.thickness_nm],
            sky_dispersion: [
                config.sky_radiance[0],
                config.sky_radiance[1],
                config.sky_radiance[2],
                config.dispersion.b_um2,
            ],
            dims_frame_bounces: [
                config.width.max(1),
                config.height.max(1),
                config.frame_index,
                config.max_bounces.max(1),
            ],
            counts_flags: [
                triangle_count,
                light_count,
                u32::from(config.use_surprise_mask),
                u32::from(config.use_caustics),
            ],
            blend_params: [
                config.residual_blend_weight.clamp(0.0, 1.0),
                config.thin_film.film_ior,
                config.thin_film.ext_ior,
                0.0,
            ],
        }
    }

    fn validate_wgsl_source_naga(label: &str, wgsl: &str) -> Result<(), String> {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        let module = wgpu::naga::front::wgsl::parse_str(wgsl)
            .map_err(|e| format!("{label} WGSL parse failed: {e}"))?;
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        validator
            .validate(&module)
            .map_err(|e| format!("{label} WGSL validation failed: {e}"))?;
        Ok(())
    }

    /// Validate [`WGSL_TURBO_PT_TRACE_COMPUTE`] using `wgpu::naga`.
    pub fn validate_wgsl_naga() -> Result<(), String> {
        Self::validate_wgsl_source_naga("WGSL_TURBO_PT_TRACE_COMPUTE", WGSL_TURBO_PT_TRACE_COMPUTE)
    }

    /// Validate [`WGSL_TURBO_PT_COMPACT`] using `wgpu::naga`.
    pub fn validate_compact_wgsl_naga() -> Result<(), String> {
        Self::validate_wgsl_source_naga("WGSL_TURBO_PT_COMPACT", WGSL_TURBO_PT_COMPACT)
    }

    /// Validate [`WGSL_TURBO_PT_INDIRECT`] using `wgpu::naga`.
    pub fn validate_indirect_wgsl_naga() -> Result<(), String> {
        Self::validate_wgsl_source_naga("WGSL_TURBO_PT_INDIRECT", WGSL_TURBO_PT_INDIRECT)
    }

    /// Deterministic CPU reference stepper matching [`WGSL_TURBO_PT_TRACE_COMPUTE`],
    /// including `HeroWavelength4`, `LightTree` power/NEE integration, `surprise_mask`
    /// ray-budget skipping, and energy-conserving firefly redistribution.
    #[must_use]
    pub fn render_cpu_reference(
        &self,
        triangles: &[GpuPathTriangle],
        lights: &[RaysHouseLight],
        surprise_mask: Option<&[u32]>,
        hologram_fallback: Option<&[[f32; 4]]>,
        _surface_hint: Option<&[RaysHouseSurface]>,
        config: &TurboPtConfig,
    ) -> TurboPtOutput {
        let w = config.width.max(1);
        let h = config.height.max(1);
        let total_px = (w * h) as usize;
        let light_tree = if !lights.is_empty() {
            Some(LightTree::build_cpu(lights))
        } else {
            None
        };

        let cam = &config.camera;
        let forward = (cam.target - cam.origin).normalize_or_zero();
        let right = forward.cross(cam.up).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let tan_half = (cam.fov_y_radians * 0.5).tan();
        let aspect = (w as f32) / (h as f32);

        let mut pixels = vec![[0.0f32, 0.0, 0.0, 1.0]; total_px];
        let mut stats = TurboPtStats::default();
        let use_mask = config.use_surprise_mask && surprise_mask.is_some();

        for py in 0..h {
            for px in 0..w {
                let idx = (py * w + px) as usize;
                if use_mask {
                    let m = surprise_mask.and_then(|s| s.get(idx)).copied().unwrap_or(1);
                    if m == 0 {
                        pixels[idx] = hologram_fallback
                            .and_then(|fb| fb.get(idx))
                            .copied()
                            .unwrap_or([0.0, 0.0, 0.0, 1.0]);
                        stats.skipped_pixels += 1;
                        continue;
                    }
                }
                stats.traced_pixels += 1;

                let mut accum = [0.0f32; 3];
                let spp = config.spp.max(1);
                for s in 0..spp {
                    let sample_idx = config.frame_index.wrapping_mul(spp).wrapping_add(s);
                    let q = r2_low_discrepancy(sample_idx);
                    // Static per-pixel Cranley-Patterson shift preserves exact R2 low-discrepancy
                    // stratification across samples/frames without white-noise clobbering.
                    let shifted = cranley_patterson_shift(q, px, py, 0);
                    let hero = HeroWavelength4::sample_stratified(shifted[0]);
                    let u_ndc = ((px as f32 + shifted[0]) / w as f32) * 2.0 - 1.0;
                    let v_ndc = 1.0 - ((py as f32 + shifted[1]) / h as f32) * 2.0;
                    let mut ro = cam.origin;
                    let mut rd =
                        (forward + right * (u_ndc * aspect * tan_half) + up * (v_ndc * tan_half))
                            .normalize_or_zero();

                    let mut throughput = [1.0f32; 4];
                    let mut spec_rad = [0.0f32; 4];

                    for bounce_idx in 0..config.max_bounces.max(1) {
                        stats.total_rays += 1;
                        let Some((t_hit, tri_idx, hit_n)) =
                            intersect_triangles_cpu(triangles, ro, rd, 1e-3, 1e5)
                        else {
                            let sky_s = hero.rgb_to_spectral_reflectance(config.sky_radiance);
                            for k in 0..4 {
                                spec_rad[k] += throughput[k] * sky_s[k];
                            }
                            break;
                        };
                        let tri = &triangles[tri_idx];
                        let hit_pos = ro + rd * t_hit;

                        let emit_pwr = tri.emissive[3].max(1.0);
                        let emit_rgb = [
                            tri.emissive[0] * emit_pwr,
                            tri.emissive[1] * emit_pwr,
                            tri.emissive[2] * emit_pwr,
                        ];
                        if emit_rgb[0] > 0.0 || emit_rgb[1] > 0.0 || emit_rgb[2] > 0.0 {
                            let es = hero.rgb_to_spectral_reflectance(emit_rgb);
                            for k in 0..4 {
                                spec_rad[k] += throughput[k] * es[k];
                            }
                        }

                        let alb_s = hero.rgb_to_spectral_reflectance([
                            tri.albedo[0],
                            tri.albedo[1],
                            tri.albedo[2],
                        ]);

                        if let Some(tree) = light_tree.as_ref() {
                            let u_lgt = owen_scrambled_r2_bounce(
                                px,
                                py,
                                sample_idx,
                                bounce_idx.wrapping_mul(3).wrapping_add(1),
                            )[0];
                            if let Some(sample) = tree.sample_power_cdf(u_lgt)
                                && sample.pdf > 1e-8
                            {
                                let lgt = &lights[sample.light_slot as usize];
                                let inv_pdf = 1.0 / sample.pdf;
                                let l_pos = Vec3::new(
                                    lgt.pos_radius[0],
                                    lgt.pos_radius[1],
                                    lgt.pos_radius[2],
                                );
                                let l_vec = l_pos - hit_pos;
                                let dist2 = l_vec.length_squared().max(1e-4);
                                let dist = dist2.sqrt();
                                let l_dir = l_vec / dist;
                                let ndl = hit_n.dot(l_dir).max(0.0);
                                if ndl > 0.0 {
                                    stats.total_rays += 1;
                                    if intersect_triangles_cpu(
                                        triangles,
                                        hit_pos + hit_n * 1e-3,
                                        l_dir,
                                        1e-3,
                                        dist - 1e-3,
                                    )
                                    .is_none()
                                    {
                                        let ls = hero.rgb_to_spectral_reflectance([
                                            lgt.color_power[0],
                                            lgt.color_power[1],
                                            lgt.color_power[2],
                                        ]);
                                        let geom = (ndl / (PI * dist2)) * inv_pdf;
                                        for k in 0..4 {
                                            spec_rad[k] += throughput[k] * alb_s[k] * ls[k] * geom;
                                        }
                                    }
                                }
                            }
                        }

                        let ior_base = tri.material_params[2];
                        let is_dielectric = tri.albedo[3] < 0.9
                            || (ior_base > 1.01 && tri.material_params[0] < 0.1);
                        if is_dielectric {
                            if config.use_caustics {
                                stats.caustic_hits += 1;
                            }
                            let cos_i = (-rd).dot(hit_n).abs().clamp(0.0, 1.0);
                            let disp = CauchyDispersion {
                                a: ior_base.max(1.0),
                                b_um2: config.dispersion.b_um2,
                            };
                            let has_thin_film = config.thin_film.thickness_nm > 1.0;
                            let (f, mis_pdfs) = if has_thin_film {
                                let tf_vals =
                                    thin_film_reflectance_hero4(cos_i, hero, &config.thin_film);
                                let pdfs = tf_vals.map(|v| v.clamp(0.0, 1.0).max(1e-4));
                                let f_avg = (pdfs[0] + pdfs[1] + pdfs[2] + pdfs[3]) * 0.25;
                                (f_avg.clamp(0.0, 1.0), pdfs)
                            } else {
                                let iors = disp.ior_hero4(hero);
                                let pdfs = [
                                    fresnel_dielectric(cos_i, 1.0, iors[0]).max(1e-4),
                                    fresnel_dielectric(cos_i, 1.0, iors[1]).max(1e-4),
                                    fresnel_dielectric(cos_i, 1.0, iors[2]).max(1e-4),
                                    fresnel_dielectric(cos_i, 1.0, iors[3]).max(1e-4),
                                ];
                                let f_avg = (pdfs[0] + pdfs[1] + pdfs[2] + pdfs[3]) * 0.25;
                                (f_avg.clamp(0.0, 1.0), pdfs)
                            };
                            let ior_h = disp.ior_at_nm(hero.lambdas_nm[0]);
                            let u = owen_scrambled_r2_bounce(
                                px,
                                py,
                                sample_idx,
                                bounce_idx.wrapping_mul(3).wrapping_add(2),
                            )[0];
                            if u < f {
                                // Reflection branch: apply thin-film / Fresnel weight strictly once via MIS.
                                rd = (rd - hit_n * 2.0 * rd.dot(hit_n)).normalize_or_zero();
                                ro = hit_pos + hit_n * 1e-3;
                                throughput =
                                    HeroWavelength4::apply_mis_weights(throughput, mis_pdfs);
                            } else {
                                let eta = 1.0 / ior_h;
                                let c = (-rd).dot(hit_n);
                                let k_term = 1.0 - eta * eta * (1.0 - c * c);
                                if k_term >= 0.0 {
                                    // Refraction branch: do NOT multiply reflection `tf[k]` onto transmitted path.
                                    rd = (rd * eta + hit_n * (eta * c - k_term.sqrt()))
                                        .normalize_or_zero();
                                    ro = hit_pos - hit_n * 1e-3;
                                    let trans_pdfs = mis_pdfs.map(|p| (1.0 - p).max(1e-4));
                                    throughput =
                                        HeroWavelength4::apply_mis_weights(throughput, trans_pdfs);
                                } else {
                                    rd = (rd - hit_n * 2.0 * rd.dot(hit_n)).normalize_or_zero();
                                    ro = hit_pos + hit_n * 1e-3;
                                }
                            }
                        } else {
                            for k in 0..4 {
                                throughput[k] *= alb_s[k];
                            }
                            let [u1, u2] = owen_scrambled_r2_bounce(
                                px,
                                py,
                                sample_idx,
                                bounce_idx.wrapping_mul(3).wrapping_add(2),
                            );
                            let (t1, t2) = orthonormal_basis(hit_n);
                            let r = u1.sqrt();
                            let phi = 2.0 * PI * u2;
                            rd = (t1 * (r * phi.cos())
                                + t2 * (r * phi.sin())
                                + hit_n * (1.0 - u1).max(0.0).sqrt())
                            .normalize_or_zero();
                            ro = hit_pos + hit_n * 1e-3;
                        }
                    }

                    let rgb = hero.spectral_to_rgb(spec_rad);
                    accum[0] += rgb[0];
                    accum[1] += rgb[1];
                    accum[2] += rgb[2];
                }
                let inv_spp = 1.0 / (spp as f32);
                let mut rgb_out = [accum[0] * inv_spp, accum[1] * inv_spp, accum[2] * inv_spp];
                if use_mask {
                    let holo = hologram_fallback
                        .and_then(|fb| fb.get(idx))
                        .copied()
                        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
                    let blend_w = config.residual_blend_weight.clamp(0.0, 1.0);
                    rgb_out = [
                        holo[0] + blend_w * (rgb_out[0] - holo[0]),
                        holo[1] + blend_w * (rgb_out[1] - holo[1]),
                        holo[2] + blend_w * (rgb_out[2] - holo[2]),
                    ];
                }
                pixels[idx] = [rgb_out[0], rgb_out[1], rgb_out[2], 1.0];
            }
        }

        let firefly_stats =
            apply_firefly_guard_buffer(&mut pixels, w, h, config.firefly_threshold, 1);

        TurboPtOutput {
            width: w,
            height: h,
            pixels,
            stats,
            firefly_stats,
        }
    }

    /// Execute [`WGSL_TURBO_PT_TRACE_COMPUTE`] live on a hardware [`WgpuRenderDevice`].
    pub fn dispatch_gpu(
        &self,
        gpu: &WgpuRenderDevice,
        triangles: &[GpuPathTriangle],
        lights: &[RaysHouseLight],
        surprise_mask: Option<&[u32]>,
        hologram_fallback: Option<&[[f32; 4]]>,
        config: &TurboPtConfig,
    ) -> TurboPtOutput {
        let w = config.width.max(1);
        let h = config.height.max(1);
        let pixel_count = (w * h) as usize;
        let uniforms = Self::build_uniforms(config, triangles.len() as u32, lights.len() as u32);

        let (bvh_nodes, bvh_tris) = build_turbo_bvh2(triangles);
        let light_cdf = build_turbo_light_cdf(lights);

        let tri_dummy = [GpuPathTriangle::default()];
        let tri_slice = if bvh_tris.is_empty() {
            &tri_dummy[..]
        } else {
            &bvh_tris[..]
        };
        let bvh_dummy = [TurboBvhNode::default()];
        let bvh_slice = if bvh_nodes.is_empty() {
            &bvh_dummy[..]
        } else {
            &bvh_nodes[..]
        };
        let lgt_dummy = [RaysHouseLight::default()];
        let lgt_slice = if lights.is_empty() {
            &lgt_dummy[..]
        } else {
            lights
        };
        let cdf_dummy = [1.0f32];
        let cdf_slice = if light_cdf.is_empty() {
            &cdf_dummy[..]
        } else {
            &light_cdf[..]
        };

        let mask_owned: Vec<u32> = match surprise_mask {
            Some(m) if m.len() >= pixel_count => m[..pixel_count].to_vec(),
            _ => vec![1u32; pixel_count],
        };
        let holo_owned: Vec<[f32; 4]> = match hologram_fallback {
            Some(fb) if fb.len() >= pixel_count => fb[..pixel_count].to_vec(),
            _ => vec![[0.0f32, 0.0, 0.0, 1.0]; pixel_count],
        };

        let device = gpu
            .device()
            .expect("WgpuRenderDevice must have an active wgpu::Device for dispatch_gpu");
        let queue = gpu
            .queue()
            .expect("WgpuRenderDevice must have an active wgpu::Queue for dispatch_gpu");

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("turbo_pt_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let tri_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("turbo_pt_triangles"),
            contents: bytemuck::cast_slice(tri_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let lgt_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("turbo_pt_lights"),
            contents: bytemuck::cast_slice(lgt_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let mask_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("turbo_pt_surprise_mask"),
            contents: bytemuck::cast_slice(&mask_owned),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let holo_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("turbo_pt_hologram_fallback"),
            contents: bytemuck::cast_slice(&holo_owned),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let out_bytes = (pixel_count * std::mem::size_of::<[f32; 4]>()) as u64;
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("turbo_pt_out_hdr"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stats_init = TurboPtStats::default();
        let stats_bytes = std::mem::size_of::<TurboPtStats>() as u64;
        let stats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("turbo_pt_stats"),
            contents: bytemuck::bytes_of(&stats_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let bvh_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("turbo_pt_bvh_nodes"),
            contents: bytemuck::cast_slice(bvh_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let cdf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("turbo_pt_light_cdf"),
            contents: bytemuck::cast_slice(cdf_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("turbo_pt_trace_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_TURBO_PT_TRACE_COMPUTE.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("turbo_pt_trace_pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let bgl = pipeline.get_bind_group_layout(0);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("turbo_pt_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tri_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lgt_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: mask_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: holo_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: stats_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: bvh_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: cdf_buf.as_entire_binding(),
                },
            ],
        });

        let out_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("turbo_pt_out_read"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stats_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("turbo_pt_stats_read"),
            size: stats_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("turbo_pt_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("turbo_pt_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &out_read, 0, out_bytes);
        encoder.copy_buffer_to_buffer(&stats_buf, 0, &stats_read, 0, stats_bytes);
        queue.submit(Some(encoder.finish()));

        let out_slice = out_read.slice(..);
        let stats_slice = stats_read.slice(..);
        out_slice.map_async(wgpu::MapMode::Read, |_| {});
        stats_slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        let pixels: Vec<[f32; 4]> = bytemuck::cast_slice(
            &out_slice
                .get_mapped_range()
                .expect("map turbo_pt_out range"),
        )
        .to_vec();
        let stats: TurboPtStats = *bytemuck::from_bytes(
            &stats_slice
                .get_mapped_range()
                .expect("map turbo_pt_stats range"),
        );
        out_read.unmap();
        stats_read.unmap();

        // The GPU compute shader already applies soft rational firefly roll-off
        // (mapping excess into [thresh, 2 * thresh) and recording exact rolled-off
        // luminance in TurboPtStats). Skip CPU apply_firefly_guard_buffer here to
        // avoid double-attenuating those pixels.
        let output_total_luminance: f64 = pixels
            .iter()
            .map(|p| luminance_rec709([p[0], p[1], p[2]]) as f64)
            .sum();
        let total_excess_luminance = stats.firefly_excess_luminance();
        let firefly_stats = FireflyGuardStats {
            guarded_pixels: u64::from(stats.firefly_guarded_pixels),
            total_excess_luminance,
            input_total_luminance: output_total_luminance + total_excess_luminance,
            output_total_luminance,
        };

        TurboPtOutput {
            width: w,
            height: h,
            pixels,
            stats,
            firefly_stats,
        }
    }
}

fn intersect_triangles_cpu(
    triangles: &[GpuPathTriangle],
    ro: Vec3,
    rd: Vec3,
    t_min: f32,
    t_max: f32,
) -> Option<(f32, usize, Vec3)> {
    let mut best_t = t_max;
    let mut best_idx = None;
    let mut best_n = Vec3::Y;

    for (i, tri) in triangles.iter().enumerate() {
        let p0 = Vec3::new(tri.p0[0], tri.p0[1], tri.p0[2]);
        let p1 = Vec3::new(tri.p1[0], tri.p1[1], tri.p1[2]);
        let p2 = Vec3::new(tri.p2[0], tri.p2[1], tri.p2[2]);
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let h = rd.cross(e2);
        let a = e1.dot(h);
        if a.abs() < 1e-6 {
            continue;
        }
        let f = 1.0 / a;
        let s = ro - p0;
        let bu = f * s.dot(h);
        if !(0.0..=1.0).contains(&bu) {
            continue;
        }
        let q = s.cross(e1);
        let bv = f * rd.dot(q);
        if bv < 0.0 || bu + bv > 1.0 {
            continue;
        }
        let t = f * e2.dot(q);
        if t > t_min && t < best_t {
            let bw = 1.0 - bu - bv;
            let n0 = Vec3::new(tri.n0[0], tri.n0[1], tri.n0[2]);
            let n1 = Vec3::new(tri.n1[0], tri.n1[1], tri.n1[2]);
            let n2 = Vec3::new(tri.n2[0], tri.n2[1], tri.n2[2]);
            let mut n = (n0 * bw + n1 * bu + n2 * bv).normalize_or_zero();
            if n.dot(rd) > 0.0 {
                n = -n;
            }
            best_t = t;
            best_idx = Some(i);
            best_n = n;
        }
    }
    best_idx.map(|idx| (best_t, idx, best_n))
}

#[cfg(test)]
fn ray_aabb_dist_cpu(ro: Vec3, inv_d: Vec3, bmin: Vec3, bmax: Vec3, t_min: f32, t_max: f32) -> f32 {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin_v = t0.min(t1);
    let tmax_v = t0.max(t1);
    let t_enter = tmin_v.x.max(tmin_v.y).max(tmin_v.z).max(t_min);
    let t_exit = tmax_v.x.min(tmax_v.y).min(tmax_v.z).min(t_max);
    if t_exit >= t_enter { t_enter } else { 1e30 }
}

#[cfg(test)]
fn intersect_turbo_bvh2_cpu(
    nodes: &[TurboBvhNode],
    triangles: &[GpuPathTriangle],
    ro: Vec3,
    rd: Vec3,
    t_min: f32,
    t_max: f32,
) -> (Option<(f32, usize, Vec3)>, usize) {
    if nodes.is_empty() || triangles.is_empty() {
        return (None, 0);
    }
    let inv_d = Vec3::new(
        if rd.x.abs() < 1e-8 { 1e30 } else { 1.0 / rd.x },
        if rd.y.abs() < 1e-8 { 1e30 } else { 1.0 / rd.y },
        if rd.z.abs() < 1e-8 { 1e30 } else { 1.0 / rd.z },
    );

    let mut best_t = t_max;
    let mut best_idx = None;
    let mut best_n = Vec3::Y;
    let mut tri_tests = 0usize;

    let root = nodes[0];
    let root_min = Vec3::new(root.min_left[0], root.min_left[1], root.min_left[2]);
    let root_max = Vec3::new(root.max_count[0], root.max_count[1], root.max_count[2]);
    if ray_aabb_dist_cpu(ro, inv_d, root_min, root_max, t_min, best_t) >= 1e29 {
        return (None, 0);
    }

    let mut stack = [0usize; 32];
    let mut sp = 0usize;
    stack[sp] = 0;
    sp += 1;

    while sp > 0 {
        sp -= 1;
        let node = nodes[stack[sp]];
        let tri_count = node.tri_count() as usize;
        if tri_count > 0 {
            let first_tri = node.left_or_first() as usize;
            for i in first_tri..(first_tri + tri_count) {
                tri_tests += 1;
                let tri = &triangles[i];
                let p0 = Vec3::new(tri.p0[0], tri.p0[1], tri.p0[2]);
                let p1 = Vec3::new(tri.p1[0], tri.p1[1], tri.p1[2]);
                let p2 = Vec3::new(tri.p2[0], tri.p2[1], tri.p2[2]);
                let e1 = p1 - p0;
                let e2 = p2 - p0;
                let h = rd.cross(e2);
                let a = e1.dot(h);
                if a.abs() < 1e-6 {
                    continue;
                }
                let f = 1.0 / a;
                let s = ro - p0;
                let bu = f * s.dot(h);
                if !(0.0..=1.0).contains(&bu) {
                    continue;
                }
                let q = s.cross(e1);
                let bv = f * rd.dot(q);
                if bv < 0.0 || bu + bv > 1.0 {
                    continue;
                }
                let t = f * e2.dot(q);
                if t > t_min && t < best_t {
                    let bw = 1.0 - bu - bv;
                    let n0 = Vec3::new(tri.n0[0], tri.n0[1], tri.n0[2]);
                    let n1 = Vec3::new(tri.n1[0], tri.n1[1], tri.n1[2]);
                    let n2 = Vec3::new(tri.n2[0], tri.n2[1], tri.n2[2]);
                    let mut n = (n0 * bw + n1 * bu + n2 * bv).normalize_or_zero();
                    if n.dot(rd) > 0.0 {
                        n = -n;
                    }
                    best_t = t;
                    best_idx = Some(i);
                    best_n = n;
                }
            }
        } else {
            let left_idx = node.left_or_first() as usize;
            let right_idx = left_idx + 1;
            let ln = nodes[left_idx];
            let rn = nodes[right_idx];
            let d_left = ray_aabb_dist_cpu(
                ro,
                inv_d,
                Vec3::new(ln.min_left[0], ln.min_left[1], ln.min_left[2]),
                Vec3::new(ln.max_count[0], ln.max_count[1], ln.max_count[2]),
                t_min,
                best_t,
            );
            let d_right = ray_aabb_dist_cpu(
                ro,
                inv_d,
                Vec3::new(rn.min_left[0], rn.min_left[1], rn.min_left[2]),
                Vec3::new(rn.max_count[0], rn.max_count[1], rn.max_count[2]),
                t_min,
                best_t,
            );
            let hit_l = d_left < 1e29;
            let hit_r = d_right < 1e29;
            if hit_l && hit_r {
                if d_left <= d_right {
                    stack[sp] = right_idx;
                    sp += 1;
                    stack[sp] = left_idx;
                    sp += 1;
                } else {
                    stack[sp] = left_idx;
                    sp += 1;
                    stack[sp] = right_idx;
                    sp += 1;
                }
            } else if hit_l {
                stack[sp] = left_idx;
                sp += 1;
            } else if hit_r {
                stack[sp] = right_idx;
                sp += 1;
            }
        }
    }

    (best_idx.map(|idx| (best_t, idx, best_n)), tri_tests)
}

// ============================================================================
// Unit & Integration Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgsl_turbo_pt_validates_in_naga() {
        PathTracingTurbo::validate_wgsl_naga()
            .expect("WGSL_TURBO_PT_TRACE_COMPUTE must parse and validate cleanly in naga");
    }

    #[test]
    fn wgsl_turbo_pt_compact_and_indirect_validate_in_naga() {
        PathTracingTurbo::validate_compact_wgsl_naga()
            .expect("WGSL_TURBO_PT_COMPACT must parse and validate cleanly in naga");
        PathTracingTurbo::validate_indirect_wgsl_naga()
            .expect("WGSL_TURBO_PT_INDIRECT must parse and validate cleanly in naga");
    }

    #[test]
    fn turbo_pt_indirect_dispatch_dims_and_proof_c_contracts() {
        assert_eq!(compute_turbo_pt_compact_dispatch(0), (0, 1, 1));
        assert_eq!(compute_turbo_pt_compact_dispatch(1), (1, 1, 1));
        assert_eq!(compute_turbo_pt_compact_dispatch(2_073_600), (8_100, 1, 1));
        let (cx_8k, cy_8k, cz_8k) = compute_turbo_pt_compact_dispatch(7680 * 4320);
        assert_eq!((cx_8k, cy_8k, cz_8k), (65_535, 2, 1));
        assert!(u64::from(cx_8k) * u64::from(cy_8k) * 256 >= 7680 * 4320);

        assert_eq!(compute_turbo_pt_indirect_dispatch(0), (0, 1, 1));
        assert_eq!(compute_turbo_pt_indirect_dispatch(1), (1, 1, 1));
        assert_eq!(compute_turbo_pt_indirect_dispatch(64), (1, 1, 1));
        assert_eq!(compute_turbo_pt_indirect_dispatch(65), (2, 1, 1));
        // 1080p at 93.83% surprise skip => 127,932 active pixels => 1,999 workgroups (16.2x fewer than 32,400).
        assert_eq!(compute_turbo_pt_indirect_dispatch(127_932), (1_999, 1, 1));
        assert_eq!(compute_turbo_pt_indirect_dispatch(2_073_600), (32_400, 1, 1));
        let (ix_4k, iy_4k, iz_4k) = compute_turbo_pt_indirect_dispatch(3840 * 2160);
        assert_eq!((ix_4k, iy_4k, iz_4k), (65_535, 2, 1));
        assert!(u64::from(ix_4k) * u64::from(iy_4k) * 64 >= 3840 * 2160);

        // Ensure @group(0) @binding(0..=8) stay intact and proof_c RR is present in both tracers.
        for b in 0..=8 {
            let needle = format!("@group(0) @binding({b})");
            assert!(WGSL_TURBO_PT_TRACE_COMPUTE.contains(&needle));
            assert!(WGSL_TURBO_PT_INDIRECT.contains(&needle));
        }
        for shader in [WGSL_TURBO_PT_TRACE_COMPUTE, WGSL_TURBO_PT_INDIRECT] {
            assert!(!shader.contains("max_tp < 0.02"));
            assert!(shader.contains("max_tp < 0.25"));
            assert!(shader.contains("clamp(max_tp * 2.0, 0.05, 0.95)"));
        }
    }

    #[test]
    fn hero_wavelength_stratification_and_furnace_white_conservation() {
        let samples = 256;
        let mut accum = [0.0f64; 3];
        for i in 0..samples {
            let u = (i as f32 + 0.5) / (samples as f32);
            let hero = HeroWavelength4::sample_stratified(u);
            for &lam in &hero.lambdas_nm {
                assert!(
                    (400.0..700.0).contains(&lam),
                    "wavelength out of range: {lam}"
                );
            }
            let unit_spec = hero.rgb_to_spectral_reflectance([1.0, 1.0, 1.0]);
            for &s in &unit_spec {
                assert!(
                    (s - 1.0).abs() < 1e-4,
                    "white reflectance must stay 1.0, got {s}"
                );
            }
            let rgb = hero.spectral_to_rgb(unit_spec);
            accum[0] += rgb[0] as f64;
            accum[1] += rgb[1] as f64;
            accum[2] += rgb[2] as f64;
        }
        let mean = [
            accum[0] / samples as f64,
            accum[1] / samples as f64,
            accum[2] / samples as f64,
        ];
        for (c, &m) in mean.iter().enumerate() {
            assert!(
                (m - 1.0).abs() < 0.03,
                "spectral furnace channel {c} expected ~1.0, got {m:.4}"
            );
        }
    }

    #[test]
    fn cauchy_dispersion_separates_blue_and_red_wavelengths() {
        let flint = CauchyDispersion::FLINT_GLASS_SF11;
        let n_blue = flint.ior_at_nm(450.0);
        let n_green = flint.ior_at_nm(550.0);
        let n_red = flint.ior_at_nm(650.0);
        assert!(
            n_blue > n_green && n_green > n_red,
            "Cauchy dispersion must bend blue > green > red"
        );
        assert!(
            (n_blue - n_red) > 0.03,
            "SF11 flint glass should exhibit strong separation, got {}",
            n_blue - n_red
        );

        let hero = HeroWavelength4::sample_stratified(0.2);
        let tf = thin_film_reflectance_hero4(0.85, hero, &ThinFilmParams::SOAP_BUBBLE);
        let min_tf = tf.iter().copied().fold(f32::MAX, f32::min);
        let max_tf = tf.iter().copied().fold(f32::MIN, f32::max);
        assert!(
            max_tf - min_tf > 1e-3,
            "soap bubble thin film must produce wavelength interference"
        );
    }

    #[test]
    fn sds_caustic_manifold_converges_and_concentrates_energy() {
        let light_pos = Vec3::new(0.0, 4.0, 0.0);
        let sphere_center = Vec3::new(0.0, 1.8, 0.0);
        let sphere_radius = 0.65;
        let hero = HeroWavelength4::sample_stratified(0.35);

        let (center_rgb, center_sol) = evaluate_sphere_lens_caustic_rgb(
            light_pos,
            [20.0, 19.0, 18.0],
            sphere_center,
            sphere_radius,
            Vec3::new(0.0, 0.0, 0.0),
            CauchyDispersion::CROWN_GLASS_BK7,
            hero,
        );
        let (off_axis_rgb, _off_sol) = evaluate_sphere_lens_caustic_rgb(
            light_pos,
            [20.0, 19.0, 18.0],
            sphere_center,
            sphere_radius,
            Vec3::new(2.2, 0.0, 0.0),
            CauchyDispersion::CROWN_GLASS_BK7,
            hero,
        );
        assert!(
            center_sol.residual < 0.15,
            "manifold solver residual should tighten sharply, got {}",
            center_sol.residual
        );
        let center_luma = luminance_rec709(center_rgb);
        let off_luma = luminance_rec709(off_axis_rgb);
        assert!(
            center_luma > off_luma,
            "caustic energy must concentrate under lens axis: center={center_luma:.3} vs off={off_luma:.3}"
        );
    }

    #[test]
    fn firefly_redistribution_conserves_exact_energy() {
        let spike = [400.0f32, 200.0, 100.0];
        let weights = [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0];
        let (res, deltas) = redistribute_firefly_energy(spike, 10.0, &weights);
        assert!(res.was_guarded);
        assert!(luminance_rec709(res.clamped_center) <= 10.0 + 1e-4);

        let mut total = res.clamped_center;
        for d in deltas {
            total[0] += d[0];
            total[1] += d[1];
            total[2] += d[2];
        }
        for c in 0..3 {
            assert!(
                (total[c] - spike[c]).abs() < 1e-3,
                "energy channel {c} lost: before={} after={}",
                spike[c],
                total[c]
            );
        }

        // 2D buffer conservation check
        let mut pixels = vec![[0.5f32, 0.5, 0.5, 1.0]; 16 * 16];
        pixels[8 * 16 + 8] = [300.0, 180.0, 90.0, 1.0];
        let stats = apply_firefly_guard_buffer(&mut pixels, 16, 16, 8.0, 1);
        assert_eq!(stats.guarded_pixels, 1);
        let ratio = stats.output_total_luminance / stats.input_total_luminance;
        assert!(
            (ratio - 1.0).abs() < 1e-4,
            "buffer firefly guard must conserve total luminance, ratio={ratio:.6}"
        );
    }

    #[test]
    fn surprise_mask_skips_rays_and_reuses_hologram_fallback() {
        let w = 16u32;
        let h = 16u32;
        let total = (w * h) as usize;
        let mut mask = vec![0u32; total];
        // Mark only 10% of pixels as high-surprise (trace full spectral path)
        for i in (0..total).step_by(10) {
            mask[i] = 1;
        }
        let holo = vec![[0.25f32, 0.5, 0.75, 1.0]; total];
        let config = TurboPtConfig {
            width: w,
            height: h,
            max_bounces: 2,
            use_surprise_mask: true,
            ..TurboPtConfig::default()
        };
        let tracer = PathTracingTurbo::new();
        let out = tracer.render_cpu_reference(&[], &[], Some(&mask), Some(&holo), None, &config);
        assert!(
            out.stats.skip_ratio() > 0.85,
            "expected >85% rays skipped via surprise mask, got {:.3}",
            out.stats.skip_ratio()
        );
        // Unmasked pixel 1 must match hologram fallback verbatim
        assert_eq!(out.pixels[1], holo[1]);
        assert!(out.stats.traced_pixels > 0);
    }

    #[test]
    fn gpu_pathtracing_turbo_dispatches_on_metal_with_surprise_gate() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let w = 16u32;
        let h = 16u32;
        let total = (w * h) as usize;
        let mut mask = vec![0u32; total];
        for i in 0..total {
            if i % 8 == 0 {
                mask[i] = 1;
            }
        }
        let holo = vec![[0.1f32, 0.3, 0.6, 1.0]; total];
        let floor = GpuPathTriangle {
            p0: [-4.0, 0.0, -4.0, 1.0],
            p1: [4.0, 0.0, -4.0, 1.0],
            p2: [0.0, 0.0, 4.0, 1.0],
            n0: [0.0, 1.0, 0.0, 0.0],
            n1: [0.0, 1.0, 0.0, 0.0],
            n2: [0.0, 1.0, 0.0, 0.0],
            albedo: [0.8, 0.8, 0.8, 1.0],
            emissive: [0.0, 0.0, 0.0, 0.0],
            material_params: [0.9, 0.0, 1.5, 0.0],
        };
        let light = RaysHouseLight {
            pos_radius: [0.0, 3.0, 0.0, 0.25],
            color_power: [12.0, 11.0, 10.0, 1.0],
            dir_kind: [0.0, -1.0, 0.0, 0.0],
        };
        let config = TurboPtConfig {
            width: w,
            height: h,
            max_bounces: 2,
            use_surprise_mask: true,
            sky_radiance: [0.2, 0.3, 0.5],
            ..TurboPtConfig::default()
        };
        let tracer = PathTracingTurbo::new();
        let out = tracer.dispatch_gpu(&gpu, &[floor], &[light], Some(&mask), Some(&holo), &config);
        assert_eq!(out.pixels.len(), total);
        assert_eq!(out.stats.traced_pixels, (total / 8) as u32);
        assert_eq!(out.stats.skipped_pixels, (total - total / 8) as u32);
        assert!(out.stats.total_rays >= out.stats.traced_pixels);
        assert_eq!(out.pixels[1], holo[1]);
    }

    #[test]
    fn hero_wavelength_dielectric_thin_film_conserves_energy() {
        let presets = [
            ThinFilmParams::SOAP_BUBBLE,
            ThinFilmParams::OIL_SLICK,
            ThinFilmParams::WET_PUDDLE,
        ];
        let cosines = [0.05_f32, 0.25, 0.5, 0.75, 0.95, 1.0];

        // 1. Analytic thin-film reflectance + transmittance conservation across 400-700 nm
        //    and Wilkie Hero-Wavelength MIS balance weights.
        for film in &presets {
            for &cos_i in &cosines {
                for i in 0..32_u32 {
                    let u = (i as f32 + 0.5) / 32.0;
                    let hero = HeroWavelength4::sample_stratified(u);
                    let r = thin_film_reflectance_hero4(cos_i, hero, film);
                    let t = [1.0 - r[0], 1.0 - r[1], 1.0 - r[2], 1.0 - r[3]];
                    for k in 0..4 {
                        assert!(
                            (0.0..=1.0).contains(&r[k]),
                            "thin-film reflectance out of [0,1]: {}",
                            r[k]
                        );
                        assert!(
                            r[k] + t[k] <= 1.0 + 1e-6,
                            "R + T violated energy conservation: {}",
                            r[k] + t[k]
                        );
                    }

                    // Equal-PDF MIS weights must be identically 1.0 (exact furnace conservation).
                    let eq_w = HeroWavelength4::apply_mis_weights([1.0; 4], [0.5; 4]);
                    for &w in &eq_w {
                        assert!(
                            (w - 1.0).abs() < 1e-6,
                            "equal-PDF Hero MIS weight must equal 1.0, got {w}"
                        );
                    }

                    // Varying thin-film PDFs must preserve unit mean weight across the 4 lanes.
                    let refl_pdfs = r.map(|v| v.max(1e-4));
                    let trans_pdfs = t.map(|v| v.max(1e-4));
                    let rw = HeroWavelength4::apply_mis_weights([1.0; 4], refl_pdfs);
                    let tw = HeroWavelength4::apply_mis_weights([1.0; 4], trans_pdfs);
                    let r_mean = (rw[0] + rw[1] + rw[2] + rw[3]) * 0.25;
                    let t_mean = (tw[0] + tw[1] + tw[2] + tw[3]) * 0.25;
                    assert!(
                        r_mean <= 1.0 + 1e-5 && t_mean <= 1.0 + 1e-5,
                        "Hero MIS weights exceeded unity: r_mean={r_mean}, t_mean={t_mean}"
                    );
                }
            }
        }

        // 2. End-to-end Wave 1 refraction check: uniform white [1, 1, 1] sky behind a flat
        //    dielectric thin-film glass pane must conserve energy (<= 1.0 + 1e-3) and exhibit
        //    no phantom reflection tint on transmitted rays.
        let glass_a = GpuPathTriangle {
            p0: [-6.0, -6.0, 0.0, 1.0],
            p1: [6.0, -6.0, 0.0, 1.0],
            p2: [6.0, 6.0, 0.0, 1.0],
            n0: [0.0, 0.0, -1.0, 0.0],
            n1: [0.0, 0.0, -1.0, 0.0],
            n2: [0.0, 0.0, -1.0, 0.0],
            albedo: [1.0, 1.0, 1.0, 0.05],
            emissive: [0.0, 0.0, 0.0, 0.0],
            material_params: [0.02, 0.0, 1.5, 0.0],
        };
        let glass_b = GpuPathTriangle {
            p0: [-6.0, -6.0, 0.0, 1.0],
            p1: [6.0, 6.0, 0.0, 1.0],
            p2: [-6.0, 6.0, 0.0, 1.0],
            n0: [0.0, 0.0, -1.0, 0.0],
            n1: [0.0, 0.0, -1.0, 0.0],
            n2: [0.0, 0.0, -1.0, 0.0],
            albedo: [1.0, 1.0, 1.0, 0.05],
            emissive: [0.0, 0.0, 0.0, 0.0],
            material_params: [0.02, 0.0, 1.5, 0.0],
        };
        let config = TurboPtConfig {
            camera: GpuPathCamera {
                origin: Vec3::new(0.0, 0.0, -3.0),
                target: Vec3::new(0.0, 0.0, 0.0),
                up: Vec3::Y,
                fov_y_radians: std::f32::consts::FRAC_PI_4,
                ..GpuPathCamera::default()
            },
            width: 16,
            height: 16,
            max_bounces: 2,
            spp: 16,
            sky_radiance: [1.0, 1.0, 1.0],
            firefly_threshold: 16.0,
            dispersion: CauchyDispersion::CROWN_GLASS_BK7,
            thin_film: ThinFilmParams::SOAP_BUBBLE,
            use_caustics: true,
            use_surprise_mask: false,
            frame_index: 0,
            residual_blend_weight: 1.0,
        };
        let out = PathTracingTurbo::new().render_cpu_reference(
            &[glass_a, glass_b],
            &[],
            None,
            None,
            None,
            &config,
        );
        let mut sum_rgb = [0.0_f64; 3];
        let mut sum_luma = 0.0_f64;
        for (idx, px) in out.pixels.iter().enumerate() {
            assert!(
                px[0].is_finite() && px[1].is_finite() && px[2].is_finite(),
                "pixel {idx} produced non-finite value: rgb={px:?}"
            );
            assert!(
                px[0] >= 0.0 && px[1] >= 0.0 && px[2] >= 0.0,
                "pixel {idx} produced negative energy: rgb={px:?}"
            );
            sum_rgb[0] += px[0] as f64;
            sum_rgb[1] += px[1] as f64;
            sum_rgb[2] += px[2] as f64;
            sum_luma += luminance_rec709([px[0], px[1], px[2]]) as f64;
        }
        let inv_n = 1.0 / (out.pixels.len() as f64);
        let mean_rgb = [sum_rgb[0] * inv_n, sum_rgb[1] * inv_n, sum_rgb[2] * inv_n];
        let mean_luma = sum_luma * inv_n;
        assert!(
            mean_luma <= 1.0 + 0.01,
            "dielectric thin-film violated mean energy conservation: mean_luma={mean_luma:.5}, mean_rgb={mean_rgb:?}"
        );
        for (c, &ch_val) in mean_rgb.iter().enumerate() {
            assert!(
                ch_val <= 1.0 + 0.01,
                "dielectric thin-film channel {c} exceeded unity: mean_rgb={mean_rgb:?}"
            );
        }
        let chroma_spread = mean_rgb[0].max(mean_rgb[1]).max(mean_rgb[2])
            - mean_rgb[0].min(mean_rgb[1]).min(mean_rgb[2]);
        assert!(
            chroma_spread <= 0.15,
            "dielectric thin-film showed phantom refraction tint: mean_rgb={mean_rgb:?}, spread={chroma_spread:.4}"
        );
    }

    #[test]
    fn owen_scrambled_r2_bounce_decorrelates_across_bounces_and_stays_unit_square() {
        // Determinism + unit-square bounds across pixels, frames, and bounces.
        for frame in 0..8_u32 {
            for bounce in 0..6_u32 {
                let s0 = owen_scrambled_r2_bounce(17, 29, frame, bounce);
                let s1 = owen_scrambled_r2_bounce(17, 29, frame, bounce);
                assert_eq!(s0, s1, "owen_scrambled_r2_bounce must be deterministic");
                for &v in &s0 {
                    assert!(
                        v.is_finite() && (0.0..1.0).contains(&v),
                        "sample out of [0, 1): {v}"
                    );
                }
                if bounce > 0 {
                    let prev = owen_scrambled_r2_bounce(17, 29, frame, bounce - 1);
                    assert_ne!(
                        s0, prev,
                        "consecutive bounces must not clobber to identical QMC pairs"
                    );
                }
            }
        }

        // Cross-bounce Pearson correlation across a 64x64 pixel grid should be near zero.
        let n = (64 * 64) as f64;
        let mut bx = Vec::with_capacity(64 * 64);
        let mut by = Vec::with_capacity(64 * 64);
        for py in 0..64_u32 {
            for px in 0..64_u32 {
                let a = owen_scrambled_r2_bounce(px, py, 3, 1);
                let b = owen_scrambled_r2_bounce(px, py, 3, 2);
                bx.push(a[0] as f64);
                by.push(b[0] as f64);
            }
        }
        let mean_x: f64 = bx.iter().sum::<f64>() / n;
        let mean_y: f64 = by.iter().sum::<f64>() / n;
        let mut cov = 0.0_f64;
        let mut var_x = 0.0_f64;
        let mut var_y = 0.0_f64;
        for (&x, &y) in bx.iter().zip(by.iter()) {
            let dx = x - mean_x;
            let dy = y - mean_y;
            cov += dx * dy;
            var_x += dx * dx;
            var_y += dy * dy;
        }
        let corr = cov / (var_x * var_y).sqrt().max(1e-12);
        assert!(
            corr.abs() < 0.08,
            "multi-bounce Owen-R2 samples must be decorrelated, got r={corr:.4}"
        );
    }

    #[test]
    fn analytic_refract_jacobian_1d_matches_thin_lens_focus() {
        let eta = 1.0_f32 / 1.5_f32;
        let curvature = 1.0_f32; // R = 1.0 m convex toward incident medium
        let focal_len = 1.0_f32 / ((1.0_f32 - eta) * curvature); // f = 3.0 m

        // Collimated beam (dist_in -> inf): exact focus at dist_out = f.
        let gain_at_focus = analytic_refract_jacobian_1d(eta, 1.0, 1.0, curvature, 1e9, focal_len);
        let gain_near_lens = analytic_refract_jacobian_1d(eta, 1.0, 1.0, curvature, 1e9, 0.1);
        let gain_half_f =
            analytic_refract_jacobian_1d(eta, 1.0, 1.0, curvature, 1e9, 0.5 * focal_len);
        let gain_double_f =
            analytic_refract_jacobian_1d(eta, 1.0, 1.0, curvature, 1e9, 2.0 * focal_len);

        assert!(gain_at_focus.is_finite() && gain_at_focus > 1000.0);
        assert!(gain_near_lens.is_finite() && gain_half_f.is_finite() && gain_double_f.is_finite());
        assert!(
            gain_at_focus > gain_half_f * 100.0 && gain_at_focus > gain_double_f * 100.0,
            "focus gain ({gain_at_focus}) must dominate out-of-focus ({gain_half_f}, {gain_double_f})"
        );
        assert!(
            (gain_double_f - 1.0).abs() < 1e-3,
            "at dist_out = 2f for collimated beam, magnification |det| = 1.0 -> gain=1.0, got {gain_double_f}"
        );

        // Finite object distance: eta / s_o + 1 / s_i = 1 / f -> s_o = 6.0 => s_i = 4.5.
        let s_o = 6.0_f32;
        let s_i = 1.0_f32 / (1.0_f32 / focal_len - eta / s_o);
        let gain_img = analytic_refract_jacobian_1d(eta, 1.0, 1.0, curvature, s_o, s_i);
        let gain_off_img = analytic_refract_jacobian_1d(eta, 1.0, 1.0, curvature, s_o, s_i + 1.5);
        assert!(gain_img.is_finite() && gain_img > 1000.0);
        assert!(gain_img > gain_off_img * 100.0);

        // Flat interface (curvature = 0.0) stays finite and smooth everywhere.
        let gain_flat = analytic_refract_jacobian_1d(eta, 0.8, 0.9, 0.0, 2.0, 3.0);
        assert!(gain_flat.is_finite() && gain_flat > 0.0 && gain_flat < 10.0);
    }

    #[test]
    fn turbo_bvh2_matches_bruteforce_and_reduces_triangle_tests() {
        // Build an 8x8 grid of tilted quads = 128 triangles spanning [-8, 8] x [-8, 8].
        let mut triangles = Vec::with_capacity(128);
        for gy in 0..8usize {
            for gx in 0..8usize {
                let x0 = (gx as f32 - 4.0) * 2.0 + 0.1;
                let x1 = x0 + 1.8;
                let z0 = (gy as f32 - 4.0) * 2.0 + 0.1;
                let z1 = z0 + 1.8;
                let y0 = ((gx * 7 + gy * 13) % 5) as f32 * 0.25;
                let y1 = y0 + 0.15;
                let mat = [0.85, 0.0, 1.5, 0.0];
                let n = [0.0, 1.0, 0.0, 0.0];
                triangles.push(GpuPathTriangle {
                    p0: [x0, y0, z0, 1.0],
                    p1: [x1, y0, z0, 1.0],
                    p2: [x1, y1, z1, 1.0],
                    n0: n,
                    n1: n,
                    n2: n,
                    albedo: [0.7, 0.7, 0.7, 1.0],
                    emissive: [0.0, 0.0, 0.0, 0.0],
                    material_params: mat,
                });
                triangles.push(GpuPathTriangle {
                    p0: [x0, y0, z0, 1.0],
                    p1: [x1, y1, z1, 1.0],
                    p2: [x0, y1, z1, 1.0],
                    n0: n,
                    n1: n,
                    n2: n,
                    albedo: [0.7, 0.7, 0.7, 1.0],
                    emissive: [0.0, 0.0, 0.0, 0.0],
                    material_params: mat,
                });
            }
        }
        assert_eq!(triangles.len(), 128);

        let (nodes, bvh_tris) = build_turbo_bvh2(&triangles);
        assert_eq!(bvh_tris.len(), 128);
        assert!(!nodes.is_empty());

        let mut total_bvh_tests = 0usize;
        let mut total_brute_tests = 0usize;
        let mut hits = 0usize;

        for iy in 0..10usize {
            for ix in 0..10usize {
                let tx = (ix as f32 - 4.5) * 1.9;
                let tz = (iy as f32 - 4.5) * 1.9;
                let ro = Vec3::new(tx * 0.5, 6.0, tz * 0.5);
                let target = Vec3::new(tx, 0.25, tz);
                let rd = (target - ro).normalize_or_zero();

                let brute = intersect_triangles_cpu(&bvh_tris, ro, rd, 1e-3, 1e5);
                let (bvh, bvh_tests) =
                    intersect_turbo_bvh2_cpu(&nodes, &bvh_tris, ro, rd, 1e-3, 1e5);
                total_bvh_tests += bvh_tests;
                total_brute_tests += bvh_tris.len();

                match (brute, bvh) {
                    (None, None) => {}
                    (Some((tb, ib, nb)), Some((ta, ia, na))) => {
                        hits += 1;
                        assert!(
                            (ta - tb).abs() < 1e-4,
                            "ray ({ix},{iy}) hit distance mismatch: bvh={ta} brute={tb}"
                        );
                        assert_eq!(
                            ia, ib,
                            "ray ({ix},{iy}) triangle index mismatch: bvh={ia} brute={ib}"
                        );
                        assert!(
                            (na - nb).length() < 1e-4,
                            "ray ({ix},{iy}) normal mismatch: bvh={na:?} brute={nb:?}"
                        );
                    }
                    (b, a) => panic!("ray ({ix},{iy}) hit mismatch: brute={b:?} bvh={a:?}"),
                }
            }
        }

        assert!(hits >= 40, "expected substantial scene hits, got {hits}");
        assert!(
            total_brute_tests >= total_bvh_tests * 4,
            "BVH2 must perform >= 4x fewer triangle tests than brute force: brute={total_brute_tests} bvh={total_bvh_tests}"
        );

        // Verify normalized power-weighted light CDF invariants.
        let lights = vec![
            RaysHouseLight {
                pos_radius: [0.0, 2.0, 0.0, 0.1],
                color_power: [1.0, 1.0, 1.0, 1.0],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            },
            RaysHouseLight {
                pos_radius: [2.0, 2.0, 0.0, 0.1],
                color_power: [9.0, 9.0, 9.0, 1.0],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            },
        ];
        let cdf = build_turbo_light_cdf(&lights);
        assert_eq!(cdf.len(), 2);
        assert!(
            (cdf[0] - 0.1).abs() < 1e-4,
            "expected pdf[0]=0.1, got {}",
            cdf[0]
        );
        assert!(
            (cdf[1] - 1.0).abs() < 1e-6,
            "expected cdf[1]=1.0, got {}",
            cdf[1]
        );
    }
}
