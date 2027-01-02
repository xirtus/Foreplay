// SPDX-License-Identifier: MPL-2.0
//! Headless Pre-Tonemap Linear-HDR Reference Path Tracer (`foreplay-render::rays_house::reference_pt`).
//!
//! Implements the exact `rayengine` ground-truth verification workflow:
//! - Exposure-independent linear `RGBA32F` output (zero tonemapping, zero auto-exposure).
//! - Unbiased MIS (power heuristic) combining `LightTree` (`0.125` defensive mixture) NEE
//!   and multi-bounce Heitz GGX VNDF + Lambertian BSDF sampling.
//! - Dielectric Fresnel refraction + Beer-Lambert volumetric absorption (`exp(-sigma * d)`).
//! - `SoftwareOmm64` 64-micro-triangle alpha cutout pre-rejection and `TetRestPoseFInv` rays.
//! - [`compute_linear_hdr_metrics`]: RMSE, RelMSE, MAE, max firefly, PSNR-HDR, and energy conservation.

#![forbid(unsafe_code)]

use std::f32::consts::PI;
use std::time::Instant;

use bevy_math::{Mat3, Vec3};

use crate::arbor_nanite_gpu::eval_software_omm_cpu;
use crate::gpu_pathtracer::{GpuPathCamera, GpuPathTriangle};
use crate::pbr_gi::agx_tonemap_srgb;

use super::backend::{slab_axis_eps, slab_inv_dir, update_slab_axis};
use super::light_tree::LightTree;
use super::scene_contract::{
    GpuMaterialDesc, GpuSceneContract, GpuSceneSnapshot, HeterogeneousLeafKind,
};
use super::{INSTANCE_FLAG_CUTOUT_OMM, INSTANCE_FLAG_GLASS_OR_WATER};

/// Configuration for opt-in Specular Manifold Sampling (SMS) refractive caustics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReferenceCausticsConfig {
    /// Enable refractive caustic manifold solving (default: `false`, bit-exact legacy output).
    pub enabled: bool,
    /// Maximum damped-Newton iterations per manifold seed (clamped to `1..=64`).
    pub max_iters: u32,
    /// Number of manifold seeds tested per shading point & dielectric (clamped to `1..=32`).
    pub samples: u32,
}

impl Default for ReferenceCausticsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_iters: 16,
            samples: 1,
        }
    }
}

/// Configuration for [`ReferencePathTracer::render`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReferencePtConfig {
    pub camera: GpuPathCamera,
    pub width: u32,
    pub height: u32,
    pub spp: u32,
    pub max_bounces: u32,
    pub sky_radiance: [f32; 3],
    pub shadow_bias: f32,
    pub seed: u64,
    pub clamp_radiance: f32,
}

impl Default for ReferencePtConfig {
    fn default() -> Self {
        Self {
            camera: GpuPathCamera::default(),
            width: 64,
            height: 64,
            spp: 32,
            max_bounces: 5,
            sky_radiance: [0.05, 0.06, 0.08],
            shadow_bias: 1e-4,
            seed: 0x1234_5678_9ABC_DEF0,
            clamp_radiance: 1000.0,
        }
    }
}

/// Pre-tonemap exposure-independent linear `RGBA32F` reference render output.
#[derive(Clone, Debug, Default)]
pub struct ReferencePtOutput {
    pub width: u32,
    pub height: u32,
    pub spp: u32,
    /// Pre-tonemap linear HDR `[r, g, b, alpha]` pixels.
    pub pixels: Vec<[f32; 4]>,
    pub mean_luminance: f64,
    pub max_luminance: f64,
    pub elapsed_ms: f64,
}

impl ReferencePtOutput {
    /// Optional viewer-only AgX sRGB8 export at a specified exposure EV (does not mutate [`Self::pixels`]).
    #[must_use]
    pub fn to_srgb_tonemapped_rgba8(&self, exposure_ev: f32) -> Vec<u8> {
        let scale = exposure_ev.exp2();
        let mut out = Vec::with_capacity(self.pixels.len() * 4);
        for &px in &self.pixels {
            let srgb = agx_tonemap_srgb([px[0] * scale, px[1] * scale, px[2] * scale]);
            out.push((srgb[0].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((srgb[1].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((srgb[2].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((px[3].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        out
    }
}

/// Quantitative pre-tonemap linear-HDR verification metrics comparing `test_hdr` against `ref_hdr`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LinearHdrMetrics {
    pub pixel_count: usize,
    pub rmse: f64,
    pub rel_mse: f64,
    pub mae: f64,
    pub max_firefly_luminance: f64,
    pub max_firefly_ratio: f64,
    pub firefly_pixel_count: usize,
    pub energy_conservation_ratio: f64,
    pub psnr_hdr: f64,
}

/// Compute pre-tonemap linear-HDR error & energy conservation metrics between `test_hdr` and `ref_hdr`.
#[must_use]
pub fn compute_linear_hdr_metrics(test_hdr: &[[f32; 4]], ref_hdr: &[[f32; 4]]) -> LinearHdrMetrics {
    let n = test_hdr.len().min(ref_hdr.len());
    if n == 0 {
        return LinearHdrMetrics::default();
    }
    let mut se_sum = 0.0f64;
    let mut rel_se_sum = 0.0f64;
    let mut ae_sum = 0.0f64;
    let mut test_luma_sum = 0.0f64;
    let mut ref_luma_sum = 0.0f64;
    let mut max_firefly_luma = 0.0f64;
    let mut max_firefly_ratio = 0.0f64;
    let mut firefly_count = 0usize;
    let mut max_ref_c = 1e-4f64;

    for i in 0..n {
        let t = test_hdr[i];
        let r = ref_hdr[i];
        let tl = 0.2126 * (t[0] as f64) + 0.7152 * (t[1] as f64) + 0.0722 * (t[2] as f64);
        let rl = 0.2126 * (r[0] as f64) + 0.7152 * (r[1] as f64) + 0.0722 * (r[2] as f64);
        test_luma_sum += tl;
        ref_luma_sum += rl;

        let ratio = if tl > 0.05 { tl / rl.max(0.01) } else { 1.0 };
        if ratio > 10.0 && tl > 1.0 {
            firefly_count += 1;
            max_firefly_luma = max_firefly_luma.max(tl);
        }
        max_firefly_ratio = max_firefly_ratio.max(ratio);

        for c in 0..3 {
            let tv = t[c] as f64;
            let rv = r[c] as f64;
            max_ref_c = max_ref_c.max(rv.abs());
            let diff = tv - rv;
            se_sum += diff * diff;
            ae_sum += diff.abs();
            rel_se_sum += (diff * diff) / (rv * rv + 1e-4);
        }
    }

    let elems = (n * 3) as f64;
    let mse = se_sum / elems;
    let rmse = mse.sqrt();
    let rel_mse = rel_se_sum / elems;
    let mae = ae_sum / elems;
    let energy_conservation_ratio = if ref_luma_sum > 1e-12 {
        test_luma_sum / ref_luma_sum
    } else if test_luma_sum <= 1e-12 {
        1.0
    } else {
        test_luma_sum
    };
    let psnr_hdr = if mse > 1e-16 {
        10.0 * ((max_ref_c * max_ref_c) / mse).log10()
    } else {
        99.0
    };

    LinearHdrMetrics {
        pixel_count: n,
        rmse,
        rel_mse,
        mae,
        max_firefly_luminance: max_firefly_luma,
        max_firefly_ratio,
        firefly_pixel_count: firefly_count,
        energy_conservation_ratio,
        psnr_hdr,
    }
}

/// Deterministic XorShift64* RNG for reproducible reference path tracing.
#[derive(Clone, Copy, Debug)]
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32) / 16_777_216.0
    }
}

#[derive(Clone, Copy, Debug)]
struct PtHit {
    t: f32,
    pos: Vec3,
    geom_normal: Vec3,
    shading_normal: Vec3,
    front_face: bool,
    inst_slot: usize,
    material_slot: usize,
    tri_idx: usize,
    bary: [f32; 3],
    tri_area: f32,
    emissive: Vec3,
}

/// Maximum Jacobian focusing magnification to prevent cusp singularities/fireflies.
const MAX_CAUSTIC_MAGNIFICATION: f32 = 64.0;

/// Headless Pre-Tonemap Linear-HDR Reference Path Tracer.
#[derive(Clone, Debug, Default)]
pub struct ReferencePathTracer {
    caustics: ReferenceCausticsConfig,
}

impl ReferencePathTracer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable or configure opt-in refractive SMS caustics for [`Self::render`].
    #[must_use]
    pub fn with_caustics(mut self, caustics: ReferenceCausticsConfig) -> Self {
        self.caustics = caustics;
        self
    }

    /// Render a [`GpuSceneContract`] into exposure-independent linear `RGBA32F` pixels.
    #[must_use]
    pub fn render(
        &self,
        scene: &mut GpuSceneContract,
        config: &ReferencePtConfig,
    ) -> ReferencePtOutput {
        self.render_with_caustics(scene, config, self.caustics).0
    }

    /// Render with explicit [`ReferenceCausticsConfig`], returning `(output, caustic_hits)`.
    ///
    /// When `caustics.enabled == false`, output is bit-exact identical to the legacy path
    /// and `caustic_hits == 0`.
    #[must_use]
    pub fn render_with_caustics(
        &self,
        scene: &mut GpuSceneContract,
        config: &ReferencePtConfig,
        caustics: ReferenceCausticsConfig,
    ) -> (ReferencePtOutput, u64) {
        let t0 = Instant::now();
        let snap = scene.compile_snapshot();
        let light_tree = LightTree::build_cpu(&snap.lights);
        let w = config.width.max(1);
        let h = config.height.max(1);
        let spp = config.spp.max(1);

        let dielectric_bounds: Vec<(usize, Vec3, f32)> = if caustics.enabled {
            collect_dielectric_bounds(&snap)
        } else {
            Vec::new()
        };

        let cam = &config.camera;
        let forward = (cam.target - cam.origin).normalize_or_zero();
        let right = forward.cross(cam.up).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let tan_half = (cam.fov_y_radians * 0.5).tan();
        let aspect = (w as f32) / (h as f32);

        let mut pixels = Vec::with_capacity((w * h) as usize);
        let mut luma_sum = 0.0f64;
        let mut max_luma = 0.0f64;
        let mut caustic_hits = 0u64;

        for py in 0..h {
            for px in 0..w {
                let mut accum = Vec3::ZERO;
                for s in 0..spp {
                    let seed = config.seed
                        ^ ((px as u64).wrapping_mul(73856093))
                        ^ ((py as u64).wrapping_mul(19349663))
                        ^ ((s as u64).wrapping_mul(83492791));
                    let mut rng = Rng64::new(seed);
                    let jx = if spp == 1 { 0.5 } else { rng.next_f32() };
                    let jy = if spp == 1 { 0.5 } else { rng.next_f32() };
                    let u_ndc = ((px as f32 + jx) / w as f32) * 2.0 - 1.0;
                    let v_ndc = 1.0 - ((py as f32 + jy) / h as f32) * 2.0;
                    let rd =
                        (forward + right * (u_ndc * aspect * tan_half) + up * (v_ndc * tan_half))
                            .normalize_or_zero();

                    let mut rad = self.trace_path(
                        &snap,
                        &light_tree,
                        cam.origin,
                        rd,
                        config,
                        caustics,
                        &dielectric_bounds,
                        &mut rng,
                        &mut caustic_hits,
                    );
                    if !rad.is_finite() {
                        rad = Vec3::ZERO;
                    }
                    let max_c = rad.max_element();
                    if max_c > config.clamp_radiance && max_c > 0.0 {
                        rad *= config.clamp_radiance / max_c;
                    }
                    accum += rad;
                }
                let mean = accum / (spp as f32);
                let luma =
                    0.2126 * (mean.x as f64) + 0.7152 * (mean.y as f64) + 0.0722 * (mean.z as f64);
                luma_sum += luma;
                max_luma = max_luma.max(luma);
                pixels.push([mean.x, mean.y, mean.z, 1.0]);
            }
        }

        let count = pixels.len().max(1) as f64;
        (
            ReferencePtOutput {
                width: w,
                height: h,
                spp,
                pixels,
                mean_luminance: luma_sum / count,
                max_luminance: max_luma,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            },
            caustic_hits,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn trace_path(
        &self,
        snap: &GpuSceneSnapshot,
        light_tree: &LightTree,
        mut ro: Vec3,
        mut rd: Vec3,
        config: &ReferencePtConfig,
        caustics: ReferenceCausticsConfig,
        dielectric_bounds: &[(usize, Vec3, f32)],
        rng: &mut Rng64,
        caustic_hits: &mut u64,
    ) -> Vec3 {
        let mut radiance = Vec3::ZERO;
        let mut throughput = Vec3::ONE;
        let mut prev_bsdf_pdf = 0.0f32;
        let mut prev_was_specular = true;
        let mut caustic_chain = SpecularCausticChain::None;

        for bounce in 0..=config.max_bounces {
            let Some(hit) = intersect_snapshot_cwbvh(snap, ro, rd, 1e-4, 1e6, false) else {
                let sky = Vec3::from_array(config.sky_radiance);
                radiance += throughput * sky;
                break;
            };

            let mat = snap.materials[hit.material_slot];
            let inst_flags = snap.instances[hit.inst_slot].flags;

            // Beer-Lambert volume absorption when exiting refractive glass/water medium
            if !hit.front_face
                && ((inst_flags & INSTANCE_FLAG_GLASS_OR_WATER) != 0 || mat.pbr_params[3] > 0.0)
            {
                throughput *= beer_lambert_transmittance(&mat, hit.t);
            }

            // Emissive surface hit with MIS against NEE.
            // When opt-in SMS caustics are active, exclude the exact
            // diffuse -> 1/2-interface dielectric refraction -> registered area-light
            // chain that SMS already solves to prevent double counting.
            let emit = hit.emissive
                + Vec3::new(
                    mat.emissive_power[0],
                    mat.emissive_power[1],
                    mat.emissive_power[2],
                );
            let suppress_sms_area_caustic = caustics.enabled
                && matches!(caustic_chain, SpecularCausticChain::Exited { .. })
                && is_hit_matching_area_light(snap, &hit);
            if emit.length_squared() > 0.0 && hit.front_face && !suppress_sms_area_caustic {
                if bounce == 0 || prev_was_specular {
                    radiance += throughput * emit;
                } else {
                    let cos_light = hit.geom_normal.dot(-rd).max(1e-4);
                    let dist2 = (hit.t * hit.t).max(1e-5);
                    let light_pdf_area = find_matching_area_light_pdf(
                        snap,
                        light_tree,
                        hit.pos,
                        ro,
                        hit.shading_normal,
                        hit.tri_area,
                    );
                    let nee_omega_pdf = light_pdf_area * dist2 / cos_light;
                    let w_bsdf = mis_power_heuristic(prev_bsdf_pdf, nee_omega_pdf);
                    radiance += throughput * emit * w_bsdf;
                }
            }

            if bounce == config.max_bounces {
                break;
            }

            let is_glass = is_dielectric_surface(inst_flags, &mat);

            if is_glass {
                let ior = mat.pbr_params[2].max(1.0);
                let eta = if hit.front_face { 1.0 / ior } else { ior };
                let cos_i = (-rd).dot(hit.shading_normal).clamp(0.0, 1.0);
                let fresnel = fresnel_dielectric(cos_i, eta);
                let refracted = refract_vec(rd, hit.shading_normal, eta);
                if rng.next_f32() < fresnel || refracted.is_none() {
                    rd = reflect_vec(rd, hit.shading_normal).normalize_or_zero();
                    ro = hit.pos + hit.shading_normal * config.shadow_bias;
                    caustic_chain = SpecularCausticChain::None;
                } else {
                    rd = refracted.unwrap().normalize_or_zero();
                    ro = hit.pos - hit.shading_normal * config.shadow_bias;
                    caustic_chain = match caustic_chain {
                        SpecularCausticChain::FromDiffuse if !hit.front_face => {
                            SpecularCausticChain::Exited {
                                inst_slot: hit.inst_slot,
                            }
                        }
                        SpecularCausticChain::FromDiffuse if hit.front_face => {
                            SpecularCausticChain::Entered {
                                inst_slot: hit.inst_slot,
                            }
                        }
                        SpecularCausticChain::Entered { inst_slot }
                            if !hit.front_face && inst_slot == hit.inst_slot =>
                        {
                            SpecularCausticChain::Exited { inst_slot }
                        }
                        _ => SpecularCausticChain::None,
                    };
                }
                prev_was_specular = true;
                continue;
            }

            let albedo = Vec3::new(
                mat.albedo_opacity[0],
                mat.albedo_opacity[1],
                mat.albedo_opacity[2],
            );
            let roughness = mat.pbr_params[0].clamp(0.02, 1.0);
            let metallic = mat.pbr_params[1].clamp(0.0, 1.0);
            let view_dir = -rd;

            // 1. NEE via LightTree (0.125 defensive mixture) + MIS
            if !snap.lights.is_empty()
                && let Some(sample) =
                    light_tree.sample_light_defensive(hit.pos, hit.shading_normal, rng.next_f32())
            {
                let entry = &snap.light_entries[sample.light_slot as usize];
                let (l_pos, l_dir, l_dist, l_rad, nee_omega_pdf, is_delta) =
                    eval_light_sample(entry, hit.pos, rng);
                let ndotl = hit.shading_normal.dot(l_dir);
                if ndotl > 0.0 && nee_omega_pdf > 0.0 {
                    let s_ro = hit.pos + hit.shading_normal * config.shadow_bias;
                    let s_tmax = (l_dist - config.shadow_bias * 2.0).max(config.shadow_bias);
                    let occluded = intersect_snapshot_cwbvh(
                        snap,
                        s_ro,
                        l_dir,
                        config.shadow_bias,
                        s_tmax,
                        true,
                    )
                    .is_some();
                    if !occluded {
                        let brdf = eval_ggx_brdf(
                            hit.shading_normal,
                            view_dir,
                            l_dir,
                            albedo,
                            roughness,
                            metallic,
                        );
                        let bsdf_pdf = pdf_ggx_cosine_mixture(
                            hit.shading_normal,
                            view_dir,
                            l_dir,
                            roughness,
                            metallic,
                        );
                        let w_nee = if is_delta {
                            1.0
                        } else {
                            mis_power_heuristic(sample.pdf * nee_omega_pdf, bsdf_pdf)
                        };
                        let pdf_total = (sample.pdf * nee_omega_pdf).max(1e-8);
                        let _ = l_pos;
                        radiance += throughput * brdf * ndotl * l_rad * (w_nee / pdf_total);
                    }
                }
            }

            // 1b. Opt-in Specular Manifold Sampling (SMS) refractive caustic solver
            if caustics.enabled && !dielectric_bounds.is_empty() && !snap.light_entries.is_empty() {
                let (c_rad, c_hits) = eval_caustics_at_hit(
                    snap,
                    light_tree,
                    dielectric_bounds,
                    &hit,
                    view_dir,
                    albedo,
                    roughness,
                    metallic,
                    config.shadow_bias,
                    caustics,
                    rng,
                );
                if c_hits > 0 && c_rad.is_finite() {
                    radiance += throughput * c_rad;
                    *caustic_hits += c_hits;
                }
            }

            // 2. BSDF Importance Sampling (GGX VNDF + Cosine Hemisphere)
            let (next_dir, bsdf_val, bsdf_pdf, is_spec) = sample_ggx_cosine_mixture(
                hit.shading_normal,
                view_dir,
                albedo,
                roughness,
                metallic,
                rng,
            );
            let ndotl = hit.shading_normal.dot(next_dir);
            if ndotl <= 0.0 || bsdf_pdf <= 1e-7 {
                break;
            }
            throughput *= bsdf_val * (ndotl / bsdf_pdf);
            prev_bsdf_pdf = bsdf_pdf;
            prev_was_specular = is_spec && roughness < 0.04;
            caustic_chain = SpecularCausticChain::FromDiffuse;

            // Russian roulette from bounce >= 2
            if bounce >= 2 {
                let p_survive = throughput.max_element().clamp(0.05, 0.95);
                if rng.next_f32() > p_survive {
                    break;
                }
                throughput /= p_survive;
            }

            ro = hit.pos + hit.shading_normal * config.shadow_bias;
            rd = next_dir;
        }

        radiance
    }
}

#[inline]
fn mis_power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    let denom = a2 + b2;
    if denom <= 1e-12 { 0.0 } else { a2 / denom }
}

#[inline]
fn reflect_vec(v: Vec3, n: Vec3) -> Vec3 {
    v - 2.0 * v.dot(n) * n
}

#[inline]
fn refract_vec(uv: Vec3, n: Vec3, eta: f32) -> Option<Vec3> {
    let cos_theta = (-uv).dot(n).min(1.0);
    let r_out_perp = eta * (uv + cos_theta * n);
    let k = 1.0 - r_out_perp.length_squared();
    if k < 0.0 {
        None
    } else {
        Some(r_out_perp - k.sqrt() * n)
    }
}

#[inline]
fn is_dielectric_surface(inst_flags: u32, mat: &GpuMaterialDesc) -> bool {
    (inst_flags & INSTANCE_FLAG_GLASS_OR_WATER) != 0
        || mat.albedo_opacity[3] < 0.5
        || mat.pbr_params[3] > 0.0
}

#[inline]
fn beer_lambert_transmittance(mat: &GpuMaterialDesc, dist: f32) -> Vec3 {
    let mut sigma = Vec3::new(
        mat.beer_tint_flags[0],
        mat.beer_tint_flags[1],
        mat.beer_tint_flags[2],
    );
    if sigma.length_squared() <= 1e-8 {
        sigma = Vec3::splat(mat.pbr_params[3].max(0.0));
    }
    let d = dist.max(0.0);
    Vec3::new((-sigma.x * d).exp(), (-sigma.y * d).exp(), (-sigma.z * d).exp())
}

#[inline]
fn fresnel_dielectric(cos_theta_i: f32, eta: f32) -> f32 {
    let r0 = ((1.0 - eta) / (1.0 + eta)).powi(2);
    r0 + (1.0 - r0) * (1.0 - cos_theta_i.clamp(0.0, 1.0)).powi(5)
}

#[inline]
fn fresnel_dielectric_exact(cos_i: f32, cos_t: f32, eta_i: f32, eta_t: f32) -> f32 {
    let ci = cos_i.clamp(0.0, 1.0);
    let ct = cos_t.clamp(0.0, 1.0);
    let rs = (eta_i * ci - eta_t * ct) / (eta_i * ci + eta_t * ct).max(1e-7);
    let rp = (eta_t * ci - eta_i * ct) / (eta_t * ci + eta_i * ct).max(1e-7);
    (0.5 * (rs * rs + rp * rp)).clamp(0.0, 1.0)
}

#[inline]
fn fresnel_schlick(cos_theta: f32, f0: Vec3) -> Vec3 {
    f0 + (Vec3::ONE - f0) * (1.0 - cos_theta.clamp(0.0, 1.0)).powi(5)
}

#[inline]
fn smith_g1_ggx(ndotx: f32, a2: f32) -> f32 {
    let n = ndotx.max(1e-4);
    (2.0 * n) / (n + (a2 + (1.0 - a2) * n * n).sqrt())
}

fn eval_ggx_brdf(n: Vec3, v: Vec3, l: Vec3, albedo: Vec3, roughness: f32, metallic: f32) -> Vec3 {
    let ndotl = n.dot(l).max(0.0);
    let ndotv = n.dot(v).max(1e-4);
    if ndotl <= 0.0 {
        return Vec3::ZERO;
    }
    let h = (v + l).normalize_or_zero();
    let ndoth = n.dot(h).max(0.0);
    let vdoth = v.dot(h).max(0.0);
    let a = (roughness * roughness).max(0.0004);
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * denom * denom + 1e-7);

    let g = smith_g1_ggx(ndotv, a2) * smith_g1_ggx(ndotl, a2);

    let f0 = Vec3::splat(0.04).lerp(albedo, metallic);
    let f = fresnel_schlick(vdoth, f0);
    let spec = (d * g * f) / (4.0 * ndotv * ndotl).max(1e-4);
    let kd = (Vec3::ONE - f) * (1.0 - metallic);
    let diff = kd * albedo / PI;
    diff + spec
}

fn build_onb(n: Vec3) -> (Vec3, Vec3) {
    let up = if n.z.abs() < 0.999 { Vec3::Z } else { Vec3::X };
    let t = up.cross(n).normalize_or_zero();
    let b = n.cross(t);
    (t, b)
}

fn sample_ggx_vndf(n: Vec3, v: Vec3, roughness: f32, u1: f32, u2: f32) -> Vec3 {
    let (t, b) = build_onb(n);
    let v_local = Vec3::new(v.dot(t), v.dot(b), v.dot(n).max(1e-4));
    let alpha = (roughness * roughness).max(0.0004);

    let vh = Vec3::new(alpha * v_local.x, alpha * v_local.y, v_local.z).normalize_or_zero();
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = if lensq > 1e-8 {
        Vec3::new(-vh.y, vh.x, 0.0) / lensq.sqrt()
    } else {
        Vec3::X
    };
    let t2 = vh.cross(t1);
    let r = u1.clamp(0.0, 0.999_999).sqrt();
    let phi = 2.0 * PI * u2;
    let t_1 = r * phi.cos();
    let mut t_2 = r * phi.sin();
    let s = 0.5 * (1.0 + vh.z);
    t_2 = (1.0 - s) * (1.0 - t_1 * t_1).max(0.0).sqrt() + s * t_2;
    let nh = t_1 * t1 + t_2 * t2 + (1.0 - t_1 * t_1 - t_2 * t_2).max(0.0).sqrt() * vh;
    let ne = Vec3::new(alpha * nh.x, alpha * nh.y, nh.z.max(0.0)).normalize_or_zero();
    (t * ne.x + b * ne.y + n * ne.z).normalize_or_zero()
}

#[inline]
fn lobe_spec_probability(ndotv: f32, metallic: f32) -> f32 {
    let f0 = 0.04;
    let f_est = f0 + (1.0 - f0) * (1.0 - ndotv.clamp(0.0, 1.0)).powi(5);
    (f_est + (1.0 - f_est) * metallic).clamp(0.08, 0.95)
}

fn pdf_ggx_cosine_mixture(n: Vec3, v: Vec3, l: Vec3, roughness: f32, metallic: f32) -> f32 {
    let ndotl = n.dot(l).max(0.0);
    let ndotv = n.dot(v).max(1e-4);
    if ndotl <= 0.0 {
        return 0.0;
    }
    let p_spec = lobe_spec_probability(ndotv, metallic);
    let p_diff = 1.0 - p_spec;
    let pdf_diff = ndotl / PI;

    let h = (v + l).normalize_or_zero();
    let ndoth = n.dot(h).max(0.0);
    let a = (roughness * roughness).max(0.0004);
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * denom * denom + 1e-7);
    let g1_v = smith_g1_ggx(ndotv, a2);
    // Exact Heitz (2018) VNDF reflection PDF: D(h) * G1(v) / (4 * ndotv)
    let pdf_spec = (d * g1_v) / (4.0 * ndotv);
    p_spec * pdf_spec + p_diff * pdf_diff
}

fn sample_ggx_cosine_mixture(
    n: Vec3,
    v: Vec3,
    albedo: Vec3,
    roughness: f32,
    metallic: f32,
    rng: &mut Rng64,
) -> (Vec3, Vec3, f32, bool) {
    let ndotv = n.dot(v).max(1e-4);
    let p_spec = lobe_spec_probability(ndotv, metallic);
    let u_lobe = rng.next_f32();
    let u1 = rng.next_f32();
    let u2 = rng.next_f32();

    let (l, is_spec) = if u_lobe < p_spec {
        let h = sample_ggx_vndf(n, v, roughness, u1, u2);
        (reflect_vec(-v, h).normalize_or_zero(), true)
    } else {
        let (t, b) = build_onb(n);
        let r = u1.sqrt();
        let phi = 2.0 * PI * u2;
        let local = Vec3::new(r * phi.cos(), r * phi.sin(), (1.0 - u1).max(0.0).sqrt());
        (
            (t * local.x + b * local.y + n * local.z).normalize_or_zero(),
            false,
        )
    };
    let brdf = eval_ggx_brdf(n, v, l, albedo, roughness, metallic);
    let pdf = pdf_ggx_cosine_mixture(n, v, l, roughness, metallic);
    (l, brdf, pdf, is_spec)
}

fn eval_light_sample(
    entry: &super::scene_contract::ContractLightEntry,
    shading_pos: Vec3,
    rng: &mut Rng64,
) -> (Vec3, Vec3, f32, Vec3, f32, bool) {
    let l = &entry.light;
    let kind = l.dir_kind[3].round() as u32;
    let col = Vec3::new(l.color_power[0], l.color_power[1], l.color_power[2]);
    if kind == 1 {
        let dir = (-Vec3::new(l.dir_kind[0], l.dir_kind[1], l.dir_kind[2])).normalize_or_zero();
        return (shading_pos + dir * 1e4, dir, 1e4, col, 1.0, true);
    }
    if kind == 3
        && let Some([p0, p1, p2]) = entry.tri_vertices
    {
        let r1 = rng.next_f32().sqrt();
        let r2 = rng.next_f32();
        let b0 = 1.0 - r1;
        let b1 = r1 * (1.0 - r2);
        let b2 = r1 * r2;
        let lp = p0 * b0 + p1 * b1 + p2 * b2;
        let cross = (p1 - p0).cross(p2 - p0);
        let area = (0.5 * cross.length()).max(1e-6);
        let ln = cross.normalize_or_zero();
        let to_l = lp - shading_pos;
        let d2 = to_l.length_squared().max(1e-5);
        let dist = d2.sqrt();
        let dir = to_l / dist;
        let cos_l = ln.dot(-dir).max(0.0);
        if cos_l <= 1e-5 {
            return (lp, dir, dist, Vec3::ZERO, 0.0, false);
        }
        let omega_pdf = d2 / (area * cos_l);
        return (lp, dir, dist, col, omega_pdf, false);
    }
    let lp = Vec3::new(l.pos_radius[0], l.pos_radius[1], l.pos_radius[2]);
    let to_l = lp - shading_pos;
    let d2 = to_l.length_squared().max(1e-4);
    let dist = d2.sqrt();
    let dir = to_l / dist;
    (lp, dir, dist, col / d2, 1.0, true)
}

fn find_matching_area_light_pdf(
    snap: &GpuSceneSnapshot,
    light_tree: &LightTree,
    hit_pos: Vec3,
    shading_pos: Vec3,
    shading_normal: Vec3,
    _tri_area: f32,
) -> f32 {
    let mut best_slot = None;
    let mut best_d2 = f32::INFINITY;
    for (slot, entry) in snap.light_entries.iter().enumerate() {
        if let Some([p0, p1, p2]) = entry.tri_vertices {
            let c = (p0 + p1 + p2) / 3.0;
            let d2 = c.distance_squared(hit_pos);
            if d2 < best_d2 {
                best_d2 = d2;
                best_slot = Some((slot as u32, 0.5 * (p1 - p0).cross(p2 - p0).length()));
            }
        }
    }
    if let Some((slot, area)) = best_slot {
        let p_select = light_tree.pdf_light_defensive(slot, shading_pos, shading_normal);
        p_select / area.max(1e-6)
    } else {
        0.0
    }
}

#[inline]
fn intersect_tri_mt(
    ro: Vec3,
    rd: Vec3,
    tri: &GpuPathTriangle,
    t_min: f32,
    t_max: f32,
) -> Option<(f32, f32, f32)> {
    let p0 = Vec3::new(tri.p0[0], tri.p0[1], tri.p0[2]);
    let p1 = Vec3::new(tri.p1[0], tri.p1[1], tri.p1[2]);
    let p2 = Vec3::new(tri.p2[0], tri.p2[1], tri.p2[2]);
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let h = rd.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-7 {
        return None;
    }
    let f = 1.0 / a;
    let s = ro - p0;
    let bu = f * s.dot(h);
    if !(0.0..=1.0).contains(&bu) {
        return None;
    }
    let q = s.cross(e1);
    let bv = f * rd.dot(q);
    if bv < 0.0 || bu + bv > 1.0 {
        return None;
    }
    let t = f * e2.dot(q);
    if t > t_min && t < t_max {
        Some((t, bu, bv))
    } else {
        None
    }
}

/// Tracks whether a BSDF-sampled path matches the exact 1- or 2-interface
/// refractive caustic chain handled by SMS (so area-light emission is never double-counted).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpecularCausticChain {
    None,
    FromDiffuse,
    Entered { inst_slot: usize },
    Exited { inst_slot: usize },
}

fn is_hit_matching_area_light(snap: &GpuSceneSnapshot, hit: &PtHit) -> bool {
    let hit_inst_id = snap.instance_ids.get(hit.inst_slot).copied();
    let inst = &snap.instances[hit.inst_slot];
    let tri = &snap.cwbvh_tris[inst.tri_offset as usize + hit.tri_idx];
    let p0 = inst
        .local_to_world
        .transform_point(Vec3::new(tri.p0[0], tri.p0[1], tri.p0[2]));
    let p1 = inst
        .local_to_world
        .transform_point(Vec3::new(tri.p1[0], tri.p1[1], tri.p1[2]));
    let p2 = inst
        .local_to_world
        .transform_point(Vec3::new(tri.p2[0], tri.p2[1], tri.p2[2]));
    let tri_center = (p0 + p1 + p2) / 3.0;
    let eps2 = (hit.tri_area * 1e-3).max(1e-4);
    for entry in &snap.light_entries {
        if entry.light.dir_kind[3].round() as u32 != 3 {
            continue;
        }
        if let Some(src_id) = entry.source_instance
            && Some(src_id) != hit_inst_id
        {
            continue;
        }
        if let Some([lp0, lp1, lp2]) = entry.tri_vertices {
            let lc = (lp0 + lp1 + lp2) / 3.0;
            if lc.distance_squared(tri_center) <= eps2 {
                return true;
            }
        }
    }
    false
}

/// Traverse `GpuSceneSnapshot`'s `Cwbvh8` hierarchy with `SoftwareOmm64` & `TetRestPoseFInv`.
#[inline]
fn intersect_snapshot_cwbvh(
    snap: &GpuSceneSnapshot,
    world_ro: Vec3,
    world_rd: Vec3,
    t_min: f32,
    best_t: f32,
    any_hit: bool,
) -> Option<PtHit> {
    intersect_snapshot_cwbvh_ex(snap, world_ro, world_rd, t_min, best_t, any_hit, None, None)
}

/// Traverse a single instance (or all instances, optionally skipping one instance).
#[allow(clippy::too_many_arguments)]
fn intersect_snapshot_cwbvh_ex(
    snap: &GpuSceneSnapshot,
    world_ro: Vec3,
    world_rd: Vec3,
    t_min: f32,
    mut best_t: f32,
    any_hit: bool,
    only_inst: Option<usize>,
    skip_inst: Option<usize>,
) -> Option<PtHit> {
    let mut best: Option<PtHit> = None;
    let range = match only_inst {
        Some(idx) => idx..(idx + 1).min(snap.instances.len()),
        None => 0..snap.instances.len(),
    };

    for inst_slot in range {
        if skip_inst == Some(inst_slot) {
            continue;
        }
        let inst = &snap.instances[inst_slot];
        let mut local_ro = inst.world_to_local.transform_point(world_ro);
        let mut local_rd = inst.world_to_local.transform_vector(world_rd);

        let leaf_kind = HeterogeneousLeafKind::from_bits(inst.leaf_kind);
        if leaf_kind == HeterogeneousLeafKind::TetRestPoseFInv
            && let Some(tet) = snap.tet_rest_transforms.get(inst.tet_offset as usize)
            && let Some((tro, trd)) = tet.transform_ray(local_ro, local_rd)
        {
            local_ro = tro;
            local_rd = trd;
        }

        if inst.blas_node_count == 0 || inst.tri_count == 0 {
            continue;
        }

        let (inv_rd, parallel_mask) = slab_inv_dir(local_rd);
        let par_x = (parallel_mask & 1) != 0;
        let par_y = (parallel_mask & 2) != 0;
        let par_z = (parallel_mask & 4) != 0;
        let slab_t_min = t_min.max(0.0);
        let use_omm = (inst.flags & INSTANCE_FLAG_CUTOUT_OMM) != 0;
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let rel_node = stack[sp];
            if rel_node >= inst.blas_node_count {
                continue;
            }
            let n = &snap.cwbvh_nodes[inst.blas_node_offset as usize + rel_node as usize];
            let p = Vec3::from_array(n.p);
            let step = Vec3::new(
                f32::from_bits((n.e[0] as u32) << 23),
                f32::from_bits((n.e[1] as u32) << 23),
                f32::from_bits((n.e[2] as u32) << 23),
            );
            let p_ro = p - local_ro;
            let node_max = p + step * 255.0;
            let eps_x = slab_axis_eps(local_ro.x.abs().max(p.x.abs()).max(node_max.x.abs()));
            let eps_y = slab_axis_eps(local_ro.y.abs().max(p.y.abs()).max(node_max.y.abs()));
            let eps_z = slab_axis_eps(local_ro.z.abs().max(p.z.abs()).max(node_max.z.abs()));

            for s in 0..8usize {
                let meta = n.meta[s];
                if meta == 0 {
                    continue;
                }
                let mut t_near = slab_t_min;
                let mut t_far = best_t;
                if !update_slab_axis(
                    (n.qlo_x[s] as f32) * step.x + p_ro.x,
                    (n.qhi_x[s] as f32) * step.x + p_ro.x,
                    inv_rd.x,
                    par_x,
                    eps_x,
                    &mut t_near,
                    &mut t_far,
                ) || !update_slab_axis(
                    (n.qlo_y[s] as f32) * step.y + p_ro.y,
                    (n.qhi_y[s] as f32) * step.y + p_ro.y,
                    inv_rd.y,
                    par_y,
                    eps_y,
                    &mut t_near,
                    &mut t_far,
                ) || !update_slab_axis(
                    (n.qlo_z[s] as f32) * step.z + p_ro.z,
                    (n.qhi_z[s] as f32) * step.z + p_ro.z,
                    inv_rd.z,
                    par_z,
                    eps_z,
                    &mut t_near,
                    &mut t_far,
                ) {
                    continue;
                }

                if ((n.imask >> s) & 1) != 0 {
                    let child = n.child_base_idx + (meta & 0x1F) as u32;
                    if sp < 64 {
                        stack[sp] = child;
                        sp += 1;
                    }
                } else {
                    let tri_off = (meta & 0x1F) as u32;
                    let tri_cnt = (meta >> 5) as u32;
                    let start = n.tri_base_idx + tri_off;
                    for rel_ti in start..(start + tri_cnt).min(inst.tri_count) {
                        let tri = &snap.cwbvh_tris[inst.tri_offset as usize + rel_ti as usize];
                        if let Some((t, bu, bv)) =
                            intersect_tri_mt(local_ro, local_rd, tri, t_min, best_t)
                        {
                            let bw = 1.0 - bu - bv;
                            if use_omm
                                && let Some(&omm) = snap
                                    .cwbvh_omm_masks
                                    .get(inst.omm_offset as usize + rel_ti as usize)
                                && !eval_software_omm_cpu(omm, [bw, bu, bv])
                            {
                                continue;
                            }
                            let p0 = Vec3::new(tri.p0[0], tri.p0[1], tri.p0[2]);
                            let p1 = Vec3::new(tri.p1[0], tri.p1[1], tri.p1[2]);
                            let p2 = Vec3::new(tri.p2[0], tri.p2[1], tri.p2[2]);
                            let n0 = Vec3::new(tri.n0[0], tri.n0[1], tri.n0[2]);
                            let n1 = Vec3::new(tri.n1[0], tri.n1[1], tri.n1[2]);
                            let n2 = Vec3::new(tri.n2[0], tri.n2[1], tri.n2[2]);
                            let local_gn = (p1 - p0).cross(p2 - p0);
                            let tri_area = 0.5 * local_gn.length();
                            let local_sn = (n0 * bw + n1 * bu + n2 * bv).normalize_or_zero();

                            let w2l_m3 = Mat3::from_cols(
                                Vec3::new(
                                    inst.world_to_local.rows[0][0],
                                    inst.world_to_local.rows[1][0],
                                    inst.world_to_local.rows[2][0],
                                ),
                                Vec3::new(
                                    inst.world_to_local.rows[0][1],
                                    inst.world_to_local.rows[1][1],
                                    inst.world_to_local.rows[2][1],
                                ),
                                Vec3::new(
                                    inst.world_to_local.rows[0][2],
                                    inst.world_to_local.rows[1][2],
                                    inst.world_to_local.rows[2][2],
                                ),
                            );
                            let inv_t = w2l_m3.transpose();
                            let sn_world = (inv_t * local_sn).normalize_or_zero();
                            let gn_world =
                                (inv_t * local_gn.normalize_or_zero()).normalize_or_zero();
                            // Prefer explicitly authored vertex normal orientation when present so
                            // dielectric slab entry/exit signs match authored normals.
                            let orient_n = if sn_world.length_squared() > 0.25 {
                                sn_world
                            } else {
                                gn_world
                            };
                            let front_face = orient_n.dot(world_rd) < 0.0;
                            let wn = if front_face { sn_world } else { -sn_world };
                            let wgn = if front_face { orient_n } else { -orient_n };

                            best_t = t;
                            best = Some(PtHit {
                                t,
                                pos: world_ro + world_rd * t,
                                geom_normal: wgn,
                                shading_normal: wn,
                                front_face,
                                inst_slot,
                                material_slot: inst.material_slot as usize,
                                tri_idx: rel_ti as usize,
                                bary: [bw, bu, bv],
                                tri_area,
                                emissive: Vec3::new(
                                    tri.emissive[0],
                                    tri.emissive[1],
                                    tri.emissive[2],
                                ),
                            });
                            if any_hit {
                                return best;
                            }
                        }
                    }
                }
            }
        }
    }

    best
}

// ============================================================================
// Opt-in Specular Manifold Sampling (SMS) Refractive Caustic Solver
// ============================================================================

/// Compute world-space bounding spheres `(inst_slot, center, radius)` for all dielectric instances.
fn collect_dielectric_bounds(snap: &GpuSceneSnapshot) -> Vec<(usize, Vec3, f32)> {
    let mut out = Vec::new();
    for (inst_slot, inst) in snap.instances.iter().enumerate() {
        let mat = &snap.materials[inst.material_slot as usize];
        if !is_dielectric_surface(inst.flags, mat) || inst.blas_node_count == 0 || inst.tri_count == 0
        {
            continue;
        }
        let n = &snap.cwbvh_nodes[inst.blas_node_offset as usize];
        let p = Vec3::from_array(n.p);
        let step = Vec3::new(
            f32::from_bits((n.e[0] as u32) << 23),
            f32::from_bits((n.e[1] as u32) << 23),
            f32::from_bits((n.e[2] as u32) << 23),
        );
        let mut lmin = Vec3::splat(f32::INFINITY);
        let mut lmax = Vec3::splat(f32::NEG_INFINITY);
        for s in 0..8usize {
            if n.meta[s] == 0 {
                continue;
            }
            lmin = lmin.min(Vec3::new(
                p.x + n.qlo_x[s] as f32 * step.x,
                p.y + n.qlo_y[s] as f32 * step.y,
                p.z + n.qlo_z[s] as f32 * step.z,
            ));
            lmax = lmax.max(Vec3::new(
                p.x + n.qhi_x[s] as f32 * step.x,
                p.y + n.qhi_y[s] as f32 * step.y,
                p.z + n.qhi_z[s] as f32 * step.z,
            ));
        }
        if !lmin.is_finite() || !lmax.is_finite() {
            continue;
        }
        let mut wmin = Vec3::splat(f32::INFINITY);
        let mut wmax = Vec3::splat(f32::NEG_INFINITY);
        for mask in 0..8u32 {
            let corner = Vec3::new(
                if (mask & 1) != 0 { lmax.x } else { lmin.x },
                if (mask & 2) != 0 { lmax.y } else { lmin.y },
                if (mask & 4) != 0 { lmax.z } else { lmin.z },
            );
            let wc = inst.local_to_world.transform_point(corner);
            wmin = wmin.min(wc);
            wmax = wmax.max(wc);
        }
        let center = (wmin + wmax) * 0.5;
        let radius = ((wmax - wmin) * 0.5).length().max(1e-3);
        out.push((inst_slot, center, radius));
    }
    out
}

#[derive(Clone, Copy, Debug)]
struct CausticLightInfo {
    is_directional: bool,
    /// For directional: unit vector toward light. For finite: world-space position.
    pos_or_dir: Vec3,
    /// For directional: radiance `L_sun`. For point/spot: intensity `I`.
    /// For area lights (`area_normal.is_some()`): `L_e * area` (`cos_l` is evaluated toward `h1.pos`).
    intensity: Vec3,
    /// Outward unit normal for area lights so `cos_l` is evaluated toward entry vertex `h1.pos`.
    area_normal: Option<Vec3>,
}

/// Returns `true` if the segment hits any opaque blocker or unmodeled dielectric other than `inst_slot`.
#[inline]
fn is_caustic_segment_occluded(
    snap: &GpuSceneSnapshot,
    p_a: Vec3,
    p_b: Vec3,
    inst_slot: usize,
    bias: f32,
) -> bool {
    let delta = p_b - p_a;
    let dist = delta.length();
    if dist <= bias * 2.5 {
        return false;
    }
    let dir = delta / dist;
    intersect_snapshot_cwbvh_ex(
        snap,
        p_a + dir * bias,
        dir,
        bias,
        dist - bias * 2.0,
        true,
        None,
        Some(inst_slot),
    )
    .is_some()
}

/// Returns `true` if the ray hits any opaque blocker or unmodeled dielectric other than `inst_slot`.
#[inline]
fn is_caustic_dir_occluded(
    snap: &GpuSceneSnapshot,
    p_a: Vec3,
    dir: Vec3,
    inst_slot: usize,
    bias: f32,
) -> bool {
    intersect_snapshot_cwbvh_ex(
        snap,
        p_a + dir * bias,
        dir,
        bias,
        1e6,
        true,
        None,
        Some(inst_slot),
    )
    .is_some()
}

/// Outward world normal (pointing from dielectric interior into air).
#[inline]
fn hit_outward_normal(hit: &PtHit) -> Vec3 {
    if hit.front_face {
        hit.shading_normal
    } else {
        -hit.shading_normal
    }
}

/// Exact world-space derivative of the interpolated vertex normal along two orthonormal tangent axes.
fn compute_normal_derivatives(
    snap: &GpuSceneSnapshot,
    hit: &PtHit,
    s_axis: Vec3,
    t_axis: Vec3,
) -> (Vec3, Vec3) {
    let inst = &snap.instances[hit.inst_slot];
    let tri = &snap.cwbvh_tris[inst.tri_offset as usize + hit.tri_idx];
    let p0 = inst
        .local_to_world
        .transform_point(Vec3::new(tri.p0[0], tri.p0[1], tri.p0[2]));
    let p1 = inst
        .local_to_world
        .transform_point(Vec3::new(tri.p1[0], tri.p1[1], tri.p1[2]));
    let p2 = inst
        .local_to_world
        .transform_point(Vec3::new(tri.p2[0], tri.p2[1], tri.p2[2]));
    let w2l_m3 = Mat3::from_cols(
        Vec3::new(
            inst.world_to_local.rows[0][0],
            inst.world_to_local.rows[1][0],
            inst.world_to_local.rows[2][0],
        ),
        Vec3::new(
            inst.world_to_local.rows[0][1],
            inst.world_to_local.rows[1][1],
            inst.world_to_local.rows[2][1],
        ),
        Vec3::new(
            inst.world_to_local.rows[0][2],
            inst.world_to_local.rows[1][2],
            inst.world_to_local.rows[2][2],
        ),
    );
    let inv_t = w2l_m3.transpose();
    // Preserve transformed vertex-normal magnitudes to match `intersect_snapshot_cwbvh_ex`,
    // which interpolates local normals before transforming and normalizing the result.
    let n0 = inv_t * Vec3::new(tri.n0[0], tri.n0[1], tri.n0[2]);
    let n1 = inv_t * Vec3::new(tri.n1[0], tri.n1[1], tri.n1[2]);
    let n2 = inv_t * Vec3::new(tri.n2[0], tri.n2[1], tri.n2[2]);

    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let g11 = e1.dot(e1);
    let g12 = e1.dot(e2);
    let g22 = e2.dot(e2);
    let det = g11 * g22 - g12 * g12;
    if det.abs() < 1e-12 {
        return (Vec3::ZERO, Vec3::ZERO);
    }
    let inv_det = 1.0 / det;
    let n_interp = n0 * hit.bary[0] + n1 * hit.bary[1] + n2 * hit.bary[2];
    let n_len = n_interp.length();
    if n_len < 1e-6 {
        return (Vec3::ZERO, Vec3::ZERO);
    }
    let n_unit = n_interp / n_len;
    let dn1 = n1 - n0;
    let dn2 = n2 - n0;

    let eval_dir = |dp: Vec3| -> Vec3 {
        let b1 = dp.dot(e1);
        let b2 = dp.dot(e2);
        let dbu = (g22 * b1 - g12 * b2) * inv_det;
        let dbv = (g11 * b2 - g12 * b1) * inv_det;
        let dn = dn1 * dbu + dn2 * dbv;
        (dn - n_unit * dn.dot(n_unit)) / n_len
    };
    (eval_dir(s_axis), eval_dir(t_axis))
}

/// Project a proposed tangent-space point back onto a specific dielectric instance matching `want_front`.
///
/// Branches start/direction on `want_front` using a thickness-aware offset so thin panes and
/// shallow slabs (`thickness < search_dist`) hit the matching face on the first raycast.
fn project_onto_dielectric(
    snap: &GpuSceneSnapshot,
    inst_slot: usize,
    proposed: Vec3,
    normal_hint: Vec3,
    want_front: bool,
    search_dist: f32,
    thickness_hint: Option<f32>,
) -> Option<PtHit> {
    let max_offset = match thickness_hint {
        Some(th) => (th * 0.45).clamp(1e-3, search_dist),
        None => search_dist,
    };
    let sign = if want_front { 1.0 } else { -1.0 };
    let rd = -sign * normal_hint;
    let ro = proposed + (sign * max_offset) * normal_hint;
    let primary = intersect_snapshot_cwbvh_ex(
        snap,
        ro,
        rd,
        1e-5,
        max_offset + search_dist,
        false,
        Some(inst_slot),
        None,
    );
    if let Some(h) = primary {
        if h.front_face == want_front {
            return Some(h);
        }
        // Near thin edges or wedges, retry from a tighter offset on the same signed side.
        if max_offset > 2e-3 {
            let tight = max_offset * 0.25;
            let ro_tight = proposed + (sign * tight) * normal_hint;
            if let Some(h2) = intersect_snapshot_cwbvh_ex(
                snap,
                ro_tight,
                rd,
                1e-5,
                tight + search_dist,
                false,
                Some(inst_slot),
                None,
            ) && h2.front_face == want_front
            {
                return Some(h2);
            }
        }
        return None;
    }
    // Fallback for strong curvature where `proposed` shifted farther than `max_offset`.
    if max_offset < search_dist {
        let ro_wide = proposed + (sign * search_dist) * normal_hint;
        if let Some(h2) = intersect_snapshot_cwbvh_ex(
            snap,
            ro_wide,
            rd,
            1e-5,
            search_dist * 2.5,
            false,
            Some(inst_slot),
            None,
        ) && h2.front_face == want_front
        {
            return Some(h2);
        }
    }
    None
}

#[inline]
fn solve_linear_2x2(m: [[f64; 2]; 2], rhs: [f64; 2]) -> Option<([f64; 2], f64)> {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    if det.abs() < 1e-12 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    let x0 = (m[1][1] * rhs[0] - m[0][1] * rhs[1]) * inv;
    let x1 = (-m[1][0] * rhs[0] + m[0][0] * rhs[1]) * inv;
    if !x0.is_finite() || !x1.is_finite() {
        return None;
    }
    Some(([x0, x1], det))
}

#[inline]
fn solve_linear_4x4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let mut pivot_row = col;
        let mut pivot_abs = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        if pivot_abs < 1e-12 || !pivot_abs.is_finite() {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let inv_p = 1.0 / a[col][col];
        for r in (col + 1)..4 {
            let f = a[r][col] * inv_p;
            a[r][col] = 0.0;
            for c in (col + 1)..4 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 4];
    for r in (0..4).rev() {
        let mut sum = b[r];
        for c in (r + 1)..4 {
            sum -= a[r][c] * x[c];
        }
        x[r] = sum / a[r][r];
        if !x[r].is_finite() {
            return None;
        }
    }
    Some(x)
}

#[derive(Clone, Copy, Debug)]
struct CausticSolution {
    /// Entry/light-side specular vertex `x_1`.
    x1: Vec3,
    /// Exit/receiver-side specular vertex `x_2` (`x_1` for 1-interface).
    x2: Vec3,
    /// Incoming unit direction from floor toward `x_2` (or `x_1`).
    omega_x: Vec3,
    /// Incident irradiance at the shading point (before BRDF).
    irradiance: Vec3,
}

#[allow(clippy::too_many_arguments)]
fn eval_caustics_at_hit(
    snap: &GpuSceneSnapshot,
    light_tree: &LightTree,
    dielectric_bounds: &[(usize, Vec3, f32)],
    hit: &PtHit,
    view_dir: Vec3,
    albedo: Vec3,
    roughness: f32,
    metallic: f32,
    shadow_bias: f32,
    caustics: ReferenceCausticsConfig,
    rng: &mut Rng64,
) -> (Vec3, u64) {
    let max_iters = caustics.max_iters.clamp(1, 64);
    let samples = caustics.samples.clamp(1, 32);
    let x = hit.pos;
    let n_x = hit.shading_normal;

    // Evaluate all lights deterministically for small light counts; defensive LightTree sample otherwise.
    let mut selected: Vec<(usize, f32)> = Vec::new();
    if snap.light_entries.len() <= 8 {
        for slot in 0..snap.light_entries.len() {
            selected.push((slot, 1.0));
        }
    } else if let Some(s) = light_tree.sample_light_defensive(x, n_x, rng.next_f32()) {
        selected.push((s.light_slot as usize, s.pdf.max(1e-8)));
    }

    let mut total_rad = Vec3::ZERO;
    let mut total_hits = 0u64;

    for (light_slot, light_weight_pdf) in selected {
        let entry = &snap.light_entries[light_slot];
        let l = &entry.light;
        let kind = l.dir_kind[3].round() as u32;
        let col = Vec3::new(l.color_power[0], l.color_power[1], l.color_power[2]);
        if col.length_squared() <= 1e-10 {
            continue;
        }
        let light_info = if kind == 1 {
            let dir = (-Vec3::new(l.dir_kind[0], l.dir_kind[1], l.dir_kind[2])).normalize_or_zero();
            if dir.length_squared() <= 0.5 {
                continue;
            }
            CausticLightInfo {
                is_directional: true,
                pos_or_dir: dir,
                intensity: col,
                area_normal: None,
            }
        } else if kind == 3
            && let Some([p0, p1, p2]) = entry.tri_vertices
        {
            let r1 = rng.next_f32().sqrt();
            let r2 = rng.next_f32();
            let lp = p0 * (1.0 - r1) + p1 * (r1 * (1.0 - r2)) + p2 * (r1 * r2);
            let cross = (p1 - p0).cross(p2 - p0);
            let area = (0.5 * cross.length()).max(1e-6);
            let ln = cross.normalize_or_zero();
            if ln.length_squared() <= 0.5 {
                continue;
            }
            CausticLightInfo {
                is_directional: false,
                pos_or_dir: lp,
                intensity: col * area,
                area_normal: Some(ln),
            }
        } else {
            let lp = Vec3::new(l.pos_radius[0], l.pos_radius[1], l.pos_radius[2]);
            CausticLightInfo {
                is_directional: false,
                pos_or_dir: lp,
                intensity: col,
                area_normal: None,
            }
        };

        let straight_dir = if light_info.is_directional {
            light_info.pos_or_dir
        } else {
            (light_info.pos_or_dir - x).normalize_or_zero()
        };
        let straight_tmax = if light_info.is_directional {
            1e6
        } else {
            ((light_info.pos_or_dir - x).length() - shadow_bias * 2.0).max(shadow_bias)
        };
        let straight_occ = intersect_snapshot_cwbvh(
            snap,
            x + n_x * shadow_bias,
            straight_dir,
            shadow_bias,
            straight_tmax,
            false,
        );

        for &(inst_slot, b_center, b_radius) in dielectric_bounds {
            // Skip dielectrics completely behind the shading surface hemisphere.
            if (b_center - x).dot(n_x) < -b_radius {
                continue;
            }
            // Skip dielectrics completely behind an area emitter plane.
            if let Some(ln) = light_info.area_normal
                && (b_center - light_info.pos_or_dir).dot(ln) < -b_radius
            {
                continue;
            }
            let mat = &snap.materials[snap.instances[inst_slot].material_slot as usize];
            let ior = mat.pbr_params[2].max(1.0);
            if (ior - 1.0).abs() < 1e-4 {
                continue;
            }

            let mut found: Vec<CausticSolution> = Vec::new();
            let dedup_dist2 = (b_radius * 0.05).max(0.02).powi(2);

            // Build deterministic seed directions aimed at the dielectric.
            let mut seed_dirs: Vec<Vec3> = Vec::with_capacity(samples as usize + 2);
            seed_dirs.push(straight_dir);
            let to_center = b_center - x;
            let dist_c = to_center.length();
            if dist_c > 1e-4 {
                let center_dir = to_center / dist_c;
                if center_dir.dot(straight_dir) < 0.9995 {
                    seed_dirs.push(center_dir);
                }
                if samples > 1 {
                    let (ts, tb) = build_onb(center_dir);
                    let extra = (samples - 1).min(31);
                    for k in 0..extra {
                        let phi = 2.0 * PI * ((k as f32 + rng.next_f32() * 0.5) / extra as f32);
                        let rr = (0.35 * (0.3 + 0.7 * rng.next_f32())) * b_radius.min(dist_c * 0.6);
                        let aim = b_center + (ts * phi.cos() + tb * phi.sin()) * rr;
                        let d = (aim - x).normalize_or_zero();
                        if d.dot(n_x) > 0.02 {
                            seed_dirs.push(d);
                        }
                    }
                }
            }

            // If straight shadow ray already hit this exact dielectric, reuse it as seed 0 hint.
            let straight_this_inst = straight_occ.filter(|h| h.inst_slot == inst_slot);

            for (si, &s_dir) in seed_dirs.iter().enumerate() {
                let first_hit = if si == 0
                    && let Some(h0) = straight_this_inst
                {
                    h0
                } else {
                    let Some(h) = intersect_snapshot_cwbvh_ex(
                        snap,
                        x + n_x * shadow_bias,
                        s_dir,
                        shadow_bias,
                        1e6,
                        false,
                        Some(inst_slot),
                        None,
                    ) else {
                        continue;
                    };
                    h
                };

                let sol_opt = if !first_hit.front_face {
                    // 1-interface refraction (e.g., submerged seabed under a single-sheet water plane).
                    solve_caustic_one_interface(
                        snap,
                        inst_slot,
                        first_hit,
                        x,
                        n_x,
                        light_info,
                        ior,
                        mat,
                        b_radius,
                        shadow_bias,
                        max_iters,
                    )
                } else {
                    // 2-interface refraction (e.g., glass sphere / lens / closed water slab).
                    // Find matching exit face inside the dielectric toward the light.
                    let in_dir = if light_info.is_directional {
                        light_info.pos_or_dir
                    } else {
                        (light_info.pos_or_dir - first_hit.pos).normalize_or_zero()
                    };
                    let Some(exit_hit) = intersect_snapshot_cwbvh_ex(
                        snap,
                        first_hit.pos + in_dir * (shadow_bias * 2.0),
                        in_dir,
                        shadow_bias,
                        b_radius * 2.5 + 1.0,
                        false,
                        Some(inst_slot),
                        None,
                    ) else {
                        continue;
                    };
                    if exit_hit.front_face {
                        continue;
                    }
                    solve_caustic_two_interface(
                        snap,
                        inst_slot,
                        exit_hit,
                        first_hit,
                        x,
                        n_x,
                        light_info,
                        ior,
                        mat,
                        b_radius,
                        shadow_bias,
                        max_iters,
                    )
                };

                if let Some(sol) = sol_opt
                    && !found.iter().any(|prev| {
                        prev.x1.distance_squared(sol.x1) < dedup_dist2
                            && prev.x2.distance_squared(sol.x2) < dedup_dist2
                    })
                {
                    found.push(sol);
                }
            }

            for sol in found {
                let brdf = eval_ggx_brdf(n_x, view_dir, sol.omega_x, albedo, roughness, metallic);
                let contrib = brdf * sol.irradiance / light_weight_pdf;
                if contrib.is_finite() {
                    total_rad += contrib;
                    total_hits += 1;
                }
            }
        }
    }

    (total_rad, total_hits)
}

#[allow(clippy::too_many_arguments)]
fn solve_caustic_one_interface(
    snap: &GpuSceneSnapshot,
    inst_slot: usize,
    mut h1: PtHit,
    x: Vec3,
    n_x: Vec3,
    light: CausticLightInfo,
    ior: f32,
    mat: &GpuMaterialDesc,
    b_radius: f32,
    shadow_bias: f32,
    max_iters: u32,
) -> Option<CausticSolution> {
    let search_dist = (b_radius * 0.5).max(0.2);
    let mut step_limit = (b_radius * 0.5).max(0.25);
    let tol = 1e-4f64;

    for _iter in 0..max_iters {
        let n1 = hit_outward_normal(&h1);
        let (s1, t1) = build_onb(n1);
        let (dn1_ds, dn1_dt) = compute_normal_derivatives(snap, &h1, s1, t1);

        let to_l = if light.is_directional {
            light.pos_or_dir
        } else {
            light.pos_or_dir - h1.pos
        };
        let d_ext = if light.is_directional {
            1.0
        } else {
            to_l.length().max(1e-5)
        };
        let w_ext = if light.is_directional {
            light.pos_or_dir
        } else {
            to_l / d_ext
        };
        let to_x = x - h1.pos;
        let d_int = to_x.length().max(1e-5);
        let w_int = to_x / d_int;

        let big_h = -(w_ext + ior * w_int);
        let len_h = big_h.length();
        if len_h < 1e-5 {
            return None;
        }
        let h_vec = big_h / len_h;
        let c = [h_vec.dot(s1) as f64, h_vec.dot(t1) as f64];
        let err = (c[0] * c[0] + c[1] * c[1]).sqrt();
        if err < tol {
            // Verify valid air-side / medium-side transmission (no TIR/reflection)
            let cos_ext = w_ext.dot(n1);
            let cos_int = -w_int.dot(n1);
            if cos_ext <= 1e-4 || cos_int <= 1e-4 || n_x.dot(-w_int) <= 1e-4 {
                return None;
            }
            let cos_l = if let Some(ln) = light.area_normal {
                let c = ln
                    .dot((h1.pos - light.pos_or_dir).normalize_or_zero())
                    .max(0.0);
                if c <= 1e-4 {
                    return None;
                }
                c
            } else {
                1.0
            };
            // Verify zero opaque or unmodeled-dielectric occlusion on both segments
            if is_caustic_segment_occluded(snap, x, h1.pos, inst_slot, shadow_bias) {
                return None;
            }
            if light.is_directional {
                if is_caustic_dir_occluded(snap, h1.pos, w_ext, inst_slot, shadow_bias) {
                    return None;
                }
            } else if is_caustic_segment_occluded(
                snap,
                h1.pos,
                light.pos_or_dir,
                inst_slot,
                shadow_bias,
            ) {
                return None;
            }
            // Radiometric focusing Jacobian |det(du_1 / du_x)|
            let (sx, tx) = build_onb(n_x);
            let (j11, b1x) = jacobian_one_interface(
                w_ext, d_ext, light.is_directional, w_int, d_int, big_h, len_h, h_vec, s1, t1,
                dn1_ds, dn1_dt, sx, tx, ior,
            );
            let inv_j_b0 = solve_linear_2x2(j11, [-b1x[0][0], -b1x[1][0]])?.0;
            let inv_j_b1 = solve_linear_2x2(j11, [-b1x[0][1], -b1x[1][1]])?.0;
            let mag = (inv_j_b0[0] * inv_j_b1[1] - inv_j_b0[1] * inv_j_b1[0]).abs() as f32;
            if !mag.is_finite() {
                return None;
            }
            let mag_clamped = mag.min(MAX_CAUSTIC_MAGNIFICATION);
            let f1 = fresnel_dielectric_exact(cos_ext, cos_int, 1.0, ior);
            let tr = beer_lambert_transmittance(mat, d_int);
            let geom = if light.is_directional {
                cos_ext * mag_clamped
            } else {
                cos_l * cos_ext * mag_clamped / (d_ext * d_ext).max(1e-4)
            };
            let irradiance = light.intensity * ((1.0 - f1) * geom) * tr;
            return if irradiance.is_finite() {
                Some(CausticSolution {
                    x1: h1.pos,
                    x2: h1.pos,
                    omega_x: -w_int,
                    irradiance,
                })
            } else {
                None
            };
        }

        let (sx, tx) = build_onb(n_x);
        let (j11, _) = jacobian_one_interface(
            w_ext, d_ext, light.is_directional, w_int, d_int, big_h, len_h, h_vec, s1, t1, dn1_ds,
            dn1_dt, sx, tx, ior,
        );
        let ([mut du, mut dv], _) = solve_linear_2x2(j11, [-c[0], -c[1]])?;
        let step_len = (du * du + dv * dv).sqrt();
        if step_len > step_limit as f64 {
            let sc = step_limit as f64 / step_len;
            du *= sc;
            dv *= sc;
        }
        let proposed = h1.pos + s1 * (du as f32) + t1 * (dv as f32);
        let Some(next_h1) =
            project_onto_dielectric(snap, inst_slot, proposed, n1, false, search_dist, None)
        else {
            step_limit *= 0.5;
            if step_limit < 1e-4 {
                return None;
            }
            continue;
        };
        h1 = next_h1;
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn jacobian_one_interface(
    w_ext: Vec3,
    d_ext: f32,
    ext_is_dir: bool,
    w_int: Vec3,
    d_int: f32,
    _big_h: Vec3,
    len_h: f32,
    h_vec: Vec3,
    s1: Vec3,
    t1: Vec3,
    dn1_ds: Vec3,
    dn1_dt: Vec3,
    sx: Vec3,
    tx: Vec3,
    ior: f32,
) -> ([[f64; 2]; 2], [[f64; 2]; 2]) {
    let proj = |d: Vec3, v: Vec3| v - d * d.dot(v);
    let dh_proj = |dh: Vec3| (dh - h_vec * h_vec.dot(dh)) / len_h;

    let d_h_u1 = |axis: Vec3, dn: Vec3| -> Vec3 {
        let dw_ext = if ext_is_dir {
            Vec3::ZERO
        } else {
            -proj(w_ext, axis) / d_ext
        };
        let dw_int = -proj(w_int, axis) / d_int;
        dh_proj(-(dw_ext + ior * dw_int)) - dn
    };
    let d1s = d_h_u1(s1, dn1_ds);
    let d1t = d_h_u1(t1, dn1_dt);
    let j11 = [
        [d1s.dot(s1) as f64, d1t.dot(s1) as f64],
        [d1s.dot(t1) as f64, d1t.dot(t1) as f64],
    ];

    let d_h_ux = |axis: Vec3| -> Vec3 {
        let dw_int = proj(w_int, axis) / d_int;
        dh_proj(-(ior * dw_int))
    };
    let dxs = d_h_ux(sx);
    let dxt = d_h_ux(tx);
    let b1x = [
        [dxs.dot(s1) as f64, dxt.dot(s1) as f64],
        [dxs.dot(t1) as f64, dxt.dot(t1) as f64],
    ];
    (j11, b1x)
}

#[allow(clippy::too_many_arguments)]
fn solve_caustic_two_interface(
    snap: &GpuSceneSnapshot,
    inst_slot: usize,
    mut h1: PtHit,
    mut h2: PtHit,
    x: Vec3,
    n_x: Vec3,
    light: CausticLightInfo,
    ior: f32,
    mat: &GpuMaterialDesc,
    b_radius: f32,
    shadow_bias: f32,
    max_iters: u32,
) -> Option<CausticSolution> {
    let search_dist = (b_radius * 0.5).max(0.2);
    let mut step_limit = (b_radius * 0.45).max(0.2);
    let tol = 1e-4f64;
    let proj = |d: Vec3, v: Vec3| v - d * d.dot(v);
    let dh_proj = |h_vec: Vec3, len_h: f32, dh: Vec3| (dh - h_vec * h_vec.dot(dh)) / len_h;

    for _iter in 0..max_iters {
        let n1 = hit_outward_normal(&h1);
        let n2 = hit_outward_normal(&h2);
        let (s1, t1) = build_onb(n1);
        let (s2, t2) = build_onb(n2);

        let to_l = if light.is_directional {
            light.pos_or_dir
        } else {
            light.pos_or_dir - h1.pos
        };
        let d_l = if light.is_directional {
            1.0
        } else {
            to_l.length().max(1e-5)
        };
        let w1_ext = if light.is_directional {
            light.pos_or_dir
        } else {
            to_l / d_l
        };

        let chord = h2.pos - h1.pos;
        let d_12 = chord.length();
        if d_12 < 1e-4 {
            return None;
        }
        let w1_int = chord / d_12;
        let w2_int = -w1_int;

        let to_x = x - h2.pos;
        let d_2x = to_x.length().max(1e-5);
        let w2_ext = to_x / d_2x;

        let big_h1 = -(w1_ext + ior * w1_int);
        let big_h2 = -(w2_ext + ior * w2_int);
        let len_h1 = big_h1.length();
        let len_h2 = big_h2.length();
        if len_h1 < 1e-5 || len_h2 < 1e-5 {
            return None;
        }
        let hv1 = big_h1 / len_h1;
        let hv2 = big_h2 / len_h2;

        let c = [
            hv1.dot(s1) as f64,
            hv1.dot(t1) as f64,
            hv2.dot(s2) as f64,
            hv2.dot(t2) as f64,
        ];
        let err = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + c[3] * c[3]).sqrt();

        let (dn1_ds, dn1_dt) = compute_normal_derivatives(snap, &h1, s1, t1);
        let (dn2_ds, dn2_dt) = compute_normal_derivatives(snap, &h2, s2, t2);

        // Assemble 4x4 Jacobian J = d[C1; C2] / d[u1; u2]
        let mut j = [[0.0f64; 4]; 4];
        for (col, (axis, dn)) in [(s1, dn1_ds), (t1, dn1_dt)].into_iter().enumerate() {
            let dw1_ext = if light.is_directional {
                Vec3::ZERO
            } else {
                -proj(w1_ext, axis) / d_l
            };
            let dw1_int = -proj(w1_int, axis) / d_12;
            let dc1 = dh_proj(hv1, len_h1, -(dw1_ext + ior * dw1_int)) - dn;
            j[0][col] = dc1.dot(s1) as f64;
            j[1][col] = dc1.dot(t1) as f64;

            let dw2_int = proj(w2_int, axis) / d_12;
            let dc2 = dh_proj(hv2, len_h2, -(ior * dw2_int));
            j[2][col] = dc2.dot(s2) as f64;
            j[3][col] = dc2.dot(t2) as f64;
        }
        for (k, (axis, dn)) in [(s2, dn2_ds), (t2, dn2_dt)].into_iter().enumerate() {
            let col = k + 2;
            let dw1_int = proj(w1_int, axis) / d_12;
            let dc1 = dh_proj(hv1, len_h1, -(ior * dw1_int));
            j[0][col] = dc1.dot(s1) as f64;
            j[1][col] = dc1.dot(t1) as f64;

            let dw2_ext = -proj(w2_ext, axis) / d_2x;
            let dw2_int = -proj(w2_int, axis) / d_12;
            let dc2 = dh_proj(hv2, len_h2, -(dw2_ext + ior * dw2_int)) - dn;
            j[2][col] = dc2.dot(s2) as f64;
            j[3][col] = dc2.dot(t2) as f64;
        }

        if err < tol {
            let cos1_ext = w1_ext.dot(n1);
            let cos1_int = -w1_int.dot(n1);
            let cos2_int = -w2_int.dot(n2);
            let cos2_ext = w2_ext.dot(n2);
            if cos1_ext <= 1e-4
                || cos1_int <= 1e-4
                || cos2_int <= 1e-4
                || cos2_ext <= 1e-4
                || n_x.dot(-w2_ext) <= 1e-4
            {
                return None;
            }
            let cos_l = if let Some(ln) = light.area_normal {
                let c = ln
                    .dot((h1.pos - light.pos_or_dir).normalize_or_zero())
                    .max(0.0);
                if c <= 1e-4 {
                    return None;
                }
                c
            } else {
                1.0
            };
            // Reject any opaque or unmodeled-dielectric blocker on all three segments
            if is_caustic_segment_occluded(snap, x, h2.pos, inst_slot, shadow_bias)
                || is_caustic_segment_occluded(snap, h2.pos, h1.pos, inst_slot, shadow_bias)
            {
                return None;
            }
            if light.is_directional {
                if is_caustic_dir_occluded(snap, h1.pos, w1_ext, inst_slot, shadow_bias) {
                    return None;
                }
            } else if is_caustic_segment_occluded(
                snap,
                h1.pos,
                light.pos_or_dir,
                inst_slot,
                shadow_bias,
            ) {
                return None;
            }

            // Compute exact radiometric focusing factor |det(du_1 / du_x)|
            let (sx, tx) = build_onb(n_x);
            let mut rhs0 = [0.0f64; 4];
            let mut rhs1 = [0.0f64; 4];
            let dw2_ext_s = proj(w2_ext, sx) / d_2x;
            let dw2_ext_t = proj(w2_ext, tx) / d_2x;
            let dc2_s = dh_proj(hv2, len_h2, -dw2_ext_s);
            let dc2_t = dh_proj(hv2, len_h2, -dw2_ext_t);
            rhs0[2] = -(dc2_s.dot(s2) as f64);
            rhs0[3] = -(dc2_s.dot(t2) as f64);
            rhs1[2] = -(dc2_t.dot(s2) as f64);
            rhs1[3] = -(dc2_t.dot(t2) as f64);

            let sol0 = solve_linear_4x4(j, rhs0)?;
            let sol1 = solve_linear_4x4(j, rhs1)?;
            let mag = (sol0[0] * sol1[1] - sol0[1] * sol1[0]).abs() as f32;
            if !mag.is_finite() {
                return None;
            }
            let mag_clamped = mag.min(MAX_CAUSTIC_MAGNIFICATION);
            let f1 = fresnel_dielectric_exact(cos1_ext, cos1_int, 1.0, ior);
            let f2 = fresnel_dielectric_exact(cos2_int, cos2_ext, ior, 1.0);
            let transmittance = (1.0 - f1) * (1.0 - f2);
            let tr = beer_lambert_transmittance(mat, d_12);
            let geom = if light.is_directional {
                cos1_ext * mag_clamped
            } else {
                cos_l * cos1_ext * mag_clamped / (d_l * d_l).max(1e-4)
            };
            let irradiance = light.intensity * (transmittance * geom) * tr;
            return if irradiance.is_finite() {
                Some(CausticSolution {
                    x1: h1.pos,
                    x2: h2.pos,
                    omega_x: -w2_ext,
                    irradiance,
                })
            } else {
                None
            };
        }

        let Some(mut step) = solve_linear_4x4(j, [-c[0], -c[1], -c[2], -c[3]]) else {
            return None;
        };
        let norm1 = (step[0] * step[0] + step[1] * step[1]).sqrt();
        let norm2 = (step[2] * step[2] + step[3] * step[3]).sqrt();
        let max_n = norm1.max(norm2);
        if max_n > step_limit as f64 {
            let sc = step_limit as f64 / max_n;
            for v in &mut step {
                *v *= sc;
            }
        }
        let p1_new = h1.pos + s1 * (step[0] as f32) + t1 * (step[1] as f32);
        let p2_new = h2.pos + s2 * (step[2] as f32) + t2 * (step[3] as f32);
        let t1_hint = (h2.pos - h1.pos).dot(n1).abs().max(shadow_bias * 8.0);
        let t2_hint = (h1.pos - h2.pos).dot(n2).abs().max(shadow_bias * 8.0);
        let Some(nh1) = project_onto_dielectric(
            snap,
            inst_slot,
            p1_new,
            n1,
            false,
            search_dist,
            Some(t1_hint),
        ) else {
            step_limit *= 0.5;
            if step_limit < 1e-4 {
                return None;
            }
            continue;
        };
        let Some(nh2) = project_onto_dielectric(
            snap,
            inst_slot,
            p2_new,
            n2,
            true,
            search_dist,
            Some(t2_hint),
        ) else {
            step_limit *= 0.5;
            if step_limit < 1e-4 {
                return None;
            }
            continue;
        };
        h1 = nh1;
        h2 = nh2;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arbor_nanite_gpu::SoftwareOmm64;
    use crate::rays_house::RaysHouseLight;
    use crate::rays_house::scene_contract::{
        ContractLightEntry, ContractMeshAsset, GPU_INSTANCE_CUTOUT_OMM,
        GPU_INSTANCE_GLASS_OR_WATER, GpuMaterialDesc,
    };
    use bevy_math::Mat4;

    fn make_quad(half: f32, y: f32, n: [f32; 3]) -> Vec<GpuPathTriangle> {
        vec![
            GpuPathTriangle {
                p0: [-half, y, -half, 1.0],
                p1: [half, y, -half, 1.0],
                p2: [half, y, half, 1.0],
                n0: [n[0], n[1], n[2], 0.0],
                n1: [n[0], n[1], n[2], 0.0],
                n2: [n[0], n[1], n[2], 0.0],
                ..Default::default()
            },
            GpuPathTriangle {
                p0: [-half, y, -half, 1.0],
                p1: [half, y, half, 1.0],
                p2: [-half, y, half, 1.0],
                n0: [n[0], n[1], n[2], 0.0],
                n1: [n[0], n[1], n[2], 0.0],
                n2: [n[0], n[1], n[2], 0.0],
                ..Default::default()
            },
        ]
    }

    #[test]
    fn furnace_energy_conservation_and_hdr_metrics_convergence() {
        let mut scene = GpuSceneContract::new();
        let floor_mesh = scene.alloc_mesh_id();
        let floor_mat = scene.alloc_material_id();
        let floor_inst = scene.alloc_instance_id();

        // White Lambertian plane under uniform 1.0 white sky: energy must not exceed 1.0!
        scene.upsert_material(floor_mat, GpuMaterialDesc::pbr([1.0, 1.0, 1.0], 0.9, 0.0));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            floor_mesh,
            make_quad(6.0, 0.0, [0.0, 1.0, 0.0]),
            None,
        ));
        scene.upsert_instance(floor_inst, floor_mesh, floor_mat, Mat4::IDENTITY, 0);

        let pt = ReferencePathTracer::new();
        let cam = GpuPathCamera {
            origin: Vec3::new(0.0, 2.0, 4.0),
            target: Vec3::new(0.0, 0.0, 0.0),
            up: Vec3::Y,
            fov_y_radians: 50.0_f32.to_radians(),
            aspect_ratio: 1.0,
            aperture: 0.0,
            focus_dist: 4.0,
        };
        let out_low = pt.render(
            &mut scene,
            &ReferencePtConfig {
                camera: cam,
                width: 16,
                height: 16,
                spp: 4,
                max_bounces: 4,
                sky_radiance: [1.0, 1.0, 1.0],
                ..Default::default()
            },
        );
        let out_high = pt.render(
            &mut scene,
            &ReferencePtConfig {
                camera: cam,
                width: 16,
                height: 16,
                spp: 32,
                max_bounces: 4,
                sky_radiance: [1.0, 1.0, 1.0],
                ..Default::default()
            },
        );

        assert!(
            out_high.mean_luminance <= 1.01,
            "furnace test must conserve mean energy <= 1.0, got mean={}",
            out_high.mean_luminance
        );
        assert!(
            out_high.max_luminance <= 1.15,
            "furnace test max pixel energy out of bounds: max={}",
            out_high.max_luminance
        );
        let metrics = compute_linear_hdr_metrics(&out_low.pixels, &out_high.pixels);
        assert_eq!(metrics.firefly_pixel_count, 0);
        assert!(
            metrics.rel_mse < 0.05,
            "unexpectedly high RelMSE: {:?}",
            metrics
        );
        assert!(
            (metrics.energy_conservation_ratio - 1.0).abs() < 0.1,
            "energy ratio drifted: {:?}",
            metrics
        );
    }

    #[test]
    fn beer_lambert_glass_transmittance_and_software_omm_cutout_in_reference_pt() {
        let make_slab = |thickness: f32| {
            let mut scene = GpuSceneContract::new();
            let top_mesh = scene.alloc_mesh_id();
            let bot_mesh = scene.alloc_mesh_id();
            let glass_mat = scene.alloc_material_id();

            // Absorbing green glass (sigma = [2.0, 0.2, 2.0])
            scene.upsert_material(
                glass_mat,
                GpuMaterialDesc::glass(1.0, 0.02, [2.0, 0.2, 2.0]),
            );
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                top_mesh,
                make_quad(3.0, thickness, [0.0, 1.0, 0.0]),
                None,
            ));
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                bot_mesh,
                make_quad(3.0, 0.0, [0.0, -1.0, 0.0]),
                None,
            ));
            let i_top = scene.alloc_instance_id();
            let i_bot = scene.alloc_instance_id();
            scene.upsert_instance(
                i_top,
                top_mesh,
                glass_mat,
                Mat4::IDENTITY,
                GPU_INSTANCE_GLASS_OR_WATER,
            );
            scene.upsert_instance(
                i_bot,
                bot_mesh,
                glass_mat,
                Mat4::IDENTITY,
                GPU_INSTANCE_GLASS_OR_WATER,
            );
            scene
        };

        let pt = ReferencePathTracer::new();
        let cam = GpuPathCamera {
            origin: Vec3::new(0.0, 3.0, 0.0),
            target: Vec3::new(0.0, 0.0, 0.001),
            up: Vec3::NEG_Z,
            fov_y_radians: 30.0_f32.to_radians(),
            aspect_ratio: 1.0,
            aperture: 0.0,
            focus_dist: 3.0,
        };
        let thin = pt.render(
            &mut make_slab(0.1),
            &ReferencePtConfig {
                camera: cam,
                width: 8,
                height: 8,
                spp: 4,
                max_bounces: 4,
                sky_radiance: [1.0, 1.0, 1.0],
                ..Default::default()
            },
        );
        let thick = pt.render(
            &mut make_slab(1.5),
            &ReferencePtConfig {
                camera: cam,
                width: 8,
                height: 8,
                spp: 4,
                max_bounces: 4,
                sky_radiance: [1.0, 1.0, 1.0],
                ..Default::default()
            },
        );
        let thin_px = thin.pixels[32];
        let thick_px = thick.pixels[32];
        // Thick glass absorbs strongly in R & B while preserving G!
        assert!(thick_px[1] > thick_px[0] * 2.0 && thin_px[0] > thick_px[0]);

        // SoftwareOmm64 cutout shadow test inside ReferencePT
        let mut omm_scene = GpuSceneContract::new();
        let floor_m = omm_scene.alloc_mesh_id();
        let leaf_m = omm_scene.alloc_mesh_id();
        let floor_mat = omm_scene.alloc_material_id();
        let leaf_mat = omm_scene.alloc_material_id();
        omm_scene.upsert_material(floor_mat, GpuMaterialDesc::pbr([0.8, 0.8, 0.8], 0.9, 0.0));
        omm_scene.upsert_material(leaf_mat, GpuMaterialDesc::pbr([0.2, 0.6, 0.2], 0.7, 0.0));
        omm_scene.upsert_mesh(ContractMeshAsset::from_triangles(
            floor_m,
            make_quad(4.0, 0.0, [0.0, 1.0, 0.0]),
            None,
        ));
        let transp = SoftwareOmm64::all_transparent();
        omm_scene.upsert_mesh(ContractMeshAsset::from_triangles(
            leaf_m,
            make_quad(2.0, 1.5, [0.0, 1.0, 0.0]),
            Some(vec![transp, transp]),
        ));
        let fi = omm_scene.alloc_instance_id();
        let li = omm_scene.alloc_instance_id();
        omm_scene.upsert_instance(fi, floor_m, floor_mat, Mat4::IDENTITY, 0);
        omm_scene.upsert_instance(
            li,
            leaf_m,
            leaf_mat,
            Mat4::IDENTITY,
            GPU_INSTANCE_CUTOUT_OMM,
        );
        let lid = omm_scene.alloc_light_id();
        omm_scene.upsert_light(ContractLightEntry {
            id: lid,
            light: RaysHouseLight {
                pos_radius: [0.0, 3.5, 0.0, 0.1],
                color_power: [30.0, 30.0, 30.0, 30.0],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            },
            tri_vertices: None,
            source_instance: None,
        });

        let omm_out = pt.render(
            &mut omm_scene,
            &ReferencePtConfig {
                camera: GpuPathCamera {
                    origin: Vec3::new(0.0, 2.5, 4.0),
                    target: Vec3::ZERO,
                    up: Vec3::Y,
                    fov_y_radians: 45.0_f32.to_radians(),
                    aspect_ratio: 1.0,
                    aperture: 0.0,
                    focus_dist: 4.0,
                },
                width: 8,
                height: 8,
                spp: 4,
                max_bounces: 2,
                sky_radiance: [0.0, 0.0, 0.0],
                ..Default::default()
            },
        );
        // Transparent OMM lets both camera and shadow rays hit lit floor!
        assert!(
            omm_out.mean_luminance > 0.25,
            "expected lit floor through transparent OMM: {}",
            omm_out.mean_luminance
        );
    }

    fn make_uv_sphere(center: Vec3, radius: f32, stacks: u32, slices: u32) -> Vec<GpuPathTriangle> {
        let mut tris = Vec::with_capacity((stacks * slices * 2) as usize);
        let pt = |i: u32, j: u32| -> (Vec3, Vec3) {
            let theta = PI * (i as f32) / (stacks as f32);
            let phi = 2.0 * PI * (j as f32) / (slices as f32);
            let n = Vec3::new(
                theta.sin() * phi.cos(),
                theta.cos(),
                theta.sin() * phi.sin(),
            );
            (center + n * radius, n)
        };
        for i in 0..stacks {
            for j in 0..slices {
                let (p00, n00) = pt(i, j);
                let (p10, n10) = pt(i + 1, j);
                let (p11, n11) = pt(i + 1, j + 1);
                let (p01, n01) = pt(i, j + 1);
                if i > 0 {
                    tris.push(GpuPathTriangle {
                        p0: [p00.x, p00.y, p00.z, 1.0],
                        p1: [p01.x, p01.y, p01.z, 1.0],
                        p2: [p11.x, p11.y, p11.z, 1.0],
                        n0: [n00.x, n00.y, n00.z, 0.0],
                        n1: [n01.x, n01.y, n01.z, 0.0],
                        n2: [n11.x, n11.y, n11.z, 0.0],
                        ..Default::default()
                    });
                }
                if i + 1 < stacks {
                    tris.push(GpuPathTriangle {
                        p0: [p00.x, p00.y, p00.z, 1.0],
                        p1: [p11.x, p11.y, p11.z, 1.0],
                        p2: [p10.x, p10.y, p10.z, 1.0],
                        n0: [n00.x, n00.y, n00.z, 0.0],
                        n1: [n11.x, n11.y, n11.z, 0.0],
                        n2: [n10.x, n10.y, n10.z, 0.0],
                        ..Default::default()
                    });
                }
            }
        }
        tris
    }

    fn write_ppm_p6(path: &std::path::Path, out: &ReferencePtOutput, exposure_ev: f32) {
        use std::io::Write;
        let rgba = out.to_srgb_tonemapped_rgba8(exposure_ev);
        let mut buf = format!("P6\n{} {}\n255\n", out.width, out.height).into_bytes();
        buf.reserve((out.width * out.height * 3) as usize);
        for px in rgba.chunks_exact(4) {
            buf.push(px[0]);
            buf.push(px[1]);
            buf.push(px[2]);
        }
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut f = std::fs::File::create(path).expect("create ppm file");
        f.write_all(&buf).expect("write ppm file");
    }

    fn luma_of(px: [f32; 4]) -> f64 {
        0.2126 * (px[0] as f64) + 0.7152 * (px[1] as f64) + 0.0722 * (px[2] as f64)
    }

    fn project_world_to_pixel(cam: &GpuPathCamera, w: u32, h: u32, p: Vec3) -> (u32, u32) {
        let forward = (cam.target - cam.origin).normalize();
        let right = forward.cross(cam.up).normalize();
        let up = right.cross(forward).normalize();
        let tan_half = (cam.fov_y_radians * 0.5).tan();
        let aspect = (w as f32) / (h as f32);
        let v = p - cam.origin;
        let z = v.dot(forward);
        let u_ndc = (v.dot(right) / z) / (aspect * tan_half);
        let v_ndc = (v.dot(up) / z) / tan_half;
        let px = (((u_ndc + 1.0) * 0.5) * w as f32).clamp(0.0, (w - 1) as f32) as u32;
        let py = (((1.0 - v_ndc) * 0.5) * h as f32).clamp(0.0, (h - 1) as f32) as u32;
        (px, py)
    }

    #[test]
    fn glass_ball_caustics_oracle_and_opaque_control() {
        let build_scene = |opaque: bool| {
            let mut scene = GpuSceneContract::new();
            let floor_m = scene.alloc_mesh_id();
            let ball_m = scene.alloc_mesh_id();
            let floor_mat = scene.alloc_material_id();
            let ball_mat = scene.alloc_material_id();

            scene.upsert_material(floor_mat, GpuMaterialDesc::pbr([0.85, 0.83, 0.80], 0.92, 0.0));
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                floor_m,
                make_quad(6.0, 0.0, [0.0, 1.0, 0.0]),
                None,
            ));
            let fi = scene.alloc_instance_id();
            scene.upsert_instance(fi, floor_m, floor_mat, Mat4::IDENTITY, 0);

            if opaque {
                scene.upsert_material(ball_mat, GpuMaterialDesc::pbr([0.75, 0.25, 0.20], 0.5, 0.0));
            } else {
                // Crown glass (IOR 1.5), gentle low absorption for crisp focused caustic
                scene.upsert_material(
                    ball_mat,
                    GpuMaterialDesc::glass(1.5, 0.02, [0.04, 0.015, 0.01]),
                );
            }
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                ball_m,
                make_uv_sphere(Vec3::new(0.0, 1.50, 0.0), 0.85, 24, 36),
                None,
            ));
            let bi = scene.alloc_instance_id();
            let flags = if opaque { 0 } else { GPU_INSTANCE_GLASS_OR_WATER };
            scene.upsert_instance(bi, ball_m, ball_mat, Mat4::IDENTITY, flags);

            let lid = scene.alloc_light_id();
            scene.upsert_light(ContractLightEntry {
                id: lid,
                light: RaysHouseLight {
                    pos_radius: [0.0, 10.0, 0.0, 0.0],
                    color_power: [5.0, 4.8, 4.4, 5.0],
                    dir_kind: [0.0, -1.0, 0.0, 1.0], // directional sun
                },
                tri_vertices: None,
                source_instance: None,
            });
            scene
        };

        let w = 96u32;
        let h = 96u32;
        let cam = GpuPathCamera {
            origin: Vec3::new(0.0, 2.55, 3.65),
            target: Vec3::new(0.0, 0.55, 0.0),
            up: Vec3::Y,
            fov_y_radians: 48.0_f32.to_radians(),
            aspect_ratio: 1.0,
            aperture: 0.0,
            focus_dist: 4.0,
        };
        let cfg = ReferencePtConfig {
            camera: cam,
            width: w,
            height: h,
            spp: 4,
            max_bounces: 4,
            sky_radiance: [0.03, 0.04, 0.06],
            shadow_bias: 1e-4,
            seed: 0xC057_1C55,
            clamp_radiance: 200.0,
        };

        let pt = ReferencePathTracer::new();
        let mut glass_scene = build_scene(false);

        // 1. Default caustics OFF: bit-exact legacy behavior, dark shadow, caustic_hits == 0
        let legacy_out = pt.render(&mut glass_scene, &cfg);
        let (off_out, off_hits) =
            pt.render_with_caustics(&mut glass_scene, &cfg, ReferenceCausticsConfig::default());
        assert_eq!(off_hits, 0);
        assert_eq!(legacy_out.pixels, off_out.pixels, "default render must be bit-exact");

        // 2. Opt-in SMS caustics ON
        let (on_out, on_hits) = pt.render_with_caustics(
            &mut glass_scene,
            &cfg,
            ReferenceCausticsConfig {
                enabled: true,
                max_iters: 16,
                samples: 4,
            },
        );
        let non_finite_on = on_out
            .pixels
            .iter()
            .filter(|px| px.iter().any(|c| !c.is_finite()))
            .count();
        assert_eq!(non_finite_on, 0, "must produce zero non-finite pixels");
        assert!(on_hits > 0, "expected refractive caustic hits > 0");

        let (cx, cy) = project_world_to_pixel(&cam, w, h, Vec3::new(0.0, 0.0, 0.0));
        let (rx, ry) = project_world_to_pixel(&cam, w, h, Vec3::new(0.68, 0.0, 0.0));
        let off_center = luma_of(off_out.pixels[(cy * w + cx) as usize]);
        let on_center = luma_of(on_out.pixels[(cy * w + cx) as usize]);
        let on_ring = luma_of(on_out.pixels[(ry * w + rx) as usize]);

        // Legacy keeps the ball's shadow dark
        assert!(
            off_center < 0.25,
            "expected dark shadow with caustics OFF, got center_luma={off_center:.4}"
        );
        // Caustics ON produces a bright focused caustic spot directly under the sphere
        assert!(
            on_center > on_ring * 2.0 && on_center > off_center * 3.0,
            "expected bright caustic spot: on_center={on_center:.4}, on_ring={on_ring:.4}, off_center={off_center:.4}, caustic_hits={on_hits}"
        );

        // 3. Opaque sphere control: zero caustic hits and dark shadow (no leak!)
        let mut opaque_scene = build_scene(true);
        let (op_out, op_hits) = pt.render_with_caustics(
            &mut opaque_scene,
            &cfg,
            ReferenceCausticsConfig {
                enabled: true,
                max_iters: 16,
                samples: 4,
            },
        );
        let op_center = luma_of(op_out.pixels[(cy * w + cx) as usize]);
        assert_eq!(op_hits, 0, "opaque sphere must produce zero caustic hits");
        assert!(
            op_center < 0.25,
            "opaque sphere must not leak light, got op_center={op_center:.4}"
        );

        if let Some(dir) = std::env::var_os("RH_DUMP_CAUSTICS_DIR") {
            let dir = std::path::PathBuf::from(dir);
            write_ppm_p6(&dir.join("caustics_off.ppm"), &off_out, -0.5);
            write_ppm_p6(&dir.join("caustics_on.ppm"), &on_out, -0.5);
        }

        eprintln!(
            "CAUSTIC_ORACLE off_center={off_center:.4} on_center={on_center:.4} on_ring={on_ring:.4} caustic_hits={on_hits} non_finite={non_finite_on} opaque_center={op_center:.4} opaque_hits={op_hits}"
        );
    }

    #[test]
    fn water_slab_transmits_directional_sun_with_caustics() {
        let build_water_scene = |two_sided_slab: bool| {
            let mut scene = GpuSceneContract::new();
            let seabed_m = scene.alloc_mesh_id();
            let top_m = scene.alloc_mesh_id();
            let seabed_mat = scene.alloc_material_id();
            let water_mat = scene.alloc_material_id();

            scene.upsert_material(seabed_mat, GpuMaterialDesc::pbr([0.8, 0.78, 0.72], 0.9, 0.0));
            scene.upsert_material(
                water_mat,
                GpuMaterialDesc::glass(1.333, 0.02, [0.08, 0.03, 0.015]),
            );
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                seabed_m,
                make_quad(4.0, 0.0, [0.0, 1.0, 0.0]),
                None,
            ));
            let mut water_tris = make_quad(3.5, 1.0, [0.0, 1.0, 0.0]);
            if two_sided_slab {
                water_tris.extend(make_quad(3.5, 0.6, [0.0, -1.0, 0.0]));
            }
            scene.upsert_mesh(ContractMeshAsset::from_triangles(top_m, water_tris, None));
            let si = scene.alloc_instance_id();
            let ti = scene.alloc_instance_id();
            scene.upsert_instance(si, seabed_m, seabed_mat, Mat4::IDENTITY, 0);
            scene.upsert_instance(
                ti,
                top_m,
                water_mat,
                Mat4::IDENTITY,
                GPU_INSTANCE_GLASS_OR_WATER,
            );
            let lid = scene.alloc_light_id();
            scene.upsert_light(ContractLightEntry {
                id: lid,
                light: RaysHouseLight {
                    pos_radius: [0.0, 10.0, 0.0, 0.0],
                    color_power: [4.0, 4.0, 4.0, 4.0],
                    dir_kind: [0.0, -1.0, 0.0, 1.0],
                },
                tri_vertices: None,
                source_instance: None,
            });
            scene
        };

        let pt = ReferencePathTracer::new();
        let cfg = ReferencePtConfig {
            camera: GpuPathCamera {
                origin: Vec3::new(0.0, 0.45, 0.8),
                target: Vec3::new(0.0, 0.0, 0.0),
                up: Vec3::Y,
                fov_y_radians: 45.0_f32.to_radians(),
                aspect_ratio: 1.0,
                aperture: 0.0,
                focus_dist: 1.0,
            },
            width: 8,
            height: 8,
            spp: 2,
            max_bounces: 2,
            sky_radiance: [0.0, 0.0, 0.0],
            shadow_bias: 1e-4,
            seed: 99,
            clamp_radiance: 100.0,
        };

        // Single-sheet water surface above submerged seabed
        let mut sheet_scene = build_water_scene(false);
        let (off_sheet, _) =
            pt.render_with_caustics(&mut sheet_scene, &cfg, ReferenceCausticsConfig::default());
        let (on_sheet, hits_sheet) = pt.render_with_caustics(
            &mut sheet_scene,
            &cfg,
            ReferenceCausticsConfig {
                enabled: true,
                max_iters: 12,
                samples: 1,
            },
        );
        assert!(
            off_sheet.mean_luminance < 0.05,
            "legacy shadow blocks sun under water sheet: {}",
            off_sheet.mean_luminance
        );
        assert!(
            hits_sheet > 0 && on_sheet.mean_luminance > 0.5,
            "water sheet must transmit sun onto seabed: luma={}, hits={}",
            on_sheet.mean_luminance,
            hits_sheet
        );

        // Two-sided closed water slab above submerged seabed
        let mut slab_scene = build_water_scene(true);
        let (on_slab, hits_slab) = pt.render_with_caustics(
            &mut slab_scene,
            &cfg,
            ReferenceCausticsConfig {
                enabled: true,
                max_iters: 12,
                samples: 1,
            },
        );
        assert!(
            hits_slab > 0 && on_slab.mean_luminance > 0.5,
            "closed water slab must transmit sun onto seabed: luma={}, hits={}",
            on_slab.mean_luminance,
            hits_slab
        );
    }

    #[test]
    fn point_light_refractive_caustic_through_glass_ball() {
        let mut scene = GpuSceneContract::new();
        let floor_m = scene.alloc_mesh_id();
        let ball_m = scene.alloc_mesh_id();
        let floor_mat = scene.alloc_material_id();
        let ball_mat = scene.alloc_material_id();

        scene.upsert_material(floor_mat, GpuMaterialDesc::pbr([0.85, 0.85, 0.85], 0.9, 0.0));
        scene.upsert_material(
            ball_mat,
            GpuMaterialDesc::glass(1.5, 0.02, [0.02, 0.01, 0.01]),
        );
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            floor_m,
            make_quad(5.0, 0.0, [0.0, 1.0, 0.0]),
            None,
        ));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            ball_m,
            make_uv_sphere(Vec3::new(0.0, 1.5, 0.0), 0.75, 16, 24),
            None,
        ));
        let fi = scene.alloc_instance_id();
        let bi = scene.alloc_instance_id();
        scene.upsert_instance(fi, floor_m, floor_mat, Mat4::IDENTITY, 0);
        scene.upsert_instance(
            bi,
            ball_m,
            ball_mat,
            Mat4::IDENTITY,
            GPU_INSTANCE_GLASS_OR_WATER,
        );
        let lid = scene.alloc_light_id();
        scene.upsert_light(ContractLightEntry {
            id: lid,
            light: RaysHouseLight {
                pos_radius: [0.0, 4.5, 0.0, 0.05],
                color_power: [80.0, 76.0, 70.0, 80.0],
                dir_kind: [0.0, -1.0, 0.0, 0.0], // point light
            },
            tri_vertices: None,
            source_instance: None,
        });

        let pt = ReferencePathTracer::new();
        let cam = GpuPathCamera {
            origin: Vec3::new(0.0, 1.8, 2.8),
            target: Vec3::new(0.0, 0.0, 0.0),
            up: Vec3::Y,
            fov_y_radians: 45.0_f32.to_radians(),
            aspect_ratio: 1.0,
            aperture: 0.0,
            focus_dist: 3.0,
        };
        let cfg = ReferencePtConfig {
            camera: cam,
            width: 16,
            height: 16,
            spp: 1,
            max_bounces: 2,
            sky_radiance: [0.0, 0.0, 0.0],
            shadow_bias: 1e-4,
            seed: 7,
            clamp_radiance: 200.0,
        };
        let (off_out, off_hits) =
            pt.render_with_caustics(&mut scene, &cfg, ReferenceCausticsConfig::default());
        let (on_out, on_hits) = pt.render_with_caustics(
            &mut scene,
            &cfg,
            ReferenceCausticsConfig {
                enabled: true,
                max_iters: 16,
                samples: 4,
            },
        );
        let (cx, cy) = project_world_to_pixel(&cam, 16, 16, Vec3::ZERO);
        let off_c = luma_of(off_out.pixels[(cy * 16 + cx) as usize]);
        let on_c = luma_of(on_out.pixels[(cy * 16 + cx) as usize]);
        assert_eq!(off_hits, 0);
        assert!(on_hits > 0, "expected point-light caustic hits > 0");
        assert!(
            on_c > off_c * 3.0 + 0.5,
            "expected bright point-light caustic at floor center: on_c={on_c:.4}, off_c={off_c:.4}"
        );
    }

    fn make_box(half_x: f32, half_y: f32, half_z: f32, center: Vec3) -> Vec<GpuPathTriangle> {
        let mut tris = Vec::with_capacity(12);
        let mut push_face = |a: Vec3, b: Vec3, c: Vec3, d: Vec3, n: Vec3| {
            let [p0, p1, p2, p3] = [a, b, c, d].map(|v| {
                let w = center + v;
                [w.x, w.y, w.z, 1.0]
            });
            let nv = [n.x, n.y, n.z, 0.0];
            tris.push(GpuPathTriangle {
                p0,
                p1,
                p2,
                n0: nv,
                n1: nv,
                n2: nv,
                ..Default::default()
            });
            tris.push(GpuPathTriangle {
                p0,
                p1: p2,
                p2: p3,
                n0: nv,
                n1: nv,
                n2: nv,
                ..Default::default()
            });
        };
        // +Y top, -Y bottom, +X, -X, +Z, -Z with outward vertex normals
        push_face(
            Vec3::new(-half_x, half_y, -half_z),
            Vec3::new(half_x, half_y, -half_z),
            Vec3::new(half_x, half_y, half_z),
            Vec3::new(-half_x, half_y, half_z),
            Vec3::Y,
        );
        push_face(
            Vec3::new(-half_x, -half_y, half_z),
            Vec3::new(half_x, -half_y, half_z),
            Vec3::new(half_x, -half_y, -half_z),
            Vec3::new(-half_x, -half_y, -half_z),
            Vec3::NEG_Y,
        );
        push_face(
            Vec3::new(half_x, -half_y, -half_z),
            Vec3::new(half_x, -half_y, half_z),
            Vec3::new(half_x, half_y, half_z),
            Vec3::new(half_x, half_y, -half_z),
            Vec3::X,
        );
        push_face(
            Vec3::new(-half_x, -half_y, half_z),
            Vec3::new(-half_x, -half_y, -half_z),
            Vec3::new(-half_x, half_y, -half_z),
            Vec3::new(-half_x, half_y, half_z),
            Vec3::NEG_X,
        );
        push_face(
            Vec3::new(-half_x, -half_y, half_z),
            Vec3::new(half_x, -half_y, half_z),
            Vec3::new(half_x, half_y, half_z),
            Vec3::new(-half_x, half_y, half_z),
            Vec3::Z,
        );
        push_face(
            Vec3::new(half_x, -half_y, -half_z),
            Vec3::new(-half_x, -half_y, -half_z),
            Vec3::new(-half_x, half_y, -half_z),
            Vec3::new(half_x, half_y, -half_z),
            Vec3::NEG_Z,
        );
        tris
    }

    #[test]
    fn thin_glass_pane_caustic_converges_and_transmits() {
        let mut scene = GpuSceneContract::new();
        let floor_m = scene.alloc_mesh_id();
        let pane_m = scene.alloc_mesh_id();
        let floor_mat = scene.alloc_material_id();
        let pane_mat = scene.alloc_material_id();

        scene.upsert_material(floor_mat, GpuMaterialDesc::pbr([0.85, 0.85, 0.85], 0.9, 0.0));
        scene.upsert_material(
            pane_mat,
            GpuMaterialDesc::glass(1.5, 0.02, [0.02, 0.01, 0.01]),
        );
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            floor_m,
            make_quad(4.0, 0.0, [0.0, 1.0, 0.0]),
            None,
        ));
        // Thin closed glass pane: 1.0 x 0.1 x 1.0 (thickness 0.1 < search_dist ~0.355)
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            pane_m,
            make_box(0.5, 0.05, 0.5, Vec3::new(0.0, 0.8, 0.0)),
            None,
        ));
        let fi = scene.alloc_instance_id();
        let pi = scene.alloc_instance_id();
        scene.upsert_instance(fi, floor_m, floor_mat, Mat4::IDENTITY, 0);
        scene.upsert_instance(
            pi,
            pane_m,
            pane_mat,
            Mat4::IDENTITY,
            GPU_INSTANCE_GLASS_OR_WATER,
        );

        let sun_dir = Vec3::new(0.22, -0.96, 0.12).normalize();
        let lid = scene.alloc_light_id();
        scene.upsert_light(ContractLightEntry {
            id: lid,
            light: RaysHouseLight {
                pos_radius: [0.0, 10.0, 0.0, 0.0],
                color_power: [5.0, 5.0, 5.0, 5.0],
                dir_kind: [sun_dir.x, sun_dir.y, sun_dir.z, 1.0],
            },
            tri_vertices: None,
            source_instance: None,
        });

        let pt = ReferencePathTracer::new();
        let cam = GpuPathCamera {
            origin: Vec3::new(0.0, 0.55, 0.65),
            target: Vec3::new(-0.18, 0.0, -0.10),
            up: Vec3::Y,
            fov_y_radians: 40.0_f32.to_radians(),
            aspect_ratio: 1.0,
            aperture: 0.0,
            focus_dist: 1.0,
        };
        let cfg = ReferencePtConfig {
            camera: cam,
            width: 12,
            height: 12,
            spp: 2,
            max_bounces: 2,
            sky_radiance: [0.0, 0.0, 0.0],
            shadow_bias: 1e-4,
            seed: 1337,
            clamp_radiance: 100.0,
        };
        let (off_out, off_hits) =
            pt.render_with_caustics(&mut scene, &cfg, ReferenceCausticsConfig::default());
        let (on_out, on_hits) = pt.render_with_caustics(
            &mut scene,
            &cfg,
            ReferenceCausticsConfig {
                enabled: true,
                max_iters: 16,
                samples: 4,
            },
        );
        let non_finite = on_out
            .pixels
            .iter()
            .filter(|px| px.iter().any(|c| !c.is_finite()))
            .count();
        assert_eq!(off_hits, 0);
        assert_eq!(non_finite, 0);
        let (cx, cy) = project_world_to_pixel(&cam, 12, 12, Vec3::new(-0.18, 0.0, -0.10));
        let off_center = luma_of(off_out.pixels[(cy * 12 + cx) as usize]);
        let on_center = luma_of(on_out.pixels[(cy * 12 + cx) as usize]);
        assert!(
            off_center < 0.15,
            "legacy shadow should block sun under thin pane center: {off_center:.4}"
        );
        assert!(
            on_hits > 0 && on_center > 0.5,
            "thin glass pane (thickness=0.1) must converge and transmit caustics: center={on_center:.4}, hits={on_hits}"
        );
        eprintln!(
            "THIN_PANE_ORACLE off_center={off_center:.4} on_center={on_center:.4} on_hits={on_hits} non_finite={non_finite}"
        );
    }

    #[test]
    fn absorbing_second_glass_pane_blocks_sphere_caustic() {
        let build_scene = |with_blocker: bool| {
            let mut scene = GpuSceneContract::new();
            let floor_m = scene.alloc_mesh_id();
            let ball_m = scene.alloc_mesh_id();
            let floor_mat = scene.alloc_material_id();
            let ball_mat = scene.alloc_material_id();

            scene.upsert_material(floor_mat, GpuMaterialDesc::pbr([0.85, 0.83, 0.80], 0.92, 0.0));
            scene.upsert_material(
                ball_mat,
                GpuMaterialDesc::glass(1.5, 0.02, [0.04, 0.015, 0.01]),
            );
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                floor_m,
                make_quad(6.0, 0.0, [0.0, 1.0, 0.0]),
                None,
            ));
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                ball_m,
                make_uv_sphere(Vec3::new(0.0, 1.5, 0.0), 0.85, 16, 24),
                None,
            ));
            let fi = scene.alloc_instance_id();
            let bi = scene.alloc_instance_id();
            scene.upsert_instance(fi, floor_m, floor_mat, Mat4::IDENTITY, 0);
            scene.upsert_instance(
                bi,
                ball_m,
                ball_mat,
                Mat4::IDENTITY,
                GPU_INSTANCE_GLASS_OR_WATER,
            );
            if with_blocker {
                let blocker_m = scene.alloc_mesh_id();
                let dark_glass_mat = scene.alloc_material_id();
                // Strongly absorbing second glass pane placed between light and glass sphere.
                scene.upsert_material(
                    dark_glass_mat,
                    GpuMaterialDesc::glass(1.5, 0.02, [40.0, 40.0, 40.0]),
                );
                scene.upsert_mesh(ContractMeshAsset::from_triangles(
                    blocker_m,
                    make_box(2.5, 0.1, 2.5, Vec3::new(0.0, 2.8, 0.0)),
                    None,
                ));
                let ki = scene.alloc_instance_id();
                scene.upsert_instance(
                    ki,
                    blocker_m,
                    dark_glass_mat,
                    Mat4::IDENTITY,
                    GPU_INSTANCE_GLASS_OR_WATER,
                );
            }
            let lid = scene.alloc_light_id();
            scene.upsert_light(ContractLightEntry {
                id: lid,
                light: RaysHouseLight {
                    pos_radius: [0.0, 10.0, 0.0, 0.0],
                    color_power: [5.0, 4.8, 4.4, 5.0],
                    dir_kind: [0.0, -1.0, 0.0, 1.0],
                },
                tri_vertices: None,
                source_instance: None,
            });
            scene
        };

        let pt = ReferencePathTracer::new();
        // Aim tightly inside the sphere's shadow disk (r=0.85) so every pixel must go through
        // both the sphere and the absorbing pane above it.
        let cam = GpuPathCamera {
            origin: Vec3::new(0.0, 0.45, 0.55),
            target: Vec3::new(0.0, 0.0, 0.0),
            up: Vec3::Y,
            fov_y_radians: 30.0_f32.to_radians(),
            aspect_ratio: 1.0,
            aperture: 0.0,
            focus_dist: 0.7,
        };
        let caustics = ReferenceCausticsConfig {
            enabled: true,
            max_iters: 16,
            samples: 4,
        };
        let cfg_b2 = ReferencePtConfig {
            camera: cam,
            width: 12,
            height: 12,
            spp: 2,
            max_bounces: 2,
            sky_radiance: [0.0, 0.0, 0.0],
            shadow_bias: 1e-4,
            seed: 2026,
            clamp_radiance: 200.0,
        };

        // Positive control: unobstructed sphere at the same max_bounces = 2 must actually run
        // eval_caustics_at_hit and record caustic_hits > 0.
        let mut control_scene = build_scene(false);
        let (ctrl_out, ctrl_hits) = pt.render_with_caustics(&mut control_scene, &cfg_b2, caustics);

        // Obstructed scene (max_bounces = 2): eval_caustics_at_hit runs, and the unmodeled
        // absorbing pane must reject every sphere->light caustic connection (caustic_hits == 0).
        let mut scene = build_scene(true);
        let (b2_out, b2_hits) = pt.render_with_caustics(&mut scene, &cfg_b2, caustics);

        // Multi-bounce render (max_bounces = 4): floor center under sphere must stay pitch dark.
        // Note: a secondary bounce landing outside the sphere shadow can hit the sunlit outer floor
        // (|x| > 2.5, past the dark pane) or solve a heavily Beer-Lambert-attenuated path
        // (exp(-40 * 0.2) ≈ 3.4e-4) through the dark pane itself, so neither b4_hits nor
        // out.max_luminance is asserted to be zero; b2_hits == 0 and b2_out.max_luminance < 0.01
        // verify zero caustic leak across every pixel at max_bounces = 2.
        let (out, b4_hits) = pt.render_with_caustics(
            &mut scene,
            &ReferencePtConfig {
                max_bounces: 4,
                ..cfg_b2
            },
            caustics,
        );
        let (cx, cy) = project_world_to_pixel(&cam, 12, 12, Vec3::ZERO);
        let ctrl_center = luma_of(ctrl_out.pixels[(cy * 12 + cx) as usize]);
        let b2_center = luma_of(b2_out.pixels[(cy * 12 + cx) as usize]);
        let center = luma_of(out.pixels[(cy * 12 + cx) as usize]);
        let non_finite = out
            .pixels
            .iter()
            .chain(b2_out.pixels.iter())
            .chain(ctrl_out.pixels.iter())
            .filter(|px| px.iter().any(|c| !c.is_finite()))
            .count();
        eprintln!(
            "ABSORBING_PANE_ORACLE ctrl_hits={ctrl_hits} ctrl_center={ctrl_center:.4} b2_hits={b2_hits} b2_center={b2_center:.4} b2_max={:.4} b4_hits={b4_hits} center={center:.4} b4_max={:.4} non_finite={non_finite}",
            b2_out.max_luminance, out.max_luminance
        );
        assert_eq!(non_finite, 0);
        assert!(
            ctrl_hits > 0 && ctrl_center > 1.0,
            "unobstructed control sphere must produce bright caustic at max_bounces=2: hits={ctrl_hits}, center={ctrl_center:.4}"
        );
        assert_eq!(
            b2_hits, 0,
            "dark absorbing pane must reject intervening caustic connections inside sphere shadow"
        );
        assert!(
            b2_center < 0.01 && b2_out.max_luminance < 0.01 && center < 0.01,
            "dark absorbing second pane must block sphere caustic: b2_center={b2_center:.4}, b2_max={:.4}, center={center:.4}",
            b2_out.max_luminance
        );
    }

    #[test]
    fn area_light_caustic_no_double_counting_and_entry_cos_l() {
        let mut scene = GpuSceneContract::new();
        let floor_m = scene.alloc_mesh_id();
        let sheet_m = scene.alloc_mesh_id();
        let emit_m = scene.alloc_mesh_id();
        let floor_mat = scene.alloc_material_id();
        let sheet_mat = scene.alloc_material_id();
        let emit_mat = scene.alloc_material_id();

        scene.upsert_material(floor_mat, GpuMaterialDesc::pbr([0.85, 0.85, 0.85], 0.95, 0.0));
        scene.upsert_material(
            sheet_mat,
            GpuMaterialDesc::glass(1.333, 0.02, [0.02, 0.01, 0.01]),
        );
        let mut em = GpuMaterialDesc::pbr([0.0, 0.0, 0.0], 1.0, 0.0);
        em.emissive_power = [24.0, 24.0, 24.0, 24.0];
        scene.upsert_material(emit_mat, em);

        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            floor_m,
            make_quad(4.0, 0.0, [0.0, 1.0, 0.0]),
            None,
        ));
        // Two-sided closed glass slab (thickness 0.1) so air->glass->air eta^2 cancels to 1.0,
        // enabling an exact comparison between unbiased BSDF path tracing and SMS caustics.
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            sheet_m,
            make_box(3.5, 0.05, 3.5, Vec3::new(0.0, 0.8, 0.0)),
            None,
        ));
        // Downward-facing emissive area quad centered above the sheet (+X cross +Z = -Y).
        let half = 0.75f32;
        let ly = 2.0f32;
        let p0 = Vec3::new(-half, ly, -half);
        let p1 = Vec3::new(half, ly, -half);
        let p2 = Vec3::new(half, ly, half);
        let p3 = Vec3::new(-half, ly, half);
        let emit_tris = vec![
            GpuPathTriangle {
                p0: [p0.x, p0.y, p0.z, 1.0],
                p1: [p1.x, p1.y, p1.z, 1.0],
                p2: [p2.x, p2.y, p2.z, 1.0],
                n0: [0.0, -1.0, 0.0, 0.0],
                n1: [0.0, -1.0, 0.0, 0.0],
                n2: [0.0, -1.0, 0.0, 0.0],
                ..Default::default()
            },
            GpuPathTriangle {
                p0: [p0.x, p0.y, p0.z, 1.0],
                p1: [p2.x, p2.y, p2.z, 1.0],
                p2: [p3.x, p3.y, p3.z, 1.0],
                n0: [0.0, -1.0, 0.0, 0.0],
                n1: [0.0, -1.0, 0.0, 0.0],
                n2: [0.0, -1.0, 0.0, 0.0],
                ..Default::default()
            },
        ];
        scene.upsert_mesh(ContractMeshAsset::from_triangles(emit_m, emit_tris, None));

        let fi = scene.alloc_instance_id();
        let si = scene.alloc_instance_id();
        let ei = scene.alloc_instance_id();
        scene.upsert_instance(fi, floor_m, floor_mat, Mat4::IDENTITY, 0);
        scene.upsert_instance(
            si,
            sheet_m,
            sheet_mat,
            Mat4::IDENTITY,
            GPU_INSTANCE_GLASS_OR_WATER,
        );
        scene.upsert_instance(ei, emit_m, emit_mat, Mat4::IDENTITY, 0);

        for tri in [[p0, p1, p2], [p0, p2, p3]] {
            let lid = scene.alloc_light_id();
            let c = (tri[0] + tri[1] + tri[2]) / 3.0;
            let area = 0.5 * (tri[1] - tri[0]).cross(tri[2] - tri[0]).length();
            scene.upsert_light(ContractLightEntry {
                id: lid,
                light: RaysHouseLight {
                    pos_radius: [c.x, c.y, c.z, half],
                    color_power: [24.0, 24.0, 24.0, 24.0 * area * PI],
                    dir_kind: [0.0, -1.0, 0.0, 3.0],
                },
                tri_vertices: Some(tri),
                source_instance: Some(ei),
            });
        }

        let pt = ReferencePathTracer::new();
        let cam = GpuPathCamera {
            origin: Vec3::new(0.0, 0.45, 0.65),
            target: Vec3::new(0.0, 0.0, 0.0),
            up: Vec3::Y,
            fov_y_radians: 40.0_f32.to_radians(),
            aspect_ratio: 1.0,
            aperture: 0.0,
            focus_dist: 0.8,
        };
        let caustics = ReferenceCausticsConfig {
            enabled: true,
            max_iters: 16,
            samples: 1,
        };
        let cfg_b6 = ReferencePtConfig {
            camera: cam,
            width: 12,
            height: 12,
            spp: 128,
            max_bounces: 6,
            sky_radiance: [0.0, 0.0, 0.0],
            shadow_bias: 1e-4,
            seed: 4242,
            clamp_radiance: 200.0,
        };
        // Unbiased pure-BSDF reference (caustics OFF, max_bounces = 6) vs SMS (caustics ON, max_bounces = 6).
        // Double-counting would push `on / off` toward ~2.0; clean 2-interface path exclusion keeps it near 1.0.
        let (off_b6_out, off_hits) =
            pt.render_with_caustics(&mut scene, &cfg_b6, ReferenceCausticsConfig::default());
        let (on_b6_out, on_b6_hits) = pt.render_with_caustics(&mut scene, &cfg_b6, caustics);
        assert_eq!(off_hits, 0);
        assert!(on_b6_hits > 0);
        let ratio = on_b6_out.mean_luminance / off_b6_out.mean_luminance.max(1e-6);
        assert!(
            (0.90..=1.10).contains(&ratio),
            "area-light caustic must not double-count vs unbiased BSDF reference: bsdf_off={:.4}, sms_on={:.4}, ratio={ratio:.4}",
            off_b6_out.mean_luminance,
            on_b6_out.mean_luminance
        );
        eprintln!(
            "AREA_CAUSTIC_ORACLE bsdf_off_b6={:.4} sms_on_b6={:.4} ratio={ratio:.4} sms_hits={on_b6_hits}",
            off_b6_out.mean_luminance, on_b6_out.mean_luminance
        );
    }

    #[test]
    fn nonuniform_scale_normal_derivative_matches_intersection() {
        let mut scene = GpuSceneContract::new();
        let m = scene.alloc_mesh_id();
        let mat = scene.alloc_material_id();
        scene.upsert_material(mat, GpuMaterialDesc::glass(1.5, 0.02, [0.0, 0.0, 0.0]));
        let tris = vec![GpuPathTriangle {
            p0: [-1.0, 0.0, -1.0, 1.0],
            p1: [1.0, 0.0, -1.0, 1.0],
            p2: [0.0, 0.0, 1.0, 1.0],
            n0: Vec3::new(-0.35, 0.90, -0.25).normalize().extend(0.0).to_array(),
            n1: Vec3::new(0.45, 0.82, -0.35).normalize().extend(0.0).to_array(),
            n2: Vec3::new(0.05, 0.78, 0.62).normalize().extend(0.0).to_array(),
            ..Default::default()
        }];
        scene.upsert_mesh(ContractMeshAsset::from_triangles(m, tris, None));
        let inst = scene.alloc_instance_id();
        let scale = Mat4::from_scale(Vec3::new(3.0, 0.5, 1.25));
        scene.upsert_instance(inst, m, mat, scale, GPU_INSTANCE_GLASS_OR_WATER);
        let snap = scene.compile_snapshot();

        let hit0 = intersect_snapshot_cwbvh(
            &snap,
            Vec3::new(0.15, 2.0, -0.10),
            Vec3::NEG_Y,
            1e-4,
            10.0,
            false,
        )
        .expect("center hit");
        let (s, t) = (Vec3::X, Vec3::Z);
        let (dn_ds, dn_dt) = compute_normal_derivatives(&snap, &hit0, s, t);

        let eps = 1e-3f32;
        let hit_sp = intersect_snapshot_cwbvh(
            &snap,
            hit0.pos + s * eps + Vec3::Y,
            Vec3::NEG_Y,
            1e-4,
            10.0,
            false,
        )
        .expect("s+ hit");
        let hit_sm = intersect_snapshot_cwbvh(
            &snap,
            hit0.pos - s * eps + Vec3::Y,
            Vec3::NEG_Y,
            1e-4,
            10.0,
            false,
        )
        .expect("s- hit");
        let fd_s = (hit_sp.shading_normal - hit_sm.shading_normal) / (2.0 * eps);

        let hit_tp = intersect_snapshot_cwbvh(
            &snap,
            hit0.pos + t * eps + Vec3::Y,
            Vec3::NEG_Y,
            1e-4,
            10.0,
            false,
        )
        .expect("t+ hit");
        let hit_tm = intersect_snapshot_cwbvh(
            &snap,
            hit0.pos - t * eps + Vec3::Y,
            Vec3::NEG_Y,
            1e-4,
            10.0,
            false,
        )
        .expect("t- hit");
        let fd_t = (hit_tp.shading_normal - hit_tm.shading_normal) / (2.0 * eps);

        assert!(
            dn_ds.distance(fd_s) < 1e-3,
            "dn_ds mismatch under nonuniform scale: analytic={dn_ds:?}, fd={fd_s:?}"
        );
        assert!(
            dn_dt.distance(fd_t) < 1e-3,
            "dn_dt mismatch under nonuniform scale: analytic={dn_dt:?}, fd={fd_t:?}"
        );
    }

    #[test]
    fn parallel_ray_large_coord_slab_hits_without_cancellation() {
        use crate::rays_house::scene_contract::{
            GpuInstanceRecord, GpuTransform3x4, SceneDirtyState,
        };
        use crate::sexos_gpu::{Aabb3, Cwbvh8Node, TlasInstanceDesc};

        // Mirrors the W22-K1 / #1521 counterexample:
        // p.x = -8192, step.x = 2^-5 = 0.03125, qlo_x = 5 => child_min_x = -8191.84375.
        let p_x = -8192.0_f32;
        let step_exp_x: u8 = (-5_i32 + 127) as u8;
        let step_x = f32::from_bits((step_exp_x as u32) << 23);
        assert_eq!(step_x, 0.03125_f32);
        let qlo_x: u8 = 5;
        let qhi_x: u8 = 69;
        let child_min_x = p_x + qlo_x as f32 * step_x;
        let child_max_x = p_x + qhi_x as f32 * step_x;
        assert_eq!(child_min_x, -8191.84375_f32);

        let mut node = Cwbvh8Node {
            p: [p_x, -1.0, -1.0],
            e: [step_exp_x, 120, 120],
            imask: 0,
            child_base_idx: 0,
            tri_base_idx: 0,
            ..Cwbvh8Node::default()
        };
        node.meta[0] = 0x20; // leaf with 1 triangle at tri_off = 0
        node.qlo_x[0] = qlo_x;
        node.qhi_x[0] = qhi_x;
        node.qlo_y[0] = 0;
        node.qhi_y[0] = 255;
        node.qlo_z[0] = 0;
        node.qhi_z[0] = 255;

        let tri = GpuPathTriangle {
            p0: [child_min_x - 0.5, -1.0, 1.0, 1.0],
            p1: [child_min_x + 1.5, -1.0, 1.0, 1.0],
            p2: [child_min_x + 0.25, 1.0, 1.0, 1.0],
            n0: [0.0, 0.0, -1.0, 0.0],
            n1: [0.0, 0.0, -1.0, 0.0],
            n2: [0.0, 0.0, -1.0, 0.0],
            ..Default::default()
        };

        let id_xf = GpuTransform3x4::from_mat4(bevy_math::Mat4::IDENTITY);
        let snap = GpuSceneSnapshot {
            versions: SceneDirtyState::default(),
            instances: vec![GpuInstanceRecord {
                local_to_world: id_xf,
                prev_local_to_world: id_xf,
                world_to_local: id_xf,
                mesh_slot: 0,
                material_slot: 0,
                flags: 0,
                leaf_kind: 0,
                blas_node_offset: 0,
                blas_node_count: 1,
                tri_offset: 0,
                tri_count: 1,
                omm_offset: 0,
                tet_offset: 0,
                splat_or_prism_offset: 0,
                splat_or_prism_count: 0,
            }],
            instance_ids: vec![],
            instance_cull_masks: vec![0xFF],
            materials: vec![GpuMaterialDesc::pbr([0.8, 0.8, 0.8], 0.5, 0.0)],
            lights: vec![],
            light_entries: vec![],
            light_remap: Default::default(),
            cwbvh_nodes: vec![node],
            cwbvh_tris: vec![tri],
            cwbvh_omm_masks: vec![],
            raw_tris: vec![tri],
            raw_omm_masks: vec![],
            tet_rest_transforms: vec![],
            gaussian_splats: vec![],
            holo_prisms: vec![],
            holo_bricks: vec![],
            mesh_slices: vec![],
            tlas_instances: vec![TlasInstanceDesc {
                instance_id: 0,
                mesh_id: 0,
                local_to_world: bevy_math::Mat4::IDENTITY,
                world_to_local: bevy_math::Mat4::IDENTITY,
                world_bounds: Aabb3 {
                    min: Vec3::new(child_min_x, -1.0, -1.0),
                    max: Vec3::new(child_max_x, 1.0, 2.0),
                },
                flags: 0,
            }],
        };

        // 1. Exact parallel ray on child min X plane.
        let hit_exact = intersect_snapshot_cwbvh(
            &snap,
            Vec3::new(child_min_x, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            1e-4,
            100.0,
            false,
        )
        .expect("parallel X ray on qlo_x plane at x=-8191.84375 must hit at t=1");
        assert!((hit_exact.t - 1.0).abs() < 1e-6);

        // 2. 1-ULP rounding shift outside the negative min plane (still hits triangle).
        // Under the old 1e12 fallback this produced t0 = 4.88e8 > t_max = 100 and culled the hit.
        let ro_1ulp_neg = f32::from_bits(child_min_x.to_bits() + 1);
        assert!(ro_1ulp_neg < child_min_x);
        let hit_1ulp = intersect_snapshot_cwbvh(
            &snap,
            Vec3::new(ro_1ulp_neg, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            1e-4,
            100.0,
            false,
        )
        .expect("parallel X ray 1 ULP outside qlo_x plane at x=-8191.84375 must not be culled");
        assert!((hit_1ulp.t - 1.0).abs() < 1e-6);

        // 3. Nearly-parallel ray (d.x = 1e-11, above old 1e-12 cutoff) with 1-ULP shift.
        let hit_np = intersect_snapshot_cwbvh(
            &snap,
            Vec3::new(ro_1ulp_neg, 0.0, 0.0),
            Vec3::new(1e-11, 0.0, 1.0),
            1e-4,
            100.0,
            false,
        )
        .expect("nearly-parallel X ray (d.x=1e-11) 1 ULP outside qlo_x plane must not be culled");
        assert!((hit_np.t - 1.0).abs() < 1e-6);

        // 4. Strictly outside the slab must miss cleanly.
        assert!(
            intersect_snapshot_cwbvh(
                &snap,
                Vec3::new(child_min_x - 0.25, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                1e-4,
                100.0,
                false,
            )
            .is_none()
        );
    }
}
