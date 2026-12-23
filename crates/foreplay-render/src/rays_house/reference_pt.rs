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
use crate::sexos_gpu::Aabb3;

use super::light_tree::LightTree;
use super::scene_contract::{GpuSceneContract, GpuSceneSnapshot, HeterogeneousLeafKind};
use super::{INSTANCE_FLAG_CUTOUT_OMM, INSTANCE_FLAG_GLASS_OR_WATER};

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
    tri_area: f32,
    emissive: Vec3,
}

/// Headless Pre-Tonemap Linear-HDR Reference Path Tracer.
#[derive(Clone, Debug, Default)]
pub struct ReferencePathTracer;

impl ReferencePathTracer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// Render a [`GpuSceneContract`] into exposure-independent linear `RGBA32F` pixels.
    #[must_use]
    pub fn render(
        &self,
        scene: &mut GpuSceneContract,
        config: &ReferencePtConfig,
    ) -> ReferencePtOutput {
        let t0 = Instant::now();
        let snap = scene.compile_snapshot();
        let light_tree = LightTree::build_cpu(&snap.lights);
        let w = config.width.max(1);
        let h = config.height.max(1);
        let spp = config.spp.max(1);

        let cam = &config.camera;
        let forward = (cam.target - cam.origin).normalize_or_zero();
        let right = forward.cross(cam.up).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let tan_half = (cam.fov_y_radians * 0.5).tan();
        let aspect = (w as f32) / (h as f32);

        let mut pixels = Vec::with_capacity((w * h) as usize);
        let mut luma_sum = 0.0f64;
        let mut max_luma = 0.0f64;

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

                    let mut rad =
                        self.trace_path(&snap, &light_tree, cam.origin, rd, config, &mut rng);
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
        ReferencePtOutput {
            width: w,
            height: h,
            spp,
            pixels,
            mean_luminance: luma_sum / count,
            max_luminance: max_luma,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }

    fn trace_path(
        &self,
        snap: &GpuSceneSnapshot,
        light_tree: &LightTree,
        mut ro: Vec3,
        mut rd: Vec3,
        config: &ReferencePtConfig,
        rng: &mut Rng64,
    ) -> Vec3 {
        let mut radiance = Vec3::ZERO;
        let mut throughput = Vec3::ONE;
        let mut prev_bsdf_pdf = 0.0f32;
        let mut prev_was_specular = true;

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
                let mut sigma = Vec3::new(
                    mat.beer_tint_flags[0],
                    mat.beer_tint_flags[1],
                    mat.beer_tint_flags[2],
                );
                if sigma.length_squared() <= 1e-8 {
                    sigma = Vec3::splat(mat.pbr_params[3].max(0.0));
                }
                let transmittance = Vec3::new(
                    (-sigma.x * hit.t).exp(),
                    (-sigma.y * hit.t).exp(),
                    (-sigma.z * hit.t).exp(),
                );
                throughput *= transmittance;
            }

            // Emissive surface hit with MIS against NEE
            let emit = hit.emissive
                + Vec3::new(
                    mat.emissive_power[0],
                    mat.emissive_power[1],
                    mat.emissive_power[2],
                );
            if emit.length_squared() > 0.0 && hit.front_face {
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

            let is_glass = (inst_flags & INSTANCE_FLAG_GLASS_OR_WATER) != 0
                || mat.albedo_opacity[3] < 0.5
                || mat.pbr_params[3] > 0.0;

            if is_glass {
                let ior = mat.pbr_params[2].max(1.0);
                let eta = if hit.front_face { 1.0 / ior } else { ior };
                let cos_i = (-rd).dot(hit.shading_normal).clamp(0.0, 1.0);
                let fresnel = fresnel_dielectric(cos_i, eta);
                let refracted = refract_vec(rd, hit.shading_normal, eta);
                if rng.next_f32() < fresnel || refracted.is_none() {
                    rd = reflect_vec(rd, hit.shading_normal).normalize_or_zero();
                    ro = hit.pos + hit.shading_normal * config.shadow_bias;
                } else {
                    rd = refracted.unwrap().normalize_or_zero();
                    ro = hit.pos - hit.shading_normal * config.shadow_bias;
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
fn fresnel_dielectric(cos_theta_i: f32, eta: f32) -> f32 {
    let r0 = ((1.0 - eta) / (1.0 + eta)).powi(2);
    r0 + (1.0 - r0) * (1.0 - cos_theta_i.clamp(0.0, 1.0)).powi(5)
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

/// Traverse `GpuSceneSnapshot`'s `Cwbvh8` hierarchy with `SoftwareOmm64` & `TetRestPoseFInv`.
fn intersect_snapshot_cwbvh(
    snap: &GpuSceneSnapshot,
    world_ro: Vec3,
    world_rd: Vec3,
    t_min: f32,
    mut best_t: f32,
    any_hit: bool,
) -> Option<PtHit> {
    let mut best: Option<PtHit> = None;

    for (inst_slot, inst) in snap.instances.iter().enumerate() {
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

        let inv_rd = Vec3::new(
            if local_rd.x.abs() > 1e-12 {
                1.0 / local_rd.x
            } else {
                1e12
            },
            if local_rd.y.abs() > 1e-12 {
                1.0 / local_rd.y
            } else {
                1e12
            },
            if local_rd.z.abs() > 1e-12 {
                1.0 / local_rd.z
            } else {
                1e12
            },
        );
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

            for s in 0..8usize {
                let meta = n.meta[s];
                if meta == 0 {
                    continue;
                }
                let aabb = Aabb3 {
                    min: Vec3::new(
                        p.x + n.qlo_x[s] as f32 * step.x,
                        p.y + n.qlo_y[s] as f32 * step.y,
                        p.z + n.qlo_z[s] as f32 * step.z,
                    ),
                    max: Vec3::new(
                        p.x + n.qhi_x[s] as f32 * step.x,
                        p.y + n.qhi_y[s] as f32 * step.y,
                        p.z + n.qhi_z[s] as f32 * step.z,
                    ),
                };
                if aabb.intersect_ray(local_ro, inv_rd, best_t).is_none() {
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
}
