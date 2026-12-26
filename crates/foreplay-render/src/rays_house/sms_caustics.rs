// SPDX-License-Identifier: MPL-2.0
//! GPU Specular Manifold Sampling (SMS) Caustics (`foreplay-render::rays_house::sms_caustics`).
//!
//! Hardware-resident `wgpu 30` compute pipeline implementing tangent-space Newton-Raphson
//! refraction manifold stepping with cooperative workgroup-shared seed tiling and analytic
//! Coddington 1D focusing Jacobians (mirroring [`super::pathtracing_turbo::analytic_refract_jacobian_1d`]).

#![forbid(unsafe_code)]

use std::f32::consts::PI;

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use crate::WgpuRenderDevice;
use crate::gpu_pathtracer::GpuPathTriangle;

use super::pathtracing_turbo::{TurboBvhNode, analytic_refract_jacobian_1d};
use super::{RaysHouseLight, RaysHouseSurface};

/// Workgroup size for [`WGSL_SMS_CAUSTICS_COMPUTE`].
pub const SMS_WORKGROUP_SIZE: u32 = 64;

/// Maximum storage buffer bindings used by [`WGSL_SMS_CAUSTICS_COMPUTE`].
pub const SMS_STORAGE_BUFFER_COUNT: usize = 6;

/// Workgroup shared-memory budget used by [`WGSL_SMS_CAUSTICS_COMPUTE`] (`2 * 64 * 16 = 2,048 B`).
pub const SMS_WORKGROUP_SHARED_BYTES: usize = 2 * (SMS_WORKGROUP_SIZE as usize) * 16;

/// Maximum workgroups dispatched per dimension (`wgpu 30` default limit).
const MAX_WORKGROUPS_PER_DIM: u32 = 65_535;

/// Canonical 32-byte uniform block uploaded to `@binding(0)` of [`WGSL_SMS_CAUSTICS_COMPUTE`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SmsUniforms {
    /// Total number of surface pixels to evaluate.
    pub pixel_count: u32,
    /// Number of lights in the light buffer.
    pub light_count: u32,
    /// Number of specular manifold seed records.
    pub seed_count: u32,
    /// Number of nodes in the `TurboBvhNode` acceleration structure (`0` disables BVH occlusion).
    pub bvh_node_count: u32,
    /// Maximum Newton-Raphson iterations per seed (`1..=16`).
    pub max_iters: u32,
    /// Fallback relative refractive index `eta = n_i / n_t` when seed `ior <= 1.0`.
    pub eta_default: f32,
    /// Global multiplier applied to per-seed signed curvature `1 / R`.
    pub curvature_scale: f32,
    /// Ambient floor radiance multiplier for diffuse receivers when caustics miss.
    pub ambient_floor: f32,
}

const _: () = assert!(std::mem::size_of::<SmsUniforms>() == 32);

impl Default for SmsUniforms {
    fn default() -> Self {
        Self {
            pixel_count: 0,
            light_count: 0,
            seed_count: 0,
            bvh_node_count: 0,
            max_iters: 8,
            eta_default: 1.0 / 1.5,
            curvature_scale: 1.0,
            ambient_floor: 0.02,
        }
    }
}

/// Canonical 32-byte specular manifold seed uploaded to `@binding(2)` of [`WGSL_SMS_CAUSTICS_COMPUTE`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SmsSeedRecord {
    /// `xyz` = world-space seed position on refractive interface, `w` = signed curvature `1 / R`.
    pub pos_curvature: [f32; 4],
    /// `xyz` = unit shading normal on incident side, `w` = refractive index `n_t` (e.g. `1.5`).
    pub normal_ior: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SmsSeedRecord>() == 32);

impl SmsSeedRecord {
    /// Construct a new refractive manifold seed record.
    #[inline]
    #[must_use]
    pub fn new(pos: Vec3, normal: Vec3, curvature: f32, ior: f32) -> Self {
        let n = normal.normalize_or_zero();
        Self {
            pos_curvature: [pos.x, pos.y, pos.z, curvature],
            normal_ior: [n.x, n.y, n.z, ior],
        }
    }
}

/// Result of the CPU reference SMS caustic solver for a single receiver pixel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SmsPixelResult {
    /// Linear HDR caustic + ambient RGB radiance.
    pub radiance: [f32; 3],
    /// Analytic Coddington 1D focusing gain of the best converged seed.
    pub focus_gain: f32,
    /// Newton-Raphson iterations executed for the winning seed.
    pub iters: u32,
    /// Whether at least one seed converged within the half-vector residual tolerance.
    pub converged: bool,
}

/// Hardware `wgpu 30` WGSL compute shader for Specular Manifold Sampling (SMS) caustics.
///
/// Resource layout (1 uniform + 6 storage buffers):
/// - `@binding(0)` uniform `SmsUniforms` (32 B)
/// - `@binding(1)` read storage `array<RaysHouseSurface>`
/// - `@binding(2)` read storage `array<SmsSeedRecord>`
/// - `@binding(3)` read storage `array<RaysHouseLight>`
/// - `@binding(4)` read storage `array<GpuPathTriangle>`
/// - `@binding(5)` read storage `array<TurboBvhNode>`
/// - `@binding(6)` read_write storage `array<vec4<f32>>` (linear HDR RGB + focus gain)
///
/// Workgroup shared memory:
/// - `wg_seed_pos`: `array<vec4<f32>, 64>` = `1,024 B`
/// - `wg_seed_nrm`: `array<vec4<f32>, 64>` = `1,024 B`
/// Total: `2,048 B` (`<= 16 KiB`).
pub const WGSL_SMS_CAUSTICS_COMPUTE: &str = r#"
struct SmsUniforms {
    pixel_count: u32,
    light_count: u32,
    seed_count: u32,
    bvh_node_count: u32,
    max_iters: u32,
    eta_default: f32,
    curvature_scale: f32,
    ambient_floor: f32,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

struct SmsSeedRecord {
    pos_curvature: vec4<f32>,
    normal_ior: vec4<f32>,
};

struct RaysHouseLight {
    pos_radius: vec4<f32>,
    color_power: vec4<f32>,
    dir_kind: vec4<f32>,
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

@group(0) @binding(0) var<uniform> u: SmsUniforms;
@group(0) @binding(1) var<storage, read> surfaces: array<RaysHouseSurface>;
@group(0) @binding(2) var<storage, read> seeds: array<SmsSeedRecord>;
@group(0) @binding(3) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(4) var<storage, read> triangles: array<GpuPathTriangle>;
@group(0) @binding(5) var<storage, read> bvh_nodes: array<TurboBvhNode>;
@group(0) @binding(6) var<storage, read_write> out_caustics: array<vec4<f32>>;

var<workgroup> wg_seed_pos: array<vec4<f32>, 64>;
var<workgroup> wg_seed_nrm: array<vec4<f32>, 64>;

const PI: f32 = 3.14159265359;
const MAX_FOCUS_GAIN: f32 = 64.0;
const RESIDUAL_TOL: f32 = 1e-4;

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-12) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn sanitize_pos(x: f32) -> f32 {
    if (!(x == x) || x < 0.0) {
        return 0.0;
    }
    return min(x, 65504.0);
}

fn build_tangent_basis(n: vec3<f32>) -> mat2x3<f32> {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.9);
    let t1 = safe_normalize(cross(up, n), vec3<f32>(1.0, 0.0, 0.0));
    let t2 = safe_normalize(cross(n, t1), vec3<f32>(0.0, 0.0, 1.0));
    return mat2x3<f32>(t1, t2);
}

fn schlick_fresnel(cos_i: f32, eta: f32) -> f32 {
    let r0_root = (1.0 - eta) / max(1.0 + eta, 1e-4);
    let r0 = r0_root * r0_root;
    let m = clamp(1.0 - abs(cos_i), 0.0, 1.0);
    let m2 = m * m;
    return clamp(r0 + (1.0 - r0) * (m2 * m2 * m), 0.0, 1.0);
}

fn analytic_refract_jacobian_1d(
    eta: f32,
    cos_i: f32,
    cos_t: f32,
    curvature: f32,
    dist_in: f32,
    dist_out: f32,
) -> f32 {
    let ci = clamp(abs(cos_i), 1e-4, 1.0);
    let ct = clamp(abs(cos_t), 1e-4, 1.0);
    let d_in = max(dist_in, 1e-6);
    let d_out = max(dist_out, 1e-6);
    let term_in = (eta * ci * ci) / d_in;
    let term_out = (ct * ct) / d_out;
    let power = (ct - eta * ci) * curvature;
    let det = d_out * (term_in + term_out - power);
    let denom = max(abs(det), 1e-6);
    return min(1.0 / denom, MAX_FOCUS_GAIN);
}

fn intersect_aabb(ro: vec3<f32>, inv_d: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, t_max: f32) -> bool {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let t_small = min(t0, t1);
    let t_big = max(t0, t1);
    let t_enter = max(max(t_small.x, t_small.y), max(t_small.z, 0.0));
    let t_exit = min(min(t_big.x, t_big.y), min(t_big.z, t_max));
    return t_exit >= t_enter;
}

fn intersect_tri(ro: vec3<f32>, rd: vec3<f32>, tri: GpuPathTriangle, t_max: f32) -> bool {
    let e1 = tri.p1.xyz - tri.p0.xyz;
    let e2 = tri.p2.xyz - tri.p0.xyz;
    let pvec = cross(rd, e2);
    let det = dot(e1, pvec);
    if (abs(det) < 1e-7) {
        return false;
    }
    let inv_det = 1.0 / det;
    let tvec = ro - tri.p0.xyz;
    let u_b = dot(tvec, pvec) * inv_det;
    if (u_b < 0.0 || u_b > 1.0) {
        return false;
    }
    let qvec = cross(tvec, e1);
    let v_b = dot(rd, qvec) * inv_det;
    if (v_b < 0.0 || (u_b + v_b) > 1.0) {
        return false;
    }
    let t = dot(e2, qvec) * inv_det;
    return t > 1e-3 && t < t_max;
}

fn bvh_occluded(ro: vec3<f32>, rd: vec3<f32>, max_dist: f32) -> bool {
    if (u.bvh_node_count == 0u) {
        return false;
    }
    let inv_d = vec3<f32>(
        select(1.0 / rd.x, 1e30, abs(rd.x) < 1e-8),
        select(1.0 / rd.y, 1e30, abs(rd.y) < 1e-8),
        select(1.0 / rd.z, 1e30, abs(rd.z) < 1e-8),
    );
    var stack: array<u32, 32>;
    var sp: u32 = 0u;
    stack[0] = 0u;
    sp = 1u;

    while (sp > 0u) {
        sp = sp - 1u;
        let node_idx = stack[sp];
        let node_len = arrayLength(&bvh_nodes);
        if (node_idx >= u.bvh_node_count || node_idx >= node_len) {
            continue;
        }
        let node = bvh_nodes[node_idx];
        if (!intersect_aabb(ro, inv_d, node.min_left.xyz, node.max_count.xyz, max_dist)) {
            continue;
        }
        let tri_count = bitcast<u32>(node.max_count.w);
        let left_or_first = bitcast<u32>(node.min_left.w);
        if (tri_count > 0u) {
            let tri_len = arrayLength(&triangles);
            for (var i: u32 = 0u; i < tri_count; i = i + 1u) {
                if (left_or_first >= tri_len || i >= tri_len - left_or_first) {
                    break;
                }
                let tri = triangles[left_or_first + i];
                if (tri.material_params.z > 1.01) {
                    continue;
                }
                if (intersect_tri(ro, rd, tri, max_dist)) {
                    return true;
                }
            }
        } else if (sp + 2u <= 32u) {
            if (left_or_first < node_len && 1u < node_len - left_or_first && left_or_first + 1u < u.bvh_node_count) {
                stack[sp] = left_or_first;
                stack[sp + 1u] = left_or_first + 1u;
                sp = sp + 2u;
            }
        }
    }
    return false;
}

@compute @workgroup_size(64, 1, 1)
fn sms_caustics_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let pixel_idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    let in_bounds = pixel_idx < u.pixel_count;

    var surf: RaysHouseSurface;
    var is_active = false;
    var x_r = vec3<f32>(0.0);
    var n_r = vec3<f32>(0.0, 1.0, 0.0);
    var albedo = vec3<f32>(0.0);
    if (in_bounds) {
        surf = surfaces[pixel_idx];
        if (surf.pos_depth.w >= 0.0) {
            is_active = true;
            x_r = surf.pos_depth.xyz;
            n_r = safe_normalize(surf.normal_roughness.xyz, vec3<f32>(0.0, 1.0, 0.0));
            albedo = max(surf.albedo_metallic.rgb, vec3<f32>(0.0));
        }
    }

    var accum_rad = vec3<f32>(0.0);
    var best_gain: f32 = 0.0;
    var any_converged = false;

    let max_iters = clamp(u.max_iters, 1u, 16u);
    let tile_count = (u.seed_count + 63u) / 64u;

    for (var tile: u32 = 0u; tile < tile_count; tile = tile + 1u) {
        let load_idx = tile * 64u + lid.x;
        if (load_idx < u.seed_count) {
            let s = seeds[load_idx];
            wg_seed_pos[lid.x] = s.pos_curvature;
            wg_seed_nrm[lid.x] = s.normal_ior;
        } else {
            wg_seed_pos[lid.x] = vec4<f32>(0.0);
            wg_seed_nrm[lid.x] = vec4<f32>(0.0, 1.0, 0.0, 1.5);
        }
        workgroupBarrier();

        if (is_active && u.light_count > 0u) {
            let valid_in_tile = min(64u, u.seed_count - tile * 64u);
            for (var si: u32 = 0u; si < valid_in_tile; si = si + 1u) {
                let s_pos_k = wg_seed_pos[si];
                let s_nrm_ior = wg_seed_nrm[si];
                let x0 = s_pos_k.xyz;
                let k = s_pos_k.w * u.curvature_scale;
                let n0 = safe_normalize(s_nrm_ior.xyz, vec3<f32>(0.0, 1.0, 0.0));
                let ior = s_nrm_ior.w;
                let eta = select(clamp(u.eta_default, 0.25, 4.0), 1.0 / clamp(ior, 1.001, 4.0), ior > 1.0);

                for (var li: u32 = 0u; li < u.light_count; li = li + 1u) {
                    let light = lights[li];
                    let is_dir = light.dir_kind.w > 0.5 && light.dir_kind.w < 1.5;
                    let x_l = select(
                        light.pos_radius.xyz,
                        x0 - safe_normalize(light.dir_kind.xyz, vec3<f32>(0.0, -1.0, 0.0)) * 100.0,
                        is_dir,
                    );

                    var x = x0;
                    var n = n0;
                    var converged = false;
                    var cos_i: f32 = 1.0;
                    var cos_t: f32 = 1.0;
                    var dist_in: f32 = 1.0;
                    var dist_out: f32 = 1.0;
                    var wi = vec3<f32>(0.0, 1.0, 0.0);
                    var wo = vec3<f32>(0.0, -1.0, 0.0);

                    for (var iter: u32 = 0u; iter < max_iters; iter = iter + 1u) {
                        let vi = x_l - x;
                        let vo = x_r - x;
                        dist_in = max(length(vi), 1e-4);
                        dist_out = max(length(vo), 1e-4);
                        wi = vi / dist_in;
                        wo = vo / dist_out;

                        if (dot(wi, n) < 0.0) {
                            n = -n;
                        }
                        if (dot(wo, n) >= 0.0) {
                            break;
                        }

                        cos_i = clamp(abs(dot(wi, n)), 1e-4, 1.0);
                        cos_t = clamp(abs(dot(wo, n)), 1e-4, 1.0);

                        let h_vec = -(eta * wi + wo);
                        let h_len = max(length(h_vec), 1e-5);
                        let h = h_vec / h_len;

                        let basis = build_tangent_basis(n);
                        let t1 = basis[0];
                        let t2 = basis[1];

                        let c1 = dot(t1, h) - dot(t1, n);
                        let c2 = dot(t2, h) - dot(t2, n);
                        let res = sqrt(c1 * c1 + c2 * c2);
                        if (res < RESIDUAL_TOL) {
                            converged = true;
                            break;
                        }

                        let inv_h = 1.0 / h_len;
                        let term_in = eta / dist_in;
                        let term_out = 1.0 / dist_out;
                        let a_base = (term_in + term_out) * inv_h;
                        let damping = 0.05;

                        let wi_t1 = dot(wi, t1);
                        let wo_t1 = dot(wo, t1);
                        let wi_t2 = dot(wi, t2);
                        let wo_t2 = dot(wo, t2);
                        let j11 = a_base * (1.0 - (wi_t1 * wi_t1 + wo_t1 * wo_t1)) - k;
                        let j22 = a_base * (1.0 - (wi_t2 * wi_t2 + wo_t2 * wo_t2)) - k;
                        let diag1 = select(j11, j11 + damping, abs(j11) < 1e-3);
                        let diag2 = select(j22, j22 + damping, abs(j22) < 1e-3);

                        // Safe positive-definite damped Newton step toward Snell alignment.
                        let scale1 = max(abs(diag1), 0.1);
                        let scale2 = max(abs(diag2), 0.1);
                        var du = -c1 / scale1;
                        var dv = -c2 / scale2;
                        let step_len = sqrt(du * du + dv * dv);
                        if (step_len > 0.35) {
                            let s = 0.35 / step_len;
                            du = du * s;
                            dv = dv * s;
                        }
                        x = x + t1 * du + t2 * dv;
                        // Update spherical manifold normal along local curvature.
                        let dx = x - x0;
                        n = safe_normalize(n0 + k * dx, n0);
                    }

                    if (converged) {
                        let ndotl_r = max(dot(n_r, -wo), 0.0);
                        if (ndotl_r > 0.0) {
                            let shadow_origin = x + n * 1e-3;
                            let occluded = bvh_occluded(shadow_origin, wi, dist_in - 2e-3);
                            if (!occluded) {
                                let eff_dist_in = select(dist_in, 1e6, is_dir);
                                let gain = analytic_refract_jacobian_1d(eta, cos_i, cos_t, k, eff_dist_in, dist_out);
                                let fresnel_t = 1.0 - schlick_fresnel(cos_i, eta);
                                let power_w = max(light.color_power.w, 1.0);
                                let contrib = light.color_power.rgb * power_w * (albedo / PI) * ndotl_r * fresnel_t * gain;
                                accum_rad = accum_rad + vec3<f32>(
                                    sanitize_pos(contrib.x),
                                    sanitize_pos(contrib.y),
                                    sanitize_pos(contrib.z),
                                );
                                best_gain = max(best_gain, gain);
                                any_converged = true;
                            }
                        }
                    }
                }
            }
        }
        workgroupBarrier();
    }

    if (in_bounds) {
        if (is_active && u.ambient_floor > 0.0) {
            var amb = albedo * u.ambient_floor;
            if (u.light_count > 0u) {
                let l0 = lights[0];
                let l_dir = select(
                    safe_normalize(l0.pos_radius.xyz - x_r, vec3<f32>(0.0, 1.0, 0.0)),
                    -safe_normalize(l0.dir_kind.xyz, vec3<f32>(0.0, -1.0, 0.0)),
                    l0.dir_kind.w > 0.5 && l0.dir_kind.w < 1.5,
                );
                let ndl = max(dot(n_r, l_dir), 0.15);
                amb = amb * ndl * max(l0.color_power.rgb, vec3<f32>(0.1));
            }
            accum_rad = accum_rad + amb;
        }
        let flag = select(0.0, best_gain, any_converged);
        out_caustics[pixel_idx] = vec4<f32>(
            sanitize_pos(accum_rad.x),
            sanitize_pos(accum_rad.y),
            sanitize_pos(accum_rad.z),
            sanitize_pos(flag),
        );
    }
}
"#;

#[inline]
fn build_tangent_basis_cpu(n: Vec3) -> (Vec3, Vec3) {
    let up = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let t1 = up.cross(n).normalize_or(Vec3::X);
    let t2 = n.cross(t1).normalize_or(Vec3::Z);
    (t1, t2)
}

#[inline]
fn schlick_fresnel_cpu(cos_i: f32, eta: f32) -> f32 {
    let r0_root = (1.0 - eta) / (1.0 + eta).max(1e-4);
    let r0 = r0_root * r0_root;
    let m = (1.0 - cos_i.abs()).clamp(0.0, 1.0);
    let m2 = m * m;
    (r0 + (1.0 - r0) * (m2 * m2 * m)).clamp(0.0, 1.0)
}

#[inline]
fn sanitize_pos_cpu(x: f32) -> f32 {
    if !x.is_finite() || x < 0.0 {
        0.0
    } else {
        x.min(65_504.0)
    }
}

#[inline]
fn intersect_aabb_cpu(ro: Vec3, inv_d: Vec3, bmin: Vec3, bmax: Vec3, t_max: f32) -> bool {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let t_small = t0.min(t1);
    let t_big = t0.max(t1);
    let t_enter = t_small.x.max(t_small.y).max(t_small.z.max(0.0));
    let t_exit = t_big.x.min(t_big.y).min(t_big.z.min(t_max));
    t_exit >= t_enter
}

#[inline]
fn intersect_tri_cpu(ro: Vec3, rd: Vec3, tri: &GpuPathTriangle, t_max: f32) -> bool {
    let p0 = Vec3::new(tri.p0[0], tri.p0[1], tri.p0[2]);
    let p1 = Vec3::new(tri.p1[0], tri.p1[1], tri.p1[2]);
    let p2 = Vec3::new(tri.p2[0], tri.p2[1], tri.p2[2]);
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let pvec = rd.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < 1e-7 {
        return false;
    }
    let inv_det = 1.0 / det;
    let tvec = ro - p0;
    let u_b = tvec.dot(pvec) * inv_det;
    if !(0.0..=1.0).contains(&u_b) {
        return false;
    }
    let qvec = tvec.cross(e1);
    let v_b = rd.dot(qvec) * inv_det;
    if v_b < 0.0 || (u_b + v_b) > 1.0 {
        return false;
    }
    let t = e2.dot(qvec) * inv_det;
    t > 1e-3 && t < t_max
}

fn bvh_occluded_cpu(
    ro: Vec3,
    rd: Vec3,
    max_dist: f32,
    triangles: &[GpuPathTriangle],
    bvh_nodes: &[TurboBvhNode],
    bvh_node_count: u32,
) -> bool {
    let node_limit = (bvh_node_count as usize).min(bvh_nodes.len());
    if node_limit == 0 || triangles.is_empty() {
        return false;
    }
    let inv_d = Vec3::new(
        if rd.x.abs() < 1e-8 { 1e30 } else { 1.0 / rd.x },
        if rd.y.abs() < 1e-8 { 1e30 } else { 1.0 / rd.y },
        if rd.z.abs() < 1e-8 { 1e30 } else { 1.0 / rd.z },
    );
    let mut stack = [0usize; 32];
    let mut sp = 1usize;

    while sp > 0 {
        sp -= 1;
        let node_idx = stack[sp];
        if node_idx >= node_limit {
            continue;
        }
        let node = &bvh_nodes[node_idx];
        let bmin = Vec3::new(node.min_left[0], node.min_left[1], node.min_left[2]);
        let bmax = Vec3::new(node.max_count[0], node.max_count[1], node.max_count[2]);
        if !intersect_aabb_cpu(ro, inv_d, bmin, bmax, max_dist) {
            continue;
        }
        let tri_count = node.max_count[3].to_bits() as usize;
        let left_or_first = node.min_left[3].to_bits() as usize;
        if tri_count > 0 {
            let tri_len = triangles.len();
            for i in 0..tri_count {
                if left_or_first >= tri_len || i >= tri_len - left_or_first {
                    break;
                }
                let tri = &triangles[left_or_first + i];
                if tri.material_params[2] > 1.01 {
                    continue;
                }
                if intersect_tri_cpu(ro, rd, tri, max_dist) {
                    return true;
                }
            }
        } else if sp + 2 <= 32
            && left_or_first < node_limit
            && 1 < node_limit - left_or_first
        {
            stack[sp] = left_or_first;
            stack[sp + 1] = left_or_first + 1;
            sp += 2;
        }
    }
    false
}

/// CPU reference solver mirroring [`WGSL_SMS_CAUSTICS_COMPUTE`] for a single receiver pixel
/// without BVH occlusion (see [`solve_sms_caustic_pixel_with_bvh`] for shadow parity).
#[must_use]
pub fn solve_sms_caustic_pixel(
    surface: &RaysHouseSurface,
    seed: &SmsSeedRecord,
    light: &RaysHouseLight,
    uniforms: &SmsUniforms,
) -> SmsPixelResult {
    solve_sms_caustic_pixel_with_bvh(surface, seed, light, uniforms, &[], &[])
}

/// CPU reference solver mirroring [`WGSL_SMS_CAUSTICS_COMPUTE`] for a single receiver pixel
/// with optional BVH2 shadow occlusion parity.
///
/// Uses the exact same tangent-space Newton-Raphson refraction stepping and calls
/// [`analytic_refract_jacobian_1d`] directly for exact focusing-gain parity.
#[must_use]
pub fn solve_sms_caustic_pixel_with_bvh(
    surface: &RaysHouseSurface,
    seed: &SmsSeedRecord,
    light: &RaysHouseLight,
    uniforms: &SmsUniforms,
    triangles: &[GpuPathTriangle],
    bvh_nodes: &[TurboBvhNode],
) -> SmsPixelResult {
    const MAX_FOCUS_GAIN: f32 = 64.0;
    const RESIDUAL_TOL: f32 = 1e-4;

    if surface.pos_depth[3] < 0.0 {
        return SmsPixelResult::default();
    }

    let x_r = Vec3::new(
        surface.pos_depth[0],
        surface.pos_depth[1],
        surface.pos_depth[2],
    );
    let n_r = Vec3::new(
        surface.normal_roughness[0],
        surface.normal_roughness[1],
        surface.normal_roughness[2],
    )
    .normalize_or(Vec3::Y);
    let albedo = Vec3::new(
        surface.albedo_metallic[0].max(0.0),
        surface.albedo_metallic[1].max(0.0),
        surface.albedo_metallic[2].max(0.0),
    );

    let x0 = Vec3::new(
        seed.pos_curvature[0],
        seed.pos_curvature[1],
        seed.pos_curvature[2],
    );
    let k = seed.pos_curvature[3] * uniforms.curvature_scale;
    let n0 =
        Vec3::new(seed.normal_ior[0], seed.normal_ior[1], seed.normal_ior[2]).normalize_or(Vec3::Y);
    let ior = seed.normal_ior[3];
    let eta = if ior > 1.0 {
        1.0 / ior.clamp(1.001, 4.0)
    } else {
        uniforms.eta_default.clamp(0.25, 4.0)
    };

    let is_dir = light.dir_kind[3] > 0.5 && light.dir_kind[3] < 1.5;
    let x_l = if is_dir {
        let dir = Vec3::new(light.dir_kind[0], light.dir_kind[1], light.dir_kind[2])
            .normalize_or(Vec3::NEG_Y);
        x0 - dir * 100.0
    } else {
        Vec3::new(
            light.pos_radius[0],
            light.pos_radius[1],
            light.pos_radius[2],
        )
    };

    let max_iters = uniforms.max_iters.clamp(1, 16);
    let mut x = x0;
    let mut n = n0;
    let mut converged = false;
    let mut iters_used = 0u32;
    let mut cos_i = 1.0f32;
    let mut cos_t = 1.0f32;
    let mut dist_in = 1.0f32;
    let mut dist_out = 1.0f32;
    let mut wi = Vec3::Y;
    let mut wo = Vec3::NEG_Y;

    for iter in 0..max_iters {
        iters_used = iter + 1;
        let vi = x_l - x;
        let vo = x_r - x;
        dist_in = vi.length().max(1e-4);
        dist_out = vo.length().max(1e-4);
        wi = vi / dist_in;
        wo = vo / dist_out;

        if wi.dot(n) < 0.0 {
            n = -n;
        }
        if wo.dot(n) >= 0.0 {
            break;
        }

        cos_i = wi.dot(n).abs().clamp(1e-4, 1.0);
        cos_t = wo.dot(n).abs().clamp(1e-4, 1.0);

        let h_vec = -(eta * wi + wo);
        let h_len = h_vec.length().max(1e-5);
        let h = h_vec / h_len;

        let (t1, t2) = build_tangent_basis_cpu(n);
        let c1 = t1.dot(h) - t1.dot(n);
        let c2 = t2.dot(h) - t2.dot(n);
        if (c1 * c1 + c2 * c2).sqrt() < RESIDUAL_TOL {
            converged = true;
            break;
        }

        let inv_h = 1.0 / h_len;
        let term_in = eta / dist_in;
        let term_out = 1.0 / dist_out;
        let a_base = (term_in + term_out) * inv_h;
        let damping = 0.05;

        let wi_t1 = wi.dot(t1);
        let wo_t1 = wo.dot(t1);
        let wi_t2 = wi.dot(t2);
        let wo_t2 = wo.dot(t2);
        let j11 = a_base * (1.0 - (wi_t1 * wi_t1 + wo_t1 * wo_t1)) - k;
        let j22 = a_base * (1.0 - (wi_t2 * wi_t2 + wo_t2 * wo_t2)) - k;
        let diag1 = if j11.abs() < 1e-3 { j11 + damping } else { j11 };
        let diag2 = if j22.abs() < 1e-3 { j22 + damping } else { j22 };

        let mut du = -c1 / diag1.abs().max(0.1);
        let mut dv = -c2 / diag2.abs().max(0.1);
        let step_len = (du * du + dv * dv).sqrt();
        if step_len > 0.35 {
            let s = 0.35 / step_len;
            du *= s;
            dv *= s;
        }

        x += t1 * du + t2 * dv;
        let dx = x - x0;
        n = (n0 + k * dx).normalize_or(n0);
    }

    let mut rad = Vec3::ZERO;
    let mut focus_gain = 0.0f32;
    if converged {
        let ndotl_r = n_r.dot(-wo).max(0.0);
        if ndotl_r > 0.0 {
            let shadow_origin = x + n * 1e-3;
            let occluded = bvh_occluded_cpu(
                shadow_origin,
                wi,
                dist_in - 2e-3,
                triangles,
                bvh_nodes,
                uniforms.bvh_node_count,
            );
            if !occluded {
                let eff_dist_in = if is_dir { 1e6 } else { dist_in };
                let raw_gain =
                    analytic_refract_jacobian_1d(eta, cos_i, cos_t, k, eff_dist_in, dist_out);
                focus_gain = sanitize_pos_cpu(raw_gain).min(MAX_FOCUS_GAIN);
                let fresnel_t = 1.0 - schlick_fresnel_cpu(cos_i, eta);
                let l_col = Vec3::new(
                    light.color_power[0],
                    light.color_power[1],
                    light.color_power[2],
                );
                let power_w = light.color_power[3].max(1.0);
                let contrib = l_col * power_w * (albedo / PI) * ndotl_r * fresnel_t * focus_gain;
                rad += Vec3::new(
                    sanitize_pos_cpu(contrib.x),
                    sanitize_pos_cpu(contrib.y),
                    sanitize_pos_cpu(contrib.z),
                );
            }
        }
    }

    if uniforms.ambient_floor > 0.0 {
        let l_dir = if is_dir {
            -Vec3::new(light.dir_kind[0], light.dir_kind[1], light.dir_kind[2])
                .normalize_or(Vec3::NEG_Y)
        } else {
            (Vec3::new(
                light.pos_radius[0],
                light.pos_radius[1],
                light.pos_radius[2],
            ) - x_r)
                .normalize_or(Vec3::Y)
        };
        let ndl = n_r.dot(l_dir).max(0.15);
        let l_col = Vec3::new(
            light.color_power[0].max(0.1),
            light.color_power[1].max(0.1),
            light.color_power[2].max(0.1),
        );
        rad += albedo * uniforms.ambient_floor * ndl * l_col;
    }

    SmsPixelResult {
        radiance: [
            sanitize_pos_cpu(rad.x),
            sanitize_pos_cpu(rad.y),
            sanitize_pos_cpu(rad.z),
        ],
        focus_gain,
        iters: iters_used,
        converged,
    }
}

#[derive(Debug)]
struct SmsCachedBuffer {
    buffer: wgpu::Buffer,
    capacity_bytes: u64,
    gen_id: u64,
}

impl SmsCachedBuffer {
    fn new(
        device: &wgpu::Device,
        label: &str,
        initial_bytes: u64,
        usage: wgpu::BufferUsages,
        next_gen: &mut u64,
    ) -> Self {
        let cap = initial_bytes.max(16).next_power_of_two();
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: cap,
            usage,
            mapped_at_creation: false,
        });
        let gen_id = *next_gen;
        *next_gen = next_gen.saturating_add(1);
        Self {
            buffer,
            capacity_bytes: cap,
            gen_id,
        }
    }

    fn ensure_capacity(
        &mut self,
        device: &wgpu::Device,
        label: &str,
        needed_bytes: u64,
        usage: wgpu::BufferUsages,
        next_gen: &mut u64,
    ) -> bool {
        if needed_bytes <= self.capacity_bytes {
            return false;
        }
        let cap = needed_bytes.max(16).next_power_of_two();
        self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: cap,
            usage,
            mapped_at_creation: false,
        });
        self.capacity_bytes = cap;
        self.gen_id = *next_gen;
        *next_gen = next_gen.saturating_add(1);
        true
    }
}

#[derive(Debug)]
struct SmsBufferCache {
    uniforms_buf: SmsCachedBuffer,
    surf_buf: SmsCachedBuffer,
    seed_buf: SmsCachedBuffer,
    light_buf: SmsCachedBuffer,
    tri_buf: SmsCachedBuffer,
    bvh_buf: SmsCachedBuffer,
    out_buf: SmsCachedBuffer,
    out_read_buf: SmsCachedBuffer,
    cached_bind_group: Option<([u64; 7], wgpu::BindGroup)>,
    next_gen: u64,
    bind_group_rebuilds: u64,
}

impl SmsBufferCache {
    fn new(device: &wgpu::Device) -> Self {
        let mut next_gen = 1u64;
        let ro_storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let uniforms_buf = SmsCachedBuffer::new(
            device,
            "sms_caustics_uniforms",
            std::mem::size_of::<SmsUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            &mut next_gen,
        );
        let surf_buf = SmsCachedBuffer::new(
            device,
            "sms_caustics_surfaces",
            64 * std::mem::size_of::<RaysHouseSurface>() as u64,
            ro_storage,
            &mut next_gen,
        );
        let seed_buf = SmsCachedBuffer::new(
            device,
            "sms_caustics_seeds",
            16 * std::mem::size_of::<SmsSeedRecord>() as u64,
            ro_storage,
            &mut next_gen,
        );
        let light_buf = SmsCachedBuffer::new(
            device,
            "sms_caustics_lights",
            16 * std::mem::size_of::<RaysHouseLight>() as u64,
            ro_storage,
            &mut next_gen,
        );
        let tri_buf = SmsCachedBuffer::new(
            device,
            "sms_caustics_tris",
            16 * std::mem::size_of::<GpuPathTriangle>() as u64,
            ro_storage,
            &mut next_gen,
        );
        let bvh_buf = SmsCachedBuffer::new(
            device,
            "sms_caustics_bvh",
            16 * std::mem::size_of::<TurboBvhNode>() as u64,
            ro_storage,
            &mut next_gen,
        );
        let out_buf = SmsCachedBuffer::new(
            device,
            "sms_caustics_out",
            64 * std::mem::size_of::<[f32; 4]>() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            &mut next_gen,
        );
        let out_read_buf = SmsCachedBuffer::new(
            device,
            "sms_caustics_out_read",
            64 * std::mem::size_of::<[f32; 4]>() as u64,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            &mut next_gen,
        );
        Self {
            uniforms_buf,
            surf_buf,
            seed_buf,
            light_buf,
            tri_buf,
            bvh_buf,
            out_buf,
            out_read_buf,
            cached_bind_group: None,
            next_gen,
            bind_group_rebuilds: 0,
        }
    }
}

/// GPU-resident `wgpu 30` Specular Manifold Sampling caustic compute pipeline with
/// capacity-keyed persistent buffers and cached `BindGroup`.
#[derive(Debug)]
pub struct SmsCausticsPipeline {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    cache: SmsBufferCache,
}

impl SmsCausticsPipeline {
    /// Compile [`WGSL_SMS_CAUSTICS_COMPUTE`] and create the resident compute pipeline
    /// plus persistent GPU buffers.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sms_caustics_shader"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SMS_CAUSTICS_COMPUTE.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sms_caustics_bgl"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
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
            label: Some("sms_caustics_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sms_caustics_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("sms_caustics_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let cache = SmsBufferCache::new(device);

        Self {
            pipeline,
            bind_group_layout,
            cache,
        }
    }

    /// Number of times the cached `BindGroup` has been created/rebuilt on buffer growth.
    #[inline]
    #[must_use]
    pub const fn bind_group_rebuilds(&self) -> u64 {
        self.cache.bind_group_rebuilds
    }

    /// Validate [`WGSL_SMS_CAUSTICS_COMPUTE`] using `wgpu::naga` with all validation flags.
    pub fn validate_wgsl_naga() -> Result<(), String> {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        let module = wgpu::naga::front::wgsl::parse_str(WGSL_SMS_CAUSTICS_COMPUTE)
            .map_err(|e| format!("WGSL parse failed: {e}"))?;
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        validator
            .validate(&module)
            .map_err(|e| format!("WGSL validation failed: {e}"))?;
        Ok(())
    }

    /// Dispatch [`WGSL_SMS_CAUSTICS_COMPUTE`] on the live [`WgpuRenderDevice`] and read back
    /// linear HDR caustic pixels (`[r, g, b, focus_gain]`).
    pub fn dispatch_gpu(
        &mut self,
        gpu: &WgpuRenderDevice,
        uniforms: SmsUniforms,
        surfaces: &[RaysHouseSurface],
        seeds: &[SmsSeedRecord],
        lights: &[RaysHouseLight],
        triangles: &[GpuPathTriangle],
        bvh_nodes: &[TurboBvhNode],
    ) -> Result<Vec<[f32; 4]>, String> {
        let device = gpu.device().ok_or_else(|| {
            "WgpuRenderDevice has no active wgpu::Device for SMS caustics".to_string()
        })?;
        let queue = gpu.queue().ok_or_else(|| {
            "WgpuRenderDevice has no active wgpu::Queue for SMS caustics".to_string()
        })?;
        self.dispatch_gpu_on_device(
            device, queue, uniforms, surfaces, seeds, lights, triangles, bvh_nodes,
        )
    }

    /// Dispatch [`WGSL_SMS_CAUSTICS_COMPUTE`] directly on an existing `wgpu::Device`/`Queue`
    /// reusing persistent capacity-keyed buffers and cached `BindGroup`, and read back
    /// linear HDR caustic pixels (`[r, g, b, focus_gain]`).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_gpu_on_device(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut uniforms: SmsUniforms,
        surfaces: &[RaysHouseSurface],
        seeds: &[SmsSeedRecord],
        lights: &[RaysHouseLight],
        triangles: &[GpuPathTriangle],
        bvh_nodes: &[TurboBvhNode],
    ) -> Result<Vec<[f32; 4]>, String> {
        let pixel_count = surfaces.len();
        if pixel_count == 0 {
            return Ok(Vec::new());
        }

        uniforms.pixel_count = pixel_count as u32;
        uniforms.seed_count = seeds.len() as u32;
        uniforms.light_count = lights.len() as u32;
        uniforms.bvh_node_count = bvh_nodes.len() as u32;

        let surf_bytes: &[u8] = bytemuck::cast_slice(surfaces);
        let seed_bytes: &[u8] = if seeds.is_empty() {
            &[]
        } else {
            bytemuck::cast_slice(seeds)
        };
        let light_bytes: &[u8] = if lights.is_empty() {
            &[]
        } else {
            bytemuck::cast_slice(lights)
        };
        let tri_bytes: &[u8] = if triangles.is_empty() {
            &[]
        } else {
            bytemuck::cast_slice(triangles)
        };
        let bvh_bytes: &[u8] = if bvh_nodes.is_empty() {
            &[]
        } else {
            bytemuck::cast_slice(bvh_nodes)
        };
        let out_bytes = (pixel_count * std::mem::size_of::<[f32; 4]>()) as u64;

        let ro_storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let cache = &mut self.cache;
        cache.uniforms_buf.ensure_capacity(
            device,
            "sms_caustics_uniforms",
            std::mem::size_of::<SmsUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            &mut cache.next_gen,
        );
        cache.surf_buf.ensure_capacity(
            device,
            "sms_caustics_surfaces",
            surf_bytes.len() as u64,
            ro_storage,
            &mut cache.next_gen,
        );
        cache.seed_buf.ensure_capacity(
            device,
            "sms_caustics_seeds",
            seed_bytes.len() as u64,
            ro_storage,
            &mut cache.next_gen,
        );
        cache.light_buf.ensure_capacity(
            device,
            "sms_caustics_lights",
            light_bytes.len() as u64,
            ro_storage,
            &mut cache.next_gen,
        );
        cache.tri_buf.ensure_capacity(
            device,
            "sms_caustics_tris",
            tri_bytes.len() as u64,
            ro_storage,
            &mut cache.next_gen,
        );
        cache.bvh_buf.ensure_capacity(
            device,
            "sms_caustics_bvh",
            bvh_bytes.len() as u64,
            ro_storage,
            &mut cache.next_gen,
        );
        cache.out_buf.ensure_capacity(
            device,
            "sms_caustics_out",
            out_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            &mut cache.next_gen,
        );
        cache.out_read_buf.ensure_capacity(
            device,
            "sms_caustics_out_read",
            out_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            &mut cache.next_gen,
        );

        queue.write_buffer(&cache.uniforms_buf.buffer, 0, bytemuck::bytes_of(&uniforms));
        queue.write_buffer(&cache.surf_buf.buffer, 0, surf_bytes);
        if !seed_bytes.is_empty() {
            queue.write_buffer(&cache.seed_buf.buffer, 0, seed_bytes);
        }
        if !light_bytes.is_empty() {
            queue.write_buffer(&cache.light_buf.buffer, 0, light_bytes);
        }
        if !tri_bytes.is_empty() {
            queue.write_buffer(&cache.tri_buf.buffer, 0, tri_bytes);
        }
        if !bvh_bytes.is_empty() {
            queue.write_buffer(&cache.bvh_buf.buffer, 0, bvh_bytes);
        }

        let bg_key = [
            cache.uniforms_buf.gen_id,
            cache.surf_buf.gen_id,
            cache.seed_buf.gen_id,
            cache.light_buf.gen_id,
            cache.tri_buf.gen_id,
            cache.bvh_buf.gen_id,
            cache.out_buf.gen_id,
        ];
        let needs_rebuild =
            !matches!(cache.cached_bind_group.as_ref(), Some((k, _)) if *k == bg_key);
        if needs_rebuild {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sms_caustics_bg"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: cache.uniforms_buf.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cache.surf_buf.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: cache.seed_buf.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: cache.light_buf.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: cache.tri_buf.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: cache.bvh_buf.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: cache.out_buf.buffer.as_entire_binding(),
                    },
                ],
            });
            cache.cached_bind_group = Some((bg_key, bg));
            cache.bind_group_rebuilds = cache.bind_group_rebuilds.saturating_add(1);
        }
        let bind_group = &cache
            .cached_bind_group
            .as_ref()
            .expect("SMS bind group was just initialized")
            .1;

        let total_groups = (pixel_count as u32).div_ceil(SMS_WORKGROUP_SIZE);
        let groups_x = total_groups.min(MAX_WORKGROUPS_PER_DIM);
        let groups_y = total_groups.div_ceil(groups_x);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sms_caustics_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sms_caustics_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        encoder.copy_buffer_to_buffer(&cache.out_buf.buffer, 0, &cache.out_read_buf.buffer, 0, out_bytes);
        queue.submit(Some(encoder.finish()));

        let out_slice = cache.out_read_buf.buffer.slice(..out_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        out_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("SMS caustics device.poll failed: {e:?}"))?;
        rx.recv()
            .map_err(|e| format!("SMS caustics map_async channel dropped: {e}"))?
            .map_err(|e| format!("SMS caustics map_async failed: {e:?}"))?;

        let result: Vec<[f32; 4]> = {
            let view = out_slice
                .get_mapped_range()
                .map_err(|e| format!("SMS caustics get_mapped_range failed: {e:?}"))?;
            bytemuck::cast_slice(&view).to_vec()
        };
        cache.out_read_buf.buffer.unmap();
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rays_house::pathtracing_turbo::build_turbo_bvh2;

    fn make_floor_surface(x: f32, y: f32, z: f32) -> RaysHouseSurface {
        RaysHouseSurface {
            pos_depth: [x, y, z, 2.0],
            normal_roughness: [0.0, 1.0, 0.0, 0.9],
            albedo_metallic: [0.8, 0.8, 0.8, 0.0],
            motion_flags_id: [0.0, 0.0, 0.0, 1.0],
        }
    }

    fn luma(rgb: [f32; 4]) -> f32 {
        0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    }

    #[test]
    fn wgsl_sms_caustics_validates_and_runs_on_metal() {
        SmsCausticsPipeline::validate_wgsl_naga()
            .expect("WGSL_SMS_CAUSTICS_COMPUTE must pass Naga ValidationFlags::all()");

        let gpu = WgpuRenderDevice::new_or_fallback();
        let Some(device) = gpu.device() else {
            return;
        };

        let mut pipeline = SmsCausticsPipeline::new(device);

        // Convex lens centered at (0, 2, 0), radius R = 1.0 (k = 1.0), IOR = 1.5 (eta = 2/3).
        // Single-surface focal length for collimated overhead light is f = R / (1 - eta) = 3.0.
        let seed = SmsSeedRecord::new(Vec3::new(0.0, 2.0, 0.0), Vec3::Y, 1.0, 1.5);
        let light = RaysHouseLight {
            pos_radius: [0.0, 100.0, 0.0, 0.05],
            color_power: [1.0, 0.96, 0.9, 1.0],
            dir_kind: [0.0, -1.0, 0.0, 1.0], // directional overhead
        };

        // 8x8 diffuse floor at y = -1.0 (d_out = 3.0 = exact focal plane at center).
        let mut surfaces = Vec::with_capacity(64);
        for gz in 0..8 {
            for gx in 0..8 {
                let x = (gx as f32 - 3.5) * 0.6;
                let z = (gz as f32 - 3.5) * 0.6;
                surfaces.push(make_floor_surface(x, -1.0, z));
            }
        }
        // Append one exact center focal-spot pixel at index 64.
        surfaces.push(make_floor_surface(0.0, -1.0, 0.0));

        // Add a refractive glass triangle (skipped by shadow occlusion) so BVH traversal runs live.
        let glass_tri = GpuPathTriangle {
            p0: [-0.5, 2.0, -0.5, 1.0],
            p1: [0.5, 2.0, -0.5, 1.0],
            p2: [0.0, 2.0, 0.5, 1.0],
            n0: [0.0, 1.0, 0.0, 0.0],
            n1: [0.0, 1.0, 0.0, 0.0],
            n2: [0.0, 1.0, 0.0, 0.0],
            albedo: [1.0, 1.0, 1.0, 1.0],
            emissive: [0.0, 0.0, 0.0, 0.0],
            material_params: [0.02, 0.0, 1.5, 0.0],
        };
        let (bvh_nodes, sorted_tris) = build_turbo_bvh2(&[glass_tri]);

        let uniforms = SmsUniforms {
            pixel_count: surfaces.len() as u32,
            light_count: 1,
            seed_count: 1,
            bvh_node_count: bvh_nodes.len() as u32,
            max_iters: 8,
            eta_default: 1.0 / 1.5,
            curvature_scale: 1.0,
            ambient_floor: 0.02,
        };

        let out = pipeline
            .dispatch_gpu(
                &gpu,
                uniforms,
                &surfaces,
                &[seed],
                &[light],
                &sorted_tris,
                &bvh_nodes,
            )
            .expect("SMS caustics GPU dispatch must succeed");
        assert_eq!(pipeline.bind_group_rebuilds(), 1);

        // Second dispatch at identical/smaller capacity reuses cached buffers & BindGroup.
        let out_cached = pipeline
            .dispatch_gpu(
                &gpu,
                uniforms,
                &surfaces,
                &[seed],
                &[light],
                &sorted_tris,
                &bvh_nodes,
            )
            .expect("cached SMS caustics GPU dispatch must succeed");
        assert_eq!(pipeline.bind_group_rebuilds(), 1);
        assert_eq!(out, out_cached);

        assert_eq!(out.len(), surfaces.len());
        for (idx, px) in out.iter().enumerate() {
            for c in *px {
                assert!(
                    c.is_finite() && c >= 0.0,
                    "pixel {idx} had non-finite or negative HDR output: {px:?}"
                );
            }
        }

        let center_lum = luma(out[64]);
        let corner_lum = luma(out[0]);
        assert!(
            center_lum > corner_lum * 2.0 && center_lum > 1.0,
            "expected bright focused caustic spot ({center_lum}) > 2x ambient corner ({corner_lum})"
        );
    }

    #[test]
    fn sms_caustics_opaque_occluder_metal_and_cpu_parity() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let Some(device) = gpu.device() else {
            return;
        };

        let mut pipeline = SmsCausticsPipeline::new(device);
        let seed = SmsSeedRecord::new(Vec3::new(0.0, 2.0, 0.0), Vec3::Y, 1.0, 1.5);
        let light = RaysHouseLight {
            pos_radius: [0.0, 100.0, 0.0, 0.05],
            color_power: [1.0, 1.0, 1.0, 1.0],
            dir_kind: [0.0, -1.0, 0.0, 1.0],
        };
        let floor = make_floor_surface(0.0, 0.0, 0.0);

        // Large opaque occluder (material_params.z == 0.0 <= 1.01) blocking the overhead light.
        let opaque_tri = GpuPathTriangle {
            p0: [-5.0, 5.0, -5.0, 1.0],
            p1: [5.0, 5.0, -5.0, 1.0],
            p2: [0.0, 5.0, 5.0, 1.0],
            n0: [0.0, 1.0, 0.0, 0.0],
            n1: [0.0, 1.0, 0.0, 0.0],
            n2: [0.0, 1.0, 0.0, 0.0],
            albedo: [0.2, 0.2, 0.2, 1.0],
            emissive: [0.0, 0.0, 0.0, 0.0],
            material_params: [0.8, 0.0, 0.0, 0.0],
        };
        let (bvh_nodes, sorted_tris) = build_turbo_bvh2(&[opaque_tri]);

        let uniforms = SmsUniforms {
            pixel_count: 1,
            light_count: 1,
            seed_count: 1,
            bvh_node_count: bvh_nodes.len() as u32,
            max_iters: 8,
            eta_default: 1.0 / 1.5,
            curvature_scale: 1.0,
            ambient_floor: 0.02,
        };

        let gpu_occluded = pipeline
            .dispatch_gpu(
                &gpu,
                uniforms,
                &[floor],
                &[seed],
                &[light],
                &sorted_tris,
                &bvh_nodes,
            )
            .expect("occluded SMS GPU dispatch must succeed");
        let cpu_occluded =
            solve_sms_caustic_pixel_with_bvh(&floor, &seed, &light, &uniforms, &sorted_tris, &bvh_nodes);
        let cpu_unoccluded = solve_sms_caustic_pixel(&floor, &seed, &light, &uniforms);

        assert!(cpu_unoccluded.converged && cpu_unoccluded.focus_gain > 1.0);
        assert_eq!(
            cpu_occluded.focus_gain, 0.0,
            "CPU BVH shadow must suppress caustic focus gain"
        );
        assert_eq!(
            gpu_occluded[0][3], 0.0,
            "GPU BVH shadow must suppress caustic focus gain"
        );
        for c in 0..3 {
            assert!(
                (gpu_occluded[0][c] - cpu_occluded.radiance[c]).abs() < 1e-4,
                "occluded channel {c} mismatch: gpu={} cpu={}",
                gpu_occluded[0][c],
                cpu_occluded.radiance[c]
            );
        }
        assert!(
            luma(gpu_occluded[0]) < cpu_unoccluded.radiance[0] * 0.25,
            "occluded radiance must stay at ambient floor"
        );
    }

    #[test]
    fn sms_solver_converges_and_matches_analytic_focus_gain() {
        let eta = 1.0 / 1.5;
        let curvature = 1.0;
        let dist_out = 2.0; // finite focusing before singularity at f = 3.0
        let seed = SmsSeedRecord::new(Vec3::new(0.0, dist_out, 0.0), Vec3::Y, curvature, 1.5);
        let light = RaysHouseLight {
            pos_radius: [0.0, 100.0, 0.0, 0.05],
            color_power: [1.0, 1.0, 1.0, 1.0],
            dir_kind: [0.0, -1.0, 0.0, 1.0],
        };
        let floor = make_floor_surface(0.0, 0.0, 0.0);
        let uniforms = SmsUniforms {
            pixel_count: 1,
            light_count: 1,
            seed_count: 1,
            bvh_node_count: 0,
            max_iters: 8,
            eta_default: eta,
            curvature_scale: 1.0,
            ambient_floor: 0.02,
        };

        let res = solve_sms_caustic_pixel(&floor, &seed, &light, &uniforms);
        assert!(res.converged, "SMS solver must converge on axial lens");
        assert!(
            res.iters <= 8,
            "expected <= 8 Newton iters, got {}",
            res.iters
        );
        let expected_gain = analytic_refract_jacobian_1d(eta, 1.0, 1.0, curvature, 1e6, dist_out);
        assert!(
            (res.focus_gain - expected_gain).abs() < 1e-4,
            "focus gain {} != analytic {}",
            res.focus_gain,
            expected_gain
        );
        for c in res.radiance {
            assert!(
                c.is_finite() && c >= 0.0,
                "non-finite radiance: {:?}",
                res.radiance
            );
        }

        // Edge case: flat interface & grazing receiver must stay finite with zero NaN/Inf.
        let flat_seed = SmsSeedRecord::new(Vec3::new(0.0, 2.0, 0.0), Vec3::Y, 0.0, 1.5);
        let grazing_floor = make_floor_surface(20.0, 0.0, 0.0);
        let flat_res = solve_sms_caustic_pixel(&grazing_floor, &flat_seed, &light, &uniforms);
        assert!(flat_res.focus_gain.is_finite() && flat_res.focus_gain >= 0.0);
        for c in flat_res.radiance {
            assert!(c.is_finite() && c >= 0.0);
        }
    }
}
