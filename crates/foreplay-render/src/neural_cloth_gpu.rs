// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tiny-NeDO v3 & Planar-DAT Live `wgpu 30` Neural Cloth & Deformable GPU Solver.
//!
//! Portable across ALL WebGPU / Metal / Vulkan / DX12 adapters with **zero mandatory WGSL
//! extensions** (no `enable f16;` or `enable subgroups;` required; packed FP16 weights are
//! decoded universally via WGSL `unpack2x16float`).
//!
//! Adapted from the Apache-2.0 Tiny-NeDO v3 / Planar-DAT architecture:
//! - [`NEURAL_CLOTH_GRAD_WGSL`]: inertial + gravity + anisotropic Neo-Hookean membrane +
//!   dihedral hinge bending + aerodynamic wind/lift/drag + SDF colliders + kinematic bone pins +
//!   deterministic 64-bit `(hi, lo)` fixed-point gradient scatter + `grad_resolve` +
//!   zero-readback spatial-hash VT & EE broadphase.
//! - [`NEURAL_CLOTH_BP_SUPPORT_WGSL`]: prefix-sum scan & indirect dispatch argument builder.
//! - [`NEURAL_CLOTH_VCYCLE_WGSL`]: 3-level multigrid Tiny-NeDO v3 V-cycle (`nedo_reduce`,
//!   `nedo_encode`, `nedo_restrict`, `nedo_coarse1`, `super_clear`, `super_restrict`,
//!   `super_hop1`, `super_hop2`, `super_prolong`, `nedo_coarse2`, `nedo_prolong`,
//!   `nedo_update`, `nedo_finish`) reading `26.8 KB` (`13,384 × f16`) compact weights.
//! - [`NEURAL_CLOTH_PLANAR_DAT_WGSL`]: lock-free IEEE-754 `atomicMin` Planar-DAT (`VT + EE`
//!   separating planes) + sphere/box/capsule/floor SDF projection + kinematic pin sweep +
//!   optional zero-readback Newton 3rd-law two-way rigid body coupling (`+F`, `r × F`).
//! - [`GPU_MESH_TO_SDF_WGSL`]: `64^3` `rgba16float` 3D texture baker via Ericson
//!   `closest_pt_tri` + generalized solid-angle winding number `tri_solid_angle`.
//! - [`GPU_CAGE_UPSAMPLE_WGSL`]: coarse-to-fine local-frame barycentric cage & 3DGS upsampler.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, HashMap};

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

use crate::gpu_scratch::{
    copy_mapped_bytes_into, create_readback_buffer, f16_bits_to_f32, f32_to_f16_bits,
    map_and_wait_read_buffers,
};
use crate::wgpu_backend::{RenderHardwareError, WgpuRenderDevice};

/// Total scalar weights in the Tiny-NeDO v3 3-level V-cycle architecture.
pub const TINY_NEDO_V3_WEIGHT_COUNT: usize = 13_384;
/// Exact byte size of Tiny-NeDO v3 weights packed as IEEE-754 `f16` (`26.8 KB`).
pub const TINY_NEDO_V3_F16_BYTES: usize = TINY_NEDO_V3_WEIGHT_COUNT * 2;
/// Exact byte size of Tiny-NeDO v3 weights stored as `f32`.
pub const TINY_NEDO_V3_F32_BYTES: usize = TINY_NEDO_V3_WEIGHT_COUNT * 4;
/// Maximum dynamic character capsules supported in uniform cache.
pub const MAX_CLOTH_CAPSULES: usize = 32;

const SCAN_BLOCK: u32 = 1024;
const STATE_WORDS: u32 = 16;
const S_HLIM: usize = 2;
const H_LIMIT_FACTOR: f32 = 4.0;
const DEFAULT_PAIRS_PER_ELEMENT: u32 = 16;
const MIN_PAIRS: u32 = 4096;

/// WGSL shader 1: Physics Incremental Potential Gradients + 64-bit Fixed-Point Scatter +
/// Zero-Readback VT & EE Spatial-Hash Broadphase.
/// Maximum storage buffers declared in any single Neural Cloth WGSL module or bound per compute stage.
///
/// Strictly within WebGPU core `wgpu::Limits::default().max_storage_buffers_per_shader_stage == 8`.
pub const NEURAL_CLOTH_MAX_STORAGE_BUFFERS_PER_STAGE: u32 = 8;

const _: () = assert!(NEURAL_CLOTH_MAX_STORAGE_BUFFERS_PER_STAGE <= 8);

const NEURAL_CLOTH_GRAD_COMMON_WGSL: &str = r#"
struct SimParams {
    num_verts: u32,
    num_faces: u32,
    num_hinges: u32,
    num_edges: u32,
    dt: f32,
    gravity: f32,
    damping: f32,
    mu: f32,
    bulk: f32,
    stretch_slope: f32,
    contact_r: f32,
    contact_k: f32,
    friction: f32,
    friction_eps: f32,
    query_radius: f32,
    curv_thresh: f32,
    pull_target: vec4<f32>,
    pull_vertex: u32,
    max_vt_pairs: u32,
    rest_excl_r2: f32,
    hash_table_mask: u32,
    sphere_pos: vec4<f32>,
    sphere_vel: vec4<f32>,
    box_pos: vec4<f32>,
    box_half: vec4<f32>,
    box_rot0: vec4<f32>,
    box_rot1: vec4<f32>,
    box_rot2: vec4<f32>,
    ee_params: vec4<u32>,
    wind_vec: vec4<f32>,
    aniso_params: vec4<f32>,
};

struct Capsule {
    p0_r: vec4<f32>,
    p1_pad: vec4<f32>,
    vel: vec4<f32>,
};

struct CapsuleSet {
    count: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    caps: array<Capsule, 32>,
};

struct QueryVertex {
    pos: vec3<f32>,
    blocked: atomic<u32>,
};

@group(0) @binding(0) var<uniform> sim: SimParams;

const GRAD_FIX_LIMIT: f32 = 16777216.0;

fn grad_fix_to_f32(hi: u32, lo: u32) -> f32 {
    let neg = (hi & 0x80000000u) != 0u;
    var h = hi;
    var l = lo;
    if (neg) {
        h = ~hi + select(0u, 1u, lo == 0u);
        l = 0u - lo;
    }
    let r = f32(h) + f32(l) * (1.0 / 4294967296.0);
    return select(r, -r, neg);
}

fn eval_contact_and_friction(
    gap: f32,
    normal: vec3<f32>,
    rel_disp: vec3<f32>,
    radius: f32,
    stiffness: f32,
    mu_f: f32,
    eps: f32,
) -> vec3<f32> {
    let pen = max(radius - gap, 0.0);
    if (pen <= 0.0) { return vec3<f32>(0.0); }
    let load = 3.0 * stiffness * pen * pen;
    var g = -load * normal;
    let u_t = rel_disp - dot(rel_disp, normal) * normal;
    let s = length(u_t);
    if (s > 1.0e-8 && mu_f > 0.0) {
        let dpsi = select(1.0, (2.0 * s) / eps - (s * s) / (eps * eps), s < eps);
        g += (mu_f * load * dpsi / s) * u_t;
    }
    return g;
}

fn eval_capsule_sdf(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r: f32) -> vec4<f32> {
    let ab = b - a;
    let ab2 = dot(ab, ab);
    let t = select(0.0, clamp(dot(p - a, ab) / ab2, 0.0, 1.0), ab2 > 1.0e-10);
    let q = a + t * ab;
    let rel = p - q;
    let d = max(length(rel), 1.0e-6);
    return vec4<f32>(rel / d, d - r);
}

fn eval_box_sdf(p: vec3<f32>) -> vec4<f32> {
    let rel = p - sim.box_pos.xyz;
    let lx = dot(rel, sim.box_rot0.xyz);
    let ly = dot(rel, sim.box_rot1.xyz);
    let lz = dot(rel, sim.box_rot2.xyz);
    let lp = vec3<f32>(lx, ly, lz);
    let q = abs(lp) - sim.box_half.xyz;
    let sgn = vec3<f32>(
        select(-1.0, 1.0, lp.x >= 0.0),
        select(-1.0, 1.0, lp.y >= 0.0),
        select(-1.0, 1.0, lp.z >= 0.0)
    );
    let out_v = max(q, vec3<f32>(0.0));
    let out_d = length(out_v);
    var dist: f32;
    var ln: vec3<f32>;
    if (out_d > 1.0e-7) {
        dist = out_d;
        ln = sgn * (out_v / out_d);
    } else {
        if (q.x >= q.y && q.x >= q.z) {
            dist = q.x;
            ln = vec3<f32>(sgn.x, 0.0, 0.0);
        } else if (q.y >= q.z) {
            dist = q.y;
            ln = vec3<f32>(0.0, sgn.y, 0.0);
        } else {
            dist = q.z;
            ln = vec3<f32>(0.0, 0.0, sgn.z);
        }
    }
    let wn = normalize(ln.x * sim.box_rot0.xyz + ln.y * sim.box_rot1.xyz + ln.z * sim.box_rot2.xyz);
    return vec4<f32>(wn, dist);
}

fn normal_deriv(n: vec3<f32>, len: f32, g: vec3<f32>) -> vec3<f32> {
    return (g - n * dot(n, g)) / len;
}

const BP_H: u32 = 0u;
const BP_KEPT: u32 = 1u;
const BP_HLIM: u32 = 2u;
const BP_RAN: u32 = 3u;
const BP_NONE: u32 = 0xffffffffu;
const PAIR_BATCH: u32 = 8u;

fn bp_state(k: u32) -> u32 {
    return 2u * (sim.hash_table_mask + 1u) + k;
}

fn bp_cell(x: vec3<f32>, s: f32) -> vec3<i32> {
    return vec3<i32>(floor(x / s));
}

fn cell_bucket(c: vec3<i32>) -> u32 {
    let h = (bitcast<u32>(c.x) * 73856093u) ^ (bitcast<u32>(c.y) * 19349663u) ^ (bitcast<u32>(c.z) * 83492791u);
    return h & sim.hash_table_mask;
}

fn bp_window(c0: vec3<i32>, c1: vec3<i32>) -> vec3<i32> {
    return clamp(c1 - c0, vec3<i32>(0), vec3<i32>(4));
}

fn cell_key(c: vec3<i32>) -> u32 {
    let u = bitcast<vec3<u32>>(c) & vec3<u32>(1023u);
    return u.x | (u.y << 10u) | (u.z << 20u);
}

fn bp_half_extent(lo: vec3<f32>, hi: vec3<f32>) -> u32 {
    let h = 0.5 * (hi - lo);
    return bitcast<u32>(max(h.x, max(h.y, h.z)));
}

fn tri_closest_bary(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    let ab = b - a; let ac = c - a; let ap = p - a;
    let d1 = dot(ab, ap); let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { return vec3<f32>(1.0, 0.0, 0.0); }
    let bp = p - b;
    let d3 = dot(ab, bp); let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { return vec3<f32>(0.0, 1.0, 0.0); }
    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        let v = d1 / max(d1 - d3, 1.0e-12);
        return vec3<f32>(1.0 - v, v, 0.0);
    }
    let cp = p - c;
    let d5 = dot(ab, cp); let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { return vec3<f32>(0.0, 0.0, 1.0); }
    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        let w = d2 / max(d2 - d6, 1.0e-12);
        return vec3<f32>(1.0 - w, 0.0, w);
    }
    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        let w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1.0e-12);
        return vec3<f32>(0.0, 1.0 - w, w);
    }
    let denom = 1.0 / max(va + vb + vc, 1.0e-12);
    let v = vb * denom;
    let w = vc * denom;
    return vec3<f32>(1.0 - v - w, v, w);
}

fn seg_seg_closest(p1: vec3<f32>, q1: vec3<f32>, p2: vec3<f32>, q2: vec3<f32>) -> vec2<f32> {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);
    var s = 0.0;
    var t = 0.0;
    if (a <= 1.0e-12 && e <= 1.0e-12) { return vec2<f32>(0.0, 0.0); }
    if (a <= 1.0e-12) {
        t = clamp(f / e, 0.0, 1.0);
    } else {
        let c = dot(d1, r);
        if (e <= 1.0e-12) {
            s = clamp(-c / a, 0.0, 1.0);
        } else {
            let b = dot(d1, d2);
            let denom = a * e - b * b;
            if (denom > 1.0e-12) {
                s = clamp((b * f - c * e) / denom, 0.0, 1.0);
            }
            t = (b * s + f) / e;
            if (t < 0.0) {
                t = 0.0;
                s = clamp(-c / a, 0.0, 1.0);
            } else if (t > 1.0) {
                t = 1.0;
                s = clamp((b - c) / a, 0.0, 1.0);
            }
        }
    }
    return vec2<f32>(s, t);
}
"#;

/// Pass-group module `grad_prepare_step` (6 storage buffers <= 8).
const NEURAL_CLOTH_GRAD_PREPARE_STEP_BODY_WGSL: &str = r#"
@group(0) @binding(1) var<uniform> cap_set: CapsuleSet;
@group(0) @binding(2) var<storage, read_write> pos_curr: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> vel_curr: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> inertial: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> candidate: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> pred_disp: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> pin_targets: array<vec4<f32>>;

@compute @workgroup_size(64)
fn prepare_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sim.num_verts) { return; }
    let p = pos_curr[i];
    let v = vel_curr[i];
    let pinned = v.w > 0.5;
    let damp = exp(-sim.damping * sim.dt);
    let y = p.xyz + (sim.dt * damp) * v.xyz;

    if (pinned) {
        var pin_tgt = p.xyz;
        if (sim.ee_params.w > 0u) {
            let pt = pin_targets[i];
            if (pt.w > 0.5) {
                pin_tgt = pt.xyz;
            }
        }
        inertial[i] = vec4<f32>(pin_tgt, p.w);
        candidate[i] = vec4<f32>(p.xyz, v.w);
        pred_disp[i] = vec4<f32>(pin_tgt - p.xyz, 1.0);
        return;
    }

    inertial[i] = vec4<f32>(y, p.w);
    var pred = y;
    pred.y -= sim.gravity * sim.dt * sim.dt;
    pred.y = max(pred.y, sim.aniso_params.w);
    if (sim.sphere_pos.w > 0.0) {
        let rel = pred - sim.sphere_pos.xyz;
        let dist = max(length(rel), 1.0e-6);
        if (dist < sim.sphere_pos.w) {
            pred = sim.sphere_pos.xyz + rel * (sim.sphere_pos.w / dist);
        }
    }
    if (sim.box_pos.w > 0.5) {
        let bs = eval_box_sdf(pred);
        if (bs.w < 0.0) {
            pred -= bs.w * bs.xyz;
        }
    }
    let ncap = min(sim.ee_params.z, 32u);
    for (var ci: u32 = 0u; ci < ncap; ci++) {
        let cap = cap_set.caps[ci];
        if (cap.p0_r.w > 0.0) {
            let cs = eval_capsule_sdf(pred, cap.p0_r.xyz, cap.p1_pad.xyz, cap.p0_r.w);
            if (cs.w < 0.0) {
                pred -= cs.w * cs.xyz;
            }
        }
    }
    candidate[i] = vec4<f32>(p.xyz, v.w);
    pred_disp[i] = vec4<f32>(pred - p.xyz, 0.0);
}
"#;

/// Pass-group module `grad_vertex_resolve` (7 storage buffers <= 8).
const NEURAL_CLOTH_GRAD_VERTEX_RESOLVE_BODY_WGSL: &str = r#"
@group(0) @binding(1) var<uniform> cap_set: CapsuleSet;
@group(0) @binding(2) var<storage, read> rest_pos: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> pos_curr: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> vel_curr: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> inertial: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> candidate: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> grad_u32: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> grad_acc: array<atomic<u32>>;

@compute @workgroup_size(64)
fn vertex_grad_sdf(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sim.num_verts) { return; }

    let x = candidate[i].xyz;
    let x_prev = pos_curr[i].xyz;
    let mass = pos_curr[i].w;
    let y = inertial[i].xyz;
    let pinned_f = vel_curr[i].w;

    let inv_dt2 = 1.0 / (sim.dt * sim.dt);
    var g = (mass * inv_dt2) * (x - y);
    g.y += sim.gravity * mass;

    let eps = max(sim.friction_eps * sim.dt, 1.0e-6);

    g += eval_contact_and_friction(
        x.y - sim.aniso_params.w, vec3<f32>(0.0, 1.0, 0.0), x - x_prev,
        sim.contact_r, sim.sphere_vel.w, sim.friction, eps
    );

    if (sim.sphere_pos.w > 0.0) {
        let rel = x - sim.sphere_pos.xyz;
        let dist = max(length(rel), 1.0e-6);
        let n = rel / dist;
        let surf_v = select(
            sim.sphere_vel.xyz,
            cross(vec3<f32>(0.0, sim.sphere_vel.y, 0.0), rel),
            sim.curv_thresh > 0.5
        );
        let rel_u = (x - x_prev) - sim.dt * surf_v;
        g += eval_contact_and_friction(
            dist - sim.sphere_pos.w, n, rel_u,
            sim.contact_r, sim.sphere_vel.w, sim.friction, eps
        );
    }

    if (sim.box_pos.w > 0.5) {
        let bs = eval_box_sdf(x);
        let bvel = vec3<f32>(sim.box_rot0.w, sim.box_rot1.w, sim.box_rot2.w);
        let rel_u = (x - x_prev) - sim.dt * bvel;
        g += eval_contact_and_friction(
            bs.w, bs.xyz, rel_u,
            sim.contact_r, sim.sphere_vel.w, sim.friction, eps
        );
    }

    let ncap = min(sim.ee_params.z, 32u);
    for (var ci: u32 = 0u; ci < ncap; ci++) {
        let cap = cap_set.caps[ci];
        if (cap.p0_r.w > 0.0) {
            let cs = eval_capsule_sdf(x, cap.p0_r.xyz, cap.p1_pad.xyz, cap.p0_r.w);
            if (cs.w < sim.contact_r) {
                let rel_u = (x - x_prev) - sim.dt * cap.vel.xyz;
                g += eval_contact_and_friction(
                    cs.w, cs.xyz, rel_u,
                    sim.contact_r, sim.sphere_vel.w, sim.friction, eps
                );
            }
        }
    }

    if (sim.pull_target.w > 0.0 && sim.pull_vertex < sim.num_verts) {
        let rp = rest_pos[sim.pull_vertex];
        let rv = rest_pos[i];
        if (abs(rv.w - rp.w) < 0.5) {
            let pinch_r = max(sim.box_half.w, 0.06);
            let r_off = rv.xyz - rp.xyz;
            let d2 = dot(r_off, r_off);
            if (d2 < pinch_r * pinch_r) {
                let sigma = pinch_r * 0.48;
                let w = exp(-d2 / (2.0 * sigma * sigma));
                let target_i = sim.pull_target.xyz + r_off * 0.65;
                g += (sim.pull_target.w * w) * (x - target_i);
            }
        }
    }

    let base = i * 4u;
    atomicStore(&grad_u32[base + 0u], bitcast<u32>(g.x));
    atomicStore(&grad_u32[base + 1u], bitcast<u32>(g.y));
    atomicStore(&grad_u32[base + 2u], bitcast<u32>(g.z));
    atomicStore(&grad_u32[base + 3u], bitcast<u32>(pinned_f));

    for (var w: u32 = 0u; w < 8u; w++) {
        atomicStore(&grad_acc[i * 8u + w], 0u);
    }
}

@compute @workgroup_size(64)
fn grad_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sim.num_verts) { return; }
    let a = i * 8u;
    let b = i * 4u;
    let flags = atomicLoad(&grad_acc[a + 3u]);
    let nan_bits = 0x7fc00000u | (flags & 0u);
    for (var c: u32 = 0u; c < 3u; c++) {
        let s = grad_fix_to_f32(atomicLoad(&grad_acc[a + 4u + c]), atomicLoad(&grad_acc[a + c]));
        let g = bitcast<f32>(atomicLoad(&grad_u32[b + c])) + s;
        atomicStore(&grad_u32[b + c], select(bitcast<u32>(g), nan_bits, flags != 0u));
    }
}
"#;

/// Pass-group module `grad_elastic` (8 storage buffers <= 8).
const NEURAL_CLOTH_GRAD_ELASTIC_BODY_WGSL: &str = r#"
@group(0) @binding(1) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> face_dm_area: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> face_area: array<f32>;
@group(0) @binding(4) var<storage, read> hinges: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> hinge_weight: array<f32>;
@group(0) @binding(6) var<storage, read_write> vel_curr: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> candidate: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> grad_acc: array<atomic<u32>>;

fn grad_fix_add(word: u32, c: f32) {
    if (c == 0.0) { return; }
    let m = abs(c);
    if (!(m < GRAD_FIX_LIMIT)) {
        atomicOr(&grad_acc[(word & ~7u) + 3u], 1u);
        return;
    }
    let hm = floor(m);
    let frac_scaled = min(round((m - hm) * 4294967296.0), 4294967295.0);
    var lo = u32(frac_scaled);
    var hi = u32(hm);
    if (c < 0.0) {
        hi = ~hi + select(0u, 1u, lo == 0u);
        lo = 0u - lo;
    }
    let old = atomicAdd(&grad_acc[word], lo);
    let dh = hi + select(0u, 1u, old > ~lo);
    if (dh != 0u) { atomicAdd(&grad_acc[word + 4u], dh); }
}

fn add_grad_vec3(v_idx: u32, g: vec3<f32>) {
    let base = v_idx * 8u;
    grad_fix_add(base + 0u, g.x);
    grad_fix_add(base + 1u, g.y);
    grad_fix_add(base + 2u, g.z);
}

@compute @workgroup_size(64)
fn cloth_elastic_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;

    if (idx < sim.num_faces) {
        let area = face_area[idx];
        if (area > 0.0) {
            let f = faces[idx];
            let x0 = candidate[f.x].xyz;
            let a = candidate[f.y].xyz - x0;
            let b = candidate[f.z].xyz - x0;
            let dm = face_dm_area[idx];

            let f0 = a * dm.x + b * dm.y;
            let f1 = a * dm.z + b * dm.w;
            let cr = cross(f0, f1);
            let det = dot(cr, cr);
            let ratio = sqrt(max(det, 1.0e-20));

            let warp_s = select(1.0, sim.aniso_params.x, sim.aniso_params.x > 0.0);
            let weft_s = select(1.0, sim.aniso_params.y, sim.aniso_params.y > 0.0);
            let base_s = min(warp_s, weft_s);
            let mu_eff = sim.mu * base_s;
            let bulk_eff = sim.bulk * base_s;
            let deriv = select(
                (bulk_eff * (ratio - 1.0) - mu_eff) / (2.0 * ratio),
                sim.stretch_slope * base_s,
                det < 1.0e-20
            );
            var p0 = area * (mu_eff * f0 + (2.0 * deriv) * cross(f1, cr));
            var p1 = area * (mu_eff * f1 + (2.0 * deriv) * cross(cr, f0));

            let ku = sim.mu * max(warp_s - base_s, 0.0);
            let kv = sim.mu * max(weft_s - base_s, 0.0);
            if (ku > 0.0) {
                let l0 = max(length(f0), 1.0e-6);
                p0 += (area * ku * (1.0 - 1.0 / l0)) * f0;
            }
            if (kv > 0.0) {
                let l1 = max(length(f1), 1.0e-6);
                p1 += (area * kv * (1.0 - 1.0 / l1)) * f1;
            }

            let g1 = p0 * dm.x + p1 * dm.z;
            let g2 = p0 * dm.y + p1 * dm.w;

            var g_aero = vec3<f32>(0.0);
            if (sim.wind_vec.w > 0.0) {
                let n_raw = cross(a, b);
                let n_len = length(n_raw);
                if (n_len > 1.0e-7) {
                    let n_hat = n_raw / n_len;
                    let cur_area = 0.5 * n_len;
                    let v_face = (vel_curr[f.x].xyz + vel_curr[f.y].xyz + vel_curr[f.z].xyz) * (1.0 / 3.0);
                    var v_rel = sim.wind_vec.xyz - v_face;
                    let v_mag = length(v_rel);
                    if (v_mag > 25.0) { v_rel *= (25.0 / v_mag); }
                    let vn = dot(v_rel, n_hat);
                    let v_tan = v_rel - vn * n_hat;
                    let f_drag = (sim.wind_vec.w * cur_area * abs(vn) * vn) * n_hat;
                    let f_lift = (sim.aniso_params.z * cur_area * min(v_mag, 25.0)) * v_tan;
                    g_aero = -(1.0 / 3.0) * (f_drag + f_lift);
                }
            }

            add_grad_vec3(f.x, -g1 - g2 + g_aero);
            add_grad_vec3(f.y, g1 + g_aero);
            add_grad_vec3(f.z, g2 + g_aero);
        }
    }

    if (idx < sim.num_hinges) {
        let hw = hinge_weight[idx];
        if (hw > 0.0) {
            let h = hinges[idx];
            let x0 = candidate[h.x].xyz;
            let x1 = candidate[h.y].xyz;
            let x2 = candidate[h.z].xyz;
            let x3 = candidate[h.w].xyz;
            let a = x2 - x0;
            let b = x3 - x0;
            let c = x3 - x1;
            let d = x2 - x1;
            let first = cross(a, b);
            let second = cross(c, d);
            let edge = x3 - x2;
            let al = length(first);
            let bl = length(second);
            let el = length(edge);
            if (al >= 1.0e-6 && bl >= 1.0e-6 && el >= 1.0e-6) {
                let n1 = first / al;
                let n2 = second / bl;
                let t = edge / el;
                let cr = cross(n1, n2);
                let ca = dot(n1, n2);
                let sa = dot(t, cr);
                let angle = atan2(sa, ca);
                let sc = hw * angle / max(ca * ca + sa * sa, 1.0e-12);
                let dc = -sa * sc;
                let ds = ca * sc;
                let g1 = normal_deriv(n1, al, dc * n2 + ds * cross(n2, t));
                let g2 = normal_deriv(n2, bl, dc * n1 + ds * cross(t, n1));
                let ge = normal_deriv(t, el, ds * cr);
                let ga = cross(b, g1);
                let gb = cross(g1, a);
                let gc = cross(d, g2);
                let gd = cross(g2, c);
                add_grad_vec3(h.x, -ga - gb);
                add_grad_vec3(h.y, -gc - gd);
                add_grad_vec3(h.z, ga + gd - ge);
                add_grad_vec3(h.w, gb + gc + ge);
            }
        }
    }
}
"#;

/// Pass-group module `grad_bp_clear_extent` (7 storage buffers <= 8).
const NEURAL_CLOTH_GRAD_BP_CLEAR_EXTENT_BODY_WGSL: &str = r#"
@group(0) @binding(1) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> edges: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> candidate: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> snapshot: array<QueryVertex>;
@group(0) @binding(5) var<storage, read_write> bp_table: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> pair_counts: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> bp_elems: array<vec4<u32>>;

var<workgroup> wg_h: atomic<u32>;

fn bp_clear_table(i: u32) {
    let t = sim.hash_table_mask + 1u;
    if (i < t) {
        atomicStore(&bp_table[t + i], 0u);
    }
    if (i == 0u) {
        atomicStore(&bp_table[bp_state(BP_H)], 0u);
        atomicStore(&bp_table[bp_state(BP_RAN)], 1u);
    }
}

@compute @workgroup_size(64)
fn bp_clear_vt(@builtin(global_invocation_id) gid: vec3<u32>) {
    bp_clear_table(gid.x);
    if (gid.x < sim.num_verts) {
        snapshot[gid.x].pos = candidate[gid.x].xyz;
        atomicStore(&snapshot[gid.x].blocked, 0u);
    }
    if (gid.x == 0u) {
        atomicStore(&pair_counts[0], 0u);
        atomicStore(&pair_counts[1], 0u);
    }
}

@compute @workgroup_size(64)
fn bp_clear_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
    bp_clear_table(gid.x);
    if (gid.x == 0u) {
        atomicStore(&pair_counts[1], 0u);
    }
}

fn bp_store_box(e: u32, lo: vec3<f32>, hi: vec3<f32>, id: u32) {
    bp_elems[2u * e] = vec4<u32>(bitcast<vec3<u32>>(lo), id);
    bp_elems[2u * e + 1u] = vec4<u32>(bitcast<vec3<u32>>(hi), 0u);
}

@compute @workgroup_size(64)
fn bp_extent_faces(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if (li == 0u) { atomicStore(&wg_h, 0u); }
    workgroupBarrier();
    let f_id = gid.x;
    if (f_id < sim.num_faces) {
        let f = faces[f_id];
        if (f.w != 0u) {
            bp_store_box(f_id, vec3<f32>(0.0), vec3<f32>(0.0), BP_NONE);
        } else {
            let a = candidate[f.x].xyz;
            let b = candidate[f.y].xyz;
            let c = candidate[f.z].xyz;
            let lo = min(a, min(b, c));
            let hi = max(a, max(b, c));
            bp_store_box(f_id, lo, hi, f_id);
            atomicMax(&wg_h, bp_half_extent(lo, hi));
        }
    }
    workgroupBarrier();
    if (li == 0u) { atomicMax(&bp_table[bp_state(BP_H)], atomicLoad(&wg_h)); }
}

@compute @workgroup_size(64)
fn bp_extent_edges(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if (li == 0u) { atomicStore(&wg_h, 0u); }
    workgroupBarrier();
    let e_id = gid.x;
    if (e_id < sim.num_edges) {
        let e = edges[e_id];
        let p = candidate[e.x].xyz;
        let q = candidate[e.y].xyz;
        let lo = min(p, q);
        let hi = max(p, q);
        bp_store_box(e_id, lo, hi, e_id);
        atomicMax(&wg_h, bp_half_extent(lo, hi));
    }
    workgroupBarrier();
    if (li == 0u) { atomicMax(&bp_table[bp_state(BP_H)], atomicLoad(&wg_h)); }
}
"#;

/// Pass-group module `grad_bp_count_scatter` (4 storage buffers <= 8).
const NEURAL_CLOTH_GRAD_BP_COUNT_SCATTER_BODY_WGSL: &str = r#"
@group(0) @binding(1) var<storage, read_write> bp_table: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> bp_cells: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> bp_elems: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> bp_rank: array<vec2<u32>>;

fn bp_cell_size() -> f32 {
    let h = atomicLoad(&bp_table[bp_state(BP_H)]);
    return max((sim.query_radius + bitcast<f32>(h)) * 1.01, 1.0e-4);
}

fn bp_count(e: u32) {
    let r0 = bp_elems[2u * e];
    if (r0.w == BP_NONE) {
        bp_rank[e] = vec2<u32>(BP_NONE, 0u);
        return;
    }
    let r1 = bp_elems[2u * e + 1u];
    let centre = 0.5 * (bitcast<vec3<f32>>(r0.xyz) + bitcast<vec3<f32>>(r1.xyz));
    let cell = bp_cell(centre, bp_cell_size());
    let b = cell_bucket(cell);
    let t = sim.hash_table_mask + 1u;
    bp_rank[e] = vec2<u32>(atomicAdd(&bp_table[t + b], 1u), b);
    bp_elems[2u * e + 1u].w = cell_key(cell);
}

@compute @workgroup_size(64)
fn bp_count_faces(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < sim.num_faces) { bp_count(gid.x); }
}

@compute @workgroup_size(64)
fn bp_count_edges(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < sim.num_edges) { bp_count(gid.x); }
}

fn bp_scatter(e: u32) {
    let rb = bp_rank[e];
    if (rb.x == BP_NONE) { return; }
    let slot = atomicLoad(&bp_table[rb.y]) + rb.x;
    bp_cells[2u * slot] = bp_elems[2u * e];
    bp_cells[2u * slot + 1u] = bp_elems[2u * e + 1u];
}

@compute @workgroup_size(64)
fn bp_scatter_faces(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < sim.num_faces) { bp_scatter(gid.x); }
}

@compute @workgroup_size(64)
fn bp_scatter_edges(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < sim.num_edges) { bp_scatter(gid.x); }
}
"#;

/// Pass-group module `grad_bp_query_vt` (8 storage buffers <= 8).
const NEURAL_CLOTH_GRAD_BP_QUERY_VT_BODY_WGSL: &str = r#"
@group(0) @binding(1) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> graph: array<u32>;
@group(0) @binding(3) var<storage, read_write> snapshot: array<QueryVertex>;
@group(0) @binding(4) var<storage, read_write> bp_table: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> bp_cells: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> vt_pairs: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> pair_counts: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> bp_q: array<u32>;

fn bp_cell_size() -> f32 {
    let h = atomicLoad(&bp_table[bp_state(BP_H)]);
    return max((sim.query_radius + bitcast<f32>(h)) * 1.01, 1.0e-4);
}

fn block_pair(ids: vec4<u32>) {
    for (var i = 0u; i < 4u; i++) {
        atomicStore(&snapshot[ids[i]].blocked, 1u);
    }
}

fn adjacent(v: u32, ids: vec3<u32>) -> bool {
    if (any(vec3<u32>(v) == ids)) { return true; }
    if (sim.rest_excl_r2 <= 0.0) { return false; }
    for (var k = graph[v]; k < graph[v + 1u]; k++) {
        if (any(vec3<u32>(graph[sim.num_verts + 1u + k]) == ids)) { return true; }
    }
    return false;
}

fn flush_vt(v_id: u32, batch: ptr<function, array<u32, 8>>, nb: u32) {
    let base = atomicAdd(&pair_counts[0], nb);
    for (var k: u32 = 0u; k < nb; k++) {
        if (base + k < sim.max_vt_pairs) { vt_pairs[base + k] = vec2<u32>(v_id, (*batch)[k]); }
    }
}

fn bp_visit_vt(v_id: u32, rebuild: bool, off: u32) -> u32 {
    let p = snapshot[v_id].pos;
    let s = bp_cell_size();
    let r2 = sim.query_radius * sim.query_radius;
    let t = sim.hash_table_mask + 1u;
    let c0 = bp_cell(p - vec3<f32>(s), s);
    let nc = bp_window(c0, bp_cell(p + vec3<f32>(s), s));
    var batch: array<u32, 8>;
    var nb: u32 = 0u;
    var n: u32 = 0u;
    for (var dz: i32 = 0; dz <= nc.z; dz++) {
        for (var dy: i32 = 0; dy <= nc.y; dy++) {
            for (var dx: i32 = 0; dx <= nc.x; dx++) {
                let cell = c0 + vec3<i32>(dx, dy, dz);
                let key = cell_key(cell);
                let b = cell_bucket(cell);
                let beg = atomicLoad(&bp_table[b]);
                let end = beg + atomicLoad(&bp_table[t + b]);
                for (var i = beg; i < end; i++) {
                    let r1 = bp_cells[2u * i + 1u];
                    if (r1.w != key) { continue; }
                    let r0 = bp_cells[2u * i];
                    let gap = max(max(bitcast<vec3<f32>>(r0.xyz) - p, p - bitcast<vec3<f32>>(r1.xyz)), vec3<f32>(0.0));
                    if (!(dot(gap, gap) <= r2)) { continue; }
                    let f_id = r0.w;
                    let f = faces[f_id];
                    if (adjacent(v_id, f.xyz)) { continue; }
                    if (rebuild) {
                        if (off == BP_NONE) { block_pair(vec4<u32>(v_id, f.xyz)); }
                        else { vt_pairs[off + n] = vec2<u32>(v_id, f_id); }
                    } else {
                        batch[nb] = f_id;
                        nb++;
                        if (nb == PAIR_BATCH) {
                            flush_vt(v_id, &batch, nb);
                            nb = 0u;
                        }
                    }
                    n++;
                }
            }
        }
    }
    if (nb > 0u) { flush_vt(v_id, &batch, nb); }
    return n;
}

@compute @workgroup_size(64)
fn bp_query_vt(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v_id = gid.x;
    if (v_id >= sim.num_verts) { return; }
    bp_q[v_id] = bp_visit_vt(v_id, false, 0u);
}

@compute @workgroup_size(64)
fn bp_rebuild_vt(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v_id = gid.x;
    if (v_id >= sim.num_verts) { return; }
    let n = bp_q[v_id];
    let off = bp_q[sim.num_verts + v_id];
    if (n == 0u) { return; }
    if (off + n > sim.max_vt_pairs) {
        bp_visit_vt(v_id, true, BP_NONE);
        return;
    }
    bp_visit_vt(v_id, true, off);
    atomicMax(&bp_table[bp_state(BP_KEPT)], off + n);
}
"#;

/// Pass-group module `grad_bp_query_ee` (8 storage buffers <= 8).
const NEURAL_CLOTH_GRAD_BP_QUERY_EE_BODY_WGSL: &str = r#"
@group(0) @binding(1) var<storage, read> edges: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> graph: array<u32>;
@group(0) @binding(3) var<storage, read_write> snapshot: array<QueryVertex>;
@group(0) @binding(4) var<storage, read_write> bp_table: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> bp_cells: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> ee_pairs: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> pair_counts: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> bp_q: array<u32>;

fn bp_cell_size() -> f32 {
    let h = atomicLoad(&bp_table[bp_state(BP_H)]);
    return max((sim.query_radius + bitcast<f32>(h)) * 1.01, 1.0e-4);
}

fn block_pair(ids: vec4<u32>) {
    for (var i = 0u; i < 4u; i++) {
        atomicStore(&snapshot[ids[i]].blocked, 1u);
    }
}

fn adjacent(v: u32, ids: vec3<u32>) -> bool {
    if (any(vec3<u32>(v) == ids)) { return true; }
    if (sim.rest_excl_r2 <= 0.0) { return false; }
    for (var k = graph[v]; k < graph[v + 1u]; k++) {
        if (any(vec3<u32>(graph[sim.num_verts + 1u + k]) == ids)) { return true; }
    }
    return false;
}

fn flush_ee(e0: u32, batch: ptr<function, array<u32, 8>>, nb: u32) {
    let base = atomicAdd(&pair_counts[1], nb);
    for (var k: u32 = 0u; k < nb; k++) {
        if (base + k < sim.ee_params.x) { ee_pairs[base + k] = vec2<u32>(e0, (*batch)[k]); }
    }
}

fn bp_visit_ee(e0: u32, rebuild: bool, off: u32) -> u32 {
    let ea = edges[e0];
    let p0 = snapshot[ea.x].pos;
    let q0 = snapshot[ea.y].pos;
    let lo0 = min(p0, q0);
    let hi0 = max(p0, q0);
    let s = bp_cell_size();
    let r2 = sim.query_radius * sim.query_radius;
    let t = sim.hash_table_mask + 1u;
    let c0 = bp_cell(lo0 - vec3<f32>(s), s);
    let nc = bp_window(c0, bp_cell(hi0 + vec3<f32>(s), s));
    var batch: array<u32, 8>;
    var nb: u32 = 0u;
    var n: u32 = 0u;
    for (var dz: i32 = 0; dz <= nc.z; dz++) {
        for (var dy: i32 = 0; dy <= nc.y; dy++) {
            for (var dx: i32 = 0; dx <= nc.x; dx++) {
                let cell = c0 + vec3<i32>(dx, dy, dz);
                let key = cell_key(cell);
                let b = cell_bucket(cell);
                let beg = atomicLoad(&bp_table[b]);
                let end = beg + atomicLoad(&bp_table[t + b]);
                for (var i = beg; i < end; i++) {
                    let r1 = bp_cells[2u * i + 1u];
                    if (r1.w != key) { continue; }
                    let r0 = bp_cells[2u * i];
                    let e1 = r0.w;
                    if (e0 >= e1) { continue; }
                    let gap = max(max(lo0 - bitcast<vec3<f32>>(r1.xyz), bitcast<vec3<f32>>(r0.xyz) - hi0), vec3<f32>(0.0));
                    if (!(dot(gap, gap) <= r2)) { continue; }
                    let eb = edges[e1];
                    if (adjacent(ea.x, eb.xyy) || adjacent(ea.y, eb.xyy)) { continue; }
                    if (rebuild) {
                        if (off == BP_NONE) { block_pair(vec4<u32>(ea, eb)); }
                        else { ee_pairs[off + n] = vec2<u32>(e0, e1); }
                    } else {
                        batch[nb] = e1;
                        nb++;
                        if (nb == PAIR_BATCH) {
                            flush_ee(e0, &batch, nb);
                            nb = 0u;
                        }
                    }
                    n++;
                }
            }
        }
    }
    if (nb > 0u) { flush_ee(e0, &batch, nb); }
    return n;
}

@compute @workgroup_size(64)
fn bp_query_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e0 = gid.x;
    if (sim.ee_params.y == 0u || e0 >= sim.num_edges) { return; }
    bp_q[e0] = bp_visit_ee(e0, false, 0u);
}

@compute @workgroup_size(64)
fn bp_rebuild_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e0 = gid.x;
    if (sim.ee_params.y == 0u || e0 >= sim.num_edges) { return; }
    let n = bp_q[e0];
    let off = bp_q[sim.num_edges + e0];
    if (n == 0u) { return; }
    if (off + n > sim.ee_params.x) {
        bp_visit_ee(e0, true, BP_NONE);
        return;
    }
    bp_visit_ee(e0, true, off);
    atomicMax(&bp_table[bp_state(BP_KEPT)], off + n);
}
"#;

/// Pass-group module `grad_contact` (8 storage buffers <= 8).
const NEURAL_CLOTH_GRAD_CONTACT_BODY_WGSL: &str = r#"
@group(0) @binding(1) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> edges: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> pos_curr: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> candidate: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> grad_acc: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> vt_pairs: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> pair_counts: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> ee_pairs: array<vec2<u32>>;

fn grad_fix_add(word: u32, c: f32) {
    if (c == 0.0) { return; }
    let m = abs(c);
    if (!(m < GRAD_FIX_LIMIT)) {
        atomicOr(&grad_acc[(word & ~7u) + 3u], 1u);
        return;
    }
    let hm = floor(m);
    let frac_scaled = min(round((m - hm) * 4294967296.0), 4294967295.0);
    var lo = u32(frac_scaled);
    var hi = u32(hm);
    if (c < 0.0) {
        hi = ~hi + select(0u, 1u, lo == 0u);
        lo = 0u - lo;
    }
    let old = atomicAdd(&grad_acc[word], lo);
    let dh = hi + select(0u, 1u, old > ~lo);
    if (dh != 0u) { atomicAdd(&grad_acc[word + 4u], dh); }
}

fn add_grad_vec3(v_idx: u32, g: vec3<f32>) {
    let base = v_idx * 8u;
    grad_fix_add(base + 0u, g.x);
    grad_fix_add(base + 1u, g.y);
    grad_fix_add(base + 2u, g.z);
}

@compute @workgroup_size(64)
fn cloth_vt_contact_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pair_idx = gid.x;
    let vt_n = atomicLoad(&pair_counts[0]);
    if (pair_idx >= vt_n) { return; }

    let pair = vt_pairs[pair_idx];
    let v_id = pair.x;
    let f = faces[pair.y];
    let p = candidate[v_id].xyz;
    let a = candidate[f.x].xyz;
    let b = candidate[f.y].xyz;
    let c = candidate[f.z].xyz;

    let bary = tri_closest_bary(a, b, c, p);
    let closest = bary.x * a + bary.y * b + bary.z * c;
    let sep = p - closest;
    let dist = length(sep);
    if (dist >= sim.contact_r || dist <= 1.0e-8) { return; }

    let normal = sep / dist;
    let rel_u = (p - pos_curr[v_id].xyz)
              - bary.x * (a - pos_curr[f.x].xyz)
              - bary.y * (b - pos_curr[f.y].xyz)
              - bary.z * (c - pos_curr[f.z].xyz);
    let eps = max(sim.friction_eps * sim.dt, 1.0e-6);
    let force = eval_contact_and_friction(
        dist, normal, rel_u, sim.contact_r, sim.contact_k, sim.friction, eps
    );

    add_grad_vec3(v_id, force);
    add_grad_vec3(f.x, -bary.x * force);
    add_grad_vec3(f.y, -bary.y * force);
    add_grad_vec3(f.z, -bary.z * force);
}

@compute @workgroup_size(64)
fn cloth_ee_contact_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pair_idx = gid.x;
    let ee_n = atomicLoad(&pair_counts[1]);
    if (pair_idx >= ee_n) { return; }

    let pair = ee_pairs[pair_idx];
    let ea = edges[pair.x];
    let eb = edges[pair.y];
    let p1 = candidate[ea.x].xyz; let q1 = candidate[ea.y].xyz;
    let p2 = candidate[eb.x].xyz; let q2 = candidate[eb.y].xyz;

    let st = seg_seg_closest(p1, q1, p2, q2);
    let s = st.x; let t = st.y;
    let c1 = mix(p1, q1, s);
    let c2 = mix(p2, q2, t);
    let sep = c1 - c2;
    let dist = length(sep);
    if (dist >= sim.contact_r || dist <= 1.0e-8) { return; }

    let normal = sep / dist;
    let rel_u = (1.0 - s) * (p1 - pos_curr[ea.x].xyz) + s * (q1 - pos_curr[ea.y].xyz)
              - (1.0 - t) * (p2 - pos_curr[eb.x].xyz) - t * (q2 - pos_curr[eb.y].xyz);
    let eps = max(sim.friction_eps * sim.dt, 1.0e-6);
    let force = eval_contact_and_friction(
        dist, normal, rel_u, sim.contact_r, sim.contact_k * 0.5, sim.friction, eps
    );

    add_grad_vec3(ea.x, (1.0 - s) * force);
    add_grad_vec3(ea.y, s * force);
    add_grad_vec3(eb.x, -(1.0 - t) * force);
    add_grad_vec3(eb.y, -t * force);
}
"#;

/// Backward-compatible public WGSL constant referencing the shared gradient/broadphase header.
///
/// All 18 gradient/broadphase compute entry points are partitioned into 8 compact pass-group
/// modules via [`neural_cloth_pass_wgsl_modules`] (`<= 8` storage buffers per shader stage).
pub const NEURAL_CLOTH_GRAD_WGSL: &str = NEURAL_CLOTH_GRAD_COMMON_WGSL;

/// WGSL support shader for zero-readback spatial-hash broadphase prefix scan and indirect args.
pub const NEURAL_CLOTH_BP_SUPPORT_WGSL: &str = r#"
struct ScanParams { n: u32, src: u32, dst: u32, _p: u32 };
@group(0) @binding(0) var<uniform> sp: ScanParams;
@group(0) @binding(1) var<storage, read_write> data: array<u32>;
@group(0) @binding(2) var<storage, read_write> block_sums: array<u32>;

var<workgroup> wsum: array<u32, 256>;

@compute @workgroup_size(256)
fn scan_blocks(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let base = wid.x * 1024u + li * 4u;
    var v = vec4<u32>(0u);
    for (var k: u32 = 0u; k < 4u; k++) {
        if (base + k < sp.n) { v[k] = data[sp.src + base + k]; }
    }
    let t = v.x + v.y + v.z + v.w;
    wsum[li] = t;
    workgroupBarrier();
    for (var o: u32 = 1u; o < 256u; o = o << 1u) {
        var x = 0u;
        if (li >= o) { x = wsum[li - o]; }
        workgroupBarrier();
        wsum[li] += x;
        workgroupBarrier();
    }
    var run = wsum[li] - t;
    for (var k: u32 = 0u; k < 4u; k++) {
        if (base + k < sp.n) { data[sp.dst + base + k] = run; }
        run += v[k];
    }
    if (li == 255u) { block_sums[wid.x] = wsum[255]; }
}

@compute @workgroup_size(256)
fn scan_add(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    var acc = 0u;
    for (var j = li; j < wid.x; j += 256u) { acc += block_sums[j]; }
    wsum[li] = acc;
    workgroupBarrier();
    for (var o: u32 = 128u; o > 0u; o = o >> 1u) {
        if (li < o) { wsum[li] += wsum[li + o]; }
        workgroupBarrier();
    }
    let off = wsum[0];
    let base = wid.x * 1024u + li * 4u;
    for (var k: u32 = 0u; k < 4u; k++) {
        if (base + k < sp.n) { data[sp.dst + base + k] += off; }
    }
}

struct CheckParams {
    vt_cap: u32,
    ee_cap: u32,
    num_verts: u32,
    num_edges: u32,
    state: u32,
    has_ee: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(3) var<uniform> cp: CheckParams;
@group(0) @binding(4) var<storage, read_write> pair_counts: array<u32>;
@group(0) @binding(5) var<storage, read_write> vt_table: array<u32>;
@group(0) @binding(6) var<storage, read_write> ee_table: array<u32>;
@group(0) @binding(7) var<storage, read_write> args: array<u32>;

fn set_args(i: u32, x: u32) {
    args[4u * i] = x;
    args[4u * i + 1u] = 1u;
    args[4u * i + 2u] = 1u;
    args[4u * i + 3u] = 0u;
}

@compute @workgroup_size(1)
fn bp_check() {
    let s = cp.state;
    if (vt_table[s + 3u] != 0u) {
        vt_table[s + 3u] = 0u;
        vt_table[s + 4u] = max(vt_table[s + 4u], pair_counts[0]);
        vt_table[s + 6u] += 1u;
        vt_table[s + 7u] = max(vt_table[s + 7u], vt_table[s + 0u]);
        if (vt_table[s + 0u] > vt_table[s + 2u]) { vt_table[s + 8u] += 1u; }
    }
    if (cp.has_ee != 0u && ee_table[s + 3u] != 0u) {
        ee_table[s + 3u] = 0u;
        ee_table[s + 4u] = max(ee_table[s + 4u], pair_counts[1]);
        ee_table[s + 6u] += 1u;
        ee_table[s + 7u] = max(ee_table[s + 7u], ee_table[s + 0u]);
        if (ee_table[s + 0u] > ee_table[s + 2u]) { ee_table[s + 8u] += 1u; }
    }
    var vb = 0u;
    var vq = 0u;
    if (pair_counts[0] > cp.vt_cap) {
        vt_table[s + 5u] += 1u;
        vt_table[s + 1u] = 0u;
        vb = (cp.num_verts + 1023u) / 1024u;
        vq = (cp.num_verts + 63u) / 64u;
    }
    set_args(0u, vb);
    set_args(1u, vb);
    set_args(2u, vq);
    var eb = 0u;
    var eq = 0u;
    if (cp.has_ee != 0u && pair_counts[1] > cp.ee_cap) {
        ee_table[s + 5u] += 1u;
        ee_table[s + 1u] = 0u;
        eb = (cp.num_edges + 1023u) / 1024u;
        eq = (cp.num_edges + 63u) / 64u;
    }
    set_args(3u, eb);
    set_args(4u, eb);
    set_args(5u, eq);
}

@compute @workgroup_size(1)
fn build_indirect() {
    let s = cp.state;
    var vt = pair_counts[0];
    if (vt > cp.vt_cap) { vt = vt_table[s + 1u]; }
    var ee = pair_counts[1];
    if (cp.has_ee == 0u) { ee = 0u; } else if (ee > cp.ee_cap) { ee = ee_table[s + 1u]; }
    pair_counts[0] = vt;
    pair_counts[1] = ee;
    set_args(0u, (vt + 63u) / 64u);
    set_args(1u, (ee + 63u) / 64u);
}
"#;

/// WGSL shader 2: Portable Tiny-NeDO v3 3-Level Multigrid V-Cycle (`26.8 KB` FP16 via
/// `unpack2x16float` or FP32 via `bitcast<f32>`, zero mandatory WGSL extensions, `<= 8` storage
/// buffers per stage, `< 16 KB` workgroup SRAM).
const NEURAL_CLOTH_VCYCLE_COMMON_WGSL: &str = r#"
const W: u32 = 32u;
const HIDDEN: u32 = 64u;
const WG_SIZE: u32 = 64u;
const NORM_EPS: f32 = 1.0e-5;
const TINY_F32: f32 = 1.17549435e-38;
const MIN_LOG_SCALE: f32 = -11.5;
const MAX_LOG_SCALE: f32 = 0.5;
const POOL_SCALE: f32 = 4096.0;

const OFF_W1: u32     = 0u;
const OFF_B1: u32     = 384u;
const OFF_W2: u32     = 416u;
const OFF_B2: u32     = 1440u;
const OFF_GAMMA1: u32 = 1472u;
const OFF_BETA1: u32  = 1504u;
const OFF_PROJ_W: u32 = 1536u;
const OFF_PROJ_B: u32 = 2560u;
const OFF_W3: u32     = 2592u;
const OFF_B3: u32     = 4640u;
const OFF_W4: u32     = 4704u;
const OFF_B4: u32     = 6752u;
const OFF_D1_W: u32   = 6784u;
const OFF_D1_B: u32   = 7808u;
const OFF_D2_W: u32   = 7840u;
const OFF_D2_B: u32   = 7968u;
const OFF_S1_W: u32   = 7972u;
const OFF_S1_B: u32   = 8996u;
const OFF_S2_W: u32   = 9028u;
const OFF_S2_B: u32   = 9156u;
const OFF_WC1_W: u32  = 9160u;
const OFF_WC1_B: u32  = 10184u;
const OFF_WC2_W: u32  = 10216u;
const OFF_WC2_B: u32  = 11240u;
const OFF_WS1_W: u32  = 11272u;
const OFF_WS1_B: u32  = 12296u;
const OFF_WS2_W: u32  = 12328u;
const OFF_WS2_B: u32  = 13352u;

struct NedoUniforms {
    num_verts: u32,
    num_reduce_parts: u32,
    num_clusters: u32,
    num_supers: u32,
    is_f16: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u_nedo: NedoUniforms;

fn safe_tanh(x: f32) -> f32 { return tanh(clamp(x, -15.0, 15.0)); }
fn soft_clip(x: f32) -> f32 { return 10.0 * safe_tanh(x * 0.1); }
fn silu(x: f32) -> f32 { return x / (1.0 + exp(-clamp(x, -20.0, 20.0))); }

fn approx_erf(x: f32) -> f32 {
    let s = select(-1.0, 1.0, x >= 0.0);
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return s * (1.0 - poly * exp(-ax * ax));
}
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + approx_erf(x * 0.7071067811865476)); }
"#;

/// Pass-group module `vcycle_reduce` (5 storage buffers <= 8).
const NEURAL_CLOTH_VCYCLE_REDUCE_BODY_WGSL: &str = r#"
@group(0) @binding(1) var<storage, read> grad_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> raw_grad: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> reduce_stats: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> pool_acc: array<atomic<i32>, 32>;
@group(0) @binding(5) var<storage, read_write> coarse_acc: array<atomic<i32>>;

var<workgroup> wg_peak: array<f32, 64>;
var<workgroup> wg_sq: array<f32, 64>;
var<workgroup> wg_free: array<f32, 64>;

@compute @workgroup_size(64)
fn nedo_reduce(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let i = gid.x;
    let tid = lid.x;

    if (wid.x == 0u && tid < W) {
        atomicStore(&pool_acc[tid], 0);
    }
    let c_total = u_nedo.num_clusters * W;
    let stride = max(u_nedo.num_reduce_parts * WG_SIZE, WG_SIZE);
    for (var ci: u32 = i; ci < c_total; ci += stride) {
        atomicStore(&coarse_acc[ci], 0);
    }

    var g = vec3<f32>(0.0);
    var is_free = 0.0;
    if (i < u_nedo.num_verts) {
        let g4 = grad_in[i];
        if (g4.w < 0.5) {
            g = g4.xyz;
            is_free = 1.0;
        }
        raw_grad[i] = vec4<f32>(g, g4.w);
    }

    let ag = abs(g);
    wg_peak[tid] = max(ag.x, max(ag.y, ag.z));
    wg_free[tid] = is_free;
    workgroupBarrier();

    for (var s: u32 = 32u; s > 0u; s >>= 1u) {
        if (tid < s) {
            wg_peak[tid] = max(wg_peak[tid], wg_peak[tid + s]);
            wg_free[tid] += wg_free[tid + s];
        }
        workgroupBarrier();
    }

    let block_peak = wg_peak[0];
    let inv_p = select(1.0, 1.0 / block_peak, block_peak > 0.0);
    let gs = g * inv_p;
    wg_sq[tid] = dot(gs, gs);
    workgroupBarrier();

    for (var s: u32 = 32u; s > 0u; s >>= 1u) {
        if (tid < s) { wg_sq[tid] += wg_sq[tid + s]; }
        workgroupBarrier();
    }

    if (tid == 0u) {
        reduce_stats[wid.x] = vec4<f32>(block_peak, wg_sq[0], wg_free[0], 0.0);
    }
}
"#;

/// Pass-group module `vcycle_encode` (8 storage buffers <= 8).
const NEURAL_CLOTH_VCYCLE_ENCODE_BODY_WGSL: &str = r#"
@group(0) @binding(1) var<storage, read> weights_u32: array<u32>;
@group(0) @binding(2) var<storage, read_write> raw_grad: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> last_grad: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> last_update: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> log_scale: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> reduce_stats: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> h0_buf: array<f32>;
@group(0) @binding(8) var<storage, read_write> v_buf: array<f32>;

fn read_w(idx: u32) -> f32 {
    if (u_nedo.is_f16 != 0u) {
        let pair = unpack2x16float(weights_u32[idx >> 1u]);
        return select(pair.y, pair.x, (idx & 1u) == 0u);
    }
    return bitcast<f32>(weights_u32[idx]);
}

var<workgroup> wg_stage1_w: array<f32, 1536>;
var<workgroup> wg_rms: f32;

@compute @workgroup_size(64)
fn nedo_encode(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let i = gid.x;

    for (var idx: u32 = tid; idx < 1536u; idx += WG_SIZE) {
        wg_stage1_w[idx] = read_w(idx);
    }

    if (tid == 0u) {
        var g_peak = 0.0;
        var total_free = 0.0;
        for (var p: u32 = 0u; p < u_nedo.num_reduce_parts; p++) {
            let st = reduce_stats[p];
            g_peak = max(g_peak, st.x);
            total_free += st.z;
        }
        let inv_gp = select(1.0, 1.0 / g_peak, g_peak > 0.0);
        var sq_sum = 0.0;
        for (var p: u32 = 0u; p < u_nedo.num_reduce_parts; p++) {
            let st = reduce_stats[p];
            let r = st.x * inv_gp;
            sq_sum += st.y * (r * r);
        }
        let mean_sq = sq_sum / max(3.0 * total_free, 1.0);
        wg_rms = max(g_peak * sqrt(max(mean_sq, TINY_F32)), TINY_F32);
    }
    workgroupBarrier();

    if (i >= u_nedo.num_verts) { return; }

    let inv_rms = 1.0 / wg_rms;
    let rg = raw_grad[i];
    let is_free = rg.w < 0.5;
    let lg = select(vec3<f32>(0.0), last_grad[i].xyz, is_free);
    let lu = select(vec3<f32>(0.0), last_update[i].xyz, is_free);
    let inv_scale = 1.0 / max(exp(log_scale[0].xyz), vec3<f32>(TINY_F32));

    var f: array<f32, 12>;
    f[0] = soft_clip(rg.x * inv_rms); f[1] = soft_clip(rg.y * inv_rms); f[2] = soft_clip(rg.z * inv_rms);
    f[3] = soft_clip(lg.x * inv_rms); f[4] = soft_clip(lg.y * inv_rms); f[5] = soft_clip(lg.z * inv_rms);
    f[6] = soft_clip(lu.x * inv_scale.x); f[7] = soft_clip(lu.y * inv_scale.y); f[8] = soft_clip(lu.z * inv_scale.z);
    f[9] = 0.0; f[10] = 0.0; f[11] = 0.0;

    var h1: array<f32, 32>;
    for (var o: u32 = 0u; o < W; o++) {
        var acc = wg_stage1_w[OFF_B1 + o];
        for (var k: u32 = 0u; k < 9u; k++) { acc += f[k] * wg_stage1_w[OFF_W1 + k * W + o]; }
        h1[o] = silu(acc);
    }

    var h0: array<f32, 32>;
    var mean = 0.0;
    for (var o: u32 = 0u; o < W; o++) {
        var acc = wg_stage1_w[OFF_B2 + o];
        for (var k: u32 = 0u; k < W; k++) { acc += h1[k] * wg_stage1_w[OFF_W2 + k * W + o]; }
        h0[o] = acc;
        mean += acc;
    }
    mean *= (1.0 / 32.0);
    var var_sum = 0.0;
    for (var o: u32 = 0u; o < W; o++) { let d = h0[o] - mean; var_sum += d * d; }
    let inv_std = inverseSqrt(var_sum * (1.0 / 32.0) + NORM_EPS);

    let base = i * W;
    for (var o: u32 = 0u; o < W; o++) {
        let val = h0[o];
        h0_buf[base + o] = val;
        v_buf[base + o] = (val - mean) * inv_std * wg_stage1_w[OFF_GAMMA1 + o] + wg_stage1_w[OFF_BETA1 + o];
    }
}
"#;

/// Pass-group module `vcycle_coarse_xfer` (5 storage buffers <= 8).
const NEURAL_CLOTH_VCYCLE_COARSE_XFER_BODY_WGSL: &str = r#"
@group(0) @binding(1) var<storage, read> cluster_id: array<u32>;
@group(0) @binding(2) var<storage, read_write> h0_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> v_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> coarse_acc: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read_write> coarse_out: array<f32>;

@compute @workgroup_size(64)
fn nedo_restrict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_nedo.num_verts) { return; }
    let cid = cluster_id[i];
    let v_base = i * W;
    let c_base = cid * W;
    for (var o: u32 = 0u; o < W; o++) {
        atomicAdd(&coarse_acc[c_base + o], i32(round(v_buf[v_base + o] * POOL_SCALE)));
    }
}

@compute @workgroup_size(64)
fn nedo_prolong(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_nedo.num_verts) { return; }
    let v_base = i * W;
    let c_base = cluster_id[i] * W;
    for (var o: u32 = 0u; o < W; o++) {
        h0_buf[v_base + o] += coarse_out[c_base + o];
    }
}
"#;

/// Pass-group module `vcycle_coarse_solve` (7 storage buffers <= 8).
const NEURAL_CLOTH_VCYCLE_COARSE_SOLVE_BODY_WGSL: &str = r#"
@group(0) @binding(1) var<storage, read> weights_u32: array<u32>;
@group(0) @binding(2) var<storage, read> cluster_inv_size: array<f32>;
@group(0) @binding(3) var<storage, read> coarse_row_ptr: array<u32>;
@group(0) @binding(4) var<storage, read> coarse_neighbors: array<u32>;
@group(0) @binding(5) var<storage, read_write> coarse_acc: array<atomic<i32>>;
@group(0) @binding(6) var<storage, read_write> coarse_h: array<f32>;
@group(0) @binding(7) var<storage, read_write> coarse_out: array<f32>;

fn read_w(idx: u32) -> f32 {
    if (u_nedo.is_f16 != 0u) {
        let pair = unpack2x16float(weights_u32[idx >> 1u]);
        return select(pair.y, pair.x, (idx & 1u) == 0u);
    }
    return bitcast<f32>(weights_u32[idx]);
}

@compute @workgroup_size(64)
fn nedo_coarse1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= u_nedo.num_clusters) { return; }
    let start = coarse_row_ptr[c];
    let end = coarse_row_ptr[c + 1u];
    let inv_deg = 1.0 / f32(max(end - start, 1u));

    var cm: array<f32, 32>;
    for (var o: u32 = 0u; o < W; o++) { cm[o] = 0.0; }
    for (var e: u32 = start; e < end; e++) {
        let nb = coarse_neighbors[e];
        let nb_scale = cluster_inv_size[nb] / POOL_SCALE;
        let nb_base = nb * W;
        for (var o: u32 = 0u; o < W; o++) {
            cm[o] += f32(atomicLoad(&coarse_acc[nb_base + o])) * nb_scale;
        }
    }
    for (var o: u32 = 0u; o < W; o++) { cm[o] *= inv_deg; }

    let out_base = c * W;
    for (var o: u32 = 0u; o < W; o++) {
        var acc = read_w(OFF_WC1_B + o);
        for (var k: u32 = 0u; k < W; k++) { acc += cm[k] * read_w(OFF_WC1_W + k * W + o); }
        coarse_h[out_base + o] = silu(acc);
    }
}

@compute @workgroup_size(64)
fn nedo_coarse2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= u_nedo.num_clusters) { return; }
    let start = coarse_row_ptr[c];
    let end = coarse_row_ptr[c + 1u];
    let inv_deg = 1.0 / f32(max(end - start, 1u));

    var cm: array<f32, 32>;
    for (var o: u32 = 0u; o < W; o++) { cm[o] = 0.0; }
    for (var e: u32 = start; e < end; e++) {
        let nb_base = coarse_neighbors[e] * W;
        for (var o: u32 = 0u; o < W; o++) { cm[o] += coarse_h[nb_base + o]; }
    }
    for (var o: u32 = 0u; o < W; o++) { cm[o] *= inv_deg; }

    let out_base = c * W;
    for (var o: u32 = 0u; o < W; o++) {
        var acc = read_w(OFF_WC2_B + o);
        for (var k: u32 = 0u; k < W; k++) { acc += cm[k] * read_w(OFF_WC2_W + k * W + o); }
        coarse_out[out_base + o] = acc;
    }
}
"#;

/// Pass-group module `vcycle_super_xfer` (4 storage buffers <= 8).
const NEURAL_CLOTH_VCYCLE_SUPER_XFER_BODY_WGSL: &str = r#"
@group(0) @binding(1) var<storage, read> super_id: array<u32>;
@group(0) @binding(2) var<storage, read_write> coarse_h: array<f32>;
@group(0) @binding(3) var<storage, read_write> super_acc: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> super_out: array<f32>;

@compute @workgroup_size(64)
fn super_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < u_nedo.num_supers * W) {
        atomicStore(&super_acc[i], 0);
    }
}

@compute @workgroup_size(64)
fn super_restrict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= u_nedo.num_clusters) { return; }
    let sid = super_id[c];
    let cb = c * W;
    let sb = sid * W;
    for (var o: u32 = 0u; o < W; o++) {
        atomicAdd(&super_acc[sb + o], i32(round(coarse_h[cb + o] * POOL_SCALE)));
    }
}

@compute @workgroup_size(64)
fn super_prolong(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= u_nedo.num_clusters) { return; }
    let cb = c * W;
    let sb = super_id[c] * W;
    for (var o: u32 = 0u; o < W; o++) {
        coarse_h[cb + o] += super_out[sb + o];
    }
}
"#;

/// Pass-group module `vcycle_super_hops` (7 storage buffers <= 8).
const NEURAL_CLOTH_VCYCLE_SUPER_HOPS_BODY_WGSL: &str = r#"
@group(0) @binding(1) var<storage, read> weights_u32: array<u32>;
@group(0) @binding(2) var<storage, read> super_inv_size: array<f32>;
@group(0) @binding(3) var<storage, read> super_row_ptr: array<u32>;
@group(0) @binding(4) var<storage, read> super_neighbors: array<u32>;
@group(0) @binding(5) var<storage, read_write> super_acc: array<atomic<i32>>;
@group(0) @binding(6) var<storage, read_write> super_h: array<f32>;
@group(0) @binding(7) var<storage, read_write> super_out: array<f32>;

fn read_w(idx: u32) -> f32 {
    if (u_nedo.is_f16 != 0u) {
        let pair = unpack2x16float(weights_u32[idx >> 1u]);
        return select(pair.y, pair.x, (idx & 1u) == 0u);
    }
    return bitcast<f32>(weights_u32[idx]);
}

@compute @workgroup_size(64)
fn super_hop1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= u_nedo.num_supers) { return; }
    let st = super_row_ptr[s];
    let en = super_row_ptr[s + 1u];
    let inv_d = 1.0 / f32(max(en - st, 1u));
    var sm: array<f32, 32>;
    for (var o: u32 = 0u; o < W; o++) { sm[o] = 0.0; }
    for (var e: u32 = st; e < en; e++) {
        let nb = super_neighbors[e];
        let sc = super_inv_size[nb] / POOL_SCALE;
        let nbb = nb * W;
        for (var o: u32 = 0u; o < W; o++) {
            sm[o] += f32(atomicLoad(&super_acc[nbb + o])) * sc;
        }
    }
    for (var o: u32 = 0u; o < W; o++) { sm[o] *= inv_d; }

    let ob = s * W;
    for (var o: u32 = 0u; o < W; o++) {
        var acc = read_w(OFF_WS1_B + o);
        for (var k: u32 = 0u; k < W; k++) {
            acc += sm[k] * read_w(OFF_WS1_W + k * W + o);
        }
        super_h[ob + o] = silu(acc);
    }
}

@compute @workgroup_size(64)
fn super_hop2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= u_nedo.num_supers) { return; }
    let st = super_row_ptr[s];
    let en = super_row_ptr[s + 1u];
    let inv_d = 1.0 / f32(max(en - st, 1u));
    var sm: array<f32, 32>;
    for (var o: u32 = 0u; o < W; o++) { sm[o] = 0.0; }
    for (var e: u32 = st; e < en; e++) {
        let nbb = super_neighbors[e] * W;
        for (var o: u32 = 0u; o < W; o++) { sm[o] += super_h[nbb + o]; }
    }
    for (var o: u32 = 0u; o < W; o++) { sm[o] *= inv_d; }

    let ob = s * W;
    for (var o: u32 = 0u; o < W; o++) {
        var acc = read_w(OFF_WS2_B + o);
        for (var k: u32 = 0u; k < W; k++) {
            acc += sm[k] * read_w(OFF_WS2_W + k * W + o);
        }
        super_out[ob + o] = acc;
    }
}
"#;

/// Pass-group module `vcycle_update` (7 storage buffers <= 8).
const NEURAL_CLOTH_VCYCLE_UPDATE_BODY_WGSL: &str = r#"
@group(0) @binding(1) var<storage, read> weights_u32: array<u32>;
@group(0) @binding(2) var<storage, read> csr_row_ptr: array<u32>;
@group(0) @binding(3) var<storage, read> csr_neighbors: array<u32>;
@group(0) @binding(4) var<storage, read_write> h0_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> v_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> dir_buf: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> pool_acc: array<atomic<i32>, 32>;

fn read_w(idx: u32) -> f32 {
    if (u_nedo.is_f16 != 0u) {
        let pair = unpack2x16float(weights_u32[idx >> 1u]);
        return select(pair.y, pair.x, (idx & 1u) == 0u);
    }
    return bitcast<f32>(weights_u32[idx]);
}

var<workgroup> wg_pool_local: array<f32, 2048>;

@compute @workgroup_size(64)
fn nedo_update(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = gid.x;
    let tid = lid.x;
    let is_active = i < u_nedo.num_verts;

    var h_ln: array<f32, 32>;
    for (var c: u32 = 0u; c < W; c++) { h_ln[c] = 0.0; }

    if (is_active) {
        let start = csr_row_ptr[i];
        let end = csr_row_ptr[i + 1u];
        let inv_deg = 1.0 / f32(max(end - start, 1u));

        var m: array<f32, 32>;
        for (var c: u32 = 0u; c < W; c++) { m[c] = 0.0; }
        for (var e: u32 = start; e < end; e++) {
            let nb_base = csr_neighbors[e] * W;
            for (var c: u32 = 0u; c < W; c++) { m[c] += v_buf[nb_base + c]; }
        }
        for (var c: u32 = 0u; c < W; c++) { m[c] *= inv_deg; }

        let base = i * W;
        var r: array<f32, 32>;
        var r_mean = 0.0;
        for (var o: u32 = 0u; o < W; o++) {
            var acc = h0_buf[base + o] + read_w(OFF_PROJ_B + o);
            for (var k: u32 = 0u; k < W; k++) { acc += m[k] * read_w(OFF_PROJ_W + k * W + o); }
            r[o] = acc;
            r_mean += acc;
        }
        r_mean *= (1.0 / 32.0);
        var r_var = 0.0;
        for (var o: u32 = 0u; o < W; o++) { let d = r[o] - r_mean; r_var += d * d; }
        let r_inv_std = inverseSqrt(r_var * (1.0 / 32.0) + NORM_EPS);
        var r_ln: array<f32, 32>;
        for (var o: u32 = 0u; o < W; o++) { r_ln[o] = (r[o] - r_mean) * r_inv_std; }

        var mid: array<f32, 64>;
        for (var o: u32 = 0u; o < HIDDEN; o++) {
            var acc = read_w(OFF_B3 + o);
            for (var k: u32 = 0u; k < W; k++) { acc += r_ln[k] * read_w(OFF_W3 + k * HIDDEN + o); }
            mid[o] = gelu(acc);
        }

        var h_out: array<f32, 32>;
        var h_mean = 0.0;
        for (var o: u32 = 0u; o < W; o++) {
            var acc = r[o] + read_w(OFF_B4 + o);
            for (var k: u32 = 0u; k < HIDDEN; k++) { acc += mid[k] * read_w(OFF_W4 + k * W + o); }
            h_out[o] = acc;
            h_mean += acc;
        }
        h_mean *= (1.0 / 32.0);
        var h_var = 0.0;
        for (var o: u32 = 0u; o < W; o++) { let d = h_out[o] - h_mean; h_var += d * d; }
        let h_inv_std = inverseSqrt(h_var * (1.0 / 32.0) + NORM_EPS);
        for (var o: u32 = 0u; o < W; o++) { h_ln[o] = (h_out[o] - h_mean) * h_inv_std; }

        var dh: array<f32, 32>;
        for (var o: u32 = 0u; o < W; o++) {
            var acc = read_w(OFF_D1_B + o);
            for (var k: u32 = 0u; k < W; k++) { acc += h_ln[k] * read_w(OFF_D1_W + k * W + o); }
            dh[o] = silu(acc);
        }
        var d3 = vec3<f32>(read_w(OFF_D2_B), read_w(OFF_D2_B + 1u), read_w(OFF_D2_B + 2u));
        for (var k: u32 = 0u; k < W; k++) {
            let v = dh[k];
            let row = OFF_D2_W + k * 4u;
            d3.x += v * read_w(row);
            d3.y += v * read_w(row + 1u);
            d3.z += v * read_w(row + 2u);
        }
        dir_buf[i] = vec4<f32>(safe_tanh(d3.x), safe_tanh(d3.y), safe_tanh(d3.z), 1.0);
    }

    let pbase = tid * W;
    for (var c: u32 = 0u; c < W; c++) { wg_pool_local[pbase + c] = h_ln[c]; }
    workgroupBarrier();

    if (tid < W) {
        var sum = 0.0;
        for (var t: u32 = 0u; t < WG_SIZE; t++) { sum += wg_pool_local[t * W + tid]; }
        atomicAdd(&pool_acc[tid], i32(round(sum * POOL_SCALE)));
    }
}
"#;

/// Pass-group module `vcycle_finish` (6 storage buffers <= 8).
const NEURAL_CLOTH_VCYCLE_FINISH_BODY_WGSL: &str = r#"
@group(0) @binding(1) var<storage, read> weights_u32: array<u32>;
@group(0) @binding(2) var<storage, read_write> raw_grad: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> log_scale: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> update_out: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> dir_buf: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> pool_acc: array<atomic<i32>, 32>;

fn read_w(idx: u32) -> f32 {
    if (u_nedo.is_f16 != 0u) {
        let pair = unpack2x16float(weights_u32[idx >> 1u]);
        return select(pair.y, pair.x, (idx & 1u) == 0u);
    }
    return bitcast<f32>(weights_u32[idx]);
}

var<workgroup> wg_next_scale: vec3<f32>;

@compute @workgroup_size(64)
fn nedo_finish(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let i = gid.x;

    if (tid == 0u) {
        let inv_n = 1.0 / (POOL_SCALE * f32(max(u_nedo.num_verts, 1u)));
        var pooled: array<f32, 32>;
        for (var c: u32 = 0u; c < W; c++) {
            pooled[c] = f32(atomicLoad(&pool_acc[c])) * inv_n;
        }
        var sh: array<f32, 32>;
        for (var o: u32 = 0u; o < W; o++) {
            var acc = read_w(OFF_S1_B + o);
            for (var k: u32 = 0u; k < W; k++) { acc += pooled[k] * read_w(OFF_S1_W + k * W + o); }
            sh[o] = silu(acc);
        }
        var z = vec3<f32>(read_w(OFF_S2_B), read_w(OFF_S2_B + 1u), read_w(OFF_S2_B + 2u));
        for (var k: u32 = 0u; k < W; k++) {
            let v = sh[k];
            let row = OFF_S2_W + k * 4u;
            z.x += v * read_w(row);
            z.y += v * read_w(row + 1u);
            z.z += v * read_w(row + 2u);
        }
        let ctrl = vec3<f32>(
            2.0 * safe_tanh(z.x * 0.5) - 1.0,
            2.0 * safe_tanh(z.y * 0.5) - 1.0,
            2.0 * safe_tanh(z.z * 0.5) - 1.0
        );
        let next_ls = clamp(log_scale[0].xyz + ctrl, vec3<f32>(MIN_LOG_SCALE), vec3<f32>(MAX_LOG_SCALE));
        if (wid.x == 0u) {
            log_scale[1] = vec4<f32>(next_ls, 0.0);
        }
        wg_next_scale = exp(next_ls);
    }
    workgroupBarrier();

    if (i < u_nedo.num_verts) {
        let free_mask = select(0.0, 1.0, raw_grad[i].w < 0.5);
        let d = dir_buf[i];
        update_out[i] = vec4<f32>(wg_next_scale * d.xyz * free_mask, free_mask);
    }
}
"#;

/// Backward-compatible public WGSL constant referencing the shared Tiny-NeDO v3 header.
///
/// All 13 V-cycle compute entry points are partitioned into 8 compact pass-group modules via
/// [`neural_cloth_pass_wgsl_modules`] (`<= 8` storage buffers per shader stage).
pub const NEURAL_CLOTH_VCYCLE_WGSL: &str = NEURAL_CLOTH_VCYCLE_COMMON_WGSL;

/// WGSL shader 3: Zero-Readback Planar-DAT (`VT + EE` separating planes) + Sphere/Box/Capsule SDF
/// projection + Kinematic pin sweep + Newton 3rd-law two-way Rigid-Deformable Coupling.
const NEURAL_CLOTH_PLANAR_DAT_COMMON_WGSL: &str = r#"
struct DatParams {
    num_verts: u32,
    num_faces: u32,
    dt: f32,
    gamma: f32,
    safe_radius: f32,
    sphere_r: f32,
    floor_y: f32,
    num_capsules: u32,
    sphere_pos: vec4<f32>,
    box_pos: vec4<f32>,
    box_half: vec4<f32>,
    box_rot0: vec4<f32>,
    box_rot1: vec4<f32>,
    box_rot2: vec4<f32>,
};

struct Capsule {
    p0_r: vec4<f32>,
    p1_pad: vec4<f32>,
    vel: vec4<f32>,
};

struct CapsuleSet {
    count: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    caps: array<Capsule, 32>,
};

struct RigidBody {
    pos_invm: vec4<f32>,
    vel_rad: vec4<f32>,
    quat: vec4<f32>,
    omega_invi: vec4<f32>,
    half_kind: vec4<f32>,
};

struct RigidParams {
    num_verts: u32,
    num_bodies: u32,
    dt: f32,
    gravity: f32,
    contact_r: f32,
    sdf_k: f32,
    friction: f32,
    floor_y: f32,
    restitution: f32,
    lin_damp: f32,
    ang_damp: f32,
    impulse_gain: f32,
};

struct QueryVertex { pos: vec3<f32>, blocked: u32 };

fn plane_truncation_t(v: vec3<f32>, dv: vec3<f32>, n: vec3<f32>, d: vec3<f32>, gamma: f32, eps: f32) -> f32 {
    let s0 = dot(n, v - d) - eps;
    let s1 = s0 + dot(n, dv);
    if (s0 < 0.0) {
        return select(0.0, 1.0, s1 >= s0);
    }
    if (s1 >= 0.0) { return 1.0; }
    return clamp((s0 / max(s0 - s1, 1.0e-20)) * gamma, 0.0, 1.0);
}

fn tri_closest_pt(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    let ab = b - a; let ac = c - a; let ap = p - a;
    let d1 = dot(ab, ap); let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { return a; }
    let bp = p - b;
    let d3 = dot(ab, bp); let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { return b; }
    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { return a + (d1 / max(d1 - d3, 1.0e-12)) * ab; }
    let cp = p - c;
    let d5 = dot(ab, cp); let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { return c; }
    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { return a + (d2 / max(d2 - d6, 1.0e-12)) * ac; }
    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        return b + ((d4 - d3) / max((d4 - d3) + (d5 - d6), 1.0e-12)) * (c - b);
    }
    let denom = 1.0 / max(va + vb + vc, 1.0e-12);
    return a + (vb * denom) * ab + (vc * denom) * ac;
}

fn seg_seg_st(p1: vec3<f32>, q1: vec3<f32>, p2: vec3<f32>, q2: vec3<f32>) -> vec2<f32> {
    let d1 = q1 - p1; let d2 = q2 - p2; let r = p1 - p2;
    let a = dot(d1, d1); let e = dot(d2, d2); let f = dot(d2, r);
    var s = 0.0; var t = 0.0;
    if (a <= 1.0e-12 && e <= 1.0e-12) { return vec2<f32>(0.0, 0.0); }
    if (a <= 1.0e-12) { t = clamp(f / e, 0.0, 1.0); }
    else {
        let c = dot(d1, r);
        if (e <= 1.0e-12) { s = clamp(-c / a, 0.0, 1.0); }
        else {
            let b = dot(d1, d2);
            let denom = a * e - b * b;
            if (denom > 1.0e-12) { s = clamp((b * f - c * e) / denom, 0.0, 1.0); }
            t = (b * s + f) / e;
            if (t < 0.0) { t = 0.0; s = clamp(-c / a, 0.0, 1.0); }
            else if (t > 1.0) { t = 1.0; s = clamp((b - c) / a, 0.0, 1.0); }
        }
    }
    return vec2<f32>(s, t);
}

struct Separator {
    normal: vec3<f32>,
    gap: f32,
    support: vec3<f32>,
};

fn certify(best: Separator, axis: vec3<f32>, a: vec3<f32>, b: vec3<f32>,
           c: vec3<f32>, d: vec3<f32>, e: vec3<f32>) -> Separator {
    let len = length(axis);
    if (len <= 1.0e-9) { return best; }
    let n = axis / len;
    let pa = dot(n, a - c);
    let pb = dot(n, b - c);
    let pd = dot(n, d - c);
    let pe = dot(n, e - c);
    let gap = min(pa, pb) - max(0.0, max(pd, pe));
    if (gap > best.gap) {
        let peak = select(d, e, pe > pd);
        return Separator(n, gap, select(c, peak, max(pd, pe) > 0.0));
    }
    let reverse = min(0.0, min(pd, pe)) - max(pa, pb);
    if (reverse > best.gap) {
        let low = select(d, e, pe < pd);
        return Separator(-n, reverse, select(c, low, min(pd, pe) < 0.0));
    }
    return best;
}

fn pair_eps(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> f32 {
    let scale = max(max(abs(a), abs(b)), max(abs(c), abs(d)));
    return max(1.0e-6, 4.7683716e-7 * max(scale.x, max(scale.y, scale.z)));
}

fn division_plane(s: Separator, pos: f32, neg: f32, eps: f32) -> vec3<f32> {
    var ratio = 0.5;
    if (s.gap >= 2.0 * eps && pos + neg > 0.0) {
        let lo = max(0.05, eps / s.gap);
        ratio = clamp(neg / (pos + neg), lo, 1.0 - lo);
    }
    return s.support + (ratio * s.gap) * s.normal;
}

fn segment_delta(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    return p - a - ab * clamp(dot(p - a, ab) / max(dot(ab, ab), 1.0e-18), 0.0, 1.0);
}
"#;

/// Pass-group module `dat_init_vt` (8 storage buffers <= 8).
const NEURAL_CLOTH_DAT_INIT_VT_BODY_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> dat: DatParams;
@group(0) @binding(1) var<uniform> cap_set: CapsuleSet;
@group(0) @binding(2) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> vt_pairs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> pair_counts: array<u32>;
@group(0) @binding(5) var<storage, read_write> pos_curr: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> candidate: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> update_in: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> frac_u32: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read> snapshot: array<QueryVertex>;

fn clip_vertex(v_idx: u32, p: vec3<f32>, dp: vec3<f32>, n: vec3<f32>, plane: vec3<f32>, eps: f32) {
    let t = plane_truncation_t(p, dp, n, plane, dat.gamma, eps);
    if (t < 1.0) {
        atomicMin(&frac_u32[v_idx], bitcast<u32>(t));
    }
}

fn project_sdf(p_in: vec3<f32>) -> vec3<f32> {
    var prop = p_in;
    prop.y = max(prop.y, dat.floor_y);
    if (dat.sphere_r > 0.0) {
        let rel = prop - dat.sphere_pos.xyz;
        let d = max(length(rel), 1.0e-6);
        if (d < dat.sphere_r) {
            prop = dat.sphere_pos.xyz + rel * (dat.sphere_r / d);
        }
    }
    if (dat.box_pos.w > 0.5) {
        let rel = prop - dat.box_pos.xyz;
        let lp = vec3<f32>(dot(rel, dat.box_rot0.xyz), dot(rel, dat.box_rot1.xyz), dot(rel, dat.box_rot2.xyz));
        let q = abs(lp) - dat.box_half.xyz;
        if (q.x < 0.0 && q.y < 0.0 && q.z < 0.0) {
            let sgn = vec3<f32>(
                select(-1.0, 1.0, lp.x >= 0.0),
                select(-1.0, 1.0, lp.y >= 0.0),
                select(-1.0, 1.0, lp.z >= 0.0)
            );
            var push_l = vec3<f32>(0.0);
            if (q.x >= q.y && q.x >= q.z) { push_l.x = -q.x * sgn.x; }
            else if (q.y >= q.z) { push_l.y = -q.y * sgn.y; }
            else { push_l.z = -q.z * sgn.z; }
            prop += push_l.x * dat.box_rot0.xyz + push_l.y * dat.box_rot1.xyz + push_l.z * dat.box_rot2.xyz;
        }
    }
    let ncap = min(dat.num_capsules, 32u);
    for (var ci: u32 = 0u; ci < ncap; ci++) {
        let cap = cap_set.caps[ci];
        let r = cap.p0_r.w;
        if (r > 0.0) {
            let ab = cap.p1_pad.xyz - cap.p0_r.xyz;
            let ab2 = dot(ab, ab);
            let t = select(0.0, clamp(dot(prop - cap.p0_r.xyz, ab) / ab2, 0.0, 1.0), ab2 > 1.0e-10);
            let q = cap.p0_r.xyz + t * ab;
            let rel = prop - q;
            let d = max(length(rel), 1.0e-6);
            if (d < r) {
                prop = q + rel * (r / d);
            }
        }
    }
    return prop;
}

@compute @workgroup_size(64)
fn dat_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= dat.num_verts) { return; }
    let p = candidate[i];
    let origin = pos_curr[i].xyz;
    let offset = (p.xyz - origin) + update_in[i].xyz;
    let len = length(offset);
    if (len > dat.safe_radius && dat.safe_radius > 0.0) {
        update_in[i] = vec4<f32>(offset * (dat.safe_radius / len) - (p.xyz - origin), update_in[i].w);
    }
    if (p.w < 0.5) {
        let proposed = p.xyz + update_in[i].xyz;
        let projected = project_sdf(proposed);
        if (any(projected != proposed)) {
            update_in[i] = vec4<f32>(projected - p.xyz, update_in[i].w);
        }
    }
    atomicStore(&frac_u32[i], select(bitcast<u32>(1.0), 0u, snapshot[i].blocked != 0u));
}

@compute @workgroup_size(64)
fn dat_vt_truncate(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pair_counts[0]) { return; }
    let pair = vt_pairs[gid.x];
    let v = pair.x;
    let f = faces[pair.y];
    let p = candidate[v].xyz;
    let a = candidate[f.x].xyz;
    let b = candidate[f.y].xyz;
    let c = candidate[f.z].xyz;
    let eps = pair_eps(p, a, b, c);
    var s = certify(Separator(), p - tri_closest_pt(a, b, c, p), p, p, a, b, c);
    if (s.gap < 2.0 * eps) {
        let face = cross(b - a, c - a);
        s = certify(s, face, p, p, a, b, c);
        s = certify(s, segment_delta(p, a, b), p, p, a, b, c);
        s = certify(s, segment_delta(p, b, c), p, p, a, b, c);
        s = certify(s, segment_delta(p, c, a), p, p, a, b, c);
    }
    if (s.gap <= 0.0) { return; }
    let n = s.normal;
    let dv = update_in[v].xyz;
    let da = update_in[f.x].xyz;
    let db = update_in[f.y].xyz;
    let dc = update_in[f.z].xyz;
    let pos = max(-dot(n, dv), 0.0);
    let neg = max(0.0, max(dot(n, da), max(dot(n, db), dot(n, dc))));
    let plane = division_plane(s, pos, neg, eps);
    clip_vertex(v, p, dv, n, plane, eps);
    clip_vertex(f.x, a, da, -n, plane, eps);
    clip_vertex(f.y, b, db, -n, plane, eps);
    clip_vertex(f.z, c, dc, -n, plane, eps);
}
"#;

/// Pass-group module `dat_ee` (6 storage buffers <= 8).
const NEURAL_CLOTH_DAT_EE_BODY_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> dat: DatParams;
@group(0) @binding(1) var<storage, read> pair_counts: array<u32>;
@group(0) @binding(2) var<storage, read> edges: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> ee_pairs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> candidate: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> update_in: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> frac_u32: array<atomic<u32>>;

fn clip_vertex(v_idx: u32, p: vec3<f32>, dp: vec3<f32>, n: vec3<f32>, plane: vec3<f32>, eps: f32) {
    let t = plane_truncation_t(p, dp, n, plane, dat.gamma, eps);
    if (t < 1.0) {
        atomicMin(&frac_u32[v_idx], bitcast<u32>(t));
    }
}

@compute @workgroup_size(64)
fn dat_ee_truncate(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pair_counts[1]) { return; }
    let pair = ee_pairs[gid.x];
    let ea = edges[pair.x];
    let eb = edges[pair.y];
    let a = candidate[ea.x].xyz;
    let b = candidate[ea.y].xyz;
    let c = candidate[eb.x].xyz;
    let d = candidate[eb.y].xyz;
    let st = seg_seg_st(a, b, c, d);
    let axis = mix(a, b, st.x) - mix(c, d, st.y);
    let eps = pair_eps(a, b, c, d);
    var s = certify(Separator(), axis, a, b, c, d, d);
    if (s.gap < 2.0 * eps) {
        s = certify(s, cross(b - a, d - c), a, b, c, d, d);
        s = certify(s, segment_delta(a, c, d), a, b, c, d, d);
        s = certify(s, segment_delta(b, c, d), a, b, c, d, d);
        s = certify(s, segment_delta(c, a, b), a, b, c, d, d);
        s = certify(s, segment_delta(d, a, b), a, b, c, d, d);
    }
    if (s.gap <= 0.0) { return; }
    let n = s.normal;
    let da = update_in[ea.x].xyz;
    let db = update_in[ea.y].xyz;
    let dc = update_in[eb.x].xyz;
    let dd = update_in[eb.y].xyz;
    let pos = max(0.0, max(-dot(n, da), -dot(n, db)));
    let neg = max(0.0, max(dot(n, dc), dot(n, dd)));
    let plane = division_plane(s, pos, neg, eps);
    clip_vertex(ea.x, a, da, n, plane, eps);
    clip_vertex(ea.y, b, db, n, plane, eps);
    clip_vertex(eb.x, c, dc, -n, plane, eps);
    clip_vertex(eb.y, d, dd, -n, plane, eps);
}
"#;

/// Pass-group module `dat_apply` (7 storage buffers <= 8).
const NEURAL_CLOTH_DAT_APPLY_BODY_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> dat: DatParams;
@group(0) @binding(1) var<storage, read_write> candidate: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> update_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> raw_grad: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> last_grad: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> last_update: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> frac_u32: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> snapshot: array<QueryVertex>;

fn motion_budget(offset: vec3<f32>, delta: vec3<f32>) -> f32 {
    let radius = dat.safe_radius;
    let a = dot(delta, delta);
    if (radius <= 0.0 || length(offset + delta) <= radius || a == 0.0) {
        return 1.0;
    }
    let b = dot(offset, delta);
    let c = dot(offset, offset) - radius * radius;
    let disc = sqrt(max(0.0, b * b - a * c));
    var t = (disc - b) / a;
    if (b >= 0.0) { t = -c / max(b + disc, 1.0e-30); }
    return clamp(t, 0.0, 1.0);
}

fn accepted_position(i: u32, p: vec3<f32>) -> vec3<f32> {
    let delta = update_in[i].xyz * bitcast<f32>(atomicLoad(&frac_u32[i]));
    return p + delta * motion_budget(p - snapshot[i].pos, delta);
}

@compute @workgroup_size(64)
fn dat_apply_pred(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= dat.num_verts) { return; }
    let cur = candidate[i];
    candidate[i] = vec4<f32>(accepted_position(i, cur.xyz), cur.w);
}

@compute @workgroup_size(64)
fn dat_apply_and_accept(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= dat.num_verts) { return; }
    let cur = candidate[i];
    let prop = accepted_position(i, cur.xyz);
    candidate[i] = vec4<f32>(prop, cur.w);
    last_grad[i] = raw_grad[i];
    last_update[i] = vec4<f32>(prop - cur.xyz, 0.0);
}
"#;

/// Pass-group module `dat_finish` (4 storage buffers <= 8).
const NEURAL_CLOTH_DAT_FINISH_BODY_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> dat: DatParams;
@group(0) @binding(1) var<storage, read_write> pos_curr: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel_curr: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> candidate: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> log_scale: array<vec4<f32>>;

@compute @workgroup_size(1)
fn dat_commit_scale() {
    log_scale[0] = log_scale[1];
}

@compute @workgroup_size(64)
fn finish_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= dat.num_verts) { return; }
    let prev = pos_curr[i];
    let next = candidate[i];
    let v_new = (next.xyz - prev.xyz) / dat.dt;
    pos_curr[i] = vec4<f32>(next.xyz, prev.w);
    vel_curr[i] = vec4<f32>(v_new, vel_curr[i].w);
}
"#;

/// Pass-group module `dat_rigid` (7 storage buffers <= 8).
const NEURAL_CLOTH_DAT_RIGID_BODY_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> rp: RigidParams;
@group(0) @binding(1) var<storage, read_write> pos_curr: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel_curr: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> candidate: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> update_in: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> bodies: array<RigidBody>;
@group(0) @binding(6) var<storage, read_write> rigid_acc: array<atomic<i32>>;
@group(0) @binding(7) var<storage, read_write> grad_acc: array<atomic<u32>>;

const FORCE_SCALE: f32 = 1024.0;
const GRAD_FIX_LIMIT_R: f32 = 16777216.0;

fn grad_fix_add_r(word: u32, c: f32) {
    if (c == 0.0) { return; }
    let m = abs(c);
    if (!(m < GRAD_FIX_LIMIT_R)) {
        atomicOr(&grad_acc[(word & ~7u) + 3u], 1u);
        return;
    }
    let hm = floor(m);
    let frac_scaled = min(round((m - hm) * 4294967296.0), 4294967295.0);
    var lo = u32(frac_scaled);
    var hi = u32(hm);
    if (c < 0.0) {
        hi = ~hi + select(0u, 1u, lo == 0u);
        lo = 0u - lo;
    }
    let old = atomicAdd(&grad_acc[word], lo);
    let dh = hi + select(0u, 1u, old > ~lo);
    if (dh != 0u) { atomicAdd(&grad_acc[word + 4u], dh); }
}

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn quat_inv_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qc = vec4<f32>(-q.xyz, q.w);
    return quat_rot(qc, v);
}

fn eval_rigid_sdf(b: RigidBody, p: vec3<f32>) -> vec4<f32> {
    let rel = p - b.pos_invm.xyz;
    if (b.half_kind.w < 1.5) {
        let d = max(length(rel), 1.0e-6);
        return vec4<f32>(rel / d, d - b.vel_rad.w);
    }
    let lp = quat_inv_rot(b.quat, rel);
    let q = abs(lp) - b.half_kind.xyz;
    let sgn = vec3<f32>(
        select(-1.0, 1.0, lp.x >= 0.0),
        select(-1.0, 1.0, lp.y >= 0.0),
        select(-1.0, 1.0, lp.z >= 0.0)
    );
    let out_v = max(q, vec3<f32>(0.0));
    let out_d = length(out_v);
    var dist: f32;
    var ln: vec3<f32>;
    if (out_d > 1.0e-7) {
        dist = out_d;
        ln = sgn * (out_v / out_d);
    } else {
        if (q.x >= q.y && q.x >= q.z) { dist = q.x; ln = vec3<f32>(sgn.x, 0.0, 0.0); }
        else if (q.y >= q.z) { dist = q.y; ln = vec3<f32>(0.0, sgn.y, 0.0); }
        else { dist = q.z; ln = vec3<f32>(0.0, 0.0, sgn.z); }
    }
    return vec4<f32>(normalize(quat_rot(b.quat, ln)), dist);
}

@compute @workgroup_size(16)
fn rigid_clear_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < rp.num_bodies * 8u) {
        atomicStore(&rigid_acc[i], 0);
    }
}

@compute @workgroup_size(64)
fn rigid_contact_couple(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= rp.num_verts || rp.num_bodies == 0u) { return; }
    let x = candidate[i].xyz;
    let xp = pos_curr[i].xyz;
    let eps = max(0.01 * rp.dt, 1.0e-6);

    for (var bi: u32 = 0u; bi < rp.num_bodies; bi++) {
        let b = bodies[bi];
        if (b.half_kind.w < 0.5) { continue; }
        let sdf = eval_rigid_sdf(b, x);
        let pen = max(rp.contact_r - sdf.w, 0.0);
        if (pen <= 0.0) { continue; }

        let n = sdf.xyz;
        let r_arm = x - b.pos_invm.xyz;
        let surf_v = b.vel_rad.xyz + cross(b.omega_invi.xyz, r_arm);
        let rel_u = (x - xp) - rp.dt * surf_v;

        let load = 3.0 * rp.sdf_k * pen * pen;
        var g_col = -load * n;
        let u_t = rel_u - dot(rel_u, n) * n;
        let s = length(u_t);
        if (s > 1.0e-8 && rp.friction > 0.0) {
            let dpsi = select(1.0, (2.0 * s) / eps - (s * s) / (eps * eps), s < eps);
            g_col += (rp.friction * load * dpsi / s) * u_t;
        }

        let base = i * 8u;
        grad_fix_add_r(base + 0u, g_col.x);
        grad_fix_add_r(base + 1u, g_col.y);
        grad_fix_add_r(base + 2u, g_col.z);

        if (b.pos_invm.w > 0.0) {
            let f_rb = clamp(g_col * rp.impulse_gain, vec3<f32>(-400.0), vec3<f32>(400.0));
            let tau_rb = clamp(cross(r_arm, f_rb), vec3<f32>(-200.0), vec3<f32>(200.0));
            let ab = bi * 8u;
            atomicAdd(&rigid_acc[ab + 0u], i32(round(f_rb.x * FORCE_SCALE)));
            atomicAdd(&rigid_acc[ab + 1u], i32(round(f_rb.y * FORCE_SCALE)));
            atomicAdd(&rigid_acc[ab + 2u], i32(round(f_rb.z * FORCE_SCALE)));
            atomicAdd(&rigid_acc[ab + 3u], i32(round(tau_rb.x * FORCE_SCALE)));
            atomicAdd(&rigid_acc[ab + 4u], i32(round(tau_rb.y * FORCE_SCALE)));
            atomicAdd(&rigid_acc[ab + 5u], i32(round(tau_rb.z * FORCE_SCALE)));
        }
    }
}

@compute @workgroup_size(64)
fn rigid_project_sdf(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= rp.num_verts || rp.num_bodies == 0u) { return; }
    if (vel_curr[i].w > 0.5) { return; }
    var p = candidate[i].xyz + update_in[i].xyz;
    for (var bi: u32 = 0u; bi < rp.num_bodies; bi++) {
        let b = bodies[bi];
        if (b.half_kind.w < 0.5) { continue; }
        let sdf = eval_rigid_sdf(b, p);
        if (sdf.w < 0.0) {
            p -= sdf.w * sdf.xyz;
        }
    }
    update_in[i] = vec4<f32>(p - candidate[i].xyz, update_in[i].w);
}

@compute @workgroup_size(16)
fn rigid_integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bi = gid.x;
    if (bi >= rp.num_bodies) { return; }
    var b = bodies[bi];
    if (b.half_kind.w < 0.5 || b.pos_invm.w <= 0.0) { return; }

    let ab = bi * 8u;
    let inv_s = 1.0 / FORCE_SCALE;
    let f_ext = vec3<f32>(
        f32(atomicLoad(&rigid_acc[ab + 0u])) * inv_s,
        f32(atomicLoad(&rigid_acc[ab + 1u])) * inv_s,
        f32(atomicLoad(&rigid_acc[ab + 2u])) * inv_s
    );
    let tau_ext = vec3<f32>(
        f32(atomicLoad(&rigid_acc[ab + 3u])) * inv_s,
        f32(atomicLoad(&rigid_acc[ab + 4u])) * inv_s,
        f32(atomicLoad(&rigid_acc[ab + 5u])) * inv_s
    );

    let damp_l = exp(-rp.lin_damp * rp.dt);
    let damp_a = exp(-rp.ang_damp * rp.dt);
    var v = b.vel_rad.xyz * damp_l + rp.dt * (f_ext * b.pos_invm.w + vec3<f32>(0.0, -rp.gravity, 0.0));
    var w = b.omega_invi.xyz * damp_a + rp.dt * (tau_ext * b.omega_invi.w);
    v = clamp(v, vec3<f32>(-8.0), vec3<f32>(8.0));
    w = clamp(w, vec3<f32>(-10.0), vec3<f32>(10.0));

    var pos = b.pos_invm.xyz + rp.dt * v;
    let min_y = select(b.vel_rad.w, length(b.half_kind.xyz) * 0.65, b.half_kind.w >= 1.5);
    if (pos.y < rp.floor_y + min_y) {
        pos.y = rp.floor_y + min_y;
        if (v.y < 0.0) { v.y = -v.y * rp.restitution; }
        v.x *= 0.92; v.z *= 0.92;
        w *= 0.94;
    }

    let q = b.quat;
    let dq = 0.5 * rp.dt * vec4<f32>(
         w.x * q.w + w.y * q.z - w.z * q.y,
        -w.x * q.z + w.y * q.w + w.z * q.x,
         w.x * q.y - w.y * q.x + w.z * q.w,
        -w.x * q.x - w.y * q.y - w.z * q.z
    );
    b.quat = normalize(q + dq);
    b.pos_invm = vec4<f32>(pos, b.pos_invm.w);
    b.vel_rad = vec4<f32>(v, b.vel_rad.w);
    b.omega_invi = vec4<f32>(w, b.omega_invi.w);
    bodies[bi] = b;
}
"#;

/// Backward-compatible public WGSL constant referencing the shared Planar-DAT/rigid header.
///
/// All 11 Planar-DAT/rigid compute entry points are partitioned into 5 compact pass-group
/// modules via [`neural_cloth_pass_wgsl_modules`] (`<= 8` storage buffers per shader stage).
pub const NEURAL_CLOTH_PLANAR_DAT_WGSL: &str = NEURAL_CLOTH_PLANAR_DAT_COMMON_WGSL;

/// Returns all 24 Neural Cloth compute WGSL modules `(label, wgsl_source, entry_points)`.
///
/// Every module declares at most [`NEURAL_CLOTH_MAX_STORAGE_BUFFERS_PER_STAGE`] (`8`) storage
/// buffers and at most `1` storage texture so every pipeline validates and executes under strict
/// WebGPU `wgpu::Limits::default()` (`max_storage_buffers_per_shader_stage == 8`, `Features::empty()`).
#[must_use]
pub fn neural_cloth_pass_wgsl_modules() -> Vec<(&'static str, String, &'static [&'static str])> {
    vec![
        (
            "neural_cloth_grad_prepare_step",
            format!("{NEURAL_CLOTH_GRAD_COMMON_WGSL}\n{NEURAL_CLOTH_GRAD_PREPARE_STEP_BODY_WGSL}"),
            &["prepare_step"],
        ),
        (
            "neural_cloth_grad_vertex_resolve",
            format!("{NEURAL_CLOTH_GRAD_COMMON_WGSL}\n{NEURAL_CLOTH_GRAD_VERTEX_RESOLVE_BODY_WGSL}"),
            &["vertex_grad_sdf", "grad_resolve"],
        ),
        (
            "neural_cloth_grad_elastic",
            format!("{NEURAL_CLOTH_GRAD_COMMON_WGSL}\n{NEURAL_CLOTH_GRAD_ELASTIC_BODY_WGSL}"),
            &["cloth_elastic_grad"],
        ),
        (
            "neural_cloth_grad_bp_clear_extent",
            format!("{NEURAL_CLOTH_GRAD_COMMON_WGSL}\n{NEURAL_CLOTH_GRAD_BP_CLEAR_EXTENT_BODY_WGSL}"),
            &["bp_clear_vt", "bp_clear_ee", "bp_extent_faces", "bp_extent_edges"],
        ),
        (
            "neural_cloth_grad_bp_count_scatter",
            format!("{NEURAL_CLOTH_GRAD_COMMON_WGSL}\n{NEURAL_CLOTH_GRAD_BP_COUNT_SCATTER_BODY_WGSL}"),
            &["bp_count_faces", "bp_count_edges", "bp_scatter_faces", "bp_scatter_edges"],
        ),
        (
            "neural_cloth_grad_bp_query_vt",
            format!("{NEURAL_CLOTH_GRAD_COMMON_WGSL}\n{NEURAL_CLOTH_GRAD_BP_QUERY_VT_BODY_WGSL}"),
            &["bp_query_vt", "bp_rebuild_vt"],
        ),
        (
            "neural_cloth_grad_bp_query_ee",
            format!("{NEURAL_CLOTH_GRAD_COMMON_WGSL}\n{NEURAL_CLOTH_GRAD_BP_QUERY_EE_BODY_WGSL}"),
            &["bp_query_ee", "bp_rebuild_ee"],
        ),
        (
            "neural_cloth_grad_contact",
            format!("{NEURAL_CLOTH_GRAD_COMMON_WGSL}\n{NEURAL_CLOTH_GRAD_CONTACT_BODY_WGSL}"),
            &["cloth_vt_contact_grad", "cloth_ee_contact_grad"],
        ),
        (
            "neural_cloth_vcycle_reduce",
            format!("{NEURAL_CLOTH_VCYCLE_COMMON_WGSL}\n{NEURAL_CLOTH_VCYCLE_REDUCE_BODY_WGSL}"),
            &["nedo_reduce"],
        ),
        (
            "neural_cloth_vcycle_encode",
            format!("{NEURAL_CLOTH_VCYCLE_COMMON_WGSL}\n{NEURAL_CLOTH_VCYCLE_ENCODE_BODY_WGSL}"),
            &["nedo_encode"],
        ),
        (
            "neural_cloth_vcycle_coarse_xfer",
            format!("{NEURAL_CLOTH_VCYCLE_COMMON_WGSL}\n{NEURAL_CLOTH_VCYCLE_COARSE_XFER_BODY_WGSL}"),
            &["nedo_restrict", "nedo_prolong"],
        ),
        (
            "neural_cloth_vcycle_coarse_solve",
            format!("{NEURAL_CLOTH_VCYCLE_COMMON_WGSL}\n{NEURAL_CLOTH_VCYCLE_COARSE_SOLVE_BODY_WGSL}"),
            &["nedo_coarse1", "nedo_coarse2"],
        ),
        (
            "neural_cloth_vcycle_super_xfer",
            format!("{NEURAL_CLOTH_VCYCLE_COMMON_WGSL}\n{NEURAL_CLOTH_VCYCLE_SUPER_XFER_BODY_WGSL}"),
            &["super_clear", "super_restrict", "super_prolong"],
        ),
        (
            "neural_cloth_vcycle_super_hops",
            format!("{NEURAL_CLOTH_VCYCLE_COMMON_WGSL}\n{NEURAL_CLOTH_VCYCLE_SUPER_HOPS_BODY_WGSL}"),
            &["super_hop1", "super_hop2"],
        ),
        (
            "neural_cloth_vcycle_update",
            format!("{NEURAL_CLOTH_VCYCLE_COMMON_WGSL}\n{NEURAL_CLOTH_VCYCLE_UPDATE_BODY_WGSL}"),
            &["nedo_update"],
        ),
        (
            "neural_cloth_vcycle_finish",
            format!("{NEURAL_CLOTH_VCYCLE_COMMON_WGSL}\n{NEURAL_CLOTH_VCYCLE_FINISH_BODY_WGSL}"),
            &["nedo_finish"],
        ),
        (
            "neural_cloth_dat_init_vt",
            format!("{NEURAL_CLOTH_PLANAR_DAT_COMMON_WGSL}\n{NEURAL_CLOTH_DAT_INIT_VT_BODY_WGSL}"),
            &["dat_init", "dat_vt_truncate"],
        ),
        (
            "neural_cloth_dat_ee",
            format!("{NEURAL_CLOTH_PLANAR_DAT_COMMON_WGSL}\n{NEURAL_CLOTH_DAT_EE_BODY_WGSL}"),
            &["dat_ee_truncate"],
        ),
        (
            "neural_cloth_dat_apply",
            format!("{NEURAL_CLOTH_PLANAR_DAT_COMMON_WGSL}\n{NEURAL_CLOTH_DAT_APPLY_BODY_WGSL}"),
            &["dat_apply_pred", "dat_apply_and_accept"],
        ),
        (
            "neural_cloth_dat_finish",
            format!("{NEURAL_CLOTH_PLANAR_DAT_COMMON_WGSL}\n{NEURAL_CLOTH_DAT_FINISH_BODY_WGSL}"),
            &["dat_commit_scale", "finish_step"],
        ),
        (
            "neural_cloth_dat_rigid",
            format!("{NEURAL_CLOTH_PLANAR_DAT_COMMON_WGSL}\n{NEURAL_CLOTH_DAT_RIGID_BODY_WGSL}"),
            &["rigid_clear_forces", "rigid_contact_couple", "rigid_project_sdf", "rigid_integrate"],
        ),
        ("neural_cloth_bp_support", NEURAL_CLOTH_BP_SUPPORT_WGSL.to_string(), &["scan_blocks", "scan_add", "bp_check", "build_indirect"]),
        ("gpu_mesh_to_sdf", GPU_MESH_TO_SDF_WGSL.to_string(), &["bake_mesh_sdf"]),
        ("gpu_cage_upsample", GPU_CAGE_UPSAMPLE_WGSL.to_string(), &["upsample_render_mesh", "upsample_gaussian_splats"]),
    ]
}

/// WGSL shader 4: GPU Mesh-to-3D-Voxel-SDF Baker (`64^3 rgba16float` 3D texture) using exact
/// Ericson `closest_pt_tri` + generalized solid-angle winding number `tri_solid_angle`.
pub const GPU_MESH_TO_SDF_WGSL: &str = r#"
struct BakeParams {
    bmin: vec4<f32>,
    voxel_sz: vec4<f32>,
    res: u32,
    num_tris: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> bp: BakeParams;
@group(0) @binding(1) var<storage, read> tri_verts: array<vec4<f32>>;
@group(0) @binding(2) var sdf_out: texture_storage_3d<rgba16float, write>;

fn closest_pt_tri(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { return a; }

    let bp_v = p - b;
    let d3 = dot(ab, bp_v);
    let d4 = dot(ac, bp_v);
    if (d3 >= 0.0 && d4 <= d3) { return b; }

    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        let v = d1 / max(d1 - d3, 1.0e-12);
        return a + v * ab;
    }

    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { return c; }

    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        let w = d2 / max(d2 - d6, 1.0e-12);
        return a + w * ac;
    }

    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        let w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1.0e-12);
        return b + w * (c - b);
    }

    let denom = 1.0 / max(va + vb + vc, 1.0e-12);
    let v = vb * denom;
    let w = vc * denom;
    return a + ab * v + ac * w;
}

fn tri_solid_angle(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 {
    let va = a - p;
    let vb = b - p;
    let vc = c - p;
    let la = length(va);
    let lb = length(vb);
    let lc = length(vc);
    if (la < 1.0e-7 || lb < 1.0e-7 || lc < 1.0e-7) { return 0.0; }
    let num = dot(va, cross(vb, vc));
    let den = la * lb * lc + dot(va, vb) * lc + dot(vb, vc) * la + dot(vc, va) * lb;
    if (abs(num) < 1.0e-12 && abs(den) < 1.0e-12) { return 0.0; }
    return 2.0 * atan2(num, den);
}

@compute @workgroup_size(4, 4, 4)
fn bake_mesh_sdf(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= bp.res || gid.y >= bp.res || gid.z >= bp.res) { return; }

    let p = bp.bmin.xyz + (vec3<f32>(gid) + vec3<f32>(0.5)) * bp.voxel_sz.xyz;
    var best_d2: f32 = 1.0e20;
    var best_q = vec3<f32>(0.0);
    var best_fn = vec3<f32>(0.0, 1.0, 0.0);
    var solid_sum: f32 = 0.0;

    for (var ti: u32 = 0u; ti < bp.num_tris; ti++) {
        let base = ti * 3u;
        let a = tri_verts[base + 0u].xyz;
        let b = tri_verts[base + 1u].xyz;
        let c = tri_verts[base + 2u].xyz;
        let q = closest_pt_tri(p, a, b, c);
        let diff = p - q;
        let d2 = dot(diff, diff);
        if (d2 < best_d2) {
            best_d2 = d2;
            best_q = q;
            let cr = cross(b - a, c - a);
            let cl = length(cr);
            if (cl > 1.0e-10) { best_fn = cr / cl; }
        }
        solid_sum += tri_solid_angle(p, a, b, c);
    }

    let winding = abs(solid_sum) * (1.0 / 12.566370614);
    let inside = winding > 0.5;
    let dist = sqrt(max(best_d2, 0.0));
    let signed_d = select(dist, -dist, inside);

    var n = best_fn;
    if (dist > 1.0e-5) {
        let dir = (p - best_q) / dist;
        n = select(dir, -dir, inside);
    }
    textureStore(sdf_out, vec3<i32>(gid), vec4<f32>(n, signed_d));
}
"#;

/// WGSL shader 5: Coarse-to-Fine Local-Frame Barycentric Cage Upsampler (high-res render mesh &
/// 3DGS splats).
pub const GPU_CAGE_UPSAMPLE_WGSL: &str = r#"
struct UpsampleParams {
    num_fine_verts: u32,
    num_splats: u32,
    _pad0: u32,
    _pad1: u32,
};

struct CageBinding {
    idx: vec4<u32>,
    w: vec4<f32>,
    offset: vec4<f32>,
};

@group(0) @binding(0) var<uniform> up: UpsampleParams;
@group(0) @binding(1) var<storage, read> coarse_pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bindings: array<CageBinding>;
@group(0) @binding(3) var<storage, read_write> fine_pos: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> fine_normal: array<vec4<f32>>;

@compute @workgroup_size(64)
fn upsample_render_mesh(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= up.num_fine_verts) { return; }

    let b = bindings[i];
    let p0 = coarse_pos[b.idx.x].xyz;
    let p1 = coarse_pos[b.idx.y].xyz;
    let p2 = coarse_pos[b.idx.z].xyz;
    let p3 = coarse_pos[b.idx.w].xyz;

    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let e1_len = length(e1);
    let t1 = select(vec3<f32>(1.0, 0.0, 0.0), e1 / e1_len, e1_len > 1.0e-7);
    let cr = cross(e1, e2);
    let cr_len = length(cr);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), cr / cr_len, cr_len > 1.0e-7);
    let t2 = normalize(cross(n, t1));

    let base_p = b.w.x * p0 + b.w.y * p1 + b.w.z * p2 + b.w.w * p3;
    let displaced = base_p + b.offset.x * t1 + b.offset.y * t2 + b.offset.z * n;

    fine_pos[i] = vec4<f32>(displaced, 1.0);
    fine_normal[i] = vec4<f32>(n, 0.0);
}

@compute @workgroup_size(64)
fn upsample_gaussian_splats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= up.num_splats) { return; }

    let b = bindings[i];
    let p0 = coarse_pos[b.idx.x].xyz;
    let p1 = coarse_pos[b.idx.y].xyz;
    let p2 = coarse_pos[b.idx.z].xyz;
    let p3 = coarse_pos[b.idx.w].xyz;

    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let e1_len = length(e1);
    let t1 = select(vec3<f32>(1.0, 0.0, 0.0), e1 / e1_len, e1_len > 1.0e-7);
    let cr = cross(e1, e2);
    let cr_len = length(cr);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), cr / cr_len, cr_len > 1.0e-7);
    let t2 = normalize(cross(n, t1));

    let base_p = b.w.x * p0 + b.w.y * p1 + b.w.z * p2 + b.w.w * p3;
    let displaced = base_p + b.offset.x * t1 + b.offset.y * t2 + b.offset.z * n;

    fine_pos[i] = vec4<f32>(displaced, 1.0);
    fine_normal[i] = vec4<f32>(n, b.offset.w);
}
"#;

/// Pack `f32` weights into IEEE-754 `f16` pairs (`low16 = even`, `high16 = odd`) matching WGSL
/// `unpack2x16float`. For `13,384` weights, returns `6,692` `u32` words (`26,768` bytes).
#[must_use]
pub fn pack_f16_weights_u32(weights: &[f32]) -> Vec<u32> {
    let words = weights.len().div_ceil(2);
    let mut out = Vec::with_capacity(words);
    for pair in weights.chunks(2) {
        let lo = u32::from(f32_to_f16_bits(pair[0]));
        let hi = u32::from(f32_to_f16_bits(*pair.get(1).unwrap_or(&0.0)));
        out.push(lo | (hi << 16));
    }
    out
}

/// Unpack IEEE-754 `f16` pairs stored as `u32` words back into `f32` values.
#[must_use]
pub fn unpack_f16_weights_u32(packed: &[u32], count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    for &word in packed {
        if out.len() < count {
            out.push(f16_bits_to_f32((word & 0xFFFF) as u16));
        }
        if out.len() < count {
            out.push(f16_bits_to_f32((word >> 16) as u16));
        }
    }
    out
}

/// Packed Tiny-NeDO v3 3-level V-cycle weights (`13,384` scalars -> `26,768` bytes FP16).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralClothWeights {
    pub values: Vec<f32>,
}

impl Default for NeuralClothWeights {
    fn default() -> Self {
        Self::default_descent()
    }
}

impl NeuralClothWeights {
    /// Construct an analytic 3-level multigrid preconditioned gradient-descent weight set.
    ///
    /// Uses the exact `silu(x) - silu(-x) = x` identity and anti-symmetric channel pairs
    /// `(0..3, 3..6)` so every `LayerNorm` preserves zero mean with zero cross-axis leakage,
    /// while L1 (`wc1/wc2`) and L2 (`ws1/ws2`) V-cycle smoothing propagates forces globally.
    #[must_use]
    pub fn default_descent() -> Self {
        const W: usize = 32;
        const OFF_W1: usize = 0;
        const OFF_W2: usize = 416;
        const OFF_GAMMA1: usize = 1472;
        const OFF_PROJ_W: usize = 1536;
        const OFF_D1_W: usize = 6784;
        const OFF_D2_W: usize = 7840;
        const OFF_S2_B: usize = 9156;
        const OFF_WC1_W: usize = 9160;
        const OFF_WC2_W: usize = 10216;
        const OFF_WS1_W: usize = 11272;
        const OFF_WS2_W: usize = 12328;

        let mut w = vec![0.0_f32; TINY_NEDO_V3_WEIGHT_COUNT];

        // Encoder stage 1: extract (+f0..2, -f0..2) via silu(x) - silu(-x) = x.
        for c in 0..3 {
            w[OFF_W1 + c * W + c] = 1.0;
            w[OFF_W1 + c * W + (c + 3)] = -1.0;
            w[OFF_W2 + c * W + c] = 1.0;
            w[OFF_W2 + (c + 3) * W + c] = -1.0;
            w[OFF_W2 + c * W + (c + 3)] = -1.0;
            w[OFF_W2 + (c + 3) * W + (c + 3)] = 1.0;
        }
        for c in 0..W {
            w[OFF_GAMMA1 + c] = 1.0;
        }

        // 1-ring fine message passing residual.
        for c in 0..6 {
            w[OFF_PROJ_W + c * W + c] = 0.25;
        }

        // L1 Coarse V-cycle (silu(+x) - silu(-x) = x).
        for c in 0..3 {
            w[OFF_WC1_W + c * W + c] = 1.0;
            w[OFF_WC1_W + (c + 3) * W + (c + 3)] = 1.0;
            w[OFF_WC2_W + c * W + c] = 0.15;
            w[OFF_WC2_W + (c + 3) * W + c] = -0.15;
            w[OFF_WC2_W + c * W + (c + 3)] = -0.15;
            w[OFF_WC2_W + (c + 3) * W + (c + 3)] = 0.15;
        }

        // L2 Super-cluster V-cycle.
        for c in 0..3 {
            w[OFF_WS1_W + c * W + c] = 1.0;
            w[OFF_WS1_W + (c + 3) * W + (c + 3)] = 1.0;
            w[OFF_WS2_W + c * W + c] = 0.10;
            w[OFF_WS2_W + (c + 3) * W + c] = -0.10;
            w[OFF_WS2_W + c * W + (c + 3)] = -0.10;
            w[OFF_WS2_W + (c + 3) * W + (c + 3)] = 0.10;
        }

        // Decoder head: dir = tanh(-gain * r_ln).
        let gain = 2.0_f32;
        for c in 0..3 {
            w[OFF_D1_W + c * W + c] = 1.0;
            w[OFF_D1_W + (c + 3) * W + (c + 3)] = 1.0;
            w[OFF_D2_W + c * 4 + c] = -gain;
            w[OFF_D2_W + (c + 3) * 4 + c] = gain;
        }

        // Scale controller: 2 * tanh(z * 0.5) - 1 = 0 => keeps step scale steady.
        let z_neutral = 1.098_612_3_f32;
        w[OFF_S2_B] = z_neutral;
        w[OFF_S2_B + 1] = z_neutral;
        w[OFF_S2_B + 2] = z_neutral;

        Self { values: w }
    }

    /// Construct from `13,384` `f32` weights.
    pub fn from_f32_slice(slice: &[f32]) -> Result<Self, RenderHardwareError> {
        if slice.len() != TINY_NEDO_V3_WEIGHT_COUNT {
            return Err(RenderHardwareError::Execution(format!(
                "Expected {TINY_NEDO_V3_WEIGHT_COUNT} Tiny-NeDO v3 weights, got {}",
                slice.len()
            )));
        }
        Ok(Self {
            values: slice.to_vec(),
        })
    }

    /// Construct from `26,768` little-endian FP16 bytes (`tiny_nedo_v3_w32.f16.bin`).
    pub fn from_f16_bytes(bytes: &[u8]) -> Result<Self, RenderHardwareError> {
        if bytes.len() != TINY_NEDO_V3_F16_BYTES {
            return Err(RenderHardwareError::Execution(format!(
                "Expected {TINY_NEDO_V3_F16_BYTES} bytes of FP16 Tiny-NeDO v3 weights, got {}",
                bytes.len()
            )));
        }
        let mut values = Vec::with_capacity(TINY_NEDO_V3_WEIGHT_COUNT);
        for ch in bytes.chunks_exact(2) {
            values.push(f16_bits_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
        }
        Ok(Self { values })
    }

    /// Pack into `6,692` `u32` words (`26,768` bytes) for GPU `unpack2x16float`.
    #[must_use]
    pub fn to_packed_f16_u32(&self) -> Vec<u32> {
        pack_f16_weights_u32(&self.values)
    }

    /// Loads the embedded pre-trained Tiny-NeDO v3 3-level V-cycle FP16 weight table
    /// (`26,768` bytes / `13,384` scalar parameters).
    #[must_use]
    pub fn trained_v3() -> Self {
        const EMBEDDED_F16: &[u8] =
            include_bytes!("../../foreplay-physics/assets/tiny_nedo_v3_w32.f16.bin");
        Self::from_f16_bytes(EMBEDDED_F16)
            .expect("embedded tiny_nedo_v3_w32.f16.bin is valid 26,768-byte FP16 table")
    }
}

/// CPU-built 3-level multigrid cloth topology (CSR fine adjacency, L1 clusters, L2 super-clusters,
/// local tangent `Dm^-1`, dihedral hinges, and unique surface edges).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralClothMeshTopology {
    pub num_verts: u32,
    pub num_faces: u32,
    pub num_hinges: u32,
    pub num_edges: u32,
    pub positions: Vec<[f32; 4]>,
    pub rest_pos: Vec<[f32; 4]>,
    pub pinned: Vec<f32>,
    pub faces: Vec<[u32; 4]>,
    pub face_dm_inv: Vec<[f32; 4]>,
    pub face_area: Vec<f32>,
    pub hinges: Vec<[u32; 4]>,
    pub hinge_weight: Vec<f32>,
    pub edges: Vec<[u32; 2]>,
    pub csr_row_ptr: Vec<u32>,
    pub csr_neighbors: Vec<u32>,
    pub num_clusters: u32,
    pub cluster_id: Vec<u32>,
    pub cluster_inv_size: Vec<f32>,
    pub coarse_row_ptr: Vec<u32>,
    pub coarse_neighbors: Vec<u32>,
    pub num_supers: u32,
    pub super_id: Vec<u32>,
    pub super_inv_size: Vec<f32>,
    pub super_row_ptr: Vec<u32>,
    pub super_neighbors: Vec<u32>,
    pub rest_excl_r2: f32,
    pub avg_edge: f32,
}

struct CoarseGraph {
    num_clusters: u32,
    cluster_id: Vec<u32>,
    cluster_inv_size: Vec<f32>,
    row_ptr: Vec<u32>,
    neighbors: Vec<u32>,
}

fn build_coarse_graph(
    num_nodes: usize,
    csr_row_ptr: &[u32],
    csr_neighbors: &[u32],
    target_size: usize,
) -> CoarseGraph {
    let target_size = target_size.max(2);
    let mut cluster_id = vec![u32::MAX; num_nodes];
    let mut cluster_sizes = Vec::<u32>::new();
    let mut queue = Vec::<usize>::with_capacity(target_size);

    for seed in 0..num_nodes {
        if cluster_id[seed] != u32::MAX {
            continue;
        }
        let cid = cluster_sizes.len() as u32;
        cluster_id[seed] = cid;
        queue.clear();
        queue.push(seed);
        let mut qh = 0usize;
        let mut sz = 1usize;

        while qh < queue.len() && sz < target_size {
            let u = queue[qh];
            qh += 1;
            let s = csr_row_ptr[u] as usize;
            let e = csr_row_ptr[u + 1] as usize;
            for &nb_u32 in &csr_neighbors[s..e] {
                if sz >= target_size {
                    break;
                }
                let nb = nb_u32 as usize;
                if cluster_id[nb] == u32::MAX {
                    cluster_id[nb] = cid;
                    queue.push(nb);
                    sz += 1;
                }
            }
        }
        cluster_sizes.push(sz as u32);
    }

    let c_count = cluster_sizes.len().max(1);
    let cluster_inv_size: Vec<f32> = cluster_sizes
        .iter()
        .map(|&s| 1.0 / (s.max(1) as f32))
        .collect();

    let mut sets: Vec<BTreeSet<u32>> = (0..c_count).map(|c| BTreeSet::from([c as u32])).collect();
    for u in 0..num_nodes {
        let cu = cluster_id[u];
        let s = csr_row_ptr[u] as usize;
        let e = csr_row_ptr[u + 1] as usize;
        for &nb_u32 in &csr_neighbors[s..e] {
            let cv = cluster_id[nb_u32 as usize];
            sets[cu as usize].insert(cv);
            sets[cv as usize].insert(cu);
        }
    }

    let mut row_ptr = Vec::with_capacity(c_count + 1);
    let mut neighbors = Vec::new();
    for set in &sets {
        row_ptr.push(neighbors.len() as u32);
        neighbors.extend(set.iter().copied());
    }
    row_ptr.push(neighbors.len() as u32);

    CoarseGraph {
        num_clusters: c_count as u32,
        cluster_id,
        cluster_inv_size,
        row_ptr,
        neighbors,
    }
}

impl NeuralClothMeshTopology {
    /// Convert any indexed triangle mesh into a 3-level multigrid cloth topology.
    #[must_use]
    pub fn from_indexed_mesh(
        raw_positions: &[Vec3],
        indices: &[u32],
        pin_mask: &[bool],
        density: f32,
        kb: f32,
        cluster_size: usize,
    ) -> Self {
        let n = raw_positions.len();
        let f_count = indices.len() / 3;

        let mut positions = Vec::with_capacity(n);
        let mut rest_pos = Vec::with_capacity(n);
        let mut pinned = Vec::with_capacity(n);
        let mut mass_acc = vec![0.0_f32; n];

        for (i, &p) in raw_positions.iter().enumerate() {
            positions.push([p.x, p.y, p.z, 1.0]);
            rest_pos.push([p.x, p.y, p.z, 0.0]);
            pinned.push(if pin_mask.get(i).copied().unwrap_or(false) {
                1.0
            } else {
                0.0
            });
        }

        let mut faces = Vec::with_capacity(f_count);
        let mut face_dm_inv = Vec::with_capacity(f_count);
        let mut face_area = Vec::with_capacity(f_count);
        let mut adj_sets: Vec<BTreeSet<u32>> = (0..n).map(|i| BTreeSet::from([i as u32])).collect();

        #[derive(Clone, Copy)]
        struct EdgeInc {
            opp: u32,
            area: f32,
        }
        let mut edge_map: HashMap<(u32, u32), Vec<EdgeInc>> = HashMap::new();
        let mut edge_order = Vec::<(u32, u32)>::new();
        let mut edge_len_sum = 0.0_f32;
        let mut edge_len_count = 0_usize;

        for tri in indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0], tri[1], tri[2]);
            faces.push([i0, i1, i2, 0]);

            let p0 = raw_positions[i0 as usize];
            let p1 = raw_positions[i1 as usize];
            let p2 = raw_positions[i2 as usize];
            let a = p1 - p0;
            let b = p2 - p0;

            let l1 = a.length();
            let inv_l1 = if l1 > 1.0e-9 { 1.0 / l1 } else { 0.0 };
            let u1 = a * inv_l1;
            let proj = b.dot(u1);
            let h = (b - u1 * proj).length();
            let area = 0.5 * l1 * h;
            face_area.push(area);

            if l1 > 1.0e-8 && h > 1.0e-8 {
                face_dm_inv.push([1.0 / l1, 0.0, -proj / (l1 * h), 1.0 / h]);
            } else {
                face_dm_inv.push([0.0; 4]);
            }

            let tri_mass = (density * area) / 3.0;
            mass_acc[i0 as usize] += tri_mass;
            mass_acc[i1 as usize] += tri_mass;
            mass_acc[i2 as usize] += tri_mass;

            for (u, v, opp) in [(i0, i1, i2), (i1, i2, i0), (i2, i0, i1)] {
                adj_sets[u as usize].insert(v);
                adj_sets[v as usize].insert(u);
                let key = if u < v { (u, v) } else { (v, u) };
                let list = edge_map.entry(key).or_insert_with(|| {
                    edge_order.push(key);
                    let len =
                        (raw_positions[key.1 as usize] - raw_positions[key.0 as usize]).length();
                    edge_len_sum += len;
                    edge_len_count += 1;
                    Vec::with_capacity(2)
                });
                list.push(EdgeInc { opp, area });
            }
        }

        let avg_mass = (mass_acc.iter().sum::<f32>() / (n.max(1) as f32)).max(1.0e-4);
        for (i, pos) in positions.iter_mut().enumerate() {
            pos[3] = mass_acc[i].max(avg_mass * 0.2);
        }

        let mut edges = Vec::with_capacity(edge_order.len());
        let mut hinges = Vec::new();
        let mut hinge_weight = Vec::new();
        for &(lo, hi) in &edge_order {
            edges.push([lo, hi]);
            if let Some(list) = edge_map.get(&(lo, hi))
                && list.len() == 2
            {
                let elen2 =
                    (raw_positions[hi as usize] - raw_positions[lo as usize]).length_squared();
                let w = kb * (3.0 * elen2) / (list[0].area + list[1].area).max(1.0e-8);
                hinges.push([list[0].opp, list[1].opp, lo, hi]);
                hinge_weight.push(w);
            }
        }

        let mut csr_row_ptr = Vec::with_capacity(n + 1);
        let mut csr_neighbors = Vec::new();
        for set in &adj_sets {
            csr_row_ptr.push(csr_neighbors.len() as u32);
            csr_neighbors.extend(set.iter().copied());
        }
        csr_row_ptr.push(csr_neighbors.len() as u32);

        let coarse = build_coarse_graph(n, &csr_row_ptr, &csr_neighbors, cluster_size);
        let super_g = build_coarse_graph(
            coarse.num_clusters as usize,
            &coarse.row_ptr,
            &coarse.neighbors,
            cluster_size,
        );

        let avg_edge = if edge_len_count > 0 {
            edge_len_sum / (edge_len_count as f32)
        } else {
            0.04
        };

        Self {
            num_verts: n as u32,
            num_faces: f_count as u32,
            num_hinges: hinges.len() as u32,
            num_edges: edges.len() as u32,
            positions,
            rest_pos,
            pinned,
            faces,
            face_dm_inv,
            face_area,
            hinges,
            hinge_weight,
            edges,
            csr_row_ptr,
            csr_neighbors,
            num_clusters: coarse.num_clusters,
            cluster_id: coarse.cluster_id,
            cluster_inv_size: coarse.cluster_inv_size,
            coarse_row_ptr: coarse.row_ptr,
            coarse_neighbors: coarse.neighbors,
            num_supers: super_g.num_clusters,
            super_id: super_g.cluster_id,
            super_inv_size: super_g.cluster_inv_size,
            super_row_ptr: super_g.row_ptr,
            super_neighbors: super_g.neighbors,
            rest_excl_r2: (avg_edge * 2.35).powi(2),
            avg_edge,
        }
    }

    /// Convenience builder for a rectangular cloth sheet (`nx × ny`).
    #[must_use]
    pub fn build_grid(
        nx: u32,
        ny: u32,
        width: f32,
        height: f32,
        origin: Vec3,
        horizontal_xz: bool,
        pin_fn: impl Fn(u32, u32) -> bool,
    ) -> Self {
        let nx = nx.max(2);
        let ny = ny.max(2);
        let mut raw_pos = Vec::with_capacity((nx * ny) as usize);
        let mut pin_mask = Vec::with_capacity((nx * ny) as usize);

        for j in 0..ny {
            let v = (j as f32) / ((ny - 1) as f32);
            for i in 0..nx {
                let u = (i as f32) / ((nx - 1) as f32);
                let p = if horizontal_xz {
                    Vec3::new(
                        origin.x + (u - 0.5) * width,
                        origin.y,
                        origin.z + (v - 0.5) * height,
                    )
                } else {
                    Vec3::new(
                        origin.x + (u - 0.5) * width,
                        origin.y - v * height,
                        origin.z,
                    )
                };
                raw_pos.push(p);
                pin_mask.push(pin_fn(i, j));
            }
        }

        let mut indices = Vec::with_capacity(((nx - 1) * (ny - 1) * 6) as usize);
        for j in 0..(ny - 1) {
            for i in 0..(nx - 1) {
                let a = j * nx + i;
                let b = a + 1;
                let c = a + nx;
                let d = c + 1;
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }

        Self::from_indexed_mesh(&raw_pos, &indices, &pin_mask, 0.28, 1.2e-4, 16)
    }
}

/// GPU capsule collider (`48` bytes, up to `32` in uniform cache).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct NeuralClothCapsule {
    pub p0_r: [f32; 4],
    pub p1_pad: [f32; 4],
    pub vel: [f32; 4],
}

/// Two-way coupled rigid body descriptor (`80` bytes, sphere `kind=1` or oriented box `kind=2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct NeuralClothRigidBody {
    pub pos_invm: [f32; 4],
    pub vel_rad: [f32; 4],
    pub quat: [f32; 4],
    pub omega_invi: [f32; 4],
    pub half_kind: [f32; 4],
}

impl Default for NeuralClothRigidBody {
    fn default() -> Self {
        Self {
            pos_invm: [0.0; 4],
            vel_rad: [0.0; 4],
            quat: [0.0, 0.0, 0.0, 1.0],
            omega_invi: [0.0; 4],
            half_kind: [0.0; 4],
        }
    }
}

impl NeuralClothRigidBody {
    /// Create a dynamic or kinematic sphere rigid body.
    #[must_use]
    pub fn sphere(center: Vec3, radius: f32, mass: f32) -> Self {
        let inv_m = if mass > 0.0 { 1.0 / mass } else { 0.0 };
        let inv_i = if mass > 0.0 {
            1.0 / (0.4 * mass * radius * radius).max(1.0e-5)
        } else {
            0.0
        };
        Self {
            pos_invm: [center.x, center.y, center.z, inv_m],
            vel_rad: [0.0, 0.0, 0.0, radius],
            quat: [0.0, 0.0, 0.0, 1.0],
            omega_invi: [0.0, 0.0, 0.0, inv_i],
            half_kind: [radius, radius, radius, 1.0],
        }
    }
}

/// Coarse-to-fine local-frame barycentric binding (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct CageBinding {
    pub idx: [u32; 4],
    pub w: [f32; 4],
    pub offset: [f32; 4],
}

/// Simulation step parameters for [`NeuralClothGpuSolver::step_gpu`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralClothStepConfig {
    pub dt: f32,
    pub substeps: u32,
    pub iterations: u32,
    pub gravity: f32,
    pub damping: f32,
    pub mu: f32,
    pub ka: f32,
    pub warp_scale: f32,
    pub weft_scale: f32,
    pub contact_r: f32,
    pub contact_k: f32,
    pub friction: f32,
    pub query_radius: f32,
    pub floor_y: f32,
    pub sphere_pos_r: [f32; 4],
    pub sphere_vel_k: [f32; 4],
    pub box_pos_active: [f32; 4],
    pub box_half_pinch: [f32; 4],
    pub box_rot0: [f32; 4],
    pub box_rot1: [f32; 4],
    pub box_rot2: [f32; 4],
    pub wind_vec_drag: [f32; 4],
    pub wind_lift: f32,
    pub pull_target_k: [f32; 4],
    pub pull_vertex: u32,
    pub enable_self_contact: bool,
    pub enable_ee: bool,
    pub broadphase_every: u32,
    pub use_pin_targets: bool,
    pub rigid_impulse_gain: f32,
}

impl Default for NeuralClothStepConfig {
    fn default() -> Self {
        Self {
            dt: 1.0 / 60.0,
            substeps: 2,
            iterations: 8,
            gravity: 9.81,
            damping: 0.4,
            mu: 30.0,
            ka: 30.0,
            warp_scale: 1.0,
            weft_scale: 1.0,
            contact_r: 0.012,
            contact_k: 1.8e4,
            friction: 0.35,
            query_radius: 0.036,
            floor_y: -1.0,
            sphere_pos_r: [0.0, -10.0, 0.0, 0.0],
            sphere_vel_k: [0.0, 0.0, 0.0, 5.0e4],
            box_pos_active: [0.0, -10.0, 0.0, 0.0],
            box_half_pinch: [0.1, 0.1, 0.1, 0.085],
            box_rot0: [1.0, 0.0, 0.0, 0.0],
            box_rot1: [0.0, 1.0, 0.0, 0.0],
            box_rot2: [0.0, 0.0, 1.0, 0.0],
            wind_vec_drag: [0.0; 4],
            wind_lift: 0.35,
            pull_target_k: [0.0; 4],
            pull_vertex: 0,
            enable_self_contact: true,
            enable_ee: true,
            broadphase_every: 4,
            use_pin_targets: false,
            rigid_impulse_gain: 1.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSimParams {
    num_verts: u32,
    num_faces: u32,
    num_hinges: u32,
    num_edges: u32,
    dt: f32,
    gravity: f32,
    damping: f32,
    mu: f32,
    bulk: f32,
    stretch_slope: f32,
    contact_r: f32,
    contact_k: f32,
    friction: f32,
    friction_eps: f32,
    query_radius: f32,
    curv_thresh: f32,
    pull_target: [f32; 4],
    pull_vertex: u32,
    max_vt_pairs: u32,
    rest_excl_r2: f32,
    hash_table_mask: u32,
    sphere_pos: [f32; 4],
    sphere_vel: [f32; 4],
    box_pos: [f32; 4],
    box_half: [f32; 4],
    box_rot0: [f32; 4],
    box_rot1: [f32; 4],
    box_rot2: [f32; 4],
    ee_params: [u32; 4],
    wind_vec: [f32; 4],
    aniso_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuDatParams {
    num_verts: u32,
    num_faces: u32,
    dt: f32,
    gamma: f32,
    safe_radius: f32,
    sphere_r: f32,
    floor_y: f32,
    num_capsules: u32,
    sphere_pos: [f32; 4],
    box_pos: [f32; 4],
    box_half: [f32; 4],
    box_rot0: [f32; 4],
    box_rot1: [f32; 4],
    box_rot2: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuCapsuleSet {
    count: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    caps: [NeuralClothCapsule; MAX_CLOTH_CAPSULES],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuNedoUniforms {
    num_verts: u32,
    num_reduce_parts: u32,
    num_clusters: u32,
    num_supers: u32,
    is_f16: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuRigidParams {
    num_verts: u32,
    num_bodies: u32,
    dt: f32,
    gravity: f32,
    contact_r: f32,
    sdf_k: f32,
    friction: f32,
    floor_y: f32,
    restitution: f32,
    lin_damp: f32,
    ang_damp: f32,
    impulse_gain: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuScanParams {
    n: u32,
    src: u32,
    dst: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuCheckParams {
    vt_cap: u32,
    ee_cap: u32,
    num_verts: u32,
    num_edges: u32,
    state: u32,
    has_ee: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuBakeParams {
    bmin: [f32; 4],
    voxel_sz: [f32; 4],
    res: u32,
    num_tris: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuUpsampleParams {
    num_fine_verts: u32,
    num_splats: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Result of [`NeuralClothGpuSolver::bake_mesh_sdf_gpu`].
#[derive(Debug)]
pub struct BakedMeshSdfVolume {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub res: u32,
    pub bmin: Vec3,
    pub bmax: Vec3,
}

impl BakedMeshSdfVolume {
    /// Read back all `res^3` `(nx, ny, nz, signed_dist)` voxels as `f32` from the `Rgba16Float`
    /// 3D texture, handling `wgpu`'s 256-byte row alignment.
    pub fn readback_voxels(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<[f32; 4]>, RenderHardwareError> {
        let r = self.res.max(1);
        let unpadded_bpr = r * 8;
        let padded_bpr = unpadded_bpr.div_ceil(256) * 256;
        let total_bytes = u64::from(padded_bpr) * u64::from(r) * u64::from(r);
        let staging = create_readback_buffer(device, "mesh_sdf_readback", total_bytes);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mesh_sdf_readback"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(r),
                },
            },
            wgpu::Extent3d {
                width: r,
                height: r,
                depth_or_array_layers: r,
            },
        );
        queue.submit(Some(encoder.finish()));

        map_and_wait_read_buffers(device, &[&staging])?;
        let mut raw = Vec::new();
        copy_mapped_bytes_into(&staging, total_bytes as usize, &mut raw)?;

        let mut out = Vec::with_capacity((r * r * r) as usize);
        let slice_stride = (padded_bpr * r) as usize;
        for z in 0..(r as usize) {
            for y in 0..(r as usize) {
                let row_off = z * slice_stride + y * (padded_bpr as usize);
                for x in 0..(r as usize) {
                    let off = row_off + x * 8;
                    let nx = f16_bits_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                    let ny = f16_bits_to_f32(u16::from_le_bytes([raw[off + 2], raw[off + 3]]));
                    let nz = f16_bits_to_f32(u16::from_le_bytes([raw[off + 4], raw[off + 5]]));
                    let d = f16_bits_to_f32(u16::from_le_bytes([raw[off + 6], raw[off + 7]]));
                    out.push([nx, ny, nz, d]);
                }
            }
        }
        Ok(out)
    }
}

/// GPU + CPU readback output from [`NeuralClothGpuSolver::upsample_cage_gpu`].
#[derive(Debug)]
pub struct UpsampledCageOutput {
    pub fine_pos_buf: wgpu::Buffer,
    pub fine_normal_buf: wgpu::Buffer,
    pub positions: Vec<[f32; 4]>,
    pub normals: Vec<[f32; 4]>,
}

#[derive(Debug)]
struct PipelineStage {
    pipeline: wgpu::ComputePipeline,
    bind_groups: Vec<wgpu::BindGroup>,
}

fn dispatch_stage(pass: &mut wgpu::ComputePass<'_>, stage: &PipelineStage, workgroups: u32) {
    if workgroups == 0 {
        return;
    }
    pass.set_pipeline(&stage.pipeline);
    for (idx, bg) in stage.bind_groups.iter().enumerate() {
        pass.set_bind_group(idx as u32, bg, &[]);
    }
    pass.dispatch_workgroups(workgroups, 1, 1);
}

fn dispatch_stage_indirect(
    pass: &mut wgpu::ComputePass<'_>,
    stage: &PipelineStage,
    indirect_buf: &wgpu::Buffer,
    offset: u64,
) {
    pass.set_pipeline(&stage.pipeline);
    for (idx, bg) in stage.bind_groups.iter().enumerate() {
        pass.set_bind_group(idx as u32, bg, &[]);
    }
    pass.dispatch_workgroups_indirect(indirect_buf, offset);
}

fn mk_cp(device: &wgpu::Device, module: &wgpu::ShaderModule, entry: &str) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn mk_bg(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    group: u32,
    pairs: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = pairs
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(group),
        entries: &entries,
    })
}

fn mk_stage(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry: &str,
    groups: &[&[(u32, &wgpu::Buffer)]],
) -> PipelineStage {
    let pipeline = mk_cp(device, module, entry);
    let bind_groups = groups
        .iter()
        .enumerate()
        .map(|(g, pairs)| mk_bg(device, &pipeline, g as u32, pairs))
        .collect();
    PipelineStage {
        pipeline,
        bind_groups,
    }
}

fn mk_storage_init<T: Pod>(
    device: &wgpu::Device,
    label: &str,
    data: &[T],
    extra: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let raw = bytemuck::cast_slice(data);
    if raw.len() >= 16 {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: raw,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
        })
    } else {
        let mut padded = vec![0_u8; 16];
        padded[..raw.len()].copy_from_slice(raw);
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &padded,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
        })
    }
}

fn mk_storage_zero(
    device: &wgpu::Device,
    label: &str,
    bytes: u64,
    extra: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
        mapped_at_creation: false,
    })
}

fn mk_uniform_init<T: Pod>(device: &wgpu::Device, label: &str, val: &T) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(val),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    })
}

fn rest_half_extent_faces(rest_pos: &[[f32; 4]], faces: &[[u32; 4]]) -> f32 {
    let mut h = 0.0_f32;
    for f in faces {
        let p0 = Vec3::new(
            rest_pos[f[0] as usize][0],
            rest_pos[f[0] as usize][1],
            rest_pos[f[0] as usize][2],
        );
        let p1 = Vec3::new(
            rest_pos[f[1] as usize][0],
            rest_pos[f[1] as usize][1],
            rest_pos[f[1] as usize][2],
        );
        let p2 = Vec3::new(
            rest_pos[f[2] as usize][0],
            rest_pos[f[2] as usize][1],
            rest_pos[f[2] as usize][2],
        );
        let half = 0.5 * (p0.max(p1).max(p2) - p0.min(p1).min(p2));
        h = h.max(half.max_element());
    }
    h
}

fn rest_half_extent_edges(rest_pos: &[[f32; 4]], edges: &[[u32; 2]]) -> f32 {
    let mut h = 0.0_f32;
    for e in edges {
        let p0 = Vec3::new(
            rest_pos[e[0] as usize][0],
            rest_pos[e[0] as usize][1],
            rest_pos[e[0] as usize][2],
        );
        let p1 = Vec3::new(
            rest_pos[e[1] as usize][0],
            rest_pos[e[1] as usize][1],
            rest_pos[e[1] as usize][2],
        );
        let half = 0.5 * (p0 - p1).abs();
        h = h.max(half.max_element());
    }
    h
}

/// Hardware `wgpu 30` Tiny-NeDO v3 + Planar-DAT Neural Cloth, Rigid-Body Coupling,
/// Mesh-to-SDF Baker, and Coarse-to-Fine Cage Upsampler.
#[derive(Debug)]
pub struct NeuralClothGpuSolver {
    num_verts: u32,
    num_faces: u32,
    num_hinges: u32,
    num_edges: u32,
    num_clusters: u32,
    num_supers: u32,
    num_bodies: u32,
    table_size: u32,
    max_vt_pairs: u32,
    max_ee_pairs: u32,
    rest_excl_r2: f32,
    active_capsules: std::sync::atomic::AtomicU32,

    sim_uniform_buf: wgpu::Buffer,
    dat_uniform_buf: wgpu::Buffer,
    rigid_uniform_buf: wgpu::Buffer,
    cap_set_buf: wgpu::Buffer,
    pin_targets_buf: wgpu::Buffer,

    pos_curr_buf: wgpu::Buffer,
    vel_curr_buf: wgpu::Buffer,
    bodies_buf: wgpu::Buffer,
    indirect_buf: wgpu::Buffer,
    rebuild_args_buf: wgpu::Buffer,

    // Core solver stages
    prepare: PipelineStage,
    vertex_grad: PipelineStage,
    elastic_grad: PipelineStage,
    vt_contact_grad: PipelineStage,
    ee_contact_grad: PipelineStage,
    grad_resolve: PipelineStage,

    // Broadphase VT + EE stages
    bp_clear: PipelineStage,
    bp_extent: PipelineStage,
    bp_count: PipelineStage,
    bp_scan: PipelineStage,
    bp_scan_add: PipelineStage,
    bp_scatter: PipelineStage,
    bp_query: PipelineStage,
    bp_clear_ee: PipelineStage,
    bp_extent_ee: PipelineStage,
    bp_count_ee: PipelineStage,
    bp_scan_ee: PipelineStage,
    bp_scan_add_ee: PipelineStage,
    bp_scatter_ee: PipelineStage,
    bp_query_ee: PipelineStage,
    bp_check: PipelineStage,
    bp_rebuild_scan: PipelineStage,
    bp_rebuild_scan_add: PipelineStage,
    bp_rebuild: PipelineStage,
    bp_rebuild_scan_ee: PipelineStage,
    bp_rebuild_scan_add_ee: PipelineStage,
    bp_rebuild_ee: PipelineStage,
    build_indirect: PipelineStage,

    // Tiny-NeDO v3 3-level V-cycle stages
    nedo_reduce: PipelineStage,
    nedo_encode: PipelineStage,
    nedo_restrict: PipelineStage,
    nedo_coarse1: PipelineStage,
    super_clear: PipelineStage,
    super_restrict: PipelineStage,
    super_hop1: PipelineStage,
    super_hop2: PipelineStage,
    super_prolong: PipelineStage,
    nedo_coarse2: PipelineStage,
    nedo_prolong: PipelineStage,
    nedo_update: PipelineStage,
    nedo_finish: PipelineStage,

    // Planar-DAT + Rigid coupling stages
    dat_init: PipelineStage,
    dat_vt_trunc: PipelineStage,
    dat_ee_trunc: PipelineStage,
    dat_apply_pred: PipelineStage,
    dat_apply: PipelineStage,
    dat_commit_scale: PipelineStage,
    finish_step: PipelineStage,
    rigid_clear: PipelineStage,
    rigid_couple: PipelineStage,
    rigid_project: PipelineStage,
    rigid_integrate: PipelineStage,

    // Mesh-to-SDF & Cage Upsample pipelines
    mesh_to_sdf_module: wgpu::ShaderModule,
    mesh_to_sdf_pipeline: wgpu::ComputePipeline,
    upsample_module: wgpu::ShaderModule,
    upsample_mesh_pipeline: wgpu::ComputePipeline,
    upsample_splats_pipeline: wgpu::ComputePipeline,
}

impl NeuralClothGpuSolver {
    /// Construct and allocate all `wgpu 30` buffers, shaders, pipelines, and bind groups.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &NeuralClothMeshTopology,
        weights: Option<&NeuralClothWeights>,
        rigid_bodies: &[NeuralClothRigidBody],
    ) -> Result<Self, RenderHardwareError> {
        if mesh.num_verts == 0 {
            return Err(RenderHardwareError::Execution(
                "NeuralClothMeshTopology must have at least 1 vertex".into(),
            ));
        }

        let n = mesh.num_verts;
        let f_count = mesh.num_faces;
        let h_count = mesh.num_hinges;
        let e_count = mesh.num_edges;
        let c_count = mesh.num_clusters.max(1);
        let s2_count = mesh.num_supers.max(1);
        let reduce_parts = n.div_ceil(64);
        let num_bodies = rigid_bodies.len() as u32;

        let default_weights;
        let weights_ref = match weights {
            Some(w) => w,
            None => {
                default_weights = NeuralClothWeights::default_descent();
                &default_weights
            }
        };
        if weights_ref.values.len() != TINY_NEDO_V3_WEIGHT_COUNT {
            return Err(RenderHardwareError::Execution(format!(
                "Expected {TINY_NEDO_V3_WEIGHT_COUNT} weights, got {}",
                weights_ref.values.len()
            )));
        }
        let packed_weights = weights_ref.to_packed_f16_u32();

        let table_size = f_count.max(e_count).max(1024).next_power_of_two();
        let state_offset = 2 * table_size;
        let max_vt_pairs = (n * DEFAULT_PAIRS_PER_ELEMENT).max(MIN_PAIRS);
        let max_ee_pairs = (e_count * DEFAULT_PAIRS_PER_ELEMENT).max(MIN_PAIRS);

        let sim_uniform_buf = mk_uniform_init(device, "nc_sim_uniform", &GpuSimParams::zeroed());
        let dat_uniform_buf = mk_uniform_init(device, "nc_dat_uniform", &GpuDatParams::zeroed());
        let rigid_uniform_buf =
            mk_uniform_init(device, "nc_rigid_uniform", &GpuRigidParams::zeroed());
        let cap_set_buf = mk_uniform_init(device, "nc_cap_set", &GpuCapsuleSet::zeroed());
        let nedo_uniform_buf = mk_uniform_init(
            device,
            "nc_nedo_uniform",
            &GpuNedoUniforms {
                num_verts: n,
                num_reduce_parts: reduce_parts,
                num_clusters: c_count,
                num_supers: s2_count,
                is_f16: 1,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );

        let scan_table_u = mk_uniform_init(
            device,
            "nc_scan_table",
            &GpuScanParams {
                n: table_size,
                src: table_size,
                dst: 0,
                _p: 0,
            },
        );
        let scan_vtq_u = mk_uniform_init(
            device,
            "nc_scan_vtq",
            &GpuScanParams {
                n,
                src: 0,
                dst: n,
                _p: 0,
            },
        );
        let scan_eeq_u = mk_uniform_init(
            device,
            "nc_scan_eeq",
            &GpuScanParams {
                n: e_count.max(1),
                src: 0,
                dst: e_count.max(1),
                _p: 0,
            },
        );
        let check_uniform_buf = mk_uniform_init(
            device,
            "nc_check_uniform",
            &GpuCheckParams {
                vt_cap: max_vt_pairs,
                ee_cap: max_ee_pairs,
                num_verts: n,
                num_edges: e_count,
                state: state_offset,
                has_ee: u32::from(e_count > 0),
                _p1: 0,
                _p2: 0,
            },
        );

        let pin_targets_buf = mk_storage_zero(
            device,
            "nc_pin_targets",
            u64::from(n) * 16,
            wgpu::BufferUsages::empty(),
        );
        let weights_buf = mk_storage_init(
            device,
            "nc_weights_f16",
            &packed_weights,
            wgpu::BufferUsages::empty(),
        );

        let empty_u32_4 = [[0_u32; 4]];
        let empty_f32_4 = [[0.0_f32; 4]];
        let empty_f32 = [0.0_f32];
        let empty_u32_2 = [[0_u32; 2]];

        let faces_buf = mk_storage_init(
            device,
            "nc_faces",
            if mesh.faces.is_empty() {
                &empty_u32_4
            } else {
                &mesh.faces
            },
            wgpu::BufferUsages::empty(),
        );
        let dm_buf = mk_storage_init(
            device,
            "nc_face_dm_inv",
            if mesh.face_dm_inv.is_empty() {
                &empty_f32_4
            } else {
                &mesh.face_dm_inv
            },
            wgpu::BufferUsages::empty(),
        );
        let area_buf = mk_storage_init(
            device,
            "nc_face_area",
            if mesh.face_area.is_empty() {
                &empty_f32
            } else {
                &mesh.face_area
            },
            wgpu::BufferUsages::empty(),
        );
        let hinges_buf = mk_storage_init(
            device,
            "nc_hinges",
            if mesh.hinges.is_empty() {
                &empty_u32_4
            } else {
                &mesh.hinges
            },
            wgpu::BufferUsages::empty(),
        );
        let hinge_w_buf = mk_storage_init(
            device,
            "nc_hinge_w",
            if mesh.hinge_weight.is_empty() {
                &empty_f32
            } else {
                &mesh.hinge_weight
            },
            wgpu::BufferUsages::empty(),
        );
        let edges_buf = mk_storage_init(
            device,
            "nc_edges",
            if mesh.edges.is_empty() {
                &empty_u32_2
            } else {
                &mesh.edges
            },
            wgpu::BufferUsages::empty(),
        );
        let rest_pos_buf = mk_storage_init(
            device,
            "nc_rest_pos",
            &mesh.rest_pos,
            wgpu::BufferUsages::empty(),
        );

        let mut graph_words = Vec::with_capacity(mesh.csr_row_ptr.len() + mesh.csr_neighbors.len());
        graph_words.extend_from_slice(&mesh.csr_row_ptr);
        graph_words.extend_from_slice(&mesh.csr_neighbors);
        let graph_buf = mk_storage_init(
            device,
            "nc_graph",
            &graph_words,
            wgpu::BufferUsages::empty(),
        );

        let csr_row_buf = mk_storage_init(
            device,
            "nc_csr_row",
            &mesh.csr_row_ptr,
            wgpu::BufferUsages::empty(),
        );
        let csr_nbr_buf = mk_storage_init(
            device,
            "nc_csr_nbr",
            &mesh.csr_neighbors,
            wgpu::BufferUsages::empty(),
        );
        let cluster_id_buf = mk_storage_init(
            device,
            "nc_cluster_id",
            &mesh.cluster_id,
            wgpu::BufferUsages::empty(),
        );
        let cluster_inv_buf = mk_storage_init(
            device,
            "nc_cluster_inv",
            &mesh.cluster_inv_size,
            wgpu::BufferUsages::empty(),
        );
        let coarse_row_buf = mk_storage_init(
            device,
            "nc_coarse_row",
            &mesh.coarse_row_ptr,
            wgpu::BufferUsages::empty(),
        );
        let coarse_nbr_buf = mk_storage_init(
            device,
            "nc_coarse_nbr",
            &mesh.coarse_neighbors,
            wgpu::BufferUsages::empty(),
        );

        let super_id_buf = mk_storage_init(
            device,
            "nc_super_id",
            &mesh.super_id,
            wgpu::BufferUsages::empty(),
        );
        let super_inv_buf = mk_storage_init(
            device,
            "nc_super_inv",
            &mesh.super_inv_size,
            wgpu::BufferUsages::empty(),
        );
        let super_row_buf = mk_storage_init(
            device,
            "nc_super_row",
            &mesh.super_row_ptr,
            wgpu::BufferUsages::empty(),
        );
        let super_nbr_buf = mk_storage_init(
            device,
            "nc_super_nbr",
            &mesh.super_neighbors,
            wgpu::BufferUsages::empty(),
        );

        let vel_init: Vec<[f32; 4]> = mesh
            .pinned
            .iter()
            .map(|&pin| [0.0, 0.0, 0.0, pin])
            .collect();
        let pos_curr_buf = mk_storage_init(
            device,
            "nc_pos_curr",
            &mesh.positions,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::VERTEX,
        );
        let vel_curr_buf = mk_storage_init(
            device,
            "nc_vel_curr",
            &vel_init,
            wgpu::BufferUsages::COPY_SRC,
        );
        let inertial_buf = mk_storage_init(
            device,
            "nc_inertial",
            &mesh.positions,
            wgpu::BufferUsages::empty(),
        );
        let candidate_buf = mk_storage_init(
            device,
            "nc_candidate",
            &mesh.positions,
            wgpu::BufferUsages::empty(),
        );
        let grad_buf = mk_storage_zero(
            device,
            "nc_grad",
            u64::from(n) * 16,
            wgpu::BufferUsages::empty(),
        );
        let grad_acc_buf = mk_storage_zero(
            device,
            "nc_grad_acc",
            u64::from(n) * 32,
            wgpu::BufferUsages::empty(),
        );
        let raw_grad_buf = mk_storage_zero(
            device,
            "nc_raw_grad",
            u64::from(n) * 16,
            wgpu::BufferUsages::empty(),
        );
        let last_grad_buf = mk_storage_zero(
            device,
            "nc_last_grad",
            u64::from(n) * 16,
            wgpu::BufferUsages::empty(),
        );
        let last_update_buf = mk_storage_zero(
            device,
            "nc_last_update",
            u64::from(n) * 16,
            wgpu::BufferUsages::empty(),
        );

        let init_ls = 0.005_f32.ln();
        let log_scale_buf = mk_storage_init(
            device,
            "nc_log_scale",
            &[
                [init_ls, init_ls, init_ls, 0.0],
                [init_ls, init_ls, init_ls, 0.0],
            ],
            wgpu::BufferUsages::empty(),
        );
        let update_out_buf = mk_storage_zero(
            device,
            "nc_update_out",
            u64::from(n) * 16,
            wgpu::BufferUsages::empty(),
        );

        let reduce_stats_buf = mk_storage_zero(
            device,
            "nc_reduce_stats",
            u64::from(reduce_parts) * 16,
            wgpu::BufferUsages::empty(),
        );
        let h0_buf = mk_storage_zero(
            device,
            "nc_h0",
            u64::from(n) * 32 * 4,
            wgpu::BufferUsages::empty(),
        );
        let v_buf = mk_storage_zero(
            device,
            "nc_v",
            u64::from(n) * 32 * 4,
            wgpu::BufferUsages::empty(),
        );
        let dir_buf = mk_storage_zero(
            device,
            "nc_dir",
            u64::from(n) * 16,
            wgpu::BufferUsages::empty(),
        );
        let pool_acc_buf =
            mk_storage_zero(device, "nc_pool_acc", 32 * 4, wgpu::BufferUsages::empty());
        let coarse_acc_buf = mk_storage_zero(
            device,
            "nc_coarse_acc",
            u64::from(c_count) * 32 * 4,
            wgpu::BufferUsages::empty(),
        );
        let coarse_h_buf = mk_storage_zero(
            device,
            "nc_coarse_h",
            u64::from(c_count) * 32 * 4,
            wgpu::BufferUsages::empty(),
        );
        let coarse_out_buf = mk_storage_zero(
            device,
            "nc_coarse_out",
            u64::from(c_count) * 32 * 4,
            wgpu::BufferUsages::empty(),
        );
        let super_acc_buf = mk_storage_zero(
            device,
            "nc_super_acc",
            u64::from(s2_count) * 32 * 4,
            wgpu::BufferUsages::empty(),
        );
        let super_h_buf = mk_storage_zero(
            device,
            "nc_super_h",
            u64::from(s2_count) * 32 * 4,
            wgpu::BufferUsages::empty(),
        );
        let super_out_buf = mk_storage_zero(
            device,
            "nc_super_out",
            u64::from(s2_count) * 32 * 4,
            wgpu::BufferUsages::empty(),
        );
        let frac_u32_buf = mk_storage_zero(
            device,
            "nc_frac_u32",
            u64::from(n) * 4,
            wgpu::BufferUsages::empty(),
        );

        // Broadphase buffers
        let snapshot_init: Vec<[f32; 4]> = mesh
            .positions
            .iter()
            .map(|p| [p[0], p[1], p[2], 0.0])
            .collect();
        let snapshot_buf = mk_storage_init(
            device,
            "nc_snapshot",
            &snapshot_init,
            wgpu::BufferUsages::empty(),
        );

        let vt_rest_h = rest_half_extent_faces(&mesh.rest_pos, &mesh.faces);
        let mut vt_table_init = vec![0_u32; (state_offset + STATE_WORDS) as usize];
        let vt_hlim = if vt_rest_h > 0.0 && vt_rest_h.is_finite() {
            H_LIMIT_FACTOR * vt_rest_h
        } else {
            f32::INFINITY
        };
        vt_table_init[state_offset as usize + S_HLIM] = vt_hlim.to_bits();
        let vt_table_buf = mk_storage_init(
            device,
            "nc_vt_table",
            &vt_table_init,
            wgpu::BufferUsages::empty(),
        );

        let ee_rest_h = rest_half_extent_edges(&mesh.rest_pos, &mesh.edges);
        let mut ee_table_init = vec![0_u32; (state_offset + STATE_WORDS) as usize];
        let ee_hlim = if ee_rest_h > 0.0 && ee_rest_h.is_finite() {
            H_LIMIT_FACTOR * ee_rest_h
        } else {
            f32::INFINITY
        };
        ee_table_init[state_offset as usize + S_HLIM] = ee_hlim.to_bits();
        let ee_table_buf = mk_storage_init(
            device,
            "nc_ee_table",
            &ee_table_init,
            wgpu::BufferUsages::empty(),
        );

        let vt_elems_buf = mk_storage_zero(
            device,
            "nc_vt_elems",
            u64::from(f_count.max(1)) * 32,
            wgpu::BufferUsages::empty(),
        );
        let vt_cells_buf = mk_storage_zero(
            device,
            "nc_vt_cells",
            u64::from(f_count.max(1)) * 32,
            wgpu::BufferUsages::empty(),
        );
        let vt_rank_buf = mk_storage_zero(
            device,
            "nc_vt_rank",
            u64::from(f_count.max(1)) * 8,
            wgpu::BufferUsages::empty(),
        );
        let vt_q_buf = mk_storage_zero(
            device,
            "nc_vt_q",
            u64::from(n) * 8,
            wgpu::BufferUsages::empty(),
        );
        let vt_pairs_buf = mk_storage_zero(
            device,
            "nc_vt_pairs",
            u64::from(max_vt_pairs) * 8,
            wgpu::BufferUsages::empty(),
        );

        let ee_elems_buf = mk_storage_zero(
            device,
            "nc_ee_elems",
            u64::from(e_count.max(1)) * 32,
            wgpu::BufferUsages::empty(),
        );
        let ee_cells_buf = mk_storage_zero(
            device,
            "nc_ee_cells",
            u64::from(e_count.max(1)) * 32,
            wgpu::BufferUsages::empty(),
        );
        let ee_rank_buf = mk_storage_zero(
            device,
            "nc_ee_rank",
            u64::from(e_count.max(1)) * 8,
            wgpu::BufferUsages::empty(),
        );
        let ee_q_buf = mk_storage_zero(
            device,
            "nc_ee_q",
            u64::from(e_count.max(1)) * 8,
            wgpu::BufferUsages::empty(),
        );
        let ee_pairs_buf = mk_storage_zero(
            device,
            "nc_ee_pairs",
            u64::from(max_ee_pairs) * 8,
            wgpu::BufferUsages::empty(),
        );

        let pair_counts_buf =
            mk_storage_zero(device, "nc_pair_counts", 16, wgpu::BufferUsages::empty());
        let block_sums_buf = mk_storage_zero(
            device,
            "nc_block_sums",
            u64::from(table_size.max(n).max(e_count).div_ceil(SCAN_BLOCK).max(1)) * 4,
            wgpu::BufferUsages::empty(),
        );
        let indirect_buf = mk_storage_zero(device, "nc_indirect", 32, wgpu::BufferUsages::INDIRECT);
        let rebuild_args_buf =
            mk_storage_zero(device, "nc_rebuild_args", 96, wgpu::BufferUsages::INDIRECT);

        let dummy_body = [NeuralClothRigidBody::default()];
        let bodies_buf = mk_storage_init(
            device,
            "nc_rigid_bodies",
            if rigid_bodies.is_empty() {
                &dummy_body
            } else {
                rigid_bodies
            },
            wgpu::BufferUsages::COPY_SRC,
        );
        let rigid_acc_buf = mk_storage_zero(
            device,
            "nc_rigid_acc",
            u64::from(num_bodies.max(1)) * 32,
            wgpu::BufferUsages::empty(),
        );

        let make_mod = |label: &str, src: String| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };
        let m_grad_prepare_step = make_mod("neural_cloth_grad_prepare_step", format!("{NEURAL_CLOTH_GRAD_COMMON_WGSL}\n{NEURAL_CLOTH_GRAD_PREPARE_STEP_BODY_WGSL}"));
        let m_grad_vertex_resolve = make_mod("neural_cloth_grad_vertex_resolve", format!("{NEURAL_CLOTH_GRAD_COMMON_WGSL}\n{NEURAL_CLOTH_GRAD_VERTEX_RESOLVE_BODY_WGSL}"));
        let m_grad_elastic = make_mod("neural_cloth_grad_elastic", format!("{NEURAL_CLOTH_GRAD_COMMON_WGSL}\n{NEURAL_CLOTH_GRAD_ELASTIC_BODY_WGSL}"));
        let m_grad_bp_clear_extent = make_mod("neural_cloth_grad_bp_clear_extent", format!("{NEURAL_CLOTH_GRAD_COMMON_WGSL}\n{NEURAL_CLOTH_GRAD_BP_CLEAR_EXTENT_BODY_WGSL}"));
        let m_grad_bp_count_scatter = make_mod("neural_cloth_grad_bp_count_scatter", format!("{NEURAL_CLOTH_GRAD_COMMON_WGSL}\n{NEURAL_CLOTH_GRAD_BP_COUNT_SCATTER_BODY_WGSL}"));
        let m_grad_bp_query_vt = make_mod("neural_cloth_grad_bp_query_vt", format!("{NEURAL_CLOTH_GRAD_COMMON_WGSL}\n{NEURAL_CLOTH_GRAD_BP_QUERY_VT_BODY_WGSL}"));
        let m_grad_bp_query_ee = make_mod("neural_cloth_grad_bp_query_ee", format!("{NEURAL_CLOTH_GRAD_COMMON_WGSL}\n{NEURAL_CLOTH_GRAD_BP_QUERY_EE_BODY_WGSL}"));
        let m_grad_contact = make_mod("neural_cloth_grad_contact", format!("{NEURAL_CLOTH_GRAD_COMMON_WGSL}\n{NEURAL_CLOTH_GRAD_CONTACT_BODY_WGSL}"));
        let m_vcycle_reduce = make_mod("neural_cloth_vcycle_reduce", format!("{NEURAL_CLOTH_VCYCLE_COMMON_WGSL}\n{NEURAL_CLOTH_VCYCLE_REDUCE_BODY_WGSL}"));
        let m_vcycle_encode = make_mod("neural_cloth_vcycle_encode", format!("{NEURAL_CLOTH_VCYCLE_COMMON_WGSL}\n{NEURAL_CLOTH_VCYCLE_ENCODE_BODY_WGSL}"));
        let m_vcycle_coarse_xfer = make_mod("neural_cloth_vcycle_coarse_xfer", format!("{NEURAL_CLOTH_VCYCLE_COMMON_WGSL}\n{NEURAL_CLOTH_VCYCLE_COARSE_XFER_BODY_WGSL}"));
        let m_vcycle_coarse_solve = make_mod("neural_cloth_vcycle_coarse_solve", format!("{NEURAL_CLOTH_VCYCLE_COMMON_WGSL}\n{NEURAL_CLOTH_VCYCLE_COARSE_SOLVE_BODY_WGSL}"));
        let m_vcycle_super_xfer = make_mod("neural_cloth_vcycle_super_xfer", format!("{NEURAL_CLOTH_VCYCLE_COMMON_WGSL}\n{NEURAL_CLOTH_VCYCLE_SUPER_XFER_BODY_WGSL}"));
        let m_vcycle_super_hops = make_mod("neural_cloth_vcycle_super_hops", format!("{NEURAL_CLOTH_VCYCLE_COMMON_WGSL}\n{NEURAL_CLOTH_VCYCLE_SUPER_HOPS_BODY_WGSL}"));
        let m_vcycle_update = make_mod("neural_cloth_vcycle_update", format!("{NEURAL_CLOTH_VCYCLE_COMMON_WGSL}\n{NEURAL_CLOTH_VCYCLE_UPDATE_BODY_WGSL}"));
        let m_vcycle_finish = make_mod("neural_cloth_vcycle_finish", format!("{NEURAL_CLOTH_VCYCLE_COMMON_WGSL}\n{NEURAL_CLOTH_VCYCLE_FINISH_BODY_WGSL}"));
        let m_dat_init_vt = make_mod("neural_cloth_dat_init_vt", format!("{NEURAL_CLOTH_PLANAR_DAT_COMMON_WGSL}\n{NEURAL_CLOTH_DAT_INIT_VT_BODY_WGSL}"));
        let m_dat_ee = make_mod("neural_cloth_dat_ee", format!("{NEURAL_CLOTH_PLANAR_DAT_COMMON_WGSL}\n{NEURAL_CLOTH_DAT_EE_BODY_WGSL}"));
        let m_dat_apply = make_mod("neural_cloth_dat_apply", format!("{NEURAL_CLOTH_PLANAR_DAT_COMMON_WGSL}\n{NEURAL_CLOTH_DAT_APPLY_BODY_WGSL}"));
        let m_dat_finish = make_mod("neural_cloth_dat_finish", format!("{NEURAL_CLOTH_PLANAR_DAT_COMMON_WGSL}\n{NEURAL_CLOTH_DAT_FINISH_BODY_WGSL}"));
        let m_dat_rigid = make_mod("neural_cloth_dat_rigid", format!("{NEURAL_CLOTH_PLANAR_DAT_COMMON_WGSL}\n{NEURAL_CLOTH_DAT_RIGID_BODY_WGSL}"));
        let m_bp = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("neural_cloth_bp_support"),
            source: wgpu::ShaderSource::Wgsl(NEURAL_CLOTH_BP_SUPPORT_WGSL.into()),
        });
        let mesh_to_sdf_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_mesh_to_sdf"),
            source: wgpu::ShaderSource::Wgsl(GPU_MESH_TO_SDF_WGSL.into()),
        });
        let upsample_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_cage_upsample"),
            source: wgpu::ShaderSource::Wgsl(GPU_CAGE_UPSAMPLE_WGSL.into()),
        });

        let prepare = mk_stage(
            device,
            &m_grad_prepare_step,
            "prepare_step",
            &[&[(0, &sim_uniform_buf), (1, &cap_set_buf), (2, &pos_curr_buf), (3, &vel_curr_buf), (4, &inertial_buf), (5, &candidate_buf), (6, &update_out_buf), (7, &pin_targets_buf)]],
        );
        let vertex_grad = mk_stage(
            device,
            &m_grad_vertex_resolve,
            "vertex_grad_sdf",
            &[&[(0, &sim_uniform_buf), (1, &cap_set_buf), (2, &rest_pos_buf), (3, &pos_curr_buf), (4, &vel_curr_buf), (5, &inertial_buf), (6, &candidate_buf), (7, &grad_buf), (8, &grad_acc_buf)]],
        );
        let elastic_grad = mk_stage(
            device,
            &m_grad_elastic,
            "cloth_elastic_grad",
            &[&[(0, &sim_uniform_buf), (1, &faces_buf), (2, &dm_buf), (3, &area_buf), (4, &hinges_buf), (5, &hinge_w_buf), (6, &vel_curr_buf), (7, &candidate_buf), (8, &grad_acc_buf)]],
        );
        let vt_contact_grad = mk_stage(
            device,
            &m_grad_contact,
            "cloth_vt_contact_grad",
            &[&[(0, &sim_uniform_buf), (1, &faces_buf), (3, &pos_curr_buf), (4, &candidate_buf), (5, &grad_acc_buf), (6, &vt_pairs_buf), (7, &pair_counts_buf)]],
        );
        let ee_contact_grad = mk_stage(
            device,
            &m_grad_contact,
            "cloth_ee_contact_grad",
            &[&[(0, &sim_uniform_buf), (2, &edges_buf), (3, &pos_curr_buf), (4, &candidate_buf), (5, &grad_acc_buf), (7, &pair_counts_buf), (8, &ee_pairs_buf)]],
        );
        let grad_resolve = mk_stage(
            device,
            &m_grad_vertex_resolve,
            "grad_resolve",
            &[&[(0, &sim_uniform_buf), (7, &grad_buf), (8, &grad_acc_buf)]],
        );

        let bp_clear = mk_stage(
            device,
            &m_grad_bp_clear_extent,
            "bp_clear_vt",
            &[&[(0, &sim_uniform_buf), (3, &candidate_buf), (4, &snapshot_buf), (5, &vt_table_buf), (6, &pair_counts_buf)]],
        );
        let bp_extent = mk_stage(
            device,
            &m_grad_bp_clear_extent,
            "bp_extent_faces",
            &[&[(0, &sim_uniform_buf), (1, &faces_buf), (3, &candidate_buf), (5, &vt_table_buf), (7, &vt_elems_buf)]],
        );
        let bp_count = mk_stage(
            device,
            &m_grad_bp_count_scatter,
            "bp_count_faces",
            &[&[(0, &sim_uniform_buf), (1, &vt_table_buf), (3, &vt_elems_buf), (4, &vt_rank_buf)]],
        );
        let bp_scan = mk_stage(
            device,
            &m_bp,
            "scan_blocks",
            &[&[(0, &scan_table_u), (1, &vt_table_buf), (2, &block_sums_buf)]],
        );
        let bp_scan_add = mk_stage(
            device,
            &m_bp,
            "scan_add",
            &[&[(0, &scan_table_u), (1, &vt_table_buf), (2, &block_sums_buf)]],
        );
        let bp_scatter = mk_stage(
            device,
            &m_grad_bp_count_scatter,
            "bp_scatter_faces",
            &[&[(0, &sim_uniform_buf), (1, &vt_table_buf), (2, &vt_cells_buf), (3, &vt_elems_buf), (4, &vt_rank_buf)]],
        );
        let bp_query = mk_stage(
            device,
            &m_grad_bp_query_vt,
            "bp_query_vt",
            &[&[(0, &sim_uniform_buf), (1, &faces_buf), (2, &graph_buf), (3, &snapshot_buf), (4, &vt_table_buf), (5, &vt_cells_buf), (6, &vt_pairs_buf), (7, &pair_counts_buf), (8, &vt_q_buf)]],
        );
        let bp_clear_ee = mk_stage(
            device,
            &m_grad_bp_clear_extent,
            "bp_clear_ee",
            &[&[(0, &sim_uniform_buf), (5, &ee_table_buf), (6, &pair_counts_buf)]],
        );
        let bp_extent_ee = mk_stage(
            device,
            &m_grad_bp_clear_extent,
            "bp_extent_edges",
            &[&[(0, &sim_uniform_buf), (2, &edges_buf), (3, &candidate_buf), (5, &ee_table_buf), (7, &ee_elems_buf)]],
        );
        let bp_count_ee = mk_stage(
            device,
            &m_grad_bp_count_scatter,
            "bp_count_edges",
            &[&[(0, &sim_uniform_buf), (1, &ee_table_buf), (3, &ee_elems_buf), (4, &ee_rank_buf)]],
        );
        let bp_scan_ee = mk_stage(
            device,
            &m_bp,
            "scan_blocks",
            &[&[(0, &scan_table_u), (1, &ee_table_buf), (2, &block_sums_buf)]],
        );
        let bp_scan_add_ee = mk_stage(
            device,
            &m_bp,
            "scan_add",
            &[&[(0, &scan_table_u), (1, &ee_table_buf), (2, &block_sums_buf)]],
        );
        let bp_scatter_ee = mk_stage(
            device,
            &m_grad_bp_count_scatter,
            "bp_scatter_edges",
            &[&[(0, &sim_uniform_buf), (1, &ee_table_buf), (2, &ee_cells_buf), (3, &ee_elems_buf), (4, &ee_rank_buf)]],
        );
        let bp_query_ee = mk_stage(
            device,
            &m_grad_bp_query_ee,
            "bp_query_ee",
            &[&[(0, &sim_uniform_buf), (1, &edges_buf), (2, &graph_buf), (3, &snapshot_buf), (4, &ee_table_buf), (5, &ee_cells_buf), (6, &ee_pairs_buf), (7, &pair_counts_buf), (8, &ee_q_buf)]],
        );
        let bp_check = mk_stage(
            device,
            &m_bp,
            "bp_check",
            &[&[
                (3, &check_uniform_buf),
                (4, &pair_counts_buf),
                (5, &vt_table_buf),
                (6, &ee_table_buf),
                (7, &rebuild_args_buf),
            ]],
        );
        let bp_rebuild_scan = mk_stage(
            device,
            &m_bp,
            "scan_blocks",
            &[&[(0, &scan_vtq_u), (1, &vt_q_buf), (2, &block_sums_buf)]],
        );
        let bp_rebuild_scan_add = mk_stage(
            device,
            &m_bp,
            "scan_add",
            &[&[(0, &scan_vtq_u), (1, &vt_q_buf), (2, &block_sums_buf)]],
        );
        let bp_rebuild = mk_stage(
            device,
            &m_grad_bp_query_vt,
            "bp_rebuild_vt",
            &[&[(0, &sim_uniform_buf), (1, &faces_buf), (2, &graph_buf), (3, &snapshot_buf), (4, &vt_table_buf), (5, &vt_cells_buf), (6, &vt_pairs_buf), (7, &pair_counts_buf), (8, &vt_q_buf)]],
        );
        let bp_rebuild_scan_ee = mk_stage(
            device,
            &m_bp,
            "scan_blocks",
            &[&[(0, &scan_eeq_u), (1, &ee_q_buf), (2, &block_sums_buf)]],
        );
        let bp_rebuild_scan_add_ee = mk_stage(
            device,
            &m_bp,
            "scan_add",
            &[&[(0, &scan_eeq_u), (1, &ee_q_buf), (2, &block_sums_buf)]],
        );
        let bp_rebuild_ee = mk_stage(
            device,
            &m_grad_bp_query_ee,
            "bp_rebuild_ee",
            &[&[(0, &sim_uniform_buf), (1, &edges_buf), (2, &graph_buf), (3, &snapshot_buf), (4, &ee_table_buf), (5, &ee_cells_buf), (6, &ee_pairs_buf), (7, &pair_counts_buf), (8, &ee_q_buf)]],
        );
        let build_indirect = mk_stage(
            device,
            &m_bp,
            "build_indirect",
            &[&[
                (3, &check_uniform_buf),
                (4, &pair_counts_buf),
                (5, &vt_table_buf),
                (6, &ee_table_buf),
                (7, &indirect_buf),
            ]],
        );

        // Tiny-NeDO v3 3-level V-cycle stages
        let nedo_reduce = mk_stage(
            device,
            &m_vcycle_reduce,
            "nedo_reduce",
            &[&[(0, &nedo_uniform_buf), (1, &grad_buf), (2, &raw_grad_buf), (3, &reduce_stats_buf), (4, &pool_acc_buf), (5, &coarse_acc_buf)]],
        );
        let nedo_encode = mk_stage(
            device,
            &m_vcycle_encode,
            "nedo_encode",
            &[&[(0, &nedo_uniform_buf), (1, &weights_buf), (2, &raw_grad_buf), (3, &last_grad_buf), (4, &last_update_buf), (5, &log_scale_buf), (6, &reduce_stats_buf), (7, &h0_buf), (8, &v_buf)]],
        );
        let nedo_restrict = mk_stage(
            device,
            &m_vcycle_coarse_xfer,
            "nedo_restrict",
            &[&[(0, &nedo_uniform_buf), (1, &cluster_id_buf), (3, &v_buf), (4, &coarse_acc_buf)]],
        );
        let nedo_coarse1 = mk_stage(
            device,
            &m_vcycle_coarse_solve,
            "nedo_coarse1",
            &[&[(0, &nedo_uniform_buf), (1, &weights_buf), (2, &cluster_inv_buf), (3, &coarse_row_buf), (4, &coarse_nbr_buf), (5, &coarse_acc_buf), (6, &coarse_h_buf)]],
        );
        let super_clear = mk_stage(
            device,
            &m_vcycle_super_xfer,
            "super_clear",
            &[&[(0, &nedo_uniform_buf), (3, &super_acc_buf)]],
        );
        let super_restrict = mk_stage(
            device,
            &m_vcycle_super_xfer,
            "super_restrict",
            &[&[(0, &nedo_uniform_buf), (1, &super_id_buf), (2, &coarse_h_buf), (3, &super_acc_buf)]],
        );
        let super_hop1 = mk_stage(
            device,
            &m_vcycle_super_hops,
            "super_hop1",
            &[&[(0, &nedo_uniform_buf), (1, &weights_buf), (2, &super_inv_buf), (3, &super_row_buf), (4, &super_nbr_buf), (5, &super_acc_buf), (6, &super_h_buf)]],
        );
        let super_hop2 = mk_stage(
            device,
            &m_vcycle_super_hops,
            "super_hop2",
            &[&[(0, &nedo_uniform_buf), (1, &weights_buf), (3, &super_row_buf), (4, &super_nbr_buf), (6, &super_h_buf), (7, &super_out_buf)]],
        );
        let super_prolong = mk_stage(
            device,
            &m_vcycle_super_xfer,
            "super_prolong",
            &[&[(0, &nedo_uniform_buf), (1, &super_id_buf), (2, &coarse_h_buf), (4, &super_out_buf)]],
        );
        let nedo_coarse2 = mk_stage(
            device,
            &m_vcycle_coarse_solve,
            "nedo_coarse2",
            &[&[(0, &nedo_uniform_buf), (1, &weights_buf), (3, &coarse_row_buf), (4, &coarse_nbr_buf), (6, &coarse_h_buf), (7, &coarse_out_buf)]],
        );
        let nedo_prolong = mk_stage(
            device,
            &m_vcycle_coarse_xfer,
            "nedo_prolong",
            &[&[(0, &nedo_uniform_buf), (1, &cluster_id_buf), (2, &h0_buf), (5, &coarse_out_buf)]],
        );
        let nedo_update = mk_stage(
            device,
            &m_vcycle_update,
            "nedo_update",
            &[&[(0, &nedo_uniform_buf), (1, &weights_buf), (2, &csr_row_buf), (3, &csr_nbr_buf), (4, &h0_buf), (5, &v_buf), (6, &dir_buf), (7, &pool_acc_buf)]],
        );
        let nedo_finish = mk_stage(
            device,
            &m_vcycle_finish,
            "nedo_finish",
            &[&[(0, &nedo_uniform_buf), (1, &weights_buf), (2, &raw_grad_buf), (3, &log_scale_buf), (4, &update_out_buf), (5, &dir_buf), (6, &pool_acc_buf)]],
        );

        // Planar-DAT & Rigid Coupling stages
        let dat_init = mk_stage(
            device,
            &m_dat_init_vt,
            "dat_init",
            &[&[(0, &dat_uniform_buf), (1, &cap_set_buf), (5, &pos_curr_buf), (6, &candidate_buf), (7, &update_out_buf), (8, &frac_u32_buf), (9, &snapshot_buf)]],
        );
        let dat_vt_trunc = mk_stage(
            device,
            &m_dat_init_vt,
            "dat_vt_truncate",
            &[&[(0, &dat_uniform_buf), (2, &faces_buf), (3, &vt_pairs_buf), (4, &pair_counts_buf), (6, &candidate_buf), (7, &update_out_buf), (8, &frac_u32_buf)]],
        );
        let dat_ee_trunc = mk_stage(
            device,
            &m_dat_ee,
            "dat_ee_truncate",
            &[&[(0, &dat_uniform_buf), (1, &pair_counts_buf), (2, &edges_buf), (3, &ee_pairs_buf), (4, &candidate_buf), (5, &update_out_buf), (6, &frac_u32_buf)]],
        );
        let dat_apply_pred = mk_stage(
            device,
            &m_dat_apply,
            "dat_apply_pred",
            &[&[(0, &dat_uniform_buf), (1, &candidate_buf), (2, &update_out_buf), (6, &frac_u32_buf), (7, &snapshot_buf)]],
        );
        let dat_apply = mk_stage(
            device,
            &m_dat_apply,
            "dat_apply_and_accept",
            &[&[(0, &dat_uniform_buf), (1, &candidate_buf), (2, &update_out_buf), (3, &raw_grad_buf), (4, &last_grad_buf), (5, &last_update_buf), (6, &frac_u32_buf), (7, &snapshot_buf)]],
        );
        let dat_commit_scale = mk_stage(
            device,
            &m_dat_finish,
            "dat_commit_scale",
            &[&[(4, &log_scale_buf)]],
        );
        let finish_step = mk_stage(
            device,
            &m_dat_finish,
            "finish_step",
            &[&[(0, &dat_uniform_buf), (1, &pos_curr_buf), (2, &vel_curr_buf), (3, &candidate_buf)]],
        );

        let rigid_clear = mk_stage(
            device,
            &m_dat_rigid,
            "rigid_clear_forces",
            &[&[(0, &rigid_uniform_buf), (6, &rigid_acc_buf)]],
        );
        let rigid_couple = mk_stage(
            device,
            &m_dat_rigid,
            "rigid_contact_couple",
            &[&[(0, &rigid_uniform_buf), (1, &pos_curr_buf), (3, &candidate_buf), (5, &bodies_buf), (6, &rigid_acc_buf), (7, &grad_acc_buf)]],
        );
        let rigid_project = mk_stage(
            device,
            &m_dat_rigid,
            "rigid_project_sdf",
            &[&[(0, &rigid_uniform_buf), (2, &vel_curr_buf), (3, &candidate_buf), (4, &update_out_buf), (5, &bodies_buf)]],
        );
        let rigid_integrate = mk_stage(
            device,
            &m_dat_rigid,
            "rigid_integrate",
            &[&[(0, &rigid_uniform_buf), (5, &bodies_buf), (6, &rigid_acc_buf)]],
        );

        let mesh_to_sdf_pipeline = mk_cp(device, &mesh_to_sdf_module, "bake_mesh_sdf");
        let upsample_mesh_pipeline = mk_cp(device, &upsample_module, "upsample_render_mesh");
        let upsample_splats_pipeline = mk_cp(device, &upsample_module, "upsample_gaussian_splats");

        // Flush buffer initialization cleanly.
        queue.submit(std::iter::empty());

        Ok(Self {
            num_verts: n,
            num_faces: f_count,
            num_hinges: h_count,
            num_edges: e_count,
            num_clusters: c_count,
            num_supers: s2_count,
            num_bodies,
            table_size,
            max_vt_pairs,
            max_ee_pairs,
            rest_excl_r2: mesh.rest_excl_r2,
            active_capsules: std::sync::atomic::AtomicU32::new(0),
            sim_uniform_buf,
            dat_uniform_buf,
            rigid_uniform_buf,
            cap_set_buf,
            pin_targets_buf,
            pos_curr_buf,
            vel_curr_buf,
            bodies_buf,
            indirect_buf,
            rebuild_args_buf,
            prepare,
            vertex_grad,
            elastic_grad,
            vt_contact_grad,
            ee_contact_grad,
            grad_resolve,
            bp_clear,
            bp_extent,
            bp_count,
            bp_scan,
            bp_scan_add,
            bp_scatter,
            bp_query,
            bp_clear_ee,
            bp_extent_ee,
            bp_count_ee,
            bp_scan_ee,
            bp_scan_add_ee,
            bp_scatter_ee,
            bp_query_ee,
            bp_check,
            bp_rebuild_scan,
            bp_rebuild_scan_add,
            bp_rebuild,
            bp_rebuild_scan_ee,
            bp_rebuild_scan_add_ee,
            bp_rebuild_ee,
            build_indirect,
            nedo_reduce,
            nedo_encode,
            nedo_restrict,
            nedo_coarse1,
            super_clear,
            super_restrict,
            super_hop1,
            super_hop2,
            super_prolong,
            nedo_coarse2,
            nedo_prolong,
            nedo_update,
            nedo_finish,
            dat_init,
            dat_vt_trunc,
            dat_ee_trunc,
            dat_apply_pred,
            dat_apply,
            dat_commit_scale,
            finish_step,
            rigid_clear,
            rigid_couple,
            rigid_project,
            rigid_integrate,
            mesh_to_sdf_module,
            mesh_to_sdf_pipeline,
            upsample_module,
            upsample_mesh_pipeline,
            upsample_splats_pipeline,
        })
    }

    /// Construct from a [`WgpuRenderDevice`].
    pub fn with_render_device(
        render_device: &WgpuRenderDevice,
        mesh: &NeuralClothMeshTopology,
        weights: Option<&NeuralClothWeights>,
        rigid_bodies: &[NeuralClothRigidBody],
    ) -> Result<Self, RenderHardwareError> {
        let device = render_device
            .device()
            .ok_or_else(|| RenderHardwareError::DeviceLost("No hardware GPU device".into()))?;
        let queue = render_device
            .queue()
            .ok_or_else(|| RenderHardwareError::DeviceLost("No hardware GPU queue".into()))?;
        Self::new(device, queue, mesh, weights, rigid_bodies)
    }

    /// Upload dynamic capsule colliders (up to `32`) to uniform cache.
    pub fn set_capsules(&self, queue: &wgpu::Queue, capsules: &[NeuralClothCapsule]) {
        let count = capsules.len().min(MAX_CLOTH_CAPSULES);
        self.active_capsules
            .store(count as u32, std::sync::atomic::Ordering::Relaxed);
        let mut set = GpuCapsuleSet::zeroed();
        set.count = count as u32;
        set.caps[..count].copy_from_slice(&capsules[..count]);
        queue.write_buffer(&self.cap_set_buf, 0, bytemuck::bytes_of(&set));
    }

    /// Upload kinematic moving bone pin targets (`[x, y, z, active > 0.5]`).
    pub fn set_pin_targets(&self, queue: &wgpu::Queue, targets: &[[f32; 4]]) {
        let n = targets.len().min(self.num_verts as usize);
        if n > 0 {
            queue.write_buffer(
                &self.pin_targets_buf,
                0,
                bytemuck::cast_slice(&targets[..n]),
            );
        }
    }

    fn encode_broadphase(&self, pass: &mut wgpu::ComputePass<'_>, enable_ee: bool) {
        let wg_v = self.num_verts.div_ceil(64);
        let wg_b = self.table_size.div_ceil(64);
        let scan_b = self.table_size.div_ceil(SCAN_BLOCK);

        dispatch_stage(pass, &self.bp_clear, wg_b.max(wg_v));
        if self.num_faces > 0 {
            let wg_f = self.num_faces.div_ceil(64);
            dispatch_stage(pass, &self.bp_extent, wg_f);
            dispatch_stage(pass, &self.bp_count, wg_f);
            dispatch_stage(pass, &self.bp_scan, scan_b);
            dispatch_stage(pass, &self.bp_scan_add, scan_b);
            dispatch_stage(pass, &self.bp_scatter, wg_f);
            dispatch_stage(pass, &self.bp_query, wg_v);
        }
        if enable_ee && self.num_edges > 0 {
            let wg_e = self.num_edges.div_ceil(64);
            dispatch_stage(pass, &self.bp_clear_ee, wg_b);
            dispatch_stage(pass, &self.bp_extent_ee, wg_e);
            dispatch_stage(pass, &self.bp_count_ee, wg_e);
            dispatch_stage(pass, &self.bp_scan_ee, scan_b);
            dispatch_stage(pass, &self.bp_scan_add_ee, scan_b);
            dispatch_stage(pass, &self.bp_scatter_ee, wg_e);
            dispatch_stage(pass, &self.bp_query_ee, wg_e);
        }
        dispatch_stage(pass, &self.bp_check, 1);
        if self.num_faces > 0 {
            dispatch_stage_indirect(pass, &self.bp_rebuild_scan, &self.rebuild_args_buf, 0);
            dispatch_stage_indirect(pass, &self.bp_rebuild_scan_add, &self.rebuild_args_buf, 16);
            dispatch_stage_indirect(pass, &self.bp_rebuild, &self.rebuild_args_buf, 32);
        }
        if enable_ee && self.num_edges > 0 {
            dispatch_stage_indirect(pass, &self.bp_rebuild_scan_ee, &self.rebuild_args_buf, 48);
            dispatch_stage_indirect(
                pass,
                &self.bp_rebuild_scan_add_ee,
                &self.rebuild_args_buf,
                64,
            );
            dispatch_stage_indirect(pass, &self.bp_rebuild_ee, &self.rebuild_args_buf, 80);
        }
        dispatch_stage(pass, &self.build_indirect, 1);
    }

    /// Execute one full simulation frame (`substeps × iterations` Tiny-NeDO v3 + Planar-DAT +
    /// optional broadphase self-contact + optional two-way rigid coupling) purely on GPU.
    pub fn step_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: &NeuralClothStepConfig,
    ) -> Result<(), RenderHardwareError> {
        let substeps = config.substeps.max(1);
        let iterations = config.iterations.max(1);
        let sub_dt = config.dt / (substeps as f32);
        let bulk = config.mu + config.ka;
        let stretch_slope = (bulk * (1.0e-10 - 1.0) - config.mu) / 2.0e-10;
        let n_caps = self
            .active_capsules
            .load(std::sync::atomic::Ordering::Relaxed);
        let ee_on = config.enable_self_contact && config.enable_ee && self.num_edges > 0;

        let sim = GpuSimParams {
            num_verts: self.num_verts,
            num_faces: self.num_faces,
            num_hinges: self.num_hinges,
            num_edges: self.num_edges,
            dt: sub_dt,
            gravity: config.gravity,
            damping: config.damping,
            mu: config.mu,
            bulk,
            stretch_slope,
            contact_r: config.contact_r,
            contact_k: config.contact_k,
            friction: config.friction,
            friction_eps: 0.01,
            query_radius: config.query_radius,
            curv_thresh: 0.0,
            pull_target: config.pull_target_k,
            pull_vertex: config.pull_vertex,
            max_vt_pairs: self.max_vt_pairs,
            rest_excl_r2: self.rest_excl_r2,
            hash_table_mask: self.table_size - 1,
            sphere_pos: config.sphere_pos_r,
            sphere_vel: config.sphere_vel_k,
            box_pos: config.box_pos_active,
            box_half: config.box_half_pinch,
            box_rot0: config.box_rot0,
            box_rot1: config.box_rot1,
            box_rot2: config.box_rot2,
            ee_params: [
                self.max_ee_pairs,
                u32::from(ee_on),
                n_caps,
                u32::from(config.use_pin_targets),
            ],
            wind_vec: config.wind_vec_drag,
            aniso_params: [
                config.warp_scale,
                config.weft_scale,
                config.wind_lift,
                config.floor_y,
            ],
        };
        let dat = GpuDatParams {
            num_verts: self.num_verts,
            num_faces: self.num_faces,
            dt: sub_dt,
            gamma: 0.85,
            safe_radius: config.query_radius * 0.45,
            sphere_r: config.sphere_pos_r[3],
            floor_y: config.floor_y,
            num_capsules: n_caps,
            sphere_pos: [
                config.sphere_pos_r[0],
                config.sphere_pos_r[1],
                config.sphere_pos_r[2],
                0.0,
            ],
            box_pos: config.box_pos_active,
            box_half: [
                config.box_half_pinch[0],
                config.box_half_pinch[1],
                config.box_half_pinch[2],
                0.0,
            ],
            box_rot0: [
                config.box_rot0[0],
                config.box_rot0[1],
                config.box_rot0[2],
                0.0,
            ],
            box_rot1: [
                config.box_rot1[0],
                config.box_rot1[1],
                config.box_rot1[2],
                0.0,
            ],
            box_rot2: [
                config.box_rot2[0],
                config.box_rot2[1],
                config.box_rot2[2],
                0.0,
            ],
        };
        let rigid = GpuRigidParams {
            num_verts: self.num_verts,
            num_bodies: self.num_bodies,
            dt: sub_dt,
            gravity: config.gravity,
            contact_r: config.contact_r,
            sdf_k: config.sphere_vel_k[3],
            friction: config.friction,
            floor_y: config.floor_y,
            restitution: 0.25,
            lin_damp: 0.2,
            ang_damp: 0.2,
            impulse_gain: config.rigid_impulse_gain,
        };

        queue.write_buffer(&self.sim_uniform_buf, 0, bytemuck::bytes_of(&sim));
        queue.write_buffer(&self.dat_uniform_buf, 0, bytemuck::bytes_of(&dat));
        queue.write_buffer(&self.rigid_uniform_buf, 0, bytemuck::bytes_of(&rigid));

        let wg_v = self.num_verts.div_ceil(64);
        let wg_c = self.num_clusters.div_ceil(64);
        let wg_s = self.num_supers.div_ceil(64);
        let wg_e_or_h = self.num_faces.max(self.num_hinges).div_ceil(64);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("neural_cloth_step"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("neural_cloth_pass"),
                timestamp_writes: None,
            });

            for _ in 0..substeps {
                dispatch_stage(&mut pass, &self.prepare, wg_v);
                if config.enable_self_contact {
                    self.encode_broadphase(&mut pass, ee_on);
                } else {
                    dispatch_stage(
                        &mut pass,
                        &self.bp_clear,
                        self.table_size.div_ceil(64).max(wg_v),
                    );
                    dispatch_stage(&mut pass, &self.build_indirect, 1);
                }

                dispatch_stage(&mut pass, &self.dat_init, wg_v);
                if self.num_bodies > 0 {
                    dispatch_stage(&mut pass, &self.rigid_project, wg_v);
                }
                if config.enable_self_contact && self.num_faces > 0 {
                    dispatch_stage_indirect(&mut pass, &self.dat_vt_trunc, &self.indirect_buf, 0);
                }
                if ee_on {
                    dispatch_stage_indirect(&mut pass, &self.dat_ee_trunc, &self.indirect_buf, 16);
                }
                dispatch_stage(&mut pass, &self.dat_apply_pred, wg_v);

                for it in 0..iterations {
                    if config.enable_self_contact
                        && config.broadphase_every > 0
                        && it % config.broadphase_every == 0
                        && it > 0
                    {
                        self.encode_broadphase(&mut pass, ee_on);
                    }

                    dispatch_stage(&mut pass, &self.vertex_grad, wg_v);
                    if wg_e_or_h > 0 {
                        dispatch_stage(&mut pass, &self.elastic_grad, wg_e_or_h);
                    }
                    if config.enable_self_contact && self.num_faces > 0 {
                        dispatch_stage_indirect(
                            &mut pass,
                            &self.vt_contact_grad,
                            &self.indirect_buf,
                            0,
                        );
                    }
                    if ee_on {
                        dispatch_stage_indirect(
                            &mut pass,
                            &self.ee_contact_grad,
                            &self.indirect_buf,
                            16,
                        );
                    }
                    if self.num_bodies > 0 {
                        dispatch_stage(
                            &mut pass,
                            &self.rigid_clear,
                            (self.num_bodies * 8).div_ceil(16),
                        );
                        dispatch_stage(&mut pass, &self.rigid_couple, wg_v);
                    }
                    dispatch_stage(&mut pass, &self.grad_resolve, wg_v);

                    // Tiny-NeDO v3 3-level V-cycle
                    dispatch_stage(&mut pass, &self.nedo_reduce, wg_v);
                    dispatch_stage(&mut pass, &self.nedo_encode, wg_v);
                    dispatch_stage(&mut pass, &self.nedo_restrict, wg_v);
                    dispatch_stage(&mut pass, &self.nedo_coarse1, wg_c);
                    dispatch_stage(
                        &mut pass,
                        &self.super_clear,
                        (self.num_supers * 32).div_ceil(64),
                    );
                    dispatch_stage(&mut pass, &self.super_restrict, wg_c);
                    dispatch_stage(&mut pass, &self.super_hop1, wg_s);
                    dispatch_stage(&mut pass, &self.super_hop2, wg_s);
                    dispatch_stage(&mut pass, &self.super_prolong, wg_c);
                    dispatch_stage(&mut pass, &self.nedo_coarse2, wg_c);
                    dispatch_stage(&mut pass, &self.nedo_prolong, wg_v);
                    dispatch_stage(&mut pass, &self.nedo_update, wg_v);
                    dispatch_stage(&mut pass, &self.nedo_finish, wg_v);

                    // Planar-DAT update truncation & acceptance
                    dispatch_stage(&mut pass, &self.dat_init, wg_v);
                    if self.num_bodies > 0 {
                        dispatch_stage(&mut pass, &self.rigid_project, wg_v);
                    }
                    if config.enable_self_contact && self.num_faces > 0 {
                        dispatch_stage_indirect(
                            &mut pass,
                            &self.dat_vt_trunc,
                            &self.indirect_buf,
                            0,
                        );
                    }
                    if ee_on {
                        dispatch_stage_indirect(
                            &mut pass,
                            &self.dat_ee_trunc,
                            &self.indirect_buf,
                            16,
                        );
                    }
                    dispatch_stage(&mut pass, &self.dat_apply, wg_v);
                    dispatch_stage(&mut pass, &self.dat_commit_scale, 1);
                }

                dispatch_stage(&mut pass, &self.finish_step, wg_v);
                if self.num_bodies > 0 {
                    dispatch_stage(
                        &mut pass,
                        &self.rigid_integrate,
                        self.num_bodies.div_ceil(16),
                    );
                }
            }
        }
        queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Read back current vertex positions (`[x, y, z, mass]`).
    pub fn readback_positions(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<[f32; 4]>, RenderHardwareError> {
        readback_pod_slice(
            device,
            queue,
            &self.pos_curr_buf,
            self.num_verts as usize,
            "nc_pos_rb",
        )
    }

    /// Read back current vertex velocities (`[vx, vy, vz, pinned]`).
    pub fn readback_velocities(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<[f32; 4]>, RenderHardwareError> {
        readback_pod_slice(
            device,
            queue,
            &self.vel_curr_buf,
            self.num_verts as usize,
            "nc_vel_rb",
        )
    }

    /// Read back coupled rigid body states.
    pub fn readback_rigid_bodies(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<NeuralClothRigidBody>, RenderHardwareError> {
        if self.num_bodies == 0 {
            return Ok(Vec::new());
        }
        readback_pod_slice(
            device,
            queue,
            &self.bodies_buf,
            self.num_bodies as usize,
            "nc_rb_rb",
        )
    }

    /// Bake any closed triangle mesh into a `res^3` `Rgba16Float` 3D SDF texture
    /// `(nx, ny, nz, signed_distance)` on GPU using [`GPU_MESH_TO_SDF_WGSL`].
    pub fn bake_mesh_sdf_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tris: &[[Vec3; 3]],
        res: u32,
        padding: f32,
    ) -> Result<BakedMeshSdfVolume, RenderHardwareError> {
        bake_mesh_sdf_with_pipeline(
            device,
            queue,
            &self.mesh_to_sdf_pipeline,
            tris,
            res,
            padding,
        )
    }

    /// Upsample the current coarse cloth vertex positions (`pos_curr_buf`) onto a fine render
    /// mesh via [`GPU_CAGE_UPSAMPLE_WGSL`] and return both GPU buffers and CPU readback.
    pub fn upsample_cage_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bindings: &[CageBinding],
    ) -> Result<UpsampledCageOutput, RenderHardwareError> {
        let count = bindings.len() as u32;
        if count == 0 {
            return Err(RenderHardwareError::Execution(
                "upsample_cage_gpu requires at least 1 CageBinding".into(),
            ));
        }

        let up_uniform = mk_uniform_init(
            device,
            "nc_upsample_u",
            &GpuUpsampleParams {
                num_fine_verts: count,
                num_splats: 0,
                _pad0: 0,
                _pad1: 0,
            },
        );
        let bindings_buf = mk_storage_init(
            device,
            "nc_cage_bindings",
            bindings,
            wgpu::BufferUsages::empty(),
        );
        let fine_pos_buf = mk_storage_zero(
            device,
            "nc_fine_pos",
            u64::from(count) * 16,
            wgpu::BufferUsages::COPY_SRC,
        );
        let fine_normal_buf = mk_storage_zero(
            device,
            "nc_fine_normal",
            u64::from(count) * 16,
            wgpu::BufferUsages::COPY_SRC,
        );

        let bg = mk_bg(
            device,
            &self.upsample_mesh_pipeline,
            0,
            &[
                (0, &up_uniform),
                (1, &self.pos_curr_buf),
                (2, &bindings_buf),
                (3, &fine_pos_buf),
                (4, &fine_normal_buf),
            ],
        );

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nc_upsample_cage"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nc_upsample_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.upsample_mesh_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
        }
        queue.submit(Some(encoder.finish()));

        let positions =
            readback_pod_slice(device, queue, &fine_pos_buf, count as usize, "nc_up_pos")?;
        let normals =
            readback_pod_slice(device, queue, &fine_normal_buf, count as usize, "nc_up_nrm")?;

        Ok(UpsampledCageOutput {
            fine_pos_buf,
            fine_normal_buf,
            positions,
            normals,
        })
    }

    /// Access compiled `upsample_gaussian_splats` compute pipeline for 3DGS splat skinning.
    #[must_use]
    pub fn upsample_splats_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.upsample_splats_pipeline
    }

    /// Access `mesh_to_sdf` shader module.
    #[must_use]
    pub fn mesh_to_sdf_module(&self) -> &wgpu::ShaderModule {
        &self.mesh_to_sdf_module
    }

    /// Access `upsample_cage` shader module.
    #[must_use]
    pub fn upsample_module(&self) -> &wgpu::ShaderModule {
        &self.upsample_module
    }

    /// Access current coarse vertex position buffer (`array<vec4<f32>>`).
    #[must_use]
    pub fn position_buffer(&self) -> &wgpu::Buffer {
        &self.pos_curr_buf
    }
}

/// Standalone GPU Mesh-to-3D-SDF baker (`res^3` `Rgba16Float` texture) without requiring a cloth
/// solver instance.
pub fn bake_mesh_sdf_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tris: &[[Vec3; 3]],
    res: u32,
    padding: f32,
) -> Result<BakedMeshSdfVolume, RenderHardwareError> {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gpu_mesh_to_sdf"),
        source: wgpu::ShaderSource::Wgsl(GPU_MESH_TO_SDF_WGSL.into()),
    });
    let pipeline = mk_cp(device, &module, "bake_mesh_sdf");
    bake_mesh_sdf_with_pipeline(device, queue, &pipeline, tris, res, padding)
}

fn bake_mesh_sdf_with_pipeline(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipeline: &wgpu::ComputePipeline,
    tris: &[[Vec3; 3]],
    res: u32,
    padding: f32,
) -> Result<BakedMeshSdfVolume, RenderHardwareError> {
    if tris.is_empty() || res == 0 {
        return Err(RenderHardwareError::Execution(
            "bake_mesh_sdf_gpu requires non-empty triangles and res > 0".into(),
        ));
    }

    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    let mut tri_verts = Vec::with_capacity(tris.len() * 3);
    for tri in tris {
        for &v in tri {
            bmin = bmin.min(v);
            bmax = bmax.max(v);
            tri_verts.push([v.x, v.y, v.z, 1.0]);
        }
    }
    bmin -= Vec3::splat(padding.max(0.05));
    bmax += Vec3::splat(padding.max(0.05));
    let extent = (bmax - bmin).max(Vec3::splat(1.0e-3));
    let voxel_sz = extent / (res as f32);

    let params = GpuBakeParams {
        bmin: [bmin.x, bmin.y, bmin.z, 0.0],
        voxel_sz: [voxel_sz.x, voxel_sz.y, voxel_sz.z, 0.0],
        res,
        num_tris: tris.len() as u32,
        _p0: 0,
        _p1: 0,
    };
    let params_buf = mk_uniform_init(device, "nc_bake_params", &params);
    let tri_buf = mk_storage_init(
        device,
        "nc_bake_tris",
        &tri_verts,
        wgpu::BufferUsages::empty(),
    );

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("nc_baked_sdf_3d"),
        size: wgpu::Extent3d {
            width: res,
            height: res,
            depth_or_array_layers: res,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("nc_bake_bg"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: tri_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&view),
            },
        ],
    });

    let wg = res.div_ceil(4);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("nc_bake_mesh_sdf"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("nc_bake_mesh_sdf_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg, wg, wg);
    }
    queue.submit(Some(encoder.finish()));

    Ok(BakedMeshSdfVolume {
        texture,
        view,
        res,
        bmin,
        bmax,
    })
}

fn readback_pod_slice<T: Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    count: usize,
    label: &str,
) -> Result<Vec<T>, RenderHardwareError> {
    let byte_len = count * std::mem::size_of::<T>();
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    let staging = create_readback_buffer(device, label, byte_len as u64);
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
    encoder.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len as u64);
    queue.submit(Some(encoder.finish()));

    map_and_wait_read_buffers(device, &[&staging])?;
    let mut raw = Vec::new();
    copy_mapped_bytes_into(&staging, byte_len, &mut raw)?;
    Ok(bytemuck::cast_slice::<u8, T>(&raw).to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_weight_packing_matches_26kb_layout() {
        let weights = NeuralClothWeights::default_descent();
        assert_eq!(weights.values.len(), TINY_NEDO_V3_WEIGHT_COUNT);

        let packed = weights.to_packed_f16_u32();
        assert_eq!(packed.len(), TINY_NEDO_V3_F16_BYTES / 4);
        assert_eq!(
            std::mem::size_of_val(packed.as_slice()),
            TINY_NEDO_V3_F16_BYTES
        );

        let unpacked = unpack_f16_weights_u32(&packed, TINY_NEDO_V3_WEIGHT_COUNT);
        assert_eq!(unpacked.len(), TINY_NEDO_V3_WEIGHT_COUNT);
        for (a, b) in weights.values.iter().zip(unpacked.iter()) {
            assert!((a - b).abs() < 2.0e-3, "f16 mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn wgsl_modules_compile_with_zero_validation_errors() {
        let render_dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (render_dev.device(), render_dev.queue()) else {
            return;
        };

        let topo = NeuralClothMeshTopology::build_grid(
            9,
            9,
            1.0,
            1.0,
            Vec3::new(0.0, 1.0, 0.0),
            true,
            |i, j| j == 0 && (i == 0 || i == 8),
        );
        assert!(topo.num_clusters >= 1);
        assert!(topo.num_supers >= 1);
        assert!(topo.num_hinges > 0);

        let solver = NeuralClothGpuSolver::new(device, queue, &topo, None, &[])
            .expect("All 24 WGSL modules & wgpu 30 compute pipelines must compile cleanly");
        assert_eq!(solver.num_verts, 81);
    }

    #[test]
    fn neural_cloth_validates_and_steps_under_strict_webgpu_default_limits() {
        let limits = wgpu::Limits::default();
        assert_eq!(
            limits.max_storage_buffers_per_shader_stage, 8,
            "WebGPU core default max_storage_buffers_per_shader_stage must be 8"
        );
        assert_eq!(
            limits.max_storage_textures_per_shader_stage, 4,
            "WebGPU core default max_storage_textures_per_shader_stage must be 4"
        );

        let modules = neural_cloth_pass_wgsl_modules();
        assert_eq!(modules.len(), 24, "expected all 24 Neural Cloth WGSL modules");

        let mut max_storage_bufs = 0usize;
        let mut max_storage_tex = 0usize;
        let mut total_entries = 0usize;
        for (label, src, entries) in &modules {
            let s_bufs = src.matches("var<storage,").count();
            let s_tex = src.matches("texture_storage_").count();
            max_storage_bufs = max_storage_bufs.max(s_bufs);
            max_storage_tex = max_storage_tex.max(s_tex);
            assert!(
                s_bufs <= limits.max_storage_buffers_per_shader_stage as usize,
                "WGSL module `{label}` declares {s_bufs} storage buffers (> {})",
                limits.max_storage_buffers_per_shader_stage
            );
            assert!(
                s_tex <= limits.max_storage_textures_per_shader_stage as usize,
                "WGSL module `{label}` declares {s_tex} storage textures (> {})",
                limits.max_storage_textures_per_shader_stage
            );
            total_entries += entries.len();
        }
        assert_eq!(total_entries, 49, "expected all 49 Neural Cloth compute entry points");
        assert!(max_storage_bufs <= NEURAL_CLOTH_MAX_STORAGE_BUFFERS_PER_STAGE as usize);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok();
        let Some(adapter) = adapter else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must be available for strict WebGPU default-limits test");
            }
            return;
        };

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("neural_cloth_strict_webgpu_default_limits"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            ..Default::default()
        }))
        .expect("request_device with strict wgpu::Limits::default() must succeed");

        assert_eq!(device.limits().max_storage_buffers_per_shader_stage, 8);
        assert_eq!(device.limits().max_storage_textures_per_shader_stage, 4);

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        for (label, src, entries) in &modules {
            let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.as_str().into()),
            });
            for entry in *entries {
                let _pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    module: &sm,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                });
            }
        }

        let topo = NeuralClothMeshTopology::build_grid(
            11,
            11,
            1.2,
            1.2,
            Vec3::new(0.0, 0.8, 0.0),
            true,
            |i, j| j == 0 && (i == 0 || i == 10),
        );
        let rb = NeuralClothRigidBody::sphere(Vec3::new(0.0, 0.4, 0.0), 0.22, 2.0);
        let solver = NeuralClothGpuSolver::new(&device, &queue, &topo, None, &[rb])
            .expect("NeuralClothGpuSolver::new must succeed under strict WebGPU Limits::default()");

        let cfg = NeuralClothStepConfig {
            dt: 1.0 / 60.0,
            substeps: 2,
            iterations: 6,
            gravity: 9.81,
            floor_y: -0.5,
            enable_self_contact: true,
            enable_ee: true,
            ..Default::default()
        };
        for _ in 0..8 {
            solver
                .step_gpu(&device, &queue, &cfg)
                .expect("step_gpu under strict WebGPU Limits::default()");
        }

        let pos = solver
            .readback_positions(&device, &queue)
            .expect("readback_positions");
        let bodies = solver
            .readback_rigid_bodies(&device, &queue)
            .expect("readback_rigid_bodies");
        assert_eq!(pos.len(), topo.num_verts as usize);
        assert_eq!(bodies.len(), 1);
        let all_finite = pos
            .iter()
            .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
            && bodies[0].pos_invm.iter().all(|v| v.is_finite());
        assert!(
            all_finite,
            "all cloth vertices and rigid bodies must remain finite under strict WebGPU limits"
        );

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "strict wgpu::Limits::default() validation error: {err:?}"
        );
        println!(
            "NeuralCloth strict WebGPU default limits (max_storage_bufs=8, max_storage_tex=4): {} modules (max {max_storage_bufs} bufs, max {max_storage_tex} tex), {total_entries} entry points, VT+EE+rigid step PASS (all_finite=true)",
            modules.len()
        );
    }

    #[test]
    fn gpu_cloth_drape_over_sphere_no_penetration() {
        let render_dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (render_dev.device(), render_dev.queue()) else {
            return;
        };

        let topo = NeuralClothMeshTopology::build_grid(
            17,
            17,
            1.6,
            1.6,
            Vec3::new(0.0, 0.7, 0.0),
            true,
            |i, j| j == 0 && (i == 0 || i == 16),
        );
        let solver =
            NeuralClothGpuSolver::new(device, queue, &topo, None, &[]).expect("solver init");

        let sphere_center = Vec3::new(0.0, 0.25, 0.0);
        let sphere_r = 0.35_f32;
        let cfg = NeuralClothStepConfig {
            dt: 1.0 / 60.0,
            substeps: 2,
            iterations: 8,
            gravity: 9.81,
            floor_y: -1.0,
            sphere_pos_r: [sphere_center.x, sphere_center.y, sphere_center.z, sphere_r],
            sphere_vel_k: [0.0, 0.0, 0.0, 5.0e4],
            enable_self_contact: true,
            enable_ee: true,
            ..Default::default()
        };

        for _ in 0..30 {
            solver.step_gpu(device, queue, &cfg).expect("step_gpu");
        }

        let pos = solver.readback_positions(device, queue).expect("readback");
        assert_eq!(pos.len(), topo.num_verts as usize);

        let mut min_y = f32::INFINITY;
        for (i, p4) in pos.iter().enumerate() {
            assert!(
                p4[0].is_finite() && p4[1].is_finite() && p4[2].is_finite(),
                "non-finite vertex {i}: {p4:?}"
            );
            let p = Vec3::new(p4[0], p4[1], p4[2]);
            min_y = min_y.min(p.y);

            if topo.pinned[i] > 0.5 {
                let rest = Vec3::new(
                    topo.rest_pos[i][0],
                    topo.rest_pos[i][1],
                    topo.rest_pos[i][2],
                );
                assert!(
                    (p - rest).length() < 1.0e-4,
                    "pinned vertex {i} drifted: {p:?} vs {rest:?}"
                );
            } else {
                let dist_sphere = (p - sphere_center).length();
                assert!(
                    dist_sphere >= sphere_r - 1.0e-3,
                    "vertex {i} penetrated sphere: dist={dist_sphere} < r={sphere_r}"
                );
                assert!(p.y >= cfg.floor_y - 1.0e-4, "vertex {i} fell below floor");
            }
        }

        // Verify cloth draped significantly downward under gravity.
        assert!(
            min_y < 0.55,
            "expected cloth to drape downward under gravity from y=0.7, got min_y={min_y}"
        );
    }

    #[test]
    fn gpu_cloth_two_way_rigid_body_coupling() {
        let render_dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (render_dev.device(), render_dev.queue()) else {
            return;
        };

        let topo = NeuralClothMeshTopology::build_grid(
            9,
            9,
            1.2,
            1.2,
            Vec3::new(0.0, 0.8, 0.0),
            true,
            |i, j| j == 0 && (i == 0 || i == 8),
        );
        let rb = NeuralClothRigidBody::sphere(Vec3::new(0.0, 0.45, 0.0), 0.25, 2.0);
        let solver = NeuralClothGpuSolver::new(device, queue, &topo, None, &[rb])
            .expect("solver with rigid body");

        let cfg = NeuralClothStepConfig {
            dt: 1.0 / 60.0,
            substeps: 2,
            iterations: 6,
            floor_y: -0.5,
            enable_self_contact: false,
            ..Default::default()
        };
        for _ in 0..10 {
            solver.step_gpu(device, queue, &cfg).expect("step_gpu");
        }

        let bodies = solver
            .readback_rigid_bodies(device, queue)
            .expect("rb readback");
        assert_eq!(bodies.len(), 1);
        let p = bodies[0].pos_invm;
        assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
        assert!(
            p[1] < 0.45,
            "dynamic rigid body should fall under gravity, y={}",
            p[1]
        );
    }

    #[test]
    fn gpu_bake_mesh_sdf_closed_cube() {
        let render_dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (render_dev.device(), render_dev.queue()) else {
            return;
        };

        // Closed unit cube [-0.5, 0.5]^3 (12 triangles)
        let v = [
            Vec3::new(-0.5, -0.5, -0.5),
            Vec3::new(0.5, -0.5, -0.5),
            Vec3::new(0.5, 0.5, -0.5),
            Vec3::new(-0.5, 0.5, -0.5),
            Vec3::new(-0.5, -0.5, 0.5),
            Vec3::new(0.5, -0.5, 0.5),
            Vec3::new(0.5, 0.5, 0.5),
            Vec3::new(-0.5, 0.5, 0.5),
        ];
        let tris = [
            [v[0], v[2], v[1]],
            [v[0], v[3], v[2]],
            [v[4], v[5], v[6]],
            [v[4], v[6], v[7]],
            [v[0], v[1], v[5]],
            [v[0], v[5], v[4]],
            [v[2], v[3], v[7]],
            [v[2], v[7], v[6]],
            [v[0], v[4], v[7]],
            [v[0], v[7], v[3]],
            [v[1], v[2], v[6]],
            [v[1], v[6], v[5]],
        ];

        let res = 32_u32;
        let sdf = bake_mesh_sdf_gpu(device, queue, &tris, res, 0.5).expect("bake_mesh_sdf_gpu");
        let voxels = sdf.readback_voxels(device, queue).expect("readback_voxels");
        assert_eq!(voxels.len(), (res * res * res) as usize);

        let idx = |x: u32, y: u32, z: u32| -> usize { ((z * res + y) * res + x) as usize };
        let center = voxels[idx(res / 2, res / 2, res / 2)];
        let corner = voxels[idx(0, 0, 0)];

        assert!(
            center[3] < -0.3,
            "interior center voxel should have negative SDF near -0.5, got {}",
            center[3]
        );
        assert!(
            corner[3] > 0.3,
            "exterior corner voxel should have positive SDF, got {}",
            corner[3]
        );
        let n_len = Vec3::new(corner[0], corner[1], corner[2]).length();
        assert!(
            (n_len - 1.0).abs() < 0.05,
            "SDF normal not unit length: {n_len}"
        );
    }

    #[test]
    fn gpu_upsample_cage_smooth_interpolation() {
        let render_dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (render_dev.device(), render_dev.queue()) else {
            return;
        };

        // Coarse 2x2 quad cage
        let mut topo = NeuralClothMeshTopology::build_grid(
            2,
            2,
            2.0,
            2.0,
            Vec3::new(0.0, 1.0, 0.0),
            true,
            |_, _| true,
        );
        // Slightly elevate one corner so the quad has non-trivial curvature/tilt.
        topo.positions[3][1] = 1.4;

        let solver =
            NeuralClothGpuSolver::new(device, queue, &topo, None, &[]).expect("solver init");

        // Upsample to a 9x9 fine grid (81 vertices) using bilinear quad weights.
        let mut bindings = Vec::with_capacity(81);
        for j in 0..9 {
            let v = (j as f32) / 8.0;
            for i in 0..9 {
                let u = (i as f32) / 8.0;
                bindings.push(CageBinding {
                    idx: [0, 1, 2, 3],
                    w: [(1.0 - u) * (1.0 - v), u * (1.0 - v), (1.0 - u) * v, u * v],
                    offset: [0.0; 4],
                });
            }
        }

        let upsampled = solver
            .upsample_cage_gpu(device, queue, &bindings)
            .expect("upsample_cage_gpu");
        assert_eq!(upsampled.positions.len(), 81);
        assert_eq!(upsampled.normals.len(), 81);

        // Center vertex (u=0.5, v=0.5) should equal average of all 4 corners: y = (1+1+1+1.4)/4 = 1.1
        let center_p = upsampled.positions[4 * 9 + 4];
        assert!(
            (center_p[1] - 1.1).abs() < 1.0e-4
                && center_p[0].abs() < 1.0e-4
                && center_p[2].abs() < 1.0e-4,
            "unexpected center interpolated pos: {center_p:?}"
        );

        for n4 in &upsampled.normals {
            assert!(n4[0].is_finite() && n4[1].is_finite() && n4[2].is_finite());
            let len = Vec3::new(n4[0], n4[1], n4[2]).length();
            assert!((len - 1.0).abs() < 1.0e-3, "non-unit normal: {len}");
        }
    }

    #[test]
    fn trained_v3_weights_run_on_wgpu_metal() {
        let weights = NeuralClothWeights::trained_v3();
        assert_eq!(weights.values.len(), TINY_NEDO_V3_WEIGHT_COUNT);
        assert!(
            weights.values.iter().all(|w| w.is_finite()),
            "trained_v3 weights must all be finite"
        );

        let render_dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (render_dev.device(), render_dev.queue()) else {
            return;
        };

        let topo = NeuralClothMeshTopology::build_grid(
            13,
            13,
            1.4,
            1.4,
            Vec3::new(0.0, 0.7, 0.0),
            true,
            |i, j| j == 0 && (i == 0 || i == 12),
        );
        let solver = NeuralClothGpuSolver::new(device, queue, &topo, Some(&weights), &[])
            .expect("solver init with trained_v3 weights");

        let sphere_center = Vec3::new(0.0, 0.25, 0.0);
        let sphere_r = 0.35_f32;
        let cfg = NeuralClothStepConfig {
            dt: 1.0 / 60.0,
            substeps: 2,
            iterations: 8,
            gravity: 9.81,
            floor_y: -1.0,
            sphere_pos_r: [sphere_center.x, sphere_center.y, sphere_center.z, sphere_r],
            sphere_vel_k: [0.0, 0.0, 0.0, 5.0e4],
            enable_self_contact: true,
            enable_ee: true,
            ..Default::default()
        };

        for _ in 0..15 {
            solver.step_gpu(device, queue, &cfg).expect("step_gpu");
        }

        let pos = solver.readback_positions(device, queue).expect("readback");
        assert_eq!(pos.len(), topo.num_verts as usize);

        for (i, p4) in pos.iter().enumerate() {
            assert!(
                p4[0].is_finite() && p4[1].is_finite() && p4[2].is_finite(),
                "non-finite vertex {i}: {p4:?}"
            );
            let p = Vec3::new(p4[0], p4[1], p4[2]);
            if topo.pinned[i] > 0.5 {
                let rest = Vec3::new(
                    topo.rest_pos[i][0],
                    topo.rest_pos[i][1],
                    topo.rest_pos[i][2],
                );
                assert!(
                    (p - rest).length() < 1.0e-4,
                    "pinned vertex {i} drifted: {p:?} vs {rest:?}"
                );
            } else {
                let dist_sphere = (p - sphere_center).length();
                assert!(
                    dist_sphere >= sphere_r - 1.0e-3,
                    "vertex {i} penetrated sphere: dist={dist_sphere} < r={sphere_r}"
                );
                assert!(p.y >= cfg.floor_y - 1.0e-4, "vertex {i} fell below floor");
            }
        }
    }
}
