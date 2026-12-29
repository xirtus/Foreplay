// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Moonshot M6 (Kintsugi R2): Full zero-CPU GPU MovingMuscles solver.
// Exact 3x4 affine InnerRig::moves (active-bone compacted + exact KNEECAP = 0.55 slerp),
// exact f32 skinning weights (eliminating unorm16 taut bifurcation), register-resident
// 14-node polyline l0..l13 (zero Metal stack spills), hoisted-joint 30-iter Gauss-Seidel
// taut with bit-exact convergence early-out, batched 11-barrier all-joint MuscleRig::hold
// equilibrium (vs 124 barriers in v1), branch-safe Hill pace (zero div-by-zero at spd=-0.25),
// RISE/FALL temporal filter, Strand::shape, and PersonTensionMap 24-mode projection.
//
// Pass 1 (`muscles_read_step`, @workgroup_size(192), 1 workgroup per person):
//   - Bindings: 1 uniform + 8 storage buffers (8/8 SB, strictly <= wgpu::Limits::default()).
//   - Workgroup SRAM: 10,768 B (<= 10,922 B -> 3 concurrent threadgroups/core on Apple M5,
//     well under 16,384 B WebGPU default limit).
//   - All 11 workgroupBarrier() calls reside in statically uniform top-level control flow.
// Pass 2 (`muscles_project_tension`, @workgroup_size(32), 1 workgroup per person):
//   - Bindings: 1 uniform + 4 storage buffers (4/8 SB).
//   - Projects per-strand efforts to 24 modal tensions for direct binding into ResidentFleshBatchGpu.
//
// Zero ptr<storage, ...> params, zero reserved WGSL keywords, no shader-f16 required.

const RISE: f32 = 0.015;
const FALL: f32 = 0.050;
const HARDEST: f32 = 100.0;
const CUT: f32 = 60.0;
const TENDON_GIVE: f32 = 0.035;
const ROUNDING: f32 = 0.16;
const FASTEST: f32 = 10.0;
const HILL: f32 = 0.25;
const BLADE: f32 = 0.6;
const STRAIGHT: f32 = 14.0;
const ELBOW_POINT: f32 = 0.022;
const KNEECAP: f32 = 0.55;
const GRAVITY_Y: f32 = -9.81;
const RAD_TO_DEG: f32 = 57.29577951308232;

const RIG_HEADER_V4: u32 = 68u;

struct MuscleReadUniforms {
    n_people: u32,
    n_strands: u32,
    n_bones: u32,
    n_active_bones: u32,
    n_joints: u32,
    n_bodies: u32,
    rig_v4_stride: u32,
    head_v4_off: u32,
    n_modes: u32,
    has_modals: u32,
    dt: f32,
    inv_dt: f32,
    share_even: f32,
    use_pace: u32,
    _pad0: u32,
    _pad1: u32,
}; // 64 bytes

struct PersonReadCtrl {
    // Columns 0..2 of place.matrix3 in xyz; place.translation.(x, y, z) in w.
    place_c0: vec4<f32>,
    place_c1: vec4<f32>,
    place_c2: vec4<f32>,
    // Columns 0..2 of place.inverse().matrix3 in xyz; w unused.
    inv_c0: vec4<f32>,
    inv_c1: vec4<f32>,
    inv_c2: vec4<f32>,
    // x = hands[0], y = hands[1], z = feet_share[0], w = feet_share[1]
    load_h_f: vec4<f32>,
    // x = brace, y = weight_newtons, z = 0, w = 0
    load_misc: vec4<f32>,
    // x = rig_id, y = flags (bit 0 = has_load, bit 1 = has_feet, bit 2 = reset_req), z = 0, w = 0
    ctrl_u: vec4<u32>,
    // 18 groups * 2 sides = 36 floats packed as 9 vec4<f32>
    flex: array<vec4<f32>, 9>,
}; // 288 bytes

struct BoneAffine {
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
}; // 48 bytes

struct StrandGpuMeta {
    node_start: u32,
    node_len: u32,
    over_mask: u32,
    // bits 0..8: group, bit 8: side, bit 9: wraps, bit 10: is_triceps_brachii,
    // bit 11: is_lats, bits 12..15: scapula role (1=delts, 2=pecs, 3=traps, 4=serratus)
    flags_group_side: u32,
    length: f32,
    belly: f32,
    strength: f32,
    _pad: f32,
}; // 32 bytes

struct StrandNodeGpu {
    pos_x: f32,
    pos_y: f32,
    pos_z: f32,
    bones_u8: u32,
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
    // 16 joints packed as 8 pairs of unorm16 (even joint in low 16 bits, odd in high 16 bits)
    far_u16: array<u32, 8>,
}; // 64 bytes

struct BodyMassState {
    // xyz = previous world pos, w = valid (1.0 when initialized)
    prev_at: vec4<f32>,
    // xyz = previous world speed, w = has_speed (1.0 after >= 2 frames)
    prev_speed: vec4<f32>,
    // xyz = smoothed world acceleration clamped to HARDEST, w = 0.0
    quickens: vec4<f32>,
}; // 48 bytes

struct TensionEntry {
    strand: u32,
    coeff: f32,
}; // 8 bytes

// --- Pass 1 bindings: 1 uniform + 8 storage buffers (8/8 SB) ---
@group(0) @binding(0) var<uniform> u_m: MuscleReadUniforms;
@group(0) @binding(1) var<storage, read> m_pctrl: array<PersonReadCtrl>;
@group(0) @binding(2) var<storage, read> m_bones: array<BoneAffine>;
@group(0) @binding(3) var<storage, read> m_rig_data: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> m_strands: array<StrandGpuMeta>;
@group(0) @binding(5) var<storage, read> m_nodes: array<StrandNodeGpu>;
@group(0) @binding(6) var<storage, read_write> m_body_state: array<BodyMassState>;
@group(0) @binding(7) var<storage, read_write> m_state: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> m_thick_out: array<f32>;

// --- Workgroup SRAM: 10,768 B (<= 10,922 B -> 3 WG/core on M5, <= 16,384 B WebGPU default) ---
// Step A-C: sh_m0/m1/m2 hold exact 3x4 affine rows for <= 190 active bones + 2 kneecaps.
// Step D-E (after sh_m* are dead): reused strictly phase-disjointly for pulls/joints/reductions.
var<workgroup> sh_m0: array<vec4<f32>, 192>;         // 3,072 B
var<workgroup> sh_m1: array<vec4<f32>, 192>;         // 3,072 B
var<workgroup> sh_m2: array<vec4<f32>, 192>;         // 3,072 B
var<workgroup> sh_u32: array<u32, 192>;              //   768 B (pulls_bone / jid_pack / flags)
var<workgroup> sh_heads: array<vec4<f32>, 16>;       //   256 B
var<workgroup> sh_body_at: array<vec4<f32>, 16>;     //   256 B
var<workgroup> sh_quick_local: array<vec4<f32>, 16>; //   256 B
var<workgroup> sh_scalars: array<u32, 4>;            //    16 B

fn q_norm(q: vec4<f32>) -> vec4<f32> {
    let n2 = dot(q, q);
    if (n2 > 1e-12) {
        return q * inverseSqrt(n2);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}

fn mat3_to_quat(r0: vec3<f32>, r1: vec3<f32>, r2: vec3<f32>) -> vec4<f32> {
    let a = r0.x;
    let b = r1.y;
    let c = r2.z;
    var q: vec4<f32>;
    if (a + b + c > 0.0) {
        q = vec4<f32>(r2.y - r1.z, r0.z - r2.x, r1.x - r0.y, 1.0 + a + b + c);
    } else if (a >= b && a >= c) {
        q = vec4<f32>(1.0 + a - b - c, r0.y + r1.x, r0.z + r2.x, r2.y - r1.z);
    } else if (b >= c) {
        q = vec4<f32>(r0.y + r1.x, 1.0 + b - a - c, r1.z + r2.y, r0.z - r2.x);
    } else {
        q = vec4<f32>(r0.z + r2.x, r1.z + r2.y, 1.0 + c - a - b, r1.x - r0.y);
    }
    return q_norm(q);
}

fn slerp_identity(q_in: vec4<f32>, s: f32) -> vec4<f32> {
    var q = q_norm(q_in);
    var dot_v = q.w;
    if (dot_v < 0.0) {
        q = -q;
        dot_v = -dot_v;
    }
    if (dot_v > 0.9995) {
        let r = mix(vec4<f32>(0.0, 0.0, 0.0, 1.0), q, s);
        return q_norm(r);
    }
    let theta = acos(clamp(dot_v, -1.0, 1.0));
    let sin_t = sin(theta);
    let w0 = sin((1.0 - s) * theta) / sin_t;
    let w1 = sin(s * theta) / sin_t;
    return q_norm(vec4<f32>(q.x * w1, q.y * w1, q.z * w1, w0 + q.w * w1));
}

fn clamp_len_max(v: vec3<f32>, lim: f32) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > lim * lim) {
        return v * (lim * inverseSqrt(max(l2, 1e-30)));
    }
    return v;
}

fn normalize_or_zero(v: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-24) {
        return v * inverseSqrt(l2);
    }
    return vec3<f32>(0.0);
}

fn angle_between_deg(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let denom = sqrt(dot(a, a) * dot(b, b));
    if (denom <= 1e-20) {
        return 0.0;
    }
    return acos(clamp(dot(a, b) / denom, -1.0, 1.0)) * RAD_TO_DEG;
}

fn bit_set_256(lo: vec4<u32>, hi: vec4<u32>, bit_idx: u32) -> bool {
    let word_idx = bit_idx >> 5u;
    var word = 0u;
    if (word_idx < 4u) {
        if (word_idx == 0u) {
            word = lo.x;
        } else if (word_idx == 1u) {
            word = lo.y;
        } else if (word_idx == 2u) {
            word = lo.z;
        } else {
            word = lo.w;
        }
    } else if (word_idx < 8u) {
        let w2 = word_idx - 4u;
        if (w2 == 0u) {
            word = hi.x;
        } else if (w2 == 1u) {
            word = hi.y;
        } else if (w2 == 2u) {
            word = hi.z;
        } else {
            word = hi.w;
        }
    }
    return ((word >> (bit_idx & 31u)) & 1u) != 0u;
}

fn rig_u32_at(base_v4: u32, idx: u32) -> u32 {
    let v = m_rig_data[base_v4 + (idx >> 2u)];
    let comp = idx & 3u;
    if (comp == 0u) {
        return v.x;
    }
    if (comp == 1u) {
        return v.y;
    }
    if (comp == 2u) {
        return v.z;
    }
    return v.w;
}

fn shape_muscle(stretch: f32, effort: f32, belly: f32) -> vec4<f32> {
    let red_len = clamp(1.0 + (stretch - 1.0 - TENDON_GIVE * effort) / max(belly, 1e-4), 0.6, 1.5);
    let thick = pow(red_len, -0.7) * (1.0 + ROUNDING * effort);
    return vec4<f32>(stretch, effort, thick, 0.0);
}

fn bone_head_posed(bone_base: u32, rig_base: u32, b: u32) -> vec3<f32> {
    let m = m_bones[bone_base + b];
    let rh = bitcast<vec4<f32>>(m_rig_data[rig_base + u_m.head_v4_off + b]).xyz;
    let p4 = vec4<f32>(rh, 1.0);
    return vec3<f32>(dot(m.r0, p4), dot(m.r1, p4), dot(m.r2, p4));
}

fn skin_node(node_idx: u32) -> vec3<f32> {
    let nd = m_nodes[node_idx];
    let p4 = vec4<f32>(nd.pos_x, nd.pos_y, nd.pos_z, 1.0);
    let b0 = nd.bones_u8 & 0xffu;
    var r0 = sh_m0[b0] * nd.w0;
    var r1 = sh_m1[b0] * nd.w0;
    var r2 = sh_m2[b0] * nd.w0;
    if (nd.w1 > 0.0) {
        let b1 = (nd.bones_u8 >> 8u) & 0xffu;
        r0 = r0 + sh_m0[b1] * nd.w1;
        r1 = r1 + sh_m1[b1] * nd.w1;
        r2 = r2 + sh_m2[b1] * nd.w1;
    }
    if (nd.w2 > 0.0) {
        let b2 = (nd.bones_u8 >> 16u) & 0xffu;
        r0 = r0 + sh_m0[b2] * nd.w2;
        r1 = r1 + sh_m1[b2] * nd.w2;
        r2 = r2 + sh_m2[b2] * nd.w2;
    }
    if (nd.w3 > 0.0) {
        let b3 = (nd.bones_u8 >> 24u) & 0xffu;
        r0 = r0 + sh_m0[b3] * nd.w3;
        r1 = r1 + sh_m1[b3] * nd.w3;
        r2 = r2 + sh_m2[b3] * nd.w3;
    }
    return vec3<f32>(dot(r0, p4), dot(r1, p4), dot(r2, p4));
}

fn taut_node(
    prev_p: vec3<f32>,
    cur_p: vec3<f32>,
    next_p: vec3<f32>,
    n_over: u32,
    jp0: vec3<f32>,
    jp1: vec3<f32>,
    jp2: vec3<f32>,
    jp3: vec3<f32>,
) -> vec4<f32> {
    let mid = (prev_p + next_p) * 0.5;
    let to_p = cur_p + (mid - cur_p) * 1.6;
    let dt0 = jp0 - to_p;
    let dc0 = jp0 - cur_p;
    var d_to = dot(dt0, dt0);
    var d_cur = dot(dc0, dc0);
    if (n_over > 1u) {
        let dt1 = jp1 - to_p;
        let dc1 = jp1 - cur_p;
        d_to = min(d_to, dot(dt1, dt1));
        d_cur = min(d_cur, dot(dc1, dc1));
        if (n_over > 2u) {
            let dt2 = jp2 - to_p;
            let dc2 = jp2 - cur_p;
            d_to = min(d_to, dot(dt2, dt2));
            d_cur = min(d_cur, dot(dc2, dc2));
            if (n_over > 3u) {
                let dt3 = jp3 - to_p;
                let dc3 = jp3 - cur_p;
                d_to = min(d_to, dot(dt3, dt3));
                d_cur = min(d_cur, dot(dc3, dc3));
            }
        }
    }
    if (d_to > d_cur) {
        return vec4<f32>(to_p, 1.0);
    }
    return vec4<f32>(cur_p, 0.0);
}

fn node_far(node_idx: u32, k: u32) -> f32 {
    let pair = unpack2x16unorm(m_nodes[node_idx].far_u16[k >> 1u]);
    return select(pair.x, pair.y, (k & 1u) != 0u);
}

fn strand_lever(
    ns: u32,
    n_len: u32,
    k: u32,
    at_j: vec3<f32>,
    axis: vec3<f32>,
    l0: vec3<f32>,
    l1: vec3<f32>,
    l2: vec3<f32>,
    l3: vec3<f32>,
    l4: vec3<f32>,
    l5: vec3<f32>,
    l6: vec3<f32>,
    l7: vec3<f32>,
    l8: vec3<f32>,
    l9: vec3<f32>,
    l10: vec3<f32>,
    l11: vec3<f32>,
    l12: vec3<f32>,
    l13: vec3<f32>,
) -> f32 {
    var prev_g = cross(axis, l0 - at_j) * node_far(ns, k);
    var cur_g = cross(axis, l1 - at_j) * node_far(ns + 1u, k);
    var lev = dot(normalize_or_zero(l0 - l1), cur_g - prev_g);
    prev_g = cur_g;
    if (n_len > 2u) {
        cur_g = cross(axis, l2 - at_j) * node_far(ns + 2u, k);
        lev = lev + dot(normalize_or_zero(l1 - l2), cur_g - prev_g);
        prev_g = cur_g;
    }
    if (n_len > 3u) {
        cur_g = cross(axis, l3 - at_j) * node_far(ns + 3u, k);
        lev = lev + dot(normalize_or_zero(l2 - l3), cur_g - prev_g);
        prev_g = cur_g;
    }
    if (n_len > 4u) {
        cur_g = cross(axis, l4 - at_j) * node_far(ns + 4u, k);
        lev = lev + dot(normalize_or_zero(l3 - l4), cur_g - prev_g);
        prev_g = cur_g;
    }
    if (n_len > 5u) {
        cur_g = cross(axis, l5 - at_j) * node_far(ns + 5u, k);
        lev = lev + dot(normalize_or_zero(l4 - l5), cur_g - prev_g);
        prev_g = cur_g;
    }
    if (n_len > 6u) {
        cur_g = cross(axis, l6 - at_j) * node_far(ns + 6u, k);
        lev = lev + dot(normalize_or_zero(l5 - l6), cur_g - prev_g);
        prev_g = cur_g;
    }
    if (n_len > 7u) {
        cur_g = cross(axis, l7 - at_j) * node_far(ns + 7u, k);
        lev = lev + dot(normalize_or_zero(l6 - l7), cur_g - prev_g);
        prev_g = cur_g;
    }
    if (n_len > 8u) {
        cur_g = cross(axis, l8 - at_j) * node_far(ns + 8u, k);
        lev = lev + dot(normalize_or_zero(l7 - l8), cur_g - prev_g);
        prev_g = cur_g;
    }
    if (n_len > 9u) {
        cur_g = cross(axis, l9 - at_j) * node_far(ns + 9u, k);
        lev = lev + dot(normalize_or_zero(l8 - l9), cur_g - prev_g);
        prev_g = cur_g;
    }
    if (n_len > 10u) {
        cur_g = cross(axis, l10 - at_j) * node_far(ns + 10u, k);
        lev = lev + dot(normalize_or_zero(l9 - l10), cur_g - prev_g);
        prev_g = cur_g;
    }
    if (n_len > 11u) {
        cur_g = cross(axis, l11 - at_j) * node_far(ns + 11u, k);
        lev = lev + dot(normalize_or_zero(l10 - l11), cur_g - prev_g);
        prev_g = cur_g;
    }
    if (n_len > 12u) {
        cur_g = cross(axis, l12 - at_j) * node_far(ns + 12u, k);
        lev = lev + dot(normalize_or_zero(l11 - l12), cur_g - prev_g);
        prev_g = cur_g;
    }
    if (n_len > 13u) {
        cur_g = cross(axis, l13 - at_j) * node_far(ns + 13u, k);
        lev = lev + dot(normalize_or_zero(l12 - l13), cur_g - prev_g);
    }
    return lev;
}

fn read_flex(p: u32, group_i: u32, side_i: u32) -> f32 {
    let idx = group_i * 2u + side_i;
    let v = m_pctrl[p].flex[idx >> 2u];
    let comp = idx & 3u;
    if (comp == 0u) {
        return v.x;
    }
    if (comp == 1u) {
        return v.y;
    }
    if (comp == 2u) {
        return v.z;
    }
    return v.w;
}

fn place_point(p: u32, pt: vec3<f32>) -> vec3<f32> {
    let c0 = m_pctrl[p].place_c0;
    let c1 = m_pctrl[p].place_c1;
    let c2 = m_pctrl[p].place_c2;
    return c0.xyz * pt.x + c1.xyz * pt.y + c2.xyz * pt.z + vec3<f32>(c0.w, c1.w, c2.w);
}

fn place_inv_vec(p: u32, v: vec3<f32>) -> vec3<f32> {
    let c0 = m_pctrl[p].inv_c0.xyz;
    let c1 = m_pctrl[p].inv_c1.xyz;
    let c2 = m_pctrl[p].inv_c2.xyz;
    return c0 * v.x + c1 * v.y + c2 * v.z;
}

@compute @workgroup_size(192)
fn muscles_read_step(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let p = wid.x;
    if (p >= u_m.n_people) {
        return;
    }

    let ctrl_u = m_pctrl[p].ctrl_u;
    let rig_id = ctrl_u.x;
    let flags = ctrl_u.y;
    let has_ld = (flags & 1u) != 0u;
    let has_feet = (flags & 2u) != 0u;
    let reset_req = (flags & 4u) != 0u;

    let rig_base = rig_id * u_m.rig_v4_stride;
    let bone_base = p * u_m.n_bones;
    let body_base = p * u_m.n_bodies;
    let strand_base = p * u_m.n_strands;
    let n_act = u_m.n_active_bones;

    // --- Step A1: Exact 3x4 affine moves[ai] = mats[orig_b] * undo[orig_b] (1 pass, <= 190 active bones) ---
    if (lid.x < n_act) {
        let orig_b = rig_u32_at(rig_base + RIG_HEADER_V4 + 3u * n_act, lid.x);
        let a = m_bones[bone_base + orig_b];
        let b0 = bitcast<vec4<f32>>(m_rig_data[rig_base + RIG_HEADER_V4 + lid.x]);
        let b1 = bitcast<vec4<f32>>(m_rig_data[rig_base + RIG_HEADER_V4 + n_act + lid.x]);
        let b2 = bitcast<vec4<f32>>(m_rig_data[rig_base + RIG_HEADER_V4 + 2u * n_act + lid.x]);
        sh_m0[lid.x] = a.r0.x * b0 + a.r0.y * b1 + a.r0.z * b2 + vec4<f32>(0.0, 0.0, 0.0, a.r0.w);
        sh_m1[lid.x] = a.r1.x * b0 + a.r1.y * b1 + a.r1.z * b2 + vec4<f32>(0.0, 0.0, 0.0, a.r1.w);
        sh_m2[lid.x] = a.r2.x * b0 + a.r2.y * b1 + a.r2.z * b2 + vec4<f32>(0.0, 0.0, 0.0, a.r2.w);
    }
    workgroupBarrier(); // Barrier #1

    // --- Step A2: Exact 3x4 kneecap slerp moves, joint heads, and body weights_at in parallel ---
    if (lid.x < 2u) {
        let kv_u = m_rig_data[rig_base + lid.x];
        let knee_pos = vec3<f32>(bitcast<f32>(kv_u.x), bitcast<f32>(kv_u.y), bitcast<f32>(kv_u.z));
        let pair_b = kv_u.w;
        let thigh_a = pair_b & 0xffffu;
        let shin_a = pair_b >> 16u;
        let t0 = sh_m0[thigh_a];
        let t1 = sh_m1[thigh_a];
        let t2 = sh_m2[thigh_a];
        let s0 = sh_m0[shin_a].xyz;
        let s1 = sh_m1[shin_a].xyz;
        let s2 = sh_m2[shin_a].xyz;
        let mr0 = t0.x * s0 + t1.x * s1 + t2.x * s2;
        let mr1 = t0.y * s0 + t1.y * s1 + t2.y * s2;
        let mr2 = t0.z * s0 + t1.z * s1 + t2.z * s2;
        let q_bent = mat3_to_quat(mr0, mr1, mr2);
        let qp = slerp_identity(q_bent, KNEECAP);
        let x2 = qp.x + qp.x;
        let y2 = qp.y + qp.y;
        let z2 = qp.z + qp.z;
        let xx = qp.x * x2;
        let yy = qp.y * y2;
        let zz = qp.z * z2;
        let xy = qp.x * y2;
        let xz = qp.x * z2;
        let yz = qp.y * z2;
        let wx = qp.w * x2;
        let wy = qp.w * y2;
        let wz = qp.w * z2;
        let p0 = vec3<f32>(1.0 - (yy + zz), xy - wz, xz + wy);
        let p1 = vec3<f32>(xy + wz, 1.0 - (xx + zz), yz - wx);
        let p2 = vec3<f32>(xz - wy, yz + wx, 1.0 - (xx + yy));
        let tp = knee_pos - vec3<f32>(dot(p0, knee_pos), dot(p1, knee_pos), dot(p2, knee_pos));
        let pr0 = vec4<f32>(p0, tp.x);
        let pr1 = vec4<f32>(p1, tp.y);
        let pr2 = vec4<f32>(p2, tp.z);
        let dst = n_act + lid.x;
        sh_m0[dst] = t0.x * pr0 + t0.y * pr1 + t0.z * pr2 + vec4<f32>(0.0, 0.0, 0.0, t0.w);
        sh_m1[dst] = t1.x * pr0 + t1.y * pr1 + t1.z * pr2 + vec4<f32>(0.0, 0.0, 0.0, t1.w);
        sh_m2[dst] = t2.x * pr0 + t2.y * pr1 + t2.z * pr2 + vec4<f32>(0.0, 0.0, 0.0, t2.w);
    } else if (lid.x >= 2u && lid.x < 2u + u_m.n_joints) {
        let k = lid.x - 2u;
        let j_bone = m_rig_data[rig_base + 20u + k].x;
        sh_heads[k] = vec4<f32>(bone_head_posed(bone_base, rig_base, j_bone), 0.0);
    } else if (lid.x >= 20u && lid.x < 20u + u_m.n_bodies) {
        let mb = lid.x - 20u;
        let binfo = m_rig_data[rig_base + 4u + mb];
        let frac = bitcast<f32>(binfo.y);
        let b_from = binfo.z;
        let b_to = binfo.w;
        let p_from = bone_head_posed(bone_base, rig_base, b_from);
        let p_to = bone_head_posed(bone_base, rig_base, b_to);
        sh_body_at[mb] = vec4<f32>(mix(p_from, p_to, frac), 0.0);
    }
    workgroupBarrier(); // Barrier #2

    // --- Step B1: Check fresh / cut / dt==0 keep_prev ---
    if (lid.x == 0u) {
        let at0 = place_point(p, sh_body_at[0].xyz);
        let bs0 = m_body_state[body_base];
        let dt_ok = (u_m.dt >= 1e-5) && (u_m.dt <= 0.25);
        let prev_ok = (bs0.prev_at.w > 0.5) && (!reset_req);
        let dist = length(at0 - bs0.prev_at.xyz);
        let is_fresh = (!prev_ok) || (!dt_ok) || (dist > CUT * u_m.dt);
        let keep_prev = is_fresh && prev_ok && (u_m.dt == 0.0);
        sh_scalars[0] = select(0u, 1u, is_fresh);
        sh_scalars[1] = select(0u, 1u, keep_prev);
        sh_scalars[2] = 0u;
    }
    workgroupBarrier(); // Barrier #3

    let is_fresh_b = sh_scalars[0] != 0u;
    let keep_prev = sh_scalars[1] != 0u;

    // --- Step B2: Update BodyMassState and pose-local felt quickens ---
    if (!keep_prev && lid.x < u_m.n_bodies) {
        let mb = lid.x;
        let idx = body_base + mb;
        let at_now = place_point(p, sh_body_at[mb].xyz);
        var bs = m_body_state[idx];
        if (is_fresh_b) {
            bs.prev_at = vec4<f32>(at_now, 1.0);
            bs.prev_speed = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            bs.quickens = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            m_body_state[idx] = bs;
            sh_quick_local[mb] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        } else {
            let vel_now = (at_now - bs.prev_at.xyz) * u_m.inv_dt;
            if (bs.prev_speed.w > 0.5) {
                let acc_raw = (vel_now - bs.prev_speed.xyz) * u_m.inv_dt;
                let acc_sm = clamp_len_max(mix(bs.quickens.xyz, acc_raw, u_m.share_even), HARDEST);
                bs.quickens = vec4<f32>(acc_sm, 0.0);
            }
            bs.prev_at = vec4<f32>(at_now, 1.0);
            bs.prev_speed = vec4<f32>(vel_now, 1.0);
            m_body_state[idx] = bs;
            sh_quick_local[mb] = vec4<f32>(place_inv_vec(p, bs.quickens.xyz), 0.0);
        }
    }

    // --- Step C: Register-resident polyline skinning + hoisted-joint early-out taut ---
    var l0 = vec3<f32>(0.0);
    var l1 = vec3<f32>(0.0);
    var l2 = vec3<f32>(0.0);
    var l3 = vec3<f32>(0.0);
    var l4 = vec3<f32>(0.0);
    var l5 = vec3<f32>(0.0);
    var l6 = vec3<f32>(0.0);
    var l7 = vec3<f32>(0.0);
    var l8 = vec3<f32>(0.0);
    var l9 = vec3<f32>(0.0);
    var l10 = vec3<f32>(0.0);
    var l11 = vec3<f32>(0.0);
    var l12 = vec3<f32>(0.0);
    var l13 = vec3<f32>(0.0);
    var n_len: u32 = 0u;
    var st_info = StrandGpuMeta(0u, 0u, 0u, 0u, 1.0, 0.5, 1.0, 0.0);
    var my_stretch: f32 = 1.0;

    if (!keep_prev && lid.x < u_m.n_strands) {
        st_info = m_strands[rig_id * u_m.n_strands + lid.x];
        n_len = min(st_info.node_len, 14u);
        let ns = st_info.node_start;
        l0 = skin_node(ns);
        l1 = skin_node(ns + 1u);
        if (n_len > 2u) { l2 = skin_node(ns + 2u); }
        if (n_len > 3u) { l3 = skin_node(ns + 3u); }
        if (n_len > 4u) { l4 = skin_node(ns + 4u); }
        if (n_len > 5u) { l5 = skin_node(ns + 5u); }
        if (n_len > 6u) { l6 = skin_node(ns + 6u); }
        if (n_len > 7u) { l7 = skin_node(ns + 7u); }
        if (n_len > 8u) { l8 = skin_node(ns + 8u); }
        if (n_len > 9u) { l9 = skin_node(ns + 9u); }
        if (n_len > 10u) { l10 = skin_node(ns + 10u); }
        if (n_len > 11u) { l11 = skin_node(ns + 11u); }
        if (n_len > 12u) { l12 = skin_node(ns + 12u); }
        if (n_len > 13u) { l13 = skin_node(ns + 13u); }

        let wraps = (st_info.flags_group_side & 512u) != 0u;
        if (!wraps && st_info.over_mask != 0u && n_len > 2u) {
            var om = st_info.over_mask;
            var n_over = 0u;
            var jp0 = vec3<f32>(0.0);
            var jp1 = vec3<f32>(0.0);
            var jp2 = vec3<f32>(0.0);
            var jp3 = vec3<f32>(0.0);
            if (om != 0u) {
                let j = countTrailingZeros(om);
                om = om & (om - 1u);
                jp0 = sh_heads[j].xyz;
                n_over = 1u;
            }
            if (om != 0u) {
                let j = countTrailingZeros(om);
                om = om & (om - 1u);
                jp1 = sh_heads[j].xyz;
                n_over = 2u;
            }
            if (om != 0u) {
                let j = countTrailingZeros(om);
                om = om & (om - 1u);
                jp2 = sh_heads[j].xyz;
                n_over = 3u;
            }
            if (om != 0u) {
                let j = countTrailingZeros(om);
                om = om & (om - 1u);
                jp3 = sh_heads[j].xyz;
                n_over = 4u;
            }
            for (var iter = 0u; iter < 30u; iter = iter + 1u) {
                var moved = 0.0;
                let r1 = taut_node(l0, l1, l2, n_over, jp0, jp1, jp2, jp3);
                l1 = r1.xyz;
                moved = moved + r1.w;
                if (n_len > 3u) {
                    let r2 = taut_node(l1, l2, l3, n_over, jp0, jp1, jp2, jp3);
                    l2 = r2.xyz;
                    moved = moved + r2.w;
                }
                if (n_len > 4u) {
                    let r3 = taut_node(l2, l3, l4, n_over, jp0, jp1, jp2, jp3);
                    l3 = r3.xyz;
                    moved = moved + r3.w;
                }
                if (n_len > 5u) {
                    let r4 = taut_node(l3, l4, l5, n_over, jp0, jp1, jp2, jp3);
                    l4 = r4.xyz;
                    moved = moved + r4.w;
                }
                if (n_len > 6u) {
                    let r5 = taut_node(l4, l5, l6, n_over, jp0, jp1, jp2, jp3);
                    l5 = r5.xyz;
                    moved = moved + r5.w;
                }
                if (n_len > 7u) {
                    let r6 = taut_node(l5, l6, l7, n_over, jp0, jp1, jp2, jp3);
                    l6 = r6.xyz;
                    moved = moved + r6.w;
                }
                if (n_len > 8u) {
                    let r7 = taut_node(l6, l7, l8, n_over, jp0, jp1, jp2, jp3);
                    l7 = r7.xyz;
                    moved = moved + r7.w;
                }
                if (n_len > 9u) {
                    let r8 = taut_node(l7, l8, l9, n_over, jp0, jp1, jp2, jp3);
                    l8 = r8.xyz;
                    moved = moved + r8.w;
                }
                if (n_len > 10u) {
                    let r9 = taut_node(l8, l9, l10, n_over, jp0, jp1, jp2, jp3);
                    l9 = r9.xyz;
                    moved = moved + r9.w;
                }
                if (n_len > 11u) {
                    let r10 = taut_node(l9, l10, l11, n_over, jp0, jp1, jp2, jp3);
                    l10 = r10.xyz;
                    moved = moved + r10.w;
                }
                if (n_len > 12u) {
                    let r11 = taut_node(l10, l11, l12, n_over, jp0, jp1, jp2, jp3);
                    l11 = r11.xyz;
                    moved = moved + r11.w;
                }
                if (n_len > 13u) {
                    let r12 = taut_node(l11, l12, l13, n_over, jp0, jp1, jp2, jp3);
                    l12 = r12.xyz;
                    moved = moved + r12.w;
                }
                if (moved == 0.0) {
                    break;
                }
            }
        }

        var total_len = length(l1 - l0);
        if (n_len > 2u) { total_len = total_len + length(l2 - l1); }
        if (n_len > 3u) { total_len = total_len + length(l3 - l2); }
        if (n_len > 4u) { total_len = total_len + length(l4 - l3); }
        if (n_len > 5u) { total_len = total_len + length(l5 - l4); }
        if (n_len > 6u) { total_len = total_len + length(l6 - l5); }
        if (n_len > 7u) { total_len = total_len + length(l7 - l6); }
        if (n_len > 8u) { total_len = total_len + length(l8 - l7); }
        if (n_len > 9u) { total_len = total_len + length(l9 - l8); }
        if (n_len > 10u) { total_len = total_len + length(l10 - l9); }
        if (n_len > 11u) { total_len = total_len + length(l11 - l10); }
        if (n_len > 12u) { total_len = total_len + length(l12 - l11); }
        if (n_len > 13u) { total_len = total_len + length(l13 - l12); }
        my_stretch = total_len / max(st_info.length, 1e-6);
    }
    workgroupBarrier(); // Barrier #4 (sh_m0/m1/m2 are now free for Step D-E)

    // --- Step D1: Pulls and ground reaction forces (lid.x == 0) -> sh_m1[0..20], sh_m2[0..20], sh_u32[0..20] ---
    if (has_ld && !keep_prev && lid.x == 0u) {
        let load_hf = m_pctrl[p].load_h_f;
        let load_m = m_pctrl[p].load_misc;
        let brace_lim = max(load_m.x, 0.0);
        let weight_n = load_m.y;
        let mass_kg = weight_n / 9.81;
        let inv_weight = 1.0 / max(weight_n, 1e-6);

        var n_pulls: u32 = 0u;
        var centre = vec3<f32>(0.0);
        var heavy = 0.0;
        var total_f = vec3<f32>(0.0);

        for (var mb = 0u; mb < u_m.n_bodies; mb = mb + 1u) {
            let binfo = m_rig_data[rig_base + 4u + mb];
            let b_share = bitcast<f32>(binfo.x);
            let b_from = binfo.z;
            let b_pos = sh_body_at[mb].xyz;
            let felt_b = vec3<f32>(0.0, GRAVITY_Y, 0.0) - sh_quick_local[mb].xyz;
            let f_vec = felt_b * (b_share * mass_kg);
            sh_m1[n_pulls] = vec4<f32>(b_pos, 0.0);
            sh_m2[n_pulls] = vec4<f32>(f_vec, 0.0);
            sh_u32[n_pulls] = b_from;
            n_pulls = n_pulls + 1u;
            centre = centre + b_pos * b_share;
            heavy = heavy + b_share;
            total_f = total_f + f_vec;
        }

        let fh_u = m_rig_data[rig_base + 2u];
        let hbi_u = m_rig_data[rig_base + 3u];

        var g_pos: array<vec3<f32>, 4>;
        var g_bone: array<u32, 4>;
        var g_down: array<f32, 4>;
        var n_ground: u32 = 0u;
        var g_hand_down = 0.0;

        for (var hs = 0u; hs < 2u; hs = hs + 1u) {
            let h_pair = select(fh_u.z, fh_u.w, hs != 0u);
            let h0 = h_pair & 0xffffu;
            let h1 = h_pair >> 16u;
            let kg = select(load_hf.x, load_hf.y, hs != 0u);
            let p_h0 = bone_head_posed(bone_base, rig_base, h0);
            let p_h1 = bone_head_posed(bone_base, rig_base, h1);
            if (kg < 0.0) {
                g_pos[n_ground] = mix(p_h0, p_h1, 0.4);
                g_bone[n_ground] = h0;
                g_down[n_ground] = -kg * 9.81;
                g_hand_down = g_hand_down + (-kg * 9.81);
                n_ground = n_ground + 1u;
            } else {
                let hb_idx = select(hbi_u.x, hbi_u.y, hs != 0u);
                var q_h = vec3<f32>(0.0);
                if (hb_idx < u_m.n_bodies) {
                    q_h = sh_quick_local[hb_idx].xyz;
                }
                let felt_h = vec3<f32>(0.0, GRAVITY_Y, 0.0) - q_h;
                let f_vec = felt_h * kg;
                sh_m1[n_pulls] = vec4<f32>(p_h1, 0.0);
                sh_m2[n_pulls] = vec4<f32>(f_vec, 0.0);
                sh_u32[n_pulls] = h0;
                n_pulls = n_pulls + 1u;
                let h_share = kg * 9.81 * inv_weight;
                centre = centre + p_h1 * h_share;
                heavy = heavy + h_share;
                total_f = total_f + f_vec;
            }
        }

        centre = centre / max(heavy, 1e-6);
        let left_n = max(-total_f.y - g_hand_down, 0.0);

        let f0_a = bone_head_posed(bone_base, rig_base, fh_u.x & 0xffffu);
        let f0_b = bone_head_posed(bone_base, rig_base, fh_u.x >> 16u);
        let f1_a = bone_head_posed(bone_base, rig_base, fh_u.y & 0xffffu);
        let f1_b = bone_head_posed(bone_base, rig_base, fh_u.y >> 16u);
        let low_y = min(min(f0_a.y, f0_b.y), min(f1_a.y, f1_b.y));

        let middle = centre;
        let push = clamp_len_max(vec3<f32>(-total_f.x, 0.0, -total_f.z), max(-total_f.y, 0.0));
        if (total_f.y < -0.2 * weight_n) {
            centre = centre - push * ((centre.y - low_y) / (-total_f.y));
        }

        var share_f = vec2<f32>(load_hf.z, load_hf.w);
        if (!has_feet) {
            let d0 = 1.0 - clamp((min(f0_a.y, f0_b.y) - low_y) / 0.04, 0.0, 1.0);
            let m0 = (f0_a + f0_b) * 0.5 - centre;
            let n0 = d0 / (length(vec2<f32>(m0.x, m0.z)) + 0.03);
            let d1 = 1.0 - clamp((min(f1_a.y, f1_b.y) - low_y) / 0.04, 0.0, 1.0);
            let m1 = (f1_a + f1_b) * 0.5 - centre;
            let n1 = d1 / (length(vec2<f32>(m1.x, m1.z)) + 0.03);
            let denom_f = max(n0 + n1, 1e-6);
            share_f = vec2<f32>(n0 / denom_f, n1 / denom_f);
        }

        let along0 = f0_b - f0_a;
        let t_f0 = clamp(dot(centre - f0_a, along0) / max(dot(along0, along0), 1e-6), 0.2, 1.0);
        g_pos[n_ground] = f0_a + along0 * t_f0;
        g_bone[n_ground] = fh_u.x & 0xffffu;
        g_down[n_ground] = left_n * share_f.x;
        n_ground = n_ground + 1u;

        let along1 = f1_b - f1_a;
        let t_f1 = clamp(dot(centre - f1_a, along1) / max(dot(along1, along1), 1e-6), 0.2, 1.0);
        g_pos[n_ground] = f1_a + along1 * t_f1;
        g_bone[n_ground] = fh_u.y & 0xffffu;
        g_down[n_ground] = left_n * share_f.y;
        n_ground = n_ground + 1u;

        var sw: array<vec3<f32>, 4>;
        var rest_sw = vec3<f32>(0.0);
        var down_sum = 0.0;
        for (var gi = 0u; gi < n_ground; gi = gi + 1u) {
            let to_mid = middle - g_pos[gi];
            let dir_sw = vec3<f32>(to_mid.x, 0.0, to_mid.z) / max(to_mid.y, 0.1);
            let s_vec = clamp_len_max(dir_sw, brace_lim) * g_down[gi];
            sw[gi] = s_vec;
            rest_sw = rest_sw + s_vec;
            down_sum = down_sum + g_down[gi];
        }
        let down_clamped = max(down_sum, 1.0);
        for (var gi = 0u; gi < n_ground; gi = gi + 1u) {
            let s_adj = sw[gi] + (push - rest_sw) * (g_down[gi] / down_clamped);
            sh_m1[n_pulls] = vec4<f32>(g_pos[gi], 0.0);
            sh_m2[n_pulls] = vec4<f32>(vec3<f32>(0.0, g_down[gi], 0.0) + s_adj, 0.0);
            sh_u32[n_pulls] = g_bone[gi];
            n_pulls = n_pulls + 1u;
        }
        sh_scalars[2] = n_pulls;
    }
    workgroupBarrier(); // Barrier #5

    // --- Step D2: Per-joint torque, locked, axis, ext -> sh_m0[0..16] (axis,need), sh_m0[16..32] (ext) ---
    if (lid.x < u_m.n_joints) {
        let k = lid.x;
        if (has_ld && !keep_prev) {
            let at_j = sh_heads[k].xyz;
            let bmask_lo = m_rig_data[rig_base + 36u + k * 2u];
            let bmask_hi = m_rig_data[rig_base + 36u + k * 2u + 1u];
            var turn = vec3<f32>(0.0);
            let np = sh_scalars[2];
            for (var pi = 0u; pi < np; pi = pi + 1u) {
                let pb = sh_u32[pi];
                if (bit_set_256(bmask_lo, bmask_hi, pb)) {
                    turn = turn + cross(sh_m1[pi].xyz - at_j, sh_m2[pi].xyz);
                }
            }
            let need = length(turn);
            let jinfo = m_rig_data[rig_base + 20u + k];
            let bends_bone = jinfo.y;
            let bends_code = jinfo.z;
            var bends_dir = vec3<f32>(0.0);
            if (bends_code != 0u) {
                let mb = m_bones[bone_base + bends_bone];
                if (bends_code == 1u) {
                    bends_dir = vec3<f32>(mb.r0.x, mb.r1.x, mb.r2.x);
                } else if (bends_code == 2u) {
                    bends_dir = vec3<f32>(-mb.r0.y, -mb.r1.y, -mb.r2.y);
                } else {
                    bends_dir = vec3<f32>(mb.r0.y, mb.r1.y, mb.r2.y);
                }
            }
            var is_locked = false;
            if (bends_code != 0u && k > 0u && k + 1u < u_m.n_joints) {
                let u_seg = sh_heads[k].xyz - sh_heads[k - 1u].xyz;
                let v_seg = sh_heads[k + 1u].xyz - sh_heads[k].xyz;
                if (angle_between_deg(u_seg, v_seg) < STRAIGHT && dot(turn, bends_dir) < 0.0) {
                    is_locked = true;
                }
            }
            if (need < 0.2 || is_locked) {
                sh_m0[k] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
                sh_m0[16u + k] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            } else {
                let axis = -turn / need;
                sh_m0[k] = vec4<f32>(axis, need);
                sh_m0[16u + k] = vec4<f32>(select(0.0, -dot(axis, bends_dir), bends_code != 0u), 0.0, 0.0, 0.0);
            }
        } else {
            sh_m0[k] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            sh_m0[16u + k] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
    }
    workgroupBarrier(); // Barrier #6 (sh_m1/m2/u32 are now free for batched Step D3)

    // --- Step D3a: Each strand computes could ONLY for its <= 4 crossed active joints (0 barriers inside) ---
    var cj_id = vec4<u32>(255u, 255u, 255u, 255u);
    var cj_val = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var cj_cnt: u32 = 0u;
    if (has_ld && !keep_prev && lid.x < u_m.n_strands && st_info.over_mask != 0u) {
        let is_lats = (st_info.flags_group_side & 2048u) != 0u;
        let is_triceps = (st_info.flags_group_side & 1024u) != 0u;
        var omask = st_info.over_mask;
        while (omask != 0u && cj_cnt < 4u) {
            let k = countTrailingZeros(omask);
            omask = omask & (omask - 1u);
            if (k == 0u && is_lats) {
                continue;
            }
            let j_ax_need = sh_m0[k];
            if (j_ax_need.w <= 0.0) {
                continue;
            }
            let at_j = sh_heads[k].xyz;
            let axis = j_ax_need.xyz;
            var lev = strand_lever(
                st_info.node_start, n_len, k, at_j, axis,
                l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13,
            );
            if ((k % 6u == 2u) && is_triceps) {
                lev = max(lev, ELBOW_POINT * sh_m0[16u + k].x);
            }
            let pos_c = max(lev * st_info.strength, 0.0);
            if (pos_c > 0.0) {
                if (cj_cnt == 0u) {
                    cj_id.x = k;
                    cj_val.x = pos_c;
                } else if (cj_cnt == 1u) {
                    cj_id.y = k;
                    cj_val.y = pos_c;
                } else if (cj_cnt == 2u) {
                    cj_id.z = k;
                    cj_val.z = pos_c;
                } else {
                    cj_id.w = k;
                    cj_val.w = pos_c;
                }
                cj_cnt = cj_cnt + 1u;
            }
        }
    }
    sh_u32[lid.x] = cj_id.x | (cj_id.y << 8u) | (cj_id.z << 16u) | (cj_id.w << 24u);
    sh_m2[lid.x] = cj_val;
    workgroupBarrier(); // Barrier #7

    // --- Step D3b: Parallel 8-lane reduction for ALL joints simultaneously -> sh_m0[32..32+n_joints*8] ---
    if (lid.x < u_m.n_joints * 8u) {
        let k = lid.x >> 3u;
        let lane = lid.x & 7u;
        var p_sum = 0.0;
        var p_max = 0.0;
        if (has_ld && !keep_prev && sh_m0[k].w > 0.0) {
            let s_start = lane * 24u;
            let s_end = min(s_start + 24u, u_m.n_strands);
            for (var s = s_start; s < s_end; s = s + 1u) {
                let jp = sh_u32[s];
                if (jp == 0xffffffffu) {
                    continue;
                }
                let cv = sh_m2[s];
                if ((jp & 0xffu) == k) {
                    p_sum = p_sum + cv.x;
                    p_max = max(p_max, cv.x);
                }
                if (((jp >> 8u) & 0xffu) == k) {
                    p_sum = p_sum + cv.y;
                    p_max = max(p_max, cv.y);
                }
                if (((jp >> 16u) & 0xffu) == k) {
                    p_sum = p_sum + cv.z;
                    p_max = max(p_max, cv.z);
                }
                if ((jp >> 24u) == k) {
                    p_sum = p_sum + cv.w;
                    p_max = max(p_max, cv.w);
                }
            }
        }
        sh_m0[32u + lid.x] = vec4<f32>(p_sum, p_max, 0.0, 0.0);
    }
    workgroupBarrier(); // Barrier #8

    // --- Step D3c: Final 8 -> 1 reduction per joint -> sh_m0[16..16+n_joints] = (all_c, most_c) ---
    if (lid.x < u_m.n_joints) {
        let k = lid.x;
        let base_p = 32u + k * 8u;
        var all_c = 0.0;
        var most_c = 0.0;
        for (var ln = 0u; ln < 8u; ln = ln + 1u) {
            let pm = sh_m0[base_p + ln];
            all_c = all_c + pm.x;
            most_c = max(most_c, pm.y);
        }
        sh_m0[16u + k] = vec4<f32>(all_c, most_c, 0.0, 0.0);
    }
    workgroupBarrier(); // Barrier #9

    // --- Step D3d + Step E prep: Combine joint efforts from cached register slots ---
    var my_effort: f32 = 0.0;
    if (cj_cnt > 0u) {
        let inv_str = 1.0 / max(st_info.strength, 1e-6);
        {
            let k = cj_id.x;
            let c = cj_val.x;
            let am = sh_m0[16u + k];
            if (am.x >= 1.0) {
                let share_j = sh_m0[k].w / am.x;
                let use_f = min((c * inv_str) / 0.012, 1.0) * min((c / am.y) * 6.0, 1.0);
                my_effort = max(my_effort, share_j * use_f);
            }
        }
        if (cj_cnt > 1u) {
            let k = cj_id.y;
            let c = cj_val.y;
            let am = sh_m0[16u + k];
            if (am.x >= 1.0) {
                let share_j = sh_m0[k].w / am.x;
                let use_f = min((c * inv_str) / 0.012, 1.0) * min((c / am.y) * 6.0, 1.0);
                my_effort = max(my_effort, share_j * use_f);
            }
        }
        if (cj_cnt > 2u) {
            let k = cj_id.z;
            let c = cj_val.z;
            let am = sh_m0[16u + k];
            if (am.x >= 1.0) {
                let share_j = sh_m0[k].w / am.x;
                let use_f = min((c * inv_str) / 0.012, 1.0) * min((c / am.y) * 6.0, 1.0);
                my_effort = max(my_effort, share_j * use_f);
            }
        }
        if (cj_cnt > 3u) {
            let k = cj_id.w;
            let c = cj_val.w;
            let am = sh_m0[16u + k];
            if (am.x >= 1.0) {
                let share_j = sh_m0[k].w / am.x;
                let use_f = min((c * inv_str) / 0.012, 1.0) * min((c / am.y) * 6.0, 1.0);
                my_effort = max(my_effort, share_j * use_f);
            }
        }
    }
    my_effort = min(my_effort, 1.0);
    sh_m1[lid.x] = vec4<f32>(select(0.0, my_effort, has_ld && !keep_prev && lid.x < u_m.n_strands), 0.0, 0.0, 0.0);
    sh_u32[lid.x] = select(0u, st_info.flags_group_side, lid.x < u_m.n_strands);
    workgroupBarrier(); // Barrier #10

    // --- Step E: Scapula coupling (delts/pecs -> traps/serratus) -> sh_m2[0..4].x ---
    if (lid.x < 4u) {
        let want_side = lid.x & 1u;
        let want_role = select(1u, 2u, lid.x >= 2u);
        var best = 0.0;
        if (has_ld && !keep_prev) {
            for (var s = 0u; s < u_m.n_strands; s = s + 1u) {
                let fgs = sh_u32[s];
                let s_side = (fgs >> 8u) & 1u;
                let s_role = (fgs >> 12u) & 7u;
                if (s_side == want_side && s_role == want_role) {
                    best = max(best, sh_m1[s].x);
                }
            }
        }
        sh_m2[lid.x] = vec4<f32>(best, 0.0, 0.0, 0.0);
    }
    workgroupBarrier(); // Barrier #11

    // --- Step F: Combine flex, branch-safe Hill pace, RISE/FALL filter, shape_muscle, write outputs ---
    if (!keep_prev && lid.x < u_m.n_strands) {
        let side_i = (st_info.flags_group_side >> 8u) & 1u;
        let scap_role = (st_info.flags_group_side >> 12u) & 7u;
        if (has_ld) {
            if (scap_role == 3u) {
                my_effort = max(my_effort, BLADE * sh_m2[side_i].x);
            } else if (scap_role == 4u) {
                my_effort = max(my_effort, BLADE * max(sh_m2[side_i].x, sh_m2[2u + side_i].x));
            }
        }
        let group_i = st_info.flags_group_side & 255u;
        let flex_v = read_flex(p, group_i, side_i);
        let target_eff = clamp(max(flex_v, my_effort), 0.0, 1.0);
        let idx = strand_base + lid.x;
        var out_st: vec4<f32>;
        if (is_fresh_b) {
            out_st = shape_muscle(my_stretch, target_eff, st_info.belly);
        } else {
            let was_st = m_state[idx];
            var eff_in = target_eff;
            if ((u_m.use_pace != 0u) && (u_m.dt > 0.0)) {
                let spd = (was_st.x - my_stretch) / (0.5 * max(st_info.belly, 1e-4) * u_m.dt * FASTEST);
                var gives = 1.0;
                if (spd > 0.0) {
                    gives = max((1.0 - spd) / (1.0 + spd / HILL), 0.25);
                } else {
                    gives = 1.0 + 0.4 * min(-spd / 0.1, 1.0);
                }
                eff_in = min(eff_in / gives, 1.0);
            }
            let slow_k = 0.5 + 1.5 * was_st.y;
            let tau = select(FALL / slow_k, RISE * slow_k, eff_in > was_st.y);
            let alpha = 1.0 - exp(-u_m.dt / tau);
            let eff_out = was_st.y + (eff_in - was_st.y) * alpha;
            out_st = shape_muscle(my_stretch, eff_out, st_info.belly);
        }
        m_state[idx] = out_st;
        m_thick_out[idx] = out_st.z - 1.0;
    }
}

// --- Pass 2 bindings: 1 uniform + 4 storage buffers (4/8 SB) ---
@group(0) @binding(0) var<uniform> u_t: MuscleReadUniforms;
@group(0) @binding(1) var<storage, read> t_state: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> t_mode_ranges: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> t_entries: array<TensionEntry>;
@group(0) @binding(4) var<storage, read_write> t_tense_out: array<f32>;

@compute @workgroup_size(32)
fn muscles_project_tension(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let p = wid.x;
    let mi = lid.x;
    if (p >= u_t.n_people || mi >= u_t.n_modes) {
        return;
    }
    let out_idx = p * u_t.n_modes + mi;
    if (u_t.has_modals == 0u) {
        t_tense_out[out_idx] = 0.0;
        return;
    }
    let rng = t_mode_ranges[out_idx];
    let s_base = p * u_t.n_strands;
    var acc = 0.0;
    for (var i = 0u; i < rng.y; i = i + 1u) {
        let e = t_entries[rng.x + i];
        acc = acc + e.coeff * t_state[s_base + e.strand].y;
    }
    t_tense_out[out_idx] = acc;
}
