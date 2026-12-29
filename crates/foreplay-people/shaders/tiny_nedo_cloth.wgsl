// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Moonshot M2: Workgroup-resident tinyNeDO-style cloth optimizer + analytic DualBone capsules.
//
// Design constraints:
// - Strictly within wgpu::Limits::default() (<= 16,384 B workgroup storage, <= 8 storage bindings,
//   workgroup size 256, zero shader-f16 extension, zero ptr<storage, ...> function parameters).
// - NEDO0001-sized C_hid=16 MLP weight bank: 6,144 f32 (24,576 B) stored in binding(1) and
//   loaded ONCE per workgroup into var<workgroup> wg_w: array<u32, 3072> (12,288 B via core WGSL
//   pack2x16float / unpack2x16float). Zero global weight reads occur inside the inner iterations.
// - Per-person torso cloth ring: 32 cols x 48 rows = 1,536 verts (~5.92 edges/vert, 4,544 unique
//   undirected edges/person). 1 workgroup owns 1 person (6 verts/thread), using storageBarrier()
//   between ping-pong iterations in a single compute pass dispatch.
// - rest_pos stores uniform world-rest coordinates across ALL rows (0..ROWS) so spring_edge_term
//   measures true rest edge lengths everywhere; pinned row 0 (inv_mass == 0.0) subtracts
//   CHEST_REST_Y before applying the posed chest DualBone transform.
// - Analytic body collision: 6 torso/arm/hip/ribcage capsules derived once per workgroup from
//   posed DualBone transforms (zero BVH rebuilds, zero CPU readback).
//
// NOTE: Paired bench uses seeded deterministic synthetic weights (synthetic_weights_perf_probe:
// true); see examples/nedo_v2_cloth_bench.rs for real trained #1070 NEDO0001 weights.
//
// Weight layout inside wg_w (4 iterations x 768 u32 = 3,072 u32 = 12,288 B packed f16x2):
//   base = it * 768u
//   [base +   0 .. base + 136): in_proj    (16x16 W = 128 u32 + 16 b = 8 u32)
//   [base + 136 .. base + 272): res_0      (16x16 W = 128 u32 + 16 b = 8 u32)
//   [base + 272 .. base + 408): res_1      (16x16 W = 128 u32 + 16 b = 8 u32)
//   [base + 408 .. base + 544): res_2      (16x16 W = 128 u32 + 16 b = 8 u32)
//   [base + 544 .. base + 680): res_3      (16x16 W = 128 u32 + 16 b = 8 u32)
//   [base + 680 .. base + 706): out_head   (16x3  W =  24 u32 +  3 b + 1 pad = 2 u32)
//   [base + 706 .. base + 722): layer_gate (16 gain = 8 u32 + 16 bias = 8 u32)
//   [base + 722 .. base + 768): reserved 16-byte alignment padding (46 u32 = 92 f32)

const COLS: u32 = 32u;
const ROWS: u32 = 48u;
const COL_MASK: u32 = 31u;
const VERTS_PER_PERSON: u32 = 1536u;
const WEIGHT_PAIRS: u32 = 3072u;
const ITER_STRIDE_U32: u32 = 768u;
const MAX_CAPS: u32 = 6u;
const MAX_ITERS: u32 = 4u;
const CHEST_BONE_IDX: u32 = 2u;
const CHEST_REST_Y: f32 = 1.29;

struct ClothUniforms {
    n_people: u32,
    n_verts: u32,
    n_bones: u32,
    n_caps: u32,
    dt: f32,
    inv_dt: f32,
    damping: f32,
    spring_relax: f32,
    gravity_x: f32,
    gravity_y: f32,
    gravity_z: f32,
    mlp_scale: f32,
    skin_margin: f32,
    max_speed: f32,
    iters: u32,
    frame_idx: u32,
}; // 64 bytes

struct DualBone {
    real: vec4<f32>,
    dual: vec4<f32>,
}; // 32 bytes

struct CapsuleDesc {
    local_a: vec4<f32>, // xyz = endpoint A in bone space, w = radius
    local_b: vec4<f32>, // xyz = endpoint B in bone space, w = unused
    bone_meta: vec4<u32>,    // x = bone index
}; // 48 bytes

struct Vec16 {
    v0: vec4<f32>,
    v1: vec4<f32>,
    v2: vec4<f32>,
    v3: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cfg: ClothUniforms;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> duals: array<DualBone>;
@group(0) @binding(3) var<storage, read> rest_pos: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> pos_a: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> pos_b: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> vel_buf: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> caps_desc: array<CapsuleDesc>;

// Workgroup shared memory budget: 12,288 + 192 + 32 = 12,512 B <= 16,384 B (wgpu::Limits::default()).
var<workgroup> wg_w: array<u32, 3072>;
var<workgroup> wg_caps: array<vec4<f32>, 12>;
var<workgroup> wg_chest: array<vec4<f32>, 2>;

fn quat_mul_vec3(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// Mirrors flesh_resident.wgsl::dual_apply_point.
fn dual_apply_point(db: DualBone, p: vec3<f32>) -> vec3<f32> {
    let r = db.real;
    let d = db.dual;
    let t = 2.0 * (r.w * d.xyz - d.w * r.xyz + cross(r.xyz, d.xyz));
    return quat_mul_vec3(r, p) + t;
}

fn silu4(v: vec4<f32>) -> vec4<f32> {
    let c = clamp(v, vec4<f32>(-12.0), vec4<f32>(12.0));
    return c / (vec4<f32>(1.0) + exp(-c));
}

fn dot16(off: u32, h: Vec16) -> f32 {
    let p0 = unpack2x16float(wg_w[off + 0u]);
    let p1 = unpack2x16float(wg_w[off + 1u]);
    let p2 = unpack2x16float(wg_w[off + 2u]);
    let p3 = unpack2x16float(wg_w[off + 3u]);
    let p4 = unpack2x16float(wg_w[off + 4u]);
    let p5 = unpack2x16float(wg_w[off + 5u]);
    let p6 = unpack2x16float(wg_w[off + 6u]);
    let p7 = unpack2x16float(wg_w[off + 7u]);
    return dot(h.v0, vec4<f32>(p0, p1))
        + dot(h.v1, vec4<f32>(p2, p3))
        + dot(h.v2, vec4<f32>(p4, p5))
        + dot(h.v3, vec4<f32>(p6, p7));
}

fn load_vec16(off: u32) -> Vec16 {
    let p0 = unpack2x16float(wg_w[off + 0u]);
    let p1 = unpack2x16float(wg_w[off + 1u]);
    let p2 = unpack2x16float(wg_w[off + 2u]);
    let p3 = unpack2x16float(wg_w[off + 3u]);
    let p4 = unpack2x16float(wg_w[off + 4u]);
    let p5 = unpack2x16float(wg_w[off + 5u]);
    let p6 = unpack2x16float(wg_w[off + 6u]);
    let p7 = unpack2x16float(wg_w[off + 7u]);
    return Vec16(
        vec4<f32>(p0, p1),
        vec4<f32>(p2, p3),
        vec4<f32>(p4, p5),
        vec4<f32>(p6, p7),
    );
}

fn linear16(off: u32, inp_v: Vec16) -> Vec16 {
    let b = load_vec16(off + 128u);
    let r0 = vec4<f32>(
        dot16(off + 0u, inp_v),
        dot16(off + 8u, inp_v),
        dot16(off + 16u, inp_v),
        dot16(off + 24u, inp_v),
    ) + b.v0;
    let r1 = vec4<f32>(
        dot16(off + 32u, inp_v),
        dot16(off + 40u, inp_v),
        dot16(off + 48u, inp_v),
        dot16(off + 56u, inp_v),
    ) + b.v1;
    let r2 = vec4<f32>(
        dot16(off + 64u, inp_v),
        dot16(off + 72u, inp_v),
        dot16(off + 80u, inp_v),
        dot16(off + 88u, inp_v),
    ) + b.v2;
    let r3 = vec4<f32>(
        dot16(off + 96u, inp_v),
        dot16(off + 104u, inp_v),
        dot16(off + 112u, inp_v),
        dot16(off + 120u, inp_v),
    ) + b.v3;
    return Vec16(r0, r1, r2, r3);
}

fn res_block16(off: u32, h: Vec16) -> Vec16 {
    let z = linear16(off, h);
    return Vec16(
        h.v0 + 0.25 * silu4(z.v0),
        h.v1 + 0.25 * silu4(z.v1),
        h.v2 + 0.25 * silu4(z.v2),
        h.v3 + 0.25 * silu4(z.v3),
    );
}

fn eval_tiny_nedo_mlp(it: u32, inp_v: Vec16) -> vec3<f32> {
    let w_base = (it % MAX_ITERS) * ITER_STRIDE_U32;
    let h_in = linear16(w_base, inp_v);
    var h = Vec16(silu4(h_in.v0), silu4(h_in.v1), silu4(h_in.v2), silu4(h_in.v3));
    h = res_block16(w_base + 136u, h);
    h = res_block16(w_base + 272u, h);
    h = res_block16(w_base + 408u, h);
    h = res_block16(w_base + 544u, h);

    let gain = load_vec16(w_base + 706u);
    let gbias = load_vec16(w_base + 714u);
    h = Vec16(
        h.v0 * (vec4<f32>(1.0) + 0.25 * gain.v0) + 0.1 * gbias.v0,
        h.v1 * (vec4<f32>(1.0) + 0.25 * gain.v1) + 0.1 * gbias.v1,
        h.v2 * (vec4<f32>(1.0) + 0.25 * gain.v2) + 0.1 * gbias.v2,
        h.v3 * (vec4<f32>(1.0) + 0.25 * gain.v3) + 0.1 * gbias.v3,
    );

    let o_off = w_base + 680u;
    let b01 = unpack2x16float(wg_w[o_off + 24u]);
    let b2p = unpack2x16float(wg_w[o_off + 25u]);
    let raw = vec3<f32>(
        dot16(o_off + 0u, h) + b01.x,
        dot16(o_off + 8u, h) + b01.y,
        dot16(o_off + 16u, h) + b2p.x,
    );
    return clamp(raw * cfg.mlp_scale, vec3<f32>(-0.004), vec3<f32>(0.004));
}

fn read_pos(idx: u32, read_a: bool) -> vec3<f32> {
    if (read_a) {
        return pos_a[idx].xyz;
    }
    return pos_b[idx].xyz;
}

fn capsule_sd_and_normal(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, rad: f32) -> vec4<f32> {
    let ab = b - a;
    let ab_l2 = dot(ab, ab);
    var seg_t = 0.0;
    if (ab_l2 > 1e-10) {
        seg_t = clamp(dot(p - a, ab) / ab_l2, 0.0, 1.0);
    }
    let closest = a + ab * seg_t;
    let diff = p - closest;
    let d2 = dot(diff, diff);
    if (d2 > 1e-12) {
        let dist = sqrt(d2);
        return vec4<f32>(diff / dist, dist - rad);
    }
    var fb = vec3<f32>(p.x, 0.0, p.z);
    let fb_l2 = dot(fb, fb);
    if (fb_l2 > 1e-12) {
        fb = fb / sqrt(fb_l2);
    } else {
        fb = vec3<f32>(0.0, 0.0, 1.0);
    }
    return vec4<f32>(fb, -rad);
}

// Queries pre-collision nearest capsule distance and outward normal from shared memory.
fn nearest_capsule(p: vec3<f32>) -> vec4<f32> {
    var best = vec4<f32>(0.0, 0.0, 1.0, 10.0);
    for (var c = 0u; c < MAX_CAPS; c = c + 1u) {
        let ca = wg_caps[c * 2u];
        let cb = wg_caps[c * 2u + 1u];
        let sd_n = capsule_sd_and_normal(p, ca.xyz, cb.xyz, ca.w);
        if (sd_n.w < best.w) {
            best = sd_n;
        }
    }
    return best;
}

// Runs 3 projection sweeps over the 6 shared-memory DualBone capsules so overlapping
// torso/hip/arm corners clear cleanly with zero residual penetration.
fn resolve_capsules(p_in: vec3<f32>, margin: f32) -> vec3<f32> {
    var p = p_in;
    for (var sweep = 0u; sweep < 3u; sweep = sweep + 1u) {
        for (var c = 0u; c < MAX_CAPS; c = c + 1u) {
            let ca = wg_caps[c * 2u];
            let cb = wg_caps[c * 2u + 1u];
            let sd_n = capsule_sd_and_normal(p, ca.xyz, cb.xyz, ca.w);
            if (sd_n.w < margin) {
                p = p + sd_n.xyz * (margin - sd_n.w);
            }
        }
    }
    return p;
}

fn spring_edge_term(p_cur: vec3<f32>, r_cur: vec3<f32>, base_v: u32, nb: u32, read_a: bool) -> vec4<f32> {
    let p_nb = read_pos(base_v + nb, read_a);
    let r_nb = rest_pos[nb].xyz;
    let r_diff = r_nb - r_cur;
    let rest_len = sqrt(dot(r_diff, r_diff) + 1e-12);
    let diff = p_nb - p_cur;
    let dist = sqrt(dot(diff, diff) + 1e-12);
    let err = dist - rest_len;
    let rel = abs(err) / max(rest_len, 1e-4);
    return vec4<f32>(diff * (err / dist), rel);
}

fn pick_vec3(
    k: u32,
    s0: vec3<f32>,
    s1: vec3<f32>,
    s2: vec3<f32>,
    s3: vec3<f32>,
    s4: vec3<f32>,
    s5: vec3<f32>,
) -> vec3<f32> {
    var res = s0;
    res = select(res, s1, k == 1u);
    res = select(res, s2, k == 2u);
    res = select(res, s3, k == 3u);
    res = select(res, s4, k == 4u);
    res = select(res, s5, k == 5u);
    return res;
}

@compute @workgroup_size(256, 1, 1)
fn tiny_nedo_cloth_step(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let pid = wid.x;
    let tid = lid.x;
    if (pid >= cfg.n_people) {
        return;
    }

    // 1. Load the entire NEDO0001-sized C_hid=16 MLP (6,144 f32 -> 3,072 packed f16x2 u32)
    //    into workgroup shared memory ONCE per workgroup.
    for (var i = tid; i < WEIGHT_PAIRS; i = i + 256u) {
        let w0 = weights[i * 2u];
        let w1 = weights[i * 2u + 1u];
        wg_w[i] = pack2x16float(vec2<f32>(w0, w1));
    }

    // 2. Derive the 6 posed analytic body capsules directly from DualBone transforms.
    let base_b = pid * cfg.n_bones;
    if (tid < MAX_CAPS) {
        let cd = caps_desc[tid];
        let db = duals[base_b + cd.bone_meta.x];
        let wa = dual_apply_point(db, cd.local_a.xyz);
        let wb = dual_apply_point(db, cd.local_b.xyz);
        wg_caps[tid * 2u] = vec4<f32>(wa, cd.local_a.w);
        wg_caps[tid * 2u + 1u] = vec4<f32>(wb, 0.0);
    }
    if (tid == 0u) {
        let ch = duals[base_b + CHEST_BONE_IDX];
        wg_chest[0] = ch.real;
        wg_chest[1] = ch.dual;
    }
    workgroupBarrier();

    let base_v = pid * VERTS_PER_PERSON;
    let grav = vec3<f32>(cfg.gravity_x, cfg.gravity_y, cfg.gravity_z);
    let chest_db = DualBone(wg_chest[0], wg_chest[1]);
    let dt = cfg.dt;
    let dt2 = dt * dt;

    // 3. Symplectic prediction; save frame-start positions in registers for velocity update.
    var old0 = vec3<f32>(0.0);
    var old1 = vec3<f32>(0.0);
    var old2 = vec3<f32>(0.0);
    var old3 = vec3<f32>(0.0);
    var old4 = vec3<f32>(0.0);
    var old5 = vec3<f32>(0.0);

    for (var k = 0u; k < 6u; k = k + 1u) {
        let vi = tid + k * 256u;
        let g_idx = base_v + vi;
        let p_old = pos_a[g_idx].xyz;
        let r_info = rest_pos[vi];
        let inv_mass = r_info.w;

        if (k == 0u) { old0 = p_old; }
        if (k == 1u) { old1 = p_old; }
        if (k == 2u) { old2 = p_old; }
        if (k == 3u) { old3 = p_old; }
        if (k == 4u) { old4 = p_old; }
        if (k == 5u) { old5 = p_old; }

        var p_pred = p_old;
        if (inv_mass <= 0.0) {
            let chest_local = r_info.xyz - vec3<f32>(0.0, CHEST_REST_Y, 0.0);
            p_pred = dual_apply_point(chest_db, chest_local);
        } else {
            let v_cur = vel_buf[g_idx].xyz;
            p_pred = p_old + v_cur * (dt * cfg.damping) + grav * (0.5 * dt2);
        }
        p_pred = resolve_capsules(p_pred, cfg.skin_margin);
        pos_a[g_idx] = vec4<f32>(p_pred, inv_mass);
    }
    storageBarrier();

    // 4. Workgroup-resident NeDO-style optimization iterations honoring cfg.iters (ping-pong
    //    pos_a <-> pos_b). Even cfg.iters ends in pos_a; odd cfg.iters ends in pos_b and is
    //    copied back to pos_a in step 5.
    let n_iters = cfg.iters;
    let it_denom = select(1.0 / f32(max(n_iters, 2u) - 1u), 0.0, n_iters <= 1u);
    for (var it = 0u; it < n_iters; it = it + 1u) {
        let read_a = (it & 1u) == 0u;
        let it_norm = f32(it) * it_denom;

        for (var k = 0u; k < 6u; k = k + 1u) {
            let vi = tid + k * 256u;
            let g_idx = base_v + vi;
            let row = vi / COLS;
            let col = vi & COL_MASK;
            let col_l = (col + COL_MASK) & COL_MASK;
            let col_r = (col + 1u) & COL_MASK;

            let r_info = rest_pos[vi];
            let r_cur = r_info.xyz;
            let inv_mass = r_info.w;
            let p_cur = read_pos(g_idx, read_a);

            // Structured torso ring spring gradient (~6 edges/vert, zero indirection buffer).
            var grad = vec3<f32>(0.0);
            var max_stretch = 0.0;
            var edge_cnt = 0.0;

            let e_l = spring_edge_term(p_cur, r_cur, base_v, row * COLS + col_l, read_a);
            grad = grad + e_l.xyz;
            max_stretch = max(max_stretch, e_l.w);
            edge_cnt = edge_cnt + 1.0;

            let e_r = spring_edge_term(p_cur, r_cur, base_v, row * COLS + col_r, read_a);
            grad = grad + e_r.xyz;
            max_stretch = max(max_stretch, e_r.w);
            edge_cnt = edge_cnt + 1.0;

            if (row > 0u) {
                let e_u = spring_edge_term(p_cur, r_cur, base_v, (row - 1u) * COLS + col, read_a);
                grad = grad + e_u.xyz;
                max_stretch = max(max_stretch, e_u.w);
                edge_cnt = edge_cnt + 1.0;

                let e_ul = spring_edge_term(p_cur, r_cur, base_v, (row - 1u) * COLS + col_l, read_a);
                grad = grad + e_ul.xyz;
                max_stretch = max(max_stretch, e_ul.w);
                edge_cnt = edge_cnt + 1.0;
            }
            if (row + 1u < ROWS) {
                let e_d = spring_edge_term(p_cur, r_cur, base_v, (row + 1u) * COLS + col, read_a);
                grad = grad + e_d.xyz;
                max_stretch = max(max_stretch, e_d.w);
                edge_cnt = edge_cnt + 1.0;

                let e_dr = spring_edge_term(p_cur, r_cur, base_v, (row + 1u) * COLS + col_r, read_a);
                grad = grad + e_dr.xyz;
                max_stretch = max(max_stretch, e_dr.w);
                edge_cnt = edge_cnt + 1.0;
            }

            let g_spring = grad / max(edge_cnt, 1.0);
            let cap_info = nearest_capsule(p_cur);
            let p_old_k = pick_vec3(k, old0, old1, old2, old3, old4, old5);
            let v_est = clamp(
                (p_cur - p_old_k) * cfg.inv_dt,
                vec3<f32>(-cfg.max_speed),
                vec3<f32>(cfg.max_speed),
            );
            let row_norm = f32(row) * (1.0 / f32(ROWS - 1u));

            // 16-channel feature vector -> shared-memory C_hid=16 residual MLP (zero global weight reads).
            let feat = Vec16(
                vec4<f32>(clamp(g_spring * 20.0, vec3<f32>(-4.0), vec3<f32>(4.0)), grav.x * 0.1),
                vec4<f32>(grav.y * 0.1, grav.z * 0.1, v_est.x * 0.25, v_est.y * 0.25),
                vec4<f32>(v_est.z * 0.25, cap_info.x, cap_info.y, cap_info.z),
                vec4<f32>(clamp(cap_info.w * 10.0, -2.0, 2.0), clamp(max_stretch * 5.0, 0.0, 4.0), row_norm, it_norm),
            );
            let mlp_delta = eval_tiny_nedo_mlp(it, feat);

            var p_next = p_cur;
            if (inv_mass <= 0.0) {
                let chest_local = r_cur - vec3<f32>(0.0, CHEST_REST_Y, 0.0);
                p_next = dual_apply_point(chest_db, chest_local);
            } else {
                var s_step = g_spring * cfg.spring_relax;
                let s_l2 = dot(s_step, s_step);
                if (s_l2 > 0.000625) { // clamp to 0.025 m per iteration
                    s_step = s_step * (0.025 / sqrt(s_l2));
                }
                p_next = p_cur + s_step + mlp_delta;
            }
            p_next = resolve_capsules(p_next, cfg.skin_margin);

            if (read_a) {
                pos_b[g_idx] = vec4<f32>(p_next, inv_mass);
            } else {
                pos_a[g_idx] = vec4<f32>(p_next, inv_mass);
            }
        }
        storageBarrier();
    }

    // 5. Commit clamped velocity back for next frame; ensure final positions sit in pos_a.
    let final_in_a = (n_iters & 1u) == 0u;
    for (var k = 0u; k < 6u; k = k + 1u) {
        let vi = tid + k * 256u;
        let g_idx = base_v + vi;
        var p_final = pos_a[g_idx].xyz;
        if (!final_in_a) {
            let pv = pos_b[g_idx];
            pos_a[g_idx] = pv;
            p_final = pv.xyz;
        }
        let p_old_k = pick_vec3(k, old0, old1, old2, old3, old4, old5);
        var v_new = (p_final - p_old_k) * cfg.inv_dt;
        let sp2 = dot(v_new, v_new);
        let max_sp = cfg.max_speed;
        if (sp2 > max_sp * max_sp) {
            v_new = v_new * (max_sp / sqrt(sp2));
        }
        vel_buf[g_idx] = vec4<f32>(v_new, 0.0);
    }
}
