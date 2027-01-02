// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Batched GPU Jiggle compute solver (exact parity with src/jiggle.rs).
// Stays within wgpu::Limits::default() (<= 8 storage buffers per stage).

const TICK: f32 = 1.0 / 240.0;
const GRAVITY: vec3<f32> = vec3<f32>(0.0, -9.81, 0.0);
const FAT: f32 = 0.55;
const MUSCLE: f32 = 2.0;
const TENSED: f32 = 9.0;
const SLIDE: f32 = 0.6;
const SKIN_STOP: f32 = 1.6;
const DAMPING: f32 = 0.3;
const TENSED_DAMPING: f32 = 0.9;
const TENSED_AT: f32 = 0.4;
const TRAIL_STIFF: f32 = 4.0;
const HANG_DAMPING: f32 = 0.16;
const PRESS: f32 = 3.0;
const HARDEST: f32 = 100.0;
const FAT_REACH: f32 = 0.8;
const MUSCLE_REACH: f32 = 0.2;
const SLACK_SOFT: f32 = 0.9;
const SLACK_REACH: f32 = 0.4;
const CREEP: f32 = 0.35;
const FRAC_PI_2_SQ: f32 = 2.4674011002723395; // (pi / 2)^2

struct Uniforms {
    n_people: u32,
    n_verts: u32,
    n_bones: u32,
    n_edges: u32,
    edges_u32: u32, // ceil(n_edges / 2) for packed f16 beside_k
    wg_v: u32,
    dt: f32,
    inv_dt: f32,
    max_ticks: u32,
    tick_idx: u32,
    creep_back: f32,
    _pad0: u32,
}; // 48 bytes

// CPU-written per-frame controls (single write_buffer per frame, zero race).
struct PersonCtrl {
    amount: f32,
    firmness: f32,
    air: f32,
    slack_ctrl: f32,
    even: f32,
    hang_firm: f32,
    has_tension: u32,
    reset_req: u32,
}; // 32 bytes

// GPU-owned persistent state + per-frame snapshot written only by check_cut / commit_person (wg_p).
struct PersonState {
    left: f32,
    started: u32, // MotionHistory: empty, position, or velocity.
    cut: u32,
    update_cut: u32,
    n_ticks: u32,
    amount: f32,
    slack_ctrl: f32,
    even: f32,
    hang_firm: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}; // 48 bytes

struct BoneXform {
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
    tilt: vec4<f32>,
}; // 64 bytes

// Packed f16 static vertex data: 16 B/vert (2x smaller than f32x8).
struct VertStatic {
    // x: (fat, muscle), y: (loose, support)
    params_p: vec2<u32>,
    // x: (nx, ny), y: (nz, breath)
    norm_breath_p: vec2<u32>,
}; // 16 bytes

// Packed bone indices (4x u8) + unorm16 weights (4x u16): 16 B/vert (2x smaller than 32 B).
// Note: falls back safely only when n_bones <= 255 (validated in JiggleBatchGpu::new).
struct VertRide {
    bones_u8: u32,
    _pad: u32,
    w01: u32,
    w23: u32,
}; // 16 bytes

// Compact per-frame vertex data: 32 B/vert (down from 48 B).
// goal.xyz & stiff stay exact f32 (world coords & scalp stiffness > f16 max);
// pull, reach, out_n, damping packed as f16.
struct FrameVert {
    goal_stiff: vec4<f32>,
    // x: (pull.x, pull.y), y: (pull.z, reach), z: (out.x, out.y), w: (out.z, damping)
    pord: vec4<u32>,
}; // 32 bytes

struct PrevFrame {
    last: vec4<f32>,
    speed: vec4<f32>,
}; // 32 bytes

struct VelPace {
    vel: vec4<f32>,
    pace: vec4<f32>,
}; // 32 bytes

struct ShareEntry {
    vert: u32,
    weight: f32,
}; // 8 bytes

// Dead fields removed: 144 B/hang (down from 208 B).
struct HangState {
    share_start: u32,
    share_len: u32,
    depth: f32,
    stiffness: f32,
    off: vec4<f32>,
    vel: vec4<f32>,
    trail: vec4<f32>,
    trail_vel: vec4<f32>,
    mean_pull: vec4<f32>,
    mean_up: vec4<f32>,
    mean_out: vec4<f32>,
    mean_support: f32,
    weight_sum: f32,
    _pad0: f32,
    _pad1: f32,
}; // 144 bytes

fn normalize_or(v: vec3<f32>, fb: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 0.0 && l2 < 1e38) {
        let inv = inverseSqrt(l2);
        if (inv < 1e38) {
            return v * inv;
        }
    }
    return fb;
}

fn held(v: vec3<f32>, most: f32) -> vec3<f32> {
    let m = max(most, 1e-6);
    let max_c = max(max(abs(v.x), abs(v.y)), abs(v.z));
    if (max_c == 0.0) {
        return v;
    }
    if (max_c > 1e18) {
        let sv = v / max_c;
        return sv * (m * inverseSqrt(max(dot(sv, sv), 1e-30)));
    }
    let l2 = dot(v, v);
    if (l2 > m * m) {
        return v * (m * inverseSqrt(l2));
    }
    return v;
}

fn mul_bone(b: BoneXform, v: vec3<f32>) -> vec3<f32> {
    return b.c0.xyz * v.x + b.c1.xyz * v.y + b.c2.xyz * v.z;
}

fn unpack_bone(packed: u32, k: u32) -> u32 {
    return (packed >> (k * 8u)) & 0xffu;
}

fn unpack_weights(rd: VertRide) -> vec4<f32> {
    let w01 = unpack2x16unorm(rd.w01);
    let w23 = unpack2x16unorm(rd.w23);
    return vec4<f32>(w01.x, w01.y, w23.x, w23.y);
}

fn unpack_fat_muscle(st: VertStatic) -> vec2<f32> {
    return unpack2x16float(st.params_p.x);
}

fn unpack_loose_support(st: VertStatic) -> vec2<f32> {
    return unpack2x16float(st.params_p.y);
}

fn unpack_norm_breath(st: VertStatic) -> vec4<f32> {
    let xy = unpack2x16float(st.norm_breath_p.x);
    let zb = unpack2x16float(st.norm_breath_p.y);
    return vec4<f32>(xy.x, xy.y, zb.x, zb.y);
}

fn fv_pull(fv: FrameVert) -> vec3<f32> {
    let xy = unpack2x16float(fv.pord.x);
    let zr = unpack2x16float(fv.pord.y);
    return vec3<f32>(xy.x, xy.y, zr.x);
}

fn fv_reach(fv: FrameVert) -> f32 {
    return unpack2x16float(fv.pord.y).y;
}

fn fv_out(fv: FrameVert) -> vec3<f32> {
    let xy = unpack2x16float(fv.pord.z);
    let zd = unpack2x16float(fv.pord.w);
    return vec3<f32>(xy.x, xy.y, zd.x);
}

fn fv_damp(fv: FrameVert) -> f32 {
    return unpack2x16float(fv.pord.w).y;
}

fn quat_from_rotation_arc(a: vec3<f32>, b: vec3<f32>) -> vec4<f32> {
    let d = dot(a, b);
    if (d < -1.0 + 1e-6) {
        var ortho = vec3<f32>(1.0, 0.0, 0.0);
        if (abs(a.x) > 0.9) {
            ortho = vec3<f32>(0.0, 1.0, 0.0);
        }
        return vec4<f32>(normalize_or(cross(a, ortho), vec3<f32>(0.0, 1.0, 0.0)), 0.0);
    }
    let s = sqrt((1.0 + d) * 2.0);
    let inv_s = 1.0 / max(s, 1e-6);
    let c = cross(a, b) * inv_s;
    let q = vec4<f32>(c, 0.5 * s);
    let ql = sqrt(dot(q, q));
    return q / max(ql, 1e-6);
}

fn quat_mul_vec3(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// ---------- Pass 1: prep_bones ----------
@group(0) @binding(0) var<uniform> u_pb: Uniforms;
@group(0) @binding(1) var<storage, read> pb_mats: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> pb_stand: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> pb_out: array<BoneXform>;

@compute @workgroup_size(64)
fn prep_bones(@builtin(global_invocation_id) id: vec3<u32>) {
    let gid = id.x;
    let total = u_pb.n_people * u_pb.n_bones;
    if (gid >= total) {
        return;
    }
    let r0 = pb_mats[gid * 3u + 0u];
    let r1 = pb_mats[gid * 3u + 1u];
    let r2 = pb_mats[gid * 3u + 2u];
    let c0 = vec3<f32>(r0.x, r1.x, r2.x);
    let c1 = vec3<f32>(r0.y, r1.y, r2.y);
    let c2 = vec3<f32>(r0.z, r1.z, r2.z);
    let st = pb_stand[gid].xyz;
    let tilt = GRAVITY - (c0 * st.x + c1 * st.y + c2 * st.z);
    pb_out[gid] = BoneXform(vec4<f32>(c0, 0.0), vec4<f32>(c1, 0.0), vec4<f32>(c2, 0.0), vec4<f32>(tilt, 0.0));
}

// ---------- Pass 2: prep_verts ----------
@group(0) @binding(0) var<uniform> u_pv: Uniforms;
@group(0) @binding(1) var<storage, read> pv_ctrl: array<PersonCtrl>;
@group(0) @binding(2) var<storage, read> pv_bones: array<BoneXform>;
@group(0) @binding(3) var<storage, read> pv_skin: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> pv_static: array<VertStatic>;
@group(0) @binding(5) var<storage, read> pv_ride: array<VertRide>;
@group(0) @binding(6) var<storage, read> pv_tension: array<f32>;
@group(0) @binding(7) var<storage, read_write> pv_out: array<FrameVert>;

@compute @workgroup_size(256)
fn prep_verts(@builtin(global_invocation_id) id: vec3<u32>) {
    let gid = id.x;
    let total = u_pv.n_people * u_pv.n_verts;
    if (gid >= total) {
        return;
    }
    let p = gid / u_pv.n_verts;
    let ctrl = pv_ctrl[p];
    let bone_base = p * u_pv.n_bones;
    let st = pv_static[gid];
    let nb = unpack_norm_breath(st);
    let rd = pv_ride[gid];
    let ws = unpack_weights(rd);
    var out_sum = vec3<f32>(0.0);
    var pull_sum = vec3<f32>(0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
        let w = ws[k];
        if (w > 0.0) {
            let bx = pv_bones[bone_base + unpack_bone(rd.bones_u8, k)];
            out_sum = out_sum + mul_bone(bx, nb.xyz) * w;
            pull_sum = pull_sum + bx.tilt.xyz * w;
        }
    }
    let out_n = normalize_or(out_sum, vec3<f32>(0.0, 1.0, 0.0));
    let goal = pv_skin[gid].xyz + out_n * (nb.w * ctrl.air);

    let fm_raw = unpack_fat_muscle(st);
    let ls_raw = unpack_loose_support(st);
    let f = fm_raw.x;
    let m = fm_raw.y;
    let loose = ls_raw.x;
    let support = ls_raw.y;
    let slack = ctrl.slack_ctrl * loose;
    var tense = 0.0;
    if (ctrl.has_tension != 0u) {
        tense = pv_tension[gid];
    }
    let tc = clamp(tense, 0.0, 1.0);
    let give = f * f / FAT + m * m / (MUSCLE * (1.0 + TENSED * tc));
    let own = FRAC_PI_2_SQ / max(give, 1e-6);
    let firm = max(ctrl.firmness, 0.05);
    let stiff = own * (1.0 + support) / (1.0 + SLACK_SOFT * slack) * (firm * firm);

    let fm = f * f / FAT;
    let mm = m * m / MUSCLE;
    let damping = DAMPING + (TENSED_DAMPING - DAMPING) * clamp(tense / TENSED_AT, 0.0, 1.0) * mm / max(fm + mm, 1e-9);

    let muscle_r = MUSCLE_REACH * m * (1.0 - 0.8 * tc);
    let reach = (FAT_REACH * f + muscle_r) * (1.0 + SLACK_REACH * slack) + 1e-4;

    pv_out[gid] = FrameVert(
        vec4<f32>(goal, stiff),
        vec4<u32>(
            pack2x16float(pull_sum.xy),
            pack2x16float(vec2<f32>(pull_sum.z, reach)),
            pack2x16float(out_n.xy),
            pack2x16float(vec2<f32>(out_n.z, damping)),
        ),
    );
}

// ---------- Pass 3: check_cut (also snapshots ctrl -> state & populates indirect args) ----------
@group(0) @binding(0) var<uniform> u_cc: Uniforms;
@group(0) @binding(1) var<storage, read> cc_ctrl: array<PersonCtrl>;
@group(0) @binding(2) var<storage, read_write> cc_ps: array<PersonState>;
@group(0) @binding(3) var<storage, read> cc_prev: array<PrevFrame>;
@group(0) @binding(4) var<storage, read> cc_fv: array<FrameVert>;
@group(0) @binding(5) var<storage, read_write> cc_indirect: array<atomic<u32>>; // [wg_x, 1, 1] for apply_cut

@compute @workgroup_size(64)
fn check_cut(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = id.x;
    if (p >= u_cc.n_people) {
        return;
    }
    let ctrl = cc_ctrl[p];
    var ps = cc_ps[p];
    if (ctrl.reset_req != 0u) {
        ps.started = 0u;
    }
    ps.amount = ctrl.amount;
    ps.slack_ctrl = ctrl.slack_ctrl;
    ps.even = ctrl.even;
    ps.hang_firm = ctrl.hang_firm;

    let base = p * u_cc.n_verts;
    let i0 = base;
    let i1 = base + (u_cc.n_verts / 2u);
    let far0 = length(cc_fv[i0].goal_stiff.xyz - cc_prev[i0].last.xyz);
    let far1 = length(cc_fv[i1].goal_stiff.xyz - cc_prev[i1].last.xyz);
    let dt_ok = u_cc.dt >= 1e-6 && u_cc.dt <= 0.25;
    let cut = (ps.started == 0u) || (!dt_ok) || (min(far0, far1) > 60.0 * u_cc.dt);
    ps.cut = select(0u, 1u, cut);
    if (cut) {
        let upd = (ps.started == 0u) || (u_cc.dt != 0.0);
        ps.update_cut = select(0u, 1u, upd);
        ps.n_ticks = 0u;
        if (upd) {
            atomicMax(&cc_indirect[0], u_cc.wg_v);
        }
    } else {
        ps.update_cut = 0u;
        if (ps.started == 1u) {
            atomicMax(&cc_indirect[0], u_cc.wg_v);
        }
        var count = 0u;
        while (count < u_cc.max_ticks) {
            let at = TICK - ps.left + f32(count) * TICK;
            if (at > u_cc.dt + 1e-7) {
                break;
            }
            count = count + 1u;
        }
        ps.n_ticks = count;
    }
    cc_ps[p] = ps;
}

// ---------- Pass 4: initialize pose or velocity history (indirect dispatch) ----------
@group(0) @binding(0) var<uniform> u_ac: Uniforms;
@group(0) @binding(1) var<storage, read> ac_ps: array<PersonState>;
@group(0) @binding(2) var<storage, read> ac_fv: array<FrameVert>;
@group(0) @binding(3) var<storage, read> ac_static: array<VertStatic>;
@group(0) @binding(4) var<storage, read_write> ac_off: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> ac_vp: array<VelPace>;
@group(0) @binding(6) var<storage, read_write> ac_prev: array<PrevFrame>;
@group(0) @binding(7) var<storage, read_write> ac_creep: array<vec4<f32>>;

@compute @workgroup_size(256)
fn apply_cut(@builtin(global_invocation_id) id: vec3<u32>) {
    let gid = id.x;
    let total = u_ac.n_people * u_ac.n_verts;
    if (gid >= total) {
        return;
    }
    let p = gid / u_ac.n_verts;
    let ps = ac_ps[p];
    if (ps.cut == 0u) {
        if (ps.started == 1u) {
            let speed = (ac_fv[gid].goal_stiff.xyz - ac_prev[gid].last.xyz) * u_ac.inv_dt;
            ac_prev[gid].speed = vec4<f32>(speed, 0.0);
            ac_vp[gid].pace = vec4<f32>(speed, 0.0);
        }
        return;
    }
    if (ps.update_cut == 0u) {
        return;
    }
    let fv = ac_fv[gid];
    let st = ac_static[gid];
    let off = held(fv_pull(fv) / fv.goal_stiff.w, fv_reach(fv));
    let slack = ps.slack_ctrl * unpack_loose_support(st).x;
    ac_off[gid] = vec4<f32>(off, 0.0);
    ac_creep[gid] = vec4<f32>(off * (CREEP * slack), 0.0);
    ac_vp[gid] = VelPace(vec4<f32>(0.0), vec4<f32>(0.0));
    ac_prev[gid].speed = vec4<f32>(0.0);
}

// ---------- Pass 5: hang_prep (strictly uniform barriers) ----------
@group(0) @binding(0) var<uniform> u_hp: Uniforms;
@group(0) @binding(1) var<storage, read> hp_bones: array<BoneXform>;
@group(0) @binding(2) var<storage, read> hp_ride: array<VertRide>;
@group(0) @binding(3) var<storage, read> hp_static: array<VertStatic>;
@group(0) @binding(4) var<storage, read> hp_share: array<ShareEntry>;
@group(0) @binding(5) var<storage, read_write> hp_hang: array<HangState>;

var<workgroup> sh_hp_up: array<vec4<f32>, 64>;
var<workgroup> sh_hp_ws: array<vec2<f32>, 64>;

@compute @workgroup_size(64)
fn hang_prep(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let hid = wid.x;
    let valid = hid < u_hp.n_people * 2u;
    var share_start = 0u;
    var share_len = 0u;
    var v_base = 0u;
    var b_base = 0u;
    if (valid) {
        let p = hid / 2u;
        share_start = hp_hang[hid].share_start;
        share_len = hp_hang[hid].share_len;
        v_base = p * u_hp.n_verts;
        b_base = p * u_hp.n_bones;
    }
    var up_acc = vec3<f32>(0.0);
    var w_acc = 0.0;
    var sup_acc = 0.0;
    var i = lid.x;
    while (i < share_len) {
        let se = hp_share[share_start + i];
        let gid = v_base + se.vert;
        let rd = hp_ride[gid];
        let ws = unpack_weights(rd);
        var up_v = vec3<f32>(0.0);
        for (var k = 0u; k < 4u; k = k + 1u) {
            let w = ws[k];
            if (w > 0.0) {
                up_v = up_v + hp_bones[b_base + unpack_bone(rd.bones_u8, k)].c1.xyz * w;
            }
        }
        up_acc = up_acc + up_v * se.weight;
        sup_acc = sup_acc + unpack_loose_support(hp_static[gid]).y * se.weight;
        w_acc = w_acc + se.weight;
        i = i + 64u;
    }
    sh_hp_up[lid.x] = vec4<f32>(up_acc, 0.0);
    sh_hp_ws[lid.x] = vec2<f32>(w_acc, sup_acc);
    workgroupBarrier();
    var stride = 32u;
    while (stride > 0u) {
        if (lid.x < stride) {
            sh_hp_up[lid.x] = sh_hp_up[lid.x] + sh_hp_up[lid.x + stride];
            sh_hp_ws[lid.x] = sh_hp_ws[lid.x] + sh_hp_ws[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (lid.x == 0u && valid && share_len != 0u) {
        let denom = max(sh_hp_ws[0].x, 1e-6);
        hp_hang[hid].mean_up = vec4<f32>(sh_hp_up[0].xyz / denom, 0.0);
        hp_hang[hid].mean_support = sh_hp_ws[0].y / denom;
        hp_hang[hid].weight_sum = denom;
    }
}

// ---------- Pass 6: hang_step (strictly uniform barriers) ----------
@group(0) @binding(0) var<uniform> u_hs: Uniforms;
@group(0) @binding(1) var<storage, read> hs_ps: array<PersonState>;
@group(0) @binding(2) var<storage, read> hs_fv: array<FrameVert>;
@group(0) @binding(3) var<storage, read> hs_prev: array<PrevFrame>;
@group(0) @binding(4) var<storage, read> hs_vp: array<VelPace>;
@group(0) @binding(5) var<storage, read> hs_share: array<ShareEntry>;
@group(0) @binding(6) var<storage, read_write> hs_hang: array<HangState>;

var<workgroup> sh_hs_s0: array<vec4<f32>, 64>;
var<workgroup> sh_hs_s1: array<vec4<f32>, 64>;
var<workgroup> sh_hs_pl: array<vec4<f32>, 64>;
var<workgroup> sh_hs_ou: array<vec4<f32>, 64>;
var<workgroup> sh_hs_pc: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn hang_step(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let hid = wid.x;
    let valid = hid < u_hs.n_people * 2u;
    var h: HangState;
    var share_len = 0u;
    var share_start = 0u;
    var v_base = 0u;
    var p = 0u;
    if (valid) {
        p = hid / 2u;
        h = hs_hang[hid];
        share_len = h.share_len;
        share_start = h.share_start;
        v_base = p * u_hs.n_verts;
    }
    var s0_acc = vec3<f32>(0.0);
    var s1_acc = vec3<f32>(0.0);
    var pl_acc = vec3<f32>(0.0);
    var ou_acc = vec3<f32>(0.0);
    var pc_acc = vec3<f32>(0.0);
    var i = lid.x;
    while (i < share_len) {
        let se = hs_share[share_start + i];
        let gid = v_base + se.vert;
        let fv = hs_fv[gid];
        let pv = hs_prev[gid];
        let vp = hs_vp[gid];
        let s1 = (fv.goal_stiff.xyz - pv.last.xyz) * u_hs.inv_dt;
        s0_acc = s0_acc + pv.speed.xyz * se.weight;
        s1_acc = s1_acc + s1 * se.weight;
        pl_acc = pl_acc + fv_pull(fv) * se.weight;
        ou_acc = ou_acc + fv_out(fv) * se.weight;
        pc_acc = pc_acc + vp.pace.xyz * se.weight;
        i = i + 64u;
    }
    sh_hs_s0[lid.x] = vec4<f32>(s0_acc, 0.0);
    sh_hs_s1[lid.x] = vec4<f32>(s1_acc, 0.0);
    sh_hs_pl[lid.x] = vec4<f32>(pl_acc, 0.0);
    sh_hs_ou[lid.x] = vec4<f32>(ou_acc, 0.0);
    sh_hs_pc[lid.x] = vec4<f32>(pc_acc, 0.0);
    workgroupBarrier();
    var stride = 32u;
    while (stride > 0u) {
        if (lid.x < stride) {
            sh_hs_s0[lid.x] = sh_hs_s0[lid.x] + sh_hs_s0[lid.x + stride];
            sh_hs_s1[lid.x] = sh_hs_s1[lid.x] + sh_hs_s1[lid.x + stride];
            sh_hs_pl[lid.x] = sh_hs_pl[lid.x] + sh_hs_pl[lid.x + stride];
            sh_hs_ou[lid.x] = sh_hs_ou[lid.x] + sh_hs_ou[lid.x + stride];
            sh_hs_pc[lid.x] = sh_hs_pc[lid.x] + sh_hs_pc[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (lid.x == 0u && valid && share_len != 0u) {
        let ps = hs_ps[p];
        let denom = max(h.weight_sum, 1e-6);
        let mean_s0 = sh_hs_s0[0].xyz / denom;
        let mean_s1 = sh_hs_s1[0].xyz / denom;
        let mean_pl = sh_hs_pl[0].xyz / denom;
        let mean_up = normalize_or(h.mean_up.xyz, vec3<f32>(0.0, 1.0, 0.0));
        let mean_out = normalize_or(sh_hs_ou[0].xyz / denom, vec3<f32>(0.0, 0.0, 1.0));
        let mean_pc = sh_hs_pc[0].xyz / denom;
        h.mean_out = vec4<f32>(mean_out, 0.0);
        h.mean_pull = vec4<f32>(mean_pl, 0.0);
        h.mean_up = vec4<f32>(mean_up, 0.0);
        if (ps.cut != 0u) {
            if (ps.update_cut != 0u) {
                h.off = vec4<f32>(held(mean_pl / h.stiffness, h.depth), 0.0);
                h.vel = vec4<f32>(0.0);
                h.trail = vec4<f32>(0.0);
                h.trail_vel = vec4<f32>(0.0);
            }
        } else {
            let firm = ps.hang_firm * (1.0 + h.mean_support);
            let k = h.stiffness * firm;
            let reach = 1.4 * h.depth;
            var pace = mean_pc;
            var hoff = h.off.xyz;
            var hvel = h.vel.xyz;
            var htr = h.trail.xyz;
            var htv = h.trail_vel.xyz;
            for (var ti = 0u; ti < ps.n_ticks; ti = ti + 1u) {
                let at = TICK - ps.left + f32(ti) * TICK;
                let s = min(at / u_hs.dt, 1.0);
                let target_s = mix(mean_s0, mean_s1, s);
                let next_pace = pace + held((target_s - pace) * ps.even, HARDEST * TICK);
                let kick = pace - next_pace;
                pace = next_pace;

                let u = hoff;
                let ul = length(u) / reach;
                let tight = k * (0.8 + 2.0 * ul * ul);
                let low = min(dot(u, mean_up), 0.0) * (SKIN_STOP - 1.0) * tight;
                let inward = min(dot(u, mean_out), 0.0) * (PRESS - 1.0) * tight;
                let c = 2.0 * HANG_DAMPING * sqrt(k);
                let force = mean_pl - u * tight - mean_up * low - mean_out * inward;
                let was = hvel;
                hvel = (hvel + kick + force * TICK) / (1.0 + c * TICK);
                hoff = held(u + hvel * TICK, reach);

                let kt = k * TRAIL_STIFF;
                let ct = 2.0 * HANG_DAMPING * sqrt(kt);
                let ftr = mean_pl - htr * kt;
                htv = (htv + kick - (hvel - was) + ftr * TICK) / (1.0 + ct * TICK);
                htr = held(htr + htv * TICK, 0.4 * reach);
            }
            h.off = vec4<f32>(hoff, 0.0);
            h.vel = vec4<f32>(hvel, 0.0);
            h.trail = vec4<f32>(htr, 0.0);
            h.trail_vel = vec4<f32>(htv, 0.0);
        }
        hs_hang[hid] = h;
    }
}

// ---------- Pass 7: tick_substep (packed f16 beside_k, compact 32B FrameVert, 8/8 SB) ----------
@group(0) @binding(0) var<uniform> u_tk: Uniforms;
@group(0) @binding(1) var<storage, read> tk_ps: array<PersonState>;
@group(0) @binding(2) var<storage, read> tk_topo: array<u32>;
@group(0) @binding(3) var<storage, read> tk_bk: array<u32>; // packed f16 pairs per person
@group(0) @binding(4) var<storage, read> tk_fv: array<FrameVert>;
@group(0) @binding(5) var<storage, read> tk_prev: array<PrevFrame>;
@group(0) @binding(6) var<storage, read> tk_off_in: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> tk_off_out: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> tk_vp: array<VelPace>;

fn read_bk(e_u32_base: u32, ei: u32) -> f32 {
    let pair = unpack2x16float(tk_bk[e_u32_base + (ei >> 1u)]);
    return select(pair.x, pair.y, (ei & 1u) != 0u);
}

@compute @workgroup_size(256)
fn tick_substep(@builtin(global_invocation_id) id: vec3<u32>) {
    let gid = id.x;
    let total = u_tk.n_people * u_tk.n_verts;
    if (gid >= total) {
        return;
    }
    let p = gid / u_tk.n_verts;
    let v = gid - p * u_tk.n_verts;
    let ps = tk_ps[p];
    let at = TICK - ps.left + f32(u_tk.tick_idx) * TICK;
    if (ps.cut != 0u || u_tk.tick_idx >= ps.n_ticks || at > u_tk.dt + 1e-7) {
        tk_off_out[gid] = tk_off_in[gid];
        return;
    }
    let s = min(at / u_tk.dt, 1.0);
    let fv = tk_fv[gid];
    let pv = tk_prev[gid];
    var vp = tk_vp[gid];

    let speed_cur = (fv.goal_stiff.xyz - pv.last.xyz) * u_tk.inv_dt;
    let target_s = mix(pv.speed.xyz, speed_cur, s);
    let pace = vp.pace.xyz + held((target_s - vp.pace.xyz) * ps.even, HARDEST * TICK);
    let kick = vp.pace.xyz - pace;
    vp.pace = vec4<f32>(pace, 0.0);

    let v_base = p * u_tk.n_verts;
    let j_base = u_tk.n_verts + 1u;
    let e_u32_base = p * u_tk.edges_u32;
    let e0 = tk_topo[v];
    let e1 = tk_topo[v + 1u];
    var sum = vec3<f32>(0.0);
    var w = 0.0;
    for (var ei = e0; ei < e1; ei = ei + 1u) {
        let j = tk_topo[j_base + ei];
        let k_e = read_bk(e_u32_base, ei);
        sum = sum + tk_off_in[v_base + j].xyz * k_e;
        w = w + k_e;
    }
    let u = tk_off_in[gid].xyz;
    let k0 = fv.goal_stiff.w;
    let reach = fv_reach(fv);
    let ul = length(u) / reach;
    let k = k0 * (1.0 + 2.0 * ul * ul);
    let c = 2.0 * fv_damp(fv) * sqrt(k0);
    let out_n = fv_out(fv);
    let lift = out_n * dot(out_n, u) * (PRESS - 1.0) * k;
    let force = fv_pull(fv) - u * (k + w) - lift + sum;
    var vel = (vp.vel.xyz + kick + force * TICK) / (1.0 + c * TICK + PRESS * k * TICK * TICK);
    var next_u = u + vel * TICK;
    let kept = held(next_u, reach);
    if (any(kept != next_u)) {
        vel = (kept - u) / TICK;
        next_u = kept;
    }
    vp.vel = vec4<f32>(vel, 0.0);
    tk_vp[gid] = vp;
    tk_off_out[gid] = vec4<f32>(next_u, 0.0);
}

// ---------- Pass 8: rise_gather ----------
@group(0) @binding(0) var<uniform> u_rg: Uniforms;
@group(0) @binding(1) var<storage, read> rg_topo: array<u32>;
@group(0) @binding(2) var<storage, read> rg_fv: array<FrameVert>;
@group(0) @binding(3) var<storage, read> rg_off: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> rg_rise: array<f32>;

@compute @workgroup_size(256)
fn rise_gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let gid = id.x;
    let total = u_rg.n_people * u_rg.n_verts;
    if (gid >= total) {
        return;
    }
    let p = gid / u_rg.n_verts;
    let v = gid - p * u_rg.n_verts;
    let v_base = p * u_rg.n_verts;
    let j_base = u_rg.n_verts + 1u;
    let e0 = rg_topo[v];
    let e1 = rg_topo[v + 1u];
    let gi = rg_fv[gid].goal_stiff.xyz;
    let oi = rg_off[gid].xyz;
    var gather = 0.0;
    var w = 0.0;
    for (var ei = e0; ei < e1; ei = ei + 1u) {
        let j = v_base + rg_topo[j_base + ei];
        let e = rg_fv[j].goal_stiff.xyz - gi;
        let denom = max(dot(e, e), 1e-8);
        gather = gather - dot(rg_off[j].xyz - oi, e) / denom;
        w = w + 1.0;
    }
    rg_rise[gid] = gather * 2.0 / max(w, 1.0);
}

// ---------- Pass 9: rise_smooth ----------
@group(0) @binding(0) var<uniform> u_rs: Uniforms;
@group(0) @binding(1) var<storage, read> rs_topo: array<u32>;
@group(0) @binding(2) var<storage, read> rs_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> rs_out: array<f32>;

@compute @workgroup_size(256)
fn rise_smooth(@builtin(global_invocation_id) id: vec3<u32>) {
    let gid = id.x;
    let total = u_rs.n_people * u_rs.n_verts;
    if (gid >= total) {
        return;
    }
    let p = gid / u_rs.n_verts;
    let v = gid - p * u_rs.n_verts;
    let v_base = p * u_rs.n_verts;
    let j_base = u_rs.n_verts + 1u;
    let e0 = rs_topo[v];
    let e1 = rs_topo[v + 1u];
    var sum = 0.0;
    for (var ei = e0; ei < e1; ei = ei + 1u) {
        sum = sum + rs_in[v_base + rs_topo[j_base + ei]];
    }
    let deg = max(e1 - e0, 1u);
    rs_out[gid] = 0.4 * rs_in[gid] + 0.6 * sum / f32(deg);
}

// ---------- Pass 10: commit_prev (read-only PersonState — ZERO data race!) ----------
@group(0) @binding(0) var<uniform> u_cp: Uniforms;
@group(0) @binding(1) var<storage, read> cp_ps: array<PersonState>;
@group(0) @binding(2) var<storage, read> cp_fv: array<FrameVert>;
@group(0) @binding(3) var<storage, read_write> cp_prev: array<PrevFrame>;

@compute @workgroup_size(256)
fn commit_prev(@builtin(global_invocation_id) id: vec3<u32>) {
    let gid = id.x;
    let total = u_cp.n_people * u_cp.n_verts;
    if (gid >= total) {
        return;
    }
    let p = gid / u_cp.n_verts;
    let ps = cp_ps[p];
    let goal = cp_fv[gid].goal_stiff.xyz;
    if (ps.cut == 0u) {
        let prev_last = cp_prev[gid].last.xyz;
        cp_prev[gid].speed = vec4<f32>((goal - prev_last) * u_cp.inv_dt, 0.0);
    }
    cp_prev[gid].last = vec4<f32>(goal, 0.0);
}

// ---------- Pass 11: commit_person (1 thread per person — ZERO data race!) ----------
@group(0) @binding(0) var<uniform> u_cm: Uniforms;
@group(0) @binding(1) var<storage, read_write> cm_ps: array<PersonState>;

@compute @workgroup_size(64)
fn commit_person(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = id.x;
    if (p >= u_cm.n_people) {
        return;
    }
    var ps = cm_ps[p];
    if (ps.cut != 0u) {
        if (ps.update_cut != 0u) {
            ps.left = 0.0;
            ps.started = 1u;
        }
    } else {
        let at_end = TICK - ps.left + f32(ps.n_ticks) * TICK;
        ps.left = u_cm.dt - (at_end - TICK);
        ps.started = 2u;
    }
    cm_ps[p] = ps;
}

// ---------- Pass 12: finalize_out ----------
@group(0) @binding(0) var<uniform> u_fo: Uniforms;
@group(0) @binding(1) var<storage, read> fo_ps: array<PersonState>;
@group(0) @binding(2) var<storage, read> fo_static: array<VertStatic>;
@group(0) @binding(3) var<storage, read> fo_fv: array<FrameVert>;
@group(0) @binding(4) var<storage, read> fo_off: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> fo_vp: array<VelPace>;
@group(0) @binding(6) var<storage, read> fo_rise: array<f32>;
@group(0) @binding(7) var<storage, read_write> fo_creep: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> fo_out: array<vec4<f32>>;

@compute @workgroup_size(256)
fn finalize_out(@builtin(global_invocation_id) id: vec3<u32>) {
    let gid = id.x;
    let total = u_fo.n_people * u_fo.n_verts;
    if (gid >= total) {
        return;
    }
    let p = gid / u_fo.n_verts;
    let ps = fo_ps[p];
    let st = fo_static[gid];
    let fv = fo_fv[gid];
    let off = fo_off[gid].xyz;
    var creep = fo_creep[gid].xyz;
    if (ps.cut == 0u) {
        let slack = ps.slack_ctrl * unpack_loose_support(st).x;
        creep = mix(creep, off * (CREEP * slack), u_fo.creep_back);
        fo_creep[gid] = vec4<f32>(creep, 0.0);
    }
    let swell = 0.5 * unpack_fat_muscle(st).x * clamp(fo_rise[gid], -0.4, 0.4);
    let move_v = off + creep + fo_vp[gid].vel.xyz * ps.left + fv_out(fv) * swell;
    fo_out[gid] = vec4<f32>(fv.goal_stiff.xyz + move_v * ps.amount, 0.0);
}

// ---------- Pass 13: hang_swing (strictly uniform barriers) ----------
@group(0) @binding(0) var<uniform> u_hw: Uniforms;
@group(0) @binding(1) var<storage, read> hw_ps: array<PersonState>;
@group(0) @binding(2) var<storage, read> hw_fv: array<FrameVert>;
@group(0) @binding(3) var<storage, read> hw_hang: array<HangState>;
@group(0) @binding(4) var<storage, read> hw_share: array<ShareEntry>;
@group(0) @binding(5) var<storage, read_write> hw_out: array<vec4<f32>>;

var<workgroup> sh_hw_at: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn hang_swing(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let hid = wid.x;
    let valid = hid < u_hw.n_people * 2u;
    var share_start = 0u;
    var share_len = 0u;
    var v_base = 0u;
    var p = 0u;
    var h: HangState;
    if (valid) {
        p = hid / 2u;
        h = hw_hang[hid];
        share_start = h.share_start;
        share_len = h.share_len;
        v_base = p * u_hw.n_verts;
    }
    var at_acc = vec3<f32>(0.0);
    var i = lid.x;
    while (i < share_len) {
        let se = hw_share[share_start + i];
        at_acc = at_acc + hw_fv[v_base + se.vert].goal_stiff.xyz * se.weight;
        i = i + 64u;
    }
    sh_hw_at[lid.x] = vec4<f32>(at_acc, 0.0);
    workgroupBarrier();
    var stride = 32u;
    while (stride > 0u) {
        if (lid.x < stride) {
            sh_hw_at[lid.x] = sh_hw_at[lid.x] + sh_hw_at[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (!valid || share_len == 0u) {
        return;
    }
    let ps = hw_ps[p];
    let ahead = ps.left;
    let long_len = h.depth + 0.03;
    let axis = normalize_or(h.mean_out.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let root = sh_hw_at[0].xyz / max(h.weight_sum, 1e-6) - axis * long_len;
    let off = h.off.xyz + h.vel.xyz * ahead;
    let slide = off * SLIDE;
    let tip = axis * long_len + off - slide;
    let trail = h.trail.xyz + h.trail_vel.xyz * ahead;
    let stretch = clamp(length(tip) / long_len, 0.6, 1.6);
    let inv_sqrt_s = inverseSqrt(stretch);
    let turn = quat_from_rotation_arc(axis, normalize_or(tip, axis));
    var j = lid.x;
    while (j < share_len) {
        let se = hw_share[share_start + j];
        let gid = v_base + se.vert;
        let r = hw_fv[gid].goal_stiff.xyz - root;
        let along = axis * dot(axis, r);
        let front = clamp(dot(axis, r) / long_len, 0.0, 1.0);
        let swing = quat_mul_vec3(turn, along * stretch + (r - along) * inv_sqrt_s) - r;
        let add = (slide + swing + trail * (front * front)) * se.weight * ps.amount;
        hw_out[gid] = vec4<f32>(hw_out[gid].xyz + add, 0.0);
        j = j + 64u;
    }
}
