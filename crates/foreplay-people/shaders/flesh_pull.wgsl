// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Moonshot M1: Pull-Pipeline Vertex-Shader Flesh (`flesh_pull.wgsl`).
//
// Eliminates `res_reconstruct` and the full-crowd `out_buf` (`29.5 MB` for 100 people
// at 18,439 verts) completely:
//   - Compute Pass 1: `res_solve` (32 threads/person, 240 Hz modal springs; 8/8 SB)
//   - Compute Pass 2: `res_hang_state_only` (64 threads/breast, writes compact 80 B
//     `HangPull` tuple per breast = 16 KB total instead of touching `out_buf`; 8/8 SB)
//   - Render Pass:    `vs_pull` evaluates ArmRaise + Dual-Quat/Shoulder-LBS +
//     MuscleRig::bulge top-4 + ModalJiggle K=24 + breath + breast Hang::swing directly
//     in the vertex shader ONLY for frustum-visible instances! (8/8 read-only SB)
//
// Strictly within `wgpu::Limits::default()` (<= 8 storage buffers per stage, no shader-f16,
// no `ptr<storage, ...>` function parameters, no WGSL reserved keywords).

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
const MODAL_COUNT: u32 = 24u;
const FRAC_PI_2_SQ: f32 = 2.4674011002723395;
const MAX_COL_T: f32 = 0.08;

struct ResidentUniforms {
    n_people: u32,
    n_verts: u32,
    n_bones: u32,
    n_strands: u32,
    dt: f32,
    inv_dt: f32,
    creep_back: f32,
    arm_d_max: f32,
    humerus_l: u32,
    radius_l: u32,
    humerus_r: u32,
    radius_r: u32,
}; // 48 bytes

struct PullUniforms {
    view_proj: mat4x4<f32>,
    n_people: u32,
    n_verts: u32,
    n_bones: u32,
    n_strands: u32,
    dt: f32,
    inv_dt: f32,
    creep_back: f32,
    arm_d_max: f32,
    humerus_l: u32,
    radius_l: u32,
    humerus_r: u32,
    radius_r: u32,
    n_visible: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}; // 128 bytes

struct PersonCtrl {
    amount: f32,
    firmness: f32,
    air: f32,
    slack_ctrl: f32,
    even: f32,
    hang_firm: f32,
    left: f32,
    started: u32,
    reset_req: u32,
    // bits 0..2: cut flags (bit 0 = cut, bit 1 = update_cut); bits 2..32: template_id
    flags_tpl: u32,
    // f16x2: (arm_raise_share_l, arm_raise_lower_l)
    arm_l_p: u32,
    // f16x2: (arm_raise_share_r, arm_raise_lower_r)
    arm_r_p: u32,
}; // 48 bytes

struct ResFrameCtrl {
    amount: f32,
    firmness: f32,
    air: f32,
    slack_ctrl: f32,
    even: f32,
    hang_firm: f32,
    reset_req: u32,
    arm_l_p: u32,
    arm_r_p: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}; // 48 bytes

struct DualBone {
    real: vec4<f32>,
    dual: vec4<f32>,
}; // 32 bytes

struct VertRest {
    pos_x: f32,
    pos_y: f32,
    pos_z: f32,
    bones_u8: u32,
    w01: u32,
    w23: u32,
    // snorm10x3 over [-arm_d_max, +arm_d_max] + bits 30..32 side (0=none, 1=L, 2=R)
    arm_move: u32,
    arm_lower: u32,
}; // 32 bytes

struct ModeStatic {
    anchor: u32,
    is_active: u32,
    bones_u8: u32,
    _pad: u32,
    w01: u32,
    w23: u32,
    params_p: vec2<u32>,
    norm_tense_p: vec2<u32>,
    _pad1: vec2<u32>,
}; // 48 bytes

struct ModeState {
    off: vec4<f32>,
    vel: vec4<f32>,
    pace: vec4<f32>,
    creep: vec4<f32>,
    last: vec4<f32>,
    speed: vec4<f32>,
    disp: vec4<f32>,
    out_n: vec4<f32>,
}; // 128 bytes

struct HangStatic {
    share_start: u32,
    share_len: u32,
    depth: f32,
    stiffness: f32,
}; // 16 bytes

struct HangState {
    off: vec4<f32>,
    vel: vec4<f32>,
    trail: vec4<f32>,
    trail_vel: vec4<f32>,
    pace: vec4<f32>,
    last: vec4<f32>,
    speed: vec4<f32>,
    mean_out: vec4<f32>,
    mean_at: vec4<f32>,
    weight_sum: f32,
    mean_support: f32,
    prev_left: f32,
    _p1: f32,
}; // 160 bytes

struct HangPull {
    root_len: vec4<f32>,     // xyz = root, w = long_len (> 0 when valid)
    axis_stretch: vec4<f32>, // xyz = axis, w = stretch
    turn: vec4<f32>,         // rotation arc quaternion (xyzw)
    slide_inv: vec4<f32>,    // xyz = slide, w = inv_sqrt_stretch
    trail_amt: vec4<f32>,    // xyz = trail, w = ctrl.amount
}; // 80 bytes

struct ShareEntry {
    vert: u32,
    weight: f32,
    bones_u8: u32,
    support_share_p: u32,
    w01: u32,
    w23: u32,
    norm_breath_p: vec2<u32>,
}; // 32 bytes

struct VertModal {
    mode_pack: u32,
    amp_breath: u32,
}; // 8 bytes

struct VertBulge {
    ids: u32,
    t0123: u32,
    norm_oct: u32,
    bone_scale: u32,
}; // 16 bytes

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

fn unpack_bone(packed: u32, k: u32) -> u32 {
    return (packed >> (k * 8u)) & 0xffu;
}

fn unpack_w4(w01: u32, w23: u32) -> vec4<f32> {
    let a = unpack2x16unorm(w01);
    let b = unpack2x16unorm(w23);
    return vec4<f32>(a.x, a.y, b.x, b.y);
}

fn unpack_snorm10(v: u32) -> f32 {
    let s = (i32(v << 22u)) >> 22;
    return clamp(f32(s) / 511.0, -1.0, 1.0);
}

fn unpack_arm_delta(packed: u32, arm_l: vec2<f32>, arm_r: vec2<f32>, is_lower: bool, scale: f32) -> vec3<f32> {
    let side = packed >> 30u;
    if (side == 0u) {
        return vec3<f32>(0.0);
    }
    let pair = select(arm_r, arm_l, side == 1u);
    let t = select(pair.x, pair.y, is_lower);
    if (t <= 0.0) {
        return vec3<f32>(0.0);
    }
    let d = vec3<f32>(
        unpack_snorm10(packed & 0x3ffu),
        unpack_snorm10((packed >> 10u) & 0x3ffu),
        unpack_snorm10((packed >> 20u) & 0x3ffu),
    );
    return d * (scale * t);
}

fn quat_mul_vec3(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn dual_apply_point(db: DualBone, p: vec3<f32>) -> vec3<f32> {
    let r = db.real;
    let d = db.dual;
    let t = 2.0 * (r.w * d.xyz - d.w * r.xyz + cross(r.xyz, d.xyz));
    return quat_mul_vec3(r, p) + t;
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
    return q / max(sqrt(dot(q, q)), 1e-6);
}

fn decode_oct_snorm16x2(packed: u32) -> vec3<f32> {
    let e = unpack2x16snorm(packed);
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-v.z, 0.0);
    v.x = v.x + select(t, -t, v.x >= 0.0);
    v.y = v.y + select(t, -t, v.y >= 0.0);
    return normalize_or(v, vec3<f32>(0.0, 1.0, 0.0));
}

// Mirrors foreplay-anatomy/src/skinning.rs::blend + rigged.rs::raise_arms.
fn skin_vert(
    vr: VertRest,
    db0: DualBone,
    db1: DualBone,
    db2: DualBone,
    db3: DualBone,
    arm_l: vec2<f32>,
    arm_r: vec2<f32>,
    arm_d_max: f32,
    h_l: u32,
    f_l: u32,
    h_r: u32,
    f_r: u32,
) -> vec3<f32> {
    let p = vec3<f32>(vr.pos_x, vr.pos_y, vr.pos_z)
        + unpack_arm_delta(vr.arm_move, arm_l, arm_r, false, arm_d_max)
        + unpack_arm_delta(vr.arm_lower, arm_l, arm_r, true, arm_d_max);
    let w = unpack_w4(vr.w01, vr.w23);

    var arm_w = 0.0;
    var trunk_w = 0.0;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let bk = unpack_bone(vr.bones_u8, k);
        if (bk == h_l || bk == h_r) {
            arm_w = arm_w + w[k];
        } else if (bk != f_l && bk != f_r) {
            trunk_w = trunk_w + w[k];
        }
    }
    let flat = min(min(arm_w, trunk_w) * 10.0, 1.0);

    var round_p = vec3<f32>(0.0);
    if (flat < 1.0) {
        let first = db0.real;
        let s0 = select(w[0], -w[0], dot(db0.real, first) < 0.0);
        let s1 = select(w[1], -w[1], dot(db1.real, first) < 0.0);
        let s2 = select(w[2], -w[2], dot(db2.real, first) < 0.0);
        let s3 = select(w[3], -w[3], dot(db3.real, first) < 0.0);
        var r = db0.real * s0 + db1.real * s1 + db2.real * s2 + db3.real * s3;
        var d = db0.dual * s0 + db1.dual * s1 + db2.dual * s2 + db3.dual * s3;
        let inv_n = 1.0 / max(sqrt(dot(r, r)), 1e-9);
        r = r * inv_n;
        d = d * inv_n;
        let inner = cross(r.xyz, p);
        let swing = cross(r.xyz, inner + r.w * p);
        let side = cross(r.xyz, d.xyz);
        round_p = p + 2.0 * (swing + r.w * d.xyz - d.w * r.xyz + side);
    }
    if (flat <= 0.0) {
        return round_p;
    }
    let plain = dual_apply_point(db0, p) * w[0]
        + dual_apply_point(db1, p) * w[1]
        + dual_apply_point(db2, p) * w[2]
        + dual_apply_point(db3, p) * w[3];
    return round_p + (plain - round_p) * flat;
}

// ---------- Compute Pass 1: res_solve (1 workgroup of 32 threads per person; 8/8 SB) ----------
@group(0) @binding(0) var<uniform> u_rs: ResidentUniforms;
@group(0) @binding(1) var<storage, read_write> rs_ctrl: array<PersonCtrl>;
@group(0) @binding(2) var<storage, read> rs_duals: array<DualBone>;
@group(0) @binding(3) var<storage, read> rs_stand: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> rs_vrest: array<VertRest>;
@group(0) @binding(5) var<storage, read> rs_mstatic: array<ModeStatic>;
@group(0) @binding(6) var<storage, read_write> rs_mstate: array<ModeState>;
@group(0) @binding(7) var<storage, read> rs_tense: array<f32>;
@group(0) @binding(8) var<storage, read> rs_fctrl: array<ResFrameCtrl>;

var<workgroup> sh_cut_far: array<f32, 2>;

@compute @workgroup_size(32)
fn res_solve(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let p = wid.x;
    if (p >= u_rs.n_people) {
        return;
    }
    let mi = lid.x;
    var ctrl = rs_ctrl[p];
    let fc = rs_fctrl[p];
    ctrl.amount = fc.amount;
    ctrl.firmness = fc.firmness;
    ctrl.air = fc.air;
    ctrl.slack_ctrl = fc.slack_ctrl;
    ctrl.even = fc.even;
    ctrl.hang_firm = fc.hang_firm;
    ctrl.reset_req = max(ctrl.reset_req, fc.reset_req);
    ctrl.arm_l_p = fc.arm_l_p;
    ctrl.arm_r_p = fc.arm_r_p;
    let tpl_id = ctrl.flags_tpl >> 2u;
    let vr_base = tpl_id * u_rs.n_verts;
    let b_base = p * u_rs.n_bones;
    let m_base = p * MODAL_COUNT;
    let arm_l = unpack2x16float(ctrl.arm_l_p);
    let arm_r = unpack2x16float(ctrl.arm_r_p);

    var mst: ModeStatic;
    var st: ModeState;
    var goal = vec3<f32>(0.0);
    var out_n = vec3<f32>(0.0, 1.0, 0.0);
    var pull = vec3<f32>(0.0);
    var f = 0.0;
    var m = 0.0;
    var loose = 0.0;
    var support = 0.0;
    var tense = 0.0;
    var mode_on = false;

    if (mi < MODAL_COUNT) {
        mst = rs_mstatic[m_base + mi];
        st = rs_mstate[m_base + mi];
        mode_on = mst.is_active != 0u;
        if (mode_on) {
            let ws = unpack_w4(mst.w01, mst.w23);
            let nb_xy = unpack2x16float(mst.norm_tense_p.x);
            let nb_zt = unpack2x16float(mst.norm_tense_p.y);
            let n_local = vec3<f32>(nb_xy.x, nb_xy.y, nb_zt.x);
            if (u_rs.n_strands != 0u) {
                tense = rs_tense[m_base + mi];
            } else {
                tense = nb_zt.y;
            }
            let fm = unpack2x16float(mst.params_p.x);
            let ls = unpack2x16float(mst.params_p.y);
            f = fm.x;
            m = fm.y;
            loose = ls.x;
            support = ls.y;

            var out_sum = vec3<f32>(0.0);
            var pull_sum = vec3<f32>(0.0);
            for (var k = 0u; k < 4u; k = k + 1u) {
                let w = ws[k];
                if (w > 0.0) {
                    let bi = b_base + unpack_bone(mst.bones_u8, k);
                    let q = rs_duals[bi].real;
                    let sv = rs_stand[bi].xyz;
                    let tilt = GRAVITY - quat_mul_vec3(q, sv);
                    out_sum = out_sum + quat_mul_vec3(q, n_local) * w;
                    pull_sum = pull_sum + tilt * w;
                }
            }
            out_n = normalize_or(out_sum, vec3<f32>(0.0, 1.0, 0.0));
            pull = pull_sum;
            let vr_a = rs_vrest[vr_base + mst.anchor];
            goal = skin_vert(
                vr_a,
                rs_duals[b_base + unpack_bone(vr_a.bones_u8, 0u)],
                rs_duals[b_base + unpack_bone(vr_a.bones_u8, 1u)],
                rs_duals[b_base + unpack_bone(vr_a.bones_u8, 2u)],
                rs_duals[b_base + unpack_bone(vr_a.bones_u8, 3u)],
                arm_l,
                arm_r,
                u_rs.arm_d_max,
                u_rs.humerus_l,
                u_rs.radius_l,
                u_rs.humerus_r,
                u_rs.radius_r,
            );
            if (mi == 8u) {
                sh_cut_far[0] = length(goal - st.last.xyz);
            } else if (mi == 20u) {
                sh_cut_far[1] = length(goal - st.last.xyz);
            }
        } else {
            if (mi == 8u) {
                sh_cut_far[0] = 0.0;
            } else if (mi == 20u) {
                sh_cut_far[1] = 0.0;
            }
        }
    }
    workgroupBarrier();

    let dt_ok = u_rs.dt >= 1e-6 && u_rs.dt <= 0.25;
    let was_started = (ctrl.started != 0u) && (ctrl.reset_req == 0u);
    let cut = (!was_started) || (!dt_ok) || (min(sh_cut_far[0], sh_cut_far[1]) > 60.0 * u_rs.dt);
    let update_cut = (!was_started) || (u_rs.dt != 0.0);
    var new_left = ctrl.left;

    if (mi < MODAL_COUNT && mode_on) {
        let slack = ctrl.slack_ctrl * loose;
        let tc = clamp(tense, 0.0, 1.0);
        let give = f * f / FAT + m * m / (MUSCLE * (1.0 + TENSED * tc));
        let own = FRAC_PI_2_SQ / max(give, 1e-6);
        let firm = max(ctrl.firmness, 0.05);
        let k0 = own * (1.0 + support) / (1.0 + SLACK_SOFT * slack) * (firm * firm);
        let fm_d = f * f / FAT;
        let mm_d = m * m / MUSCLE;
        let damp = DAMPING + (TENSED_DAMPING - DAMPING) * clamp(tense / TENSED_AT, 0.0, 1.0) * mm_d / max(fm_d + mm_d, 1e-9);
        let reach = (FAT_REACH * f + MUSCLE_REACH * m * (1.0 - 0.8 * tc)) * (1.0 + SLACK_REACH * slack) + 1e-4;

        if (cut) {
            if (update_cut) {
                let off = held(pull / k0, reach);
                st.off = vec4<f32>(off, 0.0);
                st.creep = vec4<f32>(off * (CREEP * slack), 0.0);
                st.vel = vec4<f32>(0.0);
                st.pace = vec4<f32>(0.0);
                st.speed = vec4<f32>(0.0);
                st.last = vec4<f32>(goal, 0.0);
                new_left = 0.0;
            }
        } else {
            let speed_cur = (goal - st.last.xyz) * u_rs.inv_dt;
            var u = st.off.xyz;
            var vel = st.vel.xyz;
            var pace = st.pace.xyz;
            let prev_sp = st.speed.xyz;
            var at = TICK - ctrl.left;
            let c = 2.0 * damp * sqrt(k0);
            while (at <= u_rs.dt + 1e-7) {
                let s = min(at / u_rs.dt, 1.0);
                let target_s = mix(prev_sp, speed_cur, s);
                let next_pace = pace + held((target_s - pace) * ctrl.even, HARDEST * TICK);
                let kick = pace - next_pace;
                pace = next_pace;

                let ul = length(u) / reach;
                let k = k0 * (1.0 + 2.0 * ul * ul);
                let lift = out_n * dot(out_n, u) * (PRESS - 1.0) * k;
                let force = pull - u * k - lift;
                vel = (vel + kick + force * TICK) / (1.0 + c * TICK + PRESS * k * TICK * TICK);
                var next_u = u + vel * TICK;
                let kept = held(next_u, reach);
                if (any(kept != next_u)) {
                    vel = (kept - u) / TICK;
                    next_u = kept;
                }
                u = next_u;
                at = at + TICK;
            }
            new_left = u_rs.dt - (at - TICK);
            st.off = vec4<f32>(u, 0.0);
            st.vel = vec4<f32>(vel, 0.0);
            st.pace = vec4<f32>(pace, 0.0);
            st.speed = vec4<f32>(speed_cur, 0.0);
            st.last = vec4<f32>(goal, 0.0);
            st.creep = vec4<f32>(mix(st.creep.xyz, u * (CREEP * slack), u_rs.creep_back), 0.0);
        }
        let disp = st.off.xyz + st.creep.xyz + st.vel.xyz * new_left;
        st.disp = vec4<f32>(disp, 0.0);
        st.out_n = vec4<f32>(out_n, 0.0);
        rs_mstate[m_base + mi] = st;
    }

    if (mi == 0u) {
        var next_ctrl = ctrl;
        if (cut) {
            if (update_cut) {
                next_ctrl.left = 0.0;
                next_ctrl.started = 1u;
            }
        } else {
            var at = TICK - ctrl.left;
            while (at <= u_rs.dt + 1e-7) {
                at = at + TICK;
            }
            next_ctrl.left = u_rs.dt - (at - TICK);
            next_ctrl.started = 1u;
        }
        next_ctrl.reset_req = 0u;
        let cut_bits = select(0u, 1u, cut) | select(0u, 2u, update_cut);
        next_ctrl.flags_tpl = (ctrl.flags_tpl & (~3u)) | cut_bits;
        rs_ctrl[p] = next_ctrl;
    }
}

// ---------- Compute Pass 2: res_hang_state_only (NO out_buf write; writes 80 B HangPull; 8/8 SB) ----------
@group(0) @binding(0) var<uniform> u_rh: ResidentUniforms;
@group(0) @binding(1) var<storage, read> rh_ctrl: array<PersonCtrl>;
@group(0) @binding(2) var<storage, read> rh_duals: array<DualBone>;
@group(0) @binding(3) var<storage, read> rh_stand: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> rh_vrest: array<VertRest>;
@group(0) @binding(5) var<storage, read> rh_hstatic: array<HangStatic>;
@group(0) @binding(6) var<storage, read_write> rh_hstate: array<HangState>;
@group(0) @binding(7) var<storage, read> rh_share: array<ShareEntry>;
@group(0) @binding(8) var<storage, read_write> rh_pull: array<HangPull>;

var<workgroup> sh_at: array<vec4<f32>, 64>;
var<workgroup> sh_pl: array<vec4<f32>, 64>;
var<workgroup> sh_up: array<vec4<f32>, 64>;
var<workgroup> sh_ou: array<vec4<f32>, 64>;
var<workgroup> sh_ws: array<vec2<f32>, 64>;

@compute @workgroup_size(64)
fn res_hang_state_only(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let hid = wid.x;
    let valid = hid < u_rh.n_people * 2u;
    var hs: HangStatic;
    var share_len = 0u;
    var vr_base = 0u;
    var b_base = 0u;
    var p = 0u;
    var arm_l = vec2<f32>(0.0);
    var arm_r = vec2<f32>(0.0);
    if (valid) {
        p = hid / 2u;
        let ctrl_p = rh_ctrl[p];
        hs = rh_hstatic[hid];
        share_len = hs.share_len;
        vr_base = (ctrl_p.flags_tpl >> 2u) * u_rh.n_verts;
        b_base = p * u_rh.n_bones;
        arm_l = unpack2x16float(ctrl_p.arm_l_p);
        arm_r = unpack2x16float(ctrl_p.arm_r_p);
    }
    var at_acc = vec3<f32>(0.0);
    var pl_acc = vec3<f32>(0.0);
    var up_acc = vec3<f32>(0.0);
    var ou_acc = vec3<f32>(0.0);
    var w_acc = 0.0;
    var sup_acc = 0.0;
    var i = lid.x;
    while (i < share_len) {
        let se = rh_share[hs.share_start + i];
        let ws = unpack_w4(se.w01, se.w23);
        let nb_xy = unpack2x16float(se.norm_breath_p.x);
        let nb_zb = unpack2x16float(se.norm_breath_p.y);
        let n_local = vec3<f32>(nb_xy.x, nb_xy.y, nb_zb.x);
        var ou_v = vec3<f32>(0.0);
        var up_v = vec3<f32>(0.0);
        var pl_v = vec3<f32>(0.0);
        for (var k = 0u; k < 4u; k = k + 1u) {
            let w = ws[k];
            if (w > 0.0) {
                let bi = b_base + unpack_bone(se.bones_u8, k);
                let q = rh_duals[bi].real;
                let sv = rh_stand[bi].xyz;
                ou_v = ou_v + quat_mul_vec3(q, n_local) * w;
                up_v = up_v + quat_mul_vec3(q, vec3<f32>(0.0, 1.0, 0.0)) * w;
                pl_v = pl_v + (GRAVITY - quat_mul_vec3(q, sv)) * w;
            }
        }
        let on = normalize_or(ou_v, vec3<f32>(0.0, 1.0, 0.0));
        let air = rh_ctrl[p].air;
        let vr_h1 = rh_vrest[vr_base + se.vert];
        let sk_p = skin_vert(
            vr_h1,
            rh_duals[b_base + unpack_bone(vr_h1.bones_u8, 0u)],
            rh_duals[b_base + unpack_bone(vr_h1.bones_u8, 1u)],
            rh_duals[b_base + unpack_bone(vr_h1.bones_u8, 2u)],
            rh_duals[b_base + unpack_bone(vr_h1.bones_u8, 3u)],
            arm_l,
            arm_r,
            u_rh.arm_d_max,
            u_rh.humerus_l,
            u_rh.radius_l,
            u_rh.humerus_r,
            u_rh.radius_r,
        );
        let g = sk_p + on * (nb_zb.y * air);
        at_acc = at_acc + g * se.weight;
        pl_acc = pl_acc + pl_v * se.weight;
        up_acc = up_acc + normalize_or(up_v, vec3<f32>(0.0, 1.0, 0.0)) * se.weight;
        ou_acc = ou_acc + on * se.weight;
        sup_acc = sup_acc + unpack2x16float(se.support_share_p).x * se.weight;
        w_acc = w_acc + se.weight;
        i = i + 64u;
    }
    sh_at[lid.x] = vec4<f32>(at_acc, 0.0);
    sh_pl[lid.x] = vec4<f32>(pl_acc, 0.0);
    sh_up[lid.x] = vec4<f32>(up_acc, 0.0);
    sh_ou[lid.x] = vec4<f32>(ou_acc, 0.0);
    sh_ws[lid.x] = vec2<f32>(w_acc, sup_acc);
    workgroupBarrier();
    var stride = 32u;
    while (stride > 0u) {
        if (lid.x < stride) {
            sh_at[lid.x] = sh_at[lid.x] + sh_at[lid.x + stride];
            sh_pl[lid.x] = sh_pl[lid.x] + sh_pl[lid.x + stride];
            sh_up[lid.x] = sh_up[lid.x] + sh_up[lid.x + stride];
            sh_ou[lid.x] = sh_ou[lid.x] + sh_ou[lid.x + stride];
            sh_ws[lid.x] = sh_ws[lid.x] + sh_ws[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (lid.x == 0u && valid) {
        if (share_len == 0u) {
            var zero_hp: HangPull;
            zero_hp.root_len = vec4<f32>(0.0);
            zero_hp.axis_stretch = vec4<f32>(0.0, 0.0, 1.0, 1.0);
            zero_hp.turn = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            zero_hp.slide_inv = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            zero_hp.trail_amt = vec4<f32>(0.0);
            rh_pull[hid] = zero_hp;
            return;
        }
        let ctrl = rh_ctrl[p];
        var st = rh_hstate[hid];
        let denom = max(sh_ws[0].x, 1e-6);
        let mean_at = sh_at[0].xyz / denom;
        let mean_pl = sh_pl[0].xyz / denom;
        let mean_up = normalize_or(sh_up[0].xyz / denom, vec3<f32>(0.0, 1.0, 0.0));
        let mean_out = normalize_or(sh_ou[0].xyz / denom, vec3<f32>(0.0, 0.0, 1.0));
        let mean_sup = sh_ws[0].y / denom;
        let cut = (ctrl.flags_tpl & 1u) != 0u;
        let update_cut = (ctrl.flags_tpl & 2u) != 0u;
        if (cut) {
            if (update_cut) {
                st.off = vec4<f32>(held(mean_pl / hs.stiffness, hs.depth), 0.0);
                st.vel = vec4<f32>(0.0);
                st.trail = vec4<f32>(0.0);
                st.trail_vel = vec4<f32>(0.0);
                st.pace = vec4<f32>(0.0);
                st.speed = vec4<f32>(0.0);
                st.last = vec4<f32>(mean_at, 0.0);
            }
        } else {
            let s0 = st.speed.xyz;
            let s1 = (mean_at - st.last.xyz) * u_rh.inv_dt;
            let firm = ctrl.hang_firm * (1.0 + mean_sup);
            let k = hs.stiffness * firm;
            let reach = 1.4 * hs.depth;
            var pace = st.pace.xyz;
            var hoff = st.off.xyz;
            var hvel = st.vel.xyz;
            var htr = st.trail.xyz;
            var htv = st.trail_vel.xyz;
            var at = TICK - st.prev_left;
            while (at <= u_rh.dt + 1e-7) {
                let s = min(at / u_rh.dt, 1.0);
                let target_s = mix(s0, s1, s);
                let next_pace = pace + held((target_s - pace) * ctrl.even, HARDEST * TICK);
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
                at = at + TICK;
            }
            st.off = vec4<f32>(hoff, 0.0);
            st.vel = vec4<f32>(hvel, 0.0);
            st.trail = vec4<f32>(htr, 0.0);
            st.trail_vel = vec4<f32>(htv, 0.0);
            st.pace = vec4<f32>(pace, 0.0);
            st.speed = vec4<f32>(s1, 0.0);
            st.last = vec4<f32>(mean_at, 0.0);
        }
        st.prev_left = ctrl.left;
        st.mean_out = vec4<f32>(mean_out, 0.0);
        st.mean_at = vec4<f32>(mean_at, 0.0);
        st.weight_sum = denom;
        rh_hstate[hid] = st;

        let ahead = ctrl.left;
        let long_len = hs.depth + 0.03;
        let axis = normalize_or(st.mean_out.xyz, vec3<f32>(0.0, 0.0, 1.0));
        let root = st.mean_at.xyz - axis * long_len;
        let off = st.off.xyz + st.vel.xyz * ahead;
        let slide = off * SLIDE;
        let tip = axis * long_len + off - slide;
        let trail = st.trail.xyz + st.trail_vel.xyz * ahead;
        let stretch = clamp(length(tip) / long_len, 0.6, 1.6);
        let inv_sqrt_s = inverseSqrt(stretch);
        let turn = quat_from_rotation_arc(axis, normalize_or(tip, axis));
        var hp: HangPull;
        hp.root_len = vec4<f32>(root, long_len);
        hp.axis_stretch = vec4<f32>(axis, stretch);
        hp.turn = turn;
        hp.slide_inv = vec4<f32>(slide, inv_sqrt_s);
        hp.trail_amt = vec4<f32>(trail, ctrl.amount);
        rh_pull[hid] = hp;
    }
}

// ---------- Render Pass: vs_pull (reads template VertRest + DualBone + Modal + Bulge + thick + HangPull; 8/8 RO SB) ----------
@group(0) @binding(0) var<uniform> u_vp: PullUniforms;
@group(0) @binding(1) var<storage, read> vp_ctrl: array<PersonCtrl>;
@group(0) @binding(2) var<storage, read> vp_duals: array<DualBone>;
@group(0) @binding(3) var<storage, read> vp_vrest: array<VertRest>;
@group(0) @binding(4) var<storage, read> vp_vmodal: array<VertModal>;
@group(0) @binding(5) var<storage, read> vp_mstate: array<ModeState>;
@group(0) @binding(6) var<storage, read> vp_vbulge: array<VertBulge>;
@group(0) @binding(7) var<storage, read> vp_thick: array<f32>;
@group(0) @binding(8) var<storage, read> vp_hang_pull: array<HangPull>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) tint: vec3<f32>,
};

@vertex
fn vs_pull(
    @builtin(vertex_index) vid: u32,
    @location(0) person_id: u32,
    @location(1) world_offset: vec3<f32>,
    @location(2) hang_pack: u32,
) -> VsOut {
    let p = person_id;
    let lv = vid;
    let gid = p * u_vp.n_verts + lv;
    let ctrl = vp_ctrl[p];
    let tpl_id = ctrl.flags_tpl >> 2u;
    let b_base = p * u_vp.n_bones;
    let arm_l = unpack2x16float(ctrl.arm_l_p);
    let arm_r = unpack2x16float(ctrl.arm_r_p);

    let vr_v = vp_vrest[tpl_id * u_vp.n_verts + lv];
    let db0 = vp_duals[b_base + unpack_bone(vr_v.bones_u8, 0u)];
    let db1 = vp_duals[b_base + unpack_bone(vr_v.bones_u8, 1u)];
    let db2 = vp_duals[b_base + unpack_bone(vr_v.bones_u8, 2u)];
    let db3 = vp_duals[b_base + unpack_bone(vr_v.bones_u8, 3u)];
    let pos0 = skin_vert(
        vr_v,
        db0,
        db1,
        db2,
        db3,
        arm_l,
        arm_r,
        u_vp.arm_d_max,
        u_vp.humerus_l,
        u_vp.radius_l,
        u_vp.humerus_r,
        u_vp.radius_r,
    );

    var final_pos = pos0;
    let vm = vp_vmodal[gid];
    let share = f32((vm.mode_pack >> 10u) & 0xffu) / 255.0;
    if (share != 0.0) {
        let m0 = vm.mode_pack & 0x1fu;
        let m1 = (vm.mode_pack >> 5u) & 0x1fu;
        let w0 = f32(vm.mode_pack >> 18u) / 16383.0;
        let ab = unpack2x16float(vm.amp_breath);
        let amp = ab.x;
        let breath = ab.y;
        let m_base = p * MODAL_COUNT;
        let s0 = vp_mstate[m_base + m0];
        let s1 = vp_mstate[m_base + m1];
        var delta = (s0.disp.xyz * w0 + s1.disp.xyz * (1.0 - w0)) * (amp * ctrl.amount);
        var breath_n = vec3<f32>(0.0, 1.0, 0.0);
        var have_breath_n = false;

        if (u_vp.n_strands != 0u) {
            let vb = vp_vbulge[gid];
            let t_max_norm = f32((vb.bone_scale >> 24u) & 0xffu) / 255.0;
            let t_max = t_max_norm * t_max_norm * MAX_COL_T;
            let need_n = (t_max > 0.0) || (ctrl.air != 0.0 && breath != 0.0);
            if (need_n) {
                let n_rest = decode_oct_snorm16x2(vb.norm_oct);
                let bn0 = vb.bone_scale & 0xffu;
                let bn1 = (vb.bone_scale >> 8u) & 0xffu;
                let rb0 = unpack_bone(vr_v.bones_u8, 0u);
                let rb1 = unpack_bone(vr_v.bones_u8, 1u);
                let rb2 = unpack_bone(vr_v.bones_u8, 2u);
                let rb3 = unpack_bone(vr_v.bones_u8, 3u);
                var q0 = db0.real;
                if (bn0 != rb0) {
                    if (bn0 == rb1) { q0 = db1.real; }
                    else if (bn0 == rb2) { q0 = db2.real; }
                    else if (bn0 == rb3) { q0 = db3.real; }
                    else { q0 = vp_duals[b_base + bn0].real; }
                }
                var q1 = db1.real;
                if (bn1 != rb1) {
                    if (bn1 == rb0) { q1 = db0.real; }
                    else if (bn1 == rb2) { q1 = db2.real; }
                    else if (bn1 == rb3) { q1 = db3.real; }
                    else { q1 = vp_duals[b_base + bn1].real; }
                }
                let wb0 = f32((vb.bone_scale >> 16u) & 0xffu) / 255.0;
                let s1q = select(1.0 - wb0, -(1.0 - wb0), dot(q0, q1) < 0.0);
                let qb = q0 * wb0 + q1 * s1q;
                let qbn = qb / max(sqrt(dot(qb, qb)), 1e-9);
                breath_n = normalize_or(quat_mul_vec3(qbn, n_rest), vec3<f32>(0.0, 1.0, 0.0));
                have_breath_n = true;
            }
            if (t_max > 0.0) {
                let t4 = unpack4x8unorm(vb.t0123) * t_max;
                let s_base = p * u_vp.n_strands;
                let sum = t4.x * vp_thick[s_base + (vb.ids & 0xffu)]
                    + t4.y * vp_thick[s_base + ((vb.ids >> 8u) & 0xffu)]
                    + t4.z * vp_thick[s_base + ((vb.ids >> 16u) & 0xffu)]
                    + t4.w * vp_thick[s_base + ((vb.ids >> 24u) & 0xffu)];
                let up = 0.03 * tanh(clamp(sum / 0.03, -10.0, 10.0));
                delta = delta + breath_n * up;
            }
        }

        if (ctrl.air != 0.0 && breath != 0.0) {
            if (!have_breath_n) {
                breath_n = normalize_or(s0.out_n.xyz * w0 + s1.out_n.xyz * (1.0 - w0), vec3<f32>(0.0, 1.0, 0.0));
            }
            delta = delta + breath_n * (breath * ctrl.air);
        }
        final_pos = pos0 + delta * share;
    }

    let hang_side = hang_pack & 3u;
    if (hang_side != 0u) {
        let hw = f32((hang_pack >> 2u) & 0x7fffu) / 32767.0;
        let hshare = f32((hang_pack >> 17u) & 0x7fffu) / 32767.0;
        let hp = vp_hang_pull[p * 2u + (hang_side - 1u)];
        let long_len = hp.root_len.w;
        if (long_len > 0.0) {
            let root = hp.root_len.xyz;
            let axis = hp.axis_stretch.xyz;
            let stretch = hp.axis_stretch.w;
            let r = pos0 - root;
            let along = axis * dot(axis, r);
            let front = clamp(dot(axis, r) / long_len, 0.0, 1.0);
            let swing = quat_mul_vec3(hp.turn, along * stretch + (r - along) * hp.slide_inv.w) - r;
            let add = (hp.slide_inv.xyz + swing + hp.trail_amt.xyz * (front * front))
                * (hw * hp.trail_amt.w * hshare);
            final_pos = final_pos + add;
        }
    }

    let world_p = final_pos + world_offset;
    var out_v: VsOut;
    out_v.clip_pos = u_vp.view_proj * vec4<f32>(world_p, 1.0);
    out_v.world_pos = world_p;
    out_v.tint = select(vec3<f32>(0.78, 0.62, 0.52), vec3<f32>(0.48, 0.36, 0.30), (tpl_id & 1u) != 0u);
    return out_v;
}

@fragment
fn fs_lit(v_in: VsOut) -> @location(0) vec4<f32> {
    let dx = dpdx(v_in.world_pos);
    let dy = dpdy(v_in.world_pos);
    let c = cross(dx, dy);
    let l2 = dot(c, c);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), c * inverseSqrt(l2), l2 > 1e-12);
    let sun = vec3<f32>(0.45094, 0.78163, 0.43090);
    let ndl = abs(dot(n, sun));
    let lit = v_in.tint * (0.20 + 0.80 * ndl);
    return vec4<f32>(lit, 1.0);
}
