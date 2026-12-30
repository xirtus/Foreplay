// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Zero-CPU-skinning, GPU-resident Flesh solver (ArmRaise + DualBone16 DQS/Shoulder-LBS
// + MuscleRig::bulge top-4 + ModalJiggle K=24 + M4 GPU Sleep/LOD + 2 Hang breasts + share[] rigid mask).
//
// Uploads per frame for 100 people (222 bones, 192 strands):
//   - DualBone16 mats: 100 * 222 * 16 B = 0.355 MB (0 B when chained via Pass 0 res_pack_affines!)
//   - Frame ctrls:     100 * 48 B       = 0.005 MB (includes root_t + M4 LOD flags)
//   - Muscle states:   100 * (192 + 24) * 4 B = 0.086 MB (0 B when GPU muscles are attached!)
//   - Skin upload:     0 B (immutable template-shared VertRest, ~5.9 MB for 10 templates)
//   - Readback:        0 B (output_buffer stays GPU-resident for rendering / cloth)
// Stays within wgpu::Limits::default() (<= 8 storage buffers per stage, no shader-f16).
// Pass 0 (`res_pack_affines`): 4/8 SB, 0 B SRAM. Passes 1-3: 8/8 SB.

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
const CREEP_TIME: f32 = 0.45;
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
    // bits 0..2: cut flags (bit 0 = cut, bit 1 = update_cut)
    // bits 2..4: lod_tier (0 = Hero240Hz, 1 = Mid60HzNoHang, 2 = SleepSkip)
    // bit 4: run_hang (1 = 240 Hz Hang, 0 = skip Hang tick and apply frozen sag)
    // bit 5: step_this_frame (1 = step modal solver, 0 = sleep/skip frame)
    // bits 8..32: template_id
    flags_tpl: u32,
    // f16x2: (arm_raise_share_l, arm_raise_lower_l)
    arm_l_p: u32,
    // f16x2: (arm_raise_share_r, arm_raise_lower_r)
    arm_r_p: u32,
    root_tx: f32,
    root_ty: f32,
    root_tz: f32,
    dt_accum: f32,
}; // 64 bytes

struct DualBone16 {
    q_xy: u32,
    q_zw: u32,
    t_xy: u32,
    t_zm: u32,
}; // 16 bytes (exact binary match to dual_pack::DualBone16)

struct DualBone {
    real: vec4<f32>,
    dual: vec4<f32>,
}; // 32 bytes (decoded in registers)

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
    // Packed into former padding for zero VRAM growth: x = damp_scale, y = hang_scale (0 => 1.0).
    damp_hang: vec2<f32>,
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
    // bits 0..16: share_len, bits 16..24: damp_scale * 100 (0 => 1.0), bits 24..32: sag_scale * 100 (0 => 1.0)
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

fn normalize4_or(v: vec4<f32>, fb: vec4<f32>) -> vec4<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-12 && l2 < 1e38) {
        let inv = inverseSqrt(l2);
        if (inv < 1e38) {
            return v * inv;
        }
    }
    return fb;
}

fn decode_dual16_real(p: DualBone16) -> vec4<f32> {
    let q01 = unpack2x16snorm(p.q_xy);
    let q23 = unpack2x16snorm(p.q_zw);
    return normalize4_or(vec4<f32>(q01.x, q01.y, q23.x, q23.y), vec4<f32>(0.0, 0.0, 0.0, 1.0));
}

fn decode_dual16(p: DualBone16, root_t: vec3<f32>) -> DualBone {
    let r = decode_dual16_real(p);
    let enc_mode = p.t_zm >> 16u;
    var t = vec3<f32>(0.0);
    if (enc_mode == 1u) {
        let tx_ty = unpack2x16snorm(p.t_xy);
        let tz_m = unpack2x16snorm(p.t_zm);
        t = root_t + vec3<f32>(tx_ty.x, tx_ty.y, tz_m.x) * 4.0;
    } else {
        let tx_ty = unpack2x16float(p.t_xy);
        let tz_m = unpack2x16float(p.t_zm);
        t = vec3<f32>(tx_ty.x, tx_ty.y, tz_m.x);
    }
    let h = 0.5 * t;
    let d = vec4<f32>(
        h.x * r.w + h.y * r.z - h.z * r.y,
        -h.x * r.z + h.y * r.w + h.z * r.x,
        h.x * r.y - h.y * r.x + h.z * r.w,
        -(h.x * r.x + h.y * r.y + h.z * r.z),
    );
    return DualBone(r, d);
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

fn safe_mode_scale(v: f32, lo: f32, hi: f32) -> f32 {
    if (v > 0.0 && v < 1e6) {
        return clamp(v, lo, hi);
    }
    return 1.0;
}

fn unpack_hang_scale_u8(q: u32, lo: f32, hi: f32) -> f32 {
    return select(clamp(f32(q) * 0.01, lo, hi), 1.0, q == 0u);
}

fn unpack_w4(w01: u32, w23: u32) -> vec4<f32> {
    let a = unpack2x16unorm(w01);
    let b = unpack2x16unorm(w23);
    return vec4<f32>(a.x, a.y, b.x, b.y);
}

fn unpack_snorm10(v: u32) -> f32 {
    // Sign-extend 10-bit two's complement into i32.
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

struct ResFrameCtrl {
    amount: f32,
    firmness: f32,
    air: f32,
    slack_ctrl: f32,
    even: f32,
    hang_firm: f32,
    // bit 0: reset_req
    // bits 1..3: lod_tier (0 = Hero240Hz, 1 = Mid60HzNoHang, 2 = SleepSkip)
    // bit 3: run_hang (1 = 240 Hz Hang, 0 = skip Hang tick and apply frozen sag)
    // bit 4: step_this_frame (1 = step modal solver, 0 = sleep/skip frame)
    ctrl_flags: u32,
    arm_l_p: u32,
    arm_r_p: u32,
    root_tx: f32,
    root_ty: f32,
    root_tz: f32,
}; // 48 bytes

struct PackAffineUniforms {
    n_people: u32,
    n_bones: u32,
    pctrl_stride_vec4: u32,
    apply_place: u32,
}; // 16 bytes

struct BoneAffine {
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
}; // 48 bytes

// ---------- Pass 0: res_pack_affines (shared GPU BoneAffine -> DualBone16; 4/8 SB, 0 B SRAM) ----------
@group(0) @binding(0) var<uniform> u_pa: PackAffineUniforms;
@group(0) @binding(1) var<storage, read> pa_bones: array<BoneAffine>;
@group(0) @binding(2) var<storage, read> pa_pctrl: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> pa_fctrl: array<ResFrameCtrl>;
@group(0) @binding(4) var<storage, read_write> pa_duals_out: array<DualBone16>;

@compute @workgroup_size(256, 1, 1)
fn res_pack_affines(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = u_pa.n_people * u_pa.n_bones;
    if (idx >= total || u_pa.n_bones == 0u) {
        return;
    }
    let p = idx / u_pa.n_bones;
    let bi = idx - p * u_pa.n_bones;

    let m = pa_bones[idx];
    let m0 = pa_bones[p * u_pa.n_bones];

    var wr0 = m.r0;
    var wr1 = m.r1;
    var wr2 = m.r2;
    var root_t_raw = vec3<f32>(m0.r0.w, m0.r1.w, m0.r2.w);

    if (u_pa.apply_place != 0u) {
        let p_off = p * u_pa.pctrl_stride_vec4;
        let c0 = pa_pctrl[p_off];
        let c1 = pa_pctrl[p_off + 1u];
        let c2 = pa_pctrl[p_off + 2u];
        // place_c0/c1/c2 store columns 0..2 of place.matrix3 (.xyz) and place.translation (.w).
        // world_m = place * m: row_i(place) = (c0[i], c1[i], c2[i]), pt[i] = c_i.w.
        wr0 = c0.x * m.r0 + c1.x * m.r1 + c2.x * m.r2 + vec4<f32>(0.0, 0.0, 0.0, c0.w);
        wr1 = c0.y * m.r0 + c1.y * m.r1 + c2.y * m.r2 + vec4<f32>(0.0, 0.0, 0.0, c1.w);
        wr2 = c0.z * m.r0 + c1.z * m.r1 + c2.z * m.r2 + vec4<f32>(0.0, 0.0, 0.0, c2.w);
        let m0_t = vec3<f32>(m0.r0.w, m0.r1.w, m0.r2.w);
        root_t_raw = c0.xyz * m0_t.x + c1.xyz * m0_t.y + c2.xyz * m0_t.z + vec3<f32>(c0.w, c1.w, c2.w);
    }

    let rt_ok = abs(root_t_raw.x) < 1e30 && abs(root_t_raw.y) < 1e30 && abs(root_t_raw.z) < 1e30;
    let root_t = select(vec3<f32>(0.0), root_t_raw, rt_ok);

    if (bi == 0u) {
        pa_fctrl[p].root_tx = root_t.x;
        pa_fctrl[p].root_ty = root_t.y;
        pa_fctrl[p].root_tz = root_t.z;
    }

    // Exact 4-branch Shepperd quaternion extraction matching dual_pack.rs::affine_to_qt.
    let rl0 = dot(wr0.xyz, wr0.xyz);
    let rl1 = dot(wr1.xyz, wr1.xyz);
    let rl2 = dot(wr2.xyz, wr2.xyz);
    let t_raw = vec3<f32>(wr0.w, wr1.w, wr2.w);
    let rows_ok = (rl0 >= 0.25 && rl0 < 1e38) && (rl1 >= 0.25 && rl1 < 1e38) && (rl2 >= 0.25 && rl2 < 1e38);
    let t_ok = abs(t_raw.x) < 1e30 && abs(t_raw.y) < 1e30 && abs(t_raw.z) < 1e30;

    var q = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    var t = root_t;

    if (rows_ok && t_ok) {
        let a = wr0.x;
        let b = wr1.y;
        let c = wr2.z;
        var q_raw: vec4<f32>;
        if (a + b + c > 0.0) {
            q_raw = vec4<f32>(wr2.y - wr1.z, wr0.z - wr2.x, wr1.x - wr0.y, 1.0 + a + b + c);
        } else if (a >= b && a >= c) {
            q_raw = vec4<f32>(1.0 + a - b - c, wr0.y + wr1.x, wr0.z + wr2.x, wr2.y - wr1.z);
        } else if (b >= c) {
            q_raw = vec4<f32>(wr0.y + wr1.x, 1.0 + b - a - c, wr1.z + wr2.y, wr0.z - wr2.x);
        } else {
            q_raw = vec4<f32>(wr0.z + wr2.x, wr1.z + wr2.y, 1.0 + c - a - b, wr1.x - wr0.y);
        }
        let n2 = dot(q_raw, q_raw);
        if (n2 > 1e-12 && n2 < 1e38) {
            q = q_raw * inverseSqrt(n2);
            t = t_raw;
        }
    }

    // Canonicalize hemisphere so largest-magnitude component >= 0.0 (matches pack_quat_snorm16).
    let aq = abs(q);
    var best_val = q.x;
    var best_abs = aq.x;
    if (aq.y > best_abs) {
        best_abs = aq.y;
        best_val = q.y;
    }
    if (aq.z > best_abs) {
        best_abs = aq.z;
        best_val = q.z;
    }
    if (aq.w > best_abs) {
        best_val = q.w;
    }
    if (best_val < 0.0) {
        q = -q;
    }

    let q_xy = pack2x16snorm(q.xy);
    let q_zw = pack2x16snorm(q.zw);

    let rel = t - root_t;
    let max_rel = max(max(abs(rel.x), abs(rel.y)), abs(rel.z));
    var t_xy: u32;
    var t_zm: u32;
    if (max_rel <= 4.0) {
        let scaled = rel * 0.25;
        t_xy = pack2x16snorm(scaled.xy);
        t_zm = (pack2x16snorm(vec2<f32>(scaled.z, 0.0)) & 0xffffu) | (1u << 16u);
    } else {
        let tc = clamp(t, vec3<f32>(-65504.0), vec3<f32>(65504.0));
        t_xy = pack2x16float(tc.xy);
        t_zm = pack2x16float(vec2<f32>(tc.z, 0.0)) & 0xffffu;
    }

    pa_duals_out[idx] = DualBone16(q_xy, q_zw, t_xy, t_zm);
}

// ---------- Pass 1: res_solve (1 workgroup of 32 threads per person; 8/8 SB) ----------
@group(0) @binding(0) var<uniform> u_rs: ResidentUniforms;
@group(0) @binding(1) var<storage, read_write> rs_ctrl: array<PersonCtrl>;
@group(0) @binding(2) var<storage, read> rs_duals: array<DualBone16>;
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
    let fc_reset = fc.ctrl_flags & 1u;
    let lod_tier = (fc.ctrl_flags >> 1u) & 3u;
    let run_hang_u = (fc.ctrl_flags >> 3u) & 1u;
    let step_this_frame = ((fc.ctrl_flags >> 4u) & 1u) != 0u;
    ctrl.amount = fc.amount;
    ctrl.firmness = fc.firmness;
    ctrl.air = fc.air;
    ctrl.slack_ctrl = fc.slack_ctrl;
    ctrl.even = fc.even;
    ctrl.hang_firm = fc.hang_firm;
    ctrl.reset_req = max(ctrl.reset_req, fc_reset);
    ctrl.arm_l_p = fc.arm_l_p;
    ctrl.arm_r_p = fc.arm_r_p;
    ctrl.root_tx = fc.root_tx;
    ctrl.root_ty = fc.root_ty;
    ctrl.root_tz = fc.root_tz;
    let root_t = vec3<f32>(ctrl.root_tx, ctrl.root_ty, ctrl.root_tz);
    let tpl_id = ctrl.flags_tpl >> 8u;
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
    var damp_scale = 1.0;
    var hang_scale = 1.0;
    var mode_on = false;

    if (mi < MODAL_COUNT) {
        mst = rs_mstatic[m_base + mi];
        st = rs_mstate[m_base + mi];
        mode_on = mst.is_active != 0u;
        if (mode_on) {
            damp_scale = safe_mode_scale(mst.damp_hang.x, 0.35, 2.5);
            hang_scale = safe_mode_scale(mst.damp_hang.y, 0.25, 2.5);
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
                    let q = decode_dual16_real(rs_duals[bi]);
                    let sv = rs_stand[bi].xyz;
                    let tilt = GRAVITY - quat_mul_vec3(q, sv);
                    out_sum = out_sum + quat_mul_vec3(q, n_local) * w;
                    pull_sum = pull_sum + tilt * w;
                }
            }
            out_n = normalize_or(out_sum, vec3<f32>(0.0, 1.0, 0.0));
            pull = pull_sum * hang_scale;
            let vr_a = rs_vrest[vr_base + mst.anchor];
            goal = skin_vert(
                vr_a,
                decode_dual16(rs_duals[b_base + unpack_bone(vr_a.bones_u8, 0u)], root_t),
                decode_dual16(rs_duals[b_base + unpack_bone(vr_a.bones_u8, 1u)], root_t),
                decode_dual16(rs_duals[b_base + unpack_bone(vr_a.bones_u8, 2u)], root_t),
                decode_dual16(rs_duals[b_base + unpack_bone(vr_a.bones_u8, 3u)], root_t),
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

    let eff_dt = u_rs.dt + ctrl.dt_accum;
    let dt_ok = eff_dt >= 1e-6 && eff_dt <= 0.25;
    let was_started = (ctrl.started != 0u) && (ctrl.reset_req == 0u);
    let far_cut = (eff_dt >= 1e-6) && (min(sh_cut_far[0], sh_cut_far[1]) > 60.0 * eff_dt);
    let cut_forced = (!was_started) || (u_rs.dt > 0.25) || far_cut;
    let skip_frame = (!step_this_frame) && was_started && (!cut_forced);
    let cut = (!was_started) || (!dt_ok) || far_cut;
    let effective_cut = (!skip_frame) && cut;
    let update_cut = (!was_started) || (u_rs.dt != 0.0);
    var new_left = ctrl.left;

    if (mi < MODAL_COUNT && mode_on && !skip_frame) {
        let slack = ctrl.slack_ctrl * loose;
        let tc = clamp(tense, 0.0, 1.0);
        let give = f * f / FAT + m * m / (MUSCLE * (1.0 + TENSED * tc));
        let own = FRAC_PI_2_SQ / max(give, 1e-6);
        let firm = max(ctrl.firmness, 0.05);
        let k0 = own * (1.0 + support) / (1.0 + SLACK_SOFT * slack) * (firm * firm);
        let fm_d = f * f / FAT;
        let mm_d = m * m / MUSCLE;
        let base_damp = DAMPING + (TENSED_DAMPING - DAMPING) * clamp(tense / TENSED_AT, 0.0, 1.0) * mm_d / max(fm_d + mm_d, 1e-9);
        let damp = clamp(base_damp * damp_scale, 0.05, 2.5);
        let hang_reach_scale = clamp(hang_scale, 0.35, 2.5);
        let reach = ((FAT_REACH * f + MUSCLE_REACH * m * (1.0 - 0.8 * tc)) * (1.0 + SLACK_REACH * slack) + 1e-4) * hang_reach_scale;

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
        } else if (lod_tier == 0u) {
            let inv_eff_dt = select(u_rs.inv_dt, 1.0 / max(eff_dt, 1e-9), ctrl.dt_accum > 0.0);
            let creep_back_eff = select(u_rs.creep_back, 1.0 - exp(-eff_dt / CREEP_TIME), ctrl.dt_accum > 0.0);
            let speed_cur = (goal - st.last.xyz) * inv_eff_dt;
            var u = st.off.xyz;
            var vel = st.vel.xyz;
            var pace = st.pace.xyz;
            let prev_sp = st.speed.xyz;
            var at = TICK - ctrl.left;
            let c = 2.0 * damp * sqrt(k0);
            while (at <= eff_dt + 1e-7) {
                let s = min(at / eff_dt, 1.0);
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
            new_left = eff_dt - (at - TICK);
            st.off = vec4<f32>(u, 0.0);
            st.vel = vec4<f32>(vel, 0.0);
            st.pace = vec4<f32>(pace, 0.0);
            st.speed = vec4<f32>(speed_cur, 0.0);
            st.last = vec4<f32>(goal, 0.0);
            st.creep = vec4<f32>(mix(st.creep.xyz, u * (CREEP * slack), creep_back_eff), 0.0);
        } else {
            // Mid60HzNoHang or active SleepSkip (30/60 Hz): 1 single implicit modal step at eff_dt.
            let inv_eff_dt = select(u_rs.inv_dt, 1.0 / max(eff_dt, 1e-9), ctrl.dt_accum > 0.0);
            let creep_back_eff = select(u_rs.creep_back, 1.0 - exp(-eff_dt / CREEP_TIME), ctrl.dt_accum > 0.0);
            let speed_cur = (goal - st.last.xyz) * inv_eff_dt;
            let one_minus_even = max(1.0 - ctrl.even, 0.0);
            let even_eff = select(1.0, 1.0 - pow(max(one_minus_even, 1e-7), eff_dt / TICK), one_minus_even > 1e-7);
            let next_pace = st.pace.xyz + held((speed_cur - st.pace.xyz) * even_eff, HARDEST * eff_dt);
            let kick = st.pace.xyz - next_pace;
            let u = st.off.xyz;
            let ul = length(u) / reach;
            let k = k0 * (1.0 + 2.0 * ul * ul);
            let c = 2.0 * damp * sqrt(k0);
            let lift = out_n * dot(out_n, u) * (PRESS - 1.0) * k;
            let force = pull - u * k - lift;
            var vel = (st.vel.xyz + kick + force * eff_dt) / (1.0 + c * eff_dt + PRESS * k * eff_dt * eff_dt);
            var next_u = u + vel * eff_dt;
            let kept = held(next_u, reach);
            if (any(kept != next_u)) {
                vel = (kept - u) * inv_eff_dt;
                next_u = kept;
            }
            new_left = 0.0;
            st.off = vec4<f32>(next_u, 0.0);
            st.vel = vec4<f32>(vel, 0.0);
            st.pace = vec4<f32>(next_pace, 0.0);
            st.speed = vec4<f32>(speed_cur, 0.0);
            st.last = vec4<f32>(goal, 0.0);
            st.creep = vec4<f32>(mix(st.creep.xyz, next_u * (CREEP * slack), creep_back_eff), 0.0);
        }
        let disp = select(
            st.off.xyz + st.creep.xyz,
            st.off.xyz + st.creep.xyz + st.vel.xyz * new_left,
            lod_tier == 0u,
        );
        st.disp = vec4<f32>(disp, 0.0);
        st.out_n = vec4<f32>(out_n, 0.0);
        rs_mstate[m_base + mi] = st;
    }

    if (mi == 0u) {
        var next_ctrl = ctrl;
        if (skip_frame) {
            next_ctrl.dt_accum = min(ctrl.dt_accum + u_rs.dt, 1.0e6);
        } else {
            next_ctrl.dt_accum = 0.0;
            if (cut) {
                if (update_cut) {
                    next_ctrl.left = 0.0;
                    next_ctrl.started = 1u;
                }
            } else if (lod_tier == 0u) {
                var at = TICK - ctrl.left;
                while (at <= eff_dt + 1e-7) {
                    at = at + TICK;
                }
                next_ctrl.left = eff_dt - (at - TICK);
                next_ctrl.started = 1u;
            } else {
                next_ctrl.left = 0.0;
                next_ctrl.started = 1u;
            }
        }
        next_ctrl.reset_req = 0u;
        let low_flags = select(0u, 1u, effective_cut)
            | select(0u, 2u, update_cut)
            | (lod_tier << 2u)
            | (run_hang_u << 4u)
            | select(0u, 32u, step_this_frame);
        next_ctrl.flags_tpl = (ctrl.flags_tpl & (~0xffu)) | low_flags;
        rs_ctrl[p] = next_ctrl;
    }
}

// ---------- Pass 2: res_reconstruct (1 linear pass: template-cached vrest + modal + bulge + share[]; 8/8 SB) ----------
@group(0) @binding(0) var<uniform> u_rr: ResidentUniforms;
@group(0) @binding(1) var<storage, read> rr_ctrl: array<PersonCtrl>;
@group(0) @binding(2) var<storage, read> rr_vrest: array<VertRest>;
@group(0) @binding(3) var<storage, read> rr_vmodal: array<VertModal>;
@group(0) @binding(4) var<storage, read> rr_mstate: array<ModeState>;
@group(0) @binding(5) var<storage, read_write> rr_out: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> rr_vbulge: array<VertBulge>;
@group(0) @binding(7) var<storage, read> rr_thick: array<f32>;
@group(0) @binding(8) var<storage, read> rr_duals: array<DualBone16>;

@compute @workgroup_size(256)
fn res_reconstruct(@builtin(global_invocation_id) id: vec3<u32>) {
    let gid = id.x;
    let total = u_rr.n_people * u_rr.n_verts;
    if (gid >= total) {
        return;
    }
    let p = gid / u_rr.n_verts;
    let lv = gid - p * u_rr.n_verts;
    let ctrl = rr_ctrl[p];
    let tpl_id = ctrl.flags_tpl >> 8u;
    let root_t = vec3<f32>(ctrl.root_tx, ctrl.root_ty, ctrl.root_tz);
    let b_base = p * u_rr.n_bones;
    let arm_l = unpack2x16float(ctrl.arm_l_p);
    let arm_r = unpack2x16float(ctrl.arm_r_p);

    let vr_v = rr_vrest[tpl_id * u_rr.n_verts + lv];
    let db0 = decode_dual16(rr_duals[b_base + unpack_bone(vr_v.bones_u8, 0u)], root_t);
    let db1 = decode_dual16(rr_duals[b_base + unpack_bone(vr_v.bones_u8, 1u)], root_t);
    let db2 = decode_dual16(rr_duals[b_base + unpack_bone(vr_v.bones_u8, 2u)], root_t);
    let db3 = decode_dual16(rr_duals[b_base + unpack_bone(vr_v.bones_u8, 3u)], root_t);
    let pos0 = skin_vert(
        vr_v,
        db0,
        db1,
        db2,
        db3,
        arm_l,
        arm_r,
        u_rr.arm_d_max,
        u_rr.humerus_l,
        u_rr.radius_l,
        u_rr.humerus_r,
        u_rr.radius_r,
    );

    let vm = rr_vmodal[gid];
    let share = f32((vm.mode_pack >> 10u) & 0xffu) / 255.0;
    if (share == 0.0) {
        rr_out[gid] = vec4<f32>(pos0, 0.0);
        return;
    }
    let m0 = vm.mode_pack & 0x1fu;
    let m1 = (vm.mode_pack >> 5u) & 0x1fu;
    let w0 = f32(vm.mode_pack >> 18u) / 16383.0;
    let ab = unpack2x16float(vm.amp_breath);
    let amp = ab.x;
    let breath = ab.y;
    let m_base = p * MODAL_COUNT;
    let s0 = rr_mstate[m_base + m0];
    let s1 = rr_mstate[m_base + m1];
    var delta = (s0.disp.xyz * w0 + s1.disp.xyz * (1.0 - w0)) * (amp * ctrl.amount);
    var breath_n = vec3<f32>(0.0, 1.0, 0.0);
    var have_breath_n = false;

    if (u_rr.n_strands != 0u) {
        let vb = rr_vbulge[gid];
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
                else { q0 = decode_dual16_real(rr_duals[b_base + bn0]); }
            }
            var q1 = db1.real;
            if (bn1 != rb1) {
                if (bn1 == rb0) { q1 = db0.real; }
                else if (bn1 == rb2) { q1 = db2.real; }
                else if (bn1 == rb3) { q1 = db3.real; }
                else { q1 = decode_dual16_real(rr_duals[b_base + bn1]); }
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
            let s_base = p * u_rr.n_strands;
            let sum = t4.x * rr_thick[s_base + (vb.ids & 0xffu)]
                + t4.y * rr_thick[s_base + ((vb.ids >> 8u) & 0xffu)]
                + t4.z * rr_thick[s_base + ((vb.ids >> 16u) & 0xffu)]
                + t4.w * rr_thick[s_base + ((vb.ids >> 24u) & 0xffu)];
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
    rr_out[gid] = vec4<f32>(pos0 + delta * share, 0.0);
}

// ---------- Pass 3: res_hang (1 workgroup of 64 threads per breast, ~4% verts; 8/8 SB) ----------
@group(0) @binding(0) var<uniform> u_rh: ResidentUniforms;
@group(0) @binding(1) var<storage, read> rh_ctrl: array<PersonCtrl>;
@group(0) @binding(2) var<storage, read> rh_duals: array<DualBone16>;
@group(0) @binding(3) var<storage, read> rh_stand: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> rh_vrest: array<VertRest>;
@group(0) @binding(5) var<storage, read> rh_hstatic: array<HangStatic>;
@group(0) @binding(6) var<storage, read_write> rh_hstate: array<HangState>;
@group(0) @binding(7) var<storage, read> rh_share: array<ShareEntry>;
@group(0) @binding(8) var<storage, read_write> rh_out: array<vec4<f32>>;

var<workgroup> sh_at: array<vec4<f32>, 64>;
var<workgroup> sh_pl: array<vec4<f32>, 64>;
var<workgroup> sh_up: array<vec4<f32>, 64>;
var<workgroup> sh_ou: array<vec4<f32>, 64>;
var<workgroup> sh_ws: array<vec2<f32>, 64>;

@compute @workgroup_size(64)
fn res_hang(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let hid = wid.x;
    let valid = hid < u_rh.n_people * 2u;
    var hs: HangStatic;
    var share_len = 0u;
    var h_ds = 1.0;
    var h_hs = 1.0;
    var h_hs_reach = 1.0;
    var v_base = 0u;
    var vr_base = 0u;
    var b_base = 0u;
    var p = 0u;
    var arm_l = vec2<f32>(0.0);
    var arm_r = vec2<f32>(0.0);
    var root_t = vec3<f32>(0.0);
    var cut_h = false;
    var run_hang_h = false;
    if (valid) {
        p = hid / 2u;
        let ctrl_p = rh_ctrl[p];
        hs = rh_hstatic[hid];
        let share_len_raw = hs.share_len;
        share_len = share_len_raw & 0xffffu;
        h_ds = unpack_hang_scale_u8((share_len_raw >> 16u) & 0xffu, 0.35, 2.5);
        h_hs = unpack_hang_scale_u8((share_len_raw >> 24u) & 0xffu, 0.25, 2.5);
        h_hs_reach = clamp(h_hs, 0.35, 2.5);
        v_base = p * u_rh.n_verts;
        vr_base = (ctrl_p.flags_tpl >> 8u) * u_rh.n_verts;
        b_base = p * u_rh.n_bones;
        arm_l = unpack2x16float(ctrl_p.arm_l_p);
        arm_r = unpack2x16float(ctrl_p.arm_r_p);
        root_t = vec3<f32>(ctrl_p.root_tx, ctrl_p.root_ty, ctrl_p.root_tz);
        cut_h = (ctrl_p.flags_tpl & 1u) != 0u;
        run_hang_h = ((ctrl_p.flags_tpl >> 4u) & 1u) != 0u;
    }
    let need_hang_forces = cut_h || run_hang_h;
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
                let q = decode_dual16_real(rh_duals[bi]);
                ou_v = ou_v + quat_mul_vec3(q, n_local) * w;
                if (need_hang_forces) {
                    let sv = rh_stand[bi].xyz;
                    up_v = up_v + quat_mul_vec3(q, vec3<f32>(0.0, 1.0, 0.0)) * w;
                    pl_v = pl_v + (GRAVITY - quat_mul_vec3(q, sv)) * w;
                }
            }
        }
        let on = normalize_or(ou_v, vec3<f32>(0.0, 1.0, 0.0));
        let air = rh_ctrl[p].air;
        let vr_h1 = rh_vrest[vr_base + se.vert];
        let sk_p = skin_vert(
            vr_h1,
            decode_dual16(rh_duals[b_base + unpack_bone(vr_h1.bones_u8, 0u)], root_t),
            decode_dual16(rh_duals[b_base + unpack_bone(vr_h1.bones_u8, 1u)], root_t),
            decode_dual16(rh_duals[b_base + unpack_bone(vr_h1.bones_u8, 2u)], root_t),
            decode_dual16(rh_duals[b_base + unpack_bone(vr_h1.bones_u8, 3u)], root_t),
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
        ou_acc = ou_acc + on * se.weight;
        if (need_hang_forces) {
            pl_acc = pl_acc + pl_v * se.weight;
            up_acc = up_acc + normalize_or(up_v, vec3<f32>(0.0, 1.0, 0.0)) * se.weight;
            sup_acc = sup_acc + unpack2x16float(se.support_share_p).x * se.weight;
        }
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
    if (lid.x == 0u && valid && share_len != 0u) {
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
        let scaled_pl = mean_pl * h_hs;
        if (cut) {
            if (update_cut) {
                st.off = vec4<f32>(held(scaled_pl / hs.stiffness, hs.depth * h_hs_reach), 0.0);
                st.vel = vec4<f32>(0.0);
                st.trail = vec4<f32>(0.0);
                st.trail_vel = vec4<f32>(0.0);
                st.pace = vec4<f32>(0.0);
                st.speed = vec4<f32>(0.0);
                st.last = vec4<f32>(mean_at, 0.0);
            }
        } else if (run_hang_h) {
            let s0 = st.speed.xyz;
            let s1 = (mean_at - st.last.xyz) * u_rh.inv_dt;
            let firm = ctrl.hang_firm * (1.0 + mean_sup);
            let k = hs.stiffness * firm;
            let reach = 1.4 * hs.depth * h_hs_reach;
            let hd = clamp(HANG_DAMPING * h_ds, 0.05, 2.5);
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
                let c = 2.0 * hd * sqrt(k);
                let force = scaled_pl - u * tight - mean_up * low - mean_out * inward;
                let was = hvel;
                hvel = (hvel + kick + force * TICK) / (1.0 + c * TICK);
                hoff = held(u + hvel * TICK, reach);

                let kt = k * TRAIL_STIFF;
                let ct = 2.0 * hd * sqrt(kt);
                let ftr = scaled_pl - htr * kt;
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
        } else {
            // Distant (>= 15 m) or Mid/Sleep LOD: 0 spring ticks; keep frozen st.off sag,
            // zero transient trail so mid-bounce offsets never freeze, and track mean_at
            // in st.last so re-entering Hero240Hz never spikes velocity.
            st.vel = vec4<f32>(0.0);
            st.trail = vec4<f32>(0.0);
            st.trail_vel = vec4<f32>(0.0);
            st.pace = vec4<f32>(0.0);
            st.speed = vec4<f32>(0.0);
            st.last = vec4<f32>(mean_at, 0.0);
        }
        st.prev_left = ctrl.left;
        st.mean_out = vec4<f32>(mean_out, 0.0);
        st.mean_at = vec4<f32>(mean_at, 0.0);
        st.weight_sum = denom;
        rh_hstate[hid] = st;
    }
    workgroupBarrier();
    if (!valid || share_len == 0u) {
        return;
    }
    let ctrl = rh_ctrl[p];
    let st = rh_hstate[hid];
    let ahead = select(0.0, ctrl.left, run_hang_h);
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
    var j = lid.x;
    while (j < share_len) {
        let se = rh_share[hs.share_start + j];
        let gid = v_base + se.vert;
        let vr_h1 = rh_vrest[vr_base + se.vert];
        let sk_p = skin_vert(
            vr_h1,
            decode_dual16(rh_duals[b_base + unpack_bone(vr_h1.bones_u8, 0u)], root_t),
            decode_dual16(rh_duals[b_base + unpack_bone(vr_h1.bones_u8, 1u)], root_t),
            decode_dual16(rh_duals[b_base + unpack_bone(vr_h1.bones_u8, 2u)], root_t),
            decode_dual16(rh_duals[b_base + unpack_bone(vr_h1.bones_u8, 3u)], root_t),
            arm_l,
            arm_r,
            u_rh.arm_d_max,
            u_rh.humerus_l,
            u_rh.radius_l,
            u_rh.humerus_r,
            u_rh.radius_r,
        );
        let r = sk_p - root;
        let along = axis * dot(axis, r);
        let front = clamp(dot(axis, r) / long_len, 0.0, 1.0);
        let swing = quat_mul_vec3(turn, along * stretch + (r - along) * inv_sqrt_s) - r;
        let se_share = unpack2x16float(se.support_share_p).y;
        let add = (slide + swing + trail * (front * front)) * se.weight * ctrl.amount * se_share;
        rh_out[gid] = vec4<f32>(rh_out[gid].xyz + add, 0.0);
        j = j + 64u;
    }
}
