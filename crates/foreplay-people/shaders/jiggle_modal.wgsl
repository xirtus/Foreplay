// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Reduced-order Modal Jiggle GPU compute solver (K = 24 soft modes + 2 Hang breast springs).
// Total reconstruct traffic:
//   - jiggle-only: 40 B/vert (skin 16B + vert_modal 8B + out 16B) = 73.8 MB / 100 ppl.
//   - fused Flesh: 56 B/vert (+ vert_bulge 16B) = 103.3 MB / 100 ppl (still 1 linear pass!).
// Stays within wgpu::Limits::default() (<= 8 storage buffers per stage, no shader-f16).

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

struct ModalUniforms {
    n_people: u32,
    n_verts: u32,
    n_bones: u32,
    // 0 = jiggle-only; >0 = fused MuscleRig::bulge + mode tension + share[] mask.
    n_strands: u32,
    dt: f32,
    inv_dt: f32,
    creep_back: f32,
    _pad1: f32,
}; // 32 bytes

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
    _p0: u32,
    _p1: u32,
    _p2: u32,
}; // 48 bytes

struct ModeStatic {
    anchor: u32,
    is_active: u32,
    bones_u8: u32,
    _pad: u32,
    w01: u32,
    w23: u32,
    // x: (fat, muscle), y: (loose, support)
    params_p: vec2<u32>,
    // x: (nx, ny), y: (nz, tension)
    norm_tense_p: vec2<u32>,
    _pad1: vec2<u32>,
}; // 48 bytes

struct ModeState {
    off: vec4<f32>,   // xyz=off
    vel: vec4<f32>,   // xyz=vel
    pace: vec4<f32>,  // xyz=pace
    creep: vec4<f32>, // xyz=creep
    last: vec4<f32>,  // xyz=last goal
    speed: vec4<f32>, // xyz=last speed
    disp: vec4<f32>,  // xyz=off+creep+vel*left (written by modal_solve, read by modal_reconstruct)
    out_n: vec4<f32>, // xyz=world out normal (for breath_field)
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
    _p0: f32,
    _p1: f32,
}; // 160 bytes

struct ShareEntry {
    vert: u32,
    weight: f32,
    bones_u8: u32,
    // f16x2: (support, flesh share mask 0..1)
    support_share_p: u32,
    w01: u32,
    w23: u32,
    // x: (nx, ny), y: (nz, breath)
    norm_breath_p: vec2<u32>,
}; // 32 bytes

struct VertModal {
    // bits 0..5: m0, bits 5..10: m1, bits 10..18: share unorm8, bits 18..32: w0 unorm14
    mode_pack: u32,
    // f16x2: (amp, breath)
    amp_breath: u32,
}; // 8 bytes

struct VertBulge {
    // 4x u8 top-4 muscle strand indices (n_strands <= 255)
    ids: u32,
    // 4x unorm8 column depths relative to t_max
    t0123: u32,
    // octahedral snorm16x2 rest-space skin normal
    norm_oct: u32,
    // bits 0..8: b0, bits 8..16: b1, bits 16..24: wb0 unorm8, bits 24..32: sqrt(t_max / MAX_COL_T) unorm8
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

fn mul_row_mat(r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        r0.x * v.x + r0.y * v.y + r0.z * v.z,
        r1.x * v.x + r1.y * v.y + r1.z * v.z,
        r2.x * v.x + r2.y * v.y + r2.z * v.z,
    );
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

fn quat_mul_vec3(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn decode_oct_snorm16x2(packed: u32) -> vec3<f32> {
    let e = unpack2x16snorm(packed);
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-v.z, 0.0);
    v.x = v.x + select(t, -t, v.x >= 0.0);
    v.y = v.y + select(t, -t, v.y >= 0.0);
    return normalize_or(v, vec3<f32>(0.0, 1.0, 0.0));
}

// ---------- Pass 1: modal_solve (1 workgroup of 32 threads per person — fits in registers/L2!) ----------
@group(0) @binding(0) var<uniform> u_ms: ModalUniforms;
@group(0) @binding(1) var<storage, read_write> ms_ctrl: array<PersonCtrl>;
@group(0) @binding(2) var<storage, read> ms_mats: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> ms_stand: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> ms_skin: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> ms_mstatic: array<ModeStatic>;
@group(0) @binding(6) var<storage, read_write> ms_mstate: array<ModeState>;
@group(0) @binding(7) var<storage, read> ms_tense: array<f32>;

var<workgroup> sh_cut_far: array<f32, 2>;

@compute @workgroup_size(32)
fn modal_solve(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let p = wid.x;
    if (p >= u_ms.n_people) {
        return;
    }
    let mi = lid.x;
    let ctrl = ms_ctrl[p];
    let v_base = p * u_ms.n_verts;
    let b_base = p * u_ms.n_bones;
    let m_base = p * MODAL_COUNT;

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
        mst = ms_mstatic[m_base + mi];
        st = ms_mstate[m_base + mi];
        mode_on = mst.is_active != 0u;
        if (mode_on) {
            let ws = unpack_w4(mst.w01, mst.w23);
            let nb_xy = unpack2x16float(mst.norm_tense_p.x);
            let nb_zt = unpack2x16float(mst.norm_tense_p.y);
            let n_local = vec3<f32>(nb_xy.x, nb_xy.y, nb_zt.x);
            if (u_ms.n_strands != 0u) {
                tense = ms_tense[m_base + mi];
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
                    let r0 = ms_mats[bi * 3u + 0u];
                    let r1 = ms_mats[bi * 3u + 1u];
                    let r2 = ms_mats[bi * 3u + 2u];
                    let sv = ms_stand[bi].xyz;
                    let tilt = GRAVITY - mul_row_mat(r0, r1, r2, sv);
                    out_sum = out_sum + mul_row_mat(r0, r1, r2, n_local) * w;
                    pull_sum = pull_sum + tilt * w;
                }
            }
            out_n = normalize_or(out_sum, vec3<f32>(0.0, 1.0, 0.0));
            pull = pull_sum;
            // Anchor skin position (note: mode_goal includes zero breath on anchor to match CPU cut test closely).
            goal = ms_skin[v_base + mst.anchor].xyz;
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

    let dt_ok = u_ms.dt >= 1e-6 && u_ms.dt <= 0.25;
    let was_started = (ctrl.started != 0u) && (ctrl.reset_req == 0u);
    let cut = (!was_started) || (!dt_ok) || (min(sh_cut_far[0], sh_cut_far[1]) > 60.0 * u_ms.dt);
    let update_cut = (!was_started) || (u_ms.dt != 0.0);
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
            let speed_cur = (goal - st.last.xyz) * u_ms.inv_dt;
            var u = st.off.xyz;
            var vel = st.vel.xyz;
            var pace = st.pace.xyz;
            let prev_sp = st.speed.xyz;
            var at = TICK - ctrl.left;
            let c = 2.0 * damp * sqrt(k0);
            while (at <= u_ms.dt + 1e-7) {
                let s = min(at / u_ms.dt, 1.0);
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
            new_left = u_ms.dt - (at - TICK);
            st.off = vec4<f32>(u, 0.0);
            st.vel = vec4<f32>(vel, 0.0);
            st.pace = vec4<f32>(pace, 0.0);
            st.speed = vec4<f32>(speed_cur, 0.0);
            st.last = vec4<f32>(goal, 0.0);
            st.creep = vec4<f32>(mix(st.creep.xyz, u * (CREEP * slack), u_ms.creep_back), 0.0);
        }
        let disp = st.off.xyz + st.creep.xyz + st.vel.xyz * new_left;
        st.disp = vec4<f32>(disp, 0.0);
        st.out_n = vec4<f32>(out_n, 0.0);
        ms_mstate[m_base + mi] = st;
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
            while (at <= u_ms.dt + 1e-7) {
                at = at + TICK;
            }
            next_ctrl.left = u_ms.dt - (at - TICK);
            next_ctrl.started = 1u;
        }
        next_ctrl.reset_req = 0u;
        // Pack cut flag into _p0 (bit 0 = cut, bit 1 = update_cut) for hang_step.
        next_ctrl._p0 = select(0u, 1u, cut) | select(0u, 2u, update_cut);
        ms_ctrl[p] = next_ctrl;
    }
}

// ---------- Pass 2: modal_reconstruct (1 linear pass: 40 B/v jiggle-only, 56 B/v fused Flesh) ----------
@group(0) @binding(0) var<uniform> u_mr: ModalUniforms;
@group(0) @binding(1) var<storage, read> mr_ctrl: array<PersonCtrl>;
@group(0) @binding(2) var<storage, read> mr_skin: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> mr_vmodal: array<VertModal>;
@group(0) @binding(4) var<storage, read> mr_mstate: array<ModeState>;
@group(0) @binding(5) var<storage, read_write> mr_out: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> mr_vbulge: array<VertBulge>;
@group(0) @binding(7) var<storage, read> mr_thick: array<f32>;
@group(0) @binding(8) var<storage, read> mr_mats: array<vec4<f32>>;

@compute @workgroup_size(256)
fn modal_reconstruct(@builtin(global_invocation_id) id: vec3<u32>) {
    let gid = id.x;
    let total = u_mr.n_people * u_mr.n_verts;
    if (gid >= total) {
        return;
    }
    let p = gid / u_mr.n_verts;
    let ctrl = mr_ctrl[p];
    let vm = mr_vmodal[gid];
    let m0 = vm.mode_pack & 0x1fu;
    let m1 = (vm.mode_pack >> 5u) & 0x1fu;
    let share = f32((vm.mode_pack >> 10u) & 0xffu) / 255.0;
    let w0 = f32(vm.mode_pack >> 18u) / 16383.0;
    let ab = unpack2x16float(vm.amp_breath);
    let amp = ab.x;
    let breath = ab.y;
    let m_base = p * MODAL_COUNT;
    let s0 = mr_mstate[m_base + m0];
    let s1 = mr_mstate[m_base + m1];
    let pos0 = mr_skin[gid].xyz;
    if (share == 0.0) {
        mr_out[gid] = vec4<f32>(pos0, 0.0);
        return;
    }
    var delta = (s0.disp.xyz * w0 + s1.disp.xyz * (1.0 - w0)) * (amp * ctrl.amount);
    var breath_n = vec3<f32>(0.0, 1.0, 0.0);
    var have_breath_n = false;

    if (u_mr.n_strands != 0u) {
        let vb = mr_vbulge[gid];
        let t_max_norm = f32((vb.bone_scale >> 24u) & 0xffu) / 255.0;
        let t_max = t_max_norm * t_max_norm * MAX_COL_T;
        let need_n = (t_max > 0.0) || (ctrl.air != 0.0 && breath != 0.0);
        if (need_n) {
            let n_rest = decode_oct_snorm16x2(vb.norm_oct);
            let b_base = p * u_mr.n_bones;
            let b0 = b_base + (vb.bone_scale & 0xffu);
            let b1 = b_base + ((vb.bone_scale >> 8u) & 0xffu);
            let wb0 = f32((vb.bone_scale >> 16u) & 0xffu) / 255.0;
            let wb1 = 1.0 - wb0;
            let r0 = mr_mats[b0 * 3u + 0u] * wb0 + mr_mats[b1 * 3u + 0u] * wb1;
            let r1 = mr_mats[b0 * 3u + 1u] * wb0 + mr_mats[b1 * 3u + 1u] * wb1;
            let r2 = mr_mats[b0 * 3u + 2u] * wb0 + mr_mats[b1 * 3u + 2u] * wb1;
            breath_n = normalize_or(mul_row_mat(r0, r1, r2, n_rest), vec3<f32>(0.0, 1.0, 0.0));
            have_breath_n = true;
        }
        if (t_max > 0.0) {
            let t4 = unpack4x8unorm(vb.t0123) * t_max;
            let s_base = p * u_mr.n_strands;
            let sum = t4.x * mr_thick[s_base + (vb.ids & 0xffu)]
                + t4.y * mr_thick[s_base + ((vb.ids >> 8u) & 0xffu)]
                + t4.z * mr_thick[s_base + ((vb.ids >> 16u) & 0xffu)]
                + t4.w * mr_thick[s_base + ((vb.ids >> 24u) & 0xffu)];
            // Exact muscles.rs::rise(): 0.03 * tanh(sum / 0.03), clamped to avoid exp overflow.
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
    mr_out[gid] = vec4<f32>(pos0 + delta * share, 0.0);
}

// ---------- Pass 3: modal_hang (1 workgroup of 64 threads per breast, ~4% verts!) ----------
@group(0) @binding(0) var<uniform> u_mh: ModalUniforms;
@group(0) @binding(1) var<storage, read> mh_ctrl: array<PersonCtrl>;
@group(0) @binding(2) var<storage, read> mh_mats: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> mh_stand: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> mh_skin: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> mh_hstatic: array<HangStatic>;
@group(0) @binding(6) var<storage, read_write> mh_hstate: array<HangState>;
@group(0) @binding(7) var<storage, read> mh_share: array<ShareEntry>;
@group(0) @binding(8) var<storage, read_write> mh_out: array<vec4<f32>>;

var<workgroup> sh_at: array<vec4<f32>, 64>;
var<workgroup> sh_pl: array<vec4<f32>, 64>;
var<workgroup> sh_up: array<vec4<f32>, 64>;
var<workgroup> sh_ou: array<vec4<f32>, 64>;
var<workgroup> sh_ws: array<vec2<f32>, 64>;

@compute @workgroup_size(64)
fn modal_hang(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let hid = wid.x;
    let valid = hid < u_mh.n_people * 2u;
    var hs: HangStatic;
    var share_len = 0u;
    var v_base = 0u;
    var b_base = 0u;
    var p = 0u;
    if (valid) {
        p = hid / 2u;
        hs = mh_hstatic[hid];
        share_len = hs.share_len;
        v_base = p * u_mh.n_verts;
        b_base = p * u_mh.n_bones;
    }
    var at_acc = vec3<f32>(0.0);
    var pl_acc = vec3<f32>(0.0);
    var up_acc = vec3<f32>(0.0);
    var ou_acc = vec3<f32>(0.0);
    var w_acc = 0.0;
    var sup_acc = 0.0;
    var i = lid.x;
    while (i < share_len) {
        let se = mh_share[hs.share_start + i];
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
                let r0 = mh_mats[bi * 3u + 0u];
                let r1 = mh_mats[bi * 3u + 1u];
                let r2 = mh_mats[bi * 3u + 2u];
                let sv = mh_stand[bi].xyz;
                ou_v = ou_v + mul_row_mat(r0, r1, r2, n_local) * w;
                up_v = up_v + vec3<f32>(r0.y, r1.y, r2.y) * w;
                pl_v = pl_v + (GRAVITY - mul_row_mat(r0, r1, r2, sv)) * w;
            }
        }
        let on = normalize_or(ou_v, vec3<f32>(0.0, 1.0, 0.0));
        let air = mh_ctrl[p].air;
        let g = mh_skin[v_base + se.vert].xyz + on * (nb_zb.y * air);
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
    if (lid.x == 0u && valid && share_len != 0u) {
        let ctrl = mh_ctrl[p];
        var st = mh_hstate[hid];
        let denom = max(sh_ws[0].x, 1e-6);
        let mean_at = sh_at[0].xyz / denom;
        let mean_pl = sh_pl[0].xyz / denom;
        let mean_up = normalize_or(sh_up[0].xyz / denom, vec3<f32>(0.0, 1.0, 0.0));
        let mean_out = normalize_or(sh_ou[0].xyz / denom, vec3<f32>(0.0, 0.0, 1.0));
        let mean_sup = sh_ws[0].y / denom;
        let cut = (ctrl._p0 & 1u) != 0u;
        let update_cut = (ctrl._p0 & 2u) != 0u;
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
            let s1 = (mean_at - st.last.xyz) * u_mh.inv_dt;
            let firm = ctrl.hang_firm * (1.0 + mean_sup);
            let k = hs.stiffness * firm;
            let reach = 1.4 * hs.depth;
            var pace = st.pace.xyz;
            var hoff = st.off.xyz;
            var hvel = st.vel.xyz;
            var htr = st.trail.xyz;
            var htv = st.trail_vel.xyz;
            // Reconstruct pre-step left from updated ctrl.left? Use u_mh.dt if ctrl was reset.
            // Note: modal_solve already updated ctrl.left; iterate 1..floor(dt/TICK) cleanly via st._p0!
            let prev_left = st._p0;
            var at = TICK - prev_left;
            while (at <= u_mh.dt + 1e-7) {
                let s = min(at / u_mh.dt, 1.0);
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
        st._p0 = ctrl.left;
        st.mean_out = vec4<f32>(mean_out, 0.0);
        st.mean_at = vec4<f32>(mean_at, 0.0);
        st.weight_sum = denom;
        mh_hstate[hid] = st;
    }
    workgroupBarrier();
    if (!valid || share_len == 0u) {
        return;
    }
    let ctrl = mh_ctrl[p];
    let st = mh_hstate[hid];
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
    var j = lid.x;
    while (j < share_len) {
        let se = mh_share[hs.share_start + j];
        let gid = v_base + se.vert;
        let r = mh_skin[gid].xyz - root;
        let along = axis * dot(axis, r);
        let front = clamp(dot(axis, r) / long_len, 0.0, 1.0);
        let swing = quat_mul_vec3(turn, along * stretch + (r - along) * inv_sqrt_s) - r;
        let se_share = unpack2x16float(se.support_share_p).y;
        let add = (slide + swing + trail * (front * front)) * se.weight * ctrl.amount * se_share;
        mh_out[gid] = vec4<f32>(mh_out[gid].xyz + add, 0.0);
        j = j + 64u;
    }
}
