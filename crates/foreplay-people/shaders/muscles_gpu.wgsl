// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Moonshot M6: GPU MovingMuscles temporal activation filter (192 strands/person).
// Mirrors crates/foreplay-people/src/flesh.rs (RISE/FALL/EVEN/HARDEST/CUT) and
// crates/foreplay-people/src/muscles.rs (pace + Strand::shape).
//
// One workgroup of 192 threads per person:
//   - threads 0..n_bodies update mass-piece speed, smoothed quickens, and local felt accel.
//   - threads 0..n_strands update Hill pace, asymmetric RISE/FALL effort, and belly thickness.
// Stays strictly within wgpu::Limits::default() (1 uniform + 7 storage buffers <= 8 SB/stage).
// No ptr<storage, ...> parameters, no reserved WGSL keywords.

const RISE: f32 = 0.015;
const FALL: f32 = 0.050;
const HARDEST: f32 = 100.0;
const CUT: f32 = 60.0;
const TENDON_GIVE: f32 = 0.035;
const ROUNDING: f32 = 0.16;
const FASTEST: f32 = 10.0;
const HILL: f32 = 0.25;

struct MuscleUniforms {
    n_people: u32,
    n_strands: u32,
    n_bodies: u32,
    use_pace: u32,
    dt: f32,
    inv_dt: f32,
    share_even: f32,
    _pad0: f32,
}; // 32 bytes

struct PersonMuscleCtrl {
    // Columns 0..3 of place.inverse().matrix3 (xyz).
    inv_c0: vec4<f32>,
    inv_c1: vec4<f32>,
    inv_c2: vec4<f32>,
    // x = reset_req, y = has_place_inv, z = 0, w = 0
    flags: vec4<u32>,
}; // 64 bytes

struct BodyMassState {
    // xyz = previous world pos, w = valid (1.0 when initialized)
    prev_at: vec4<f32>,
    // xyz = previous world speed, w = has_speed (1.0 after >= 2 frames)
    prev_speed: vec4<f32>,
    // xyz = smoothed world acceleration clamped to HARDEST, w = 0.0
    quickens: vec4<f32>,
}; // 48 bytes

@group(0) @binding(0) var<uniform> u_m: MuscleUniforms;
@group(0) @binding(1) var<storage, read> m_pctrl: array<PersonMuscleCtrl>;
@group(0) @binding(2) var<storage, read> m_body_at: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> m_body_state: array<BodyMassState>;
@group(0) @binding(4) var<storage, read> m_belly: array<f32>;
@group(0) @binding(5) var<storage, read> m_raw: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> m_state: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> m_out_quick: array<vec4<f32>>;

var<workgroup> sh_fresh: u32;
var<workgroup> sh_keep: u32;

fn clamp_len_max(v: vec3<f32>, lim: f32) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > lim * lim) {
        return v * (lim * inverseSqrt(max(l2, 1e-30)));
    }
    return v;
}

fn shape_muscle(stretch: f32, effort: f32, belly: f32) -> vec4<f32> {
    let red_len = clamp(1.0 + (stretch - 1.0 - TENDON_GIVE * effort) / max(belly, 1e-4), 0.6, 1.5);
    let thick = pow(red_len, -0.7) * (1.0 + ROUNDING * effort);
    return vec4<f32>(stretch, effort, thick, 0.0);
}

@compute @workgroup_size(192)
fn muscles_step(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let p = wid.x;
    if (p >= u_m.n_people) {
        return;
    }

    let pctrl = m_pctrl[p];
    let body_base = p * u_m.n_bodies;
    let strand_base = p * u_m.n_strands;

    if (lid.x == 0u) {
        let bs0 = m_body_state[body_base];
        let at0 = m_body_at[body_base].xyz;
        let dt_ok = (u_m.dt >= 1e-5) && (u_m.dt <= 0.25);
        let prev_ok = (bs0.prev_at.w > 0.5) && (pctrl.flags.x == 0u);
        let dist = length(at0 - bs0.prev_at.xyz);
        let is_fresh = (!prev_ok) || (!dt_ok) || (dist > CUT * u_m.dt);
        sh_fresh = select(0u, 1u, is_fresh);
        sh_keep = select(0u, 1u, is_fresh && prev_ok && (u_m.dt == 0.0));
    }
    workgroupBarrier();

    let is_fresh_b = sh_fresh != 0u;
    let keep_prev = sh_keep != 0u;

    // 1. Update per-piece world speed, smoothed acceleration, and body-local quickens.
    var b_idx = lid.x;
    while (b_idx < u_m.n_bodies) {
        let idx = body_base + b_idx;
        let at_now = m_body_at[idx].xyz;
        var bs = m_body_state[idx];
        if (is_fresh_b) {
            if (!keep_prev) {
                bs.prev_at = vec4<f32>(at_now, 1.0);
                bs.prev_speed = vec4<f32>(0.0, 0.0, 0.0, 0.0);
                bs.quickens = vec4<f32>(0.0, 0.0, 0.0, 0.0);
                m_body_state[idx] = bs;
                m_out_quick[idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            }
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
            var q_local = bs.quickens.xyz;
            if (pctrl.flags.y != 0u) {
                q_local = pctrl.inv_c0.xyz * bs.quickens.x
                    + pctrl.inv_c1.xyz * bs.quickens.y
                    + pctrl.inv_c2.xyz * bs.quickens.z;
            }
            m_out_quick[idx] = vec4<f32>(q_local, 0.0);
        }
        b_idx = b_idx + 192u;
    }

    // 2. Update per-strand Hill pace, asymmetric RISE/FALL activation, and thickness.
    var s_idx = lid.x;
    while (s_idx < u_m.n_strands) {
        let idx = strand_base + s_idx;
        let raw_in = m_raw[idx];
        let belly = m_belly[idx];
        if (is_fresh_b) {
            if (!keep_prev) {
                m_state[idx] = shape_muscle(raw_in.x, raw_in.y, belly);
            }
        } else {
            let was_st = m_state[idx];
            var eff_in = raw_in.y;
            if ((u_m.use_pace != 0u) && (u_m.dt > 0.0)) {
                let spd = (was_st.x - raw_in.x) / (0.5 * belly * u_m.dt * FASTEST);
                let gives = select(
                    1.0 + 0.4 * min(-spd / 0.1, 1.0),
                    max((1.0 - spd) / (1.0 + spd / HILL), 0.25),
                    spd > 0.0,
                );
                eff_in = min(eff_in / gives, 1.0);
            }
            let slow_k = 0.5 + 1.5 * was_st.y;
            let tau = select(FALL / slow_k, RISE * slow_k, eff_in > was_st.y);
            let alpha = 1.0 - exp(-u_m.dt / tau);
            let eff_out = was_st.y + (eff_in - was_st.y) * alpha;
            m_state[idx] = shape_muscle(raw_in.x, eff_out, belly);
        }
        s_idx = s_idx + 192u;
    }
}
