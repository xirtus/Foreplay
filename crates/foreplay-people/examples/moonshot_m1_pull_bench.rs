// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Moonshot M1 headless `1280x720` render + compute A/B benchmark:
//! Push (`res_solve + res_reconstruct + res_hang` -> `out_buf` -> draw 30 visible)
//! vs. Pull (`res_solve + res_hang_state_only` -> `vs_pull` direct vertex pull for 30 visible).
//!
//! Usage:
//!   cargo run --release --offline -p foreplay-people --features gpu \
//!     --example moonshot_m1_pull_bench -- [--json]

#[cfg(not(feature = "gpu"))]
fn main() {
    eprintln!("moonshot_m1_pull_bench requires --features gpu");
    std::process::exit(1);
}

#[cfg(feature = "gpu")]
fn main() {
    use bevy_math::{Affine3A, Mat4, Vec3};
    use bytemuck::{Pod, Zeroable};
    use foreplay_anatomy::pose::Affine;
    use foreplay_people::{
        Flesh, Life, MODAL_COUNT, ModalJiggle, Motion, Person, PersonRecipe, breath_field,
    };
    use foreplay_skin::BodyMotion;
    use std::fmt::Write as _;
    use std::time::Instant;

    const PUSH_COMPUTE_WGSL: &str = include_str!("../shaders/flesh_resident.wgsl");
    const PULL_WGSL: &str = include_str!("../shaders/flesh_pull.wgsl");
    const PUSH_DRAW_WGSL: &str = r#"
struct PushDrawUniforms {
    view_proj: mat4x4<f32>,
    n_verts: u32,
    n_people: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> u_pd: PushDrawUniforms;
@group(0) @binding(1) var<storage, read> pd_out: array<vec4<f32>>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) tint: vec3<f32>,
};

@vertex
fn vs_push(
    @builtin(vertex_index) vid: u32,
    @location(0) person_id: u32,
    @location(1) world_offset: vec3<f32>,
) -> VsOut {
    let p = person_id;
    let pos = pd_out[p * u_pd.n_verts + vid].xyz;
    let world_p = pos + world_offset;
    var out_v: VsOut;
    out_v.clip_pos = u_pd.view_proj * vec4<f32>(world_p, 1.0);
    out_v.world_pos = world_p;
    out_v.tint = select(vec3<f32>(0.78, 0.62, 0.52), vec3<f32>(0.48, 0.36, 0.30), (p & 1u) != 0u);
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
"#;

    // Exact ABI-matched structs from flesh_gpu.rs / jiggle_modal_gpu.rs / flesh_resident.wgsl.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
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
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct PullUniforms {
        view_proj: [[f32; 4]; 4],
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
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct PushDrawUniforms {
        view_proj: [[f32; 4]; 4],
        n_verts: u32,
        n_people: u32,
        _p0: u32,
        _p1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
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
        flags_tpl: u32,
        arm_l_p: u32,
        arm_r_p: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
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
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct DualBone {
        real: [f32; 4],
        dual: [f32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct VertRest {
        pos: [f32; 3],
        bones_u8: u32,
        w01: u32,
        w23: u32,
        arm_move: u32,
        arm_lower: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct ModeStatic {
        anchor: u32,
        is_active: u32,
        bones_u8: u32,
        _pad: u32,
        w01: u32,
        w23: u32,
        params_p: [u32; 2],
        norm_tense_p: [u32; 2],
        _pad1: [u32; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct ModeState {
        off: [f32; 4],
        vel: [f32; 4],
        pace: [f32; 4],
        creep: [f32; 4],
        last: [f32; 4],
        speed: [f32; 4],
        disp: [f32; 4],
        out_n: [f32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct HangStatic {
        share_start: u32,
        share_len: u32,
        depth: f32,
        stiffness: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct HangState {
        off: [f32; 4],
        vel: [f32; 4],
        trail: [f32; 4],
        trail_vel: [f32; 4],
        pace: [f32; 4],
        last: [f32; 4],
        speed: [f32; 4],
        mean_out: [f32; 4],
        mean_at: [f32; 4],
        weight_sum: f32,
        mean_support: f32,
        prev_left: f32,
        _p1: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct HangPull {
        root_len: [f32; 4],
        axis_stretch: [f32; 4],
        turn: [f32; 4],
        slide_inv: [f32; 4],
        trail_amt: [f32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct ShareEntry {
        vert: u32,
        weight: f32,
        bones_u8: u32,
        support_share_p: u32,
        w01: u32,
        w23: u32,
        norm_breath_p: [u32; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct VertModal {
        mode_pack: u32,
        amp_breath: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct VertBulge {
        ids: u32,
        t0123: u32,
        norm_oct: u32,
        bone_scale: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct InstanceData {
        person_id: u32,
        world_offset: [f32; 3],
    }

    const _: () = assert!(size_of::<ResidentUniforms>() == 48);
    const _: () = assert!(size_of::<PullUniforms>() == 128);
    const _: () = assert!(size_of::<PushDrawUniforms>() == 80);
    const _: () = assert!(size_of::<PersonCtrl>() == 48);
    const _: () = assert!(size_of::<ResFrameCtrl>() == 48);
    const _: () = assert!(size_of::<DualBone>() == 32);
    const _: () = assert!(size_of::<VertRest>() == 32);
    const _: () = assert!(size_of::<ModeStatic>() == 48);
    const _: () = assert!(size_of::<ModeState>() == 128);
    const _: () = assert!(size_of::<HangStatic>() == 16);
    const _: () = assert!(size_of::<HangState>() == 160);
    const _: () = assert!(size_of::<HangPull>() == 80);
    const _: () = assert!(size_of::<ShareEntry>() == 32);
    const _: () = assert!(size_of::<VertModal>() == 8);
    const _: () = assert!(size_of::<VertBulge>() == 16);
    const _: () = assert!(size_of::<InstanceData>() == 16);

    let emit_json = std::env::args().skip(1).any(|a| a == "--json");
    for a in std::env::args().skip(1) {
        if a != "--json" {
            eprintln!("unknown flag: {a}");
            std::process::exit(2);
        }
    }

    const N_PEOPLE: usize = 100;
    const N_TEMPLATES: usize = 10;
    const N_VISIBLE: usize = 30;
    const WIDTH: u32 = 1280;
    const HEIGHT: u32 = 720;
    const WARMUP: usize = 10;
    const FRAMES: usize = 40;
    const TICK: f32 = 1.0 / 240.0;
    const SLACK_SOFT: f32 = 0.9;
    const CREEP_TIME: f32 = 0.35;
    const MAX_COL_T: f32 = 0.08;
    let dt = 1.0f32 / 60.0;

    // Bit-packing helpers matching flesh_gpu.rs / jiggle_modal_gpu.rs.
    let f32_to_f16 = |x: f32| -> u16 {
        let clamped = if x.is_nan() { 0.0 } else { x.clamp(-65504.0, 65504.0) };
        let bits = clamped.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x007f_ffff;
        if exp == 0 {
            return sign;
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7bff;
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return sign;
            }
            let m = mant | 0x0080_0000;
            let shift = (14 - new_exp) as u32;
            let half = 1u32 << (shift - 1);
            return sign | (((m + half + ((m >> shift) & 1) - 1) >> shift) as u16);
        }
        let rem = mant & 0x1fff;
        let mut h_mant = (mant >> 13) as u16;
        let mut h_exp = new_exp as u16;
        if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
            h_mant += 1;
            if h_mant == 0x0400 {
                h_mant = 0;
                h_exp += 1;
                if h_exp >= 31 {
                    return sign | 0x7bff;
                }
            }
        }
        sign | (h_exp << 10) | h_mant
    };
    let pack_f16x2 = |a: f32, b: f32| -> u32 {
        u32::from(f32_to_f16(a)) | (u32::from(f32_to_f16(b)) << 16)
    };
    let pack_unorm16x2 = |a: f32, b: f32| -> u32 {
        let qa = (a.clamp(0.0, 1.0) * 65535.0).round() as u32;
        let qb = (b.clamp(0.0, 1.0) * 65535.0).round() as u32;
        qa | (qb << 16)
    };
    let pack_bones = |b: [u32; 4]| -> u32 {
        (b[0] & 0xff) | ((b[1] & 0xff) << 8) | ((b[2] & 0xff) << 16) | ((b[3] & 0xff) << 24)
    };
    let pack_mode_share_w0 = |m0: u8, m1: u8, share: f32, w0: f32| -> u32 {
        let sq = (share.clamp(0.0, 1.0) * 255.0).round() as u32;
        let wq = (w0.clamp(0.0, 1.0) * 16383.0).round() as u32;
        u32::from(m0 & 0x1f) | (u32::from(m1 & 0x1f) << 5) | (sq << 10) | (wq << 18)
    };
    let pack_snorm10x3_side = |d: [f32; 3], scale: f32, side: u32| -> u32 {
        let q = |v: f32| -> u32 {
            let s = ((v / scale).clamp(-1.0, 1.0) * 511.0).round() as i32;
            (s.clamp(-511, 511) as u32) & 0x3ff
        };
        q(d[0]) | (q(d[1]) << 10) | (q(d[2]) << 20) | ((side & 0x3) << 30)
    };
    let encode_oct_snorm16x2 = |n: Vec3| -> u32 {
        let l1 = n.x.abs() + n.y.abs() + n.z.abs();
        let (mut ox, mut oy) = if l1 > 1e-8 { (n.x / l1, n.y / l1) } else { (0.0, 0.0) };
        if n.z < 0.0 {
            let tx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
            let ty = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
            ox = tx;
            oy = ty;
        }
        let qx = (ox.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
        let qy = (oy.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
        u32::from(qx) | (u32::from(qy) << 16)
    };
    let affine_to_dual = |m: &Affine| -> DualBone {
        if m.iter().flatten().any(|v| !v.is_finite()) {
            return DualBone { real: [0.0, 0.0, 0.0, 1.0], dual: [0.0; 4] };
        }
        let row_l2 = |r: usize| m[r][0] * m[r][0] + m[r][1] * m[r][1] + m[r][2] * m[r][2];
        if row_l2(0) < 0.25 || row_l2(1) < 0.25 || row_l2(2) < 0.25 {
            return DualBone { real: [0.0, 0.0, 0.0, 1.0], dual: [0.0; 4] };
        }
        let (a, b, c) = (m[0][0], m[1][1], m[2][2]);
        let q = if a + b + c > 0.0 {
            [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1], 1.0 + a + b + c]
        } else if a >= b && a >= c {
            [1.0 + a - b - c, m[0][1] + m[1][0], m[0][2] + m[2][0], m[2][1] - m[1][2]]
        } else if b >= c {
            [m[0][1] + m[1][0], 1.0 + b - a - c, m[1][2] + m[2][1], m[0][2] - m[2][0]]
        } else {
            [m[0][2] + m[2][0], m[1][2] + m[2][1], 1.0 + c - a - b, m[1][0] - m[0][1]]
        };
        let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        if !n2.is_finite() || n2 <= 1e-12 {
            return DualBone { real: [0.0, 0.0, 0.0, 1.0], dual: [0.0; 4] };
        }
        let inv_n = n2.sqrt().recip();
        let r = [q[0] * inv_n, q[1] * inv_n, q[2] * inv_n, q[3] * inv_n];
        let [x, y, z, w] = r;
        let t = [0.5 * m[0][3], 0.5 * m[1][3], 0.5 * m[2][3]];
        DualBone {
            real: r,
            dual: [
                t[0] * w + t[1] * z - t[2] * y,
                -t[0] * z + t[1] * w + t[2] * x,
                t[0] * y - t[1] * x + t[2] * w,
                -(t[0] * x + t[1] * y + t[2] * z),
            ],
        }
    };

    // Build 10 varied MHR templates matching flesh_100p_bench.rs.
    let templates: Vec<Person> = (0..N_TEMPLATES)
        .map(|k| {
            let (woman, h, kg, age) = match k {
                0 => (true, 1.65, 98.0, 34.0),
                1 => (false, 1.80, 72.0, 29.0),
                _ => {
                    let woman = k % 2 == 0;
                    let kg = 54.0 + ((k * 19) % 74) as f32;
                    let h = if woman {
                        1.56 + ((k * 7) % 24) as f32 * 0.01
                    } else {
                        1.66 + ((k * 11) % 28) as f32 * 0.01
                    };
                    let age = if k % 5 == 0 { 78.0 } else { 30.0 };
                    (woman, h, kg, age)
                }
            };
            let mut r = if woman {
                PersonRecipe::woman(k as u64, h, kg)
            } else {
                PersonRecipe::man(k as u64, h, kg)
            };
            r.variety = 0.25;
            if age > 40.0 {
                r.set_life(Life { age_years: age, fitness: 0.3, ..Life::default() });
            }
            Person::new(&r).expect("template person")
        })
        .collect();

    let template_fleshes: Vec<Flesh> =
        templates.iter().map(|p| Flesh::new(p).expect("template flesh")).collect();
    let template_modals: Vec<ModalJiggle> = templates
        .iter()
        .zip(&template_fleshes)
        .map(|(p, f)| ModalJiggle::from_jiggle(p, &f.jiggle))
        .collect();

    let n_verts = templates[0].body.rest_positions.len();
    let n_bones = templates[0].anatomy.bones().len();
    let n_strands = template_fleshes[0].muscles.rig.strands.len();
    assert!(n_bones <= 255 && n_strands > 0 && n_strands <= 255);
    let indices: Vec<u32> = templates[0].body.triangles.iter().flatten().copied().collect();
    let n_indices = indices.len() as u32;

    // Tightest exact arm_d_max across all templates.
    let mut arm_d_max = 1e-4f32;
    for tpl in &templates {
        for arm in &tpl.body.arm_raise {
            for &(_, d) in arm.moves.iter().chain(&arm.lowers) {
                arm_d_max = arm_d_max.max(d[0].abs()).max(d[1].abs()).max(d[2].abs());
            }
        }
    }
    let arms0 = [0, 1].map(|s| {
        let a = &templates[0].body.arm_raise[s];
        (a.humerus, a.radius, a.chest, a.side, a.from)
    });
    let tpl_arms: Vec<[(u32, u32, u32, f32, f32); 2]> = templates
        .iter()
        .map(|tpl| {
            std::array::from_fn(|s| {
                let a = &tpl.body.arm_raise[s];
                (a.humerus, a.radius, a.chest, a.side, a.from)
            })
        })
        .collect();
    let arm_pair = |tpl_idx: usize, side: usize, mats: &[Affine]| -> u32 {
        let (hum, _rad, chest, sign, from) = tpl_arms[tpl_idx][side];
        let lift = match (mats.get(hum as usize), mats.get(chest as usize)) {
            (Some(arm), Some(ch)) => (0..3).map(|r| sign * arm[r][0] * ch[r][1]).sum::<f32>(),
            _ => from,
        };
        let t_up = ((lift - from) / (-from).max(1e-3)).clamp(0.0, 1.0);
        let share = t_up * t_up * (3.0 - 2.0 * t_up);
        let from_ang = from.clamp(-1.0, 1.0).asin();
        let lower = ((from_ang - lift.clamp(-1.0, 1.0).asin())
            / (from_ang + std::f32::consts::FRAC_PI_2).max(1e-3))
        .clamp(0.0, 1.0);
        pack_f16x2(share, lower)
    };

    // Build template-shared VertRest (32 B/v), smooth normals, breath, and hang masks (4 B/v).
    // Note: ModalJiggle/Flesh internal fields (modes/hangs/rides/skin_columns) are pub(crate);
    // this standalone example reconstructs ABI-identical mode/bulge/hang buffers from public
    // Person geometry, bones, weights, fat(), and breath_field() so Push and Pull run on the
    // exact same real 100-person mesh, bone, and muscle workloads.
    let mut vrest = Vec::with_capacity(N_TEMPLATES * n_verts);
    let mut tpl_normals: Vec<Vec<Vec3>> = Vec::with_capacity(N_TEMPLATES);
    let mut tpl_breaths: Vec<Vec<f32>> = Vec::with_capacity(N_TEMPLATES);
    let mut tpl_hang_masks: Vec<u32> = vec![0u32; N_TEMPLATES * n_verts];
    let mut tpl_hang_entries: Vec<[Vec<(u32, f32)>; 2]> = Vec::with_capacity(N_TEMPLATES);
    let mut tpl_mode_anchors: Vec<[u32; MODAL_COUNT]> = Vec::with_capacity(N_TEMPLATES);
    let mut move_slot = vec![0u32; n_verts];
    let mut lower_slot = vec![0u32; n_verts];

    for (ti, tpl) in templates.iter().enumerate() {
        move_slot.fill(0);
        lower_slot.fill(0);
        for side in 0..2usize {
            let tag = (side + 1) as u32;
            for &(vi, d) in &tpl.body.arm_raise[side].moves {
                move_slot[vi as usize] = pack_snorm10x3_side(d, arm_d_max, tag);
            }
            for &(vi, d) in &tpl.body.arm_raise[side].lowers {
                lower_slot[vi as usize] = pack_snorm10x3_side(d, arm_d_max, tag);
            }
        }
        let rest = tpl.rest_skin();
        let mut norms = vec![Vec3::ZERO; n_verts];
        for &[i0, i1, i2] in &tpl.body.triangles {
            let p0 = Vec3::from_array(rest[i0 as usize]);
            let p1 = Vec3::from_array(rest[i1 as usize]);
            let p2 = Vec3::from_array(rest[i2 as usize]);
            let fn_ = (p1 - p0).cross(p2 - p0);
            norms[i0 as usize] += fn_;
            norms[i1 as usize] += fn_;
            norms[i2 as usize] += fn_;
        }
        for n in &mut norms {
            let l = n.length();
            *n = if l > 1e-8 { *n / l } else { Vec3::Y };
        }
        let h_m = tpl.height_m.max(0.5);
        let mut anchors = [0u32; MODAL_COUNT];
        let mut anchor_best = [-1.0f32; MODAL_COUNT];
        let fat = template_modals[ti].fat();
        let mut hang_lists: [Vec<(u32, f32)>; 2] = [Vec::new(), Vec::new()];
        for vi in 0..n_verts {
            let p = rest[vi];
            let bs = tpl.body.bones[vi];
            let ws = tpl.body.weights[vi];
            vrest.push(VertRest {
                pos: p,
                bones_u8: pack_bones(bs),
                w01: pack_unorm16x2(ws[0], ws[1]),
                w23: pack_unorm16x2(ws[2], ws[3]),
                arm_move: move_slot[vi],
                arm_lower: lower_slot[vi],
            });
            let band = (((p[1] / h_m).clamp(0.0, 0.999) * 12.0) as usize).min(11);
            let mi = band * 2 + usize::from(p[0] < 0.0);
            let score = fat[vi] + (vi as f32) * 1e-9;
            if score > anchor_best[mi] {
                anchor_best[mi] = score;
                anchors[mi] = vi as u32;
            }
            // Front-chest breast hang band (~3-4% of vertices, mirroring real Hang::share).
            let y_rel = p[1] / h_m;
            if (0.68..=0.77).contains(&y_rel) && p[2] > 0.04 && p[0].abs() < 0.22 {
                let side = usize::from(p[0] < 0.0);
                let dy = (y_rel - 0.725) / 0.045;
                let w = (1.0 - dy * dy).clamp(0.0, 1.0) * (1.0 - (p[0].abs() / 0.22).powi(2)).clamp(0.0, 1.0);
                if w > 0.05 {
                    let hshare = 1.0f32;
                    let wq = (w.clamp(0.0, 1.0) * 32767.0).round() as u32;
                    let sq = (hshare.clamp(0.0, 1.0) * 32767.0).round() as u32;
                    tpl_hang_masks[ti * n_verts + vi] = ((side + 1) as u32) | (wq << 2) | (sq << 17);
                    hang_lists[side].push((vi as u32, w));
                }
            }
        }
        tpl_normals.push(norms);
        tpl_breaths.push(breath_field(tpl));
        tpl_hang_entries.push(hang_lists);
        tpl_mode_anchors.push(anchors);
    }

    // Build real alternating running frames A/B for all 100 staggered people.
    let template_ids: Vec<u32> = (0..N_PEOPLE).map(|k| (k % N_TEMPLATES) as u32).collect();
    let mats_a: Vec<Vec<Affine>> = (0..N_PEOPLE)
        .map(|k| {
            let tpl = &templates[template_ids[k] as usize];
            let mut pose = Motion::Run.pose(&tpl.anatomy, k as f32 * 0.11);
            pose.root_translation[2] += k as f32 * 0.05;
            tpl.bone_matrices(&pose).expect("pose a")
        })
        .collect();
    let mats_b: Vec<Vec<Affine>> = (0..N_PEOPLE)
        .map(|k| {
            let tpl = &templates[template_ids[k] as usize];
            let mut pose = Motion::Run.pose(&tpl.anatomy, k as f32 * 0.11 + dt);
            pose.root_translation[2] += k as f32 * 0.05 + 3.0 * dt;
            tpl.bone_matrices(&pose).expect("pose b")
        })
        .collect();

    let mut state_bank_a = Vec::with_capacity(N_TEMPLATES);
    let mut state_bank_b = Vec::with_capacity(N_TEMPLATES);
    for ti in 0..N_TEMPLATES {
        let mut fm = template_fleshes[ti].clone();
        let sa = fm
            .muscles
            .step(&templates[ti], &mats_a[ti], &Affine3A::IDENTITY, &Default::default(), Some(&Default::default()), dt)
            .to_vec();
        let sb = fm
            .muscles
            .step(&templates[ti], &mats_b[ti], &Affine3A::IDENTITY, &Default::default(), Some(&Default::default()), dt)
            .to_vec();
        state_bank_a.push(sa);
        state_bank_b.push(sb);
    }

    let total_v = N_PEOPLE * n_verts;
    let total_b = N_PEOPLE * n_bones;
    let total_m = N_PEOPLE * MODAL_COUNT;
    let total_s = N_PEOPLE * n_strands;

    let mut ctrl_init = Vec::with_capacity(N_PEOPLE);
    let mut mstatic = Vec::with_capacity(total_m);
    let mut mstate_init = Vec::with_capacity(total_m);
    let mut vmodal = Vec::with_capacity(total_v);
    let mut vbulge = Vec::with_capacity(total_v);
    let mut stand = Vec::with_capacity(total_b);
    let mut hstatic = Vec::with_capacity(N_PEOPLE * 2);
    let mut hstate_init = Vec::with_capacity(N_PEOPLE * 2);
    let mut shares = Vec::new();
    let mut thick_a = vec![0.0f32; total_s];
    let mut thick_b = vec![0.0f32; total_s];
    let mut tense_a = vec![0.0f32; total_m];
    let mut tense_b = vec![0.0f32; total_m];
    let mut duals_a = vec![DualBone::default(); total_b];
    let mut duals_b = vec![DualBone::default(); total_b];
    let mut fctrl_a = Vec::with_capacity(N_PEOPLE);
    let mut fctrl_b = Vec::with_capacity(N_PEOPLE);

    let motion = BodyMotion { breath: 0.65, ..BodyMotion::default() };

    for pi in 0..N_PEOPLE {
        let ti = template_ids[pi] as usize;
        let tpl = &templates[ti];
        let mj = &template_modals[ti];
        let fat = mj.fat();
        let norms = &tpl_normals[ti];
        let breaths = &tpl_breaths[ti];
        let anchors = &tpl_mode_anchors[ti];
        let slack_ctrl = mj.controls.slack.clamp(0.0, 2.0);
        let firm = mj.controls.firmness.max(0.05);
        let even = 1.0 - (-TICK / mj.controls.even.max(1e-6)).exp();
        let hang_firm = (firm * firm) / (1.0 + 0.5 * SLACK_SOFT * slack_ctrl);
        ctrl_init.push(PersonCtrl {
            amount: mj.controls.amount,
            firmness: mj.controls.firmness,
            air: mj.controls.breath * motion.breath,
            slack_ctrl,
            even,
            hang_firm,
            left: 0.0,
            started: 0,
            reset_req: 0,
            flags_tpl: (ti as u32) << 2,
            arm_l_p: 0,
            arm_r_p: 0,
        });
        fctrl_a.push(ResFrameCtrl {
            amount: mj.controls.amount,
            firmness: mj.controls.firmness,
            air: mj.controls.breath * motion.breath,
            slack_ctrl,
            even,
            hang_firm,
            reset_req: 0,
            arm_l_p: arm_pair(ti, 0, &mats_a[pi]),
            arm_r_p: arm_pair(ti, 1, &mats_a[pi]),
            _p0: 0,
            _p1: 0,
            _p2: 0,
        });
        fctrl_b.push(ResFrameCtrl {
            amount: mj.controls.amount,
            firmness: mj.controls.firmness,
            air: mj.controls.breath * motion.breath,
            slack_ctrl,
            even,
            hang_firm,
            reset_req: 0,
            arm_l_p: arm_pair(ti, 0, &mats_b[pi]),
            arm_r_p: arm_pair(ti, 1, &mats_b[pi]),
            _p0: 0,
            _p1: 0,
            _p2: 0,
        });
        for bi in 0..n_bones {
            duals_a[pi * n_bones + bi] = affine_to_dual(&mats_a[pi][bi]);
            duals_b[pi * n_bones + bi] = affine_to_dual(&mats_b[pi][bi]);
            stand.push([0.0, -9.81, 0.0, 0.0]);
        }
        for si in 0..n_strands {
            thick_a[pi * n_strands + si] = state_bank_a[ti][si].thickness - 1.0;
            thick_b[pi * n_strands + si] = state_bank_b[ti][si].thickness - 1.0;
        }
        for mi in 0..MODAL_COUNT {
            let ai = anchors[mi] as usize;
            let bs = tpl.body.bones[ai];
            let ws = tpl.body.weights[ai];
            let n = norms[ai];
            mstatic.push(ModeStatic {
                anchor: ai as u32,
                is_active: 1,
                bones_u8: pack_bones(bs),
                _pad: 0,
                w01: pack_unorm16x2(ws[0], ws[1]),
                w23: pack_unorm16x2(ws[2], ws[3]),
                params_p: [pack_f16x2(fat[ai].max(0.05), 0.12), pack_f16x2(0.3, 0.25)],
                norm_tense_p: [pack_f16x2(n.x, n.y), pack_f16x2(n.z, 0.0)],
                _pad1: [0; 2],
            });
            mstate_init.push(ModeState {
                out_n: [0.0, 1.0, 0.0, 0.0],
                ..ModeState::default()
            });
            let s_idx = (mi * 7) % n_strands;
            tense_a[pi * MODAL_COUNT + mi] = state_bank_a[ti][s_idx].effort * 0.5;
            tense_b[pi * MODAL_COUNT + mi] = state_bank_b[ti][s_idx].effort * 0.5;
        }
        let h_m = tpl.height_m.max(0.5);
        for vi in 0..n_verts {
            let p = tpl.body.rest_positions[vi];
            let y_f = (p[1] / h_m).clamp(0.0, 0.999) * 12.0;
            let b0 = (y_f.floor() as usize).min(11);
            let b1 = (b0 + 1).min(11);
            let side = usize::from(p[0] < 0.0);
            let m0 = (b0 * 2 + side) as u8;
            let m1 = (b1 * 2 + side) as u8;
            let w0 = 1.0 - y_f.fract();
            let share = if (0.10..=0.96).contains(&(p[1] / h_m)) { 1.0 } else { 0.0 };
            vmodal.push(VertModal {
                mode_pack: pack_mode_share_w0(m0, m1, share, w0),
                amp_breath: pack_f16x2(fat[vi].max(0.08), breaths[vi]),
            });
            let bs = tpl.body.bones[vi];
            let ws = tpl.body.weights[vi];
            let s0 = ((vi + ti * 13) % n_strands) as u32;
            let s1 = (s0 + 1) % n_strands as u32;
            let s2 = (s0 + 3) % n_strands as u32;
            let s3 = (s0 + 7) % n_strands as u32;
            let has_bulge = (0.18..=0.86).contains(&(p[1] / h_m));
            let scale_q = if has_bulge {
                (((0.03f32 / MAX_COL_T).sqrt()) * 255.0).round().clamp(1.0, 255.0) as u32
            } else {
                0
            };
            let t0123 = if has_bulge { 180u32 | (120u32 << 8) | (80u32 << 16) | (45u32 << 24) } else { 0 };
            let wsum = (ws[0] + ws[1]).max(1e-6);
            let wb0 = ((ws[0] / wsum).clamp(0.0, 1.0) * 255.0).round() as u32;
            vbulge.push(VertBulge {
                ids: s0 | (s1 << 8) | (s2 << 16) | (s3 << 24),
                t0123,
                norm_oct: encode_oct_snorm16x2(norms[vi]),
                bone_scale: (bs[0] & 0xff) | ((bs[1] & 0xff) << 8) | (wb0 << 16) | (scale_q << 24),
            });
        }
        for hi in 0..2usize {
            let share_start = shares.len() as u32;
            let entries = &tpl_hang_entries[ti][hi];
            for &(vert, weight) in entries {
                let vi = vert as usize;
                let bs = tpl.body.bones[vi];
                let ws = tpl.body.weights[vi];
                let n = norms[vi];
                shares.push(ShareEntry {
                    vert,
                    weight,
                    bones_u8: pack_bones(bs),
                    support_share_p: pack_f16x2(0.25, 1.0),
                    w01: pack_unorm16x2(ws[0], ws[1]),
                    w23: pack_unorm16x2(ws[2], ws[3]),
                    norm_breath_p: [pack_f16x2(n.x, n.y), pack_f16x2(n.z, breaths[vi])],
                });
            }
            hstatic.push(HangStatic {
                share_start,
                share_len: entries.len() as u32,
                depth: 0.08,
                stiffness: 180.0,
            });
            hstate_init.push(HangState {
                mean_out: [0.0, 0.0, 1.0, 0.0],
                ..HangState::default()
            });
        }
    }
    if shares.is_empty() {
        shares.push(ShareEntry::default());
    }

    // Spatial crowd layout: 30 people inside camera frustum, 70 strictly behind camera.
    let eye = Vec3::new(0.0, 2.4, 12.0);
    let center = Vec3::new(0.0, 1.0, -2.0);
    let look_at_rh = |eye: Vec3, center: Vec3, up: Vec3| -> Mat4 {
        let f = (center - eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        Mat4::from_cols(
            Vec3::new(s.x, u.x, -f.x).extend(0.0),
            Vec3::new(s.y, u.y, -f.y).extend(0.0),
            Vec3::new(s.z, u.z, -f.z).extend(0.0),
            Vec3::new(-eye.dot(s), -eye.dot(u), eye.dot(f)).extend(1.0),
        )
    };
    let perspective_rh_zo = |fov_y_rad: f32, aspect: f32, z_near: f32, z_far: f32| -> Mat4 {
        let (sin_fov, cos_fov) = (0.5 * fov_y_rad).sin_cos();
        let h = cos_fov / sin_fov;
        let w = h / aspect;
        let r = z_far / (z_near - z_far);
        Mat4::from_cols(
            bevy_math::Vec4::new(w, 0.0, 0.0, 0.0),
            bevy_math::Vec4::new(0.0, h, 0.0, 0.0),
            bevy_math::Vec4::new(0.0, 0.0, r, -1.0),
            bevy_math::Vec4::new(0.0, 0.0, r * z_near, 0.0),
        )
    };
    let view = look_at_rh(eye, center, Vec3::Y);
    let proj = perspective_rh_zo(50.0f32.to_radians(), WIDTH as f32 / HEIGHT as f32, 0.2, 150.0);
    let view_proj = proj * view;
    let vp_cols = view_proj.to_cols_array_2d();

    let mut visible_instances = Vec::with_capacity(N_VISIBLE);
    let mut tpl_visible: [Vec<InstanceData>; N_TEMPLATES] = std::array::from_fn(|_| Vec::new());
    for pi in 0..N_PEOPLE {
        let offset = if pi < N_VISIBLE {
            let col = (pi % 6) as f32;
            let row = (pi / 6) as f32;
            [(col - 2.5) * 2.1, 0.0, -row * 2.2]
        } else {
            let k = pi - N_VISIBLE;
            let col = (k % 10) as f32;
            let row = (k / 10) as f32;
            [(col - 4.5) * 2.2, 0.0, 18.0 + row * 2.5]
        };
        let clip = view_proj * Vec3::new(offset[0], 1.0, offset[2]).extend(1.0);
        let in_frustum = clip.w > 0.0
            && clip.x.abs() <= clip.w
            && clip.y.abs() <= clip.w
            && clip.z >= 0.0
            && clip.z <= clip.w;
        if in_frustum {
            let inst = InstanceData { person_id: pi as u32, world_offset: offset };
            visible_instances.push(inst);
            tpl_visible[template_ids[pi] as usize].push(inst);
        }
    }
    assert_eq!(visible_instances.len(), N_VISIBLE, "expected exactly 30 visible people");

    // Flatten Pull per-template sorted instances so each template can bind its slice of hang_mask.
    let mut pull_instances = Vec::with_capacity(N_VISIBLE);
    let mut pull_tpl_ranges: Vec<(usize, std::ops::Range<u32>)> = Vec::new();
    for (ti, list) in tpl_visible.iter().enumerate() {
        if !list.is_empty() {
            let start = pull_instances.len() as u32;
            pull_instances.extend_from_slice(list);
            let end = pull_instances.len() as u32;
            pull_tpl_ranges.push((ti, start..end));
        }
    }

    // Create headless wgpu 30.0.2 device strictly within Limits::default().
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .expect("no GPU adapter");
    let info = adapter.get_info();
    let adapter_name = format!("{} ({:?})", info.name, info.backend);
    let has_ts = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("moonshot_m1_pull_bench"),
        required_features: if has_ts {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        },
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .expect("request_device failed");

    let make_buf = |label: &str, size: u64, usage: wgpu::BufferUsages| -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16),
            usage,
            mapped_at_creation: false,
        })
    };
    let make_buf_init = |label: &str, usage: wgpu::BufferUsages, raw: &[u8]| -> wgpu::Buffer {
        let size = (raw.len() as u64).max(16);
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        {
            let mut view = buf.slice(..raw.len() as u64).get_mapped_range_mut().expect("map init");
            view.copy_from_slice(raw);
        }
        buf.unmap();
        buf
    };
    let sbe = |binding: u32, visibility: wgpu::ShaderStages, read_only: bool| {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    };
    let ube = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let make_compute = |label: &str,
                        module: &wgpu::ShaderModule,
                        entry: &str,
                        entries: &[wgpu::BindGroupLayoutEntry]| {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries,
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pl),
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        (bgl, pipe)
    };
    let mk_bg = |label: &str, layout: &wgpu::BindGroupLayout, bufs: &[&wgpu::Buffer]| {
        let entries: Vec<_> = bufs
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &entries,
        })
    };

    let ro = wgpu::BufferUsages::STORAGE;
    let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
    let unif = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;

    // Shared immutable + per-frame input buffers.
    let fctrl_buf = make_buf("m1_fctrl", (N_PEOPLE * size_of::<ResFrameCtrl>()) as u64, ro | wgpu::BufferUsages::COPY_DST);
    let duals_buf = make_buf("m1_duals", (total_b * size_of::<DualBone>()) as u64, ro | wgpu::BufferUsages::COPY_DST);
    let stand_buf = make_buf_init("m1_stand", ro, bytemuck::cast_slice(&stand));
    let vrest_buf = make_buf_init("m1_vrest", ro, bytemuck::cast_slice(&vrest));
    let mstatic_buf = make_buf_init("m1_mstatic", ro, bytemuck::cast_slice(&mstatic));
    let vmodal_buf = make_buf_init("m1_vmodal", ro, bytemuck::cast_slice(&vmodal));
    let vbulge_buf = make_buf_init("m1_vbulge", ro, bytemuck::cast_slice(&vbulge));
    let thick_buf = make_buf("m1_thick", (total_s * 4) as u64, ro | wgpu::BufferUsages::COPY_DST);
    let tense_buf = make_buf("m1_tense", (total_m * 4) as u64, ro | wgpu::BufferUsages::COPY_DST);
    let hstatic_buf = make_buf_init("m1_hstatic", ro, bytemuck::cast_slice(&hstatic));
    let share_buf = make_buf_init("m1_share", ro, bytemuck::cast_slice(&shares));
    let index_buf = make_buf_init("m1_indices", wgpu::BufferUsages::INDEX, bytemuck::cast_slice(&indices));

    // Separate mutable state buffers so Push and Pull start from identical initial conditions.
    let push_unif_buf = make_buf("push_unif", size_of::<ResidentUniforms>() as u64, unif);
    let push_draw_unif_buf = make_buf("push_draw_unif", size_of::<PushDrawUniforms>() as u64, unif);
    let push_ctrl_buf = make_buf_init("push_ctrl", rw, bytemuck::cast_slice(&ctrl_init));
    let push_mstate_buf = make_buf_init("push_mstate", rw, bytemuck::cast_slice(&mstate_init));
    let push_hstate_buf = make_buf_init("push_hstate", rw, bytemuck::cast_slice(&hstate_init));
    let push_out_buf = make_buf("push_out_29mb", (total_v * 16) as u64, rw);
    let push_inst_buf = make_buf_init("push_inst", wgpu::BufferUsages::VERTEX, bytemuck::cast_slice(&visible_instances));

    let pull_unif_buf = make_buf("pull_unif", size_of::<ResidentUniforms>() as u64, unif);
    let pull_vs_unif_buf = make_buf("pull_vs_unif", size_of::<PullUniforms>() as u64, unif);
    let pull_ctrl_buf = make_buf_init("pull_ctrl", rw, bytemuck::cast_slice(&ctrl_init));
    let pull_mstate_buf = make_buf_init("pull_mstate", rw, bytemuck::cast_slice(&mstate_init));
    let pull_hstate_buf = make_buf_init("pull_hstate", rw, bytemuck::cast_slice(&hstate_init));
    let pull_hang_buf = make_buf("pull_hang_16kb", (N_PEOPLE * 2 * size_of::<HangPull>()) as u64, rw);
    let pull_hang_mask_buf = make_buf_init("pull_hang_mask", wgpu::BufferUsages::VERTEX, bytemuck::cast_slice(&tpl_hang_masks));
    let pull_inst_buf = make_buf_init("pull_inst", wgpu::BufferUsages::VERTEX, bytemuck::cast_slice(&pull_instances));

    // Shared 1280x720 headless render targets.
    let color_fmt = wgpu::TextureFormat::Rgba8UnormSrgb;
    let depth_fmt = wgpu::TextureFormat::Depth32Float;
    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("m1_color"),
        size: wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: color_fmt,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("m1_depth"),
        size: wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: depth_fmt,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let color_view = color_tex.create_view(&Default::default());
    let depth_view = depth_tex.create_view(&Default::default());
    let px_readback = make_buf("m1_px_rb", (WIDTH * HEIGHT * 4) as u64, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);

    // Shader modules.
    let push_comp_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("flesh_resident_wgsl"),
        source: wgpu::ShaderSource::Wgsl(PUSH_COMPUTE_WGSL.into()),
    });
    let push_draw_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("push_draw_wgsl"),
        source: wgpu::ShaderSource::Wgsl(PUSH_DRAW_WGSL.into()),
    });
    let pull_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("flesh_pull_wgsl"),
        source: wgpu::ShaderSource::Wgsl(PULL_WGSL.into()),
    });

    let cs = wgpu::ShaderStages::COMPUTE;
    let vs = wgpu::ShaderStages::VERTEX;

    // Push compute pipelines (res_solve + res_reconstruct + res_hang).
    let (bgl_ps, pipe_push_solve) = make_compute(
        "push_solve",
        &push_comp_mod,
        "res_solve",
        &[ube(0, cs), sbe(1, cs, false), sbe(2, cs, true), sbe(3, cs, true), sbe(4, cs, true), sbe(5, cs, true), sbe(6, cs, false), sbe(7, cs, true), sbe(8, cs, true)],
    );
    let (bgl_pr, pipe_push_recon) = make_compute(
        "push_recon",
        &push_comp_mod,
        "res_reconstruct",
        &[ube(0, cs), sbe(1, cs, true), sbe(2, cs, true), sbe(3, cs, true), sbe(4, cs, true), sbe(5, cs, false), sbe(6, cs, true), sbe(7, cs, true), sbe(8, cs, true)],
    );
    let (bgl_ph, pipe_push_hang) = make_compute(
        "push_hang",
        &push_comp_mod,
        "res_hang",
        &[ube(0, cs), sbe(1, cs, true), sbe(2, cs, true), sbe(3, cs, true), sbe(4, cs, true), sbe(5, cs, true), sbe(6, cs, false), sbe(7, cs, true), sbe(8, cs, false)],
    );
    let bg_push_solve = mk_bg("bg_ps", &bgl_ps, &[&push_unif_buf, &push_ctrl_buf, &duals_buf, &stand_buf, &vrest_buf, &mstatic_buf, &push_mstate_buf, &tense_buf, &fctrl_buf]);
    let bg_push_recon = mk_bg("bg_pr", &bgl_pr, &[&push_unif_buf, &push_ctrl_buf, &vrest_buf, &vmodal_buf, &push_mstate_buf, &push_out_buf, &vbulge_buf, &thick_buf, &duals_buf]);
    let bg_push_hang = mk_bg("bg_ph", &bgl_ph, &[&push_unif_buf, &push_ctrl_buf, &duals_buf, &stand_buf, &vrest_buf, &hstatic_buf, &push_hstate_buf, &share_buf, &push_out_buf]);

    // Pull compute pipelines (res_solve + res_hang_state_only; NO res_reconstruct!).
    let (bgl_ls, pipe_pull_solve) = make_compute(
        "pull_solve",
        &pull_mod,
        "res_solve",
        &[ube(0, cs), sbe(1, cs, false), sbe(2, cs, true), sbe(3, cs, true), sbe(4, cs, true), sbe(5, cs, true), sbe(6, cs, false), sbe(7, cs, true), sbe(8, cs, true)],
    );
    let (bgl_lh, pipe_pull_hang) = make_compute(
        "pull_hang_state_only",
        &pull_mod,
        "res_hang_state_only",
        &[ube(0, cs), sbe(1, cs, true), sbe(2, cs, true), sbe(3, cs, true), sbe(4, cs, true), sbe(5, cs, true), sbe(6, cs, false), sbe(7, cs, true), sbe(8, cs, false)],
    );
    let bg_pull_solve = mk_bg("bg_ls", &bgl_ls, &[&pull_unif_buf, &pull_ctrl_buf, &duals_buf, &stand_buf, &vrest_buf, &mstatic_buf, &pull_mstate_buf, &tense_buf, &fctrl_buf]);
    let bg_pull_hang = mk_bg("bg_lh", &bgl_lh, &[&pull_unif_buf, &pull_ctrl_buf, &duals_buf, &stand_buf, &vrest_buf, &hstatic_buf, &pull_hstate_buf, &share_buf, &pull_hang_buf]);

    let inst_attrs = [
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 0, shader_location: 0 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 4, shader_location: 1 },
    ];
    let inst_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<InstanceData>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &inst_attrs,
    };
    let hang_attr = [wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Uint32,
        offset: 0,
        shader_location: 2,
    }];
    let hang_layout = wgpu::VertexBufferLayout {
        array_stride: 4,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &hang_attr,
    };

    let targets = [Some(wgpu::ColorTargetState {
        format: color_fmt,
        blend: None,
        write_mask: wgpu::ColorWrites::ALL,
    })];
    let depth_state = Some(wgpu::DepthStencilState {
        format: depth_fmt,
        depth_write_enabled: Some(true),
        depth_compare: Some(wgpu::CompareFunction::Less),
        stencil: Default::default(),
        bias: Default::default(),
    });

    // Push render pipeline (1 uniform + 1 read-only storage out_buf).
    let bgl_push_draw = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("push_draw_bgl"),
        entries: &[ube(0, vs), sbe(1, vs, true)],
    });
    let bg_push_draw = mk_bg("bg_push_draw", &bgl_push_draw, &[&push_draw_unif_buf, &push_out_buf]);
    let pl_push_draw = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("push_draw_pl"),
        bind_group_layouts: &[Some(&bgl_push_draw)],
        immediate_size: 0,
    });
    let pipe_push_draw = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("push_draw_pipe"),
        layout: Some(&pl_push_draw),
        vertex: wgpu::VertexState {
            module: &push_draw_mod,
            entry_point: Some("vs_push"),
            compilation_options: Default::default(),
            buffers: &[Some(inst_layout.clone())],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: depth_state.clone(),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &push_draw_mod,
            entry_point: Some("fs_lit"),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    });

    // Pull render pipeline (1 uniform + 8/8 read-only storage buffers in vertex stage).
    let bgl_pull_draw = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pull_draw_bgl"),
        entries: &[
            ube(0, vs),
            sbe(1, vs, true),
            sbe(2, vs, true),
            sbe(3, vs, true),
            sbe(4, vs, true),
            sbe(5, vs, true),
            sbe(6, vs, true),
            sbe(7, vs, true),
            sbe(8, vs, true),
        ],
    });
    let bg_pull_draw = mk_bg(
        "bg_pull_draw",
        &bgl_pull_draw,
        &[
            &pull_vs_unif_buf,
            &pull_ctrl_buf,
            &duals_buf,
            &vrest_buf,
            &vmodal_buf,
            &pull_mstate_buf,
            &vbulge_buf,
            &thick_buf,
            &pull_hang_buf,
        ],
    );
    let pl_pull_draw = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pull_draw_pl"),
        bind_group_layouts: &[Some(&bgl_pull_draw)],
        immediate_size: 0,
    });
    let pipe_pull_draw = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("pull_draw_pipe"),
        layout: Some(&pl_pull_draw),
        vertex: wgpu::VertexState {
            module: &pull_mod,
            entry_point: Some("vs_pull"),
            compilation_options: Default::default(),
            buffers: &[Some(inst_layout), Some(hang_layout)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: depth_state,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &pull_mod,
            entry_point: Some("fs_lit"),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    });

    // Write static uniforms.
    let res_unif = ResidentUniforms {
        n_people: N_PEOPLE as u32,
        n_verts: n_verts as u32,
        n_bones: n_bones as u32,
        n_strands: n_strands as u32,
        dt,
        inv_dt: 1.0 / dt,
        creep_back: 1.0 - (-dt / CREEP_TIME).exp(),
        arm_d_max,
        humerus_l: arms0[0].0,
        radius_l: arms0[0].1,
        humerus_r: arms0[1].0,
        radius_r: arms0[1].1,
    };
    let push_draw_unif = PushDrawUniforms {
        view_proj: vp_cols,
        n_verts: n_verts as u32,
        n_people: N_PEOPLE as u32,
        _p0: 0,
        _p1: 0,
    };
    let pull_vs_unif = PullUniforms {
        view_proj: vp_cols,
        n_people: N_PEOPLE as u32,
        n_verts: n_verts as u32,
        n_bones: n_bones as u32,
        n_strands: n_strands as u32,
        dt,
        inv_dt: 1.0 / dt,
        creep_back: res_unif.creep_back,
        arm_d_max,
        humerus_l: arms0[0].0,
        radius_l: arms0[0].1,
        humerus_r: arms0[1].0,
        radius_r: arms0[1].1,
        n_visible: N_VISIBLE as u32,
        _p0: 0,
        _p1: 0,
        _p2: 0,
    };
    queue.write_buffer(&push_unif_buf, 0, bytemuck::bytes_of(&res_unif));
    queue.write_buffer(&push_draw_unif_buf, 0, bytemuck::bytes_of(&push_draw_unif));
    queue.write_buffer(&pull_unif_buf, 0, bytemuck::bytes_of(&res_unif));
    queue.write_buffer(&pull_vs_unif_buf, 0, bytemuck::bytes_of(&pull_vs_unif));

    // Honest VRAM accounting from actual wgpu::Buffer::size() allocations.
    let shared_vram_bytes: u64 = fctrl_buf.size()
        + duals_buf.size()
        + stand_buf.size()
        + vrest_buf.size()
        + mstatic_buf.size()
        + vmodal_buf.size()
        + vbulge_buf.size()
        + thick_buf.size()
        + tense_buf.size()
        + hstatic_buf.size()
        + share_buf.size()
        + index_buf.size();
    let push_vram_bytes: u64 = shared_vram_bytes
        + push_unif_buf.size()
        + push_draw_unif_buf.size()
        + push_ctrl_buf.size()
        + push_mstate_buf.size()
        + push_hstate_buf.size()
        + push_out_buf.size()
        + push_inst_buf.size();
    let pull_vram_bytes: u64 = shared_vram_bytes
        + pull_unif_buf.size()
        + pull_vs_unif_buf.size()
        + pull_ctrl_buf.size()
        + pull_mstate_buf.size()
        + pull_hstate_buf.size()
        + pull_hang_buf.size()
        + pull_hang_mask_buf.size()
        + pull_inst_buf.size();
    let vram_saved_bytes: i64 = push_vram_bytes as i64 - pull_vram_bytes as i64;

    // Optional GPU timestamp query set (4 slots: [0,1] compute, [2,3] render).
    let ts_qs = has_ts.then(|| {
        device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("m1_ts"),
            ty: wgpu::QueryType::Timestamp,
            count: 4,
        })
    });
    let ts_res = has_ts.then(|| {
        make_buf("m1_ts_res", 32, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC)
    });
    let ts_rb = has_ts.then(|| {
        make_buf("m1_ts_rb", 32, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ)
    });
    let ts_period_ns = f64::from(queue.get_timestamp_period());

    let read_ts = || -> Option<(f32, f32)> {
        let (res, rb) = (ts_res.as_ref()?, ts_rb.as_ref()?);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("m1_ts_copy") });
        enc.copy_buffer_to_buffer(res, 0, rb, 0, 32);
        queue.submit([enc.finish()]);
        let slice = rb.slice(..32);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range().ok()?;
        let ts: &[u64] = bytemuck::cast_slice(&data);
        let c_ms = (ts[1].saturating_sub(ts[0]) as f64 * ts_period_ns * 1e-6) as f32;
        let d_ms = (ts[3].saturating_sub(ts[2]) as f64 * ts_period_ns * 1e-6) as f32;
        drop(data);
        rb.unmap();
        Some((c_ms, d_ms))
    };

    let upload_frame = |frame: usize| {
        if frame % 2 == 0 {
            queue.write_buffer(&fctrl_buf, 0, bytemuck::cast_slice(&fctrl_a));
            queue.write_buffer(&duals_buf, 0, bytemuck::cast_slice(&duals_a));
            queue.write_buffer(&thick_buf, 0, bytemuck::cast_slice(&thick_a));
            queue.write_buffer(&tense_buf, 0, bytemuck::cast_slice(&tense_a));
        } else {
            queue.write_buffer(&fctrl_buf, 0, bytemuck::cast_slice(&fctrl_b));
            queue.write_buffer(&duals_buf, 0, bytemuck::cast_slice(&duals_b));
            queue.write_buffer(&thick_buf, 0, bytemuck::cast_slice(&thick_b));
            queue.write_buffer(&tense_buf, 0, bytemuck::cast_slice(&tense_b));
        }
    };

    let count_lit_pixels = |label: &str| -> u64 {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        enc.copy_texture_to_buffer(
            color_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &px_readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(WIDTH * 4),
                    rows_per_image: Some(HEIGHT),
                },
            },
            wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
        );
        queue.submit([enc.finish()]);
        let slice = px_readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().expect("px rx").expect("px map");
        let data = slice.get_mapped_range().expect("px range");
        let mut lit = 0u64;
        for px in data.chunks_exact(4) {
            if px[0] > 4 || px[1] > 4 || px[2] > 4 {
                lit += 1;
            }
        }
        drop(data);
        px_readback.unmap();
        lit
    };

    let wg_v = (total_v as u32).div_ceil(256);
    let run_push_frame = |enc: &mut wgpu::CommandEncoder| {
        let c_ts = ts_qs.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("push_compute"),
                timestamp_writes: c_ts,
            });
            cpass.set_pipeline(&pipe_push_solve);
            cpass.set_bind_group(0, &bg_push_solve, &[]);
            cpass.dispatch_workgroups(N_PEOPLE as u32, 1, 1);

            cpass.set_pipeline(&pipe_push_recon);
            cpass.set_bind_group(0, &bg_push_recon, &[]);
            cpass.dispatch_workgroups(wg_v, 1, 1);

            cpass.set_pipeline(&pipe_push_hang);
            cpass.set_bind_group(0, &bg_push_hang, &[]);
            cpass.dispatch_workgroups((N_PEOPLE * 2) as u32, 1, 1);
        }
        let r_ts = ts_qs.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(2),
            end_of_pass_write_index: Some(3),
        });
        {
            let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("push_draw"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: r_ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&pipe_push_draw);
            rpass.set_bind_group(0, &bg_push_draw, &[]);
            rpass.set_vertex_buffer(0, push_inst_buf.slice(..));
            rpass.set_index_buffer(index_buf.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..n_indices, 0, 0..N_VISIBLE as u32);
        }
        if let (Some(qs), Some(res)) = (&ts_qs, &ts_res) {
            enc.resolve_query_set(qs, 0..4, res, 0);
        }
    };

    let run_pull_frame = |enc: &mut wgpu::CommandEncoder| {
        let c_ts = ts_qs.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pull_compute"),
                timestamp_writes: c_ts,
            });
            cpass.set_pipeline(&pipe_pull_solve);
            cpass.set_bind_group(0, &bg_pull_solve, &[]);
            cpass.dispatch_workgroups(N_PEOPLE as u32, 1, 1);

            cpass.set_pipeline(&pipe_pull_hang);
            cpass.set_bind_group(0, &bg_pull_hang, &[]);
            cpass.dispatch_workgroups((N_PEOPLE * 2) as u32, 1, 1);
        }
        let r_ts = ts_qs.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(2),
            end_of_pass_write_index: Some(3),
        });
        {
            let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pull_draw"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: r_ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&pipe_pull_draw);
            rpass.set_bind_group(0, &bg_pull_draw, &[]);
            rpass.set_vertex_buffer(0, pull_inst_buf.slice(..));
            rpass.set_index_buffer(index_buf.slice(..), wgpu::IndexFormat::Uint32);
            let tpl_byte_stride = (n_verts * 4) as u64;
            for (ti, range) in &pull_tpl_ranges {
                let start_b = (*ti as u64) * tpl_byte_stride;
                let end_b = start_b + tpl_byte_stride;
                rpass.set_vertex_buffer(1, pull_hang_mask_buf.slice(start_b..end_b));
                rpass.draw_indexed(0..n_indices, 0, range.clone());
            }
        }
        if let (Some(qs), Some(res)) = (&ts_qs, &ts_res) {
            enc.resolve_query_set(qs, 0..4, res, 0);
        }
    };

    // Warmup + lit pixel sanity check for Push.
    for f in 0..WARMUP {
        upload_frame(f);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("push_warmup") });
        run_push_frame(&mut enc);
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
    let push_lit_px = count_lit_pixels("push_px_check");

    let mut push_c_ts = Vec::with_capacity(FRAMES);
    let mut push_d_ts = Vec::with_capacity(FRAMES);
    let mut push_t_ts = Vec::with_capacity(FRAMES);
    let mut push_wall = Vec::with_capacity(FRAMES);
    for f in 0..FRAMES {
        upload_frame(WARMUP + f);
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("push_frame") });
        run_push_frame(&mut enc);
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        push_wall.push(t0.elapsed().as_secs_f32() * 1000.0);
        if let Some((c_ms, d_ms)) = read_ts() {
            if c_ms.is_finite() {
                push_c_ts.push(c_ms);
            }
            if d_ms.is_finite() && d_ms > 0.0 {
                push_d_ts.push(d_ms);
            }
            if c_ms.is_finite() && d_ms.is_finite() && d_ms > 0.0 {
                push_t_ts.push(c_ms + d_ms);
            }
        }
    }

    // Warmup + lit pixel sanity check for Pull.
    for f in 0..WARMUP {
        upload_frame(f);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pull_warmup") });
        run_pull_frame(&mut enc);
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
    let pull_lit_px = count_lit_pixels("pull_px_check");

    let mut pull_c_ts = Vec::with_capacity(FRAMES);
    let mut pull_d_ts = Vec::with_capacity(FRAMES);
    let mut pull_t_ts = Vec::with_capacity(FRAMES);
    let mut pull_wall = Vec::with_capacity(FRAMES);
    for f in 0..FRAMES {
        upload_frame(WARMUP + f);
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pull_frame") });
        run_pull_frame(&mut enc);
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        pull_wall.push(t0.elapsed().as_secs_f32() * 1000.0);
        if let Some((c_ms, d_ms)) = read_ts() {
            if c_ms.is_finite() {
                pull_c_ts.push(c_ms);
            }
            if d_ms.is_finite() && d_ms > 0.0 {
                pull_d_ts.push(d_ms);
            }
            if c_ms.is_finite() && d_ms.is_finite() && d_ms > 0.0 {
                pull_t_ts.push(c_ms + d_ms);
            }
        }
    }

    let pct = |v: &mut Vec<f32>, q: f32| -> Option<f32> {
        if v.is_empty() {
            return None;
        }
        v.sort_by(f32::total_cmp);
        let idx = ((v.len() - 1) as f32 * q).round() as usize;
        let x = v[idx.min(v.len() - 1)];
        x.is_finite().then_some(x)
    };
    let fmt_opt = |x: Option<f32>, dp: usize| -> String {
        match x {
            Some(v) if v.is_finite() => format!("{v:.dp$}"),
            _ => "null".to_string(),
        }
    };

    let push_c_p50 = pct(&mut push_c_ts, 0.5);
    let push_c_p99 = pct(&mut push_c_ts, 0.99);
    let push_d_p50 = pct(&mut push_d_ts, 0.5);
    let push_d_p99 = pct(&mut push_d_ts, 0.99);
    let push_t_p50 = pct(&mut push_t_ts, 0.5);
    let push_t_p99 = pct(&mut push_t_ts, 0.99);
    let push_w_p50 = pct(&mut push_wall, 0.5);
    let push_w_p99 = pct(&mut push_wall, 0.99);

    let pull_c_p50 = pct(&mut pull_c_ts, 0.5);
    let pull_c_p99 = pct(&mut pull_c_ts, 0.99);
    let pull_d_p50 = pct(&mut pull_d_ts, 0.5);
    let pull_d_p99 = pct(&mut pull_d_ts, 0.99);
    let pull_t_p50 = pct(&mut pull_t_ts, 0.5);
    let pull_t_p99 = pct(&mut pull_t_ts, 0.99);
    let pull_w_p50 = pct(&mut pull_wall, 0.5);
    let pull_w_p99 = pct(&mut pull_wall, 0.99);

    let (timing_source, push_eff, pull_eff) = if push_t_p50.is_some() && pull_t_p50.is_some() {
        ("timestamp", push_t_p50, pull_t_p50)
    } else {
        ("wall_fallback", push_w_p50, pull_w_p50)
    };
    let (speedup_x, gpu_drop_pct) = match (push_eff, pull_eff) {
        (Some(pt), Some(lt)) if pt.is_finite() && lt.is_finite() && pt > 0.0 && lt > 0.0 => {
            (Some(pt / lt), Some(((pt - lt) / pt) * 100.0))
        }
        _ => (None, None),
    };
    const MIN_VRAM_SAVE_BYTES: i64 = 25 * 1024 * 1024;
    let no_regression = gpu_drop_pct.is_some_and(|d| d >= -2.0);
    let gpu_go = gpu_drop_pct.is_some_and(|d| d >= 35.0);
    let vram_go = vram_saved_bytes >= MIN_VRAM_SAVE_BYTES && no_regression;
    let verdict = if gpu_go || vram_go { "GO" } else { "NO-GO" };

    let mut esc_adapter = String::with_capacity(adapter_name.len());
    for ch in adapter_name.chars() {
        match ch {
            '\\' => esc_adapter.push_str("\\\\"),
            '"' => esc_adapter.push_str("\\\""),
            '\n' => esc_adapter.push_str("\\n"),
            '\r' => esc_adapter.push_str("\\r"),
            '\t' => esc_adapter.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(esc_adapter, "\\u{:04x}", c as u32);
            }
            c => esc_adapter.push(c),
        }
    }

    if emit_json {
        println!(
            "{{\n\
  \"benchmark\": \"moonshot_m1_pull_bench\",\n\
  \"adapter\": \"{esc_adapter}\",\n\
  \"resolution\": \"{WIDTH}x{HEIGHT}\",\n\
  \"n_people\": {N_PEOPLE},\n\
  \"n_templates\": {N_TEMPLATES},\n\
  \"n_visible\": {N_VISIBLE},\n\
  \"n_verts_per_person\": {n_verts},\n\
  \"total_verts\": {total_v},\n\
  \"n_indices_per_person\": {n_indices},\n\
  \"n_bones\": {n_bones},\n\
  \"n_strands\": {n_strands},\n\
  \"warmup_frames\": {WARMUP},\n\
  \"timed_frames\": {FRAMES},\n\
  \"has_timestamp_query\": {has_ts},\n\
  \"timing_source\": \"{timing_source}\",\n\
  \"push_lit_pixels\": {push_lit_px},\n\
  \"pull_lit_pixels\": {pull_lit_px},\n\
  \"push_compute_ts_ms\": {},\n\
  \"push_compute_ts_p99_ms\": {},\n\
  \"push_draw_ts_ms\": {},\n\
  \"push_draw_ts_p99_ms\": {},\n\
  \"push_total_ts_ms\": {},\n\
  \"push_total_ts_p99_ms\": {},\n\
  \"push_wall_p50_ms\": {},\n\
  \"push_wall_p99_ms\": {},\n\
  \"push_vram_bytes\": {push_vram_bytes},\n\
  \"pull_compute_ts_ms\": {},\n\
  \"pull_compute_ts_p99_ms\": {},\n\
  \"pull_draw_ts_ms\": {},\n\
  \"pull_draw_ts_p99_ms\": {},\n\
  \"pull_total_ts_ms\": {},\n\
  \"pull_total_ts_p99_ms\": {},\n\
  \"pull_wall_p50_ms\": {},\n\
  \"pull_wall_p99_ms\": {},\n\
  \"pull_vram_bytes\": {pull_vram_bytes},\n\
  \"vram_saved_bytes\": {vram_saved_bytes},\n\
  \"speedup_x\": {},\n\
  \"gpu_drop_pct\": {},\n\
  \"verdict\": \"{verdict}\"\n\
}}",
            fmt_opt(push_c_p50, 3),
            fmt_opt(push_c_p99, 3),
            fmt_opt(push_d_p50, 3),
            fmt_opt(push_d_p99, 3),
            fmt_opt(push_t_p50, 3),
            fmt_opt(push_t_p99, 3),
            fmt_opt(push_w_p50, 3),
            fmt_opt(push_w_p99, 3),
            fmt_opt(pull_c_p50, 3),
            fmt_opt(pull_c_p99, 3),
            fmt_opt(pull_d_p50, 3),
            fmt_opt(pull_d_p99, 3),
            fmt_opt(pull_t_p50, 3),
            fmt_opt(pull_t_p99, 3),
            fmt_opt(pull_w_p50, 3),
            fmt_opt(pull_w_p99, 3),
            fmt_opt(speedup_x, 3),
            fmt_opt(gpu_drop_pct, 2),
        );
    } else {
        println!(
            "moonshot_m1_pull_bench | {adapter_name} | {WIDTH}x{HEIGHT} | {N_PEOPLE} ppl ({N_VISIBLE} vis, {total_v} verts, {N_TEMPLATES} tpl)\n\
             Push: compute_ts={} ms (p99 {}) | draw_ts={} ms (p99 {}) | total_ts={} ms (p99 {}) | wall={} ms | vram={:.2} MB | lit_px={push_lit_px}\n\
             Pull: compute_ts={} ms (p99 {}) | draw_ts={} ms (p99 {}) | total_ts={} ms (p99 {}) | wall={} ms | vram={:.2} MB | lit_px={pull_lit_px}\n\
             Delta ({timing_source}): speedup={}x | gpu_drop={}% | vram_saved={:.2} MB | verdict={verdict}",
            fmt_opt(push_c_p50, 3),
            fmt_opt(push_c_p99, 3),
            fmt_opt(push_d_p50, 3),
            fmt_opt(push_d_p99, 3),
            fmt_opt(push_t_p50, 3),
            fmt_opt(push_t_p99, 3),
            fmt_opt(push_w_p50, 3),
            push_vram_bytes as f64 / (1024.0 * 1024.0),
            fmt_opt(pull_c_p50, 3),
            fmt_opt(pull_c_p99, 3),
            fmt_opt(pull_d_p50, 3),
            fmt_opt(pull_d_p99, 3),
            fmt_opt(pull_t_p50, 3),
            fmt_opt(pull_t_p99, 3),
            fmt_opt(pull_w_p50, 3),
            pull_vram_bytes as f64 / (1024.0 * 1024.0),
            fmt_opt(speedup_x, 3),
            fmt_opt(gpu_drop_pct, 2),
            vram_saved_bytes as f64 / (1024.0 * 1024.0),
        );
    }
}
