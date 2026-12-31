// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-CPU-skinning, GPU-resident batched `Flesh` solver (`wgpu`).
//!
//! Replaces the per-frame `29.5 MB` CPU-skinned `skin_buf` upload and `29.5 MB`
//! readback in [`crate::ModalJiggleBatchGpu`] with:
//! - Immutable template-shared `VertRest` (`32 B/v`: rest pos, 4 bones, 4 weights,
//!   packed `ArmRaise` `moves`/`lowers` deltas scaled to the exact batch `arm_d_max`).
//! - Compact per-frame `DualBone16` upload (`16 B/bone`, `0.355 MB` for `100` people ×
//!   `222` bones — **`2.0×` smaller** than `32 B` `DualBone` and **`86×` smaller** than `skin + mats`!).
//! - Native M4 GPU Sleep/LOD (`Hero240Hz` / `Mid60HzNoHang` / `SleepSkip`) with `0` sub-ticks
//!   on sleeping frames while continuing to skin sleepers onto moving bones.
//! - Optional zero-CPU-muscle binding hook ([`ResidentFleshBatchGpu::attach_gpu_muscle_buffers`]).
//! - Zero-readback `output_buffer()` ready to bind directly in rendering or GPU cloth.
//!
//! Strictly within `wgpu::Limits::default()` (`<= 8` storage buffers per stage).

use crate::body_layers::SoftTissueProfile;
use crate::dual_pack::{DualBone16, pack_dual16_rel_slice};
use crate::flesh::Flesh;
use crate::flesh_lod::{FleshLodPlan, LodTier};
use crate::jiggle::{CREEP_TIME, Jiggle, JiggleControls, SLACK_SOFT, TICK};
use crate::jiggle_modal::{MODAL_COUNT, ModalJiggle};
use crate::jiggle_modal_gpu::{
    HangState, HangStatic, ModeState, ModeStatic, PersonTensionMap, ShareEntry, VertBulge,
    VertModal, create_headless_device, make_buf, make_buf_init, make_pipe, pack_bones, pack_f16x2,
    pack_hang_len_scales, pack_mode_damp_hang, pack_mode_share_w0, pack_unorm16x2, pack_vert_bulge,
    sbe, ube,
};
use crate::muscles::{MuscleState, VoluntaryFlex};
use crate::muscles_gpu::{PERSON_READ_CTRL_BYTES, PERSON_READ_CTRL_VEC4S};
use crate::person::Person;
use crate::soft_tissue_gpu::vertex_soft_tissue_scales;
use bytemuck::{Pod, Zeroable};
use foreplay_anatomy::pose::Affine;
use foreplay_skin::BodyMotion;

const WGSL_SRC: &str = include_str!("../shaders/flesh_resident.wgsl");
/// `vec4<f32>` stride of `muscles_gpu::PersonReadCtrl`, derived from `PERSON_READ_CTRL_BYTES`.
const PCTRL_STRIDE_VEC4: u32 = PERSON_READ_CTRL_VEC4S as u32;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct PackAffineUniforms {
    n_people: u32,
    n_bones: u32,
    pctrl_stride_vec4: u32,
    apply_place: u32,
}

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
struct ResPersonCtrl {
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
    root_tx: f32,
    root_ty: f32,
    root_tz: f32,
    dt_accum: f32,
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
    ctrl_flags: u32,
    arm_l_p: u32,
    arm_r_p: u32,
    root_tx: f32,
    root_ty: f32,
    root_tz: f32,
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

const _: () = assert!(size_of::<PackAffineUniforms>() == 16);
const _: () = assert!(size_of::<ResidentUniforms>() == 48);
const _: () = assert!(size_of::<ResPersonCtrl>() == 64);
const _: () = assert!(size_of::<ResFrameCtrl>() == 48);
const _: () = assert!(size_of::<DualBone16>() == 16);
const _: () = assert!(size_of::<VertRest>() == 32);
const _: () = assert!(PERSON_READ_CTRL_BYTES % 16 == 0);
const _: () = assert!(PCTRL_STRIDE_VEC4 as usize * 16 == PERSON_READ_CTRL_BYTES);

const HERO_PLAN: FleshLodPlan = FleshLodPlan {
    tier: LodTier::Hero240Hz,
    tick_hz: 240.0,
    run_hang: true,
    step_this_frame: true,
};

#[inline]
fn root_translation(mats: &[Affine]) -> [f32; 3] {
    if let Some(m) = mats.first() {
        let t = [m[0][3], m[1][3], m[2][3]];
        if t.iter().all(|v| v.is_finite()) {
            return t;
        }
    }
    [0.0; 3]
}

#[inline]
fn pack_ctrl_flags(reset_req: u32, plan: FleshLodPlan) -> u32 {
    let tier_bits: u32 = match plan.tier {
        LodTier::Hero240Hz => 0,
        LodTier::Mid60HzNoHang => 1,
        LodTier::SleepSkip => 2,
    };
    (reset_req & 1)
        | (tier_bits << 1)
        | (u32::from(plan.run_hang) << 3)
        | (u32::from(plan.step_this_frame) << 4)
}

fn make_bind_group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    bufs: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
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
}

fn pack_snorm10x3_side(d: [f32; 3], scale: f32, side: u32) -> u32 {
    let q = |v: f32| -> u32 {
        let s = ((v / scale).clamp(-1.0, 1.0) * 511.0).round() as i32;
        (s.clamp(-511, 511) as u32) & 0x3ff
    };
    q(d[0]) | (q(d[1]) << 10) | (q(d[2]) << 20) | ((side & 0x3) << 30)
}

/// Per-person bone-only inputs for [`ResidentFleshBatchGpu::step_mats`] (zero CPU skinning!).
pub struct ResidentFrame<'a> {
    /// World-space bone affines (`len == n_bones`).
    pub mats: &'a [Affine],
    /// Optional muscle states (`len == n_strands` when created with `new_flesh`).
    pub states: Option<&'a [MuscleState]>,
    pub motion: BodyMotion,
    pub controls: JiggleControls,
}

/// Zero-CPU-skinning, GPU-resident batched `Flesh` solver.
pub struct ResidentFleshBatchGpu {
    n_people: u32,
    n_templates: u32,
    n_verts: u32,
    n_bones: u32,
    n_strands: u32,
    arm_d_max: f32,
    tpl_arms: Vec<[(u32, u32, u32, f32, f32); 2]>,
    template_ids: Vec<u32>,
    adapter_name: String,

    uniform_buf: wgpu::Buffer,
    pack_uniform_buf: wgpu::Buffer,
    ctrl_buf: wgpu::Buffer,
    fctrl_buf: wgpu::Buffer,
    duals_buf: wgpu::Buffer,
    stand_buf: wgpu::Buffer,
    vrest_buf: wgpu::Buffer,
    mstatic_buf: wgpu::Buffer,
    mstate_buf: wgpu::Buffer,
    vmodal_buf: wgpu::Buffer,
    vbulge_buf: wgpu::Buffer,
    thick_buf: wgpu::Buffer,
    tense_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    pending_reset: Vec<u32>,
    gpu_muscles_attached: bool,

    ts_query_set: Option<wgpu::QuerySet>,
    ts_resolve_buf: Option<wgpu::Buffer>,
    ts_readback_buf: Option<wgpu::Buffer>,

    fctrl_stage: Vec<ResFrameCtrl>,
    duals_stage: Vec<DualBone16>,
    thick_stage: Vec<f32>,
    tense_stage: Vec<f32>,
    tension_maps: Vec<PersonTensionMap>,

    bgl_pack_affines: wgpu::BindGroupLayout,
    bgl_solve: wgpu::BindGroupLayout,
    bgl_recon: wgpu::BindGroupLayout,
    pipe_pack_affines: wgpu::ComputePipeline,
    pipe_solve: wgpu::ComputePipeline,
    pipe_recon: wgpu::ComputePipeline,
    pipe_hang: wgpu::ComputePipeline,
    bg_pack_affines: Option<wgpu::BindGroup>,
    bg_solve: wgpu::BindGroup,
    bg_recon: wgpu::BindGroup,
    bg_hang: wgpu::BindGroup,
}

impl ResidentFleshBatchGpu {
    /// Creates a headless GPU device and builds a resident fused-`Flesh` batch.
    ///
    /// # Errors
    /// Fails if no compatible GPU adapter exists or validation fails.
    pub fn new_headless(
        templates: &[&Person],
        template_ids: &[u32],
        modals: &[&ModalJiggle],
        fleshes: Option<&[&Flesh]>,
    ) -> Result<(wgpu::Device, wgpu::Queue, Self), String> {
        let (device, queue, adapter_name) = create_headless_device("foreplay-people-resident-flesh-gpu")?;
        let mut batch = Self::new(&device, &queue, templates, template_ids, modals, fleshes)?;
        batch.adapter_name = adapter_name;
        Ok((device, queue, batch))
    }

    /// Initializes the GPU-resident solver with template-shared `VertRest` (`32 B/v`).
    ///
    /// # Errors
    /// Fails if slices are empty/mismatched, bone/strand indices overflow `u8`,
    /// or `arm_raise` bone indices differ across templates.
    pub fn new(
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        templates: &[&Person],
        template_ids: &[u32],
        modals: &[&ModalJiggle],
        fleshes: Option<&[&Flesh]>,
    ) -> Result<Self, String> {
        let first_tpl = *templates.first().ok_or("templates slice must not be empty")?;
        let n_templates = u32::try_from(templates.len()).map_err(|_| "too many templates")?;
        let n_people = u32::try_from(modals.len()).map_err(|_| "too many people")?;
        if template_ids.len() != modals.len() {
            return Err(format!("template_ids/modals length mismatch: {} vs {}", template_ids.len(), modals.len()));
        }
        if let Some(fs) = fleshes
            && fs.len() != modals.len()
        {
            return Err(format!("fleshes/modals length mismatch: {} vs {}", fs.len(), modals.len()));
        }
        let n_verts = u32::try_from(first_tpl.body.rest_positions.len()).map_err(|_| "too many vertices")?;
        let n_bones = u32::try_from(first_tpl.anatomy.bones().len()).map_err(|_| "too many bones")?;
        if n_people == 0 || n_verts == 0 || n_bones == 0 {
            return Err("resident flesh requires non-zero people, vertices, and bones".into());
        }
        if n_bones > 255 {
            return Err(format!("packed bone indices require n_bones <= 255, got {n_bones}"));
        }
        if n_templates > (1 << 24) {
            return Err(format!("packed flags_tpl requires n_templates <= 16777216, got {n_templates}"));
        }
        let tpl_arms: Vec<[(u32, u32, u32, f32, f32); 2]> = templates
            .iter()
            .map(|tpl| {
                std::array::from_fn(|s| {
                    let a = &tpl.body.arm_raise[s];
                    (a.humerus, a.radius, a.chest, a.side, a.from)
                })
            })
            .collect();
        let arms = tpl_arms[0];
        for (ti, tpl) in templates.iter().enumerate() {
            if tpl.body.rest_positions.len() != n_verts as usize || tpl.anatomy.bones().len() != n_bones as usize {
                return Err(format!("template {ti} vert/bone count mismatch"));
            }
            for s in 0..2 {
                let a = &tpl.body.arm_raise[s];
                if (a.humerus, a.radius) != (arms[s].0, arms[s].1) {
                    return Err(format!("template {ti} arm_raise[{s}] bone mismatch"));
                }
            }
            for (vi, bs) in tpl.body.bones.iter().enumerate() {
                if bs.iter().any(|&b| b >= n_bones) {
                    return Err(format!("template {ti} vert {vi} bone index out of bounds"));
                }
            }
        }
        let n_strands = if let Some(fs) = fleshes {
            let ns = u32::try_from(fs[0].muscles.rig.strands.len()).map_err(|_| "too many strands")?;
            if ns == 0 || ns > 255 {
                return Err(format!("packed strand indices require 1 <= n_strands <= 255, got {ns}"));
            }
            for (pi, f) in fs.iter().enumerate() {
                if f.share().len() != n_verts as usize || f.muscles.rig.skin_columns().len() != n_verts as usize {
                    return Err(format!("flesh {pi} vertex count mismatch"));
                }
                if f.muscles.rig.strands.len() != ns as usize {
                    return Err(format!("flesh {pi} strand count mismatch"));
                }
                for (vi, col) in f.muscles.rig.skin_columns().iter().enumerate() {
                    if col.iter().any(|&(s, _)| u32::from(s) >= ns) {
                        return Err(format!("flesh {pi} vert {vi} strand index out of bounds"));
                    }
                }
                for (vi, ride) in f.muscles.rig.rig.skin_rides.iter().enumerate() {
                    if ride.iter().any(|&(b, _)| u32::from(b) >= n_bones) {
                        return Err(format!("flesh {pi} vert {vi} ride bone index out of bounds"));
                    }
                }
            }
            ns
        } else {
            0
        };
        for (pi, (&tid, mj)) in template_ids.iter().zip(modals).enumerate() {
            if tid >= n_templates {
                return Err(format!("person {pi} template_id {tid} >= n_templates {n_templates}"));
            }
            if mj.fat.len() != n_verts as usize || mj.stand.len() != n_bones as usize {
                return Err(format!("person {pi} modal vert/bone count mismatch"));
            }
            if mj.hangs.len() != 2 {
                return Err(format!("person {pi} expected 2 hangs, got {}", mj.hangs.len()));
            }
            for (vi, b) in mj.binds.iter().enumerate() {
                if usize::from(b.m0) >= MODAL_COUNT || usize::from(b.m1) >= MODAL_COUNT {
                    return Err(format!("person {pi} vert {vi} mode index out of bounds"));
                }
            }
            for (hi, h) in mj.hangs.iter().enumerate() {
                for &(vert, _) in &h.share {
                    if vert >= n_verts {
                        return Err(format!("person {pi} hang {hi} share vert {vert} >= {n_verts}"));
                    }
                }
            }
        }

        // Compute tightest exact arm_d_max across all templates for maximum snorm10 precision.
        let mut arm_d_max = 1e-4f32;
        for tpl in templates {
            for arm in &tpl.body.arm_raise {
                for &(_, d) in arm.moves.iter().chain(&arm.lowers) {
                    arm_d_max = arm_d_max.max(d[0].abs()).max(d[1].abs()).max(d[2].abs());
                }
            }
        }

        // Build template-shared VertRest buffer (uploaded ONCE, stays hot in L2 cache for crowds).
        let mut vrest = Vec::with_capacity(n_templates as usize * n_verts as usize);
        let mut move_slot = vec![0u32; n_verts as usize];
        let mut lower_slot = vec![0u32; n_verts as usize];
        for (ti, tpl) in templates.iter().enumerate() {
            move_slot.fill(0);
            lower_slot.fill(0);
            for side in 0..2usize {
                let tag = (side + 1) as u32;
                for &(vi, d) in &tpl.body.arm_raise[side].moves {
                    let idx = vi as usize;
                    if idx >= n_verts as usize {
                        return Err(format!("template {ti} arm_raise[{side}].moves vert {vi} out of bounds"));
                    }
                    if move_slot[idx] != 0 {
                        return Err(format!("template {ti} vert {vi} appears in both arm_raise moves"));
                    }
                    move_slot[idx] = pack_snorm10x3_side(d, arm_d_max, tag);
                }
                for &(vi, d) in &tpl.body.arm_raise[side].lowers {
                    let idx = vi as usize;
                    if idx >= n_verts as usize {
                        return Err(format!("template {ti} arm_raise[{side}].lowers vert {vi} out of bounds"));
                    }
                    if lower_slot[idx] != 0 {
                        return Err(format!("template {ti} vert {vi} appears in both arm_raise lowers"));
                    }
                    lower_slot[idx] = pack_snorm10x3_side(d, arm_d_max, tag);
                }
            }
            let rest = tpl.rest_skin();
            for vi in 0..n_verts as usize {
                let bs = tpl.body.bones[vi];
                let ws = tpl.body.weights[vi];
                vrest.push(VertRest {
                    pos: rest[vi],
                    bones_u8: pack_bones([bs[0] as u16, bs[1] as u16, bs[2] as u16, bs[3] as u16]),
                    w01: pack_unorm16x2(ws[0], ws[1]),
                    w23: pack_unorm16x2(ws[2], ws[3]),
                    arm_move: move_slot[vi],
                    arm_lower: lower_slot[vi],
                });
            }
        }

        let total_v = u64::from(n_people) * u64::from(n_verts);
        let total_b = u64::from(n_people) * u64::from(n_bones);
        let total_m = u64::from(n_people) * MODAL_COUNT as u64;
        let total_s = u64::from(n_people) * u64::from(n_strands);

        let mut ctrl_stage = Vec::with_capacity(n_people as usize);
        let mut mstatic = Vec::with_capacity(total_m as usize);
        let mut mstate = Vec::with_capacity(total_m as usize);
        let mut vmodal = Vec::with_capacity(total_v as usize);
        let mut vbulge = if n_strands > 0 { Vec::with_capacity(total_v as usize) } else { vec![VertBulge::default()] };
        let mut stand = Vec::with_capacity(total_b as usize);
        let mut hstatic = Vec::with_capacity(n_people as usize * 2);
        let mut hstate = Vec::with_capacity(n_people as usize * 2);
        let mut shares = Vec::new();
        let mut tension_maps = if n_strands > 0 { Vec::with_capacity(n_people as usize) } else { Vec::new() };
        let mut thick_stage = if n_strands > 0 { vec![0.0f32; total_s as usize] } else { vec![0.0f32; 4] };
        let mut tense_stage = if n_strands > 0 { vec![0.0f32; total_m as usize] } else { vec![0.0f32; 4] };

        for (pi, mj) in modals.iter().enumerate() {
            let flesh = fleshes.map(|fs| fs[pi]);
            let slack_ctrl = mj.controls.slack.clamp(0.0, 2.0);
            let firm = mj.controls.firmness.max(0.05);
            ctrl_stage.push(ResPersonCtrl {
                amount: mj.controls.amount,
                firmness: mj.controls.firmness,
                air: 0.0,
                slack_ctrl,
                even: 1.0 - (-TICK / mj.controls.even.max(1e-6)).exp(),
                hang_firm: (firm * firm) / (1.0 + 0.5 * SLACK_SOFT * slack_ctrl),
                left: mj.left,
                started: u32::from(mj.started),
                reset_req: 0,
                flags_tpl: (template_ids[pi] << 8) | (1 << 4) | (1 << 5),
                arm_l_p: 0,
                arm_r_p: 0,
                root_tx: 0.0,
                root_ty: 0.0,
                root_tz: 0.0,
                dt_accum: 0.0,
            });
            for md in &mj.modes {
                let ai = md.anchor as usize;
                let (bs, ws) = mj.rides[ai];
                let n = mj.normals[ai];
                let eff_support = if md.freq_scale == 1.0 {
                    md.support
                } else {
                    let fs = if md.freq_scale.is_finite() {
                        md.freq_scale.clamp(0.45, 2.2)
                    } else {
                        1.0
                    };
                    ((1.0 + md.support) * fs * fs - 1.0).max(-0.9)
                };
                mstatic.push(ModeStatic {
                    anchor: md.anchor,
                    active: u32::from(md.active),
                    bones_u8: pack_bones(bs),
                    _pad: 0,
                    w01: pack_unorm16x2(ws[0], ws[1]),
                    w23: pack_unorm16x2(ws[2], ws[3]),
                    params_p: [pack_f16x2(md.fat, md.muscle), pack_f16x2(md.loose, eff_support)],
                    norm_tense_p: [pack_f16x2(n.x, n.y), pack_f16x2(n.z, 0.0)],
                    damp_hang: pack_mode_damp_hang(md.damp_scale, md.hang_scale),
                });
                mstate.push(ModeState {
                    off: [md.off.x, md.off.y, md.off.z, 0.0],
                    vel: [md.vel.x, md.vel.y, md.vel.z, 0.0],
                    pace: [md.pace.x, md.pace.y, md.pace.z, 0.0],
                    creep: [md.creep.x, md.creep.y, md.creep.z, 0.0],
                    last: [md.last.x, md.last.y, md.last.z, 0.0],
                    speed: [md.speed.x, md.speed.y, md.speed.z, 0.0],
                    disp: [0.0; 4],
                    out_n: [0.0, 1.0, 0.0, 0.0],
                });
            }
            let f_share = flesh.map(Flesh::share);
            for i in 0..n_verts as usize {
                let b = mj.binds[i];
                let sv = f_share.map_or(1.0, |s| s[i]);
                vmodal.push(VertModal {
                    mode_pack: pack_mode_share_w0(b.m0, b.m1, sv, b.w0),
                    amp_breath: pack_f16x2(b.amp, mj.breath[i]),
                });
            }
            if let Some(f) = flesh {
                let cols = f.muscles.rig.skin_columns();
                let rest_n = f.muscles.rig.rest_skin_normals(n_bones as usize);
                let rides = &f.muscles.rig.rig.skin_rides;
                for i in 0..n_verts as usize {
                    vbulge.push(pack_vert_bulge(&cols[i], rest_n[i], &rides[i]));
                }
                let tmap = PersonTensionMap::from_flesh_and_modal(mj, f);
                let states = f.muscles.states();
                if states.len() == n_strands as usize {
                    let s_base = pi * n_strands as usize;
                    for (si, st) in states.iter().enumerate() {
                        thick_stage[s_base + si] = st.thickness - 1.0;
                    }
                    let m_base = pi * MODAL_COUNT;
                    for (mi, entries) in tmap.modes.iter().enumerate() {
                        tense_stage[m_base + mi] = entries.iter().map(|&(si, c)| c * states[si as usize].effort).sum();
                    }
                }
                tension_maps.push(tmap);
            }
            for s in &mj.stand {
                stand.push([s.x, s.y, s.z, 0.0]);
            }
            for (hi, h) in mj.hangs.iter().enumerate() {
                let share_start = shares.len() as u32;
                for &(vert, weight) in &h.share {
                    let vi = vert as usize;
                    let (bs, ws) = mj.rides[vi];
                    let n = mj.normals[vi];
                    let sv = f_share.map_or(1.0, |s| s[vi]);
                    shares.push(ShareEntry {
                        vert,
                        weight,
                        bones_u8: pack_bones(bs),
                        support_share_p: pack_f16x2(mj.support[vi], sv),
                        w01: pack_unorm16x2(ws[0], ws[1]),
                        w23: pack_unorm16x2(ws[2], ws[3]),
                        norm_breath_p: [pack_f16x2(n.x, n.y), pack_f16x2(n.z, mj.breath[vi])],
                    });
                }
                let share_len = u16::try_from(h.share.len()).map_err(|_| {
                    format!(
                        "person {pi} hang {hi} share_len {} exceeds packed u16 limit {}",
                        h.share.len(),
                        u16::MAX
                    )
                })?;
                let h_fs = if mj.hang_freq_scale[hi].is_finite() {
                    mj.hang_freq_scale[hi].clamp(0.45, 2.2)
                } else {
                    1.0
                };
                hstatic.push(HangStatic {
                    share_start,
                    share_len: pack_hang_len_scales(
                        share_len,
                        mj.hang_damp_scale[hi],
                        mj.hang_sag_scale[hi],
                    ),
                    depth: h.depth,
                    stiffness: h.stiffness() * h_fs * h_fs,
                });
                hstate.push(HangState {
                    off: [h.off.x, h.off.y, h.off.z, 0.0],
                    vel: [h.vel.x, h.vel.y, h.vel.z, 0.0],
                    trail: [h.trail.x, h.trail.y, h.trail.z, 0.0],
                    trail_vel: [h.trail_vel.x, h.trail_vel.y, h.trail_vel.z, 0.0],
                    pace: [mj.hang_pace[hi].x, mj.hang_pace[hi].y, mj.hang_pace[hi].z, 0.0],
                    last: [mj.hang_last[hi].x, mj.hang_last[hi].y, mj.hang_last[hi].z, 0.0],
                    speed: [mj.hang_speed[hi].x, mj.hang_speed[hi].y, mj.hang_speed[hi].z, 0.0],
                    prev_left: mj.left,
                    ..HangState::default()
                });
            }
        }
        if shares.is_empty() {
            shares.push(ShareEntry::default());
        }

        let ro = wgpu::BufferUsages::STORAGE;
        let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let unif = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;

        let uniform_buf = make_buf(device, "rf_uniforms", size_of::<ResidentUniforms>() as u64, unif);
        let pack_uniform_buf = make_buf_init(
            device,
            "rf_pack_uniforms",
            unif,
            &[PackAffineUniforms {
                n_people,
                n_bones,
                pctrl_stride_vec4: PCTRL_STRIDE_VEC4,
                apply_place: 1,
            }],
        );
        let ctrl_buf = make_buf_init(device, "rf_ctrl", rw, &ctrl_stage);
        let fctrl_buf = make_buf(device, "rf_fctrl", u64::from(n_people) * size_of::<ResFrameCtrl>() as u64, ro | wgpu::BufferUsages::COPY_DST);
        let duals_buf = make_buf(device, "rf_duals", total_b * size_of::<DualBone16>() as u64, ro | wgpu::BufferUsages::COPY_DST);
        let stand_buf = make_buf_init(device, "rf_stand", ro, &stand);
        let vrest_buf = make_buf_init(device, "rf_vrest", ro, &vrest);
        let mstatic_buf = make_buf_init(device, "rf_mstatic", ro, &mstatic);
        let mstate_buf = make_buf_init(device, "rf_mstate", rw, &mstate);
        let vmodal_buf = make_buf_init(device, "rf_vmodal", ro, &vmodal);
        let vbulge_buf = make_buf_init(device, "rf_vbulge", ro, &vbulge);
        let thick_buf = make_buf_init(device, "rf_thick", ro, &thick_stage);
        let tense_buf = make_buf_init(device, "rf_tense", ro, &tense_stage);
        let hstatic_buf = make_buf_init(device, "rf_hstatic", ro, &hstatic);
        let hstate_buf = make_buf_init(device, "rf_hstate", rw, &hstate);
        let share_buf = make_buf_init(device, "rf_share", ro, &shares);
        let out_buf = make_buf(device, "rf_out", total_v * 16, rw);
        let readback_buf = make_buf(device, "rf_readback", total_v * 16, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flesh_resident_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SRC.into()),
        });

        let (bgl_pack_affines, pipe_pack_affines) = make_pipe(
            device,
            &module,
            "res_pack_affines",
            &[ube(0), sbe(1, true), sbe(2, true), sbe(3, false), sbe(4, false)],
        );
        let (bgl_s, pipe_solve) = make_pipe(
            device,
            &module,
            "res_solve",
            &[ube(0), sbe(1, false), sbe(2, true), sbe(3, true), sbe(4, true), sbe(5, true), sbe(6, false), sbe(7, true), sbe(8, true)],
        );
        let (bgl_r, pipe_recon) = make_pipe(
            device,
            &module,
            "res_reconstruct",
            &[ube(0), sbe(1, true), sbe(2, true), sbe(3, true), sbe(4, true), sbe(5, false), sbe(6, true), sbe(7, true), sbe(8, true)],
        );
        let (bgl_h, pipe_hang) = make_pipe(
            device,
            &module,
            "res_hang",
            &[ube(0), sbe(1, true), sbe(2, true), sbe(3, true), sbe(4, true), sbe(5, true), sbe(6, false), sbe(7, true), sbe(8, false)],
        );

        let bg_solve = make_bind_group(
            device,
            "rf_s",
            &bgl_s,
            &[&uniform_buf, &ctrl_buf, &duals_buf, &stand_buf, &vrest_buf, &mstatic_buf, &mstate_buf, &tense_buf, &fctrl_buf],
        );
        let bg_recon = make_bind_group(
            device,
            "rf_r",
            &bgl_r,
            &[&uniform_buf, &ctrl_buf, &vrest_buf, &vmodal_buf, &mstate_buf, &out_buf, &vbulge_buf, &thick_buf, &duals_buf],
        );
        let bg_hang = make_bind_group(
            device,
            "rf_h",
            &bgl_h,
            &[&uniform_buf, &ctrl_buf, &duals_buf, &stand_buf, &vrest_buf, &hstatic_buf, &hstate_buf, &share_buf, &out_buf],
        );

        let has_ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (ts_query_set, ts_resolve_buf, ts_readback_buf) = if has_ts {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("rf_ts"), ty: wgpu::QueryType::Timestamp, count: 2 });
            let res = make_buf(device, "rf_ts_res", 16, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
            let rb = make_buf(device, "rf_ts_rb", 16, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
            (Some(qs), Some(res), Some(rb))
        } else {
            (None, None, None)
        };

        Ok(Self {
            n_people,
            n_templates,
            n_verts,
            n_bones,
            n_strands,
            arm_d_max,
            tpl_arms,
            template_ids: template_ids.to_vec(),
            adapter_name: String::new(),
            uniform_buf,
            pack_uniform_buf,
            ctrl_buf,
            fctrl_buf,
            duals_buf,
            stand_buf,
            vrest_buf,
            mstatic_buf,
            mstate_buf,
            vmodal_buf,
            vbulge_buf,
            thick_buf,
            tense_buf,
            out_buf,
            readback_buf,
            pending_reset: vec![0; n_people as usize],
            gpu_muscles_attached: false,
            ts_query_set,
            ts_resolve_buf,
            ts_readback_buf,
            fctrl_stage: vec![ResFrameCtrl::default(); n_people as usize],
            duals_stage: vec![DualBone16::default(); total_b as usize],
            thick_stage,
            tense_stage,
            tension_maps,
            bgl_pack_affines,
            bgl_solve: bgl_s,
            bgl_recon: bgl_r,
            pipe_pack_affines,
            pipe_solve,
            pipe_recon,
            pipe_hang,
            bg_pack_affines: None,
            bg_solve,
            bg_recon,
            bg_hang,
        })
    }

    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    #[must_use]
    pub fn n_templates(&self) -> u32 {
        self.n_templates
    }

    #[must_use]
    pub fn arm_d_max(&self) -> f32 {
        self.arm_d_max
    }

    /// Returns `true` when external GPU-resident muscle buffers are attached via
    /// [`Self::attach_gpu_muscle_buffers`].
    #[must_use]
    pub fn gpu_muscles_attached(&self) -> bool {
        self.gpu_muscles_attached
    }

    /// Returns `true` when external GPU-resident bone affine and placement buffers are attached
    /// via [`Self::attach_gpu_affine_buffers`].
    #[must_use]
    pub fn gpu_affines_attached(&self) -> bool {
        self.bg_pack_affines.is_some()
    }

    /// Exact host bytes uploaded per frame when chained with [`crate::MovingMusclesBatchGpu`]
    /// via [`Self::attach_gpu_affine_buffers`] and [`Self::prepare_frame_from_gpu_affines`]
    /// (`ResFrameCtrl` + `ResidentUniforms` = `4,848 B` for `100` people; zero `DualBone16` or
    /// muscle upload).
    #[must_use]
    pub fn upload_bytes_per_frame_chained(&self) -> u64 {
        u64::from(self.n_people) * size_of::<ResFrameCtrl>() as u64
            + size_of::<ResidentUniforms>() as u64
    }

    /// Bytes uploaded to GPU per frame (`DualBone16` bones + frame ctrls + optional CPU muscle
    /// states, zero vertex upload). Drops by `n_people * (n_strands + 24) * 4` once GPU muscle
    /// buffers are attached.
    #[must_use]
    pub fn upload_bytes_per_frame(&self) -> u64 {
        let duals = u64::from(self.n_people) * u64::from(self.n_bones) * size_of::<DualBone16>() as u64;
        let fctrl = u64::from(self.n_people) * size_of::<ResFrameCtrl>() as u64;
        let muscles = if self.n_strands > 0 && !self.gpu_muscles_attached {
            u64::from(self.n_people) * (u64::from(self.n_strands) + MODAL_COUNT as u64) * 4
        } else {
            0
        };
        duals + fctrl + muscles + size_of::<ResidentUniforms>() as u64
    }

    /// Per-vertex breast hang share weights for `modal` (for tests and diagnostics).
    #[must_use]
    pub fn hang_share_weights(modal: &ModalJiggle) -> Vec<f32> {
        let mut weights = vec![0.0f32; modal.fat.len()];
        for h in &modal.hangs {
            for &(vi, w) in &h.share {
                if let Some(slot) = weights.get_mut(vi as usize) {
                    *slot = slot.max(w);
                }
            }
        }
        weights
    }

    /// Per-vertex breast hang share weights modulated regionally by `profile`'s
    /// `hang_scale`, preserving the `[0.0, 1.0]` bounds of [`Self::hang_share_weights`].
    #[must_use]
    pub fn hang_share_weights_with_profile(
        modal: &ModalJiggle,
        profile: &SoftTissueProfile,
    ) -> Vec<f32> {
        let mut weights = Self::hang_share_weights(modal);
        let scales = vertex_soft_tissue_scales(profile);
        for (w, &s) in weights.iter_mut().zip(&scales.hang_scale) {
            if *w > 0.0 && s.is_finite() {
                *w = (*w * s).clamp(0.0, 1.0);
            }
        }
        weights
    }

    /// Static template-shared `VertRest` VRAM footprint in bytes.
    #[must_use]
    pub fn vrest_bytes(&self) -> u64 {
        u64::from(self.n_templates) * u64::from(self.n_verts) * size_of::<VertRest>() as u64
    }

    /// GPU-resident skinned + deformed output positions (`vec4<f32>` per vertex, zero readback).
    #[must_use]
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.out_buf
    }

    /// Attaches external GPU-resident muscle buffers (`thick_buf`: `n_people * n_strands` `f32`
    /// thickness deltas `thickness - 1.0`, `tense_buf`: `n_people * MODAL_COUNT` `f32` mode
    /// tensions) directly into `res_solve` and `res_reconstruct` bind groups (zero CPU muscle
    /// upload, zero extra storage buffers).
    ///
    /// # Panics
    /// Panics if this batch was created without flesh/muscles (`n_strands == 0`) or if either
    /// buffer is smaller than required.
    pub fn attach_gpu_muscle_buffers(
        &mut self,
        device: &wgpu::Device,
        thick_buf: &wgpu::Buffer,
        tense_buf: &wgpu::Buffer,
    ) {
        assert!(
            self.n_strands > 0,
            "attach_gpu_muscle_buffers requires a fused flesh batch (fleshes: Some(...))"
        );
        let min_thick = u64::from(self.n_people) * u64::from(self.n_strands) * 4;
        let min_tense = u64::from(self.n_people) * MODAL_COUNT as u64 * 4;
        assert!(
            thick_buf.size() >= min_thick,
            "thick_buf too small: {} < {min_thick}",
            thick_buf.size()
        );
        assert!(
            tense_buf.size() >= min_tense,
            "tense_buf too small: {} < {min_tense}",
            tense_buf.size()
        );
        self.bg_solve = make_bind_group(
            device,
            "rf_s_gpu_muscles",
            &self.bgl_solve,
            &[
                &self.uniform_buf,
                &self.ctrl_buf,
                &self.duals_buf,
                &self.stand_buf,
                &self.vrest_buf,
                &self.mstatic_buf,
                &self.mstate_buf,
                tense_buf,
                &self.fctrl_buf,
            ],
        );
        self.bg_recon = make_bind_group(
            device,
            "rf_r_gpu_muscles",
            &self.bgl_recon,
            &[
                &self.uniform_buf,
                &self.ctrl_buf,
                &self.vrest_buf,
                &self.vmodal_buf,
                &self.mstate_buf,
                &self.out_buf,
                &self.vbulge_buf,
                thick_buf,
                &self.duals_buf,
            ],
        );
        self.gpu_muscles_attached = true;
    }

    /// Attaches external GPU-resident bone affine (`n_people * n_bones * 48 B`) and per-person
    /// placement control (`n_people * 288 B`, `place_c0/c1/c2` at `vec4` indices `0..3`) buffers
    /// (e.g. from [`crate::MovingMusclesBatchGpu::bone_affines_buffer`] and
    /// [`crate::MovingMusclesBatchGpu::pctrl_buffer`]) and caches the Pass 0 (`res_pack_affines`)
    /// bind group (zero per-frame `create_bind_group`, zero CPU `DualBone16` pack/upload).
    ///
    /// # Panics
    /// Panics if either buffer is smaller than required for `(n_people, n_bones)`.
    pub fn attach_gpu_affine_buffers(
        &mut self,
        device: &wgpu::Device,
        bone_affines_buf: &wgpu::Buffer,
        pctrl_buf: &wgpu::Buffer,
    ) {
        let min_bones = u64::from(self.n_people) * u64::from(self.n_bones) * 48;
        let min_pctrl = u64::from(self.n_people) * PERSON_READ_CTRL_BYTES as u64;
        assert!(
            bone_affines_buf.size() >= min_bones,
            "bone_affines_buf too small: {} < {min_bones}",
            bone_affines_buf.size()
        );
        assert!(
            pctrl_buf.size() >= min_pctrl,
            "pctrl_buf too small: {} < {min_pctrl}",
            pctrl_buf.size()
        );
        self.bg_pack_affines = Some(make_bind_group(
            device,
            "rf_pack_affines",
            &self.bgl_pack_affines,
            &[
                &self.pack_uniform_buf,
                bone_affines_buf,
                pctrl_buf,
                &self.fctrl_buf,
                &self.duals_buf,
            ],
        ));
    }

    /// Queues a reset for `person` to take effect on the next [`Self::step_mats`] or
    /// [`Self::step_mats_lod`] call.
    pub fn reset_person(&mut self, person: usize) {
        assert!(person < self.n_people as usize, "person index out of bounds");
        self.pending_reset[person] = 1;
    }

    fn arm_pair(&self, tpl_idx: usize, side: usize, mats: &[Affine]) -> u32 {
        let (hum, _rad, chest, sign, from) = self.tpl_arms[tpl_idx][side];
        let lift = match (mats.get(hum as usize), mats.get(chest as usize)) {
            (Some(arm), Some(ch)) => (0..3).map(|r| sign * arm[r][0] * ch[r][1]).sum::<f32>(),
            _ => from,
        };
        let t_up = ((lift - from) / (-from).max(1e-3)).clamp(0.0, 1.0);
        let share = t_up * t_up * (3.0 - 2.0 * t_up);
        let from_ang = from.clamp(-1.0, 1.0).asin();
        let lower = ((from_ang - lift.clamp(-1.0, 1.0).asin()) / (from_ang + std::f32::consts::FRAC_PI_2).max(1e-3)).clamp(0.0, 1.0);
        pack_f16x2(share, lower)
    }

    fn write_uniforms(&self, queue: &wgpu::Queue, dt: f32) {
        let dt_ok = (1e-6..=0.25).contains(&dt);
        let arms0 = self.tpl_arms[0];
        let u = ResidentUniforms {
            n_people: self.n_people,
            n_verts: self.n_verts,
            n_bones: self.n_bones,
            n_strands: self.n_strands,
            dt,
            inv_dt: if dt != 0.0 { 1.0 / dt } else { 0.0 },
            creep_back: if dt_ok { 1.0 - (-dt / CREEP_TIME).exp() } else { 0.0 },
            arm_d_max: self.arm_d_max,
            humerus_l: arms0[0].0,
            radius_l: arms0[0].1,
            humerus_r: arms0[1].0,
            radius_r: arms0[1].1,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
    }

    /// Uploads ONLY `ResFrameCtrl` (`48 B/person`) and `ResidentUniforms` (`48 B`) for chained
    /// GPU execution paired with [`Self::attach_gpu_affine_buffers`] and
    /// [`Self::encode_step_from_gpu_affines`].
    ///
    /// Does not pack or upload `DualBone16` or muscle buffers. When `frames[p].mats` is non-empty,
    /// reads only the 3 `ArmRaise` bones (`humerus_l/r`, `chest`); when empty, writes `0.0` arm
    /// raise factors. Leaves `root_t` as a placeholder overwritten authoritatively by Pass 0
    /// (`res_pack_affines`).
    ///
    /// # Panics
    /// Panics if muscle strands are present (`n_strands > 0`) without
    /// [`Self::attach_gpu_muscle_buffers`], or if slice counts mismatch.
    pub fn prepare_frame_from_gpu_affines(
        &mut self,
        queue: &wgpu::Queue,
        frames: &[ResidentFrame<'_>],
        lod_plans: &[FleshLodPlan],
        dt: f32,
    ) {
        assert!(
            self.n_strands == 0 || self.gpu_muscles_attached,
            "ResidentFleshBatchGpu::prepare_frame_from_gpu_affines requires attach_gpu_muscle_buffers when muscle strands are present"
        );
        assert_eq!(frames.len(), self.n_people as usize, "frame count mismatch");
        assert_eq!(lod_plans.len(), self.n_people as usize, "lod_plans count mismatch");
        let nb = self.n_bones as usize;
        for (p, f) in frames.iter().enumerate() {
            assert!(
                f.mats.is_empty() || f.mats.len() == nb,
                "person {p} bone matrix count mismatch: expected 0 or {nb}, got {}",
                f.mats.len()
            );
            let slack_ctrl = f.controls.slack.clamp(0.0, 2.0);
            let firm = f.controls.firmness.max(0.05);
            let reset_req = std::mem::take(&mut self.pending_reset[p]);
            let plan = lod_plans[p];
            let tpl_idx = self.template_ids[p] as usize;
            let (arm_l_p, arm_r_p) = if f.mats.is_empty() {
                (0, 0)
            } else {
                (self.arm_pair(tpl_idx, 0, f.mats), self.arm_pair(tpl_idx, 1, f.mats))
            };
            self.fctrl_stage[p] = ResFrameCtrl {
                amount: f.controls.amount,
                firmness: f.controls.firmness,
                air: f.controls.breath * f.motion.breath,
                slack_ctrl,
                even: 1.0 - (-TICK / f.controls.even.max(1e-6)).exp(),
                hang_firm: (firm * firm) / (1.0 + 0.5 * SLACK_SOFT * slack_ctrl),
                ctrl_flags: pack_ctrl_flags(reset_req, plan),
                arm_l_p,
                arm_r_p,
                root_tx: 0.0,
                root_ty: 0.0,
                root_tz: 0.0,
            };
        }
        queue.write_buffer(&self.fctrl_buf, 0, bytemuck::cast_slice(&self.fctrl_stage));
        self.write_uniforms(queue, dt);
    }

    fn upload_inputs(
        &mut self,
        queue: &wgpu::Queue,
        frames: &[ResidentFrame<'_>],
        lod_plans: Option<&[FleshLodPlan]>,
        dt: f32,
    ) {
        assert_eq!(frames.len(), self.n_people as usize, "frame count mismatch");
        if let Some(plans) = lod_plans {
            assert_eq!(plans.len(), self.n_people as usize, "lod_plans count mismatch");
        }
        let nb = self.n_bones as usize;
        let ns = self.n_strands as usize;
        let mut wrote_muscles = false;
        for (p, f) in frames.iter().enumerate() {
            assert_eq!(f.mats.len(), nb);
            let root_t = root_translation(f.mats);
            let db_base = p * nb;
            pack_dual16_rel_slice(f.mats, root_t, &mut self.duals_stage[db_base..db_base + nb]);
            if ns > 0 && !self.gpu_muscles_attached {
                let states = f.states.expect("fused resident flesh requires states: Some(...)");
                assert_eq!(states.len(), ns, "person {p} strand count mismatch");
                let s_base = p * ns;
                for (si, st) in states.iter().enumerate() {
                    self.thick_stage[s_base + si] = st.thickness - 1.0;
                }
                let m_base = p * MODAL_COUNT;
                let tmap = &self.tension_maps[p];
                for (mi, entries) in tmap.modes.iter().enumerate() {
                    self.tense_stage[m_base + mi] = entries.iter().map(|&(si, c)| c * states[si as usize].effort).sum();
                }
                wrote_muscles = true;
            }
            let slack_ctrl = f.controls.slack.clamp(0.0, 2.0);
            let firm = f.controls.firmness.max(0.05);
            let reset_req = std::mem::take(&mut self.pending_reset[p]);
            let plan = lod_plans.map_or(HERO_PLAN, |plans| plans[p]);
            let tpl_idx = self.template_ids[p] as usize;
            self.fctrl_stage[p] = ResFrameCtrl {
                amount: f.controls.amount,
                firmness: f.controls.firmness,
                air: f.controls.breath * f.motion.breath,
                slack_ctrl,
                even: 1.0 - (-TICK / f.controls.even.max(1e-6)).exp(),
                hang_firm: (firm * firm) / (1.0 + 0.5 * SLACK_SOFT * slack_ctrl),
                ctrl_flags: pack_ctrl_flags(reset_req, plan),
                arm_l_p: self.arm_pair(tpl_idx, 0, f.mats),
                arm_r_p: self.arm_pair(tpl_idx, 1, f.mats),
                root_tx: root_t[0],
                root_ty: root_t[1],
                root_tz: root_t[2],
            };
        }
        queue.write_buffer(&self.fctrl_buf, 0, bytemuck::cast_slice(&self.fctrl_stage));
        queue.write_buffer(&self.duals_buf, 0, bytemuck::cast_slice(&self.duals_stage));
        if wrote_muscles {
            queue.write_buffer(&self.thick_buf, 0, bytemuck::cast_slice(&self.thick_stage));
            queue.write_buffer(&self.tense_buf, 0, bytemuck::cast_slice(&self.tense_stage));
        }
        self.write_uniforms(queue, dt);
    }

    /// Uploads `DualBone16` bones, per-person M4 LOD controls, and optional CPU muscle states,
    /// then dispatches all 3 GPU-resident compute passes.
    pub fn step_mats_lod(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frames: &[ResidentFrame<'_>],
        lod_plans: &[FleshLodPlan],
        dt: f32,
    ) {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("resident_flesh_step_lod"),
        });
        self.encode_step_lod(queue, &mut enc, frames, lod_plans, dt);
        queue.submit([enc.finish()]);
    }

    /// Uploads only bone `DualBone16`s, one contiguous `ResFrameCtrl` buffer (all-`Hero240Hz`),
    /// and optional muscle states, then dispatches 3 passes.
    pub fn step_mats(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frames: &[ResidentFrame<'_>], dt: f32) {
        self.upload_inputs(queue, frames, None, dt);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("resident_flesh_step") });
        self.encode_step(&mut enc);
        queue.submit([enc.finish()]);
    }

    /// Uploads `DualBone16` bones + M4 LOD controls + optional CPU muscle states and encodes the
    /// 3 resident compute passes into a caller-supplied command encoder (zero extra `queue.submit`).
    pub fn encode_step_lod(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frames: &[ResidentFrame<'_>],
        lod_plans: &[FleshLodPlan],
        dt: f32,
    ) {
        self.upload_inputs(queue, frames, Some(lod_plans), dt);
        self.encode_step(encoder);
    }

    /// Dispatches Pass 0 (`res_pack_affines`, `ceil(n_people * n_bones / 256)` workgroups) to
    /// compose `place * bone_affine`, write authoritative `root_t`, and pack `DualBone16` directly
    /// on the GPU, followed immediately by `res_solve -> res_reconstruct -> res_hang` in the SAME
    /// `CommandEncoder`.
    ///
    /// # Panics
    /// Panics if [`Self::attach_gpu_affine_buffers`] has not been called yet.
    pub fn encode_step_from_gpu_affines(&self, encoder: &mut wgpu::CommandEncoder) {
        let bg_pack = self
            .bg_pack_affines
            .as_ref()
            .expect("attach_gpu_affine_buffers must be called before encode_step_from_gpu_affines");
        self.encode_passes(encoder, Some(bg_pack));
    }

    pub fn encode_step(&self, encoder: &mut wgpu::CommandEncoder) {
        self.encode_passes(encoder, None);
    }

    fn encode_passes(&self, encoder: &mut wgpu::CommandEncoder, pack_bg: Option<&wgpu::BindGroup>) {
        let total_v = self.n_people * self.n_verts;
        let wg_v = total_v.div_ceil(256);
        let ts_writes = self.ts_query_set.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resident_flesh_gpu"),
            timestamp_writes: ts_writes,
        });
        if let Some(bg_pack) = pack_bg {
            let wg_b = (self.n_people * self.n_bones).div_ceil(256);
            pass.set_pipeline(&self.pipe_pack_affines);
            pass.set_bind_group(0, bg_pack, &[]);
            pass.dispatch_workgroups(wg_b, 1, 1);
        }
        pass.set_pipeline(&self.pipe_solve);
        pass.set_bind_group(0, &self.bg_solve, &[]);
        pass.dispatch_workgroups(self.n_people, 1, 1);

        pass.set_pipeline(&self.pipe_recon);
        pass.set_bind_group(0, &self.bg_recon, &[]);
        pass.dispatch_workgroups(wg_v, 1, 1);

        pass.set_pipeline(&self.pipe_hang);
        pass.set_bind_group(0, &self.bg_hang, &[]);
        pass.dispatch_workgroups(self.n_people * 2, 1, 1);
        drop(pass);
        if let (Some(qs), Some(res)) = (&self.ts_query_set, &self.ts_resolve_buf) {
            encoder.resolve_query_set(qs, 0..2, res, 0);
        }
    }

    pub fn read_last_gpu_ms(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f32> {
        let (res, rb) = (self.ts_resolve_buf.as_ref()?, self.ts_readback_buf.as_ref()?);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rf_ts_copy") });
        enc.copy_buffer_to_buffer(res, 0, rb, 0, 16);
        queue.submit([enc.finish()]);
        let slice = rb.slice(..16);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range().ok()?;
        let ts: &[u64] = bytemuck::cast_slice(&data);
        let dt_ticks = ts[1].saturating_sub(ts[0]);
        drop(data);
        rb.unmap();
        Some((dt_ticks as f64 * f64::from(queue.get_timestamp_period()) * 1e-6) as f32)
    }

    /// Reads back positions (for parity verification / tests only — hot game loop keeps `output_buffer()` on GPU).
    ///
    /// # Errors
    /// Fails if mapping fails.
    pub fn read_positions(&self, device: &wgpu::Device, queue: &wgpu::Queue, out: &mut [[f32; 3]]) -> Result<(), String> {
        let total = (self.n_people * self.n_verts) as usize;
        assert_eq!(out.len(), total);
        let bytes = (total as u64) * 16;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rf_readback") });
        enc.copy_buffer_to_buffer(&self.out_buf, 0, &self.readback_buf, 0, bytes);
        queue.submit([enc.finish()]);
        let slice = self.readback_buf.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        let data = slice.get_mapped_range().map_err(|e| e.to_string())?;
        let vec4s: &[[f32; 4]] = bytemuck::cast_slice(&data);
        for (dst, src) in out.iter_mut().zip(vec4s) {
            *dst = [src[0], src[1], src[2]];
        }
        drop(data);
        self.readback_buf.unmap();
        Ok(())
    }

    pub fn wait_idle(&self, device: &wgpu::Device) {
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
}

/// Builds a [`ModalJiggle`] from `jiggle` on `person` and applies
/// `person.soft_tissue_profile(flex)` across all anatomical modes and breast
/// hang springs.
#[must_use]
pub fn build_person_modal_with_soft_tissue(
    person: &Person,
    jiggle: &Jiggle,
    flex: &VoluntaryFlex,
) -> ModalJiggle {
    let mut modal = ModalJiggle::from_jiggle(person, jiggle);
    let profile = person.soft_tissue_profile(flex);
    modal.apply_soft_tissue_profile(&profile);
    modal
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body_layers::BodyArchetype;
    use crate::person::PersonRecipe;

    #[test]
    fn hang_share_weights_with_profile_distinguishes_curvy_from_sprinter() {
        let woman = Person::new(&PersonRecipe::woman(5, 1.66, 68.0)).expect("woman");
        let jiggle = Jiggle::new(&woman).expect("jiggle");
        let modal = ModalJiggle::from_jiggle(&woman, &jiggle);

        let base = ResidentFleshBatchGpu::hang_share_weights(&modal);
        let curvy_profile = SoftTissueProfile::compute(
            &BodyArchetype::PlusCurvy.layers(),
            &VoluntaryFlex::RELAXED,
            0.36,
        );
        let sprinter_profile = SoftTissueProfile::compute(
            &BodyArchetype::AthleticSprinter.layers(),
            &VoluntaryFlex::DOUBLE_BICEPS,
            0.12,
        );

        let curvy_w = ResidentFleshBatchGpu::hang_share_weights_with_profile(&modal, &curvy_profile);
        let sprinter_w =
            ResidentFleshBatchGpu::hang_share_weights_with_profile(&modal, &sprinter_profile);
        assert_eq!(curvy_w.len(), base.len());
        assert_eq!(sprinter_w.len(), base.len());

        let mut max_diff = 0.0f32;
        let mut curvy_sum = 0.0f32;
        let mut sprinter_sum = 0.0f32;
        for i in 0..base.len() {
            assert!(curvy_w[i].is_finite() && (0.0..=1.0).contains(&curvy_w[i]));
            assert!(sprinter_w[i].is_finite() && (0.0..=1.0).contains(&sprinter_w[i]));
            if base[i] == 0.0 {
                assert_eq!(curvy_w[i], 0.0);
                assert_eq!(sprinter_w[i], 0.0);
            } else {
                assert!(curvy_w[i] >= sprinter_w[i]);
            }
            max_diff = max_diff.max((curvy_w[i] - sprinter_w[i]).abs());
            curvy_sum += curvy_w[i];
            sprinter_sum += sprinter_w[i];
        }
        assert!(max_diff > 1e-2, "expected distinct regional hang weights: max_diff={max_diff}");
        assert!(curvy_sum > sprinter_sum, "expected curvy hang sum {curvy_sum} > sprinter {sprinter_sum}");

        let m_rel = build_person_modal_with_soft_tissue(&woman, &jiggle, &VoluntaryFlex::RELAXED);
        let m_db =
            build_person_modal_with_soft_tissue(&woman, &jiggle, &VoluntaryFlex::DOUBLE_BICEPS);
        let f_rel = m_rel.modal_frequencies_hz();
        let f_db = m_db.modal_frequencies_hz();
        assert!(f_db[14] > f_rel[14], "expected flexed upper-arm mode freq > relaxed");
    }

    #[test]
    fn gpu_soft_tissue_packing_preserves_zero_vram_growth_and_matches_cpu() {
        use crate::body_layers::BodyArchetype;
        use crate::jiggle::JiggleDrive;
        use crate::motion::Motion;
        use crate::person::PersonRecipe;

        // Zero VRAM growth invariants.
        assert_eq!(size_of::<ModeStatic>(), 48);
        assert_eq!(size_of::<HangStatic>(), 16);
        let neutral_hs = pack_hang_len_scales(312, 1.0, 1.0);
        assert_eq!(neutral_hs & 0xffff, 312);
        assert_eq!((neutral_hs >> 16) & 0xff, 100);
        assert_eq!((neutral_hs >> 24) & 0xff, 100);
        let nan_hs = pack_hang_len_scales(42, f32::NAN, f32::INFINITY);
        assert_eq!((nan_hs >> 16) & 0xff, 100);
        assert_eq!((nan_hs >> 24) & 0xff, 100);
        assert_eq!(pack_mode_damp_hang(f32::NAN, -1.0), [1.0, 0.25]);

        let woman = Person::new(&PersonRecipe::woman(7, 1.66, 68.0)).expect("woman");
        let jiggle = Jiggle::new(&woman).expect("jiggle");

        let unprofiled_ref = ModalJiggle::from_jiggle(&woman, &jiggle);
        let mut profiled_ref = ModalJiggle::from_jiggle(&woman, &jiggle);
        let curvy = SoftTissueProfile::compute(
            &BodyArchetype::PlusCurvy.layers(),
            &VoluntaryFlex::RELAXED,
            0.36,
        );
        profiled_ref.apply_soft_tissue_profile(&curvy);

        // Confirm WGSL compiles cleanly and execute GPU vs CPU parity with a tilted gravity vector.
        let (device, queue, mut batch) = match ResidentFleshBatchGpu::new_headless(
            &[&woman, &woman],
            &[0, 0],
            &[&unprofiled_ref, &profiled_ref],
            None,
        ) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("skipping headless GPU test: {e}");
                return;
            }
        };

        let mut cpu_unprofiled = unprofiled_ref.clone();
        let mut cpu_profiled = profiled_ref.clone();
        let pose = Motion::Idle.pose(&woman.anatomy, 0.0);
        let mats_upright = woman.bone_matrices(&pose).expect("mats_upright");
        let skin_upright = woman.skin(&mats_upright);
        let mut mats_tilted = mats_upright.clone();
        // Pitch body forward after initial settle so modes and hangs oscillate dynamically.
        let tilt_rot = bevy_math::Mat3A::from_rotation_x(0.65);
        for m in &mut mats_tilted {
            for k in 0..4 {
                let col = tilt_rot * bevy_math::Vec3A::new(m[0][k], m[1][k], m[2][k]);
                (m[0][k], m[1][k], m[2][k]) = (col.x, col.y, col.z);
            }
        }
        let skin_tilted = woman.skin(&mats_tilted);
        let drive = JiggleDrive { tension: None, motion: BodyMotion::default() };
        let frames_upright = [
            ResidentFrame {
                mats: &mats_upright,
                states: None,
                motion: BodyMotion::default(),
                controls: JiggleControls::default(),
            },
            ResidentFrame {
                mats: &mats_upright,
                states: None,
                motion: BodyMotion::default(),
                controls: JiggleControls::default(),
            },
        ];
        let frames_tilted = [
            ResidentFrame {
                mats: &mats_tilted,
                states: None,
                motion: BodyMotion::default(),
                controls: JiggleControls::default(),
            },
            ResidentFrame {
                mats: &mats_tilted,
                states: None,
                motion: BodyMotion::default(),
                controls: JiggleControls::default(),
            },
        ];

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let dt = 1.0 / 60.0;
        let n_verts = skin_tilted.len();
        let mut gpu_pos = vec![[0.0f32; 3]; n_verts * 2];

        // Frame 0: upright settle/cut; frames 1..=12: tilted dynamic oscillation exercising freq/damp/hang scales.
        cpu_unprofiled.step(&mats_upright, &skin_upright, &drive, dt);
        cpu_profiled.step(&mats_upright, &skin_upright, &drive, dt);
        batch.step_mats(&device, &queue, &frames_upright, dt);
        for _ in 0..12 {
            cpu_unprofiled.step(&mats_tilted, &skin_tilted, &drive, dt);
            cpu_profiled.step(&mats_tilted, &skin_tilted, &drive, dt);
            batch.step_mats(&device, &queue, &frames_tilted, dt);
        }
        batch.read_positions(&device, &queue, &mut gpu_pos).expect("read_positions");
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "flesh_resident.wgsl validation error: {err:?}");

        let cpu_u_out = cpu_unprofiled.step(&mats_tilted, &skin_tilted, &drive, 0.0);
        let cpu_p_out = cpu_profiled.step(&mats_tilted, &skin_tilted, &drive, 0.0);
        let gpu_u = &gpu_pos[..n_verts];
        let gpu_p = &gpu_pos[n_verts..];

        let mut max_profile_delta_gpu = 0.0f32;
        let mut max_profile_delta_cpu = 0.0f32;
        let mut max_cpu_gpu_err_p = 0.0f32;
        let mut sag_dot_num = 0.0f32;
        let mut sag_gpu_sq = 0.0f32;
        let mut sag_cpu_sq = 0.0f32;
        for i in 0..n_verts {
            for k in 0..3 {
                assert!(gpu_u[i][k].is_finite(), "non-finite gpu unprofiled");
                assert!(gpu_p[i][k].is_finite(), "non-finite gpu profiled");
                let dg = gpu_p[i][k] - gpu_u[i][k];
                let dc = cpu_p_out[i][k] - cpu_u_out[i][k];
                max_profile_delta_gpu = max_profile_delta_gpu.max(dg.abs());
                max_profile_delta_cpu = max_profile_delta_cpu.max(dc.abs());
                max_cpu_gpu_err_p = max_cpu_gpu_err_p.max((gpu_p[i][k] - cpu_p_out[i][k]).abs());
                sag_dot_num += dg * dc;
                sag_gpu_sq += dg * dg;
                sag_cpu_sq += dc * dc;
            }
        }
        let cos_sim = sag_dot_num / (sag_gpu_sq.sqrt() * sag_cpu_sq.sqrt()).max(1e-12);
        assert!(
            max_profile_delta_gpu > 1e-4 && max_profile_delta_cpu > 1e-4,
            "profiled GPU/CPU must differ from unprofiled baseline (gpu={max_profile_delta_gpu}, cpu={max_profile_delta_cpu})"
        );
        assert!(
            cos_sim > 0.99,
            "profiled GPU delta direction must match CPU ModalJiggle (cos_sim={cos_sim})"
        );
        assert!(
            max_cpu_gpu_err_p < 2.5e-3,
            "profiled GPU vs CPU max position error too high: {max_cpu_gpu_err_p} m"
        );
    }

    #[test]
    fn root_translation_and_lod_flag_packing() {
        assert_eq!(size_of::<PackAffineUniforms>(), 16);
        assert_eq!(size_of::<ResPersonCtrl>(), 64);
        assert_eq!(size_of::<ResFrameCtrl>(), 48);
        assert_eq!(size_of::<DualBone16>(), 16);
        assert_eq!(PERSON_READ_CTRL_BYTES, 288);
        assert_eq!(PCTRL_STRIDE_VEC4, 18);
        assert_eq!(100u64 * size_of::<ResFrameCtrl>() as u64 + size_of::<ResidentUniforms>() as u64, 4_848);

        let valid: Affine = [
            [1.0, 0.0, 0.0, 1.5],
            [0.0, 1.0, 0.0, 0.9],
            [0.0, 0.0, 1.0, -2.25],
        ];
        assert_eq!(root_translation(&[valid]), [1.5, 0.9, -2.25]);
        assert_eq!(root_translation(&[]), [0.0; 3]);
        let mut nan_m = valid;
        nan_m[1][3] = f32::NAN;
        assert_eq!(root_translation(&[nan_m]), [0.0; 3]);

        let hero_f = pack_ctrl_flags(0, HERO_PLAN);
        assert_eq!(hero_f & 1, 0);
        assert_eq!((hero_f >> 1) & 3, 0);
        assert_eq!((hero_f >> 3) & 1, 1);
        assert_eq!((hero_f >> 4) & 1, 1);

        let mid_f = pack_ctrl_flags(
            1,
            FleshLodPlan {
                tier: LodTier::Mid60HzNoHang,
                tick_hz: 60.0,
                run_hang: false,
                step_this_frame: true,
            },
        );
        assert_eq!(mid_f & 1, 1);
        assert_eq!((mid_f >> 1) & 3, 1);
        assert_eq!((mid_f >> 3) & 1, 0);
        assert_eq!((mid_f >> 4) & 1, 1);

        let sleep_f = pack_ctrl_flags(
            0,
            FleshLodPlan {
                tier: LodTier::SleepSkip,
                tick_hz: 0.0,
                run_hang: false,
                step_this_frame: false,
            },
        );
        assert_eq!(sleep_f & 1, 0);
        assert_eq!((sleep_f >> 1) & 3, 2);
        assert_eq!((sleep_f >> 3) & 1, 0);
        assert_eq!((sleep_f >> 4) & 1, 0);
    }
}
