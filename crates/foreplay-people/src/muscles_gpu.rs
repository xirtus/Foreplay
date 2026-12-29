// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Full zero-CPU batched GPU [`crate::MovingMuscles`] solver (`wgpu`).
//!
//! Runs the entire [`crate::MuscleRig::read_at`] + [`crate::MovingMuscles::step`]
//! pipeline on the GPU from exact `3×4` per-person bone affines (`48 B/bone`),
//! world placement `Affine3A`, and [`FleshDrive`]:
//! - **Pass 1 (`muscles_read_step`, `@workgroup_size(192)`, `8/8` storage buffers,
//!   `10,768 B` workgroup SRAM `<= 16,384 B` WebGPU default):**
//!   Exact `3×4` affine `InnerRig::moves` over active strand bones (+ exact
//!   `KNEECAP = 0.55` kneecap slerp), `weights_at`, world velocity/smoothed
//!   acceleration (`EVEN`, `HARDEST`, `CUT`, `dt == 0` hold), exact-`f32`-weight
//!   register-resident strand polyline skinning + hoisted-joint early-out `30×`
//!   Gauss-Seidel `taut`, batched 11-barrier 13-joint equilibrium `hold` (ground
//!   reaction forces, hand loads, sideways bracing, `locked`/`bends`, triceps
//!   `ELBOW_POINT`, scapula `BLADE` coupling), branch-safe Hill `pace`, asymmetric
//!   `RISE`/`FALL` activation filter, and `Strand::shape` writing both full
//!   `MuscleState` and `thickness - 1.0` directly into [`Self::thick_buffer`].
//! - **Pass 2 (`muscles_project_tension`, `@workgroup_size(32)`, `4/8` storage buffers):**
//!   Projects per-strand efforts through the static CSR [`PersonTensionMap`] directly
//!   into [`Self::tense_buffer`] (`24` modal tensions per person) for zero-copy
//!   binding into [`crate::ResidentFleshBatchGpu`].

use crate::flesh::{Flesh, FleshDrive};
use crate::jiggle_modal::{MODAL_COUNT, ModalJiggle};
use crate::jiggle_modal_gpu::{
    PersonTensionMap, create_headless_device, make_buf, make_buf_init, make_pipe, pack_bones,
    pack_unorm16x2, sbe, ube,
};
use crate::muscles::{MUSCLE_GROUPS, MuscleState};
use crate::person::Person;
use bevy_math::Affine3A;
use bytemuck::{Pod, Zeroable};
use foreplay_anatomy::pose::Affine;

const WGSL_SRC: &str = include_str!("../shaders/muscles_read_gpu.wgsl");
/// Matches `crates/foreplay-people/src/flesh.rs::EVEN`.
const EVEN: f32 = 0.025;
/// Fixed vec4 header count per static rig in `m_rig_data`.
const RIG_HEADER_V4: usize = 68;
/// Max skeleton bones (`bit_set_256` beyond masks cover `0..256`).
const MAX_BONES: usize = 256;
/// Max unique bones referenced by muscle strands (`n_active_bones + 2 <= 192` in `sh_m0/m1/m2`).
const MAX_ACTIVE_BONES: usize = 190;
const MAX_STRANDS: usize = 192;
const MAX_JOINTS: usize = 16;
const MAX_BODIES: usize = 16;
const MAX_NODES: usize = 14;
const MAX_OVER_JOINTS: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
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
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct PersonReadCtrl {
    place_c0: [f32; 4],
    place_c1: [f32; 4],
    place_c2: [f32; 4],
    inv_c0: [f32; 4],
    inv_c1: [f32; 4],
    inv_c2: [f32; 4],
    load_h_f: [f32; 4],
    load_misc: [f32; 4],
    ctrl_u: [u32; 4],
    flex: [[f32; 4]; 9],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct BoneAffine {
    r0: [f32; 4],
    r1: [f32; 4],
    r2: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct StrandGpuMeta {
    node_start: u32,
    node_len: u32,
    over_mask: u32,
    flags_group_side: u32,
    length: f32,
    belly: f32,
    strength: f32,
    _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct StrandNodeGpu {
    pos: [f32; 3],
    bones_u8: u32,
    w: [f32; 4],
    far_u16: [u32; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct BodyMassState {
    prev_at: [f32; 4],
    prev_speed: [f32; 4],
    quickens: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct TensionEntry {
    strand: u32,
    coeff: f32,
}

/// Authoritative byte stride of `PersonReadCtrl` (`288 B`) shared across
/// zero-copy GPU consumers (`flesh_gpu`, `cloth_lod_gpu`).
pub(crate) const PERSON_READ_CTRL_BYTES: usize = size_of::<PersonReadCtrl>();
/// Authoritative `vec4<f32>` stride of `PersonReadCtrl` (`18`) shared across
/// zero-copy GPU consumers (`flesh_gpu`, `cloth_lod_gpu`).
pub(crate) const PERSON_READ_CTRL_VEC4S: usize = PERSON_READ_CTRL_BYTES / 16;

const _: () = assert!(size_of::<MuscleReadUniforms>() == 64);
const _: () = assert!(PERSON_READ_CTRL_BYTES == 288);
const _: () = assert!(PERSON_READ_CTRL_BYTES % 16 == 0);
const _: () = assert!(PERSON_READ_CTRL_VEC4S == 18);
const _: () = assert!(size_of::<BoneAffine>() == 48);
const _: () = assert!(size_of::<StrandGpuMeta>() == 32);
const _: () = assert!(size_of::<StrandNodeGpu>() == 64);
const _: () = assert!(size_of::<BodyMassState>() == 48);
const _: () = assert!(size_of::<TensionEntry>() == 8);

/// Per-person inputs for [`MovingMusclesBatchGpu::step_mats`] and [`MovingMusclesBatchGpu::prepare_frame`].
pub struct MuscleGpuFrame<'a> {
    /// Pose-space bone affines (`len == n_bones`, from [`Person::bone_matrices`]).
    pub mats: &'a [Affine],
    /// World placement of the posed character.
    pub place: Affine3A,
    /// Load and voluntary flex controls.
    pub drive: &'a FleshDrive,
    /// Force a fresh cut/reset for this person on this frame.
    pub reset: bool,
}

/// Copies a row-major `3×4` `Affine` directly for GPU upload, guarding non-finite inputs with identity.
#[inline]
fn affine_to_gpu(m: &Affine) -> BoneAffine {
    if m.iter().flatten().any(|v| !v.is_finite()) {
        return BoneAffine {
            r0: [1.0, 0.0, 0.0, 0.0],
            r1: [0.0, 1.0, 0.0, 0.0],
            r2: [0.0, 0.0, 1.0, 0.0],
        };
    }
    BoneAffine { r0: m[0], r1: m[1], r2: m[2] }
}

/// Batched zero-CPU GPU solver for [`crate::MovingMuscles`] + [`PersonTensionMap`].
pub struct MovingMusclesBatchGpu {
    n_people: u32,
    n_strands: u32,
    n_bones: u32,
    n_active_bones: u32,
    n_joints: u32,
    n_bodies: u32,
    rig_v4_stride: u32,
    head_v4_off: u32,
    has_modals: bool,
    adapter_name: String,

    rig_ids: Vec<u32>,
    weights_n: Vec<f32>,
    pending_reset: Vec<u32>,
    tmap_ids: Vec<usize>,
    unique_tmaps: Vec<PersonTensionMap>,

    uniform_buf: wgpu::Buffer,
    pctrl_buf: wgpu::Buffer,
    bones_buf: wgpu::Buffer,
    state_buf: wgpu::Buffer,
    thick_buf: wgpu::Buffer,
    tense_buf: wgpu::Buffer,
    readback_state_buf: wgpu::Buffer,
    readback_thick_buf: wgpu::Buffer,
    readback_tense_buf: wgpu::Buffer,

    ts_query_set: Option<wgpu::QuerySet>,
    ts_resolve_buf: Option<wgpu::Buffer>,
    ts_readback_buf: Option<wgpu::Buffer>,

    pctrl_stage: Vec<PersonReadCtrl>,
    bones_stage: Vec<BoneAffine>,

    pipe_read: wgpu::ComputePipeline,
    pipe_tense: wgpu::ComputePipeline,
    bg_read: wgpu::BindGroup,
    bg_tense: wgpu::BindGroup,
}

impl MovingMusclesBatchGpu {
    /// Creates a headless GPU device (enabling `TIMESTAMP_QUERY` when available) and builds the batch.
    ///
    /// # Errors
    /// Fails if no compatible GPU adapter exists or rig validation fails.
    pub fn new_headless(
        templates: &[&Person],
        template_ids: &[u32],
        fleshes: &[&Flesh],
        modals: Option<&[&ModalJiggle]>,
    ) -> Result<(wgpu::Device, wgpu::Queue, Self), String> {
        let (device, queue, adapter_name) = create_headless_device("foreplay-people-moving-muscles-gpu")?;
        let mut batch = Self::new(&device, &queue, templates, template_ids, fleshes, modals)?;
        batch.adapter_name = adapter_name;
        Ok((device, queue, batch))
    }

    /// Initializes the batched GPU [`crate::MovingMuscles`] solver.
    ///
    /// Static `MuscleRig` data is deduplicated across people sharing the same
    /// `(template_id, Flesh)` reference so large crowds stay L2-resident.
    ///
    /// # Errors
    /// Fails if slices are empty/mismatched or rig dimensions exceed shader limits
    /// (`n_bones <= 256`, `n_active_bones <= 190`, `n_strands <= 192`, `n_joints <= 16`,
    /// `n_bodies <= 16`, `node_len <= 14`, `over.len() <= 4`).
    pub fn new(
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        templates: &[&Person],
        template_ids: &[u32],
        fleshes: &[&Flesh],
        modals: Option<&[&ModalJiggle]>,
    ) -> Result<Self, String> {
        let first_tpl = *templates.first().ok_or("templates slice must not be empty")?;
        let first_flesh = *fleshes.first().ok_or("fleshes slice must not be empty")?;
        let n_templates = u32::try_from(templates.len()).map_err(|_| "too many templates")?;
        let n_people = u32::try_from(fleshes.len()).map_err(|_| "too many people")?;
        if template_ids.len() != fleshes.len() {
            return Err(format!("template_ids/fleshes length mismatch: {} vs {}", template_ids.len(), fleshes.len()));
        }
        if let Some(ms) = modals
            && ms.len() != fleshes.len()
        {
            return Err(format!("modals/fleshes length mismatch: {} vs {}", ms.len(), fleshes.len()));
        }

        let n_bones = first_tpl.anatomy.bones().len();
        let first_rig = &first_flesh.muscles.rig;
        let n_strands = first_rig.strands.len();
        let n_joints = first_rig.joints().len();
        let n_bodies = first_rig.bodies().len();

        if n_bones == 0 || n_bones > MAX_BONES {
            return Err(format!("moving muscles GPU requires 1 <= n_bones <= {MAX_BONES}, got {n_bones}"));
        }
        if n_strands == 0 || n_strands > MAX_STRANDS {
            return Err(format!("moving muscles GPU requires 1 <= n_strands <= {MAX_STRANDS}, got {n_strands}"));
        }
        if n_joints == 0 || n_joints > MAX_JOINTS {
            return Err(format!("moving muscles GPU requires 1 <= n_joints <= {MAX_JOINTS}, got {n_joints}"));
        }
        if n_bodies == 0 || n_bodies > MAX_BODIES {
            return Err(format!("moving muscles GPU requires 1 <= n_bodies <= {MAX_BODIES}, got {n_bodies}"));
        }

        for (ti, tpl) in templates.iter().enumerate() {
            if tpl.anatomy.bones().len() != n_bones {
                return Err(format!("template {ti} bone count mismatch: {} vs {n_bones}", tpl.anatomy.bones().len()));
            }
        }

        // Pass 1: deduplicate (template_id, Flesh) rigs and collect active strand bones per rig.
        let mut unique_rigs: Vec<(u32, &Flesh, Vec<usize>)> = Vec::new();
        let mut rig_ids: Vec<u32> = Vec::with_capacity(fleshes.len());
        let mut weights_n: Vec<f32> = Vec::with_capacity(fleshes.len());
        let mut max_active_bones: usize = 1;

        for (pi, (&tid, &flesh)) in template_ids.iter().zip(fleshes.iter()).enumerate() {
            if tid >= n_templates {
                return Err(format!("person {pi} template_id {tid} >= n_templates {n_templates}"));
            }
            let rig = &flesh.muscles.rig;
            if rig.strands.len() != n_strands {
                return Err(format!("person {pi} strand count mismatch: {} vs {n_strands}", rig.strands.len()));
            }
            if rig.joints().len() != n_joints {
                return Err(format!("person {pi} joint count mismatch: {} vs {n_joints}", rig.joints().len()));
            }
            if rig.bodies().len() != n_bodies {
                return Err(format!("person {pi} body count mismatch: {} vs {n_bodies}", rig.bodies().len()));
            }
            if rig.rig.undo().len() != n_bones {
                return Err(format!("person {pi} undo bone count mismatch: {} vs {n_bones}", rig.rig.undo().len()));
            }
            weights_n.push(rig.weight());

            if let Some(existing) = unique_rigs.iter().position(|&(t, f, _)| t == tid && std::ptr::eq(f, flesh)) {
                rig_ids.push(existing as u32);
                continue;
            }

            let knees = rig.rig.knees();
            let mut used = vec![false; n_bones];
            for &(th, sh, _) in &knees {
                if th >= n_bones || sh >= n_bones {
                    return Err(format!("person {pi} knee bone index out of bounds"));
                }
                used[th] = true;
                used[sh] = true;
            }
            let max_ride_bone = n_bones + 2;
            for (si, s) in rig.strands.iter().enumerate() {
                let line = s.line();
                if line.len() < 2 || line.len() > MAX_NODES {
                    return Err(format!("person {pi} strand {si} node_len {} not in 2..={MAX_NODES}", line.len()));
                }
                if s.over().len() > MAX_OVER_JOINTS {
                    return Err(format!(
                        "person {pi} strand {si} crosses {} joints (max {MAX_OVER_JOINTS})",
                        s.over().len()
                    ));
                }
                for &(_, ride) in line {
                    for &(b, w) in &ride {
                        let bu = usize::from(b);
                        if bu >= max_ride_bone {
                            return Err(format!("person {pi} strand {si} ride bone out of bounds"));
                        }
                        if w > 0.0 && bu < n_bones {
                            used[bu] = true;
                        }
                    }
                }
            }
            let active_bones: Vec<usize> = (0..n_bones).filter(|&b| used[b]).collect();
            if active_bones.len() > MAX_ACTIVE_BONES {
                return Err(format!(
                    "person {pi} requires {} active strand bones (max {MAX_ACTIVE_BONES})",
                    active_bones.len()
                ));
            }
            max_active_bones = max_active_bones.max(active_bones.len());
            let rig_id = unique_rigs.len() as u32;
            unique_rigs.push((tid, flesh, active_bones));
            rig_ids.push(rig_id);
        }

        let n_active_bones = max_active_bones;
        let active_map_v4 = n_active_bones.div_ceil(4);
        let head_v4_off = RIG_HEADER_V4 + 3 * n_active_bones + active_map_v4;
        let rig_v4_stride = head_v4_off + n_bones;

        // Pass 2: build compact per-rig static buffers with exact 3x4 undo affines & f32 weights.
        let mut rig_data: Vec<[u32; 4]> = Vec::with_capacity(unique_rigs.len() * rig_v4_stride);
        let mut strands_gpu: Vec<StrandGpuMeta> = Vec::with_capacity(unique_rigs.len() * n_strands);
        let mut nodes_gpu: Vec<StrandNodeGpu> = Vec::new();

        for (ri, &(tid, flesh, ref active_bones)) in unique_rigs.iter().enumerate() {
            let tpl = templates[tid as usize];
            let rig = &flesh.muscles.rig;
            let bones = tpl.anatomy.bones();
            let joints = rig.joints();
            let bodies = rig.bodies();
            let feet = rig.feet();
            let hands = rig.hands();
            let knees = rig.rig.knees();
            let undo = rig.rig.undo();

            for pair in feet.iter().chain(&hands) {
                if pair[0] >= n_bones || pair[1] >= n_bones {
                    return Err(format!("rig {ri} foot/hand bone index out of bounds"));
                }
            }
            for (bi, m) in bodies.iter().enumerate() {
                if m.from() >= n_bones || m.to() >= n_bones {
                    return Err(format!("rig {ri} body {bi} bone index out of bounds"));
                }
            }
            for (ji, j) in joints.iter().enumerate() {
                if j.bone() >= n_bones {
                    return Err(format!("rig {ri} joint {ji} bone index out of bounds"));
                }
            }

            let mut orig_to_active = vec![u16::MAX; n_bones];
            for (ai, &orig_b) in active_bones.iter().enumerate() {
                orig_to_active[orig_b] = ai as u16;
            }

            let base = rig_data.len();
            rig_data.resize(base + rig_v4_stride, [0u32; 4]);

            // Header 0..2: knees (stored with remapped active bone indices)
            for (ki, &(th, sh, kp)) in knees.iter().enumerate() {
                let th_a = u32::from(orig_to_active[th]);
                let sh_a = u32::from(orig_to_active[sh]);
                rig_data[base + ki] = [
                    kp.x.to_bits(),
                    kp.y.to_bits(),
                    kp.z.to_bits(),
                    th_a | (sh_a << 16),
                ];
            }
            // Header 2: feet and hands packed original bone pairs
            rig_data[base + 2] = [
                (feet[0][0] as u32) | ((feet[0][1] as u32) << 16),
                (feet[1][0] as u32) | ((feet[1][1] as u32) << 16),
                (hands[0][0] as u32) | ((hands[0][1] as u32) << 16),
                (hands[1][0] as u32) | ((hands[1][1] as u32) << 16),
            ];
            // Header 3: hand body indices for felt(hand)
            let h0_bi = bodies.iter().position(|m| m.from() == hands[0][0]).map_or(0xFFFF_u32, |i| i as u32);
            let h1_bi = bodies.iter().position(|m| m.from() == hands[1][0]).map_or(0xFFFF_u32, |i| i as u32);
            rig_data[base + 3] = [h0_bi, h1_bi, 0, 0];

            // Header 4..20: body pieces
            for (mb, m) in bodies.iter().enumerate() {
                rig_data[base + 4 + mb] = [
                    m.share().to_bits(),
                    m.at().to_bits(),
                    m.from() as u32,
                    m.to() as u32,
                ];
            }
            // Header 20..36: joint descriptors & Header 36..68: 256-bit beyond masks
            for (k, j) in joints.iter().enumerate() {
                let (bends_bone, bends_code) = match k.checked_sub(1).map(|d| (d % 6, d / 6)) {
                    Some((4, _)) => (joints[k - 1].bone() as u32, 1u32), // knee: +X
                    Some((1, 0)) => (joints[k - 1].bone() as u32, 2u32), // left elbow: -Y
                    Some((1, _)) => (joints[k - 1].bone() as u32, 3u32), // right elbow: +Y
                    _ => (0u32, 0u32),
                };
                rig_data[base + 20 + k] = [j.bone() as u32, bends_bone, bends_code, 0];

                let mut words = [0u32; 8];
                for (b, &val) in j.beyond().iter().enumerate().take(n_bones) {
                    if val > 0.5 {
                        words[b >> 5] |= 1u32 << (b & 31);
                    }
                }
                rig_data[base + 36 + k * 2] = [words[0], words[1], words[2], words[3]];
                rig_data[base + 36 + k * 2 + 1] = [words[4], words[5], words[6], words[7]];
            }

            // Active bone exact 3x4 undo rows (planar for coalesced loads) + active->orig bone map
            let act_map_base = base + RIG_HEADER_V4 + 3 * n_active_bones;
            for ai in 0..n_active_bones {
                let orig_b = active_bones.get(ai).copied().unwrap_or(0);
                let u = undo[orig_b];
                let m = u.matrix3;
                let t = u.translation;
                rig_data[base + RIG_HEADER_V4 + ai] = [
                    m.x_axis.x.to_bits(),
                    m.y_axis.x.to_bits(),
                    m.z_axis.x.to_bits(),
                    t.x.to_bits(),
                ];
                rig_data[base + RIG_HEADER_V4 + n_active_bones + ai] = [
                    m.x_axis.y.to_bits(),
                    m.y_axis.y.to_bits(),
                    m.z_axis.y.to_bits(),
                    t.y.to_bits(),
                ];
                rig_data[base + RIG_HEADER_V4 + 2 * n_active_bones + ai] = [
                    m.x_axis.z.to_bits(),
                    m.y_axis.z.to_bits(),
                    m.z_axis.z.to_bits(),
                    t.z.to_bits(),
                ];
                rig_data[act_map_base + (ai >> 2)][ai & 3] = orig_b as u32;
            }

            // Full skeleton rest_head array (indexed by original bone index)
            for (b, bone) in bones.iter().enumerate() {
                let h = bone.head;
                rig_data[base + head_v4_off + b] = [
                    h[0].to_bits(),
                    h[1].to_bits(),
                    h[2].to_bits(),
                    0,
                ];
            }

            // Strands and nodes (remapped bone indices + exact f32 weights)
            for (si, s) in rig.strands.iter().enumerate() {
                if s.group >= MUSCLE_GROUPS.len() || s.side > 1 {
                    return Err(format!("rig {ri} strand {si} invalid group/side"));
                }
                let mut over_mask = 0u32;
                for &j in s.over() {
                    if j >= n_joints {
                        return Err(format!("rig {ri} strand {si} over joint {j} >= {n_joints}"));
                    }
                    over_mask |= 1u32 << j;
                }
                let gname = MUSCLE_GROUPS[s.group];
                let is_triceps = u32::from(s.name.contains("triceps brachii"));
                let is_lats = u32::from(gname == "lats");
                let scap_role: u32 = match gname {
                    "delts" => 1,
                    "pecs" => 2,
                    "traps" => 3,
                    "serratus" => 4,
                    _ => 0,
                };
                let flags_group_side = (s.group as u32)
                    | ((s.side as u32) << 8)
                    | (u32::from(s.wraps()) << 9)
                    | (is_triceps << 10)
                    | (is_lats << 11)
                    | (scap_role << 12);

                let line = s.line();
                let node_start = u32::try_from(nodes_gpu.len()).map_err(|_| "node buffer overflow")?;
                strands_gpu.push(StrandGpuMeta {
                    node_start,
                    node_len: line.len() as u32,
                    over_mask,
                    flags_group_side,
                    length: s.length,
                    belly: s.belly,
                    strength: s.strength,
                    _pad: 0.0,
                });

                for &(pos, ride) in line {
                    let mut far_vals = [0.0f32; MAX_JOINTS];
                    for (k, j) in joints.iter().enumerate() {
                        let beyond = j.beyond();
                        let far: f32 = ride
                            .iter()
                            .map(|&(b, w)| beyond.get(usize::from(b)).copied().unwrap_or(0.0) * w)
                            .sum();
                        far_vals[k] = far.clamp(0.0, 1.0);
                    }
                    let far_u16 = std::array::from_fn(|pair| {
                        pack_unorm16x2(far_vals[pair * 2], far_vals[pair * 2 + 1])
                    });
                    let mut mapped_b = [0u16; 4];
                    for slot in 0..4 {
                        let (orig_b, w) = ride[slot];
                        if w <= 0.0 {
                            mapped_b[slot] = 0;
                        } else {
                            let bu = usize::from(orig_b);
                            mapped_b[slot] = if bu == n_bones {
                                n_active_bones as u16
                            } else if bu == n_bones + 1 {
                                (n_active_bones + 1) as u16
                            } else {
                                orig_to_active[bu]
                            };
                        }
                    }
                    nodes_gpu.push(StrandNodeGpu {
                        pos: pos.to_array(),
                        bones_u8: pack_bones(mapped_b),
                        w: [ride[0].1, ride[1].1, ride[2].1, ride[3].1],
                        far_u16,
                    });
                }
            }
        }

        // Build Pass 2 CSR tension projection tables (deduplicated by (Flesh, ModalJiggle) pointer).
        let has_modals = modals.is_some();
        let mut unique_tmap_keys: Vec<(&Flesh, &ModalJiggle, [[u32; 2]; MODAL_COUNT])> = Vec::new();
        let mut unique_tmaps: Vec<PersonTensionMap> = Vec::new();
        let mut tmap_ids: Vec<usize> = Vec::with_capacity(fleshes.len());
        let mut t_mode_ranges: Vec<[u32; 2]> = Vec::with_capacity(fleshes.len() * MODAL_COUNT);
        let mut t_entries: Vec<TensionEntry> = Vec::new();

        if let Some(ms) = modals {
            for (&flesh, &mj) in fleshes.iter().zip(ms.iter()) {
                if let Some(existing) = unique_tmap_keys
                    .iter()
                    .position(|&(f, m, _)| std::ptr::eq(f, flesh) && std::ptr::eq(m, mj))
                {
                    tmap_ids.push(existing);
                    t_mode_ranges.extend_from_slice(&unique_tmap_keys[existing].2);
                    continue;
                }
                let tmap = PersonTensionMap::from_flesh_and_modal(mj, flesh);
                let mut ranges = [[0u32; 2]; MODAL_COUNT];
                for (mi, entries) in tmap.modes.iter().enumerate() {
                    let start = u32::try_from(t_entries.len()).map_err(|_| "tension entry overflow")?;
                    for &(si, coeff) in entries {
                        t_entries.push(TensionEntry { strand: u32::from(si), coeff });
                    }
                    ranges[mi] = [start, entries.len() as u32];
                }
                let tidx = unique_tmaps.len();
                unique_tmaps.push(tmap);
                unique_tmap_keys.push((flesh, mj, ranges));
                tmap_ids.push(tidx);
                t_mode_ranges.extend_from_slice(&ranges);
            }
        } else {
            t_mode_ranges.resize(fleshes.len() * MODAL_COUNT, [0u32; 2]);
        }
        if t_entries.is_empty() {
            t_entries.push(TensionEntry::default());
        }

        let total_b = u64::from(n_people) * n_bones as u64;
        let total_bodies = u64::from(n_people) * n_bodies as u64;
        let total_s = u64::from(n_people) * n_strands as u64;
        let total_m = u64::from(n_people) * MODAL_COUNT as u64;

        let ro = wgpu::BufferUsages::STORAGE;
        let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let unif = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;

        let uniform_buf = make_buf(device, "mm_uniforms", size_of::<MuscleReadUniforms>() as u64, unif);
        let pctrl_buf = make_buf(
            device,
            "mm_pctrl",
            u64::from(n_people) * size_of::<PersonReadCtrl>() as u64,
            ro | wgpu::BufferUsages::COPY_DST,
        );
        let bones_buf = make_buf(
            device,
            "mm_bones",
            total_b * size_of::<BoneAffine>() as u64,
            ro | wgpu::BufferUsages::COPY_DST,
        );
        let rig_data_buf = make_buf_init(device, "mm_rig_data", ro, &rig_data);
        let strands_buf = make_buf_init(device, "mm_strands", ro, &strands_gpu);
        let nodes_buf = make_buf_init(device, "mm_nodes", ro, &nodes_gpu);
        let body_state_buf = make_buf_init(
            device,
            "mm_body_state",
            rw,
            &vec![BodyMassState::default(); total_bodies as usize],
        );
        let state_buf = make_buf_init(
            device,
            "mm_state",
            rw,
            &vec![[0.0f32; 4]; total_s as usize],
        );
        let thick_buf = make_buf_init(
            device,
            "mm_thick_out",
            rw,
            &vec![0.0f32; total_s as usize],
        );
        let mode_ranges_buf = make_buf_init(device, "mm_mode_ranges", ro, &t_mode_ranges);
        let entries_buf = make_buf_init(device, "mm_t_entries", ro, &t_entries);
        let tense_buf = make_buf_init(
            device,
            "mm_tense_out",
            rw,
            &vec![0.0f32; total_m as usize],
        );

        let rb_usage = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;
        let readback_state_buf = make_buf(device, "mm_rb_state", total_s * 16, rb_usage);
        let readback_thick_buf = make_buf(device, "mm_rb_thick", total_s * 4, rb_usage);
        let readback_tense_buf = make_buf(device, "mm_rb_tense", total_m * 4, rb_usage);

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("muscles_read_gpu_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SRC.into()),
        });

        let (bgl_read, pipe_read) = make_pipe(
            device,
            &module,
            "muscles_read_step",
            &[
                ube(0),
                sbe(1, true),
                sbe(2, true),
                sbe(3, true),
                sbe(4, true),
                sbe(5, true),
                sbe(6, false),
                sbe(7, false),
                sbe(8, false),
            ],
        );
        let (bgl_tense, pipe_tense) = make_pipe(
            device,
            &module,
            "muscles_project_tension",
            &[ube(0), sbe(1, true), sbe(2, true), sbe(3, true), sbe(4, false)],
        );

        let mk_bg = |label: &str, layout: &wgpu::BindGroupLayout, bufs: &[&wgpu::Buffer]| {
            let entries: Vec<_> = bufs
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
        };
        let bg_read = mk_bg(
            "mm_read_bg",
            &bgl_read,
            &[
                &uniform_buf,
                &pctrl_buf,
                &bones_buf,
                &rig_data_buf,
                &strands_buf,
                &nodes_buf,
                &body_state_buf,
                &state_buf,
                &thick_buf,
            ],
        );
        let bg_tense = mk_bg(
            "mm_tense_bg",
            &bgl_tense,
            &[&uniform_buf, &state_buf, &mode_ranges_buf, &entries_buf, &tense_buf],
        );

        let has_ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (ts_query_set, ts_resolve_buf, ts_readback_buf) = if has_ts {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("mm_ts"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            });
            let res = make_buf(device, "mm_ts_res", 16, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
            let rb = make_buf(device, "mm_ts_rb", 16, rb_usage);
            (Some(qs), Some(res), Some(rb))
        } else {
            (None, None, None)
        };

        Ok(Self {
            n_people,
            n_strands: n_strands as u32,
            n_bones: n_bones as u32,
            n_active_bones: n_active_bones as u32,
            n_joints: n_joints as u32,
            n_bodies: n_bodies as u32,
            rig_v4_stride: rig_v4_stride as u32,
            head_v4_off: head_v4_off as u32,
            has_modals,
            adapter_name: String::new(),
            rig_ids,
            weights_n,
            pending_reset: vec![0; n_people as usize],
            tmap_ids,
            unique_tmaps,
            uniform_buf,
            pctrl_buf,
            bones_buf,
            state_buf,
            thick_buf,
            tense_buf,
            readback_state_buf,
            readback_thick_buf,
            readback_tense_buf,
            ts_query_set,
            ts_resolve_buf,
            ts_readback_buf,
            pctrl_stage: vec![PersonReadCtrl::default(); n_people as usize],
            bones_stage: vec![BoneAffine::default(); total_b as usize],
            pipe_read,
            pipe_tense,
            bg_read,
            bg_tense,
        })
    }

    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    #[must_use]
    pub fn n_people(&self) -> u32 {
        self.n_people
    }

    #[must_use]
    pub fn n_strands(&self) -> u32 {
        self.n_strands
    }

    #[must_use]
    pub fn n_bones(&self) -> u32 {
        self.n_bones
    }

    /// Bytes uploaded to GPU per frame (bone affines + per-person controls + uniform).
    #[must_use]
    pub fn upload_bytes_per_frame(&self) -> u64 {
        let bones = u64::from(self.n_people) * u64::from(self.n_bones) * size_of::<BoneAffine>() as u64;
        let pctrl = u64::from(self.n_people) * size_of::<PersonReadCtrl>() as u64;
        bones + pctrl + size_of::<MuscleReadUniforms>() as u64
    }

    /// GPU-resident `thickness - 1.0` buffer (`n_people * n_strands` `f32`s),
    /// ready to bind directly into [`crate::ResidentFleshBatchGpu`].
    #[must_use]
    pub fn thick_buffer(&self) -> &wgpu::Buffer {
        &self.thick_buf
    }

    /// GPU-resident projected modal tension buffer (`n_people * MODAL_COUNT` `f32`s),
    /// ready to bind directly into [`crate::ResidentFleshBatchGpu`].
    #[must_use]
    pub fn tense_buffer(&self) -> &wgpu::Buffer {
        &self.tense_buf
    }

    /// GPU-resident full muscle states (`vec4<f32>(stretch, effort, thickness, 0.0)` per strand).
    #[must_use]
    pub fn state_buffer(&self) -> &wgpu::Buffer {
        &self.state_buf
    }

    /// GPU-resident per-person row-major `3×4` bone affines (`n_people * n_bones * 48 B`),
    /// ready to bind directly into [`crate::ResidentFleshBatchGpu::attach_gpu_affine_buffers`].
    #[must_use]
    pub fn bone_affines_buffer(&self) -> &wgpu::Buffer {
        &self.bones_buf
    }

    /// GPU-resident per-person control buffer (`n_people * 288 B`; `place_c0/c1/c2` at `vec4`
    /// indices `0..3` per person), ready to bind directly into
    /// [`crate::ResidentFleshBatchGpu::attach_gpu_affine_buffers`].
    #[must_use]
    pub fn pctrl_buffer(&self) -> &wgpu::Buffer {
        &self.pctrl_buf
    }

    /// Queues a reset for `person` on the next frame.
    pub fn reset_person(&mut self, person: usize) {
        assert!(person < self.n_people as usize, "person index out of bounds");
        self.pending_reset[person] = 1;
    }

    /// Queues a reset for all people on the next frame.
    pub fn reset_all(&mut self) {
        self.pending_reset.fill(1);
    }

    /// Reference CPU projection of `states` through `person`'s [`PersonTensionMap`] (for tests/parity).
    #[must_use]
    pub fn project_tension_cpu(&self, person: usize, states: &[MuscleState]) -> [f32; MODAL_COUNT] {
        assert!(person < self.n_people as usize, "person index out of bounds");
        assert_eq!(states.len(), self.n_strands as usize, "strand count mismatch");
        if !self.has_modals {
            return [0.0; MODAL_COUNT];
        }
        let tmap = &self.unique_tmaps[self.tmap_ids[person]];
        std::array::from_fn(|mi| {
            tmap.modes[mi].iter().map(|&(si, coeff)| coeff * states[usize::from(si)].effort).sum()
        })
    }

    /// Uploads per-frame bone affines, placements, controls, and uniforms without submitting.
    /// Pair with [`Self::encode_step`] to chain into a shared `CommandEncoder` alongside `ResidentFleshBatchGpu`.
    pub fn prepare_frame(&mut self, queue: &wgpu::Queue, frames: &[MuscleGpuFrame<'_>], dt: f32) {
        assert_eq!(frames.len(), self.n_people as usize, "frame count mismatch");
        let nb = self.n_bones as usize;
        for (p, f) in frames.iter().enumerate() {
            assert_eq!(f.mats.len(), nb, "person {p} bone matrix count mismatch");
            let b_base = p * nb;
            for (bi, m) in f.mats.iter().enumerate() {
                self.bones_stage[b_base + bi] = affine_to_gpu(m);
            }
            let pm = f.place.matrix3;
            let pt = f.place.translation;
            let inv = f.place.inverse().matrix3;
            let reset_req = f.reset || (std::mem::take(&mut self.pending_reset[p]) != 0);
            let (has_load, has_feet, load_h_f, brace) = match f.drive.load {
                Some(ld) => {
                    let (hf, fs) = match ld.feet {
                        Some(fv) => (true, fv),
                        None => (false, [0.0, 0.0]),
                    };
                    (true, hf, [ld.hands[0], ld.hands[1], fs[0], fs[1]], ld.brace)
                }
                None => (false, false, [0.0; 4], 0.0),
            };
            let flags = u32::from(has_load) | (u32::from(has_feet) << 1) | (u32::from(reset_req) << 2);
            let mut flex_v4 = [[0.0f32; 4]; 9];
            for g in 0..MUSCLE_GROUPS.len() {
                for s in 0..2 {
                    let idx = g * 2 + s;
                    flex_v4[idx >> 2][idx & 3] = f.drive.flex[g][s];
                }
            }
            self.pctrl_stage[p] = PersonReadCtrl {
                place_c0: [pm.x_axis.x, pm.x_axis.y, pm.x_axis.z, pt.x],
                place_c1: [pm.y_axis.x, pm.y_axis.y, pm.y_axis.z, pt.y],
                place_c2: [pm.z_axis.x, pm.z_axis.y, pm.z_axis.z, pt.z],
                inv_c0: [inv.x_axis.x, inv.x_axis.y, inv.x_axis.z, 0.0],
                inv_c1: [inv.y_axis.x, inv.y_axis.y, inv.y_axis.z, 0.0],
                inv_c2: [inv.z_axis.x, inv.z_axis.y, inv.z_axis.z, 0.0],
                load_h_f,
                load_misc: [brace, self.weights_n[p], 0.0, 0.0],
                ctrl_u: [self.rig_ids[p], flags, 0, 0],
                flex: flex_v4,
            };
        }
        queue.write_buffer(&self.pctrl_buf, 0, bytemuck::cast_slice(&self.pctrl_stage));
        queue.write_buffer(&self.bones_buf, 0, bytemuck::cast_slice(&self.bones_stage));
        let u = MuscleReadUniforms {
            n_people: self.n_people,
            n_strands: self.n_strands,
            n_bones: self.n_bones,
            n_active_bones: self.n_active_bones,
            n_joints: self.n_joints,
            n_bodies: self.n_bodies,
            rig_v4_stride: self.rig_v4_stride,
            head_v4_off: self.head_v4_off,
            n_modes: MODAL_COUNT as u32,
            has_modals: u32::from(self.has_modals),
            dt,
            inv_dt: if dt != 0.0 { 1.0 / dt } else { 0.0 },
            share_even: if dt > 0.0 { 1.0 - (-dt / EVEN).exp() } else { 0.0 },
            use_pace: 1,
            _pad0: 0,
            _pad1: 0,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
    }

    /// Uploads frame inputs and dispatches both GPU passes (`muscles_read_step` + `muscles_project_tension`).
    pub fn step_mats(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frames: &[MuscleGpuFrame<'_>], dt: f32) {
        self.prepare_frame(queue, frames, dt);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("moving_muscles_gpu_step"),
        });
        self.encode_step(&mut enc);
        queue.submit([enc.finish()]);
    }

    /// Encodes both GPU compute passes into `encoder` (zero CPU readback).
    pub fn encode_step(&self, encoder: &mut wgpu::CommandEncoder) {
        let ts_writes = self.ts_query_set.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("moving_muscles_gpu"),
            timestamp_writes: ts_writes,
        });
        pass.set_pipeline(&self.pipe_read);
        pass.set_bind_group(0, &self.bg_read, &[]);
        pass.dispatch_workgroups(self.n_people, 1, 1);

        pass.set_pipeline(&self.pipe_tense);
        pass.set_bind_group(0, &self.bg_tense, &[]);
        pass.dispatch_workgroups(self.n_people, 1, 1);
        drop(pass);
        if let (Some(qs), Some(res)) = (&self.ts_query_set, &self.ts_resolve_buf) {
            encoder.resolve_query_set(qs, 0..2, res, 0);
        }
    }

    /// Reads back the hardware GPU timestamp delta (ms) for the last encoded pass.
    pub fn read_last_gpu_ms(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f32> {
        let (res, rb) = (self.ts_resolve_buf.as_ref()?, self.ts_readback_buf.as_ref()?);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mm_ts_copy") });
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

    /// Reads back full `MuscleState`s for all people (`len == n_people * n_strands`).
    ///
    /// # Errors
    /// Fails if GPU buffer mapping fails.
    pub fn read_states(&self, device: &wgpu::Device, queue: &wgpu::Queue, out: &mut [MuscleState]) -> Result<(), String> {
        let total = (self.n_people * self.n_strands) as usize;
        assert_eq!(out.len(), total, "read_states output length mismatch");
        let bytes = (total as u64) * 16;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mm_rb_states") });
        enc.copy_buffer_to_buffer(&self.state_buf, 0, &self.readback_state_buf, 0, bytes);
        queue.submit([enc.finish()]);
        let slice = self.readback_state_buf.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        let data = slice.get_mapped_range().map_err(|e| e.to_string())?;
        let vec4s: &[[f32; 4]] = bytemuck::cast_slice(&data);
        for (dst, src) in out.iter_mut().zip(vec4s) {
            *dst = MuscleState { stretch: src[0], effort: src[1], thickness: src[2] };
        }
        drop(data);
        self.readback_state_buf.unmap();
        Ok(())
    }

    /// Reads back `thick_buffer` (`thickness - 1.0`, `len == n_people * n_strands`).
    ///
    /// # Errors
    /// Fails if GPU buffer mapping fails.
    pub fn read_thick(&self, device: &wgpu::Device, queue: &wgpu::Queue, out: &mut [f32]) -> Result<(), String> {
        let total = (self.n_people * self.n_strands) as usize;
        assert_eq!(out.len(), total, "read_thick output length mismatch");
        let bytes = (total as u64) * 4;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mm_rb_thick") });
        enc.copy_buffer_to_buffer(&self.thick_buf, 0, &self.readback_thick_buf, 0, bytes);
        queue.submit([enc.finish()]);
        let slice = self.readback_thick_buf.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        let data = slice.get_mapped_range().map_err(|e| e.to_string())?;
        let vals: &[f32] = bytemuck::cast_slice(&data);
        out.copy_from_slice(vals);
        drop(data);
        self.readback_thick_buf.unmap();
        Ok(())
    }

    /// Reads back `tense_buffer` (`len == n_people * MODAL_COUNT`).
    ///
    /// # Errors
    /// Fails if GPU buffer mapping fails.
    pub fn read_tense(&self, device: &wgpu::Device, queue: &wgpu::Queue, out: &mut [f32]) -> Result<(), String> {
        let total = self.n_people as usize * MODAL_COUNT;
        assert_eq!(out.len(), total, "read_tense output length mismatch");
        let bytes = (total as u64) * 4;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mm_rb_tense") });
        enc.copy_buffer_to_buffer(&self.tense_buf, 0, &self.readback_tense_buf, 0, bytes);
        queue.submit([enc.finish()]);
        let slice = self.readback_tense_buf.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        let data = slice.get_mapped_range().map_err(|e| e.to_string())?;
        let vals: &[f32] = bytemuck::cast_slice(&data);
        out.copy_from_slice(vals);
        drop(data);
        self.readback_tense_buf.unmap();
        Ok(())
    }

    /// Blocks until all submitted GPU work on `device` completes.
    pub fn wait_idle(&self, device: &wgpu::Device) {
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_to_gpu_guards_non_finite() {
        let id = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let ok = affine_to_gpu(&id);
        assert_eq!(ok.r0, id[0]);
        assert_eq!(ok.r1, id[1]);
        assert_eq!(ok.r2, id[2]);
        let mut nan = id;
        nan[0][3] = f32::NAN;
        let dn = affine_to_gpu(&nan);
        assert_eq!(dn.r0, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(dn.r1, [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(dn.r2, [0.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn person_read_ctrl_place_columns_layout() {
        let ctrl = PersonReadCtrl {
            place_c0: [1.0, 2.0, 3.0, 4.0],
            place_c1: [5.0, 6.0, 7.0, 8.0],
            place_c2: [9.0, 10.0, 11.0, 12.0],
            ..PersonReadCtrl::default()
        };
        let vec4s: &[[f32; 4]] = bytemuck::cast_slice(std::slice::from_ref(&ctrl));
        assert_eq!(vec4s.len(), PERSON_READ_CTRL_VEC4S);
        assert_eq!(vec4s[0], ctrl.place_c0);
        assert_eq!(vec4s[1], ctrl.place_c1);
        assert_eq!(vec4s[2], ctrl.place_c2);
    }
}
