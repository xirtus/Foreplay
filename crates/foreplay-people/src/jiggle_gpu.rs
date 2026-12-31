// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Batched GPU compute solver for [`Jiggle`] on `wgpu` (Metal, Vulkan, DX12, WebGPU).
//!
//! Runs `N` people through the exact same physics, substepping (`TICK = 1/240 s`),
//! breast hanging springs, creep, and volume-preserving swell as [`Jiggle::step`],
//! sharing one read-only CSR neighbour topology across the entire crowd and staying
//! within `wgpu::Limits::default()` (`<= 8` storage buffers per shader pass).
//!
//! Layout optimizations (zero physics change):
//! - Packed `f16` `VertStatic` (`16 B/v`), `u8x4 + unorm16x4` `VertRide` (`16 B/v`),
//!   `f16` `beside_k` (`2 B/edge`), and `32 B/v` `FrameVert` (`goal`/`stiff` kept in `f32`).
//! - Dynamic `off` / `vel` / `pace` / `last` / `speed` / `creep` remain exact `f32`.
//! - Indirect `apply_cut` dispatch (`0` workgroups on normal frames), ping-pong `apply_cut_{a,b}`
//!   (no `off_b -> off_a` copy), and split `PersonCtrl` / `PersonState` (1 `write_buffer` / frame,
//!   zero cross-workgroup races).

use crate::jiggle::{CREEP_TIME, Jiggle, JiggleControls, SLACK_SOFT, TICK};
use bytemuck::{Pod, Zeroable};
use foreplay_anatomy::pose::Affine;
use foreplay_skin::BodyMotion;

const MAX_TICK_SLOTS: u32 = 64;
const UNIFORM_STRIDE: u64 = 256;
const WGSL_SRC: &str = include_str!("../shaders/jiggle.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct Uniforms {
    n_people: u32,
    n_verts: u32,
    n_bones: u32,
    n_edges: u32,
    edges_u32: u32,
    wg_v: u32,
    dt: f32,
    inv_dt: f32,
    max_ticks: u32,
    tick_idx: u32,
    creep_back: f32,
    _pad0: u32,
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
    has_tension: u32,
    reset_req: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct PersonState {
    left: f32,
    started: u32,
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
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct VertStatic {
    params_p: [u32; 2],
    norm_breath_p: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct VertRide {
    bones_u8: u32,
    _pad: u32,
    w01: u32,
    w23: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct PrevFrame {
    last: [f32; 4],
    speed: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct VelPace {
    vel: [f32; 4],
    pace: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ShareEntry {
    vert: u32,
    weight: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct HangState {
    share_start: u32,
    share_len: u32,
    depth: f32,
    stiffness: f32,
    off: [f32; 4],
    vel: [f32; 4],
    trail: [f32; 4],
    trail_vel: [f32; 4],
    mean_pull: [f32; 4],
    mean_up: [f32; 4],
    mean_out: [f32; 4],
    mean_support: f32,
    weight_sum: f32,
    _pad0: f32,
    _pad1: f32,
}

const _: () = assert!(size_of::<Uniforms>() == 48);
const _: () = assert!(size_of::<PersonCtrl>() == 32);
const _: () = assert!(size_of::<PersonState>() == 48);
const _: () = assert!(size_of::<VertStatic>() == 16);
const _: () = assert!(size_of::<VertRide>() == 16);
const _: () = assert!(size_of::<PrevFrame>() == 32);
const _: () = assert!(size_of::<VelPace>() == 32);
const _: () = assert!(size_of::<ShareEntry>() == 8);
const _: () = assert!(size_of::<HangState>() == 144);

/// One person's per-frame inputs for [`JiggleBatchGpu::step`].
pub struct JiggleFrame<'a> {
    pub mats: &'a [Affine],
    pub skin: &'a [[f32; 3]],
    pub tension: Option<&'a [f32]>,
    pub motion: BodyMotion,
    pub controls: JiggleControls,
}

struct Pipelines {
    prep_bones: wgpu::ComputePipeline,
    prep_verts: wgpu::ComputePipeline,
    check_cut: wgpu::ComputePipeline,
    apply_cut: wgpu::ComputePipeline,
    hang_prep: wgpu::ComputePipeline,
    hang_step: wgpu::ComputePipeline,
    tick_substep: wgpu::ComputePipeline,
    rise_gather: wgpu::ComputePipeline,
    rise_smooth: wgpu::ComputePipeline,
    commit_prev: wgpu::ComputePipeline,
    commit_person: wgpu::ComputePipeline,
    finalize_out: wgpu::ComputePipeline,
    hang_swing: wgpu::ComputePipeline,
}

struct BindGroups {
    prep_bones: wgpu::BindGroup,
    prep_verts: wgpu::BindGroup,
    check_cut: wgpu::BindGroup,
    apply_cut_a: wgpu::BindGroup,
    apply_cut_b: wgpu::BindGroup,
    hang_prep: wgpu::BindGroup,
    hang_step: wgpu::BindGroup,
    tick_a_to_b: wgpu::BindGroup,
    tick_b_to_a: wgpu::BindGroup,
    rise_gather_a: wgpu::BindGroup,
    rise_gather_b: wgpu::BindGroup,
    rise_smooth_a_to_b: wgpu::BindGroup,
    rise_smooth_b_to_a: wgpu::BindGroup,
    commit_prev: wgpu::BindGroup,
    commit_person: wgpu::BindGroup,
    finalize_out_a: wgpu::BindGroup,
    finalize_out_b: wgpu::BindGroup,
    hang_swing: wgpu::BindGroup,
}

/// Batched GPU `Jiggle` solver for `n_people` bodies sharing one mesh topology.
pub struct JiggleBatchGpu {
    n_people: u32,
    n_verts: u32,
    n_bones: u32,
    n_edges: u32,
    edges_u32: u32,
    /// Which `off` buffer holds the latest state (`false` => `off_a`, `true` => `off_b`).
    off_is_b: bool,
    /// Conservative upper bound on `left` across the batch, for choosing `max_ticks`.
    max_left: f32,
    /// Per-person pending reset request (consumed on next `step()`).
    pending_reset: Vec<u32>,

    uniform_buf: wgpu::Buffer,
    tick_uniform_buf: wgpu::Buffer,
    indirect_buf: wgpu::Buffer,
    person_ctrl_buf: wgpu::Buffer,
    mats_buf: wgpu::Buffer,
    skin_buf: wgpu::Buffer,
    tension_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    static_buf: wgpu::Buffer,
    has_timestamp_query: bool,
    ts_query_set: Option<wgpu::QuerySet>,
    ts_resolve_buf: Option<wgpu::Buffer>,
    ts_readback_buf: Option<wgpu::Buffer>,

    ctrl_stage: Vec<PersonCtrl>,
    mats_stage: Vec<[f32; 4]>,
    skin_stage: Vec<[f32; 4]>,
    tension_stage: Vec<f32>,
    tick_uniform_stage: Vec<u8>,
    static_stage: Vec<VertStatic>,

    pipes: Pipelines,
    bgs: BindGroups,
}

/// IEEE-754 binary32 -> binary16 (round to nearest, ties to even), clamped to finite `f16` range.
fn f32_to_f16(x: f32) -> u16 {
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
        let rounded = (m + half + ((m >> shift) & 1) - 1) >> shift;
        return sign | (rounded as u16);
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
}

fn pack_f16x2(a: f32, b: f32) -> u32 {
    u32::from(f32_to_f16(a)) | (u32::from(f32_to_f16(b)) << 16)
}

fn pack_unorm16x2(a: f32, b: f32) -> u32 {
    let qa = (a.clamp(0.0, 1.0) * 65535.0).round() as u32;
    let qb = (b.clamp(0.0, 1.0) * 65535.0).round() as u32;
    qa | (qb << 16)
}

fn pack_vert_static(fat: f32, muscle: f32, loose: f32, support: f32, n: [f32; 3], breath: f32) -> VertStatic {
    VertStatic {
        params_p: [pack_f16x2(fat, muscle), pack_f16x2(loose, support)],
        norm_breath_p: [pack_f16x2(n[0], n[1]), pack_f16x2(n[2], breath)],
    }
}

fn pack_person_ctrl(
    controls: JiggleControls,
    motion: BodyMotion,
    has_tension: bool,
    reset_req: bool,
) -> PersonCtrl {
    let slack_ctrl = controls.slack.clamp(0.0, 2.0);
    let firm = controls.firmness.max(0.05);
    PersonCtrl {
        amount: controls.amount,
        firmness: controls.firmness,
        air: controls.breath * motion.breath,
        slack_ctrl,
        even: 1.0 - (-TICK / controls.even.max(1e-6)).exp(),
        hang_firm: (firm * firm) / (1.0 + 0.5 * SLACK_SOFT * slack_ctrl),
        has_tension: u32::from(has_tension),
        reset_req: u32::from(reset_req),
    }
}

fn sbe(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn ube(binding: u32, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_pipe(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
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
        entry_point: Some(label),
        compilation_options: Default::default(),
        cache: None,
    });
    (bgl, pipe)
}

fn make_buf_init<T: Pod>(device: &wgpu::Device, label: &str, usage: wgpu::BufferUsages, data: &[T]) -> wgpu::Buffer {
    let raw = bytemuck::cast_slice(data);
    let size = (raw.len() as u64).max(16);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    {
        let mut view = buf.slice(..raw.len() as u64).get_mapped_range_mut().expect("mapped range");
        view.copy_from_slice(raw);
    }
    buf.unmap();
    buf
}

fn make_buf(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

fn checked_mul(a: u64, b: u64, name: &str) -> Result<u64, String> {
    a.checked_mul(b).ok_or_else(|| format!("size overflow for {name}"))
}

impl JiggleBatchGpu {
    /// Creates a headless high-performance `wgpu` device/queue (using `wgpu::Limits::default()`)
    /// and initializes a batched GPU solver for `jiggles`.
    ///
    /// # Errors
    /// Returns an error if no compatible GPU adapter or device is available, or if `jiggles` fails validation.
    pub fn new_headless(jiggles: &[&Jiggle]) -> Result<(wgpu::Device, wgpu::Queue, Self), String> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("no GPU adapter: {e}"))?;
        let want_ts = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("foreplay-people-jiggle-gpu"),
            required_features: if want_ts {
                wgpu::Features::TIMESTAMP_QUERY
            } else {
                wgpu::Features::empty()
            },
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| format!("request_device failed: {e}"))?;
        let batch = Self::new(&device, &queue, jiggles)?;
        Ok((device, queue, batch))
    }

    /// Initializes a batched GPU solver from existing CPU [`Jiggle`] instances on a caller-provided device.
    /// All instances must share the exact same vertex count, bone count, and neighbour topology
    /// (`from` offsets AND `beside` vertex indices), with `n_bones <= 255` and disjoint hang vertex lists.
    ///
    /// # Errors
    /// Returns an error if `jiggles` is empty, has zero verts/bones, mismatched topology,
    /// overlapping hang vertices, or exceeds device buffer / workgroup limits.
    pub fn new(device: &wgpu::Device, _queue: &wgpu::Queue, jiggles: &[&Jiggle]) -> Result<Self, String> {
        let first = *jiggles.first().ok_or("jiggles slice must not be empty")?;
        let n_people_u64 = jiggles.len() as u64;
        let n_verts_u64 = first.fat.len() as u64;
        let n_bones_u64 = first.stand.len() as u64;
        let n_edges_u64 = first.beside.len() as u64;
        if n_verts_u64 == 0 || n_bones_u64 == 0 {
            return Err("jiggle must have non-zero vertices and bones".into());
        }
        if n_bones_u64 > 255 {
            return Err(format!("GPU packed bone indices require n_bones <= 255, got {n_bones_u64}"));
        }
        let n_people = u32::try_from(n_people_u64).map_err(|_| "too many people")?;
        let n_verts = u32::try_from(n_verts_u64).map_err(|_| "too many vertices")?;
        let n_bones = u32::try_from(n_bones_u64).map_err(|_| "too many bones")?;
        let n_edges = u32::try_from(n_edges_u64).map_err(|_| "too many edges")?;
        let edges_u32 = n_edges.div_ceil(2);

        let total_v_u64 = checked_mul(n_people_u64, n_verts_u64, "total_v")?;
        let total_b_u64 = checked_mul(n_people_u64, n_bones_u64, "total_b")?;
        let total_eu32_u64 = checked_mul(n_people_u64, u64::from(edges_u32), "total_edges_u32")?;
        let total_v = usize::try_from(total_v_u64).map_err(|_| "total_v overflows usize")?;
        let total_b = usize::try_from(total_b_u64).map_err(|_| "total_b overflows usize")?;
        let total_eu32 = usize::try_from(total_eu32_u64).map_err(|_| "total_edges overflows usize")?;

        // Validate shared topology (both `from` offsets AND `beside` neighbour vertex indices)
        // and disjointness/uniqueness of breast `Hang::share` lists.
        let ref_from = &first.from;
        let ref_beside = &first.beside;
        let mut hang_seen = vec![u32::MAX; n_verts as usize];
        for (pi, j) in jiggles.iter().enumerate() {
            if j.fat.len() != n_verts as usize
                || j.stand.len() != n_bones as usize
                || j.beside.len() != n_edges as usize
                || j.from != *ref_from
                || !j.beside.iter().zip(ref_beside).all(|(a, b)| a.0 == b.0)
            {
                return Err(format!("person {pi} does not share neighbour topology with person 0"));
            }
            for h in &j.hangs {
                for &(vert, _) in &h.share {
                    let vi = vert as usize;
                    if vi >= n_verts as usize {
                        return Err(format!("person {pi} hang vertex {vert} out of bounds"));
                    }
                    if hang_seen[vi] == pi as u32 {
                        return Err(format!("person {pi} has overlapping/duplicate hang vertex {vert}"));
                    }
                    hang_seen[vi] = pi as u32;
                }
            }
        }

        let topo_len_u64 = n_verts_u64
            .checked_add(1)
            .and_then(|x| x.checked_add(n_edges_u64))
            .ok_or("topo length overflow")?;
        let total_shares_u64: u64 = jiggles
            .iter()
            .flat_map(|j| j.hangs.iter())
            .map(|h| h.share.len() as u64)
            .sum();

        // Check ALL buffer sizes & workgroup counts against actual device limits.
        let limits = device.limits();
        let max_bind = limits.max_storage_buffer_binding_size;
        let max_buf = limits.max_buffer_size;
        let max_wg = limits.max_compute_workgroups_per_dimension;
        let check_buf = |name: &str, bytes: u64| -> Result<(), String> {
            if bytes > max_bind || bytes > max_buf {
                return Err(format!(
                    "{name} ({bytes} B) exceeds device limit (bind={max_bind}, buf={max_buf})"
                ));
            }
            Ok(())
        };
        check_buf("frame_vert_buf", checked_mul(total_v_u64, 32, "frame_vert")?)?;
        check_buf("prev/vel_pace", checked_mul(total_v_u64, 32, "prev_vel_pace")?)?;
        check_buf("bone_xform_buf", checked_mul(total_b_u64, 64, "bone_xform")?)?;
        check_buf("beside_k_buf", checked_mul(total_eu32_u64, 4, "beside_k")?)?;
        check_buf("topo_buf", checked_mul(topo_len_u64, 4, "topo")?)?;
        check_buf("hang_buf", checked_mul(checked_mul(n_people_u64, 2, "hangs")?, 144, "hang_buf")?)?;
        check_buf("share_buf", checked_mul(total_shares_u64.max(1), 8, "share_buf")?)?;

        let total_v_u32 = u32::try_from(total_v_u64).map_err(|_| "total_v overflows u32")?;
        let total_b_u32 = u32::try_from(total_b_u64).map_err(|_| "total_b overflows u32")?;
        let wg_v = total_v_u32.div_ceil(256);
        let wg_b = total_b_u32.div_ceil(64);
        let wg_p = n_people.div_ceil(64);
        let wg_h = n_people.checked_mul(2).ok_or("wg_h overflow")?;
        for (name, wg) in [("wg_v", wg_v), ("wg_b", wg_b), ("wg_p", wg_p), ("wg_h", wg_h)] {
            if wg > max_wg {
                return Err(format!("{name} ({wg}) exceeds max_compute_workgroups_per_dimension ({max_wg})"));
            }
        }

        // Pack shared CSR topology: [0..n_verts+1] = from, [n_verts+1..] = beside_j
        let mut topo = Vec::with_capacity(topo_len_u64 as usize);
        topo.extend_from_slice(&first.from);
        topo.extend(first.beside.iter().map(|&(idx, _)| idx));

        let mut static_stage = Vec::with_capacity(total_v);
        let mut rides = Vec::with_capacity(total_v);
        let mut stand = Vec::with_capacity(total_b);
        let mut beside_k = Vec::with_capacity(total_eu32);
        let mut off_init = Vec::with_capacity(total_v);
        let mut vp_init = Vec::with_capacity(total_v);
        let mut prev_init = Vec::with_capacity(total_v);
        let mut creep_init = Vec::with_capacity(total_v);
        let mut ctrl_stage = Vec::with_capacity(n_people as usize);
        let mut state_init = Vec::with_capacity(n_people as usize);
        let mut share_entries = Vec::with_capacity(total_shares_u64.max(1) as usize);
        let mut hang_states = Vec::with_capacity(n_people as usize * 2);
        let mut max_left = 0.0f32;

        for j in jiggles {
            max_left = max_left.max(j.left);
            let ctrl = pack_person_ctrl(j.controls, BodyMotion::default(), false, false);
            ctrl_stage.push(ctrl);
            state_init.push(PersonState {
                left: j.left,
                started: u32::from(j.started),
                cut: 0,
                update_cut: 0,
                n_ticks: 0,
                amount: ctrl.amount,
                slack_ctrl: ctrl.slack_ctrl,
                even: ctrl.even,
                hang_firm: ctrl.hang_firm,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
            for i in 0..n_verts as usize {
                let n = j.normals[i];
                static_stage.push(pack_vert_static(
                    j.fat[i],
                    j.muscle[i],
                    j.loose[i],
                    j.support[i],
                    [n.x, n.y, n.z],
                    j.breath[i],
                ));
                let (b, w) = j.rides[i];
                let bones_u8 = u32::from(b[0] as u8)
                    | (u32::from(b[1] as u8) << 8)
                    | (u32::from(b[2] as u8) << 16)
                    | (u32::from(b[3] as u8) << 24);
                rides.push(VertRide {
                    bones_u8,
                    _pad: 0,
                    w01: pack_unorm16x2(w[0], w[1]),
                    w23: pack_unorm16x2(w[2], w[3]),
                });
                let o = j.off[i];
                let v = j.vel[i];
                let p = j.pace[i];
                let l = j.last[i];
                let s = j.speed[i];
                let c = j.creep[i];
                off_init.push([o.x, o.y, o.z, 0.0]);
                vp_init.push(VelPace { vel: [v.x, v.y, v.z, 0.0], pace: [p.x, p.y, p.z, 0.0] });
                prev_init.push(PrevFrame { last: [l.x, l.y, l.z, 0.0], speed: [s.x, s.y, s.z, 0.0] });
                creep_init.push([c.x, c.y, c.z, 0.0]);
            }
            for s in &j.stand {
                stand.push([s.x, s.y, s.z, 0.0]);
            }
            let mut ei = 0usize;
            while ei < n_edges as usize {
                let k0 = j.beside[ei].1;
                let k1 = if ei + 1 < n_edges as usize { j.beside[ei + 1].1 } else { 0.0 };
                beside_k.push(pack_f16x2(k0, k1));
                ei += 2;
            }
            for h in &j.hangs {
                let share_start = share_entries.len() as u32;
                share_entries.extend(h.share.iter().map(|&(vert, weight)| ShareEntry { vert, weight }));
                let share_len = h.share.len() as u32;
                hang_states.push(HangState {
                    share_start,
                    share_len,
                    depth: h.depth,
                    stiffness: h.stiffness(),
                    off: [h.off.x, h.off.y, h.off.z, 0.0],
                    vel: [h.vel.x, h.vel.y, h.vel.z, 0.0],
                    trail: [h.trail.x, h.trail.y, h.trail.z, 0.0],
                    trail_vel: [h.trail_vel.x, h.trail_vel.y, h.trail_vel.z, 0.0],
                    ..HangState::default()
                });
            }
        }
        if share_entries.is_empty() {
            share_entries.push(ShareEntry::default());
        }

        let ro = wgpu::BufferUsages::STORAGE;
        let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let unif = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;

        let uniform_buf = make_buf(device, "jiggle_uniforms", size_of::<Uniforms>() as u64, unif);
        let tick_uniform_buf = make_buf(
            device,
            "jiggle_tick_uniforms",
            u64::from(MAX_TICK_SLOTS) * UNIFORM_STRIDE,
            unif,
        );
        let indirect_buf = make_buf_init(
            device,
            "jiggle_apply_cut_indirect",
            wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::STORAGE,
            &[0u32, 1u32, 1u32],
        );
        let person_ctrl_buf = make_buf_init(device, "jiggle_ctrl", ro, &ctrl_stage);
        let person_state_buf = make_buf_init(device, "jiggle_state", rw, &state_init);
        let mats_buf = make_buf(device, "jiggle_mats", total_b_u64 * 48, ro | wgpu::BufferUsages::COPY_DST);
        let stand_buf = make_buf_init(device, "jiggle_stand", ro, &stand);
        let bone_xform_buf = make_buf(device, "jiggle_bone_xform", total_b_u64 * 64, wgpu::BufferUsages::STORAGE);
        let skin_buf = make_buf(device, "jiggle_skin", total_v_u64 * 16, ro | wgpu::BufferUsages::COPY_DST);
        let static_buf = make_buf_init(device, "jiggle_static", ro, &static_stage);
        let ride_buf = make_buf_init(device, "jiggle_ride", ro, &rides);
        let tension_buf = make_buf(device, "jiggle_tension", total_v_u64 * 4, ro | wgpu::BufferUsages::COPY_DST);
        let frame_vert_buf = make_buf(device, "jiggle_fv", total_v_u64 * 32, wgpu::BufferUsages::STORAGE);
        let topo_buf = make_buf_init(device, "jiggle_topo", ro, &topo);
        let beside_k_buf = make_buf_init(device, "jiggle_bk", ro, &beside_k);
        let off_a = make_buf_init(device, "jiggle_off_a", rw, &off_init);
        let off_b = make_buf(device, "jiggle_off_b", total_v_u64 * 16, rw);
        let vel_pace_buf = make_buf_init(device, "jiggle_vp", rw, &vp_init);
        let prev_frame_buf = make_buf_init(device, "jiggle_prev", rw, &prev_init);
        let creep_buf = make_buf_init(device, "jiggle_creep", rw, &creep_init);
        let rise_a = make_buf(device, "jiggle_rise_a", total_v_u64 * 4, wgpu::BufferUsages::STORAGE);
        let rise_b = make_buf(device, "jiggle_rise_b", total_v_u64 * 4, wgpu::BufferUsages::STORAGE);
        let share_buf = make_buf_init(device, "jiggle_share", ro, &share_entries);
        let hang_buf = make_buf_init(device, "jiggle_hang", rw, &hang_states);
        let out_buf = make_buf(device, "jiggle_out", total_v_u64 * 16, rw);
        let readback_buf = make_buf(
            device,
            "jiggle_readback",
            total_v_u64 * 16,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jiggle_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SRC.into()),
        });

        let (bgl_pb, prep_bones) = make_pipe(device, &module, "prep_bones", &[ube(0, false), sbe(1, true), sbe(2, true), sbe(3, false)]);
        let (bgl_pv, prep_verts) = make_pipe(
            device,
            &module,
            "prep_verts",
            &[ube(0, false), sbe(1, true), sbe(2, true), sbe(3, true), sbe(4, true), sbe(5, true), sbe(6, true), sbe(7, false)],
        );
        let (bgl_cc, check_cut) = make_pipe(
            device,
            &module,
            "check_cut",
            &[ube(0, false), sbe(1, true), sbe(2, false), sbe(3, true), sbe(4, true), sbe(5, false)],
        );
        let (bgl_ac, apply_cut) = make_pipe(
            device,
            &module,
            "apply_cut",
            &[ube(0, false), sbe(1, true), sbe(2, true), sbe(3, true), sbe(4, false), sbe(5, false), sbe(6, false), sbe(7, false)],
        );
        let (bgl_hp, hang_prep) = make_pipe(
            device,
            &module,
            "hang_prep",
            &[ube(0, false), sbe(1, true), sbe(2, true), sbe(3, true), sbe(4, true), sbe(5, false)],
        );
        let (bgl_hs, hang_step) = make_pipe(
            device,
            &module,
            "hang_step",
            &[ube(0, false), sbe(1, true), sbe(2, true), sbe(3, true), sbe(4, true), sbe(5, true), sbe(6, false)],
        );
        let (bgl_tk, tick_substep) = make_pipe(
            device,
            &module,
            "tick_substep",
            &[ube(0, true), sbe(1, true), sbe(2, true), sbe(3, true), sbe(4, true), sbe(5, true), sbe(6, true), sbe(7, false), sbe(8, false)],
        );
        let (bgl_rg, rise_gather) = make_pipe(
            device,
            &module,
            "rise_gather",
            &[ube(0, false), sbe(1, true), sbe(2, true), sbe(3, true), sbe(4, false)],
        );
        let (bgl_rs, rise_smooth) = make_pipe(
            device,
            &module,
            "rise_smooth",
            &[ube(0, false), sbe(1, true), sbe(2, true), sbe(3, false)],
        );
        let (bgl_cp, commit_prev) = make_pipe(
            device,
            &module,
            "commit_prev",
            &[ube(0, false), sbe(1, true), sbe(2, true), sbe(3, false)],
        );
        let (bgl_cm, commit_person) = make_pipe(device, &module, "commit_person", &[ube(0, false), sbe(1, false)]);
        let (bgl_fo, finalize_out) = make_pipe(
            device,
            &module,
            "finalize_out",
            &[ube(0, false), sbe(1, true), sbe(2, true), sbe(3, true), sbe(4, true), sbe(5, true), sbe(6, true), sbe(7, false), sbe(8, false)],
        );
        let (bgl_hw, hang_swing) = make_pipe(
            device,
            &module,
            "hang_swing",
            &[ube(0, false), sbe(1, true), sbe(2, true), sbe(3, true), sbe(4, true), sbe(5, false)],
        );

        let bg = |label: &str, layout: &wgpu::BindGroupLayout, bufs: &[wgpu::BindingResource<'_>]| {
            let entries: Vec<_> = bufs
                .iter()
                .enumerate()
                .map(|(i, r)| wgpu::BindGroupEntry { binding: i as u32, resource: r.clone() })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
        };
        let tick_u_res = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &tick_uniform_buf,
            offset: 0,
            size: std::num::NonZeroU64::new(size_of::<Uniforms>() as u64),
        });

        let bgs = BindGroups {
            prep_bones: bg("pb", &bgl_pb, &[uniform_buf.as_entire_binding(), mats_buf.as_entire_binding(), stand_buf.as_entire_binding(), bone_xform_buf.as_entire_binding()]),
            prep_verts: bg(
                "pv",
                &bgl_pv,
                &[
                    uniform_buf.as_entire_binding(),
                    person_ctrl_buf.as_entire_binding(),
                    bone_xform_buf.as_entire_binding(),
                    skin_buf.as_entire_binding(),
                    static_buf.as_entire_binding(),
                    ride_buf.as_entire_binding(),
                    tension_buf.as_entire_binding(),
                    frame_vert_buf.as_entire_binding(),
                ],
            ),
            check_cut: bg(
                "cc",
                &bgl_cc,
                &[
                    uniform_buf.as_entire_binding(),
                    person_ctrl_buf.as_entire_binding(),
                    person_state_buf.as_entire_binding(),
                    prev_frame_buf.as_entire_binding(),
                    frame_vert_buf.as_entire_binding(),
                    indirect_buf.as_entire_binding(),
                ],
            ),
            apply_cut_a: bg(
                "ac_a",
                &bgl_ac,
                &[
                    uniform_buf.as_entire_binding(),
                    person_state_buf.as_entire_binding(),
                    frame_vert_buf.as_entire_binding(),
                    static_buf.as_entire_binding(),
                    off_a.as_entire_binding(),
                    vel_pace_buf.as_entire_binding(),
                    prev_frame_buf.as_entire_binding(),
                    creep_buf.as_entire_binding(),
                ],
            ),
            apply_cut_b: bg(
                "ac_b",
                &bgl_ac,
                &[
                    uniform_buf.as_entire_binding(),
                    person_state_buf.as_entire_binding(),
                    frame_vert_buf.as_entire_binding(),
                    static_buf.as_entire_binding(),
                    off_b.as_entire_binding(),
                    vel_pace_buf.as_entire_binding(),
                    prev_frame_buf.as_entire_binding(),
                    creep_buf.as_entire_binding(),
                ],
            ),
            hang_prep: bg(
                "hp",
                &bgl_hp,
                &[
                    uniform_buf.as_entire_binding(),
                    bone_xform_buf.as_entire_binding(),
                    ride_buf.as_entire_binding(),
                    static_buf.as_entire_binding(),
                    share_buf.as_entire_binding(),
                    hang_buf.as_entire_binding(),
                ],
            ),
            hang_step: bg(
                "hs",
                &bgl_hs,
                &[
                    uniform_buf.as_entire_binding(),
                    person_state_buf.as_entire_binding(),
                    frame_vert_buf.as_entire_binding(),
                    prev_frame_buf.as_entire_binding(),
                    vel_pace_buf.as_entire_binding(),
                    share_buf.as_entire_binding(),
                    hang_buf.as_entire_binding(),
                ],
            ),
            tick_a_to_b: bg(
                "tk_ab",
                &bgl_tk,
                &[
                    tick_u_res.clone(),
                    person_state_buf.as_entire_binding(),
                    topo_buf.as_entire_binding(),
                    beside_k_buf.as_entire_binding(),
                    frame_vert_buf.as_entire_binding(),
                    prev_frame_buf.as_entire_binding(),
                    off_a.as_entire_binding(),
                    off_b.as_entire_binding(),
                    vel_pace_buf.as_entire_binding(),
                ],
            ),
            tick_b_to_a: bg(
                "tk_ba",
                &bgl_tk,
                &[
                    tick_u_res,
                    person_state_buf.as_entire_binding(),
                    topo_buf.as_entire_binding(),
                    beside_k_buf.as_entire_binding(),
                    frame_vert_buf.as_entire_binding(),
                    prev_frame_buf.as_entire_binding(),
                    off_b.as_entire_binding(),
                    off_a.as_entire_binding(),
                    vel_pace_buf.as_entire_binding(),
                ],
            ),
            rise_gather_a: bg("rg_a", &bgl_rg, &[uniform_buf.as_entire_binding(), topo_buf.as_entire_binding(), frame_vert_buf.as_entire_binding(), off_a.as_entire_binding(), rise_a.as_entire_binding()]),
            rise_gather_b: bg("rg_b", &bgl_rg, &[uniform_buf.as_entire_binding(), topo_buf.as_entire_binding(), frame_vert_buf.as_entire_binding(), off_b.as_entire_binding(), rise_a.as_entire_binding()]),
            rise_smooth_a_to_b: bg("rs_ab", &bgl_rs, &[uniform_buf.as_entire_binding(), topo_buf.as_entire_binding(), rise_a.as_entire_binding(), rise_b.as_entire_binding()]),
            rise_smooth_b_to_a: bg("rs_ba", &bgl_rs, &[uniform_buf.as_entire_binding(), topo_buf.as_entire_binding(), rise_b.as_entire_binding(), rise_a.as_entire_binding()]),
            commit_prev: bg("cp", &bgl_cp, &[uniform_buf.as_entire_binding(), person_state_buf.as_entire_binding(), frame_vert_buf.as_entire_binding(), prev_frame_buf.as_entire_binding()]),
            commit_person: bg("cm", &bgl_cm, &[uniform_buf.as_entire_binding(), person_state_buf.as_entire_binding()]),
            finalize_out_a: bg(
                "fo_a",
                &bgl_fo,
                &[
                    uniform_buf.as_entire_binding(),
                    person_state_buf.as_entire_binding(),
                    static_buf.as_entire_binding(),
                    frame_vert_buf.as_entire_binding(),
                    off_a.as_entire_binding(),
                    vel_pace_buf.as_entire_binding(),
                    rise_b.as_entire_binding(),
                    creep_buf.as_entire_binding(),
                    out_buf.as_entire_binding(),
                ],
            ),
            finalize_out_b: bg(
                "fo_b",
                &bgl_fo,
                &[
                    uniform_buf.as_entire_binding(),
                    person_state_buf.as_entire_binding(),
                    static_buf.as_entire_binding(),
                    frame_vert_buf.as_entire_binding(),
                    off_b.as_entire_binding(),
                    vel_pace_buf.as_entire_binding(),
                    rise_b.as_entire_binding(),
                    creep_buf.as_entire_binding(),
                    out_buf.as_entire_binding(),
                ],
            ),
            hang_swing: bg(
                "hw",
                &bgl_hw,
                &[
                    uniform_buf.as_entire_binding(),
                    person_state_buf.as_entire_binding(),
                    frame_vert_buf.as_entire_binding(),
                    hang_buf.as_entire_binding(),
                    share_buf.as_entire_binding(),
                    out_buf.as_entire_binding(),
                ],
            ),
        };

        let has_timestamp_query = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (ts_query_set, ts_resolve_buf, ts_readback_buf) = if has_timestamp_query {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("jiggle_ts"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            });
            let res = make_buf(
                device,
                "jiggle_ts_resolve",
                16,
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            );
            let rb = make_buf(
                device,
                "jiggle_ts_readback",
                16,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            );
            (Some(qs), Some(res), Some(rb))
        } else {
            (None, None, None)
        };

        Ok(Self {
            n_people,
            n_verts,
            n_bones,
            n_edges,
            edges_u32,
            off_is_b: false,
            max_left,
            pending_reset: vec![0; n_people as usize],
            uniform_buf,
            tick_uniform_buf,
            indirect_buf,
            person_ctrl_buf,
            mats_buf,
            skin_buf,
            tension_buf,
            out_buf,
            readback_buf,
            static_buf,
            has_timestamp_query,
            ts_query_set,
            ts_resolve_buf,
            ts_readback_buf,
            ctrl_stage,
            mats_stage: vec![[0.0; 4]; total_b * 3],
            skin_stage: vec![[0.0; 4]; total_v],
            tension_stage: vec![0.0; total_v],
            tick_uniform_stage: vec![0u8; MAX_TICK_SLOTS as usize * UNIFORM_STRIDE as usize],
            static_stage,
            pipes: Pipelines {
                prep_bones,
                prep_verts,
                check_cut,
                apply_cut,
                hang_prep,
                hang_step,
                tick_substep,
                rise_gather,
                rise_smooth,
                commit_prev,
                commit_person,
                finalize_out,
                hang_swing,
            },
            bgs,
        })
    }

    #[must_use]
    pub fn n_people(&self) -> u32 {
        self.n_people
    }

    #[must_use]
    pub fn n_verts(&self) -> u32 {
        self.n_verts
    }

    /// Output positions buffer (`vec4<f32>` per `(person, vert)`, xyz in metres).
    #[must_use]
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.out_buf
    }

    /// Bone matrix input buffer (`3 * vec4<f32>` rows per `(person, bone)`), for GPU-resident pipelines.
    #[must_use]
    pub fn mats_buffer(&self) -> &wgpu::Buffer {
        &self.mats_buf
    }

    /// Skin position input buffer (`vec4<f32>` per `(person, vert)`), for GPU-resident skinning.
    #[must_use]
    pub fn skin_buffer(&self) -> &wgpu::Buffer {
        &self.skin_buf
    }

    /// Optional muscle tension input buffer (`f32` per `(person, vert)`).
    #[must_use]
    pub fn tension_buffer(&self) -> &wgpu::Buffer {
        &self.tension_buf
    }

    /// Per-person control buffer (`32 B` `PersonCtrl` per person).
    #[must_use]
    pub fn person_ctrl_buffer(&self) -> &wgpu::Buffer {
        &self.person_ctrl_buf
    }

    /// Whether hardware GPU timestamp queries are enabled on this device.
    #[must_use]
    pub fn has_timestamp_query(&self) -> bool {
        self.has_timestamp_query
    }

    /// Marks one person as cut/teleported (equivalent to `Jiggle::reset`).
    /// Writes `reset_req = 1` immediately for GPU-resident `prepare_uniforms` + `encode_step`
    /// callers, and also records the pending reset for the next [`Self::step`].
    pub fn reset_person(&mut self, queue: &wgpu::Queue, person: usize) {
        assert!(person < self.n_people as usize, "person index {person} out of bounds (n={})", self.n_people);
        self.pending_reset[person] = 1;
        let reset_val = 1u32;
        let byte_off = (person * size_of::<PersonCtrl>() + 28) as u64;
        queue.write_buffer(&self.person_ctrl_buf, byte_off, bytemuck::bytes_of(&reset_val));
    }

    /// Updates tight-clothing support for one person (equivalent to `Jiggle::wear`).
    pub fn wear_person(&mut self, queue: &wgpu::Queue, person: usize, jiggle: &Jiggle) {
        assert!(person < self.n_people as usize, "person index out of bounds");
        let nv = self.n_verts as usize;
        assert_eq!(jiggle.fat.len(), nv, "jiggle vertex count mismatch");
        let base = person * nv;
        for i in 0..nv {
            let n = jiggle.normals[i];
            self.static_stage[base + i] = pack_vert_static(
                jiggle.fat[i],
                jiggle.muscle[i],
                jiggle.loose[i],
                jiggle.support[i],
                [n.x, n.y, n.z],
                jiggle.breath[i],
            );
        }
        queue.write_buffer(
            &self.static_buf,
            (base * size_of::<VertStatic>()) as u64,
            bytemuck::cast_slice(&self.static_stage[base..base + nv]),
        );
    }

    /// Uploads frame inputs (`mats`, `skin`, optional `tension`, `motion`, `controls`) and dispatches
    /// the entire batched Jiggle step in one `CommandEncoder` submission with zero per-frame heap allocations.
    pub fn step(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frames: &[JiggleFrame<'_>], dt: f32) {
        assert_eq!(frames.len(), self.n_people as usize, "frame count mismatch");
        let nv = self.n_verts as usize;
        let nb = self.n_bones as usize;
        for (p, f) in frames.iter().enumerate() {
            assert_eq!(f.mats.len(), nb, "bone count mismatch");
            assert_eq!(f.skin.len(), nv, "skin vertex count mismatch");
            let mb = p * nb * 3;
            for (bi, m) in f.mats.iter().enumerate() {
                self.mats_stage[mb + bi * 3] = m[0];
                self.mats_stage[mb + bi * 3 + 1] = m[1];
                self.mats_stage[mb + bi * 3 + 2] = m[2];
            }
            let vb = p * nv;
            for (vi, q) in f.skin.iter().enumerate() {
                self.skin_stage[vb + vi] = [q[0], q[1], q[2], 0.0];
            }
            let has_t = f.tension.is_some();
            if let Some(t) = f.tension {
                let len = t.len().min(nv);
                self.tension_stage[vb..vb + len].copy_from_slice(&t[..len]);
                if len < nv {
                    self.tension_stage[vb + len..vb + nv].fill(0.0);
                }
                queue.write_buffer(
                    &self.tension_buf,
                    (vb * 4) as u64,
                    bytemuck::cast_slice(&self.tension_stage[vb..vb + nv]),
                );
            }
            let reset_req = std::mem::take(&mut self.pending_reset[p]) != 0;
            self.ctrl_stage[p] = pack_person_ctrl(f.controls, f.motion, has_t, reset_req);
        }
        queue.write_buffer(&self.mats_buf, 0, bytemuck::cast_slice(&self.mats_stage));
        queue.write_buffer(&self.skin_buf, 0, bytemuck::cast_slice(&self.skin_stage));
        queue.write_buffer(&self.person_ctrl_buf, 0, bytemuck::cast_slice(&self.ctrl_stage));

        let max_ticks = self.prepare_uniforms(queue, dt);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("jiggle_gpu_step") });
        self.encode_step(&mut enc, max_ticks);
        queue.submit([enc.finish()]);
    }

    /// Writes uniform slots for `dt` and resets the indirect `apply_cut` counter.
    /// Returns `max_ticks` (`<= MAX_TICK_SLOTS`) to pass into [`Self::encode_step`].
    pub fn prepare_uniforms(&mut self, queue: &wgpu::Queue, dt: f32) -> u32 {
        let dt_ok = (1e-6..=0.25).contains(&dt);
        let max_ticks = if dt_ok {
            let mut k = 0u32;
            while k < MAX_TICK_SLOTS && TICK - self.max_left + (k as f32) * TICK <= dt + 1e-7 {
                k += 1;
            }
            // If dt is an exact multiple of TICK and max_left == 0, k matches the exact tick count
            // (e.g. 4 ticks at 60 fps instead of 5); otherwise be conservatively safe for mixed `left`.
            let rem = (dt - (k as f32) * TICK).abs();
            if self.max_left < 1e-6 && rem < 1e-6 {
                self.max_left = 0.0;
            } else {
                self.max_left = TICK;
            }
            k
        } else {
            // Non-zero invalid dt (< 1e-6 or > 0.25 or NaN) forces a cut on every person,
            // resetting `left` to 0.0 on the GPU so future 60 Hz frames don't stay latched at 5 ticks!
            if dt != 0.0 {
                self.max_left = 0.0;
            }
            0
        };
        let inv_dt = if dt != 0.0 { 1.0 / dt } else { 0.0 };
        let wg_v = (self.n_people * self.n_verts).div_ceil(256);
        let u = Uniforms {
            n_people: self.n_people,
            n_verts: self.n_verts,
            n_bones: self.n_bones,
            n_edges: self.n_edges,
            edges_u32: self.edges_u32,
            wg_v,
            dt,
            inv_dt,
            max_ticks,
            tick_idx: 0,
            creep_back: if dt_ok { 1.0 - (-dt / CREEP_TIME).exp() } else { 0.0 },
            _pad0: 0,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
        queue.write_buffer(&self.indirect_buf, 0, bytemuck::cast_slice(&[0u32, 1u32, 1u32]));
        if max_ticks > 0 {
            let total_bytes = max_ticks as usize * UNIFORM_STRIDE as usize;
            for k in 0..max_ticks {
                let uk = Uniforms { tick_idx: k, ..u };
                let start = k as usize * UNIFORM_STRIDE as usize;
                self.tick_uniform_stage[start..start + size_of::<Uniforms>()]
                    .copy_from_slice(bytemuck::bytes_of(&uk));
            }
            queue.write_buffer(&self.tick_uniform_buf, 0, &self.tick_uniform_stage[..total_bytes]);
        }
        max_ticks
    }

    /// Encodes all Jiggle compute passes onto `encoder` with zero host uploads or readbacks.
    ///
    /// # Panics
    /// Panics if `max_ticks > 64`.
    pub fn encode_step(&mut self, encoder: &mut wgpu::CommandEncoder, max_ticks: u32) {
        assert!(max_ticks <= MAX_TICK_SLOTS, "max_ticks {max_ticks} exceeds {MAX_TICK_SLOTS}");
        let total_v = self.n_people * self.n_verts;
        let total_b = self.n_people * self.n_bones;
        let wg_b = total_b.div_ceil(64);
        let wg_v = total_v.div_ceil(256);
        let wg_p = self.n_people.div_ceil(64);
        let wg_h = self.n_people * 2;

        let ts_writes = self.ts_query_set.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("jiggle_gpu"),
            timestamp_writes: ts_writes,
        });

        pass.set_pipeline(&self.pipes.prep_bones);
        pass.set_bind_group(0, &self.bgs.prep_bones, &[]);
        pass.dispatch_workgroups(wg_b, 1, 1);

        pass.set_pipeline(&self.pipes.prep_verts);
        pass.set_bind_group(0, &self.bgs.prep_verts, &[]);
        pass.dispatch_workgroups(wg_v, 1, 1);

        pass.set_pipeline(&self.pipes.check_cut);
        pass.set_bind_group(0, &self.bgs.check_cut, &[]);
        pass.dispatch_workgroups(wg_p, 1, 1);

        // Dispatches 0 workgroups on normal frames (zero off_b -> off_a copy needed!).
        pass.set_pipeline(&self.pipes.apply_cut);
        pass.set_bind_group(0, if self.off_is_b { &self.bgs.apply_cut_b } else { &self.bgs.apply_cut_a }, &[]);
        pass.dispatch_workgroups_indirect(&self.indirect_buf, 0);

        pass.set_pipeline(&self.pipes.hang_prep);
        pass.set_bind_group(0, &self.bgs.hang_prep, &[]);
        pass.dispatch_workgroups(wg_h, 1, 1);

        pass.set_pipeline(&self.pipes.hang_step);
        pass.set_bind_group(0, &self.bgs.hang_step, &[]);
        pass.dispatch_workgroups(wg_h, 1, 1);

        pass.set_pipeline(&self.pipes.tick_substep);
        for k in 0..max_ticks {
            let dyn_off = k * UNIFORM_STRIDE as u32;
            let bg = if self.off_is_b { &self.bgs.tick_b_to_a } else { &self.bgs.tick_a_to_b };
            pass.set_bind_group(0, bg, &[dyn_off]);
            pass.dispatch_workgroups(wg_v, 1, 1);
            self.off_is_b = !self.off_is_b;
        }

        pass.set_pipeline(&self.pipes.rise_gather);
        pass.set_bind_group(0, if self.off_is_b { &self.bgs.rise_gather_b } else { &self.bgs.rise_gather_a }, &[]);
        pass.dispatch_workgroups(wg_v, 1, 1);

        pass.set_pipeline(&self.pipes.rise_smooth);
        pass.set_bind_group(0, &self.bgs.rise_smooth_a_to_b, &[]);
        pass.dispatch_workgroups(wg_v, 1, 1);
        pass.set_bind_group(0, &self.bgs.rise_smooth_b_to_a, &[]);
        pass.dispatch_workgroups(wg_v, 1, 1);
        pass.set_bind_group(0, &self.bgs.rise_smooth_a_to_b, &[]);
        pass.dispatch_workgroups(wg_v, 1, 1);

        pass.set_pipeline(&self.pipes.commit_prev);
        pass.set_bind_group(0, &self.bgs.commit_prev, &[]);
        pass.dispatch_workgroups(wg_v, 1, 1);

        pass.set_pipeline(&self.pipes.commit_person);
        pass.set_bind_group(0, &self.bgs.commit_person, &[]);
        pass.dispatch_workgroups(wg_p, 1, 1);

        pass.set_pipeline(&self.pipes.finalize_out);
        pass.set_bind_group(0, if self.off_is_b { &self.bgs.finalize_out_b } else { &self.bgs.finalize_out_a }, &[]);
        pass.dispatch_workgroups(wg_v, 1, 1);

        pass.set_pipeline(&self.pipes.hang_swing);
        pass.set_bind_group(0, &self.bgs.hang_swing, &[]);
        pass.dispatch_workgroups(wg_h, 1, 1);
        drop(pass);
        if let (Some(qs), Some(res)) = (&self.ts_query_set, &self.ts_resolve_buf) {
            encoder.resolve_query_set(qs, 0..2, res, 0);
        }
    }

    /// Reads the GPU compute-pass elapsed time (milliseconds) from the last [`Self::encode_step`]
    /// if hardware `TIMESTAMP_QUERY` is supported.
    pub fn read_last_gpu_ms(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f32> {
        let (res, rb) = (self.ts_resolve_buf.as_ref()?, self.ts_readback_buf.as_ref()?);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("jiggle_ts_copy") });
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
        let period_ns = f64::from(queue.get_timestamp_period());
        Some((dt_ticks as f64 * period_ns * 1e-6) as f32)
    }

    /// Reads back the latest GPU positions into `out` (`len == n_people * n_verts`).
    ///
    /// # Errors
    /// Returns an error if buffer mapping fails.
    pub fn read_positions(&self, device: &wgpu::Device, queue: &wgpu::Queue, out: &mut [[f32; 3]]) -> Result<(), String> {
        let total = usize::try_from(u64::from(self.n_people) * u64::from(self.n_verts))
            .map_err(|_| "total overflows usize")?;
        assert_eq!(out.len(), total, "output slice length mismatch");
        let bytes = (total as u64) * 16;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("jiggle_readback") });
        enc.copy_buffer_to_buffer(&self.out_buf, 0, &self.readback_buf, 0, bytes);
        queue.submit([enc.finish()]);
        let slice = self.readback_buf.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().map_err(|e| format!("map channel failed: {e}"))?.map_err(|e| format!("map_async failed: {e}"))?;
        let data = slice.get_mapped_range().map_err(|e| format!("get_mapped_range failed: {e}"))?;
        let vec4s: &[[f32; 4]] = bytemuck::cast_slice(&data);
        for (dst, src) in out.iter_mut().zip(vec4s) {
            *dst = [src[0], src[1], src[2]];
        }
        drop(data);
        self.readback_buf.unmap();
        Ok(())
    }

    /// Blocks until all submitted GPU work has finished (for honest dispatch-only timing).
    pub fn wait_idle(&self, device: &wgpu::Device) {
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Person, PersonRecipe};

    fn f16_to_f32(h: u16) -> f32 {
        let sign = ((u32::from(h) & 0x8000) << 16) as u32;
        let exp = (h >> 10) & 0x1f;
        let mant = h & 0x03ff;
        let bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut e = -14i32;
                let mut m = u32::from(mant);
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03ff;
                sign | (((e + 127) as u32) << 23) | (m << 13)
            }
        } else if exp == 31 {
            sign | 0x7f80_0000 | (u32::from(mant) << 13)
        } else {
            sign | (((i32::from(exp) - 15 + 127) as u32) << 23) | (u32::from(mant) << 13)
        };
        f32::from_bits(bits)
    }

    #[test]
    fn f16_packing_roundtrip_and_clamps() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.025, 0.55, 2.0, 46_080.0, 65_504.0, -9.81] {
            let back = f16_to_f32(f32_to_f16(v));
            let rel = if v.abs() > 1e-6 { (back - v).abs() / v.abs() } else { (back - v).abs() };
            assert!(rel < 1e-3, "v={v} back={back} rel={rel}");
        }
        assert_eq!(f16_to_f32(f32_to_f16(1e9)), 65_504.0);
        assert_eq!(f16_to_f32(f32_to_f16(f32::NAN)), 0.0);
    }

    #[test]
    fn rejects_mismatched_topology_and_overlapping_hangs() {
        let p0 = Person::new(&PersonRecipe::woman(0, 1.66, 68.0)).unwrap();
        let p1 = Person::new(&PersonRecipe::man(1, 1.78, 82.0)).unwrap();
        let j0 = Jiggle::new(&p0).unwrap();
        let j1 = Jiggle::new(&p1).unwrap();
        let nv = j0.fat.len() as u32;

        let mut bad = j1.clone();
        bad.beside[0].0 = (bad.beside[0].0 + 1) % nv;
        assert!(JiggleBatchGpu::new_headless(&[&j0, &bad]).is_err(), "mismatched beside index must fail");

        let mut bad_hang = j0.clone();
        bad_hang.hangs[0].share.push((0, 0.5));
        bad_hang.hangs[1].share.push((0, 0.5));
        assert!(JiggleBatchGpu::new_headless(&[&bad_hang]).is_err(), "overlapping hang share must fail");

        let mut zero_v = j0.clone();
        zero_v.fat.clear();
        assert!(JiggleBatchGpu::new_headless(&[&zero_v]).is_err(), "zero-vertex jiggle must fail");
    }
}
