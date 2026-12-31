// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Batched GPU compute solver for reduced-order [`ModalJiggle`] and fused [`Flesh`] on `wgpu`.
//!
//! Only 3 compute dispatches per frame (zero ping-pong, zero CSR neighbour gathers):
//! 1. `modal_solve` (`N` workgroups of 32 threads): integrates all 24 soft modes at 240 Hz in L2/registers.
//! 2. `modal_reconstruct` (`ceil(N*V / 256)`):
//!    - jiggle-only: **40 B/vert DRAM** (`skin 16B + vert_modal 8B + out 16B`).
//!    - fused `Flesh`: **56 B/vert DRAM** (+ `vert_bulge 16B` with top-4 muscle columns,
//!      rest-space normal, 2-bone blend, and `share[]` rigid mask packed in `vert_modal`).
//! 3. `modal_hang` (`2*N` workgroups of 64 threads): exact breast `Hang::tick` + `Hang::swing` (~4% verts).

use crate::flesh::Flesh;
use crate::jiggle::{CREEP_TIME, JiggleControls, SLACK_SOFT, TICK};
use crate::jiggle_modal::{MODAL_COUNT, ModalJiggle};
use crate::muscles::MuscleState;
use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use foreplay_anatomy::pose::Affine;
use foreplay_skin::BodyMotion;

const WGSL_SRC: &str = include_str!("../shaders/jiggle_modal.wgsl");
/// Upper bound for packed muscle column depth (`t_max` uses `sqrt` unorm8 over `[0, MAX_COL_T]`).
const MAX_COL_T: f32 = 0.08;
/// Denominator bias matching `muscles.rs::bulge` tension calculation.
const TENSION_BASE: f32 = 0.004;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ModalUniforms {
    n_people: u32,
    n_verts: u32,
    n_bones: u32,
    n_strands: u32,
    dt: f32,
    inv_dt: f32,
    creep_back: f32,
    _pad1: f32,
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
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct ModeStatic {
    pub(crate) anchor: u32,
    pub(crate) active: u32,
    pub(crate) bones_u8: u32,
    pub(crate) _pad: u32,
    pub(crate) w01: u32,
    pub(crate) w23: u32,
    pub(crate) params_p: [u32; 2],
    pub(crate) norm_tense_p: [u32; 2],
    /// `[damp_scale, hang_scale]` packed into former padding (zero VRAM growth; `0.0 => 1.0` in WGSL).
    pub(crate) damp_hang: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct ModeState {
    pub(crate) off: [f32; 4],
    pub(crate) vel: [f32; 4],
    pub(crate) pace: [f32; 4],
    pub(crate) creep: [f32; 4],
    pub(crate) last: [f32; 4],
    pub(crate) speed: [f32; 4],
    pub(crate) disp: [f32; 4],
    pub(crate) out_n: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct HangStatic {
    pub(crate) share_start: u32,
    pub(crate) share_len: u32,
    pub(crate) depth: f32,
    pub(crate) stiffness: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct HangState {
    pub(crate) off: [f32; 4],
    pub(crate) vel: [f32; 4],
    pub(crate) trail: [f32; 4],
    pub(crate) trail_vel: [f32; 4],
    pub(crate) pace: [f32; 4],
    pub(crate) last: [f32; 4],
    pub(crate) speed: [f32; 4],
    pub(crate) mean_out: [f32; 4],
    pub(crate) mean_at: [f32; 4],
    pub(crate) weight_sum: f32,
    pub(crate) mean_support: f32,
    pub(crate) prev_left: f32,
    pub(crate) _p1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct ShareEntry {
    pub(crate) vert: u32,
    pub(crate) weight: f32,
    pub(crate) bones_u8: u32,
    pub(crate) support_share_p: u32,
    pub(crate) w01: u32,
    pub(crate) w23: u32,
    pub(crate) norm_breath_p: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct VertModal {
    pub(crate) mode_pack: u32,
    pub(crate) amp_breath: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct VertBulge {
    pub(crate) ids: u32,
    pub(crate) t0123: u32,
    pub(crate) norm_oct: u32,
    pub(crate) bone_scale: u32,
}

const _: () = assert!(size_of::<ModalUniforms>() == 32);
const _: () = assert!(size_of::<PersonCtrl>() == 48);
const _: () = assert!(size_of::<ModeStatic>() == 48);
const _: () = assert!(size_of::<ModeState>() == 128);
const _: () = assert!(size_of::<HangStatic>() == 16);
const _: () = assert!(size_of::<HangState>() == 160);
const _: () = assert!(size_of::<ShareEntry>() == 32);
const _: () = assert!(size_of::<VertModal>() == 8);
const _: () = assert!(size_of::<VertBulge>() == 16);

/// Per-person inputs for [`ModalJiggleBatchGpu::step`] and [`ModalJiggleBatchGpu::step_flesh`].
pub struct ModalFrame<'a> {
    pub mats: &'a [Affine],
    pub skin: &'a [[f32; 3]],
    pub motion: BodyMotion,
    pub controls: JiggleControls,
}

/// Precomputed sparse effort -> mode-tension projection for one person.
pub(crate) struct PersonTensionMap {
    /// For each of the `24` modes: `(strand_idx, coefficient)`.
    pub(crate) modes: [Vec<(u16, f32)>; MODAL_COUNT],
}

impl PersonTensionMap {
    pub(crate) fn from_flesh_and_modal(mj: &ModalJiggle, flesh: &Flesh) -> Self {
        let cols = flesh.muscles.rig.skin_columns();
        let modes: [Vec<(u16, f32)>; MODAL_COUNT] = std::array::from_fn(|mi| {
            let md = &mj.modes[mi];
            if !md.active || md.members.is_empty() {
                return Vec::new();
            }
            let wt: f32 = md.members.iter().map(|&(_, w)| w).sum();
            if wt <= 1e-6 {
                return Vec::new();
            }
            let inv_wt = 1.0 / wt;
            let mut acc: std::collections::HashMap<u16, f32> = std::collections::HashMap::new();
            for &(vi, w) in &md.members {
                let c = &cols[vi as usize];
                let sum_t: f32 = c.iter().map(|x| x.1).sum();
                let denom = TENSION_BASE + sum_t;
                for &(s, t) in c {
                    if t > 0.0 {
                        *acc.entry(s).or_default() += (w * inv_wt) * (t / denom);
                    }
                }
            }
            let mut entries: Vec<(u16, f32)> = acc.into_iter().collect();
            entries.sort_by_key(|x| x.0);
            entries
        });
        Self { modes }
    }
}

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
}

pub(crate) fn pack_f16x2(a: f32, b: f32) -> u32 {
    u32::from(f32_to_f16(a)) | (u32::from(f32_to_f16(b)) << 16)
}

pub(crate) fn pack_unorm16x2(a: f32, b: f32) -> u32 {
    let qa = (a.clamp(0.0, 1.0) * 65535.0).round() as u32;
    let qb = (b.clamp(0.0, 1.0) * 65535.0).round() as u32;
    qa | (qb << 16)
}

/// Packs breast `share_len` (bits `0..16`), `hang_damp_scale` (bits `16..24`, `0.01` step),
/// and `hang_sag_scale` (bits `24..32`, `0.01` step) into `HangStatic::share_len` (`16 B`, zero
/// VRAM growth). `1.0` encodes exactly as `100`; `0` decodes as neutral `1.0`.
#[inline]
pub(crate) fn pack_hang_len_scales(share_len: u16, damp_scale: f32, sag_scale: f32) -> u32 {
    let q_scale = |v: f32, lo: f32, hi: f32| -> u32 {
        let s = if v.is_finite() { v.clamp(lo, hi) } else { 1.0 };
        (s * 100.0).round().clamp(1.0, 255.0) as u32
    };
    let dq = q_scale(damp_scale, 0.35, 2.5);
    let hq = q_scale(sag_scale, 0.25, 2.5);
    u32::from(share_len) | (dq << 16) | (hq << 24)
}

#[inline]
pub(crate) fn pack_mode_damp_hang(damp_scale: f32, hang_scale: f32) -> [f32; 2] {
    let ds = if damp_scale.is_finite() { damp_scale.clamp(0.35, 2.5) } else { 1.0 };
    let hs = if hang_scale.is_finite() { hang_scale.clamp(0.25, 2.5) } else { 1.0 };
    [ds, hs]
}

pub(crate) fn pack_bones(b: [u16; 4]) -> u32 {
    u32::from(b[0] as u8)
        | (u32::from(b[1] as u8) << 8)
        | (u32::from(b[2] as u8) << 16)
        | (u32::from(b[3] as u8) << 24)
}

pub(crate) fn pack_mode_share_w0(m0: u8, m1: u8, share: f32, w0: f32) -> u32 {
    debug_assert!(m0 < 32 && m1 < 32);
    let sq = (share.clamp(0.0, 1.0) * 255.0).round() as u32;
    let wq = (w0.clamp(0.0, 1.0) * 16383.0).round() as u32;
    u32::from(m0) | (u32::from(m1) << 5) | (sq << 10) | (wq << 18)
}

fn encode_oct_snorm16x2(n: Vec3) -> u32 {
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
}

pub(crate) fn pack_vert_bulge(col: &[(u16, f32); 6], rest_n: Vec3, ride: &[(u16, f32); 4]) -> VertBulge {
    let s6: f32 = col.iter().map(|x| x.1).sum();
    let s4: f32 = col[..4].iter().map(|x| x.1).sum();
    // Preserve total muscle column depth across the dropped 5th/6th blurred strands.
    let renorm = if s4 > 1e-6 { (s6 / s4).min(1.5) } else { 0.0 };
    let t = [0, 1, 2, 3].map(|k| (col[k].1 * renorm).max(0.0));
    let t_max = t[0].max(t[1]).max(t[2]).max(t[3]);
    let (ids, t0123, scale_q) = if t_max <= 1e-6 {
        (0u32, 0u32, 0u32)
    } else {
        let sq = ((t_max / MAX_COL_T).clamp(0.0, 1.0).sqrt() * 255.0).round().clamp(1.0, 255.0) as u32;
        let t_max_dec = (sq as f32 / 255.0).powi(2) * MAX_COL_T;
        let ids = u32::from(col[0].0 as u8)
            | (u32::from(col[1].0 as u8) << 8)
            | (u32::from(col[2].0 as u8) << 16)
            | (u32::from(col[3].0 as u8) << 24);
        let q = |v: f32| (v / t_max_dec).clamp(0.0, 1.0).mul_add(255.0, 0.0).round() as u32;
        let t0123 = q(t[0]) | (q(t[1]) << 8) | (q(t[2]) << 16) | (q(t[3]) << 24);
        (ids, t0123, sq)
    };
    let b0 = ride[0].0 as u8;
    let b1 = ride[1].0 as u8;
    let wsum = (ride[0].1 + ride[1].1).max(1e-6);
    let wb0 = ((ride[0].1 / wsum).clamp(0.0, 1.0) * 255.0).round() as u32;
    let bone_scale = u32::from(b0) | (u32::from(b1) << 8) | (wb0 << 16) | (scale_q << 24);
    VertBulge { ids, t0123, norm_oct: encode_oct_snorm16x2(rest_n), bone_scale }
}

pub(crate) fn sbe(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

pub(crate) fn ube(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn make_pipe(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries });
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

pub(crate) fn make_buf_init<T: Pod>(device: &wgpu::Device, label: &str, usage: wgpu::BufferUsages, data: &[T]) -> wgpu::Buffer {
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

pub(crate) fn make_buf(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

pub(crate) fn create_headless_device(label: &str) -> Result<(wgpu::Device, wgpu::Queue, String), String> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .map_err(|e| format!("no GPU adapter: {e}"))?;
    let info = adapter.get_info();
    let adapter_name = format!("{} ({:?})", info.name, info.backend);
    let mut required_features = wgpu::Features::empty();
    if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        required_features |= wgpu::Features::TIMESTAMP_QUERY;
    }
    if adapter.features().contains(wgpu::Features::SHADER_F16) {
        required_features |= wgpu::Features::SHADER_F16;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some(label),
        required_features,
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .map_err(|e| format!("request_device failed: {e}"))?;
    Ok((device, queue, adapter_name))
}

/// Batched GPU solver for [`ModalJiggle`] (`24` soft modes + `2` `Hang` breasts per person),
/// optionally fused with `MuscleRig::bulge` (`top-4` columns + live mode tension) and `Flesh::share[]`.
pub struct ModalJiggleBatchGpu {
    n_people: u32,
    n_verts: u32,
    n_bones: u32,
    n_strands: u32,
    adapter_name: String,

    uniform_buf: wgpu::Buffer,
    ctrl_buf: wgpu::Buffer,
    mats_buf: wgpu::Buffer,
    skin_buf: wgpu::Buffer,
    thick_buf: wgpu::Buffer,
    tense_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    pending_reset: Vec<u32>,

    ts_query_set: Option<wgpu::QuerySet>,
    ts_resolve_buf: Option<wgpu::Buffer>,
    ts_readback_buf: Option<wgpu::Buffer>,

    ctrl_stage: Vec<PersonCtrl>,
    mats_stage: Vec<[f32; 4]>,
    skin_stage: Vec<[f32; 4]>,
    thick_stage: Vec<f32>,
    tense_stage: Vec<f32>,
    tension_maps: Vec<PersonTensionMap>,

    pipe_solve: wgpu::ComputePipeline,
    pipe_recon: wgpu::ComputePipeline,
    pipe_hang: wgpu::ComputePipeline,
    bg_solve: wgpu::BindGroup,
    bg_recon: wgpu::BindGroup,
    bg_hang: wgpu::BindGroup,
}

impl ModalJiggleBatchGpu {
    /// Creates a headless GPU device (enabling `TIMESTAMP_QUERY` if available) and builds the batch.
    ///
    /// # Errors
    /// Fails if no compatible GPU adapter exists or validation fails.
    pub fn new_headless(modals: &[&ModalJiggle]) -> Result<(wgpu::Device, wgpu::Queue, Self), String> {
        let (device, queue, adapter_name) = create_headless_device("foreplay-people-modal-jiggle-gpu")?;
        let mut batch = Self::new(&device, &queue, modals)?;
        batch.adapter_name = adapter_name;
        Ok((device, queue, batch))
    }

    /// Creates a headless GPU device and builds a fused `Flesh` batch (`bulge + share[] + modal + hang`).
    ///
    /// # Errors
    /// Fails if no compatible GPU adapter exists or validation fails.
    pub fn new_headless_flesh(modals: &[&ModalJiggle], fleshes: &[&Flesh]) -> Result<(wgpu::Device, wgpu::Queue, Self), String> {
        let (device, queue, adapter_name) = create_headless_device("foreplay-people-modal-flesh-gpu")?;
        let mut batch = Self::new_flesh(&device, &queue, modals, fleshes)?;
        batch.adapter_name = adapter_name;
        Ok((device, queue, batch))
    }

    /// Initializes the batched modal GPU solver (jiggle-only, `share = 1.0`, no muscle bulge).
    ///
    /// # Errors
    /// Fails if `modals` is empty, mismatched in vert/bone counts, or `n_bones > 255`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, modals: &[&ModalJiggle]) -> Result<Self, String> {
        Self::build(device, queue, modals, None)
    }

    /// Initializes the fused GPU `Flesh` solver (`MuscleRig::bulge` top-4 + live mode tension + `share[]` mask).
    ///
    /// # Errors
    /// Fails if slices are empty/mismatched, `n_bones > 255`, or `n_strands > 255`.
    pub fn new_flesh(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        modals: &[&ModalJiggle],
        fleshes: &[&Flesh],
    ) -> Result<Self, String> {
        if modals.len() != fleshes.len() {
            return Err(format!("modals/fleshes length mismatch: {} vs {}", modals.len(), fleshes.len()));
        }
        Self::build(device, queue, modals, Some(fleshes))
    }

    fn build(
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        modals: &[&ModalJiggle],
        fleshes: Option<&[&Flesh]>,
    ) -> Result<Self, String> {
        let first = *modals.first().ok_or("modals slice must not be empty")?;
        let n_people = u32::try_from(modals.len()).map_err(|_| "too many people")?;
        let n_verts = u32::try_from(first.fat.len()).map_err(|_| "too many vertices")?;
        let n_bones = u32::try_from(first.stand.len()).map_err(|_| "too many bones")?;
        if n_verts == 0 || n_bones == 0 {
            return Err("modal jiggle requires non-zero vertices and bones".into());
        }
        if n_bones > 255 {
            return Err(format!("packed bone indices require n_bones <= 255, got {n_bones}"));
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
            }
            ns
        } else {
            0
        };
        for (pi, m) in modals.iter().enumerate() {
            if m.fat.len() != n_verts as usize || m.stand.len() != n_bones as usize {
                return Err(format!("person {pi} vert/bone count mismatch"));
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
            ctrl_stage.push(PersonCtrl {
                amount: mj.controls.amount,
                firmness: mj.controls.firmness,
                air: 0.0,
                slack_ctrl,
                even: 1.0 - (-TICK / mj.controls.even.max(1e-6)).exp(),
                hang_firm: (firm * firm) / (1.0 + 0.5 * SLACK_SOFT * slack_ctrl),
                left: mj.left,
                started: u32::from(mj.started),
                reset_req: 0,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            });
            for md in &mj.modes {
                let ai = md.anchor as usize;
                let (bs, ws) = mj.rides[ai];
                let n = mj.normals[ai];
                mstatic.push(ModeStatic {
                    anchor: md.anchor,
                    active: u32::from(md.active),
                    bones_u8: pack_bones(bs),
                    _pad: 0,
                    w01: pack_unorm16x2(ws[0], ws[1]),
                    w23: pack_unorm16x2(ws[2], ws[3]),
                    params_p: [pack_f16x2(md.fat, md.muscle), pack_f16x2(md.loose, md.support)],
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
                hstatic.push(HangStatic {
                    share_start,
                    share_len: h.share.len() as u32,
                    depth: h.depth,
                    stiffness: h.stiffness(),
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

        let uniform_buf = make_buf(device, "mj_uniforms", size_of::<ModalUniforms>() as u64, unif);
        let ctrl_buf = make_buf_init(device, "mj_ctrl", rw, &ctrl_stage);
        let mats_buf = make_buf(device, "mj_mats", total_b * 48, ro | wgpu::BufferUsages::COPY_DST);
        let stand_buf = make_buf_init(device, "mj_stand", ro, &stand);
        let skin_buf = make_buf(device, "mj_skin", total_v * 16, ro | wgpu::BufferUsages::COPY_DST);
        let mstatic_buf = make_buf_init(device, "mj_mstatic", ro, &mstatic);
        let mstate_buf = make_buf_init(device, "mj_mstate", rw, &mstate);
        let vmodal_buf = make_buf_init(device, "mj_vmodal", ro, &vmodal);
        let vbulge_buf = make_buf_init(device, "mj_vbulge", ro, &vbulge);
        let thick_buf = make_buf_init(device, "mj_thick", ro, &thick_stage);
        let tense_buf = make_buf_init(device, "mj_tense", ro, &tense_stage);
        let hstatic_buf = make_buf_init(device, "mj_hstatic", ro, &hstatic);
        let hstate_buf = make_buf_init(device, "mj_hstate", rw, &hstate);
        let share_buf = make_buf_init(device, "mj_share", ro, &shares);
        let out_buf = make_buf(device, "mj_out", total_v * 16, rw);
        let readback_buf = make_buf(device, "mj_readback", total_v * 16, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jiggle_modal_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SRC.into()),
        });

        let (bgl_s, pipe_solve) = make_pipe(
            device,
            &module,
            "modal_solve",
            &[ube(0), sbe(1, false), sbe(2, true), sbe(3, true), sbe(4, true), sbe(5, true), sbe(6, false), sbe(7, true)],
        );
        let (bgl_r, pipe_recon) = make_pipe(
            device,
            &module,
            "modal_reconstruct",
            &[ube(0), sbe(1, true), sbe(2, true), sbe(3, true), sbe(4, true), sbe(5, false), sbe(6, true), sbe(7, true), sbe(8, true)],
        );
        let (bgl_h, pipe_hang) = make_pipe(
            device,
            &module,
            "modal_hang",
            &[ube(0), sbe(1, true), sbe(2, true), sbe(3, true), sbe(4, true), sbe(5, true), sbe(6, false), sbe(7, true), sbe(8, false)],
        );

        let mk_bg = |label: &str, layout: &wgpu::BindGroupLayout, bufs: &[&wgpu::Buffer]| {
            let entries: Vec<_> = bufs
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
        };
        let bg_solve = mk_bg(
            "mj_s",
            &bgl_s,
            &[&uniform_buf, &ctrl_buf, &mats_buf, &stand_buf, &skin_buf, &mstatic_buf, &mstate_buf, &tense_buf],
        );
        let bg_recon = mk_bg(
            "mj_r",
            &bgl_r,
            &[&uniform_buf, &ctrl_buf, &skin_buf, &vmodal_buf, &mstate_buf, &out_buf, &vbulge_buf, &thick_buf, &mats_buf],
        );
        let bg_hang = mk_bg(
            "mj_h",
            &bgl_h,
            &[&uniform_buf, &ctrl_buf, &mats_buf, &stand_buf, &skin_buf, &hstatic_buf, &hstate_buf, &share_buf, &out_buf],
        );

        let has_ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (ts_query_set, ts_resolve_buf, ts_readback_buf) = if has_ts {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("mj_ts"), ty: wgpu::QueryType::Timestamp, count: 2 });
            let res = make_buf(device, "mj_ts_res", 16, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
            let rb = make_buf(device, "mj_ts_rb", 16, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
            (Some(qs), Some(res), Some(rb))
        } else {
            (None, None, None)
        };

        Ok(Self {
            n_people,
            n_verts,
            n_bones,
            n_strands,
            adapter_name: String::new(),
            uniform_buf,
            ctrl_buf,
            mats_buf,
            skin_buf,
            thick_buf,
            tense_buf,
            out_buf,
            readback_buf,
            pending_reset: vec![0; n_people as usize],
            ts_query_set,
            ts_resolve_buf,
            ts_readback_buf,
            ctrl_stage,
            mats_stage: vec![[0.0; 4]; total_b as usize * 3],
            skin_stage: vec![[0.0; 4]; total_v as usize],
            thick_stage,
            tense_stage,
            tension_maps,
            pipe_solve,
            pipe_recon,
            pipe_hang,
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
    pub fn n_strands(&self) -> u32 {
        self.n_strands
    }

    #[must_use]
    pub fn n_bones(&self) -> u32 {
        self.n_bones
    }

    #[must_use]
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.out_buf
    }

    #[must_use]
    pub fn skin_buffer(&self) -> &wgpu::Buffer {
        &self.skin_buf
    }

    #[must_use]
    pub fn mats_buffer(&self) -> &wgpu::Buffer {
        &self.mats_buf
    }

    pub fn reset_person(&mut self, queue: &wgpu::Queue, person: usize) {
        assert!(person < self.n_people as usize, "person index out of bounds");
        self.pending_reset[person] = 1;
        let v = 1u32;
        queue.write_buffer(&self.ctrl_buf, (person * size_of::<PersonCtrl>() + 32) as u64, bytemuck::bytes_of(&v));
    }

    /// Uploads per-person `MuscleState` slices (`thickness - 1.0` and pre-projected `mode_tense[24]`).
    pub fn upload_muscle_states(&mut self, queue: &wgpu::Queue, states_per_person: &[&[MuscleState]]) {
        assert!(self.n_strands > 0, "upload_muscle_states requires ModalJiggleBatchGpu::new_flesh");
        assert_eq!(states_per_person.len(), self.n_people as usize, "muscle state person count mismatch");
        let ns = self.n_strands as usize;
        for (pi, states) in states_per_person.iter().enumerate() {
            assert_eq!(states.len(), ns, "person {pi} strand count mismatch");
            let s_base = pi * ns;
            for (si, st) in states.iter().enumerate() {
                self.thick_stage[s_base + si] = st.thickness - 1.0;
            }
            let m_base = pi * MODAL_COUNT;
            let tmap = &self.tension_maps[pi];
            for (mi, entries) in tmap.modes.iter().enumerate() {
                self.tense_stage[m_base + mi] = entries.iter().map(|&(si, c)| c * states[si as usize].effort).sum();
            }
        }
        queue.write_buffer(&self.thick_buf, 0, bytemuck::cast_slice(&self.thick_stage));
        queue.write_buffer(&self.tense_buf, 0, bytemuck::cast_slice(&self.tense_stage));
    }

    pub fn prepare_uniforms(&self, queue: &wgpu::Queue, dt: f32) {
        let dt_ok = (1e-6..=0.25).contains(&dt);
        let u = ModalUniforms {
            n_people: self.n_people,
            n_verts: self.n_verts,
            n_bones: self.n_bones,
            n_strands: self.n_strands,
            dt,
            inv_dt: if dt != 0.0 { 1.0 / dt } else { 0.0 },
            creep_back: if dt_ok { 1.0 - (-dt / CREEP_TIME).exp() } else { 0.0 },
            _pad1: 0.0,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
    }

    /// Runs one fused GPU `Flesh` step (`upload_muscle_states` + `step`).
    ///
    /// `frames[p].mats` and `frames[p].skin` should be in world space (already multiplied by `place`).
    pub fn step_flesh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frames: &[ModalFrame<'_>],
        states_per_person: &[&[MuscleState]],
        dt: f32,
    ) {
        self.upload_muscle_states(queue, states_per_person);
        self.step(device, queue, frames, dt);
    }

    pub fn step(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frames: &[ModalFrame<'_>], dt: f32) {
        assert_eq!(frames.len(), self.n_people as usize, "frame count mismatch");
        let nv = self.n_verts as usize;
        let nb = self.n_bones as usize;
        for (p, f) in frames.iter().enumerate() {
            assert_eq!(f.mats.len(), nb);
            assert_eq!(f.skin.len(), nv);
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
            let slack_ctrl = f.controls.slack.clamp(0.0, 2.0);
            let firm = f.controls.firmness.max(0.05);
            let reset_req = std::mem::take(&mut self.pending_reset[p]);
            let base = (p * size_of::<PersonCtrl>()) as u64;
            let head = [
                f.controls.amount,
                f.controls.firmness,
                f.controls.breath * f.motion.breath,
                slack_ctrl,
                1.0 - (-TICK / f.controls.even.max(1e-6)).exp(),
                (firm * firm) / (1.0 + 0.5 * SLACK_SOFT * slack_ctrl),
            ];
            queue.write_buffer(&self.ctrl_buf, base, bytemuck::cast_slice(&head));
            if reset_req != 0 {
                queue.write_buffer(&self.ctrl_buf, base + 32, bytemuck::bytes_of(&reset_req));
            }
            self.ctrl_stage[p].amount = head[0];
        }
        queue.write_buffer(&self.mats_buf, 0, bytemuck::cast_slice(&self.mats_stage));
        queue.write_buffer(&self.skin_buf, 0, bytemuck::cast_slice(&self.skin_stage));
        self.prepare_uniforms(queue, dt);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("modal_jiggle_step") });
        self.encode_step(&mut enc);
        queue.submit([enc.finish()]);
    }

    pub fn encode_step(&self, encoder: &mut wgpu::CommandEncoder) {
        let total_v = self.n_people * self.n_verts;
        let wg_v = total_v.div_ceil(256);
        let ts_writes = self.ts_query_set.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("modal_jiggle_gpu"),
            timestamp_writes: ts_writes,
        });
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
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mj_ts_copy") });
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

    /// Reads back positions (`len == n_people * n_verts`).
    ///
    /// # Errors
    /// Fails if mapping fails.
    pub fn read_positions(&self, device: &wgpu::Device, queue: &wgpu::Queue, out: &mut [[f32; 3]]) -> Result<(), String> {
        let total = (self.n_people * self.n_verts) as usize;
        assert_eq!(out.len(), total);
        let bytes = (total as u64) * 16;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mj_readback") });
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
