// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Portable WGSL GPU compute solver for real `#1070` `NEDO0001` (`NedoNetGpu`,
//! 113,574 params, `W = 96`, `MLP = 384`, `depth = 1`) and `#1058` zero-readback
//! batched cloth simulation (`NedoClothBatchGpu`, vertex-gather CSR Savile
//! energy/gradient + analytic `17`-capsule body collision).
//!
//! Portability & limits invariants:
//! - `#![forbid(unsafe_code)]`, strictly within `wgpu::Limits::default()`
//!   (`<= 7` storage buffers per shader stage, `<= 8,192 B` workgroup shared
//!   memory per entry point, `<= 256` invocations/workgroup, `<= 40 MiB` max
//!   storage buffer binding at `100` people via `16,384`-row chunked MLP).
//! - Zero `shader-f16` required by default (`NedoGemmPrecision::F32` runs on Apple Metal,
//!   Vulkan RTX 3070, WebGPU); opt-in `NedoGemmPrecision::F16` compiles a separate
//!   `enable f16;` exact-tile GEMM module (`BM=64, BN=32, BK=32`, `@workgroup_size(4, 16, 1)`,
//!   `227,152 B` packed `f16` weights, `6,144 B` SRAM, `4/8` storage buffers, and
//!   SLC-resident `3.15 MB` `vec4<f16>` `tmp_mlp` chunks) when `wgpu::Features::SHADER_F16`
//!   is present, falling back gracefully to `F32` otherwise.
//! - Zero atomics: vertex-gather CSR incidence yields deterministic gradients.

#![forbid(unsafe_code)]

use crate::dual_pack::f32_to_f16;
use crate::jiggle_modal_gpu::{
    create_headless_device, make_buf, make_buf_init, make_pipe, sbe, ube,
};
use crate::muscles_gpu::PERSON_READ_CTRL_BYTES;
use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_anatomy::AnatomyAsset;
use foreplay_anatomy::pose::{Affine, affine_point};
use foreplay_anatomy::soa::Capsule;
use foreplay_drape::nedo::{
    DEFAULT_INITIAL_SCALE, MeshGraph, NEDO_IN_FEATURES, NEDO_OUT_FEATURES, NEDO_PARAM_COUNT,
    NEDO_WIDTH, NedoNet,
};
use foreplay_drape::{Cloth, Fabric, Sewn};
use std::collections::HashMap;

const WGSL_SRC: &str = include_str!("../shaders/nedo_v2.wgsl");
const WGSL_GEMM_F16_SRC: &str = include_str!("../shaders/nedo_v2_gemm_f16.wgsl");
const WGSL_POSE_CAPSULES_SRC: &str = include_str!("../shaders/pose_capsules.wgsl");

/// Target per-chunk vertex budget for person-chunked `NedoNetGpu` activation scratch.
/// Sized at `24,000` verts (`23` people for a `1,037`-vert t-shirt): keeps 20-hero crowds
/// in a single barrier-free chunk (zero Metal dispatch-barrier tax) while slashing 100p
/// scratch VRAM by `4.3x` (`122.6 MB -> 28.6 MB` F16, `5` chunks vs `25`).
const TARGET_CHUNK_VERTS: u32 = 24_000;

/// Chunk size (in rows) for `F32` `b_mlp0` / `b_mlp1` (`16,384 * 384 * 4 = 24 MiB`),
/// keeping `tmp_mlp` well below `wgpu::Limits::default().max_storage_buffer_binding_size`
/// (`128 MiB`).
const MLP_CHUNK_ROWS: u32 = 16_384;

/// Unchunked `tmp_mlp` row cap in `SHADER_F16` mode (`16,384 * 384 * 2 = 12 MiB`).
const F16_MLP_CHUNK_ROWS: u32 = 16_384;

/// Exact `u32` stride of `muscles_gpu::PersonReadCtrl` (`288 B / 4 = 72 u32 = 18 vec4<f32>`).
const PCTRL_STRIDE_U32: u32 = (PERSON_READ_CTRL_BYTES / size_of::<u32>()) as u32;

/// Maximum rows supported in a single `[N, 96]` `f32` storage binding within
/// `wgpu::Limits::default()` (`128 MiB / (96 * 4) = 349,525`).
const MAX_BATCH_VERTS: u32 = 340_000;

/// Default skin clearance added on top of fabric thickness (metres, matching `DatConfig`).
const DEFAULT_BODY_MARGIN: f32 = 0.0015;
/// Default air drag (1/s, matching `Cloth::new`).
const DEFAULT_DRAG: f32 = 1.2;
/// Default gravity (m/s^2, matching `Cloth::new`).
const DEFAULT_GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);

const OFF_ENC0_W: usize = 0;
const OFF_ENC0_B: usize = OFF_ENC0_W + NEDO_WIDTH * NEDO_IN_FEATURES; // 864
const OFF_ENC1_W: usize = OFF_ENC0_B + NEDO_WIDTH; // 960
const OFF_ENC1_B: usize = OFF_ENC1_W + NEDO_WIDTH * NEDO_WIDTH; // 10_176
const OFF_B_LN1_W: usize = OFF_ENC1_B + NEDO_WIDTH; // 10_272
const OFF_B_LN1_B: usize = OFF_B_LN1_W + NEDO_WIDTH; // 10_368
const OFF_B_PROJ_W: usize = OFF_B_LN1_B + NEDO_WIDTH; // 10_464
const OFF_B_PROJ_B: usize = OFF_B_PROJ_W + NEDO_WIDTH * NEDO_WIDTH; // 19_680
const OFF_B_LN2_W: usize = OFF_B_PROJ_B + NEDO_WIDTH; // 19_776
const OFF_B_LN2_B: usize = OFF_B_LN2_W + NEDO_WIDTH; // 19_872
const OFF_B_MLP0_W: usize = OFF_B_LN2_B + NEDO_WIDTH; // 19_968
const OFF_B_MLP0_B: usize = OFF_B_MLP0_W + (4 * NEDO_WIDTH) * NEDO_WIDTH; // 56_832
const OFF_B_MLP1_W: usize = OFF_B_MLP0_B + 4 * NEDO_WIDTH; // 57_216
const OFF_B_MLP1_B: usize = OFF_B_MLP1_W + NEDO_WIDTH * (4 * NEDO_WIDTH); // 94_080
const OFF_OUT_LN_W: usize = OFF_B_MLP1_B + NEDO_WIDTH; // 94_176
const OFF_OUT_LN_B: usize = OFF_OUT_LN_W + NEDO_WIDTH; // 94_272
const OFF_DIR0_W: usize = OFF_OUT_LN_B + NEDO_WIDTH; // 94_368
const OFF_DIR0_B: usize = OFF_DIR0_W + NEDO_WIDTH * NEDO_WIDTH; // 103_584
const OFF_DIR1_W: usize = OFF_DIR0_B + NEDO_WIDTH; // 103_680
const OFF_DIR1_B: usize = OFF_DIR1_W + NEDO_OUT_FEATURES * NEDO_WIDTH; // 103_968
const OFF_SCL0_W: usize = OFF_DIR1_B + NEDO_OUT_FEATURES; // 103_971
const OFF_SCL0_B: usize = OFF_SCL0_W + NEDO_WIDTH * NEDO_WIDTH; // 113_187
const OFF_SCL1_W: usize = OFF_SCL0_B + NEDO_WIDTH; // 113_283
const OFF_SCL1_B: usize = OFF_SCL1_W + NEDO_OUT_FEATURES * NEDO_WIDTH; // 113_571

/// Padded `f32` count for the GPU weight buffer (`113,574` params + `2` trailing
/// zero floats = `113,576` floats = `454,304 B`, exact multiple of 16 B for `array<vec4<f32>>`).
const NEDO_PARAM_COUNT_PADDED: usize = NEDO_PARAM_COUNT.next_multiple_of(4);

const _: () = assert!(OFF_SCL1_B + NEDO_OUT_FEATURES == NEDO_PARAM_COUNT);
const _: () = assert!(NEDO_PARAM_COUNT_PADDED == 113_576);
const _: () = assert!((NEDO_PARAM_COUNT_PADDED * size_of::<f32>()) % 16 == 0);
const _: () = assert!((NEDO_PARAM_COUNT_PADDED * size_of::<u16>()) == 227_152);
const _: () = assert!((NEDO_PARAM_COUNT_PADDED * size_of::<u16>()) % 8 == 0);
const _: () = assert!((NEDO_WIDTH * size_of::<f32>()) % 16 == 0);
const _: () = assert!(((4 * NEDO_WIDTH) * size_of::<f32>()) % 16 == 0);
const _: () = assert!(NEDO_WIDTH % 4 == 0);
const _: () = assert!((4 * NEDO_WIDTH) % 4 == 0);
const _: () = assert!(OFF_ENC0_W % 4 == 0 && OFF_ENC0_B % 4 == 0);
const _: () = assert!(OFF_ENC1_W % 4 == 0 && OFF_ENC1_B % 4 == 0);
const _: () = assert!(OFF_B_LN1_W % 4 == 0 && OFF_B_LN1_B % 4 == 0);
const _: () = assert!(OFF_B_PROJ_W % 4 == 0 && OFF_B_PROJ_B % 4 == 0);
const _: () = assert!(OFF_B_LN2_W % 4 == 0 && OFF_B_LN2_B % 4 == 0);
const _: () = assert!(OFF_B_MLP0_W % 4 == 0 && OFF_B_MLP0_B % 4 == 0);
const _: () = assert!(OFF_B_MLP1_W % 4 == 0 && OFF_B_MLP1_B % 4 == 0);
const _: () = assert!(OFF_OUT_LN_W % 4 == 0 && OFF_OUT_LN_B % 4 == 0);
const _: () = assert!(OFF_DIR0_W % 4 == 0 && OFF_DIR0_B % 4 == 0);
const _: () = assert!(OFF_DIR1_W % 4 == 0 && OFF_DIR1_B % 4 == 0);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct NedoUniforms {
    n_people: u32,
    n_verts_tpl: u32,
    n_comp_tpl: u32,
    total_verts: u32,
    total_comps: u32,
    person_off: u32,
    vert_off: u32,
    comp_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GemmUniforms {
    rows: u32,
    in_d: u32,
    out_d: u32,
    w_off: u32,
    b_off: u32,
    act_kind: u32,
    src_row_off: u32,
    dst_row_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ClothSimUniforms {
    n_people: u32,
    n_verts_tpl: u32,
    n_comp_tpl: u32,
    n_hinges_tpl: u32,
    total_verts: u32,
    total_comps: u32,
    n_caps: u32,
    reset_log_scale: u32,
    dt: f32,
    inv_dt: f32,
    inv_dt2: f32,
    vel_decay_dt: f32,
    grav_dt2_x: f32,
    grav_dt2_y: f32,
    grav_dt2_z: f32,
    body_margin: f32,
    init_log_scale: f32,
    _p0: f32,
    _p1: f32,
    _p2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuWeave {
    ids: [u32; 4],
    uv: [f32; 4],
    inv_soft: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuHinge {
    ids: [u32; 4],
    k: [f32; 4],
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuCapsule {
    a_rad: [f32; 4],
    b_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct PoseCapsUniforms {
    n_people: u32,
    n_caps: u32,
    n_bones: u32,
    person_offset: u32,
    pctrl_stride_u32: u32,
    use_pctrl: u32,
    _p0: u32,
    _p1: u32,
}

/// Rest-pose anatomy capsule record (`32 B`) consumed by [`GpuCapsulePoser`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct RestCapsule {
    pub a_rad: [f32; 4],
    pub b_xyz: [f32; 3],
    pub bone_idx: u32,
}

const _: () = assert!(size_of::<NedoUniforms>() == 32);
const _: () = assert!(size_of::<GemmUniforms>() == 32);
const _: () = assert!(size_of::<ClothSimUniforms>() == 80);
const _: () = assert!(size_of::<GpuWeave>() == 48);
const _: () = assert!(size_of::<GpuHinge>() == 48);
const _: () = assert!(size_of::<GpuCapsule>() == 32);
const _: () = assert!(size_of::<PoseCapsUniforms>() == 32);
const _: () = assert!(size_of::<RestCapsule>() == 32);
const _: () = assert!(PERSON_READ_CTRL_BYTES % 16 == 0);
const _: () = assert!(PCTRL_STRIDE_U32 % 4 == 0);

/// Packs per-person rest-pose anatomy capsules into flat GPU [`RestCapsule`] records.
///
/// Validates uniform capsule counts across all people (including when person 0 is empty),
/// clamps `name_id` to `n_bones.saturating_sub(1)`, and guards any non-finite coordinates
/// or radius to `0.0`.
pub(crate) fn pack_rest_capsules(
    per_person_caps: &[&[Capsule]],
    n_bones: u32,
) -> (Vec<RestCapsule>, u32) {
    if per_person_caps.is_empty() {
        return (Vec::new(), 0);
    }
    let n_caps = per_person_caps[0].len();
    for (pi, caps) in per_person_caps.iter().enumerate() {
        assert_eq!(
            caps.len(),
            n_caps,
            "person {pi} rest capsule count ({}) != {n_caps}",
            caps.len()
        );
    }
    if n_caps == 0 {
        return (Vec::new(), 0);
    }
    let n_caps_u32 = u32::try_from(n_caps).expect("rest capsule count exceeds u32::MAX");
    let max_bone = n_bones.saturating_sub(1);
    let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
    let mut packed = Vec::with_capacity(per_person_caps.len() * n_caps);
    for caps in per_person_caps {
        for cap in *caps {
            packed.push(RestCapsule {
                a_rad: [
                    finite(cap.a[0]),
                    finite(cap.a[1]),
                    finite(cap.a[2]),
                    finite(cap.radius),
                ],
                b_xyz: [finite(cap.b[0]), finite(cap.b[1]), finite(cap.b[2])],
                bone_idx: cap.name_id.min(max_bone),
            });
        }
    }
    (packed, n_caps_u32)
}

/// Shared zero-upload GPU anatomy capsule poser (`shaders/pose_capsules.wgsl`).
///
/// Transforms static rest-pose capsules by per-person bone affines (`bones_buf`) and
/// optional world placement (`pctrl_buf`) directly into `out_caps_buf` on GPU.
pub(crate) struct GpuCapsulePoser {
    n_people: u32,
    n_caps: u32,
    pipe: wgpu::ComputePipeline,
    bg: wgpu::BindGroup,
}

impl GpuCapsulePoser {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        rest_caps: &[RestCapsule],
        n_people: u32,
        n_caps: u32,
        n_bones: u32,
        person_offset: u32,
        use_pctrl: bool,
        bones_buf: &wgpu::Buffer,
        pctrl_buf: &wgpu::Buffer,
        out_caps_buf: &wgpu::Buffer,
    ) -> Self {
        let total_caps = (n_people as usize)
            .checked_mul(n_caps as usize)
            .expect("capsule count overflow");
        if total_caps > 0 {
            assert_eq!(
                rest_caps.len(),
                total_caps,
                "rest_caps len ({}) != n_people * n_caps ({total_caps})",
                rest_caps.len()
            );
            assert!(n_bones > 0, "GpuCapsulePoser requires n_bones >= 1");
            let end_people = u64::from(person_offset)
                .checked_add(u64::from(n_people))
                .expect("person_offset + n_people overflow");
            const BONE_AFFINE_BYTES: u64 = 48; // 3 x vec4<f32> row-major BoneAffine
            let min_bones = end_people * u64::from(n_bones) * BONE_AFFINE_BYTES;
            assert!(
                bones_buf.size() >= min_bones,
                "GpuCapsulePoser bones_buf too small: {} < {min_bones}",
                bones_buf.size()
            );
            if use_pctrl {
                let min_pctrl = end_people * PERSON_READ_CTRL_BYTES as u64;
                assert!(
                    pctrl_buf.size() >= min_pctrl,
                    "GpuCapsulePoser pctrl_buf too small: {} < {min_pctrl}",
                    pctrl_buf.size()
                );
            }
        }
        let rest_safe: &[RestCapsule] = if rest_caps.is_empty() {
            &[RestCapsule::default()]
        } else {
            rest_caps
        };
        let u = PoseCapsUniforms {
            n_people,
            n_caps,
            n_bones,
            person_offset,
            pctrl_stride_u32: PCTRL_STRIDE_U32,
            use_pctrl: u32::from(use_pctrl),
            _p0: 0,
            _p1: 0,
        };
        let uniform_buf = make_buf_init(
            device,
            "pose_caps_uniforms",
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            &[u],
        );
        let rest_caps_buf = make_buf_init(
            device,
            "pose_caps_rest",
            wgpu::BufferUsages::STORAGE,
            rest_safe,
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pose_capsules_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_POSE_CAPSULES_SRC.into()),
        });
        let (bgl, pipe) = make_pipe(
            device,
            &module,
            "pose_capsules",
            &[
                ube(0),
                sbe(1, true),
                sbe(2, true),
                sbe(3, true),
                sbe(4, false),
            ],
        );
        let bg = make_bg(
            device,
            "bg_pose_capsules",
            &bgl,
            &[
                &uniform_buf,
                &rest_caps_buf,
                bones_buf,
                pctrl_buf,
                out_caps_buf,
            ],
        );
        Self {
            n_people,
            n_caps,
            pipe,
            bg,
        }
    }

    #[must_use]
    pub(crate) fn n_caps(&self) -> u32 {
        self.n_caps
    }

    pub(crate) fn encode_into_pass<'a>(&'a self, pass: &mut wgpu::ComputePass<'a>) {
        let total = self.n_people.saturating_mul(self.n_caps);
        if total == 0 {
            return;
        }
        pass.set_pipeline(&self.pipe);
        pass.set_bind_group(0, &self.bg, &[]);
        pass.dispatch_workgroups(total.div_ceil(256), 1, 1);
    }

    #[allow(dead_code)]
    pub(crate) fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.n_people == 0 || self.n_caps == 0 {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gpu_capsule_poser"),
            timestamp_writes: None,
        });
        self.encode_into_pass(&mut pass);
    }
}

/// GEMM weight storage and inner-tile compute precision for [`NedoNetGpu`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NedoGemmPrecision {
    /// Portable IEEE-754 `f32` weights and accumulators (`< 2e-4` CPU parity).
    #[default]
    F32,
    /// Opt-in WGSL `SHADER_F16` (`enable f16;`) packed `f16` weights (`227,152 B`)
    /// with `BK=32` `f16` inner-tile FMA and `f32` outer K-tile accumulation, bias,
    /// LayerNorm, and activations. Falls back gracefully to `F32` when the device
    /// does not enable `wgpu::Features::SHADER_F16`.
    F16,
}

/// Outputs read back from [`NedoNetGpu::forward_batch`] for CPU parity verification.
#[derive(Clone, Debug)]
pub struct NedoGpuForwardOut {
    /// Per-vertex displacement updates (`len == n_people * n_verts_tpl`).
    pub moves: Vec<Vec3>,
    /// Normalized per-vertex directions (`tanh` output, `len == n_people * n_verts_tpl`).
    pub directions: Vec<Vec3>,
    /// Per-component geometric-mean step scales (`len == n_people * n_comp_tpl`).
    pub alpha: Vec<f32>,
    /// Updated per-component log step scales (`len == n_people * n_comp_tpl`).
    pub log_scale: Vec<Vec3>,
}

struct MlpChunk {
    rows: u32,
    bg_mlp0: wgpu::BindGroup,
    bg_mlp1: wgpu::BindGroup,
}

struct ChunkBodyBindGroups {
    bg_enc1: wgpu::BindGroup,
    bg_ln1: wgpu::BindGroup,
    bg_graph: wgpu::BindGroup,
    bg_proj: wgpu::BindGroup,
    bg_ln2: wgpu::BindGroup,
    mlp_chunks: Vec<MlpChunk>,
    bg_out_ln: wgpu::BindGroup,
    bg_dir0: wgpu::BindGroup,
}

struct PersonChunk {
    verts: u32,
    comps: u32,
    is_tail: bool,
    bg_enc0: wgpu::BindGroup,
    bg_dir1: wgpu::BindGroup,
    bg_pool: wgpu::BindGroup,
}

struct PersonChunkF16 {
    verts: u32,
    comps: u32,
    bg_enc0: wgpu::BindGroup,
    bg_enc1: wgpu::BindGroup,
    bg_ln1: wgpu::BindGroup,
    bg_graph: wgpu::BindGroup,
    bg_proj: wgpu::BindGroup,
    bg_ln2: wgpu::BindGroup,
    mlp_chunks: Vec<MlpChunk>,
    bg_out_ln: wgpu::BindGroup,
    bg_dir0: wgpu::BindGroup,
    bg_dir1: wgpu::BindGroup,
    bg_pool: wgpu::BindGroup,
}

enum ForwardPlan {
    F32 {
        body_full: Box<ChunkBodyBindGroups>,
        body_tail: Option<Box<ChunkBodyBindGroups>>,
        person_chunks: Vec<PersonChunk>,
    },
    F16(Vec<PersonChunkF16>),
}
/// Pre-transposes every linear weight matrix `[out_d, in_d]` -> `[in_d, out_d]` inside a
/// 16-byte aligned `NEDO_PARAM_COUNT_PADDED` (`113,576` `f32` = `454,304 B`, `+2` trailing
/// zero floats) buffer so vectorized `array<vec4<f32>>` GPU GEMMs stream coalesced `B`
/// tiles while keeping identical `OFF_*` offsets for all `113,574` (`454,296 B`) params.
fn pack_nedo_weights_transposed(weights: &[f32]) -> Result<Vec<f32>, String> {
    if weights.len() != NEDO_PARAM_COUNT {
        return Err(format!(
            "expected {NEDO_PARAM_COUNT} NedoNet weights, got {}",
            weights.len()
        ));
    }
    let mut packed = Vec::with_capacity(NEDO_PARAM_COUNT_PADDED);
    packed.extend_from_slice(weights);
    packed.resize(NEDO_PARAM_COUNT_PADDED, 0.0);
    let w = NEDO_WIDTH;
    let mlp = 4 * w;
    for (w_off, out_d, in_d) in [
        (OFF_ENC0_W, w, NEDO_IN_FEATURES),
        (OFF_ENC1_W, w, w),
        (OFF_B_PROJ_W, w, w),
        (OFF_B_MLP0_W, mlp, w),
        (OFF_B_MLP1_W, w, mlp),
        (OFF_DIR0_W, w, w),
        (OFF_DIR1_W, NEDO_OUT_FEATURES, w),
        (OFF_SCL0_W, w, w),
        (OFF_SCL1_W, NEDO_OUT_FEATURES, w),
    ] {
        let src = &weights[w_off..w_off + out_d * in_d];
        let dst = &mut packed[w_off..w_off + out_d * in_d];
        for o in 0..out_d {
            for c in 0..in_d {
                dst[c * out_d + o] = src[o * in_d + c];
            }
        }
    }
    Ok(packed)
}

fn make_bg(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    bufs: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = bufs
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

fn create_timestamp_resources(
    device: &wgpu::Device,
    label: &str,
) -> (Option<wgpu::QuerySet>, Option<wgpu::Buffer>, Option<wgpu::Buffer>) {
    if device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some(label),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        let res = make_buf(
            device,
            "nedo_ts_resolve",
            16,
            wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        );
        let rb = make_buf(
            device,
            "nedo_ts_readback",
            16,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        (Some(qs), Some(res), Some(rb))
    } else {
        (None, None, None)
    }
}

fn read_timestamp_ms(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    res: &wgpu::Buffer,
    rb: &wgpu::Buffer,
) -> Option<f32> {
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("nedo_ts_copy"),
    });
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

/// Batched portable WGSL GPU implementation of `savile::nedo::NedoNet::forward_into`
/// (`113,574` params, `W = 96`, `MLP = 384`, `depth = 1`).
///
/// `n_people` cloth instances share ONE immutable `454,296 B` weight buffer and ONE
/// template CSR `MeshGraph` while maintaining independent per-person gradients,
/// optimization history (`last_gradient`, `last_update`, `log_scale`), and output moves.
pub struct NedoNetGpu {
    n_people: u32,
    n_verts_tpl: u32,
    n_comp_tpl: u32,
    total_verts: u32,
    total_comps: u32,
    chunk_people: u32,
    scratch_bytes: u64,
    f16_active: bool,
    adapter_name: String,

    module: wgpu::ShaderModule,

    grad_buf: wgpu::Buffer,
    last_grad_buf: wgpu::Buffer,
    last_upd_buf: wgpu::Buffer,
    comp_sr_buf: wgpu::Buffer,
    dir_buf: wgpu::Buffer,
    moves_buf: wgpu::Buffer,
    alpha_buf: wgpu::Buffer,

    rb_moves_buf: wgpu::Buffer,
    rb_dir_buf: wgpu::Buffer,
    rb_comp_sr_buf: wgpu::Buffer,
    rb_alpha_buf: wgpu::Buffer,

    grad_stage: Vec<[f32; 4]>,
    zero_verts_stage: Vec<[f32; 4]>,
    comp_sr_stage: Vec<[f32; 4]>,

    ts_query_set: Option<wgpu::QuerySet>,
    ts_resolve_buf: Option<wgpu::Buffer>,
    ts_readback_buf: Option<wgpu::Buffer>,

    pipe_rms: wgpu::ComputePipeline,
    pipe_enc0: wgpu::ComputePipeline,
    pipe_gemm: wgpu::ComputePipeline,
    pipe_ln: wgpu::ComputePipeline,
    pipe_graph: wgpu::ComputePipeline,
    pipe_dir1: wgpu::ComputePipeline,
    pipe_pool: wgpu::ComputePipeline,
    pipe_apply: wgpu::ComputePipeline,

    bg_rms: wgpu::BindGroup,
    plan: ForwardPlan,
    bg_apply: wgpu::BindGroup,
}

impl NedoNetGpu {
    /// Creates a headless GPU device and initializes a batched `NedoNetGpu` using
    /// portable `f32` GEMM precision.
    ///
    /// # Errors
    /// Fails if no compatible GPU adapter exists or input dimensions are invalid.
    pub fn new_headless(
        net: &NedoNet,
        graph: &MeshGraph,
        pinned: &[bool],
        n_people: u32,
    ) -> Result<(wgpu::Device, wgpu::Queue, Self), String> {
        Self::new_headless_with_precision(net, graph, pinned, n_people, NedoGemmPrecision::F32)
    }

    /// Creates a headless GPU device (requesting `SHADER_F16` when supported by the adapter)
    /// and initializes a batched `NedoNetGpu` with the requested GEMM precision.
    ///
    /// # Errors
    /// Fails if no compatible GPU adapter exists or input dimensions are invalid.
    pub fn new_headless_with_precision(
        net: &NedoNet,
        graph: &MeshGraph,
        pinned: &[bool],
        n_people: u32,
        precision: NedoGemmPrecision,
    ) -> Result<(wgpu::Device, wgpu::Queue, Self), String> {
        let (device, queue, adapter_name) = create_headless_device("foreplay-people-nedo-v2-gpu")?;
        let mut gpu =
            Self::new_with_precision(&device, &queue, net, graph, pinned, n_people, precision)?;
        gpu.adapter_name = adapter_name;
        Ok((device, queue, gpu))
    }

    /// Initializes a batched `NedoNetGpu` on an existing `wgpu::Device` using portable
    /// `f32` GEMM precision.
    ///
    /// # Errors
    /// Fails if mesh/pinned sizes mismatch, counts are zero, or total batch vertices
    /// exceed `wgpu::Limits::default()` storage binding capacity.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        net: &NedoNet,
        graph: &MeshGraph,
        pinned: &[bool],
        n_people: u32,
    ) -> Result<Self, String> {
        Self::new_with_precision(
            device,
            queue,
            net,
            graph,
            pinned,
            n_people,
            NedoGemmPrecision::F32,
        )
    }

    /// Initializes a batched `NedoNetGpu` on an existing `wgpu::Device` with opt-in
    /// GEMM precision (`NedoGemmPrecision::F16` falls back gracefully to `F32` when
    /// `wgpu::Features::SHADER_F16` is not enabled on `device`).
    ///
    /// # Errors
    /// Fails if mesh/pinned sizes mismatch, counts are zero, or total batch vertices
    /// exceed `wgpu::Limits::default()` storage binding capacity.
    pub fn new_with_precision(
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        net: &NedoNet,
        graph: &MeshGraph,
        pinned: &[bool],
        n_people: u32,
        precision: NedoGemmPrecision,
    ) -> Result<Self, String> {
        let n_verts_tpl = u32::try_from(pinned.len()).map_err(|_| "too many vertices")?;
        if n_people == 0 || n_verts_tpl == 0 {
            return Err("NedoNetGpu requires n_people >= 1 and vertices >= 1".into());
        }
        if graph.component_ids.len() != pinned.len() {
            return Err(format!(
                "graph.component_ids len ({}) != pinned len ({})",
                graph.component_ids.len(),
                pinned.len()
            ));
        }
        if graph.row_ptr.len() != pinned.len() + 1 {
            return Err(format!(
                "graph.row_ptr len ({}) != vertices + 1 ({})",
                graph.row_ptr.len(),
                pinned.len() + 1
            ));
        }
        let n_comp_tpl =
            u32::try_from(graph.num_components()).map_err(|_| "too many components")?;
        if n_comp_tpl == 0 || n_comp_tpl > n_verts_tpl {
            return Err(format!(
                "invalid component count {n_comp_tpl} for {n_verts_tpl} vertices"
            ));
        }
        let total_verts = n_people
            .checked_mul(n_verts_tpl)
            .ok_or("total_verts overflow")?;
        if total_verts > MAX_BATCH_VERTS {
            return Err(format!(
                "total_verts {total_verts} exceeds wgpu::Limits::default() 128 MiB cap ({MAX_BATCH_VERTS})"
            ));
        }
        let total_comps = n_people
            .checked_mul(n_comp_tpl)
            .ok_or("total_comps overflow")?;
        if total_comps > 65_535 {
            return Err(format!(
                "total_comps {total_comps} exceeds 65,535 workgroup limit"
            ));
        }

        let packed_weights = pack_nedo_weights_transposed(net.as_flat_weights())?;
        let f16_active = precision == NedoGemmPrecision::F16
            && device.features().contains(wgpu::Features::SHADER_F16);

        // Build per-template vertex metadata (bits 0..30 = comp_id, bit 31 = pinned)
        // and component CSR vertex lists so arbitrary component topologies reduce cleanly.
        let mut vinfo = Vec::with_capacity(pinned.len());
        let mut comp_buckets: Vec<Vec<u32>> = vec![Vec::new(); n_comp_tpl as usize];
        for (lv, (&cid, &pin)) in graph.component_ids.iter().zip(pinned).enumerate() {
            if cid >= n_comp_tpl {
                return Err(format!("component id {cid} >= n_comp_tpl {n_comp_tpl}"));
            }
            vinfo.push((cid & 0x7FFF_FFFF) | (u32::from(pin) << 31));
            comp_buckets[cid as usize].push(lv as u32);
        }
        let mut comp_ptr = Vec::with_capacity(n_comp_tpl as usize + 1);
        let mut comp_verts = Vec::with_capacity(pinned.len());
        comp_ptr.push(0u32);
        for bucket in &comp_buckets {
            comp_verts.extend_from_slice(bucket);
            comp_ptr.push(comp_verts.len() as u32);
        }
        let neighbors_safe: Vec<u32> = if graph.neighbors.is_empty() {
            vec![0u32]
        } else {
            graph.neighbors.clone()
        };

        let ro = wgpu::BufferUsages::STORAGE;
        let rw =
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let unif = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let rb_usage = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;

        let weights_buf = make_buf_init(device, "nedo_weights", ro, &packed_weights);
        let weights_f16_buf = if f16_active {
            let packed_f16: Vec<u16> = packed_weights.iter().map(|&v| f32_to_f16(v)).collect();
            Some(make_buf_init(device, "nedo_weights_f16", ro, &packed_f16))
        } else {
            None
        };
        let vinfo_buf = make_buf_init(device, "nedo_vinfo", ro, &vinfo);
        let cptr_buf = make_buf_init(device, "nedo_cptr", ro, &comp_ptr);
        let cverts_buf = make_buf_init(device, "nedo_cverts", ro, &comp_verts);
        let row_ptr_buf = make_buf_init(device, "nedo_row_ptr", ro, &graph.row_ptr);
        let neighbors_buf = make_buf_init(device, "nedo_neighbors", ro, &neighbors_safe);

        let nedo_u = NedoUniforms {
            n_people,
            n_verts_tpl,
            n_comp_tpl,
            total_verts,
            total_comps,
            person_off: 0,
            vert_off: 0,
            comp_off: 0,
        };
        let u_nedo_buf = make_buf_init(device, "nedo_uniforms", unif, &[nedo_u]);

        let tv = u64::from(total_verts);
        let tc = u64::from(total_comps);
        let zero_verts_stage = vec![[0.0f32; 4]; total_verts as usize];
        let init_ls = DEFAULT_INITIAL_SCALE.max(f32::MIN_POSITIVE).ln();
        let comp_sr_stage = vec![[init_ls, init_ls, init_ls, 1.0f32]; total_comps as usize];

        let grad_buf = make_buf_init(device, "nedo_grad", rw, &zero_verts_stage);
        let last_grad_buf = make_buf_init(device, "nedo_last_grad", rw, &zero_verts_stage);
        let last_upd_buf = make_buf_init(device, "nedo_last_upd", rw, &zero_verts_stage);
        let comp_sr_buf = make_buf_init(device, "nedo_comp_sr", rw, &comp_sr_stage);
        let dir_buf = make_buf(device, "nedo_dir", tv * 16, rw);
        let moves_buf = make_buf(device, "nedo_moves", tv * 16, rw);
        let alpha_buf = make_buf(device, "nedo_alpha", tc * 4, rw);

        let rb_moves_buf = make_buf(device, "nedo_rb_moves", tv * 16, rb_usage);
        let rb_dir_buf = make_buf(device, "nedo_rb_dir", tv * 16, rb_usage);
        let rb_comp_sr_buf = make_buf(device, "nedo_rb_comp_sr", tc * 16, rb_usage);
        let rb_alpha_buf = make_buf(device, "nedo_rb_alpha", tc * 4, rb_usage);

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nedo_v2_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SRC.into()),
        });

        let (bgl_rms, pipe_rms) = make_pipe(
            device,
            &module,
            "nedo_rms_reduce",
            &[
                ube(0),
                sbe(1, true),
                sbe(2, true),
                sbe(3, true),
                sbe(4, true),
                sbe(5, false),
            ],
        );
        let (bgl_apply, pipe_apply) = make_pipe(
            device,
            &module,
            "nedo_apply_moves",
            &[
                ube(0),
                sbe(1, true),
                sbe(2, true),
                sbe(3, true),
                sbe(4, true),
                sbe(5, false),
                sbe(6, false),
                sbe(7, false),
            ],
        );
        let bg_rms = make_bg(
            device,
            "bg_nedo_rms",
            &bgl_rms,
            &[
                &u_nedo_buf,
                &vinfo_buf,
                &cptr_buf,
                &cverts_buf,
                &grad_buf,
                &comp_sr_buf,
            ],
        );
        let bg_apply = make_bg(
            device,
            "bg_nedo_apply",
            &bgl_apply,
            &[
                &u_nedo_buf,
                &vinfo_buf,
                &comp_sr_buf,
                &dir_buf,
                &grad_buf,
                &moves_buf,
                &last_grad_buf,
                &last_upd_buf,
            ],
        );

        let chunk_people = (TARGET_CHUNK_VERTS / n_verts_tpl).clamp(1, n_people);
        let max_chunk_verts = chunk_people
            .checked_mul(n_verts_tpl)
            .ok_or("chunk_verts overflow")?;
        let max_chunk_comps = chunk_people
            .checked_mul(n_comp_tpl)
            .ok_or("chunk_comps overflow")?;

        let (pipe_enc0, pipe_gemm, pipe_ln, pipe_graph, pipe_dir1, pipe_pool, scratch_bytes, plan) =
            if f16_active {
            let module_f16 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("nedo_v2_gemm_f16_wgsl"),
                source: wgpu::ShaderSource::Wgsl(WGSL_GEMM_F16_SRC.into()),
            });
            let (bgl_enc0, pipe_enc0) = make_pipe(
                device,
                &module_f16,
                "nedo_encode0_f16",
                &[
                    ube(0),
                    sbe(1, true),
                    sbe(2, true),
                    sbe(3, true),
                    sbe(4, true),
                    sbe(5, true),
                    sbe(6, true),
                    sbe(7, false),
                ],
            );
            let (bgl_gemm, pipe_gemm) = make_pipe(
                device,
                &module_f16,
                "nedo_gemm_f16_io_64x64",
                &[
                    ube(0),
                    sbe(1, true),
                    sbe(2, true),
                    sbe(3, false),
                    sbe(4, true),
                ],
            );
            let (bgl_ln, pipe_ln) = make_pipe(
                device,
                &module_f16,
                "nedo_layernorm_f16",
                &[ube(0), sbe(1, true), sbe(2, true), sbe(3, false)],
            );
            let (bgl_graph, pipe_graph) = make_pipe(
                device,
                &module_f16,
                "nedo_graph_mean_f16",
                &[ube(0), sbe(1, true), sbe(2, true), sbe(3, true), sbe(4, false)],
            );
            let (bgl_dir1, pipe_dir1) = make_pipe(
                device,
                &module_f16,
                "nedo_dir1_tanh_f16",
                &[ube(0), sbe(1, true), sbe(2, true), sbe(3, false)],
            );
            let (bgl_pool, pipe_pool) = make_pipe(
                device,
                &module_f16,
                "nedo_pool_scale_f16",
                &[
                    ube(0),
                    sbe(1, true),
                    sbe(2, true),
                    sbe(3, true),
                    sbe(4, true),
                    sbe(5, false),
                    sbe(6, false),
                ],
            );

            let mlp_chunk_rows = F16_MLP_CHUNK_ROWS;
            let act_f16_bytes = u64::from(max_chunk_verts) * (NEDO_WIDTH as u64) * 2;
            let mlp_alloc_rows = max_chunk_verts.min(mlp_chunk_rows);
            let mlp_f16_bytes = u64::from(mlp_alloc_rows) * ((4 * NEDO_WIDTH) as u64) * 2;
            let scratch_bytes = act_f16_bytes * 3 + mlp_f16_bytes;
            let h_buf = make_buf(device, "nedo_h_f16", act_f16_bytes, wgpu::BufferUsages::STORAGE);
            let tmp_w_buf =
                make_buf(device, "nedo_tmp_w_f16", act_f16_bytes, wgpu::BufferUsages::STORAGE);
            let tmp_w2_buf =
                make_buf(device, "nedo_tmp_w2_f16", act_f16_bytes, wgpu::BufferUsages::STORAGE);
            let tmp_mlp_buf =
                make_buf(device, "nedo_tmp_mlp_f16", mlp_f16_bytes, wgpu::BufferUsages::STORAGE);
            let w_f16 = weights_f16_buf.as_ref().expect("f16 weights");

            let mk_gemm_bg = |label: &str,
                              u: GemmUniforms,
                              src: &wgpu::Buffer,
                              dst: &wgpu::Buffer| {
                let ub = make_buf_init(device, label, unif, &[u]);
                make_bg(device, label, &bgl_gemm, &[&ub, w_f16, src, dst, &weights_buf])
            };
            let mk_ln_bg = |label: &str,
                            rows: u32,
                            w_off: usize,
                            b_off: usize,
                            src: &wgpu::Buffer,
                            dst: &wgpu::Buffer| {
                let u = GemmUniforms {
                    rows,
                    in_d: NEDO_WIDTH as u32,
                    out_d: NEDO_WIDTH as u32,
                    w_off: w_off as u32,
                    b_off: b_off as u32,
                    act_kind: 0,
                    src_row_off: 0,
                    dst_row_off: 0,
                };
                let ub = make_buf_init(device, label, unif, &[u]);
                make_bg(device, label, &bgl_ln, &[&ub, &weights_buf, src, dst])
            };

            let mut chunks = Vec::new();
            let mut p_start = 0u32;
            while p_start < n_people {
                let p_cnt = (n_people - p_start).min(chunk_people);
                let c_verts = p_cnt * n_verts_tpl;
                let c_comps = p_cnt * n_comp_tpl;
                let u_c = NedoUniforms {
                    n_people: p_cnt,
                    n_verts_tpl,
                    n_comp_tpl,
                    total_verts: c_verts,
                    total_comps: c_comps,
                    // `nedo_v2_gemm_f16.wgsl` maps offsets 20/24/28 to `base_vert`/`base_comp`/`_p2`.
                    person_off: p_start * n_verts_tpl,
                    vert_off: p_start * n_comp_tpl,
                    comp_off: 0,
                };
                let u_c_buf = make_buf_init(device, "nedo_f16_chunk_u", unif, &[u_c]);
                let bg_enc0 = make_bg(
                    device,
                    "bg_nedo_enc0_f16",
                    &bgl_enc0,
                    &[
                        &u_c_buf,
                        &weights_buf,
                        &vinfo_buf,
                        &grad_buf,
                        &last_grad_buf,
                        &last_upd_buf,
                        &comp_sr_buf,
                        &tmp_w_buf,
                    ],
                );
                let bg_enc1 = mk_gemm_bg(
                    "bg_nedo_enc1_f16",
                    GemmUniforms {
                        rows: c_verts,
                        in_d: NEDO_WIDTH as u32,
                        out_d: NEDO_WIDTH as u32,
                        w_off: OFF_ENC1_W as u32,
                        b_off: OFF_ENC1_B as u32,
                        act_kind: 0,
                        src_row_off: 0,
                        dst_row_off: 0,
                    },
                    &tmp_w_buf,
                    &h_buf,
                );
                let bg_ln1 = mk_ln_bg(
                    "bg_nedo_ln1_f16",
                    c_verts,
                    OFF_B_LN1_W,
                    OFF_B_LN1_B,
                    &h_buf,
                    &tmp_w_buf,
                );
                let bg_graph = make_bg(
                    device,
                    "bg_nedo_graph_f16",
                    &bgl_graph,
                    &[&u_c_buf, &row_ptr_buf, &neighbors_buf, &tmp_w_buf, &tmp_w2_buf],
                );
                let bg_proj = mk_gemm_bg(
                    "bg_nedo_proj_f16",
                    GemmUniforms {
                        rows: c_verts,
                        in_d: NEDO_WIDTH as u32,
                        out_d: NEDO_WIDTH as u32,
                        w_off: OFF_B_PROJ_W as u32,
                        b_off: OFF_B_PROJ_B as u32,
                        act_kind: 1,
                        src_row_off: 0,
                        dst_row_off: 0,
                    },
                    &tmp_w2_buf,
                    &h_buf,
                );
                let bg_ln2 = mk_ln_bg(
                    "bg_nedo_ln2_f16",
                    c_verts,
                    OFF_B_LN2_W,
                    OFF_B_LN2_B,
                    &h_buf,
                    &tmp_w_buf,
                );
                let mut mlp_chunks = Vec::new();
                let mut row_start = 0u32;
                while row_start < c_verts {
                    let rows = (c_verts - row_start).min(mlp_chunk_rows);
                    let bg_mlp0 = mk_gemm_bg(
                        "bg_nedo_mlp0_f16",
                        GemmUniforms {
                            rows,
                            in_d: NEDO_WIDTH as u32,
                            out_d: (4 * NEDO_WIDTH) as u32,
                            w_off: OFF_B_MLP0_W as u32,
                            b_off: OFF_B_MLP0_B as u32,
                            act_kind: 3,
                            src_row_off: row_start,
                            dst_row_off: 0,
                        },
                        &tmp_w_buf,
                        &tmp_mlp_buf,
                    );
                    let bg_mlp1 = mk_gemm_bg(
                        "bg_nedo_mlp1_f16",
                        GemmUniforms {
                            rows,
                            in_d: (4 * NEDO_WIDTH) as u32,
                            out_d: NEDO_WIDTH as u32,
                            w_off: OFF_B_MLP1_W as u32,
                            b_off: OFF_B_MLP1_B as u32,
                            act_kind: 1,
                            src_row_off: 0,
                            dst_row_off: row_start,
                        },
                        &tmp_mlp_buf,
                        &h_buf,
                    );
                    mlp_chunks.push(MlpChunk {
                        rows,
                        bg_mlp0,
                        bg_mlp1,
                    });
                    row_start += rows;
                }
                let bg_out_ln = mk_ln_bg(
                    "bg_nedo_out_ln_f16",
                    c_verts,
                    OFF_OUT_LN_W,
                    OFF_OUT_LN_B,
                    &h_buf,
                    &tmp_w_buf,
                );
                let bg_dir0 = mk_gemm_bg(
                    "bg_nedo_dir0_f16",
                    GemmUniforms {
                        rows: c_verts,
                        in_d: NEDO_WIDTH as u32,
                        out_d: NEDO_WIDTH as u32,
                        w_off: OFF_DIR0_W as u32,
                        b_off: OFF_DIR0_B as u32,
                        act_kind: 2,
                        src_row_off: 0,
                        dst_row_off: 0,
                    },
                    &tmp_w_buf,
                    &tmp_w2_buf,
                );
                let bg_dir1 = make_bg(
                    device,
                    "bg_nedo_dir1_f16",
                    &bgl_dir1,
                    &[&u_c_buf, &weights_buf, &tmp_w2_buf, &dir_buf],
                );
                let bg_pool = make_bg(
                    device,
                    "bg_nedo_pool_f16",
                    &bgl_pool,
                    &[
                        &u_c_buf,
                        &weights_buf,
                        &cptr_buf,
                        &cverts_buf,
                        &tmp_w_buf,
                        &comp_sr_buf,
                        &alpha_buf,
                    ],
                );
                chunks.push(PersonChunkF16 {
                    verts: c_verts,
                    comps: c_comps,
                    bg_enc0,
                    bg_enc1,
                    bg_ln1,
                    bg_graph,
                    bg_proj,
                    bg_ln2,
                    mlp_chunks,
                    bg_out_ln,
                    bg_dir0,
                    bg_dir1,
                    bg_pool,
                });
                p_start += p_cnt;
            }
            (
                pipe_enc0,
                pipe_gemm,
                pipe_ln,
                pipe_graph,
                pipe_dir1,
                pipe_pool,
                scratch_bytes,
                ForwardPlan::F16(chunks),
            )
        } else {
            let act_bytes = u64::from(max_chunk_verts) * (NEDO_WIDTH as u64) * 4;
            let mlp_rows = max_chunk_verts.min(MLP_CHUNK_ROWS);
            let mlp_bytes = u64::from(mlp_rows) * ((4 * NEDO_WIDTH) as u64) * 4;
            let scratch_bytes = act_bytes * 3 + mlp_bytes;
            let h_buf = make_buf(device, "nedo_h", act_bytes, wgpu::BufferUsages::STORAGE);
            let tmp_w_buf = make_buf(device, "nedo_tmp_w", act_bytes, wgpu::BufferUsages::STORAGE);
            let tmp_w2_buf = make_buf(device, "nedo_tmp_w2", act_bytes, wgpu::BufferUsages::STORAGE);
            let tmp_mlp_buf =
                make_buf(device, "nedo_tmp_mlp", mlp_bytes, wgpu::BufferUsages::STORAGE);

            let (bgl_enc0, pipe_enc0) = make_pipe(
                device,
                &module,
                "nedo_encode0",
                &[
                    ube(0),
                    sbe(1, true),
                    sbe(2, true),
                    sbe(3, true),
                    sbe(4, true),
                    sbe(5, true),
                    sbe(6, true),
                    sbe(7, false),
                ],
            );
            let (bgl_gemm, pipe_gemm) = make_pipe(
                device,
                &module,
                "nedo_gemm_tiled",
                &[ube(0), sbe(1, true), sbe(2, true), sbe(3, false)],
            );
            let (bgl_ln, pipe_ln) = make_pipe(
                device,
                &module,
                "nedo_layernorm",
                &[ube(0), sbe(1, true), sbe(2, true), sbe(3, false)],
            );
            let (bgl_graph, pipe_graph) = make_pipe(
                device,
                &module,
                "nedo_graph_mean",
                &[ube(0), sbe(1, true), sbe(2, true), sbe(3, true), sbe(4, false)],
            );
            let (bgl_dir1, pipe_dir1) = make_pipe(
                device,
                &module,
                "nedo_dir1_tanh",
                &[ube(0), sbe(1, true), sbe(2, true), sbe(3, false)],
            );
            let (bgl_pool, pipe_pool) = make_pipe(
                device,
                &module,
                "nedo_pool_scale",
                &[
                    ube(0),
                    sbe(1, true),
                    sbe(2, true),
                    sbe(3, true),
                    sbe(4, true),
                    sbe(5, false),
                    sbe(6, false),
                ],
            );

            let mk_gemm_bg = |label: &str,
                              u: GemmUniforms,
                              src: &wgpu::Buffer,
                              dst: &wgpu::Buffer| {
                let ub = make_buf_init(device, label, unif, &[u]);
                make_bg(device, label, &bgl_gemm, &[&ub, &weights_buf, src, dst])
            };
            let mk_ln_bg = |label: &str,
                            rows: u32,
                            w_off: usize,
                            b_off: usize,
                            src: &wgpu::Buffer,
                            dst: &wgpu::Buffer| {
                let u = GemmUniforms {
                    rows,
                    in_d: NEDO_WIDTH as u32,
                    out_d: NEDO_WIDTH as u32,
                    w_off: w_off as u32,
                    b_off: b_off as u32,
                    act_kind: 0,
                    src_row_off: 0,
                    dst_row_off: 0,
                };
                let ub = make_buf_init(device, label, unif, &[u]);
                make_bg(device, label, &bgl_ln, &[&ub, &weights_buf, src, dst])
            };

            let mk_body = |tag: &str,
                           body_people: u32,
                           body_verts: u32,
                           body_comps: u32|
             -> ChunkBodyBindGroups {
                let body_nedo_u = NedoUniforms {
                    n_people: body_people,
                    n_verts_tpl,
                    n_comp_tpl,
                    total_verts: body_verts,
                    total_comps: body_comps,
                    person_off: 0,
                    vert_off: 0,
                    comp_off: 0,
                };
                let u_body_nedo = make_buf_init(
                    device,
                    &format!("nedo_u_body_{tag}"),
                    unif,
                    &[body_nedo_u],
                );
                let bg_enc1 = mk_gemm_bg(
                    &format!("bg_nedo_enc1_{tag}"),
                    GemmUniforms {
                        rows: body_verts,
                        in_d: NEDO_WIDTH as u32,
                        out_d: NEDO_WIDTH as u32,
                        w_off: OFF_ENC1_W as u32,
                        b_off: OFF_ENC1_B as u32,
                        act_kind: 0,
                        src_row_off: 0,
                        dst_row_off: 0,
                    },
                    &tmp_w_buf,
                    &h_buf,
                );
                let bg_ln1 = mk_ln_bg(
                    &format!("bg_nedo_ln1_{tag}"),
                    body_verts,
                    OFF_B_LN1_W,
                    OFF_B_LN1_B,
                    &h_buf,
                    &tmp_w_buf,
                );
                let bg_graph = make_bg(
                    device,
                    &format!("bg_nedo_graph_{tag}"),
                    &bgl_graph,
                    &[
                        &u_body_nedo,
                        &row_ptr_buf,
                        &neighbors_buf,
                        &tmp_w_buf,
                        &tmp_w2_buf,
                    ],
                );
                let bg_proj = mk_gemm_bg(
                    &format!("bg_nedo_proj_{tag}"),
                    GemmUniforms {
                        rows: body_verts,
                        in_d: NEDO_WIDTH as u32,
                        out_d: NEDO_WIDTH as u32,
                        w_off: OFF_B_PROJ_W as u32,
                        b_off: OFF_B_PROJ_B as u32,
                        act_kind: 1,
                        src_row_off: 0,
                        dst_row_off: 0,
                    },
                    &tmp_w2_buf,
                    &h_buf,
                );
                let bg_ln2 = mk_ln_bg(
                    &format!("bg_nedo_ln2_{tag}"),
                    body_verts,
                    OFF_B_LN2_W,
                    OFF_B_LN2_B,
                    &h_buf,
                    &tmp_w_buf,
                );
                let mut mlp_chunks = Vec::new();
                let mut row_start = 0u32;
                while row_start < body_verts {
                    let rows = (body_verts - row_start).min(MLP_CHUNK_ROWS);
                    let bg_mlp0 = mk_gemm_bg(
                        &format!("bg_nedo_mlp0_{tag}"),
                        GemmUniforms {
                            rows,
                            in_d: NEDO_WIDTH as u32,
                            out_d: (4 * NEDO_WIDTH) as u32,
                            w_off: OFF_B_MLP0_W as u32,
                            b_off: OFF_B_MLP0_B as u32,
                            act_kind: 3,
                            src_row_off: row_start,
                            dst_row_off: 0,
                        },
                        &tmp_w_buf,
                        &tmp_mlp_buf,
                    );
                    let bg_mlp1 = mk_gemm_bg(
                        &format!("bg_nedo_mlp1_{tag}"),
                        GemmUniforms {
                            rows,
                            in_d: (4 * NEDO_WIDTH) as u32,
                            out_d: NEDO_WIDTH as u32,
                            w_off: OFF_B_MLP1_W as u32,
                            b_off: OFF_B_MLP1_B as u32,
                            act_kind: 1,
                            src_row_off: 0,
                            dst_row_off: row_start,
                        },
                        &tmp_mlp_buf,
                        &h_buf,
                    );
                    mlp_chunks.push(MlpChunk {
                        rows,
                        bg_mlp0,
                        bg_mlp1,
                    });
                    row_start += rows;
                }
                let bg_out_ln = mk_ln_bg(
                    &format!("bg_nedo_out_ln_{tag}"),
                    body_verts,
                    OFF_OUT_LN_W,
                    OFF_OUT_LN_B,
                    &h_buf,
                    &tmp_w_buf,
                );
                let bg_dir0 = mk_gemm_bg(
                    &format!("bg_nedo_dir0_{tag}"),
                    GemmUniforms {
                        rows: body_verts,
                        in_d: NEDO_WIDTH as u32,
                        out_d: NEDO_WIDTH as u32,
                        w_off: OFF_DIR0_W as u32,
                        b_off: OFF_DIR0_B as u32,
                        act_kind: 2,
                        src_row_off: 0,
                        dst_row_off: 0,
                    },
                    &tmp_w_buf,
                    &tmp_w2_buf,
                );
                ChunkBodyBindGroups {
                    bg_enc1,
                    bg_ln1,
                    bg_graph,
                    bg_proj,
                    bg_ln2,
                    mlp_chunks,
                    bg_out_ln,
                    bg_dir0,
                }
            };

            let body_full = Box::new(mk_body("full", chunk_people, max_chunk_verts, max_chunk_comps));
            let tail_people = n_people % chunk_people;
            let body_tail = if tail_people != 0 {
                Some(Box::new(mk_body(
                    "tail",
                    tail_people,
                    tail_people * n_verts_tpl,
                    tail_people * n_comp_tpl,
                )))
            } else {
                None
            };

            let mut person_chunks = Vec::with_capacity(n_people.div_ceil(chunk_people) as usize);
            let mut person_off = 0u32;
            while person_off < n_people {
                let chunk_p = (n_people - person_off).min(chunk_people);
                let chunk_v = chunk_p * n_verts_tpl;
                let chunk_c = chunk_p * n_comp_tpl;
                let chunk_u = NedoUniforms {
                    n_people: chunk_p,
                    n_verts_tpl,
                    n_comp_tpl,
                    total_verts: chunk_v,
                    total_comps: chunk_c,
                    person_off,
                    vert_off: person_off * n_verts_tpl,
                    comp_off: person_off * n_comp_tpl,
                };
                let u_chunk_buf = make_buf_init(
                    device,
                    &format!("nedo_u_chunk_{person_off}"),
                    unif,
                    &[chunk_u],
                );
                let bg_enc0 = make_bg(
                    device,
                    &format!("bg_nedo_enc0_{person_off}"),
                    &bgl_enc0,
                    &[
                        &u_chunk_buf,
                        &weights_buf,
                        &vinfo_buf,
                        &grad_buf,
                        &last_grad_buf,
                        &last_upd_buf,
                        &comp_sr_buf,
                        &tmp_w_buf,
                    ],
                );
                let bg_dir1 = make_bg(
                    device,
                    &format!("bg_nedo_dir1_{person_off}"),
                    &bgl_dir1,
                    &[&u_chunk_buf, &weights_buf, &tmp_w2_buf, &dir_buf],
                );
                let bg_pool = make_bg(
                    device,
                    &format!("bg_nedo_pool_{person_off}"),
                    &bgl_pool,
                    &[
                        &u_chunk_buf,
                        &weights_buf,
                        &cptr_buf,
                        &cverts_buf,
                        &tmp_w_buf,
                        &comp_sr_buf,
                        &alpha_buf,
                    ],
                );
                person_chunks.push(PersonChunk {
                    verts: chunk_v,
                    comps: chunk_c,
                    is_tail: chunk_p != chunk_people,
                    bg_enc0,
                    bg_dir1,
                    bg_pool,
                });
                person_off += chunk_p;
            }
            (
                pipe_enc0,
                pipe_gemm,
                pipe_ln,
                pipe_graph,
                pipe_dir1,
                pipe_pool,
                scratch_bytes,
                ForwardPlan::F32 {
                    body_full,
                    body_tail,
                    person_chunks,
                },
            )
        };

        let (ts_query_set, ts_resolve_buf, ts_readback_buf) =
            create_timestamp_resources(device, "nedo_net_ts");

        Ok(Self {
            n_people,
            n_verts_tpl,
            n_comp_tpl,
            total_verts,
            total_comps,
            chunk_people,
            scratch_bytes,
            f16_active,
            adapter_name: String::new(),
            module,
            grad_buf,
            last_grad_buf,
            last_upd_buf,
            comp_sr_buf,
            dir_buf,
            moves_buf,
            alpha_buf,
            rb_moves_buf,
            rb_dir_buf,
            rb_comp_sr_buf,
            rb_alpha_buf,
            grad_stage: vec![[0.0; 4]; total_verts as usize],
            zero_verts_stage,
            comp_sr_stage,
            ts_query_set,
            ts_resolve_buf,
            ts_readback_buf,
            pipe_rms,
            pipe_enc0,
            pipe_gemm,
            pipe_ln,
            pipe_graph,
            pipe_dir1,
            pipe_pool,
            pipe_apply,
            bg_rms,
            plan,
            bg_apply,
        })
    }

    /// Returns the unpadded `NEDO0001` parameter byte count (`113,574 * 4 = 454,296 B`;
    /// the GPU storage buffer is zero-padded by `+8 B` to `454,304 B` for `vec4<f32>` alignment).
    #[must_use]
    pub fn weights_bytes(&self) -> u64 {
        (NEDO_PARAM_COUNT * size_of::<f32>()) as u64
    }

    /// Returns `true` if the opt-in `SHADER_F16` (`BK=32`, packed `f16` weights)
    /// GEMM pipeline is active on this instance.
    #[must_use]
    pub fn is_f16_active(&self) -> bool {
        self.f16_active
    }

    /// Returns the active GPU GEMM weight storage size (`227,152 B` packed `f16` when
    /// [`Self::is_f16_active`] is `true`, otherwise `454,304 B` padded `f32`).
    #[must_use]
    pub fn gemm_weights_bytes(&self) -> u64 {
        if self.f16_active {
            (NEDO_PARAM_COUNT_PADDED * size_of::<u16>()) as u64
        } else {
            (NEDO_PARAM_COUNT_PADDED * size_of::<f32>()) as u64
        }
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
    pub fn n_verts_per_person(&self) -> u32 {
        self.n_verts_tpl
    }

    #[must_use]
    pub fn n_components_per_person(&self) -> u32 {
        self.n_comp_tpl
    }

    #[must_use]
    pub fn total_verts(&self) -> u32 {
        self.total_verts
    }

    /// Number of people processed together per SLC-resident chunk.
    #[must_use]
    pub fn chunk_people(&self) -> u32 {
        self.chunk_people
    }

    /// Total GPU activation scratch bytes (`h_buf + tmp_w_buf + tmp_w2_buf + tmp_mlp_buf`).
    #[must_use]
    pub fn scratch_bytes(&self) -> u64 {
        self.scratch_bytes
    }

    #[must_use]
    pub fn grad_buffer(&self) -> &wgpu::Buffer {
        &self.grad_buf
    }

    #[must_use]
    pub fn moves_buffer(&self) -> &wgpu::Buffer {
        &self.moves_buf
    }

    #[must_use]
    pub fn comp_scale_rms_buffer(&self) -> &wgpu::Buffer {
        &self.comp_sr_buf
    }

    pub(crate) fn shader_module(&self) -> &wgpu::ShaderModule {
        &self.module
    }

    /// Zeroes `last_gradient` and `last_update` history buffers on GPU.
    pub fn reset_history(&self, queue: &wgpu::Queue) {
        let raw = bytemuck::cast_slice(&self.zero_verts_stage);
        queue.write_buffer(&self.last_grad_buf, 0, raw);
        queue.write_buffer(&self.last_upd_buf, 0, raw);
    }

    /// Uploads per-component `log_scale` (`len == total_comps`) onto GPU.
    pub fn write_log_scales(&mut self, queue: &wgpu::Queue, log_scales: &[Vec3]) {
        assert_eq!(
            log_scales.len(),
            self.total_comps as usize,
            "log_scales length must equal n_people * n_comp_tpl"
        );
        for (dst, &ls) in self.comp_sr_stage.iter_mut().zip(log_scales) {
            *dst = [ls.x, ls.y, ls.z, 1.0];
        }
        queue.write_buffer(&self.comp_sr_buf, 0, bytemuck::cast_slice(&self.comp_sr_stage));
    }

    /// Uploads `grads` (`len == total_verts`) and optional `log_scales` onto GPU without submitting.
    pub fn upload_inputs(
        &mut self,
        queue: &wgpu::Queue,
        grads: &[Vec3],
        log_scales: Option<&[Vec3]>,
        reset_history: bool,
    ) {
        assert_eq!(
            grads.len(),
            self.total_verts as usize,
            "grads length must equal n_people * n_verts_tpl"
        );
        for (dst, &g) in self.grad_stage.iter_mut().zip(grads) {
            *dst = [g.x, g.y, g.z, 0.0];
        }
        queue.write_buffer(&self.grad_buf, 0, bytemuck::cast_slice(&self.grad_stage));
        if let Some(ls) = log_scales {
            self.write_log_scales(queue, ls);
        }
        if reset_history {
            self.reset_history(queue);
        }
    }

    /// Appends all `NedoNet` forward compute dispatches into an active `ComputePass`.
    pub fn encode_forward_into_pass(&self, pass: &mut wgpu::ComputePass<'_>) {
        let wg_v256 = self.total_verts.div_ceil(256);

        pass.set_pipeline(&self.pipe_rms);
        pass.set_bind_group(0, &self.bg_rms, &[]);
        pass.dispatch_workgroups(self.total_comps, 1, 1);

        const WG_N96: u32 = (NEDO_WIDTH as u32).div_ceil(64); // 2
        const WG_N384: u32 = ((4 * NEDO_WIDTH) as u32).div_ceil(64); // 6
        match &self.plan {
            ForwardPlan::F16(chunks) => {
                for c in chunks {
                    let wg_v32 = c.verts.div_ceil(32);
                    let wg_v64 = c.verts.div_ceil(64);

                    pass.set_pipeline(&self.pipe_enc0);
                    pass.set_bind_group(0, &c.bg_enc0, &[]);
                    pass.dispatch_workgroups(wg_v32, 1, 1);

                    pass.set_pipeline(&self.pipe_gemm);
                    pass.set_bind_group(0, &c.bg_enc1, &[]);
                    pass.dispatch_workgroups(WG_N96, wg_v64, 1);

                    pass.set_pipeline(&self.pipe_ln);
                    pass.set_bind_group(0, &c.bg_ln1, &[]);
                    pass.dispatch_workgroups(wg_v32, 1, 1);

                    pass.set_pipeline(&self.pipe_graph);
                    pass.set_bind_group(0, &c.bg_graph, &[]);
                    pass.dispatch_workgroups(wg_v32, 1, 1);

                    pass.set_pipeline(&self.pipe_gemm);
                    pass.set_bind_group(0, &c.bg_proj, &[]);
                    pass.dispatch_workgroups(WG_N96, wg_v64, 1);

                    pass.set_pipeline(&self.pipe_ln);
                    pass.set_bind_group(0, &c.bg_ln2, &[]);
                    pass.dispatch_workgroups(wg_v32, 1, 1);

                    pass.set_pipeline(&self.pipe_gemm);
                    for mc in &c.mlp_chunks {
                        let wg_cm = mc.rows.div_ceil(64);
                        pass.set_bind_group(0, &mc.bg_mlp0, &[]);
                        pass.dispatch_workgroups(WG_N384, wg_cm, 1);
                        pass.set_bind_group(0, &mc.bg_mlp1, &[]);
                        pass.dispatch_workgroups(WG_N96, wg_cm, 1);
                    }

                    pass.set_pipeline(&self.pipe_ln);
                    pass.set_bind_group(0, &c.bg_out_ln, &[]);
                    pass.dispatch_workgroups(wg_v32, 1, 1);

                    pass.set_pipeline(&self.pipe_gemm);
                    pass.set_bind_group(0, &c.bg_dir0, &[]);
                    pass.dispatch_workgroups(WG_N96, wg_v64, 1);

                    pass.set_pipeline(&self.pipe_dir1);
                    pass.set_bind_group(0, &c.bg_dir1, &[]);
                    pass.dispatch_workgroups(wg_v32, 1, 1);

                    pass.set_pipeline(&self.pipe_pool);
                    pass.set_bind_group(0, &c.bg_pool, &[]);
                    pass.dispatch_workgroups(c.comps, 1, 1);
                }
            }
            ForwardPlan::F32 {
                body_full,
                body_tail,
                person_chunks,
            } => {
                for chunk in person_chunks {
                    let body = if chunk.is_tail {
                        body_tail.as_deref().unwrap_or(body_full.as_ref())
                    } else {
                        body_full.as_ref()
                    };
                    let wg_v32 = chunk.verts.div_ceil(32);
                    let wg_v64 = chunk.verts.div_ceil(64);

                    pass.set_pipeline(&self.pipe_enc0);
                    pass.set_bind_group(0, &chunk.bg_enc0, &[]);
                    pass.dispatch_workgroups(wg_v32, 1, 1);

                    pass.set_pipeline(&self.pipe_gemm);
                    pass.set_bind_group(0, &body.bg_enc1, &[]);
                    pass.dispatch_workgroups(WG_N96, wg_v64, 1);

                    pass.set_pipeline(&self.pipe_ln);
                    pass.set_bind_group(0, &body.bg_ln1, &[]);
                    pass.dispatch_workgroups(wg_v32, 1, 1);

                    pass.set_pipeline(&self.pipe_graph);
                    pass.set_bind_group(0, &body.bg_graph, &[]);
                    pass.dispatch_workgroups(wg_v32, 1, 1);

                    pass.set_pipeline(&self.pipe_gemm);
                    pass.set_bind_group(0, &body.bg_proj, &[]);
                    pass.dispatch_workgroups(WG_N96, wg_v64, 1);

                    pass.set_pipeline(&self.pipe_ln);
                    pass.set_bind_group(0, &body.bg_ln2, &[]);
                    pass.dispatch_workgroups(wg_v32, 1, 1);

                    pass.set_pipeline(&self.pipe_gemm);
                    for mlp in &body.mlp_chunks {
                        let wg_cm = mlp.rows.div_ceil(64);
                        pass.set_bind_group(0, &mlp.bg_mlp0, &[]);
                        pass.dispatch_workgroups(WG_N384, wg_cm, 1);
                        pass.set_bind_group(0, &mlp.bg_mlp1, &[]);
                        pass.dispatch_workgroups(WG_N96, wg_cm, 1);
                    }

                    pass.set_pipeline(&self.pipe_ln);
                    pass.set_bind_group(0, &body.bg_out_ln, &[]);
                    pass.dispatch_workgroups(wg_v32, 1, 1);

                    pass.set_pipeline(&self.pipe_gemm);
                    pass.set_bind_group(0, &body.bg_dir0, &[]);
                    pass.dispatch_workgroups(WG_N96, wg_v64, 1);

                    pass.set_pipeline(&self.pipe_dir1);
                    pass.set_bind_group(0, &chunk.bg_dir1, &[]);
                    pass.dispatch_workgroups(wg_v32, 1, 1);

                    pass.set_pipeline(&self.pipe_pool);
                    pass.set_bind_group(0, &chunk.bg_pool, &[]);
                    pass.dispatch_workgroups(chunk.comps, 1, 1);
                }
            }
        }

        pass.set_pipeline(&self.pipe_apply);
        pass.set_bind_group(0, &self.bg_apply, &[]);
        pass.dispatch_workgroups(wg_v256, 1, 1);
    }

    /// Encodes one full `NedoNet` forward pass (with optional GPU timestamp queries)
    /// into `encoder`.
    pub fn encode_forward(&self, encoder: &mut wgpu::CommandEncoder) {
        let ts_writes = self
            .ts_query_set
            .as_ref()
            .map(|qs| wgpu::ComputePassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("nedo_net_forward"),
            timestamp_writes: ts_writes,
        });
        self.encode_forward_into_pass(&mut pass);
        drop(pass);
        if let (Some(qs), Some(res)) = (&self.ts_query_set, &self.ts_resolve_buf) {
            encoder.resolve_query_set(qs, 0..2, res, 0);
        }
    }

    /// Runs one batched forward pass on GPU and reads back `moves`, `directions`,
    /// `alpha`, and updated `log_scale`.
    ///
    /// Pass `log_scales = &[]` to keep the on-GPU `log_scale` carried from the previous
    /// round, or pass `&[Vec3]` of length `n_people * n_comp_tpl` to set it explicitly.
    ///
    /// # Errors
    /// Fails if input lengths mismatch or GPU buffer readback fails.
    pub fn forward_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        grads: &[Vec3],
        log_scales: &[Vec3],
        reset_history: bool,
    ) -> Result<NedoGpuForwardOut, String> {
        if grads.len() != self.total_verts as usize {
            return Err(format!(
                "grads len ({}) != total_verts ({})",
                grads.len(),
                self.total_verts
            ));
        }
        if !log_scales.is_empty() && log_scales.len() != self.total_comps as usize {
            return Err(format!(
                "log_scales len ({}) != total_comps ({})",
                log_scales.len(),
                self.total_comps
            ));
        }
        let ls_opt = if log_scales.is_empty() {
            None
        } else {
            Some(log_scales)
        };
        self.upload_inputs(queue, grads, ls_opt, reset_history);

        let v_bytes = u64::from(self.total_verts) * 16;
        let c4_bytes = u64::from(self.total_comps) * 16;
        let c1_bytes = u64::from(self.total_comps) * 4;

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nedo_forward_batch"),
        });
        self.encode_forward(&mut enc);
        enc.copy_buffer_to_buffer(&self.moves_buf, 0, &self.rb_moves_buf, 0, v_bytes);
        enc.copy_buffer_to_buffer(&self.dir_buf, 0, &self.rb_dir_buf, 0, v_bytes);
        enc.copy_buffer_to_buffer(&self.comp_sr_buf, 0, &self.rb_comp_sr_buf, 0, c4_bytes);
        enc.copy_buffer_to_buffer(&self.alpha_buf, 0, &self.rb_alpha_buf, 0, c1_bytes);
        queue.submit([enc.finish()]);

        let s_m = self.rb_moves_buf.slice(..v_bytes);
        let s_d = self.rb_dir_buf.slice(..v_bytes);
        let s_c = self.rb_comp_sr_buf.slice(..c4_bytes);
        let s_a = self.rb_alpha_buf.slice(..c1_bytes);

        let (tx_m, rx_m) = std::sync::mpsc::channel();
        let (tx_d, rx_d) = std::sync::mpsc::channel();
        let (tx_c, rx_c) = std::sync::mpsc::channel();
        let (tx_a, rx_a) = std::sync::mpsc::channel();

        s_m.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx_m.send(r);
        });
        s_d.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx_d.send(r);
        });
        s_c.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx_c.send(r);
        });
        s_a.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx_a.send(r);
        });

        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        rx_m.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        rx_d.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        rx_c.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        rx_a.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;

        let moves: Vec<Vec3> = {
            let view = s_m.get_mapped_range().map_err(|e| e.to_string())?;
            let raw: &[[f32; 4]] = bytemuck::cast_slice(&view);
            raw.iter().map(|v| Vec3::new(v[0], v[1], v[2])).collect()
        };
        let directions: Vec<Vec3> = {
            let view = s_d.get_mapped_range().map_err(|e| e.to_string())?;
            let raw: &[[f32; 4]] = bytemuck::cast_slice(&view);
            raw.iter().map(|v| Vec3::new(v[0], v[1], v[2])).collect()
        };
        let log_scale: Vec<Vec3> = {
            let view = s_c.get_mapped_range().map_err(|e| e.to_string())?;
            let raw: &[[f32; 4]] = bytemuck::cast_slice(&view);
            raw.iter().map(|v| Vec3::new(v[0], v[1], v[2])).collect()
        };
        let alpha: Vec<f32> = {
            let view = s_a.get_mapped_range().map_err(|e| e.to_string())?;
            let raw: &[f32] = bytemuck::cast_slice(&view);
            raw.to_vec()
        };

        self.rb_moves_buf.unmap();
        self.rb_dir_buf.unmap();
        self.rb_comp_sr_buf.unmap();
        self.rb_alpha_buf.unmap();

        Ok(NedoGpuForwardOut {
            moves,
            directions,
            alpha,
            log_scale,
        })
    }

    /// Reads the GPU hardware execution time (milliseconds) of the last `encode_forward` pass.
    pub fn read_last_gpu_ms(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f32> {
        read_timestamp_ms(
            device,
            queue,
            self.ts_resolve_buf.as_ref()?,
            self.ts_readback_buf.as_ref()?,
        )
    }

    /// Blocks until all submitted GPU work completes.
    pub fn wait_idle(&self, device: &wgpu::Device) {
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
}

struct ClothTemplate {
    at: Vec<Vec3>,
    light: Vec<f32>,
    thick: Vec<f32>,
    graph: MeshGraph,
    weaves: Vec<GpuWeave>,
    weave_inc_ptr: Vec<u32>,
    weave_inc_ent: Vec<u32>,
    hinges: Vec<GpuHinge>,
    hinge_inc_ptr: Vec<u32>,
    hinge_inc_ent: Vec<u32>,
}

/// Builds exact Savile `Weave` & `Hinge` tables (`savile/src/solver.rs:281-334`) plus
/// zero-atomic vertex-gather CSR incidence lists from `&[(&Sewn, &Fabric)]`.
fn build_cloth_template(garments: &[(&Sewn, &Fabric)]) -> Result<ClothTemplate, String> {
    if garments.is_empty() {
        return Err("garments slice must not be empty".into());
    }
    let mut at = Vec::new();
    let mut light = Vec::new();
    let mut thick = Vec::new();
    let mut edges: Vec<[u32; 2]> = Vec::new();
    let mut weaves: Vec<GpuWeave> = Vec::new();
    let mut hinges: Vec<GpuHinge> = Vec::new();

    for &(g, f) in garments {
        let first = at.len();
        at.extend_from_slice(&g.at);
        thick.resize(at.len(), f.thick);
        let twice = |i: u32| -> f32 {
            let e = g.edge[i as usize];
            if e[0] < 0.020 || e[2] < 0.008 {
                1.0
            } else {
                0.0
            }
        };
        let mut mass = vec![0.0f32; g.at.len()];
        let mut sides: HashMap<[u32; 2], Vec<(u32, f32, f32, f32)>> = HashMap::new();
        for (n, (t, q)) in g.tris.iter().zip(&g.flat).enumerate() {
            let short = |p: Vec2| {
                g.snug
                    .get(n)
                    .map_or(p, |(way, k)| p - *way * (p.dot(*way) * (1.0 - k)))
            };
            let q = g.rest.get(n).unwrap_or(q).map(short);
            let (e1, e2) = (q[1] - q[0], q[2] - q[0]);
            let det = e1.perp_dot(e2);
            let area = det.abs() * 0.5;
            let double = 1.0 + t.iter().map(|i| twice(*i)).sum::<f32>() / 3.0;
            for i in t {
                mass[*i as usize] += f.weight * area * double / 3.0;
            }
            let ids = t.map(|i| i + first as u32);
            let u = Vec2::new(e2.y, -e1.y) / det;
            let v = Vec2::new(-e2.x, e1.x) / det;
            let soft = f.pull.map(|k| 1.0 / (k * double * area));
            let inv_soft = [
                (1.0 / f64::from(soft[0]).max(1.0e-30)) as f32,
                (1.0 / f64::from(soft[1]).max(1.0e-30)) as f32,
                (1.0 / f64::from(soft[2]).max(1.0e-30)) as f32,
                0.0,
            ];
            weaves.push(GpuWeave {
                ids: [ids[0], ids[1], ids[2], 0],
                uv: [u.x, u.y, v.x, v.y],
                inv_soft,
            });
            for k in 0..3 {
                let (a, b, c) = (k, (k + 1) % 3, (k + 2) % 3);
                let cot = |o: usize, p: usize, r: usize| -> f32 {
                    let (x, y) = (q[p] - q[o], q[r] - q[o]);
                    x.dot(y) / x.perp_dot(y).abs().max(1e-12)
                };
                let (ia, ib) = (ids[a], ids[b]);
                let (ca, cb) = (cot(a, b, c), cot(b, a, c));
                let (key, ca, cb) = if ia < ib {
                    ([ia, ib], ca, cb)
                } else {
                    ([ib, ia], cb, ca)
                };
                sides.entry(key).or_default().push((ids[c], ca, cb, area));
            }
        }
        light.extend(mass.iter().map(|m| 1.0 / m.max(1e-9)));
        let mut sides: Vec<_> = sides.into_iter().collect();
        sides.sort_by_key(|s| s.0);
        for (e, two) in sides {
            edges.push(e);
            if let [(c, ca, cb, x), (d, da, db, y)] = two[..] {
                let k = [cb + db, ca + da, -(ca + cb), -(da + db)];
                let double =
                    1.0 + 3.0 * (twice(e[0] - first as u32) + twice(e[1] - first as u32));
                let area = x + y;
                let soft = area / (3.0 * f.bend * double);
                let k_b = (1.0 / f64::from(soft).max(1.0e-30)) as f32;
                hinges.push(GpuHinge {
                    ids: [e[0], e[1], c, d],
                    k,
                    params: [k_b, area, f.crease[0], f.crease[1]],
                });
            }
        }
    }

    let n_verts = at.len();
    if n_verts == 0 {
        return Err("garments have zero vertices".into());
    }
    let graph = MeshGraph::from_edges(&edges, n_verts);

    let mut w_lists: Vec<Vec<u32>> = vec![Vec::new(); n_verts];
    for (wi, w) in weaves.iter().enumerate() {
        let wi_u = u32::try_from(wi).map_err(|_| "weave index overflow")?;
        for corner in 0..3u32 {
            let v = w.ids[corner as usize] as usize;
            w_lists[v].push((wi_u << 2) | corner);
        }
    }
    let mut weave_inc_ptr = Vec::with_capacity(n_verts + 1);
    let mut weave_inc_ent = Vec::with_capacity(weaves.len() * 3);
    weave_inc_ptr.push(0u32);
    for list in &w_lists {
        weave_inc_ent.extend_from_slice(list);
        weave_inc_ptr.push(weave_inc_ent.len() as u32);
    }

    let mut h_lists: Vec<Vec<u32>> = vec![Vec::new(); n_verts];
    for (hi, h) in hinges.iter().enumerate() {
        let hi_u = u32::try_from(hi).map_err(|_| "hinge index overflow")?;
        for corner in 0..4u32 {
            let v = h.ids[corner as usize] as usize;
            h_lists[v].push((hi_u << 2) | corner);
        }
    }
    let mut hinge_inc_ptr = Vec::with_capacity(n_verts + 1);
    let mut hinge_inc_ent = Vec::with_capacity(hinges.len() * 4);
    hinge_inc_ptr.push(0u32);
    for list in &h_lists {
        hinge_inc_ent.extend_from_slice(list);
        hinge_inc_ptr.push(hinge_inc_ent.len() as u32);
    }

    Ok(ClothTemplate {
        at,
        light,
        thick,
        graph,
        weaves,
        weave_inc_ptr,
        weave_inc_ent,
        hinges,
        hinge_inc_ptr,
        hinge_inc_ent,
    })
}

/// Poses all `17` `AnatomyAsset::capsules()` into world/pose space using bone `mats`.
#[must_use]
pub fn posed_anatomy_capsules(anatomy: &AnatomyAsset, mats: &[Affine]) -> Vec<Capsule> {
    if mats.is_empty() {
        return Vec::new();
    }
    anatomy
        .capsules()
        .iter()
        .map(|cap| {
            let bi = (cap.name_id as usize).min(mats.len().saturating_sub(1));
            let m = &mats[bi];
            let a = affine_point(m, [cap.a[0], cap.a[1], cap.a[2]]);
            let b = affine_point(m, [cap.b[0], cap.b[1], cap.b[2]]);
            Capsule {
                a: [a[0], a[1], a[2], 1.0],
                b: [b[0], b[1], b[2], 1.0],
                radius: cap.radius,
                flags: cap.flags,
                group: cap.group,
                name_id: cap.name_id,
            }
        })
        .collect()
}

/// Computes the maximum capsule penetration depth (metres, `>= 0.0`) of free cloth
/// vertices against `capsules` (`radius + extra_clearance`).
#[must_use]
pub fn max_capsule_penetration_m(
    positions: &[Vec3],
    pinned: &[bool],
    capsules: &[Capsule],
    extra_clearance: f32,
) -> f32 {
    let mut max_pen = 0.0f32;
    for (i, &p) in positions.iter().enumerate() {
        if pinned.get(i).copied().unwrap_or(false) {
            continue;
        }
        for cap in capsules {
            let a = Vec3::new(cap.a[0], cap.a[1], cap.a[2]);
            let b = Vec3::new(cap.b[0], cap.b[1], cap.b[2]);
            let ab = b - a;
            let ab2 = ab.length_squared();
            let seg_t = if ab2 > 1.0e-10 {
                (p - a).dot(ab) / ab2
            } else {
                0.0
            }
            .clamp(0.0, 1.0);
            let closest = a + ab * seg_t;
            let dist = p.distance(closest);
            let pen = (cap.radius + extra_clearance) - dist;
            if pen > max_pen {
                max_pen = pen;
            }
        }
    }
    max_pen
}

/// Full zero-readback GPU closed-loop cloth solver combining Savile implicit-Euler
/// elastic + hinge energy gradients, [`NedoNetGpu`], and analytic multi-capsule
/// body collision across `n_people` batched instances.
pub struct NedoClothBatchGpu {
    net: NedoNetGpu,
    n_people: u32,
    n_verts_tpl: u32,
    n_comp_tpl: u32,
    n_hinges_tpl: u32,
    total_verts: u32,
    total_comps: u32,
    drag: f32,
    gravity: Vec3,
    body_margin: f32,
    adapter_name: String,

    uniform_buf: wgpu::Buffer,
    vphys_buf: wgpu::Buffer,
    x_cur_buf: wgpu::Buffer,
    vel_buf: wgpu::Buffer,
    caps_buf: wgpu::Buffer,
    caps_capacity: usize,
    caps_stage: Vec<GpuCapsule>,
    gpu_cap_poser: Option<GpuCapsulePoser>,
    last_n_caps: u32,
    use_gpu_capsules_this_step: bool,

    rb_vec4_buf: wgpu::Buffer,
    vec4_stage: Vec<[f32; 4]>,

    ts_query_set: Option<wgpu::QuerySet>,
    ts_resolve_buf: Option<wgpu::Buffer>,
    ts_readback_buf: Option<wgpu::Buffer>,

    bgl_collide: wgpu::BindGroupLayout,
    bgl_project: wgpu::BindGroupLayout,

    pipe_prep_verts: wgpu::ComputePipeline,
    pipe_prep_hinges: wgpu::ComputePipeline,
    pipe_grad_weave: wgpu::ComputePipeline,
    pipe_grad_hinge: wgpu::ComputePipeline,
    pipe_collide: wgpu::ComputePipeline,
    pipe_project: wgpu::ComputePipeline,
    pipe_finalize_vel: wgpu::ComputePipeline,
    pipe_update_creases: wgpu::ComputePipeline,

    bg_prep_verts: wgpu::BindGroup,
    bg_prep_hinges: wgpu::BindGroup,
    bg_grad_weave: wgpu::BindGroup,
    bg_grad_hinge: wgpu::BindGroup,
    bg_collide: wgpu::BindGroup,
    bg_project: wgpu::BindGroup,
    bg_finalize_vel: wgpu::BindGroup,
    bg_update_creases: wgpu::BindGroup,
}

impl NedoClothBatchGpu {
    /// Creates a headless GPU device and builds a batched cloth solver from `&[(&Sewn, &Fabric)]`
    /// using portable `f32` GEMM precision.
    ///
    /// # Errors
    /// Fails if no compatible GPU adapter exists or mesh validation fails.
    pub fn new_headless(
        net: &NedoNet,
        garments: &[(&Sewn, &Fabric)],
        pinned: &[bool],
        n_people: u32,
    ) -> Result<(wgpu::Device, wgpu::Queue, Self), String> {
        Self::new_headless_with_precision(
            net,
            garments,
            pinned,
            n_people,
            NedoGemmPrecision::F32,
        )
    }

    /// Creates a headless GPU device and builds a batched cloth solver from `&[(&Sewn, &Fabric)]`
    /// with opt-in GEMM precision.
    ///
    /// # Errors
    /// Fails if no compatible GPU adapter exists or mesh validation fails.
    pub fn new_headless_with_precision(
        net: &NedoNet,
        garments: &[(&Sewn, &Fabric)],
        pinned: &[bool],
        n_people: u32,
        precision: NedoGemmPrecision,
    ) -> Result<(wgpu::Device, wgpu::Queue, Self), String> {
        let (device, queue, adapter_name) =
            create_headless_device("foreplay-people-nedo-cloth-gpu")?;
        let mut solver =
            Self::new_with_precision(&device, &queue, net, garments, pinned, n_people, precision)?;
        solver.adapter_name = adapter_name.clone();
        solver.net.adapter_name = adapter_name;
        Ok((device, queue, solver))
    }

    /// Creates a headless GPU device and builds a batched cloth solver copying initial
    /// positions, velocities, inverse masses, drag, and gravity from `cloth` using
    /// portable `f32` GEMM precision.
    ///
    /// # Errors
    /// Fails if no compatible GPU adapter exists or `cloth` does not match `garments`.
    pub fn from_cloth_headless(
        net: &NedoNet,
        cloth: &Cloth,
        garments: &[(&Sewn, &Fabric)],
        n_people: u32,
    ) -> Result<(wgpu::Device, wgpu::Queue, Self), String> {
        Self::from_cloth_headless_with_precision(
            net,
            cloth,
            garments,
            n_people,
            NedoGemmPrecision::F32,
        )
    }

    /// Creates a headless GPU device (requesting `SHADER_F16` when supported by the adapter)
    /// and builds a batched cloth solver copying initial state from `cloth` with opt-in
    /// GEMM precision.
    ///
    /// # Errors
    /// Fails if no compatible GPU adapter exists or `cloth` does not match `garments`.
    pub fn from_cloth_headless_with_precision(
        net: &NedoNet,
        cloth: &Cloth,
        garments: &[(&Sewn, &Fabric)],
        n_people: u32,
        precision: NedoGemmPrecision,
    ) -> Result<(wgpu::Device, wgpu::Queue, Self), String> {
        let (device, queue, adapter_name) =
            create_headless_device("foreplay-people-nedo-cloth-gpu")?;
        let mut solver = Self::from_cloth_with_precision(
            &device, &queue, net, cloth, garments, n_people, precision,
        )?;
        solver.adapter_name = adapter_name.clone();
        solver.net.adapter_name = adapter_name;
        Ok((device, queue, solver))
    }

    /// Initializes a batched GPU cloth solver from `&[(&Sewn, &Fabric)]` and `pinned`
    /// using portable `f32` GEMM precision.
    ///
    /// # Errors
    /// Fails if `garments` is empty, `pinned` length mismatches, or batch limits are exceeded.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        net: &NedoNet,
        garments: &[(&Sewn, &Fabric)],
        pinned: &[bool],
        n_people: u32,
    ) -> Result<Self, String> {
        Self::new_with_precision(
            device,
            queue,
            net,
            garments,
            pinned,
            n_people,
            NedoGemmPrecision::F32,
        )
    }

    /// Initializes a batched GPU cloth solver from `&[(&Sewn, &Fabric)]` and `pinned`
    /// with opt-in GEMM precision.
    ///
    /// # Errors
    /// Fails if `garments` is empty, `pinned` length mismatches, or batch limits are exceeded.
    pub fn new_with_precision(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        net: &NedoNet,
        garments: &[(&Sewn, &Fabric)],
        pinned: &[bool],
        n_people: u32,
        precision: NedoGemmPrecision,
    ) -> Result<Self, String> {
        let mut tpl = build_cloth_template(garments)?;
        if pinned.len() != tpl.at.len() {
            return Err(format!(
                "pinned len ({}) != template verts ({})",
                pinned.len(),
                tpl.at.len()
            ));
        }
        for (l, &pin) in tpl.light.iter_mut().zip(pinned) {
            if pin {
                *l = 0.0;
            }
        }
        let init_vel = vec![Vec3::ZERO; tpl.at.len()];
        Self::build_from_template(
            device,
            queue,
            net,
            tpl,
            &init_vel,
            DEFAULT_DRAG,
            DEFAULT_GRAVITY,
            n_people,
            precision,
        )
    }

    /// Initializes a batched GPU cloth solver matching an existing Savile [`Cloth`]
    /// (`at`, `speed`, `light`, `drag`, `gravity`) and its source `&[(&Sewn, &Fabric)]`
    /// using portable `f32` GEMM precision.
    ///
    /// # Errors
    /// Fails if `cloth` vertex count mismatches `garments` or batch limits are exceeded.
    pub fn from_cloth(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        net: &NedoNet,
        cloth: &Cloth,
        garments: &[(&Sewn, &Fabric)],
        n_people: u32,
    ) -> Result<Self, String> {
        Self::from_cloth_with_precision(
            device,
            queue,
            net,
            cloth,
            garments,
            n_people,
            NedoGemmPrecision::F32,
        )
    }

    /// Initializes a batched GPU cloth solver matching an existing Savile [`Cloth`]
    /// (`at`, `speed`, `light`, `drag`, `gravity`) and its source `&[(&Sewn, &Fabric)]`
    /// with opt-in GEMM precision (`F16` falls back gracefully to `F32` if `SHADER_F16`
    /// is not enabled on `device`).
    ///
    /// # Errors
    /// Fails if `cloth` vertex count mismatches `garments` or batch limits are exceeded.
    pub fn from_cloth_with_precision(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        net: &NedoNet,
        cloth: &Cloth,
        garments: &[(&Sewn, &Fabric)],
        n_people: u32,
        precision: NedoGemmPrecision,
    ) -> Result<Self, String> {
        let mut tpl = build_cloth_template(garments)?;
        if cloth.at.len() != tpl.at.len()
            || cloth.speed.len() != tpl.at.len()
            || cloth.light.len() != tpl.at.len()
        {
            return Err(format!(
                "Cloth len ({}) != garments total verts ({})",
                cloth.at.len(),
                tpl.at.len()
            ));
        }
        tpl.at.copy_from_slice(&cloth.at);
        tpl.light.copy_from_slice(&cloth.light);
        Self::build_from_template(
            device,
            queue,
            net,
            tpl,
            &cloth.speed,
            cloth.drag,
            cloth.gravity,
            n_people,
            precision,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_from_template(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        net: &NedoNet,
        tpl: ClothTemplate,
        init_vel: &[Vec3],
        drag: f32,
        gravity: Vec3,
        n_people: u32,
        precision: NedoGemmPrecision,
    ) -> Result<Self, String> {
        let pinned: Vec<bool> = tpl.light.iter().map(|&l| l <= 0.0).collect();
        let net_gpu =
            NedoNetGpu::new_with_precision(device, queue, net, &tpl.graph, &pinned, n_people, precision)?;

        let n_verts_tpl = net_gpu.n_verts_tpl;
        let n_comp_tpl = net_gpu.n_comp_tpl;
        let total_verts = net_gpu.total_verts;
        let total_comps = net_gpu.total_comps;
        let n_hinges_tpl = u32::try_from(tpl.hinges.len()).map_err(|_| "too many hinges")?;

        let vphys: Vec<[f32; 4]> = tpl
            .light
            .iter()
            .zip(&tpl.thick)
            .map(|(&l, &th)| [l, th, 0.0, 0.0])
            .collect();

        let mut x_init = Vec::with_capacity(total_verts as usize);
        let mut v_init = Vec::with_capacity(total_verts as usize);
        for _ in 0..n_people {
            for (&p, &v) in tpl.at.iter().zip(init_vel) {
                x_init.push([p.x, p.y, p.z, 0.0]);
                v_init.push([v.x, v.y, v.z, 0.0]);
            }
        }

        let weaves_safe = if tpl.weaves.is_empty() {
            vec![GpuWeave::default()]
        } else {
            tpl.weaves
        };
        let w_ent_safe = if tpl.weave_inc_ent.is_empty() {
            vec![0u32]
        } else {
            tpl.weave_inc_ent
        };
        let hinges_safe = if tpl.hinges.is_empty() {
            vec![GpuHinge::default()]
        } else {
            tpl.hinges
        };
        let h_ent_safe = if tpl.hinge_inc_ent.is_empty() {
            vec![0u32]
        } else {
            tpl.hinge_inc_ent
        };
        let total_hinges_buf = (u64::from(n_people) * u64::from(n_hinges_tpl)).max(1) as usize;
        let hinge_n0_init = vec![[0.0f32; 4]; total_hinges_buf];

        let caps_capacity = (n_people as usize * 17).max(1);
        let caps_stage = vec![GpuCapsule::default(); caps_capacity];

        let ro = wgpu::BufferUsages::STORAGE;
        let rw =
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let unif = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let rb_usage = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;

        let uniform_buf = make_buf(
            device,
            "cloth_sim_uniforms",
            size_of::<ClothSimUniforms>() as u64,
            unif,
        );
        let vphys_buf = make_buf_init(device, "cloth_vphys", ro, &vphys);
        let weaves_buf = make_buf_init(device, "cloth_weaves", ro, &weaves_safe);
        let w_ptr_buf = make_buf_init(device, "cloth_w_inc_ptr", ro, &tpl.weave_inc_ptr);
        let w_ent_buf = make_buf_init(device, "cloth_w_inc_ent", ro, &w_ent_safe);
        let hinges_buf = make_buf_init(device, "cloth_hinges", ro, &hinges_safe);
        let h_ptr_buf = make_buf_init(device, "cloth_h_inc_ptr", ro, &tpl.hinge_inc_ptr);
        let h_ent_buf = make_buf_init(device, "cloth_h_inc_ent", ro, &h_ent_safe);

        let x_cur_buf = make_buf_init(device, "cloth_x_cur", rw, &x_init);
        let x_start_buf = make_buf_init(device, "cloth_x_start", rw, &x_init);
        let y_pred_buf = make_buf_init(device, "cloth_y_pred", rw, &x_init);
        let vel_buf = make_buf_init(device, "cloth_vel", rw, &v_init);
        let hinge_n0_set_buf = make_buf_init(device, "cloth_hinge_n0_set", rw, &hinge_n0_init);
        let caps_buf = make_buf_init(
            device,
            "cloth_caps",
            ro | wgpu::BufferUsages::COPY_DST,
            &caps_stage,
        );
        let rb_vec4_buf = make_buf(
            device,
            "cloth_rb_vec4",
            u64::from(total_verts) * 16,
            rb_usage,
        );

        let module = net_gpu.shader_module();

        let (bgl_prep_v, pipe_prep_verts) = make_pipe(
            device,
            module,
            "cloth_prep_verts",
            &[
                ube(0),
                sbe(1, true),
                sbe(2, true),
                sbe(3, true),
                sbe(4, false),
                sbe(5, false),
                sbe(6, false),
            ],
        );
        let (bgl_prep_h, pipe_prep_hinges) = make_pipe(
            device,
            module,
            "cloth_prep_hinges",
            &[ube(0), sbe(1, true), sbe(2, true), sbe(3, false)],
        );
        let (bgl_gw, pipe_grad_weave) = make_pipe(
            device,
            module,
            "cloth_grad_weave",
            &[
                ube(0),
                sbe(1, true),
                sbe(2, true),
                sbe(3, true),
                sbe(4, true),
                sbe(5, true),
                sbe(6, true),
                sbe(7, false),
            ],
        );
        let (bgl_gh, pipe_grad_hinge) = make_pipe(
            device,
            module,
            "cloth_grad_hinge",
            &[
                ube(0),
                sbe(1, true),
                sbe(2, true),
                sbe(3, true),
                sbe(4, true),
                sbe(5, true),
                sbe(6, true),
                sbe(7, false),
            ],
        );
        let (bgl_collide, pipe_collide) = make_pipe(
            device,
            module,
            "cloth_capsule_collide_update",
            &[ube(0), sbe(1, true), sbe(2, true), sbe(3, true), sbe(4, false)],
        );
        let (bgl_project, pipe_project) = make_pipe(
            device,
            module,
            "cloth_project_capsules",
            &[ube(0), sbe(1, true), sbe(2, true), sbe(3, false)],
        );
        let (bgl_fv, pipe_finalize_vel) = make_pipe(
            device,
            module,
            "cloth_finalize_vel",
            &[ube(0), sbe(1, true), sbe(2, true), sbe(3, true), sbe(4, false)],
        );
        let (bgl_uc, pipe_update_creases) = make_pipe(
            device,
            module,
            "cloth_update_creases",
            &[ube(0), sbe(1, true), sbe(2, true), sbe(3, false)],
        );

        let bg_prep_verts = make_bg(
            device,
            "bg_cloth_prep_v",
            &bgl_prep_v,
            &[
                &uniform_buf,
                &vphys_buf,
                &x_cur_buf,
                &vel_buf,
                &x_start_buf,
                &y_pred_buf,
                net_gpu.comp_scale_rms_buffer(),
            ],
        );
        let bg_prep_hinges = make_bg(
            device,
            "bg_cloth_prep_h",
            &bgl_prep_h,
            &[&uniform_buf, &x_cur_buf, &hinges_buf, &hinge_n0_set_buf],
        );
        let bg_grad_weave = make_bg(
            device,
            "bg_cloth_gw",
            &bgl_gw,
            &[
                &uniform_buf,
                &x_cur_buf,
                &y_pred_buf,
                &vphys_buf,
                &weaves_buf,
                &w_ptr_buf,
                &w_ent_buf,
                net_gpu.grad_buffer(),
            ],
        );
        let bg_grad_hinge = make_bg(
            device,
            "bg_cloth_gh",
            &bgl_gh,
            &[
                &uniform_buf,
                &x_cur_buf,
                &vphys_buf,
                &hinges_buf,
                &h_ptr_buf,
                &h_ent_buf,
                &hinge_n0_set_buf,
                net_gpu.grad_buffer(),
            ],
        );
        let bg_collide = make_bg(
            device,
            "bg_cloth_collide",
            &bgl_collide,
            &[
                &uniform_buf,
                &vphys_buf,
                net_gpu.moves_buffer(),
                &caps_buf,
                &x_cur_buf,
            ],
        );
        let bg_project = make_bg(
            device,
            "bg_cloth_project",
            &bgl_project,
            &[&uniform_buf, &vphys_buf, &caps_buf, &x_cur_buf],
        );
        let bg_finalize_vel = make_bg(
            device,
            "bg_cloth_fv",
            &bgl_fv,
            &[&uniform_buf, &vphys_buf, &x_start_buf, &x_cur_buf, &vel_buf],
        );
        let bg_update_creases = make_bg(
            device,
            "bg_cloth_uc",
            &bgl_uc,
            &[&uniform_buf, &x_cur_buf, &hinges_buf, &hinge_n0_set_buf],
        );

        let (ts_query_set, ts_resolve_buf, ts_readback_buf) =
            create_timestamp_resources(device, "nedo_cloth_ts");

        Ok(Self {
            net: net_gpu,
            n_people,
            n_verts_tpl,
            n_comp_tpl,
            n_hinges_tpl,
            total_verts,
            total_comps,
            drag,
            gravity,
            body_margin: DEFAULT_BODY_MARGIN,
            adapter_name: String::new(),
            uniform_buf,
            vphys_buf,
            x_cur_buf,
            vel_buf,
            caps_buf,
            caps_capacity,
            caps_stage,
            gpu_cap_poser: None,
            last_n_caps: 0,
            use_gpu_capsules_this_step: false,
            rb_vec4_buf,
            vec4_stage: vec![[0.0; 4]; total_verts as usize],
            ts_query_set,
            ts_resolve_buf,
            ts_readback_buf,
            bgl_collide,
            bgl_project,
            pipe_prep_verts,
            pipe_prep_hinges,
            pipe_grad_weave,
            pipe_grad_hinge,
            pipe_collide,
            pipe_project,
            pipe_finalize_vel,
            pipe_update_creases,
            bg_prep_verts,
            bg_prep_hinges,
            bg_grad_weave,
            bg_grad_hinge,
            bg_collide,
            bg_project,
            bg_finalize_vel,
            bg_update_creases,
        })
    }

    #[must_use]
    pub fn positions_buffer(&self) -> &wgpu::Buffer {
        &self.x_cur_buf
    }

    #[must_use]
    pub fn net_gpu(&self) -> &NedoNetGpu {
        &self.net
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
    pub fn n_verts_per_person(&self) -> u32 {
        self.n_verts_tpl
    }

    #[must_use]
    pub fn total_verts(&self) -> u32 {
        self.total_verts
    }

    #[must_use]
    pub fn weights_bytes(&self) -> u64 {
        self.net.weights_bytes()
    }

    /// Number of people processed together per SLC-resident `NedoNetGpu` chunk.
    #[must_use]
    pub fn net_chunk_people(&self) -> u32 {
        self.net.chunk_people()
    }

    /// Total GPU activation scratch bytes inside the embedded [`NedoNetGpu`].
    #[must_use]
    pub fn net_scratch_bytes(&self) -> u64 {
        self.net.scratch_bytes()
    }

    /// Capsule count configured for the most recent prepare or GPU capsule attach.
    #[must_use]
    pub fn last_n_caps(&self) -> u32 {
        self.last_n_caps
    }

    /// Attaches a zero-upload [`GpuCapsulePoser`] bound to shared per-person bone affines
    /// (`bones_buf`) and optional placement controls (`pctrl_buf`).
    #[allow(clippy::too_many_arguments)]
    pub fn attach_gpu_capsule_poser(
        &mut self,
        device: &wgpu::Device,
        per_person_rest_caps: &[&[Capsule]],
        n_bones: u32,
        person_offset: u32,
        use_pctrl: bool,
        bones_buf: &wgpu::Buffer,
        pctrl_buf: &wgpu::Buffer,
    ) {
        assert_eq!(
            per_person_rest_caps.len(),
            self.n_people as usize,
            "per_person_rest_caps length ({}) must equal n_people ({})",
            per_person_rest_caps.len(),
            self.n_people
        );
        let (rest_caps, n_caps) = pack_rest_capsules(per_person_rest_caps, n_bones);
        let total_caps = (self.n_people as usize) * (n_caps as usize);
        if total_caps > self.caps_capacity {
            self.caps_capacity = total_caps;
            self.caps_stage.resize(total_caps, GpuCapsule::default());
            self.caps_buf = make_buf(
                device,
                "cloth_caps",
                (total_caps * size_of::<GpuCapsule>()) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            self.bg_collide = make_bg(
                device,
                "bg_cloth_collide",
                &self.bgl_collide,
                &[
                    &self.uniform_buf,
                    &self.vphys_buf,
                    self.net.moves_buffer(),
                    &self.caps_buf,
                    &self.x_cur_buf,
                ],
            );
            self.bg_project = make_bg(
                device,
                "bg_cloth_project",
                &self.bgl_project,
                &[
                    &self.uniform_buf,
                    &self.vphys_buf,
                    &self.caps_buf,
                    &self.x_cur_buf,
                ],
            );
        }
        let poser = GpuCapsulePoser::new(
            device,
            &rest_caps,
            self.n_people,
            n_caps,
            n_bones,
            person_offset,
            use_pctrl,
            bones_buf,
            pctrl_buf,
            &self.caps_buf,
        );
        self.gpu_cap_poser = Some(poser);
        self.last_n_caps = n_caps;
    }

    /// Returns `true` if a zero-upload GPU capsule poser has been attached via
    /// [`Self::attach_gpu_capsule_poser`].
    #[must_use]
    pub fn gpu_capsules_attached(&self) -> bool {
        self.gpu_cap_poser.is_some()
    }

    /// Bytes uploaded to GPU per frame when stepping via [`Self::prepare_step_gpu_capsules`]
    /// (`size_of::<ClothSimUniforms>() == 80 B`, zero capsule upload).
    #[must_use]
    pub fn upload_bytes_per_frame_gpu_capsules(&self) -> u64 {
        size_of::<ClothSimUniforms>() as u64
    }

    /// Returns `true` if the opt-in `SHADER_F16` GEMM pipeline is active.
    #[must_use]
    pub fn is_f16_active(&self) -> bool {
        self.net.is_f16_active()
    }

    /// Returns the active GPU GEMM weight storage size (`227,152 B` packed `f16` when
    /// [`Self::is_f16_active`] is `true`, otherwise `454,304 B` padded `f32`).
    #[must_use]
    pub fn gemm_weights_bytes(&self) -> u64 {
        self.net.gemm_weights_bytes()
    }

    #[must_use]
    pub fn body_margin(&self) -> f32 {
        self.body_margin
    }

    pub fn set_body_margin(&mut self, margin: f32) {
        self.body_margin = margin.max(0.0);
    }

    /// Resets `NedoNetGpu` optimization history (`last_gradient`, `last_update`, `log_scale`).
    pub fn reset_net_history(&mut self, queue: &wgpu::Queue) {
        self.net.reset_history(queue);
        let init_ls = DEFAULT_INITIAL_SCALE.max(f32::MIN_POSITIVE).ln();
        let ls = vec![Vec3::splat(init_ls); self.total_comps as usize];
        self.net.write_log_scales(queue, &ls);
    }

    /// Replaces on-GPU cloth positions and velocities (`len == n_people * n_verts_tpl`).
    pub fn set_positions_and_velocities(
        &mut self,
        queue: &wgpu::Queue,
        positions: &[Vec3],
        velocities: &[Vec3],
    ) {
        assert_eq!(positions.len(), self.total_verts as usize);
        assert_eq!(velocities.len(), self.total_verts as usize);
        for (dst, &p) in self.vec4_stage.iter_mut().zip(positions) {
            *dst = [p.x, p.y, p.z, 0.0];
        }
        queue.write_buffer(&self.x_cur_buf, 0, bytemuck::cast_slice(&self.vec4_stage));
        for (dst, &v) in self.vec4_stage.iter_mut().zip(velocities) {
            *dst = [v.x, v.y, v.z, 0.0];
        }
        queue.write_buffer(&self.vel_buf, 0, bytemuck::cast_slice(&self.vec4_stage));
    }

    fn upload_capsules(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        capsules_per_person: &[&[Capsule]],
    ) -> u32 {
        if capsules_per_person.is_empty() {
            return 0;
        }
        assert_eq!(
            capsules_per_person.len(),
            self.n_people as usize,
            "capsules_per_person length must equal n_people"
        );
        let n_caps = capsules_per_person[0].len();
        for (pi, caps) in capsules_per_person.iter().enumerate() {
            assert_eq!(
                caps.len(),
                n_caps,
                "person {pi} capsule count ({}) != {n_caps}",
                caps.len()
            );
        }
        if n_caps == 0 {
            return 0;
        }
        let total_caps = self.n_people as usize * n_caps;
        if total_caps > self.caps_capacity {
            self.caps_capacity = total_caps;
            self.caps_stage.resize(total_caps, GpuCapsule::default());
            self.caps_buf = make_buf(
                device,
                "cloth_caps",
                (total_caps * size_of::<GpuCapsule>()) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            // Existing GPU capsule poser bound the replaced caps_buf; invalidate so callers re-attach.
            self.gpu_cap_poser = None;
            self.bg_collide = make_bg(
                device,
                "bg_cloth_collide",
                &self.bgl_collide,
                &[
                    &self.uniform_buf,
                    &self.vphys_buf,
                    self.net.moves_buffer(),
                    &self.caps_buf,
                    &self.x_cur_buf,
                ],
            );
            self.bg_project = make_bg(
                device,
                "bg_cloth_project",
                &self.bgl_project,
                &[
                    &self.uniform_buf,
                    &self.vphys_buf,
                    &self.caps_buf,
                    &self.x_cur_buf,
                ],
            );
        }
        for (pi, caps) in capsules_per_person.iter().enumerate() {
            let base = pi * n_caps;
            for (ci, cap) in caps.iter().enumerate() {
                self.caps_stage[base + ci] = GpuCapsule {
                    a_rad: [cap.a[0], cap.a[1], cap.a[2], cap.radius],
                    b_pad: [cap.b[0], cap.b[1], cap.b[2], 0.0],
                };
            }
        }
        queue.write_buffer(
            &self.caps_buf,
            0,
            bytemuck::cast_slice(&self.caps_stage[..total_caps]),
        );
        n_caps as u32
    }

    fn write_sim_uniforms(
        &self,
        queue: &wgpu::Queue,
        dt: f32,
        n_caps: u32,
        reset_log_scale: bool,
    ) {
        let dt_safe = dt.max(1.0e-8);
        let dt2 = dt_safe * dt_safe;
        let slow = (-self.drag * dt_safe).exp();
        let init_ls = DEFAULT_INITIAL_SCALE.max(f32::MIN_POSITIVE).ln();
        let u = ClothSimUniforms {
            n_people: self.n_people,
            n_verts_tpl: self.n_verts_tpl,
            n_comp_tpl: self.n_comp_tpl,
            n_hinges_tpl: self.n_hinges_tpl,
            total_verts: self.total_verts,
            total_comps: self.total_comps,
            n_caps,
            reset_log_scale: u32::from(reset_log_scale),
            dt: dt_safe,
            inv_dt: 1.0 / dt_safe,
            inv_dt2: 1.0 / dt2,
            vel_decay_dt: dt_safe * slow,
            grav_dt2_x: self.gravity.x * dt2,
            grav_dt2_y: self.gravity.y * dt2,
            grav_dt2_z: self.gravity.z * dt2,
            body_margin: self.body_margin,
            init_log_scale: init_ls,
            _p0: 0.0,
            _p1: 0.0,
            _p2: 0.0,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
    }

    /// Projects free cloth vertices cleanly outside `capsules_per_person` on GPU
    /// (useful before frame 0 when seating a loose garment around coarse anatomy capsules).
    pub fn project_capsules(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        capsules_per_person: &[&[Capsule]],
    ) {
        let n_caps = self.upload_capsules(device, queue, capsules_per_person);
        if n_caps == 0 {
            return;
        }
        self.write_sim_uniforms(queue, 1.0 / 60.0, n_caps, false);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cloth_project_capsules"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cloth_project_capsules_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_project);
            pass.set_bind_group(0, &self.bg_project, &[]);
            pass.dispatch_workgroups(self.total_verts.div_ceil(256), 1, 1);
        }
        queue.submit([enc.finish()]);
    }

    /// Uploads per-person collision capsules and updates cloth simulation uniforms
    /// without creating or submitting a `CommandEncoder`, so callers can encode
    /// [`Self::encode_step`] into a shared multi-subsystem `CommandEncoder`.
    pub fn prepare_step(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        capsules_per_person: &[&[Capsule]],
        dt: f32,
        reset_log_scale: bool,
    ) {
        let n_caps = self.upload_capsules(device, queue, capsules_per_person);
        self.last_n_caps = n_caps;
        self.use_gpu_capsules_this_step = false;
        self.write_sim_uniforms(queue, dt, n_caps, reset_log_scale);
    }

    /// Updates ONLY `ClothSimUniforms` (`80 B`, zero capsule upload) and arms the attached
    /// [`GpuCapsulePoser`] to pose anatomy capsules on GPU at the start of [`Self::encode_step`].
    pub fn prepare_step_gpu_capsules(
        &mut self,
        queue: &wgpu::Queue,
        dt: f32,
        reset_log_scale: bool,
    ) {
        assert!(
            self.gpu_capsules_attached(),
            "prepare_step_gpu_capsules requires attach_gpu_capsule_poser first"
        );
        let n_caps = self
            .gpu_cap_poser
            .as_ref()
            .map_or(self.last_n_caps, GpuCapsulePoser::n_caps);
        self.last_n_caps = n_caps;
        self.use_gpu_capsules_this_step = true;
        self.write_sim_uniforms(queue, dt, n_caps, reset_log_scale);
    }

    /// Runs one full zero-readback GPU cloth step (`rounds` optimization rounds +
    /// analytic capsule collision + velocity & plastic crease writeback) in ONE
    /// single compute pass and ONE queue submission.
    pub fn step_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        capsules_per_person: &[&[Capsule]],
        dt: f32,
        rounds: u32,
        reset_log_scale: bool,
    ) {
        self.prepare_step(device, queue, capsules_per_person, dt, reset_log_scale);

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nedo_cloth_step_batch"),
        });
        self.encode_step(&mut enc, rounds);
        queue.submit([enc.finish()]);
    }

    /// Encodes a full closed-loop cloth step into `encoder` using the currently uploaded
    /// capsules and uniforms.
    pub fn encode_step(&self, encoder: &mut wgpu::CommandEncoder, rounds: u32) {
        let wg_v = self.total_verts.div_ceil(256);
        let total_h = self.n_people * self.n_hinges_tpl;
        let wg_h = total_h.div_ceil(256);

        let ts_writes = self
            .ts_query_set
            .as_ref()
            .map(|qs| wgpu::ComputePassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("nedo_cloth_step"),
            timestamp_writes: ts_writes,
        });

        if self.use_gpu_capsules_this_step
            && let Some(poser) = &self.gpu_cap_poser
        {
            poser.encode_into_pass(&mut pass);
        }

        pass.set_pipeline(&self.pipe_prep_verts);
        pass.set_bind_group(0, &self.bg_prep_verts, &[]);
        pass.dispatch_workgroups(wg_v, 1, 1);

        if total_h > 0 {
            pass.set_pipeline(&self.pipe_prep_hinges);
            pass.set_bind_group(0, &self.bg_prep_hinges, &[]);
            pass.dispatch_workgroups(wg_h, 1, 1);
        }

        for _ in 0..rounds {
            pass.set_pipeline(&self.pipe_grad_weave);
            pass.set_bind_group(0, &self.bg_grad_weave, &[]);
            pass.dispatch_workgroups(wg_v, 1, 1);

            if total_h > 0 {
                pass.set_pipeline(&self.pipe_grad_hinge);
                pass.set_bind_group(0, &self.bg_grad_hinge, &[]);
                pass.dispatch_workgroups(wg_v, 1, 1);
            }

            self.net.encode_forward_into_pass(&mut pass);

            pass.set_pipeline(&self.pipe_collide);
            pass.set_bind_group(0, &self.bg_collide, &[]);
            pass.dispatch_workgroups(wg_v, 1, 1);
        }

        pass.set_pipeline(&self.pipe_finalize_vel);
        pass.set_bind_group(0, &self.bg_finalize_vel, &[]);
        pass.dispatch_workgroups(wg_v, 1, 1);

        if total_h > 0 {
            pass.set_pipeline(&self.pipe_update_creases);
            pass.set_bind_group(0, &self.bg_update_creases, &[]);
            pass.dispatch_workgroups(wg_h, 1, 1);
        }

        drop(pass);
        if let (Some(qs), Some(res)) = (&self.ts_query_set, &self.ts_resolve_buf) {
            encoder.resolve_query_set(qs, 0..2, res, 0);
        }
    }

    /// Evaluates Savile's potential-energy gradient once at the current GPU positions
    /// and velocities (without mutating positions or velocities) and reads it back
    /// for parity verification against `savile::nedo::energy_and_grad`.
    ///
    /// # Errors
    /// Fails if GPU buffer mapping fails.
    pub fn eval_grad_once(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dt: f32,
    ) -> Result<Vec<Vec3>, String> {
        self.write_sim_uniforms(queue, dt, 0, false);
        let wg_v = self.total_verts.div_ceil(256);
        let total_h = self.n_people * self.n_hinges_tpl;
        let wg_h = total_h.div_ceil(256);
        let bytes = u64::from(self.total_verts) * 16;

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nedo_cloth_eval_grad_once"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nedo_cloth_grad_only"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_prep_verts);
            pass.set_bind_group(0, &self.bg_prep_verts, &[]);
            pass.dispatch_workgroups(wg_v, 1, 1);

            if total_h > 0 {
                pass.set_pipeline(&self.pipe_prep_hinges);
                pass.set_bind_group(0, &self.bg_prep_hinges, &[]);
                pass.dispatch_workgroups(wg_h, 1, 1);
            }

            pass.set_pipeline(&self.pipe_grad_weave);
            pass.set_bind_group(0, &self.bg_grad_weave, &[]);
            pass.dispatch_workgroups(wg_v, 1, 1);

            if total_h > 0 {
                pass.set_pipeline(&self.pipe_grad_hinge);
                pass.set_bind_group(0, &self.bg_grad_hinge, &[]);
                pass.dispatch_workgroups(wg_v, 1, 1);
            }
        }
        enc.copy_buffer_to_buffer(self.net.grad_buffer(), 0, &self.rb_vec4_buf, 0, bytes);
        queue.submit([enc.finish()]);
        self.map_read_vec3(device, bytes)
    }

    /// Reads back current cloth vertex positions (`len == n_people * n_verts_tpl`).
    ///
    /// # Errors
    /// Fails if `out` length mismatches or GPU buffer mapping fails.
    pub fn read_positions(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out: &mut [Vec3],
    ) -> Result<(), String> {
        if out.len() != self.total_verts as usize {
            return Err(format!(
                "out len ({}) != total_verts ({})",
                out.len(),
                self.total_verts
            ));
        }
        let bytes = u64::from(self.total_verts) * 16;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nedo_cloth_read_positions"),
        });
        enc.copy_buffer_to_buffer(&self.x_cur_buf, 0, &self.rb_vec4_buf, 0, bytes);
        queue.submit([enc.finish()]);
        let pts = self.map_read_vec3(device, bytes)?;
        out.copy_from_slice(&pts);
        Ok(())
    }

    fn map_read_vec3(&self, device: &wgpu::Device, bytes: u64) -> Result<Vec<Vec3>, String> {
        let slice = self.rb_vec4_buf.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let pts: Vec<Vec3> = {
            let view = slice.get_mapped_range().map_err(|e| e.to_string())?;
            let raw: &[[f32; 4]] = bytemuck::cast_slice(&view);
            raw.iter().map(|v| Vec3::new(v[0], v[1], v[2])).collect()
        };
        self.rb_vec4_buf.unmap();
        Ok(pts)
    }

    /// Reads the GPU hardware execution time (milliseconds) of the last `step_batch` / `encode_step`.
    pub fn read_last_gpu_ms(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f32> {
        read_timestamp_ms(
            device,
            queue,
            self.ts_resolve_buf.as_ref()?,
            self.ts_readback_buf.as_ref()?,
        )
    }

    /// Blocks until all submitted GPU work completes.
    pub fn wait_idle(&self, device: &wgpu::Device) {
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
}
