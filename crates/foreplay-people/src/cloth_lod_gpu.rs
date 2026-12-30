// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Hybrid GPU crowd cloth LOD solver ([`CrowdClothLodBatchGpu`]).
//!
//! Splits a crowd of `n_total` people into two GPU-resident cloth tiers encoded
//! into the same `wgpu::CommandEncoder`:
//! - **Hero tier (`0..n_hero`)**: full closed-loop Savile + `NEDO0001` neural
//!   cloth simulation via [`NedoClothBatchGpu`] (with selectable
//!   [`NedoGemmPrecision`]).
//! - **Wrap tier (`n_hero..n_total`)**: single-dispatch GPU skin-wrapped +
//!   analytic multi-capsule SDF-clamped cloth (`cloth_lod_wrap.wgsl`), bound
//!   zero-copy to [`crate::MovingMusclesBatchGpu::bone_affines_buffer`] and
//!   [`crate::MovingMusclesBatchGpu::pctrl_buffer`] (zero per-frame bone upload).
//!
//! At initialization, each garment vertex dressed in `dressing_pose` is bound to
//! its nearest posed body vertex, inheriting top-4 Genny skinning weights, and
//! inverted back into Genny rest space (`M_ref^{-1} (p_ref - t_ref)`) so runtime
//! LBS reproduces `dressing_pose` to `< 1e-5 m` and articulates sleeves/torso
//! cleanly without double-rotation.
//!
//! Strictly within `wgpu::Limits::default()` (`5/8` storage buffers, `0 B` SRAM,
//! no `shader-f16` required for `cloth_lod_wrap.wgsl`).

#![forbid(unsafe_code)]

use crate::jiggle_modal_gpu::{
    create_headless_device, make_buf, make_buf_init, make_pipe, sbe, ube,
};
use crate::muscles_gpu::{PERSON_READ_CTRL_BYTES, PERSON_READ_CTRL_VEC4S};
use crate::nedo_gpu::{GpuCapsulePoser, NedoClothBatchGpu, NedoGemmPrecision, pack_rest_capsules};
use crate::person::Person;
use bevy_math::{Mat3, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_anatomy::pose::{Affine, PoseSpec};
use foreplay_anatomy::soa::Capsule;
use foreplay_drape::nedo::NedoNet;
use foreplay_drape::{Cloth, Fabric, Sewn};
use std::collections::HashMap;

const WGSL_SRC: &str = include_str!("../shaders/cloth_lod_wrap.wgsl");

/// Default skin clearance added on top of fabric thickness (metres, matching `nedo_gpu.rs`).
const DEFAULT_BODY_MARGIN: f32 = 0.0015;

/// Default anatomy capsule count per person (used to pre-size `wrap_caps_buf`).
const DEFAULT_CAPSULES_PER_PERSON: usize = 17;

/// Size of `nedo_gpu::ClothSimUniforms` (`80 B`, uploaded per frame by the hero tier).
const HERO_SIM_UNIFORM_BYTES: u64 = 80;

/// Exact `u32` stride of `muscles_gpu::PersonReadCtrl`, derived from `PERSON_READ_CTRL_BYTES`.
/// `place_c0`, `place_c1`, `place_c2` sit at byte offsets `0`, `16`, `32`
/// (`vec4<f32>` indices `0`, `1`, `2`), storing the columns of `place.matrix3`
/// in `.xyz` and `place.translation` in `.w`.
const PCTRL_STRIDE_U32: u32 = (PERSON_READ_CTRL_BYTES / size_of::<u32>()) as u32;

/// Maximum `vec4<f32>` output binding capacity within `wgpu::Limits::default()` (`128 MiB`).
const MAX_WRAP_VERTS: u32 = 8_000_000;

/// Spatial hash cell width (metres) for exact nearest-body-vertex lookup during init.
const BIND_GRID_CELL_M: f32 = 0.05;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct WrapUniforms {
    n_wrap: u32,
    n_hero: u32,
    n_verts_tpl: u32,
    n_bones: u32,
    n_caps: u32,
    pctrl_stride_u32: u32,
    use_pctrl: u32,
    bone_person_offset: u32,
    body_margin: f32,
    _p0: f32,
    _p1: f32,
    _p2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct WrapTemplateVert {
    rest_thick: [f32; 4],
    bones: [u32; 4],
    weights: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct BoneAffine {
    r0: [f32; 4],
    r1: [f32; 4],
    r2: [f32; 4],
}

impl BoneAffine {
    const IDENTITY: Self = Self {
        r0: [1.0, 0.0, 0.0, 0.0],
        r1: [0.0, 1.0, 0.0, 0.0],
        r2: [0.0, 0.0, 1.0, 0.0],
    };
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuCapsule {
    a_rad: [f32; 4],
    b_pad: [f32; 4],
}

const _: () = assert!(size_of::<WrapUniforms>() == 48);
const _: () = assert!(size_of::<WrapTemplateVert>() == 48);
const _: () = assert!(size_of::<BoneAffine>() == 48);
const _: () = assert!(size_of::<GpuCapsule>() == 32);
const _: () = assert!(PERSON_READ_CTRL_BYTES % 16 == 0);
const _: () = assert!(PCTRL_STRIDE_U32 as usize * size_of::<u32>() == PERSON_READ_CTRL_BYTES);
const _: () = assert!(PCTRL_STRIDE_U32 == (PERSON_READ_CTRL_VEC4S * 4) as u32);
const _: () = assert!(PCTRL_STRIDE_U32 % 4 == 0);

#[inline]
fn affine_to_gpu(m: &Affine) -> BoneAffine {
    if m.iter().flatten().any(|v| !v.is_finite()) {
        return BoneAffine::IDENTITY;
    }
    BoneAffine {
        r0: m[0],
        r1: m[1],
        r2: m[2],
    }
}

#[inline]
fn mat3_from_affine_rows(r0: [f32; 4], r1: [f32; 4], r2: [f32; 4]) -> (Mat3, Vec3) {
    let m3 = Mat3::from_cols(
        Vec3::new(r0[0], r1[0], r2[0]),
        Vec3::new(r0[1], r1[1], r2[1]),
        Vec3::new(r0[2], r1[2], r2[2]),
    );
    let t = Vec3::new(r0[3], r1[3], r2[3]);
    (m3, t)
}

/// Un-poses a garment vertex `p_ref` (dressed under `mats_ref`) back into Genny
/// rest space using the blended 3x4 affine of `raw_bones`/`raw_weights`.
///
/// Guarantees that evaluating LBS at `mats_ref` reproduces `p_ref` to `< 1e-5 m`
/// (including when the blended 3x3 is degenerate and falls back to the dominant bone).
fn unpose_vertex(
    p_ref: Vec3,
    raw_bones: [u32; 4],
    raw_weights: [f32; 4],
    mats_ref: &[Affine],
) -> (Vec3, [u32; 4], [f32; 4]) {
    let n_bones = mats_ref.len();
    let mut bones = [0u32; 4];
    let mut weights = [0.0f32; 4];
    let mut w_sum = 0.0f32;
    for k in 0..4 {
        let w = raw_weights[k].max(0.0);
        if w > 0.0 && (raw_bones[k] as usize) < n_bones {
            bones[k] = raw_bones[k];
            weights[k] = w;
            w_sum += w;
        }
    }
    if w_sum > 1.0e-6 {
        let inv = 1.0 / w_sum;
        for w in &mut weights {
            *w *= inv;
        }
    } else {
        bones = [0, 0, 0, 0];
        weights = [1.0, 0.0, 0.0, 0.0];
    }

    let mut r0 = [0.0f32; 4];
    let mut r1 = [0.0f32; 4];
    let mut r2 = [0.0f32; 4];
    for k in 0..4 {
        let w = weights[k];
        if w > 0.0 {
            let m = &mats_ref[bones[k] as usize];
            for c in 0..4 {
                r0[c] += m[0][c] * w;
                r1[c] += m[1][c] * w;
                r2[c] += m[2][c] * w;
            }
        }
    }

    let (m3, t) = mat3_from_affine_rows(r0, r1, r2);
    let det = m3.determinant();
    if det.is_finite() && det.abs() > 1.0e-6 {
        let p_rest = m3.inverse() * (p_ref - t);
        if p_rest.is_finite() {
            return (p_rest, bones, weights);
        }
    }

    // Degenerate blended 3x3 fallback: invert against the single highest-weight bone
    // and collapse weights to that bone so dressing_pose round-trip stays exact.
    let dom = (0..4)
        .max_by(|&a, &b| weights[a].total_cmp(&weights[b]))
        .unwrap_or(0);
    let dom_bone = bones[dom];
    let bm = &mats_ref[dom_bone as usize];
    let (bm3, bt) = mat3_from_affine_rows(bm[0], bm[1], bm[2]);
    let bdet = bm3.determinant();
    let p_rest = if bdet.is_finite() && bdet.abs() > 1.0e-6 {
        bm3.inverse() * (p_ref - bt)
    } else {
        bm3.transpose() * (p_ref - bt)
    };
    let safe_rest = if p_rest.is_finite() { p_rest } else { p_ref };
    (safe_rest, [dom_bone, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

/// Builds the rest-pose skin-bound template table for `cloth` dressed in `dressing_pose`.
fn build_wrap_template(
    person_ref: &Person,
    dressing_pose: &PoseSpec,
    cloth: &Cloth,
    thick_per_vert: &[f32],
) -> Result<Vec<WrapTemplateVert>, String> {
    let mats_ref = person_ref
        .bone_matrices(dressing_pose)
        .map_err(|e| format!("dressing_pose bone_matrices failed: {e}"))?;
    if mats_ref.is_empty() {
        return Err("person_ref has zero bone matrices".into());
    }
    let body_ref = person_ref.skin(&mats_ref);
    if body_ref.is_empty()
        || body_ref.len() != person_ref.body.bones.len()
        || body_ref.len() != person_ref.body.weights.len()
    {
        return Err("person_ref body skin/bone/weight length mismatch".into());
    }

    let inv_cell = 1.0 / BIND_GRID_CELL_M;
    let cell_of = |p: Vec3| -> [i32; 3] {
        [
            (p.x * inv_cell).floor() as i32,
            (p.y * inv_cell).floor() as i32,
            (p.z * inv_cell).floor() as i32,
        ]
    };
    let mut grid: HashMap<[i32; 3], Vec<usize>> = HashMap::with_capacity(body_ref.len() / 4);
    for (bv, bp) in body_ref.iter().enumerate() {
        grid.entry(cell_of(Vec3::from(*bp))).or_default().push(bv);
    }
    let exact_r2 = BIND_GRID_CELL_M * BIND_GRID_CELL_M;

    let mut tpl = Vec::with_capacity(cloth.at.len());
    for (vi, &p_ref) in cloth.at.iter().enumerate() {
        let c = cell_of(p_ref);
        let mut best_bv = 0usize;
        let mut best_d2 = f32::INFINITY;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&[c[0] + dx, c[1] + dy, c[2] + dz]) {
                        for &bv in bucket {
                            let d2 = Vec3::from(body_ref[bv]).distance_squared(p_ref);
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best_bv = bv;
                            }
                        }
                    }
                }
            }
        }
        // Any vertex outside the 3x3x3 cell neighborhood is at distance >= BIND_GRID_CELL_M.
        // Fall back to exact linear scan whenever the nearest body vertex lies farther away.
        if best_d2 >= exact_r2 {
            for (bv, bp) in body_ref.iter().enumerate() {
                let d2 = Vec3::from(*bp).distance_squared(p_ref);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_bv = bv;
                }
            }
        }

        let (p_rest, bones, weights) = unpose_vertex(
            p_ref,
            person_ref.body.bones[best_bv],
            person_ref.body.weights[best_bv],
            &mats_ref,
        );
        let is_pinned = cloth.light[vi] <= 0.0;
        let thick_or_pin = if is_pinned {
            -1.0
        } else {
            thick_per_vert[vi].max(0.0)
        };
        tpl.push(WrapTemplateVert {
            rest_thick: [p_rest.x, p_rest.y, p_rest.z, thick_or_pin],
            bones,
            weights,
        });
    }

    Ok(tpl)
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

/// Hybrid GPU crowd cloth LOD batch: `n_hero` neural `NEDO0001` cloth instances
/// (`0..n_hero`) + `n_wrap = n_total - n_hero` GPU skin-wrapped + capsule-clamped
/// instances (`n_hero..n_total`) encoded into one `wgpu::CommandEncoder`.
pub struct CrowdClothLodBatchGpu {
    hero: Option<NedoClothBatchGpu>,
    n_total: u32,
    n_hero: u32,
    n_wrap: u32,
    n_verts_tpl: u32,
    n_bones: u32,
    body_margin: f32,
    use_pctrl: bool,
    last_hero_caps_per_person: u32,
    last_wrap_caps_per_person: u32,
    wrap_cap_poser: Option<GpuCapsulePoser>,
    use_gpu_capsules_this_step: bool,
    adapter_name: String,

    wrap_uniform_buf: wgpu::Buffer,
    tpl_verts_buf: wgpu::Buffer,
    own_bones_buf: wgpu::Buffer,
    dummy_pctrl_buf: wgpu::Buffer,
    attached_bones_buf: Option<wgpu::Buffer>,
    attached_pctrl_buf: Option<wgpu::Buffer>,
    wrap_caps_buf: wgpu::Buffer,
    wrap_caps_capacity: usize,
    wrap_pos_buf: wgpu::Buffer,
    rb_wrap_buf: wgpu::Buffer,

    own_bones_stage: Vec<BoneAffine>,
    wrap_caps_stage: Vec<GpuCapsule>,

    ts_query_set: Option<wgpu::QuerySet>,
    ts_resolve_buf: Option<wgpu::Buffer>,
    ts_readback_buf: Option<wgpu::Buffer>,

    bgl_wrap: wgpu::BindGroupLayout,
    pipe_wrap: wgpu::ComputePipeline,
    bg_wrap: wgpu::BindGroup,
}

impl CrowdClothLodBatchGpu {
    /// Creates a headless GPU device (enabling `TIMESTAMP_QUERY` and `SHADER_F16`
    /// when available) and initializes a [`CrowdClothLodBatchGpu`].
    ///
    /// # Errors
    /// Fails if no compatible GPU adapter exists or inputs fail validation.
    #[allow(clippy::too_many_arguments)]
    pub fn new_headless(
        net: &NedoNet,
        person_ref: &Person,
        dressing_pose: &PoseSpec,
        cloth: &Cloth,
        garments: &[(&Sewn, &Fabric)],
        n_total: u32,
        n_hero: u32,
        precision: NedoGemmPrecision,
    ) -> Result<(wgpu::Device, wgpu::Queue, Self), String> {
        let (device, queue, adapter_name) =
            create_headless_device("foreplay-people-cloth-lod-gpu")?;
        let mut batch = Self::new(
            &device,
            &queue,
            net,
            person_ref,
            dressing_pose,
            cloth,
            garments,
            n_total,
            n_hero,
            precision,
        )?;
        batch.adapter_name = adapter_name;
        Ok((device, queue, batch))
    }

    /// Initializes a hybrid GPU crowd cloth LOD batch on an existing `wgpu::Device`.
    ///
    /// - `0..n_hero`: simulated via [`NedoClothBatchGpu::from_cloth_with_precision`].
    /// - `n_hero..n_total`: single-dispatch GPU skin-wrapped + capsule-clamped cloth
    ///   (`cloth_lod_wrap.wgsl`), ready to bind zero-copy to
    ///   [`crate::MovingMusclesBatchGpu`] via [`Self::attach_gpu_affine_buffers`] or
    ///   driven standalone via [`Self::upload_wrap_bones`].
    ///
    /// # Errors
    /// Fails if `n_total == 0`, `n_hero > n_total`, garment/cloth vertex counts mismatch,
    /// `dressing_pose` fails, or batch sizes exceed `wgpu::Limits::default()`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        net: &NedoNet,
        person_ref: &Person,
        dressing_pose: &PoseSpec,
        cloth: &Cloth,
        garments: &[(&Sewn, &Fabric)],
        n_total: u32,
        n_hero: u32,
        precision: NedoGemmPrecision,
    ) -> Result<Self, String> {
        if n_total == 0 {
            return Err("CrowdClothLodBatchGpu requires n_total >= 1".into());
        }
        if n_hero > n_total {
            return Err(format!("n_hero ({n_hero}) exceeds n_total ({n_total})"));
        }
        let n_wrap = n_total - n_hero;

        let n_verts_tpl =
            u32::try_from(cloth.at.len()).map_err(|_| "too many cloth template vertices")?;
        if n_verts_tpl == 0 {
            return Err("cloth must have at least one vertex".into());
        }
        if cloth.light.len() != cloth.at.len() {
            return Err(format!(
                "cloth.light len ({}) != cloth.at len ({})",
                cloth.light.len(),
                cloth.at.len()
            ));
        }
        if garments.is_empty() {
            return Err("garments slice must not be empty".into());
        }
        let mut thick_per_vert = Vec::with_capacity(cloth.at.len());
        for &(sewn, fabric) in garments {
            thick_per_vert.resize(thick_per_vert.len() + sewn.at.len(), fabric.thick.max(0.0));
        }
        if thick_per_vert.len() != cloth.at.len() {
            return Err(format!(
                "garments total verts ({}) != cloth.at len ({})",
                thick_per_vert.len(),
                cloth.at.len()
            ));
        }

        let n_bones = u32::try_from(person_ref.anatomy.bones().len())
            .map_err(|_| "too many skeleton bones")?;
        if n_bones == 0 {
            return Err("person_ref must have at least one bone".into());
        }

        let total_wrap_verts = n_wrap
            .checked_mul(n_verts_tpl)
            .ok_or("wrap vertex count overflow")?;
        if total_wrap_verts > MAX_WRAP_VERTS {
            return Err(format!(
                "wrap total_verts ({total_wrap_verts}) exceeds 128 MiB storage cap ({MAX_WRAP_VERTS})"
            ));
        }
        if total_wrap_verts.div_ceil(256) > 65_535 {
            return Err(format!(
                "wrap workgroups ({}) exceed 65,535 dispatch limit",
                total_wrap_verts.div_ceil(256)
            ));
        }

        let hero = if n_hero > 0 {
            Some(NedoClothBatchGpu::from_cloth_with_precision(
                device, queue, net, cloth, garments, n_hero, precision,
            )?)
        } else {
            None
        };

        let tpl_verts = build_wrap_template(person_ref, dressing_pose, cloth, &thick_per_vert)?;

        let ro = wgpu::BufferUsages::STORAGE;
        let rw =
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let unif = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let rb_usage = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;

        let init_u = WrapUniforms {
            n_wrap,
            n_hero,
            n_verts_tpl,
            n_bones,
            n_caps: 0,
            pctrl_stride_u32: PCTRL_STRIDE_U32,
            use_pctrl: 0,
            bone_person_offset: 0,
            body_margin: DEFAULT_BODY_MARGIN,
            _p0: 0.0,
            _p1: 0.0,
            _p2: 0.0,
        };
        let wrap_uniform_buf = make_buf_init(device, "cloth_lod_wrap_uniforms", unif, &[init_u]);
        let tpl_verts_buf = make_buf_init(device, "cloth_lod_wrap_tpl", ro, &tpl_verts);

        let own_bones_len = (n_wrap as usize * n_bones as usize).max(1);
        let own_bones_stage = vec![BoneAffine::IDENTITY; own_bones_len];
        let own_bones_buf = make_buf_init(
            device,
            "cloth_lod_wrap_bones",
            ro | wgpu::BufferUsages::COPY_DST,
            &own_bones_stage,
        );

        let mut dummy_pctrl = [[0.0f32; 4]; PERSON_READ_CTRL_VEC4S];
        dummy_pctrl[0] = [1.0, 0.0, 0.0, 0.0];
        dummy_pctrl[1] = [0.0, 1.0, 0.0, 0.0];
        dummy_pctrl[2] = [0.0, 0.0, 1.0, 0.0];
        let dummy_pctrl_buf = make_buf_init(device, "cloth_lod_wrap_pctrl_dummy", ro, &dummy_pctrl);

        let wrap_caps_capacity = (n_wrap as usize * DEFAULT_CAPSULES_PER_PERSON).max(1);
        let wrap_caps_stage = vec![GpuCapsule::default(); wrap_caps_capacity];
        let wrap_caps_buf = make_buf_init(
            device,
            "cloth_lod_wrap_caps",
            ro | wgpu::BufferUsages::COPY_DST,
            &wrap_caps_stage,
        );

        let wrap_pos_bytes = u64::from(total_wrap_verts.max(1)) * 16;
        let wrap_pos_buf = make_buf(device, "cloth_lod_wrap_pos", wrap_pos_bytes, rw);
        let rb_wrap_buf = make_buf(device, "cloth_lod_wrap_rb", wrap_pos_bytes, rb_usage);

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cloth_lod_wrap_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SRC.into()),
        });

        let (bgl_wrap, pipe_wrap) = make_pipe(
            device,
            &module,
            "cloth_lod_wrap",
            &[
                ube(0),
                sbe(1, true),
                sbe(2, true),
                sbe(3, true),
                sbe(4, true),
                sbe(5, false),
            ],
        );

        let bg_wrap = make_bg(
            device,
            "bg_cloth_lod_wrap",
            &bgl_wrap,
            &[
                &wrap_uniform_buf,
                &tpl_verts_buf,
                &own_bones_buf,
                &dummy_pctrl_buf,
                &wrap_caps_buf,
                &wrap_pos_buf,
            ],
        );

        let (ts_query_set, ts_resolve_buf, ts_readback_buf) =
            if device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
                let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("cloth_lod_wrap_ts"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                });
                let res = make_buf(
                    device,
                    "cloth_lod_wrap_ts_res",
                    16,
                    wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                );
                let rb = make_buf(device, "cloth_lod_wrap_ts_rb", 16, rb_usage);
                (Some(qs), Some(res), Some(rb))
            } else {
                (None, None, None)
            };

        Ok(Self {
            hero,
            n_total,
            n_hero,
            n_wrap,
            n_verts_tpl,
            n_bones,
            body_margin: DEFAULT_BODY_MARGIN,
            use_pctrl: false,
            last_hero_caps_per_person: DEFAULT_CAPSULES_PER_PERSON as u32,
            last_wrap_caps_per_person: DEFAULT_CAPSULES_PER_PERSON as u32,
            wrap_cap_poser: None,
            use_gpu_capsules_this_step: false,
            adapter_name: String::new(),
            wrap_uniform_buf,
            tpl_verts_buf,
            own_bones_buf,
            dummy_pctrl_buf,
            attached_bones_buf: None,
            attached_pctrl_buf: None,
            wrap_caps_buf,
            wrap_caps_capacity,
            wrap_pos_buf,
            rb_wrap_buf,
            own_bones_stage,
            wrap_caps_stage,
            ts_query_set,
            ts_resolve_buf,
            ts_readback_buf,
            bgl_wrap,
            pipe_wrap,
            bg_wrap,
        })
    }

    fn rebuild_wrap_bind_group(&mut self, device: &wgpu::Device) {
        let bones_ref = self
            .attached_bones_buf
            .as_ref()
            .unwrap_or(&self.own_bones_buf);
        let pctrl_ref = self
            .attached_pctrl_buf
            .as_ref()
            .unwrap_or(&self.dummy_pctrl_buf);
        self.bg_wrap = make_bg(
            device,
            "bg_cloth_lod_wrap",
            &self.bgl_wrap,
            &[
                &self.wrap_uniform_buf,
                &self.tpl_verts_buf,
                bones_ref,
                pctrl_ref,
                &self.wrap_caps_buf,
                &self.wrap_pos_buf,
            ],
        );
    }

    /// Attaches shared GPU `BoneAffine` and `PersonReadCtrl` buffers from
    /// [`crate::MovingMusclesBatchGpu`] (zero per-frame bone upload, `use_pctrl = 1`).
    ///
    /// Wrap person `wi` (`0..n_wrap`) reads bone affines and world placement for
    /// crowd person `n_hero + wi`.
    ///
    /// # Panics
    /// Panics if either buffer is smaller than required for `n_total` people.
    pub fn attach_gpu_affine_buffers(
        &mut self,
        device: &wgpu::Device,
        bone_affines_buf: &wgpu::Buffer,
        pctrl_buf: &wgpu::Buffer,
    ) {
        let min_bones =
            u64::from(self.n_total) * u64::from(self.n_bones) * size_of::<BoneAffine>() as u64;
        let min_pctrl = u64::from(self.n_total) * PERSON_READ_CTRL_BYTES as u64;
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
        self.attached_bones_buf = Some(bone_affines_buf.clone());
        self.attached_pctrl_buf = Some(pctrl_buf.clone());
        if !self.use_pctrl {
            // Invalidate any pose-space wrap capsule poser built before world placement was attached.
            self.wrap_cap_poser = None;
            self.use_gpu_capsules_this_step = false;
        }
        self.use_pctrl = true;
        self.rebuild_wrap_bind_group(device);
    }

    /// Attaches zero-upload GPU capsule posing ([`GpuCapsulePoser`]) to both hero
    /// (`0..n_hero`, pose-space) and wrap (`n_hero..n_total`, world-space when
    /// [`Self::attach_gpu_affine_buffers`] was called first) tiers, reading bone
    /// affines and placement directly from `bones_buf` and `pctrl_buf`.
    ///
    /// Call [`Self::attach_gpu_affine_buffers`] before this method when world-space
    /// wrap placement is desired so the wrap capsule poser uses `use_pctrl = true`.
    ///
    /// # Panics
    /// Panics if `per_person_rest_caps.len() != self.n_total`, if per-person capsule
    /// counts are non-uniform within a tier, or if `bones_buf`/`pctrl_buf` are too small.
    pub fn attach_gpu_capsule_poser(
        &mut self,
        device: &wgpu::Device,
        per_person_rest_caps: &[&[Capsule]],
        n_bones: u32,
        bones_buf: &wgpu::Buffer,
        pctrl_buf: &wgpu::Buffer,
    ) {
        assert_eq!(
            per_person_rest_caps.len(),
            self.n_total as usize,
            "per_person_rest_caps len ({}) != n_total ({})",
            per_person_rest_caps.len(),
            self.n_total
        );
        if let Some(hero) = &mut self.hero {
            hero.attach_gpu_capsule_poser(
                device,
                &per_person_rest_caps[..self.n_hero as usize],
                n_bones,
                0,
                false,
                bones_buf,
                pctrl_buf,
            );
        }
        if self.n_wrap > 0 {
            let (rest_caps, n_caps) =
                pack_rest_capsules(&per_person_rest_caps[self.n_hero as usize..], n_bones);
            let total_caps = self.n_wrap as usize * n_caps as usize;
            if total_caps > self.wrap_caps_capacity {
                self.wrap_caps_capacity = total_caps;
                self.wrap_caps_stage.resize(total_caps, GpuCapsule::default());
                self.wrap_caps_buf = make_buf(
                    device,
                    "cloth_lod_wrap_caps",
                    (total_caps * size_of::<GpuCapsule>()) as u64,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                );
                self.rebuild_wrap_bind_group(device);
            }
            self.wrap_cap_poser = Some(GpuCapsulePoser::new(
                device,
                &rest_caps,
                self.n_wrap,
                n_caps,
                n_bones,
                self.n_hero,
                self.use_pctrl,
                bones_buf,
                pctrl_buf,
                &self.wrap_caps_buf,
            ));
            self.last_wrap_caps_per_person = n_caps;
        }
    }

    /// Returns `true` when GPU capsule posers are attached for all active tiers.
    #[must_use]
    pub fn gpu_capsules_attached(&self) -> bool {
        let hero_ok = self
            .hero
            .as_ref()
            .is_none_or(NedoClothBatchGpu::gpu_capsules_attached);
        let wrap_ok = self.n_wrap == 0 || self.wrap_cap_poser.is_some();
        hero_ok && wrap_ok
    }

    /// Standalone bone upload helper when NOT attached to [`crate::MovingMusclesBatchGpu`]
    /// (`use_pctrl == 0`, pose-space output).
    ///
    /// Accepts either `n_wrap` slices (wrap people `0..n_wrap` directly) or `n_total`
    /// slices (taking the wrap tail `&mats_per_person[n_hero..]`).
    ///
    /// # Panics
    /// Panics if external GPU affine buffers are currently attached, or if slice
    /// counts or per-person bone counts mismatch.
    pub fn upload_wrap_bones(&mut self, queue: &wgpu::Queue, mats_per_person: &[&[Affine]]) {
        if self.n_wrap == 0 {
            assert!(
                mats_per_person.is_empty() || mats_per_person.len() == self.n_total as usize,
                "n_wrap == 0: expected empty or n_total ({}) bone slices, got {}",
                self.n_total,
                mats_per_person.len()
            );
            return;
        }
        assert!(
            !self.use_pctrl,
            "upload_wrap_bones is for standalone mode only (external GPU affine buffers are attached)"
        );
        let wrap_mats: &[&[Affine]] = if mats_per_person.len() == self.n_wrap as usize {
            mats_per_person
        } else if mats_per_person.len() == self.n_total as usize {
            &mats_per_person[self.n_hero as usize..]
        } else {
            panic!(
                "upload_wrap_bones expects n_wrap ({}) or n_total ({}) bone slices, got {}",
                self.n_wrap,
                self.n_total,
                mats_per_person.len()
            );
        };
        let nb = self.n_bones as usize;
        for (wi, mats) in wrap_mats.iter().enumerate() {
            assert_eq!(
                mats.len(),
                nb,
                "wrap person {wi} bone matrix count ({}) != {nb}",
                mats.len()
            );
            let base = wi * nb;
            for (bi, m) in mats.iter().enumerate() {
                self.own_bones_stage[base + bi] = affine_to_gpu(m);
            }
        }
        let total_b = self.n_wrap as usize * nb;
        queue.write_buffer(
            &self.own_bones_buf,
            0,
            bytemuck::cast_slice(&self.own_bones_stage[..total_b]),
        );
    }

    fn upload_wrap_capsules(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        wrap_caps: &[&[Capsule]],
    ) -> u32 {
        if self.n_wrap == 0 || wrap_caps.is_empty() {
            return 0;
        }
        assert_eq!(
            wrap_caps.len(),
            self.n_wrap as usize,
            "wrap capsules slice len ({}) != n_wrap ({})",
            wrap_caps.len(),
            self.n_wrap
        );
        let n_caps = wrap_caps[0].len();
        for (wi, caps) in wrap_caps.iter().enumerate() {
            assert_eq!(
                caps.len(),
                n_caps,
                "wrap person {wi} capsule count ({}) != {n_caps}",
                caps.len()
            );
        }
        if n_caps == 0 {
            return 0;
        }
        let total_caps = self.n_wrap as usize * n_caps;
        if total_caps > self.wrap_caps_capacity {
            self.wrap_caps_capacity = total_caps;
            self.wrap_caps_stage.resize(total_caps, GpuCapsule::default());
            self.wrap_caps_buf = make_buf(
                device,
                "cloth_lod_wrap_caps",
                (total_caps * size_of::<GpuCapsule>()) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            self.wrap_cap_poser = None;
            self.rebuild_wrap_bind_group(device);
        }
        for (wi, caps) in wrap_caps.iter().enumerate() {
            let base = wi * n_caps;
            for (ci, cap) in caps.iter().enumerate() {
                self.wrap_caps_stage[base + ci] = GpuCapsule {
                    a_rad: [cap.a[0], cap.a[1], cap.a[2], cap.radius],
                    b_pad: [cap.b[0], cap.b[1], cap.b[2], 0.0],
                };
            }
        }
        queue.write_buffer(
            &self.wrap_caps_buf,
            0,
            bytemuck::cast_slice(&self.wrap_caps_stage[..total_caps]),
        );
        n_caps as u32
    }

    /// Prepares both tiers for the next [`Self::encode_step`] without submitting.
    ///
    /// Expects `capsules_per_person.len() == n_total` (or empty `&[]` for zero capsules):
    /// forwards `&capsules_per_person[..n_hero]` to the hero [`NedoClothBatchGpu`],
    /// uploads `&capsules_per_person[n_hero..]` to `wrap_caps_buf` (rebuilding the wrap
    /// bind group only if `wrap_caps_buf` grew), and updates `WrapUniforms`.
    ///
    /// When external GPU affine buffers are attached (`use_pctrl == true`), pass wrap
    /// capsules in the same world space produced by `place`.
    pub fn prepare_step(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        capsules_per_person: &[&[Capsule]],
        dt: f32,
        reset_log_scale: bool,
    ) {
        let empty = capsules_per_person.is_empty();
        if !empty {
            assert_eq!(
                capsules_per_person.len(),
                self.n_total as usize,
                "capsules_per_person len ({}) != n_total ({})",
                capsules_per_person.len(),
                self.n_total
            );
        }

        self.use_gpu_capsules_this_step = false;

        if let Some(hero) = &mut self.hero {
            let hero_caps: &[&[Capsule]] = if empty {
                &[]
            } else {
                &capsules_per_person[..self.n_hero as usize]
            };
            hero.prepare_step(device, queue, hero_caps, dt, reset_log_scale);
            self.last_hero_caps_per_person = hero_caps.first().map_or(0, |c| c.len() as u32);
        }

        if self.n_wrap > 0 {
            let wrap_caps: &[&[Capsule]] = if empty {
                &[]
            } else {
                &capsules_per_person[self.n_hero as usize..]
            };
            let n_caps = self.upload_wrap_capsules(device, queue, wrap_caps);
            self.last_wrap_caps_per_person = n_caps;
            let u = WrapUniforms {
                n_wrap: self.n_wrap,
                n_hero: self.n_hero,
                n_verts_tpl: self.n_verts_tpl,
                n_bones: self.n_bones,
                n_caps,
                pctrl_stride_u32: PCTRL_STRIDE_U32,
                use_pctrl: u32::from(self.use_pctrl),
                bone_person_offset: if self.use_pctrl { self.n_hero } else { 0 },
                body_margin: self.body_margin,
                _p0: 0.0,
                _p1: 0.0,
                _p2: 0.0,
            };
            queue.write_buffer(&self.wrap_uniform_buf, 0, bytemuck::bytes_of(&u));
        }
    }

    /// Prepares both tiers for [`Self::encode_step`] using attached GPU capsule posers
    /// with ZERO CPU capsule posing or upload (`80 B` hero uniforms + `48 B` wrap
    /// uniforms = `128 B/frame`).
    ///
    /// # Panics
    /// Panics if [`Self::attach_gpu_capsule_poser`] has not been called.
    pub fn prepare_step_gpu_capsules(
        &mut self,
        queue: &wgpu::Queue,
        dt: f32,
        reset_log_scale: bool,
    ) {
        assert!(
            self.gpu_capsules_attached(),
            "attach_gpu_capsule_poser must be called before prepare_step_gpu_capsules"
        );
        if let Some(hero) = &mut self.hero {
            hero.prepare_step_gpu_capsules(queue, dt, reset_log_scale);
        }
        if self.n_wrap > 0 {
            let n_caps = self
                .wrap_cap_poser
                .as_ref()
                .expect("wrap_cap_poser attached")
                .n_caps();
            self.last_wrap_caps_per_person = n_caps;
            let u = WrapUniforms {
                n_wrap: self.n_wrap,
                n_hero: self.n_hero,
                n_verts_tpl: self.n_verts_tpl,
                n_bones: self.n_bones,
                n_caps,
                pctrl_stride_u32: PCTRL_STRIDE_U32,
                use_pctrl: u32::from(self.use_pctrl),
                bone_person_offset: if self.use_pctrl { self.n_hero } else { 0 },
                body_margin: self.body_margin,
                _p0: 0.0,
                _p1: 0.0,
                _p2: 0.0,
            };
            queue.write_buffer(&self.wrap_uniform_buf, 0, bytemuck::bytes_of(&u));
        }
        self.use_gpu_capsules_this_step = true;
    }

    /// Encodes both the hero neural cloth step (`n_hero > 0`) and the single-dispatch
    /// GPU skin-wrap + capsule-clamp pass (`n_wrap > 0`) into the same `encoder`.
    ///
    /// When [`Self::prepare_step_gpu_capsules`] was called, the wrap tier's
    /// [`GpuCapsulePoser`] is dispatched inside the wrap compute pass right before
    /// `cloth_lod_wrap` (still one compute pass, included in `wrap_cloth_ts`).
    pub fn encode_step(&self, encoder: &mut wgpu::CommandEncoder, hero_rounds: u32) {
        if let Some(hero) = &self.hero {
            hero.encode_step(encoder, hero_rounds);
        }
        if self.n_wrap > 0 {
            let total_wrap = self.n_wrap * self.n_verts_tpl;
            let wg = total_wrap.div_ceil(256);
            let ts_writes = self
                .ts_query_set
                .as_ref()
                .map(|qs| wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cloth_lod_wrap"),
                timestamp_writes: ts_writes,
            });
            if self.use_gpu_capsules_this_step
                && let Some(poser) = &self.wrap_cap_poser
            {
                poser.encode_into_pass(&mut pass);
            }
            pass.set_pipeline(&self.pipe_wrap);
            pass.set_bind_group(0, &self.bg_wrap, &[]);
            pass.dispatch_workgroups(wg, 1, 1);
            drop(pass);
            if let (Some(qs), Some(res)) = (&self.ts_query_set, &self.ts_resolve_buf) {
                encoder.resolve_query_set(qs, 0..2, res, 0);
            }
        }
    }

    /// Convenience helper: uploads step inputs, encodes both tiers into one encoder,
    /// and submits to `queue`.
    pub fn step_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        capsules_per_person: &[&[Capsule]],
        dt: f32,
        hero_rounds: u32,
        reset_log_scale: bool,
    ) {
        self.prepare_step(device, queue, capsules_per_person, dt, reset_log_scale);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("crowd_cloth_lod_step_batch"),
        });
        self.encode_step(&mut enc, hero_rounds);
        queue.submit([enc.finish()]);
    }

    /// GPU-resident hero cloth positions (`n_hero * n_verts_tpl` `vec4<f32>`), or
    /// `None` when `n_hero == 0`.
    #[must_use]
    pub fn hero_positions_buffer(&self) -> Option<&wgpu::Buffer> {
        self.hero.as_ref().map(NedoClothBatchGpu::positions_buffer)
    }

    /// GPU-resident wrap cloth positions (`n_wrap * n_verts_tpl` `vec4<f32>`).
    #[must_use]
    pub fn wrap_positions_buffer(&self) -> &wgpu::Buffer {
        &self.wrap_pos_buf
    }

    /// Accessor to the underlying hero [`NedoClothBatchGpu`] when `n_hero > 0`.
    #[must_use]
    pub fn hero_batch(&self) -> Option<&NedoClothBatchGpu> {
        self.hero.as_ref()
    }

    /// Mutable accessor to the underlying hero [`NedoClothBatchGpu`] when `n_hero > 0`.
    pub fn hero_batch_mut(&mut self) -> Option<&mut NedoClothBatchGpu> {
        self.hero.as_mut()
    }

    /// Returns `true` when the hero tier is actively running FP16 GEMM shaders.
    #[must_use]
    pub fn is_f16_active(&self) -> bool {
        self.hero
            .as_ref()
            .is_some_and(NedoClothBatchGpu::is_f16_active)
    }

    /// Returns `true` when external GPU bone/placement buffers are attached.
    #[must_use]
    pub fn is_gpu_affines_attached(&self) -> bool {
        self.use_pctrl
    }

    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    #[must_use]
    pub fn n_total(&self) -> u32 {
        self.n_total
    }

    #[must_use]
    pub fn n_hero(&self) -> u32 {
        self.n_hero
    }

    #[must_use]
    pub fn n_wrap(&self) -> u32 {
        self.n_wrap
    }

    #[must_use]
    pub fn n_verts_per_person(&self) -> u32 {
        self.n_verts_tpl
    }

    #[must_use]
    pub fn total_verts(&self) -> u32 {
        self.n_total * self.n_verts_tpl
    }

    #[must_use]
    pub fn body_margin(&self) -> f32 {
        self.body_margin
    }

    /// Updates skin clearance margin (metres) for both hero and wrap tiers.
    pub fn set_body_margin(&mut self, margin: f32) {
        let clamped = margin.max(0.0);
        self.body_margin = clamped;
        if let Some(hero) = &mut self.hero {
            hero.set_body_margin(clamped);
        }
    }

    /// Per-frame CPU->GPU upload bytes for the wrap tier (`48 B` `WrapUniforms`
    /// when GPU capsules are active; otherwise `capsules + WrapUniforms`, plus
    /// `own_bones` only when standalone without [`Self::attach_gpu_affine_buffers`]).
    #[must_use]
    pub fn wrap_upload_bytes_per_frame(&self) -> u64 {
        if self.n_wrap == 0 {
            return 0;
        }
        if self.use_gpu_capsules_this_step {
            return size_of::<WrapUniforms>() as u64;
        }
        let caps = u64::from(self.n_wrap)
            * u64::from(self.last_wrap_caps_per_person)
            * size_of::<GpuCapsule>() as u64;
        let bones = if self.use_pctrl {
            0
        } else {
            u64::from(self.n_wrap) * u64::from(self.n_bones) * size_of::<BoneAffine>() as u64
        };
        caps + bones + size_of::<WrapUniforms>() as u64
    }

    /// Total per-frame CPU->GPU upload bytes across both hero and wrap cloth tiers.
    ///
    /// Returns `80 + 48 = 128 B/frame` when both tiers are active under
    /// [`Self::prepare_step_gpu_capsules`] (zero capsule upload).
    #[must_use]
    pub fn cloth_upload_bytes_per_frame(&self) -> u64 {
        let hero_bytes = if let Some(hero) = &self.hero {
            if self.use_gpu_capsules_this_step {
                hero.upload_bytes_per_frame_gpu_capsules()
            } else {
                u64::from(self.n_hero)
                    * u64::from(self.last_hero_caps_per_person)
                    * size_of::<GpuCapsule>() as u64
                    + HERO_SIM_UNIFORM_BYTES
            }
        } else {
            0
        };
        hero_bytes + self.wrap_upload_bytes_per_frame()
    }

    /// Reads back hero cloth positions (`len == n_hero * n_verts_tpl`).
    ///
    /// # Errors
    /// Fails if `out` length mismatches or GPU buffer mapping fails.
    pub fn read_hero_positions(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out: &mut [Vec3],
    ) -> Result<(), String> {
        if let Some(hero) = &self.hero {
            hero.read_positions(device, queue, out)
        } else if out.is_empty() {
            Ok(())
        } else {
            Err(format!("out len ({}) != 0 (n_hero == 0)", out.len()))
        }
    }

    /// Reads back wrap cloth positions (`len == n_wrap * n_verts_tpl`).
    ///
    /// # Errors
    /// Fails if `out` length mismatches or GPU buffer mapping fails.
    pub fn read_wrap_positions(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out: &mut [Vec3],
    ) -> Result<(), String> {
        let total = (self.n_wrap * self.n_verts_tpl) as usize;
        if out.len() != total {
            return Err(format!(
                "out len ({}) != wrap total_verts ({total})",
                out.len()
            ));
        }
        if total == 0 {
            return Ok(());
        }
        let bytes = (total as u64) * 16;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cloth_lod_read_wrap_positions"),
        });
        enc.copy_buffer_to_buffer(&self.wrap_pos_buf, 0, &self.rb_wrap_buf, 0, bytes);
        queue.submit([enc.finish()]);

        let slice = self.rb_wrap_buf.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        {
            let view = slice.get_mapped_range().map_err(|e| e.to_string())?;
            let raw: &[[f32; 4]] = bytemuck::cast_slice(&view);
            for (dst, src) in out.iter_mut().zip(raw) {
                *dst = Vec3::new(src[0], src[1], src[2]);
            }
        }
        self.rb_wrap_buf.unmap();
        Ok(())
    }

    /// Reads the GPU hardware execution time (ms) of the last `cloth_lod_wrap` dispatch.
    /// Returns `None` when `n_wrap == 0` or `TIMESTAMP_QUERY` is unsupported.
    pub fn read_last_wrap_gpu_ms(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f32> {
        if self.n_wrap == 0 {
            return None;
        }
        let (res, rb) = (self.ts_resolve_buf.as_ref()?, self.ts_readback_buf.as_ref()?);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cloth_lod_wrap_ts_copy"),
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

    /// Blocks until all submitted GPU work completes.
    pub fn wait_idle(&self, device: &wgpu::Device) {
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rot_z_affine(deg: f32, pivot: Vec3) -> Affine {
        let (s, c) = deg.to_radians().sin_cos();
        let tx = pivot.x - (c * pivot.x - s * pivot.y);
        let ty = pivot.y - (s * pivot.x + c * pivot.y);
        [
            [c, -s, 0.0, tx],
            [s, c, 0.0, ty],
            [0.0, 0.0, 1.0, 0.0],
        ]
    }

    fn eval_lbs_cpu(p_rest: Vec3, bones: [u32; 4], weights: [f32; 4], mats: &[Affine]) -> Vec3 {
        let mut out = Vec3::ZERO;
        for k in 0..4 {
            let w = weights[k];
            if w > 0.0 {
                let m = &mats[bones[k] as usize];
                let q = Vec3::new(
                    m[0][0] * p_rest.x + m[0][1] * p_rest.y + m[0][2] * p_rest.z + m[0][3],
                    m[1][0] * p_rest.x + m[1][1] * p_rest.y + m[1][2] * p_rest.z + m[1][3],
                    m[2][0] * p_rest.x + m[2][1] * p_rest.y + m[2][2] * p_rest.z + m[2][3],
                );
                out += q * w;
            }
        }
        out
    }

    #[test]
    fn gpu_struct_sizes_and_non_finite_guard() {
        assert_eq!(size_of::<WrapUniforms>(), 48);
        assert_eq!(size_of::<WrapTemplateVert>(), 48);
        assert_eq!(size_of::<BoneAffine>(), 48);
        assert_eq!(size_of::<GpuCapsule>(), 32);
        assert_eq!(PERSON_READ_CTRL_BYTES, 288);
        assert_eq!(PCTRL_STRIDE_U32, 72);
        assert_eq!(PERSON_READ_CTRL_VEC4S, 18);

        let mut bad = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        bad[2][3] = f32::NAN;
        let g = affine_to_gpu(&bad);
        assert_eq!(g.r0, BoneAffine::IDENTITY.r0);
        assert_eq!(g.r1, BoneAffine::IDENTITY.r1);
        assert_eq!(g.r2, BoneAffine::IDENTITY.r2);
    }

    #[test]
    fn unpose_vertex_reproduces_dressing_pose_and_handles_singular_blend() {
        let mats = [
            rot_z_affine(0.0, Vec3::ZERO),
            rot_z_affine(-32.0, Vec3::new(0.18, 1.42, 0.0)),
            rot_z_affine(180.0, Vec3::ZERO),
        ];
        let p_ref = Vec3::new(0.32, 1.31, 0.04);

        // Normal multi-bone blend (shoulder/chest + humerus).
        let (p_rest, bones, weights) = unpose_vertex(
            p_ref,
            [0, 1, 0, 0],
            [0.35, 0.65, 0.0, 0.0],
            &mats,
        );
        let rebuilt = eval_lbs_cpu(p_rest, bones, weights, &mats);
        assert!(
            (rebuilt - p_ref).length() < 1.0e-5,
            "blended un-pose round-trip error: {:?}",
            rebuilt - p_ref
        );

        // Singular 50/50 0 deg + 180 deg blend triggers dominant-bone fallback cleanly.
        let (p_rest_deg, bones_deg, weights_deg) = unpose_vertex(
            p_ref,
            [0, 2, 0, 0],
            [0.5, 0.5, 0.0, 0.0],
            &mats,
        );
        assert!(p_rest_deg.is_finite());
        let rebuilt_deg = eval_lbs_cpu(p_rest_deg, bones_deg, weights_deg, &mats);
        assert!(
            (rebuilt_deg - p_ref).length() < 1.0e-5,
            "fallback un-pose round-trip error: {:?}",
            rebuilt_deg - p_ref
        );
    }
}
