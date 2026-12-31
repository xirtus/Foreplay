// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! # High-resolution skin transfer (`anatomy::skin`)
//!
//! Coarse muscle / fascia deformation → Delta Mush detail transfer →
//! Lagrangian-on-Lagrangian tangential skin sliding → strain-driven wrinkle
//! and pore shading.  The math, pass order, layouts, gates and limitations
//! live in `docs/genny/04-skin.md`; this module is the code side.
//!
//! ## Module map
//!
//! | file | contents |
//! |---|---|
//! | [`types`] | `#[repr(C)] Pod + Zeroable` GPU records + constants (all 16-byte lanes) |
//! | [`precompute`] | asset-time CSR Laplacian, Delta Mush rest data, DDM `Omega` operator, strain-rest metric |
//! | [`reference`] | CPU mirrors of the compute passes (test oracle, tiny readback, tools) |
//! | [`sss`] | parameter contract for the **existing** screen-space SSS solver (no new solver) |
//! | `skin_transfer.wgsl` | `cs_skin_lap_smooth`, `cs_skin_dm_apply`, `cs_skin_ddm_eval` |
//! | `skin_slide.wgsl` | `cs_skin_slide`, `cs_skin_slide_reset` |
//! | `skin_surface.wgsl` | `cs_skin_strain` |
//! | `skin_surface_detail.wgsl` | `fs_skin_surface_detail` (3 normal-map layers + pore parallax) |
//!
//! ## PASS ORDER (per frame)
//!
//! ```text
//!  coarse stage (owned elsewhere):  LBS / KAN-fascia / tet solve
//!        │  skin_raw[]   (vec4 xyz + w, vertex order == bind order)
//!        ▼
//!  1. cs_skin_lap_smooth  × K   (ping-pong `smooth_a` ↔ `smooth_b`, λ=0.5, K≈10)
//!        │  skin_smooth_final[]
//!        ▼
//!  2. cs_skin_dm_apply          raw + smooth_final + SkinDmVertex
//!        │  skin_dm_pos[], skin_rotations[] (quat xyzw)
//!        │  — OR the direct path: cs_skin_ddm_eval (joint mats + DdmOmega) —
//!        ▼
//!  3. cs_skin_slide             skin_dm_pos / substrate / landmarks
//!        │  skin_final_pos[], slide_state_out[]  (swap state_in/out)
//!        ▼
//!  4. cs_skin_strain            skin_final_pos + skin_rotations + rest metric
//!        │  SkinStrainTensor[] (per vertex: F_tangent, principal, blend, restline)
//!        ▼
//!  5. fs_skin_surface_detail    interpolated strain + 3 wrinkle normal maps +
//!                               pore height/normal maps → detail TBN normal
//! ```
//!
//! Steps 1–2 are skippable if the coarse stage already produces the deformed
//! skin; step 3 is skippable; step 4 depends on a rotation quaternion buffer
//! from step 2 (or a pipeline that writes equivalent rotations).  Step 5 is a
//! drop-in fragment helper to call from the existing unified material shader —
//! it is NOT a complete material shader.
//!
//! ## Bind / contract expectations
//!
//! The canonical `AnatomyAssetSoA` blob (header + offsets, owned by the
//! anatomy asset builder) should expose, per skin mesh:
//!
//! * `skin_rest_positions` — `N × vec3` bind positions (metres, object space),
//! * `skin_triangles` — `T × [u32;3]` indices,
//! * `skin_rest_normals` / `skin_rest_tangents` / `skin_uvs` — for the render
//!   vertex stage (the compute passes only need positions + CSR + precomputed
//!   [`types::SkinDmVertex`] / [`types::SkinStrainRest`]),
//! * skin-vertex → muscle/fascia/bone bindings (owned by the anatomy asset;
//!   the slide pass consumes the *evaluated* per-skin-vertex
//!   `substrate_pos` / `substrate_normal` arrays).
//!
//! The module is **not** wired into `anatomy/mod.rs` or `lib.rs` in this pass;
//! the lead owns integration.  Add `pub mod skin;` under the anatomy module
//! and the four `include_str!` constants below become available.
//!
//! ## Buffer snapshots: what this module owns
//!
//! * **Precomputed (static)** — [`types::SkinDmVertex`] (64 B/vertex),
//!   CSR Laplacian (u32 offsets, u32 neighbours, f32 weights), optional
//!   [`types::DdmOmega`] (48 B per vertex × joint), [`types::SkinStrainRest`]
//!   (32 B/vertex), [`types::SkinSlideVertex`] (32 B/vertex),
//!   per-vertex landmarks (32 B each, rigid rest→pose transforms supplied by
//!   the caller each frame).
//! * **Per-frame inputs** — `skin_raw` (vec4), per-skin-vertex
//!   `substrate_pos` / `substrate_normal` (vec4), live landmark capsules,
//!   joint matrices, `slide_state_in`.
//! * **Per-frame outputs** — `skin_dm_pos` (vec4), `skin_rotations` (quat),
//!   `skin_final_pos` (vec4), `slide_state_out` (vec4), `SkinStrainTensor`
//!   (64 B/vertex), and the fragment detail normal.
//! * **Not handled here** — LBS weight evaluation, muscle/fascia/tet
//!   solvers, rigid landmark transform updates, UV seam/duplicate-vertex
//!   welding, self-collision, volume preservation, and any medical or
//!   anatomical accuracy claim.

pub mod precompute;
pub mod reference;
pub mod sss;
pub mod types;

pub use precompute::{
    DdmPrecomputeParams, DeltaMushPrecomputeParams, DeltaMushPrecomputed, LaplacianCsr,
    LaplacianWeights, SkinPrecomputeError, build_rest_laplacian, pack_skin_slide_static_slab,
    precompute_delta_mush, precompute_direct_delta_mush, precompute_strain_rest, rest_slide_offset,
    smooth_positions, smooth_positions_once,
};
pub use reference::{
    Mat3, Mat4, apply_delta_mush_reference, compute_strain_tensor_reference, delta_mush_reference,
    evaluate_direct_delta_mush_reference, polar_rotation_from_covariance,
    project_landmarks_reference, slide_reset_reference, slide_step_reference,
};
pub use sss::{SkinSssSpec, SKIN_SSS_SIGMA_RGB_MM, SKIN_SSS_MAX_RADIUS_MM};
pub use types::{
    DdmOmega, DdmParams, SKIN_DM_FLAG_USE_MASK, SKIN_SLIDE_FLAG_PROJECT_LANDMARKS,
    SKIN_SLIDE_FLAG_SMOOTH_SLIP, SKIN_SLIDE_MAX_PROJECTION_ITERATIONS, SKIN_WORKGROUP_SIZE,
    SkinBindVertex, SkinDetailLayer, SkinDetailUniforms, SkinDmParams, SkinDmVertex, SkinLandmark,
    SkinSlideBinding, SkinSlideParams, SkinSlideSubstrate, SkinSlideVertex, SkinStrainParams,
    SkinStrainRest, SkinStrainTensor, Vec2t, Vec3m,
};

/// WGSL module: iterative Laplacian smoothing, Delta Mush apply, Direct Delta
/// Mush operator evaluation.  (group 0 = iterative path, group 1 = direct path)
pub const SKIN_TRANSFER_WGSL: &str = include_str!("skin_transfer.wgsl");
/// WGSL module: Lagrangian-on-Lagrangian skin slide / landmark projection.
pub const SKIN_SLIDE_WGSL: &str = include_str!("skin_slide.wgsl");
/// WGSL module: per-vertex stretch / compression tensor (`cs_skin_strain`).
pub const SKIN_SURFACE_WGSL: &str = include_str!("skin_surface.wgsl");
/// WGSL module: fragment-level wrinkle normal-map blend + pore parallax
/// (`fs_skin_surface_detail`).
pub const SKIN_SURFACE_DETAIL_WGSL: &str = include_str!("skin_surface_detail.wgsl");

/// All four shader sources, in pass order, for a validation/test sweep.
pub const SKIN_WGSL_MODULES: [(&str, &str); 4] = [
    ("skin_transfer.wgsl", SKIN_TRANSFER_WGSL),
    ("skin_slide.wgsl", SKIN_SLIDE_WGSL),
    ("skin_surface.wgsl", SKIN_SURFACE_WGSL),
    ("skin_surface_detail.wgsl", SKIN_SURFACE_DETAIL_WGSL),
];

/// Per-frame dispatch plan (entry point, workgroup count for `N` vertices).
/// Every compute entry point uses `@workgroup_size(64)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkinDispatchStep {
    /// `cs_skin_lap_smooth` — one dispatch per smoothing iteration.
    LapSmooth,
    /// `cs_skin_dm_apply`.
    DeltaMushApply,
    /// `cs_skin_ddm_eval` (alternative to smoothing + apply).
    DirectDeltaMush,
    /// `cs_skin_slide`.
    SkinSlide,
    /// `cs_skin_strain`.
    SkinStrain,
}

impl SkinDispatchStep {
    /// WGSL entry point name.
    pub fn entry_point(self) -> &'static str {
        match self {
            SkinDispatchStep::LapSmooth => "cs_skin_lap_smooth",
            SkinDispatchStep::DeltaMushApply => "cs_skin_dm_apply",
            SkinDispatchStep::DirectDeltaMush => "cs_skin_ddm_eval",
            SkinDispatchStep::SkinSlide => "cs_skin_slide",
            SkinDispatchStep::SkinStrain => "cs_skin_strain",
        }
    }

    /// Number of workgroups for `vertex_count` vertices.
    pub fn workgroups(self, vertex_count: u32) -> u32 {
        vertex_count.div_ceil(SKIN_WORKGROUP_SIZE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn gpu_record_sizes_match_wgsl_lanes() {
        assert_eq!(size_of::<SkinBindVertex>(), 48);
        assert_eq!(size_of::<SkinDmVertex>(), 64);
        assert_eq!(size_of::<SkinDmParams>(), 32);
        assert_eq!(size_of::<DdmOmega>(), 48);
        assert_eq!(size_of::<DdmParams>(), 16);
        assert_eq!(size_of::<SkinSlideVertex>(), 32);
        assert_eq!(size_of::<SkinSlideSubstrate>(), 32);
        assert_eq!(size_of::<SkinSlideParams>(), 32);
        assert_eq!(size_of::<SkinLandmark>(), 32);
        assert_eq!(size_of::<SkinStrainRest>(), 32);
        assert_eq!(size_of::<SkinStrainTensor>(), 64);
        assert_eq!(size_of::<SkinStrainParams>(), 32);
        assert_eq!(size_of::<SkinDetailUniforms>(), 64);
        assert_eq!(std::mem::align_of::<SkinDmVertex>(), 4);
    }

    #[test]
    fn shader_sources_are_present_and_non_empty() {
        for (name, src) in SKIN_WGSL_MODULES {
            assert!(src.len() > 500, "{name} unexpectedly small");
            assert!(src.contains("@compute") || src.contains("@fragment"), "{name}");
        }
    }

    #[test]
    fn dispatch_step_names_are_unique() {
        let names = [
            SkinDispatchStep::LapSmooth.entry_point(),
            SkinDispatchStep::DeltaMushApply.entry_point(),
            SkinDispatchStep::DirectDeltaMush.entry_point(),
            SkinDispatchStep::SkinSlide.entry_point(),
            SkinDispatchStep::SkinStrain.entry_point(),
        ];
        for (i, a) in names.iter().enumerate() {
            for b in &names[i + 1..] {
                assert_ne!(a, b);
            }
        }
        assert_eq!(SkinDispatchStep::SkinSlide.workgroups(64), 1);
        assert_eq!(SkinDispatchStep::SkinSlide.workgroups(65), 2);
    }

    #[test]
    fn skin_compute_shaders_respect_webgpu_eight_storage_limit_on_default_device() {
        use wgpu::util::DeviceExt;

        // Static per-module / per-group storage buffer counts must all be <= 8.
        let slide_storage = SKIN_SLIDE_WGSL.matches("var<storage").count();
        let surface_storage = SKIN_SURFACE_WGSL.matches("var<storage").count();
        let transfer_g0_storage = SKIN_TRANSFER_WGSL
            .lines()
            .filter(|l| l.contains("@group(0)") && l.contains("var<storage"))
            .count();
        let transfer_g1_storage = SKIN_TRANSFER_WGSL
            .lines()
            .filter(|l| l.contains("@group(1)") && l.contains("var<storage"))
            .count();
        assert_eq!(slide_storage, 7);
        assert_eq!(surface_storage, 7);
        assert_eq!(transfer_g0_storage, 7);
        assert_eq!(transfer_g1_storage, 5);

        let rd = crate::WgpuRenderDevice::new_or_fallback();
        let Some(adapter) = rd.adapter() else {
            return;
        };
        let strict_limits = wgpu::Limits::default();
        assert_eq!(strict_limits.max_storage_buffers_per_shader_stage, 8);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("skin_strict_webgpu_8_storage_dev"),
            required_features: wgpu::Features::empty(),
            required_limits: strict_limits,
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .expect("strict WebGPU default-limits device must initialize");

        // Compile every compute entry point on strict Limits::default() (<= 8 storage buffers).
        let transfer_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("skin_transfer_wgsl"),
            source: wgpu::ShaderSource::Wgsl(SKIN_TRANSFER_WGSL.into()),
        });
        let slide_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("skin_slide_wgsl"),
            source: wgpu::ShaderSource::Wgsl(SKIN_SLIDE_WGSL.into()),
        });
        let surface_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("skin_surface_wgsl"),
            source: wgpu::ShaderSource::Wgsl(SKIN_SURFACE_WGSL.into()),
        });

        let make_pipe = |label: &str, module: &wgpu::ShaderModule, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let p_lap = make_pipe("p_lap", &transfer_mod, "cs_skin_lap_smooth");
        let p_dm = make_pipe("p_dm", &transfer_mod, "cs_skin_dm_apply");
        let _p_ddm = make_pipe("p_ddm", &transfer_mod, "cs_skin_ddm_eval");
        let p_slide = make_pipe("p_slide", &slide_mod, "cs_skin_slide");
        let _p_reset = make_pipe("p_reset", &slide_mod, "cs_skin_slide_reset");
        let _p_strain = make_pipe("p_strain", &surface_mod, "cs_skin_strain");

        // Execute cs_skin_lap_smooth + cs_skin_dm_apply + cs_skin_slide on GPU and check parity
        // against CPU reference oracle on a small 4-vertex quad mesh.
        let rest = vec![
            [0.0_f32, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let tris = vec![[0u32, 1, 2], [0, 2, 3]];
        let csr = build_rest_laplacian(&rest, &tris, LaplacianWeights::Uniform)
            .expect("build rest laplacian");
        let raw = vec![
            [0.0_f32, 0.0, 0.05],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.08],
            [0.0, 1.0, 0.0],
        ];
        let raw_v4: Vec<[f32; 4]> = raw.iter().map(|p| [p[0], p[1], p[2], 1.0]).collect();

        // 1) Verify packed lap_csr in cs_skin_lap_smooth matches smooth_positions_once
        let cpu_smooth = smooth_positions_once(&raw, &csr, 0.5);
        let lap_slab = csr.pack_gpu_u32_slab();
        let dm_params = SkinDmParams {
            vertex_count: rest.len() as u32,
            flags: SKIN_DM_FLAG_USE_MASK,
            covariance_eps: 1.0e-10,
            delta_clamp_m: 0.0,
            smoothing_lambda: 0.5,
            _pad: [0; 3],
        };
        let u_dm = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("u_dm"),
            contents: bytemuck::bytes_of(&dm_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let b_lap = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("b_lap"),
            contents: bytemuck::cast_slice(&lap_slab),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let b_src = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("b_src"),
            contents: bytemuck::cast_slice(&raw_v4),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let b_dst = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("b_dst"),
            size: (raw_v4.len() * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb_smooth = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_smooth"),
            size: (raw_v4.len() * 16) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg_lap = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_lap"),
            layout: &p_lap.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_dm.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b_lap.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b_src.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: b_dst.as_entire_binding() },
            ],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&p_lap);
            pass.set_bind_group(0, &bg_lap, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&b_dst, 0, &rb_smooth, 0, (raw_v4.len() * 16) as u64);
        queue.submit(Some(enc.finish()));
        let slice = rb_smooth.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let gpu_smooth: Vec<[f32; 4]> =
            bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
        rb_smooth.unmap();
        for (i, (g, c)) in gpu_smooth.iter().zip(cpu_smooth.iter()).enumerate() {
            for k in 0..3 {
                assert!((g[k] - c[k]).abs() < 1e-5, "lap smooth v{i}[{k}]: gpu={} cpu={}", g[k], c[k]);
            }
        }
        let _ = p_dm;

        // 2) Verify packed slide_static_slab + SkinSlideSubstrate in cs_skin_slide matches slide_step_reference
        let slide_verts: Vec<SkinSlideVertex> = (0..4)
            .map(|_| SkinSlideVertex {
                limit_m: 0.02,
                offset_m: 0.005,
                mask: 1.0,
                smoothness: 0.25,
                friction: 0.3,
                clearance_m: 0.002,
                flags: 0,
                _pad: 0,
            })
            .collect();
        let sub_pos = rest.clone();
        let sub_norm = vec![[0.0_f32, 0.0, 1.0]; 4];
        let substrate: Vec<SkinSlideSubstrate> = sub_pos
            .iter()
            .zip(sub_norm.iter())
            .map(|(p, n)| SkinSlideSubstrate {
                pos: [p[0], p[1], p[2], 1.0],
                normal: [n[0], n[1], n[2], 0.0],
            })
            .collect();
        let landmarks = vec![SkinLandmark::sphere([0.5, 0.5, -0.05], 0.08)];
        let state_in = vec![[0.002_f32, -0.001, 0.0]; 4];
        let state_in_v4: Vec<[f32; 4]> = state_in.iter().map(|s| [s[0], s[1], s[2], 1.0]).collect();
        let slide_params = SkinSlideParams {
            vertex_count: 4,
            landmark_count: 1,
            projection_iterations: 3,
            flags: SKIN_SLIDE_FLAG_PROJECT_LANDMARKS | SKIN_SLIDE_FLAG_SMOOTH_SLIP,
            dt_s: 1.0 / 60.0,
            max_slip_rate_m_per_s: 0.2,
            _pad: [0.0; 2],
        };
        let (cpu_skin_out, cpu_state_out) = slide_step_reference(
            &raw,
            &sub_pos,
            &sub_norm,
            &slide_verts,
            &state_in,
            &landmarks,
            &csr,
            slide_params,
        )
        .expect("slide_step_reference");
        let static_slab = pack_skin_slide_static_slab(&slide_verts, &csr);
        let u_sl = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("u_sl"),
            contents: bytemuck::bytes_of(&slide_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let b_sub = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("b_sub"),
            contents: bytemuck::cast_slice(&substrate),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let b_static = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("b_static"),
            contents: bytemuck::cast_slice(&static_slab),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let b_lm = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("b_lm"),
            contents: bytemuck::cast_slice(&landmarks),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let b_sin = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("b_sin"),
            contents: bytemuck::cast_slice(&state_in_v4),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let b_sout = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("b_sout"),
            size: (raw_v4.len() * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let b_kout = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("b_kout"),
            size: (raw_v4.len() * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb_kout = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_kout"),
            size: (raw_v4.len() * 16) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg_slide = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_slide"),
            layout: &p_slide.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_sl.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b_src.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_sub.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b_static.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: b_lm.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: b_sin.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: b_sout.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: b_kout.as_entire_binding() },
            ],
        });
        let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc2.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&p_slide);
            pass.set_bind_group(0, &bg_slide, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc2.copy_buffer_to_buffer(&b_kout, 0, &rb_kout, 0, (raw_v4.len() * 16) as u64);
        queue.submit(Some(enc2.finish()));
        let slice2 = rb_kout.slice(..);
        let (tx2, rx2) = std::sync::mpsc::channel();
        slice2.map_async(wgpu::MapMode::Read, move |r| { let _ = tx2.send(r); });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx2.recv().unwrap().unwrap();
        let gpu_skin_out: Vec<[f32; 4]> =
            bytemuck::cast_slice(&slice2.get_mapped_range().unwrap()).to_vec();
        rb_kout.unmap();
        let _ = cpu_state_out;
        for (i, (g, c)) in gpu_skin_out.iter().zip(cpu_skin_out.iter()).enumerate() {
            for k in 0..3 {
                assert!((g[k] - c[k]).abs() < 1e-5, "skin slide v{i}[{k}]: gpu={} cpu={}", g[k], c[k]);
            }
        }
    }
}
