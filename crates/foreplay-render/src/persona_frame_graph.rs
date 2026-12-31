// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Unified Zero-Copy Persona Frame Graph (`foreplay-render::persona_frame_graph`, `MPL-2.0`).
//!
//! Chains Foreplay's four isolated GPU Persona subsystems into a single orchestrated
//! [`WgpuRenderDevice`] frame graph with persistent [`GpuBufferPool`] buffer/bind-group
//! reuse and zero mid-frame CPU readback stalls:
//!
//! 1. **Step 1 — Crowd / Hero `PgaMotor3D` Compute Pass:**
//!    `cs_crowd_pga_eval_and_inertialize` via [`PersonaCrowdAnimGpuPipeline`].
//! 2. **Step 2 — Degree-4 Chebyshev-KAN Fascia + Eye / Skin-Micro MRT+SSS:**
//!    `cs_kan_fascia_eval` and `cs_kan_fascia_deform` via [`ChebyshevKanFasciaModel`]
//!    (`~38 KB` footprint), validation/uniform sync for [`PERSONA_EYE_WGSL`], and
//!    [`PERSONA_SKIN_MICRO_WGSL`] 3-target MRT (`fs_persona_skin_micro_mrt`:
//!    `diffuse_hdr` + `spec_hdr` + octahedral `depth_optics`) followed by 2-pass
//!    bilateral octahedral separable SSS (`fs_persona_sss_separable` H→V) when
//!    [`PersonaFrameGraphConfig::enable_bilateral_mrt_sss`] is enabled (retaining
//!    single-target `fs_persona_skin_micro` fallback when disabled).
//! 3. **Step 3 — Strand Hair FTL-XPBD + Marschner / `vkhr` LOD:**
//!    `cs_persona_hair_ftl_xpbd` and `cs_persona_hair_marschner_trace` via
//!    [`PersonaHairGpuPipeline`] (`HeroLod0` strands through `CrowdLod2` `vkhr` voxel LOD).
//! 4. **Step 4 — Final Offscreen RGBA8 Composite:**
//!    [`WgpuRenderDevice::render_persona_offscreen_rgba`], returning tightly-packed RGBA8
//!    pixels alongside [`PersonaFrameGraphTelemetry`].

#![forbid(unsafe_code)]

use bevy_math::{Mat4, Vec3};
use foreplay_core::persona_anim_rig::{FourierHermiteGait448, PgaMotor3D};
use foreplay_persona::{
    HairCurveXpbdAttrs, HairStrand, HairVolumeVoxelGrid, PersonaLodTier, PhysiologicalSkinState,
    SkinOpticsVertex, SkinWgslUniforms,
};
use serde::{Deserialize, Serialize};

use crate::gpu_scratch::{
    ComputeBinding, GpuAllocMetrics, GpuBufferPool, bgl_buffer, create_compute_bgl,
    encode_compute_pass,
};
use crate::lumen_vsm_hair_volumes::MarschnerHairParams;
use crate::persona_crowd_anim_gpu::{
    CROWD_PGA_WORKGROUP_SIZE, CrowdAnimDispatchUniforms, CrowdNpcStateGpu,
    PersonaCrowdAnimGpuPipeline,
};
use crate::persona_gpu::{PersonaGpuFrameDispatch, PersonaSkinFrameUniforms};
use crate::persona_hair_gpu::{
    HairCurveCwbvh8Upload, HairCurveSegGpu, HairXpbdGpuUpload, HairXpbdSimUniformsGpu,
    MarschnerHairUniformsGpu, PersonaHairGpuPipeline,
};
use crate::persona_skin_eye_gpu::{
    ChebyshevKanFasciaModel, KAN_FASCIA_INPUT_DIM, PERSONA_KAN_FASCIA_WGSL,
    PERSONA_SKIN_MICRO_WGSL, PersonaEyeGpuPass, PersonaEyeUniforms, PersonaFasciaVertexInGpu,
    PersonaFasciaVertexOutGpu, PersonaSkinMicroUniforms,
};
use crate::sexos_gpu::Cwbvh8Node;
use crate::{PerspectiveCamera3D, WgpuRenderDevice};

// Persistent GpuBufferPool keys ensuring zero steady-state allocations.
const KEY_CROWD_UNIFORMS: &str = "pfg_crowd_uniforms";
const KEY_CROWD_GAIT: &str = "pfg_crowd_gait";
const KEY_CROWD_NPCS: &str = "pfg_crowd_npcs";
const KEY_CROWD_PREV_JOINTS: &str = "pfg_crowd_prev_joints";
const KEY_CROWD_OUT_JOINTS: &str = "pfg_crowd_out_joints";
const KEY_CROWD_BG: &str = "pfg_crowd_bg";

const KEY_KAN_UNIFORMS: &str = "pfg_kan_uniforms";
const KEY_KAN_WEIGHTS: &str = "pfg_kan_weights";
const KEY_KAN_JOINTS: &str = "pfg_kan_joints";
const KEY_KAN_MODES: &str = "pfg_kan_modes";
const KEY_KAN_VERTS_IN: &str = "pfg_kan_verts_in";
const KEY_KAN_VERTS_OUT: &str = "pfg_kan_verts_out";
const KEY_KAN_BG: &str = "pfg_kan_bg";

const KEY_EYE_UNIFORMS: &str = "pfg_eye_uniforms";
const KEY_EYE_BG: &str = "pfg_eye_bg";

const KEY_SKIN_FRAME_UNIFORMS: &str = "pfg_skin_frame_uniforms";
const KEY_SKIN_FRAME_UNIFORMS_V: &str = "pfg_skin_frame_uniforms_v";
const KEY_SKIN_UNIFORMS: &str = "pfg_skin_uniforms";
const KEY_SKIN_MICRO_UNIFORMS: &str = "pfg_skin_micro_uniforms";
const KEY_SKIN_OPTICS: &str = "pfg_skin_optics";
const KEY_GARMENT_CONTACT: &str = "pfg_garment_contact";
const KEY_SKIN_MICRO_BG: &str = "pfg_skin_micro_bg";
const KEY_SKIN_MICRO_BG_V: &str = "pfg_skin_micro_bg_v";
const KEY_SKIN_MRT_DIFFUSE: &str = "pfg_skin_mrt_diffuse";
const KEY_SKIN_MRT_SPEC: &str = "pfg_skin_mrt_spec";
const KEY_SKIN_MRT_DEPTH_OPTICS: &str = "pfg_skin_mrt_depth_optics";
const KEY_SKIN_MRT_DEPTH: &str = "pfg_skin_mrt_depth";
const KEY_SKIN_SSS_HORIZ: &str = "pfg_skin_sss_horiz";
const KEY_SKIN_SSS_FINAL: &str = "pfg_skin_sss_final";
const KEY_SKIN_SSS_BG_H: &str = "pfg_skin_sss_bg_h";
const KEY_SKIN_SSS_BG_V: &str = "pfg_skin_sss_bg_v";
const KEY_SKIN_MICRO_PROXY_VB: &str = "pfg_skin_micro_proxy_vb";

const KEY_HAIR_XPBD_UNIFORMS: &str = "pfg_hair_xpbd_uniforms";
const KEY_HAIR_PARTICLES: &str = "pfg_hair_particles";
const KEY_HAIR_META: &str = "pfg_hair_meta";
const KEY_HAIR_VOXELS: &str = "pfg_hair_voxels";
const KEY_HAIR_SCALP: &str = "pfg_hair_scalp";
const KEY_HAIR_XPBD_BG: &str = "pfg_hair_xpbd_bg";

const KEY_HAIR_MARSCHNER_UNIFORMS: &str = "pfg_hair_marschner_uniforms";
const KEY_HAIR_SEGMENTS: &str = "pfg_hair_segments";
const KEY_HAIR_CWBVH_NODES: &str = "pfg_hair_cwbvh_nodes";
const KEY_HAIR_VKHR_VOXELS: &str = "pfg_hair_vkhr_voxels";
const KEY_HAIR_TRACE_OUT: &str = "pfg_hair_trace_out";
const KEY_HAIR_SCENE_BG: &str = "pfg_hair_scene_bg";
const KEY_HAIR_OUT_BG: &str = "pfg_hair_out_bg";

const DEFAULT_FASCIA_VERTEX_COUNT: usize = 64;
const KAN_WORKGROUP_SIZE: u32 = 64;
const HAIR_XPBD_WORKGROUP_SIZE: u32 = 64;
const HAIR_TRACE_MAX_DIM: u32 = 32;

const KAN_BINDINGS_LAYOUT: [ComputeBinding; 6] = [
    ComputeBinding::Uniform,
    ComputeBinding::StorageRo,
    ComputeBinding::StorageRo,
    ComputeBinding::StorageRw,
    ComputeBinding::StorageRo,
    ComputeBinding::StorageRw,
];

const SKIN_MICRO_PROXY_GRID: usize = 4;

/// 48-byte vertex matching `SkinMicroVertexIn` in `PERSONA_SKIN_MICRO_WGSL`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct SkinMicroProxyVertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    tangent: [f32; 4],
}

/// Configuration controlling resolution, LOD tier, and enabled stages for [`PersonaFrameGraphPipeline`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PersonaFrameGraphConfig {
    /// Output offscreen composite width in pixels (`>= 1`).
    pub width: u32,
    /// Output offscreen composite height in pixels (`>= 1`).
    pub height: u32,
    /// Character LOD tier controlling hair strand count and `vkhr` voxel fallback.
    pub lod: PersonaLodTier,
    /// Whether to run Step 2's degree-4 Chebyshev-KAN muscle/fascia compute passes.
    pub enable_kan_fascia: bool,
    /// Whether to run Step 3's FTL-XPBD hair physics and Marschner / `vkhr` trace passes.
    pub enable_hair_xpbd: bool,
    /// Whether to validate and synchronize [`PERSONA_EYE_WGSL`] corneal refraction uniforms.
    pub enable_eye_refraction: bool,
    /// Whether to run Step 2c's 3-target MRT skin-micro pass (`fs_persona_skin_micro_mrt`)
    /// followed by 2-pass bilateral octahedral separable SSS (`fs_persona_sss_separable`).
    /// Defaults to `true` for [`PersonaLodTier::HeroLod0`]; when `false`, retains the
    /// single-target `fs_persona_skin_micro` fallback path.
    pub enable_bilateral_mrt_sss: bool,
}

impl PersonaFrameGraphConfig {
    /// Returns the default configuration for `lod`, enabling bilateral MRT+SSS on
    /// [`PersonaLodTier::HeroLod0`].
    #[must_use]
    pub const fn for_lod(lod: PersonaLodTier) -> Self {
        Self {
            width: 256,
            height: 256,
            lod,
            enable_kan_fascia: true,
            enable_hair_xpbd: true,
            enable_eye_refraction: true,
            enable_bilateral_mrt_sss: matches!(lod, PersonaLodTier::HeroLod0),
        }
    }
}

impl Default for PersonaFrameGraphConfig {
    fn default() -> Self {
        Self::for_lod(PersonaLodTier::HeroLod0)
    }
}

/// Per-frame execution telemetry returned by [`PersonaFrameGraphPipeline::execute_unified_frame`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PersonaFrameGraphTelemetry {
    /// Number of crowd/hero NPCs evaluated by `cs_crowd_pga_eval_and_inertialize`.
    pub crowd_npc_count: u32,
    /// Byte footprint of the active [`ChebyshevKanFasciaModel`] weight buffer (`~38 KB`).
    pub kan_fascia_footprint_bytes: usize,
    /// Compact per-vertex skin optics payload size in bytes (`2` B/vertex for [`SkinOpticsVertex`]).
    pub skin_bytes_per_vertex: usize,
    /// Number of hair strands simulated in Step 3 (`0` when disabled or `ImpostorLod3`).
    pub hair_strands_simulated: u32,
    /// Number of GPU compute/render passes executed during this frame.
    pub passes_executed: u32,
    /// Cumulative GPU buffer reuse count reported by the persistent [`GpuBufferPool`].
    pub total_gpu_buffers_reused: u32,
}

/// Unified GPU pipeline orchestrating crowd `PgaMotor3D` animation, Chebyshev-KAN
/// muscle/fascia deformation, corneal eye + Voronoi skin-micro uniform sync, FTL-XPBD
/// strand hair + Marschner / `vkhr` tracing, and final offscreen RGBA8 compositing.
#[derive(Debug)]
pub struct PersonaFrameGraphPipeline {
    config: PersonaFrameGraphConfig,
    crowd_pipeline: Option<PersonaCrowdAnimGpuPipeline>,
    kan_model: ChebyshevKanFasciaModel,
    kan_bgl: Option<wgpu::BindGroupLayout>,
    kan_eval_pipeline: Option<wgpu::ComputePipeline>,
    kan_deform_pipeline: Option<wgpu::ComputePipeline>,
    eye_pass: Option<PersonaEyeGpuPass>,
    skin_micro_module: Option<wgpu::ShaderModule>,
    skin_micro_bgl: Option<wgpu::BindGroupLayout>,
    skin_micro_render_pipeline: Option<wgpu::RenderPipeline>,
    skin_sss_g1_bgl: Option<wgpu::BindGroupLayout>,
    skin_sss_sampler: Option<wgpu::Sampler>,
    skin_micro_mrt_pipeline: Option<wgpu::RenderPipeline>,
    skin_sss_horiz_pipeline: Option<wgpu::RenderPipeline>,
    skin_sss_vert_pipeline: Option<wgpu::RenderPipeline>,
    skin_micro_proxy_vertex_count: u32,
    mrt_textures_ready: bool,
    hair_pipeline: Option<PersonaHairGpuPipeline>,
    fascia_vertices_seed: Vec<PersonaFasciaVertexInGpu>,
    hair_xpbd_seed: HairXpbdGpuUpload,
    hair_voxel_grid: HairVolumeVoxelGrid,
    hair_cwbvh8: HairCurveCwbvh8Upload,
    hair_particles_seeded: bool,
    hair_assets_uploaded: bool,
    physiological_skin: Option<PhysiologicalSkinState>,
    oxygen_saturation: f32,
    last_skin_uniforms: SkinWgslUniforms,
    buffer_pool: GpuBufferPool,
    frame_index: u64,
}

impl PersonaFrameGraphPipeline {
    /// Compiles and validates all Persona GPU pipelines on `device` and warms up
    /// static persistent buffers in [`GpuBufferPool`] (falling back gracefully when
    /// `device.device()` is `None`).
    pub fn new(device: &WgpuRenderDevice, config: PersonaFrameGraphConfig) -> Result<Self, String> {
        if config.width == 0 || config.height == 0 {
            return Err(format!(
                "invalid PersonaFrameGraphConfig dimensions: {}x{}",
                config.width, config.height
            ));
        }

        let kan_model = ChebyshevKanFasciaModel::new_anatomical_default();
        let fascia_vertices_seed = build_default_fascia_vertices(DEFAULT_FASCIA_VERTEX_COUNT);
        let (hair_xpbd_seed, hair_voxel_grid, hair_cwbvh8) = build_hero_hair_assets(config.lod);
        let skin_micro_proxy_verts = build_default_skin_micro_patch();
        let skin_micro_proxy_vertex_count = skin_micro_proxy_verts.len() as u32;
        let mut buffer_pool = GpuBufferPool::new();

        let (
            crowd_pipeline,
            kan_bgl,
            kan_eval_pipeline,
            kan_deform_pipeline,
            eye_pass,
            skin_micro_module,
            skin_micro_bgl,
            skin_micro_render_pipeline,
            skin_sss_g1_bgl,
            skin_sss_sampler,
            skin_micro_mrt_pipeline,
            skin_sss_horiz_pipeline,
            skin_sss_vert_pipeline,
            hair_pipeline,
        ) = if let (Some(wgpu_device), Some(wgpu_queue)) = (device.device(), device.queue()) {
            let crowd = PersonaCrowdAnimGpuPipeline::new(wgpu_device, wgpu_queue)?;
            let hair = PersonaHairGpuPipeline::new(wgpu_device, wgpu::TextureFormat::Rgba16Float)?;

            let scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);

            // Step 2a: Shared BindGroupLayout + compute pipelines for Chebyshev-KAN fascia.
            let kan_bgl =
                create_compute_bgl(wgpu_device, "pfg_kan_fascia_bgl", &KAN_BINDINGS_LAYOUT);
            let kan_module = wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("pfg_kan_fascia_wgsl"),
                source: wgpu::ShaderSource::Wgsl(PERSONA_KAN_FASCIA_WGSL.into()),
            });
            let kan_layout = wgpu_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("pfg_kan_fascia_layout"),
                bind_group_layouts: &[Some(&kan_bgl)],
                immediate_size: 0,
            });
            let kan_eval = wgpu_device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("pfg_cs_kan_fascia_eval"),
                layout: Some(&kan_layout),
                module: &kan_module,
                entry_point: Some("cs_kan_fascia_eval"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            let kan_deform =
                wgpu_device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("pfg_cs_kan_fascia_deform"),
                    layout: Some(&kan_layout),
                    module: &kan_module,
                    entry_point: Some("cs_kan_fascia_deform"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });

            // Step 2b: Validated corneal refraction eye render pass (Rgba16Float + Depth32Float).
            let vertex_attrs = wgpu::vertex_attr_array![
                0 => Float32x3,
                1 => Float32x3,
                2 => Float32x2,
                3 => Float32x4
            ];
            let eye_pass = PersonaEyeGpuPass::new(wgpu_device, wgpu_queue)?;

            // Step 2c: Validated Voronoi sweat + garment contact skin-micro render pipeline.
            let skin_micro_module =
                wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("pfg_persona_skin_micro_wgsl"),
                    source: wgpu::ShaderSource::Wgsl(PERSONA_SKIN_MICRO_WGSL.into()),
                });
            let skin_micro_bgl =
                wgpu_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("pfg_persona_skin_micro_bgl"),
                    entries: &[
                        bgl_buffer(
                            0,
                            wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                            wgpu::BufferBindingType::Uniform,
                        ),
                        bgl_buffer(
                            1,
                            wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                            wgpu::BufferBindingType::Uniform,
                        ),
                        bgl_buffer(
                            2,
                            wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                            wgpu::BufferBindingType::Uniform,
                        ),
                        bgl_buffer(
                            3,
                            wgpu::ShaderStages::VERTEX,
                            wgpu::BufferBindingType::Storage { read_only: true },
                        ),
                        bgl_buffer(
                            4,
                            wgpu::ShaderStages::VERTEX,
                            wgpu::BufferBindingType::Storage { read_only: true },
                        ),
                    ],
                });
            let skin_micro_layout =
                wgpu_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("pfg_persona_skin_micro_layout"),
                    bind_group_layouts: &[Some(&skin_micro_bgl)],
                    immediate_size: 0,
                });
            let skin_micro_pipe =
                wgpu_device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("pfg_persona_skin_micro_pipeline"),
                    layout: Some(&skin_micro_layout),
                    vertex: wgpu::VertexState {
                        module: &skin_micro_module,
                        entry_point: Some("vs_persona_skin_micro"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[Some(wgpu::VertexBufferLayout {
                            array_stride: 48,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &vertex_attrs,
                        })],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &skin_micro_module,
                        entry_point: Some("fs_persona_skin_micro"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::TextureFormat::Rgba16Float.into())],
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                });

            // Step 2c-MRT: 3-target skin-micro MRT (diffuse_hdr, spec_hdr, octahedral depth_optics)
            // + @group(1) bindings 0..=3 matching PERSONA_SKIN_MICRO_WGSL / persona_gpu.rs.
            let skin_sss_g1_bgl =
                wgpu_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("pfg_persona_skin_sss_g1_bgl"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                    ],
                });
            let skin_sss_sampler = wgpu_device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("pfg_persona_sss_clamp_sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Nearest,
                ..Default::default()
            });
            let skin_micro_mrt_pipe =
                wgpu_device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("pfg_persona_skin_micro_mrt_pipeline"),
                    layout: Some(&skin_micro_layout),
                    vertex: wgpu::VertexState {
                        module: &skin_micro_module,
                        entry_point: Some("vs_persona_skin_micro"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[Some(wgpu::VertexBufferLayout {
                            array_stride: 48,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &vertex_attrs,
                        })],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &skin_micro_module,
                        entry_point: Some("fs_persona_skin_micro_mrt"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[
                            Some(wgpu::TextureFormat::Rgba16Float.into()),
                            Some(wgpu::TextureFormat::Rgba16Float.into()),
                            Some(wgpu::TextureFormat::Rgba16Float.into()),
                        ],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                });
            let skin_sss_layout =
                wgpu_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("pfg_persona_skin_sss_layout"),
                    bind_group_layouts: &[Some(&skin_micro_bgl), Some(&skin_sss_g1_bgl)],
                    immediate_size: 0,
                });
            let make_sss_pass_pipe = |label: &str| {
                wgpu_device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&skin_sss_layout),
                    vertex: wgpu::VertexState {
                        module: &skin_micro_module,
                        entry_point: Some("vs_persona_sss_quad"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &skin_micro_module,
                        entry_point: Some("fs_persona_sss_separable"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::TextureFormat::Rgba16Float.into())],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                })
            };
            let skin_sss_horiz_pipe = make_sss_pass_pipe("pfg_persona_sss_horiz_pipeline");
            let skin_sss_vert_pipe = make_sss_pass_pipe("pfg_persona_sss_vert_pipeline");

            // Warm up static persistent GPU buffers so steady-state frames hit reuse immediately.
            warm_static_buffers(
                wgpu_device,
                wgpu_queue,
                &mut buffer_pool,
                &kan_model,
                &fascia_vertices_seed,
                &skin_micro_proxy_verts,
                &hair_xpbd_seed,
                &hair_voxel_grid,
                &hair_cwbvh8,
            );

            if let Some(err) = pollster::block_on(scope.pop()) {
                return Err(format!("persona_frame_graph validation error: {err}"));
            }

            (
                Some(crowd),
                Some(kan_bgl),
                Some(kan_eval),
                Some(kan_deform),
                Some(eye_pass),
                Some(skin_micro_module),
                Some(skin_micro_bgl),
                Some(skin_micro_pipe),
                Some(skin_sss_g1_bgl),
                Some(skin_sss_sampler),
                Some(skin_micro_mrt_pipe),
                Some(skin_sss_horiz_pipe),
                Some(skin_sss_vert_pipe),
                Some(hair),
            )
        } else {
            (
                None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            )
        };

        Ok(Self {
            config,
            crowd_pipeline,
            kan_model,
            kan_bgl,
            kan_eval_pipeline,
            kan_deform_pipeline,
            eye_pass,
            skin_micro_module,
            skin_micro_bgl,
            skin_micro_render_pipeline,
            skin_sss_g1_bgl,
            skin_sss_sampler,
            skin_micro_mrt_pipeline,
            skin_sss_horiz_pipeline,
            skin_sss_vert_pipeline,
            skin_micro_proxy_vertex_count,
            mrt_textures_ready: false,
            hair_pipeline,
            fascia_vertices_seed,
            hair_xpbd_seed,
            hair_voxel_grid,
            hair_cwbvh8,
            hair_particles_seeded: false,
            hair_assets_uploaded: device.device().is_some(),
            physiological_skin: None,
            oxygen_saturation: PhysiologicalSkinState::DEFAULT_OXYGEN_SATURATION,
            last_skin_uniforms: bytemuck::Zeroable::zeroed(),
            buffer_pool,
            frame_index: 0,
        })
    }

    /// Returns the active [`PersonaFrameGraphConfig`].
    #[must_use]
    pub const fn config(&self) -> &PersonaFrameGraphConfig {
        &self.config
    }

    /// Updates the frame-graph configuration, rebuilding hair LOD assets when `lod` changes.
    pub fn set_config(&mut self, config: PersonaFrameGraphConfig) -> Result<(), String> {
        if config.width == 0 || config.height == 0 {
            return Err(format!(
                "invalid PersonaFrameGraphConfig dimensions: {}x{}",
                config.width, config.height
            ));
        }
        if config.width != self.config.width || config.height != self.config.height {
            self.mrt_textures_ready = false;
        }
        if config.lod != self.config.lod {
            let (seed, grid, cwbvh) = build_hero_hair_assets(config.lod);
            self.hair_xpbd_seed = seed;
            self.hair_voxel_grid = grid;
            self.hair_cwbvh8 = cwbvh;
            self.hair_particles_seeded = false;
            self.hair_assets_uploaded = false;
        }
        self.config = config;
        Ok(())
    }

    /// Returns the active degree-4 [`ChebyshevKanFasciaModel`].
    #[must_use]
    pub const fn kan_model(&self) -> &ChebyshevKanFasciaModel {
        &self.kan_model
    }

    /// Returns the validated [`PERSONA_EYE_WGSL`] render pipeline when hardware `wgpu` is active.
    #[must_use]
    pub fn eye_render_pipeline(&self) -> Option<&wgpu::RenderPipeline> {
        self.eye_pass.as_ref().map(PersonaEyeGpuPass::pipeline)
    }

    /// Returns the validated single-target [`PERSONA_SKIN_MICRO_WGSL`] fallback render pipeline.
    #[must_use]
    pub const fn skin_micro_render_pipeline(&self) -> Option<&wgpu::RenderPipeline> {
        self.skin_micro_render_pipeline.as_ref()
    }

    /// Returns the validated 3-target MRT `fs_persona_skin_micro_mrt` render pipeline.
    #[must_use]
    pub const fn skin_micro_mrt_pipeline(&self) -> Option<&wgpu::RenderPipeline> {
        self.skin_micro_mrt_pipeline.as_ref()
    }

    /// Returns the validated horizontal bilateral octahedral `fs_persona_sss_separable` pipeline.
    #[must_use]
    pub const fn skin_sss_horiz_pipeline(&self) -> Option<&wgpu::RenderPipeline> {
        self.skin_sss_horiz_pipeline.as_ref()
    }

    /// Returns the validated vertical bilateral octahedral `fs_persona_sss_separable` pipeline.
    #[must_use]
    pub const fn skin_sss_vert_pipeline(&self) -> Option<&wgpu::RenderPipeline> {
        self.skin_sss_vert_pipeline.as_ref()
    }

    /// Returns the `@group(1)` bind group layout (`0..=3`) consumed by `fs_persona_sss_separable`.
    #[must_use]
    pub const fn skin_sss_bind_group_layout(&self) -> Option<&wgpu::BindGroupLayout> {
        self.skin_sss_g1_bgl.as_ref()
    }

    /// Returns `true` when the 3-target MRT + H/V bilateral SSS pipelines and `@group(1)` layout
    /// are compiled and validated on the active hardware device.
    #[must_use]
    pub const fn has_validated_bilateral_mrt_sss(&self) -> bool {
        self.skin_micro_mrt_pipeline.is_some()
            && self.skin_sss_horiz_pipeline.is_some()
            && self.skin_sss_vert_pipeline.is_some()
            && self.skin_sss_g1_bgl.is_some()
            && self.skin_sss_sampler.is_some()
    }

    /// Returns the cached `(diffuse_hdr, spec_hdr, depth_optics, sss_final)` textures from the
    /// most recent bilateral MRT+SSS dispatch at the current frame dimensions, if executed.
    #[must_use]
    pub fn skin_micro_mrt_target_textures(
        &self,
    ) -> Option<(
        &wgpu::Texture,
        &wgpu::Texture,
        &wgpu::Texture,
        &wgpu::Texture,
    )> {
        if !self.mrt_textures_ready {
            return None;
        }
        Some((
            &self.buffer_pool.texture(KEY_SKIN_MRT_DIFFUSE).texture,
            &self.buffer_pool.texture(KEY_SKIN_MRT_SPEC).texture,
            &self.buffer_pool.texture(KEY_SKIN_MRT_DEPTH_OPTICS).texture,
            &self.buffer_pool.texture(KEY_SKIN_SSS_FINAL).texture,
        ))
    }

    /// Returns cumulative allocation and reuse metrics from the persistent [`GpuBufferPool`].
    #[must_use]
    pub const fn buffer_pool_metrics(&self) -> GpuAllocMetrics {
        self.buffer_pool.metrics()
    }

    /// Sets live [`PhysiologicalSkinState`] and arterial `oxygen_saturation` (`0..=1`,
    /// e.g. `0.98` normoxic or `0.80` hypoxic) propagated into Step 2's skin-micro
    /// uniforms and 8-band spectral `.w` lanes on subsequent frames.
    pub fn set_physiological_skin(&mut self, state: PhysiologicalSkinState, oxygen_saturation: f32) {
        self.physiological_skin = Some(state.clamped());
        self.oxygen_saturation = if oxygen_saturation.is_finite() {
            oxygen_saturation.clamp(0.0, 1.0)
        } else {
            PhysiologicalSkinState::DEFAULT_OXYGEN_SATURATION
        };
    }

    /// Clears any explicit [`PhysiologicalSkinState`] override, returning to
    /// complexion-derived physiology with normoxic `SpO2 = 0.98`.
    pub fn clear_physiological_skin(&mut self) {
        self.physiological_skin = None;
        self.oxygen_saturation = PhysiologicalSkinState::DEFAULT_OXYGEN_SATURATION;
    }

    /// Returns the most recently synchronized 128-byte [`SkinWgslUniforms`] (including
    /// its packed 8-band spectral `.w` lanes).
    #[must_use]
    pub const fn last_skin_uniforms(&self) -> &SkinWgslUniforms {
        &self.last_skin_uniforms
    }

    /// Convenience wrapper setting live physiology + `oxygen_saturation` before running
    /// [`Self::execute_unified_frame`].
    #[allow(clippy::too_many_arguments)]
    pub fn execute_unified_frame_with_physiology(
        &mut self,
        device: &WgpuRenderDevice,
        dispatch: &PersonaGpuFrameDispatch,
        crowd_npcs: &[CrowdNpcStateGpu],
        gait: &FourierHermiteGait448,
        eye_uniforms: &PersonaEyeUniforms,
        physiology: &PhysiologicalSkinState,
        oxygen_saturation: f32,
        dt: f32,
        time_s: f32,
    ) -> Result<(Vec<u8>, PersonaFrameGraphTelemetry), String> {
        self.set_physiological_skin(*physiology, oxygen_saturation);
        self.execute_unified_frame(device, dispatch, crowd_npcs, gait, eye_uniforms, dt, time_s)
    }

    /// Executes one unified Persona frame across all four GPU stages inside a single
    /// command encoder (Steps 1–3 with zero mid-frame CPU readback) followed by the
    /// offscreen RGBA8 composite (Step 4).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_unified_frame(
        &mut self,
        device: &WgpuRenderDevice,
        dispatch: &PersonaGpuFrameDispatch,
        crowd_npcs: &[CrowdNpcStateGpu],
        gait: &FourierHermiteGait448,
        eye_uniforms: &PersonaEyeUniforms,
        dt: f32,
        time_s: f32,
    ) -> Result<(Vec<u8>, PersonaFrameGraphTelemetry), String> {
        let width = self.config.width;
        let height = self.config.height;
        if width == 0 || height == 0 {
            return Err(format!(
                "invalid persona frame graph dimensions: {width}x{height}"
            ));
        }

        let safe_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        let safe_time_s = if time_s.is_finite() { time_s } else { 0.0 };
        let crowd_npc_count = u32::try_from(crowd_npcs.len())
            .map_err(|_| "crowd_npc_count exceeds u32 capacity".to_string())?;
        let kan_footprint_bytes = self.kan_model.footprint_bytes();
        let skin_bytes_per_vertex = std::mem::size_of::<SkinOpticsVertex>();
        let joint_inputs = build_kan_joint_inputs(crowd_npcs, safe_time_s);

        // Propagate real physiological skin state + 8-band spectral optics into the
        // 128-byte SkinWgslUniforms block rather than hardcoded eye-only defaults.
        let mut phys = if let Some(explicit) = self.physiological_skin {
            explicit.clamped()
        } else {
            let flush = dispatch.uniforms.pigment_scatter[1].clamp(0.0, 1.0);
            let sweat = dispatch.uniforms.surface_optics[1].clamp(0.0, 1.0);
            PhysiologicalSkinState {
                heart_rate_bpm: 68.0 + 75.0 * sweat + 25.0 * flush,
                adrenaline: (0.25 * sweat + 0.20 * flush).clamp(0.0, 1.0),
                exertion_sweat: sweat,
                blush_intensity: flush,
                eye_blink_left: eye_uniforms.blink_left,
                eye_blink_right: eye_uniforms.blink_right,
                pupil_dilation: eye_uniforms.pupil_dilation,
                ..Default::default()
            }
            .clamped()
        };
        if self.physiological_skin.is_none() {
            phys.eye_blink_left = eye_uniforms.blink_left.clamp(0.0, 1.0);
            phys.eye_blink_right = eye_uniforms.blink_right.clamp(0.0, 1.0);
            phys.pupil_dilation = eye_uniforms.pupil_dilation.clamp(0.0, 1.0);
        }

        let mut skin_uniforms = dispatch.uniforms;
        if !skin_uniforms.has_spectral_optics() {
            let spectral =
                phys.evaluate_spectral(skin_uniforms.pigment_scatter[0], self.oxygen_saturation);
            skin_uniforms.pack_spectral_evaluation(&spectral);
        }
        self.last_skin_uniforms = skin_uniforms;

        let mut hair_strands_simulated = 0_u32;
        let mut passes_executed = 0_u32;

        if let (Some(wgpu_device), Some(wgpu_queue)) = (device.device(), device.queue()) {
            let scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut encoder = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("persona_frame_graph_unified_encoder"),
            });

            // ----------------------------------------------------------------
            // Step 1: Crowd / Hero PgaMotor3D GPU Compute Pass
            // ----------------------------------------------------------------
            if crowd_npc_count > 0
                && let Some(crowd_pipe) = self.crowd_pipeline.as_ref()
            {
                let joints_per_npc = 1_u32;
                let total_joints = crowd_npcs.len();
                let out_bytes = u64::try_from(
                    total_joints
                        .checked_mul(std::mem::size_of::<PgaMotor3D>())
                        .ok_or_else(|| "crowd joint output byte size overflow".to_string())?,
                )
                .map_err(|_| "crowd joint output byte size exceeds u64".to_string())?;
                let uniforms = CrowdAnimDispatchUniforms {
                    npc_count: crowd_npc_count,
                    joints_per_npc,
                    dt: safe_dt,
                    time_s: safe_time_s,
                };

                self.buffer_pool.write_pod(
                    wgpu_device,
                    wgpu_queue,
                    KEY_CROWD_UNIFORMS,
                    &uniforms,
                    wgpu::BufferUsages::UNIFORM,
                );
                self.buffer_pool.write_slice(
                    wgpu_device,
                    wgpu_queue,
                    KEY_CROWD_GAIT,
                    &gait.coeffs,
                    wgpu::BufferUsages::STORAGE,
                );
                self.buffer_pool.write_slice(
                    wgpu_device,
                    wgpu_queue,
                    KEY_CROWD_NPCS,
                    crowd_npcs,
                    wgpu::BufferUsages::STORAGE,
                );
                self.buffer_pool.ensure_storage(
                    wgpu_device,
                    KEY_CROWD_PREV_JOINTS,
                    out_bytes,
                    wgpu::BufferUsages::COPY_DST,
                );
                self.buffer_pool.ensure_storage(
                    wgpu_device,
                    KEY_CROWD_OUT_JOINTS,
                    out_bytes,
                    wgpu::BufferUsages::COPY_SRC,
                );

                let crowd_bg_keys = [
                    KEY_CROWD_UNIFORMS,
                    KEY_CROWD_GAIT,
                    KEY_CROWD_NPCS,
                    KEY_CROWD_PREV_JOINTS,
                    KEY_CROWD_OUT_JOINTS,
                ];
                let _ = self.buffer_pool.ensure_buffer_bind_group(
                    wgpu_device,
                    KEY_CROWD_BG,
                    &crowd_pipe.bind_group_layout,
                    &crowd_bg_keys,
                );
                let crowd_bg = self.buffer_pool.bind_group(KEY_CROWD_BG);
                let workgroups = crowd_npc_count.div_ceil(CROWD_PGA_WORKGROUP_SIZE);
                encode_compute_pass(
                    &mut encoder,
                    "pfg_step1_cs_crowd_pga_eval_and_inertialize",
                    &crowd_pipe.pipeline,
                    &[crowd_bg],
                    [workgroups, 1, 1],
                );
                passes_executed += 1;
            }

            // ----------------------------------------------------------------
            // Step 2: Chebyshev-KAN Fascia Compute + Eye & Skin-Micro Sync
            // ----------------------------------------------------------------
            if self.config.enable_kan_fascia
                && let (Some(kan_bgl), Some(kan_eval_pipe), Some(kan_deform_pipe)) = (
                    self.kan_bgl.as_ref(),
                    self.kan_eval_pipeline.as_ref(),
                    self.kan_deform_pipeline.as_ref(),
                )
            {
                let vert_count = self.fascia_vertices_seed.len() as u32;
                let kan_uniforms = self.kan_model.uniforms(vert_count);
                let modes_bytes =
                    u64::try_from(self.kan_model.output_dim * std::mem::size_of::<f32>())
                        .map_err(|_| "KAN modes byte size exceeds u64".to_string())?;
                let verts_out_bytes = u64::try_from(
                    self.fascia_vertices_seed.len()
                        * std::mem::size_of::<PersonaFasciaVertexOutGpu>(),
                )
                .map_err(|_| "KAN vertex output byte size exceeds u64".to_string())?;

                self.buffer_pool.write_pod(
                    wgpu_device,
                    wgpu_queue,
                    KEY_KAN_UNIFORMS,
                    &kan_uniforms,
                    wgpu::BufferUsages::UNIFORM,
                );
                self.buffer_pool.ensure_storage(
                    wgpu_device,
                    KEY_KAN_WEIGHTS,
                    self.kan_model.footprint_bytes() as u64,
                    wgpu::BufferUsages::COPY_DST,
                );
                self.buffer_pool.write_slice(
                    wgpu_device,
                    wgpu_queue,
                    KEY_KAN_JOINTS,
                    &joint_inputs,
                    wgpu::BufferUsages::STORAGE,
                );
                self.buffer_pool.ensure_storage(
                    wgpu_device,
                    KEY_KAN_MODES,
                    modes_bytes,
                    wgpu::BufferUsages::COPY_SRC,
                );
                self.buffer_pool.ensure_storage(
                    wgpu_device,
                    KEY_KAN_VERTS_IN,
                    (self.fascia_vertices_seed.len()
                        * std::mem::size_of::<PersonaFasciaVertexInGpu>())
                        as u64,
                    wgpu::BufferUsages::COPY_DST,
                );
                self.buffer_pool.ensure_storage(
                    wgpu_device,
                    KEY_KAN_VERTS_OUT,
                    verts_out_bytes,
                    wgpu::BufferUsages::COPY_SRC,
                );

                let kan_bg_keys = [
                    KEY_KAN_UNIFORMS,
                    KEY_KAN_WEIGHTS,
                    KEY_KAN_JOINTS,
                    KEY_KAN_MODES,
                    KEY_KAN_VERTS_IN,
                    KEY_KAN_VERTS_OUT,
                ];
                let _ = self.buffer_pool.ensure_buffer_bind_group(
                    wgpu_device,
                    KEY_KAN_BG,
                    kan_bgl,
                    &kan_bg_keys,
                );
                let kan_bg = self.buffer_pool.bind_group(KEY_KAN_BG);

                let eval_groups = (self.kan_model.output_dim as u32)
                    .max(1)
                    .div_ceil(KAN_WORKGROUP_SIZE);
                encode_compute_pass(
                    &mut encoder,
                    "pfg_step2_cs_kan_fascia_eval",
                    kan_eval_pipe,
                    &[kan_bg],
                    [eval_groups, 1, 1],
                );
                passes_executed += 1;

                let deform_groups = vert_count.max(1).div_ceil(KAN_WORKGROUP_SIZE);
                encode_compute_pass(
                    &mut encoder,
                    "pfg_step2_cs_kan_fascia_deform",
                    kan_deform_pipe,
                    &[kan_bg],
                    [deform_groups, 1, 1],
                );
                passes_executed += 1;
            }

            // Sync PERSONA_EYE_WGSL uniforms and cached bind group.
            if self.config.enable_eye_refraction
                && let Some(eye_pass) = self.eye_pass.as_ref()
            {
                let mut synced_eye = *eye_uniforms;
                synced_eye.camera_pos_time[3] = safe_time_s;
                self.buffer_pool.write_pod(
                    wgpu_device,
                    wgpu_queue,
                    KEY_EYE_UNIFORMS,
                    &synced_eye,
                    wgpu::BufferUsages::UNIFORM,
                );
                let eye_gen = self
                    .buffer_pool
                    .generation_hash(&[KEY_EYE_UNIFORMS], &[], &[]);
                let _ = self
                    .buffer_pool
                    .ensure_bind_group_with(KEY_EYE_BG, eye_gen, |views| {
                        eye_pass.create_bind_group(wgpu_device, views.buf(KEY_EYE_UNIFORMS), None)
                    });
            }

            // Sync PERSONA_SKIN_MICRO_WGSL uniforms, packed 2B/vertex skin optics, and contact words.
            if let Some(skin_micro_bgl) = self.skin_micro_bgl.as_ref() {
                let mut cam = PerspectiveCamera3D::new(
                    Vec3::new(0.0, 1.55, 0.65),
                    45.0,
                    width as f32 / height as f32,
                );
                cam.near = 0.05;
                cam.far = 10.0;
                cam.look_at(Vec3::new(0.0, 1.55, 0.0), Vec3::Y);
                let sss_strength = (dispatch.lod_budget.sss_taps as f32 / 6.0).clamp(0.0, 1.0);
                let frame_uniforms = PersonaSkinFrameUniforms {
                    view_proj: cam.view_projection_matrix().to_cols_array_2d(),
                    model: Mat4::IDENTITY.to_cols_array_2d(),
                    camera_pos_time: [cam.position.x, cam.position.y, cam.position.z, safe_time_s],
                    light_dir_intensity: [0.4, 0.8, 0.45, 1.35],
                    light_color_sss_scale: [1.0, 0.98, 0.95, sss_strength],
                    inv_viewport_blur_dir: [1.0 / width as f32, 1.0 / height as f32, 1.0, 0.0],
                };
                let micro_uniforms =
                    PersonaSkinMicroUniforms::from_physiological(&phys, safe_time_s);
                let default_word = [0x8080_8080_u32];
                let optics_slice = if dispatch.packed_skin_optics.is_empty() {
                    &default_word[..]
                } else {
                    &dispatch.packed_skin_optics[..]
                };
                let zero_contact = [0_u32];

                self.buffer_pool.write_pod(
                    wgpu_device,
                    wgpu_queue,
                    KEY_SKIN_FRAME_UNIFORMS,
                    &frame_uniforms,
                    wgpu::BufferUsages::UNIFORM,
                );
                self.buffer_pool.write_pod(
                    wgpu_device,
                    wgpu_queue,
                    KEY_SKIN_UNIFORMS,
                    &skin_uniforms,
                    wgpu::BufferUsages::UNIFORM,
                );
                self.buffer_pool.write_pod(
                    wgpu_device,
                    wgpu_queue,
                    KEY_SKIN_MICRO_UNIFORMS,
                    &micro_uniforms,
                    wgpu::BufferUsages::UNIFORM,
                );
                self.buffer_pool.write_slice(
                    wgpu_device,
                    wgpu_queue,
                    KEY_SKIN_OPTICS,
                    optics_slice,
                    wgpu::BufferUsages::STORAGE,
                );
                self.buffer_pool.write_slice(
                    wgpu_device,
                    wgpu_queue,
                    KEY_GARMENT_CONTACT,
                    &zero_contact,
                    wgpu::BufferUsages::STORAGE,
                );
                let _ = self.buffer_pool.ensure_buffer_bind_group(
                    wgpu_device,
                    KEY_SKIN_MICRO_BG,
                    skin_micro_bgl,
                    &[
                        KEY_SKIN_FRAME_UNIFORMS,
                        KEY_SKIN_UNIFORMS,
                        KEY_SKIN_MICRO_UNIFORMS,
                        KEY_SKIN_OPTICS,
                        KEY_GARMENT_CONTACT,
                    ],
                );

                // Step 2c-MRT: 3-target skin-micro MRT -> 2-pass bilateral octahedral SSS (H -> V).
                if self.config.enable_bilateral_mrt_sss
                    && let (
                        Some(mrt_pipe),
                        Some(sss_h_pipe),
                        Some(sss_v_pipe),
                        Some(sss_g1_bgl),
                        Some(sss_sampler),
                    ) = (
                        self.skin_micro_mrt_pipeline.as_ref(),
                        self.skin_sss_horiz_pipeline.as_ref(),
                        self.skin_sss_vert_pipeline.as_ref(),
                        self.skin_sss_g1_bgl.as_ref(),
                        self.skin_sss_sampler.as_ref(),
                    )
                {
                    let mut frame_uniforms_v = frame_uniforms;
                    frame_uniforms_v.inv_viewport_blur_dir =
                        [1.0 / width as f32, 1.0 / height as f32, 0.0, 1.0];
                    self.buffer_pool.write_pod(
                        wgpu_device,
                        wgpu_queue,
                        KEY_SKIN_FRAME_UNIFORMS_V,
                        &frame_uniforms_v,
                        wgpu::BufferUsages::UNIFORM,
                    );
                    let _ = self.buffer_pool.ensure_buffer_bind_group(
                        wgpu_device,
                        KEY_SKIN_MICRO_BG_V,
                        skin_micro_bgl,
                        &[
                            KEY_SKIN_FRAME_UNIFORMS_V,
                            KEY_SKIN_UNIFORMS,
                            KEY_SKIN_MICRO_UNIFORMS,
                            KEY_SKIN_OPTICS,
                            KEY_GARMENT_CONTACT,
                        ],
                    );

                    let mrt_color_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC;
                    for key in [
                        KEY_SKIN_MRT_DIFFUSE,
                        KEY_SKIN_MRT_SPEC,
                        KEY_SKIN_MRT_DEPTH_OPTICS,
                        KEY_SKIN_SSS_HORIZ,
                        KEY_SKIN_SSS_FINAL,
                    ] {
                        let _ = self.buffer_pool.ensure_texture_2d(
                            wgpu_device,
                            key,
                            width,
                            height,
                            wgpu::TextureFormat::Rgba16Float,
                            mrt_color_usage,
                        );
                    }
                    let _ = self.buffer_pool.ensure_texture_2d(
                        wgpu_device,
                        KEY_SKIN_MRT_DEPTH,
                        width,
                        height,
                        wgpu::TextureFormat::Depth32Float,
                        wgpu::TextureUsages::RENDER_ATTACHMENT,
                    );

                    let bg_h_gen = self.buffer_pool.generation_hash(
                        &[],
                        &[
                            KEY_SKIN_MRT_DIFFUSE,
                            KEY_SKIN_MRT_DEPTH_OPTICS,
                            KEY_SKIN_MRT_SPEC,
                        ],
                        &[],
                    );
                    let _ = self.buffer_pool.ensure_bind_group_with(
                        KEY_SKIN_SSS_BG_H,
                        bg_h_gen,
                        |views| {
                            wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("pfg_skin_sss_bg_h"),
                                layout: sss_g1_bgl,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: wgpu::BindingResource::TextureView(
                                            views.tex_view(KEY_SKIN_MRT_DIFFUSE),
                                        ),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: wgpu::BindingResource::TextureView(
                                            views.tex_view(KEY_SKIN_MRT_DEPTH_OPTICS),
                                        ),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 2,
                                        resource: wgpu::BindingResource::Sampler(sss_sampler),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 3,
                                        resource: wgpu::BindingResource::TextureView(
                                            views.tex_view(KEY_SKIN_MRT_SPEC),
                                        ),
                                    },
                                ],
                            })
                        },
                    );
                    let bg_v_gen = self.buffer_pool.generation_hash(
                        &[],
                        &[
                            KEY_SKIN_SSS_HORIZ,
                            KEY_SKIN_MRT_DEPTH_OPTICS,
                            KEY_SKIN_MRT_SPEC,
                        ],
                        &[],
                    );
                    let _ = self.buffer_pool.ensure_bind_group_with(
                        KEY_SKIN_SSS_BG_V,
                        bg_v_gen,
                        |views| {
                            wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("pfg_skin_sss_bg_v"),
                                layout: sss_g1_bgl,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: wgpu::BindingResource::TextureView(
                                            views.tex_view(KEY_SKIN_SSS_HORIZ),
                                        ),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: wgpu::BindingResource::TextureView(
                                            views.tex_view(KEY_SKIN_MRT_DEPTH_OPTICS),
                                        ),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 2,
                                        resource: wgpu::BindingResource::Sampler(sss_sampler),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 3,
                                        resource: wgpu::BindingResource::TextureView(
                                            views.tex_view(KEY_SKIN_MRT_SPEC),
                                        ),
                                    },
                                ],
                            })
                        },
                    );

                    let skin_g0_h = self.buffer_pool.bind_group(KEY_SKIN_MICRO_BG);
                    let skin_g0_v = self.buffer_pool.bind_group(KEY_SKIN_MICRO_BG_V);
                    let sss_g1_h = self.buffer_pool.bind_group(KEY_SKIN_SSS_BG_H);
                    let sss_g1_v = self.buffer_pool.bind_group(KEY_SKIN_SSS_BG_V);
                    let proxy_vb = self.buffer_pool.buffer(KEY_SKIN_MICRO_PROXY_VB);
                    let diffuse_view = &self.buffer_pool.texture(KEY_SKIN_MRT_DIFFUSE).view;
                    let spec_view = &self.buffer_pool.texture(KEY_SKIN_MRT_SPEC).view;
                    let depth_optics_view =
                        &self.buffer_pool.texture(KEY_SKIN_MRT_DEPTH_OPTICS).view;
                    let depth_view = &self.buffer_pool.texture(KEY_SKIN_MRT_DEPTH).view;
                    let sss_horiz_view = &self.buffer_pool.texture(KEY_SKIN_SSS_HORIZ).view;
                    let sss_final_view = &self.buffer_pool.texture(KEY_SKIN_SSS_FINAL).view;

                    {
                        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("pfg_step2c_skin_micro_mrt"),
                            color_attachments: &[
                                Some(wgpu::RenderPassColorAttachment {
                                    view: diffuse_view,
                                    depth_slice: None,
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                                Some(wgpu::RenderPassColorAttachment {
                                    view: spec_view,
                                    depth_slice: None,
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                                Some(wgpu::RenderPassColorAttachment {
                                    view: depth_optics_view,
                                    depth_slice: None,
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                            ],
                            depth_stencil_attachment: Some(
                                wgpu::RenderPassDepthStencilAttachment {
                                    view: depth_view,
                                    depth_ops: Some(wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(1.0),
                                        store: wgpu::StoreOp::Store,
                                    }),
                                    stencil_ops: None,
                                },
                            ),
                            timestamp_writes: None,
                            occlusion_query_set: None,
                            multiview_mask: None,
                        });
                        rpass.set_pipeline(mrt_pipe);
                        rpass.set_bind_group(0, skin_g0_h, &[]);
                        rpass.set_vertex_buffer(0, proxy_vb.slice(..));
                        rpass.draw(0..self.skin_micro_proxy_vertex_count, 0..1);
                    }
                    passes_executed += 1;

                    {
                        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("pfg_step2c_sss_horiz"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: sss_horiz_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                            multiview_mask: None,
                        });
                        rpass.set_pipeline(sss_h_pipe);
                        rpass.set_bind_group(0, skin_g0_h, &[]);
                        rpass.set_bind_group(1, sss_g1_h, &[]);
                        rpass.draw(0..3, 0..1);
                    }
                    passes_executed += 1;

                    {
                        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("pfg_step2c_sss_vert"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: sss_final_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                            multiview_mask: None,
                        });
                        rpass.set_pipeline(sss_v_pipe);
                        rpass.set_bind_group(0, skin_g0_v, &[]);
                        rpass.set_bind_group(1, sss_g1_v, &[]);
                        rpass.draw(0..3, 0..1);
                    }
                    passes_executed += 1;
                    self.mrt_textures_ready = true;
                }
            }

            // ----------------------------------------------------------------
            // Step 3: Hair FTL-XPBD Compute + Marschner / vkhr LOD Trace
            // ----------------------------------------------------------------
            if self.config.enable_hair_xpbd
                && self.hair_xpbd_seed.strand_count > 0
                && let Some(hair_pipe) = self.hair_pipeline.as_ref()
            {
                hair_strands_simulated = self.hair_xpbd_seed.strand_count;
                let wind_x = (safe_time_s * 1.3).sin() * 0.65;
                let xpbd_uniforms = HairXpbdSimUniformsGpu {
                    dt_substep_gravity_damping: [safe_dt, 4.0, -9.81, 0.96],
                    wind_and_stiffness: [wind_x, 0.0, 0.15, 0.35],
                    voxel_bounds_min_pressure: [
                        self.hair_voxel_grid.bounds_min.x,
                        self.hair_voxel_grid.bounds_min.y,
                        self.hair_voxel_grid.bounds_min.z,
                        1.0,
                    ],
                    voxel_bounds_max_hold: [
                        self.hair_voxel_grid.bounds_max.x,
                        self.hair_voxel_grid.bounds_max.y,
                        self.hair_voxel_grid.bounds_max.z,
                        0.85,
                    ],
                    voxel_dims_and_counts: [
                        self.hair_voxel_grid.dims[0],
                        self.hair_voxel_grid.dims[1],
                        self.hair_voxel_grid.dims[2],
                        hair_strands_simulated,
                    ],
                    tie_anchor_pos_stiffness: [0.0, 1.60, -0.11, 0.95],
                    ..Default::default()
                };

                self.buffer_pool.write_pod(
                    wgpu_device,
                    wgpu_queue,
                    KEY_HAIR_XPBD_UNIFORMS,
                    &xpbd_uniforms,
                    wgpu::BufferUsages::UNIFORM,
                );
                let particle_bytes = u64::try_from(
                    self.hair_xpbd_seed.particles.len()
                        * std::mem::size_of::<crate::persona_hair_gpu::HairParticleGpu>(),
                )
                .map_err(|_| "hair particle byte size exceeds u64".to_string())?;
                if !self.hair_particles_seeded {
                    self.buffer_pool.write_slice(
                        wgpu_device,
                        wgpu_queue,
                        KEY_HAIR_PARTICLES,
                        &self.hair_xpbd_seed.particles,
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    );
                    self.hair_particles_seeded = true;
                } else {
                    self.buffer_pool.ensure_storage(
                        wgpu_device,
                        KEY_HAIR_PARTICLES,
                        particle_bytes,
                        wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    );
                }
                if !self.hair_assets_uploaded {
                    self.buffer_pool.write_slice(
                        wgpu_device,
                        wgpu_queue,
                        KEY_HAIR_META,
                        &self.hair_xpbd_seed.strand_meta,
                        wgpu::BufferUsages::STORAGE,
                    );
                    self.buffer_pool.write_slice(
                        wgpu_device,
                        wgpu_queue,
                        KEY_HAIR_VOXELS,
                        &self.hair_xpbd_seed.voxel_pressure,
                        wgpu::BufferUsages::STORAGE,
                    );
                    self.buffer_pool.write_slice(
                        wgpu_device,
                        wgpu_queue,
                        KEY_HAIR_SCALP,
                        &self.hair_xpbd_seed.scalp_rest_positions,
                        wgpu::BufferUsages::STORAGE,
                    );
                } else {
                    self.buffer_pool.ensure_storage(
                        wgpu_device,
                        KEY_HAIR_META,
                        (self.hair_xpbd_seed.strand_meta.len()
                            * std::mem::size_of::<crate::persona_hair_gpu::HairStrandMetaGpu>())
                            as u64,
                        wgpu::BufferUsages::COPY_DST,
                    );
                    self.buffer_pool.ensure_storage(
                        wgpu_device,
                        KEY_HAIR_VOXELS,
                        (self.hair_xpbd_seed.voxel_pressure.len()
                            * std::mem::size_of::<crate::persona_hair_gpu::HairVoxelPressureGpu>())
                            as u64,
                        wgpu::BufferUsages::COPY_DST,
                    );
                    self.buffer_pool.ensure_storage(
                        wgpu_device,
                        KEY_HAIR_SCALP,
                        (self.hair_xpbd_seed.scalp_rest_positions.len()
                            * std::mem::size_of::<[f32; 4]>()) as u64,
                        wgpu::BufferUsages::COPY_DST,
                    );
                }

                let _ = self.buffer_pool.ensure_buffer_bind_group(
                    wgpu_device,
                    KEY_HAIR_XPBD_BG,
                    &hair_pipe.xpbd_bind_group_layout,
                    &[
                        KEY_HAIR_XPBD_UNIFORMS,
                        KEY_HAIR_PARTICLES,
                        KEY_HAIR_META,
                        KEY_HAIR_VOXELS,
                        KEY_HAIR_SCALP,
                    ],
                );
                let xpbd_bg = self.buffer_pool.bind_group(KEY_HAIR_XPBD_BG);
                let xpbd_groups = hair_strands_simulated
                    .max(1)
                    .div_ceil(HAIR_XPBD_WORKGROUP_SIZE);
                encode_compute_pass(
                    &mut encoder,
                    "pfg_step3_cs_persona_hair_ftl_xpbd",
                    &hair_pipe.xpbd_pipeline,
                    &[xpbd_bg],
                    [xpbd_groups, 1, 1],
                );
                passes_executed += 1;

                // Marschner dual-scattering + CWBVH8 / vkhr voxel LOD trace pass.
                let trace_w = width.clamp(1, HAIR_TRACE_MAX_DIM);
                let trace_h = height.clamp(1, HAIR_TRACE_MAX_DIM);
                let cam_pos = Vec3::new(0.0, 1.62, 0.35);
                let mut cam =
                    PerspectiveCamera3D::new(cam_pos, 45.0, trace_w as f32 / trace_h as f32);
                cam.near = 0.05;
                cam.far = 20.0;
                cam.look_at(Vec3::new(0.0, 1.60, -0.08), Vec3::Y);

                let mut marschner_uniforms = MarschnerHairUniformsGpu::from_params(
                    &MarschnerHairParams::blonde_hipster_preset(),
                    cam.view_projection_matrix(),
                    cam_pos,
                    Vec3::new(0.3, 0.8, 0.5),
                    &self.hair_voxel_grid,
                    trace_w,
                    trace_h,
                    self.hair_cwbvh8.segments.len() as u32,
                    self.hair_cwbvh8.nodes.len() as u32,
                );
                marschner_uniforms.camera_pos_lod_dist[3] =
                    lod_hair_switch_distance(self.config.lod);

                let trace_out_bytes = u64::try_from(
                    (trace_w as usize) * (trace_h as usize) * std::mem::size_of::<[f32; 4]>(),
                )
                .map_err(|_| "hair trace output byte size exceeds u64".to_string())?;

                self.buffer_pool.write_pod(
                    wgpu_device,
                    wgpu_queue,
                    KEY_HAIR_MARSCHNER_UNIFORMS,
                    &marschner_uniforms,
                    wgpu::BufferUsages::UNIFORM,
                );
                if !self.hair_assets_uploaded {
                    let default_seg = [HairCurveSegGpu::default()];
                    let seg_slice = if self.hair_cwbvh8.segments.is_empty() {
                        &default_seg[..]
                    } else {
                        &self.hair_cwbvh8.segments[..]
                    };
                    self.buffer_pool.write_slice(
                        wgpu_device,
                        wgpu_queue,
                        KEY_HAIR_SEGMENTS,
                        seg_slice,
                        wgpu::BufferUsages::STORAGE,
                    );
                    let default_node = [Cwbvh8Node::default()];
                    let node_slice = if self.hair_cwbvh8.nodes.is_empty() {
                        &default_node[..]
                    } else {
                        &self.hair_cwbvh8.nodes[..]
                    };
                    self.buffer_pool.write_slice(
                        wgpu_device,
                        wgpu_queue,
                        KEY_HAIR_CWBVH_NODES,
                        node_slice,
                        wgpu::BufferUsages::STORAGE,
                    );
                    let default_vkhr = [0_u32];
                    let vkhr_slice = if self.hair_voxel_grid.vkhr_quantized.is_empty() {
                        &default_vkhr[..]
                    } else {
                        &self.hair_voxel_grid.vkhr_quantized[..]
                    };
                    self.buffer_pool.write_slice(
                        wgpu_device,
                        wgpu_queue,
                        KEY_HAIR_VKHR_VOXELS,
                        vkhr_slice,
                        wgpu::BufferUsages::STORAGE,
                    );
                    self.hair_assets_uploaded = true;
                } else {
                    self.buffer_pool.ensure_storage(
                        wgpu_device,
                        KEY_HAIR_SEGMENTS,
                        (self.hair_cwbvh8.segments.len().max(1)
                            * std::mem::size_of::<HairCurveSegGpu>())
                            as u64,
                        wgpu::BufferUsages::COPY_DST,
                    );
                    self.buffer_pool.ensure_storage(
                        wgpu_device,
                        KEY_HAIR_CWBVH_NODES,
                        (self.hair_cwbvh8.nodes.len().max(1) * std::mem::size_of::<Cwbvh8Node>())
                            as u64,
                        wgpu::BufferUsages::COPY_DST,
                    );
                    self.buffer_pool.ensure_storage(
                        wgpu_device,
                        KEY_HAIR_VKHR_VOXELS,
                        (self.hair_voxel_grid.vkhr_quantized.len().max(1)
                            * std::mem::size_of::<u32>()) as u64,
                        wgpu::BufferUsages::COPY_DST,
                    );
                }
                self.buffer_pool.ensure_storage(
                    wgpu_device,
                    KEY_HAIR_TRACE_OUT,
                    trace_out_bytes,
                    wgpu::BufferUsages::COPY_SRC,
                );

                let _ = self.buffer_pool.ensure_buffer_bind_group(
                    wgpu_device,
                    KEY_HAIR_SCENE_BG,
                    &hair_pipe.marschner_scene_bind_group_layout,
                    &[
                        KEY_HAIR_MARSCHNER_UNIFORMS,
                        KEY_HAIR_SEGMENTS,
                        KEY_HAIR_CWBVH_NODES,
                        KEY_HAIR_VKHR_VOXELS,
                    ],
                );
                let _ = self.buffer_pool.ensure_buffer_bind_group(
                    wgpu_device,
                    KEY_HAIR_OUT_BG,
                    &hair_pipe.marschner_output_bind_group_layout,
                    &[KEY_HAIR_TRACE_OUT],
                );
                let hair_scene_bg = self.buffer_pool.bind_group(KEY_HAIR_SCENE_BG);
                let hair_out_bg = self.buffer_pool.bind_group(KEY_HAIR_OUT_BG);
                encode_compute_pass(
                    &mut encoder,
                    "pfg_step3_cs_persona_hair_marschner_trace",
                    &hair_pipe.marschner_trace_pipeline,
                    &[hair_scene_bg, hair_out_bg],
                    [trace_w.div_ceil(8), trace_h.div_ceil(8), 1],
                );
                passes_executed += 1;
            }

            // Single submission for Steps 1–3 with zero mid-frame readbacks.
            wgpu_queue.submit(Some(encoder.finish()));

            if let Some(err) = pollster::block_on(scope.pop()) {
                return Err(format!("persona_frame_graph dispatch error: {err}"));
            }
        } else if self.config.enable_kan_fascia {
            let _modes = self.kan_model.evaluate_modes_cpu(&joint_inputs);
            passes_executed += 1;
        }

        // --------------------------------------------------------------------
        // Step 4: Final Offscreen RGBA8 Composite
        // --------------------------------------------------------------------
        let mut effective_dispatch = dispatch.clone();
        effective_dispatch.uniforms = skin_uniforms;
        let rgba = device.render_persona_offscreen_rgba(&effective_dispatch, width, height)?;
        passes_executed += 1;

        self.frame_index = self.frame_index.saturating_add(1);
        let pool_metrics = self.buffer_pool.metrics();
        let total_gpu_buffers_reused =
            u32::try_from(pool_metrics.buffer_reuses).unwrap_or(u32::MAX);

        Ok((
            rgba,
            PersonaFrameGraphTelemetry {
                crowd_npc_count,
                kan_fascia_footprint_bytes: kan_footprint_bytes,
                skin_bytes_per_vertex,
                hair_strands_simulated,
                passes_executed,
                total_gpu_buffers_reused,
            },
        ))
    }

    /// Reads the validated shader module references held for pipeline diagnostics.
    #[must_use]
    pub const fn has_validated_skin_eye_modules(&self) -> bool {
        self.eye_pass.is_some() && self.skin_micro_module.is_some()
    }
}

const fn lod_hair_switch_distance(lod: PersonaLodTier) -> f32 {
    match lod {
        PersonaLodTier::HeroLod0 => 3.5,
        PersonaLodTier::NearLod1 => 1.5,
        PersonaLodTier::CrowdLod2 => 0.05,
        PersonaLodTier::ImpostorLod3 => 0.0,
    }
}

const fn lod_hero_strand_count(lod: PersonaLodTier) -> usize {
    match lod {
        PersonaLodTier::HeroLod0 => 16,
        PersonaLodTier::NearLod1 => 8,
        PersonaLodTier::CrowdLod2 => 4,
        PersonaLodTier::ImpostorLod3 => 0,
    }
}

fn build_hero_hair_assets(
    lod: PersonaLodTier,
) -> (
    HairXpbdGpuUpload,
    HairVolumeVoxelGrid,
    HairCurveCwbvh8Upload,
) {
    let strand_count = lod_hero_strand_count(lod);
    if strand_count == 0 {
        let grid =
            HairVolumeVoxelGrid::new(Vec3::splat(-0.3), Vec3::splat(0.3), [2, 2, 2], 0.25, 8.0);
        return (
            HairXpbdGpuUpload::default(),
            grid,
            HairCurveCwbvh8Upload::default(),
        );
    }

    let mut strands = Vec::with_capacity(strand_count);
    let mut attrs = Vec::with_capacity(strand_count);
    let center_bias = (strand_count as f32 - 1.0) * 0.5;
    for i in 0..strand_count {
        let x = (i as f32 - center_bias) * 0.012;
        strands.push(HairStrand {
            root_pos: Vec3::new(x, 1.72, 0.0),
            root_normal: Vec3::Y,
            control_points: vec![
                Vec3::new(x * 0.65, 1.70, -0.04),
                Vec3::new(x * 0.35, 1.66, -0.08),
                Vec3::new(x * 0.20, 1.60, -0.11),
                Vec3::new(x * 0.50, 1.50, -0.12),
                Vec3::new(x * 0.80, 1.38, -0.13),
            ],
            widths: vec![0.004; 6],
            tint: Vec3::new(0.82, 0.64, 0.32),
        });
        attrs.push(HairCurveXpbdAttrs::ponytail(1, 0.55, 0.90));
    }

    let grid = HairVolumeVoxelGrid::from_strands(&strands, [8, 8, 8], 0.08, 0.02, 8.0);
    let xpbd_seed = PersonaHairGpuPipeline::pack_xpbd_upload(&strands, &attrs, &grid);
    let cwbvh8 = PersonaHairGpuPipeline::build_cwbvh8_curve_buffer(&strands);
    (xpbd_seed, grid, cwbvh8)
}

fn build_default_fascia_vertices(count: usize) -> Vec<PersonaFasciaVertexInGpu> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let zone = (i % 12) as u32;
        let next_zone = ((i + 1) % 12) as u32;
        let angle = (i as f32 / count.max(1) as f32) * std::f32::consts::TAU;
        out.push(PersonaFasciaVertexInGpu {
            position: [
                0.12 * angle.cos(),
                1.25 + 0.008 * i as f32,
                0.12 * angle.sin(),
                1.0,
            ],
            normal: [angle.cos(), 0.0, angle.sin(), 0.0],
            tangent: [-angle.sin(), 0.0, angle.cos(), 1.0],
            muscle_indices: [zone, next_zone, 0, 0],
            muscle_weights: [0.7, 0.3, 0.0, 0.0],
            fascia_props: [1.0, 0.5, 1.0, 1.0],
        });
    }
    out
}

fn build_kan_joint_inputs(
    crowd_npcs: &[CrowdNpcStateGpu],
    time_s: f32,
) -> [f32; KAN_FASCIA_INPUT_DIM] {
    let speed = crowd_npcs.first().map_or(0.5, |n| n.speed_norm);
    let phase = crowd_npcs.first().map_or(0.0, |n| n.phase);
    let mut out = [0.0_f32; KAN_FASCIA_INPUT_DIM];
    for (i, slot) in out.iter_mut().enumerate() {
        let freq = 1.0 + (i % 5) as f32 * 0.35;
        *slot =
            (time_s * freq + phase + i as f32 * 0.27).sin() * (0.25 + 0.75 * speed.clamp(0.0, 1.0));
    }
    out
}

fn build_default_skin_micro_patch() -> Vec<SkinMicroProxyVertex> {
    let n = SKIN_MICRO_PROXY_GRID;
    let half_span = 0.16_f32;
    let center_y = 1.55_f32;
    let dome_height = 0.045_f32;
    let inv_r2 = 1.0 / (2.0 * half_span * half_span);

    let vertex_at = |ix: usize, iy: usize| -> SkinMicroProxyVertex {
        let u = ix as f32 / n as f32;
        let v = iy as f32 / n as f32;
        let x = (u - 0.5) * 2.0 * half_span;
        let y_rel = (v - 0.5) * 2.0 * half_span;
        let z = dome_height * (1.0 - (x * x + y_rel * y_rel) * inv_r2);
        let dz_dx = -2.0 * dome_height * x * inv_r2;
        let dz_dy = -2.0 * dome_height * y_rel * inv_r2;
        let normal = Vec3::new(-dz_dx, -dz_dy, 1.0).normalize();
        let tangent = Vec3::new(1.0, 0.0, dz_dx).normalize();
        SkinMicroProxyVertex {
            position: [x, center_y + y_rel, z],
            normal: [normal.x, normal.y, normal.z],
            uv: [u, v],
            tangent: [tangent.x, tangent.y, tangent.z, 1.0],
        }
    };

    let mut out = Vec::with_capacity(n * n * 6);
    for iy in 0..n {
        for ix in 0..n {
            let v00 = vertex_at(ix, iy);
            let v10 = vertex_at(ix + 1, iy);
            let v11 = vertex_at(ix + 1, iy + 1);
            let v01 = vertex_at(ix, iy + 1);
            out.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn warm_static_buffers(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pool: &mut GpuBufferPool,
    kan_model: &ChebyshevKanFasciaModel,
    fascia_verts: &[PersonaFasciaVertexInGpu],
    skin_micro_proxy_verts: &[SkinMicroProxyVertex],
    hair_seed: &HairXpbdGpuUpload,
    hair_grid: &HairVolumeVoxelGrid,
    hair_cwbvh: &HairCurveCwbvh8Upload,
) {
    pool.write_slice(
        device,
        queue,
        KEY_SKIN_MICRO_PROXY_VB,
        skin_micro_proxy_verts,
        wgpu::BufferUsages::VERTEX,
    );
    pool.write_slice(
        device,
        queue,
        KEY_KAN_WEIGHTS,
        &kan_model.packed_weights,
        wgpu::BufferUsages::STORAGE,
    );
    pool.write_slice(
        device,
        queue,
        KEY_KAN_VERTS_IN,
        fascia_verts,
        wgpu::BufferUsages::STORAGE,
    );
    pool.ensure_storage(
        device,
        KEY_KAN_VERTS_OUT,
        (fascia_verts.len() * std::mem::size_of::<PersonaFasciaVertexOutGpu>()) as u64,
        wgpu::BufferUsages::COPY_SRC,
    );
    pool.ensure_storage(
        device,
        KEY_KAN_MODES,
        (kan_model.output_dim * std::mem::size_of::<f32>()) as u64,
        wgpu::BufferUsages::COPY_SRC,
    );

    if !hair_seed.strand_meta.is_empty() {
        pool.write_slice(
            device,
            queue,
            KEY_HAIR_META,
            &hair_seed.strand_meta,
            wgpu::BufferUsages::STORAGE,
        );
    }
    if !hair_seed.voxel_pressure.is_empty() {
        pool.write_slice(
            device,
            queue,
            KEY_HAIR_VOXELS,
            &hair_seed.voxel_pressure,
            wgpu::BufferUsages::STORAGE,
        );
    }
    if !hair_seed.scalp_rest_positions.is_empty() {
        pool.write_slice(
            device,
            queue,
            KEY_HAIR_SCALP,
            &hair_seed.scalp_rest_positions,
            wgpu::BufferUsages::STORAGE,
        );
    }

    let default_seg = [HairCurveSegGpu::default()];
    let seg_slice = if hair_cwbvh.segments.is_empty() {
        &default_seg[..]
    } else {
        &hair_cwbvh.segments[..]
    };
    pool.write_slice(
        device,
        queue,
        KEY_HAIR_SEGMENTS,
        seg_slice,
        wgpu::BufferUsages::STORAGE,
    );

    let default_node = [Cwbvh8Node::default()];
    let node_slice = if hair_cwbvh.nodes.is_empty() {
        &default_node[..]
    } else {
        &hair_cwbvh.nodes[..]
    };
    pool.write_slice(
        device,
        queue,
        KEY_HAIR_CWBVH_NODES,
        node_slice,
        wgpu::BufferUsages::STORAGE,
    );

    let default_vkhr = [0_u32];
    let vkhr_slice = if hair_grid.vkhr_quantized.is_empty() {
        &default_vkhr[..]
    } else {
        &hair_grid.vkhr_quantized[..]
    };
    pool.write_slice(
        device,
        queue,
        KEY_HAIR_VKHR_VOXELS,
        vkhr_slice,
        wgpu::BufferUsages::STORAGE,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Quat;
    use foreplay_persona::{SkinComplexionParams, pack_skin_optics_vertices};

    fn sample_crowd(count: usize) -> Vec<CrowdNpcStateGpu> {
        (0..count)
            .map(|i| {
                let x = (i as f32 - count as f32 * 0.5) * 1.25;
                CrowdNpcStateGpu {
                    phase: i as f32 * 0.37,
                    speed_norm: 0.45 + 0.5 * ((i % 4) as f32 / 3.0),
                    blend_alpha: 0.85,
                    lod_tier: (i % 4) as u32,
                    root_motor: PgaMotor3D::from_pos_quat(
                        Vec3::new(x, 0.0, -(i as f32) * 0.5),
                        Quat::from_rotation_y(i as f32 * 0.15),
                    ),
                }
            })
            .collect()
    }

    fn sample_dispatch(tier: PersonaLodTier) -> PersonaGpuFrameDispatch {
        let radii = vec![0.65_f32; 64];
        let thicknesses = vec![0.40_f32; 64];
        let skin_verts = pack_skin_optics_vertices(&radii, &thicknesses);
        PersonaGpuFrameDispatch::from_persona(
            &SkinComplexionParams::default(),
            tier,
            &skin_verts,
            &[],
        )
    }

    #[test]
    fn unified_persona_frame_graph_executes_end_to_end_and_reuses_buffers() {
        let render_device = WgpuRenderDevice::new_or_fallback();
        if cfg!(target_os = "macos") {
            assert!(
                render_device.device().is_some(),
                "macOS Metal hardware device must be available for PersonaFrameGraph tests"
            );
        }

        let config = PersonaFrameGraphConfig {
            width: 64,
            height: 64,
            lod: PersonaLodTier::HeroLod0,
            enable_kan_fascia: true,
            enable_hair_xpbd: true,
            enable_eye_refraction: true,
            enable_bilateral_mrt_sss: true,
        };
        let mut graph = PersonaFrameGraphPipeline::new(&render_device, config)
            .expect("PersonaFrameGraphPipeline initialization must succeed");

        if render_device.device().is_some() {
            assert!(graph.has_validated_skin_eye_modules());
            assert!(graph.eye_render_pipeline().is_some());
            assert!(graph.skin_micro_render_pipeline().is_some());
        }

        let dispatch = sample_dispatch(PersonaLodTier::HeroLod0);
        let crowd = sample_crowd(32);
        let gait = FourierHermiteGait448::default_humanoid();
        let eye_uniforms = PersonaEyeUniforms::default();

        // Frame 1: executes all 4 unified stages end-to-end.
        let (rgba1, tel1) = graph
            .execute_unified_frame(
                &render_device,
                &dispatch,
                &crowd,
                &gait,
                &eye_uniforms,
                1.0 / 60.0,
                0.25,
            )
            .expect("unified persona frame 1 must succeed");

        assert_eq!(rgba1.len(), 64 * 64 * 4);
        assert!(
            rgba1.iter().any(|&b| b != 0),
            "unified frame RGBA8 output must contain non-zero pixels"
        );
        let first_px = &rgba1[0..4];
        assert!(
            rgba1.chunks_exact(4).any(|px| px != first_px),
            "unified frame RGBA8 output must contain shaded persona geometry pixels"
        );
        assert_eq!(tel1.crowd_npc_count, 32);
        assert!((36_000..=42_000).contains(&tel1.kan_fascia_footprint_bytes));
        assert_eq!(tel1.skin_bytes_per_vertex, 2);

        if render_device.device().is_some() {
            assert_eq!(tel1.hair_strands_simulated, 16);
            assert!(
                tel1.passes_executed >= 4,
                "expected passes_executed >= 4, got {}",
                tel1.passes_executed
            );
        }

        // Frame 2: steady-state reuse must allocate zero new buffers and strictly increase reuse count.
        let before_f2 = graph.buffer_pool_metrics();
        let (rgba2, tel2) = graph
            .execute_unified_frame(
                &render_device,
                &dispatch,
                &crowd,
                &gait,
                &eye_uniforms,
                1.0 / 60.0,
                0.50,
            )
            .expect("unified persona frame 2 must succeed");

        assert_eq!(rgba2.len(), 64 * 64 * 4);
        assert!(rgba2.iter().any(|&b| b != 0));
        assert!(tel2.passes_executed >= 4 || render_device.device().is_none());

        if render_device.device().is_some() {
            let delta_f2 = graph.buffer_pool_metrics().delta_since(before_f2);
            assert_eq!(
                delta_f2.buffers_created, 0,
                "steady-state frame 2 must not allocate new GPU buffers"
            );
            assert_eq!(
                delta_f2.bind_groups_created, 0,
                "steady-state frame 2 must reuse cached bind groups"
            );
            assert!(
                tel2.total_gpu_buffers_reused > tel1.total_gpu_buffers_reused,
                "expected buffer reuse counter to grow ({} -> {})",
                tel1.total_gpu_buffers_reused,
                tel2.total_gpu_buffers_reused
            );
        }
    }

    #[test]
    fn unified_persona_frame_graph_respects_lod_switches_and_rejects_zero_dims() {
        let render_device = WgpuRenderDevice::new_or_fallback();
        let bad_cfg = PersonaFrameGraphConfig {
            width: 0,
            height: 64,
            ..Default::default()
        };
        assert!(PersonaFrameGraphPipeline::new(&render_device, bad_cfg).is_err());

        let mut graph = PersonaFrameGraphPipeline::new(
            &render_device,
            PersonaFrameGraphConfig {
                width: 48,
                height: 48,
                lod: PersonaLodTier::CrowdLod2,
                enable_kan_fascia: true,
                enable_hair_xpbd: true,
                enable_eye_refraction: false,
                enable_bilateral_mrt_sss: false,
            },
        )
        .expect("CrowdLod2 graph init must succeed");

        let dispatch = sample_dispatch(PersonaLodTier::CrowdLod2);
        let crowd = sample_crowd(8);
        let gait = FourierHermiteGait448::default_humanoid();
        let eye_uniforms = PersonaEyeUniforms::default();

        let (rgba_crowd, tel_crowd) = graph
            .execute_unified_frame(
                &render_device,
                &dispatch,
                &crowd,
                &gait,
                &eye_uniforms,
                1.0 / 60.0,
                1.0,
            )
            .expect("CrowdLod2 unified frame must succeed");
        assert_eq!(rgba_crowd.len(), 48 * 48 * 4);
        if render_device.device().is_some() {
            assert_eq!(tel_crowd.hair_strands_simulated, 4);
            assert!(tel_crowd.passes_executed >= 4);
        }

        // Switching to ImpostorLod3 skips strand hair simulation while still compositing RGBA8.
        graph
            .set_config(PersonaFrameGraphConfig {
                lod: PersonaLodTier::ImpostorLod3,
                ..*graph.config()
            })
            .expect("ImpostorLod3 config switch must succeed");
        let (rgba_imp, tel_imp) = graph
            .execute_unified_frame(
                &render_device,
                &sample_dispatch(PersonaLodTier::ImpostorLod3),
                &crowd,
                &gait,
                &eye_uniforms,
                1.0 / 60.0,
                1.1,
            )
            .expect("ImpostorLod3 unified frame must succeed");
        assert_eq!(rgba_imp.len(), 48 * 48 * 4);
        assert_eq!(tel_imp.hair_strands_simulated, 0);
        if render_device.device().is_some() {
            assert!(tel_imp.passes_executed >= 4);
        }
    }

    #[test]
    fn unified_persona_frame_graph_propagates_and_preserves_live_spectral_skin_lanes() {
        let render_device = WgpuRenderDevice::new_or_fallback();
        let mut graph = PersonaFrameGraphPipeline::new(
            &render_device,
            PersonaFrameGraphConfig {
                width: 48,
                height: 48,
                lod: PersonaLodTier::HeroLod0,
                enable_kan_fascia: true,
                enable_hair_xpbd: false,
                enable_eye_refraction: true,
                enable_bilateral_mrt_sss: true,
            },
        )
        .expect("PersonaFrameGraphPipeline init must succeed");

        let crowd = sample_crowd(4);
        let gait = FourierHermiteGait448::default_humanoid();
        let eye_uniforms = PersonaEyeUniforms::default();
        let base_dispatch = sample_dispatch(PersonaLodTier::HeroLod0);

        // 1. Default normoxic execution auto-populates non-zero spectral lanes from complexion/physiology.
        let (rgba_norm, _) = graph
            .execute_unified_frame(
                &render_device,
                &base_dispatch,
                &crowd,
                &gait,
                &eye_uniforms,
                1.0 / 60.0,
                0.25,
            )
            .expect("normoxic frame must succeed");
        assert_eq!(rgba_norm.len(), 48 * 48 * 4);
        let norm_u = *graph.last_skin_uniforms();
        assert!(norm_u.has_spectral_optics());
        let norm_mfp = norm_u.spectral_burley_mfp_mm();
        assert!(norm_mfp[0] > norm_mfp[1] && norm_mfp[1] >= norm_mfp[2] && norm_mfp[2] > 0.0);
        assert!(norm_u.spectral_roughness() > 0.0);

        // 2. Explicit hypoxic + exerted physiology shifts cyanosis up and roughness down.
        let hypoxic_exerted = PhysiologicalSkinState {
            heart_rate_bpm: 162.0,
            adrenaline: 0.65,
            exertion_sweat: 0.85,
            blush_intensity: 0.60,
            oral_jaw_open: 0.35,
            eye_blink_left: 0.1,
            eye_blink_right: 0.1,
            pupil_dilation: 0.7,
        };
        let (rgba_hypox, _) = graph
            .execute_unified_frame_with_physiology(
                &render_device,
                &base_dispatch,
                &crowd,
                &gait,
                &eye_uniforms,
                &hypoxic_exerted,
                0.80,
                1.0 / 60.0,
                0.50,
            )
            .expect("hypoxic frame must succeed");
        assert_eq!(rgba_hypox.len(), 48 * 48 * 4);
        let hypox_u = *graph.last_skin_uniforms();
        assert!(hypox_u.has_spectral_optics());
        assert!(
            hypox_u.spectral_cyanosis() > norm_u.spectral_cyanosis() + 0.25,
            "hypoxic cyanosis ({}) must exceed normoxic ({})",
            hypox_u.spectral_cyanosis(),
            norm_u.spectral_cyanosis()
        );
        assert!(
            hypox_u.spectral_roughness() < norm_u.spectral_roughness() - 0.15,
            "exerted sweat must lower spectral roughness ({} < {})",
            hypox_u.spectral_roughness(),
            norm_u.spectral_roughness()
        );

        // 3. Pre-packed spectral lanes on dispatch.uniforms are preserved verbatim.
        let custom_spectral = hypoxic_exerted.evaluate_spectral(0.45, 0.78);
        let prepacked_dispatch = base_dispatch.with_spectral_evaluation(&custom_spectral);
        graph.clear_physiological_skin();
        let _ = graph
            .execute_unified_frame(
                &render_device,
                &prepacked_dispatch,
                &crowd,
                &gait,
                &eye_uniforms,
                1.0 / 60.0,
                0.75,
            )
            .expect("prepacked spectral frame must succeed");
        let preserved = *graph.last_skin_uniforms();
        assert_eq!(
            preserved.spectral_burley_mfp_mm(),
            custom_spectral.subsurface_radii_mm
        );
        assert!(
            (preserved.spectral_cyanosis() - custom_spectral.cyanosis_index).abs() < 1e-6
        );
        assert!(
            (preserved.spectral_erythema() - custom_spectral.erythema_index).abs() < 1e-6
        );
        assert!(
            (preserved.spectral_roughness() - custom_spectral.specular_roughness).abs() < 1e-6
        );
    }

    #[test]
    fn bilateral_mrt_sss_config_defaults_and_live_metal_dispatch_validate() {
        assert!(PersonaFrameGraphConfig::default().enable_bilateral_mrt_sss);
        assert!(PersonaFrameGraphConfig::for_lod(PersonaLodTier::HeroLod0).enable_bilateral_mrt_sss);
        assert!(!PersonaFrameGraphConfig::for_lod(PersonaLodTier::NearLod1).enable_bilateral_mrt_sss);
        assert!(!PersonaFrameGraphConfig::for_lod(PersonaLodTier::CrowdLod2).enable_bilateral_mrt_sss);
        assert!(
            !PersonaFrameGraphConfig::for_lod(PersonaLodTier::ImpostorLod3).enable_bilateral_mrt_sss
        );

        let render_device = WgpuRenderDevice::new_or_fallback();
        if cfg!(target_os = "macos") {
            assert!(
                render_device.device().is_some(),
                "macOS Metal hardware device must be available for bilateral MRT+SSS tests"
            );
        }

        let cfg = PersonaFrameGraphConfig {
            width: 64,
            height: 64,
            ..PersonaFrameGraphConfig::for_lod(PersonaLodTier::HeroLod0)
        };
        let mut graph = PersonaFrameGraphPipeline::new(&render_device, cfg)
            .expect("bilateral MRT+SSS frame graph initialization must succeed");

        let Some(wgpu_device) = render_device.device() else {
            return;
        };
        let wgpu_queue = render_device
            .queue()
            .expect("queue must exist alongside device");

        assert!(graph.has_validated_bilateral_mrt_sss());
        assert!(graph.skin_micro_render_pipeline().is_some());
        assert!(graph.skin_micro_mrt_pipeline().is_some());
        assert!(graph.skin_sss_horiz_pipeline().is_some());
        assert!(graph.skin_sss_vert_pipeline().is_some());
        assert!(graph.skin_sss_bind_group_layout().is_some());

        let crowd = sample_crowd(4);
        let gait = FourierHermiteGait448::default_humanoid();
        let eye_uniforms = PersonaEyeUniforms::default();
        let dispatch = sample_dispatch(PersonaLodTier::HeroLod0);

        let scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
        let (rgba, tel_on) = graph
            .execute_unified_frame(
                &render_device,
                &dispatch,
                &crowd,
                &gait,
                &eye_uniforms,
                1.0 / 60.0,
                0.25,
            )
            .expect("bilateral MRT+SSS frame 1 must succeed");
        assert_eq!(rgba.len(), 64 * 64 * 4);
        assert!(
            tel_on.passes_executed >= 9,
            "expected >= 9 passes with MRT+SSS enabled (crowd + 2 KAN + MRT + SSS H/V + 2 hair + composite), got {}",
            tel_on.passes_executed
        );

        let (diffuse_tex, spec_tex, depth_optics_tex, sss_final_tex) = graph
            .skin_micro_mrt_target_textures()
            .expect("MRT and SSS target textures must be populated");

        let read_rgba16f = |tex: &wgpu::Texture, label: &str| -> Vec<[f32; 4]> {
            let w = 64_u32;
            let h = 64_u32;
            let bpr = w * 8; // 512 B/row (256-aligned)
            let size = u64::from(bpr * h);
            let readback = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(label),
            });
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bpr),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            wgpu_queue.submit(Some(enc.finish()));
            let slice = readback.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = wgpu_device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()
                .expect("map_async callback dropped")
                .expect("map_async read failed");
            let data = slice
                .get_mapped_range()
                .expect("mapped readback buffer range must succeed");
            let pixels = data
                .chunks_exact(8)
                .map(|px| {
                    [
                        crate::gpu_scratch::f16_bits_to_f32(u16::from_le_bytes([px[0], px[1]])),
                        crate::gpu_scratch::f16_bits_to_f32(u16::from_le_bytes([px[2], px[3]])),
                        crate::gpu_scratch::f16_bits_to_f32(u16::from_le_bytes([px[4], px[5]])),
                        crate::gpu_scratch::f16_bits_to_f32(u16::from_le_bytes([px[6], px[7]])),
                    ]
                })
                .collect();
            drop(data);
            readback.unmap();
            pixels
        };

        let diffuse_px = read_rgba16f(diffuse_tex, "pfg_test_read_diffuse");
        let spec_px = read_rgba16f(spec_tex, "pfg_test_read_spec");
        let optics_px = read_rgba16f(depth_optics_tex, "pfg_test_read_optics");
        let sss_px = read_rgba16f(sss_final_tex, "pfg_test_read_sss_final");
        let validation_err = pollster::block_on(scope.pop());
        assert!(
            validation_err.is_none(),
            "bilateral MRT+SSS GPU dispatch produced wgpu validation error: {validation_err:?}"
        );

        let mut hit_count = 0usize;
        let mut diffuse_sum = 0.0_f32;
        let mut spec_max = 0.0_f32;
        let mut sss_sum = 0.0_f32;
        for i in 0..optics_px.len() {
            let opt = optics_px[i];
            let diff = diffuse_px[i];
            let sp = spec_px[i];
            let fin = sss_px[i];
            for ch in [opt, diff, sp, fin].into_iter().flatten() {
                assert!(ch.is_finite(), "non-finite MRT/SSS pixel channel: {ch}");
            }
            if opt[1] > 0.001 && opt[0] > 0.0001 {
                hit_count += 1;
                assert!(
                    (0.55..=0.75).contains(&opt[0]),
                    "depth_optics linear_view_dist_m out of patch range: {}",
                    opt[0]
                );
                assert!(
                    (-1.01..=1.01).contains(&opt[2]) && (-1.01..=1.01).contains(&opt[3]),
                    "depth_optics signed octahedral normal out of [-1, 1]^2: [{}, {}]",
                    opt[2],
                    opt[3]
                );
                // PERSONA_SKIN_MICRO_WGSL packs signed [-1, 1]^2; gpu_scratch::octahedral_decode takes [0, 1]^2.
                let decoded_n =
                    crate::gpu_scratch::octahedral_decode([opt[2] * 0.5 + 0.5, opt[3] * 0.5 + 0.5]);
                assert!(
                    decoded_n.z > 0.80,
                    "octahedral normal must face camera (+Z), got {decoded_n:?}"
                );
                diffuse_sum += diff[0] + diff[1] + diff[2];
                spec_max = spec_max.max(sp[0].max(sp[1]).max(sp[2]));
                sss_sum += fin[0] + fin[1] + fin[2];
            }
        }
        assert!(
            hit_count > 500,
            "expected substantial skin patch coverage in 64x64 MRT, got {hit_count} pixels"
        );
        assert!(diffuse_sum > 0.1, "diffuse_hdr must be non-zero on skin patch");
        assert!(spec_max > 1e-4, "spec_hdr must be non-zero on skin patch");
        assert!(
            sss_sum > diffuse_sum * 0.5,
            "sss_final must preserve diffused+spec radiance ({sss_sum} vs diffuse {diffuse_sum})"
        );

        // Steady-state frame 2 must reuse every MRT/SSS texture, buffer, and bind group.
        let before_f2 = graph.buffer_pool_metrics();
        let (_, tel_f2) = graph
            .execute_unified_frame(
                &render_device,
                &dispatch,
                &crowd,
                &gait,
                &eye_uniforms,
                1.0 / 60.0,
                0.35,
            )
            .expect("bilateral MRT+SSS frame 2 must succeed");
        assert_eq!(tel_f2.passes_executed, tel_on.passes_executed);
        let delta_f2 = graph.buffer_pool_metrics().delta_since(before_f2);
        assert_eq!(delta_f2.buffers_created, 0, "frame 2 must allocate 0 buffers");
        assert_eq!(
            delta_f2.textures_created, 0,
            "frame 2 must allocate 0 MRT/SSS textures"
        );
        assert_eq!(
            delta_f2.bind_groups_created, 0,
            "frame 2 must reuse all cached bind groups"
        );
        assert!(
            delta_f2.texture_reuses >= 6,
            "expected >= 6 MRT/SSS texture reuses on frame 2, got {}",
            delta_f2.texture_reuses
        );

        // Fallback toggle (`enable_bilateral_mrt_sss: false`) skips the 3 MRT+SSS passes cleanly.
        graph
            .set_config(PersonaFrameGraphConfig {
                enable_bilateral_mrt_sss: false,
                ..*graph.config()
            })
            .expect("disabling bilateral MRT+SSS must succeed");
        let (rgba_fallback, tel_off) = graph
            .execute_unified_frame(
                &render_device,
                &dispatch,
                &crowd,
                &gait,
                &eye_uniforms,
                1.0 / 60.0,
                0.45,
            )
            .expect("fallback frame without bilateral MRT+SSS must succeed");
        assert_eq!(rgba_fallback.len(), 64 * 64 * 4);
        assert_eq!(
            tel_on.passes_executed - tel_off.passes_executed,
            3,
            "disabling bilateral MRT+SSS must skip exactly 3 passes (MRT + SSS H + SSS V)"
        );
        assert!(graph.skin_micro_render_pipeline().is_some());
    }
}
