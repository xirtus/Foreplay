// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Physiological Skin Micro-Optics, Corneal Refraction Eye, and Degree-4
//! Chebyshev-KAN Muscle/Fascia GPU Shaders for `foreplay-render` (`MPL-2.0`).
//!
//! Provides three hardware `wgpu` 30 WGSL shader modules, their 16-byte
//! aligned CPU-to-GPU uniform/storage layouts, and a reusable HDR eye pass:
//! 1. [`PERSONA_EYE_WGSL`], [`PersonaEyeUniforms`], & [`PersonaEyeGpuPass`]:
//!    Production ray-sphere corneal refraction (`ior = 1.376`) onto a recessed
//!    iris plane (`iris_depth_mm`), procedural radial-fiber iris + collarette +
//!    limbal ring + dynamic `pupil_dilation`, optional refracted `t_eye_albedo`
//!    (`Eyes_Color.png`) blending, sharp studio key-light corneal catchlight,
//!    soft sclera SSS wrap, upper-eyelid cast shadow & socket AO gradient, and
//!    wet `ior = 1.333` tear-line meniscus driven by `blink_left` / `blink_right`.
//! 2. [`PERSONA_SKIN_MICRO_WGSL`] & [`PersonaSkinMicroUniforms`]: Extends
//!    Separable SSS with 3×3 Voronoi sweat micro-droplet normal perturbation,
//!    `u32`-packed tight-garment strain/wetness contact indentation & blush,
//!    and `oral_jaw_open`-driven oral-cavity AO darkening.
//! 3. [`PERSONA_KAN_FASCIA_WGSL`] & [`ChebyshevKanFasciaModel`]: `@compute
//!    @workgroup_size(64)` degree-4 Chebyshev-KAN Clenshaw recurrence (`T_0..T_4`)
//!    for muscle/fat sliding and fascia bulge (`~38 KB` footprint vs `MLDeformer`
//!    `180 MB`).

#![forbid(unsafe_code)]

use bytemuck::{Pod, Zeroable};
use foreplay_persona::PhysiologicalSkinState;
use serde::{Deserialize, Serialize};

/// Anatomical anterior corneal stroma refractive index (`1.376`).
pub const CORNEA_IOR: f32 = 1.376;

/// Aqueous tear-film meniscus refractive index (`1.333`).
pub const TEAR_FILM_IOR: f32 = 1.333;

/// Polynomial degree of each Chebyshev-KAN fascia edge (`T_0..T_4`).
pub const KAN_FASCIA_CHEBYSHEV_DEGREE: usize = 4;

/// Number of Chebyshev coefficients per degree-4 edge (`T_0, T_1, T_2, T_3, T_4`).
pub const KAN_FASCIA_CHEBYSHEV_TERMS: usize = KAN_FASCIA_CHEBYSHEV_DEGREE + 1;

/// Default driver input dimensionality for the muscle/fascia Chebyshev-KAN.
pub const KAN_FASCIA_INPUT_DIM: usize = 24;

/// Default hidden Kolmogorov-Arnold synergy node count (`<= 64` workgroup limit).
pub const KAN_FASCIA_HIDDEN_DIM: usize = 32;

/// Default output fascia mode dimensionality (`12` zones × `[bulge, slide_u, slide_v]`).
pub const KAN_FASCIA_OUTPUT_DIM: usize = 36;

/// Total scalar parameter count for the default `24 -> 32 -> 36` degree-4 Chebyshev-KAN.
pub const KAN_FASCIA_WEIGHT_SCALARS: usize = (KAN_FASCIA_INPUT_DIM * KAN_FASCIA_HIDDEN_DIM
    + KAN_FASCIA_HIDDEN_DIM * KAN_FASCIA_OUTPUT_DIM)
    * KAN_FASCIA_CHEBYSHEV_TERMS
    + KAN_FASCIA_HIDDEN_DIM
    + KAN_FASCIA_OUTPUT_DIM;

/// Exact byte footprint of the default degree-4 Chebyshev-KAN muscle/fascia model (`38,672 B` ≈ `37.8 KB`).
pub const KAN_FASCIA_WEIGHT_BYTES: usize = KAN_FASCIA_WEIGHT_SCALARS * std::mem::size_of::<f32>();

/// Reference `MLDeformer` memory footprint (`180 MB`) for compression ratio comparison.
pub const ML_DEFORMER_BASELINE_BYTES: usize = 180 * 1024 * 1024;

#[inline]
fn sanitize_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn identity_mat4() -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// 16-byte aligned WGSL uniform block (`464` bytes) for [`PERSONA_EYE_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct PersonaEyeUniforms {
    /// Combined view-projection matrix.
    pub view_proj: [[f32; 4]; 4],
    /// Eye local-to-world model matrix.
    pub model: [[f32; 4]; 4],
    /// `[camera_x, camera_y, camera_z, time_seconds]`.
    pub camera_pos_time: [f32; 4],
    /// `[light_dir_x, light_dir_y, light_dir_z, light_intensity]`.
    pub light_dir_intensity: [f32; 4],
    /// `[light_r, light_g, light_b, ambient_lift]`.
    pub light_color_ambient: [f32; 4],
    /// Normalized pupil dilation in `[0.0, 1.0]`.
    pub pupil_dilation: f32,
    /// Anterior corneal refractive index (default `1.376`).
    pub cornea_ior: f32,
    /// Tear-film meniscus refractive index (default `1.333`).
    pub tear_ior: f32,
    /// Outer iris limbus darkening intensity in `[0.0, 1.0]`.
    pub limbus_darkening: f32,
    /// Left eyelid blink closure in `[0.0, 1.0]`.
    pub blink_left: f32,
    /// Right eyelid blink closure in `[0.0, 1.0]`.
    pub blink_right: f32,
    /// Anterior corneal radius of curvature in millimeters (anatomical default `7.8`).
    pub cornea_radius_mm: f32,
    /// Anterior chamber depth from corneal apex to iris plane in millimeters (default `3.1`).
    pub iris_depth_mm: f32,
    /// Linear RGB iris stroma base tint.
    pub iris_color_rgb: [f32; 3],
    /// Radial stromal fiber contrast in `[0.0, 1.0]`.
    pub iris_fiber_contrast: f32,
    /// Linear RGB sclera tint.
    pub sclera_tint_rgb: [f32; 3],
    /// Tear-line meniscus band height in normalized eyeball units.
    pub tear_meniscus_height: f32,
    /// Eye-local eyelid opening calibration: `[upper_y, lower_y, upper_arch,
    /// lower_arch_ratio]` in eyeball-radius units. The legacy heuristic is
    /// `[0.62, -0.54, 0.24, 0.65]`.
    /// When a head's measured eye aperture is tighter (for example a 0.30 / -0.47
    /// almond opening), setting these makes the existing upper-lid cast shadow,
    /// orbital AO and corner darkening land on the visible eyeball instead of
    /// above the mesh opening.
    pub eyelid_shape: [f32; 4],
    /// Procedural iris/specular shaping: `[rim_darkening, collarette_strength,
    /// cornea_specular_gain, socket_ao]`. Legacy defaults are `[0.0, 0.44, 1.0, 0]`
    /// (flat iris, fixed collarette mix, unchanged corneal specular, no extra
    /// socket AO).
    pub iris_shape: [f32; 4],
    /// Column-major world→key-light shadow view-projection (mesh-shader
    /// `light_view_proj`). Ignored while `shadow_strength.x == 0`.
    pub shadow_view_proj: [[f32; 4]; 4],
    /// `[inv_res, world_texel, normal_offset, depth_bias]` — same convention
    /// as `PersonaMeshFrameUniforms::shadow_params`; used by the eye PCF.
    pub shadow_params: [f32; 4],
    /// `[shadow_occlusion_strength, 0, 0, 0]` (`0.0` = legacy: no shadow-map
    /// sampling, byte-identical round-13 output).
    pub shadow_strength: [f32; 4],
    /// Round 18: `[iris_detail_amount, 0, 0, 0]` (`0.0` = legacy iris; `1.0`
    /// enables extra owned procedural ciliary-zone fibres and stromal crypts).
    pub iris_detail_controls: [f32; 4],
    /// Round 40 authored iris material: `[primary_u, primary_v, secondary_u, secondary_v]`.
    pub iris_authored_primary: [f32; 4],
    /// `[color_blend, color_blend_softness, rotation, shadow_details]`.
    pub iris_authored_blend: [f32; 4],
    /// `[limbal_ring_size, limbal_ring_softness, global_saturation, radial_blend]`.
    pub iris_authored_shape: [f32; 4],
    /// Authored limbal-ring multiply colour RGBA.
    pub iris_authored_ring_color: [f32; 4],
    /// Authored global iris tint RGBA.
    pub iris_authored_global_tint: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<PersonaEyeUniforms>().is_multiple_of(16));
const _: () = assert!(std::mem::size_of::<PersonaEyeUniforms>() == 464);

impl Default for PersonaEyeUniforms {
    fn default() -> Self {
        Self {
            view_proj: identity_mat4(),
            model: identity_mat4(),
            camera_pos_time: [0.0, 1.6, 0.4, 0.0],
            light_dir_intensity: [0.4, 0.8, 0.45, 2.5],
            light_color_ambient: [1.0, 0.98, 0.95, 0.14],
            pupil_dilation: 0.35,
            cornea_ior: CORNEA_IOR,
            tear_ior: TEAR_FILM_IOR,
            limbus_darkening: 0.72,
            blink_left: 0.0,
            blink_right: 0.0,
            cornea_radius_mm: 7.8,
            iris_depth_mm: 3.1,
            // Warm hazel (linear RGB): the most common human iris family; pale
            // saturated blue on a big white sclera reads as a stare.
            iris_color_rgb: [0.16, 0.10, 0.045],
            iris_fiber_contrast: 0.78,
            // Living sclera is never paper white: slightly warm and darker.
            sclera_tint_rgb: [0.84, 0.78, 0.73],
            tear_meniscus_height: 0.08,
            eyelid_shape: [0.62, -0.54, 0.24, 0.65],
            iris_shape: [0.0, 0.44, 1.0, 0.0],
            shadow_view_proj: [[0.0; 4]; 4],
            shadow_params: [0.0; 4],
            shadow_strength: [0.0; 4],
            iris_detail_controls: [0.0; 4],
            iris_authored_primary: [0.0; 4],
            iris_authored_blend: [0.0; 4],
            iris_authored_shape: [0.0; 4],
            iris_authored_ring_color: [0.0; 4],
            iris_authored_global_tint: [0.0; 4],
        }
    }
}

impl PersonaEyeUniforms {
    /// Builds [`PersonaEyeUniforms`] driven by live [`PhysiologicalSkinState`] blink
    /// and pupil dilation channels.
    #[must_use]
    pub fn from_physiological(state: &PhysiologicalSkinState, iris_color_rgb: [f32; 3]) -> Self {
        let clamped = state.clamped();
        Self {
            pupil_dilation: clamped.pupil_dilation,
            blink_left: clamped.eye_blink_left,
            blink_right: clamped.eye_blink_right,
            iris_color_rgb: [
                sanitize_unit(iris_color_rgb[0]),
                sanitize_unit(iris_color_rgb[1]),
                sanitize_unit(iris_color_rgb[2]),
            ],
            ..Default::default()
        }
    }

    /// Returns a copy updated with `state`'s clamped `pupil_dilation`, `eye_blink_left`,
    /// and `eye_blink_right`.
    #[must_use]
    pub fn with_physiological(mut self, state: &PhysiologicalSkinState) -> Self {
        let clamped = state.clamped();
        self.pupil_dilation = clamped.pupil_dilation;
        self.blink_left = clamped.eye_blink_left;
        self.blink_right = clamped.eye_blink_right;
        self
    }

    /// Builds a column-major eye-local-to-world model matrix for an eyeball centered at
    /// `center` with world radius `radius` and gaze orientation `gaze_rot`.
    ///
    /// Matches [`PERSONA_EYE_WGSL`]'s normalized eyeball convention (origin at eyeball
    /// center, `+Z` anterior gaze, `+Y` superior/up).
    #[must_use]
    pub fn model_matrix(
        center: bevy_math::Vec3,
        radius: f32,
        gaze_rot: bevy_math::Quat,
    ) -> [[f32; 4]; 4] {
        let safe_r = if radius.is_finite() && radius > 1e-6 {
            radius
        } else {
            1.0
        };
        bevy_math::Mat4::from_scale_rotation_translation(
            bevy_math::Vec3::splat(safe_r),
            gaze_rot.normalize(),
            center,
        )
        .to_cols_array_2d()
    }
}

/// 48-byte vertex layout matching [`PERSONA_EYE_WGSL`]'s `vs_persona_eye` entry point.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PersonaEyeVertexGpu {
    /// Eye-local vertex position `[x, y, z]`.
    pub position: [f32; 3],
    /// Eye-local unit normal `[nx, ny, nz]`.
    pub normal: [f32; 3],
    /// Texture coordinates `[u, v]` (drives optional `t_eye_albedo` sampling).
    pub uv: [f32; 2],
    /// Eye-local unit tangent `[tx, ty, tz, bitangent_sign]`.
    pub tangent: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<PersonaEyeVertexGpu>() == 48);

/// Vertex buffer layout selector for [`PersonaEyeGpuPass`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PersonaEyeVertexLayout {
    /// 48-byte [`PersonaEyeVertexGpu`] layout (`vs_persona_eye`: position, normal, uv, tangent).
    #[default]
    Tangent48,
    /// 32-byte mesh layout (`vs_persona_eye_mesh`: position, normal, uv) matching
    /// `persona_gpu::PersonaMeshVertexGpu` for zero-copy character eyeball draws.
    Mesh32,
}

/// Reusable hardware `wgpu` Eye Render Pass compiling [`PERSONA_EYE_WGSL`] for
/// `Rgba16Float` linear HDR + `Depth32Float` targets.
///
/// Supports both 48-byte tangent vertices (`vs_persona_eye`) and 32-byte character mesh
/// vertices (`vs_persona_eye_mesh`), plus an optional `t_eye_albedo` texture (`Eyes_Color.png`)
/// with a built-in 1×1 transparent fallback (`alpha = 0`) that selects pure procedural iris/sclera
/// shading when unbound.
#[derive(Debug)]
pub struct PersonaEyeGpuPass {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline_tangent: wgpu::RenderPipeline,
    pipeline_mesh: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    fallback_albedo_view: wgpu::TextureView,
    _fallback_albedo_tex: wgpu::Texture,
    fallback_shadow_view: wgpu::TextureView,
    _fallback_shadow_tex: wgpu::Texture,
    fallback_shadow_sampler: wgpu::Sampler,
}

impl PersonaEyeGpuPass {
    /// Compiles [`PERSONA_EYE_WGSL`] pipelines targeting `Rgba16Float` + `Depth32Float`
    /// and uploads a 1×1 transparent fallback texture for unbound `t_eye_albedo` slots.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Self, String> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("persona_eye_gpu_pass_wgsl"),
            source: wgpu::ShaderSource::Wgsl(PERSONA_EYE_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("persona_eye_gpu_pass_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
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
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                // Round 55: optional authored eye normal map (tainted only by
                // the normal_strength uniform; fallback view otherwise).
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("persona_eye_gpu_pass_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let tangent_attrs = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x2,
            3 => Float32x4
        ];
        let mesh_attrs = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x2
        ];

        let make_pipeline =
            |label: &str, vs_entry: &str, stride: u64, attrs: &[wgpu::VertexAttribute]| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(vs_entry),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[Some(wgpu::VertexBufferLayout {
                            array_stride: stride,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: attrs,
                        })],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_persona_eye"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba16Float,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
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
                })
            };

        let pipeline_tangent = make_pipeline(
            "persona_eye_pipeline_tangent48",
            "vs_persona_eye",
            std::mem::size_of::<PersonaEyeVertexGpu>() as u64,
            &tangent_attrs,
        );
        let pipeline_mesh = make_pipeline(
            "persona_eye_pipeline_mesh32",
            "vs_persona_eye_mesh",
            32,
            &mesh_attrs,
        );

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("persona_eye_albedo_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let fallback_albedo_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("persona_eye_fallback_albedo_1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        // Alpha = 0 disables texture blending so procedural iris/sclera renders cleanly.
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &fallback_albedo_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0_u8, 0, 0, 0],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let fallback_albedo_view =
            fallback_albedo_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let fallback_shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("persona_eye_fallback_shadow_1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let fallback_shadow_view =
            fallback_shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let fallback_shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("persona_eye_fallback_shadow_cmp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("PersonaEyeGpuPass validation error: {err}"));
        }

        Ok(Self {
            bind_group_layout,
            pipeline_tangent,
            pipeline_mesh,
            sampler,
            fallback_albedo_view,
            _fallback_albedo_tex: fallback_albedo_tex,
            fallback_shadow_view,
            _fallback_shadow_tex: fallback_shadow_tex,
            fallback_shadow_sampler,
        })
    }

    /// Returns the `@group(0)` bind group layout (`u_eye`, `t_eye_albedo`, `s_eye_albedo`).
    #[must_use]
    pub const fn bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.bind_group_layout
    }

    /// Returns the 48-byte tangent-layout eye render pipeline (`vs_persona_eye`).
    #[must_use]
    pub const fn pipeline(&self) -> &wgpu::RenderPipeline {
        &self.pipeline_tangent
    }

    /// Returns the 32-byte mesh-layout eye render pipeline (`vs_persona_eye_mesh`).
    #[must_use]
    pub const fn mesh_pipeline(&self) -> &wgpu::RenderPipeline {
        &self.pipeline_mesh
    }

    /// Returns the built-in 1×1 transparent fallback texture view.
    #[must_use]
    pub const fn fallback_albedo_view(&self) -> &wgpu::TextureView {
        &self.fallback_albedo_view
    }

    /// Returns the linear clamp-to-edge sampler used for `t_eye_albedo`.
    #[must_use]
    pub const fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    /// Allocates a `UNIFORM | COPY_DST` buffer initialized with `uniforms`.
    #[must_use]
    pub fn create_uniform_buffer(
        &self,
        device: &wgpu::Device,
        uniforms: &PersonaEyeUniforms,
    ) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("persona_eye_uniforms_buf"),
            contents: bytemuck::bytes_of(uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        })
    }

    /// Updates an existing eye uniform buffer on the GPU queue.
    pub fn update_uniform_buffer(
        &self,
        queue: &wgpu::Queue,
        uniform_buffer: &wgpu::Buffer,
        uniforms: &PersonaEyeUniforms,
    ) {
        queue.write_buffer(uniform_buffer, 0, bytemuck::bytes_of(uniforms));
    }

    /// Creates a `@group(0)` bind group binding `uniform_buffer` and an optional
    /// `t_eye_albedo` texture view (falling back to the 1×1 transparent texture).
    #[must_use]
    pub fn create_bind_group(
        &self,
        device: &wgpu::Device,
        uniform_buffer: &wgpu::Buffer,
        eye_albedo_view: Option<&wgpu::TextureView>,
    ) -> wgpu::BindGroup {
        self.create_bind_group_with_shadow(
            device,
            uniform_buffer,
            eye_albedo_view,
            &self.fallback_shadow_view,
            &self.fallback_shadow_sampler,
            None,
        )
    }

    /// Round-14 variant of [`Self::create_bind_group`] that binds the scene's
    /// real key-light depth shadow map and comparison sampler at bindings 3/4.
    /// The eye fragment shader only samples them when
    /// `PersonaEyeUniforms::shadow_strength.x > 0` (default `0` = legacy).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn create_bind_group_with_shadow(
        &self,
        device: &wgpu::Device,
        uniform_buffer: &wgpu::Buffer,
        eye_albedo_view: Option<&wgpu::TextureView>,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        eye_normal_view: Option<&wgpu::TextureView>,
    ) -> wgpu::BindGroup {
        let albedo_view = eye_albedo_view.unwrap_or(&self.fallback_albedo_view);
        let normal_view = eye_normal_view.unwrap_or(&self.fallback_albedo_view);
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("persona_eye_gpu_pass_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(normal_view),
                },
            ],
        })
    }

    /// Records an indexed eye draw into an active `Rgba16Float` + `Depth32Float` render pass
    /// using the selected [`PersonaEyeVertexLayout`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_eye_draw<'a>(
        &'a self,
        rpass: &mut wgpu::RenderPass<'a>,
        layout: PersonaEyeVertexLayout,
        bind_group: &'a wgpu::BindGroup,
        vertex_buffer: &'a wgpu::Buffer,
        index_buffer: &'a wgpu::Buffer,
        index_count: u32,
        instance_count: u32,
    ) {
        if index_count == 0 || instance_count == 0 {
            return;
        }
        let pipeline = match layout {
            PersonaEyeVertexLayout::Tangent48 => &self.pipeline_tangent,
            PersonaEyeVertexLayout::Mesh32 => &self.pipeline_mesh,
        };
        rpass.set_pipeline(pipeline);
        rpass.set_bind_group(0, bind_group, &[]);
        rpass.set_vertex_buffer(0, vertex_buffer.slice(..));
        rpass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        rpass.draw_indexed(0..index_count, 0, 0..instance_count);
    }

    /// Convenience helper encoding a dedicated render pass into an `Rgba16Float` +
    /// `Depth32Float` target pair. Pass `clear_color = None` to composite (`LoadOp::Load`)
    /// directly onto an existing character skin/head HDR buffer and depth buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn render_eye_submesh_into_hdr(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        hdr_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        clear_color: Option<wgpu::Color>,
        layout: PersonaEyeVertexLayout,
        bind_group: &wgpu::BindGroup,
        vertex_buffer: &wgpu::Buffer,
        index_buffer: &wgpu::Buffer,
        index_count: u32,
        instance_count: u32,
    ) {
        let color_load = match clear_color {
            Some(c) => wgpu::LoadOp::Clear(c),
            None => wgpu::LoadOp::Load,
        };
        let depth_load = if clear_color.is_some() {
            wgpu::LoadOp::Clear(1.0)
        } else {
            wgpu::LoadOp::Load
        };
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("persona_eye_hdr_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: hdr_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: color_load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: depth_load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        self.encode_eye_draw(
            &mut rpass,
            layout,
            bind_group,
            vertex_buffer,
            index_buffer,
            index_count,
            instance_count,
        );
    }
}

/// 16-byte aligned WGSL uniform block (`32` bytes) extending Separable SSS with
/// Voronoi sweat droplets, tight-garment contact blush/indentation, and oral AO.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct PersonaSkinMicroUniforms {
    /// `[oral_jaw_open, sweat_droplet_density, sweat_droplet_scale, garment_indent_depth]`.
    pub micro_physiology: [f32; 4],
    /// `[garment_blush_gain, garment_wetness_sheen, oral_ao_strength, time_seconds]`.
    pub contact_oral_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<PersonaSkinMicroUniforms>().is_multiple_of(16));
const _: () = assert!(std::mem::size_of::<PersonaSkinMicroUniforms>() == 32);

impl Default for PersonaSkinMicroUniforms {
    fn default() -> Self {
        Self {
            micro_physiology: [0.0, 42.0, 1.0, 0.0025],
            contact_oral_params: [0.45, 0.85, 0.90, 0.0],
        }
    }
}

impl PersonaSkinMicroUniforms {
    /// Creates [`PersonaSkinMicroUniforms`] synced to [`PhysiologicalSkinState`] and `time_s`.
    #[must_use]
    pub fn from_physiological(state: &PhysiologicalSkinState, time_s: f32) -> Self {
        let clamped = state.clamped();
        let t = if time_s.is_finite() { time_s } else { 0.0 };
        Self {
            micro_physiology: [
                clamped.oral_jaw_open,
                38.0 + 28.0 * clamped.exertion_sweat,
                0.75 + 0.65 * clamped.exertion_sweat,
                0.0025,
            ],
            contact_oral_params: [0.45 + 0.25 * clamped.blush_intensity, 0.85, 0.90, t],
        }
    }
}

/// Per-vertex tight-garment contact and oral-cavity weight packed into a single `u32`:
/// - bits `0..8`: `strain` (`[0.0, 1.0]` -> `0..=255`)
/// - bits `8..16`: `wetness` (`[0.0, 1.0]` -> `0..=255`)
/// - bits `16..24`: `contact_pressure` (`[0.0, 1.0]` -> `0..=255`)
/// - bits `24..32`: `oral_cavity_weight` (`[0.0, 1.0]` -> `0..=255`)
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TightGarmentContactVertex {
    /// Tight-garment compressive/tensile strain in `[0.0, 1.0]`.
    pub strain: f32,
    /// Trapped sweat/fluid wetness beneath the garment in `[0.0, 1.0]`.
    pub wetness: f32,
    /// Seam/elastic-band contact pressure in `[0.0, 1.0]` driving indentation & blush.
    pub contact_pressure: f32,
    /// Oral-cavity interior occlusion mask in `[0.0, 1.0]`.
    pub oral_cavity_weight: f32,
}

#[inline]
fn quantize_u8(v: f32) -> u32 {
    (sanitize_unit(v) * 255.0).round() as u32
}

impl TightGarmentContactVertex {
    /// Packs the four `[0.0, 1.0]` channels into one `u32` (`8` bits per channel).
    #[must_use]
    pub fn pack_u32(self) -> u32 {
        let s = quantize_u8(self.strain);
        let w = quantize_u8(self.wetness);
        let p = quantize_u8(self.contact_pressure);
        let o = quantize_u8(self.oral_cavity_weight);
        s | (w << 8) | (p << 16) | (o << 24)
    }

    /// Unpacks one `u32` back into normalized `[0.0, 1.0]` channels.
    #[must_use]
    pub fn unpack_u32(word: u32) -> Self {
        Self {
            strain: (word & 0xFF) as f32 / 255.0,
            wetness: ((word >> 8) & 0xFF) as f32 / 255.0,
            contact_pressure: ((word >> 16) & 0xFF) as f32 / 255.0,
            oral_cavity_weight: ((word >> 24) & 0xFF) as f32 / 255.0,
        }
    }
}

/// Packs a slice of [`TightGarmentContactVertex`] values into GPU `u32` words.
#[must_use]
pub fn pack_tight_garment_contact_u32(verts: &[TightGarmentContactVertex]) -> Vec<u32> {
    verts
        .iter()
        .copied()
        .map(TightGarmentContactVertex::pack_u32)
        .collect()
}

/// Unpacks GPU `u32` words back into [`TightGarmentContactVertex`] records.
#[must_use]
pub fn unpack_tight_garment_contact_u32(words: &[u32]) -> Vec<TightGarmentContactVertex> {
    words
        .iter()
        .copied()
        .map(TightGarmentContactVertex::unpack_u32)
        .collect()
}

/// 16-byte aligned WGSL uniform block (`32` bytes) for [`PERSONA_KAN_FASCIA_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct PersonaKanFasciaUniforms {
    /// Number of skin/muscle mesh vertices to deform.
    pub vertex_count: u32,
    /// Number of joint/exertion driver inputs (`<= 64`, default `24`).
    pub input_dim: u32,
    /// Number of hidden Chebyshev-KAN fascia synergy nodes (`<= 64`, default `32`).
    pub hidden_dim: u32,
    /// Number of output fascia modes (`zone_count * 3`, default `36`).
    pub output_dim: u32,
    /// Radial fascia/muscle bulge displacement scale (meters).
    pub bulge_gain: f32,
    /// Tangential skin/fat sliding displacement scale (meters).
    pub slide_gain: f32,
    /// Poisson lateral expansion ratio under radial muscle bulge (`0.0..=0.5`).
    pub poisson_ratio: f32,
    /// Subcutaneous fat damping factor attenuating sharp fascia ridges.
    pub fat_damping: f32,
}

const _: () = assert!(std::mem::size_of::<PersonaKanFasciaUniforms>().is_multiple_of(16));
const _: () = assert!(std::mem::size_of::<PersonaKanFasciaUniforms>() == 32);

impl Default for PersonaKanFasciaUniforms {
    fn default() -> Self {
        Self {
            vertex_count: 0,
            input_dim: KAN_FASCIA_INPUT_DIM as u32,
            hidden_dim: KAN_FASCIA_HIDDEN_DIM as u32,
            output_dim: KAN_FASCIA_OUTPUT_DIM as u32,
            bulge_gain: 0.018,
            slide_gain: 0.012,
            poisson_ratio: 0.35,
            fat_damping: 0.40,
        }
    }
}

/// GPU input vertex layout (`96` bytes, 16-byte aligned) for [`PERSONA_KAN_FASCIA_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PersonaFasciaVertexInGpu {
    /// Rest position `[x, y, z, 1.0]`.
    pub position: [f32; 4],
    /// Rest unit normal `[nx, ny, nz, 0.0]`.
    pub normal: [f32; 4],
    /// Rest unit tangent `[tx, ty, tz, bitangent_sign]`.
    pub tangent: [f32; 4],
    /// Up to 4 anatomical muscle/fascia zone indices.
    pub muscle_indices: [u32; 4],
    /// Blend weights across the 4 muscle zones.
    pub muscle_weights: [f32; 4],
    /// `[fascia_stiffness, fat_thickness, bulge_falloff, slide_mobility]`.
    pub fascia_props: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<PersonaFasciaVertexInGpu>().is_multiple_of(16));
const _: () = assert!(std::mem::size_of::<PersonaFasciaVertexInGpu>() == 96);

/// GPU output vertex layout (`64` bytes, 16-byte aligned) emitted by `cs_kan_fascia_deform`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PersonaFasciaVertexOutGpu {
    /// Deformed position `[x, y, z, 1.0]`.
    pub position: [f32; 4],
    /// Re-orthonormalized world/local normal `[nx, ny, nz, 0.0]`.
    pub normal: [f32; 4],
    /// Re-orthonormalized tangent `[tx, ty, tz, bitangent_sign]`.
    pub tangent: [f32; 4],
    /// `[bulge_delta, slide_u, slide_v, skin_tension]`.
    pub deform_telemetry: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<PersonaFasciaVertexOutGpu>().is_multiple_of(16));
const _: () = assert!(std::mem::size_of::<PersonaFasciaVertexOutGpu>() == 64);

/// Evaluates a degree-4 Chebyshev polynomial `\sum_{k=0}^{4} c_k T_k(x)` on `[-1, 1]`
/// via Clenshaw's backward 3-term FMA recurrence.
#[inline]
#[must_use]
pub fn eval_chebyshev_deg4_clenshaw(coeffs: [f32; 5], x: f32) -> f32 {
    let xc = x.clamp(-1.0, 1.0);
    let two_x = 2.0 * xc;
    let b4 = coeffs[4];
    let b3 = two_x.mul_add(b4, coeffs[3]);
    let b2 = two_x.mul_add(b3, coeffs[2] - b4);
    let b1 = two_x.mul_add(b2, coeffs[1] - b3);
    xc.mul_add(b1, coeffs[0] - b2)
}

/// 2-layer Degree-4 Chebyshev-KAN muscle/fat sliding & fascia bulge model.
///
/// At `24 -> 32 -> 36`, the entire parameter buffer occupies **`38,672` bytes (~`37.8 KB`)**
/// compared to a `180 MB` dense `MLDeformer` tensor asset (`~4,880×` smaller).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChebyshevKanFasciaModel {
    /// Driver input dimensionality.
    pub input_dim: usize,
    /// Hidden synergy layer width (`<= 64`).
    pub hidden_dim: usize,
    /// Output fascia mode dimensionality (`3 * muscle_zones`).
    pub output_dim: usize,
    /// Packed flat `f32` parameter buffer matching [`PERSONA_KAN_FASCIA_WGSL`] layout:
    /// `[layer1_edges (5 each), layer1_bias, layer2_edges (5 each), layer2_bias]`.
    pub packed_weights: Vec<f32>,
}

impl Default for ChebyshevKanFasciaModel {
    fn default() -> Self {
        Self::new_anatomical_default()
    }
}

impl ChebyshevKanFasciaModel {
    /// Builds a zero-initialized model for custom `(input_dim, hidden_dim, output_dim)`.
    #[must_use]
    pub fn zeros(input_dim: usize, hidden_dim: usize, output_dim: usize) -> Self {
        let clamped_hid = hidden_dim.min(64);
        let scalar_count = (input_dim * clamped_hid + clamped_hid * output_dim)
            * KAN_FASCIA_CHEBYSHEV_TERMS
            + clamped_hid
            + output_dim;
        Self {
            input_dim,
            hidden_dim: clamped_hid,
            output_dim,
            packed_weights: vec![0.0; scalar_count],
        }
    }

    /// Builds the canonical `24 -> 32 -> 36` (`38,672` bytes ≈ `37.8 KB`) anatomical
    /// muscle/fascia Chebyshev-KAN with smooth nonlinear bulge & fat-slide couplings.
    #[must_use]
    pub fn new_anatomical_default() -> Self {
        let mut model = Self::zeros(
            KAN_FASCIA_INPUT_DIM,
            KAN_FASCIA_HIDDEN_DIM,
            KAN_FASCIA_OUTPUT_DIM,
        );
        let l1_edges = model.hidden_dim * model.input_dim;
        let l1_bias_off = l1_edges * KAN_FASCIA_CHEBYSHEV_TERMS;
        let l2_edges_off = l1_bias_off + model.hidden_dim;
        let l2_bias_off =
            l2_edges_off + model.output_dim * model.hidden_dim * KAN_FASCIA_CHEBYSHEV_TERMS;

        // Populate Layer 1 nonlinear muscle-synergy Chebyshev edges (T_0..T_4).
        for h in 0..model.hidden_dim {
            model.packed_weights[l1_bias_off + h] = 0.02 * ((h % 5) as f32 - 2.0);
            for i in 0..model.input_dim {
                let base = (h * model.input_dim + i) * KAN_FASCIA_CHEBYSHEV_TERMS;
                let coupled = (h % model.input_dim) == i || ((h + 7) % model.input_dim) == i;
                if coupled {
                    let sign = if (h + i) % 2 == 0 { 1.0 } else { -1.0 };
                    model.packed_weights[base] = 0.08 * sign;
                    model.packed_weights[base + 1] = 0.42 * sign;
                    model.packed_weights[base + 2] = 0.16;
                    model.packed_weights[base + 3] = -0.09 * sign;
                    model.packed_weights[base + 4] = 0.05;
                }
            }
        }

        // Populate Layer 2 fascia bulge / tangential sliding Chebyshev edges (T_0..T_4).
        for o in 0..model.output_dim {
            model.packed_weights[l2_bias_off + o] = 0.0;
            let channel_kind = o % 3; // 0 = bulge, 1 = slide_u, 2 = slide_v
            for h in 0..model.hidden_dim {
                let base = l2_edges_off + (o * model.hidden_dim + h) * KAN_FASCIA_CHEBYSHEV_TERMS;
                if (o / 3) % model.hidden_dim == h || (o + h) % 11 == 0 {
                    match channel_kind {
                        0 => {
                            // Symmetric/convex muscle belly bulge under flexion.
                            model.packed_weights[base] = 0.20;
                            model.packed_weights[base + 1] = 0.35;
                            model.packed_weights[base + 2] = 0.25;
                            model.packed_weights[base + 3] = 0.08;
                            model.packed_weights[base + 4] = -0.04;
                        }
                        1 => {
                            // Antagonist-coupled tangential fat/skin shear U.
                            model.packed_weights[base + 1] = 0.45;
                            model.packed_weights[base + 2] = -0.10;
                            model.packed_weights[base + 3] = 0.12;
                        }
                        _ => {
                            // Orthogonal fascia sliding shear V.
                            model.packed_weights[base + 1] = -0.32;
                            model.packed_weights[base + 2] = 0.14;
                            model.packed_weights[base + 4] = 0.06;
                        }
                    }
                }
            }
        }

        model
    }

    /// Returns the total GPU parameter buffer size in bytes (`~38 KB` for default).
    #[must_use]
    pub fn footprint_bytes(&self) -> usize {
        self.packed_weights.len() * std::mem::size_of::<f32>()
    }

    /// Builds [`PersonaKanFasciaUniforms`] matching this network's dimensions.
    #[must_use]
    pub fn uniforms(&self, vertex_count: u32) -> PersonaKanFasciaUniforms {
        PersonaKanFasciaUniforms {
            vertex_count,
            input_dim: self.input_dim as u32,
            hidden_dim: self.hidden_dim as u32,
            output_dim: self.output_dim as u32,
            ..Default::default()
        }
    }

    /// CPU reference evaluation matching `cs_kan_fascia_eval` bit-for-bit within `f32` precision.
    #[must_use]
    pub fn evaluate_modes_cpu(&self, joint_inputs: &[f32]) -> Vec<f32> {
        if self.input_dim == 0 || self.hidden_dim == 0 || self.output_dim == 0 {
            return vec![0.0; self.output_dim];
        }
        let l1_bias_off = self.hidden_dim * self.input_dim * KAN_FASCIA_CHEBYSHEV_TERMS;
        let l2_edges_off = l1_bias_off + self.hidden_dim;
        let l2_bias_off =
            l2_edges_off + self.output_dim * self.hidden_dim * KAN_FASCIA_CHEBYSHEV_TERMS;

        let mut hidden = vec![0.0_f32; self.hidden_dim];
        for (h, h_slot) in hidden.iter_mut().enumerate() {
            let mut sum = self.packed_weights[l1_bias_off + h];
            if !sum.is_finite() {
                sum = 0.0;
            }
            for i in 0..self.input_dim {
                let x_raw = joint_inputs.get(i).copied().unwrap_or(0.0);
                let x_raw = if x_raw.is_finite() { x_raw } else { 0.0 };
                let x_bounded = x_raw / (1.0 + x_raw * x_raw).sqrt();
                let base = (h * self.input_dim + i) * KAN_FASCIA_CHEBYSHEV_TERMS;
                let c = [
                    self.packed_weights[base],
                    self.packed_weights[base + 1],
                    self.packed_weights[base + 2],
                    self.packed_weights[base + 3],
                    self.packed_weights[base + 4],
                ];
                sum += eval_chebyshev_deg4_clenshaw(c, x_bounded);
            }
            let sum_safe = if sum.is_finite() { sum } else { 0.0 };
            *h_slot = sum_safe / (1.0 + sum_safe * sum_safe).sqrt();
        }

        let mut outputs = vec![0.0_f32; self.output_dim];
        for (o, o_slot) in outputs.iter_mut().enumerate() {
            let mut sum = self.packed_weights[l2_bias_off + o];
            for (h, &h_val) in hidden.iter().enumerate() {
                let base = l2_edges_off + (o * self.hidden_dim + h) * KAN_FASCIA_CHEBYSHEV_TERMS;
                let c = [
                    self.packed_weights[base],
                    self.packed_weights[base + 1],
                    self.packed_weights[base + 2],
                    self.packed_weights[base + 3],
                    self.packed_weights[base + 4],
                ];
                sum += eval_chebyshev_deg4_clenshaw(c, h_val);
            }
            *o_slot = sum;
        }

        outputs
    }
}

/// Production vertex/fragment shader (`vs_persona_eye`, `vs_persona_eye_mesh`,
/// `fs_persona_eye`) for real 3D character eyeballs implementing:
/// - Geometrically continuous ray-sphere corneal dome (`ior = 1.376`) anchored to the limbus
///   and Snell refraction onto the recessed iris plane (`iris_depth_mm`),
/// - Procedural radial stromal fibers, crypts, collarette ring, dark limbal ring, sphincter
///   occlusion, and dynamic `pupil_dilation`,
/// - Seamless optional `t_eye_albedo` (`Eyes_Color.png`) blending with refracted parallax UV
///   offset (using `alpha = 0` 1×1 fallback when unbound),
/// - Sharp studio key-light corneal catchlight (dual-lobe GGX `0.025`/`0.065` + curved
///   corneal softbox clear-coat reflection) with physically normalized sclera SSS wrap,
/// - Almond-arched upper-eyelid cast shadow, orbital socket AO gradient, and wet
///   `ior = 1.333` tear-line meniscus driven by `blink_left` / `blink_right`.
///
/// Eyelid orientation uses eye-local `p_unit.y` (`+Y` superior/up, `+Z` anterior gaze) so
/// shadows never flip between OpenGL and DirectX `v_uv.y` conventions; `in.uv` drives
/// refracted `t_eye_albedo` sampling.
pub const PERSONA_EYE_WGSL: &str = r#"
const EYE_PI: f32 = 3.14159265;
const EYE_INV_PI: f32 = 0.31830989;
const EYE_LIMBUS_R: f32 = 0.49;

struct PersonaEyeUniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    camera_pos_time: vec4<f32>,
    light_dir_intensity: vec4<f32>,
    light_color_ambient: vec4<f32>,
    pupil_dilation: f32,
    cornea_ior: f32,
    tear_ior: f32,
    limbus_darkening: f32,
    blink_left: f32,
    blink_right: f32,
    cornea_radius_mm: f32,
    iris_depth_mm: f32,
    iris_color_rgb: vec3<f32>,
    iris_fiber_contrast: f32,
    sclera_tint_rgb: vec3<f32>,
    tear_meniscus_height: f32,
    eyelid_shape: vec4<f32>,
    iris_shape: vec4<f32>,
    shadow_view_proj: mat4x4<f32>,
    shadow_params: vec4<f32>,
    shadow_strength: vec4<f32>,
    iris_detail_controls: vec4<f32>,
    iris_authored_primary: vec4<f32>,
    iris_authored_blend: vec4<f32>,
    iris_authored_shape: vec4<f32>,
    iris_authored_ring_color: vec4<f32>,
    iris_authored_global_tint: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_eye: PersonaEyeUniforms;
@group(0) @binding(1) var t_eye_albedo: texture_2d<f32>;
@group(0) @binding(2) var s_eye_albedo: sampler;
@group(0) @binding(3) var t_eye_shadow_map: texture_depth_2d;
@group(0) @binding(4) var s_eye_shadow_cmp: sampler_comparison;
@group(0) @binding(5) var t_eye_normal: texture_2d<f32>;

struct EyeVertexIn {
    @builtin(instance_index) instance_idx: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
};

struct EyeMeshVertexIn {
    @builtin(instance_index) instance_idx: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct EyeVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) local_pos: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) eye_blink: f32,
};

fn safe_norm_eye(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-10) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn fract_eye(x: f32) -> f32 {
    return x - floor(x);
}

fn hash21_eye(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract_eye(sin(h) * 43758.547);
}

// Round 14: actual key-light shadow-map occlusion for the procedural eye pass.
// This is the same orthographic key-shadow map and 16-tap Poisson PCF the
// skin shader samples (`sample_persona_key_shadow_pcf`), fed by the eye
// uniform block (matrix + params copied from the mesh frame uniforms).
// `shadow_strength.x == 0` returns 1.0 immediately → legacy/round-13 output.
fn sample_eye_key_shadow_pcf(
    world_pos: vec3<f32>,
    n_surf: vec3<f32>,
    light_dir: vec3<f32>,
) -> f32 {
    let strength = clamp(u_eye.shadow_strength.x, 0.0, 1.0);
    if (strength <= 0.0) {
        return 1.0;
    }
    let n_dot_l = clamp(dot(n_surf, light_dir), 0.0, 1.0);
    let slope = 1.0 - n_dot_l;
    let biased_pos = world_pos + n_surf * u_eye.shadow_params.z * (0.65 + 1.35 * slope);
    let light_clip = u_eye.shadow_view_proj * vec4<f32>(biased_pos, 1.0);
    if (abs(light_clip.w) < 1e-6) {
        return 1.0;
    }
    let ndc = light_clip.xyz / light_clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth = ndc.z - u_eye.shadow_params.w * (0.45 + 1.25 * slope);
    if (uv.x <= 0.001 || uv.x >= 0.999 || uv.y <= 0.001 || uv.y >= 0.999 || depth <= 0.0 || depth >= 1.0) {
        return 1.0;
    }
    let inv_res = u_eye.shadow_params.x;
    let poisson = array<vec2<f32>, 16>(
        vec2<f32>(-0.94201624, -0.39906216),
        vec2<f32>( 0.94558609, -0.76890725),
        vec2<f32>(-0.09418410, -0.92938870),
        vec2<f32>( 0.34495938,  0.29387760),
        vec2<f32>(-0.91588581,  0.45771432),
        vec2<f32>(-0.81544232, -0.87912464),
        vec2<f32>(-0.38277543,  0.27676845),
        vec2<f32>( 0.97484398,  0.75648379),
        vec2<f32>( 0.44323325, -0.97511554),
        vec2<f32>( 0.53742981, -0.47373420),
        vec2<f32>(-0.26496911, -0.41893023),
        vec2<f32>( 0.79197514,  0.19090188),
        vec2<f32>(-0.24188840,  0.99706507),
        vec2<f32>(-0.81409955,  0.91437590),
        vec2<f32>( 0.19984126,  0.78641367),
        vec2<f32>( 0.14383161, -0.14100790),
    );
    let noise = hash21_eye(world_pos.xz * 73.1 + world_pos.yy * 31.7 + uv * 19.3);
    let angle = noise * 6.2831853;
    let s = sin(angle);
    let c = cos(angle);
    let filter_radius = inv_res * 2.25;
    var vis = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let p = poisson[i];
        let rot = vec2<f32>(p.x * c - p.y * s, p.x * s + p.y * c);
        let sample_uv = clamp(uv + rot * filter_radius, vec2<f32>(0.0), vec2<f32>(1.0));
        vis = vis + textureSampleCompareLevel(t_eye_shadow_map, s_eye_shadow_cmp, sample_uv, depth);
    }
    return mix(1.0, vis * 0.0625, strength);
}

fn value_noise_eye(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21_eye(i);
    let b = hash21_eye(i + vec2<f32>(1.0, 0.0));
    let c = hash21_eye(i + vec2<f32>(0.0, 1.0));
    let d = hash21_eye(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn refract_snell(incident: vec3<f32>, normal: vec3<f32>, eta: f32) -> vec3<f32> {
    let cos_i = clamp(-dot(normal, incident), 0.0, 1.0);
    let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
    if (sin2_t >= 1.0) {
        return reflect(incident, normal);
    }
    let cos_t = sqrt(max(1.0 - sin2_t, 0.0));
    return safe_norm_eye(eta * incident + (eta * cos_i - cos_t) * normal, incident);
}

fn intersect_cornea_sphere(
    ray_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    center: vec3<f32>,
    radius: f32,
) -> vec4<f32> {
    let oc = ray_origin - center;
    let b = dot(oc, ray_dir);
    let c = dot(oc, oc) - radius * radius;
    let disc = b * b - c;
    if (disc < 0.0) {
        return vec4<f32>(ray_origin, 0.0);
    }
    let sqrt_d = sqrt(disc);
    let t0 = -b - sqrt_d;
    let t1 = -b + sqrt_d;
    let t = select(t1, t0, t0 > 1e-4);
    if (t <= 1e-4) {
        return vec4<f32>(ray_origin, 0.0);
    }
    return vec4<f32>(ray_origin + ray_dir * t, 1.0);
}

fn fresnel_schlick_eye(cos_theta: f32, f0: f32) -> f32 {
    let om = 1.0 - clamp(cos_theta, 0.0, 1.0);
    let om2 = om * om;
    return f0 + (1.0 - f0) * (om2 * om2 * om);
}

fn ggx_ndf_eye(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let ndh = clamp(n_dot_h, 0.0, 1.0);
    let sin2 = max(1.0 - ndh * ndh, 0.0);
    let denom = ndh * ndh * a2 + sin2;
    return a2 / max(EYE_PI * denom * denom, 1e-6);
}

fn build_eye_vertex_out(
    instance_idx: u32,
    position: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
) -> EyeVertexOut {
    let world_pos4 = u_eye.model * vec4<f32>(position, 1.0);
    let model_mat3 = mat3x3<f32>(
        u_eye.model[0].xyz,
        u_eye.model[1].xyz,
        u_eye.model[2].xyz,
    );
    var out: EyeVertexOut;
    out.clip_pos = u_eye.view_proj * world_pos4;
    out.world_pos = world_pos4.xyz;
    out.world_normal = safe_norm_eye(model_mat3 * normal, vec3<f32>(0.0, 0.0, 1.0));
    out.local_pos = position;
    out.uv = uv;
    out.eye_blink = clamp(
        select(u_eye.blink_left, u_eye.blink_right, (instance_idx & 1u) != 0u),
        0.0,
        1.0,
    );
    return out;
}

@vertex
fn vs_persona_eye(in: EyeVertexIn) -> EyeVertexOut {
    return build_eye_vertex_out(in.instance_idx, in.position, in.normal, in.uv);
}

@vertex
fn vs_persona_eye_mesh(in: EyeMeshVertexIn) -> EyeVertexOut {
    return build_eye_vertex_out(in.instance_idx, in.position, in.normal, in.uv);
}

@fragment
fn fs_persona_eye(in: EyeVertexOut) -> @location(0) vec4<f32> {
    let m0 = u_eye.model[0].xyz;
    let m1 = u_eye.model[1].xyz;
    let m2 = u_eye.model[2].xyz;
    let sx = max(length(m0), 1e-5);
    let sy = max(length(m1), 1e-5);
    let sz = max(length(m2), 1e-5);
    let r0 = m0 / sx;
    let r1 = m1 / sy;
    let r2 = m2 / sz;
    let eye_origin = u_eye.model[3].xyz;

    let delta_cam_w = u_eye.camera_pos_time.xyz - eye_origin;
    let cam_local = vec3<f32>(
        dot(delta_cam_w, r0) / sx,
        dot(delta_cam_w, r1) / sy,
        dot(delta_cam_w, r2) / sz,
    );

    let eye_radius = max(length(in.local_pos), 1e-4);
    let p_unit = in.local_pos / eye_radius;
    let cam_unit = cam_local / eye_radius;
    let ray_dir = safe_norm_eye(p_unit - cam_unit, vec3<f32>(0.0, 0.0, -1.0));

    // Anchor anterior corneal sphere cleanly to the limbus circle so the dome protrudes
    // continuously above the unit eyeball sphere with zero step seam at EYE_LIMBUS_R.
    let cornea_r = clamp(u_eye.cornea_radius_mm / 12.0, 0.48, 0.92);
    let z_limbus = sqrt(max(1.0 - EYE_LIMBUS_R * EYE_LIMBUS_R, 0.0));
    let cornea_z_off = sqrt(max(cornea_r * cornea_r - EYE_LIMBUS_R * EYE_LIMBUS_R, 0.01));
    let cornea_center = vec3<f32>(0.0, 0.0, z_limbus - cornea_z_off);
    let cornea_apex_z = cornea_center.z + cornea_r;

    let hit_cornea = intersect_cornea_sphere(cam_unit, ray_dir, cornea_center, cornea_r);
    let anterior_mask = select(0.0, 1.0, p_unit.z > 0.25);
    let hit_r_xy = length(hit_cornea.xy);
    let use_cornea = (hit_cornea.w > 0.5) && (p_unit.z > 0.25) && (hit_r_xy <= EYE_LIMBUS_R + 0.14);

    let cornea_hit = select(p_unit, hit_cornea.xyz, use_cornea);
    let n_base_local = safe_norm_eye(in.local_pos, vec3<f32>(0.0, 0.0, 1.0));
    let n_dome_local = safe_norm_eye(cornea_hit - cornea_center, n_base_local);
    let cornea_dome_blend = select(
        0.0,
        1.0 - smoothstep(EYE_LIMBUS_R - 0.03, EYE_LIMBUS_R + 0.08, hit_r_xy),
        use_cornea,
    ) * anterior_mask;
    let n_cornea_local = safe_norm_eye(mix(n_base_local, n_dome_local, cornea_dome_blend), n_base_local);
    let n_cornea_world = safe_norm_eye(
        r0 * n_cornea_local.x + r1 * n_cornea_local.y + r2 * n_cornea_local.z,
        in.world_normal,
    );

    // Snell refraction air (1.0) -> cornea (default 1.376) onto the recessed iris plane.
    let cornea_ior = max(u_eye.cornea_ior, 1.05);
    let eta_cornea = 1.0 / cornea_ior;
    let refr_dir = refract_snell(ray_dir, n_cornea_local, eta_cornea);
    let iris_depth_norm = clamp(u_eye.iris_depth_mm / 12.0, 0.10, 0.45);
    let z_iris = clamp(cornea_apex_z - iris_depth_norm, 0.60, 0.92);
    let denom_z = select(refr_dir.z, -0.08, abs(refr_dir.z) < 0.08);
    let t_iris = clamp((z_iris - cornea_hit.z) / denom_z, 0.0, 0.90);
    let iris_pos = select(p_unit, cornea_hit + refr_dir * t_iris, use_cornea);

    // Only treat the anterior hemisphere as iris/pupil so the back pole stays sclera.
    let r_iris = select(1.5, length(iris_pos.xy), p_unit.z > 0.15);
    let theta = atan2(iris_pos.y, iris_pos.x);
    let pupil_r = mix(0.08, 0.32, clamp(u_eye.pupil_dilation, 0.0, 1.0));
    let iris_t = clamp((r_iris - pupil_r) / max(EYE_LIMBUS_R - pupil_r, 0.02), 0.0, 1.0);
    let iris_outer_mask = (1.0 - smoothstep(EYE_LIMBUS_R - 0.026, EYE_LIMBUS_R + 0.026, r_iris))
        * smoothstep(0.15, 0.32, p_unit.z);

    // Unconditional textureSample in uniform control flow with refracted parallax UV offset.
    // Built-in 1x1 fallback is [0, 0, 0, 0], so eye_tex.a == 0 keeps pure procedural shading.
    let iris_shift = (iris_pos.xy - p_unit.xy) * iris_outer_mask;
    let tex_uv = clamp(in.uv + vec2<f32>(iris_shift.x, -iris_shift.y) * 0.14, vec2<f32>(0.0), vec2<f32>(1.0));
    let eye_tex = textureSample(t_eye_albedo, s_eye_albedo, tex_uv);
    let tex_blend = clamp(eye_tex.a, 0.0, 1.0);

    // Round 55: optional authored eye normal map. The fallback albedo view has
    // zero RGB, so the strength (iris_detail_controls.w) must be 0 unless a
    // tile explicitly binds a normal map. It perturbs the local eye normal
    // before the corneal/sclera shading rays. (The authored map is tangent
    // space; local XY is used as the eye's frontal tangent frame.)
    let eye_normal_strength = clamp(u_eye.iris_detail_controls.w, 0.0, 1.0);
    let eye_normal_sample = textureSample(t_eye_normal, s_eye_albedo, tex_uv).xyz;
    let eye_normal_delta =
        (eye_normal_sample.xy * 2.0 - vec2<f32>(1.0)) * eye_normal_strength;
    let n_cornea_local_nm = safe_norm_eye(
        n_cornea_local + vec3<f32>(eye_normal_delta, 0.0),
        n_cornea_local,
    );
    let n_cornea_world_nm = safe_norm_eye(
        r0 * n_cornea_local_nm.x + r1 * n_cornea_local_nm.y + r2 * n_cornea_local_nm.z,
        n_cornea_world,
    );

    // Round 40: authored iris material is active only when
    // `iris_detail_controls.y` is 1. Off keeps the legacy angle exactly
    // (`select` returns the original `theta`). Rotation uses turns; the
    // numeric pattern id is a phase fallback because Iris006 has no map.
    let iris_authored_on = u_eye.iris_detail_controls.y > 0.5;
    let theta_authored = theta
        + select(
            0.0,
            u_eye.iris_authored_blend.z * 6.2831853 + u_eye.iris_detail_controls.z * 0.37,
            iris_authored_on,
        );

    // Multi-frequency procedural radial stromal fibers, crypts, collarette, and dark limbal ring.
    let fiber_jitter = value_noise_eye(vec2<f32>(cos(theta_authored) * 6.0, sin(theta_authored) * 6.0) + iris_pos.xy * 12.0);
    let radial_coarse = 0.5 + 0.5 * sin(theta_authored * 30.0 + fiber_jitter * 2.2);
    let radial_fine = 0.5 + 0.5 * sin(theta_authored * 64.0 + fiber_jitter * 3.8);
    let radial_micro = 0.5 + 0.5 * sin(theta_authored * 128.0 - iris_t * 9.0 + fiber_jitter * 2.4);
    let crypt_noise = value_noise_eye(vec2<f32>(theta_authored * 9.0, iris_t * 16.0));
    let furrow_noise = 0.85 + 0.15 * sin(iris_t * 28.0 + fiber_jitter * 1.9);
    let base_fiber_pattern = mix(mix(radial_coarse, radial_fine, 0.55), radial_micro, 0.38)
        * (0.62 + 0.38 * crypt_noise)
        * furrow_noise;

    // Round 18: optional owned procedural iris detail (`iris_detail_controls.x`
    // 0 = legacy, 1 = enhanced). Adds finer angular ciliary-zone fibres and
    // irregular stromal crypts; no authored iris map is sampled. At 0 this is
    // a numerical no-op (mix with 0 / multiply by 1).
    let iris_detail_amount = clamp(u_eye.iris_detail_controls.x, 0.0, 1.0);
    let detail_warp = value_noise_eye(vec2<f32>(theta_authored * 5.0 + 1.7, iris_t * 7.0 + 0.4));
    let detail_crypt_noise = value_noise_eye(vec2<f32>(theta_authored * 17.0 + detail_warp * 2.4, iris_t * 5.0 - 1.3));
    let detail_rays = 0.5 + 0.5 * sin(theta_authored * 96.0 + fiber_jitter * 5.5 + iris_t * 13.0 + detail_warp * 2.5);
    let detail_pattern = detail_rays * (0.55 + 0.45 * detail_crypt_noise);
    let fiber_pattern = mix(
        base_fiber_pattern,
        mix(base_fiber_pattern, detail_pattern, 0.80),
        iris_detail_amount,
    );

    let contrast_base = clamp(u_eye.iris_fiber_contrast, 0.0, 1.0);
    let contrast = select(
        contrast_base,
        clamp(u_eye.iris_authored_blend.w, 0.0, 1.0),
        iris_authored_on,
    );
    let base_iris_legacy = clamp(u_eye.iris_color_rgb, vec3<f32>(0.0), vec3<f32>(1.0));

    // Round 40 authored iris: global tint/value, radial primary->secondary
    // blend amount/softness, plus the authored shadow-detail contrast above.
    // The U picker coordinates are palette lookups; without the MetaHuman
    // Iris006 palette/LUT they cannot be decoded into RGB and stay in the
    // uniform for the receipt only (explicit missing-input no-go).
    let auth_primary_v = clamp(u_eye.iris_authored_primary.y, 0.0, 1.0);
    let auth_secondary_v = clamp(u_eye.iris_authored_primary.w, 0.0, 1.0);
    let auth_tint = clamp(u_eye.iris_authored_global_tint.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let auth_tint_a = clamp(u_eye.iris_authored_global_tint.a, 0.0, 1.0);
    let auth_color = clamp(
        mix(base_iris_legacy, base_iris_legacy * auth_tint * auth_primary_v, auth_tint_a),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    let auth_secondary = clamp(
        auth_color * (auth_secondary_v / max(auth_primary_v, 0.05)),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    let auth_soft = clamp(u_eye.iris_authored_blend.y, 0.001, 1.0);
    let auth_radial = smoothstep(0.5 - 0.5 * auth_soft, 0.5 + 0.5 * auth_soft, iris_t);
    let auth_blend_t = select(fiber_pattern, auth_radial, u_eye.iris_authored_shape.w > 0.5);
    let auth_blend_w = clamp(u_eye.iris_authored_blend.x, 0.0, 1.0) * auth_blend_t;
    let auth_blended = mix(auth_color, auth_secondary, auth_blend_w);
    let base_iris = select(base_iris_legacy, auth_blended, iris_authored_on);
    let col_edge = 0.30 + (fiber_jitter - 0.5) * 0.09
        + iris_detail_amount * (detail_warp - 0.5) * 0.08;
    let col_d = (iris_t - col_edge) / 0.11;
    let collarette_band = exp(-(col_d * col_d));
    let collarette_tint = mix(base_iris, vec3<f32>(0.58, 0.42, 0.20), u_eye.iris_shape.y * collarette_band);
    let detail_crypt_occlusion = 1.0 - iris_detail_amount * 0.45
        * smoothstep(0.56, 0.86, detail_crypt_noise)
        * smoothstep(0.12, 0.30, iris_t)
        * (1.0 - smoothstep(0.70, 0.92, iris_t));
    let fiber_shaded = collarette_tint
        * mix(1.0, 0.48 + 0.96 * fiber_pattern, contrast)
        * detail_crypt_occlusion;

    // Subtle pupillary sphincter darkening right around the pupil aperture + crisp limbal ring.
    let sphincter_ao = mix(0.68, 1.0, smoothstep(0.0, 0.18, iris_t));
    let limbus_dark = clamp(u_eye.limbus_darkening, 0.0, 1.0);
    let limbus_start = select(
        0.72,
        clamp(u_eye.iris_authored_shape.x, 0.0, 0.98),
        iris_authored_on,
    );
    let limbus_width = select(
        0.28,
        clamp(u_eye.iris_authored_shape.y, 0.001, 1.0),
        iris_authored_on,
    );
    let limbus_mask = smoothstep(limbus_start, min(limbus_start + limbus_width, 1.0), iris_t);
    let iris_rim_darkening = smoothstep(0.34, 1.0, iris_t) * clamp(u_eye.iris_shape.x, 0.0, 1.0);
    let iris_proc_legacy = fiber_shaded * sphincter_ao * (1.0 - iris_rim_darkening) * (1.0 - limbus_mask * limbus_dark * 0.82);
    let auth_sat_luma = dot(fiber_shaded, vec3<f32>(0.2126, 0.7152, 0.0722));
    let auth_sat = clamp(u_eye.iris_authored_shape.z, 0.0, 4.0);
    let fiber_shaded_auth = clamp(
        mix(vec3<f32>(auth_sat_luma), fiber_shaded, auth_sat),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    let iris_proc_auth_base = fiber_shaded_auth * sphincter_ao
        * (1.0 - iris_rim_darkening) * (1.0 - limbus_mask * limbus_dark * 0.82);
    let auth_ring_mix = clamp(limbus_mask * clamp(u_eye.iris_authored_ring_color.a, 0.0, 1.0), 0.0, 1.0);
    let iris_proc_auth = iris_proc_auth_base
        * mix(vec3<f32>(1.0), clamp(u_eye.iris_authored_ring_color.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), auth_ring_mix);
    let iris_proc = select(iris_proc_legacy, iris_proc_auth, iris_authored_on);

    // Seamlessly blend optional Eyes_Color.png texture with procedural fiber depth & limbus.
    let iris_textured = eye_tex.rgb
        * mix(1.0, 0.78 + 0.44 * fiber_pattern, contrast * 0.55)
        * sphincter_ao
        * (1.0 - limbus_mask * limbus_dark * 0.52);
    let iris_with_limbus = mix(iris_proc, iris_textured, tex_blend * 0.80);

    // Pupil aperture transition into deep dark vitreous cavity.
    let pupil_mask = smoothstep(pupil_r - 0.015, pupil_r + 0.015, r_iris);
    let iris_and_pupil = mix(vec3<f32>(0.004, 0.004, 0.007), iris_with_limbus, pupil_mask);

    // Sclera with delicate outer capillaries, warm canthus corner scatter, and texture blend.
    let sclera_noise = value_noise_eye(p_unit.xy * 18.0 + vec2<f32>(p_unit.z * 5.0, 0.0));
    let capillary_mask = smoothstep(0.70, 0.95, sclera_noise)
        * smoothstep(EYE_LIMBUS_R + 0.02, 0.94, length(p_unit.xy));
    let canthus_warm = smoothstep(0.58, 0.96, abs(p_unit.x)) * 0.18;
    let sclera_proc_base = clamp(u_eye.sclera_tint_rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * 0.74;
    let sclera_proc = mix(
        sclera_proc_base,
        vec3<f32>(0.78, 0.24, 0.22),
        clamp(capillary_mask * 0.34 + canthus_warm, 0.0, 0.55),
    );
    let sclera_col = mix(sclera_proc, eye_tex.rgb * 0.88, tex_blend * 0.85);

    let light_dir = safe_norm_eye(u_eye.light_dir_intensity.xyz, vec3<f32>(0.35, 0.72, 0.60));
    let view_dir = safe_norm_eye(u_eye.camera_pos_time.xyz - in.world_pos, r2);
    let light_radiance = max(u_eye.light_color_ambient.xyz * u_eye.light_dir_intensity.w, vec3<f32>(0.0));
    let diffuse_radiance = light_radiance * EYE_INV_PI;
    let ambient = max(u_eye.light_color_ambient.w, 0.0);

    let n_surf = safe_norm_eye(in.world_normal, r2);
    let n_surf_nm = safe_norm_eye(
        n_surf + r0 * eye_normal_delta.x + r1 * eye_normal_delta.y,
        n_surf,
    );
    let eye_key_visibility = sample_eye_key_shadow_pcf(in.world_pos, n_surf, light_dir);
    // Visibility doubles as a soft ambient-occlusion term (35 %): a blocked
    // sclera should not keep its full analytic ambient lift from the missing
    // socket depth. This only does anything when shadow_strength > 0.
    let eye_shadow_ao = mix(1.0, eye_key_visibility, 0.35);
    // Soft sclera subsurface scattering wrap with subtle hemoglobin terminator warmth.
    let ndl_sclera = dot(n_surf_nm, light_dir);
    let sclera_wrap = clamp((ndl_sclera + 0.42) / 1.42, 0.0, 1.0);
    let sss_d = (ndl_sclera + 0.08) / 0.32;
    let sclera_sss_band = exp(-(sss_d * sss_d)) * (1.0 - iris_outer_mask);
    let sclera_direct_irr = diffuse_radiance
        * (sclera_wrap + vec3<f32>(0.26, 0.09, 0.05) * sclera_sss_band);
    let sclera_irr = sclera_direct_irr * eye_key_visibility
        + vec3<f32>(ambient) * vec3<f32>(0.93, 0.95, 1.02) * eye_shadow_ao;

    // Iris illumination with internal corneal forward caustic opposite the key light.
    let n_dot_l_iris = clamp((dot(n_cornea_world_nm, light_dir) + 0.35) / 1.35, 0.0, 1.0);
    let light_local = vec3<f32>(dot(light_dir, r0), dot(light_dir, r1), dot(light_dir, r2));
    let caustic_term = clamp(-dot(n_cornea_local_nm.xy, light_local.xy) * 0.55 + 0.45, 0.0, 1.0);
    let caustic = caustic_term * caustic_term * 0.48 * pupil_mask;
    let iris_irr = diffuse_radiance * (n_dot_l_iris + caustic) * eye_key_visibility
        + vec3<f32>(ambient) * eye_shadow_ao;

    let lit_iris = iris_and_pupil * iris_irr;
    let lit_sclera = sclera_col * sclera_irr;
    let base_eye = mix(lit_sclera, lit_iris, iris_outer_mask);

    // Almond-arched upper/lower eyelids driven by eye-local p_unit.y + blink_left/right.
    let blink = clamp(in.eye_blink, 0.0, 1.0);
    let lid_arch = p_unit.x * p_unit.x * u_eye.eyelid_shape.z * (1.0 - blink);
    let upper_lid_y = mix(u_eye.eyelid_shape.x, 0.02, blink) - lid_arch;
    let lower_lid_y = mix(u_eye.eyelid_shape.y, -0.02, blink) + lid_arch * u_eye.eyelid_shape.w;
    let d_upper = upper_lid_y - p_unit.y;
    let d_lower = p_unit.y - lower_lid_y;

    // Light-elevation-aware upper-eyelid cast shadow + orbital socket AO gradient.
    let lid_cast_reach = mix(0.30, 0.56, clamp(light_local.y * 0.5 + 0.5, 0.0, 1.0));
    let upper_cast_shadow = mix(0.20, 1.0, smoothstep(-0.04, lid_cast_reach + 0.08, d_upper));
    let upper_ao = mix(0.30, 1.0, smoothstep(-0.02, 0.42, d_upper));
    let lower_ao = mix(0.60, 1.0, smoothstep(-0.02, 0.22, d_lower));
    let corner_ao = mix(0.40, 1.0, 1.0 - smoothstep(0.42, 0.94, abs(p_unit.x)));
    let lid_open_mask = smoothstep(-0.025, 0.025, d_upper) * smoothstep(-0.025, 0.025, d_lower);
    // Round 12 socket AO experiment: `iris_shape.w` 0 is legacy; >0 applies
    // an extra upper_ao * corner_ao factor (deeper socket shading).
    let socket_ao_extra = mix(1.0, upper_ao * corner_ao, clamp(u_eye.iris_shape.w, 0.0, 1.0));
    let shadow_gain = upper_cast_shadow
        * upper_ao
        * lower_ao
        * corner_ao
        * mix(0.14, 1.0, lid_open_mask)
        * (1.0 - 0.72 * blink)
        * socket_ao_extra;
    // Warm bounce hue inside the upper-eyelid shadow band prevents muddy gray occlusion.
    let shadow_tint = mix(vec3<f32>(0.88, 0.76, 0.72), vec3<f32>(1.0), upper_cast_shadow);

    // Sharp studio key-light corneal catchlight (dual-lobe GGX 0.025/0.065 + curved softbox).
    let h_vec = safe_norm_eye(light_dir + view_dir, n_cornea_world_nm);
    let n_spec = safe_norm_eye(mix(n_surf_nm, n_cornea_world_nm, max(cornea_dome_blend, iris_outer_mask)), n_surf_nm);
    let n_dot_h = clamp(dot(n_spec, h_vec), 0.0, 1.0);
    let n_dot_l_spec = clamp(dot(n_spec, light_dir), 0.0, 1.0);
    let r_cornea = (1.0 - cornea_ior) / (1.0 + cornea_ior);
    let f0_cornea = r_cornea * r_cornea;
    let fresnel_cornea = fresnel_schlick_eye(dot(h_vec, view_dir), f0_cornea);
    let fresnel_view = fresnel_schlick_eye(dot(n_spec, view_dir), f0_cornea);

    let spec_sharp = ggx_ndf_eye(n_dot_h, 0.025) * fresnel_cornea * n_dot_l_spec * 0.65;
    let spec_halo = ggx_ndf_eye(n_dot_h, 0.065) * fresnel_cornea * n_dot_l_spec * 0.22;

    // Reflected virtual studio softbox gives a crisp readable catchlight across resolutions.
    let r_vec = reflect(-view_dir, n_spec);
    let l_up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(light_dir.y) > 0.92);
    let l_right = safe_norm_eye(cross(l_up_ref, light_dir), vec3<f32>(1.0, 0.0, 0.0));
    let l_up = safe_norm_eye(cross(light_dir, l_right), vec3<f32>(0.0, 1.0, 0.0));
    let r_dot_l = dot(r_vec, light_dir);
    let sb_x = dot(r_vec, l_right) / max(r_dot_l, 0.15);
    let sb_y = dot(r_vec, l_up) / max(r_dot_l, 0.15);
    let sb_dx = abs(sb_x) / 0.080;
    let sb_dy = abs(sb_y) / 0.064;
    let sb_squircle = max(sb_dx, sb_dy) * 0.72 + length(vec2<f32>(sb_dx, sb_dy)) * 0.28;
    let softbox_mask = (1.0 - smoothstep(0.68, 1.0, sb_squircle)) * select(0.0, 1.0, r_dot_l > 0.25);
    let cornea_coat_weight = mix(0.24, 1.0, max(cornea_dome_blend, iris_outer_mask));
    let spec_softbox = softbox_mask * fresnel_view * 34.0 * cornea_coat_weight;

    // Subtle analytic studio sky/ground reflection across the glossy cornea dome.
    let r_local_y = dot(r_vec, r1);
    let env_grad = mix(
        vec3<f32>(0.04, 0.04, 0.05),
        vec3<f32>(0.36, 0.40, 0.46),
        smoothstep(-0.25, 0.65, r_local_y),
    );
    let env_coat = env_grad * fresnel_view * cornea_coat_weight * 0.75 * clamp(u_eye.iris_shape.z, 0.0, 4.0);

    let cornea_specular_gain = clamp(u_eye.iris_shape.z, 0.0, 4.0);
    let spec_cornea = min(spec_sharp + spec_halo + spec_softbox, 24.0) * cornea_specular_gain;
    let spec_lid_mask = lid_open_mask * smoothstep(-0.02, 0.14, d_upper) * (1.0 - 0.85 * blink);

    // Wet tear-line meniscus (IOR = 1.333) hugging the lower eyelid rim (+ thinner upper rim).
    let meniscus_w = clamp(u_eye.tear_meniscus_height, 0.015, 0.25) * (1.0 + 0.40 * blink);
    let dl_n = max(d_lower, 0.0) / meniscus_w;
    let du_n = max(d_upper, 0.0) / (meniscus_w * 0.65);
    let lower_band = exp(-(dl_n * dl_n)) * select(0.0, 1.0, d_lower >= -0.02);
    let upper_band = exp(-(du_n * du_n)) * select(0.0, 1.0, d_upper >= -0.02);
    let tear_band = clamp(lower_band + 0.55 * upper_band, 0.0, 1.0);

    let meniscus_tilt = r1 * ((lower_band * 0.72 - upper_band * 0.48)) + r2 * (0.28 * tear_band);
    let n_tear = safe_norm_eye(n_spec + meniscus_tilt, n_spec);
    let tear_ior = max(u_eye.tear_ior, 1.05);
    let r_tear = (1.0 - tear_ior) / (1.0 + tear_ior);
    let f0_tear = r_tear * r_tear;
    let fresnel_tear = fresnel_schlick_eye(dot(n_tear, view_dir), f0_tear);
    let tear_ndh = clamp(dot(n_tear, h_vec), 0.0, 1.0);
    let spec_tear_ggx = (ggx_ndf_eye(tear_ndh, 0.018) * 0.65 + ggx_ndf_eye(tear_ndh, 0.065) * 0.35)
        * fresnel_tear;
    let tear_gleam = (spec_tear_ggx + fresnel_tear * 0.55) * tear_band * 1.35;
    let spec_tear = min(tear_gleam, 12.0);
    let tear_lid_mask = lid_open_mask * (1.0 - 0.80 * blink);

    let spec_rgb = (vec3<f32>(spec_cornea) * light_radiance + env_coat * max(ambient + 0.35, 0.35)) * spec_lid_mask
        + vec3<f32>(spec_tear) * (light_radiance * 0.75 + vec3<f32>(ambient)) * tear_lid_mask;
    // Specular (corneal catchlight / tear gleam) is deliberately left
    // unshadowed: the key shadow map includes the eyeball itself and is too
    // coarse for the corneal dome; multiplying spec by it erased the catchlight.
    let final_rgb = base_eye * shadow_gain * shadow_tint + spec_rgb;
    return vec4<f32>(clamp(final_rgb, vec3<f32>(0.0), vec3<f32>(32.0)), 1.0);
}
"#;

/// Vertex/fragment shader (`vs_persona_skin_micro`, `fs_persona_skin_micro`,
/// `fs_persona_skin_micro_mrt`, `vs_persona_sss_quad`, `fs_persona_sss_separable`)
/// extending Separable SSS with:
/// - 3×3 Voronoi sweat micro-droplet normal perturbation & aqueous bead specular,
/// - `u32`-packed tight-garment strain/wetness contact indentation & blush,
/// - `oral_jaw_open`-driven oral-cavity AO darkening.
///
/// `fs_persona_skin_micro` keeps single-target forward compatibility (`diffuse + spec`)
/// for `persona_frame_graph.rs`, while `fs_persona_skin_micro_mrt` emits the exact
/// 3-target MRT contract (`diffuse_hdr`, `spec_hdr`, octahedral `depth_optics`)
/// consumed by `fs_persona_sss_separable`.
pub const PERSONA_SKIN_MICRO_WGSL: &str = r#"
struct PersonaSkinFrameUniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    camera_pos_time: vec4<f32>,
    light_dir_intensity: vec4<f32>,
    light_color_sss_scale: vec4<f32>,
    inv_viewport_blur_dir: vec4<f32>,
};

struct SkinWgslUniforms {
    pigment_scatter: vec4<f32>,
    surface_optics: vec4<f32>,
    separable_sss_weights: array<vec4<f32>, 6>,
};

struct PersonaSkinMicroUniforms {
    micro_physiology: vec4<f32>,
    contact_oral_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_frame: PersonaSkinFrameUniforms;
@group(0) @binding(1) var<uniform> u_skin: SkinWgslUniforms;
@group(0) @binding(2) var<uniform> u_micro: PersonaSkinMicroUniforms;
@group(0) @binding(3) var<storage, read> b_skin_optics: array<u32>;
@group(0) @binding(4) var<storage, read> b_garment_contact: array<u32>;

@group(1) @binding(0) var t_skin_irradiance: texture_2d<f32>;
@group(1) @binding(1) var t_skin_depth_optics: texture_2d<f32>;
// Retained at binding 2 for @group(1) layout parity with persona_gpu.rs;
// fs_persona_sss_separable samples exact texels via textureLoad.
@group(1) @binding(2) var s_skin_linear: sampler;
@group(1) @binding(3) var t_skin_specular: texture_2d<f32>;

struct SkinMicroVertexIn {
    @builtin(vertex_index) vid: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
};

struct SkinMicroVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_tangent: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) scatter_thickness: vec2<f32>,
    @location(5) garment_contact: vec4<f32>,
    @location(6) tangent_sign: f32,
};

struct SssQuadOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn unpack_skin_optics_word(packed_word: u32, vertex_idx: u32) -> vec2<f32> {
    let half_shift: u32 = (vertex_idx & 1u) * 16u;
    let half_u16: u32 = (packed_word >> half_shift) & 0xFFFFu;
    let scatter_u8: u32 = half_u16 & 0xFFu;
    let thickness_u8: u32 = (half_u16 >> 8u) & 0xFFu;
    return vec2<f32>(f32(scatter_u8) / 255.0, f32(thickness_u8) / 255.0);
}

fn unpack_garment_contact_u32(packed_word: u32) -> vec4<f32> {
    let strain = f32(packed_word & 0xFFu) / 255.0;
    let wetness = f32((packed_word >> 8u) & 0xFFu) / 255.0;
    let pressure = f32((packed_word >> 16u) & 0xFFu) / 255.0;
    let oral_weight = f32((packed_word >> 24u) & 0xFFu) / 255.0;
    return vec4<f32>(strain, wetness, pressure, oral_weight);
}

fn fract_micro(x: f32) -> f32 {
    return x - floor(x);
}

fn hash21_micro(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract_micro(sin(h) * 43758.547);
}

fn hash22_micro(p: vec2<f32>) -> vec2<f32> {
    let q = vec2<f32>(
        dot(p, vec2<f32>(127.1, 311.7)),
        dot(p, vec2<f32>(269.5, 183.3)),
    );
    return vec2<f32>(
        fract_micro(sin(q.x) * 43758.547),
        fract_micro(sin(q.y) * 43758.547),
    );
}

fn value_noise_micro(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21_micro(i);
    let b = hash21_micro(i + vec2<f32>(1.0, 0.0));
    let c = hash21_micro(i + vec2<f32>(0.0, 1.0));
    let d = hash21_micro(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn eval_pore_relief_micro(uv: vec2<f32>, pore_scale: f32) -> vec3<f32> {
    let freq = max(pore_scale, 0.05) * 140.0;
    let q = uv * freq;
    let eps = 0.25;
    let h0 = value_noise_micro(q) * 0.65 + value_noise_micro(q * 2.3 + vec2<f32>(7.1, 3.7)) * 0.35;
    let hx = value_noise_micro(q + vec2<f32>(eps, 0.0)) * 0.65
        + value_noise_micro((q + vec2<f32>(eps, 0.0)) * 2.3 + vec2<f32>(7.1, 3.7)) * 0.35;
    let hy = value_noise_micro(q + vec2<f32>(0.0, eps)) * 0.65
        + value_noise_micro((q + vec2<f32>(0.0, eps)) * 2.3 + vec2<f32>(7.1, 3.7)) * 0.35;
    return vec3<f32>(((hx - h0) / eps) * 0.14, ((hy - h0) / eps) * 0.14, h0);
}

// 3x3 cellular Voronoi sweat micro-droplets returning [grad_x, grad_y, mask, cap_height].
fn eval_voronoi_sweat_droplets(
    uv: vec2<f32>,
    density: f32,
    sweat_amount: f32,
    time_s: f32,
) -> vec4<f32> {
    if (sweat_amount <= 0.01) {
        return vec4<f32>(0.0);
    }
    let scale = max(density, 8.0);
    let p = uv * scale;
    let cell_base = floor(p);
    let f_pos = p - cell_base;

    var min_dist: f32 = 8.0;
    var best_diff = vec2<f32>(0.0);
    var best_rand: f32 = 0.0;

    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let neighbor = vec2<f32>(f32(dx), f32(dy));
            let cell_id = cell_base + neighbor;
            let rnd = hash22_micro(cell_id);
            let drip = select(0.0, fract_micro(time_s * 0.07 * sweat_amount + rnd.y), rnd.x > 0.62);
            let jitter = vec2<f32>(0.18 + 0.64 * rnd.x, 0.18 + 0.64 * fract_micro(rnd.y + drip));
            let diff = neighbor + jitter - f_pos;
            let d = length(diff);
            if (d < min_dist) {
                min_dist = d;
                best_diff = diff;
                best_rand = rnd.x;
            }
        }
    }

    let drop_radius = mix(0.07, 0.34, clamp(sweat_amount, 0.0, 1.0)) * (0.55 + 0.45 * best_rand);
    let norm_r = min_dist / max(drop_radius, 0.01);
    if (norm_r >= 1.0) {
        return vec4<f32>(0.0);
    }
    let cap_h = sqrt(max(1.0 - norm_r * norm_r, 0.0));
    let mask = smoothstep(1.0, 0.72, norm_r) * clamp(sweat_amount, 0.0, 1.0);
    let grad = (-best_diff / max(drop_radius * cap_h, 0.12)) * 0.38 * mask;
    return vec4<f32>(grad.x, grad.y, mask, cap_h * mask);
}

fn fresnel_schlick_micro(cos_theta: f32, f0: f32) -> f32 {
    let om = 1.0 - clamp(cos_theta, 0.0, 1.0);
    let om2 = om * om;
    return f0 + (1.0 - f0) * (om2 * om2 * om);
}

fn ggx_ndf_micro(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * denom * denom, 1e-5);
}

@vertex
fn vs_persona_skin_micro(in: SkinMicroVertexIn) -> SkinMicroVertexOut {
    let optics_count = arrayLength(&b_skin_optics);
    var optics = vec2<f32>(0.5, 0.5);
    let word_idx = in.vid >> 1u;
    if (word_idx < optics_count) {
        optics = unpack_skin_optics_word(b_skin_optics[word_idx], in.vid);
    }

    let contact_count = arrayLength(&b_garment_contact);
    var contact = vec4<f32>(0.0);
    if (in.vid < contact_count) {
        contact = unpack_garment_contact_u32(b_garment_contact[in.vid]);
    }

    let model_mat3 = mat3x3<f32>(
        u_frame.model[0].xyz,
        u_frame.model[1].xyz,
        u_frame.model[2].xyz,
    );
    let world_n = normalize(model_mat3 * in.normal);
    let world_t = normalize(model_mat3 * in.tangent.xyz);

    // Tight-garment contact indentation displaces soft tissue inward along -normal.
    let indent_depth = max(u_micro.micro_physiology.w, 0.0);
    let indent_amount = contact.x * contact.z * indent_depth;
    let world_pos4 = u_frame.model * vec4<f32>(in.position - in.normal * indent_amount, 1.0);

    var out: SkinMicroVertexOut;
    out.clip_pos = u_frame.view_proj * world_pos4;
    out.world_pos = world_pos4.xyz;
    out.world_normal = world_n;
    out.world_tangent = world_t;
    out.uv = in.uv;
    out.scatter_thickness = optics;
    out.garment_contact = contact;
    out.tangent_sign = in.tangent.w;
    return out;
}

struct SkinMicroShaded {
    diffuse_hdr: vec3<f32>,
    spec_hdr: vec3<f32>,
    linear_view_dist_m: f32,
    local_scatter: f32,
    world_normal: vec3<f32>,
};

struct SkinMicroMrtOut {
    @location(0) diffuse_hdr: vec4<f32>,
    @location(1) spec_hdr: vec4<f32>,
    @location(2) depth_optics: vec4<f32>,
};

fn eval_persona_skin_micro(in: SkinMicroVertexOut) -> SkinMicroShaded {
    let melanin = clamp(u_skin.pigment_scatter.x, 0.0, 1.0);
    let base_flush = clamp(u_skin.pigment_scatter.y, 0.0, 1.0);
    let scatter_radius_mm = max(u_skin.pigment_scatter.z, 0.05);
    let pore_scale = max(u_skin.pigment_scatter.w, 0.05);

    let oil_sheen = clamp(u_skin.surface_optics.x, 0.0, 1.0);
    let base_sweat = clamp(u_skin.surface_optics.y, 0.0, 1.0);
    let freckle_density = clamp(u_skin.surface_optics.z, 0.0, 1.0);
    let ior = max(u_skin.surface_optics.w, 1.01);

    let local_scatter = clamp(in.scatter_thickness.x, 0.0, 1.0);
    let local_thickness = clamp(in.scatter_thickness.y, 0.0, 1.0);

    // Optional 8-band spectral skin optics packed into separable_sss_weights[0..6].w
    // (0.0 on all .w lanes preserves legacy zero-padded shading identically).
    let burley_mfp = vec3<f32>(
        max(u_skin.separable_sss_weights[0].w, 0.0),
        max(u_skin.separable_sss_weights[1].w, 0.0),
        max(u_skin.separable_sss_weights[2].w, 0.0),
    );
    let cyanosis = clamp(u_skin.separable_sss_weights[3].w, 0.0, 1.0);
    let erythema = clamp(u_skin.separable_sss_weights[4].w, 0.0, 1.0);
    let spec_rough = clamp(u_skin.separable_sss_weights[5].w, 0.0, 1.0);
    let has_spectral = (burley_mfp.x > 0.0) || (spec_rough > 0.0);

    let garment_strain = clamp(in.garment_contact.x, 0.0, 1.0);
    let garment_wetness = clamp(in.garment_contact.y, 0.0, 1.0);
    let garment_pressure = clamp(in.garment_contact.z, 0.0, 1.0);
    let oral_weight = clamp(in.garment_contact.w, 0.0, 1.0);

    // Combine global physiological sweat with trapped tight-garment wetness.
    let local_sweat = clamp(base_sweat + garment_wetness * clamp(u_micro.contact_oral_params.y, 0.0, 1.5), 0.0, 1.0);
    let droplet_density = u_micro.micro_physiology.y * max(u_micro.micro_physiology.z, 0.2);
    let time_s = u_micro.contact_oral_params.w;

    let pore = eval_pore_relief_micro(in.uv, pore_scale);
    let droplets = eval_voronoi_sweat_droplets(in.uv, droplet_density, local_sweat, time_s);

    // Contact-band indentation bevel perturbation from tight-garment strain & pressure.
    let contact_indent = garment_strain * garment_pressure;
    let indent_grad = vec2<f32>(dpdx(contact_indent), dpdy(contact_indent));

    let n_base = normalize(in.world_normal);
    let t_base = normalize(in.world_tangent - n_base * dot(n_base, in.world_tangent));
    let b_base = cross(n_base, t_base) * select(1.0, -1.0, in.tangent_sign < 0.0);
    let n_perturbed = normalize(
        n_base
            - t_base * (pore.x + droplets.x + indent_grad.x * 2.5)
            - b_base * (pore.y + droplets.y + indent_grad.y * 2.5),
    );

    let view_dir = normalize(u_frame.camera_pos_time.xyz - in.world_pos);
    let light_dir = normalize(u_frame.light_dir_intensity.xyz);
    let light_radiance = u_frame.light_color_sss_scale.xyz * u_frame.light_dir_intensity.w;

    // Epidermal melanin & freckle absorption.
    let freckle_noise = value_noise_micro(in.uv * 48.0);
    let freckle_mask = smoothstep(1.0 - freckle_density * 0.55, 1.0, freckle_noise);
    let effective_melanin = clamp(melanin + freckle_mask * 0.35 * freckle_density, 0.0, 1.0);
    let melanin_gain = exp(-effective_melanin * vec3<f32>(0.95, 1.75, 2.85));

    // Tight-garment contact blush increases dermal hemoglobin flush along strained bands.
    let contact_blush = clamp(u_micro.contact_oral_params.x, 0.0, 1.5) * garment_strain * (0.35 + 0.65 * garment_pressure);
    let hemoglobin_flush = clamp(base_flush + contact_blush, 0.0, 1.0);

    let thinness = 1.0 - local_thickness;
    let vascular_color = vec3<f32>(0.88, 0.19, 0.16);
    let dermal_base = vec3<f32>(0.76, 0.56, 0.48) * melanin_gain;
    var albedo = mix(dermal_base, vascular_color * melanin_gain, hemoglobin_flush * (0.25 + 0.55 * thinness));
    if (has_spectral) {
        let erythema_tint = vec3<f32>(0.90, 0.21, 0.18) * melanin_gain;
        let cyanosis_tint = vec3<f32>(0.34, 0.28, 0.58) * melanin_gain;
        albedo = mix(albedo, erythema_tint, erythema * (0.18 + 0.32 * thinness));
        albedo = mix(albedo, cyanosis_tint, cyanosis * (0.28 + 0.42 * thinness));
    }

    // 6-tap Separable SSS diffuse wrap & backscatter weighted by Burley MFP when populated.
    let n_dot_l = dot(n_perturbed, light_dir);
    let wrap_base = clamp((n_dot_l + 0.35 * local_scatter) / (1.0 + 0.35 * local_scatter), 0.0, 1.0);
    let has_burley = burley_mfp.x > 0.0;
    let effective_scatter_mm = select(scatter_radius_mm, burley_mfp.x, has_burley);
    let sss_norm = clamp(effective_scatter_mm / 3.0, 0.15, 2.0) * local_scatter;
    let spectral_wrap_rgb = select(
        vec3<f32>(1.0),
        clamp(burley_mfp / max(burley_mfp.x, 1e-4), vec3<f32>(0.20), vec3<f32>(1.0)),
        has_burley,
    );
    var sss_irradiance = vec3<f32>(0.0);
    for (var k: u32 = 0u; k < 6u; k = k + 1u) {
        let tap_w = u_skin.separable_sss_weights[k].rgb;
        let tap_wrap = clamp(
            vec3<f32>(n_dot_l) + vec3<f32>(0.08 * f32(k + 1u) * sss_norm) * spectral_wrap_rgb,
            vec3<f32>(0.0),
            vec3<f32>(1.0),
        );
        sss_irradiance = sss_irradiance + tap_w * mix(vec3<f32>(max(n_dot_l, 0.0)), tap_wrap, 0.72);
    }

    let back_dot = clamp(dot(view_dir, -light_dir + n_base * 0.45), 0.0, 1.0);
    let back_sss = pow(max(back_dot, 1e-5), 2.5) * thinness * hemoglobin_flush * 0.45;
    let back_tint_base = vec3<f32>(0.85, 0.22, 0.14);
    let back_tint = select(
        back_tint_base,
        mix(back_tint_base * (1.0 + 0.35 * erythema), vec3<f32>(0.38, 0.24, 0.62), cyanosis * 0.65),
        has_spectral,
    );
    let diffuse_sss = albedo * (sss_irradiance + back_tint * back_sss + vec3<f32>(0.04) * wrap_base);

    // Oral-cavity AO darkening driven by `oral_jaw_open` + garment contact indentation AO.
    let jaw_open = clamp(u_micro.micro_physiology.x, 0.0, 1.0);
    let oral_ao_strength = clamp(u_micro.contact_oral_params.z, 0.0, 0.98);
    let oral_ao = 1.0 - oral_ao_strength * oral_weight * (0.35 + 0.65 * jaw_open);
    let indent_ao = 1.0 - 0.32 * contact_indent;
    let total_ao = clamp(oral_ao * indent_ao, 0.02, 1.0);

    // Dual-lobe skin/sebum specular + Voronoi sweat micro-droplet aqueous lobe (IOR = 1.333).
    let h_vec = normalize(light_dir + view_dir);
    let n_dot_h = clamp(dot(n_perturbed, h_vec), 0.0, 1.0);
    let n_dot_v = clamp(dot(n_perturbed, view_dir), 1e-4, 1.0);
    let h_dot_v = clamp(dot(h_vec, view_dir), 0.0, 1.0);
    let r_skin = (1.0 - ior) / (1.0 + ior);
    let f0_skin = r_skin * r_skin;
    let r_drop = (1.0 - 1.333) / (1.0 + 1.333);
    let f0_droplet = r_drop * r_drop;
    let fresnel_skin = fresnel_schlick_micro(h_dot_v, f0_skin);
    let fresnel_drop = fresnel_schlick_micro(h_dot_v, f0_droplet);

    let rough_base_legacy = clamp(0.46 - 0.18 * local_sweat + 0.10 * (pore.z - 0.5), 0.10, 0.85);
    let rough_oil_legacy = clamp(0.16 - 0.08 * local_sweat, 0.04, 0.45);
    let has_spec_rough = spec_rough > 0.0;
    let rough_base = select(
        rough_base_legacy,
        clamp(mix(rough_base_legacy, spec_rough + 0.08 * (pore.z - 0.5), 0.75), 0.08, 0.85),
        has_spec_rough,
    );
    let rough_oil = select(
        rough_oil_legacy,
        clamp(mix(rough_oil_legacy, spec_rough * 0.35, 0.65), 0.04, 0.45),
        has_spec_rough,
    );
    let spec_base = ggx_ndf_micro(n_dot_h, rough_base) * fresnel_skin * 0.35;
    let spec_oil = ggx_ndf_micro(n_dot_h, rough_oil) * fresnel_skin * (oil_sheen * 0.65 + local_sweat * 0.85);
    let spec_drop = ggx_ndf_micro(n_dot_h, 0.025) * fresnel_drop * droplets.z * 1.35;
    let specular = vec3<f32>(spec_base + spec_oil + spec_drop) * clamp(n_dot_l, 0.0, 1.0) / max(4.0 * n_dot_v, 0.1);

    let diffuse_hdr = max(diffuse_sss * light_radiance * total_ao, vec3<f32>(0.0));
    let spec_hdr = max(specular * light_radiance * total_ao, vec3<f32>(0.0));
    let linear_view_dist_m = clamp(length(u_frame.camera_pos_time.xyz - in.world_pos), 1e-4, 60000.0);
    return SkinMicroShaded(
        diffuse_hdr,
        spec_hdr,
        linear_view_dist_m,
        local_scatter,
        n_base,
    );
}

@fragment
fn fs_persona_skin_micro(in: SkinMicroVertexOut) -> @location(0) vec4<f32> {
    let s = eval_persona_skin_micro(in);
    return vec4<f32>(s.diffuse_hdr + s.spec_hdr, 1.0);
}

@fragment
fn fs_persona_skin_micro_mrt(in: SkinMicroVertexOut) -> SkinMicroMrtOut {
    let s = eval_persona_skin_micro(in);
    let oct_n = pack_oct_normal(s.world_normal);
    var out: SkinMicroMrtOut;
    out.diffuse_hdr = vec4<f32>(s.diffuse_hdr, s.local_scatter);
    out.spec_hdr = vec4<f32>(s.spec_hdr, 1.0);
    out.depth_optics = vec4<f32>(s.linear_view_dist_m, s.local_scatter, oct_n.x, oct_n.y);
    return out;
}

@vertex
fn vs_persona_sss_quad(@builtin(vertex_index) vid: u32) -> SssQuadOut {
    var out: SssQuadOut;
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 1.0 - (y * 0.5 + 0.5));
    return out;
}

fn pack_oct_normal(n: vec3<f32>) -> vec2<f32> {
    let denom = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = n.xy / denom;
    if (n.z < 0.0) {
        p = (vec2<f32>(1.0) - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
    }
    return p;
}

fn unpack_oct_normal(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let t = max(-v.z, 0.0);
        v.x = v.x + select(t, -t, v.x >= 0.0);
        v.y = v.y + select(t, -t, v.y >= 0.0);
    }
    let l2 = dot(v, v);
    if (l2 > 1e-8) {
        return v * inverseSqrt(l2);
    }
    return vec3<f32>(0.0, 0.0, 1.0);
}

fn unpack_depth_optics_normal(optics: vec4<f32>) -> vec3<f32> {
    return unpack_oct_normal(optics.zw);
}

@fragment
fn fs_persona_sss_separable(in: SssQuadOut) -> @location(0) vec4<f32> {
    let dims = textureDimensions(t_skin_irradiance);
    let max_coord = vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1);
    let center_px = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0, 0), max_coord);

    let center = textureLoad(t_skin_irradiance, center_px, 0);
    let is_vert_pass = u_frame.inv_viewport_blur_dir.w > 0.5;
    let spec = select(
        vec3<f32>(0.0),
        textureLoad(t_skin_specular, center_px, 0).rgb,
        is_vert_pass,
    );
    let center_optics = textureLoad(t_skin_depth_optics, center_px, 0);
    if (center_optics.g <= 0.001 || center_optics.r <= 0.0001) {
        return vec4<f32>(center.rgb + spec, center.a);
    }

    let center_z = center_optics.r;
    let center_n = unpack_depth_optics_normal(center_optics);
    let dist_scale = clamp(0.65 / max(center_z, 0.12), 0.25, 2.5);
    let scatter_scale = clamp(u_skin.pigment_scatter.z * 0.5, 0.0, 4.0)
        * center_optics.g
        * dist_scale;
    let blur_dir = u_frame.inv_viewport_blur_dir.zw;
    // Reject cross-edge bleeding across >= 8-12 mm geometric discontinuities (5 cm -> ~1.2e-4).
    let depth_sharpness = 180.0;

    var accum = center.rgb * u_skin.separable_sss_weights[0].rgb;
    var weight_sum = u_skin.separable_sss_weights[0].rgb;

    var offsets = array<f32, 5>(0.75, 1.5, 2.5, 3.75, 5.25);
    for (var k: u32 = 1u; k < 6u; k = k + 1u) {
        let w = u_skin.separable_sss_weights[k].rgb;
        let off_f = blur_dir * (offsets[k - 1u] * scatter_scale);
        let step_px = vec2<i32>(round(off_f));
        if (step_px.x == 0 && step_px.y == 0) {
            continue;
        }

        let pos_px = center_px + step_px;
        if (pos_px.x >= 0 && pos_px.y >= 0 && pos_px.x <= max_coord.x && pos_px.y <= max_coord.y) {
            let pos_optics = textureLoad(t_skin_depth_optics, pos_px, 0);
            let pos_mask = step(0.001, pos_optics.g) * step(0.0001, pos_optics.r);
            let pos_dz = exp(-abs(pos_optics.r - center_z) * depth_sharpness);
            let pos_n = unpack_depth_optics_normal(pos_optics);
            let pos_ndot = max(dot(pos_n, center_n), 0.0);
            let w_pos = w * (0.5 * pos_mask * pos_dz * pos_ndot * pos_ndot);
            let s_pos = textureLoad(t_skin_irradiance, pos_px, 0).rgb;
            accum = accum + s_pos * w_pos;
            weight_sum = weight_sum + w_pos;
        }

        let neg_px = center_px - step_px;
        if (neg_px.x >= 0 && neg_px.y >= 0 && neg_px.x <= max_coord.x && neg_px.y <= max_coord.y) {
            let neg_optics = textureLoad(t_skin_depth_optics, neg_px, 0);
            let neg_mask = step(0.001, neg_optics.g) * step(0.0001, neg_optics.r);
            let neg_dz = exp(-abs(neg_optics.r - center_z) * depth_sharpness);
            let neg_n = unpack_depth_optics_normal(neg_optics);
            let neg_ndot = max(dot(neg_n, center_n), 0.0);
            let w_neg = w * (0.5 * neg_mask * neg_dz * neg_ndot * neg_ndot);
            let s_neg = textureLoad(t_skin_irradiance, neg_px, 0).rgb;
            accum = accum + s_neg * w_neg;
            weight_sum = weight_sum + w_neg;
        }
    }

    let diffused = accum / max(weight_sum, vec3<f32>(1e-4));
    let blended = mix(center.rgb, diffused, clamp(u_frame.light_color_sss_scale.w, 0.0, 1.0));
    return vec4<f32>(blended + spec, center.a);
}
"#;

/// Compute shader (`@compute @workgroup_size(64)`) running a degree-4
/// **Chebyshev-KAN** Clenshaw recurrence (`T_0..T_4`) for muscle/fat sliding
/// and fascia bulge (`~38 KB` footprint vs `MLDeformer` `180 MB`).
pub const PERSONA_KAN_FASCIA_WGSL: &str = r#"
struct PersonaKanFasciaUniforms {
    vertex_count: u32,
    input_dim: u32,
    hidden_dim: u32,
    output_dim: u32,
    bulge_gain: f32,
    slide_gain: f32,
    poisson_ratio: f32,
    fat_damping: f32,
};

struct FasciaVertexIn {
    position: vec4<f32>,
    normal: vec4<f32>,
    tangent: vec4<f32>,
    muscle_indices: vec4<u32>,
    muscle_weights: vec4<f32>,
    fascia_props: vec4<f32>,
};

struct FasciaVertexOut {
    position: vec4<f32>,
    normal: vec4<f32>,
    tangent: vec4<f32>,
    deform_telemetry: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_kan: PersonaKanFasciaUniforms;
@group(0) @binding(1) var<storage, read> b_kan_weights: array<f32>;
@group(0) @binding(2) var<storage, read> b_joint_inputs: array<f32>;
@group(0) @binding(3) var<storage, read_write> b_fascia_modes: array<f32>;
@group(0) @binding(4) var<storage, read> b_fascia_vertices_in: array<FasciaVertexIn>;
@group(0) @binding(5) var<storage, read_write> b_fascia_vertices_out: array<FasciaVertexOut>;

var<workgroup> wg_hidden: array<f32, 64>;

// Degree-4 Chebyshev-KAN Clenshaw backward recurrence (T_0..T_4).
fn eval_chebyshev_deg4_clenshaw(edge_base: u32, x: f32) -> f32 {
    let xc = clamp(x, -1.0, 1.0);
    let two_x = 2.0 * xc;
    let c0 = b_kan_weights[edge_base];
    let c1 = b_kan_weights[edge_base + 1u];
    let c2 = b_kan_weights[edge_base + 2u];
    let c3 = b_kan_weights[edge_base + 3u];
    let c4 = b_kan_weights[edge_base + 4u];

    let b4 = c4;
    let b3 = fma(two_x, b4, c3);
    let b2 = fma(two_x, b3, c2 - b4);
    let b1 = fma(two_x, b2, c1 - b3);
    return fma(xc, b1, c0 - b2);
}

fn kan_finite_f32(v: f32) -> f32 {
    return select(0.0, v, (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u);
}

fn safe_normalize_fascia(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let vf = vec3<f32>(kan_finite_f32(v.x), kan_finite_f32(v.y), kan_finite_f32(v.z));
    let len = length(vf);
    if ((bitcast<u32>(len) & 0x7f800000u) != 0x7f800000u && len > 1e-6) {
        return vf / len;
    }
    return fallback;
}

@compute @workgroup_size(64)
fn cs_kan_fascia_eval(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let in_dim = u_kan.input_dim;
    let hid_dim_raw = u_kan.hidden_dim;
    let hid_dim = min(hid_dim_raw, 64u);
    let out_dim = u_kan.output_dim;

    let l1_bias_off: u32 = hid_dim_raw * in_dim * 5u;
    let l2_edges_off: u32 = l1_bias_off + hid_dim_raw;
    let l2_bias_off: u32 = l2_edges_off + out_dim * hid_dim_raw * 5u;

    if (lid < hid_dim && in_dim > 0u) {
        var h_sum: f32 = kan_finite_f32(b_kan_weights[l1_bias_off + lid]);
        for (var i: u32 = 0u; i < in_dim; i = i + 1u) {
            let edge_base = (lid * in_dim + i) * 5u;
            let x_raw = kan_finite_f32(b_joint_inputs[i]);
            let x_bounded = x_raw / sqrt(1.0 + x_raw * x_raw);
            h_sum = h_sum + eval_chebyshev_deg4_clenshaw(edge_base, x_bounded);
        }
        let h_safe = kan_finite_f32(h_sum);
        wg_hidden[lid] = h_safe / sqrt(1.0 + h_safe * h_safe);
    }
    workgroupBarrier();

    let out_idx = gid.x;
    if (out_idx >= out_dim || hid_dim == 0u || in_dim == 0u) {
        return;
    }

    var o_sum: f32 = kan_finite_f32(b_kan_weights[l2_bias_off + out_idx]);
    for (var h: u32 = 0u; h < hid_dim; h = h + 1u) {
        let edge_base = l2_edges_off + (out_idx * hid_dim_raw + h) * 5u;
        o_sum = o_sum + eval_chebyshev_deg4_clenshaw(edge_base, wg_hidden[h]);
    }
    b_fascia_modes[out_idx] = kan_finite_f32(o_sum);
}

@compute @workgroup_size(64)
fn cs_kan_fascia_deform(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u_kan.vertex_count) {
        return;
    }

    let v = b_fascia_vertices_in[idx];
    let n = safe_normalize_fascia(v.normal.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let t_raw = v.tangent.xyz - n * dot(n, v.tangent.xyz);
    let t = safe_normalize_fascia(t_raw, vec3<f32>(1.0, 0.0, 0.0));
    let bitangent = cross(n, t) * select(1.0, -1.0, v.tangent.w < 0.0);

    let mode_count = u_kan.output_dim;
    var bulge_acc: f32 = 0.0;
    var slide_u_acc: f32 = 0.0;
    var slide_v_acc: f32 = 0.0;

    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let w = v.muscle_weights[k];
        let base_mode = v.muscle_indices[k] * 3u;
        if (w > 1e-6 && base_mode + 2u < mode_count) {
            bulge_acc = bulge_acc + w * b_fascia_modes[base_mode];
            slide_u_acc = slide_u_acc + w * b_fascia_modes[base_mode + 1u];
            slide_v_acc = slide_v_acc + w * b_fascia_modes[base_mode + 2u];
        }
    }

    let fascia_stiffness = clamp(v.fascia_props.x, 0.0, 2.0);
    let fat_thickness = clamp(v.fascia_props.y, 0.0, 2.0);
    let bulge_falloff = clamp(v.fascia_props.z, 0.0, 2.0);
    let slide_mobility = clamp(v.fascia_props.w, 0.0, 2.0);

    // Subcutaneous fat damps sharp fascia ridges; deep fascia stiffness restricts sliding.
    let fat_damping = 1.0 / (1.0 + max(u_kan.fat_damping, 0.0) * fat_thickness);
    let bulge_disp = bulge_acc * u_kan.bulge_gain * fascia_stiffness * bulge_falloff * fat_damping;

    let slide_scale = u_kan.slide_gain * slide_mobility * (0.25 + 0.75 * fat_thickness) / (1.0 + 0.5 * fascia_stiffness);
    let slide_u = slide_u_acc * slide_scale;
    let slide_v = slide_v_acc * slide_scale;

    let poisson_expand = -u_kan.poisson_ratio * bulge_disp;
    let displaced_pos = v.position.xyz
        + n * bulge_disp
        + t * (slide_u + poisson_expand * 0.25)
        + bitangent * (slide_v + poisson_expand * 0.25);

    let n_tilted = safe_normalize_fascia(
        n - t * (slide_u * 0.45) - bitangent * (slide_v * 0.45),
        n,
    );
    let t_tilted = safe_normalize_fascia(t - n_tilted * dot(n_tilted, t), t);
    let tension = abs(bulge_disp) + length(vec2<f32>(slide_u, slide_v));

    b_fascia_vertices_out[idx] = FasciaVertexOut(
        vec4<f32>(displaced_pos, 1.0),
        vec4<f32>(n_tilted, 0.0),
        vec4<f32>(t_tilted, v.tangent.w),
        vec4<f32>(bulge_disp, slide_u, slide_v, tension),
    );
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::util::DeviceExt;

    #[test]
    fn eye_shape_uniform_defaults_match_the_legacy_shading() {
        let defaults = PersonaEyeUniforms::default();
        assert_eq!(defaults.eyelid_shape, [0.62, -0.54, 0.24, 0.65]);
        assert_eq!(defaults.iris_shape, [0.0, 0.44, 1.0, 0.0]);
        assert!(PERSONA_EYE_WGSL.contains("eyelid_shape: vec4<f32>"));
        assert!(PERSONA_EYE_WGSL.contains("iris_shape: vec4<f32>"));
        assert!(PERSONA_EYE_WGSL.contains("u_eye.iris_shape.y * collarette_band"));
        assert!(PERSONA_EYE_WGSL.contains("iris_rim_darkening"));
        assert!(PERSONA_EYE_WGSL.contains("cornea_specular_gain"));
        assert_eq!(defaults.shadow_strength, [0.0; 4]);
        assert_eq!(defaults.shadow_view_proj, [[0.0; 4]; 4]);
        assert_eq!(defaults.iris_detail_controls, [0.0; 4]);
        assert_eq!(defaults.iris_authored_primary, [0.0; 4]);
        assert_eq!(defaults.iris_authored_blend, [0.0; 4]);
        assert_eq!(defaults.iris_authored_shape, [0.0; 4]);
        assert!(PERSONA_EYE_WGSL.contains("iris_detail_controls: vec4<f32>"));
        assert!(PERSONA_EYE_WGSL.contains("iris_authored_primary: vec4<f32>"));
        assert!(PERSONA_EYE_WGSL.contains("detail_crypt_occlusion"));
        assert!(PERSONA_EYE_WGSL.contains("shadow_view_proj: mat4x4<f32>"));
        assert!(PERSONA_EYE_WGSL.contains("@group(0) @binding(3) var t_eye_shadow_map"));
        assert!(PERSONA_EYE_WGSL.contains("textureSampleCompareLevel(t_eye_shadow_map"));
        assert!(PERSONA_EYE_WGSL.contains("fn sample_eye_key_shadow_pcf"));
        assert!(PERSONA_EYE_WGSL.contains("eye_shadow_ao"));
    }

    #[test]
    fn gpu_uniforms_and_structs_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<PersonaEyeUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<PersonaEyeUniforms>(), 464);
        assert_eq!(std::mem::size_of::<PersonaSkinMicroUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<PersonaSkinMicroUniforms>(), 32);
        assert_eq!(std::mem::size_of::<PersonaKanFasciaUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<PersonaKanFasciaUniforms>(), 32);
        assert_eq!(std::mem::size_of::<PersonaFasciaVertexInGpu>() % 16, 0);
        assert_eq!(std::mem::size_of::<PersonaFasciaVertexOutGpu>() % 16, 0);

        let eye = PersonaEyeUniforms::default();
        assert!((eye.cornea_ior - 1.376).abs() < 1e-6);
        assert!((eye.tear_ior - 1.333).abs() < 1e-6);

        let phys = PhysiologicalSkinState {
            eye_blink_left: 0.75,
            eye_blink_right: 0.25,
            pupil_dilation: 0.9,
            oral_jaw_open: 0.8,
            exertion_sweat: 0.6,
            ..Default::default()
        };
        let eye_from_phys = PersonaEyeUniforms::from_physiological(&phys, [0.15, 0.55, 0.35]);
        assert!((eye_from_phys.blink_left - 0.75).abs() < 1e-6);
        assert!((eye_from_phys.blink_right - 0.25).abs() < 1e-6);
        assert!((eye_from_phys.pupil_dilation - 0.9).abs() < 1e-6);

        let micro = PersonaSkinMicroUniforms::from_physiological(&phys, 1.25);
        assert!((micro.micro_physiology[0] - 0.8).abs() < 1e-6);
        assert!((micro.contact_oral_params[3] - 1.25).abs() < 1e-6);
    }

    #[test]
    fn tight_garment_contact_u32_pack_roundtrip() {
        let vertices = [
            TightGarmentContactVertex {
                strain: 0.0,
                wetness: 0.25,
                contact_pressure: 0.5,
                oral_cavity_weight: 1.0,
            },
            TightGarmentContactVertex {
                strain: 0.85,
                wetness: 0.60,
                contact_pressure: 0.90,
                oral_cavity_weight: 0.0,
            },
            TightGarmentContactVertex {
                strain: -0.4,
                wetness: 1.5,
                contact_pressure: f32::NAN,
                oral_cavity_weight: 0.33,
            },
        ];

        let packed = pack_tight_garment_contact_u32(&vertices);
        let unpacked = unpack_tight_garment_contact_u32(&packed);
        assert_eq!(unpacked.len(), vertices.len());

        assert!((unpacked[0].strain - 0.0).abs() <= 0.5 / 255.0 + 1e-6);
        assert!((unpacked[0].wetness - 0.25).abs() <= 0.5 / 255.0 + 1e-6);
        assert!((unpacked[0].contact_pressure - 0.5).abs() <= 0.5 / 255.0 + 1e-6);
        assert!((unpacked[0].oral_cavity_weight - 1.0).abs() <= 0.5 / 255.0 + 1e-6);

        assert!((unpacked[1].strain - 0.85).abs() <= 0.5 / 255.0 + 1e-6);
        assert!((unpacked[1].wetness - 0.60).abs() <= 0.5 / 255.0 + 1e-6);
        assert!((unpacked[1].contact_pressure - 0.90).abs() <= 0.5 / 255.0 + 1e-6);
        assert!((unpacked[1].oral_cavity_weight - 0.0).abs() <= 0.5 / 255.0 + 1e-6);

        assert_eq!(unpacked[2].strain, 0.0);
        assert_eq!(unpacked[2].wetness, 1.0);
        assert_eq!(unpacked[2].contact_pressure, 0.0);
        assert!((unpacked[2].oral_cavity_weight - 0.33).abs() <= 0.5 / 255.0 + 1e-6);
    }

    #[test]
    fn chebyshev_kan_clenshaw_matches_t0_t4_and_footprint() {
        let model = ChebyshevKanFasciaModel::new_anatomical_default();
        let bytes = model.footprint_bytes();
        assert_eq!(bytes, KAN_FASCIA_WEIGHT_BYTES);
        assert!(
            (36_000..=42_000).contains(&bytes),
            "Chebyshev-KAN fascia footprint ({bytes} B) must be ~38 KB"
        );
        assert!(
            ML_DEFORMER_BASELINE_BYTES / bytes > 4_000,
            "must remain >4,000x smaller than 180 MB MLDeformer baseline"
        );

        let coeffs = [0.25, -0.4, 0.75, -0.15, 0.6];
        for sample in [-1.0_f32, -0.7, -0.25, 0.0, 0.35, 0.8, 1.0] {
            let t0 = 1.0_f32;
            let t1 = sample;
            let t2 = 2.0 * sample * sample - 1.0;
            let t3 = 4.0 * sample.powi(3) - 3.0 * sample;
            let t4 = 8.0 * sample.powi(4) - 8.0 * sample * sample + 1.0;
            let direct =
                coeffs[0] * t0 + coeffs[1] * t1 + coeffs[2] * t2 + coeffs[3] * t3 + coeffs[4] * t4;
            let clenshaw = eval_chebyshev_deg4_clenshaw(coeffs, sample);
            assert!(
                (direct - clenshaw).abs() < 1e-5,
                "Clenshaw T_0..T_4 mismatch at x={sample}: direct={direct}, clenshaw={clenshaw}"
            );
        }
    }

    #[test]
    fn wgpu_naga_compiles_eye_skin_micro_and_kan_fascia_shaders() {
        assert!(PERSONA_EYE_WGSL.contains("fn vs_persona_eye"));
        assert!(PERSONA_EYE_WGSL.contains("fn vs_persona_eye_mesh"));
        assert!(PERSONA_EYE_WGSL.contains("fn fs_persona_eye"));
        assert!(PERSONA_EYE_WGSL.contains("fn intersect_cornea_sphere"));
        assert!(PERSONA_EYE_WGSL.contains("t_eye_albedo"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("fn vs_persona_skin_micro"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("struct SkinMicroShaded"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("struct SkinMicroMrtOut"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("fn eval_persona_skin_micro"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("fn fs_persona_skin_micro"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("fn fs_persona_skin_micro_mrt"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("pack_oct_normal(s.world_normal)"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("fn eval_voronoi_sweat_droplets"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("fn unpack_garment_contact_u32"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("u_skin.separable_sss_weights[0].w"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("u_skin.separable_sss_weights[3].w"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("u_skin.separable_sss_weights[4].w"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("u_skin.separable_sss_weights[5].w"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("fn pack_oct_normal"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("fn unpack_oct_normal"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("var t_skin_specular: texture_2d<f32>"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("textureLoad(t_skin_depth_optics"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("let depth_sharpness = 180.0;"));
        assert!(PERSONA_SKIN_MICRO_WGSL.contains("let is_vert_pass = u_frame.inv_viewport_blur_dir.w > 0.5;"));
        assert!(PERSONA_KAN_FASCIA_WGSL.contains("@compute @workgroup_size(64)"));
        assert!(PERSONA_KAN_FASCIA_WGSL.contains("fn eval_chebyshev_deg4_clenshaw"));
        assert!(PERSONA_KAN_FASCIA_WGSL.contains("fn cs_kan_fascia_eval"));
        assert!(PERSONA_KAN_FASCIA_WGSL.contains("fn cs_kan_fascia_deform"));

        let render_device = crate::WgpuRenderDevice::new_or_fallback();
        if cfg!(target_os = "macos") {
            assert!(
                render_device.device().is_some(),
                "macOS Metal hardware device must be available for WGSL validation"
            );
        }

        let Some(device) = render_device.device() else {
            return;
        };
        let queue = render_device
            .queue()
            .expect("queue must exist alongside device");

        // 1. Validate shader module Naga compilation for all 3 WGSL modules.
        for (label, wgsl) in [
            ("persona_eye_wgsl", PERSONA_EYE_WGSL),
            ("persona_skin_micro_wgsl", PERSONA_SKIN_MICRO_WGSL),
            ("persona_kan_fascia_wgsl", PERSONA_KAN_FASCIA_WGSL),
        ] {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let _sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let err = pollster::block_on(scope.pop());
            assert!(
                err.is_none(),
                "{label} failed wgpu/Naga validation: {err:?}"
            );
        }

        // 2. Validate RenderPipeline and ComputePipeline creation on live device (Metal).
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let vertex_attrs = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x2,
            3 => Float32x4
        ];

        let eye_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("persona_eye_module"),
            source: wgpu::ShaderSource::Wgsl(PERSONA_EYE_WGSL.into()),
        });
        let _eye_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("persona_eye_pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &eye_sm,
                entry_point: Some("vs_persona_eye"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 48,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &vertex_attrs,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &eye_sm,
                entry_point: Some("fs_persona_eye"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::TextureFormat::Rgba16Float.into())],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let skin_micro_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("persona_skin_micro_module"),
            source: wgpu::ShaderSource::Wgsl(PERSONA_SKIN_MICRO_WGSL.into()),
        });
        let _skin_micro_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("persona_skin_micro_pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &skin_micro_sm,
                entry_point: Some("vs_persona_skin_micro"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 48,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &vertex_attrs,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &skin_micro_sm,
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
        let _skin_micro_mrt_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("persona_skin_micro_mrt_pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &skin_micro_sm,
                entry_point: Some("vs_persona_skin_micro"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 48,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &vertex_attrs,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &skin_micro_sm,
                entry_point: Some("fs_persona_skin_micro_mrt"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::TextureFormat::Rgba16Float.into()),
                    Some(wgpu::TextureFormat::Rgba16Float.into()),
                    Some(wgpu::TextureFormat::Rgba16Float.into()),
                ],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let _sss_blur_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("persona_skin_micro_sss_blur_pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &skin_micro_sm,
                entry_point: Some("vs_persona_sss_quad"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &skin_micro_sm,
                entry_point: Some("fs_persona_sss_separable"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::TextureFormat::Rgba16Float.into())],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let kan_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("persona_kan_fascia_module"),
            source: wgpu::ShaderSource::Wgsl(PERSONA_KAN_FASCIA_WGSL.into()),
        });
        let kan_eval_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("persona_kan_fascia_eval_pipeline"),
            layout: None,
            module: &kan_sm,
            entry_point: Some("cs_kan_fascia_eval"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let kan_deform_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("persona_kan_fascia_deform_pipeline"),
            layout: None,
            module: &kan_sm,
            entry_point: Some("cs_kan_fascia_deform"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let pipe_err = pollster::block_on(scope.pop());
        assert!(
            pipe_err.is_none(),
            "persona_skin_eye_gpu pipeline creation failed: {pipe_err:?}"
        );

        // 3. Execute live Metal GPU dispatch of Chebyshev-KAN fascia eval + vertex deform
        //    and assert GPU-vs-CPU parity.
        let model = ChebyshevKanFasciaModel::new_anatomical_default();
        let joint_inputs: Vec<f32> = (0..model.input_dim)
            .map(|i| ((i as f32) * 0.23 - 1.1).sin())
            .collect();
        let cpu_modes = model.evaluate_modes_cpu(&joint_inputs);

        let verts_in = vec![
            PersonaFasciaVertexInGpu {
                position: [0.1, 1.45, 0.08, 1.0],
                normal: [0.0, 0.0, 1.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                muscle_indices: [0, 1, 2, 3],
                muscle_weights: [0.7, 0.3, 0.0, 0.0],
                fascia_props: [1.0, 0.5, 1.0, 1.0],
            },
            PersonaFasciaVertexInGpu {
                position: [-0.15, 1.25, 0.10, 1.0],
                normal: [0.0, 1.0, 0.0, 0.0],
                tangent: [0.0, 0.0, 1.0, 1.0],
                muscle_indices: [3, 4, 0, 0],
                muscle_weights: [0.6, 0.4, 0.0, 0.0],
                fascia_props: [0.8, 1.2, 0.9, 1.1],
            },
        ];

        let uniforms = model.uniforms(verts_in.len() as u32);
        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kan_fascia_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let w_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kan_fascia_weights"),
            contents: bytemuck::cast_slice(&model.packed_weights),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let j_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kan_fascia_inputs"),
            contents: bytemuck::cast_slice(&joint_inputs),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let modes_size = (model.output_dim * std::mem::size_of::<f32>()) as u64;
        let m_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kan_fascia_modes"),
            size: modes_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let v_in_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kan_fascia_verts_in"),
            contents: bytemuck::cast_slice(&verts_in),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let v_out_size = (verts_in.len() * std::mem::size_of::<PersonaFasciaVertexOutGpu>()) as u64;
        let v_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kan_fascia_verts_out"),
            size: v_out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let eval_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kan_eval_bg"),
            layout: &kan_eval_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: j_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: m_buf.as_entire_binding(),
                },
            ],
        });
        let deform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kan_deform_bg"),
            layout: &kan_deform_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: m_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: v_in_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: v_out_buf.as_entire_binding(),
                },
            ],
        });

        let modes_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kan_modes_readback"),
            size: modes_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let verts_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kan_verts_readback"),
            size: v_out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let exec_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("kan_fascia_exec_encoder"),
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("kan_fascia_eval_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&kan_eval_pipe);
            cpass.set_bind_group(0, &eval_bg, &[]);
            cpass.dispatch_workgroups((model.output_dim as u32).div_ceil(64), 1, 1);
        }
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("kan_fascia_deform_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&kan_deform_pipe);
            cpass.set_bind_group(0, &deform_bg, &[]);
            cpass.dispatch_workgroups((verts_in.len() as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&m_buf, 0, &modes_read, 0, modes_size);
        encoder.copy_buffer_to_buffer(&v_out_buf, 0, &verts_read, 0, v_out_size);
        queue.submit(Some(encoder.finish()));

        let exec_err = pollster::block_on(exec_scope.pop());
        assert!(
            exec_err.is_none(),
            "KAN fascia GPU dispatch error: {exec_err:?}"
        );

        let gpu_modes: Vec<f32> =
            map_buffer_read_pod_vec_checked(device, &modes_read, cpu_modes.len())
                .expect("Idle-safe KAN fascia modes readback must succeed");
        assert_eq!(gpu_modes.len(), cpu_modes.len());
        for (idx, (&g, &c)) in gpu_modes.iter().zip(cpu_modes.iter()).enumerate() {
            assert!(
                (g - c).abs() < 1e-4,
                "GPU-vs-CPU KAN fascia mode[{idx}] mismatch: gpu={g}, cpu={c}"
            );
        }

        let gpu_verts: Vec<PersonaFasciaVertexOutGpu> =
            map_buffer_read_pod_vec_checked(device, &verts_read, verts_in.len())
                .expect("Idle-safe KAN fascia verts readback must succeed");
        assert_eq!(gpu_verts.len(), verts_in.len());
        assert!(
            gpu_verts.iter().any(|v| v.deform_telemetry[3] > 1e-5),
            "KAN fascia deformation must produce non-zero muscle bulge/sliding telemetry"
        );
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct TestMeshVertex32 {
        position: [f32; 3],
        normal: [f32; 3],
        uv: [f32; 2],
    }

    fn build_uv_eye_sphere(
        stacks: u32,
        slices: u32,
        radius: f32,
    ) -> (Vec<PersonaEyeVertexGpu>, Vec<TestMeshVertex32>, Vec<u32>) {
        let mut tangent_verts = Vec::new();
        let mut mesh_verts = Vec::new();
        let mut indices = Vec::new();

        for stack in 0..=stacks {
            let v = stack as f32 / stacks as f32;
            let phi = v * std::f32::consts::PI;
            let y = phi.cos();
            let sin_phi = phi.sin();
            for slice in 0..=slices {
                let u = slice as f32 / slices as f32;
                let theta = u * std::f32::consts::TAU;
                // Center u=0.5 along +Z (anterior gaze).
                let x = sin_phi * (theta - std::f32::consts::PI).sin();
                let z = sin_phi * (theta - std::f32::consts::PI).cos();
                let tx = (theta - std::f32::consts::PI).cos();
                let tz = -(theta - std::f32::consts::PI).sin();

                tangent_verts.push(PersonaEyeVertexGpu {
                    position: [x * radius, y * radius, z * radius],
                    normal: [x, y, z],
                    uv: [u, v],
                    tangent: [tx, 0.0, tz, 1.0],
                });
                mesh_verts.push(TestMeshVertex32 {
                    position: [x * radius, y * radius, z * radius],
                    normal: [x, y, z],
                    uv: [u, v],
                });
            }
        }

        let stride = slices + 1;
        for stack in 0..stacks {
            for slice in 0..slices {
                let i0 = stack * stride + slice;
                let i1 = i0 + 1;
                let i2 = (stack + 1) * stride + slice;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }

        (tangent_verts, mesh_verts, indices)
    }

    fn render_eye_hdr_f32(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        eye_pass: &PersonaEyeGpuPass,
        uniforms: &PersonaEyeUniforms,
        layout: PersonaEyeVertexLayout,
        vbuf: &wgpu::Buffer,
        ibuf: &wgpu::Buffer,
        index_count: u32,
        albedo_view: Option<&wgpu::TextureView>,
        size: u32,
    ) -> Vec<[f32; 4]> {
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_eye_hdr_color"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_eye_depth"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let u_buf = eye_pass.create_uniform_buffer(device, uniforms);
        let bg = eye_pass.create_bind_group(device, &u_buf, albedo_view);

        // Rgba16Float = 8 bytes/pixel; pad row bytes to wgpu's 256-byte alignment.
        let unpadded_bpr = size * 8;
        let padded_bpr = unpadded_bpr.div_ceil(256) * 256;
        let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_eye_readback"),
            size: (padded_bpr * size) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test_eye_encoder"),
        });
        eye_pass.render_eye_submesh_into_hdr(
            &mut encoder,
            &color_view,
            &depth_view,
            Some(wgpu::Color::BLACK),
            layout,
            &bg,
            vbuf,
            ibuf,
            index_count,
            1,
        );
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &read_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(size),
                },
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "PersonaEyeGpuPass render validation failed: {err:?}"
        );

        map_buffer_read_checked(device, &read_buf, |mapped| {
            let expected = (padded_bpr * size) as usize;
            if mapped.len() < expected {
                return Err(PersonaReadbackError::SizeMismatch {
                    expected,
                    actual: mapped.len(),
                });
            }
            let mut pixels = Vec::with_capacity((size * size) as usize);
            for y in 0..size {
                let row = (y * padded_bpr) as usize;
                for x in 0..size {
                    let off = row + (x * 8) as usize;
                    let r = crate::gpu_scratch::f16_bits_to_f32(u16::from_le_bytes([
                        mapped[off],
                        mapped[off + 1],
                    ]));
                    let g = crate::gpu_scratch::f16_bits_to_f32(u16::from_le_bytes([
                        mapped[off + 2],
                        mapped[off + 3],
                    ]));
                    let b = crate::gpu_scratch::f16_bits_to_f32(u16::from_le_bytes([
                        mapped[off + 4],
                        mapped[off + 5],
                    ]));
                    let a = crate::gpu_scratch::f16_bits_to_f32(u16::from_le_bytes([
                        mapped[off + 6],
                        mapped[off + 7],
                    ]));
                    pixels.push([r, g, b, a]);
                }
            }
            Ok(pixels)
        })
        .expect("Idle-safe eye HDR readback must succeed")
    }

    fn luma(px: [f32; 4]) -> f32 {
        0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]
    }

    fn sample_region_mean_luma(
        pixels: &[[f32; 4]],
        size: u32,
        half_frustum_y: f32,
        x0: f32,
        x1: f32,
        y0: f32,
        y1: f32,
    ) -> f32 {
        let mut sum = 0.0_f32;
        let mut count = 0_u32;
        for py in 0..size {
            let ndc_y = 1.0 - (py as f32 + 0.5) / size as f32 * 2.0;
            let wy = ndc_y * half_frustum_y;
            if wy < y0 || wy > y1 {
                continue;
            }
            for px in 0..size {
                let ndc_x = (px as f32 + 0.5) / size as f32 * 2.0 - 1.0;
                let wx = ndc_x * half_frustum_y;
                if wx < x0 || wx > x1 {
                    continue;
                }
                let p = pixels[(py * size + px) as usize];
                if p[3] > 0.5 {
                    sum += luma(p);
                    count += 1;
                }
            }
        }
        assert!(
            count > 0,
            "region [{x0},{x1}]x[{y0},{y1}] had zero rendered eye pixels"
        );
        sum / count as f32
    }

    #[test]
    fn eye_gpu_pass_renders_catchlight_lid_shadow_and_pupil_dilation() {
        let render_device = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (render_device.device(), render_device.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "Metal hardware device required on macOS"
            );
            return;
        };

        let eye_pass =
            PersonaEyeGpuPass::new(device, queue).expect("PersonaEyeGpuPass must compile cleanly");

        let size = 128_u32;
        let (tangent_verts, mesh_verts, indices) = build_uv_eye_sphere(36, 48, 1.0);
        let tangent_vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_eye_tangent_vbuf"),
            contents: bytemuck::cast_slice(&tangent_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let mesh_vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_eye_mesh32_vbuf"),
            contents: bytemuck::cast_slice(&mesh_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_eye_ibuf"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let cam_z = 4.0_f32;
        let fov_deg = 36.0_f32;
        let mut cam =
            crate::PerspectiveCamera3D::new(bevy_math::Vec3::new(0.0, 0.0, cam_z), fov_deg, 1.0);
        cam.near = 0.5;
        cam.far = 20.0;
        cam.look_at(bevy_math::Vec3::ZERO, bevy_math::Vec3::Y);
        let half_frustum_y = cam_z * (fov_deg.to_radians() * 0.5).tan();

        let base_uniforms = PersonaEyeUniforms {
            view_proj: cam.view_projection_matrix().to_cols_array_2d(),
            model: PersonaEyeUniforms::model_matrix(
                bevy_math::Vec3::ZERO,
                1.0,
                bevy_math::Quat::IDENTITY,
            ),
            camera_pos_time: [0.0, 0.0, cam_z, 0.0],
            light_dir_intensity: [0.4, 0.8, 0.45, 2.5],
            light_color_ambient: [1.0, 0.98, 0.95, 0.14],
            pupil_dilation: 0.0,
            blink_left: 0.0,
            blink_right: 0.0,
            ..Default::default()
        };

        // 1. Constricted pupil (0.0) using Tangent48 layout.
        let img_constricted = render_eye_hdr_f32(
            device,
            queue,
            &eye_pass,
            &base_uniforms,
            PersonaEyeVertexLayout::Tangent48,
            &tangent_vbuf,
            &ibuf,
            indices.len() as u32,
            None,
            size,
        );
        assert!(
            img_constricted
                .iter()
                .all(|p| p.iter().all(|c| c.is_finite())),
            "rendered HDR eye pixels must all be finite (no NaN/Inf)"
        );

        // Region checks adjusted slightly for front-surface projection at z ~ 0.85..1.0.
        let eye_covered = img_constricted.iter().filter(|p| p[3] > 0.5).count();
        assert!(
            eye_covered > 1_000,
            "eye sphere must fill viewport center, got {eye_covered} px"
        );

        let mid_sclera_luma = sample_region_mean_luma(
            &img_constricted,
            size,
            half_frustum_y,
            0.58,
            0.78,
            -0.10,
            0.10,
        );
        let upper_lid_luma = sample_region_mean_luma(
            &img_constricted,
            size,
            half_frustum_y,
            -0.22,
            0.22,
            0.58,
            0.72,
        );
        let peak_luma = img_constricted
            .iter()
            .filter(|p| p[3] > 0.5)
            .map(|&p| luma(p))
            .fold(0.0_f32, f32::max);
        let lower_meniscus_luma = sample_region_mean_luma(
            &img_constricted,
            size,
            half_frustum_y,
            -0.25,
            0.25,
            -0.68,
            -0.52,
        );

        // (a) Bright corneal catchlight peak exists and pops sharply above mid-sclera.
        assert!(
            peak_luma > 2.0 && peak_luma > mid_sclera_luma * 4.0,
            "expected sharp HDR corneal catchlight peak: peak={peak_luma:.3}, mid_sclera={mid_sclera_luma:.3}"
        );
        // (b) Upper-eyelid cast shadow & socket AO band is measurably darker than mid-sclera.
        assert!(
            upper_lid_luma < mid_sclera_luma * 0.65,
            "expected upper-eyelid shadow darker than mid-sclera: upper_lid={upper_lid_luma:.3}, mid_sclera={mid_sclera_luma:.3}"
        );
        assert!(
            lower_meniscus_luma.is_finite() && lower_meniscus_luma > 0.02,
            "expected visible finite tear-line meniscus luminance, got {lower_meniscus_luma:.3}"
        );

        // (c) Pupil dilation changes central iris/pupil disk luminance measurably.
        let mut dilated_uniforms = base_uniforms;
        dilated_uniforms.pupil_dilation = 1.0;
        let img_dilated = render_eye_hdr_f32(
            device,
            queue,
            &eye_pass,
            &dilated_uniforms,
            PersonaEyeVertexLayout::Tangent48,
            &tangent_vbuf,
            &ibuf,
            indices.len() as u32,
            None,
            size,
        );
        let center_constricted = sample_region_mean_luma(
            &img_constricted,
            size,
            half_frustum_y,
            -0.22,
            0.22,
            -0.22,
            0.22,
        );
        let center_dilated =
            sample_region_mean_luma(&img_dilated, size, half_frustum_y, -0.22, 0.22, -0.22, 0.22);
        assert!(
            center_dilated < center_constricted * 0.65,
            "dilating pupil must darken central iris/pupil region: constricted={center_constricted:.4}, dilated={center_dilated:.4}"
        );

        // (d) Optional t_eye_albedo texture blends seamlessly with procedural shading.
        let albedo_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_eye_custom_albedo"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let green_bytes: Vec<u8> = [20_u8, 220, 40, 255].repeat(16);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &albedo_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &green_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(16),
                rows_per_image: Some(4),
            },
            wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
        );
        let albedo_view = albedo_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let img_textured = render_eye_hdr_f32(
            device,
            queue,
            &eye_pass,
            &base_uniforms,
            PersonaEyeVertexLayout::Tangent48,
            &tangent_vbuf,
            &ibuf,
            indices.len() as u32,
            Some(&albedo_view),
            size,
        );
        let avg_green_minus_red = |img: &[[f32; 4]]| {
            let mut sum = 0.0_f32;
            let mut cnt = 0_u32;
            for p in img.iter().filter(|p| p[3] > 0.5) {
                sum += p[1] - p[0];
                cnt += 1;
            }
            sum / cnt.max(1) as f32
        };
        let gr_proc = avg_green_minus_red(&img_constricted);
        let gr_tex = avg_green_minus_red(&img_textured);
        assert!(
            gr_tex > gr_proc + 0.05,
            "binding t_eye_albedo must measurably shift rendered eye color: proc={gr_proc:.4}, textured={gr_tex:.4}"
        );

        // (f) blink_left darkens exposed mid-sclera substantially.
        let mut blinked_uniforms = base_uniforms;
        blinked_uniforms.blink_left = 0.6;
        let img_blinked = render_eye_hdr_f32(
            device,
            queue,
            &eye_pass,
            &blinked_uniforms,
            PersonaEyeVertexLayout::Tangent48,
            &tangent_vbuf,
            &ibuf,
            indices.len() as u32,
            None,
            size,
        );
        let blink_sclera_luma =
            sample_region_mean_luma(&img_blinked, size, half_frustum_y, 0.58, 0.78, -0.10, 0.10);
        assert!(
            blink_sclera_luma < mid_sclera_luma * 0.50,
            "blink_left=0.6 must darken mid-sclera: open={mid_sclera_luma:.4}, blink={blink_sclera_luma:.4}"
        );

        // (e) Mesh32 zero-copy layout matches Tangent48 output pixel-for-pixel.
        let img_mesh32 = render_eye_hdr_f32(
            device,
            queue,
            &eye_pass,
            &base_uniforms,
            PersonaEyeVertexLayout::Mesh32,
            &mesh_vbuf,
            &ibuf,
            indices.len() as u32,
            None,
            size,
        );
        let max_diff = img_constricted
            .iter()
            .zip(img_mesh32.iter())
            .map(|(a, b)| {
                (a[0] - b[0])
                    .abs()
                    .max((a[1] - b[1]).abs())
                    .max((a[2] - b[2]).abs())
            })
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "Mesh32 and Tangent48 eye pipelines must match, max_diff={max_diff}"
        );
    }

    #[test]
    fn persona_readback_atomic_u8_self_unmap_races_and_alignment_safe_pod() {
        use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

        // 1. Race interleaving A: caller abandons on poll error BEFORE callback fires, then late Ok(()) arrives -> callback self-unmaps exactly once.
        let state = AtomicU8::new(MAP_STATE_PENDING);
        let unmaps = AtomicUsize::new(0);
        let (tx, rx) = std::sync::mpsc::channel();
        let drain = abandon_or_drain_map(&state, &rx);
        assert!(drain.is_err());
        deliver_map_async_result(&state, &tx, Ok(()), || {
            unmaps.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(unmaps.load(Ordering::SeqCst), 1);

        // 2. Race interleaving B: caller abandons BEFORE callback fires, then late Err(_) arrives -> must NOT unmap.
        let state = AtomicU8::new(MAP_STATE_PENDING);
        let unmaps = AtomicUsize::new(0);
        let (tx, rx) = std::sync::mpsc::channel();
        let drain = abandon_or_drain_map(&state, &rx);
        assert!(drain.is_err());
        deliver_map_async_result(&state, &tx, Err("cancelled".to_string()), || {
            unmaps.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(unmaps.load(Ordering::SeqCst), 0);

        // 3. Race interleaving C: callback wins BEFORE caller abandons on poll error -> abandon drains Ok(Ok(())) and complete_mapped_read unmaps exactly once.
        let state = AtomicU8::new(MAP_STATE_PENDING);
        let cb_unmaps = AtomicUsize::new(0);
        let caller_unmaps = AtomicUsize::new(0);
        let (tx, rx) = std::sync::mpsc::channel();
        deliver_map_async_result(&state, &tx, Ok(()), || {
            cb_unmaps.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(cb_unmaps.load(Ordering::SeqCst), 0);
        let drain = abandon_or_drain_map(&state, &rx);
        assert_eq!(drain, Ok(Ok(())));
        let res: Result<(), PersonaReadbackError> = complete_mapped_read(
            Err("device lost".to_string()),
            drain,
            || Ok(&[][..]),
            |_| Ok(()),
            || {
                caller_unmaps.fetch_add(1, Ordering::SeqCst);
            },
        );
        assert_eq!(
            res,
            Err(PersonaReadbackError::PollFailed("device lost".to_string()))
        );
        assert_eq!(caller_unmaps.load(Ordering::SeqCst), 1);

        // 4. Alignment-safe Pod copy from deliberately unaligned slice (&buf[1..]) + short-buffer guard.
        let src: [f32; 4] = [1.25, -2.5, 3.75, 4.0];
        let mut unaligned = vec![0xAAu8; 1 + std::mem::size_of::<[f32; 4]>()];
        unaligned[1..].copy_from_slice(bytemuck::bytes_of(&src));
        let decoded: [f32; 4] = copy_pod_from_bytes(&unaligned[1..]).unwrap();
        assert_eq!(decoded, src);
        let decoded_vec: Vec<f32> = copy_pod_vec_from_bytes(&unaligned[1..], 4).unwrap();
        assert_eq!(decoded_vec, src.to_vec());
        assert_eq!(
            copy_pod_from_bytes::<[f32; 4]>(&unaligned[1..5]),
            Err(PersonaReadbackError::SizeMismatch {
                expected: 16,
                actual: 4,
            })
        );
    }

    #[test]
    fn persona_kan_fascia_strict_webgpu_limits_default_and_non_finite_guard() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            return;
        };
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("persona_strict_webgpu_limits_dev"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            }))
        else {
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _eye_pass = PersonaEyeGpuPass::new(&device, &queue)
            .expect("PersonaEyeGpuPass must compile on strict Limits::default()");
        let kan_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("strict_persona_kan_fascia_module"),
            source: wgpu::ShaderSource::Wgsl(PERSONA_KAN_FASCIA_WGSL.into()),
        });
        let kan_eval_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("strict_kan_eval_pipe"),
            layout: None,
            module: &kan_sm,
            entry_point: Some("cs_kan_fascia_eval"),
            compilation_options: Default::default(),
            cache: None,
        });
        let kan_deform_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("strict_kan_deform_pipe"),
            layout: None,
            module: &kan_sm,
            entry_point: Some("cs_kan_fascia_deform"),
            compilation_options: Default::default(),
            cache: None,
        });

        let model = ChebyshevKanFasciaModel::new_anatomical_default();
        let mut poisoned_inputs: Vec<f32> = (0..model.input_dim)
            .map(|i| ((i as f32) * 0.23 - 1.1).sin())
            .collect();
        if poisoned_inputs.len() >= 3 {
            poisoned_inputs[0] = f32::NAN;
            poisoned_inputs[1] = f32::INFINITY;
            poisoned_inputs[2] = f32::NEG_INFINITY;
        }
        let cpu_modes = model.evaluate_modes_cpu(&poisoned_inputs);
        assert!(
            cpu_modes.iter().all(|v| v.is_finite()),
            "CPU KAN fascia modes must be finite on poisoned inputs"
        );

        let verts_in = vec![PersonaFasciaVertexInGpu {
            position: [0.1, 1.45, 0.08, 1.0],
            normal: [f32::NAN, 0.0, 1.0, 0.0],
            tangent: [f32::INFINITY, 0.0, 0.0, 1.0],
            muscle_indices: [0, 1, 2, 3],
            muscle_weights: [0.7, 0.3, 0.0, 0.0],
            fascia_props: [1.0, 0.5, 1.0, 1.0],
        }];
        let uniforms = model.uniforms(verts_in.len() as u32);
        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strict_kan_u"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let w_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strict_kan_w"),
            contents: bytemuck::cast_slice(&model.packed_weights),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let j_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strict_kan_j"),
            contents: bytemuck::cast_slice(&poisoned_inputs),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let modes_size = (model.output_dim * std::mem::size_of::<f32>()) as u64;
        let m_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strict_kan_m"),
            size: modes_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let v_in_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strict_kan_vin"),
            contents: bytemuck::cast_slice(&verts_in),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let v_out_size = (verts_in.len() * std::mem::size_of::<PersonaFasciaVertexOutGpu>()) as u64;
        let v_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strict_kan_vout"),
            size: v_out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let eval_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("strict_kan_eval_bg"),
            layout: &kan_eval_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: w_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: j_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: m_buf.as_entire_binding() },
            ],
        });
        let deform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("strict_kan_deform_bg"),
            layout: &kan_deform_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: m_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: v_in_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: v_out_buf.as_entire_binding() },
            ],
        });
        let modes_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strict_kan_m_read"),
            size: modes_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let verts_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strict_kan_v_read"),
            size: v_out_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut cpass = encoder.begin_compute_pass(&Default::default());
            cpass.set_pipeline(&kan_eval_pipe);
            cpass.set_bind_group(0, &eval_bg, &[]);
            cpass.dispatch_workgroups((model.output_dim as u32).div_ceil(64), 1, 1);
        }
        {
            let mut cpass = encoder.begin_compute_pass(&Default::default());
            cpass.set_pipeline(&kan_deform_pipe);
            cpass.set_bind_group(0, &deform_bg, &[]);
            cpass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&m_buf, 0, &modes_read, 0, modes_size);
        encoder.copy_buffer_to_buffer(&v_out_buf, 0, &verts_read, 0, v_out_size);
        queue.submit(Some(encoder.finish()));

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "Strict wgpu::Limits::default Persona KAN fascia validation failed: {err:?}"
        );

        let gpu_modes: Vec<f32> =
            map_buffer_read_pod_vec_checked(&device, &modes_read, cpu_modes.len())
                .expect("strict Limits::default KAN modes readback must succeed");
        assert!(gpu_modes.iter().all(|v| v.is_finite()));
        for (idx, (&g, &c)) in gpu_modes.iter().zip(cpu_modes.iter()).enumerate() {
            assert!(
                (g - c).abs() < 1e-4,
                "strict poisoned GPU-vs-CPU mode[{idx}] mismatch: gpu={g}, cpu={c}"
            );
        }

        let gpu_verts: Vec<PersonaFasciaVertexOutGpu> =
            map_buffer_read_pod_vec_checked(&device, &verts_read, verts_in.len())
                .expect("strict Limits::default KAN verts readback must succeed");
        assert!(gpu_verts.iter().all(|v| {
            v.position.iter().all(|c| c.is_finite())
                && v.normal.iter().all(|c| c.is_finite())
                && v.tangent.iter().all(|c| c.is_finite())
                && v.deform_telemetry.iter().all(|c| c.is_finite())
        }));
    }
}

#[cfg(test)]
const MAP_STATE_PENDING: u8 = 0;
#[cfg(test)]
const MAP_STATE_ABANDONED: u8 = 1;
#[cfg(test)]
const MAP_STATE_COMPLETED: u8 = 2;

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PersonaReadbackError {
    PollFailed(String),
    ChannelDisconnected,
    MapFailed(String),
    MappedRangeFailed(String),
    SizeMismatch { expected: usize, actual: usize },
}

#[cfg(test)]
pub(crate) fn copy_pod_from_bytes<T: bytemuck::Pod + bytemuck::Zeroable>(
    bytes: &[u8],
) -> Result<T, PersonaReadbackError> {
    let expected = std::mem::size_of::<T>();
    if bytes.len() < expected {
        return Err(PersonaReadbackError::SizeMismatch {
            expected,
            actual: bytes.len(),
        });
    }
    let mut out = T::zeroed();
    bytemuck::bytes_of_mut(&mut out).copy_from_slice(&bytes[..expected]);
    Ok(out)
}

#[cfg(test)]
pub(crate) fn copy_pod_vec_from_bytes<T: bytemuck::Pod + bytemuck::Zeroable>(
    bytes: &[u8],
    count: usize,
) -> Result<Vec<T>, PersonaReadbackError> {
    let expected = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(PersonaReadbackError::SizeMismatch {
            expected: usize::MAX,
            actual: bytes.len(),
        })?;
    if bytes.len() < expected {
        return Err(PersonaReadbackError::SizeMismatch {
            expected,
            actual: bytes.len(),
        });
    }
    let mut out = vec![T::zeroed(); count];
    if expected > 0 {
        bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(&bytes[..expected]);
    }
    Ok(out)
}

#[cfg(test)]
fn deliver_map_async_result(
    state: &std::sync::atomic::AtomicU8,
    tx: &std::sync::mpsc::Sender<Result<(), String>>,
    res: Result<(), String>,
    unmap: impl FnOnce(),
) {
    let prev = state.swap(MAP_STATE_COMPLETED, std::sync::atomic::Ordering::AcqRel);
    if prev == MAP_STATE_ABANDONED {
        if res.is_ok() {
            unmap();
        }
    } else {
        let _ = tx.send(res);
    }
}

#[cfg(test)]
fn abandon_or_drain_map(
    state: &std::sync::atomic::AtomicU8,
    rx: &std::sync::mpsc::Receiver<Result<(), String>>,
) -> Result<Result<(), String>, std::sync::mpsc::RecvError> {
    let prev = state.swap(MAP_STATE_ABANDONED, std::sync::atomic::Ordering::AcqRel);
    if prev == MAP_STATE_COMPLETED {
        rx.recv()
    } else {
        Err(std::sync::mpsc::RecvError)
    }
}

#[cfg(test)]
fn complete_mapped_read<T, B: AsRef<[u8]>>(
    poll_res: Result<(), String>,
    recv_res: Result<Result<(), String>, std::sync::mpsc::RecvError>,
    get_range: impl FnOnce() -> Result<B, String>,
    read_fn: impl FnOnce(&[u8]) -> Result<T, PersonaReadbackError>,
    unmap: impl FnOnce(),
) -> Result<T, PersonaReadbackError> {
    if let Err(poll_err) = poll_res {
        if matches!(recv_res, Ok(Ok(()))) {
            unmap();
        }
        return Err(PersonaReadbackError::PollFailed(poll_err));
    }
    match recv_res {
        Ok(Ok(())) => {
            let decoded = match get_range() {
                Ok(view) => read_fn(view.as_ref()),
                Err(e) => Err(PersonaReadbackError::MappedRangeFailed(e)),
            };
            unmap();
            decoded
        }
        Ok(Err(e)) => Err(PersonaReadbackError::MapFailed(e)),
        Err(_) => Err(PersonaReadbackError::ChannelDisconnected),
    }
}

#[cfg(test)]
pub(crate) fn map_buffer_read_checked<T>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    read_fn: impl FnOnce(&[u8]) -> Result<T, PersonaReadbackError>,
) -> Result<T, PersonaReadbackError> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    let state = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(MAP_STATE_PENDING));
    let state_cb = std::sync::Arc::clone(&state);
    let buf_cb = buffer.clone();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        deliver_map_async_result(
            &state_cb,
            &tx,
            res.map_err(|e| format!("{e:?}")),
            || buf_cb.unmap(),
        );
    });
    let poll_res = device
        .poll(wgpu::PollType::wait_indefinitely())
        .map(|_| ())
        .map_err(|e| format!("{e:?}"));
    let recv_res = if poll_res.is_ok() {
        rx.recv()
    } else {
        abandon_or_drain_map(&state, &rx)
    };
    complete_mapped_read(
        poll_res,
        recv_res,
        || slice.get_mapped_range().map_err(|e| format!("{e:?}")),
        read_fn,
        || buffer.unmap(),
    )
}

#[cfg(test)]
pub(crate) fn map_buffer_read_pod_checked<T: bytemuck::Pod + bytemuck::Zeroable>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
) -> Result<T, PersonaReadbackError> {
    map_buffer_read_checked(device, buffer, copy_pod_from_bytes::<T>)
}

#[cfg(test)]
pub(crate) fn map_buffer_read_pod_vec_checked<T: bytemuck::Pod + bytemuck::Zeroable>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<T>, PersonaReadbackError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    map_buffer_read_checked(device, buffer, |bytes| copy_pod_vec_from_bytes::<T>(bytes, count))
}
