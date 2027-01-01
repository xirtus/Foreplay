// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Wave 2 Unified Hardware `wgpu` 30 HDR Rendering Pipeline & Live `.gdshader` Material Builder
//! (`MPL-2.0`, zero `unsafe`).
//!
//! Wires all Wave 1 GPU subsystems together with `WgpuRenderDevice`'s Clustered Forward+ HDR/CSM
//! pipeline into a cohesive, cached multi-pass renderer ([`UnifiedSceneRenderer`] +
//! [`WgpuRenderDevice::render_scene_unified_hdr`]):
//! - [`PipelineCacheRegistry`] (`pipeline_cache.rs`): caches & deduplicates every unified render,
//!   compute, and compiled `.gdshader` material PSO.
//! - [`MaskedOcclusionRasterizer`] (`occlusion_cull.rs`): hierarchical frustum + masked software
//!   occlusion culling before geometry submission.
//! - [`MultiMeshIndirectGpu`] (`multimesh_indirect.rs`): GPU compute frustum/distance/LOD culling
//!   followed by live hardware `draw_indexed_indirect` into the unified G-buffer & shadow atlas.
//! - [`ClusteredDecalsInput`] / [`evaluate_clustered_decals_gpu`] (`clustered_decals.rs`): 3D
//!   clustered OBB decal projection modulating G-buffer albedo, normal, ORM, and emission prior to
//!   Clustered Forward+ lighting.
//! - Clustered Forward+ 3D light binning + 4-Split PSSM/CSM + Spot/Omni Shadow Atlas +
//!   Box-Projected `ReflectionProbe` PMREM + `SDFClipmapGI` + `LightmapShVolume` +
//!   Baked [`LightmapBakeOutput`] L1 SH & [`TetrahedralProbeVolume`] SH9 (`lightmapper_bake.rs`).
//! - Live `.gdshader` material compilation & execution via [`compile_gdshader_for_wgpu_material`].
//! - [`step_advanced_particles_gpu`] (`gpu_particles_advanced.rs`): GPU attractors, colliders,
//!   sub-emitters, and billboard/ribbon trail rendering into linear HDR with TAA reactive marking.
//! - [`HiZDepthPyramid`] + Visibility-Bitmask GTAO/SSIL + Hi-Z SSR (`screen_space_gi.rs`).
//! - Dual-pass Separable [`SubsurfaceScattering`] (`subsurface_taa.rs`).
//! - Froxel [`VolumetricFogInput`] / [`evaluate_volumetric_fog_gpu`] (`volumetric_fog.rs`).
//! - [`TemporalAA`] (5-tap Catmull-Rom + YCoCg variance clipping + reactive mask + RCAS)
//!   (`subsurface_taa.rs`) followed by GPU HDR Exposure + AgX/ACES/Neutral Tonemap Resolve.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use bevy_math::{Mat4, Vec2, Vec3};
use bytemuck::{Pod, Zeroable};

mod authored_grooms;
use authored_grooms::AuthoredGroomPass;
pub use authored_grooms::UnifiedAuthoredGroomDraw;
mod imported_material;
pub use imported_material::{ImportedImage, ImportedPbrTextures};
use imported_material::{ImportedMaterialCache, ImportedMaterialLayout};
mod transparent_material;
use transparent_material::TransparentMaterialPass;

use crate::clustered_decals::{
    ClusteredDecalSurface, ClusteredDecalsGpuRunner, ClusteredDecalsInput, ClusteredDecalsOutput,
    DecalClusterConfig, DecalTextureAtlas, PbrDecalDesc,
};
use crate::clustered_lighting::{
    CLUSTER_BINNING_COMPUTE_WGSL, CSM_CASCADE_COUNT, ClusterAabb, ClusteredLight3D,
    GpuClusterUniforms, GpuClusteredLight, GpuCsmCascade, GpuShadowEntry, GpuTonemapUniforms,
    TONEMAP_RESOLVE_WGSL, apply_exposure_and_tonemap_cpu, build_clustered_lights_and_shadow_plan,
    f16_bits_to_f32,
};
use crate::gpu_particles_advanced::{
    AdvancedParticleSimInput, AdvancedParticleSimOutput, AdvancedParticlesGpuRunner,
    ParticleCompactionMetrics, ParticleCompactionReadback, ParticleResidencyMetrics,
    ParticleSpawnMetrics,
};
use crate::gpu_scratch::{
    CachedTexture2D, ComputeBinding, FNV1A_64_OFFSET, GpuAllocMetrics, GpuBufferPool,
    GpuStagingRing, StagingFlushStats, Texture2DKey, align_up_u32, bgl_buffer, bgl_sampler,
    bgl_texture, bgl_uniform_dynamic, copy_mapped_bytes_into, copy_mapped_pod_into,
    create_compute_bgl, create_texture_2d, encode_compute_pass, fnv1a_bytes, fnv1a_mix_u64,
    linearize_depth_ndc as linearize_depth_core, map_and_wait_read_buffers,
    pack_rgba32f_to_rgba16f_bytes_into, write_texture_2d,
};
use crate::lightmapper_bake::{
    LightmapBakeOutput, LightmapSh1Texel, Sh9Probe, TetrahedralProbeVolume,
};
use crate::multimesh_indirect::{
    MultiMesh3D, MultiMeshCullResult, MultiMeshCullUniforms, MultiMeshIndirectGpu,
    cull_multimesh_cpu,
};
use crate::occlusion_cull::{MaskedOcclusionRasterizer, OccluderInstance3D, OcclusionCullStats};
use crate::pipeline::Frustum;
use crate::pipeline_cache::{
    ColorTargetKey, ComputePipelineBlueprint, ComputePipelineKey, DepthStencilKey,
    OwnedVertexBufferLayout, PipelineCacheConfig, PipelineCacheRegistry, PipelineCacheStats,
    PrimitiveStateKey, RenderPipelineBlueprint, RenderPipelineKey,
};
use crate::rays_house::pipeline::RayPipeline;
use crate::rays_house::{RayBackendKind, RaysHouseSurface};
use crate::screen_space_gi::{
    ScreenSpaceGiConfig, ScreenSpaceGiInput, ScreenSpaceGiOutput, ScreenSpaceGiSurface,
    SsgiGpuRunner,
};
use crate::shader::{
    CompileOptions, CompiledShader, ShaderType, UniformType, compile_gdshader_with_options,
};
use crate::subsurface_taa::{
    SssGpuRunner, SssProfile, SssSurfacePixel, SubsurfaceScatteringConfig,
    SubsurfaceScatteringInput, SubsurfaceScatteringOutput, TaaGpuRunner, TemporalAaConfig,
    TemporalAaInput, TemporalAaOutput,
};
use crate::volumetric_fog::{
    FogLightDesc, FogVolumeDesc, FroxelGridConfig, VolumetricFogGpuRunner, VolumetricFogInput,
    VolumetricFogOutput,
};
use crate::wgpu_backend::{
    HardwareBonePalette, HardwareDrawItem3D, HardwareLightType, HardwareSceneConfig,
    HardwareVertex3D, RenderHardwareError, WgpuFrameTelemetry, WgpuRenderDevice,
};
use crate::zero_copy_viewport::ZeroCopyViewportBridge;
use crate::{CanvasVertex2D, PerspectiveCamera3D};

mod gaussian_depth;
use gaussian_depth::GaussianDepthResolve;

// ============================================================================
// 1. Live `.gdshader` -> `WgpuRenderDevice` Material Pipeline Builder
// ============================================================================

/// 3D vertex layout expected by compiled Godot 4 `shader_type spatial` WGSL shaders
/// (`position`, `normal`, `uv`, `color`, `tangent`, `uv2`, 72 bytes stride).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, Pod, Zeroable)]
pub struct GdShaderVertex3D {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub tangent: [f32; 4],
    pub uv2: [f32; 2],
}

const _: () = assert!(std::mem::size_of::<GdShaderVertex3D>() == 72);

impl GdShaderVertex3D {
    /// Convert a standard [`HardwareVertex3D`] into a [`GdShaderVertex3D`] with an orthonormal tangent.
    #[must_use]
    pub fn from_hardware_vertex(v: &HardwareVertex3D) -> Self {
        let n = Vec3::from_array(v.normal).normalize_or_zero();
        let ref_axis = if n.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
        let t = ref_axis.cross(n).normalize_or_zero();
        let t = if t.length_squared() > 1e-6 {
            t
        } else {
            Vec3::X
        };
        Self {
            position: v.position,
            normal: v.normal,
            uv: v.uv,
            color: v.color,
            tangent: [t.x, t.y, t.z, 1.0],
            uv2: v.uv,
        }
    }

    /// Owned vertex buffer layout matching `gdshader/wgsl_emit.rs` `ShaderType::Spatial`.
    #[must_use]
    pub fn owned_vertex_layout() -> OwnedVertexBufferLayout {
        OwnedVertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: vec![
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 24,
                    shader_location: 2,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 32,
                    shader_location: 3,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 48,
                    shader_location: 4,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 64,
                    shader_location: 5,
                },
            ],
        }
    }
}

/// GPU light entry matching `SPATIAL_SCENE_UNIFORMS_WGSL::SceneLight`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, Default, Pod, Zeroable)]
pub struct GdShaderSceneLight {
    pub position_type: [f32; 4],
    pub direction_range: [f32; 4],
    pub color_energy: [f32; 4],
    pub spot_params: [f32; 4],
}

/// GPU scene uniform buffer matching `SPATIAL_SCENE_UNIFORMS_WGSL::SceneUniforms` (`@binding(1)`).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, Pod, Zeroable)]
pub struct GdShaderSpatialSceneUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub view: [[f32; 4]; 4],
    pub inv_view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub inv_proj: [[f32; 4]; 4],
    pub model: [[f32; 4]; 4],
    pub camera_pos: [f32; 3],
    pub time: f32,
    pub viewport_size: [f32; 2],
    pub light_count: u32,
    pub _pad0: u32,
    pub ambient_color: [f32; 4],
    pub lights: [GdShaderSceneLight; 8],
}

const _: () = assert!(std::mem::size_of::<GdShaderSpatialSceneUniforms>() == 944);

impl GdShaderSpatialSceneUniforms {
    /// Populate `SceneUniforms` from the active camera, model transform, viewport size, and lights.
    #[must_use]
    pub fn from_scene(
        camera: &PerspectiveCamera3D,
        proj_override: Option<Mat4>,
        model: Mat4,
        viewport_size: [f32; 2],
        time: f32,
        ambient_color: [f32; 4],
        lights: &[ClusteredLight3D],
    ) -> Self {
        let view = camera.view_matrix();
        let proj = proj_override.unwrap_or_else(|| camera.projection_matrix());
        let view_proj = proj * view;
        let mut packed_lights = [GdShaderSceneLight::default(); 8];
        let count = lights.len().min(8);
        for (i, l) in lights.iter().take(count).enumerate() {
            let ltype = match l.light_type {
                HardwareLightType::Directional => 0.0,
                HardwareLightType::Point => 1.0,
                HardwareLightType::Spot => 2.0,
            };
            let dir = Vec3::from_array(l.direction).normalize_or_zero();
            packed_lights[i] = GdShaderSceneLight {
                position_type: [l.position[0], l.position[1], l.position[2], ltype],
                direction_range: [dir.x, dir.y, dir.z, l.range.max(0.1)],
                color_energy: [l.color[0], l.color[1], l.color[2], l.energy],
                spot_params: [
                    l.inner_cone_angle_rad.cos(),
                    l.outer_cone_angle_rad.cos(),
                    0.0,
                    1.0, // shadow/visibility factor read by `gd_compute_light_vec_and_atten`
                ],
            };
        }
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            inv_view: view.inverse().to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            inv_proj: proj.inverse().to_cols_array_2d(),
            model: model.to_cols_array_2d(),
            camera_pos: camera.position.to_array(),
            time,
            viewport_size,
            light_count: count as u32,
            _pad0: 0,
            ambient_color,
            lights: packed_lights,
        }
    }
}

/// Typed uniform value override for a compiled `.gdshader` material.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum GdShaderUniformValue {
    Float(f32),
    Int(i32),
    Uint(u32),
    Bool(bool),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    Mat4([[f32; 4]; 4]),
}

/// Material uniform overrides and optional RGBA8 2D textures bound to a `.gdshader` draw call.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GdShaderMaterialParams {
    pub uniforms: BTreeMap<String, GdShaderUniformValue>,
    /// Optional `RGBA8` texture payloads keyed by sampler uniform name `(width, height, rgba8)`.
    pub textures_rgba8: BTreeMap<String, (u32, u32, Vec<u8>)>,
}

impl GdShaderMaterialParams {
    /// Insert a scalar or vector uniform override by name.
    #[must_use]
    pub fn with_uniform(mut self, name: impl Into<String>, value: GdShaderUniformValue) -> Self {
        self.uniforms.insert(name.into(), value);
        self
    }

    /// Attach an `RGBA8` 2D texture for a `sampler2D` uniform.
    #[must_use]
    pub fn with_texture_rgba8(
        mut self,
        name: impl Into<String>,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
    ) -> Self {
        self.textures_rgba8
            .insert(name.into(), (width, height, rgba8));
        self
    }
}

/// Compiled `.gdshader` hardware material pipeline cached inside [`PipelineCacheRegistry`].
#[derive(Debug)]
pub struct CompiledWgpuMaterialPipeline {
    pub compiled: CompiledShader,
    pub pipeline: Arc<wgpu::RenderPipeline>,
    pub pipeline_key: RenderPipelineKey,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub material_ubo_size: u64,
    pub layout_hash: u64,
}

impl CompiledWgpuMaterialPipeline {
    /// Pack a std140-aligned `MaterialUniforms` byte buffer matching `compiled.ubo_layout`
    /// and `compiled.uniforms` byte offsets, applying declared `.gdshader` defaults first and
    /// then any caller overrides in `params`.
    #[must_use]
    pub fn pack_material_ubo(&self, params: &GdShaderMaterialParams) -> Vec<u8> {
        let size = (self.compiled.ubo_layout.total_size_bytes as usize).max(16);
        let mut bytes = vec![0u8; size];

        for u in &self.compiled.uniforms {
            let (Some(offset), Some(usize_bytes)) = (u.byte_offset, u.byte_size) else {
                continue;
            };
            let off = offset as usize;
            let len = usize_bytes as usize;
            if off + len > bytes.len() {
                continue;
            }
            if let Some(val) = params.uniforms.get(&u.name) {
                write_uniform_value(&mut bytes[off..off + len], *val);
            } else if let Some(ref def_src) = u.default_value
                && let Some(parsed) = parse_simple_gdshader_default(&u.uniform_type, def_src)
            {
                write_uniform_value(&mut bytes[off..off + len], parsed);
            }
        }
        bytes
    }
}

/// Compile a Godot 4 `.gdshader` source string via [`compile_gdshader`] and instantiate a real
/// `wgpu::RenderPipeline` using `CompiledShader::pipeline_state` + `UniformBufferLayout`, cached
/// and deduplicated inside [`PipelineCacheRegistry`].
pub fn compile_gdshader_for_wgpu_material(
    render_device: &WgpuRenderDevice,
    pipeline_cache: &PipelineCacheRegistry,
    gdshader_source: &str,
    color_format: wgpu::TextureFormat,
    depth_format: Option<wgpu::TextureFormat>,
) -> Result<CompiledWgpuMaterialPipeline, RenderHardwareError> {
    let opts = CompileOptions::default();
    compile_gdshader_for_wgpu_material_with_options(
        render_device,
        pipeline_cache,
        gdshader_source,
        &opts,
        color_format,
        depth_format,
    )
}

/// Compile a Godot 4 `.gdshader` source string with preprocessor [`CompileOptions`] (`#include` /
/// `#define`) and instantiate a cached `wgpu::RenderPipeline` inside [`PipelineCacheRegistry`].
pub fn compile_gdshader_for_wgpu_material_with_options(
    render_device: &WgpuRenderDevice,
    pipeline_cache: &PipelineCacheRegistry,
    gdshader_source: &str,
    options: &CompileOptions<'_>,
    color_format: wgpu::TextureFormat,
    depth_format: Option<wgpu::TextureFormat>,
) -> Result<CompiledWgpuMaterialPipeline, RenderHardwareError> {
    let device = render_device.device().ok_or_else(|| {
        RenderHardwareError::Execution(
            "compile_gdshader_for_wgpu_material requires a hardware wgpu::Device".into(),
        )
    })?;

    let compiled = compile_gdshader_with_options(gdshader_source, options)
        .map_err(|e| RenderHardwareError::ShaderCompilation(e.to_string()))?;

    if !matches!(
        compiled.shader_type,
        ShaderType::Spatial | ShaderType::CanvasItem | ShaderType::Sky
    ) {
        return Err(RenderHardwareError::ShaderCompilation(format!(
            "shader_type {} is a compute domain and cannot build a material RenderPipeline",
            compiled.shader_type
        )));
    }

    let ubo_size = u64::from(compiled.ubo_layout.total_size_bytes.max(16));
    let mut entries: Vec<wgpu::BindGroupLayoutEntry> = vec![
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(ubo_size),
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
    ];

    // Domain built-in texture/sampler bindings emitted by `gdshader/wgsl_emit.rs`
    if compiled.shader_type == ShaderType::CanvasItem && compiled.usage.uses_canvas_texture {
        entries.push(bgl_tex_entry(2, wgpu::TextureViewDimension::D2));
        entries.push(bgl_sampler_entry(3));
    } else if compiled.shader_type == ShaderType::Sky && compiled.usage.uses_sky_radiance {
        entries.push(bgl_tex_entry(2, wgpu::TextureViewDimension::Cube));
        entries.push(bgl_sampler_entry(3));
    }

    // User-declared sampler uniforms reflected from `CompiledShader::uniforms`
    for u in &compiled.uniforms {
        let Some(samp_bind) = u.sampler_binding else {
            continue;
        };
        let dim = match u.uniform_type {
            UniformType::Sampler2D => wgpu::TextureViewDimension::D2,
            UniformType::Sampler2DArray => wgpu::TextureViewDimension::D2Array,
            UniformType::SamplerCube => wgpu::TextureViewDimension::Cube,
            UniformType::Sampler3D => wgpu::TextureViewDimension::D3,
            _ => wgpu::TextureViewDimension::D2,
        };
        entries.push(bgl_tex_entry(u.binding, dim));
        entries.push(bgl_sampler_entry(samp_bind));
    }

    let layout_hash = hash_gdshader_layout(&compiled, ubo_size, &entries);

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gdshader_material_bgl"),
        entries: &entries,
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gdshader_material_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });

    let vertex_buffers = match compiled.shader_type {
        ShaderType::Spatial => vec![Some(GdShaderVertex3D::owned_vertex_layout())],
        ShaderType::CanvasItem => vec![Some(OwnedVertexBufferLayout {
            array_stride: std::mem::size_of::<CanvasVertex2D>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: vec![
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 8,
                    shader_location: 1,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 16,
                    shader_location: 2,
                },
            ],
        })],
        ShaderType::Sky => Vec::new(),
        ShaderType::Particles | ShaderType::Fog => Vec::new(),
    };

    let ps = &compiled.pipeline_state;
    let color_target = ColorTargetKey {
        format: color_format,
        blend: Some(ps.wgpu_blend_state()),
        write_mask: wgpu::ColorWrites::ALL,
    };

    let polygon_mode = if ps.wireframe
        && device
            .features()
            .contains(wgpu::Features::POLYGON_MODE_LINE)
    {
        wgpu::PolygonMode::Line
    } else {
        wgpu::PolygonMode::Fill
    };

    let primitive = PrimitiveStateKey {
        topology: wgpu::PrimitiveTopology::TriangleList,
        cull_mode: if compiled.shader_type == ShaderType::Spatial {
            ps.wgpu_cull_mode()
        } else {
            None
        },
        polygon_mode,
        ..Default::default()
    };

    let depth_stencil = depth_format.map(|dfmt| {
        DepthStencilKey::standard_depth(
            dfmt,
            ps.wgpu_depth_write_enabled(),
            ps.wgpu_depth_compare(),
        )
    });

    let blueprint = RenderPipelineBlueprint::single_wgsl(
        format!("gdshader_{}_material", compiled.shader_type),
        compiled.wgsl.as_str(),
        "vs_main",
        Some("fs_main"),
        vec![Some(color_target)],
    )
    .with_vertex_buffers(vertex_buffers)
    .with_layout(pipeline_layout, layout_hash)
    .map_key(|k| {
        k.with_primitive(primitive)
            .with_depth_stencil(depth_stencil)
    });

    let pipeline_key = blueprint.key.clone();
    let pipeline = pipeline_cache
        .get_or_compile_render(&blueprint)
        .map_err(|e| RenderHardwareError::ShaderCompilation(format!("PSO compile failed: {e}")))?;

    Ok(CompiledWgpuMaterialPipeline {
        compiled,
        pipeline,
        pipeline_key,
        bind_group_layout: bgl,
        material_ubo_size: ubo_size,
        layout_hash,
    })
}

/// A 3D mesh rendered with a live compiled `.gdshader` material inside the unified HDR pass.
#[derive(Clone, Debug, PartialEq)]
pub struct GdShaderDrawItem3D {
    pub gdshader_source: String,
    pub vertices: Vec<GdShaderVertex3D>,
    pub indices: Vec<u32>,
    pub model_matrix: Mat4,
    pub params: GdShaderMaterialParams,
    pub cast_shadows: bool,
}

impl GdShaderDrawItem3D {
    /// Build a `.gdshader` draw item directly from a [`HardwareDrawItem3D`] mesh & transform.
    #[must_use]
    pub fn from_hardware_item(
        item: &HardwareDrawItem3D,
        gdshader_source: impl Into<String>,
        params: GdShaderMaterialParams,
    ) -> Self {
        Self {
            gdshader_source: gdshader_source.into(),
            vertices: item
                .vertices
                .iter()
                .map(GdShaderVertex3D::from_hardware_vertex)
                .collect(),
            indices: item.indices.clone(),
            model_matrix: item.model_matrix,
            params,
            cast_shadows: item.cast_shadows,
        }
    }
}

// ============================================================================
// 2. Unified Render Frame Input, Config & Output
// ============================================================================

/// Optional per-draw-item material/motion extras parallel to `UnifiedRenderFrameInput::draw_items`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnifiedDrawExtras {
    /// Subsurface scattering strength in `[0.0, 1.0]`.
    pub sss_strength: f32,
    /// Index into `UnifiedPipelineConfig::sss_profiles`.
    pub sss_profile_index: u32,
    /// Decal projection visibility bitmask (default: all 30 non-NaN layers active).
    pub decal_layer_mask: u32,
    /// TAA reactive mask in `[0.0, 1.0]`.
    pub reactive_mask: f32,
    /// Previous-frame model transform for per-object motion vectors (`None` = static object).
    pub prev_model_matrix: Option<Mat4>,
    /// Rays House instance flags (`INSTANCE_FLAG_LEANS`, `INSTANCE_FLAG_MOVING_CASTER`, etc.).
    pub instance_flags: u32,
    /// Optional stable instance identity key across frames.
    pub stable_instance_id: Option<u64>,
}

impl Default for UnifiedDrawExtras {
    fn default() -> Self {
        Self {
            sss_strength: 0.0,
            sss_profile_index: 0,
            decal_layer_mask: 0x3FFF_FFFF,
            reactive_mask: 0.0,
            prev_model_matrix: None,
            instance_flags: 0,
            stable_instance_id: None,
        }
    }
}

/// Baked diffuse-light routing for a standard draw item in the unified raster path.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum UnifiedBakedLightingReceiver {
    /// Sample the existing draw UV and add both baked inputs when available.
    #[default]
    LegacyAdditive,
    /// Skip the atlas and sample only the world-space SH9 probes.
    ProbesOnly,
    /// Sample the authored chart first, with SH9 probes filling uncovered texels.
    /// Coordinates must be normalized to the atlas and aligned with the indexed vertices.
    Uv2Atlas(Vec<[f32; 2]>),
}

impl UnifiedBakedLightingReceiver {
    /// Store the receiver alongside SSS in non-overlapping G-buffer alpha ranges.
    fn gbuffer_mode_base(&self) -> f32 {
        match self {
            Self::LegacyAdditive => 0.0,
            Self::ProbesOnly => 2.0,
            Self::Uv2Atlas(_) => 4.0,
        }
    }
}

/// GPU-instanced [`MultiMesh3D`] batch rendered via [`MultiMeshIndirectGpu`] + `draw_indexed_indirect`.
#[derive(Clone, Debug)]
pub struct UnifiedMultiMeshDraw {
    pub multimesh: MultiMesh3D,
    pub vertices: Vec<HardwareVertex3D>,
    pub indices: Vec<u32>,
    pub roughness: f32,
    pub metallic: f32,
    pub emission: [f32; 3],
    pub cast_shadows: bool,
}

impl UnifiedMultiMeshDraw {
    /// Create an instanced unit-cube MultiMesh draw batch with default PBR roughness/metallic.
    #[must_use]
    pub fn new_cube_instances(cube_size: f32, multimesh: MultiMesh3D) -> Self {
        let base = HardwareDrawItem3D::new_cube(
            cube_size,
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 1.0],
            0.45,
            0.0,
        );
        Self {
            multimesh,
            vertices: base.vertices,
            indices: base.indices,
            roughness: 0.45,
            metallic: 0.0,
            emission: [0.0; 3],
            cast_shadows: true,
        }
    }
}

/// Opt-in configuration for hardware-resident Rays House ray-tracing, ReSTIR DI/PG,
/// `Haar-NRC`, `ForeplayDenoiser`, and `ForeplaySR` stages inside [`UnifiedSceneRenderer`].
///
/// All toggles default to `false` so existing raster/compute tests remain deterministic.
#[derive(Clone, Debug, PartialEq)]
pub struct UnifiedRayConfig {
    pub enable_rt_shadows: bool,
    pub enable_restir_di: bool,
    pub enable_rt_gi_bounce: bool,
    pub enable_foreplay_denoiser: bool,
    pub enable_foreplay_sr: bool,
    pub backend: RayBackendKind,
    pub trace_resolution_scale: f32,
    pub enable_haar_nrc: bool,
    pub enable_restir_pg: bool,
    pub enable_dgf_clusters: bool,
}

impl Default for UnifiedRayConfig {
    fn default() -> Self {
        Self {
            enable_rt_shadows: false,
            enable_restir_di: false,
            enable_rt_gi_bounce: false,
            enable_foreplay_denoiser: false,
            enable_foreplay_sr: false,
            backend: RayBackendKind::default(),
            trace_resolution_scale: 0.5,
            enable_haar_nrc: false,
            enable_restir_pg: false,
            enable_dgf_clusters: false,
        }
    }
}

impl UnifiedRayConfig {
    /// Returns `true` when any Rays House ray-tracing, denoising, super-resolution, or neural pass is enabled.
    #[inline]
    #[must_use]
    pub const fn any_enabled(&self) -> bool {
        self.enable_rt_shadows
            || self.enable_restir_di
            || self.enable_rt_gi_bounce
            || self.enable_foreplay_denoiser
            || self.enable_foreplay_sr
            || self.enable_haar_nrc
            || self.enable_restir_pg
            || self.enable_dgf_clusters
    }
}

/// GPU->CPU readback strategy for [`UnifiedSceneRenderer`].
///
/// Live viewport rendering should use [`Self::ZeroCopyGpuOnly`] (blitting directly to
/// [`ZeroCopyViewportBridge`] on GPU with zero CPU readbacks) or [`Self::AsyncStagingRing`]
/// (non-blocking double-buffered `map_async` + `PollType::Poll`), reserving
/// [`Self::BlockingCapture`] for explicit offline frame-capture/verification tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum UnifiedReadbackMode {
    /// Zero GPU->CPU readbacks; keeps G-buffer, lighting, HDR, and LDR targets GPU-resident.
    ZeroCopyGpuOnly,
    /// Non-blocking 2-slot `map_async` staging ring polled via `PollType::Poll` (never blocks).
    AsyncStagingRing,
    /// Synchronous capture mode for verification tests (`map_and_wait_read_buffers`).
    #[default]
    BlockingCapture,
}

/// Feature toggles and sub-pass parameters for [`UnifiedSceneRenderer`].
#[derive(Clone, Debug, PartialEq)]
pub struct UnifiedPipelineConfig {
    pub scene: HardwareSceneConfig,
    pub enable_occlusion_culling: bool,
    pub occlusion_resolution: [u32; 2],
    pub enable_multimesh_indirect: bool,
    pub enable_decals: bool,
    pub decal_config: DecalClusterConfig,
    pub enable_ssgi: bool,
    pub enable_ssr: bool,
    pub ssgi_config: ScreenSpaceGiConfig,
    pub enable_sss: bool,
    pub sss_config: SubsurfaceScatteringConfig,
    pub sss_profiles: Vec<SssProfile>,
    pub enable_volumetric_fog: bool,
    pub fog_config: FroxelGridConfig,
    pub enable_taa: bool,
    pub taa_config: TemporalAaConfig,
    /// Opt-in Rays House hardware ray-tracing, denoising, neural radiance caching, and ForeplaySR config.
    pub rays: UnifiedRayConfig,
    /// GPU->CPU readback strategy (`ZeroCopyGpuOnly` / `AsyncStagingRing` eliminate live readback stalls).
    pub readback_mode: UnifiedReadbackMode,
    /// Irradiance multiplier for baked [`LightmapBakeOutput`] L1 SH & [`TetrahedralProbeVolume`].
    pub lightmap_gi_intensity: f32,
    /// Elapsed simulation time in seconds (passed into `.gdshader` `TIME` uniform).
    pub time_seconds: f32,
    /// Frame counter driving temporal jitter, TAA Halton sequence, and froxel reprojection.
    pub frame_index: u32,
}

impl Default for UnifiedPipelineConfig {
    fn default() -> Self {
        Self {
            scene: HardwareSceneConfig::default(),
            enable_occlusion_culling: true,
            occlusion_resolution: [256, 144],
            enable_multimesh_indirect: true,
            enable_decals: true,
            decal_config: DecalClusterConfig::default(),
            enable_ssgi: true,
            enable_ssr: true,
            ssgi_config: ScreenSpaceGiConfig::default(),
            enable_sss: true,
            sss_config: SubsurfaceScatteringConfig::default(),
            sss_profiles: vec![SssProfile::default()],
            enable_volumetric_fog: true,
            fog_config: FroxelGridConfig::default(),
            enable_taa: false,
            taa_config: TemporalAaConfig::default(),
            rays: UnifiedRayConfig::default(),
            readback_mode: UnifiedReadbackMode::default(),
            lightmap_gi_intensity: 1.0,
            time_seconds: 0.0,
            frame_index: 0,
        }
    }
}

impl UnifiedPipelineConfig {
    /// Zero-copy shared-content policy: disable the optional effects whose passes the
    /// readback-free [`UnifiedReadbackMode::ZeroCopyGpuOnly`] path does not execute today.
    ///
    /// Everything that remains is the content subset both readback modes implement: clustered
    /// G-buffer PBR + probe GI + baked lightmaps, transparent draws, authored grooms, GPU
    /// particles/ribbons, and the HDR tonemap. Turning SSGI/SSR off also removes the Hi-Z
    /// pyramid + visibility-bitmask GI/SSIL + SSR runner, which is the only blocking-only
    /// stage that actually runs for the production 100k Continuum scene.
    ///
    /// This is **opt-in**; [`Self::default`] keeps SSGI, SSR, SSS, volumetric fog and decals
    /// enabled for the BlockingCapture reference. A comparison between the two readback modes
    /// is only equal-content when the blocking capture uses this policy (or the same explicit
    /// flag set). Configured `.gdshader` draws, decals or fog volumes are input-side gaps that
    /// this flag-only policy cannot clear: `zero_copy_blocking_only_features` reports the
    /// flags it did clear, and `gdshader_draws` is reported separately by
    /// [`UnifiedRenderFrameInput::zero_copy_content_gaps`].
    pub fn apply_zero_copy_shared_content_policy(&mut self) {
        self.enable_decals = false;
        self.enable_ssgi = false;
        self.enable_ssr = false;
        self.enable_sss = false;
        self.enable_volumetric_fog = false;
        self.enable_taa = false;
        self.rays = UnifiedRayConfig::default();
    }

    /// Names of enabled flags that select stages the zero-copy path does not execute, or only
    /// partially executes (Rays House runs in zero-copy, but its particle overlay is gated off
    /// when rays are applied). Empty after
    /// [`Self::apply_zero_copy_shared_content_policy`].
    ///
    /// A flag can be listed here even when the frame carries no input for that stage (for
    /// example `enable_decals` with no `decals`), because the list is about the configuration.
    #[must_use]
    pub fn zero_copy_blocking_only_features(&self) -> Vec<&'static str> {
        let mut features = Vec::new();
        if self.enable_decals {
            features.push("decals");
        }
        if self.enable_ssgi {
            features.push("ssgi");
        }
        if self.enable_ssr {
            features.push("ssr");
        }
        if self.enable_sss {
            features.push("sss");
        }
        if self.enable_volumetric_fog {
            features.push("volumetric_fog");
        }
        if self.enable_taa {
            features.push("taa");
        }
        if self.rays.any_enabled() {
            features.push("rays_particles_overlay_gap");
        }
        features
    }
}

/// Complete scene input submitted to [`UnifiedSceneRenderer::render_frame`] and
/// [`WgpuRenderDevice::render_scene_unified_hdr`].
#[derive(Clone, Debug)]
pub struct UnifiedRenderFrameInput {
    pub width: u32,
    pub height: u32,
    pub camera: PerspectiveCamera3D,
    /// Optional explicit previous-frame camera (defaults to renderer's stored previous camera).
    pub prev_camera: Option<PerspectiveCamera3D>,
    pub draw_items: Vec<HardwareDrawItem3D>,
    pub draw_item_extras: Vec<UnifiedDrawExtras>,
    /// Optional source material maps parallel to the draw items.
    pub imported_pbr_textures: Vec<Option<Arc<ImportedPbrTextures>>>,
    /// World-space Hero strands rendered over the scene's depth before tone mapping.
    pub authored_grooms: Vec<UnifiedAuthoredGroomDraw>,
    /// Optional receiver bindings parallel to `draw_items`. Missing entries keep additive lighting.
    pub baked_lighting_receivers: Vec<UnifiedBakedLightingReceiver>,
    pub bone_palettes: Vec<HardwareBonePalette>,
    pub lights: Vec<ClusteredLight3D>,
    pub occluders: Vec<OccluderInstance3D>,
    pub multimeshes: Vec<UnifiedMultiMeshDraw>,
    pub decals: Vec<PbrDecalDesc>,
    pub decal_atlas: DecalTextureAtlas,
    pub fog_volumes: Vec<FogVolumeDesc>,
    pub lightmap_bake: Option<LightmapBakeOutput>,
    pub tetrahedral_probes: Option<TetrahedralProbeVolume>,
    pub particles: Option<AdvancedParticleSimInput>,
    pub gdshader_draws: Vec<GdShaderDrawItem3D>,
    pub config: UnifiedPipelineConfig,
}

impl UnifiedRenderFrameInput {
    /// Construct a default frame input for `width x height` and `camera`.
    #[must_use]
    pub fn new(width: u32, height: u32, camera: PerspectiveCamera3D) -> Self {
        Self {
            width: width.max(1),
            height: height.max(1),
            camera,
            prev_camera: None,
            draw_items: Vec::new(),
            draw_item_extras: Vec::new(),
            imported_pbr_textures: Vec::new(),
            authored_grooms: Vec::new(),
            baked_lighting_receivers: Vec::new(),
            bone_palettes: Vec::new(),
            lights: Vec::new(),
            occluders: Vec::new(),
            multimeshes: Vec::new(),
            decals: Vec::new(),
            decal_atlas: DecalTextureAtlas::default(),
            fog_volumes: Vec::new(),
            lightmap_bake: None,
            tetrahedral_probes: None,
            particles: None,
            gdshader_draws: Vec::new(),
            config: UnifiedPipelineConfig::default(),
        }
    }

    /// Input-side content that the zero-copy path cannot draw even after
    /// [`UnifiedPipelineConfig::apply_zero_copy_shared_content_policy`]: configured
    /// `.gdshader` draws are rendered only by the blocking overlay stage. Returns the names of
    /// the non-empty blocking-only inputs. Config-gated gaps (SSGI/SSR/SSS/fog/TAA/decals/rays)
    /// are reported by [`UnifiedPipelineConfig::zero_copy_blocking_only_features`].
    #[must_use]
    pub fn zero_copy_content_gaps(&self) -> Vec<&'static str> {
        let mut gaps = Vec::new();
        if !self.gdshader_draws.is_empty() {
            gaps.push("gdshader_draws");
        }
        gaps
    }

    fn validate_baked_lighting_receivers(&self) -> Result<(), RenderHardwareError> {
        if self.baked_lighting_receivers.len() > self.draw_items.len() {
            return Err(RenderHardwareError::Execution(
                "baked lighting receiver has no corresponding standard draw".into(),
            ));
        }
        for (index, (draw, receiver)) in self
            .draw_items
            .iter()
            .zip(&self.baked_lighting_receivers)
            .enumerate()
        {
            if let UnifiedBakedLightingReceiver::Uv2Atlas(uv2) = receiver
                && (uv2.len() != draw.vertices.len()
                    || uv2
                        .iter()
                        .flatten()
                        .any(|value| !(0.0..=1.0).contains(value)))
            {
                return Err(RenderHardwareError::Execution(format!(
                    "standard draw {index} needs one normalized UV2 coordinate per vertex"
                )));
            }
        }
        Ok(())
    }
}

/// End-to-end output from [`WgpuRenderDevice::render_scene_unified_hdr`], carrying final tonemapped
/// `RGBA8`, linear HDR `RGBA32F`, NDC depth, and per-subsystem pass outputs & telemetry.
#[derive(Clone, Debug, PartialEq)]
pub struct UnifiedRenderFrameOutput {
    pub width: u32,
    pub height: u32,
    /// Tonemapped & sRGB-encoded tightly-packed `RGBA8` output pixels.
    pub rgba8: Vec<u8>,
    /// Final linear HDR `RGBA32F` pixels (post-AO/SSIL/SSR/SSS/Fog/TAA+RCAS, pre-tonemap).
    pub hdr_rgba32f: Vec<f32>,
    /// `[0.0, 1.0]` NDC depth buffer (`width * height`).
    pub depth_ndc: Vec<f32>,
    pub telemetry: WgpuFrameTelemetry,
    pub active_lights: u32,
    pub csm_cascade_count: u32,
    pub spot_shadow_casters: u32,
    pub omni_shadow_casters: u32,
    pub occlusion_stats: Option<OcclusionCullStats>,
    pub multimesh_results: Vec<MultiMeshCullResult>,
    pub decals_output: Option<ClusteredDecalsOutput>,
    pub ssgi_output: Option<ScreenSpaceGiOutput>,
    pub hiz_mip_count: usize,
    pub sss_output: Option<SubsurfaceScatteringOutput>,
    pub fog_output: Option<VolumetricFogOutput>,
    pub taa_output: Option<TemporalAaOutput>,
    pub particles_output: Option<AdvancedParticleSimOutput>,
    pub lightmap_gi_applied: bool,
    pub gdshader_draws_executed: u32,
    pub pipeline_cache_stats: PipelineCacheStats,
    pub rt_shadow_pass_ms: f64,
    pub rt_gi_pass_ms: f64,
    pub denoiser_ms: f64,
    pub rt_backend_used: Option<RayBackendKind>,
    pub rt_vram_bytes: u64,
    pub total_frame_ms: f64,
    pub used_hardware_gpu: bool,
}

/// Hardware time inside one of the unified renderer's measured command encoders.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnifiedGpuCommandTiming {
    pub name: &'static str,
    pub elapsed_ms: f64,
}

/// Diagnostic frame and device-counter timings. Uploads and separately submitted helpers
/// outside the recorded command encoders are outside the timing scope.
#[derive(Clone, Debug, PartialEq)]
pub struct UnifiedGpuProfileFrame {
    pub frame: UnifiedRenderFrameOutput,
    pub commands: Vec<UnifiedGpuCommandTiming>,
    /// Device timeline from the start of geometry to the end of tonemapping.
    /// This includes uncovered commands and device idle time between submissions.
    pub gpu_timeline_span_ms: f64,
    /// How the samples were taken. `"encoder_write_timestamp"` when the device exposes
    /// `TIMESTAMP_QUERY_INSIDE_ENCODERS`; `"pass_boundary_marker_dispatch"` otherwise
    /// (Apple Metal): a compute pass-boundary timestamp whose marker pass dispatches one
    /// no-op thread so Metal does not drop the pass.
    pub timestamp_mode: &'static str,
    /// Timestamp slots reserved for one profile call: this frame's disjoint range inside
    /// the renderer's persistent shared query set.
    pub query_capacity: u32,
    /// Total slots in the persistent shared query set (all profiled frames share it).
    pub query_set_capacity: u32,
    /// First slot of this profile call's disjoint range in the shared query set.
    pub query_range_start: u32,
    /// Two independent resolves after queue completion returned bit-identical timestamp
    /// words for this frame's range (positive-staleness cross-check).
    pub resolves_bitwise_equal: bool,
    /// This frame's begin/end words form a nondecreasing chain across its encoders.
    pub monotonic_per_frame: bool,
    /// Raw resolved timestamp words in `commands` order (begin, end, ...).
    pub raw_ticks: Vec<u64>,
    /// Timestamp slots written and resolved by this profile (2 per measured encoder).
    pub queries_written: u32,
    /// No-op marker dispatches inserted for pass-boundary timestamps (0 in encoder-write
    /// mode, 2 per measured encoder in marker mode). Their cost is included in the span
    /// that begins at a marker dispatch.
    pub marker_dispatches: u32,
    /// Encoders that found the query set full and were left unmeasured (normally 0).
    pub skipped_encoders: u32,
    /// Extra resolve attempts needed because the first resolve returned incomplete counter
    /// data (Metal publishes pass-boundary samples only after submission completion).
    pub resolve_retries: u32,
}

/// `UnifiedGpuProfileFrame::timestamp_mode` when `write_timestamp` is available inside
/// encoders.
pub const UNIFIED_GPU_TIMESTAMP_MODE_ENCODER: &str = "encoder_write_timestamp";
/// `UnifiedGpuProfileFrame::timestamp_mode` on Metal and other backends that can only
/// sample at pass boundaries. The marker pass dispatches one no-op compute thread.
pub const UNIFIED_GPU_TIMESTAMP_MODE_PASS_BOUNDARY_MARKER: &str =
    "pass_boundary_marker_dispatch";
/// `UnifiedGpuProfileFrame::timestamp_mode` when `write_timestamp` is only available inside
/// a compute pass (`TIMESTAMP_QUERY_INSIDE_PASSES`): the marker pass samples with a
/// barrier-scoped `ComputePass::write_timestamp` instead of a pass-boundary descriptor.
pub const UNIFIED_GPU_TIMESTAMP_MODE_PASS_INTERNAL: &str = "pass_internal_write_timestamp";

const UNIFIED_GPU_TIMING_MARKER_WGSL: &str = "@compute @workgroup_size(1) fn main() {}\n";
/// Maximum command encoders one profile call can record (one begin/end pair each).
const UNIFIED_GPU_TIMING_MAX_ENCODERS: u32 = 5;
/// Timestamp slots one profiled frame owns (a begin/end pair per measured encoder).
const UNIFIED_GPU_TIMING_FRAME_SLOTS: u32 = UNIFIED_GPU_TIMING_MAX_ENCODERS * 2;
/// Disjoint frame ranges in the persistent shared query set. A range is reused only after
/// this many profiled frames; every profile call blocks on its resolve, so no two in-flight
/// frames can share slots.
const UNIFIED_GPU_TIMING_FRAME_RANGES: u32 = 128;
/// Total slots in the persistent shared timestamp query set.
const UNIFIED_GPU_TIMING_QUERY_SLOTS: u32 =
    UNIFIED_GPU_TIMING_FRAME_RANGES * UNIFIED_GPU_TIMING_FRAME_SLOTS;

/// One profiled frame's disjoint slice of the persistent timestamp query set.
struct UnifiedEncoderTimestamps<'a> {
    queries: &'a wgpu::QuerySet,
    /// First query slot owned by this frame (a multiple of `UNIFIED_GPU_TIMING_FRAME_SLOTS`).
    range_start: u32,
    names: Vec<&'static str>,
    encoder_timestamps: bool,
    /// `TIMESTAMP_QUERY_INSIDE_PASSES`: use barrier-scoped `ComputePass::write_timestamp`
    /// inside the marker pass instead of a pass-boundary descriptor attachment. On this host
    /// (macOS 27 / Metal) descriptor pass-boundary timestamps can hold the previous
    /// submission's values (a known Metal bug); the barrier-scoped sample is ordered.
    pass_internal_timestamps: bool,
    /// Present only for the pass-boundary fallback: a trivial compute pipeline whose
    /// single-thread dispatch keeps the marker pass non-empty.
    marker_pipeline: Option<&'a wgpu::ComputePipeline>,
    skipped_encoders: u32,
}

/// Persistent shared timestamp query set owned by a renderer.
///
/// Workaround for the Apple Metal pass-boundary timestamp bug (Mozilla bug 2088073): a
/// pass's `timestampWrites` can hold the previous timed submission's values when a query
/// slot is reused, and resolving in the same submission can observe nothing. Following the
/// upstream working pattern, every profiled frame writes a **disjoint range** of one
/// long-lived query set and the range is resolved only **after**
/// `Queue::on_submitted_work_done` reports the frame's submissions complete.
#[derive(Debug)]
struct UnifiedEncoderTimestampPool {
    queries: wgpu::QuerySet,
    encoder_timestamps: bool,
    pass_internal_timestamps: bool,
    marker_pipeline: Option<wgpu::ComputePipeline>,
    next_frame: u32,
}

struct UnifiedEncoderTimestampResolve {
    commands: Vec<UnifiedGpuCommandTiming>,
    gpu_timeline_span_ms: f64,
    timestamp_mode: &'static str,
    queries_written: u32,
    marker_dispatches: u32,
    skipped_encoders: u32,
    resolve_retries: u32,
    resolves_bitwise_equal: bool,
    monotonic_per_frame: bool,
    query_range_start: u32,
    query_set_capacity: u32,
    raw_ticks: Vec<u64>,
}

impl UnifiedEncoderTimestampPool {
    const MAX_RESOLVE_RETRIES: u32 = 8;

    fn new(device: &wgpu::Device) -> Result<Self, RenderHardwareError> {
        let features = device.features();
        if !features.contains(wgpu::Features::TIMESTAMP_QUERY) {
            return Err(RenderHardwareError::Execution(
                "GPU profile requires hardware timestamp queries".into(),
            ));
        }
        let encoder_timestamps =
            features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
        let pass_internal_timestamps = !encoder_timestamps
            && features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES);
        // Without TIMESTAMP_QUERY_INSIDE_ENCODERS (Apple Metal) samples can only be taken
        // through pass-boundary timestamp writes. The marker pass previously had no work:
        // Metal drops an encoder with no work and the query then reads back 0, which is
        // what produced "Invalid GPU timestamps for geometry_shadows". Give the marker a
        // single no-op compute dispatch so there is a real encoder and a real sample.
        let marker_pipeline = if encoder_timestamps {
            None
        } else {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("unified_scene_gpu_timing_marker_shader"),
                source: wgpu::ShaderSource::Wgsl(UNIFIED_GPU_TIMING_MARKER_WGSL.into()),
            });
            Some(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("unified_scene_gpu_timing_marker"),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            }))
        };
        Ok(Self {
            // One query set, shared by every profiled frame. Each frame owns a disjoint
            // range so a slot is not rewritten while, or just before, it is resolved.
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("unified_scene_gpu_timing_shared"),
                ty: wgpu::QueryType::Timestamp,
                count: UNIFIED_GPU_TIMING_QUERY_SLOTS,
            }),
            encoder_timestamps,
            pass_internal_timestamps,
            marker_pipeline,
            next_frame: 0,
        })
    }

    /// Allocate the next frame's disjoint range. The caller must resolve (and therefore
    /// block on) the returned frame before another frame can reuse a range.
    fn begin_frame(&mut self) -> UnifiedEncoderTimestamps<'_> {
        let range_start =
            (self.next_frame % UNIFIED_GPU_TIMING_FRAME_RANGES) * UNIFIED_GPU_TIMING_FRAME_SLOTS;
        self.next_frame = self.next_frame.wrapping_add(1);
        UnifiedEncoderTimestamps {
            queries: &self.queries,
            range_start,
            names: Vec::with_capacity(UNIFIED_GPU_TIMING_MAX_ENCODERS as usize),
            encoder_timestamps: self.encoder_timestamps,
            pass_internal_timestamps: self.pass_internal_timestamps,
            marker_pipeline: self.marker_pipeline.as_ref(),
            skipped_encoders: 0,
        }
    }
}

impl<'a> UnifiedEncoderTimestamps<'a> {
    fn write(&self, encoder: &mut wgpu::CommandEncoder, query: u32, is_end: bool) {
        if self.encoder_timestamps {
            encoder.write_timestamp(self.queries, query);
        } else {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("unified_scene_gpu_timing_marker"),
                timestamp_writes: (!self.pass_internal_timestamps).then(|| {
                    wgpu::ComputePassTimestampWrites {
                        query_set: self.queries,
                        beginning_of_pass_write_index: (!is_end).then_some(query),
                        end_of_pass_write_index: is_end.then_some(query),
                    }
                }),
            });
            // Metal drops a pass that has no work; its stage-boundary timestamp then reads
            // back 0. One no-op invocation makes the marker sample valid.
            pass.set_pipeline(
                self.marker_pipeline
                    .as_ref()
                    .expect("pass-boundary marker pipeline without encoder timestamps"),
            );
            if self.pass_internal_timestamps {
                // Barrier-scoped in-pass sample (wgpu-hal metal uses
                // sampleCountersInBuffer:...withBarrier:YES). The descriptor pass-boundary
                // attachment path can hold stale values from the previous timed submission
                // on macOS 27 / Apple M5, producing end < begin or repeated timestamps.
                pass.write_timestamp(self.queries, query);
            }
            pass.dispatch_workgroups(1, 1, 1);
        }
    }

    /// Reserve the begin/end query pair for `name` inside this frame's range. Returns
    /// `None` if the range is full; that encoder is left unmeasured instead of writing an
    /// out-of-range slot (which would invalidate the encoder).
    fn begin(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        name: &'static str,
    ) -> Option<u32> {
        if self.names.len() >= UNIFIED_GPU_TIMING_MAX_ENCODERS as usize {
            self.skipped_encoders += 1;
            return None;
        }
        let first_query = self.range_start + self.names.len() as u32 * 2;
        self.names.push(name);
        self.write(encoder, first_query, false);
        Some(first_query)
    }

    fn end(&self, encoder: &mut wgpu::CommandEncoder, first_query: u32) {
        // Sample the end marker with `end_of_pass_write_index` (end-of-stage boundary)
        // rather than another beginning-of-encoder sample: on Apple Metal the pair
        // beginning+end of the same marker pass is the documented stage-boundary use.
        self.write(encoder, first_query + 1, true);
    }

    /// Resolve this frame's disjoint range after its submission completed.
    fn resolve(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<UnifiedEncoderTimestampResolve, RenderHardwareError> {
        let names = &self.names;
        let count = names.len() * 2;
        if count == 0 {
            return Err(RenderHardwareError::Execution(
                "GPU profile recorded no command encoders".into(),
            ));
        }
        let range_start = self.range_start;
        let nanoseconds_per_tick = f64::from(queue.get_timestamp_period());
        let mut retries = 0u32;
        let (counters, timeline, bitwise_equal, monotonic) = loop {
            // Mozilla bug 2088073: on macOS 27 / Apple Metal a pass's timestampWrites can
            // hold the previous timed submission's values, and resolving before the writes
            // are visible returns stale/inverted/zero ticks. The upstream working pattern
            // is one shared query set, a disjoint range per frame, and resolving only after
            // the queue completion callback reports the frame's work done.
            wait_for_submitted_work_done(device, queue)?;
            // Resolve the frame's range twice, independently, after completion. A positive
            // but stale sample is only trustworthy if both reads are bit-identical.
            let first = resolve_query_range(device, queue, self.queries, range_start, count)?;
            let second = resolve_query_range(device, queue, self.queries, range_start, count)?;
            let bitwise_equal = first == second;

            let mut invalid: Option<String> = None;
            for (name, ticks) in names.iter().zip(first.chunks_exact(2)) {
                if ticks[0] == 0 || ticks[1] < ticks[0] {
                    invalid = Some(format!(
                        "Invalid GPU timestamps for {name}: begin={} end={} (expected a nonzero begin and end >= begin)",
                        ticks[0], ticks[1]
                    ));
                    break;
                }
            }
            let pairs = first.chunks_exact(2).collect::<Vec<_>>();
            let mut monotonic = true;
            if invalid.is_none() {
                for (i, pair) in pairs.windows(2).enumerate() {
                    if pair[1][0] < pair[0][1] {
                        monotonic = false;
                        invalid = Some(format!(
                            "Non-monotonic GPU timestamp chain: {} end={} then {} begin={}",
                            names[i], pair[0][1], names[i + 1], pair[1][0]
                        ));
                        break;
                    }
                }
            }
            if invalid.is_none() && !bitwise_equal {
                invalid = Some(format!(
                    "Unstable GPU timestamps: two independent post-completion resolves of shared query range {range_start}..{} differed",
                    range_start + count as u32
                ));
            }
            if let Some(message) = invalid {
                if retries >= UnifiedEncoderTimestampPool::MAX_RESOLVE_RETRIES {
                    return Err(RenderHardwareError::Execution(format!(
                        "{message}; {retries} late re-resolve attempt(s) after GPU completion also failed"
                    )));
                }
                retries += 1;
                continue;
            }
            let timeline = first[count - 1].checked_sub(first[0]).ok_or_else(|| {
                RenderHardwareError::Execution(format!(
                    "Invalid GPU timestamp span: begin={} end={}",
                    first[0],
                    first[count - 1]
                ))
            })?;
            break (first, timeline, bitwise_equal, monotonic);
        };
        let commands = names
            .iter()
            .zip(counters.chunks_exact(2))
            .map(|(&name, ticks)| UnifiedGpuCommandTiming {
                name,
                elapsed_ms: (ticks[1] - ticks[0]) as f64 * nanoseconds_per_tick / 1_000_000.0,
            })
            .collect::<Vec<_>>();
        Ok(UnifiedEncoderTimestampResolve {
            commands,
            gpu_timeline_span_ms: timeline as f64 * nanoseconds_per_tick / 1_000_000.0,
            timestamp_mode: if self.encoder_timestamps {
                UNIFIED_GPU_TIMESTAMP_MODE_ENCODER
            } else if self.pass_internal_timestamps {
                UNIFIED_GPU_TIMESTAMP_MODE_PASS_INTERNAL
            } else {
                UNIFIED_GPU_TIMESTAMP_MODE_PASS_BOUNDARY_MARKER
            },
            queries_written: count as u32,
            marker_dispatches: if self.encoder_timestamps { 0 } else { count as u32 },
            skipped_encoders: self.skipped_encoders,
            resolve_retries: retries,
            resolves_bitwise_equal: bitwise_equal,
            monotonic_per_frame: monotonic,
            query_range_start: range_start,
            query_set_capacity: UNIFIED_GPU_TIMING_QUERY_SLOTS,
            raw_ticks: counters,
        })
    }
}

/// Resolve `range_start..range_start + count` of a timestamp query set into host-readable
/// timestamp words (two small transient buffers per call; verification-only path).
fn resolve_query_range(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    queries: &wgpu::QuerySet,
    range_start: u32,
    count: usize,
) -> Result<Vec<u64>, RenderHardwareError> {
    let size = (count * std::mem::size_of::<u64>()) as u64;
    let resolve = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("unified_scene_gpu_timing_resolve"),
        size,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("unified_scene_gpu_timing_staging"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("unified_scene_gpu_timing_readback"),
    });
    encoder.resolve_query_set(
        queries,
        range_start..range_start + count as u32,
        &resolve,
        0,
    );
    encoder.copy_buffer_to_buffer(&resolve, 0, &staging, 0, size);
    queue.submit([encoder.finish()]);
    map_and_wait_read_buffers(device, &[&staging])?;
    let mut counters: Vec<u64> = Vec::with_capacity(count);
    copy_mapped_pod_into(&staging, count, &mut counters)?;
    Ok(counters)
}

/// Block until all previously submitted queue work has completed. Uses the queue completion
/// callback (the condition Apple's Metal driver needs before counter samples are readable)
/// plus a device poll, rather than relying on the poll alone.
fn wait_for_submitted_work_done(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<(), RenderHardwareError> {
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    queue.on_submitted_work_done(move || {
        let _ = tx.send(());
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| {
            RenderHardwareError::Execution(format!("GPU timestamp completion wait failed: {e}"))
        })?;
    let _ = device.poll(wgpu::PollType::Poll);
    rx.recv_timeout(std::time::Duration::from_secs(5))
        .map_err(|_| {
            RenderHardwareError::Execution(
                "GPU timestamp completion callback did not fire within 5 s".into(),
            )
        })
}

// ============================================================================
// 3. Internal GPU Uniform Structs & Unified WGSL Shaders
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct UnifiedCameraUniforms {
    view_proj: [[f32; 4]; 4],
    un_jittered_view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    viewport_depth: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct UnifiedModelUniforms {
    model: [[f32; 4]; 4],
    prev_model: [[f32; 4]; 4],
    albedo: [f32; 4],
    emission: [f32; 4],
    /// `[roughness, metallic, use_skinning, palette_offset]`
    params: [f32; 4],
    /// `[sss_strength, sss_profile_f32, reactive_mask, baked_lighting_receiver_base]`
    extras: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct UnifiedMultiMeshUniforms {
    /// `[remap_base_offset, 0, 0, 0]`
    offsets: [u32; 4],
    /// `[roughness, metallic, sss_strength, 0.0]`
    material: [f32; 4],
    emission: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct UnifiedShadowPassUniform {
    light_view_proj: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct UnifiedUnpackUniforms {
    dims: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct UnifiedDirectGlobalUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    viewport_depth: [f32; 4],
    cluster_log_params: [f32; 4],
    cluster_grid_dims: [u32; 4],
    light_counts: [u32; 4],
    shadow_stabilize: [f32; 4],
    clear_color: [f32; 4],
    csm_cascades: [GpuCsmCascade; CSM_CASCADE_COUNT],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct UnifiedBakedLmUniforms {
    /// `[width, height, lm_width, lm_height]`
    dims: [u32; 4],
    /// `[has_sh1 (0/1), has_tet (0/1), tet_nx, tet_ny]`
    flags_tet_xy: [u32; 4],
    /// `[tet_nz, 0, 0, 0]`
    tet_z_pad: [u32; 4],
    inv_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    tet_bounds_min: [f32; 4],
    tet_bounds_max: [f32; 4],
    /// `[lm_intensity, 0, 0, 0]`
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct UnifiedParticleCamUniform {
    view_proj: [[f32; 4]; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    /// `[ribbon verts per particle (= sections * 6), sections, 0, 0]`.
    params: [u32; 4],
}

/// 4-Target `Rgba16Float` G-Buffer MRT geometry shader (32 bytes/sample) with skeletal skinning
/// and exact per-pixel screen-space motion vectors.
const UNIFIED_GBUFFER_WGSL: &str = r#"
struct CameraUniforms {
    view_proj: mat4x4<f32>,
    un_jittered_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    viewport_depth: vec4<f32>,
};

struct ModelUniforms {
    model: mat4x4<f32>,
    prev_model: mat4x4<f32>,
    albedo: vec4<f32>,
    emission: vec4<f32>,
    params: vec4<f32>, // x: roughness, y: metallic, z: use_skinning, w: palette_offset
    extras: vec4<f32>, // x: sss_strength, y: sss_profile, z: reactive_mask, w: baked receiver base
};

@group(0) @binding(0) var<uniform> u_cam: CameraUniforms;
@group(1) @binding(0) var<storage, read> bone_palettes: array<mat4x4<f32>>;
@group(2) @binding(0) var<uniform> u_model: ModelUniforms;
@group(3) @binding(0) var s_material: sampler;
@group(3) @binding(1) var t_material_albedo: texture_2d<f32>;
@group(3) @binding(2) var t_material_normal: texture_2d<f32>;
@group(3) @binding(3) var t_material_roughness: texture_2d<f32>;
@group(3) @binding(7) var t_material_ao: texture_2d<f32>;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) joints: vec4<u32>,
    @location(5) weights: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) cur_unjit_clip: vec4<f32>,
    @location(4) prev_clip: vec4<f32>,
    @location(5) world_position: vec3<f32>,
};

struct GBufferOut {
    @location(0) g0_normal_sss: vec4<f32>,
    @location(1) g1_albedo_rough: vec4<f32>,
    @location(2) g2_emission_metal: vec4<f32>,
    @location(3) g3_motion_uv: vec4<f32>,
};

@vertex
fn vs_gbuffer(in: VertexIn) -> VertexOut {
    var local_pos = in.position;
    var local_norm = in.normal;
    if (u_model.params.z > 0.5) {
        let offset = u32(u_model.params.w) * 64u;
        let b0 = bone_palettes[offset + in.joints.x];
        let b1 = bone_palettes[offset + in.joints.y];
        let b2 = bone_palettes[offset + in.joints.z];
        let b3 = bone_palettes[offset + in.joints.w];
        let skin = in.weights.x * b0 + in.weights.y * b1 + in.weights.z * b2 + in.weights.w * b3;
        local_pos = (skin * vec4<f32>(in.position, 1.0)).xyz;
        local_norm = (skin * vec4<f32>(in.normal, 0.0)).xyz;
    }

    let world_p = u_model.model * vec4<f32>(local_pos, 1.0);
    let prev_world_p = u_model.prev_model * vec4<f32>(local_pos, 1.0);

    var out: VertexOut;
    out.clip_pos = u_cam.view_proj * world_p;
    out.world_normal = normalize((u_model.model * vec4<f32>(local_norm, 0.0)).xyz);
    out.uv = in.uv;
    out.color = in.color * u_model.albedo;
    out.cur_unjit_clip = u_cam.un_jittered_view_proj * world_p;
    out.prev_clip = u_cam.prev_view_proj * prev_world_p;
    out.world_position = world_p.xyz;
    return out;
}

@fragment
fn fs_gbuffer(in: VertexOut) -> GBufferOut {
    var n = normalize(in.world_normal);
    let map_normal = (textureSample(t_material_normal, s_material, in.uv).rgb * 255.0 - 128.0) / 127.0;
    let dp_x = dpdx(in.world_position);
    let dp_y = dpdy(in.world_position);
    let duv_x = dpdx(in.uv);
    let duv_y = dpdy(in.uv);
    let determinant = duv_x.x * duv_y.y - duv_y.x * duv_x.y;
    if (abs(determinant) > 1e-12 && dot(map_normal.xy, map_normal.xy) > 1e-7) {
        let tangent = (dp_x * duv_y.y - dp_y * duv_x.y) / determinant;
        let bitangent = (dp_y * duv_x.x - dp_x * duv_y.x) / determinant;
        let tangent_on_surface = tangent - dot(tangent, n) * n;
        if (dot(tangent_on_surface, tangent_on_surface) > 1e-12) {
            let t = normalize(tangent_on_surface);
            let b = cross(n, t);
            n = normalize(t * map_normal.x + b * sign(dot(b, bitangent)) * map_normal.y + n * map_normal.z);
        }
    }
    let albedo = in.color.rgb * textureSample(t_material_albedo, s_material, in.uv).rgb;
    let surface = textureSample(t_material_roughness, s_material, in.uv).gb;
    let roughness = u_model.params.x * surface.x;
    let metallic = u_model.params.y * surface.y;
    let cur_ndc = in.cur_unjit_clip.xy / max(in.cur_unjit_clip.w, 1e-5);
    let prev_ndc = in.prev_clip.xy / max(in.prev_clip.w, 1e-5);
    let cur_uv = vec2<f32>(cur_ndc.x * 0.5 + 0.5, 0.5 - cur_ndc.y * 0.5);
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    let motion_uv = cur_uv - prev_uv;

    // Imported AO lives in the same f16 alpha as SSS + baked-receiver mode
    // (the device limit is 32 bytes/sample = 4 RGBA16F targets, so no 5th MRT).
    // If AO is the default 1.0 the legacy encoding is kept bit-for-bit:
    //   otherwise alpha = 8 + a4*48 + receiver*16 + s4   (all integers exact in f16)
    //   with a4/s4 in 0..15 and receiver in 0..2.
    let ao_sample = clamp(textureSample(t_material_ao, s_material, in.uv).r, 0.0, 1.0);
    var g0_alpha = clamp(u_model.extras.x, 0.0, 1.0) + u_model.extras.w;
    if (ao_sample < 0.999) {
        let a4 = u32(round(ao_sample * 15.0));
        let s4 = u32(round(clamp(u_model.extras.x, 0.0, 1.0) * 15.0));
        let receiver = min(u32(round(max(u_model.extras.w, 0.0) * 0.5)), 2u);
        g0_alpha = 8.0 + f32(a4 * 48u + receiver * 16u + s4);
    }
    var out: GBufferOut;
    out.g0_normal_sss = vec4<f32>(n, g0_alpha);
    out.g1_albedo_rough = vec4<f32>(albedo, clamp(roughness, 0.04, 1.0));
    out.g2_emission_metal = vec4<f32>(u_model.emission.rgb, clamp(metallic, 0.0, 1.0));
    out.g3_motion_uv = vec4<f32>(motion_uv.x, motion_uv.y, in.uv.x, in.uv.y);
    return out;
}
"#;

/// GPU-instanced MultiMesh G-Buffer & Shadow shader reading compacted `visible_remap` and `3x4`
/// affine transforms from [`MultiMeshIndirectGpu`].
const UNIFIED_MULTIMESH_GBUFFER_WGSL: &str = r#"
struct CameraUniforms {
    view_proj: mat4x4<f32>,
    un_jittered_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    viewport_depth: vec4<f32>,
};

struct MultiMeshUniforms {
    offsets: vec4<u32>,
    material: vec4<f32>, // x: roughness, y: metallic, z: sss_strength, w: pad
    emission: vec4<f32>,
};

struct MultiMeshInstance {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    color: vec4<f32>,
    custom_data: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_cam: CameraUniforms;
@group(1) @binding(0) var<uniform> u_mm: MultiMeshUniforms;
@group(1) @binding(1) var<storage, read> instances: array<MultiMeshInstance>;
@group(1) @binding(2) var<storage, read> visible_remap: array<u32>;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) joints: vec4<u32>,
    @location(5) weights: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) emissive_boost: f32,
    @location(4) cur_unjit_clip: vec4<f32>,
    @location(5) prev_clip: vec4<f32>,
};

struct GBufferOut {
    @location(0) g0_normal_sss: vec4<f32>,
    @location(1) g1_albedo_rough: vec4<f32>,
    @location(2) g2_emission_metal: vec4<f32>,
    @location(3) g3_motion_uv: vec4<f32>,
};

@vertex
fn vs_multimesh_gbuffer(
    in: VertexIn,
    @builtin(instance_index) instance_index: u32,
) -> VertexOut {
    let orig_idx = visible_remap[u_mm.offsets.x + instance_index];
    let inst = instances[orig_idx];
    let world_pos = vec3<f32>(
        dot(inst.row0.xyz, in.position) + inst.row0.w,
        dot(inst.row1.xyz, in.position) + inst.row1.w,
        dot(inst.row2.xyz, in.position) + inst.row2.w,
    );
    let world_n = normalize(vec3<f32>(
        dot(inst.row0.xyz, in.normal),
        dot(inst.row1.xyz, in.normal),
        dot(inst.row2.xyz, in.normal),
    ));

    var out: VertexOut;
    out.clip_pos = u_cam.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_normal = world_n;
    out.uv = in.uv;
    out.color = in.color * inst.color;
    out.emissive_boost = max(inst.custom_data.x, 0.0);
    out.cur_unjit_clip = u_cam.un_jittered_view_proj * vec4<f32>(world_pos, 1.0);
    out.prev_clip = u_cam.prev_view_proj * vec4<f32>(world_pos, 1.0);
    return out;
}

@fragment
fn fs_multimesh_gbuffer(in: VertexOut) -> GBufferOut {
    let n = normalize(in.world_normal);
    let cur_ndc = in.cur_unjit_clip.xy / max(in.cur_unjit_clip.w, 1e-5);
    let prev_ndc = in.prev_clip.xy / max(in.prev_clip.w, 1e-5);
    let cur_uv = vec2<f32>(cur_ndc.x * 0.5 + 0.5, 0.5 - cur_ndc.y * 0.5);
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    let motion_uv = cur_uv - prev_uv;

    let emis = u_mm.emission.rgb + in.color.rgb * in.emissive_boost;

    var out: GBufferOut;
    out.g0_normal_sss = vec4<f32>(n, u_mm.material.z);
    out.g1_albedo_rough = vec4<f32>(in.color.rgb, clamp(u_mm.material.x, 0.04, 1.0));
    out.g2_emission_metal = vec4<f32>(emis, clamp(u_mm.material.y, 0.0, 1.0));
    out.g3_motion_uv = vec4<f32>(motion_uv.x, motion_uv.y, in.uv.x, in.uv.y);
    return out;
}
"#;

/// Shadow depth vertex shader for standard skinned `HardwareDrawItem3D`.
const UNIFIED_SHADOW_WGSL: &str = r#"
struct ShadowPassUniform {
    light_view_proj: mat4x4<f32>,
};

struct ModelUniforms {
    model: mat4x4<f32>,
    prev_model: mat4x4<f32>,
    albedo: vec4<f32>,
    emission: vec4<f32>,
    params: vec4<f32>,
    extras: vec4<f32>,
};

@group(0) @binding(0) var<uniform> shadow_pass: ShadowPassUniform;
@group(1) @binding(0) var<storage, read> bone_palettes: array<mat4x4<f32>>;
@group(2) @binding(0) var<uniform> u_model: ModelUniforms;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) joints: vec4<u32>,
    @location(5) weights: vec4<f32>,
};

@vertex
fn vs_shadow(in: VertexIn) -> @builtin(position) vec4<f32> {
    var local_pos = in.position;
    if (u_model.params.z > 0.5) {
        let offset = u32(u_model.params.w) * 64u;
        let b0 = bone_palettes[offset + in.joints.x];
        let b1 = bone_palettes[offset + in.joints.y];
        let b2 = bone_palettes[offset + in.joints.z];
        let b3 = bone_palettes[offset + in.joints.w];
        let skin = in.weights.x * b0 + in.weights.y * b1 + in.weights.z * b2 + in.weights.w * b3;
        local_pos = (skin * vec4<f32>(in.position, 1.0)).xyz;
    }
    let world_p = u_model.model * vec4<f32>(local_pos, 1.0);
    return shadow_pass.light_view_proj * world_p;
}
"#;

/// Unpack G-Buffer textures + `Depth32Float` into linear storage buffers consumed by
/// `ClusteredDecals`, `ScreenSpaceGi`, `SubsurfaceScattering`, and `TemporalAA`.
const UNIFIED_GBUFFER_UNPACK_WGSL: &str = r#"
struct UnpackUniforms {
    dims: vec4<u32>,
};

struct ClusteredDecalSurface {
    normal_and_valid: vec4<f32>,
    albedo: vec4<f32>,
    orm_and_mask: vec4<f32>,
    emission: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_unpack: UnpackUniforms;
@group(0) @binding(1) var t_g0: texture_2d<f32>;
@group(0) @binding(2) var t_g1: texture_2d<f32>;
@group(0) @binding(3) var t_g2: texture_2d<f32>;
@group(0) @binding(4) var t_g3: texture_2d<f32>;
@group(0) @binding(5) var t_depth: texture_depth_2d;
@group(0) @binding(6) var s_depth: sampler;
@group(1) @binding(0) var<storage, read_write> s_depth_ndc: array<f32>;
@group(1) @binding(1) var<storage, read_write> s_surfaces: array<ClusteredDecalSurface>;
@group(1) @binding(2) var<storage, read_write> s_motion_uv: array<vec2<f32>>;
@group(1) @binding(3) var<storage, read_write> s_uv_sss: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn cs_unpack_gbuffer(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_unpack.dims.x;
    let h = u_unpack.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let depth_uv = (vec2<f32>(coord) + vec2<f32>(0.5)) / vec2<f32>(f32(w), f32(h));

    // Use textureSampleLevel with a nearest non-filtering sampler instead of textureLoad:
    // Naga's GLSL backend rejects textureLoad on texture_depth_2d.
    let depth = textureSampleLevel(t_depth, s_depth, depth_uv, 0);
    s_depth_ndc[idx] = depth;

    if (depth >= 0.99999) {
        s_surfaces[idx] = ClusteredDecalSurface(
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0),
            vec4<f32>(1.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0),
        );
        s_motion_uv[idx] = vec2<f32>(0.0, 0.0);
        s_uv_sss[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    let g0 = textureLoad(t_g0, coord, 0);
    let g1 = textureLoad(t_g1, coord, 0);
    let g2 = textureLoad(t_g2, coord, 0);
    let g3 = textureLoad(t_g3, coord, 0);

    let n_len = length(g0.xyz);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), g0.xyz / max(n_len, 1e-5), n_len > 1e-4);

    // 0x3FFFFFFFu is a safe finite normal f32 bitmask with all 20 Godot render layers active
    let mask_f = bitcast<f32>(0x3fffffffu);

    // Decode the g0 alpha: <7.5 is the legacy sss + receiver*2 encoding, the
    // 8+quantized range carries AO (a4), receiver, sss (s4).
    let packed_alpha = max(g0.a, 0.0);
    var surface_ao = 1.0;
    var receiver = floor(packed_alpha * 0.5);
    var sss = clamp(packed_alpha - receiver * 2.0, 0.0, 1.0);
    if (packed_alpha >= 7.5) {
        let v = u32(floor(packed_alpha)) - 8u;
        let a4 = v / 48u;
        let rx = (v % 48u) / 16u;
        let s4 = v % 16u;
        surface_ao = f32(a4) / 15.0;
        receiver = f32(rx);
        sss = f32(s4) / 15.0;
    }
    s_uv_sss[idx] = vec4<f32>(g3.z, g3.w, sss, receiver);

    s_surfaces[idx] = ClusteredDecalSurface(
        vec4<f32>(n, 1.0),
        vec4<f32>(max(g1.rgb, vec3<f32>(0.0)), 1.0),
        vec4<f32>(clamp(surface_ao, 0.0, 1.0), clamp(g1.a, 0.04, 1.0), clamp(g2.a, 0.0, 1.0), mask_f),
        vec4<f32>(max(g2.rgb, vec3<f32>(0.0)), 0.0),
    );
    s_motion_uv[idx] = g3.xy;
    // Standard receiver ranges [0,1], [2,3] and [4,5] survive RGBA16F conversion.
}
"#;

/// Pass 7A: Direct Clustered Forward+ Cook-Torrance PBR + 4-Split CSM + Spot/Omni Shadow Atlas
/// (7 storage buffers <= 8 WebGPU limit).
const UNIFIED_DIRECT_PBR_WGSL: &str = r#"
struct GpuClusteredLight {
    position_range: vec4<f32>,
    direction_type: vec4<f32>,
    color_energy: vec4<f32>,
    spot_shadow: vec4<f32>,
    extra: vec4<f32>,
};

struct GpuCsmCascade {
    light_view_proj: mat4x4<f32>,
    split_params: vec4<f32>,
};

struct GpuShadowEntry {
    light_view_proj: mat4x4<f32>,
    atlas_rect: vec4<f32>,
    params: vec4<f32>,
};

struct GlobalUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    cam_pos: vec4<f32>,
    viewport_depth: vec4<f32>,
    cluster_log_params: vec4<f32>,
    cluster_grid_dims: vec4<u32>,
    light_counts: vec4<u32>,
    shadow_stabilize: vec4<f32>,
    clear_color: vec4<f32>,
    csm_cascades: array<GpuCsmCascade, 4>,
};

struct ClusteredDecalSurface {
    normal_and_valid: vec4<f32>,
    albedo: vec4<f32>,
    orm_and_mask: vec4<f32>,
    emission: vec4<f32>,
};

@group(0) @binding(0) var<uniform> global: GlobalUniforms;
@group(0) @binding(1) var shadow_atlas: texture_depth_2d_array;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var<storage, read> s_lights: array<GpuClusteredLight>;
@group(0) @binding(4) var<storage, read> s_cluster_counts: array<u32>;
@group(0) @binding(5) var<storage, read> s_cluster_indices: array<u32>;
@group(0) @binding(6) var<storage, read> s_shadow_entries: array<GpuShadowEntry>;

@group(1) @binding(0) var<storage, read> s_depth_ndc: array<f32>;
@group(1) @binding(1) var<storage, read> s_surfaces: array<ClusteredDecalSurface>;
@group(1) @binding(2) var<storage, read_write> s_direct_out: array<vec4<f32>>;

fn reconstruct_world_pos(px: u32, py: u32, depth_ndc: f32) -> vec3<f32> {
    let w = max(global.viewport_depth.x, 1.0);
    let h = max(global.viewport_depth.y, 1.0);
    let uv = vec2<f32>((f32(px) + 0.5) / w, (f32(py) + 0.5) / h);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth_ndc, 1.0);
    let world_h = global.inv_view_proj * ndc;
    return world_h.xyz / max(abs(world_h.w), 1e-6) * sign(world_h.w);
}

fn vogel_disk(sample_idx: u32, sample_count: u32, phi: f32) -> vec2<f32> {
    let r = sqrt((f32(sample_idx) + 0.5) / f32(sample_count));
    let theta = f32(sample_idx) * 2.3999632 + phi;
    return vec2<f32>(cos(theta) * r, sin(theta) * r);
}

fn compute_pcf_rotation_phase(world_pos: vec3<f32>, frag_xy: vec2<f32>) -> f32 {
    let mode = u32(global.shadow_stabilize.z + 0.5);
    if (mode == 2u) {
        let q = floor(world_pos * 16.0);
        let motion_active = select(0.0, 1.0, length(global.shadow_stabilize.xy) > 1e-6);
        let temporal = f32(global.light_counts.w & 15u) * 0.0625 * motion_active;
        let ign = fract(52.9829189 * fract(dot(q.xz + q.yy * 0.37, vec2<f32>(0.06711056, 0.00583715)) + temporal));
        return ign * 6.2831853;
    }
    let ign = fract(52.9829189 * fract(dot(frag_xy, vec2<f32>(0.06711056, 0.00583715))));
    return ign * 6.2831853;
}

fn sample_csm_cascade_pcf(
    cascade_idx: u32,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    depth_bias: f32,
    normal_bias: f32,
    softness_texels: f32,
    phi: f32,
) -> f32 {
    let cascade = global.csm_cascades[cascade_idx];
    let n_offset = max(normal_bias, cascade.split_params.z * 1.25);
    let biased_pos = world_pos + normal * n_offset;
    let clip = cascade.light_view_proj * vec4<f32>(biased_pos, 1.0);
    if (clip.w <= 1e-5) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth = ndc.z - depth_bias;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || depth < 0.0 || depth > 1.0) {
        return 1.0;
    }
    let inv_res = 1.0 / f32(max(global.light_counts.z, 64u));
    let radius = softness_texels * global.cluster_log_params.w * inv_res;
    let layer = i32(cascade.split_params.w + 0.5);
    var vis = 0.0;
    let taps = 12u;
    for (var s = 0u; s < taps; s = s + 1u) {
        let off = vogel_disk(s, taps, phi) * radius;
        let suv = clamp(uv + off, vec2<f32>(inv_res), vec2<f32>(1.0 - inv_res));
        vis = vis + textureSampleCompareLevel(shadow_atlas, shadow_sampler, suv, layer, depth);
    }
    return vis / f32(taps);
}

fn sample_directional_csm(
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    view_z: f32,
    light: GpuClusteredLight,
    phi: f32,
) -> f32 {
    if (light.spot_shadow.z < 0.0 || global.shadow_stabilize.w < 0.5) {
        return 1.0;
    }
    if (view_z > global.csm_cascades[3].split_params.y) {
        return 1.0;
    }
    var c_idx = 3u;
    if (view_z <= global.csm_cascades[0].split_params.y) {
        c_idx = 0u;
    } else if (view_z <= global.csm_cascades[1].split_params.y) {
        c_idx = 1u;
    } else if (view_z <= global.csm_cascades[2].split_params.y) {
        c_idx = 2u;
    }
    return sample_csm_cascade_pcf(
        c_idx,
        world_pos,
        normal,
        light.spot_shadow.w,
        light.extra.y,
        light.extra.w,
        phi,
    );
}

fn sample_atlas_entry_pcf(entry_idx: u32, world_pos: vec3<f32>, normal: vec3<f32>, phi: f32) -> f32 {
    let entry = s_shadow_entries[entry_idx];
    let biased_pos = world_pos + normal * entry.params.z;
    let clip = entry.light_view_proj * vec4<f32>(biased_pos, 1.0);
    if (clip.w <= 1e-5) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let face_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth = ndc.z - entry.params.y;
    if (face_uv.x < 0.0 || face_uv.x > 1.0 || face_uv.y < 0.0 || face_uv.y > 1.0 || depth < 0.0 || depth > 1.0) {
        return 1.0;
    }
    let inv_res = 1.0 / f32(max(global.light_counts.z, 64u));
    let rect_min = entry.atlas_rect.xy + vec2<f32>(inv_res);
    let rect_max = entry.atlas_rect.xy + entry.atlas_rect.zw - vec2<f32>(inv_res);
    let base_uv = entry.atlas_rect.xy + face_uv * entry.atlas_rect.zw;
    let radius = entry.params.w * inv_res;
    let layer = i32(entry.params.x + 0.5);
    var vis = 0.0;
    let taps = 8u;
    for (var s = 0u; s < taps; s = s + 1u) {
        let off = vogel_disk(s, taps, phi) * radius;
        let suv = clamp(base_uv + off, rect_min, rect_max);
        vis = vis + textureSampleCompareLevel(shadow_atlas, shadow_sampler, suv, layer, depth);
    }
    return vis / f32(taps);
}

fn select_omni_face(dir: vec3<f32>) -> u32 {
    let a = abs(dir);
    if (a.x >= a.y && a.x >= a.z) {
        return select(1u, 0u, dir.x >= 0.0);
    }
    if (a.y >= a.x && a.y >= a.z) {
        return select(3u, 2u, dir.y >= 0.0);
    }
    return select(5u, 4u, dir.z >= 0.0);
}

fn eval_cook_torrance_brdf(
    N: vec3<f32>,
    V: vec3<f32>,
    L: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    F0: vec3<f32>,
    anisotropy: vec4<f32>,
) -> vec3<f32> {
    let NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) {
        return vec3<f32>(0.0);
    }
    let H = normalize(V + L);
    let NdotV = max(dot(N, V), 0.001);
    let NdotH = max(dot(N, H), 0.0);
    let LdotH = max(dot(L, H), 0.0);

    let alpha = roughness * roughness;
    let alpha2 = alpha * alpha;
    let d_denom = NdotH * NdotH * (alpha2 - 1.0) + 1.0;
    let D = alpha2 / max(3.14159265 * d_denom * d_denom, 1e-6);

    let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    let g1_v = NdotV / (NdotV * (1.0 - k) + k);
    let g1_l = NdotL / (NdotL * (1.0 - k) + k);
    let G = g1_v * g1_l;

    let F = F0 + (vec3<f32>(1.0) - F0) * pow(clamp(1.0 - LdotH, 0.0, 1.0), 5.0);
    let kD = (vec3<f32>(1.0) - F) * (1.0 - metallic);
    let diffuse = kD * albedo / 3.14159265;
    var specular = (D * G * F) / max(4.0 * NdotV * NdotL, 0.001);
    if (anisotropy.w > 0.0) {
        let t = anisotropy.xyz;
        let b = cross(N, t);
        // Elliptical GGX and height-correlated Smith visibility as defined by
        // KHR_materials_anisotropy. The enlarged axis follows the source map.
        let alpha_t = mix(alpha, 1.0, anisotropy.w * anisotropy.w);
        let half_scaled = vec3<f32>(dot(H, t) / alpha_t, dot(H, b) / alpha, NdotH);
        let d = dot(half_scaled, half_scaled);
        let distribution = 1.0 / max(3.14159265 * alpha_t * alpha * d * d, 1e-8);
        let view_scaled = vec3<f32>(alpha_t * dot(V, t), alpha * dot(V, b), NdotV);
        let light_scaled = vec3<f32>(alpha_t * dot(L, t), alpha * dot(L, b), NdotL);
        let masking = min(0.5 / max(NdotL * length(view_scaled) + NdotV * length(light_scaled), 1e-6), 1.0);
        specular = F * distribution * masking;
    }
    return (diffuse + specular) * NdotL;
}

fn unified_direct_lighting(
    world_pos: vec3<f32>, N: vec3<f32>, albedo: vec3<f32>, roughness: f32,
    metallic: f32, frag_xy: vec2<f32>, anisotropy: vec4<f32>,
) -> vec3<f32> {
    let view_z = -(global.view * vec4<f32>(world_pos, 1.0)).z;
    let V = normalize(global.cam_pos.xyz - world_pos);
    let F0 = mix(vec3<f32>(0.04), albedo, metallic);
    let phi = compute_pcf_rotation_phase(world_pos, frag_xy);

    var direct = vec3<f32>(0.0);

    // 1. Directional lights with 4-split PSSM/CSM shadows
    let dir_count = global.light_counts.y;
    for (var i = 0u; i < dir_count; i = i + 1u) {
        let light = s_lights[i];
        let L = normalize(-light.direction_type.xyz);
        let energy = light.color_energy.w;
        if (energy <= 0.0) {
            continue;
        }
        let shadow = sample_directional_csm(world_pos, N, view_z, light, phi);
        let brdf = eval_cook_torrance_brdf(N, V, L, albedo, roughness, metallic, F0, anisotropy);
        direct = direct + brdf * light.color_energy.rgb * energy * shadow;
    }

    // 2. Clustered Forward+ Point & Spot lights with Atlas Shadows
    let gx = global.cluster_grid_dims.x;
    let gy = global.cluster_grid_dims.y;
    let gz = global.cluster_grid_dims.z;
    let max_per = global.cluster_grid_dims.w;

    let cx = min(u32(clamp(frag_xy.x / max(global.viewport_depth.x, 1.0), 0.0, 0.999999) * f32(gx)), gx - 1u);
    let cy = min(u32(clamp(frag_xy.y / max(global.viewport_depth.y, 1.0), 0.0, 0.999999) * f32(gy)), gy - 1u);
    let lin_z = clamp(view_z, max(global.viewport_depth.z, 1e-4), max(global.viewport_depth.w, 1.0));
    let cz_f = floor(log(lin_z) * global.cluster_log_params.x + global.cluster_log_params.y);
    let cz = min(u32(max(cz_f, 0.0)), gz - 1u);

    let cluster_idx = cx + cy * gx + cz * gx * gy;
    let local_count = min(s_cluster_counts[cluster_idx], max_per);
    let list_base = cluster_idx * max_per;

    for (var k = 0u; k < local_count; k = k + 1u) {
        let light_idx = s_cluster_indices[list_base + k];
        let light = s_lights[light_idx];
        let ltype = u32(light.direction_type.w + 0.5);
        let energy = light.color_energy.w;
        if (ltype == 0u || energy <= 0.0) {
            continue;
        }
        let to_light = light.position_range.xyz - world_pos;
        let dist = length(to_light);
        let range = max(light.position_range.w, 0.05);
        if (dist >= range || dist <= 1e-5) {
            continue;
        }
        let L = to_light / dist;
        let d_norm = clamp(dist / range, 0.0, 1.0);
        let d2 = d_norm * d_norm;
        let win = max(1.0 - d2 * d2, 0.0);
        let exp_p = clamp(light.extra.x, 0.25, 8.0);
        var atten = (win * win) / (pow(dist, exp_p) + 0.05);

        if (ltype == 2u) {
            let spot_dir = normalize(light.direction_type.xyz);
            let cos_theta = dot(spot_dir, -L);
            let cos_inner = light.spot_shadow.x;
            let cos_outer = light.spot_shadow.y;
            let t = clamp((cos_theta - cos_outer) / max(cos_inner - cos_outer, 1e-4), 0.0, 1.0);
            atten = atten * (t * t * (3.0 - 2.0 * t));
        }
        if (atten <= 1e-6) {
            continue;
        }

        var shadow = 1.0;
        let shadow_start = light.spot_shadow.z;
        if (shadow_start >= 0.0) {
            let base_entry = u32(shadow_start + 0.5);
            if (ltype == 2u) {
                shadow = sample_atlas_entry_pcf(base_entry, world_pos, N, phi);
            } else if (ltype == 1u && light.extra.z >= 5.5) {
                let face = select_omni_face(world_pos - light.position_range.xyz);
                shadow = sample_atlas_entry_pcf(base_entry + face, world_pos, N, phi);
            }
        }
        let brdf = eval_cook_torrance_brdf(N, V, L, albedo, roughness, metallic, F0, anisotropy);
        direct = direct + brdf * light.color_energy.rgb * energy * atten * shadow;
    }

    return direct;
}

@compute @workgroup_size(8, 8, 1)
fn cs_unified_direct_pbr(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(global.viewport_depth.x + 0.5);
    let h = u32(global.viewport_depth.y + 0.5);
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let depth = s_depth_ndc[idx];
    let surf = s_surfaces[idx];
    if (surf.normal_and_valid.w <= 0.5 || depth >= 0.99999) {
        s_direct_out[idx] = global.clear_color;
        return;
    }
    let world_pos = reconstruct_world_pos(gid.x, gid.y, depth);
    let frag_xy = vec2<f32>(gid.xy) + 0.5;
    let direct = unified_direct_lighting(world_pos, normalize(surf.normal_and_valid.xyz), surf.albedo.rgb,
        clamp(surf.orm_and_mask.y, 0.04, 1.0), clamp(surf.orm_and_mask.z, 0.0, 1.0), frag_xy, vec4<f32>(0.0));
    s_direct_out[idx] = vec4<f32>(direct + surf.emission.rgb, 1.0);
}
"#;

/// Pass 7B1: Indirect GI Probes (Box-Projected ReflectionProbe PMREM + SDFClipmapGI + LightmapShVolume)
/// (7 storage buffers <= 8 WebGPU limit).
const UNIFIED_PROBE_GI_WGSL: &str = r#"
struct ProbeGiCamUniform {
    inv_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    dims: vec4<u32>,
};

struct GpuReflectionProbe {
    inv_transform: mat4x4<f32>,
    world_pos_intensity: vec4<f32>,
    extents_blend: vec4<f32>,
    origin_offset_flags: vec4<f32>,
    ambient_layer: vec4<f32>,
};

struct GpuSdfGiCascade {
    origin_spacing: vec4<f32>,
    dims_offset: vec4<f32>,
    center_cell: vec4<f32>,
};

struct GpuIrradianceProbe {
    sh_c0: vec4<f32>,
    sh_cx: vec4<f32>,
    sh_cy: vec4<f32>,
    sh_cz: vec4<f32>,
};

struct GpuLightmapSh9Probe {
    c: array<vec4<f32>, 9>,
};

struct GiUniforms {
    counts: vec4<u32>,
    intensities: vec4<f32>,
    ambient_color: vec4<f32>,
    lightmap_min: vec4<f32>,
    lightmap_max: vec4<f32>,
    lightmap_dims: vec4<u32>,
    sdf_cascades: array<GpuSdfGiCascade, 4>,
};

struct ClusteredDecalSurface {
    normal_and_valid: vec4<f32>,
    albedo: vec4<f32>,
    orm_and_mask: vec4<f32>,
    emission: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_cam: ProbeGiCamUniform;
@group(0) @binding(1) var<uniform> u_gi: GiUniforms;
@group(0) @binding(2) var t_pmrem: texture_cube_array<f32>;
@group(0) @binding(3) var s_pmrem: sampler;
@group(0) @binding(4) var<storage, read> s_reflection_probes: array<GpuReflectionProbe>;
@group(0) @binding(5) var<storage, read> s_sdf_probes: array<GpuIrradianceProbe>;
@group(0) @binding(6) var<storage, read> s_lightmap_sh: array<GpuLightmapSh9Probe>;

@group(1) @binding(0) var<storage, read> s_depth_ndc: array<f32>;
@group(1) @binding(1) var<storage, read> s_surfaces: array<ClusteredDecalSurface>;
@group(1) @binding(2) var<storage, read_write> s_indirect_diff: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read_write> s_indirect_spec: array<vec4<f32>>;

fn reconstruct_world_pos(px: u32, py: u32, depth_ndc: f32) -> vec3<f32> {
    let w = f32(max(u_cam.dims.x, 1u));
    let h = f32(max(u_cam.dims.y, 1u));
    let uv = vec2<f32>((f32(px) + 0.5) / w, (f32(py) + 0.5) / h);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth_ndc, 1.0);
    let world_h = u_cam.inv_view_proj * ndc;
    return world_h.xyz / max(abs(world_h.w), 1e-6) * sign(world_h.w);
}

fn env_brdf_approx(roughness: f32, ndotv: f32) -> vec2<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * ndotv)) * r.x + r.y;
    return vec2<f32>(-1.04, 1.04) * a004 + r.zw;
}

fn eval_reflection_ibl(world_pos: vec3<f32>, N: vec3<f32>, V: vec3<f32>, roughness: f32, F0: vec3<f32>) -> vec3<f32> {
    let R = reflect(-V, N);
    let ndotv = clamp(dot(N, V), 0.001, 1.0);
    let lod = clamp(roughness, 0.0, 1.0) * f32(u_gi.counts.w);

    var accum_env = vec3<f32>(0.0);
    var total_w = 0.0;
    let probe_count = u_gi.counts.x;
    for (var i = 0u; i < probe_count; i = i + 1u) {
        let probe = s_reflection_probes[i];
        let local_p = (probe.inv_transform * vec4<f32>(world_pos, 1.0)).xyz;
        let ext = probe.extents_blend.xyz;
        if (abs(local_p.x) > ext.x || abs(local_p.y) > ext.y || abs(local_p.z) > ext.z) {
            continue;
        }
        let d_wall = min(ext.x - abs(local_p.x), min(ext.y - abs(local_p.y), ext.z - abs(local_p.z)));
        let t = clamp(d_wall / max(probe.extents_blend.w, 1e-4), 0.0, 1.0);
        let w = t * t * (3.0 - 2.0 * t);
        if (w <= 1e-5) {
            continue;
        }
        var sample_dir = R;
        let flags = u32(probe.origin_offset_flags.w + 0.5);
        if ((flags & 1u) != 0u) {
            let r_local = normalize((probe.inv_transform * vec4<f32>(R, 0.0)).xyz);
            let safe_inv = vec3<f32>(
                select(1e6, 1.0 / r_local.x, abs(r_local.x) > 1e-6),
                select(1e6, 1.0 / r_local.y, abs(r_local.y) > 1e-6),
                select(1e6, 1.0 / r_local.z, abs(r_local.z) > 1e-6),
            );
            let t_max = max((ext - local_p) * safe_inv, (-ext - local_p) * safe_inv);
            let t_hit = max(min(t_max.x, min(t_max.y, t_max.z)), 0.0);
            let corr_local = normalize(local_p + r_local * t_hit - probe.origin_offset_flags.xyz);
            let rot_t = transpose(mat3x3<f32>(
                probe.inv_transform[0].xyz,
                probe.inv_transform[1].xyz,
                probe.inv_transform[2].xyz,
            ));
            sample_dir = normalize(rot_t * corr_local);
        }
        let layer = i32(probe.ambient_layer.w + 0.5);
        let env_col = textureSampleLevel(t_pmrem, s_pmrem, sample_dir, layer, lod).rgb * probe.world_pos_intensity.w;
        accum_env = accum_env + env_col * w;
        total_w = total_w + w;
    }

    let sky_env = textureSampleLevel(t_pmrem, s_pmrem, R, 0, lod).rgb * u_gi.intensities.x;
    var blended_env: vec3<f32>;
    if (total_w > 1.0) {
        blended_env = accum_env / total_w;
    } else {
        blended_env = accum_env + sky_env * (1.0 - total_w);
    }
    let dfg = env_brdf_approx(roughness, ndotv);
    return blended_env * (F0 * dfg.x + vec3<f32>(dfg.y));
}

fn eval_sdf_clipmap_gi(world_pos: vec3<f32>, N: vec3<f32>) -> vec3<f32> {
    let cascade_count = min(u_gi.counts.y, 4u);
    if (cascade_count == 0u || u_gi.intensities.y <= 1e-5) {
        return vec3<f32>(0.0);
    }
    var accum = vec3<f32>(0.0);
    var remaining = 1.0;
    for (var c = 0u; c < cascade_count; c = c + 1u) {
        if (remaining <= 1e-4) {
            break;
        }
        let casc = u_gi.sdf_cascades[c];
        if (casc.dims_offset.w < 0.5) {
            continue;
        }
        let spacing = max(casc.origin_spacing.w, 1e-3);
        let p_dim = u32(casc.dims_offset.x + 0.5);
        let base_off = u32(casc.dims_offset.y + 0.5);
        let max_c = f32(p_dim - 1u);
        let rel = (world_pos + N * (spacing * 0.15) - casc.origin_spacing.xyz) / spacing;
        if (rel.x < 0.0 || rel.y < 0.0 || rel.z < 0.0 || rel.x > max_c || rel.y > max_c || rel.z > max_c) {
            continue;
        }
        let x0 = min(u32(floor(rel.x)), p_dim - 1u);
        let y0 = min(u32(floor(rel.y)), p_dim - 1u);
        let z0 = min(u32(floor(rel.z)), p_dim - 1u);
        let x1 = min(x0 + 1u, p_dim - 1u);
        let y1 = min(y0 + 1u, p_dim - 1u);
        let z1 = min(z0 + 1u, p_dim - 1u);
        let fx = rel.x - f32(x0);
        let fy = rel.y - f32(y0);
        let fz = rel.z - f32(z0);
        var c_irr = vec3<f32>(0.0);
        var c_w = 0.0;
        for (var dz = 0u; dz <= 1u; dz = dz + 1u) {
            let pz = select(z0, z1, dz == 1u);
            let wz = select(1.0 - fz, fz, dz == 1u);
            for (var dy = 0u; dy <= 1u; dy = dy + 1u) {
                let py = select(y0, y1, dy == 1u);
                let wy = select(1.0 - fy, fy, dy == 1u);
                for (var dx = 0u; dx <= 1u; dx = dx + 1u) {
                    let px = select(x0, x1, dx == 1u);
                    let wx = select(1.0 - fx, fx, dx == 1u);
                    let idx = base_off + px + py * p_dim + pz * p_dim * p_dim;
                    let probe = s_sdf_probes[idx];
                    let val = clamp(probe.sh_c0.w, 0.0, 1.0);
                    if (val <= 1e-4) {
                        continue;
                    }
                    let w = wx * wy * wz * val;
                    let irr = max(
                        probe.sh_c0.rgb + probe.sh_cx.rgb * N.x + probe.sh_cy.rgb * N.y + probe.sh_cz.rgb * N.z,
                        vec3<f32>(0.0),
                    );
                    c_irr = c_irr + irr * w;
                    c_w = c_w + w;
                }
            }
        }
        if (c_w > 1e-6) {
            accum = accum + (c_irr / c_w) * remaining;
            remaining = 0.0;
        }
    }
    return accum * u_gi.intensities.y;
}

fn eval_sh9_probe(probe_idx: u32, N: vec3<f32>) -> vec3<f32> {
    let p = s_lightmap_sh[probe_idx];
    let x = N.x;
    let y = N.y;
    let z = N.z;
    var irr = p.c[0].rgb * 0.2820948;
    irr = irr + p.c[1].rgb * (0.48860252 * y * 0.6666667);
    irr = irr + p.c[2].rgb * (0.48860252 * z * 0.6666667);
    irr = irr + p.c[3].rgb * (0.48860252 * x * 0.6666667);
    irr = irr + p.c[4].rgb * (1.0925485 * x * y * 0.25);
    irr = irr + p.c[5].rgb * (1.0925485 * y * z * 0.25);
    irr = irr + p.c[6].rgb * (0.31539157 * (3.0 * z * z - 1.0) * 0.25);
    irr = irr + p.c[7].rgb * (1.0925485 * x * z * 0.25);
    irr = irr + p.c[8].rgb * (0.54627424 * (x * x - y * y) * 0.25);
    return max(irr, vec3<f32>(0.0));
}

fn eval_lightmap_sh(world_pos: vec3<f32>, N: vec3<f32>) -> vec3<f32> {
    if (u_gi.counts.z == 0u || u_gi.intensities.z <= 1e-5) {
        return vec3<f32>(0.0);
    }
    let span = max(u_gi.lightmap_max.xyz - u_gi.lightmap_min.xyz, vec3<f32>(1e-3));
    let uvw = clamp((world_pos - u_gi.lightmap_min.xyz) / span, vec3<f32>(0.0), vec3<f32>(1.0));
    let dx = u_gi.lightmap_dims.x;
    let dy = u_gi.lightmap_dims.y;
    let dz = u_gi.lightmap_dims.z;
    let fx = uvw.x * f32(dx - 1u);
    let fy = uvw.y * f32(dy - 1u);
    let fz = uvw.z * f32(dz - 1u);
    let x0 = min(u32(floor(fx)), dx - 1u);
    let y0 = min(u32(floor(fy)), dy - 1u);
    let z0 = min(u32(floor(fz)), dz - 1u);
    let x1 = min(x0 + 1u, dx - 1u);
    let y1 = min(y0 + 1u, dy - 1u);
    let z1 = min(z0 + 1u, dz - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let tz = fz - f32(z0);

    let c00 = mix(eval_sh9_probe(x0 + y0 * dx + z0 * dx * dy, N), eval_sh9_probe(x1 + y0 * dx + z0 * dx * dy, N), tx);
    let c10 = mix(eval_sh9_probe(x0 + y1 * dx + z0 * dx * dy, N), eval_sh9_probe(x1 + y1 * dx + z0 * dx * dy, N), tx);
    let c01 = mix(eval_sh9_probe(x0 + y0 * dx + z1 * dx * dy, N), eval_sh9_probe(x1 + y0 * dx + z1 * dx * dy, N), tx);
    let c11 = mix(eval_sh9_probe(x0 + y1 * dx + z1 * dx * dy, N), eval_sh9_probe(x1 + y1 * dx + z1 * dx * dy, N), tx);
    return mix(mix(c00, c10, ty), mix(c01, c11, ty), tz) * u_gi.intensities.z;
}

@compute @workgroup_size(8, 8, 1)
fn cs_unified_probe_gi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_cam.dims.x;
    let h = u_cam.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let depth = s_depth_ndc[idx];
    let surf = s_surfaces[idx];
    if (surf.normal_and_valid.w <= 0.5 || depth >= 0.99999) {
        s_indirect_diff[idx] = vec4<f32>(0.0);
        s_indirect_spec[idx] = vec4<f32>(0.0);
        return;
    }

    let world_pos = reconstruct_world_pos(gid.x, gid.y, depth);
    let N = normalize(surf.normal_and_valid.xyz);
    let V = normalize(u_cam.cam_pos.xyz - world_pos);
    let albedo = surf.albedo.rgb;
    let ao_surface = clamp(surf.orm_and_mask.x, 0.0, 1.0);
    let roughness = clamp(surf.orm_and_mask.y, 0.04, 1.0);
    let metallic = clamp(surf.orm_and_mask.z, 0.0, 1.0);
    let F0 = mix(vec3<f32>(0.04), albedo, metallic);

    let spec_ibl = eval_reflection_ibl(world_pos, N, V, roughness, F0) * ao_surface;
    let sdf_gi = eval_sdf_clipmap_gi(world_pos, N);
    let lm_sh = eval_lightmap_sh(world_pos, N);
    let base_amb = u_gi.ambient_color.rgb * u_gi.intensities.w;

    let ndotv = clamp(dot(N, V), 0.001, 1.0);
    let F_ibl = F0 + (max(vec3<f32>(1.0 - roughness), F0) - F0) * pow(1.0 - ndotv, 5.0);
    let kD_ibl = (vec3<f32>(1.0) - F_ibl) * (1.0 - metallic);
    let diffuse_gi = kD_ibl * albedo * (base_amb + sdf_gi + lm_sh) * ao_surface;

    s_indirect_diff[idx] = vec4<f32>(diffuse_gi, 0.0);
    s_indirect_spec[idx] = vec4<f32>(spec_ibl, 0.0);
}
"#;

/// Pass 7B2: Baked `LightmapBakeOutput` L1 SH + `TetrahedralProbeVolume` SH9 barycentric GI
/// (6 storage buffers <= 8 WebGPU limit).
const UNIFIED_BAKED_LIGHTMAP_GI_WGSL: &str = r#"
struct BakedLmUniforms {
    dims: vec4<u32>,         // x: w, y: h, z: lm_w, w: lm_h
    flags_tet_xy: vec4<u32>, // x: has_sh1, y: has_tet, z: tet_nx, w: tet_ny
    tet_z_pad: vec4<u32>,    // x: tet_nz
    inv_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    tet_bounds_min: vec4<f32>,
    tet_bounds_max: vec4<f32>,
    params: vec4<f32>,       // x: lm_intensity
};

struct ClusteredDecalSurface {
    normal_and_valid: vec4<f32>,
    albedo: vec4<f32>,
    orm_and_mask: vec4<f32>,
    emission: vec4<f32>,
};

struct LightmapSh1Texel {
    sh0: vec4<f32>,
    sh1_x: vec4<f32>,
    sh1_y: vec4<f32>,
    sh1_z: vec4<f32>,
};

struct Sh9Probe {
    position: vec4<f32>,
    sh: array<vec4<f32>, 9>,
};

@group(0) @binding(0) var<uniform> u_lm: BakedLmUniforms;
@group(0) @binding(1) var<storage, read> s_depth_ndc: array<f32>;
@group(0) @binding(2) var<storage, read> s_surfaces: array<ClusteredDecalSurface>;
@group(0) @binding(3) var<storage, read> s_uv_sss: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> s_lm_sh1: array<LightmapSh1Texel>;
@group(0) @binding(5) var<storage, read> s_tet_probes: array<Sh9Probe>;
@group(0) @binding(6) var<storage, read_write> s_indirect_diff: array<vec4<f32>>;

fn reconstruct_world_pos(px: u32, py: u32, depth_ndc: f32) -> vec3<f32> {
    let w = f32(max(u_lm.dims.x, 1u));
    let h = f32(max(u_lm.dims.y, 1u));
    let uv = vec2<f32>((f32(px) + 0.5) / w, (f32(py) + 0.5) / h);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth_ndc, 1.0);
    let world_h = u_lm.inv_view_proj * ndc;
    return world_h.xyz / max(abs(world_h.w), 1e-6) * sign(world_h.w);
}

fn eval_sh1_directional(t: LightmapSh1Texel, N: vec3<f32>) -> vec3<f32> {
    var out = vec3<f32>(0.0);
    let e0_r = max(t.sh0.x, 0.0);
    if (e0_r > 1e-6) {
        let m = vec3<f32>(t.sh1_x.x, t.sh1_y.x, t.sh1_z.x);
        let ml = length(m);
        let dl = clamp(ml / e0_r, 0.0, 1.0);
        let dom = select(N, m / max(ml, 1e-6), ml > 1e-5);
        out.x = e0_r * ((1.0 - dl) + dl * min((0.5 + 0.5 * dot(N, dom)) * 1.5, 1.5));
    }
    let e0_g = max(t.sh0.y, 0.0);
    if (e0_g > 1e-6) {
        let m = vec3<f32>(t.sh1_x.y, t.sh1_y.y, t.sh1_z.y);
        let ml = length(m);
        let dl = clamp(ml / e0_g, 0.0, 1.0);
        let dom = select(N, m / max(ml, 1e-6), ml > 1e-5);
        out.y = e0_g * ((1.0 - dl) + dl * min((0.5 + 0.5 * dot(N, dom)) * 1.5, 1.5));
    }
    let e0_b = max(t.sh0.z, 0.0);
    if (e0_b > 1e-6) {
        let m = vec3<f32>(t.sh1_x.z, t.sh1_y.z, t.sh1_z.z);
        let ml = length(m);
        let dl = clamp(ml / e0_b, 0.0, 1.0);
        let dom = select(N, m / max(ml, 1e-6), ml > 1e-5);
        out.z = e0_b * ((1.0 - dl) + dl * min((0.5 + 0.5 * dot(N, dom)) * 1.5, 1.5));
    }
    return max(out, vec3<f32>(0.0));
}

fn eval_tet_probe_sh9(p_idx: u32, N: vec3<f32>) -> vec3<f32> {
    let pr = s_tet_probes[p_idx];
    let x = N.x;
    let y = N.y;
    let z = N.z;
    var irr = pr.sh[0].xyz * 0.2820948;
    irr = irr + pr.sh[1].xyz * (0.4886025 * y * 0.6666667);
    irr = irr + pr.sh[2].xyz * (0.4886025 * z * 0.6666667);
    irr = irr + pr.sh[3].xyz * (0.4886025 * x * 0.6666667);
    irr = irr + pr.sh[4].xyz * (1.0925484 * x * y * 0.25);
    irr = irr + pr.sh[5].xyz * (1.0925484 * y * z * 0.25);
    irr = irr + pr.sh[6].xyz * (0.31539157 * (3.0 * z * z - 1.0) * 0.25);
    irr = irr + pr.sh[7].xyz * (1.0925484 * x * z * 0.25);
    irr = irr + pr.sh[8].xyz * (0.5462742 * (x * x - y * y) * 0.25);
    return max(irr, vec3<f32>(0.0));
}

fn tet_barycentric(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> vec4<f32> {
    let vap = p - a;
    let vbp = p - b;
    let vab = b - a;
    let vac = c - a;
    let vad = d - a;
    let vbc = c - b;
    let vbd = d - b;
    let det = dot(vab, cross(vac, vad));
    if (abs(det) < 1e-8) {
        return vec4<f32>(0.25);
    }
    let inv = 1.0 / det;
    return vec4<f32>(
        dot(vbp, cross(vbd, vbc)) * inv,
        dot(vap, cross(vac, vad)) * inv,
        dot(vap, cross(vad, vab)) * inv,
        dot(vap, cross(vab, vac)) * inv,
    );
}

fn sample_tetrahedral_volume(world_pos: vec3<f32>, N: vec3<f32>) -> vec3<f32> {
    let nx = u_lm.flags_tet_xy.z;
    let ny = u_lm.flags_tet_xy.w;
    let nz = u_lm.tet_z_pad.x;
    if (nx < 2u || ny < 2u || nz < 2u) {
        return vec3<f32>(0.0);
    }
    let span = max(u_lm.tet_bounds_max.xyz - u_lm.tet_bounds_min.xyz, vec3<f32>(1e-4));
    let uvw = clamp((world_pos - u_lm.tet_bounds_min.xyz) / span, vec3<f32>(0.0), vec3<f32>(1.0));
    let ix = min(u32(floor(uvw.x * f32(nx - 1u))), nx - 2u);
    let iy = min(u32(floor(uvw.y * f32(ny - 1u))), ny - 2u);
    let iz = min(u32(floor(uvw.z * f32(nz - 1u))), nz - 2u);

    let c0 = (iz * ny + iy) * nx + ix;
    let c1 = c0 + 1u;
    let c2 = c0 + nx;
    let c3 = c2 + 1u;
    let c4 = c0 + nx * ny;
    let c5 = c4 + 1u;
    let c6 = c4 + nx;
    let c7 = c6 + 1u;

    let parity = ((ix + iy + iz) & 1u) == 0u;
    var tets: array<vec4<u32>, 5>;
    if (parity) {
        tets[0] = vec4<u32>(c0, c1, c3, c5);
        tets[1] = vec4<u32>(c0, c3, c2, c6);
        tets[2] = vec4<u32>(c0, c5, c4, c6);
        tets[3] = vec4<u32>(c3, c5, c6, c7);
        tets[4] = vec4<u32>(c0, c3, c5, c6);
    } else {
        tets[0] = vec4<u32>(c1, c2, c0, c4);
        tets[1] = vec4<u32>(c1, c3, c2, c7);
        tets[2] = vec4<u32>(c1, c4, c5, c7);
        tets[3] = vec4<u32>(c2, c6, c4, c7);
        tets[4] = vec4<u32>(c1, c2, c4, c7);
    }

    let p_clamped = u_lm.tet_bounds_min.xyz + uvw * span;
    var best_tet = tets[4];
    var best_bary = vec4<f32>(0.25);
    var best_min = -1e10;
    for (var ti = 0u; ti < 5u; ti = ti + 1u) {
        let t = tets[ti];
        let b = tet_barycentric(
            p_clamped,
            s_tet_probes[t.x].position.xyz,
            s_tet_probes[t.y].position.xyz,
            s_tet_probes[t.z].position.xyz,
            s_tet_probes[t.w].position.xyz,
        );
        let mb = min(min(b.x, b.y), min(b.z, b.w));
        if (mb > best_min) {
            best_min = mb;
            best_tet = t;
            best_bary = b;
        }
        if (mb >= -1e-4) {
            break;
        }
    }
    let wb = max(best_bary, vec4<f32>(0.0));
    let wsum = max(wb.x + wb.y + wb.z + wb.w, 1e-6);
    let wn = wb / wsum;
    return eval_tet_probe_sh9(best_tet.x, N) * wn.x
        + eval_tet_probe_sh9(best_tet.y, N) * wn.y
        + eval_tet_probe_sh9(best_tet.z, N) * wn.z
        + eval_tet_probe_sh9(best_tet.w, N) * wn.w;
}

@compute @workgroup_size(8, 8, 1)
fn cs_unified_baked_lightmap_gi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_lm.dims.x;
    let h = u_lm.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let depth = s_depth_ndc[idx];
    let surf = s_surfaces[idx];
    if (surf.normal_and_valid.w <= 0.5 || depth >= 0.99999) {
        return;
    }
    let N = normalize(surf.normal_and_valid.xyz);
    let world_pos = reconstruct_world_pos(gid.x, gid.y, depth);
    let uv_sss = s_uv_sss[idx];
    let uv = clamp(uv_sss.xy, vec2<f32>(0.0), vec2<f32>(0.99999));
    let probes_only = uv_sss.w == 1.0;
    let prefer_atlas = uv_sss.w == 2.0;

    var baked_irr = vec3<f32>(0.0);
    var atlas_sampled = false;
    if (!probes_only && u_lm.flags_tet_xy.x != 0u && u_lm.dims.z > 0u && u_lm.dims.w > 0u) {
        let lx = min(u32(uv.x * f32(u_lm.dims.z)), u_lm.dims.z - 1u);
        let ly = min(u32(uv.y * f32(u_lm.dims.w)), u_lm.dims.w - 1u);
        let texel = s_lm_sh1[ly * u_lm.dims.z + lx];
        if (texel.sh0.w > 0.5) {
            baked_irr = eval_sh1_directional(texel, N);
            atlas_sampled = true;
        }
    }
    if (u_lm.flags_tet_xy.y != 0u && (!prefer_atlas || !atlas_sampled)) {
        baked_irr = baked_irr + sample_tetrahedral_volume(world_pos, N);
    }

    let albedo = surf.albedo.rgb;
    let metallic = clamp(surf.orm_and_mask.z, 0.0, 1.0);
    let ao_surface = clamp(surf.orm_and_mask.x, 0.0, 1.0);
    let contrib = albedo * (1.0 - metallic) * baked_irr * u_lm.params.x * ao_surface;
    s_indirect_diff[idx] = s_indirect_diff[idx] + vec4<f32>(contrib, 0.0);
}
"#;

/// GPU-driven HDR additive particle billboard & ribbon trail shader pulling directly from
/// [`AdvancedParticlesGpuRunner`] resident storage buffers (zero CPU readbacks).
const UNIFIED_PARTICLE_HDR_WGSL: &str = r#"
struct ParticleCam {
    view_proj: mat4x4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    params: vec4<u32>,
};

struct AdvancedGpuParticle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    color_size: vec4<f32>,
    state_meta: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_pcam: ParticleCam;
@group(0) @binding(1) var<storage, read> pt_particles: array<AdvancedGpuParticle>;
// Compact draw-only ribbon payload written by cs_build_trail_geometry: position.xyz plus the
// section colour alpha. The ribbon vertex shader takes rgb from the particle storage.
@group(0) @binding(2) var<storage, read> pt_ribbons: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> pt_alive: array<u32>;
@group(0) @binding(4) var<storage, read> pt_trail_alive: array<u32>;

struct VOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_particle_hdr(@builtin(vertex_index) vid: u32) -> VOut {
    var out: VOut;
    let slot = vid / 6u;
    let corner = vid % 6u;
    if (slot >= arrayLength(&pt_alive)) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }
    // GPU-compacted alive list: only slots the compaction pass appended are ever submitted by
    // the indirect draw (vertex_count = alive_count * 6), so dead particles are not drawn.
    let pi = pt_alive[slot];
    if (pi >= arrayLength(&pt_particles)) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }
    let p = pt_particles[pi];
    // Historic clamp × an optional per-effect radius scale (params.z, default 1.0 bits), so the
    // default path keeps the exact previous billboard size.
    let radius_scale = max(bitcast<f32>(u_pcam.params.z), 0.001);
    let radius = max(clamp(p.color_size.w, 0.05, 1.5), 0.18) * radius_scale;
    var sx = -1.0;
    var sy = -1.0;
    if (corner == 1u) {
        sx = 1.0;
        sy = -1.0;
    } else if (corner == 2u || corner == 4u) {
        sx = 1.0;
        sy = 1.0;
    } else if (corner == 5u) {
        sx = -1.0;
        sy = 1.0;
    }
    let world_pos = p.pos_age.xyz
        + u_pcam.cam_right.xyz * (sx * radius)
        + u_pcam.cam_up.xyz * (sy * radius);
    out.clip_pos = u_pcam.view_proj * vec4<f32>(world_pos, 1.0);
    out.color = vec4<f32>(p.color_size.rgb, 1.0);
    return out;
}

@vertex
fn vs_particle_ribbon_hdr(@builtin(vertex_index) vid: u32) -> VOut {
    var out: VOut;
    let verts_per_particle = max(u_pcam.params.x, 1u);
    let slot = vid / verts_per_particle;
    if (slot >= arrayLength(&pt_trail_alive)) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }
    let pi = pt_trail_alive[slot];
    let vertex = pi * verts_per_particle + (vid % verts_per_particle);
    if (vertex >= arrayLength(&pt_ribbons)) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }
    let tv = pt_ribbons[vertex];
    out.clip_pos = u_pcam.view_proj * vec4<f32>(tv.xyz, 1.0);
    out.color = vec4<f32>(pt_particles[pi].color_size.xyz, tv.w);
    return out;
}

@fragment
fn fs_particle_hdr(in: VOut) -> @location(0) vec4<f32> {
    return in.color;
}
"#;

/// Zero-readback GPU compute pack bridging Unified G-buffer & depth buffers into canonical
/// 64-byte [`RaysHouseSurface`] records for Wave 2 `rays_house` passes.
const UNIFIED_RAYS_SURFACE_PACK_WGSL: &str = r#"
struct CameraUniforms {
    view_proj: mat4x4<f32>,
    un_jittered_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    viewport_depth: vec4<f32>,
};

struct ClusteredDecalSurface {
    normal_and_valid: vec4<f32>,
    albedo: vec4<f32>,
    orm_and_mask: vec4<f32>,
    emission: vec4<f32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_cam: CameraUniforms;
@group(0) @binding(1) var<storage, read> s_depth_ndc: array<f32>;
@group(0) @binding(2) var<storage, read> s_surfaces: array<ClusteredDecalSurface>;
@group(0) @binding(3) var<storage, read> s_motion_uv: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> s_rays_surfaces: array<RaysHouseSurface>;

@compute @workgroup_size(8, 8, 1)
fn cs_pack_rays_house_surface(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(max(u_cam.viewport_depth.x, 1.0));
    let h = u32(max(u_cam.viewport_depth.y, 1.0));
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let depth_ndc = s_depth_ndc[idx];
    let surf = s_surfaces[idx];
    if (depth_ndc >= 0.99999 || surf.normal_and_valid.w <= 0.5) {
        s_rays_surfaces[idx] = RaysHouseSurface(
            vec4<f32>(0.0, 0.0, 0.0, -1.0),
            vec4<f32>(0.0, 1.0, 0.0, 1.0),
            vec4<f32>(0.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, -1.0),
        );
        return;
    }
    let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(w), (f32(gid.y) + 0.5) / f32(h));
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth_ndc, 1.0);
    let world_h = u_cam.inv_view_proj * ndc;
    let safe_w = select(world_h.w, 1e-6, abs(world_h.w) < 1e-6);
    let world_pos = world_h.xyz / safe_w;
    let view_z = max(-(u_cam.view * vec4<f32>(world_pos, 1.0)).z, u_cam.viewport_depth.z);
    let n_len = length(surf.normal_and_valid.xyz);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), surf.normal_and_valid.xyz / max(n_len, 1e-5), n_len > 1e-4);
    let roughness = clamp(surf.orm_and_mask.y, 0.02, 1.0);
    let albedo = clamp(surf.albedo.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let metallic = clamp(surf.orm_and_mask.z, 0.0, 1.0);
    let motion_px = -s_motion_uv[idx] * u_cam.viewport_depth.xy;
    s_rays_surfaces[idx] = RaysHouseSurface(
        vec4<f32>(world_pos, view_z),
        vec4<f32>(n, roughness),
        vec4<f32>(albedo, metallic),
        vec4<f32>(motion_px, 0.0, 0.0),
    );
}
"#;

/// Trace-resolution twin of [`UNIFIED_RAYS_SURFACE_PACK_WGSL`] + [`UNIFIED_GPU_HDR_COMBINE_WGSL`].
///
/// Rays House reads the packed surfaces and the pre-rays HDR only at the full-resolution pixel
/// each trace pixel maps to (`fx = min(gx * fw / tw, fw - 1)`, same for y). This pass packs and
/// combines just those pixels, in one dispatch at trace resolution, so a half-scale trace touches
/// a quarter of the bytes. The final blit rewrites every `s_linear_hdr` / `u_final_hdr` pixel.
const UNIFIED_RAYS_SPARSE_PACK_WGSL: &str = r#"
struct CameraUniforms {
    view_proj: mat4x4<f32>,
    un_jittered_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    viewport_depth: vec4<f32>,
};

struct ClusteredDecalSurface {
    normal_and_valid: vec4<f32>,
    albedo: vec4<f32>,
    orm_and_mask: vec4<f32>,
    emission: vec4<f32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

struct SparsePackUniforms {
    /// `[full_w, full_h, trace_w, trace_h]`
    dims: vec4<u32>,
    /// `x`: 1 when Rays House relights every surface and the unified lighting passes were
    /// skipped; then sky pixels take `clear` and surface pixels are not read.
    mode: vec4<u32>,
    clear: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_cam: CameraUniforms;
@group(0) @binding(1) var<uniform> u_sp: SparsePackUniforms;
@group(0) @binding(2) var<storage, read> s_depth_ndc: array<f32>;
@group(0) @binding(3) var<storage, read> s_surfaces: array<ClusteredDecalSurface>;
@group(0) @binding(4) var<storage, read> s_motion_uv: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> s_direct: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> s_ind_diff: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> s_ind_spec: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> s_rays_surfaces: array<RaysHouseSurface>;
@group(0) @binding(9) var<storage, read_write> s_linear_hdr: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn cs_pack_rays_house_sparse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = max(u_sp.dims.x, 1u);
    let h = max(u_sp.dims.y, 1u);
    let tw = max(u_sp.dims.z, 1u);
    let th = max(u_sp.dims.w, 1u);
    if (gid.x >= tw || gid.y >= th) {
        return;
    }
    let fx = min((gid.x * w) / tw, w - 1u);
    let fy = min((gid.y * h) / th, h - 1u);
    let idx = fy * w + fx;

    let depth_ndc = s_depth_ndc[idx];
    let surf = s_surfaces[idx];
    let sky = depth_ndc >= 0.99999 || surf.normal_and_valid.w <= 0.5;
    if (u_sp.mode.x == 1u) {
        // Same value the skipped direct pass writes for sky (indirect is zero there).
        let bg = select(vec3<f32>(0.0), max(u_sp.clear.rgb, vec3<f32>(0.0)), sky);
        s_linear_hdr[idx] = vec4<f32>(bg, 1.0);
    } else {
        s_linear_hdr[idx] = vec4<f32>(
            max(s_direct[idx].xyz + s_ind_diff[idx].xyz + s_ind_spec[idx].xyz, vec3<f32>(0.0)),
            1.0,
        );
    }

    if (sky) {
        s_rays_surfaces[idx] = RaysHouseSurface(
            vec4<f32>(0.0, 0.0, 0.0, -1.0),
            vec4<f32>(0.0, 1.0, 0.0, 1.0),
            vec4<f32>(0.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, -1.0),
        );
        return;
    }
    let uv = vec2<f32>((f32(fx) + 0.5) / f32(w), (f32(fy) + 0.5) / f32(h));
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth_ndc, 1.0);
    let world_h = u_cam.inv_view_proj * ndc;
    let safe_w = select(world_h.w, 1e-6, abs(world_h.w) < 1e-6);
    let world_pos = world_h.xyz / safe_w;
    let view_z = max(-(u_cam.view * vec4<f32>(world_pos, 1.0)).z, u_cam.viewport_depth.z);
    let n_len = length(surf.normal_and_valid.xyz);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), surf.normal_and_valid.xyz / max(n_len, 1e-5), n_len > 1e-4);
    let roughness = clamp(surf.orm_and_mask.y, 0.02, 1.0);
    let albedo = clamp(surf.albedo.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let metallic = clamp(surf.orm_and_mask.z, 0.0, 1.0);
    let motion_px = -s_motion_uv[idx] * vec2<f32>(f32(w), f32(h));
    s_rays_surfaces[idx] = RaysHouseSurface(
        vec4<f32>(world_pos, view_z),
        vec4<f32>(n, roughness),
        vec4<f32>(albedo, metallic),
        vec4<f32>(motion_px, 0.0, 0.0),
    );
}
"#;

/// Zero-readback GPU HDR combine pass: sums `s_direct + s_ind_diff + s_ind_spec` directly into
/// `s_linear_hdr` and `u_final_hdr` (`rgba16float` storage texture) with zero GPU->CPU readback.
const UNIFIED_GPU_HDR_COMBINE_WGSL: &str = r#"
struct HdrCombineUniforms {
    dims: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_comb: HdrCombineUniforms;
@group(0) @binding(1) var<storage, read> s_direct: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> s_ind_diff: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> s_ind_spec: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> s_linear_hdr: array<vec4<f32>>;
@group(0) @binding(5) var u_final_hdr_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_unified_gpu_hdr_combine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_comb.dims.x;
    let h = u_comb.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let hdr = vec4<f32>(
        max(s_direct[idx].xyz + s_ind_diff[idx].xyz + s_ind_spec[idx].xyz, vec3<f32>(0.0)),
        1.0,
    );
    s_linear_hdr[idx] = hdr;
    textureStore(u_final_hdr_out, vec2<i32>(i32(gid.x), i32(gid.y)), hdr);
}
"#;

// ============================================================================
// 4. UnifiedSceneRenderer Implementation
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ProbeGiCamUniform {
    inv_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    dims: [u32; 4],
}

#[derive(Debug)]
struct UnifiedGpuLayouts {
    cam_bgl: wgpu::BindGroupLayout,
    palette_bgl: wgpu::BindGroupLayout,
    model_bgl: wgpu::BindGroupLayout,
    imported_material: ImportedMaterialLayout,
    multimesh_bgl: wgpu::BindGroupLayout,
    shadow_global_bgl: wgpu::BindGroupLayout,
    cluster_bin_bgl: wgpu::BindGroupLayout,
    unpack_tex_bgl: wgpu::BindGroupLayout,
    unpack_buf_bgl: wgpu::BindGroupLayout,
    direct_global_bgl: wgpu::BindGroupLayout,
    direct_surf_bgl: wgpu::BindGroupLayout,
    probe_gi_bgl: wgpu::BindGroupLayout,
    probe_surf_bgl: wgpu::BindGroupLayout,
    baked_lm_bgl: wgpu::BindGroupLayout,
    particle_bgl: wgpu::BindGroupLayout,
    rays_pack_bgl: wgpu::BindGroupLayout,
    rays_sparse_pack_bgl: wgpu::BindGroupLayout,
    hdr_combine_bgl: wgpu::BindGroupLayout,
    tonemap_bgl: wgpu::BindGroupLayout,
    shadow_sampler: wgpu::Sampler,
    depth_sampler: wgpu::Sampler,
    pmrem_sampler: wgpu::Sampler,
    default_sampler: wgpu::Sampler,
    _def_tex_2d: wgpu::Texture,
    def_view_2d: wgpu::TextureView,
    _def_tex_cube: wgpu::Texture,
    def_view_cube: wgpu::TextureView,
    _def_tex_2d_array: wgpu::Texture,
    def_view_2d_array: wgpu::TextureView,
    _def_tex_3d: wgpu::Texture,
    def_view_3d: wgpu::TextureView,
}

#[derive(Debug)]
struct UnifiedPipelineKeys {
    gbuffer: RenderPipelineKey,
    multimesh_gbuffer: RenderPipelineKey,
    shadow: RenderPipelineKey,
    cluster_bin: ComputePipelineKey,
    unpack: ComputePipelineKey,
    direct_pbr: ComputePipelineKey,
    probe_gi: ComputePipelineKey,
    baked_lm: ComputePipelineKey,
    particle_hdr: RenderPipelineKey,
    particle_ribbon_hdr: RenderPipelineKey,
    rays_pack: ComputePipelineKey,
    rays_sparse_pack: ComputePipelineKey,
    hdr_combine: ComputePipelineKey,
    tonemap: RenderPipelineKey,
}

#[derive(Debug)]
struct CachedMultiMeshSlot {
    culler: MultiMeshIndirectGpu,
    culler_gen: u64,
    pool: GpuBufferPool,
    lod_u_bytes: Vec<u8>,
}

#[derive(Debug)]
struct CachedGdCustomTex {
    tex: wgpu::Texture,
    view: wgpu::TextureView,
    dims: (u32, u32),
    hash: u64,
    generation: u64,
}

#[derive(Debug, Default)]
struct CachedGdDrawSlot {
    pool: GpuBufferPool,
    custom_textures: BTreeMap<String, CachedGdCustomTex>,
    extra_metrics: GpuAllocMetrics,
}

#[derive(Debug, Default)]
struct UnifiedFrameScratch {
    visible_indices: Vec<usize>,
    occ_mins: Vec<Vec3>,
    occ_maxs: Vec<Vec3>,
    is_visible: Vec<bool>,
    packed_verts: Vec<HardwareVertex3D>,
    packed_indices: Vec<u32>,
    model_ubo_bytes: Vec<u8>,
    shadow_job_bytes: Vec<u8>,
    depth_ndc: Vec<f32>,
    surfaces: Vec<ClusteredDecalSurface>,
    motion_uv: Vec<[f32; 2]>,
    uv_sss: Vec<[f32; 4]>,
    direct_hdr: Vec<[f32; 4]>,
    ind_diff_hdr: Vec<[f32; 4]>,
    ind_spec_hdr: Vec<[f32; 4]>,
    combined_hdr: Vec<[f32; 4]>,
    reactive_mask: Vec<f32>,
    hdr_f16_bytes: Vec<u8>,
    pmrem_face_f16: Vec<u8>,
    overlay_raw: Vec<u8>,
    ldr_raw: Vec<u8>,
    sh1_texels: Vec<LightmapSh1Texel>,
}

/// Borrowed GPU-resident G-buffer, depth, motion-vector, [`RaysHouseSurface`], and linear-HDR
/// handles owned by [`UnifiedGpuCache`], ready for zero-readback Wave 2 `rays_house` passes.
#[derive(Debug)]
pub struct UnifiedResidentGpuHandles<'a> {
    pub width: u32,
    pub height: u32,
    pub g0_normal_valid: &'a CachedTexture2D,
    pub g1_albedo_roughness: &'a CachedTexture2D,
    pub g2_emission_metallic: &'a CachedTexture2D,
    pub g3_motion_uv_sss: &'a CachedTexture2D,
    pub depth_tex: &'a CachedTexture2D,
    pub final_hdr_tex: &'a CachedTexture2D,
    pub camera_uniform_buf: &'a wgpu::Buffer,
    pub depth_ndc_buf: &'a wgpu::Buffer,
    pub surface_buf: &'a wgpu::Buffer,
    pub motion_uv_buf: &'a wgpu::Buffer,
    pub uv_sss_buf: &'a wgpu::Buffer,
    pub linear_hdr_buf: Option<&'a wgpu::Buffer>,
    pub rays_surface_buf: Option<&'a wgpu::Buffer>,
}

/// Non-blocking 2-slot `map_async` staging ring buffer for telemetry/preview readbacks
/// without stalling the GPU pipeline (`PollType::Poll` only, never `wait_indefinitely`).
#[derive(Debug, Default)]
struct AsyncReadbackSlot {
    buffer: Option<wgpu::Buffer>,
    byte_len: u64,
    width: u32,
    height: u32,
    padded_row_bytes: u32,
    in_flight: bool,
    ready: Arc<AtomicBool>,
}

#[derive(Debug, Default)]
struct AsyncStagingReadbackRing {
    slots: [AsyncReadbackSlot; 2],
    write_cursor: usize,
}

impl AsyncStagingReadbackRing {
    fn poll_harvest_ready(&mut self, device: &wgpu::Device, out_rgba8: &mut Vec<u8>) -> bool {
        let _ = device.poll(wgpu::PollType::Poll);
        let read_idx = 1 - self.write_cursor;
        let slot = &mut self.slots[read_idx];
        if !slot.in_flight || !slot.ready.load(Ordering::Acquire) {
            return false;
        }
        let Some(buf) = slot.buffer.as_ref() else {
            slot.in_flight = false;
            return false;
        };
        let slice = buf.slice(..);
        if let Ok(mapped) = slice.get_mapped_range() {
            let unpadded = (slot.width * 4) as usize;
            let padded = slot.padded_row_bytes as usize;
            out_rgba8.clear();
            out_rgba8.reserve((slot.width as usize) * (slot.height as usize) * 4);
            for row in 0..(slot.height as usize) {
                let start = row * padded;
                if start + unpadded <= mapped.len() {
                    out_rgba8.extend_from_slice(&mapped[start..start + unpadded]);
                }
            }
            drop(mapped);
            buf.unmap();
            slot.in_flight = false;
            slot.ready.store(false, Ordering::Release);
            return true;
        }
        false
    }

    fn prepare_copy_slot(
        &mut self,
        device: &wgpu::Device,
        w: u32,
        h: u32,
        padded_row_bytes: u32,
    ) -> Option<&wgpu::Buffer> {
        let idx = self.write_cursor;
        let need_bytes = u64::from(padded_row_bytes) * u64::from(h);
        let slot = &mut self.slots[idx];
        if slot.in_flight {
            return None;
        }
        if slot.buffer.is_none() || slot.byte_len < need_bytes {
            slot.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("unified_async_readback_ring_slot"),
                size: need_bytes.max(256),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            slot.byte_len = need_bytes.max(256);
        }
        slot.width = w;
        slot.height = h;
        slot.padded_row_bytes = padded_row_bytes;
        slot.buffer.as_ref()
    }

    fn submit_async_map(&mut self) {
        let idx = self.write_cursor;
        let slot = &mut self.slots[idx];
        if let Some(buf) = slot.buffer.as_ref() {
            slot.ready.store(false, Ordering::Release);
            slot.in_flight = true;
            let flag = Arc::clone(&slot.ready);
            buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                if res.is_ok() {
                    flag.store(true, Ordering::Release);
                }
            });
        }
        self.write_cursor = 1 - self.write_cursor;
    }
}

/// Persistent GPU-resident texture, storage-buffer, and bind-group cache for [`UnifiedSceneRenderer`].
#[derive(Debug, Default)]
pub struct UnifiedGpuCache {
    pool: GpuBufferPool,
    pipeline_keys: Option<UnifiedPipelineKeys>,
    last_pmrem_fingerprint: Option<u64>,
    mm_slots: Vec<CachedMultiMeshSlot>,
    gd_materials: BTreeMap<u64, CompiledWgpuMaterialPipeline>,
    gd_slots: Vec<CachedGdDrawSlot>,
    imported_materials: ImportedMaterialCache,
    authored_grooms: Vec<AuthoredGroomPass>,
    transparent_material: Option<TransparentMaterialPass>,
    decals_runner: Option<ClusteredDecalsGpuRunner>,
    ssgi_runner: Option<SsgiGpuRunner>,
    sss_runner: Option<SssGpuRunner>,
    fog_runner: Option<VolumetricFogGpuRunner>,
    taa_runner: Option<TaaGpuRunner>,
    particles_runner: Option<AdvancedParticlesGpuRunner>,
    ray_pipeline: Option<RayPipeline>,
    gaussian_depth: Option<GaussianDepthResolve>,
    async_ring: AsyncStagingReadbackRing,
    extra_metrics: GpuAllocMetrics,
    resident_dims: Option<(u32, u32)>,
    has_gbuffer: bool,
    has_final_hdr: bool,
    has_rays_buffers: bool,
}

impl UnifiedGpuCache {
    /// Dimensions `(width, height)` of the most recently populated GPU-resident frame targets.
    #[inline]
    #[must_use]
    pub const fn resident_dims(&self) -> Option<(u32, u32)> {
        self.resident_dims
    }

    /// Borrow the 4 `Rgba16Float` G-buffer MRT textures (`u_g0..u_g3`) when populated.
    #[must_use]
    pub fn gbuffer_textures(&self) -> Option<[&CachedTexture2D; 4]> {
        self.has_gbuffer.then(|| {
            [
                self.pool.texture("u_g0"),
                self.pool.texture("u_g1"),
                self.pool.texture("u_g2"),
                self.pool.texture("u_g3"),
            ]
        })
    }

    /// Borrow the `Depth32Float` scene depth texture (`u_depth`) when populated.
    /// At frame end this includes accepted Gaussian relief from a full-resolution Rays House pass.
    #[must_use]
    pub fn depth_texture(&self) -> Option<&CachedTexture2D> {
        self.has_gbuffer.then(|| self.pool.texture("u_depth"))
    }

    /// Borrow the pre-tonemap linear HDR `Rgba16Float` texture (`u_final_hdr`) when populated.
    #[must_use]
    pub fn linear_hdr_texture(&self) -> Option<&CachedTexture2D> {
        self.has_final_hdr.then(|| self.pool.texture("u_final_hdr"))
    }

    /// Borrow the unpacked `[f32; pixel_count]` NDC depth storage buffer (`u_depth_stor`).
    #[must_use]
    pub fn depth_buffer(&self) -> Option<&wgpu::Buffer> {
        self.has_gbuffer.then(|| self.pool.buffer("u_depth_stor"))
    }

    /// Borrow the unpacked `[ClusteredDecalSurface; pixel_count]` storage buffer (`u_surf_stor`).
    #[must_use]
    pub fn surface_buffer(&self) -> Option<&wgpu::Buffer> {
        self.has_gbuffer.then(|| self.pool.buffer("u_surf_stor"))
    }

    /// Borrow the unpacked `[[f32; 2]; pixel_count]` motion-UV storage buffer (`u_motion_stor`).
    #[must_use]
    pub fn motion_buffer(&self) -> Option<&wgpu::Buffer> {
        self.has_gbuffer.then(|| self.pool.buffer("u_motion_stor"))
    }

    /// Borrow the pre-tonemap `[[f32; 4]; pixel_count]` linear HDR storage buffer (`u_linear_hdr_stor`),
    /// populated when [`UnifiedRayConfig::any_enabled`] is active.
    #[must_use]
    pub fn linear_hdr_buffer(&self) -> Option<&wgpu::Buffer> {
        self.has_rays_buffers
            .then(|| self.pool.buffer("u_linear_hdr_stor"))
    }

    /// Borrow the GPU-packed `[RaysHouseSurface; pixel_count]` storage buffer (`u_ray_surface_stor`),
    /// populated when [`UnifiedRayConfig::any_enabled`] is active. Only the pixels that Rays House
    /// traces are written unless `RayShaderChoice::full_surface_pack` is on (or Causal Matsynth
    /// needs the whole buffer).
    #[must_use]
    pub fn rays_surface_buffer(&self) -> Option<&wgpu::Buffer> {
        self.has_rays_buffers
            .then(|| self.pool.buffer("u_ray_surface_stor"))
    }

    /// Borrow all resident G-buffer, depth, motion-vector, [`RaysHouseSurface`], and linear-HDR
    /// GPU handles for Wave 2 `rays_house` pre-tonemap passes without CPU readbacks.
    #[must_use]
    pub fn resident_handles(&self) -> Option<UnifiedResidentGpuHandles<'_>> {
        let (width, height) = self.resident_dims?;
        if !self.has_gbuffer || !self.has_final_hdr {
            return None;
        }
        Some(UnifiedResidentGpuHandles {
            width,
            height,
            g0_normal_valid: self.pool.texture("u_g0"),
            g1_albedo_roughness: self.pool.texture("u_g1"),
            g2_emission_metallic: self.pool.texture("u_g2"),
            g3_motion_uv_sss: self.pool.texture("u_g3"),
            depth_tex: self.pool.texture("u_depth"),
            final_hdr_tex: self.pool.texture("u_final_hdr"),
            camera_uniform_buf: self.pool.buffer("u_cam"),
            depth_ndc_buf: self.pool.buffer("u_depth_stor"),
            surface_buf: self.pool.buffer("u_surf_stor"),
            motion_uv_buf: self.pool.buffer("u_motion_stor"),
            uv_sss_buf: self.pool.buffer("u_uv_sss_stor"),
            linear_hdr_buf: self.linear_hdr_buffer(),
            rays_surface_buf: self.rays_surface_buffer(),
        })
    }

    fn total_metrics(&self) -> GpuAllocMetrics {
        let mut m = self.pool.metrics().add(self.extra_metrics);
        for s in &self.mm_slots {
            m = m.add(s.pool.metrics());
        }
        for s in &self.gd_slots {
            m = m.add(s.pool.metrics()).add(s.extra_metrics);
        }
        if let Some(r) = &self.decals_runner {
            m = m.add(r.metrics());
        }
        if let Some(r) = &self.ssgi_runner {
            m = m.add(r.metrics());
        }
        if let Some(r) = &self.sss_runner {
            m = m.add(r.metrics());
        }
        if let Some(r) = &self.fog_runner {
            m = m.add(r.metrics());
        }
        if let Some(r) = &self.taa_runner {
            m = m.add(r.metrics());
        }
        if let Some(r) = &self.particles_runner {
            m = m.add(r.metrics());
        }
        if let Some(r) = &self.ray_pipeline {
            m = m.add(r.metrics());
        }
        m
    }
}

/// Stateful multi-pass Unified HDR Scene Renderer wiring every Wave 1 GPU subsystem together
/// behind a persistent [`PipelineCacheRegistry`], resize-on-demand [`GpuBufferPool`],
/// cached subpass runners, and cross-frame temporal history buffers (0 GPU allocs in steady state).
#[derive(Debug)]
pub struct UnifiedSceneRenderer {
    pipeline_cache: Option<PipelineCacheRegistry>,
    layouts: Option<UnifiedGpuLayouts>,
    gpu: UnifiedGpuCache,
    staging_ring: GpuStagingRing,
    staging_dedup_cache: HashMap<&'static str, (usize, u64)>,
    scratch: UnifiedFrameScratch,
    occlusion_rasterizer: MaskedOcclusionRasterizer,
    prev_camera: Option<PerspectiveCamera3D>,
    prev_ssr_rgba: Vec<[f32; 4]>,
    prev_fog_scatter_froxels: Vec<[f32; 4]>,
    prev_taa_history_hdr: Vec<[f32; 4]>,
    prev_history_dims: (u32, u32),
    prev_fog_dims: [u32; 3],
    /// Persistent shared GPU timestamp query set, lazily created by the first profile call.
    timestamp_pool: Option<UnifiedEncoderTimestampPool>,
}

/// Stage the particle-overlay camera uniform and cached `bg_particle` bind group for either the
/// blocking capture overlay or the zero-readback GPU-only overlay. Both overlays render the same
/// GPU-compacted indirect billboards/ribbons; only the color destination differs.
#[allow(clippy::too_many_arguments)]
fn ensure_unified_particle_overlay_bindings(
    gpu: &mut UnifiedGpuCache,
    staging_ring: &mut GpuStagingRing,
    dedup_cache: &mut HashMap<&'static str, (usize, u64)>,
    layouts: &UnifiedGpuLayouts,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    input: &UnifiedRenderFrameInput,
    active_cam: &PerspectiveCamera3D,
    active_vp: Mat4,
    gpu_particle_count: u32,
    gpu_ribbon_vcount: u32,
) {
    let inv_v = active_cam.view_matrix().inverse();
    let cam_right =
        Vec3::new(inv_v.x_axis.x, inv_v.x_axis.y, inv_v.x_axis.z).normalize_or_zero();
    let cam_up = Vec3::new(inv_v.y_axis.x, inv_v.y_axis.y, inv_v.y_axis.z).normalize_or_zero();
    let pcam = UnifiedParticleCamUniform {
        view_proj: active_vp.to_cols_array_2d(),
        cam_right: [cam_right.x, cam_right.y, cam_right.z, 0.0],
        cam_up: [cam_up.x, cam_up.y, cam_up.z, 0.0],
        params: [
            if gpu_particle_count > 0 {
                gpu_ribbon_vcount / gpu_particle_count
            } else {
                0
            },
            0,
            input
                .particles
                .as_ref()
                .map(|p| p.render_radius_scale.max(0.001).to_bits())
                .unwrap_or(1.0_f32.to_bits()),
            0,
        ],
    };
    write_pool_pod_dedup(
        staging_ring,
        dedup_cache,
        &mut gpu.pool,
        device,
        queue,
        "u_part_cam",
        &pcam,
        wgpu::BufferUsages::UNIFORM,
    );
    let runner = gpu.particles_runner.as_ref().expect("particles_runner");
    let pt_p = runner.particle_buffer().expect("pt_p");
    let pt_ribbon = runner.ribbon_draw_buffer().expect("pt_ribbon_draw");
    let pt_alive = runner.alive_index_buffer().expect("pt_alive");
    let pt_trail_alive = runner.trail_index_buffer().expect("pt_trail_alive");
    let pt_gen = gpu.pool.generation_hash(
        &["u_part_cam"],
        &[],
        &[
            runner.draw_resource_generation(),
            pt_p.size(),
            pt_ribbon.size(),
            pt_alive.size(),
            pt_trail_alive.size(),
        ],
    );
    let _ = gpu
        .pool
        .ensure_bind_group_with("bg_particle", pt_gen, |v| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("unified_particle_bg"),
                layout: &layouts.particle_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: v.buf("u_part_cam").as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: pt_p.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: pt_ribbon.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: pt_alive.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: pt_trail_alive.as_entire_binding(),
                    },
                ],
            })
        });
}

/// Maximum byte payload eligible for FNV-1a dirty-hash staging deduplication.
/// Larger buffers upload unconditionally so CPU hashing never exceeds staging copy cost.
const STAGING_DEDUP_MAX_BYTES: usize = 64 * 1024;

#[allow(clippy::too_many_arguments)]
#[inline]
fn write_pool_bytes_dedup(
    staging_ring: &mut GpuStagingRing,
    dedup_cache: &mut HashMap<&'static str, (usize, u64)>,
    pool: &mut GpuBufferPool,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    key: &'static str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
) {
    if bytes.len() <= STAGING_DEDUP_MAX_BYTES {
        let _ = staging_ring.stage_pool_bytes_dedup(
            pool,
            device,
            queue,
            key,
            bytes,
            usage,
            dedup_cache,
        );
    } else {
        dedup_cache.remove(key);
        let _ = staging_ring.stage_pool_bytes(pool, device, queue, key, bytes, usage);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn write_pool_pod_dedup<T: Pod>(
    staging_ring: &mut GpuStagingRing,
    dedup_cache: &mut HashMap<&'static str, (usize, u64)>,
    pool: &mut GpuBufferPool,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    key: &'static str,
    val: &T,
    usage: wgpu::BufferUsages,
) {
    write_pool_bytes_dedup(
        staging_ring,
        dedup_cache,
        pool,
        device,
        queue,
        key,
        bytemuck::bytes_of(val),
        usage,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn write_pool_slice_dedup<T: Pod>(
    staging_ring: &mut GpuStagingRing,
    dedup_cache: &mut HashMap<&'static str, (usize, u64)>,
    pool: &mut GpuBufferPool,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    key: &'static str,
    slice: &[T],
    usage: wgpu::BufferUsages,
) {
    write_pool_bytes_dedup(
        staging_ring,
        dedup_cache,
        pool,
        device,
        queue,
        key,
        bytemuck::cast_slice(slice),
        usage,
    );
}

/// Shared per-frame `wgpu::CommandEncoder` collapsing adjacent passes into a single
/// `queue.submit()`. Validation error scopes and synchronous `pop()` stalls are gated
/// behind `#[cfg(debug_assertions)]` so release frames never stall mid-pipeline.
struct FrameEncoder {
    encoder: wgpu::CommandEncoder,
    #[cfg(debug_assertions)]
    scope: wgpu::ErrorScopeGuard,
    #[cfg(debug_assertions)]
    label: &'static str,
}

impl FrameEncoder {
    fn new(device: &wgpu::Device, label: &'static str) -> Self {
        #[cfg(debug_assertions)]
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some(label),
        });
        Self {
            encoder,
            #[cfg(debug_assertions)]
            scope,
            #[cfg(debug_assertions)]
            label,
        }
    }

    #[inline]
    fn encoder_mut(&mut self) -> &mut wgpu::CommandEncoder {
        &mut self.encoder
    }

    fn finish_and_submit(self, queue: &wgpu::Queue) -> Result<(), RenderHardwareError> {
        queue.submit(Some(self.encoder.finish()));
        #[cfg(debug_assertions)]
        if let Some(err) = pollster::block_on(self.scope.pop()) {
            return Err(RenderHardwareError::Execution(format!(
                "{} validation error: {err}",
                self.label
            )));
        }
        Ok(())
    }
}

impl UnifiedSceneRenderer {
    /// Create a unified scene renderer bound to `render_device`'s hardware `wgpu::Device`
    /// (or deterministic software fallback when no hardware adapter is present).
    #[must_use]
    pub fn new(render_device: Option<&WgpuRenderDevice>) -> Self {
        let (pipeline_cache, layouts) =
            if let Some((device, queue)) = render_device.and_then(|d| d.device().zip(d.queue())) {
                let cfg = PipelineCacheConfig {
                    prewarm_worker_threads: 1,
                    identity_override: None,
                };
                let registry = PipelineCacheRegistry::with_initial_blob(device.clone(), cfg, None);
                let layouts = create_unified_layouts(device, queue);
                (Some(registry), Some(layouts))
            } else {
                (None, None)
            };

        Self {
            pipeline_cache,
            layouts,
            gpu: UnifiedGpuCache::default(),
            staging_ring: GpuStagingRing::new(),
            staging_dedup_cache: HashMap::new(),
            scratch: UnifiedFrameScratch::default(),
            occlusion_rasterizer: MaskedOcclusionRasterizer::new(256, 144),
            prev_camera: None,
            prev_ssr_rgba: Vec::new(),
            prev_fog_scatter_froxels: Vec::new(),
            prev_taa_history_hdr: Vec::new(),
            prev_history_dims: (0, 0),
            prev_fog_dims: [0, 0, 0],
            timestamp_pool: None,
        }
    }

    /// Access the persistent [`PipelineCacheRegistry`] (available when hardware GPU is active).
    #[must_use]
    pub fn pipeline_cache(&self) -> Option<&PipelineCacheRegistry> {
        self.pipeline_cache.as_ref()
    }

    /// Per-frame staging flush statistics from the most recent [`GpuStagingRing::flush`].
    #[inline]
    #[must_use]
    pub const fn last_staging_flush_stats(&self) -> StagingFlushStats {
        self.staging_ring.last_flush_stats()
    }

    /// Cumulative GPU texture/buffer/bind-group allocation & reuse metrics across all unified passes.
    #[must_use]
    pub fn gpu_alloc_metrics(&self) -> GpuAllocMetrics {
        self.gpu.total_metrics()
    }

    /// Cumulative instrumentation of the cached advanced-particle runner (`None` until a frame
    /// carried `UnifiedRenderFrameInput::particles`). Distinguishes a resident seed from the
    /// per-frame uploads/counter resets performed by the stateless oracle.
    #[must_use]
    pub fn particle_residency_metrics(&self) -> Option<ParticleResidencyMetrics> {
        self.gpu
            .particles_runner
            .as_ref()
            .map(AdvancedParticlesGpuRunner::residency_metrics)
    }

    /// Cumulative alive-compaction / indirect-argument counters of the cached particle runner.
    #[must_use]
    pub fn particle_compaction_metrics(&self) -> Option<ParticleCompactionMetrics> {
        self.gpu
            .particles_runner
            .as_ref()
            .map(AdvancedParticlesGpuRunner::compaction_metrics)
    }

    /// Cumulative spawn/burst-channel counters of the cached particle runner (`None` until a
    /// frame carried `UnifiedRenderFrameInput::particles`). Appends and GPU bursts are counted
    /// separately from whole-array `particle_state_uploads`.
    #[must_use]
    pub fn particle_spawn_metrics(&self) -> Option<ParticleSpawnMetrics> {
        self.gpu
            .particles_runner
            .as_ref()
            .map(AdvancedParticlesGpuRunner::spawn_metrics)
    }

    /// Verification-only readback of the GPU alive compaction (indirect argument blocks +
    /// compacted alive / trail index lists). Maps a staging buffer; the steady-state frame path
    /// never calls this.
    pub fn particle_compaction_readback(
        &mut self,
        render_device: Option<&WgpuRenderDevice>,
    ) -> Option<Result<ParticleCompactionReadback, RenderHardwareError>> {
        let render_device = render_device?;
        let (device, queue) = (render_device.device()?, render_device.queue()?);
        self.particle_compaction_readback_with_device(device, queue)
    }

    /// Additive companion to [`Self::particle_compaction_readback`] that takes explicit wgpu
    /// handles. A caller whose cached renderer is a field of the same device wrapper (for
    /// example `PlayerRuntime::render_device`) can clone the `wgpu::Device` / `wgpu::Queue`
    /// handles first and then borrow the renderer mutably without a conflicting borrow.
    /// Semantics are identical: verification-only staging readback, never called by a frame.
    pub fn particle_compaction_readback_with_device(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<Result<ParticleCompactionReadback, RenderHardwareError>> {
        let runner = self.gpu.particles_runner.as_mut()?;
        Some(runner.read_compaction_state(device, queue))
    }

    /// Borrow the GPU-resident cache holding G-buffer, depth, motion, and linear-HDR handles.
    #[inline]
    #[must_use]
    pub const fn gpu_cache(&self) -> &UnifiedGpuCache {
        &self.gpu
    }

    /// Borrow resident G-buffer, depth, motion-vector, [`RaysHouseSurface`], and linear-HDR
    /// handles for Wave 2 `rays_house` pre-tonemap passes.
    #[inline]
    #[must_use]
    pub fn resident_handles(&self) -> Option<UnifiedResidentGpuHandles<'_>> {
        self.gpu.resident_handles()
    }

    /// Borrow the persistent Rays House [`RayPipeline`] if already initialized.
    #[inline]
    #[must_use]
    pub fn ray_pipeline(&self) -> Option<&RayPipeline> {
        self.gpu.ray_pipeline.as_ref()
    }

    /// Borrow or lazily initialize the persistent Rays House [`RayPipeline`].
    #[inline]
    pub fn ray_pipeline_mut(&mut self) -> &mut RayPipeline {
        self.gpu.ray_pipeline.get_or_insert_with(RayPipeline::new)
    }

    /// Trace Rays House once more over the surfaces of the last frame, without drawing them
    /// again. `input` must describe the same view and scene; lights and materials may differ.
    pub(crate) fn retrace_rays(
        &mut self,
        render_device: Option<&WgpuRenderDevice>,
        input: &UnifiedRenderFrameInput,
    ) -> Result<(), RenderHardwareError> {
        let rd = render_device.ok_or_else(|| {
            RenderHardwareError::Execution("retrace_rays needs a render device".into())
        })?;
        let (w, h) = (input.width.max(1), input.height.max(1));
        let surface_bytes = u64::from(w) * u64::from(h) * size_of::<RaysHouseSurface>() as u64;
        if !self.gpu.has_rays_buffers
            || self.gpu.pool.buffer("u_ray_surface_stor").size() < surface_bytes
        {
            return Err(RenderHardwareError::Execution(
                "retrace_rays needs a frame drawn at the same size first".into(),
            ));
        }
        let mut active_cam = input.camera;
        active_cam.aspect_ratio = (w as f32) / (h as f32);
        let surf_buf_tag = self.gpu.pool.generation_hash(
            &["u_ray_surface_stor", "u_surf_stor", "u_linear_hdr_stor"],
            &[],
            &[],
        );
        let final_hdr_tag = self.gpu.pool.generation_hash(&[], &["u_final_hdr"], &[]);
        let ray_pipe = self.gpu.ray_pipeline.get_or_insert_with(RayPipeline::new);
        let (Some(device), Some(queue)) = (rd.device(), rd.queue()) else {
            return Err(RenderHardwareError::Execution(
                "retrace_rays needs a render device".into(),
            ));
        };
        ray_pipe.execute_pre_tonemap(
            rd,
            device,
            queue,
            input,
            &active_cam,
            [0.0, 0.0],
            self.gpu.pool.buffer("u_ray_surface_stor"),
            self.gpu.pool.buffer("u_surf_stor"),
            self.gpu.pool.buffer("u_linear_hdr_stor"),
            &self.gpu.pool.texture("u_final_hdr").view,
            surf_buf_tag,
            final_hdr_tag,
        )?;
        Ok(())
    }

    /// Exchange the Rays House pipelines, and with them all ray history, of two renderers.
    pub(crate) fn swap_ray_pipelines(&mut self, other: &mut Self) {
        std::mem::swap(&mut self.gpu.ray_pipeline, &mut other.gpu.ray_pipeline);
        for r in [&mut self.gpu.ray_pipeline, &mut other.gpu.ray_pipeline]
            .into_iter()
            .flatten()
        {
            r.mark_moved_to_new_renderer();
        }
    }

    /// Clear accumulated temporal histories (TAA, SSR, volumetric fog, previous camera) — e.g. on camera cut.
    pub fn reset_temporal_history(&mut self) {
        self.prev_camera = None;
        self.prev_ssr_rgba.clear();
        self.prev_fog_scatter_froxels.clear();
        self.prev_taa_history_hdr.clear();
        self.prev_history_dims = (0, 0);
        self.prev_fog_dims = [0, 0, 0];
        if let Some(r) = &mut self.gpu.ray_pipeline {
            r.reset_temporal_history();
        }
    }

    /// Execute the full unified multi-pass GPU rendering pipeline for one frame.
    pub fn render_frame(
        &mut self,
        render_device: Option<&WgpuRenderDevice>,
        input: &UnifiedRenderFrameInput,
    ) -> Result<UnifiedRenderFrameOutput, RenderHardwareError> {
        self.render_frame_inner(render_device, input, None, input.config.readback_mode, None)
    }

    /// Live zero-readback GPU-only frame execution: keeps G-buffer, lighting, HDR, and LDR
    /// targets 100% GPU-resident and blits directly into [`ZeroCopyViewportBridge`] on GPU with
    /// **zero `map_and_wait_read_buffers` stalls**.
    pub fn render_frame_zero_copy(
        &mut self,
        render_device: Option<&WgpuRenderDevice>,
        input: &UnifiedRenderFrameInput,
        viewport_bridge: Option<&mut ZeroCopyViewportBridge>,
    ) -> Result<UnifiedRenderFrameOutput, RenderHardwareError> {
        self.render_frame_inner(
            render_device,
            input,
            viewport_bridge,
            UnifiedReadbackMode::ZeroCopyGpuOnly,
            None,
        )
    }

    /// Opt-in blocking CPU readback helper reserved strictly for offline frame verification and
    /// golden-frame capture tests (`map_and_wait_read_buffers`).
    pub fn capture_frame_with_blocking_readback(
        &mut self,
        render_device: Option<&WgpuRenderDevice>,
        input: &UnifiedRenderFrameInput,
    ) -> Result<UnifiedRenderFrameOutput, RenderHardwareError> {
        self.render_frame_inner(
            render_device,
            input,
            None,
            UnifiedReadbackMode::BlockingCapture,
            None,
        )
    }

    /// Hardware-counter profile of the ordinary unified scene encoders, with no pixel readback.
    pub fn profile_frame(
        &mut self,
        render_device: &WgpuRenderDevice,
        input: &UnifiedRenderFrameInput,
    ) -> Result<UnifiedGpuProfileFrame, RenderHardwareError> {
        self.profile_frame_inner(render_device, input, UnifiedReadbackMode::ZeroCopyGpuOnly)
    }

    /// Hardware-counter profile of the **offline capture** path (`BlockingCapture`): unlike
    /// [`Self::profile_frame`] this records the blocking surface-overlay encoder (compiled
    /// `.gdshader` + indirect particle/ribbon draws) and returns the captured pixels as well.
    pub fn profile_frame_blocking_capture(
        &mut self,
        render_device: &WgpuRenderDevice,
        input: &UnifiedRenderFrameInput,
    ) -> Result<UnifiedGpuProfileFrame, RenderHardwareError> {
        self.profile_frame_inner(render_device, input, UnifiedReadbackMode::BlockingCapture)
    }

    /// Shared profile path: takes the renderer's persistent timestamp pool (creating it on
    /// first use), gives this frame a disjoint range of its shared query set, renders, then
    /// resolves that range only after the frame's submissions completed.
    fn profile_frame_inner(
        &mut self,
        render_device: &WgpuRenderDevice,
        input: &UnifiedRenderFrameInput,
        readback_mode: UnifiedReadbackMode,
    ) -> Result<UnifiedGpuProfileFrame, RenderHardwareError> {
        let (Some(device), Some(queue)) = (render_device.device(), render_device.queue()) else {
            return Err(RenderHardwareError::Execution(
                "GPU profile requires hardware rendering".into(),
            ));
        };
        let mut pool = match self.timestamp_pool.take() {
            Some(pool) => pool,
            None => UnifiedEncoderTimestampPool::new(device)?,
        };
        let outcome = (|| -> Result<UnifiedGpuProfileFrame, RenderHardwareError> {
            let mut profile = pool.begin_frame();
            let frame = self.render_frame_inner(
                Some(render_device),
                input,
                None,
                readback_mode,
                Some(&mut profile),
            )?;
            let resolved = profile.resolve(device, queue)?;
            Ok(UnifiedGpuProfileFrame {
                frame,
                commands: resolved.commands,
                gpu_timeline_span_ms: resolved.gpu_timeline_span_ms,
                timestamp_mode: resolved.timestamp_mode,
                query_capacity: UNIFIED_GPU_TIMING_FRAME_SLOTS,
                query_set_capacity: resolved.query_set_capacity,
                query_range_start: resolved.query_range_start,
                queries_written: resolved.queries_written,
                marker_dispatches: resolved.marker_dispatches,
                skipped_encoders: resolved.skipped_encoders,
                resolve_retries: resolved.resolve_retries,
                resolves_bitwise_equal: resolved.resolves_bitwise_equal,
                monotonic_per_frame: resolved.monotonic_per_frame,
                raw_ticks: resolved.raw_ticks,
            })
        })();
        self.timestamp_pool = Some(pool);
        outcome
    }

    fn render_frame_inner(
        &mut self,
        render_device: Option<&WgpuRenderDevice>,
        input: &UnifiedRenderFrameInput,
        viewport_bridge: Option<&mut ZeroCopyViewportBridge>,
        readback_mode: UnifiedReadbackMode,
        mut profile: Option<&mut UnifiedEncoderTimestamps<'_>>,
    ) -> Result<UnifiedRenderFrameOutput, RenderHardwareError> {
        input.validate_baked_lighting_receivers()?;
        self.staging_ring.begin_frame();
        let frame_t0 = Instant::now();
        let (w, h) = (input.width.max(1), input.height.max(1));
        let pixel_count = (w as usize) * (h as usize);

        let mut active_cam = input.camera;
        active_cam.aspect_ratio = (w as f32) / (h as f32);
        let un_jittered_proj = active_cam.projection_matrix();
        let un_jittered_vp = un_jittered_proj * active_cam.view_matrix();

        let prev_cam = input.prev_camera.or(self.prev_camera).unwrap_or(active_cam);
        let prev_view = prev_cam.view_matrix();
        let prev_vp = prev_cam.projection_matrix() * prev_view;

        let mut taa_cfg = input.config.taa_config;
        taa_cfg.render_width = w;
        taa_cfg.render_height = h;
        taa_cfg.output_width = w;
        taa_cfg.output_height = h;
        taa_cfg.frame_index = input.config.frame_index;
        let active_proj = if input.config.enable_taa {
            taa_cfg.jitter_projection_matrix(un_jittered_proj)
        } else {
            un_jittered_proj
        };
        let active_vp = active_proj * active_cam.view_matrix();

        // Stage 1: Frustum + Masked Hierarchical Occlusion Culling (reuses rasterizer + scratch Vecs)
        let frustum = Frustum::from_view_projection(&un_jittered_vp);
        self.scratch.visible_indices.clear();
        self.scratch
            .visible_indices
            .extend(0..input.draw_items.len());
        let mut occlusion_stats = None;
        if input.config.enable_occlusion_culling && !input.occluders.is_empty() {
            let occ_w = input.config.occlusion_resolution[0].max(16);
            let occ_h = input.config.occlusion_resolution[1].max(16);
            self.occlusion_rasterizer.resize_and_clear(occ_w, occ_h);
            self.occlusion_rasterizer
                .rasterize_occluders(&input.occluders, un_jittered_vp);

            self.scratch.occ_mins.clear();
            self.scratch.occ_maxs.clear();
            for item in &input.draw_items {
                let (bmin, bmax) = compute_world_aabb(item);
                self.scratch.occ_mins.push(bmin);
                self.scratch.occ_maxs.push(bmax);
            }
            occlusion_stats = Some(self.occlusion_rasterizer.cull_aabbs_frustum_and_occlusion(
                &frustum,
                &self.scratch.occ_mins,
                &self.scratch.occ_maxs,
                un_jittered_vp,
                &mut self.scratch.visible_indices,
            ));
        }

        // Software fallback when no hardware GPU device is present
        let (Some(dev_wrap), Some(registry), Some(layouts)) = (
            render_device.filter(|d| d.is_hardware_accelerated()),
            self.pipeline_cache.as_ref(),
            self.layouts.as_ref(),
        ) else {
            let out = render_unified_software_fallback(
                input,
                &active_cam,
                &frustum,
                &self.scratch.visible_indices,
                occlusion_stats,
                frame_t0,
            );
            self.prev_camera = Some(active_cam);
            return Ok(out);
        };

        let device = dev_wrap.device().expect("hardware device");
        let queue = dev_wrap.queue().expect("hardware queue");
        let ubo_align = device.limits().min_uniform_buffer_offset_alignment.max(256) as usize;

        if self.prev_history_dims != (w, h) {
            self.prev_ssr_rgba.clear();
            self.prev_taa_history_hdr.clear();
            self.prev_history_dims = (w, h);
        }
        if self.prev_fog_dims != input.config.fog_config.grid_dims {
            self.prev_fog_scatter_froxels.clear();
            self.prev_fog_dims = input.config.fog_config.grid_dims;
        }

        let mut telemetry = WgpuFrameTelemetry {
            adapter_name: dev_wrap.adapter_summary(),
            backend: "Metal/wgpu30-Unified".into(),
            draw_calls: 0,
            triangles: 0,
            shadow_casters: 0,
            skin_palettes: input.bone_palettes.len() as u32,
        };

        // Stage 2: GPU MultiMesh Indirect Compute Culling (reuses resident MultiMeshIndirectGpu + buffers)
        struct ActiveMultiMesh {
            slot_idx: usize,
            lod_count: usize,
            visible_total: u32,
        }
        let mut active_multimeshes: Vec<ActiveMultiMesh> = Vec::new();
        let mut multimesh_results: Vec<MultiMeshCullResult> = Vec::new();
        if input.config.enable_multimesh_indirect {
            let mut slot_i = 0usize;
            for mm_draw in &input.multimeshes {
                if mm_draw.vertices.is_empty() || mm_draw.indices.is_empty() {
                    continue;
                }
                let uniforms = MultiMeshCullUniforms::from_frustum_and_multimesh(
                    &frustum,
                    active_cam.position,
                    &mm_draw.multimesh,
                );
                let templates = uniforms.indirect_templates(&mm_draw.multimesh);
                let need_cap = (mm_draw.multimesh.instances().len() as u32).max(1);
                let need_stride = uniforms.counts_flags[2].max(need_cap);

                if slot_i == self.gpu.mm_slots.len() {
                    let culler = MultiMeshIndirectGpu::new(
                        device,
                        mm_draw.multimesh.instances(),
                        &uniforms,
                        &templates,
                        registry.native_wgpu_cache(),
                    )?;
                    self.gpu.extra_metrics.buffers_created += 6;
                    self.gpu.extra_metrics.bind_groups_created += 1;
                    self.gpu.mm_slots.push(CachedMultiMeshSlot {
                        culler,
                        culler_gen: 1,
                        pool: GpuBufferPool::new(),
                        lod_u_bytes: Vec::new(),
                    });
                } else {
                    let slot = &mut self.gpu.mm_slots[slot_i];
                    if slot.culler.instance_capacity() < need_cap
                        || slot.culler.lod_stride() != need_stride
                    {
                        slot.culler = MultiMeshIndirectGpu::new(
                            device,
                            mm_draw.multimesh.instances(),
                            &uniforms,
                            &templates,
                            registry.native_wgpu_cache(),
                        )?;
                        slot.culler_gen += 1;
                        self.gpu.extra_metrics.buffers_created += 6;
                        self.gpu.extra_metrics.bind_groups_created += 1;
                    } else {
                        slot.culler
                            .upload_all_instances(queue, mm_draw.multimesh.instances());
                        self.gpu.extra_metrics.buffer_reuses += 6;
                        self.gpu.extra_metrics.bind_group_reuses += 1;
                    }
                }

                let slot = &mut self.gpu.mm_slots[slot_i];
                let cull_res = slot
                    .culler
                    .dispatch_and_readback(device, queue, &uniforms, &templates)?;
                let mut draw_args = cull_res.indirect_draws;
                for d in &mut draw_args {
                    d.first_instance = 0;
                }
                slot.pool.write_slice(
                    device,
                    queue,
                    "mm_indirect",
                    &draw_args,
                    wgpu::BufferUsages::INDIRECT,
                );
                slot.pool.write_slice(
                    device,
                    queue,
                    "mm_vb",
                    &mm_draw.vertices,
                    wgpu::BufferUsages::VERTEX,
                );
                slot.pool.write_slice(
                    device,
                    queue,
                    "mm_ib",
                    &mm_draw.indices,
                    wgpu::BufferUsages::INDEX,
                );

                let lod_count = cull_res.lod_count;
                let lod_stride = uniforms.counts_flags[2];
                let u_sz = std::mem::size_of::<UnifiedMultiMeshUniforms>();
                slot.lod_u_bytes.clear();
                slot.lod_u_bytes.resize(lod_count.max(1) * ubo_align, 0);
                for lod in 0..lod_count {
                    let mm_u = UnifiedMultiMeshUniforms {
                        offsets: [(lod as u32).saturating_mul(lod_stride), 0, 0, 0],
                        material: [mm_draw.roughness, mm_draw.metallic, 0.0, 0.0],
                        emission: [
                            mm_draw.emission[0],
                            mm_draw.emission[1],
                            mm_draw.emission[2],
                            0.0,
                        ],
                    };
                    let off = lod * ubo_align;
                    slot.lod_u_bytes[off..off + u_sz].copy_from_slice(bytemuck::bytes_of(&mm_u));
                }
                slot.pool.write_bytes(
                    device,
                    queue,
                    "mm_u",
                    &slot.lod_u_bytes,
                    wgpu::BufferUsages::UNIFORM,
                );
                let mm_gen = slot
                    .pool
                    .generation_hash(&["mm_u"], &[], &[slot.culler_gen]);
                let culler_ref = &slot.culler;
                let _ = slot.pool.ensure_bind_group_with("mm_bg", mm_gen, |v| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("unified_mm_lod_bg"),
                        layout: &layouts.multimesh_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: v.buf("mm_u"),
                                    offset: 0,
                                    size: wgpu::BufferSize::new(u_sz as u64),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: culler_ref.instance_buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: culler_ref.visible_remap_buffer().as_entire_binding(),
                            },
                        ],
                    })
                });

                let vis_total = cull_res.total_visible();
                multimesh_results.push(cull_res);
                active_multimeshes.push(ActiveMultiMesh {
                    slot_idx: slot_i,
                    lod_count,
                    visible_total: vis_total,
                });
                slot_i += 1;
            }
        }

        // Stage 3: Advanced GPU Particles + Trails (cached zero-alloc GPU-resident runner, 0 CPU readbacks)
        let (particles_output, gpu_particle_count, gpu_ribbon_vcount) =
            if let Some(ref part_in) = input.particles {
                let runner = self.gpu.particles_runner.get_or_insert_with(|| {
                    AdvancedParticlesGpuRunner::new(device, registry.native_wgpu_cache())
                });
                let p_out = if part_in.resident_state {
                    // One authored initial state on the GPU: seed once, then step the resident
                    // buffers in place (no per-frame particle/trail upload, no counter reset).
                    // `debug_readback` is the explicit opt-in synchronous harness path; the
                    // default frame path calls the zero-readback `step_resident`.
                    if part_in.debug_readback {
                        runner.step_resident_with_readback(device, queue, part_in)?
                    } else {
                        runner.step_resident(device, queue, part_in)?
                    }
                } else {
                    runner.run(device, queue, part_in)?
                };
                // A resident input may omit the seed payload after its seed frame (the cached
                // runner then owns the seeded state): its capacity / layout key lives in
                // `resident_capacity`, which is also the slot count the GPU buffers were sized
                // for. Non-resident (stateless oracle) inputs still count their particle vec.
                let p_cnt = if part_in.resident_state {
                    part_in.particles.len().max(part_in.resident_capacity as usize) as u32
                } else {
                    part_in.particles.len() as u32
                };
                let cap = part_in.trail_capacity.clamp(2, 32);
                let sections = part_in.ribbon_mesh.sections.clamp(1, cap - 1);
                let r_cnt = p_cnt * sections * 6;
                (Some(p_out), p_cnt, r_cnt)
            } else {
                (None, 0, 0)
            };

        // Stage 4: Acquire / Lookup Cached Unified Pipelines via PipelineCacheRegistry (0 PipelineLayout allocs on frame 2..N)
        let pipes = acquire_or_lookup_unified_pipelines(
            device,
            registry,
            layouts,
            &mut self.gpu.pipeline_keys,
        )?;

        // Stage 5: Clustered Light Plan, Resize-on-Demand Targets, Shadow Atlas & G-Buffer MRT
        let (packed_lights, directional_count, shadow_plan) =
            build_clustered_lights_and_shadow_plan(
                &active_cam,
                w,
                h,
                &input.lights,
                &input.config.scene.shadow,
            );
        let active_light_count = packed_lights.len() as u32;
        let hdr_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST;
        for key in ["u_g0", "u_g1", "u_g2", "u_g3"] {
            self.gpu.pool.ensure_texture_2d(
                device,
                key,
                w,
                h,
                wgpu::TextureFormat::Rgba16Float,
                hdr_usage,
            );
        }
        let depth_usage =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        self.gpu.pool.ensure_texture_2d(
            device,
            "u_depth",
            w,
            h,
            wgpu::TextureFormat::Depth32Float,
            depth_usage,
        );

        let shadow_res = shadow_plan.layer_resolution;
        let shadow_layers = shadow_plan.total_layers;
        self.gpu.pool.ensure_texture(
            device,
            "u_shadow",
            Texture2DKey {
                width: shadow_res,
                height: shadow_res,
                layers: shadow_layers,
                mip_levels: 1,
                format: wgpu::TextureFormat::Depth32Float,
                usage: depth_usage,
                view_dim: wgpu::TextureViewDimension::D2Array,
                per_layer_views: true,
            },
        );

        let fallback_light = GpuClusteredLight::default();
        let lights_slice = if packed_lights.is_empty() {
            std::slice::from_ref(&fallback_light)
        } else {
            &packed_lights
        };
        let grid = input.config.scene.cluster_grid;
        let cluster_uniforms = GpuClusterUniforms::from_camera(
            &active_cam,
            w,
            h,
            grid,
            active_light_count,
            directional_count,
        );
        let total_clusters = grid.total_clusters() as u64;
        write_pool_slice_dedup(
            &mut self.staging_ring,
            &mut self.staging_dedup_cache,
            &mut self.gpu.pool,
            device,
            queue,
            "u_lights",
            lights_slice,
            wgpu::BufferUsages::STORAGE,
        );
        write_pool_pod_dedup(
            &mut self.staging_ring,
            &mut self.staging_dedup_cache,
            &mut self.gpu.pool,
            device,
            queue,
            "u_cluster_u",
            &cluster_uniforms,
            wgpu::BufferUsages::UNIFORM,
        );
        self.gpu.pool.ensure_storage(
            device,
            "u_cluster_aabbs",
            (total_clusters * std::mem::size_of::<ClusterAabb>() as u64).max(32),
            wgpu::BufferUsages::empty(),
        );
        self.gpu.pool.ensure_storage(
            device,
            "u_cluster_counts",
            (total_clusters * 4).max(16),
            wgpu::BufferUsages::empty(),
        );
        self.gpu.pool.ensure_storage(
            device,
            "u_cluster_indices",
            ((grid.total_index_capacity() as u64) * 4).max(16),
            wgpu::BufferUsages::empty(),
        );
        let _ = self.gpu.pool.ensure_buffer_bind_group(
            device,
            "bg_cluster_bin",
            &layouts.cluster_bin_bgl,
            &[
                "u_cluster_u",
                "u_lights",
                "u_cluster_aabbs",
                "u_cluster_counts",
                "u_cluster_indices",
            ],
        );

        let default_shadow_entry = GpuShadowEntry::default();
        let sh_entries_slice = if shadow_plan.shadow_entries.is_empty() {
            std::slice::from_ref(&default_shadow_entry)
        } else {
            &shadow_plan.shadow_entries
        };
        write_pool_slice_dedup(
            &mut self.staging_ring,
            &mut self.staging_dedup_cache,
            &mut self.gpu.pool,
            device,
            queue,
            "u_shadow_entries",
            sh_entries_slice,
            wgpu::BufferUsages::STORAGE,
        );

        let job_count = shadow_plan.render_jobs.len().max(1);
        self.scratch.shadow_job_bytes.clear();
        self.scratch
            .shadow_job_bytes
            .resize(job_count * ubo_align, 0);
        let sh_u_sz = std::mem::size_of::<UnifiedShadowPassUniform>();
        for (i, job) in shadow_plan.render_jobs.iter().enumerate() {
            let u = UnifiedShadowPassUniform {
                light_view_proj: job.light_view_proj.to_cols_array_2d(),
            };
            self.scratch.shadow_job_bytes[i * ubo_align..i * ubo_align + sh_u_sz]
                .copy_from_slice(bytemuck::bytes_of(&u));
        }
        write_pool_bytes_dedup(
            &mut self.staging_ring,
            &mut self.staging_dedup_cache,
            &mut self.gpu.pool,
            device,
            queue,
            "u_shadow_jobs",
            &self.scratch.shadow_job_bytes,
            wgpu::BufferUsages::UNIFORM,
        );
        let sh_glob_gen = self.gpu.pool.generation_hash(&["u_shadow_jobs"], &[], &[]);
        let _ = self
            .gpu
            .pool
            .ensure_bind_group_with("bg_shadow_global", sh_glob_gen, |v| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("unified_shadow_global_bg"),
                    layout: &layouts.shadow_global_bgl,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: v.buf("u_shadow_jobs"),
                            offset: 0,
                            size: wgpu::BufferSize::new(sh_u_sz as u64),
                        }),
                    }],
                })
            });

        let inv_active_vp = active_vp.inverse();
        let cam_u = UnifiedCameraUniforms {
            view_proj: active_vp.to_cols_array_2d(),
            un_jittered_view_proj: un_jittered_vp.to_cols_array_2d(),
            prev_view_proj: prev_vp.to_cols_array_2d(),
            view: active_cam.view_matrix().to_cols_array_2d(),
            inv_view_proj: inv_active_vp.to_cols_array_2d(),
            cam_pos: [
                active_cam.position.x,
                active_cam.position.y,
                active_cam.position.z,
                1.0,
            ],
            viewport_depth: [w as f32, h as f32, active_cam.near, active_cam.far],
        };
        write_pool_pod_dedup(
            &mut self.staging_ring,
            &mut self.staging_dedup_cache,
            &mut self.gpu.pool,
            device,
            queue,
            "u_cam",
            &cam_u,
            wgpu::BufferUsages::UNIFORM,
        );
        let _ =
            self.gpu
                .pool
                .ensure_buffer_bind_group(device, "bg_cam", &layouts.cam_bgl, &["u_cam"]);

        let default_palette = HardwareBonePalette::default();
        let pal_slice = if input.bone_palettes.is_empty() {
            std::slice::from_ref(&default_palette)
        } else {
            &input.bone_palettes
        };
        write_pool_slice_dedup(
            &mut self.staging_ring,
            &mut self.staging_dedup_cache,
            &mut self.gpu.pool,
            device,
            queue,
            "u_palettes",
            pal_slice,
            wgpu::BufferUsages::STORAGE,
        );
        let _ = self.gpu.pool.ensure_buffer_bind_group(
            device,
            "bg_palette",
            &layouts.palette_bgl,
            &["u_palettes"],
        );

        // Pack ALL standard draw items into 1 grow-only VB + 1 grow-only IB + 1 dynamic-offset UBO + 1 BindGroup
        struct PackedItem {
            v_start: u64,
            v_end: u64,
            i_start: u64,
            i_end: u64,
            index_count: u32,
            dyn_model_offset: u32,
            cast_shadows: bool,
            visible: bool,
            draw_index: usize,
            alpha_blend: Option<bool>,
        }
        self.scratch.is_visible.clear();
        self.scratch
            .is_visible
            .resize(input.draw_items.len(), false);
        for &vi in &self.scratch.visible_indices {
            if vi < self.scratch.is_visible.len() {
                self.scratch.is_visible[vi] = true;
            }
        }
        self.scratch.packed_verts.clear();
        self.scratch.packed_indices.clear();
        self.scratch.model_ubo_bytes.clear();
        let mut packed_items = Vec::with_capacity(input.draw_items.len());
        let mut has_any_sss_item = false;
        let v_stride = std::mem::size_of::<HardwareVertex3D>() as u64;
        let i_stride = std::mem::size_of::<u32>() as u64;
        let model_u_sz = std::mem::size_of::<UnifiedModelUniforms>();

        let mut transparent_depths = Vec::new();
        let view = active_cam.view_matrix();

        for (idx, item) in input.draw_items.iter().enumerate() {
            let vis = self.scratch.is_visible[idx];
            let alpha_blend = input
                .imported_pbr_textures
                .get(idx)
                .and_then(Option::as_ref)
                .and_then(|material| material.alpha_blend_double_sided());
            let cast_shadows = item.cast_shadows && alpha_blend.is_none();
            if (!vis && !cast_shadows) || item.vertices.is_empty() || item.indices.is_empty() {
                continue;
            }
            let extra = input.draw_item_extras.get(idx).copied().unwrap_or_default();
            let receiver = if alpha_blend.is_none() {
                input.baked_lighting_receivers.get(idx)
            } else {
                None
            };
            if vis && alpha_blend.is_none() && extra.sss_strength > 1e-4 {
                has_any_sss_item = true;
            }
            if vis && alpha_blend.is_some() {
                let (minimum, maximum) = compute_world_aabb(item);
                let center = (minimum + maximum) * 0.5;
                transparent_depths.push((packed_items.len(), -view.transform_point3(center).z));
            }
            let v_start = (self.scratch.packed_verts.len() as u64) * v_stride;
            if let Some(UnifiedBakedLightingReceiver::Uv2Atlas(uv2)) = receiver {
                // Standard G-buffer uses this coordinate only for baked atlas sampling.
                self.scratch.packed_verts.extend(
                    item.vertices
                        .iter()
                        .zip(uv2)
                        .map(|(vertex, &uv)| HardwareVertex3D { uv, ..*vertex }),
                );
            } else {
                self.scratch.packed_verts.extend_from_slice(&item.vertices);
            }
            let v_end = (self.scratch.packed_verts.len() as u64) * v_stride;
            let i_start = (self.scratch.packed_indices.len() as u64) * i_stride;
            self.scratch.packed_indices.extend_from_slice(&item.indices);
            let i_end = (self.scratch.packed_indices.len() as u64) * i_stride;

            let slot_off = packed_items.len() * ubo_align;
            self.scratch.model_ubo_bytes.resize(slot_off + ubo_align, 0);
            let model_u = UnifiedModelUniforms {
                model: item.model_matrix.to_cols_array_2d(),
                prev_model: extra
                    .prev_model_matrix
                    .unwrap_or(item.model_matrix)
                    .to_cols_array_2d(),
                albedo: item.albedo_color,
                emission: [item.emission[0], item.emission[1], item.emission[2], 0.0],
                params: [
                    item.roughness,
                    item.metallic,
                    if item.skin_palette_index.is_some() {
                        1.0
                    } else {
                        0.0
                    },
                    item.skin_palette_index.unwrap_or(0) as f32,
                ],
                extras: [
                    extra.sss_strength,
                    extra.sss_profile_index as f32,
                    extra.reactive_mask,
                    receiver.map_or(0.0, UnifiedBakedLightingReceiver::gbuffer_mode_base),
                ],
            };
            self.scratch.model_ubo_bytes[slot_off..slot_off + model_u_sz]
                .copy_from_slice(bytemuck::bytes_of(&model_u));

            if cast_shadows {
                telemetry.shadow_casters += 1;
            }
            if vis {
                telemetry.triangles += (item.indices.len() / 3) as u32;
            }
            packed_items.push(PackedItem {
                v_start,
                v_end,
                i_start,
                i_end,
                index_count: item.indices.len() as u32,
                dyn_model_offset: slot_off as u32,
                cast_shadows,
                visible: vis,
                draw_index: idx,
                alpha_blend,
            });
        }
        self.gpu.imported_materials.prepare(
            device,
            queue,
            &layouts.imported_material,
            packed_items
                .iter()
                .filter(|draw| draw.visible)
                .filter_map(|draw| input.imported_pbr_textures.get(draw.draw_index)?.clone()),
        );
        if !packed_items.is_empty() {
            write_pool_slice_dedup(
                &mut self.staging_ring,
                &mut self.staging_dedup_cache,
                &mut self.gpu.pool,
                device,
                queue,
                "u_items_vb",
                &self.scratch.packed_verts,
                wgpu::BufferUsages::VERTEX,
            );
            write_pool_slice_dedup(
                &mut self.staging_ring,
                &mut self.staging_dedup_cache,
                &mut self.gpu.pool,
                device,
                queue,
                "u_items_ib",
                &self.scratch.packed_indices,
                wgpu::BufferUsages::INDEX,
            );
            write_pool_bytes_dedup(
                &mut self.staging_ring,
                &mut self.staging_dedup_cache,
                &mut self.gpu.pool,
                device,
                queue,
                "u_items_model_u",
                &self.scratch.model_ubo_bytes,
                wgpu::BufferUsages::UNIFORM,
            );
            let m_gen = self
                .gpu
                .pool
                .generation_hash(&["u_items_model_u"], &[], &[]);
            let _ = self
                .gpu
                .pool
                .ensure_bind_group_with("bg_items_model", m_gen, |v| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("unified_items_model_bg"),
                        layout: &layouts.model_bgl,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: v.buf("u_items_model_u"),
                                offset: 0,
                                size: wgpu::BufferSize::new(model_u_sz as u64),
                            }),
                        }],
                    })
                });
        }

        // Unpack target + readback buffers (cached in GpuBufferPool)
        let depth_bytes = (pixel_count * std::mem::size_of::<f32>()).max(16) as u64;
        let surf_bytes =
            (pixel_count * std::mem::size_of::<ClusteredDecalSurface>()).max(64) as u64;
        let motion_bytes = (pixel_count * std::mem::size_of::<[f32; 2]>()).max(16) as u64;
        let vec4_bytes = (pixel_count * std::mem::size_of::<[f32; 4]>()).max(16) as u64;

        self.gpu.pool.ensure_storage(
            device,
            "u_depth_stor",
            depth_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.gpu.pool.ensure_storage(
            device,
            "u_surf_stor",
            surf_bytes,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        self.gpu.pool.ensure_storage(
            device,
            "u_motion_stor",
            motion_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.gpu.pool.ensure_storage(
            device,
            "u_uv_sss_stor",
            vec4_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.gpu
            .pool
            .ensure_readback(device, "u_depth_rb", depth_bytes);
        self.gpu
            .pool
            .ensure_readback(device, "u_surf_rb", surf_bytes);
        self.gpu
            .pool
            .ensure_readback(device, "u_motion_rb", motion_bytes);
        self.gpu
            .pool
            .ensure_readback(device, "u_uv_sss_rb", vec4_bytes);

        let unpack_u = UnifiedUnpackUniforms { dims: [w, h, 0, 0] };
        write_pool_pod_dedup(
            &mut self.staging_ring,
            &mut self.staging_dedup_cache,
            &mut self.gpu.pool,
            device,
            queue,
            "u_unpack_u",
            &unpack_u,
            wgpu::BufferUsages::UNIFORM,
        );
        let un_tex_gen = self.gpu.pool.generation_hash(
            &["u_unpack_u"],
            &["u_g0", "u_g1", "u_g2", "u_g3", "u_depth"],
            &[],
        );
        let _ = self
            .gpu
            .pool
            .ensure_bind_group_with("bg_unpack_tex", un_tex_gen, |v| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("unified_unpack_tex_bg"),
                    layout: &layouts.unpack_tex_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: v.buf("u_unpack_u").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(v.tex_view("u_g0")),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(v.tex_view("u_g1")),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(v.tex_view("u_g2")),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(v.tex_view("u_g3")),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(v.tex_view("u_depth")),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::Sampler(&layouts.depth_sampler),
                        },
                    ],
                })
            });
        let _ = self.gpu.pool.ensure_buffer_bind_group(
            device,
            "bg_unpack_buf",
            &layouts.unpack_buf_bgl,
            &[
                "u_depth_stor",
                "u_surf_stor",
                "u_motion_stor",
                "u_uv_sss_stor",
            ],
        );

        let (wg_x, wg_y) = (w.div_ceil(8), h.div_ceil(8));
        let blocking_cpu = readback_mode == UnifiedReadbackMode::BlockingCapture;
        let blocking_decals = blocking_cpu && input.config.enable_decals && !input.decals.is_empty();

        // Stage all remaining steady-state per-frame uniforms & storage buffers ahead of the
        // FrameEncoder so every pooled upload coalesces into 1 `queue.write_buffer` + 1 blit pass.
        let primary_dir_has_shadow = packed_lights
            .iter()
            .take(directional_count as usize)
            .any(|l| l.spot_shadow[2] >= 0.0);
        let direct_global_u = UnifiedDirectGlobalUniforms {
            view_proj: active_vp.to_cols_array_2d(),
            inv_view_proj: inv_active_vp.to_cols_array_2d(),
            view: active_cam.view_matrix().to_cols_array_2d(),
            cam_pos: [
                active_cam.position.x,
                active_cam.position.y,
                active_cam.position.z,
                1.0,
            ],
            viewport_depth: [w as f32, h as f32, active_cam.near, active_cam.far],
            cluster_log_params: [
                cluster_uniforms.depth_params[2],
                cluster_uniforms.depth_params[3],
                input.config.scene.shadow.cascade_blend_margin,
                input.config.scene.shadow.pcf_softness_scale,
            ],
            cluster_grid_dims: cluster_uniforms.grid_dims,
            light_counts: [
                active_light_count,
                directional_count,
                shadow_res,
                input.config.frame_index,
            ],
            shadow_stabilize: [
                shadow_plan.cascade_jitter_texels[0],
                shadow_plan.cascade_jitter_texels[1],
                (input.config.scene.shadow.stabilization_mode as u32) as f32,
                if primary_dir_has_shadow { 1.0 } else { 0.0 },
            ],
            clear_color: input.config.scene.clear_color,
            csm_cascades: shadow_plan.cascades,
        };
        write_pool_pod_dedup(
            &mut self.staging_ring,
            &mut self.staging_dedup_cache,
            &mut self.gpu.pool,
            device,
            queue,
            "u_direct_global",
            &direct_global_u,
            wgpu::BufferUsages::UNIFORM,
        );

        let (gi_uniforms, gpu_refl_probes, gpu_sdf_probes, gpu_lm_probes) =
            input.config.scene.gi.pack_gpu_buffers();
        let pgi_cam_u = ProbeGiCamUniform {
            inv_view_proj: inv_active_vp.to_cols_array_2d(),
            cam_pos: [
                active_cam.position.x,
                active_cam.position.y,
                active_cam.position.z,
                1.0,
            ],
            dims: [w, h, 0, 0],
        };
        write_pool_pod_dedup(
            &mut self.staging_ring,
            &mut self.staging_dedup_cache,
            &mut self.gpu.pool,
            device,
            queue,
            "u_pgi_cam",
            &pgi_cam_u,
            wgpu::BufferUsages::UNIFORM,
        );
        write_pool_pod_dedup(
            &mut self.staging_ring,
            &mut self.staging_dedup_cache,
            &mut self.gpu.pool,
            device,
            queue,
            "u_gi_u",
            &gi_uniforms,
            wgpu::BufferUsages::UNIFORM,
        );
        write_pool_slice_dedup(
            &mut self.staging_ring,
            &mut self.staging_dedup_cache,
            &mut self.gpu.pool,
            device,
            queue,
            "u_refl_probes",
            &gpu_refl_probes,
            wgpu::BufferUsages::STORAGE,
        );
        write_pool_slice_dedup(
            &mut self.staging_ring,
            &mut self.staging_dedup_cache,
            &mut self.gpu.pool,
            device,
            queue,
            "u_sdf_probes",
            &gpu_sdf_probes,
            wgpu::BufferUsages::STORAGE,
        );
        write_pool_slice_dedup(
            &mut self.staging_ring,
            &mut self.staging_dedup_cache,
            &mut self.gpu.pool,
            device,
            queue,
            "u_lm_sh_probes",
            &gpu_lm_probes,
            wgpu::BufferUsages::STORAGE,
        );

        let active_tet_vol = input.tetrahedral_probes.as_ref().or_else(|| {
            input
                .lightmap_bake
                .as_ref()
                .and_then(|b| b.probe_volume.as_ref())
        });
        let has_baked_sh1 = input
            .lightmap_bake
            .as_ref()
            .is_some_and(|b| !b.sh0_irradiance.is_empty());
        let has_tet_probes = active_tet_vol.is_some_and(|v| !v.probes.is_empty());
        let lightmap_gi_applied =
            (has_baked_sh1 || has_tet_probes) && input.config.lightmap_gi_intensity > 1e-5;
        if lightmap_gi_applied {
            self.scratch.sh1_texels.clear();
            if let Some(ref lm) = input.lightmap_bake {
                let n = lm.sh0_irradiance.len();
                for i in 0..n {
                    self.scratch.sh1_texels.push(LightmapSh1Texel {
                        sh0: lm.sh0_irradiance[i],
                        sh1_x: lm.sh1_x.get(i).copied().unwrap_or([0.0; 4]),
                        sh1_y: lm.sh1_y.get(i).copied().unwrap_or([0.0; 4]),
                        sh1_z: lm.sh1_z.get(i).copied().unwrap_or([0.0; 4]),
                    });
                }
            } else {
                self.scratch.sh1_texels.push(LightmapSh1Texel::default());
            }
            let dummy_tet = [Sh9Probe::default()];
            let (tet_slice, tet_dims, tet_min, tet_max) = if let Some(tv) = active_tet_vol {
                (&tv.probes[..], tv.grid_dims, tv.bounds_min, tv.bounds_max)
            } else {
                (&dummy_tet[..], [0, 0, 0], Vec3::ZERO, Vec3::ONE)
            };
            let (lm_w, lm_h) = input
                .lightmap_bake
                .as_ref()
                .map_or((0, 0), |b| (b.width, b.height));
            let lm_u = UnifiedBakedLmUniforms {
                dims: [w, h, lm_w, lm_h],
                flags_tet_xy: [
                    u32::from(has_baked_sh1),
                    u32::from(has_tet_probes),
                    tet_dims[0],
                    tet_dims[1],
                ],
                tet_z_pad: [tet_dims[2], 0, 0, 0],
                inv_view_proj: inv_active_vp.to_cols_array_2d(),
                cam_pos: [
                    active_cam.position.x,
                    active_cam.position.y,
                    active_cam.position.z,
                    1.0,
                ],
                tet_bounds_min: [tet_min.x, tet_min.y, tet_min.z, 0.0],
                tet_bounds_max: [tet_max.x, tet_max.y, tet_max.z, 0.0],
                params: [input.config.lightmap_gi_intensity, 0.0, 0.0, 0.0],
            };
            write_pool_pod_dedup(
                &mut self.staging_ring,
                &mut self.staging_dedup_cache,
                &mut self.gpu.pool,
                device,
                queue,
                "u_lm_u",
                &lm_u,
                wgpu::BufferUsages::UNIFORM,
            );
            write_pool_slice_dedup(
                &mut self.staging_ring,
                &mut self.staging_dedup_cache,
                &mut self.gpu.pool,
                device,
                queue,
                "u_sh1",
                &self.scratch.sh1_texels,
                wgpu::BufferUsages::STORAGE,
            );
            write_pool_slice_dedup(
                &mut self.staging_ring,
                &mut self.staging_dedup_cache,
                &mut self.gpu.pool,
                device,
                queue,
                "u_tet_probes",
                tet_slice,
                wgpu::BufferUsages::STORAGE,
            );
        }

        if gpu_particle_count > 0 || gpu_ribbon_vcount > 0 {
            ensure_unified_particle_overlay_bindings(
                &mut self.gpu,
                &mut self.staging_ring,
                &mut self.staging_dedup_cache,
                layouts,
                device,
                queue,
                input,
                &active_cam,
                active_vp,
                gpu_particle_count,
                gpu_ribbon_vcount,
            );
        }

        let sparse_rays_pack = !blocking_cpu
            && !self
                .gpu
                .ray_pipeline
                .as_ref()
                .is_some_and(RayPipeline::needs_full_rays_surface);
        // Rays House relights every surface pixel (ReSTIR DI or RT shadows) and reads the
        // unified lighting only at sky pixels, which get the clear colour: skip those passes.
        let skip_raster_lighting = input.config.rays.any_enabled()
            && sparse_rays_pack
            && self
                .gpu
                .ray_pipeline
                .as_ref()
                .is_none_or(|p| !p.needs_raster_lighting(&input.config.rays))
            && (input.config.rays.enable_restir_di || input.config.rays.enable_rt_shadows);
        let (rays_trace_w, rays_trace_h) = if input.config.rays.any_enabled() {
            crate::rays_house::pipeline::trace_dims(&input.config.rays, w, h)
        } else {
            (w, h)
        };
        if !blocking_cpu {
            if input.config.rays.any_enabled() && sparse_rays_pack {
                let c = input.config.scene.clear_color;
                let sparse_u: [u32; 12] = [
                    w,
                    h,
                    rays_trace_w,
                    rays_trace_h,
                    u32::from(skip_raster_lighting),
                    0,
                    0,
                    0,
                    c[0].to_bits(),
                    c[1].to_bits(),
                    c[2].to_bits(),
                    c[3].to_bits(),
                ];
                write_pool_pod_dedup(
                    &mut self.staging_ring,
                    &mut self.staging_dedup_cache,
                    &mut self.gpu.pool,
                    device,
                    queue,
                    "u_rays_sparse_u",
                    &sparse_u,
                    wgpu::BufferUsages::UNIFORM,
                );
            } else {
                let comb_u: [u32; 4] = [w, h, 0, 0];
                write_pool_pod_dedup(
                    &mut self.staging_ring,
                    &mut self.staging_dedup_cache,
                    &mut self.gpu.pool,
                    device,
                    queue,
                    "u_hdr_comb_u",
                    &comb_u,
                    wgpu::BufferUsages::UNIFORM,
                );
            }
        }
        let tm_u = GpuTonemapUniforms::from(input.config.scene.hdr);
        write_pool_pod_dedup(
            &mut self.staging_ring,
            &mut self.staging_dedup_cache,
            &mut self.gpu.pool,
            device,
            queue,
            "u_tonemap_u",
            &tm_u,
            wgpu::BufferUsages::UNIFORM,
        );

        // Encode Pass 0 (Cluster Bin) + Pass 1 (Shadow Atlas) + Pass 2 (G-Buffer MRT + MultiMesh Indirect) + Pass 3 (Unpack)
        // into the shared `FrameEncoder` so zero-copy frames submit once instead of fragmenting across 3-5 encoders.
        let mut frame_enc: Option<FrameEncoder> =
            Some(FrameEncoder::new(device, "unified_frame_encoder"));
        let encoder = frame_enc.as_mut().expect("frame encoder").encoder_mut();
        let _ = self
            .staging_ring
            .flush(device, queue, &self.gpu.pool, encoder);
        let geometry_query = profile
            .as_deref_mut()
            .and_then(|t| t.begin(encoder, "geometry_shadows"));

        encode_compute_pass(
            encoder,
            "unified_cluster_bin_pass",
            &pipes.cluster_bin_pipeline,
            &[self.gpu.pool.bind_group("bg_cluster_bin")],
            [
                grid.grid_x.div_ceil(4),
                grid.grid_y.div_ceil(4),
                grid.grid_z.div_ceil(4),
            ],
        );

        let shadow_layer_views = &self.gpu.pool.texture("u_shadow").layer_views;
        for layer in 0..shadow_layers {
            let mut spass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("unified_shadow_layer_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &shadow_layer_views[layer as usize],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if !packed_items.is_empty() {
                let (vb, ib, mbg) = (
                    self.gpu.pool.buffer("u_items_vb"),
                    self.gpu.pool.buffer("u_items_ib"),
                    self.gpu.pool.bind_group("bg_items_model"),
                );
                spass.set_pipeline(&pipes.shadow_pipeline);
                spass.set_bind_group(1, self.gpu.pool.bind_group("bg_palette"), &[]);
                for (job_idx, job) in shadow_plan.render_jobs.iter().enumerate() {
                    if job.layer != layer {
                        continue;
                    }
                    let [vx, vy, vw, vh] = job.viewport_px;
                    spass.set_viewport(vx as f32, vy as f32, vw as f32, vh as f32, 0.0, 1.0);
                    spass.set_scissor_rect(vx, vy, vw, vh);
                    spass.set_bind_group(
                        0,
                        self.gpu.pool.bind_group("bg_shadow_global"),
                        &[(job_idx * ubo_align) as u32],
                    );
                    for p in &packed_items {
                        if !p.cast_shadows {
                            continue;
                        }
                        spass.set_bind_group(2, mbg, &[p.dyn_model_offset]);
                        spass.set_vertex_buffer(0, vb.slice(p.v_start..p.v_end));
                        spass.set_index_buffer(
                            ib.slice(p.i_start..p.i_end),
                            wgpu::IndexFormat::Uint32,
                        );
                        spass.draw_indexed(0..p.index_count, 0, 0..1);
                    }
                }
            }
        }

        {
            let mut gpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("unified_gbuffer_mrt_pass"),
                color_attachments: &[
                    Some(clear_hdr_attachment(
                        &self.gpu.pool.texture("u_g0").view,
                        [0.0, 1.0, 0.0, 0.0],
                    )),
                    Some(clear_hdr_attachment(
                        &self.gpu.pool.texture("u_g1").view,
                        [0.0, 0.0, 0.0, 1.0],
                    )),
                    Some(clear_hdr_attachment(
                        &self.gpu.pool.texture("u_g2").view,
                        [0.0, 0.0, 0.0, 0.0],
                    )),
                    Some(clear_hdr_attachment(
                        &self.gpu.pool.texture("u_g3").view,
                        [0.0, 0.0, 0.0, 0.0],
                    )),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.gpu.pool.texture("u_depth").view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if !packed_items.is_empty() {
                let (vb, ib, mbg) = (
                    self.gpu.pool.buffer("u_items_vb"),
                    self.gpu.pool.buffer("u_items_ib"),
                    self.gpu.pool.bind_group("bg_items_model"),
                );
                gpass.set_pipeline(&pipes.gbuffer_pipeline);
                gpass.set_bind_group(0, self.gpu.pool.bind_group("bg_cam"), &[]);
                gpass.set_bind_group(1, self.gpu.pool.bind_group("bg_palette"), &[]);
                for p in &packed_items {
                    if !p.visible || p.alpha_blend.is_some() {
                        continue;
                    }
                    gpass.set_bind_group(2, mbg, &[p.dyn_model_offset]);
                    let material = input
                        .imported_pbr_textures
                        .get(p.draw_index)
                        .and_then(Option::as_ref);
                    gpass.set_bind_group(
                        3,
                        self.gpu
                            .imported_materials
                            .get(&layouts.imported_material, material),
                        &[],
                    );
                    gpass.set_vertex_buffer(0, vb.slice(p.v_start..p.v_end));
                    gpass.set_index_buffer(ib.slice(p.i_start..p.i_end), wgpu::IndexFormat::Uint32);
                    gpass.draw_indexed(0..p.index_count, 0, 0..1);
                    telemetry.draw_calls += 1;
                }
            }
            if !active_multimeshes.is_empty() {
                gpass.set_pipeline(&pipes.multimesh_gbuffer_pipeline);
                gpass.set_bind_group(0, self.gpu.pool.bind_group("bg_cam"), &[]);
                for amm in &active_multimeshes {
                    if amm.visible_total == 0 {
                        continue;
                    }
                    let slot = &self.gpu.mm_slots[amm.slot_idx];
                    gpass.set_vertex_buffer(0, slot.pool.buffer("mm_vb").slice(..));
                    gpass.set_index_buffer(
                        slot.pool.buffer("mm_ib").slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    let mm_bg = slot.pool.bind_group("mm_bg");
                    let mm_ind = slot.pool.buffer("mm_indirect");
                    for lod in 0..amm.lod_count {
                        gpass.set_bind_group(1, mm_bg, &[(lod * ubo_align) as u32]);
                        gpass.draw_indexed_indirect(
                            mm_ind,
                            MultiMeshIndirectGpu::indirect_offset_bytes(lod),
                        );
                        telemetry.draw_calls += 1;
                    }
                }
            }
        }

        encode_compute_pass(
            encoder,
            "unified_gbuffer_unpack_pass",
            &pipes.unpack_pipeline,
            &[
                self.gpu.pool.bind_group("bg_unpack_tex"),
                self.gpu.pool.bind_group("bg_unpack_buf"),
            ],
            [wg_x, wg_y, 1],
        );
        if blocking_cpu {
            encoder.copy_buffer_to_buffer(
                self.gpu.pool.buffer("u_depth_stor"),
                0,
                self.gpu.pool.buffer("u_depth_rb"),
                0,
                depth_bytes,
            );
            encoder.copy_buffer_to_buffer(
                self.gpu.pool.buffer("u_surf_stor"),
                0,
                self.gpu.pool.buffer("u_surf_rb"),
                0,
                surf_bytes,
            );
            encoder.copy_buffer_to_buffer(
                self.gpu.pool.buffer("u_motion_stor"),
                0,
                self.gpu.pool.buffer("u_motion_rb"),
                0,
                motion_bytes,
            );
            encoder.copy_buffer_to_buffer(
                self.gpu.pool.buffer("u_uv_sss_stor"),
                0,
                self.gpu.pool.buffer("u_uv_sss_rb"),
                0,
                vec4_bytes,
            );
        }
        if let Some(query) = geometry_query {
            profile
                .as_deref()
                .expect("active frame profiler")
                .end(encoder, query);
        }
        if blocking_decals {
            // Clustered decals read back and rewrite `u_surf_stor` before deferred lighting.
            frame_enc
                .take()
                .expect("frame encoder")
                .finish_and_submit(queue)?;
            let (rb_d, rb_s, rb_m, rb_u) = (
                self.gpu.pool.buffer("u_depth_rb"),
                self.gpu.pool.buffer("u_surf_rb"),
                self.gpu.pool.buffer("u_motion_rb"),
                self.gpu.pool.buffer("u_uv_sss_rb"),
            );
            map_and_wait_read_buffers(device, &[rb_d, rb_s, rb_m, rb_u])?;
            copy_mapped_pod_into(rb_d, pixel_count, &mut self.scratch.depth_ndc)?;
            copy_mapped_pod_into(rb_s, pixel_count, &mut self.scratch.surfaces)?;
            copy_mapped_pod_into(rb_m, pixel_count, &mut self.scratch.motion_uv)?;
            copy_mapped_pod_into(rb_u, pixel_count, &mut self.scratch.uv_sss)?;
        }
        self.gpu.has_gbuffer = true;
        self.gpu.resident_dims = Some((w, h));

        // Stage 6: Clustered Decals GPU Projection (cached zero-alloc runner; blocking CPU-bridge only)
        let mut decals_output = None;
        if blocking_decals {
            let mut decal_cfg = input.config.decal_config;
            decal_cfg.width = w;
            decal_cfg.height = h;
            decal_cfg.near = active_cam.near;
            decal_cfg.far = active_cam.far;
            let mut decal_in = ClusteredDecalsInput::from_camera(&active_cam, decal_cfg);
            decal_in.inv_proj_mat = active_proj.inverse();
            decal_in.depth_ndc = self.scratch.depth_ndc.clone();
            decal_in.surfaces = self.scratch.surfaces.clone();
            decal_in.decals = input.decals.clone();
            decal_in.atlas = input.decal_atlas.clone();

            let runner = self.gpu.decals_runner.get_or_insert_with(|| {
                ClusteredDecalsGpuRunner::new(device, registry.native_wgpu_cache())
            });
            let dec_out = runner.run(device, queue, &decal_in)?;
            self.scratch.surfaces.clear();
            self.scratch
                .surfaces
                .extend_from_slice(&dec_out.shaded_surfaces);
            queue.write_buffer(
                self.gpu.pool.buffer("u_surf_stor"),
                0,
                bytemuck::cast_slice(&self.scratch.surfaces),
            );
            decals_output = Some(dec_out);
        }

        // Stage 7: Clustered Direct PBR + GI Probes + Baked L1 SH / Tetrahedral Probes
        // (`u_direct_global`, `u_pgi_cam`, `u_gi_u`, probe buffers, and baked LM buffers were
        // staged & flushed via `self.staging_ring` before Pass 0.)
        self.gpu.pool.ensure_storage(
            device,
            "u_direct_out",
            vec4_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.gpu.pool.ensure_storage(
            device,
            "u_ind_diff",
            vec4_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.gpu.pool.ensure_storage(
            device,
            "u_ind_spec",
            vec4_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.gpu
            .pool
            .ensure_readback(device, "u_direct_rb", vec4_bytes);
        self.gpu
            .pool
            .ensure_readback(device, "u_ind_diff_rb", vec4_bytes);
        self.gpu
            .pool
            .ensure_readback(device, "u_ind_spec_rb", vec4_bytes);

        let dg_gen = self.gpu.pool.generation_hash(
            &[
                "u_direct_global",
                "u_lights",
                "u_cluster_counts",
                "u_cluster_indices",
                "u_shadow_entries",
            ],
            &["u_shadow"],
            &[],
        );
        let _ = self
            .gpu
            .pool
            .ensure_bind_group_with("bg_direct_global", dg_gen, |v| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("unified_direct_global_bg"),
                    layout: &layouts.direct_global_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: v.buf("u_direct_global").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(v.tex_view("u_shadow")),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&layouts.shadow_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: v.buf("u_lights").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: v.buf("u_cluster_counts").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: v.buf("u_cluster_indices").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: v.buf("u_shadow_entries").as_entire_binding(),
                        },
                    ],
                })
            });
        let _ = self.gpu.pool.ensure_buffer_bind_group(
            device,
            "bg_direct_surf",
            &layouts.direct_surf_bgl,
            &["u_depth_stor", "u_surf_stor", "u_direct_out"],
        );

        // Cached GI PMREM CubeArray (skips texture realloc AND skips write_texture when content fingerprint matches!)
        let pmrem_layers = input.config.scene.gi.collect_pmrem_layers();
        let pmrem_res = input.config.scene.gi.sky_pmrem.base_resolution;
        let pmrem_mips = input.config.scene.gi.sky_pmrem.mip_count;
        let cube_array_layers = (pmrem_layers.len() as u32) * 6;
        let mut pmrem_fp = FNV1A_64_OFFSET;
        for pm in &pmrem_layers {
            fnv1a_mix_u64(&mut pmrem_fp, pm.content_fingerprint());
        }
        let prev_pmrem_gen = self.gpu.pool.generation_hash(&[], &["u_pmrem"], &[]);
        self.gpu.pool.ensure_texture(
            device,
            "u_pmrem",
            Texture2DKey {
                width: pmrem_res,
                height: pmrem_res,
                layers: cube_array_layers,
                mip_levels: pmrem_mips,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_dim: wgpu::TextureViewDimension::CubeArray,
                per_layer_views: false,
            },
        );
        let new_pmrem_gen = self.gpu.pool.generation_hash(&[], &["u_pmrem"], &[]);
        if new_pmrem_gen != prev_pmrem_gen || self.gpu.last_pmrem_fingerprint != Some(pmrem_fp) {
            let pmrem_tex = &self.gpu.pool.texture("u_pmrem").texture;
            for (cube_i, pmrem) in pmrem_layers.iter().enumerate() {
                for mip in 0..pmrem_mips {
                    let m_res = (pmrem_res >> mip).max(1);
                    for face in 0..6u32 {
                        pmrem.write_face_mip_rgba16f_into(
                            mip,
                            face,
                            &mut self.scratch.pmrem_face_f16,
                        );
                        write_texture_2d(
                            queue,
                            pmrem_tex,
                            mip,
                            (cube_i as u32) * 6 + face,
                            m_res,
                            m_res,
                            m_res * 8,
                            &self.scratch.pmrem_face_f16,
                        );
                    }
                }
            }
            self.gpu.last_pmrem_fingerprint = Some(pmrem_fp);
        }

        let pgi_gen = self.gpu.pool.generation_hash(
            &[
                "u_pgi_cam",
                "u_gi_u",
                "u_refl_probes",
                "u_sdf_probes",
                "u_lm_sh_probes",
            ],
            &["u_pmrem"],
            &[],
        );
        let _ = self
            .gpu
            .pool
            .ensure_bind_group_with("bg_probe_gi", pgi_gen, |v| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("unified_probe_gi_bg"),
                    layout: &layouts.probe_gi_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: v.buf("u_pgi_cam").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: v.buf("u_gi_u").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(v.tex_view("u_pmrem")),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Sampler(&layouts.pmrem_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: v.buf("u_refl_probes").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: v.buf("u_sdf_probes").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: v.buf("u_lm_sh_probes").as_entire_binding(),
                        },
                    ],
                })
            });
        let _ = self.gpu.pool.ensure_buffer_bind_group(
            device,
            "bg_probe_surf",
            &layouts.probe_surf_bgl,
            &["u_depth_stor", "u_surf_stor", "u_ind_diff", "u_ind_spec"],
        );

        if lightmap_gi_applied {
            let _ = self.gpu.pool.ensure_buffer_bind_group(
                device,
                "bg_baked_lm",
                &layouts.baked_lm_bgl,
                &[
                    "u_lm_u",
                    "u_depth_stor",
                    "u_surf_stor",
                    "u_uv_sss_stor",
                    "u_sh1",
                    "u_tet_probes",
                    "u_ind_diff",
                ],
            );
        }

        let light_enc = frame_enc
            .get_or_insert_with(|| FrameEncoder::new(device, "unified_deferred_lighting_encoder"))
            .encoder_mut();
        let lighting_query = profile
            .as_deref_mut()
            .and_then(|t| t.begin(light_enc, "deferred_lighting"));
        if !skip_raster_lighting {
            encode_compute_pass(
                light_enc,
                "unified_direct_pbr_pass",
                &pipes.direct_pbr_pipeline,
                &[
                    self.gpu.pool.bind_group("bg_direct_global"),
                    self.gpu.pool.bind_group("bg_direct_surf"),
                ],
                [wg_x, wg_y, 1],
            );
            encode_compute_pass(
                light_enc,
                "unified_probe_gi_pass",
                &pipes.probe_gi_pipeline,
                &[
                    self.gpu.pool.bind_group("bg_probe_gi"),
                    self.gpu.pool.bind_group("bg_probe_surf"),
                ],
                [wg_x, wg_y, 1],
            );
            if lightmap_gi_applied {
                encode_compute_pass(
                    light_enc,
                    "unified_baked_lightmap_gi_pass",
                    &pipes.baked_lm_pipeline,
                    &[self.gpu.pool.bind_group("bg_baked_lm")],
                    [wg_x, wg_y, 1],
                );
            }
        }
        if blocking_cpu {
            light_enc.copy_buffer_to_buffer(
                self.gpu.pool.buffer("u_direct_out"),
                0,
                self.gpu.pool.buffer("u_direct_rb"),
                0,
                vec4_bytes,
            );
            light_enc.copy_buffer_to_buffer(
                self.gpu.pool.buffer("u_ind_diff"),
                0,
                self.gpu.pool.buffer("u_ind_diff_rb"),
                0,
                vec4_bytes,
            );
            light_enc.copy_buffer_to_buffer(
                self.gpu.pool.buffer("u_ind_spec"),
                0,
                self.gpu.pool.buffer("u_ind_spec_rb"),
                0,
                vec4_bytes,
            );
        }
        if let Some(query) = lighting_query {
            profile
                .as_deref()
                .expect("active frame profiler")
                .end(light_enc, query);
        }
        if blocking_cpu {
            frame_enc
                .take()
                .expect("frame encoder")
                .finish_and_submit(queue)?;
            let (rb_dir, rb_id, rb_is) = (
                self.gpu.pool.buffer("u_direct_rb"),
                self.gpu.pool.buffer("u_ind_diff_rb"),
                self.gpu.pool.buffer("u_ind_spec_rb"),
            );
            if blocking_decals {
                map_and_wait_read_buffers(device, &[rb_dir, rb_id, rb_is])?;
            } else {
                let (rb_d, rb_s, rb_m, rb_u) = (
                    self.gpu.pool.buffer("u_depth_rb"),
                    self.gpu.pool.buffer("u_surf_rb"),
                    self.gpu.pool.buffer("u_motion_rb"),
                    self.gpu.pool.buffer("u_uv_sss_rb"),
                );
                map_and_wait_read_buffers(
                    device,
                    &[rb_d, rb_s, rb_m, rb_u, rb_dir, rb_id, rb_is],
                )?;
                copy_mapped_pod_into(rb_d, pixel_count, &mut self.scratch.depth_ndc)?;
                copy_mapped_pod_into(rb_s, pixel_count, &mut self.scratch.surfaces)?;
                copy_mapped_pod_into(rb_m, pixel_count, &mut self.scratch.motion_uv)?;
                copy_mapped_pod_into(rb_u, pixel_count, &mut self.scratch.uv_sss)?;
            }
            copy_mapped_pod_into(rb_dir, pixel_count, &mut self.scratch.direct_hdr)?;
            copy_mapped_pod_into(rb_id, pixel_count, &mut self.scratch.ind_diff_hdr)?;
            copy_mapped_pod_into(rb_is, pixel_count, &mut self.scratch.ind_spec_hdr)?;
        }

        // Stage 8: Live `.gdshader` Material Draws & Particle/Trail HDR Overlay Pass (pooled & cached!)
        let mut gdshader_draws_executed = 0u32;
        // True when the blocking path's f16 overlay readback is also its final pre-tonemap HDR
        // (no blocking-only post stage follows and no .gdshader draw rewrote the surface).
        let mut overlay_f16_is_final = false;
        self.scratch.reactive_mask.clear();
        self.scratch.reactive_mask.resize(pixel_count, 0.0_f32);

        if blocking_cpu
            && (!input.gdshader_draws.is_empty() || gpu_particle_count > 0 || gpu_ribbon_vcount > 0)
        {
            self.gpu.pool.ensure_texture_2d(
                device,
                "u_overlay",
                w,
                h,
                wgpu::TextureFormat::Rgba16Float,
                hdr_usage,
            );
            self.scratch.combined_hdr.clear();
            for i in 0..pixel_count {
                self.scratch.combined_hdr.push([
                    self.scratch.direct_hdr[i][0]
                        + self.scratch.ind_diff_hdr[i][0]
                        + self.scratch.ind_spec_hdr[i][0],
                    self.scratch.direct_hdr[i][1]
                        + self.scratch.ind_diff_hdr[i][1]
                        + self.scratch.ind_spec_hdr[i][1],
                    self.scratch.direct_hdr[i][2]
                        + self.scratch.ind_diff_hdr[i][2]
                        + self.scratch.ind_spec_hdr[i][2],
                    self.scratch.direct_hdr[i][3],
                ]);
            }
            pack_rgba32f_to_rgba16f_bytes_into(
                &self.scratch.combined_hdr,
                &mut self.scratch.hdr_f16_bytes,
            );
            write_texture_2d(
                queue,
                &self.gpu.pool.texture("u_overlay").texture,
                0,
                0,
                w,
                h,
                w * 8,
                &self.scratch.hdr_f16_bytes,
            );

            let amb_c = input.config.scene.gi.ambient_color;
            let amb_e = input.config.scene.gi.ambient_energy;
            let amb_vec = [amb_c[0] * amb_e, amb_c[1] * amb_e, amb_c[2] * amb_e, 1.0];
            let mut active_gd: Vec<(u64, usize, u32)> =
                Vec::with_capacity(input.gdshader_draws.len());
            let mut gd_slot_i = 0usize;

            for gd_item in &input.gdshader_draws {
                if gd_item.vertices.is_empty() || gd_item.indices.is_empty() {
                    continue;
                }
                let src_key = fnv1a_bytes(gd_item.gdshader_source.as_bytes());
                let mat = match self.gpu.gd_materials.entry(src_key) {
                    std::collections::btree_map::Entry::Occupied(entry) => {
                        let m = entry.into_mut();
                        let _ = registry.try_get_render(&m.pipeline_key);
                        &*m
                    }
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        let mat = compile_gdshader_for_wgpu_material(
                            dev_wrap,
                            registry,
                            &gd_item.gdshader_source,
                            wgpu::TextureFormat::Rgba16Float,
                            Some(wgpu::TextureFormat::Depth32Float),
                        )?;
                        &*entry.insert(mat)
                    }
                };
                if gd_slot_i == self.gpu.gd_slots.len() {
                    self.gpu.gd_slots.push(CachedGdDrawSlot::default());
                }
                let slot = &mut self.gpu.gd_slots[gd_slot_i];

                let ubo_bytes = mat.pack_material_ubo(&gd_item.params);
                let scene_u = GdShaderSpatialSceneUniforms::from_scene(
                    &active_cam,
                    Some(active_proj),
                    gd_item.model_matrix,
                    [w as f32, h as f32],
                    input.config.time_seconds,
                    amb_vec,
                    &input.lights,
                );
                slot.pool.write_bytes(
                    device,
                    queue,
                    "gd_mat_u",
                    &ubo_bytes,
                    wgpu::BufferUsages::UNIFORM,
                );
                slot.pool.write_pod(
                    device,
                    queue,
                    "gd_scene_u",
                    &scene_u,
                    wgpu::BufferUsages::UNIFORM,
                );
                slot.pool.write_slice(
                    device,
                    queue,
                    "gd_vb",
                    &gd_item.vertices,
                    wgpu::BufferUsages::VERTEX,
                );
                slot.pool.write_slice(
                    device,
                    queue,
                    "gd_ib",
                    &gd_item.indices,
                    wgpu::BufferUsages::INDEX,
                );

                let mut tex_gen_tag = mat.layout_hash;
                for u in &mat.compiled.uniforms {
                    if u.sampler_binding.is_none() || u.uniform_type != UniformType::Sampler2D {
                        continue;
                    }
                    if let Some((tw, th, data)) =
                        gd_item
                            .params
                            .textures_rgba8
                            .get(&u.name)
                            .filter(|(tw, th, data)| {
                                *tw >= 1
                                    && *th >= 1
                                    && data.len() >= (*tw as usize) * (*th as usize) * 4
                            })
                    {
                        let slice = &data[..(*tw as usize) * (*th as usize) * 4];
                        let h_data = fnv1a_bytes(slice);
                        let extra = &mut slot.extra_metrics;
                        let entry =
                            slot.custom_textures
                                .entry(u.name.clone())
                                .or_insert_with(|| {
                                    let tex = create_texture_2d(
                                        device,
                                        "gdshader_sampler2d",
                                        *tw,
                                        *th,
                                        1,
                                        1,
                                        wgpu::TextureFormat::Rgba8Unorm,
                                        wgpu::TextureUsages::TEXTURE_BINDING
                                            | wgpu::TextureUsages::COPY_DST,
                                    );
                                    write_texture_2d(queue, &tex, 0, 0, *tw, *th, tw * 4, slice);
                                    let view = tex.create_view(&Default::default());
                                    extra.textures_created += 1;
                                    CachedGdCustomTex {
                                        tex,
                                        view,
                                        dims: (*tw, *th),
                                        hash: h_data,
                                        generation: 1,
                                    }
                                });
                        if entry.dims != (*tw, *th) {
                            entry.tex = create_texture_2d(
                                device,
                                "gdshader_sampler2d",
                                *tw,
                                *th,
                                1,
                                1,
                                wgpu::TextureFormat::Rgba8Unorm,
                                wgpu::TextureUsages::TEXTURE_BINDING
                                    | wgpu::TextureUsages::COPY_DST,
                            );
                            write_texture_2d(queue, &entry.tex, 0, 0, *tw, *th, tw * 4, slice);
                            entry.view = entry.tex.create_view(&Default::default());
                            entry.dims = (*tw, *th);
                            entry.hash = h_data;
                            entry.generation += 1;
                            extra.textures_created += 1;
                        } else if entry.hash != h_data {
                            write_texture_2d(queue, &entry.tex, 0, 0, *tw, *th, tw * 4, slice);
                            entry.hash = h_data;
                            extra.texture_reuses += 1;
                        } else {
                            extra.texture_reuses += 1;
                        }
                        fnv1a_mix_u64(&mut tex_gen_tag, entry.generation);
                    } else {
                        fnv1a_mix_u64(&mut tex_gen_tag, 0);
                    }
                }

                let bg_gen =
                    slot.pool
                        .generation_hash(&["gd_mat_u", "gd_scene_u"], &[], &[tex_gen_tag]);
                let custom_tex_ref = &slot.custom_textures;
                let _ = slot.pool.ensure_bind_group_with("gd_bg", bg_gen, |v| {
                    let mut bg_entries = vec![
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: v.buf("gd_mat_u").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: v.buf("gd_scene_u").as_entire_binding(),
                        },
                    ];
                    for u in &mat.compiled.uniforms {
                        let Some(samp_bind) = u.sampler_binding else {
                            continue;
                        };
                        let view: &wgpu::TextureView = match u.uniform_type {
                            UniformType::SamplerCube => &layouts.def_view_cube,
                            UniformType::Sampler2DArray => &layouts.def_view_2d_array,
                            UniformType::Sampler3D => &layouts.def_view_3d,
                            _ => custom_tex_ref
                                .get(&u.name)
                                .filter(|_| gd_item.params.textures_rgba8.contains_key(&u.name))
                                .map_or(&layouts.def_view_2d, |c| &c.view),
                        };
                        bg_entries.push(wgpu::BindGroupEntry {
                            binding: u.binding,
                            resource: wgpu::BindingResource::TextureView(view),
                        });
                        bg_entries.push(wgpu::BindGroupEntry {
                            binding: samp_bind,
                            resource: wgpu::BindingResource::Sampler(&layouts.default_sampler),
                        });
                    }
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("gdshader_mat_bg"),
                        layout: &mat.bind_group_layout,
                        entries: &bg_entries,
                    })
                });
                active_gd.push((src_key, gd_slot_i, gd_item.indices.len() as u32));
                gd_slot_i += 1;
            }

            let unpadded = w * 8;
            let padded = align_up_u32(unpadded, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            self.gpu
                .pool
                .ensure_readback(device, "u_overlay_rb", u64::from(padded * h));

            let mut ov_frame = FrameEncoder::new(device, "unified_gdshader_particle_encoder");
            let ov_enc = ov_frame.encoder_mut();
            let overlay_query = profile
                .as_deref_mut()
                .and_then(|t| t.begin(ov_enc, "surface_overlay"));
            {
                let mut rpass = ov_enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("unified_gdshader_particle_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.gpu.pool.texture("u_overlay").view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.gpu.pool.texture("u_depth").view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                for &(src_key, s_idx, index_count) in &active_gd {
                    let mat = self.gpu.gd_materials.get(&src_key).expect("mat");
                    let slot = &self.gpu.gd_slots[s_idx];
                    rpass.set_pipeline(&mat.pipeline);
                    rpass.set_bind_group(0, slot.pool.bind_group("gd_bg"), &[]);
                    rpass.set_vertex_buffer(0, slot.pool.buffer("gd_vb").slice(..));
                    rpass.set_index_buffer(
                        slot.pool.buffer("gd_ib").slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    rpass.draw_indexed(0..index_count, 0, 0..1);
                    telemetry.draw_calls += 1;
                    telemetry.triangles += index_count / 3;
                    gdshader_draws_executed += 1;
                }
                if gpu_particle_count > 0 {
                    let pt_runner = self
                        .gpu
                        .particles_runner
                        .as_ref()
                        .expect("particles_runner");
                    rpass.set_pipeline(&pipes.particle_hdr_pipeline);
                    rpass.set_bind_group(0, self.gpu.pool.bind_group("bg_particle"), &[]);
                    // GPU-driven indirect draw: the vertex count is the compacted alive count
                    // (alive_count * 6) produced by `cs_compact_alive`; the CPU never reads it.
                    rpass.draw_indirect(pt_runner.particle_indirect_buffer().expect("pt_args"), 0);
                    telemetry.draw_calls += 1;
                }
                if gpu_ribbon_vcount > 0 {
                    let pt_runner = self
                        .gpu
                        .particles_runner
                        .as_ref()
                        .expect("particles_runner");
                    rpass.set_pipeline(&pipes.particle_ribbon_hdr_pipeline);
                    rpass.set_bind_group(0, self.gpu.pool.bind_group("bg_particle"), &[]);
                    // Same for ribbon triangles: vertex count = trail_count * sections * 6.
                    rpass.draw_indirect(
                        pt_runner.ribbon_indirect_buffer().expect("pt_ribbon_args"),
                        0,
                    );
                    telemetry.draw_calls += 1;
                }
            }

            if gdshader_draws_executed > 0 {
                encode_compute_pass(
                    ov_enc,
                    "unified_post_gdshader_depth_unpack",
                    &pipes.unpack_pipeline,
                    &[
                        self.gpu.pool.bind_group("bg_unpack_tex"),
                        self.gpu.pool.bind_group("bg_unpack_buf"),
                    ],
                    [wg_x, wg_y, 1],
                );
                ov_enc.copy_buffer_to_buffer(
                    self.gpu.pool.buffer("u_depth_stor"),
                    0,
                    self.gpu.pool.buffer("u_depth_rb"),
                    0,
                    depth_bytes,
                );
            }
            copy_tex_to_buf(
                ov_enc,
                &self.gpu.pool.texture("u_overlay").texture,
                self.gpu.pool.buffer("u_overlay_rb"),
                padded,
                w,
                h,
            );
            if let Some(query) = overlay_query {
                profile
                    .as_deref()
                    .expect("active frame profiler")
                    .end(ov_enc, query);
            }
            ov_frame.finish_and_submit(queue)?;

            let ov_rb = self.gpu.pool.buffer("u_overlay_rb");
            if gdshader_draws_executed > 0 {
                let d_rb = self.gpu.pool.buffer("u_depth_rb");
                map_and_wait_read_buffers(device, &[ov_rb, d_rb])?;
                copy_mapped_bytes_into(
                    ov_rb,
                    (padded * h) as usize,
                    &mut self.scratch.overlay_raw,
                )?;
                copy_mapped_pod_into(d_rb, pixel_count, &mut self.scratch.depth_ndc)?;
            } else {
                map_and_wait_read_buffers(device, &[ov_rb])?;
                copy_mapped_bytes_into(
                    ov_rb,
                    (padded * h) as usize,
                    &mut self.scratch.overlay_raw,
                )?;
            }

            // Shared-content parity: when no blocking-only stage follows and there were no
            // .gdshader draws, the f16 overlay readback *is* the final pre-tonemap HDR. Keep
            // its exact f16-quantized values instead of the direct = overlay - indirect
            // decomposition and its subtract/re-add f16 rounding (which lost one f16 ULP on
            // some particle pixels versus the zero-copy GPU combine + additive overlay).
            let no_blocking_only_post = !input.config.enable_ssgi
                && !input.config.enable_ssr
                && !input.config.enable_sss
                && !input.config.enable_volumetric_fog
                && !input.config.enable_taa
                && !input.config.rays.any_enabled();
            overlay_f16_is_final = gdshader_draws_executed == 0 && no_blocking_only_post;

            for row in 0..h {
                let start = (row * padded) as usize;
                let row_bytes = &self.scratch.overlay_raw[start..start + unpadded as usize];
                for col in 0..w {
                    let i = (row * w + col) as usize;
                    let off = (col * 8) as usize;
                    let r =
                        f16_bits_to_f32(u16::from_le_bytes([row_bytes[off], row_bytes[off + 1]]));
                    let g = f16_bits_to_f32(u16::from_le_bytes([
                        row_bytes[off + 2],
                        row_bytes[off + 3],
                    ]));
                    let b = f16_bits_to_f32(u16::from_le_bytes([
                        row_bytes[off + 4],
                        row_bytes[off + 5],
                    ]));
                    let a = f16_bits_to_f32(u16::from_le_bytes([
                        row_bytes[off + 6],
                        row_bytes[off + 7],
                    ]));
                    let (id, is) = (self.scratch.ind_diff_hdr[i], self.scratch.ind_spec_hdr[i]);
                    let old_r = self.scratch.direct_hdr[i][0] + id[0] + is[0];
                    let old_g = self.scratch.direct_hdr[i][1] + id[1] + is[1];
                    let old_b = self.scratch.direct_hdr[i][2] + id[2] + is[2];
                    if overlay_f16_is_final {
                        self.scratch.combined_hdr[i] = [r, g, b, a];
                    } else if (r - old_r).abs() + (g - old_g).abs() + (b - old_b).abs() > 1e-3 {
                        self.scratch.direct_hdr[i] = [
                            (r - id[0] - is[0]).max(0.0),
                            (g - id[1] - is[1]).max(0.0),
                            (b - id[2] - is[2]).max(0.0),
                            a,
                        ];
                        self.scratch.reactive_mask[i] = 1.0;
                    }
                }
            }
        }

        // Combine direct + indirect into reusable scratch buffer (only in BlockingCapture mode)
        if blocking_cpu && !overlay_f16_is_final {
            self.scratch.combined_hdr.clear();
            for i in 0..pixel_count {
                self.scratch.combined_hdr.push([
                    self.scratch.direct_hdr[i][0]
                        + self.scratch.ind_diff_hdr[i][0]
                        + self.scratch.ind_spec_hdr[i][0],
                    self.scratch.direct_hdr[i][1]
                        + self.scratch.ind_diff_hdr[i][1]
                        + self.scratch.ind_spec_hdr[i][1],
                    self.scratch.direct_hdr[i][2]
                        + self.scratch.ind_diff_hdr[i][2]
                        + self.scratch.ind_spec_hdr[i][2],
                    1.0,
                ]);
            }
        }

        // Stage 9: Hi-Z + Visibility-Bitmask GTAO/SSIL + Hi-Z SSR (single submission, 0 Hi-Z readback, 0 steady-state allocs)
        let mut hiz_mip_count = 0usize;
        let mut ssgi_output = None;
        if blocking_cpu && (input.config.enable_ssgi || input.config.enable_ssr) {
            let mut ssgi_in = ScreenSpaceGiInput::from_camera(&active_cam, w, h);
            ssgi_in.config = ScreenSpaceGiConfig {
                width: w,
                height: h,
                near: active_cam.near,
                far: active_cam.far,
                fov_y_radians: active_cam.fov_y_radians,
                frame_index: input.config.frame_index,
                ..input.config.ssgi_config
            };
            ssgi_in.proj_mat = active_proj;
            ssgi_in.inv_proj_mat = active_proj.inverse();
            ssgi_in.prev_view_proj_mat = prev_vp;
            ssgi_in.depth_ndc = self.scratch.depth_ndc.clone();
            ssgi_in.prev_ssr_rgba = self.prev_ssr_rgba.clone();
            ssgi_in.surfaces = (0..pixel_count)
                .map(|i| {
                    let s = self.scratch.surfaces[i];
                    if s.normal_and_valid[3] <= 0.5 || self.scratch.depth_ndc[i] >= 0.99999 {
                        ScreenSpaceGiSurface::sky()
                    } else {
                        let c = self.scratch.combined_hdr[i];
                        ScreenSpaceGiSurface::opaque(
                            Vec3::from_slice(&s.normal_and_valid[..3]),
                            Vec3::from_slice(&s.albedo[..3]),
                            s.orm_and_mask[1],
                            s.orm_and_mask[2],
                            Vec3::new(c[0], c[1], c[2]),
                        )
                    }
                })
                .collect();

            let runner = self
                .gpu
                .ssgi_runner
                .get_or_insert_with(|| SsgiGpuRunner::new(device, registry.native_wgpu_cache()));
            let (ssgi_out, mip_cnt) = runner.run(device, queue, &ssgi_in)?;
            hiz_mip_count = mip_cnt;
            self.prev_ssr_rgba.clear();
            self.prev_ssr_rgba.extend_from_slice(&ssgi_out.ssr_rgba);

            for i in 0..pixel_count {
                let s = self.scratch.surfaces[i];
                if s.normal_and_valid[3] <= 0.5 || self.scratch.depth_ndc[i] >= 0.99999 {
                    continue;
                }
                let ao = if input.config.enable_ssgi {
                    ssgi_out.ao[i].clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let ssil = if input.config.enable_ssgi {
                    ssgi_out.ssil_rgb[i]
                } else {
                    [0.0; 3]
                };
                let ssr = ssgi_out.ssr_rgba[i];
                let ssr_w = if input.config.enable_ssr {
                    ssr[3].clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let spec_ao = 0.35 + 0.65 * ao;
                let direct_cavity = ao.powf(0.25);
                for ch in 0..3 {
                    let diff_gi = self.scratch.ind_diff_hdr[i][ch] * ao + ssil[ch] * s.albedo[ch];
                    let base_spec = self.scratch.ind_spec_hdr[i][ch] * spec_ao;
                    let spec_final = base_spec * (1.0 - ssr_w) + ssr[ch] * ssr_w;
                    self.scratch.combined_hdr[i][ch] =
                        (self.scratch.direct_hdr[i][ch] * direct_cavity + diff_gi + spec_final)
                            .max(0.0);
                }
            }
            ssgi_output = Some(ssgi_out);
        }

        // Stage 10: Dual-Pass Separable Subsurface Scattering (cached zero-alloc runner)
        let mut sss_output = None;
        if blocking_cpu && input.config.enable_sss && has_any_sss_item {
            let sss_pixels: Vec<SssSurfacePixel> = (0..pixel_count)
                .map(|i| {
                    let sss_str = self.scratch.uv_sss[i][2];
                    if sss_str > 1e-4 && self.scratch.depth_ndc[i] < 0.99999 {
                        SssSurfacePixel::active(
                            self.scratch.combined_hdr[i],
                            self.scratch.depth_ndc[i],
                            sss_str,
                            0,
                        )
                    } else {
                        SssSurfacePixel {
                            color_hdr: self.scratch.combined_hdr[i],
                            params: [self.scratch.depth_ndc[i], 0.0, 1.0, 0.0],
                        }
                    }
                })
                .collect();
            let sss_in = SubsurfaceScatteringInput {
                config: SubsurfaceScatteringConfig {
                    width: w,
                    height: h,
                    near: active_cam.near,
                    far: active_cam.far,
                    fov_y_radians: active_cam.fov_y_radians,
                    ..input.config.sss_config
                },
                profiles: if input.config.sss_profiles.is_empty() {
                    vec![SssProfile::default()]
                } else {
                    input.config.sss_profiles.clone()
                },
                pixels: sss_pixels,
            };
            let runner = self
                .gpu
                .sss_runner
                .get_or_insert_with(|| SssGpuRunner::new(device, registry.native_wgpu_cache()));
            let sss_out = runner.run(device, queue, &sss_in)?;
            self.scratch.combined_hdr.clear();
            self.scratch
                .combined_hdr
                .extend_from_slice(&sss_out.scattered_hdr);
            sss_output = Some(sss_out);
        }

        // Stage 11: Froxel Volumetric Fog (cached zero-alloc runner)
        let mut fog_output = None;
        if blocking_cpu && input.config.enable_volumetric_fog && !input.fog_volumes.is_empty() {
            let mut fog_cfg = input.config.fog_config;
            fog_cfg.frame_index = input.config.frame_index;
            let mut fog_in = VolumetricFogInput::from_camera(&active_cam, fog_cfg);
            fog_in.inv_proj_mat = active_proj.inverse();
            fog_in.prev_view_mat = prev_view;
            fog_in.prev_view_proj_mat = prev_vp;
            fog_in.volumes = input.fog_volumes.clone();
            fog_in.lights = input.lights.iter().map(clustered_to_fog_light).collect();
            fog_in.prev_scatter_froxels = self.prev_fog_scatter_froxels.clone();

            let runner = self.gpu.fog_runner.get_or_insert_with(|| {
                VolumetricFogGpuRunner::new(device, registry.native_wgpu_cache())
            });
            let f_out = runner.run(device, queue, &fog_in)?;
            self.prev_fog_scatter_froxels.clear();
            self.prev_fog_scatter_froxels
                .extend_from_slice(&f_out.scatter_froxels);

            for py in 0..h {
                let v = (py as f32 + 0.5) / h as f32;
                for px in 0..w {
                    let u = (px as f32 + 0.5) / w as f32;
                    let i = (py * w + px) as usize;
                    let lin_z = linearize_depth_ndc(
                        self.scratch.depth_ndc[i],
                        active_cam.near,
                        active_cam.far,
                    );
                    let rgb = f_out.composite_pixel(
                        Vec2::new(u, v),
                        lin_z,
                        [
                            self.scratch.combined_hdr[i][0],
                            self.scratch.combined_hdr[i][1],
                            self.scratch.combined_hdr[i][2],
                        ],
                    );
                    self.scratch.combined_hdr[i][0] = rgb[0];
                    self.scratch.combined_hdr[i][1] = rgb[1];
                    self.scratch.combined_hdr[i][2] = rgb[2];
                }
            }
            fog_output = Some(f_out);
        }

        // Stage 12: Temporal AA + Reactive Mask + RCAS (cached zero-alloc runner)
        let mut taa_output = None;
        if blocking_cpu && input.config.enable_taa {
            let taa_in = TemporalAaInput {
                config: taa_cfg,
                current_color_hdr: self.scratch.combined_hdr.clone(),
                motion_uv: self.scratch.motion_uv.clone(),
                reactive_mask: self.scratch.reactive_mask.clone(),
                history_color_hdr: self.prev_taa_history_hdr.clone(),
            };
            let runner = self
                .gpu
                .taa_runner
                .get_or_insert_with(|| TaaGpuRunner::new(device, registry.native_wgpu_cache()));
            let t_out = runner.run(device, queue, &taa_in)?;
            self.prev_taa_history_hdr.clear();
            self.prev_taa_history_hdr
                .extend_from_slice(&t_out.resolved_pre_rcas);
            self.scratch.combined_hdr.clear();
            self.scratch
                .combined_hdr
                .extend_from_slice(&t_out.final_rcas);
            taa_output = Some(t_out);
        }

        // Ensure `u_final_hdr` (`STORAGE_BINDING`) ahead of Stage 12B so RayPipeline can composite directly pre-tonemap.
        self.gpu.pool.ensure_texture_2d(
            device,
            "u_final_hdr",
            w,
            h,
            wgpu::TextureFormat::Rgba16Float,
            hdr_usage | wgpu::TextureUsages::STORAGE_BINDING,
        );
        self.gpu.has_final_hdr = true;

        // Stage 12B: Live Resident Rays House M1–M3 Pre-Tonemap Pipeline (zero frame-loop CPU readbacks!)
        let mut rt_shadow_pass_ms = 0.0_f64;
        let mut rt_gi_pass_ms = 0.0_f64;
        let mut denoiser_ms = 0.0_f64;
        let mut rt_backend_used = None;
        let mut rt_vram_bytes = 0_u64;
        let mut rays_applied = false;
        let linear_hdr_bytes = (pixel_count * std::mem::size_of::<[f32; 4]>()).max(16) as u64;
        if input.config.rays.any_enabled() {
            // Rays House reads surfaces and pre-rays HDR only where its trace pixels land, so
            // pack just those unless a full-frame reader needs every pixel (`sparse_rays_pack`,
            // `rays_trace_w`, `rays_trace_h`, and uniform staging happened before Pass 0).
            let rays_surface_bytes =
                (pixel_count * std::mem::size_of::<RaysHouseSurface>()).max(64) as u64;
            self.gpu.pool.ensure_storage(
                device,
                "u_ray_surface_stor",
                rays_surface_bytes,
                wgpu::BufferUsages::COPY_SRC,
            );
            if blocking_cpu {
                self.gpu.pool.write_slice(
                    device,
                    queue,
                    "u_linear_hdr_stor",
                    &self.scratch.combined_hdr,
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                );
            } else if sparse_rays_pack {
                self.gpu.pool.ensure_storage(
                    device,
                    "u_linear_hdr_stor",
                    linear_hdr_bytes,
                    wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                );
                let _ = self.gpu.pool.ensure_buffer_bind_group(
                    device,
                    "bg_rays_sparse_pack",
                    &layouts.rays_sparse_pack_bgl,
                    &[
                        "u_cam",
                        "u_rays_sparse_u",
                        "u_depth_stor",
                        "u_surf_stor",
                        "u_motion_stor",
                        "u_direct_out",
                        "u_ind_diff",
                        "u_ind_spec",
                        "u_ray_surface_stor",
                        "u_linear_hdr_stor",
                    ],
                );
            } else {
                self.gpu.pool.ensure_storage(
                    device,
                    "u_linear_hdr_stor",
                    linear_hdr_bytes,
                    wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                );
                let comb_gen = self.gpu.pool.generation_hash(
                    &[
                        "u_hdr_comb_u",
                        "u_direct_out",
                        "u_ind_diff",
                        "u_ind_spec",
                        "u_linear_hdr_stor",
                    ],
                    &["u_final_hdr"],
                    &[],
                );
                let _ = self
                    .gpu
                    .pool
                    .ensure_bind_group_with("bg_hdr_combine", comb_gen, |v| {
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("unified_hdr_combine_bg"),
                            layout: &layouts.hdr_combine_bgl,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: v.buf("u_hdr_comb_u").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: v.buf("u_direct_out").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: v.buf("u_ind_diff").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: v.buf("u_ind_spec").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: v.buf("u_linear_hdr_stor").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 5,
                                    resource: wgpu::BindingResource::TextureView(
                                        v.tex_view("u_final_hdr"),
                                    ),
                                },
                            ],
                        })
                    });
            }
            if !sparse_rays_pack {
                let _ = self.gpu.pool.ensure_buffer_bind_group(
                    device,
                    "bg_rays_pack",
                    &layouts.rays_pack_bgl,
                    &[
                        "u_cam",
                        "u_depth_stor",
                        "u_surf_stor",
                        "u_motion_stor",
                        "u_ray_surface_stor",
                    ],
                );
            }

            // Flush accumulated geometry + lighting + ray-surface prep before
            // `RayPipeline::execute_pre_tonemap` submits its own command buffer.
            let mut ray_frame = frame_enc
                .take()
                .unwrap_or_else(|| FrameEncoder::new(device, "unified_rays_house_seam_encoder"));
            let ray_enc = ray_frame.encoder_mut();
            let ray_query = profile
                .as_deref_mut()
                .and_then(|t| t.begin(ray_enc, "ray_surface_prepare"));
            if sparse_rays_pack {
                encode_compute_pass(
                    ray_enc,
                    "unified_pack_rays_house_sparse",
                    &pipes.rays_sparse_pack_pipeline,
                    &[self.gpu.pool.bind_group("bg_rays_sparse_pack")],
                    [rays_trace_w.div_ceil(8), rays_trace_h.div_ceil(8), 1],
                );
            } else {
                encode_compute_pass(
                    ray_enc,
                    "unified_pack_rays_house_surface",
                    &pipes.rays_pack_pipeline,
                    &[self.gpu.pool.bind_group("bg_rays_pack")],
                    [wg_x, wg_y, 1],
                );
            }
            if !blocking_cpu && !sparse_rays_pack {
                encode_compute_pass(
                    ray_enc,
                    "unified_pre_rays_hdr_combine",
                    &pipes.hdr_combine_pipeline,
                    &[self.gpu.pool.bind_group("bg_hdr_combine")],
                    [wg_x, wg_y, 1],
                );
            }
            if let Some(query) = ray_query {
                profile
                    .as_deref()
                    .expect("active frame profiler")
                    .end(ray_enc, query);
            }
            ray_frame.finish_and_submit(queue)?;
            self.gpu.has_rays_buffers = true;

            let jitter_px = if input.config.enable_taa {
                taa_cfg.jitter_offset_px()
            } else {
                [0.0, 0.0]
            };
            let surf_buf_tag = self.gpu.pool.generation_hash(
                &["u_ray_surface_stor", "u_surf_stor", "u_linear_hdr_stor"],
                &[],
                &[],
            );
            let final_hdr_tag = self.gpu.pool.generation_hash(&[], &["u_final_hdr"], &[]);
            let ray_pipe = self.gpu.ray_pipeline.get_or_insert_with(RayPipeline::new);
            let r_out = ray_pipe.execute_pre_tonemap(
                dev_wrap,
                device,
                queue,
                input,
                &active_cam,
                jitter_px,
                self.gpu.pool.buffer("u_ray_surface_stor"),
                self.gpu.pool.buffer("u_surf_stor"),
                self.gpu.pool.buffer("u_linear_hdr_stor"),
                &self.gpu.pool.texture("u_final_hdr").view,
                surf_buf_tag,
                final_hdr_tag,
            )?;
            rt_shadow_pass_ms = r_out.rt_shadow_pass_ms;
            rt_gi_pass_ms = r_out.rt_gi_pass_ms;
            denoiser_ms = r_out.denoiser_ms;
            rt_backend_used = Some(r_out.rt_backend_used);
            rt_vram_bytes = rays_surface_bytes + linear_hdr_bytes + r_out.rt_vram_bytes;
            rays_applied = true;
        }

        // Stage 13: GPU HDR Exposure + AgX / ACES / Neutral Tonemap Resolve (cached targets & buffers)
        self.gpu.pool.ensure_texture_2d(
            device,
            "u_ldr",
            w,
            h,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
        );

        let mut hdr_rgba32f = Vec::new();
        if blocking_cpu {
            if rays_applied {
                self.gpu
                    .pool
                    .ensure_readback(device, "u_linear_hdr_rb", linear_hdr_bytes);
            } else {
                hdr_rgba32f.reserve(pixel_count * 4);
                for px in &self.scratch.combined_hdr {
                    hdr_rgba32f.extend_from_slice(px);
                }
                pack_rgba32f_to_rgba16f_bytes_into(
                    &self.scratch.combined_hdr,
                    &mut self.scratch.hdr_f16_bytes,
                );
                write_texture_2d(
                    queue,
                    &self.gpu.pool.texture("u_final_hdr").texture,
                    0,
                    0,
                    w,
                    h,
                    w * 8,
                    &self.scratch.hdr_f16_bytes,
                );
            }
        } else if !rays_applied {
            self.gpu.pool.ensure_storage(
                device,
                "u_linear_hdr_stor",
                linear_hdr_bytes,
                wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            );
            let comb_gen = self.gpu.pool.generation_hash(
                &[
                    "u_hdr_comb_u",
                    "u_direct_out",
                    "u_ind_diff",
                    "u_ind_spec",
                    "u_linear_hdr_stor",
                ],
                &["u_final_hdr"],
                &[],
            );
            let _ = self
                .gpu
                .pool
                .ensure_bind_group_with("bg_hdr_combine", comb_gen, |v| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("unified_hdr_combine_bg"),
                        layout: &layouts.hdr_combine_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: v.buf("u_hdr_comb_u").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: v.buf("u_direct_out").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: v.buf("u_ind_diff").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: v.buf("u_ind_spec").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: v.buf("u_linear_hdr_stor").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::TextureView(
                                    v.tex_view("u_final_hdr"),
                                ),
                            },
                        ],
                    })
                });
        }

        let tm_gen = self
            .gpu
            .pool
            .generation_hash(&["u_tonemap_u"], &["u_final_hdr"], &[]);
        let _ = self
            .gpu
            .pool
            .ensure_bind_group_with("bg_tonemap", tm_gen, |v| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("unified_tonemap_bg"),
                    layout: &layouts.tonemap_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: v.buf("u_tonemap_u").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(v.tex_view("u_final_hdr")),
                        },
                    ],
                })
            });

        let ldr_unpadded = w * 4;
        let ldr_padded = align_up_u32(ldr_unpadded, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let transparent_capture =
            blocking_cpu && (!transparent_depths.is_empty() || !input.authored_grooms.is_empty());
        let hdr_row_pitch = align_up_u32(w * 8, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        if blocking_cpu {
            self.gpu
                .pool
                .ensure_readback(device, "u_ldr_rb", u64::from(ldr_padded * h));
            if transparent_capture {
                self.gpu.pool.ensure_readback(
                    device,
                    "u_alpha_hdr_rb",
                    u64::from(hdr_row_pitch) * u64::from(h),
                );
            }
        }

        let mut rgba8 = Vec::new();
        let async_scheduled = if readback_mode == UnifiedReadbackMode::AsyncStagingRing {
            let _ = self.gpu.async_ring.poll_harvest_ready(device, &mut rgba8);
            self.gpu
                .async_ring
                .prepare_copy_slot(device, w, h, ldr_padded)
                .is_some()
        } else {
            false
        };

        // Reuse the open FrameEncoder on zero-copy non-rays frames (1 submit/frame total!).
        let mut tm_frame = frame_enc
            .take()
            .unwrap_or_else(|| FrameEncoder::new(device, "unified_tonemap_encoder"));
        let tm_enc = tm_frame.encoder_mut();
        let tonemap_query = profile
            .as_deref_mut()
            .and_then(|t| t.begin(tm_enc, "hdr_resolve_and_tonemap"));
        // The native-resolution intersections follow the same pixel rays as the unified G-buffer.
        // Keep macro depth at reduced tracing resolution to avoid stamping across silhouettes.
        let mut resolved_gaussian_depth = false;
        if rays_applied
            && let Some(samples) = self
                .gpu
                .ray_pipeline
                .as_ref()
                .and_then(|pipe| pipe.causal_gaussian_depth_samples([w, h]))
        {
            self.gpu
                .gaussian_depth
                .get_or_insert_with(|| GaussianDepthResolve::new(device))
                .encode(
                    device,
                    tm_enc,
                    &mut self.gpu.pool,
                    queue,
                    samples,
                    active_proj,
                    [wg_x, wg_y, 1],
                );
            resolved_gaussian_depth = true;
            if blocking_cpu {
                tm_enc.copy_buffer_to_buffer(
                    self.gpu.pool.buffer("u_depth_stor"),
                    0,
                    self.gpu.pool.buffer("u_depth_rb"),
                    0,
                    (pixel_count * std::mem::size_of::<f32>()) as u64,
                );
            }
        }
        if !blocking_cpu && !rays_applied {
            encode_compute_pass(
                tm_enc,
                "unified_gpu_hdr_combine_pass",
                &pipes.hdr_combine_pipeline,
                &[self.gpu.pool.bind_group("bg_hdr_combine")],
                [wg_x, wg_y, 1],
            );
        }
        if !blocking_cpu && !rays_applied && (gpu_particle_count > 0 || gpu_ribbon_vcount > 0) {
            // Readback-free particle/trail overlay: the same GPU-compacted indirect billboards and
            // ribbons the BlockingCapture path draws, additive-blended straight onto the tonemapped
            // source `u_final_hdr` (Rgba16Float, already RENDER_ATTACHMENT) after the GPU HDR
            // combine. No staging buffer, no `map_async`, no CPU composition.
            let mut rpass = tm_enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("unified_particle_overlay_gpu_only_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.gpu.pool.texture("u_final_hdr").view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.gpu.pool.texture("u_depth").view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if gpu_particle_count > 0 {
                let pt_runner = self
                    .gpu
                    .particles_runner
                    .as_ref()
                    .expect("particles_runner");
                rpass.set_pipeline(&pipes.particle_hdr_pipeline);
                rpass.set_bind_group(0, self.gpu.pool.bind_group("bg_particle"), &[]);
                rpass.draw_indirect(pt_runner.particle_indirect_buffer().expect("pt_args"), 0);
                telemetry.draw_calls += 1;
            }
            if gpu_ribbon_vcount > 0 {
                let pt_runner = self
                    .gpu
                    .particles_runner
                    .as_ref()
                    .expect("particles_runner");
                rpass.set_pipeline(&pipes.particle_ribbon_hdr_pipeline);
                rpass.set_bind_group(0, self.gpu.pool.bind_group("bg_particle"), &[]);
                rpass.draw_indirect(
                    pt_runner.ribbon_indirect_buffer().expect("pt_ribbon_args"),
                    0,
                );
                telemetry.draw_calls += 1;
            }
        }
        self.gpu
            .authored_grooms
            .truncate(input.authored_grooms.len());
        for (index, groom) in input.authored_grooms.iter().enumerate() {
            if index == self.gpu.authored_grooms.len() {
                self.gpu
                    .authored_grooms
                    .push(AuthoredGroomPass::new(device)?);
            }
            let pass = &mut self.gpu.authored_grooms[index];
            pass.stage(
                device,
                queue,
                groom,
                &active_cam,
                active_vp,
                [w, h],
                &input.lights,
            )?;
            if groom.segment_count() > 0 {
                pass.draw(
                    tm_enc,
                    &self.gpu.pool.texture("u_final_hdr").view,
                    &self.gpu.pool.texture("u_depth").view,
                );
                telemetry.draw_calls += 2;
                telemetry.triangles += groom.segment_count() as u32 * 4;
            }
        }
        if !transparent_depths.is_empty() {
            transparent_depths.sort_by(|a, b| b.1.total_cmp(&a.1));
            let materials = &self.gpu.imported_materials;
            let pass = self
                .gpu
                .transparent_material
                .get_or_insert_with(|| TransparentMaterialPass::new(device, layouts));
            let pool = &mut self.gpu.pool;
            pass.bind_geometry(device, pool);
            let mut blend_pass = tm_enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("unified_source_alpha_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &pool.texture("u_final_hdr").view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &pool.texture("u_depth").view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let vertices = pool.buffer("u_items_vb");
            let indices = pool.buffer("u_items_ib");
            blend_pass.set_bind_group(0, pool.bind_group("bg_direct_global"), &[]);
            for (index, _) in transparent_depths {
                let draw = &packed_items[index];
                let material = input
                    .imported_pbr_textures
                    .get(draw.draw_index)
                    .and_then(Option::as_ref);
                blend_pass.set_pipeline(pass.pipeline(draw.alpha_blend.unwrap_or_default()));
                blend_pass.set_bind_group(
                    1,
                    pool.bind_group("bg_alpha_geometry"),
                    &[draw.dyn_model_offset],
                );
                blend_pass.set_bind_group(
                    2,
                    materials.get(&layouts.imported_material, material),
                    &[],
                );
                blend_pass.set_vertex_buffer(0, vertices.slice(draw.v_start..draw.v_end));
                blend_pass.set_index_buffer(
                    indices.slice(draw.i_start..draw.i_end),
                    wgpu::IndexFormat::Uint32,
                );
                blend_pass.draw_indexed(0..draw.index_count, 0, 0..1);
                telemetry.draw_calls += 1;
            }
        }
        {
            let mut rpass = tm_enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("unified_tonemap_resolve_pass"),
                color_attachments: &[Some(clear_hdr_attachment(
                    &self.gpu.pool.texture("u_ldr").view,
                    [0.0, 0.0, 0.0, 1.0],
                ))],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&pipes.tonemap_pipeline);
            rpass.set_bind_group(0, self.gpu.pool.bind_group("bg_tonemap"), &[]);
            rpass.draw(0..3, 0..1);
        }
        if let Some(bridge) = viewport_bridge
            && let Some(dst_tex) = bridge.texture()
            && bridge.dimensions() == (w, h)
        {
            tm_enc.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.gpu.pool.texture("u_ldr").texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: dst_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
        if blocking_cpu {
            if transparent_capture {
                copy_tex_to_buf(
                    tm_enc,
                    &self.gpu.pool.texture("u_final_hdr").texture,
                    self.gpu.pool.buffer("u_alpha_hdr_rb"),
                    hdr_row_pitch,
                    w,
                    h,
                );
            } else if rays_applied {
                tm_enc.copy_buffer_to_buffer(
                    self.gpu.pool.buffer("u_linear_hdr_stor"),
                    0,
                    self.gpu.pool.buffer("u_linear_hdr_rb"),
                    0,
                    linear_hdr_bytes,
                );
            }
            copy_tex_to_buf(
                tm_enc,
                &self.gpu.pool.texture("u_ldr").texture,
                self.gpu.pool.buffer("u_ldr_rb"),
                ldr_padded,
                w,
                h,
            );
        } else if async_scheduled {
            let write_idx = self.gpu.async_ring.write_cursor;
            if let Some(dst_buf) = self.gpu.async_ring.slots[write_idx].buffer.as_ref() {
                copy_tex_to_buf(
                    tm_enc,
                    &self.gpu.pool.texture("u_ldr").texture,
                    dst_buf,
                    ldr_padded,
                    w,
                    h,
                );
            }
        }
        if let Some(query) = tonemap_query {
            profile
                .as_deref()
                .expect("active frame profiler")
                .end(tm_enc, query);
        }
        tm_frame.finish_and_submit(queue)?;

        if blocking_cpu {
            let ldr_rb = self.gpu.pool.buffer("u_ldr_rb");
            if transparent_capture {
                let hdr_rb = self.gpu.pool.buffer("u_alpha_hdr_rb");
                if resolved_gaussian_depth {
                    let depth_rb = self.gpu.pool.buffer("u_depth_rb");
                    map_and_wait_read_buffers(device, &[hdr_rb, ldr_rb, depth_rb])?;
                    copy_mapped_pod_into(depth_rb, pixel_count, &mut self.scratch.depth_ndc)?;
                } else {
                    map_and_wait_read_buffers(device, &[hdr_rb, ldr_rb])?;
                }
                copy_mapped_bytes_into(
                    hdr_rb,
                    hdr_row_pitch as usize * h as usize,
                    &mut self.scratch.hdr_f16_bytes,
                )?;
                hdr_rgba32f.clear();
                for row in self
                    .scratch
                    .hdr_f16_bytes
                    .chunks_exact(hdr_row_pitch as usize)
                {
                    hdr_rgba32f.extend(
                        row[..w as usize * 8]
                            .chunks_exact(2)
                            .map(|bits| f16_bits_to_f32(u16::from_le_bytes([bits[0], bits[1]]))),
                    );
                }
            } else if rays_applied {
                let hdr_rb = self.gpu.pool.buffer("u_linear_hdr_rb");
                if resolved_gaussian_depth {
                    let depth_rb = self.gpu.pool.buffer("u_depth_rb");
                    map_and_wait_read_buffers(device, &[hdr_rb, ldr_rb, depth_rb])?;
                    copy_mapped_pod_into(depth_rb, pixel_count, &mut self.scratch.depth_ndc)?;
                } else {
                    map_and_wait_read_buffers(device, &[hdr_rb, ldr_rb])?;
                }
                copy_mapped_pod_into(hdr_rb, pixel_count, &mut self.scratch.combined_hdr)?;
                hdr_rgba32f.reserve(pixel_count * 4);
                for px in &self.scratch.combined_hdr {
                    hdr_rgba32f.extend_from_slice(px);
                }
            } else {
                map_and_wait_read_buffers(device, &[ldr_rb])?;
            }
            copy_mapped_bytes_into(ldr_rb, (ldr_padded * h) as usize, &mut self.scratch.ldr_raw)?;
            rgba8.reserve(pixel_count * 4);
            for row in 0..h {
                let start = (row * ldr_padded) as usize;
                rgba8
                    .extend_from_slice(&self.scratch.ldr_raw[start..start + ldr_unpadded as usize]);
            }
        } else if async_scheduled {
            self.gpu.async_ring.submit_async_map();
        }

        let cache_stats = registry.stats();
        self.prev_camera = Some(active_cam);

        Ok(UnifiedRenderFrameOutput {
            width: w,
            height: h,
            rgba8,
            hdr_rgba32f,
            depth_ndc: if blocking_cpu {
                self.scratch.depth_ndc.clone()
            } else {
                Vec::new()
            },
            telemetry,
            active_lights: active_light_count,
            csm_cascade_count: CSM_CASCADE_COUNT as u32,
            spot_shadow_casters: shadow_plan.spot_shadow_count,
            omni_shadow_casters: shadow_plan.omni_shadow_count,
            occlusion_stats,
            multimesh_results,
            decals_output,
            ssgi_output,
            hiz_mip_count,
            sss_output,
            fog_output,
            taa_output,
            particles_output,
            lightmap_gi_applied,
            gdshader_draws_executed,
            pipeline_cache_stats: cache_stats,
            rt_shadow_pass_ms,
            rt_gi_pass_ms,
            denoiser_ms,
            rt_backend_used,
            rt_vram_bytes,
            total_frame_ms: frame_t0.elapsed().as_secs_f64() * 1000.0,
            used_hardware_gpu: true,
        })
    }
}

// ============================================================================
// 5. Internal Pipeline Acquisition, Bind Group Layouts & Helpers
// ============================================================================

struct AcquiredUnifiedPipelines {
    gbuffer_pipeline: Arc<wgpu::RenderPipeline>,
    multimesh_gbuffer_pipeline: Arc<wgpu::RenderPipeline>,
    shadow_pipeline: Arc<wgpu::RenderPipeline>,
    cluster_bin_pipeline: Arc<wgpu::ComputePipeline>,
    unpack_pipeline: Arc<wgpu::ComputePipeline>,
    direct_pbr_pipeline: Arc<wgpu::ComputePipeline>,
    probe_gi_pipeline: Arc<wgpu::ComputePipeline>,
    baked_lm_pipeline: Arc<wgpu::ComputePipeline>,
    particle_hdr_pipeline: Arc<wgpu::RenderPipeline>,
    particle_ribbon_hdr_pipeline: Arc<wgpu::RenderPipeline>,
    rays_pack_pipeline: Arc<wgpu::ComputePipeline>,
    rays_sparse_pack_pipeline: Arc<wgpu::ComputePipeline>,
    hdr_combine_pipeline: Arc<wgpu::ComputePipeline>,
    tonemap_pipeline: Arc<wgpu::RenderPipeline>,
}

fn acquire_or_lookup_unified_pipelines(
    device: &wgpu::Device,
    registry: &PipelineCacheRegistry,
    layouts: &UnifiedGpuLayouts,
    cached_keys: &mut Option<UnifiedPipelineKeys>,
) -> Result<AcquiredUnifiedPipelines, RenderHardwareError> {
    // Fast steady-state path: 0 PipelineLayout allocations, 0 WGSL hashing, records PipelineCacheRegistry dedup hits!
    if let Some(k) = cached_keys.as_ref()
        && let (
            Some(gbuffer_pipeline),
            Some(multimesh_gbuffer_pipeline),
            Some(shadow_pipeline),
            Some(cluster_bin_pipeline),
            Some(unpack_pipeline),
            Some(direct_pbr_pipeline),
            Some(probe_gi_pipeline),
            Some(baked_lm_pipeline),
            Some(particle_hdr_pipeline),
            Some(particle_ribbon_hdr_pipeline),
            Some(rays_pack_pipeline),
            Some(rays_sparse_pack_pipeline),
            Some(hdr_combine_pipeline),
            Some(tonemap_pipeline),
        ) = (
            registry.try_get_render(&k.gbuffer),
            registry.try_get_render(&k.multimesh_gbuffer),
            registry.try_get_render(&k.shadow),
            registry.try_get_compute(&k.cluster_bin),
            registry.try_get_compute(&k.unpack),
            registry.try_get_compute(&k.direct_pbr),
            registry.try_get_compute(&k.probe_gi),
            registry.try_get_compute(&k.baked_lm),
            registry.try_get_render(&k.particle_hdr),
            registry.try_get_render(&k.particle_ribbon_hdr),
            registry.try_get_compute(&k.rays_pack),
            registry.try_get_compute(&k.rays_sparse_pack),
            registry.try_get_compute(&k.hdr_combine),
            registry.try_get_render(&k.tonemap),
        )
    {
        return Ok(AcquiredUnifiedPipelines {
            gbuffer_pipeline,
            multimesh_gbuffer_pipeline,
            shadow_pipeline,
            cluster_bin_pipeline,
            unpack_pipeline,
            direct_pbr_pipeline,
            probe_gi_pipeline,
            baked_lm_pipeline,
            particle_hdr_pipeline,
            particle_ribbon_hdr_pipeline,
            rays_pack_pipeline,
            rays_sparse_pack_pipeline,
            hdr_combine_pipeline,
            tonemap_pipeline,
        });
    }

    let make_pl = |label: &str, bgls: &[&wgpu::BindGroupLayout]| {
        let opt: Vec<Option<&wgpu::BindGroupLayout>> = bgls.iter().copied().map(Some).collect();
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &opt,
            immediate_size: 0,
        })
    };
    let map_err = |tag: &'static str| {
        move |e: crate::pipeline_cache::PipelineCacheError| {
            RenderHardwareError::ShaderCompilation(format!("Unified {tag} PSO error: {e}"))
        }
    };
    let build_compute =
        |tag: &'static str,
         label: &str,
         wgsl: &str,
         entry: &str,
         bgls: &[&wgpu::BindGroupLayout],
         hash: u64,
         wg: [u32; 3]|
         -> Result<(Arc<wgpu::ComputePipeline>, ComputePipelineKey), RenderHardwareError> {
            let bp = ComputePipelineBlueprint::new(label, wgsl, entry)
                .with_layout(make_pl(label, bgls), hash)
                .map_key(|k| k.with_workgroup_size(wg));
            let key = bp.key.clone();
            let pipe = registry.get_or_compile_compute(&bp).map_err(map_err(tag))?;
            Ok((pipe, key))
        };

    let hw_vlayout = OwnedVertexBufferLayout {
        array_stride: std::mem::size_of::<HardwareVertex3D>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: vec![
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 12,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 24,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 32,
                shader_location: 3,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint32x4,
                offset: 48,
                shader_location: 4,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 64,
                shader_location: 5,
            },
        ],
    };
    let mrt_targets = vec![Some(ColorTargetKey::opaque(wgpu::TextureFormat::Rgba16Float)); 4];
    let back_cull = PrimitiveStateKey {
        topology: wgpu::PrimitiveTopology::TriangleList,
        cull_mode: Some(wgpu::Face::Back),
        ..Default::default()
    };
    let no_cull = PrimitiveStateKey {
        topology: wgpu::PrimitiveTopology::TriangleList,
        cull_mode: None,
        ..Default::default()
    };
    let std_depth = Some(DepthStencilKey::standard_depth(
        wgpu::TextureFormat::Depth32Float,
        true,
        wgpu::CompareFunction::LessEqual,
    ));

    let gb_bp = RenderPipelineBlueprint::single_wgsl(
        "unified_gbuffer_mrt",
        UNIFIED_GBUFFER_WGSL,
        "vs_gbuffer",
        Some("fs_gbuffer"),
        mrt_targets.clone(),
    )
    .with_vertex_buffers(vec![Some(hw_vlayout.clone())])
    .with_layout(
        make_pl(
            "unified_gbuffer_pl",
            &[
                &layouts.cam_bgl,
                &layouts.palette_bgl,
                &layouts.model_bgl,
                &layouts.imported_material.layout,
            ],
        ),
        0x1001,
    )
    .map_key(|k| {
        k.with_primitive(back_cull)
            .with_depth_stencil(std_depth.clone())
    });
    let gbuffer_pipeline = registry
        .get_or_compile_render(&gb_bp)
        .map_err(map_err("gbuffer"))?;

    let mm_bp = RenderPipelineBlueprint::single_wgsl(
        "unified_multimesh_gbuffer_mrt",
        UNIFIED_MULTIMESH_GBUFFER_WGSL,
        "vs_multimesh_gbuffer",
        Some("fs_multimesh_gbuffer"),
        mrt_targets,
    )
    .with_vertex_buffers(vec![Some(hw_vlayout.clone())])
    .with_layout(
        make_pl(
            "unified_mm_gbuffer_pl",
            &[&layouts.cam_bgl, &layouts.multimesh_bgl],
        ),
        0x1002,
    )
    .map_key(|k| k.with_primitive(back_cull).with_depth_stencil(std_depth));
    let multimesh_gbuffer_pipeline = registry
        .get_or_compile_render(&mm_bp)
        .map_err(map_err("multimesh_gbuffer"))?;

    let sh_ds = DepthStencilKey::from_wgpu(wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth32Float,
        depth_write_enabled: Some(true),
        depth_compare: Some(wgpu::CompareFunction::LessEqual),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState {
            constant: 2,
            slope_scale: 2.0,
            clamp: 0.0,
        },
    });
    let sh_bp = RenderPipelineBlueprint::single_wgsl(
        "unified_shadow_depth",
        UNIFIED_SHADOW_WGSL,
        "vs_shadow",
        None::<&str>,
        Vec::new(),
    )
    .with_vertex_buffers(vec![Some(hw_vlayout)])
    .with_layout(
        make_pl(
            "unified_shadow_pl",
            &[
                &layouts.shadow_global_bgl,
                &layouts.palette_bgl,
                &layouts.model_bgl,
            ],
        ),
        0x1003,
    )
    .map_key(|k| k.with_primitive(back_cull).with_depth_stencil(Some(sh_ds)));
    let shadow_pipeline = registry
        .get_or_compile_render(&sh_bp)
        .map_err(map_err("shadow"))?;

    let (cluster_bin_pipeline, cb_key) = build_compute(
        "cluster_bin",
        "unified_cluster_bin",
        CLUSTER_BINNING_COMPUTE_WGSL,
        "cs_cluster_cull_lights",
        &[&layouts.cluster_bin_bgl],
        0x2001,
        [4, 4, 4],
    )?;
    let (unpack_pipeline, un_key) = build_compute(
        "unpack",
        "unified_gbuffer_unpack",
        UNIFIED_GBUFFER_UNPACK_WGSL,
        "cs_unpack_gbuffer",
        &[&layouts.unpack_tex_bgl, &layouts.unpack_buf_bgl],
        0x2002,
        [8, 8, 1],
    )?;
    let (direct_pbr_pipeline, dp_key) = build_compute(
        "direct_pbr",
        "unified_direct_pbr",
        UNIFIED_DIRECT_PBR_WGSL,
        "cs_unified_direct_pbr",
        &[&layouts.direct_global_bgl, &layouts.direct_surf_bgl],
        0x2003,
        [8, 8, 1],
    )?;
    let (probe_gi_pipeline, pg_key) = build_compute(
        "probe_gi",
        "unified_probe_gi",
        UNIFIED_PROBE_GI_WGSL,
        "cs_unified_probe_gi",
        &[&layouts.probe_gi_bgl, &layouts.probe_surf_bgl],
        0x2004,
        [8, 8, 1],
    )?;
    let (baked_lm_pipeline, lm_key) = build_compute(
        "baked_lm",
        "unified_baked_lightmap_gi",
        UNIFIED_BAKED_LIGHTMAP_GI_WGSL,
        "cs_unified_baked_lightmap_gi",
        &[&layouts.baked_lm_bgl],
        0x2005,
        [8, 8, 1],
    )?;

    let pt_blend = wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::SrcAlpha,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent::OVER,
    };
    let pt_pl = make_pl("unified_particle_hdr_pl", &[&layouts.particle_bgl]);
    let pt_bp = RenderPipelineBlueprint::single_wgsl(
        "unified_particle_hdr",
        UNIFIED_PARTICLE_HDR_WGSL,
        "vs_particle_hdr",
        Some("fs_particle_hdr"),
        vec![Some(ColorTargetKey {
            format: wgpu::TextureFormat::Rgba16Float,
            blend: Some(pt_blend),
            write_mask: wgpu::ColorWrites::ALL,
        })],
    )
    .with_vertex_buffers(Vec::new())
    .with_layout(pt_pl.clone(), 0x1004)
    .map_key(|k| {
        k.with_primitive(no_cull)
            .with_depth_stencil(Some(DepthStencilKey::standard_depth(
                wgpu::TextureFormat::Depth32Float,
                false,
                wgpu::CompareFunction::LessEqual,
            )))
    });
    let particle_hdr_pipeline = registry
        .get_or_compile_render(&pt_bp)
        .map_err(map_err("particle_hdr"))?;

    let pt_rib_bp = RenderPipelineBlueprint::single_wgsl(
        "unified_particle_ribbon_hdr",
        UNIFIED_PARTICLE_HDR_WGSL,
        "vs_particle_ribbon_hdr",
        Some("fs_particle_hdr"),
        vec![Some(ColorTargetKey {
            format: wgpu::TextureFormat::Rgba16Float,
            blend: Some(pt_blend),
            write_mask: wgpu::ColorWrites::ALL,
        })],
    )
    .with_vertex_buffers(Vec::new())
    .with_layout(pt_pl, 0x1006)
    .map_key(|k| {
        k.with_primitive(no_cull)
            .with_depth_stencil(Some(DepthStencilKey::standard_depth(
                wgpu::TextureFormat::Depth32Float,
                false,
                wgpu::CompareFunction::LessEqual,
            )))
    });
    let particle_ribbon_hdr_pipeline = registry
        .get_or_compile_render(&pt_rib_bp)
        .map_err(map_err("particle_ribbon_hdr"))?;

    let (rays_pack_pipeline, rp_key) = build_compute(
        "rays_pack",
        "unified_rays_house_surface_pack",
        UNIFIED_RAYS_SURFACE_PACK_WGSL,
        "cs_pack_rays_house_surface",
        &[&layouts.rays_pack_bgl],
        0x2006,
        [8, 8, 1],
    )?;
    let (rays_sparse_pack_pipeline, rsp_key) = build_compute(
        "rays_sparse_pack",
        "unified_rays_house_sparse_pack",
        UNIFIED_RAYS_SPARSE_PACK_WGSL,
        "cs_pack_rays_house_sparse",
        &[&layouts.rays_sparse_pack_bgl],
        0x2008,
        [8, 8, 1],
    )?;
    let (hdr_combine_pipeline, hc_key) = build_compute(
        "hdr_combine",
        "unified_gpu_hdr_combine",
        UNIFIED_GPU_HDR_COMBINE_WGSL,
        "cs_unified_gpu_hdr_combine",
        &[&layouts.hdr_combine_bgl],
        0x2007,
        [8, 8, 1],
    )?;

    let tm_bp = RenderPipelineBlueprint::single_wgsl(
        "unified_hdr_tonemap_resolve",
        TONEMAP_RESOLVE_WGSL,
        "vs_fullscreen",
        Some("fs_tonemap"),
        vec![Some(ColorTargetKey::opaque(
            wgpu::TextureFormat::Rgba8Unorm,
        ))],
    )
    .with_layout(
        make_pl("unified_tonemap_pl", &[&layouts.tonemap_bgl]),
        0x1005,
    )
    .map_key(|k| k.with_primitive(no_cull));
    let tonemap_pipeline = registry
        .get_or_compile_render(&tm_bp)
        .map_err(map_err("tonemap"))?;

    *cached_keys = Some(UnifiedPipelineKeys {
        gbuffer: gb_bp.key,
        multimesh_gbuffer: mm_bp.key,
        shadow: sh_bp.key,
        cluster_bin: cb_key,
        unpack: un_key,
        direct_pbr: dp_key,
        probe_gi: pg_key,
        baked_lm: lm_key,
        particle_hdr: pt_bp.key,
        particle_ribbon_hdr: pt_rib_bp.key,
        rays_pack: rp_key,
        rays_sparse_pack: rsp_key,
        hdr_combine: hc_key,
        tonemap: tm_bp.key,
    });

    Ok(AcquiredUnifiedPipelines {
        gbuffer_pipeline,
        multimesh_gbuffer_pipeline,
        shadow_pipeline,
        cluster_bin_pipeline,
        unpack_pipeline,
        direct_pbr_pipeline,
        probe_gi_pipeline,
        baked_lm_pipeline,
        particle_hdr_pipeline,
        particle_ribbon_hdr_pipeline,
        rays_pack_pipeline,
        rays_sparse_pack_pipeline,
        hdr_combine_pipeline,
        tonemap_pipeline,
    })
}

fn create_unified_layouts(device: &wgpu::Device, queue: &wgpu::Queue) -> UnifiedGpuLayouts {
    use ComputeBinding as CB;
    let vf = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
    let vs = wgpu::ShaderStages::VERTEX;
    let fs = wgpu::ShaderStages::FRAGMENT;
    let cs = wgpu::ShaderStages::COMPUTE;
    let lit = cs | fs;
    let u_ty = wgpu::BufferBindingType::Uniform;
    let s_ro = wgpu::BufferBindingType::Storage { read_only: true };
    let bgl = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries,
        })
    };
    let tex_unfilt = |b, vis| {
        bgl_texture(
            b,
            vis,
            wgpu::TextureSampleType::Float { filterable: false },
            wgpu::TextureViewDimension::D2,
        )
    };

    let cam_bgl = bgl("unified_cam_bgl", &[bgl_buffer(0, vf, u_ty)]);
    let palette_bgl = bgl("unified_palette_bgl", &[bgl_buffer(0, vs, s_ro)]);
    let model_bgl = bgl(
        "unified_model_bgl",
        &[bgl_uniform_dynamic(
            0,
            vf,
            std::mem::size_of::<UnifiedModelUniforms>() as u64,
        )],
    );
    let multimesh_bgl = bgl(
        "unified_mm_bgl",
        &[
            bgl_uniform_dynamic(
                0,
                vf,
                std::mem::size_of::<UnifiedMultiMeshUniforms>() as u64,
            ),
            bgl_buffer(1, vs, s_ro),
            bgl_buffer(2, vs, s_ro),
        ],
    );
    let shadow_global_bgl = bgl(
        "unified_shadow_global_bgl",
        &[bgl_uniform_dynamic(
            0,
            vs,
            std::mem::size_of::<UnifiedShadowPassUniform>() as u64,
        )],
    );
    let cluster_bin_bgl = create_compute_bgl(
        device,
        "unified_cluster_bin_bgl",
        &[
            CB::Uniform,
            CB::StorageRo,
            CB::StorageRw,
            CB::StorageRw,
            CB::StorageRw,
        ],
    );
    let unpack_tex_bgl = bgl(
        "unified_unpack_tex_bgl",
        &[
            bgl_buffer(0, cs, u_ty),
            tex_unfilt(1, cs),
            tex_unfilt(2, cs),
            tex_unfilt(3, cs),
            tex_unfilt(4, cs),
            bgl_texture(
                5,
                cs,
                wgpu::TextureSampleType::Depth,
                wgpu::TextureViewDimension::D2,
            ),
            bgl_sampler(6, cs, wgpu::SamplerBindingType::NonFiltering),
        ],
    );
    let unpack_buf_bgl = create_compute_bgl(device, "unified_unpack_buf_bgl", &[CB::StorageRw; 4]);
    let direct_global_bgl = bgl(
        "unified_direct_global_bgl",
        &[
            bgl_buffer(0, lit, u_ty),
            bgl_texture(
                1,
                lit,
                wgpu::TextureSampleType::Depth,
                wgpu::TextureViewDimension::D2Array,
            ),
            bgl_sampler(2, lit, wgpu::SamplerBindingType::Comparison),
            bgl_buffer(3, lit, s_ro),
            bgl_buffer(4, lit, s_ro),
            bgl_buffer(5, lit, s_ro),
            bgl_buffer(6, lit, s_ro),
        ],
    );
    let direct_surf_bgl = create_compute_bgl(
        device,
        "unified_direct_surf_bgl",
        &[CB::StorageRo, CB::StorageRo, CB::StorageRw],
    );
    let probe_gi_bgl = bgl(
        "unified_probe_gi_bgl",
        &[
            bgl_buffer(0, cs, u_ty),
            bgl_buffer(1, cs, u_ty),
            bgl_texture(
                2,
                cs,
                wgpu::TextureSampleType::Float { filterable: true },
                wgpu::TextureViewDimension::CubeArray,
            ),
            bgl_sampler(3, cs, wgpu::SamplerBindingType::Filtering),
            bgl_buffer(4, cs, s_ro),
            bgl_buffer(5, cs, s_ro),
            bgl_buffer(6, cs, s_ro),
        ],
    );
    let probe_surf_bgl = create_compute_bgl(
        device,
        "unified_probe_surf_bgl",
        &[CB::StorageRo, CB::StorageRo, CB::StorageRw, CB::StorageRw],
    );
    let baked_lm_bgl = create_compute_bgl(
        device,
        "unified_baked_lm_bgl",
        &[
            CB::Uniform,
            CB::StorageRo,
            CB::StorageRo,
            CB::StorageRo,
            CB::StorageRo,
            CB::StorageRo,
            CB::StorageRw,
        ],
    );
    let particle_bgl = bgl(
        "unified_particle_bgl",
        &[
            bgl_buffer(0, vs, u_ty),
            bgl_buffer(1, vs, s_ro),
            bgl_buffer(2, vs, s_ro),
            bgl_buffer(3, vs, s_ro),
            bgl_buffer(4, vs, s_ro),
        ],
    );
    let rays_pack_bgl = create_compute_bgl(
        device,
        "unified_rays_pack_bgl",
        &[
            CB::Uniform,
            CB::StorageRo,
            CB::StorageRo,
            CB::StorageRo,
            CB::StorageRw,
        ],
    );
    let rays_sparse_pack_bgl = create_compute_bgl(
        device,
        "unified_rays_sparse_pack_bgl",
        &[
            CB::Uniform,
            CB::Uniform,
            CB::StorageRo,
            CB::StorageRo,
            CB::StorageRo,
            CB::StorageRo,
            CB::StorageRo,
            CB::StorageRo,
            CB::StorageRw,
            CB::StorageRw,
        ],
    );
    let hdr_combine_bgl = bgl(
        "unified_hdr_combine_bgl",
        &[
            bgl_buffer(0, cs, u_ty),
            bgl_buffer(1, cs, s_ro),
            bgl_buffer(2, cs, s_ro),
            bgl_buffer(3, cs, s_ro),
            bgl_buffer(4, cs, wgpu::BufferBindingType::Storage { read_only: false }),
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: cs,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            },
        ],
    );
    let tonemap_bgl = bgl(
        "unified_tonemap_bgl",
        &[bgl_buffer(0, fs, u_ty), tex_unfilt(1, fs)],
    );

    let make_sampler = |label, addr, mip, cmp| {
        device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some(label),
            address_mode_u: addr,
            address_mode_v: addr,
            address_mode_w: addr,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: mip,
            compare: cmp,
            ..Default::default()
        })
    };
    let shadow_sampler = make_sampler(
        "unified_shadow_cmp_sampler",
        wgpu::AddressMode::ClampToEdge,
        wgpu::MipmapFilterMode::Nearest,
        Some(wgpu::CompareFunction::LessEqual),
    );
    let depth_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("unified_depth_nearest_sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        compare: None,
        ..Default::default()
    });
    let pmrem_sampler = make_sampler(
        "unified_pmrem_sampler",
        wgpu::AddressMode::ClampToEdge,
        wgpu::MipmapFilterMode::Linear,
        None,
    );
    let default_sampler = make_sampler(
        "unified_default_sampler",
        wgpu::AddressMode::Repeat,
        wgpu::MipmapFilterMode::Linear,
        None,
    );

    let make_white_2d_layers = |label, layers, dim| {
        let tex = create_texture_2d(
            device,
            label,
            1,
            1,
            layers,
            1,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        for z in 0..layers {
            write_texture_2d(queue, &tex, 0, z, 1, 1, 4, &[255, 255, 255, 255]);
        }
        let view = tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(dim),
            ..Default::default()
        });
        (tex, view)
    };
    let (_def_tex_2d, def_view_2d) =
        make_white_2d_layers("gdshader_def_2d", 1, wgpu::TextureViewDimension::D2);
    let (_def_tex_cube, def_view_cube) =
        make_white_2d_layers("gdshader_def_cube", 6, wgpu::TextureViewDimension::Cube);
    let (_def_tex_2d_array, def_view_2d_array) = make_white_2d_layers(
        "gdshader_def_2d_array",
        2,
        wgpu::TextureViewDimension::D2Array,
    );
    let _def_tex_3d = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gdshader_def_3d"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    write_texture_2d(queue, &_def_tex_3d, 0, 0, 1, 1, 4, &[255, 255, 255, 255]);
    let def_view_3d = _def_tex_3d.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D3),
        ..Default::default()
    });

    UnifiedGpuLayouts {
        cam_bgl,
        palette_bgl,
        model_bgl,
        imported_material: ImportedMaterialLayout::new(device, queue),
        multimesh_bgl,
        shadow_global_bgl,
        cluster_bin_bgl,
        unpack_tex_bgl,
        unpack_buf_bgl,
        direct_global_bgl,
        direct_surf_bgl,
        probe_gi_bgl,
        probe_surf_bgl,
        baked_lm_bgl,
        particle_bgl,
        rays_pack_bgl,
        rays_sparse_pack_bgl,
        hdr_combine_bgl,
        tonemap_bgl,
        shadow_sampler,
        depth_sampler,
        pmrem_sampler,
        default_sampler,
        _def_tex_2d,
        def_view_2d,
        _def_tex_cube,
        def_view_cube,
        _def_tex_2d_array,
        def_view_2d_array,
        _def_tex_3d,
        def_view_3d,
    }
}

fn bgl_tex_entry(binding: u32, dim: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    bgl_texture(
        binding,
        wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
        wgpu::TextureSampleType::Float { filterable: true },
        dim,
    )
}

fn bgl_sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    bgl_sampler(
        binding,
        wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
        wgpu::SamplerBindingType::Filtering,
    )
}

fn hash_gdshader_layout(
    compiled: &CompiledShader,
    ubo_size: u64,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> u64 {
    let mut h = FNV1A_64_OFFSET;
    fnv1a_mix_u64(&mut h, compiled.shader_type as u64);
    fnv1a_mix_u64(&mut h, ubo_size);
    fnv1a_mix_u64(&mut h, entries.len() as u64);
    for e in entries {
        fnv1a_mix_u64(&mut h, u64::from(e.binding));
        fnv1a_mix_u64(&mut h, u64::from(e.visibility.bits()));
        let kind = match e.ty {
            wgpu::BindingType::Buffer { .. } => 1,
            wgpu::BindingType::Sampler(_) => 2,
            wgpu::BindingType::Texture { view_dimension, .. } => 10 + view_dimension as u64,
            _ => 99,
        };
        fnv1a_mix_u64(&mut h, kind);
    }
    h
}

fn write_uniform_value(dst: &mut [u8], val: GdShaderUniformValue) {
    let src: &[u8] = match val {
        GdShaderUniformValue::Float(ref v) => bytemuck::bytes_of(v),
        GdShaderUniformValue::Int(ref v) => bytemuck::bytes_of(v),
        GdShaderUniformValue::Uint(ref v) => bytemuck::bytes_of(v),
        GdShaderUniformValue::Bool(b) => {
            let u = u32::from(b);
            let n = dst.len().min(4);
            dst[..n].copy_from_slice(&u.to_le_bytes()[..n]);
            return;
        }
        GdShaderUniformValue::Vec2(ref v) => bytemuck::bytes_of(v),
        GdShaderUniformValue::Vec3(ref v) => bytemuck::bytes_of(v),
        GdShaderUniformValue::Vec4(ref v) => bytemuck::bytes_of(v),
        GdShaderUniformValue::Mat4(ref m) => bytemuck::bytes_of(m),
    };
    let n = dst.len().min(src.len());
    dst[..n].copy_from_slice(&src[..n]);
}

fn parse_simple_gdshader_default(ty: &UniformType, src: &str) -> Option<GdShaderUniformValue> {
    let s = src.trim();
    match ty {
        UniformType::Float => s.parse::<f32>().ok().map(GdShaderUniformValue::Float),
        UniformType::Int => s.parse::<i32>().ok().map(GdShaderUniformValue::Int),
        UniformType::Uint => s
            .trim_end_matches('u')
            .parse::<u32>()
            .ok()
            .map(GdShaderUniformValue::Uint),
        UniformType::Bool => match s {
            "true" => Some(GdShaderUniformValue::Bool(true)),
            "false" => Some(GdShaderUniformValue::Bool(false)),
            _ => None,
        },
        UniformType::Vec2 | UniformType::Vec3 | UniformType::Vec4 => {
            let inner = s.split_once('(')?.1.strip_suffix(')')?;
            let nums: Vec<f32> = inner
                .split(',')
                .filter_map(|p| p.trim().parse::<f32>().ok())
                .collect();
            if nums.is_empty() {
                return None;
            }
            let get = |i: usize, fb: f32| *nums.get(i).unwrap_or(&fb);
            match ty {
                UniformType::Vec2 => Some(GdShaderUniformValue::Vec2([nums[0], get(1, nums[0])])),
                UniformType::Vec3 => Some(GdShaderUniformValue::Vec3([
                    nums[0],
                    get(1, nums[0]),
                    get(2, nums[0]),
                ])),
                UniformType::Vec4 => Some(GdShaderUniformValue::Vec4([
                    nums[0],
                    get(1, nums[0]),
                    get(2, nums[0]),
                    get(3, 1.0),
                ])),
                _ => None,
            }
        }
        _ => None,
    }
}

fn copy_tex_to_buf(
    encoder: &mut wgpu::CommandEncoder,
    texture: &wgpu::Texture,
    buffer: &wgpu::Buffer,
    padded_bpr: u32,
    w: u32,
    h: u32,
) {
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
}

fn clear_hdr_attachment(
    view: &wgpu::TextureView,
    rgba: [f64; 4],
) -> wgpu::RenderPassColorAttachment<'_> {
    wgpu::RenderPassColorAttachment {
        view,
        resolve_target: None,
        depth_slice: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color {
                r: rgba[0],
                g: rgba[1],
                b: rgba[2],
                a: rgba[3],
            }),
            store: wgpu::StoreOp::Store,
        },
    }
}

fn compute_world_aabb(item: &HardwareDrawItem3D) -> (Vec3, Vec3) {
    if item.vertices.is_empty() {
        let p = item.model_matrix.transform_point3(Vec3::ZERO);
        return (p - Vec3::splat(0.1), p + Vec3::splat(0.1));
    }
    let (mut bmin, mut bmax) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for v in &item.vertices {
        let wp = item
            .model_matrix
            .transform_point3(Vec3::from_array(v.position));
        bmin = bmin.min(wp);
        bmax = bmax.max(wp);
    }
    (bmin, bmax)
}

fn clustered_to_fog_light(l: &ClusteredLight3D) -> FogLightDesc {
    match l.light_type {
        HardwareLightType::Directional => {
            FogLightDesc::directional(Vec3::from_array(l.direction), l.color, l.energy)
        }
        HardwareLightType::Point => {
            FogLightDesc::point(Vec3::from_array(l.position), l.range, l.color, l.energy)
        }
        HardwareLightType::Spot => FogLightDesc::spot(
            Vec3::from_array(l.position),
            Vec3::from_array(l.direction),
            l.range,
            l.inner_cone_angle_rad,
            l.outer_cone_angle_rad,
            l.color,
            l.energy,
        ),
    }
}

#[inline]
fn linearize_depth_ndc(z_ndc: f32, near: f32, far: f32) -> f32 {
    if z_ndc >= 0.99999 {
        far
    } else {
        linearize_depth_core(z_ndc, near, far)
    }
}

fn render_unified_software_fallback(
    input: &UnifiedRenderFrameInput,
    active_cam: &PerspectiveCamera3D,
    frustum: &Frustum,
    visible_item_indices: &[usize],
    occlusion_stats: Option<OcclusionCullStats>,
    frame_t0: Instant,
) -> UnifiedRenderFrameOutput {
    let w = input.width.max(1);
    let h = input.height.max(1);
    let pixel_count = (w as usize) * (h as usize);
    let c = input.config.scene.clear_color;
    let hdr_rgba32f: Vec<f32> = (0..pixel_count)
        .flat_map(|_| [c[0], c[1], c[2], c[3]])
        .collect();
    let srgb = apply_exposure_and_tonemap_cpu([c[0], c[1], c[2]], &input.config.scene.hdr);
    let px8 = [
        (srgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (srgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (srgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        255,
    ];
    let mut rgba8 = Vec::with_capacity(pixel_count * 4);
    for _ in 0..pixel_count {
        rgba8.extend_from_slice(&px8);
    }
    let multimesh_results: Vec<MultiMeshCullResult> = input
        .multimeshes
        .iter()
        .map(|m| {
            let u = MultiMeshCullUniforms::from_frustum_and_multimesh(
                frustum,
                active_cam.position,
                &m.multimesh,
            );
            let t = u.indirect_templates(&m.multimesh);
            cull_multimesh_cpu(m.multimesh.instances(), &u, &t)
        })
        .collect();

    UnifiedRenderFrameOutput {
        width: w,
        height: h,
        rgba8,
        hdr_rgba32f,
        depth_ndc: vec![1.0; pixel_count],
        telemetry: WgpuFrameTelemetry {
            adapter_name: "Unified Software Fallback".into(),
            backend: "SoftwareFallback".into(),
            draw_calls: visible_item_indices.len() as u32,
            triangles: visible_item_indices
                .iter()
                .map(|&i| (input.draw_items[i].indices.len() / 3) as u32)
                .sum(),
            shadow_casters: input.draw_items.iter().filter(|i| i.cast_shadows).count() as u32,
            skin_palettes: input.bone_palettes.len() as u32,
        },
        active_lights: input.lights.len() as u32,
        csm_cascade_count: CSM_CASCADE_COUNT as u32,
        spot_shadow_casters: 0,
        omni_shadow_casters: 0,
        occlusion_stats,
        multimesh_results,
        decals_output: None,
        ssgi_output: None,
        hiz_mip_count: 0,
        sss_output: None,
        fog_output: None,
        taa_output: None,
        particles_output: None,
        lightmap_gi_applied: false,
        gdshader_draws_executed: 0,
        pipeline_cache_stats: PipelineCacheStats::default(),
        rt_shadow_pass_ms: 0.0,
        rt_gi_pass_ms: 0.0,
        denoiser_ms: 0.0,
        rt_backend_used: None,
        rt_vram_bytes: 0,
        total_frame_ms: frame_t0.elapsed().as_secs_f64() * 1000.0,
        used_hardware_gpu: false,
    }
}

// ============================================================================
// 6. Comprehensive Live Apple Silicon Metal wgpu End-to-End Integration Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gi_probes::{GiEnvironment, PmremCubemap};
    use crate::gpu_particles_advanced::{
        AdvancedGpuParticle, GPUParticlesAttractorSphere3D, ParticleAttractor3D,
    };
    use crate::lightmapper_bake::{
        LightmapBakeConfig, LightmapBakeInput, LightmapLight, LightmapTriangle, bake_lightmap_gpu,
    };
    use crate::multimesh_indirect::{AffineTransform3x4, MultiMeshLodDesc};
    use crate::occlusion_cull::{BoxOccluder3D, Occluder3D};
    use crate::subsurface_taa::SssProfilePreset;

    fn minimal_dark_config() -> UnifiedPipelineConfig {
        let mut cfg = UnifiedPipelineConfig::default();
        cfg.scene.gi = GiEnvironment::minimal_ambient([0.0, 0.0, 0.0], 0.0);
        cfg.scene.gi.sky_pmrem = PmremCubemap::from_box_room([[0.0; 3]; 6], 16, 5);
        cfg.scene.clear_color = [0.0, 0.0, 0.0, 1.0];
        cfg.scene.shadow.layer_resolution = 512;
        cfg.enable_ssgi = false;
        cfg.enable_ssr = false;
        cfg.enable_sss = false;
        cfg.enable_volumetric_fog = false;
        cfg.enable_decals = false;
        cfg.enable_taa = false;
        cfg
    }

    #[test]
    fn unified_imported_pbr_changes_pixels_with_fixed_source_mesh() {
        let device = WgpuRenderDevice::new_or_fallback();
        if !device.is_hardware_accelerated() {
            return;
        }
        let camera = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 3.0), 45.0, 1.0);
        let mut input = UnifiedRenderFrameInput::new(64, 64, camera);
        input.config = minimal_dark_config();
        input.lights.push(ClusteredLight3D::directional(
            [-0.6, -0.15, -1.0],
            [1.0; 3],
            3.0,
            false,
        ));
        input.draw_items.push(HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::IDENTITY,
            [1.0; 4],
            0.85,
            0.0,
        ));
        let original = input.draw_items.clone();
        let mut renderer = UnifiedSceneRenderer::new(Some(&device));
        let plain = renderer.render_frame(Some(&device), &input).unwrap();
        let colored = || {
            ImportedImage::new(
                2,
                2,
                vec![
                    210, 150, 110, 255, 105, 65, 70, 255, 205, 170, 150, 255, 115, 77, 90, 255,
                ],
            )
        };
        input.imported_pbr_textures = vec![Some(Arc::new(ImportedPbrTextures {
            albedo: colored(),
            ..Default::default()
        }))];
        let albedo = renderer.render_frame(Some(&device), &input).unwrap();
        input.imported_pbr_textures = vec![Some(Arc::new(ImportedPbrTextures {
            albedo: colored(),
            normal: ImportedImage::new(1, 1, vec![195, 128, 235, 255]),
            roughness: ImportedImage::new(1, 1, vec![255, 75, 255, 255]),
            ..Default::default()
        }))];
        let shaded = renderer.render_frame(Some(&device), &input).unwrap();
        let altered_pixels = |a: &[u8], b: &[u8]| {
            a.chunks_exact(4)
                .zip(b.chunks_exact(4))
                .filter(|(left, right)| left[..3] != right[..3])
                .count()
        };
        assert!(plain.used_hardware_gpu && albedo.used_hardware_gpu && shaded.used_hardware_gpu);
        assert!(altered_pixels(&plain.rgba8, &albedo.rgba8) > 100);
        assert!(altered_pixels(&albedo.rgba8, &shaded.rgba8) > 100);
        assert_eq!(input.draw_items, original);
    }

    #[test]
    fn unified_imported_packed_roughness_and_metalness_are_independently_sampled() {
        let mut renderer = WgpuRenderDevice::new_or_fallback();
        if !renderer.is_hardware_accelerated() {
            return;
        }
        let camera = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 3.0), 45.0, 1.0);
        let mut input = UnifiedRenderFrameInput::new(64, 64, camera);
        input.config = minimal_dark_config();
        input.draw_items.push(HardwareDrawItem3D {
            vertices: [
                ([-0.8, -0.8, 0.0], [0.0, 0.0]),
                ([0.8, -0.8, 0.0], [1.0, 0.0]),
                ([0.8, 0.8, 0.0], [1.0, 1.0]),
                ([-0.8, 0.8, 0.0], [0.0, 1.0]),
            ]
            .into_iter()
            .map(|(position, uv)| HardwareVertex3D {
                position,
                uv,
                normal: [0.0, 0.0, 1.0],
                ..Default::default()
            })
            .collect(),
            indices: vec![0, 1, 2, 0, 2, 3],
            model_matrix: Mat4::IDENTITY,
            albedo_color: [0.63, 0.32, 0.16, 0.72],
            roughness: 0.87,
            metallic: 0.82,
            emission: [0.0; 3],
            skin_palette_index: None,
            cast_shadows: false,
        });
        input.lights.push(ClusteredLight3D::directional(
            [-0.4, 0.0, -1.0],
            [1.0; 3],
            4.0,
            false,
        ));
        let mesh = input.draw_items.clone();
        let surface = |green: [u8; 2], blue: [u8; 2], packed: bool| {
            let rgba = (0..8)
                .flat_map(|x| [128, green[x / 4], blue[x / 4], 255])
                .collect();
            let image = ImportedImage::new(8, 1, rgba).unwrap();
            if packed {
                image.with_packed_metallic_roughness()
            } else {
                image
            }
        };
        let pixel = |frame: &UnifiedRenderFrameOutput, x: usize| {
            let start = (32 * 64 + x) * 4;
            <[f32; 4]>::try_from(&frame.hdr_rgba32f[start..start + 4]).unwrap()
        };
        for blend in [false, true] {
            let mut frame = |roughness| {
                let maps = ImportedPbrTextures {
                    roughness,
                    ..Default::default()
                };
                let maps = if blend {
                    maps.with_alpha_blend(false)
                } else {
                    maps
                };
                input.imported_pbr_textures = vec![Some(Arc::new(maps))];
                let frame = renderer.render_scene_unified_hdr(&input).unwrap();
                assert!(frame.used_hardware_gpu);
                frame
            };
            let source = frame(Some(surface([85, 192], [29, 218], true)));
            let changed_green = frame(Some(surface([202, 192], [29, 218], true)));
            let changed_blue = frame(Some(surface([85, 192], [236, 218], true)));
            let legacy = frame(Some(surface([85, 192], [29, 218], false)));
            let full_metal_factor = frame(Some(surface([85, 192], [255, 255], true)));
            let white = frame(Some(surface([255, 255], [255, 255], true)));
            let no_map = frame(None);

            assert_ne!(
                pixel(&source, 20),
                pixel(&changed_green, 20),
                "G affects roughness"
            );
            assert_ne!(
                pixel(&source, 20),
                pixel(&changed_blue, 20),
                "B affects metalness"
            );
            assert_eq!(pixel(&source, 44), pixel(&changed_green, 44));
            assert_eq!(pixel(&source, 44), pixel(&changed_blue, 44));
            assert_eq!(legacy.hdr_rgba32f, full_metal_factor.hdr_rgba32f);
            assert_eq!(white.hdr_rgba32f, no_map.hdr_rgba32f);
            assert_eq!(source.depth_ndc, changed_green.depth_ndc);
            assert_eq!(source.depth_ndc, changed_blue.depth_ndc);
        }
        assert_eq!(input.draw_items, mesh);
    }

    #[test]
    fn unified_source_alpha_blends_in_depth_order_in_capture_and_resident_frames() {
        let mut renderer = WgpuRenderDevice::new_or_fallback();
        if !renderer.is_hardware_accelerated() {
            return;
        }
        let camera = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 3.0), 45.0, 1.0);
        let mut input = UnifiedRenderFrameInput::new(64, 64, camera);
        input.config = minimal_dark_config();
        let overlay = |distance, rgb| HardwareDrawItem3D {
            vertices: [
                [-0.5, -0.5, 0.0],
                [0.5, -0.5, 0.0],
                [0.5, 0.5, 0.0],
                [-0.5, 0.5, 0.0],
            ]
            .into_iter()
            .map(|position| HardwareVertex3D {
                position,
                normal: [0.0, 0.0, 1.0],
                ..Default::default()
            })
            .collect(),
            indices: vec![0, 1, 2, 0, 2, 3],
            model_matrix: Mat4::from_translation(Vec3::new(0.0, 0.0, distance)),
            albedo_color: [0.0, 0.0, 0.0, 0.5],
            roughness: 1.0,
            metallic: 0.0,
            emission: rgb,
            skin_palette_index: None,
            cast_shadows: true,
        };
        let solid =
            HardwareDrawItem3D::new_cube(1.7, Mat4::IDENTITY, [0.1, 0.2, 0.3, 1.0], 0.8, 0.0);
        input.draw_items.push(solid);
        input.lights.push(ClusteredLight3D::directional(
            [0.0, 0.0, -1.0],
            [1.0; 3],
            4.0,
            false,
        ));
        let opaque = renderer.render_scene_unified_hdr(&input).unwrap();
        let alpha = Arc::new(ImportedPbrTextures::default().with_alpha_blend(false));
        input.draw_items.push(overlay(0.0, [1.0, 0.0, 0.0]));
        input.imported_pbr_textures = vec![None, Some(alpha.clone())];
        let hidden = renderer.render_scene_unified_hdr(&input).unwrap();
        assert_eq!(
            hidden.rgba8, opaque.rgba8,
            "the opaque surface covers the deeper card"
        );
        assert_eq!(hidden.depth_ndc, opaque.depth_ndc);

        input.lights.clear();
        input.draw_items = vec![overlay(0.4, [0.0, 0.0, 1.0]), overlay(0.2, [1.0, 0.0, 0.0])];
        input.imported_pbr_textures = vec![Some(alpha.clone()), Some(alpha)];
        let captured = renderer.render_scene_unified_hdr(&input).unwrap();
        let center = (32 * 64 + 32) * 4;
        assert_eq!(
            &captured.hdr_rgba32f[center..center + 4],
            &[0.25, 0.0, 0.5, 1.0]
        );
        assert_eq!(
            captured.depth_ndc[32 * 64 + 32],
            1.0,
            "BLEND does not write opaque depth"
        );
        input.draw_items.reverse();
        let reordered = renderer.render_scene_unified_hdr(&input).unwrap();
        assert_eq!(reordered.rgba8, captured.rgba8);

        let (device, queue) = (
            renderer.device().unwrap().clone(),
            renderer.queue().unwrap().clone(),
        );
        let mut viewport = ZeroCopyViewportBridge::new();
        viewport.ensure_target(&device, 64, 64);
        let gpu = renderer
            .render_scene_unified_zero_copy(&input, &mut viewport)
            .unwrap();
        assert!(gpu.rgba8.is_empty() && gpu.hdr_rgba32f.is_empty());
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("transparent_viewport_test"),
            size: 64 * 64 * 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        copy_tex_to_buf(
            &mut encoder,
            viewport.texture().unwrap(),
            &buffer,
            64 * 4,
            64,
            64,
        );
        queue.submit(Some(encoder.finish()));
        map_and_wait_read_buffers(&device, &[&buffer]).unwrap();
        let mut resident = Vec::new();
        copy_mapped_bytes_into(&buffer, 64 * 64 * 4, &mut resident).unwrap();
        assert_eq!(
            &resident[center..center + 4],
            &captured.rgba8[center..center + 4]
        );
    }

    #[test]
    fn unified_source_alpha_anisotropy_uses_linear_direction_and_strength() {
        let mut renderer = WgpuRenderDevice::new_or_fallback();
        if !renderer.is_hardware_accelerated() {
            return;
        }
        let camera = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 3.0), 45.0, 1.0);
        let mut input = UnifiedRenderFrameInput::new(64, 64, camera);
        input.config = minimal_dark_config();
        input.draw_items.push(HardwareDrawItem3D {
            vertices: [
                ([-0.6, -0.6, 0.0], [0.0, 0.0]),
                ([0.6, -0.6, 0.0], [1.0, 0.0]),
                ([0.6, 0.6, 0.0], [1.0, 1.0]),
                ([-0.6, 0.6, 0.0], [0.0, 1.0]),
            ]
            .into_iter()
            .map(|(position, uv)| HardwareVertex3D {
                position,
                uv,
                normal: [0.0, 0.0, 1.0],
                ..Default::default()
            })
            .collect(),
            indices: vec![0, 1, 2, 0, 2, 3],
            model_matrix: Mat4::IDENTITY,
            albedo_color: [0.5, 0.5, 0.5, 0.7],
            roughness: 0.35,
            metallic: 1.0,
            emission: [0.0; 3],
            skin_palette_index: None,
            cast_shadows: false,
        });
        input.lights.push(ClusteredLight3D::directional(
            [-0.65, 0.0, -0.8],
            [1.0; 3],
            4.0,
            false,
        ));
        let base = || ImportedPbrTextures::default().with_alpha_blend(false);
        let direction =
            |rg: [u8; 2], strength| ImportedImage::new(1, 1, vec![rg[0], rg[1], strength, 255]);
        let frame =
            |renderer: &mut WgpuRenderDevice, input: &mut UnifiedRenderFrameInput, material| {
                input.imported_pbr_textures = vec![Some(Arc::new(material))];
                renderer.render_scene_unified_hdr(input).unwrap()
            };
        let isotropic = frame(&mut renderer, &mut input, base());
        let zero = frame(
            &mut renderer,
            &mut input,
            base().with_blended_anisotropy(0.8, 0.0, direction([255, 128], 0)),
        );
        assert_eq!(isotropic.hdr_rgba32f, zero.hdr_rgba32f);
        let u = frame(
            &mut renderer,
            &mut input,
            base().with_blended_anisotropy(0.8, 0.0, direction([255, 128], 255)),
        );
        let v = frame(
            &mut renderer,
            &mut input,
            base().with_blended_anisotropy(0.8, 0.0, direction([128, 255], 255)),
        );
        let rotated = frame(
            &mut renderer,
            &mut input,
            base().with_blended_anisotropy(
                0.8,
                std::f32::consts::FRAC_PI_2,
                direction([255, 128], 255),
            ),
        );
        let center = (32 * 64 + 32) * 4;
        assert!(u.hdr_rgba32f[center] > v.hdr_rgba32f[center] * 3.0);
        assert!((v.hdr_rgba32f[center] - rotated.hdr_rgba32f[center]).abs() < 0.001);
        assert_eq!(isotropic.depth_ndc, u.depth_ndc);
        assert_eq!(isotropic.rgba8[..4], u.rgba8[..4]);
    }

    #[test]
    fn unified_baked_receivers_reject_invalid_uv2_before_rendering() {
        let camera = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 6.0), 45.0, 1.0);
        let mut input = UnifiedRenderFrameInput::new(32, 32, camera);
        input.draw_items.push(HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::IDENTITY,
            [1.0; 4],
            1.0,
            0.0,
        ));
        let mut renderer = UnifiedSceneRenderer::new(None);
        for uv2 in [
            Vec::new(),
            vec![[f32::NAN, 0.0]; input.draw_items[0].vertices.len()],
        ] {
            input.baked_lighting_receivers = vec![UnifiedBakedLightingReceiver::Uv2Atlas(uv2)];
            let error = renderer.render_frame(None, &input).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("one normalized UV2 coordinate per vertex")
            );
        }
    }

    #[test]
    fn unified_baked_receivers_route_atlas_and_probe_in_one_raster_frame() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        if !device.is_hardware_accelerated() {
            eprintln!("mixed baked receiver frame requires a hardware wgpu adapter");
            return;
        }
        const WIDTH: u32 = 120;
        const HEIGHT: u32 = 64;
        let mut camera =
            PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 6.0), 45.0, WIDTH as f32 / HEIGHT as f32);
        camera.look_at(Vec3::ZERO, Vec3::Y);
        let centers = [-2.25, -0.75, 0.75, 2.25].map(|x| Vec3::new(x, 0.0, 0.0));
        let mut input = UnifiedRenderFrameInput::new(WIDTH, HEIGHT, camera);
        input.config = minimal_dark_config();
        for center in centers {
            let mut draw = HardwareDrawItem3D::new_cube(
                0.95,
                Mat4::from_translation(center),
                [1.0; 4],
                1.0,
                0.0,
            );
            // Every material UV points into a valid red texel. Only authored UV2 can select green.
            for vertex in &mut draw.vertices {
                vertex.uv = [0.125, 0.5];
            }
            input.draw_items.push(draw);
        }
        input.baked_lighting_receivers = vec![
            UnifiedBakedLightingReceiver::Uv2Atlas(vec![
                [0.375, 0.5];
                input.draw_items[0].vertices.len()
            ]),
            UnifiedBakedLightingReceiver::ProbesOnly,
            UnifiedBakedLightingReceiver::Uv2Atlas(vec![
                [0.625, 0.5];
                input.draw_items[2].vertices.len()
            ]),
        ];
        let mut probes =
            TetrahedralProbeVolume::new(Vec3::splat(-4.0), Vec3::splat(4.0), [2, 2, 2], 0.0);
        for probe in &mut probes.probes {
            probe.sh[0][2] = 1.0 / 0.282_094_8;
        }
        input.lightmap_bake = Some(LightmapBakeOutput {
            width: 4,
            height: 1,
            texels: Vec::new(),
            // The third texel has unusable coverage even though its coefficient is nonzero.
            sh0_irradiance: vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.25, 0.0, 1.0],
                [3.0, 0.0, 0.0, 0.0],
                [0.0; 4],
            ],
            sh1_x: Vec::new(),
            sh1_y: Vec::new(),
            sh1_z: Vec::new(),
            probe_volume: Some(probes),
            covered_texels: 2,
            dispatch_ms: 0.0,
            used_hardware_gpu: false,
        });

        let output = device
            .render_scene_unified_hdr(&input)
            .expect("mixed receiver raster frame");
        assert!(output.used_hardware_gpu && output.lightmap_gi_applied);
        let view_projection = camera.projection_matrix() * camera.view_matrix();
        let observed = centers.map(|center| {
            let clip = view_projection * center.extend(1.0);
            let x = ((clip.x / clip.w * 0.5 + 0.5) * WIDTH as f32) as u32;
            let y = HEIGHT / 2;
            assert!(output.depth_ndc[(y * WIDTH + x) as usize] < 0.99999);
            avg_hdr_region(&output, x - 2, y - 2, x + 2, y + 2)
        });
        let expected = [
            [0.0, 1.25, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
        ];
        println!(
            "Mixed baked receivers on {} ({}), UV2 atlas/probe/missing chart/additive = {observed:?}",
            output.telemetry.adapter_name, output.telemetry.backend
        );
        for (actual, expected) in observed.into_iter().zip(expected) {
            assert!(
                actual
                    .into_iter()
                    .zip(expected)
                    .all(|(a, b)| (a - b).abs() < 0.03),
                "baked receiver output {actual:?} expected {expected:?}"
            );
        }
    }

    #[test]
    fn causal_matsynth_gaussian_resolves_unified_scene_depth() {
        use crate::rays_house::causal_matsynth::{CausalMatsynthScene, MatsynthCausalTile};
        use foreplay_core::causal_field::{
            ClusterProjectionDelta, ResponseCardId, WorldFieldCell32,
        };

        let mut render = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = render.device().cloned().zip(render.queue().cloned()) else {
            eprintln!("shared Gaussian depth requires wgpu");
            return;
        };
        if device.limits().max_storage_buffers_per_shader_stage < 8 {
            eprintln!("shared Gaussian depth requires eight compute storage bindings");
            return;
        }
        let mut camera = PerspectiveCamera3D::new(Vec3::new(0.0, 1.5, 0.35), 43.0, 1.0);
        camera.look_at(Vec3::ZERO, Vec3::Y);
        camera.far = 16.0;
        let mut input = UnifiedRenderFrameInput::new(64, 64, camera);
        input.config = minimal_dark_config();
        input.config.rays.enable_rt_shadows = true;
        input.config.rays.backend = RayBackendKind::ComputeCwbvh8;
        input.draw_items = vec![
            HardwareDrawItem3D::new_cube(
                1.0,
                Mat4::from_translation(Vec3::new(0.0, -0.1, 0.0))
                    * Mat4::from_scale(Vec3::new(1.4, 0.2, 1.4)),
                [0.8, 0.8, 0.8, 1.0],
                0.55,
                0.0,
            ),
            HardwareDrawItem3D::new_cube(
                1.0,
                Mat4::from_translation(Vec3::new(0.0, 0.15, 0.0))
                    * Mat4::from_scale(Vec3::new(0.25, 0.1, 0.22)),
                [0.25, 0.3, 0.55, 1.0],
                0.55,
                0.0,
            ),
        ];
        let material = ResponseCardId::Granite;
        let tile = MatsynthCausalTile::procedural_holoprism_ridges(
            Vec3::ZERO,
            1.0,
            0,
            material.as_u16(),
            0,
            0.025,
        )
        .with_world_center(Vec3::ZERO);
        let mut scene = CausalMatsynthScene::new(
            vec![tile],
            vec![WorldFieldCell32::with_card(material, 18.0)],
            vec![ClusterProjectionDelta::identity()],
        );
        scene.enable_radiative_feedback = false;
        render
            .unified_renderer_mut()
            .ray_pipeline_mut()
            .set_causal_matsynth_scene(scene.clone());
        let baseline = render.render_scene_unified_hdr(&input).unwrap();
        assert!(
            render
                .unified_renderer_mut()
                .ray_pipeline_mut()
                .set_causal_matsynth_gaussian_scene(scene, 0, 20)
        );
        let gaussian = render.render_scene_unified_hdr(&input).unwrap();
        let renderer = render.unified_renderer_mut();
        let hits = renderer
            .ray_pipeline_mut()
            .readback_causal_gaussian_depths(&device, &queue)
            .unwrap();

        let center = 32 * 64 + 32;
        assert_eq!(hits[center][3], 0.0, "the foreground block owns this pixel");
        let changed = hits
            .iter()
            .zip(baseline.depth_ndc.iter().zip(&gaussian.depth_ndc))
            .filter(|&(hit, (before, after))| {
                if hit[3] == 0.0 {
                    assert_eq!(before, after);
                }
                before != after
            })
            .count();
        assert!(changed > 100);
        assert_eq!(
            sample_gaussian_depth_texture(
                &device,
                &queue,
                &renderer.gpu_cache().depth_texture().unwrap().view,
            ),
            gaussian.depth_ndc
        );
        let mut viewport = ZeroCopyViewportBridge::new();
        viewport.ensure_target(&device, 64, 64);
        let live = render
            .render_scene_unified_zero_copy(&input, &mut viewport)
            .unwrap();
        assert!(live.depth_ndc.is_empty() && live.hdr_rgba32f.is_empty());
        let resident = render.unified_renderer_mut().resident_handles().unwrap();
        assert_eq!(
            sample_gaussian_depth_texture(&device, &queue, &resident.depth_tex.view),
            gaussian.depth_ndc
        );
        input.config.rays.enable_foreplay_sr = true;
        input.config.rays.trace_resolution_scale = 0.5;
        let reduced = render.render_scene_unified_hdr(&input).unwrap();
        assert_eq!(reduced.depth_ndc, baseline.depth_ndc);
        render
            .unified_renderer_mut()
            .ray_pipeline_mut()
            .clear_causal_matsynth_scene();
        input.config.rays.enable_foreplay_sr = false;
        let cleared = render.render_scene_unified_hdr(&input).unwrap();
        assert_eq!(cleared.depth_ndc, baseline.depth_ndc);
        println!(
            "{changed} shared Gaussian depth pixels on {}",
            render.adapter_summary()
        );
    }

    fn sample_gaussian_depth_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        depth_texture: &wgpu::TextureView,
    ) -> Vec<f32> {
        use crate::gpu_scratch::create_compute_pipelines;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gaussian_depth_texture_test"),
            entries: &[
                bgl_texture(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::TextureSampleType::Depth,
                    wgpu::TextureViewDimension::D2,
                ),
                bgl_buffer(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: false },
                ),
            ],
        });
        let mut pool = GpuBufferPool::default();
        let bytes = (64 * 64 * std::mem::size_of::<f32>()) as u64;
        pool.ensure_storage(
            device,
            "depth_test_stor",
            bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        pool.ensure_readback(device, "depth_test_readback", bytes);
        let storage = pool.buffer("depth_test_stor");
        let readback = pool.buffer("depth_test_readback");
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gaussian_depth_texture_test"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(depth_texture),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: storage.as_entire_binding(),
                },
            ],
        });
        let pipeline = create_compute_pipelines(
            device,
            "gaussian_depth_texture_test",
            r#"
@group(0) @binding(0) var scene_depth: texture_depth_2d;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(8, 8)
fn sample_depth(@builtin(global_invocation_id) pixel: vec3<u32>) {
    output[pixel.y * 64u + pixel.x] = textureLoad(scene_depth, vec2<i32>(pixel.xy), 0);
}
"#,
            &layout,
            &["sample_depth"],
            None,
        )
        .pop()
        .unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        encode_compute_pass(
            &mut encoder,
            "sample_gaussian_depth",
            &pipeline,
            &[&bindings],
            [8, 8, 1],
        );
        encoder.copy_buffer_to_buffer(storage, 0, readback, 0, bytes);
        queue.submit([encoder.finish()]);
        map_and_wait_read_buffers(device, &[readback]).unwrap();
        let mut out = Vec::new();
        copy_mapped_pod_into(readback, 64 * 64, &mut out).unwrap();
        out
    }

    fn avg_hdr_region(
        out: &UnifiedRenderFrameOutput,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
    ) -> [f32; 3] {
        let mut sum = [0.0_f64; 3];
        let mut n = 0usize;
        for y in y0..y1.min(out.height) {
            for x in x0..x1.min(out.width) {
                let idx = ((y * out.width + x) * 4) as usize;
                sum[0] += f64::from(out.hdr_rgba32f[idx]);
                sum[1] += f64::from(out.hdr_rgba32f[idx + 1]);
                sum[2] += f64::from(out.hdr_rgba32f[idx + 2]);
                n += 1;
            }
        }
        let inv = 1.0 / (n.max(1) as f64);
        [
            (sum[0] * inv) as f32,
            (sum[1] * inv) as f32,
            (sum[2] * inv) as f32,
        ]
    }

    #[test]
    fn unified_hdr_csm_shadows_and_masked_occlusion_culling_metal() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 3.0, 5.5), 58.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let mut floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                * Mat4::from_scale(Vec3::new(14.0, 1.0, 14.0)),
            [0.9, 0.9, 0.9, 1.0],
            0.85,
            0.0,
        );
        floor.cast_shadows = false;

        let sun = ClusteredLight3D::directional([0.4, -1.0, 0.0], [1.0, 0.98, 0.95], 5.0, true);
        let sun_dir = Vec3::from_array(sun.direction).normalize();
        let blocker = HardwareDrawItem3D::new_cube(
            2.2,
            Mat4::from_translation(-sun_dir * 2.5),
            [0.2, 0.2, 0.2, 1.0],
            0.9,
            0.0,
        );

        let mut input_lit = UnifiedRenderFrameInput::new(64, 64, cam);
        input_lit.draw_items = vec![floor.clone()];
        input_lit.lights = vec![sun];
        input_lit.config = minimal_dark_config();

        let lit = device
            .render_scene_unified_hdr(&input_lit)
            .expect("unified unoccluded render");

        let mut input_shd = input_lit.clone();
        input_shd.draw_items = vec![floor, blocker];
        let shd = device
            .render_scene_unified_hdr(&input_shd)
            .expect("unified shadowed render");

        if device.is_hardware_accelerated() {
            assert!(lit.used_hardware_gpu);
            let lit_c = avg_hdr_region(&lit, 28, 28, 36, 36);
            let shd_c = avg_hdr_region(&shd, 28, 28, 36, 36);
            assert!(
                lit_c[0] > 0.5 && shd_c[0] < lit_c[0] * 0.4,
                "Unified CSM shadow must darken floor center: lit={lit_c:?}, shd={shd_c:?}"
            );
            // Second render hits PipelineCacheRegistry dedup cache
            assert!(
                shd.pipeline_cache_stats.dedup_hits >= 5,
                "PipelineCacheRegistry must deduplicate unified pipelines across frames: {:?}",
                shd.pipeline_cache_stats
            );
        }

        // Verify MaskedOcclusionRasterizer culls a cube hidden directly behind a thick wall occluder
        let mut cam_occ = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 6.0), 60.0, 1.0);
        cam_occ.look_at(Vec3::ZERO, Vec3::Y);
        let front_wall_mesh = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, 0.0, 2.0))
                * Mat4::from_scale(Vec3::new(6.0, 6.0, 0.4)),
            [0.4, 0.4, 0.4, 1.0],
            0.8,
            0.0,
        );
        let hidden_cube = HardwareDrawItem3D::new_cube(
            0.8,
            Mat4::from_translation(Vec3::new(0.0, 0.0, -2.0)),
            [1.0, 0.1, 0.1, 1.0],
            0.5,
            0.0,
        );
        let mut occ_in = UnifiedRenderFrameInput::new(64, 64, cam_occ);
        occ_in.draw_items = vec![front_wall_mesh, hidden_cube];
        occ_in.occluders = vec![OccluderInstance3D::new(
            Occluder3D::Box(BoxOccluder3D::new(Vec3::new(6.0, 6.0, 0.4))),
            Mat4::from_translation(Vec3::new(0.0, 0.0, 2.0)),
        )];
        occ_in.config = minimal_dark_config();
        let occ_out = device
            .render_scene_unified_hdr(&occ_in)
            .expect("occlusion culled unified render");
        let stats = occ_out.occlusion_stats.expect("occlusion stats recorded");
        assert_eq!(
            stats.occlusion_culled, 1,
            "Hidden cube must be occlusion-culled: {stats:?}"
        );
        assert_eq!(stats.visible_count, 1);
    }

    #[test]
    fn unified_hdr_gtao_ssil_and_hiz_ssr_produce_physically_distinct_results_metal() {
        let mut device = WgpuRenderDevice::new_or_fallback();

        // 1. Visibility-Bitmask GTAO: concave floor + back wall + side wall corner with ambient fill
        let mut cam_ao = PerspectiveCamera3D::new(Vec3::new(1.8, 1.8, 2.6), 55.0, 1.0);
        cam_ao.look_at(Vec3::new(0.0, 0.15, 0.0), Vec3::Y);

        let floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                * Mat4::from_scale(Vec3::new(8.0, 1.0, 8.0)),
            [0.85, 0.85, 0.85, 1.0],
            0.9,
            0.0,
        );
        let back_wall = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, 1.5, -0.6))
                * Mat4::from_scale(Vec3::new(8.0, 4.0, 0.5)),
            [0.85, 0.85, 0.85, 1.0],
            0.9,
            0.0,
        );
        let side_wall = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(-0.6, 1.5, 0.0))
                * Mat4::from_scale(Vec3::new(0.5, 4.0, 8.0)),
            [0.85, 0.85, 0.85, 1.0],
            0.9,
            0.0,
        );

        let mut cfg_no_ao = minimal_dark_config();
        cfg_no_ao.scene.gi = GiEnvironment::minimal_ambient([1.0, 1.0, 1.0], 0.8);
        cfg_no_ao.scene.gi.sky_pmrem = PmremCubemap::from_box_room([[0.0; 3]; 6], 16, 5);

        let mut in_no_ao = UnifiedRenderFrameInput::new(64, 64, cam_ao);
        in_no_ao.draw_items = vec![floor.clone(), back_wall.clone(), side_wall.clone()];
        in_no_ao.config = cfg_no_ao.clone();

        let out_no_ao = device
            .render_scene_unified_hdr(&in_no_ao)
            .expect("no-AO render");

        let mut in_ao = in_no_ao;
        in_ao.config.enable_ssgi = true;
        in_ao.config.ssgi_config.radius_m = 2.0;
        in_ao.config.ssgi_config.ao_power = 1.6;
        in_ao.config.ssgi_config.gi_intensity = 0.0; // isolate pure AO darkening
        let out_ao = device
            .render_scene_unified_hdr(&in_ao)
            .expect("GTAO render");

        // 2. Hi-Z SSR: mirror-smooth floor (roughness=0.05, metallic=0.95) in front of bright emissive cyan wall
        let mut cam_ssr = PerspectiveCamera3D::new(Vec3::new(0.0, 1.3, 3.6), 58.0, 1.0);
        cam_ssr.look_at(Vec3::new(0.0, 0.2, -1.0), Vec3::Y);

        let mirror_floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                * Mat4::from_scale(Vec3::new(10.0, 1.0, 10.0)),
            [0.95, 0.95, 0.95, 1.0],
            0.05,
            0.95,
        );
        let mut cyan_wall = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, 1.8, -2.5))
                * Mat4::from_scale(Vec3::new(8.0, 3.6, 0.4)),
            [0.0, 0.0, 0.0, 1.0],
            0.5,
            0.0,
        );
        cyan_wall.emission = [0.2, 6.0, 8.0];

        let mut in_no_ssr = UnifiedRenderFrameInput::new(64, 64, cam_ssr);
        in_no_ssr.draw_items = vec![mirror_floor, cyan_wall];
        in_no_ssr.config = minimal_dark_config();
        let out_no_ssr = device
            .render_scene_unified_hdr(&in_no_ssr)
            .expect("no-SSR render");

        let mut in_ssr = in_no_ssr;
        in_ssr.config.enable_ssr = true;
        in_ssr.config.ssgi_config.ssr_max_steps = 48;
        in_ssr.config.ssgi_config.ssr_thickness_m = 0.8;
        in_ssr.config.ssgi_config.ssr_intensity = 1.5;
        in_ssr.config.ssgi_config.temporal_blend = 0.0;
        let out_ssr = device
            .render_scene_unified_hdr(&in_ssr)
            .expect("Hi-Z SSR render");

        if device.is_hardware_accelerated() {
            assert!(out_ao.hiz_mip_count >= 6);
            let ssgi = out_ao.ssgi_output.as_ref().expect("ssgi output");
            assert!(ssgi.used_hardware_gpu);
            let avg_no_ao = avg_hdr_region(&out_no_ao, 24, 24, 40, 40);
            let avg_ao = avg_hdr_region(&out_ao, 24, 24, 40, 40);
            assert!(
                avg_ao[0] < avg_no_ao[0] * 0.88,
                "GTAO must visibly darken concave corner: no_ao={avg_no_ao:?}, with_ao={avg_ao:?}"
            );

            // Mirror floor occupies lower half of frame (y in 44..60): SSR must reflect bright cyan wall!
            let floor_no_ssr = avg_hdr_region(&out_no_ssr, 20, 44, 44, 60);
            let floor_ssr = avg_hdr_region(&out_ssr, 20, 44, 44, 60);
            assert!(
                floor_ssr[2] > floor_no_ssr[2] + 0.25 && floor_ssr[1] > floor_no_ssr[1] + 0.2,
                "Hi-Z SSR must reflect bright cyan wall onto mirror floor: no_ssr={floor_no_ssr:?}, ssr={floor_ssr:?}"
            );
        }
    }

    #[test]
    fn unified_hdr_volumetric_fog_decals_sss_and_taa_rcas_metal() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.2, 4.5), 55.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let mut floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                * Mat4::from_scale(Vec3::new(10.0, 1.0, 10.0)),
            [0.8, 0.8, 0.8, 1.0],
            0.8,
            0.0,
        );
        floor.cast_shadows = false;
        let sun = ClusteredLight3D::directional([0.0, -1.0, -0.2], [1.0, 1.0, 1.0], 3.5, false);

        // 1. Clustered Decals: project a vivid red-emissive decal onto floor center (0, 0, 0)
        let mut base_in = UnifiedRenderFrameInput::new(64, 64, cam);
        base_in.draw_items = vec![floor.clone()];
        base_in.lights = vec![sun];
        base_in.config = minimal_dark_config();
        let out_base = device
            .render_scene_unified_hdr(&base_in)
            .expect("base render");

        let mut decal = PbrDecalDesc::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(3.0, 1.5, 3.0),
            [1.0, 0.05, 0.05, 1.0],
        );
        decal.albedo_mix = 1.0;
        decal.emission = [2.0, 0.05, 0.05];
        decal.emission_energy = 1.0;

        let mut dec_in = base_in.clone();
        dec_in.decals = vec![decal];
        dec_in.config.enable_decals = true;
        let out_dec = device
            .render_scene_unified_hdr(&dec_in)
            .expect("decal render");

        // 2. Volumetric Fog: bright golden scattering volume between camera and floor
        let mut fog_in = base_in.clone();
        let mut world_fog = FogVolumeDesc::world(0.35, [1.0, 0.85, 0.55], 0.0, 0.0, 0.4);
        world_fog.emission = [0.4, 0.3, 0.15];
        fog_in.fog_volumes = vec![world_fog];
        fog_in.config.enable_volumetric_fog = true;
        fog_in.config.fog_config.grid_dims = [16, 12, 24];
        fog_in.config.fog_config.near = 0.2;
        fog_in.config.fog_config.far = 25.0;
        fog_in.config.fog_config.temporal_blend = 0.0;
        let out_fog = device
            .render_scene_unified_hdr(&fog_in)
            .expect("volumetric fog render");

        // 3. Separable SSS + Multi-Frame TAA + RCAS Resolve
        let mut skin_cube = HardwareDrawItem3D::new_cube(
            2.0,
            Mat4::from_translation(Vec3::new(0.0, 0.5, 0.0)),
            [0.95, 0.72, 0.62, 1.0],
            0.45,
            0.0,
        );
        skin_cube.cast_shadows = true;
        let mut sss_taa_in = UnifiedRenderFrameInput::new(64, 64, cam);
        sss_taa_in.draw_items = vec![floor, skin_cube];
        sss_taa_in.draw_item_extras = vec![
            UnifiedDrawExtras::default(),
            UnifiedDrawExtras {
                sss_strength: 0.9,
                sss_profile_index: 0,
                ..Default::default()
            },
        ];
        sss_taa_in.lights = vec![ClusteredLight3D::directional(
            [-0.8, -0.5, -0.3],
            [1.0, 0.95, 0.9],
            4.0,
            true,
        )];
        sss_taa_in.config = minimal_dark_config();
        sss_taa_in.config.enable_sss = true;
        sss_taa_in.config.sss_profiles = vec![SssProfile::from_preset(SssProfilePreset::Skin)];
        sss_taa_in.config.enable_taa = true;
        sss_taa_in.config.taa_config.rcas_sharpness = 0.65;
        sss_taa_in.config.frame_index = 0;

        let taa_f0 = device
            .render_scene_unified_hdr(&sss_taa_in)
            .expect("SSS + TAA frame 0");
        sss_taa_in.config.frame_index = 1;
        let taa_f1 = device
            .render_scene_unified_hdr(&sss_taa_in)
            .expect("SSS + TAA frame 1");

        if device.is_hardware_accelerated() {
            // Check Decal modulation
            assert!(
                out_dec
                    .decals_output
                    .as_ref()
                    .is_some_and(|d| d.used_hardware_gpu)
            );
            let base_c = avg_hdr_region(&out_base, 26, 26, 38, 38);
            let dec_c = avg_hdr_region(&out_dec, 26, 26, 38, 38);
            assert!(
                dec_c[0] > base_c[0] + 1.0 && dec_c[0] > dec_c[2] * 3.0,
                "Clustered decal must vividly tint/emit red on floor center: base={base_c:?}, dec={dec_c:?}"
            );

            // Check Volumetric Fog in-scattering (top sky pixels go from black to warm golden fog!)
            assert!(
                out_fog
                    .fog_output
                    .as_ref()
                    .is_some_and(|f| f.used_hardware_gpu)
            );
            let sky_base = avg_hdr_region(&out_base, 16, 2, 48, 8);
            let sky_fog = avg_hdr_region(&out_fog, 16, 2, 48, 8);
            assert!(
                sky_fog[0] > sky_base[0] + 0.15,
                "Volumetric fog must scatter visible light across frustum: base={sky_base:?}, fog={sky_fog:?}"
            );

            // Check SSS + TAA/RCAS ran on hardware GPU and accumulated frame 1 history
            assert!(
                taa_f0
                    .sss_output
                    .as_ref()
                    .is_some_and(|s| s.used_hardware_gpu)
            );
            let t0_out = taa_f0.taa_output.as_ref().expect("taa f0");
            let t1_out = taa_f1.taa_output.as_ref().expect("taa f1");
            assert!(t0_out.used_hardware_gpu && t1_out.used_hardware_gpu);
            assert_ne!(
                t0_out.jitter_px, t1_out.jitter_px,
                "Halton jitter must advance between frames"
            );
            assert_ne!(
                t1_out.resolved_pre_rcas, t1_out.final_rcas,
                "RCAS sharpening must produce distinct output from pre-RCAS resolved HDR"
            );
        }
    }

    #[test]
    fn unified_hdr_multimesh_indirect_gdshader_lightmap_and_particles_metal() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.5, 5.5), 55.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        // 1. Live `.gdshader` -> `WgpuRenderDevice` material pipeline builder & PipelineCacheRegistry dedup
        let gd_src = r#"
shader_type spatial;
render_mode cull_back, blend_mix, depth_draw_opaque, unshaded;

uniform vec3 core_color : source_color = vec3(0.1, 0.9, 0.4);
uniform float boost : hint_range(0.0, 10.0) = 2.0;

void fragment() {
    ALBEDO = core_color * boost;
    ALPHA = 1.0;
}
"#;
        let renderer = UnifiedSceneRenderer::new(Some(&device));
        if let Some(cache) = renderer.pipeline_cache() {
            let mat1 = compile_gdshader_for_wgpu_material(
                &device,
                cache,
                gd_src,
                wgpu::TextureFormat::Rgba16Float,
                Some(wgpu::TextureFormat::Depth32Float),
            )
            .expect("first .gdshader compile succeeds");
            let stats_after_1 = cache.stats();
            let mat2 = compile_gdshader_for_wgpu_material(
                &device,
                cache,
                gd_src,
                wgpu::TextureFormat::Rgba16Float,
                Some(wgpu::TextureFormat::Depth32Float),
            )
            .expect("second .gdshader compile hits PipelineCacheRegistry");
            let stats_after_2 = cache.stats();

            assert_eq!(mat1.pipeline_key, mat2.pipeline_key);
            assert!(
                stats_after_2.dedup_hits > stats_after_1.dedup_hits,
                "PipelineCacheRegistry must deduplicate compiled .gdshader PSOs"
            );
            // vec3 (offset 0, 12B) + float (offset 12, 4B) packs cleanly to 16B std140 UBO
            assert_eq!(mat1.material_ubo_size, 16);
        }

        // Execute `.gdshader` draw live inside `render_scene_unified_hdr` (with uniform override -> bright magenta!)
        let gd_cube = HardwareDrawItem3D::new_cube(
            1.6,
            Mat4::from_translation(Vec3::new(-1.4, 0.0, 0.0)),
            [1.0; 4],
            0.5,
            0.0,
        );
        let gd_params = GdShaderMaterialParams::default()
            .with_uniform("core_color", GdShaderUniformValue::Vec3([1.0, 0.05, 0.9]))
            .with_uniform("boost", GdShaderUniformValue::Float(3.0));
        let gd_draw = GdShaderDrawItem3D::from_hardware_item(&gd_cube, gd_src, gd_params);

        // 2. GPU MultiMesh indirect instancing on the right side (x = +1.4)
        let mut mm = MultiMesh3D::new(4, vec![MultiMeshLodDesc::new(36, 0, 0, 100.0)]);
        mm.set_local_bounds_sphere(Vec3::ZERO, 1.0);
        // 1 visible bright yellow-green cube on right + 3 culled behind camera
        mm.set_instance(
            0,
            AffineTransform3x4::from_translation(Vec3::new(1.4, 0.0, 0.0)),
            [0.2, 1.0, 0.2, 1.0],
            [2.5, 0.0, 0.0, 0.0], // emissive boost via INSTANCE_CUSTOM.x
        );
        for off_i in 1..4 {
            mm.set_instance(
                off_i,
                AffineTransform3x4::from_translation(Vec3::new(0.0, 0.0, 40.0 + off_i as f32)),
                [1.0, 0.0, 0.0, 1.0],
                [0.0; 4],
            );
        }
        let mm_draw = UnifiedMultiMeshDraw::new_cube_instances(1.4, mm);

        // 3. Baked Lightmap L1 SH + TetrahedralProbeVolume illuminating a center diffuse cube with 0 direct lights
        let lm_tris = vec![
            LightmapTriangle::new(
                [
                    Vec3::new(-1.0, -1.0, 0.0),
                    Vec3::new(1.0, -1.0, 0.0),
                    Vec3::new(1.0, 1.0, 0.0),
                ],
                [Vec3::Z; 3],
                [
                    Vec2::new(0.0, 0.0),
                    Vec2::new(1.0, 0.0),
                    Vec2::new(1.0, 1.0),
                ],
                0,
                [0.9, 0.9, 0.9],
                [0.0; 3],
                true,
            ),
            LightmapTriangle::new(
                [
                    Vec3::new(-1.0, -1.0, 0.0),
                    Vec3::new(1.0, 1.0, 0.0),
                    Vec3::new(-1.0, 1.0, 0.0),
                ],
                [Vec3::Z; 3],
                [
                    Vec2::new(0.0, 0.0),
                    Vec2::new(1.0, 1.0),
                    Vec2::new(0.0, 1.0),
                ],
                0,
                [0.9, 0.9, 0.9],
                [0.0; 3],
                true,
            ),
        ];
        let tet_vol =
            TetrahedralProbeVolume::new(Vec3::splat(-3.0), Vec3::splat(3.0), [2, 2, 2], 0.0);
        let lm_bake = bake_lightmap_gpu(
            Some(&device),
            &LightmapBakeInput {
                config: LightmapBakeConfig {
                    width: 8,
                    height: 8,
                    samples_per_texel: 8,
                    max_bounces: 1,
                    sky_color: [0.2, 0.4, 1.0],
                    sky_energy: 1.5,
                    dilation_radius_px: 2,
                    denoise_enabled: false,
                    ..Default::default()
                },
                triangles: lm_tris,
                lights: vec![LightmapLight::directional(
                    Vec3::NEG_Z,
                    [0.2, 0.5, 1.0],
                    2.0,
                )],
                probe_volume: Some(tet_vol),
            },
        )
        .expect("GPU lightmap + tetrahedral bake succeeds");

        let center_cube = HardwareDrawItem3D::new_cube(
            0.9,
            Mat4::from_translation(Vec3::new(0.0, -1.3, 0.0)),
            [1.0, 1.0, 1.0, 1.0],
            0.9,
            0.0,
        );

        // 4. Advanced GPU Particles attracted toward (0, +1.3, 0)
        let mut p_sim = AdvancedParticleSimInput::new(
            vec![AdvancedGpuParticle::new(
                Vec3::new(0.0, 1.3, 0.5),
                Vec3::new(0.0, 0.2, 0.0),
                2.0,
                [4.0, 2.5, 0.2],
                0.35,
                1,
                true,
            )],
            6,
        );
        p_sim.gravity = Vec3::ZERO;
        p_sim.attractors = vec![ParticleAttractor3D::Sphere(GPUParticlesAttractorSphere3D {
            transform: Mat4::from_translation(Vec3::new(0.0, 1.3, 0.5)),
            radius: 3.0,
            strength: 2.0,
            attenuation: 1.0,
            directionality: 0.0,
        })];

        let mut input = UnifiedRenderFrameInput::new(96, 96, cam);
        input.draw_items = vec![center_cube];
        input.multimeshes = vec![mm_draw];
        input.gdshader_draws = vec![gd_draw];
        input.lightmap_bake = Some(lm_bake);
        input.particles = Some(p_sim);
        input.config = minimal_dark_config();
        input.config.lightmap_gi_intensity = 1.2;

        let out = device
            .render_scene_unified_hdr(&input)
            .expect("full unified MultiMesh + .gdshader + Lightmap + Particles render");

        assert_eq!(out.multimesh_results.len(), 1);
        assert_eq!(
            out.multimesh_results[0].total_visible(),
            1,
            "MultiMesh GPU culler must keep 1 visible instance and cull 3 behind camera"
        );

        if device.is_hardware_accelerated() {
            assert_eq!(out.gdshader_draws_executed, 1);
            assert!(out.lightmap_gi_applied);
            assert!(
                out.particles_output
                    .as_ref()
                    .is_some_and(|p| p.used_hardware_gpu)
            );

            // Left side (x ~ 22, y ~ 48): compiled `.gdshader` magenta cube (R > 2.0, B > 2.0, G < 0.5)
            let left_gd = avg_hdr_region(&out, 18, 44, 28, 54);
            assert!(
                left_gd[0] > 1.8 && left_gd[2] > 1.5 && left_gd[1] < 0.5,
                "Compiled .gdshader material must render vivid magenta on left: {left_gd:?}"
            );

            // Right side (x ~ 72, y ~ 48): GPU MultiMesh indirect green cube (G > 1.5)
            let right_mm = avg_hdr_region(&out, 68, 44, 78, 54);
            assert!(
                right_mm[1] > 1.2 && right_mm[1] > right_mm[0] * 2.0,
                "GPU MultiMesh draw_indexed_indirect must render green cube on right: {right_mm:?}"
            );

            // Bottom center (x ~ 48, y ~ 72): diffuse cube lit purely by baked Lightmap L1 SH + TetrahedralProbes (blue!)
            let bot_lm = avg_hdr_region(&out, 44, 68, 52, 76);
            assert!(
                bot_lm[2] > 0.25 && bot_lm[2] > bot_lm[0],
                "Baked Lightmap L1 SH + TetrahedralProbeVolume must illuminate center-bottom cube with 0 direct lights: {bot_lm:?}"
            );

            // Top center (x ~ 48, y ~ 24): glowing golden Advanced GPU Particle billboard
            let top_pt = avg_hdr_region(&out, 45, 21, 51, 27);
            assert!(
                top_pt[0] > 1.0 && top_pt[1] > 0.5,
                "Advanced GPU particle billboard must render golden glow at top-center: {top_pt:?}"
            );
        }
    }

    #[test]
    fn gdshader_material_builder_render_modes_textures_and_wgpu_device_hooks_metal() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        if !device.is_hardware_accelerated() {
            return;
        }

        // 1. Shaded spatial `.gdshader` with sampler2D + custom render_mode flags
        let spatial_tex_src = r#"
shader_type spatial;
render_mode cull_disabled, blend_add, depth_draw_never;

uniform sampler2D albedo_tex : source_color;
uniform float gain : hint_range(0.0, 5.0) = 1.5;

void fragment() {
    ALBEDO = texture(albedo_tex, UV).rgb * gain;
    ROUGHNESS = 0.2;
}
"#;
        let mat_spatial = device
            .compile_gdshader_material(
                spatial_tex_src,
                wgpu::TextureFormat::Rgba16Float,
                Some(wgpu::TextureFormat::Depth32Float),
            )
            .expect("shaded spatial sampler2D .gdshader compiles to wgpu::RenderPipeline");
        assert_eq!(mat_spatial.compiled.pipeline_state.wgpu_cull_mode(), None);
        assert!(
            !mat_spatial
                .compiled
                .pipeline_state
                .wgpu_depth_write_enabled()
        );
        assert_eq!(
            mat_spatial.pipeline_key.primitive.cull_mode, None,
            "RenderPipelineKey must reflect render_mode cull_disabled"
        );

        // 2. CanvasItem & Sky `.gdshader` domains compile to real cached RenderPipelines too
        let canvas_src = r#"
shader_type canvas_item;
render_mode blend_mix;
uniform vec4 tint : source_color = vec4(1.0, 0.8, 0.6, 1.0);
void fragment() {
    COLOR = texture(TEXTURE, UV) * tint;
}
"#;
        let mat_canvas = device
            .compile_gdshader_material(canvas_src, wgpu::TextureFormat::Rgba8Unorm, None)
            .expect("canvas_item .gdshader compiles to wgpu::RenderPipeline");
        assert_eq!(mat_canvas.compiled.shader_type, ShaderType::CanvasItem);

        let sky_src = r#"
shader_type sky;
uniform vec3 zenith : source_color = vec3(0.05, 0.2, 0.6);
void sky() {
    COLOR = zenith * max(EYEDIR.y, 0.1);
    ALPHA = 1.0;
}
"#;
        let mat_sky = device
            .compile_gdshader_material(sky_src, wgpu::TextureFormat::Rgba16Float, None)
            .expect("sky .gdshader compiles to wgpu::RenderPipeline");
        assert_eq!(mat_sky.compiled.shader_type, ShaderType::Sky);

        // 3. Execute shaded sampler2D `.gdshader` live with a custom cyan RGBA8 texture
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 3.2), 55.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let quad_cube = HardwareDrawItem3D::new_cube(1.8, Mat4::IDENTITY, [1.0; 4], 0.3, 0.0);
        let gd_params = GdShaderMaterialParams::default()
            .with_uniform("gain", GdShaderUniformValue::Float(2.0))
            .with_texture_rgba8("albedo_tex", 1, 1, vec![20, 240, 255, 255]);
        let gd_draw =
            GdShaderDrawItem3D::from_hardware_item(&quad_cube, spatial_tex_src, gd_params);

        let mut input = UnifiedRenderFrameInput::new(64, 64, cam);
        input.gdshader_draws = vec![gd_draw];
        input.lights = vec![ClusteredLight3D::directional(
            [0.0, 0.0, -1.0],
            [1.0, 1.0, 1.0],
            4.0,
            false,
        )];
        input.config = minimal_dark_config();
        let out = device
            .render_scene_unified_hdr(&input)
            .expect("shaded sampler2D .gdshader executes on Metal");
        let center = avg_hdr_region(&out, 26, 26, 38, 38);
        // Cook-Torrance dielectric PBR (roughness=0.2, N=V=L) yields bright cyan diffuse + white GGX specular!
        assert!(
            center[0] > 0.5 && center[1] > 4.0 && center[2] > 4.0 && center[2] > center[0] * 2.0,
            "Shaded sampler2D .gdshader must sample cyan texture + GGX specular under directional light: {center:?}"
        );

        device.reset_unified_temporal_history();

        // 4. Verify WgpuRenderDevice::render_canvas2d_gpu hook directly
        let mut batcher = crate::CanvasItemBatcher2D::new();
        batcher.add_item(crate::CanvasItem::new_sprite(
            1,
            0,
            Vec2::ZERO,
            crate::Rect2D::new(0.0, 0.0, 64.0, 64.0),
            0,
            [1.0, 1.0, 1.0, 1.0],
        ));
        let mut lf = crate::SdfLightField2D::new();
        lf.ambient_color = [0.02, 0.02, 0.02];
        lf.ambient_energy = 1.0;
        lf.add_point_light(crate::PointLight2D {
            position: Vec2::new(12.0, 32.0),
            color: [1.0, 0.85, 0.5],
            energy: 2.0,
            radius: 90.0,
            shadow_enabled: true,
            shadow_smoothness: 0.4,
        });
        lf.add_occluder(crate::LightOccluder2D::new_rect(
            Vec2::new(28.0, 20.0),
            Vec2::new(38.0, 44.0),
        ));
        let textures = BTreeMap::new();
        let mut c2d_in =
            crate::canvas2d_gpu::Canvas2DGpuInput::new(64, 64, &batcher, Some(&lf), &textures);
        c2d_in.config.normal_strength = 0.0;
        let c2d_out = device
            .render_canvas2d_gpu(&c2d_in)
            .expect("WgpuRenderDevice::render_canvas2d_gpu succeeds on Metal");
        assert!(c2d_out.used_hardware_gpu);
        assert!(c2d_out.jfa_passes >= 6);
        let front_r = c2d_out.rgba8[(32 * 64 + 20) * 4];
        let back_r = c2d_out.rgba8[(32 * 64 + 50) * 4];
        assert!(
            u16::from(front_r) > 120 && u16::from(back_r) < 25,
            "WgpuRenderDevice::render_canvas2d_gpu JFA shadow check: front={front_r}, back={back_r}"
        );
    }

    #[test]
    fn unified_steady_state_multiframe_zero_gpu_allocations_and_parity_metal() {
        let device = WgpuRenderDevice::new_or_fallback();
        let mut renderer = UnifiedSceneRenderer::new(Some(&device));

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.2, 5.2), 55.0, 1.0);
        cam.look_at(Vec3::new(0.0, 0.2, 0.0), Vec3::Y);

        let floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                * Mat4::from_scale(Vec3::new(8.0, 1.0, 8.0)),
            [0.75, 0.72, 0.7, 1.0],
            0.55,
            0.0,
        );
        let mut hero = HardwareDrawItem3D::new_cube(
            1.2,
            Mat4::from_translation(Vec3::new(0.0, 0.6, 0.0)),
            [0.9, 0.55, 0.45, 1.0],
            0.4,
            0.0,
        );
        hero.cast_shadows = true;

        let gd_src = r#"
shader_type spatial;
render_mode cull_back, blend_mix, depth_draw_opaque;
uniform sampler2D albedo_tex : source_color;
uniform float gain = 1.5;
void fragment() {
    ALBEDO = texture(albedo_tex, UV).rgb * gain;
    ROUGHNESS = 0.35;
    ALPHA = 1.0;
}
"#;
        let gd_cube = HardwareDrawItem3D::new_cube(
            0.9,
            Mat4::from_translation(Vec3::new(-1.8, 0.45, 0.0)),
            [1.0; 4],
            0.35,
            0.0,
        );
        let gd_draw = GdShaderDrawItem3D::from_hardware_item(
            &gd_cube,
            gd_src,
            GdShaderMaterialParams::default()
                .with_uniform("gain", GdShaderUniformValue::Float(1.8))
                .with_texture_rgba8("albedo_tex", 2, 2, [40, 220, 255, 255].repeat(4)),
        );

        let mut mm = MultiMesh3D::new(4, vec![MultiMeshLodDesc::new(36, 0, 0, 100.0)]);
        mm.set_local_bounds_sphere(Vec3::ZERO, 1.0);
        mm.set_instance(
            0,
            AffineTransform3x4::from_translation(Vec3::new(1.8, 0.45, 0.0)),
            [0.2, 0.9, 0.3, 1.0],
            [1.2, 0.0, 0.0, 0.0],
        );
        let mm_draw = UnifiedMultiMeshDraw::new_cube_instances(0.9, mm);

        let mut p_sim = AdvancedParticleSimInput::new(
            vec![AdvancedGpuParticle::new(
                Vec3::new(0.0, 1.7, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
                4.0,
                [3.0, 1.8, 0.3],
                0.25,
                1,
                true,
            )],
            4,
        );
        p_sim.gravity = Vec3::ZERO;

        let mut decal = PbrDecalDesc::new(
            Vec3::new(0.0, 0.0, 0.8),
            Vec3::new(1.6, 1.0, 1.6),
            [1.0, 0.2, 0.15, 1.0],
        );
        decal.albedo_mix = 1.0;
        decal.emission = [1.0, 0.2, 0.15];
        decal.emission_energy = 1.2;

        let mut input = UnifiedRenderFrameInput::new(64, 64, cam);
        input.draw_items = vec![floor, hero];
        input.draw_item_extras = vec![
            UnifiedDrawExtras::default(),
            UnifiedDrawExtras {
                sss_strength: 0.75,
                sss_profile_index: 0,
                ..Default::default()
            },
        ];
        input.multimeshes = vec![mm_draw];
        input.gdshader_draws = vec![gd_draw];
        input.occluders = vec![OccluderInstance3D::new(
            Occluder3D::Box(BoxOccluder3D::new(Vec3::new(1.0, 1.0, 0.2))),
            Mat4::from_translation(Vec3::new(0.0, 0.5, -3.5)),
        )];
        input.decals = vec![decal];
        input.particles = Some(p_sim);
        input.lights = vec![ClusteredLight3D::directional(
            [-0.4, -0.8, -0.4],
            [1.0, 0.96, 0.9],
            3.5,
            true,
        )];
        input.config = minimal_dark_config();
        input.config.enable_decals = true;
        input.config.enable_ssgi = true;
        input.config.enable_ssr = true;
        input.config.ssgi_config.temporal_blend = 0.0;
        input.fog_volumes = vec![FogVolumeDesc::world(0.25, [1.0, 0.85, 0.6], 0.0, 0.0, 0.4)];
        input.config.enable_volumetric_fog = true;
        input.config.fog_config.grid_dims = [16, 12, 24];
        input.config.fog_config.near = 0.2;
        input.config.fog_config.far = 25.0;
        input.config.fog_config.temporal_blend = 0.0;
        input.config.enable_sss = true;
        input.config.sss_profiles = vec![SssProfile::from_preset(SssProfilePreset::Skin)];
        input.config.enable_taa = false;

        // Frame 1: cold warmup populates cached textures, buffers, bind groups, and PSOs
        let frame1 = renderer
            .render_frame(Some(&device), &input)
            .expect("steady-state frame 1");
        let after_f1 = renderer.gpu_alloc_metrics();

        if device.is_hardware_accelerated() {
            assert!(frame1.used_hardware_gpu);
            assert!(
                after_f1.textures_created > 0
                    && after_f1.buffers_created > 0
                    && after_f1.bind_groups_created > 0,
                "Warmup frame 1 should allocate cached GPU resources: {after_f1:?}"
            );
        }

        // Frames 2..=4: identical resolution must perform ZERO GPU texture/buffer/bind-group allocations
        // AND produce bit-identical HDR/LDR output to frame 1!
        let mut prev_metrics = after_f1;
        let mut steady_ms = Vec::new();
        for frame_idx in 2..=4u32 {
            let t0 = std::time::Instant::now();
            let out = renderer
                .render_frame(Some(&device), &input)
                .expect("steady-state frame 2..4");
            steady_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
            let cur = renderer.gpu_alloc_metrics();
            let delta = cur.delta_since(prev_metrics);

            if device.is_hardware_accelerated() {
                assert_eq!(
                    delta.textures_created, 0,
                    "Frame {frame_idx} must create 0 GPU textures in steady state: delta={delta:?}"
                );
                assert_eq!(
                    delta.buffers_created, 0,
                    "Frame {frame_idx} must create 0 GPU buffers in steady state: delta={delta:?}"
                );
                assert_eq!(
                    delta.bind_groups_created, 0,
                    "Frame {frame_idx} must create 0 GPU bind groups in steady state: delta={delta:?}"
                );
                assert_eq!(
                    delta.buffer_bytes_allocated, 0,
                    "Frame {frame_idx} must allocate 0 GPU buffer bytes in steady state: delta={delta:?}"
                );
                assert!(
                    delta.texture_reuses > 0
                        && delta.buffer_reuses > 0
                        && delta.bind_group_reuses > 0,
                    "Frame {frame_idx} should report active GPU resource reuses: delta={delta:?}"
                );
            }

            assert_eq!(
                out.rgba8, frame1.rgba8,
                "Steady-state frame {frame_idx} LDR RGBA8 must match frame 1"
            );
            assert_eq!(out.hdr_rgba32f.len(), frame1.hdr_rgba32f.len());
            let max_hdr_diff = out
                .hdr_rgba32f
                .iter()
                .zip(frame1.hdr_rgba32f.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_hdr_diff <= 1e-5,
                "Steady-state frame {frame_idx} HDR output drifted from frame 1: max_diff={max_hdr_diff}"
            );
            prev_metrics = cur;
        }

        // Also confirm TAA + RCAS enabled reaches zero-allocation steady state on frames 2..=3
        input.config.enable_taa = true;
        input.config.frame_index = 0;
        let _ = renderer
            .render_frame(Some(&device), &input)
            .expect("TAA warmup frame");
        let after_taa_warm = renderer.gpu_alloc_metrics();
        for f in 1..=3u32 {
            input.config.frame_index = f;
            let _ = renderer
                .render_frame(Some(&device), &input)
                .expect("TAA steady frame");
        }
        if device.is_hardware_accelerated() {
            let taa_delta = renderer.gpu_alloc_metrics().delta_since(after_taa_warm);
            assert_eq!(
                (
                    taa_delta.textures_created,
                    taa_delta.buffers_created,
                    taa_delta.bind_groups_created,
                    taa_delta.buffer_bytes_allocated,
                ),
                (0, 0, 0, 0),
                "TAA steady-state frames must create 0 GPU resources: {taa_delta:?}"
            );
        }

        eprintln!(
            "[bench] UnifiedSceneRenderer 64x64 full-stack: f1_alloc=(tex={}, buf={}, bg={}, bytes={}), f2..4_delta=(0,0,0,0), steady_ms={:?}",
            after_f1.textures_created,
            after_f1.buffers_created,
            after_f1.bind_groups_created,
            after_f1.buffer_bytes_allocated,
            steady_ms
        );
    }

    #[test]
    fn rays_house_seam_resident_handles_and_zero_steady_alloc_metal() {
        let def_ray_cfg = UnifiedRayConfig::default();
        assert!(!def_ray_cfg.any_enabled());
        assert_eq!(def_ray_cfg.backend, RayBackendKind::ComputeCwbvh8);

        let device = WgpuRenderDevice::new_or_fallback();
        let mut renderer = UnifiedSceneRenderer::new(Some(&device));
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.5, 4.0), 55.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let cube =
            HardwareDrawItem3D::new_cube(1.4, Mat4::IDENTITY, [0.85, 0.35, 0.2, 1.0], 0.35, 0.1);
        let mut input = UnifiedRenderFrameInput::new(64, 64, cam);
        input.draw_items = vec![cube];
        input.lights = vec![ClusteredLight3D::directional(
            [-0.4, -0.7, -0.5],
            [1.0, 0.96, 0.9],
            3.0,
            true,
        )];
        input.config = minimal_dark_config();
        input.config.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            enable_restir_di: true,
            enable_rt_gi_bounce: true,
            enable_foreplay_denoiser: true,
            enable_foreplay_sr: true,
            backend: RayBackendKind::WgpuRayQuery,
            trace_resolution_scale: 0.5,
            enable_haar_nrc: true,
            enable_restir_pg: true,
            enable_dgf_clusters: true,
        };
        assert!(input.config.rays.any_enabled());

        let f1 = renderer
            .render_frame(Some(&device), &input)
            .expect("Rays House seam warmup frame");
        if !device.is_hardware_accelerated() {
            assert!(f1.rt_backend_used.is_none());
            return;
        }

        assert!(f1.rt_backend_used.is_some());
        assert!(f1.rt_vram_bytes > 0);
        assert!(f1.rt_shadow_pass_ms >= 0.0 && f1.rt_gi_pass_ms >= 0.0 && f1.denoiser_ms >= 0.0);

        let handles = renderer
            .resident_handles()
            .expect("resident handles populated after Rays House seam frame");
        assert_eq!((handles.width, handles.height), (64, 64));
        assert!(handles.linear_hdr_buf.is_some());
        assert!(handles.rays_surface_buf.is_some());

        // Verify GPU-packed RaysHouseSurface buffer directly via explicit test readback
        let wgpu_dev = device.device().expect("wgpu device");
        let wgpu_queue = device.queue().expect("wgpu queue");
        let surf_buf = handles.rays_surface_buf.expect("rays_surface_buf");
        let byte_len = 64 * 64 * std::mem::size_of::<RaysHouseSurface>();
        let rb = wgpu_dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_rays_surface_rb"),
            size: byte_len as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = wgpu_dev.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(surf_buf, 0, &rb, 0, byte_len as u64);
        wgpu_queue.submit(Some(enc.finish()));
        map_and_wait_read_buffers(wgpu_dev, &[&rb]).expect("map rays_surface_buf");
        let mut packed = Vec::new();
        copy_mapped_pod_into::<RaysHouseSurface>(&rb, 64 * 64, &mut packed)
            .expect("read packed surfaces");

        // Center pixel (32, 32) hits the cube; corner pixel (0, 0) hits sky (pos_depth.w < 0.0)
        let center = packed[32 * 64 + 32];
        let corner = packed[0];
        assert!(
            center.pos_depth[3] > 0.0 && center.normal_roughness[3] >= 0.02,
            "Center cube pixel must have positive linear view depth and valid roughness: {center:?}"
        );
        assert!(
            (center.albedo_metallic[0] - 0.85).abs() < 0.05
                && (center.albedo_metallic[3] - 0.1).abs() < 0.05,
            "Center cube albedo/metallic must match input: {center:?}"
        );
        assert!(
            corner.pos_depth[3] < 0.0,
            "Sky corner pixel must carry negative depth sentinel: {corner:?}"
        );

        // Frame 2 primes the alternate temporal ping-pong parity for ForeplaySR; steady-state frames 3..=5 must allocate 0 GPU resources
        input.config.frame_index = 1;
        let _ = renderer
            .render_frame(Some(&device), &input)
            .expect("Rays House seam parity-2 warmup frame");
        let after_prime = renderer.gpu_alloc_metrics();
        for f in 2..=4u32 {
            input.config.frame_index = f;
            let _ = renderer
                .render_frame(Some(&device), &input)
                .expect("Rays House seam steady frame");
        }
        let delta = renderer.gpu_alloc_metrics().delta_since(after_prime);
        assert_eq!(
            (
                delta.textures_created,
                delta.buffers_created,
                delta.bind_groups_created,
                delta.buffer_bytes_allocated,
            ),
            (0, 0, 0, 0),
            "Rays House seam steady frames must allocate 0 GPU resources: {delta:?}"
        );
    }

    #[test]
    fn zero_copy_gpu_only_and_async_ring_eliminate_blocking_readbacks() {
        let device = WgpuRenderDevice::new_or_fallback();
        let mut renderer = UnifiedSceneRenderer::new(Some(&device));
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.5, 4.0), 55.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let cube =
            HardwareDrawItem3D::new_cube(1.4, Mat4::IDENTITY, [0.85, 0.45, 0.2, 1.0], 0.35, 0.1);

        let mut input = UnifiedRenderFrameInput::new(64, 64, cam);
        input.draw_items = vec![cube];
        input.lights = vec![ClusteredLight3D::directional(
            [0.4, -1.0, 0.3],
            [1.0; 3],
            3.0,
            false,
        )];
        input.config = minimal_dark_config();
        input.config.readback_mode = UnifiedReadbackMode::ZeroCopyGpuOnly;

        if let Some(wgpu_dev) = device.device() {
            let mut wgpu_renderer = egui_wgpu::Renderer::new(
                wgpu_dev,
                wgpu::TextureFormat::Rgba8Unorm,
                egui_wgpu::RendererOptions::default(),
            );
            let mut bridge = ZeroCopyViewportBridge::new();
            bridge.register_or_update_in_egui_wgpu(&mut wgpu_renderer, wgpu_dev, 64, 64);

            let out_zc = renderer
                .render_frame_zero_copy(Some(&device), &input, Some(&mut bridge))
                .expect("zero-copy GPU-only frame");
            assert!(out_zc.used_hardware_gpu);
            assert!(
                out_zc.rgba8.is_empty(),
                "ZeroCopyGpuOnly must not perform CPU readback"
            );
            assert!(out_zc.hdr_rgba32f.is_empty());
            assert!(out_zc.depth_ndc.is_empty());
            assert!(bridge.texture().is_some());

            // Non-blocking AsyncStagingRing also runs with zero blocking wait_indefinitely calls.
            input.config.readback_mode = UnifiedReadbackMode::AsyncStagingRing;
            for _ in 0..3 {
                let _ = renderer
                    .render_frame(Some(&device), &input)
                    .expect("async ring frame");
            }
        } else {
            let out = renderer
                .render_frame_zero_copy(Some(&device), &input, None)
                .expect("software zero-copy fallback");
            assert!(!out.used_hardware_gpu);
        }
    }

    #[test]
    fn zero_copy_shared_content_policy_matches_blocking_capture_pixels() {
        let device = WgpuRenderDevice::new_or_fallback();
        if !device.is_hardware_accelerated() {
            return;
        }
        let (Some(dev), Some(queue)) = (device.device().cloned(), device.queue().cloned()) else {
            return;
        };
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.5, 4.0), 55.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let mut input = UnifiedRenderFrameInput::new(64, 64, cam);
        input.draw_items = vec![HardwareDrawItem3D::new_cube(
            1.4,
            Mat4::IDENTITY,
            [0.85, 0.45, 0.2, 1.0],
            0.35,
            0.1,
        )];
        input.lights = vec![ClusteredLight3D::directional(
            [0.4, -1.0, 0.3],
            [1.0; 3],
            3.0,
            false,
        )];
        input.config = minimal_dark_config();

        let gaps_before: Vec<&'static str> = UnifiedPipelineConfig::default()
            .zero_copy_blocking_only_features();
        assert!(
            gaps_before.contains(&"ssgi") && gaps_before.contains(&"ssr"),
            "default config must report the blocking-only feature stack: {gaps_before:?}"
        );
        assert!(input.zero_copy_content_gaps().is_empty());

        input
            .config
            .apply_zero_copy_shared_content_policy();
        assert!(input.config.zero_copy_blocking_only_features().is_empty());

        let mut blocking_renderer = UnifiedSceneRenderer::new(Some(&device));
        let mut zero_renderer = UnifiedSceneRenderer::new(Some(&device));
        let out_block = blocking_renderer
            .capture_frame_with_blocking_readback(Some(&device), &input)
            .expect("blocking shared-content frame");
        let mut bridge = ZeroCopyViewportBridge::new();
        bridge.ensure_target(&dev, 64, 64);
        let out_zero = zero_renderer
            .render_frame_zero_copy(Some(&device), &input, Some(&mut bridge))
            .expect("zero-copy shared-content frame");
        assert!(out_zero.rgba8.is_empty() && out_zero.hdr_rgba32f.is_empty());
        let zero_pixels = bridge.readback_rgba8(&dev, &queue).expect("bridge readback");
        assert_eq!(zero_pixels.len(), out_block.rgba8.len());
        let changed = zero_pixels
            .chunks_exact(4)
            .zip(out_block.rgba8.chunks_exact(4))
            .filter(|(a, b)| a.iter().zip(b.iter()).any(|(x, y)| x != y))
            .count();
        let max_delta = zero_pixels
            .iter()
            .zip(out_block.rgba8.iter())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        println!(
            "zero-copy shared-content parity: changed_pixels={changed} / {} max_delta={max_delta}",
            zero_pixels.len() / 4
        );
        assert_eq!(
            changed, 0,
            "shared-content policy must make the two readback modes pixel-identical (max delta {max_delta})"
        );
    }

    #[test]
    fn unified_rays_house_m1_through_m3_end_to_end_via_wgpu_device_metal() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        if !device.is_hardware_accelerated() {
            return;
        }
        let has_rq = device.device().is_some_and(|d| {
            d.features()
                .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        });

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.2, 5.2), 55.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                * Mat4::from_scale(Vec3::new(7.0, 0.2, 5.0)),
            [0.85, 0.85, 0.85, 1.0],
            0.7,
            0.0,
        );
        let blocker = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.2, 0.7, 0.0))
                * Mat4::from_scale(Vec3::new(0.8, 2.2, 4.8)),
            [0.3, 0.3, 0.35, 1.0],
            0.6,
            0.0,
        );

        let mut input = UnifiedRenderFrameInput::new(64, 64, cam);
        input.draw_items = vec![floor, blocker];
        input.lights = vec![ClusteredLight3D::directional(
            Vec3::new(0.7, -0.75, 0.0).normalize().to_array(),
            [1.0, 0.96, 0.9],
            5.0,
            false,
        )];
        input.config = minimal_dark_config();
        input.config.scene.gi.ambient_energy = 0.02;

        // 1. M1 lit vs occluded through WgpuRenderDevice::render_scene_unified_hdr for both backends
        for backend in [RayBackendKind::ComputeCwbvh8, RayBackendKind::WgpuRayQuery] {
            if backend == RayBackendKind::WgpuRayQuery && !has_rq {
                continue;
            }
            input.config.rays = UnifiedRayConfig {
                enable_rt_shadows: true,
                backend,
                ..Default::default()
            };
            let out = device
                .render_scene_unified_hdr(&input)
                .expect("WgpuRenderDevice::render_scene_unified_hdr M1");
            assert_eq!(out.rt_backend_used, Some(backend));
            let lit = avg_hdr_region(&out, 10, 38, 22, 46);
            let shad = avg_hdr_region(&out, 42, 38, 52, 46);
            assert!(
                lit[0] > shad[0] * 2.0 && lit[0] > 0.4,
                "WgpuRenderDevice M1 ({backend:?}): lit={lit:?} vs shad={shad:?}"
            );
        }

        // 2. Full M1+M2+M3 stack via WgpuRenderDevice::render_scene_unified_hdr
        input.config.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            enable_restir_di: true,
            enable_rt_gi_bounce: true,
            enable_foreplay_denoiser: true,
            enable_foreplay_sr: true,
            trace_resolution_scale: 0.5,
            enable_haar_nrc: true,
            enable_restir_pg: true,
            enable_dgf_clusters: true,
            backend: if has_rq {
                RayBackendKind::WgpuRayQuery
            } else {
                RayBackendKind::ComputeCwbvh8
            },
        };
        let out_m3 = device
            .render_scene_unified_hdr(&input)
            .expect("WgpuRenderDevice::render_scene_unified_hdr M1-M3");
        assert!(out_m3.rt_shadow_pass_ms > 0.0);
        assert!(out_m3.rt_gi_pass_ms > 0.0);
        assert!(out_m3.denoiser_ms > 0.0);
        assert!(out_m3.rt_vram_bytes > 0);
        let lit_m3 = avg_hdr_region(&out_m3, 10, 38, 22, 46);
        let shad_m3 = avg_hdr_region(&out_m3, 42, 38, 52, 46);
        assert!(
            lit_m3[0] > shad_m3[0] * 1.5 && lit_m3[0] > 0.2,
            "WgpuRenderDevice M3 lit={lit_m3:?} vs shad={shad_m3:?}"
        );
    }

    #[test]
    fn unified_particles_indirect_alive_compaction_and_dead_control_metal() {
        let device = WgpuRenderDevice::new_or_fallback();
        let (Some(d), Some(q)) = (device.device(), device.queue()) else {
            return;
        };
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.55, 3.6), 45.0, 1.0);
        cam.look_at(Vec3::new(0.0, 0.2, 0.0), Vec3::Y);

        let mut off_input = UnifiedRenderFrameInput::new(64, 64, cam);
        off_input.config = minimal_dark_config();
        let mut renderer = UnifiedSceneRenderer::new(Some(&device));
        let off = renderer
            .render_frame(Some(&device), &off_input)
            .expect("particle-off frame");

        // 8 slots: 3 short-lived alive, 3 long-lived alive, 1 dead slot, 1 age-expired slot.
        let mut particles = Vec::with_capacity(8);
        for i in 0..8u32 {
            let mut p = AdvancedGpuParticle::new(
                Vec3::new(
                    -0.45 + 0.3 * (i % 3) as f32,
                    1.1 + 0.15 * (i / 3) as f32,
                    0.0,
                ),
                Vec3::ZERO,
                if i < 3 { 0.05 } else { 10.0 },
                [2.0, 1.2, 0.3],
                0.05,
                500 + i,
                i % 2 == 0,
            );
            if i == 6 {
                p = AdvancedGpuParticle::dead();
            }
            if i == 7 {
                p.pos_age[3] = 20.0;
            }
            particles.push(p);
        }
        let mut sim = AdvancedParticleSimInput::new(particles, 4);
        sim.dt = 1.0 / 60.0;
        sim.gravity = Vec3::ZERO;
        sim.resident_state = true;
        sim.ribbon_mesh.sections = 1;
        let mut on_input = UnifiedRenderFrameInput::new(64, 64, cam);
        on_input.config = minimal_dark_config();
        on_input.particles = Some(sim.clone());

        let on = renderer
            .render_frame(Some(&device), &on_input)
            .expect("particle-on frame");
        let rb = renderer
            .particle_compaction_readback(Some(&device))
            .expect("particle runner present")
            .expect("compaction readback");
        assert!(rb.args_consistent());
        assert_eq!(rb.alive_count(), 6, "2 of 8 slots are not alive");
        assert_eq!(rb.billboard_args, [6 * 6, 1, 0, 0]);
        assert_eq!(rb.trail_count(), 3, "even alive indices emit trails");
        assert_eq!(rb.ribbon_args, [3 * 6, 1, 0, 0]);
        assert!(rb.alive_indices.iter().all(|&i| i < 8));

        let changed = off
            .hdr_rgba32f
            .chunks_exact(4)
            .zip(on.hdr_rgba32f.chunks_exact(4))
            .filter(|(a, b)| (0..3).any(|c| (a[c] - b[c]).abs() > 1e-5))
            .count() as u64;
        assert!(
            changed > 0,
            "the compacted indirect particle draw must produce visible pixels"
        );
        assert_eq!(
            renderer
                .particle_residency_metrics()
                .expect("residency metrics")
                .particle_state_uploads,
            1
        );

        // Three more resident frames: the short-lived group expires -> GPU-counted alive set
        // shrinks; no GPU allocation in the steady state.
        let alloc_before = renderer.gpu_alloc_metrics();
        let mut after = on;
        for _ in 0..3 {
            after = renderer
                .render_frame(Some(&device), &on_input)
                .expect("resident particle frame");
        }
        let rb2 = renderer
            .particle_compaction_readback(Some(&device))
            .expect("particle runner present")
            .expect("compaction readback");
        assert!(
            rb2.alive_count() < rb.alive_count(),
            "alive count must evolve on GPU: {} -> {}",
            rb.alive_count(),
            rb2.alive_count()
        );
        assert!(rb2.args_consistent());
        assert_eq!(rb2.billboard_args[0], rb2.alive_count() * 6);
        assert_ne!(after.rgba8, off.rgba8);
        let alloc_delta = renderer.gpu_alloc_metrics().delta_since(alloc_before);
        assert_eq!(
            (
                alloc_delta.buffers_created,
                alloc_delta.textures_created,
                alloc_delta.bind_groups_created,
                alloc_delta.buffer_bytes_allocated,
            ),
            (0, 0, 0, 0),
            "steady-state resident particle frames must allocate nothing: {alloc_delta:?}"
        );
        let resi = renderer
            .particle_residency_metrics()
            .expect("residency metrics");
        assert_eq!(resi.particle_state_uploads, 1);
        assert_eq!(resi.trail_ring_uploads, 1);
        assert_eq!(resi.counter_resets, 1);
        assert_eq!(resi.resident_seeds, 1);
        assert_eq!(resi.resident_steps, 4);
        let cm = renderer
            .particle_compaction_metrics()
            .expect("compaction metrics");
        assert_eq!(cm.indirect_arg_cpu_uploads, 0);
        assert_eq!(cm.alive_compaction_steps, 4);
        assert_eq!(cm.compaction_dispatches, 12);

        // All-dead seed on a fresh renderer: both indirect args have vertex_count 0, so
        // draw_indirect submits no vertices at all and the frame must equal the off frame.
        let mut dead_sim = sim.clone();
        for p in &mut dead_sim.particles {
            *p = AdvancedGpuParticle::dead();
        }
        let mut dead_input = UnifiedRenderFrameInput::new(64, 64, cam);
        dead_input.config = minimal_dark_config();
        dead_input.particles = Some(dead_sim);
        let mut renderer_dead = UnifiedSceneRenderer::new(Some(&device));
        let dead = renderer_dead
            .render_frame(Some(&device), &dead_input)
            .expect("all-dead frame");
        let rbd = renderer_dead
            .particle_compaction_readback(Some(&device))
            .expect("particle runner present")
            .expect("compaction readback");
        assert_eq!(rbd.alive_count(), 0);
        assert_eq!(rbd.billboard_args, [0, 1, 0, 0]);
        assert_eq!(rbd.ribbon_args, [0, 1, 0, 0]);
        assert!(rbd.args_consistent());
        assert_eq!(
            dead.hdr_rgba32f, off.hdr_rgba32f,
            "zero alive count must draw nothing (dead-only on == off)"
        );
        assert_eq!(dead.rgba8, off.rgba8);
        let _ = (d, q);
    }
}
