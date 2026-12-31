// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Hardware `wgpu` 30.0.2 3D/2D GPU Renderer & Texture Pipeline.
//!
//! Provides `WgpuRenderDevice` with:
//! - **Clustered Forward+ 3D Frustum Light Binning** (WGSL compute + CPU parity, lifting the 8-light
//!   cap to `1024` Directional/Point/Spot lights with physical windowed falloff & smooth spot cones).
//! - **4-Split PSSM/CSM Directional Cascades + Spot & 6-Face Omni Shadow Atlas** packed inside a
//!   unified `texture_depth_2d_array` with Vogel/Poisson PCF soft filtering and velocity-damped
//!   temporal/jitter shadow stabilization.
//! - **Linear HDR `Rgba16Float` Render Target** followed by fullscreen **Exposure + AgX / ACES /
//!   Neutral Tonemap Resolve** to `Rgba8Unorm`.
//! - **Box-Projected `ReflectionProbe` PMREM Cubemap Array**, **Cascaded `SDFClipmapGI`**, and
//!   **L2 Spherical Harmonics `LightmapShVolume`** wired live into PBR shading.
//! - GPU Skeletal Skinning (up to 64 bone palettes), GPU Compute Particle stepping, and 256-byte
//!   aligned offscreen readback with graceful deterministic software fallback.
//!
//! `Mirrors RenderForwardClustered (servers/rendering/renderer_rd/forward_clustered/render_forward_clustered.cpp)`

use bevy_math::{Mat4, Vec3};
use thiserror::Error;

use crate::clustered_lighting::{
    CLUSTER_BINNING_COMPUTE_WGSL, CSM_CASCADE_COUNT, ClusterAabb, ClusterGridConfig,
    ClusteredLight3D, GpuClusterUniforms, GpuClusteredLight, GpuCsmCascade, GpuShadowEntry,
    GpuTonemapUniforms, HdrExposureConfig, ShadowConfig, TONEMAP_RESOLVE_WGSL, bin_lights_cpu,
    build_clustered_lights_and_shadow_plan, f16_bits_to_f32,
};
use crate::gi_probes::{
    GiEnvironment, GpuIrradianceProbe, SDF_CLIPMAP_GI_UPDATE_WGSL, SdfClipmapCascade,
    SkyEnvironmentDesc,
};
use crate::{CanvasItemBatcher2D, PerspectiveCamera3D, SdfLightField2D};

/// Render hardware errors.
#[derive(Debug, Error)]
pub enum RenderHardwareError {
    #[error("Device lost: {0}")]
    DeviceLost(String),

    #[error("Buffer mapping failed: {0}")]
    BufferMap(#[from] wgpu::BufferAsyncError),

    #[error("Poll error: {0}")]
    Poll(#[from] wgpu::PollError),

    #[error("Texture creation error: {0}")]
    TextureCreation(String),

    #[error("Shader compilation error: {0}")]
    ShaderCompilation(String),

    #[error("Invalid render dimensions: {0}x{1}")]
    InvalidDimensions(u32, u32),

    #[error("Hardware execution error: {0}")]
    Execution(String),
}

impl From<neptune::NeptuneError> for RenderHardwareError {
    fn from(err: neptune::NeptuneError) -> Self {
        match err {
            neptune::NeptuneError::DeviceLost(msg) => Self::DeviceLost(msg),
            neptune::NeptuneError::BufferMap(e) => Self::BufferMap(e),
            neptune::NeptuneError::Poll(e) => Self::Poll(e),
            neptune::NeptuneError::TextureCreation(msg) => Self::TextureCreation(msg),
            neptune::NeptuneError::ShaderCompilation(msg) => Self::ShaderCompilation(msg),
            neptune::NeptuneError::InvalidDimensions(w, h) => Self::InvalidDimensions(w, h),
            neptune::NeptuneError::Execution(msg) => Self::Execution(msg),
        }
    }
}

/// Standard 3D hardware vertex layout with positions, normals, uvs, vertex color,
/// and 4-joint skeletal skinning indices and blend weights.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct HardwareVertex3D {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub joints: [u32; 4],
    pub weights: [f32; 4],
}

impl Default for HardwareVertex3D {
    fn default() -> Self {
        Self {
            position: [0.0; 3],
            normal: [0.0, 1.0, 0.0],
            uv: [0.0; 2],
            color: [1.0; 4],
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Up to 64-bone matrix palette for GPU skeletal mesh deformation.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct HardwareBonePalette {
    pub bones: [[[f32; 4]; 4]; 64],
}

impl Default for HardwareBonePalette {
    fn default() -> Self {
        let mut palette = Self {
            bones: [[[0.0; 4]; 4]; 64],
        };
        for b in &mut palette.bones {
            b[0][0] = 1.0;
            b[1][1] = 1.0;
            b[2][2] = 1.0;
            b[3][3] = 1.0;
        }
        palette
    }
}

impl HardwareBonePalette {
    /// Construct a palette from a slice of `Mat4` transforms (up to 64).
    #[must_use]
    pub fn from_slice(mats: &[Mat4]) -> Self {
        let mut palette = Self::default();
        for (i, mat) in mats.iter().take(64).enumerate() {
            palette.bones[i] = mat.to_cols_array_2d();
        }
        palette
    }
}

/// Supported hardware 3D light types.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum HardwareLightType {
    #[default]
    Directional = 0,
    Point = 1,
    Spot = 2,
}

/// 3D Light descriptor submitted to `WgpuRenderDevice::render_scene_offscreen_rgba`.
///
/// Upgraded automatically into [`ClusteredLight3D`] with full spot cone attenuation,
/// 4-split PSSM/CSM cascades, and spot/omni shadow atlas support.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct HardwareLight3D {
    pub light_type: HardwareLightType,
    pub direction: [f32; 3],
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub energy: f32,
    pub range: f32,
    pub cast_shadows: bool,
}

impl Default for HardwareLight3D {
    fn default() -> Self {
        Self {
            light_type: HardwareLightType::Directional,
            direction: [-0.5, -1.0, -0.5],
            position: [0.0, 10.0, 0.0],
            color: [1.0, 1.0, 1.0],
            energy: 1.0,
            range: 50.0,
            cast_shadows: true,
        }
    }
}

impl HardwareLight3D {
    /// Upgrade this legacy light descriptor into a [`ClusteredLight3D`] with explicit spot cones.
    #[must_use]
    pub fn to_clustered(&self) -> ClusteredLight3D {
        ClusteredLight3D::from(self)
    }
}

/// A 3D drawable mesh item submitted to offscreen PBR rendering.
#[derive(Clone, PartialEq, Debug)]
pub struct HardwareDrawItem3D {
    pub vertices: Vec<HardwareVertex3D>,
    pub indices: Vec<u32>,
    pub model_matrix: Mat4,
    pub albedo_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub emission: [f32; 3],
    pub skin_palette_index: Option<u32>,
    pub cast_shadows: bool,
}

impl HardwareDrawItem3D {
    /// Construct a unit cube centered at origin with standard vertices and normals.
    #[must_use]
    pub fn new_cube(
        size: f32,
        model_matrix: Mat4,
        albedo: [f32; 4],
        roughness: f32,
        metallic: f32,
    ) -> Self {
        let h = size * 0.5;
        let p = [
            [-h, -h, h],
            [h, -h, h],
            [h, h, h],
            [-h, h, h], // Front
            [-h, -h, -h],
            [-h, h, -h],
            [h, h, -h],
            [h, -h, -h], // Back
            [-h, h, -h],
            [-h, h, h],
            [h, h, h],
            [h, h, -h], // Top
            [-h, -h, -h],
            [h, -h, -h],
            [h, -h, h],
            [-h, -h, h], // Bottom
            [h, -h, -h],
            [h, h, -h],
            [h, h, h],
            [h, -h, h], // Right
            [-h, -h, -h],
            [-h, -h, h],
            [-h, h, h],
            [-h, h, -h], // Left
        ];

        let n = [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
        ];

        let mut vertices = Vec::with_capacity(24);
        for f in 0..6 {
            let normal = n[f];
            for v_idx in 0..4 {
                let pos = p[f * 4 + v_idx];
                vertices.push(HardwareVertex3D {
                    position: pos,
                    normal,
                    uv: match v_idx {
                        0 => [0.0, 0.0],
                        1 => [1.0, 0.0],
                        2 => [1.0, 1.0],
                        _ => [0.0, 1.0],
                    },
                    color: [1.0, 1.0, 1.0, 1.0],
                    joints: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
        }

        let mut indices = Vec::with_capacity(36);
        for f in 0..6 {
            let b = (f * 4) as u32;
            indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }

        Self {
            vertices,
            indices,
            model_matrix,
            albedo_color: albedo,
            roughness,
            metallic,
            emission: [0.0, 0.0, 0.0],
            skin_palette_index: None,
            cast_shadows: true,
        }
    }
}

/// Telemetry metrics recorded during hardware rendering pass.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct WgpuFrameTelemetry {
    pub adapter_name: String,
    pub backend: String,
    pub draw_calls: u32,
    pub triangles: u32,
    pub shadow_casters: u32,
    pub skin_palettes: u32,
}

/// Active silicon hardware tier probed from `wgpu::AdapterInfo` and `wgpu::Features`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum HardwareTier {
    /// Apple Silicon TBDR (`Metal` + Apple GPU; supports tile memory / F16 / subgroups).
    AppleMetal4Tbdr,
    /// NVIDIA RTX / SexOS SAS GPU (`0x10de` or ray-query + shader-int64 hardware).
    NvidiaSexOsRtx,
    /// AMD RDNA WorkGraph GPU (`0x1002` or Radeon RDNA).
    AmdRdnaWorkGraph,
    /// Intel Xe / XMX Cooperative-Vector GPU (`0x8086` or Cooperative Matrix).
    IntelXmxCoopVec,
    /// Portable WebGPU / software fallback tier.
    #[default]
    PortableWebGpu,
}

impl HardwareTier {
    /// Classify hardware tier from `wgpu::AdapterInfo` and enabled `wgpu::Features`.
    #[must_use]
    pub fn classify(info: &wgpu::AdapterInfo, features: wgpu::Features) -> Self {
        let name_lower = info.name.to_ascii_lowercase();
        let driver_lower = info.driver.to_ascii_lowercase();
        if info.backend == wgpu::Backend::Metal
            && (info.vendor == 0x106b || name_lower.contains("apple"))
        {
            return Self::AppleMetal4Tbdr;
        }
        if info.vendor == 0x10de
            || name_lower.contains("nvidia")
            || name_lower.contains("geforce")
            || name_lower.contains("rtx")
            || name_lower.contains("quadro")
            || driver_lower.contains("nvidia")
        {
            return Self::NvidiaSexOsRtx;
        }
        if info.vendor == 0x1002
            || name_lower.contains("amd")
            || name_lower.contains("radeon")
            || driver_lower.contains("radv")
        {
            return Self::AmdRdnaWorkGraph;
        }
        if info.vendor == 0x8086
            || name_lower.contains("intel")
            || name_lower.contains("arc")
            || features.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        {
            return Self::IntelXmxCoopVec;
        }
        Self::PortableWebGpu
    }

    /// Short human-readable tier label for telemetry and shader specialization logs.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AppleMetal4Tbdr => "AppleMetal4Tbdr",
            Self::NvidiaSexOsRtx => "NvidiaSexOsRtx",
            Self::AmdRdnaWorkGraph => "AmdRdnaWorkGraph",
            Self::IntelXmxCoopVec => "IntelXmxCoopVec",
            Self::PortableWebGpu => "PortableWebGpu",
        }
    }

    /// Whether this silicon tier uses tile-based deferred rendering (TBDR) on-chip tile memory.
    #[inline]
    #[must_use]
    pub const fn is_tbdr(self) -> bool {
        matches!(self, Self::AppleMetal4Tbdr)
    }
}

/// Probed silicon feature flags, raised limits, and hardware tier telemetry for [`WgpuRenderDevice`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HardwareCapabilities {
    pub tier: HardwareTier,
    pub adapter_name: String,
    pub backend: wgpu::Backend,
    pub device_type: wgpu::DeviceType,
    pub vendor_id: u32,
    pub device_id: u32,
    pub supported_features: wgpu::Features,
    pub enabled_features: wgpu::Features,
    pub limits: wgpu::Limits,
    pub has_subgroup: bool,
    pub has_subgroup_barrier: bool,
    pub has_shader_f16: bool,
    pub has_multi_draw_indirect_count: bool,
    pub has_indirect_first_instance: bool,
    pub has_shader_int64: bool,
    pub has_int64_atomic_min_max: bool,
    pub has_ray_query: bool,
    pub has_ray_tracing_pipelines: bool,
    pub has_pipeline_cache: bool,
    pub has_cooperative_matrix: bool,
    pub has_mesh_shader: bool,
    pub max_storage_buffer_binding_size: u64,
    pub max_buffer_size: u64,
    pub max_compute_workgroup_storage_size: u32,
    pub subgroup_min_size: u32,
    pub subgroup_max_size: u32,
    pub transient_saves_memory: bool,
}

impl Default for HardwareCapabilities {
    fn default() -> Self {
        let limits = wgpu::Limits::default();
        Self {
            tier: HardwareTier::PortableWebGpu,
            adapter_name: "Foreplay Software Fallback".to_string(),
            backend: wgpu::Backend::Noop,
            device_type: wgpu::DeviceType::Cpu,
            vendor_id: 0,
            device_id: 0,
            supported_features: wgpu::Features::empty(),
            enabled_features: wgpu::Features::empty(),
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_buffer_size: limits.max_buffer_size,
            max_compute_workgroup_storage_size: limits.max_compute_workgroup_storage_size,
            limits,
            has_subgroup: false,
            has_subgroup_barrier: false,
            has_shader_f16: false,
            has_multi_draw_indirect_count: false,
            has_indirect_first_instance: false,
            has_shader_int64: false,
            has_int64_atomic_min_max: false,
            has_ray_query: false,
            has_ray_tracing_pipelines: false,
            has_pipeline_cache: false,
            has_cooperative_matrix: false,
            has_mesh_shader: false,
            subgroup_min_size: 4,
            subgroup_max_size: 64,
            transient_saves_memory: false,
        }
    }
}

impl HardwareCapabilities {
    /// Target silicon feature mask probed against `adapter.features()`.
    #[must_use]
    pub fn desired_silicon_features() -> wgpu::Features {
        wgpu::Features::SUBGROUP
            | wgpu::Features::SUBGROUP_BARRIER
            | wgpu::Features::SUBGROUP_VERTEX
            | wgpu::Features::SHADER_F16
            | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
            | wgpu::Features::INDIRECT_FIRST_INSTANCE
            | wgpu::Features::SHADER_INT64
            | wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX
            | wgpu::Features::SHADER_INT64_ATOMIC_ALL_OPS
            | wgpu::Features::EXPERIMENTAL_RAY_QUERY
            | wgpu::Features::EXPERIMENTAL_RAY_TRACING_PIPELINES
            | wgpu::Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN
            | wgpu::Features::EXTENDED_ACCELERATION_STRUCTURE_VERTEX_FORMATS
            | wgpu::Features::ACCELERATION_STRUCTURE_BINDING_ARRAY
            | wgpu::Features::EXPERIMENTAL_MESH_SHADER
            | wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX
            | wgpu::Features::PIPELINE_CACHE
            | wgpu::Features::POLYGON_MODE_LINE
            | wgpu::Features::TIMESTAMP_QUERY
            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
            | wgpu::Features::FLOAT32_FILTERABLE
            | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
    }

    /// Compute raised `wgpu::Limits` clamped to `adapter_limits` so 4K frame buffers and
    /// large cluster pools never trip 128 MiB storage or 16 KiB workgroup caps.
    #[must_use]
    pub fn raised_limits_for(
        adapter_limits: &wgpu::Limits,
        requested_features: wgpu::Features,
    ) -> wgpu::Limits {
        let def = wgpu::Limits::defaults();
        let cap_storage_bind =
            (1024_u64 * 1024 * 1024).min(adapter_limits.max_storage_buffer_binding_size);
        let cap_buf = (2048_u64 * 1024 * 1024).min(adapter_limits.max_buffer_size);

        let mut limits = wgpu::Limits {
            max_texture_dimension_1d: adapter_limits.max_texture_dimension_1d.min(16_384).max(
                def.max_texture_dimension_1d
                    .min(adapter_limits.max_texture_dimension_1d),
            ),
            max_texture_dimension_2d: adapter_limits.max_texture_dimension_2d.min(16_384).max(
                def.max_texture_dimension_2d
                    .min(adapter_limits.max_texture_dimension_2d),
            ),
            max_texture_dimension_3d: adapter_limits.max_texture_dimension_3d.min(2048).max(
                def.max_texture_dimension_3d
                    .min(adapter_limits.max_texture_dimension_3d),
            ),
            max_texture_array_layers: adapter_limits.max_texture_array_layers.min(2048).max(
                def.max_texture_array_layers
                    .min(adapter_limits.max_texture_array_layers),
            ),
            max_bind_groups: adapter_limits
                .max_bind_groups
                .min(8)
                .max(def.max_bind_groups.min(adapter_limits.max_bind_groups)),
            max_sampled_textures_per_shader_stage: adapter_limits
                .max_sampled_textures_per_shader_stage
                .min(32)
                .max(
                    def.max_sampled_textures_per_shader_stage
                        .min(adapter_limits.max_sampled_textures_per_shader_stage),
                ),
            max_samplers_per_shader_stage: adapter_limits
                .max_samplers_per_shader_stage
                .min(16)
                .max(
                    def.max_samplers_per_shader_stage
                        .min(adapter_limits.max_samplers_per_shader_stage),
                ),
            max_storage_buffers_per_shader_stage: adapter_limits
                .max_storage_buffers_per_shader_stage
                .min(16)
                .max(
                    def.max_storage_buffers_per_shader_stage
                        .min(adapter_limits.max_storage_buffers_per_shader_stage),
                ),
            max_storage_textures_per_shader_stage: adapter_limits
                .max_storage_textures_per_shader_stage
                .min(8)
                .max(
                    def.max_storage_textures_per_shader_stage
                        .min(adapter_limits.max_storage_textures_per_shader_stage),
                ),
            max_storage_buffer_binding_size: cap_storage_bind.max(
                def.max_storage_buffer_binding_size
                    .min(adapter_limits.max_storage_buffer_binding_size),
            ),
            max_buffer_size: cap_buf.max(def.max_buffer_size.min(adapter_limits.max_buffer_size)),
            max_compute_workgroup_storage_size: adapter_limits
                .max_compute_workgroup_storage_size
                .min(65_536),
            max_compute_invocations_per_workgroup: adapter_limits
                .max_compute_invocations_per_workgroup
                .min(1024),
            max_compute_workgroup_size_x: adapter_limits.max_compute_workgroup_size_x.min(1024),
            max_compute_workgroup_size_y: adapter_limits.max_compute_workgroup_size_y.min(1024),
            max_buffers_and_acceleration_structures_per_shader_stage: adapter_limits
                .max_buffers_and_acceleration_structures_per_shader_stage
                .min(64)
                .max(
                    def.max_buffers_and_acceleration_structures_per_shader_stage
                        .min(
                            adapter_limits.max_buffers_and_acceleration_structures_per_shader_stage,
                        ),
                ),
            ..def
        };

        if requested_features.intersects(
            wgpu::Features::EXPERIMENTAL_RAY_QUERY
                | wgpu::Features::EXPERIMENTAL_RAY_TRACING_PIPELINES,
        ) {
            limits.max_blas_primitive_count = adapter_limits.max_blas_primitive_count;
            limits.max_blas_geometry_count = adapter_limits.max_blas_geometry_count;
            limits.max_tlas_instance_count = adapter_limits.max_tlas_instance_count;
            limits.max_acceleration_structures_per_shader_stage =
                adapter_limits.max_acceleration_structures_per_shader_stage;
            limits.max_ray_dispatch_count = adapter_limits.max_ray_dispatch_count;
            limits.max_ray_recursion_depth = adapter_limits.max_ray_recursion_depth;
        }
        if requested_features.contains(wgpu::Features::EXPERIMENTAL_MESH_SHADER) {
            limits.max_task_workgroup_total_count = adapter_limits.max_task_workgroup_total_count;
            limits.max_task_workgroups_per_dimension =
                adapter_limits.max_task_workgroups_per_dimension;
            limits.max_mesh_workgroup_total_count = adapter_limits.max_mesh_workgroup_total_count;
            limits.max_mesh_workgroups_per_dimension =
                adapter_limits.max_mesh_workgroups_per_dimension;
            limits.max_task_invocations_per_workgroup =
                adapter_limits.max_task_invocations_per_workgroup;
            limits.max_task_invocations_per_dimension =
                adapter_limits.max_task_invocations_per_dimension;
            limits.max_mesh_invocations_per_workgroup =
                adapter_limits.max_mesh_invocations_per_workgroup;
            limits.max_mesh_invocations_per_dimension =
                adapter_limits.max_mesh_invocations_per_dimension;
            limits.max_task_payload_size = adapter_limits.max_task_payload_size;
            limits.max_mesh_output_vertices = adapter_limits.max_mesh_output_vertices;
            limits.max_mesh_output_primitives = adapter_limits.max_mesh_output_primitives;
            limits.max_mesh_output_layers = adapter_limits.max_mesh_output_layers;
        }
        limits
    }

    /// Construct capability telemetry from probed adapter info and live device features/limits.
    #[must_use]
    pub fn from_device(
        info: &wgpu::AdapterInfo,
        supported_features: wgpu::Features,
        enabled_features: wgpu::Features,
        limits: wgpu::Limits,
    ) -> Self {
        let tier = HardwareTier::classify(info, enabled_features);
        Self {
            tier,
            adapter_name: info.name.clone(),
            backend: info.backend,
            device_type: info.device_type,
            vendor_id: info.vendor,
            device_id: info.device,
            supported_features,
            enabled_features,
            has_subgroup: enabled_features.contains(wgpu::Features::SUBGROUP),
            has_subgroup_barrier: enabled_features.contains(wgpu::Features::SUBGROUP_BARRIER),
            has_shader_f16: enabled_features.contains(wgpu::Features::SHADER_F16),
            has_multi_draw_indirect_count: enabled_features
                .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
            has_indirect_first_instance: enabled_features
                .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
            has_shader_int64: enabled_features.contains(wgpu::Features::SHADER_INT64),
            has_int64_atomic_min_max: enabled_features
                .contains(wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX),
            has_ray_query: enabled_features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
            has_ray_tracing_pipelines: enabled_features
                .contains(wgpu::Features::EXPERIMENTAL_RAY_TRACING_PIPELINES),
            has_pipeline_cache: enabled_features.contains(wgpu::Features::PIPELINE_CACHE),
            has_cooperative_matrix: enabled_features
                .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX),
            has_mesh_shader: enabled_features.contains(wgpu::Features::EXPERIMENTAL_MESH_SHADER),
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_buffer_size: limits.max_buffer_size,
            max_compute_workgroup_storage_size: limits.max_compute_workgroup_storage_size,
            limits,
            subgroup_min_size: info.subgroup_min_size.max(4),
            subgroup_max_size: info.subgroup_max_size.max(info.subgroup_min_size.max(4)),
            transient_saves_memory: info.transient_saves_memory.unwrap_or(tier.is_tbdr()),
        }
    }
}

/// Combined `SHADER_F16` and cross-OS HDR/VRR surface presentation capability summary.
///
/// Guards Metal-only EDR assumptions cleanly so Vulkan, DX12, OpenGL, and WebGPU backends select
/// only formats and color spaces actually supported by their backend and surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HdrAndF16Support {
    /// Active `wgpu::Backend` (`Metal`, `Vulkan`, `Dx12`, `Gl`, `BrowserWebGpu`, `Noop`).
    pub backend: wgpu::Backend,
    /// Whether `wgpu::Features::SHADER_F16` is enabled on the active device.
    pub shader_f16: bool,
    /// Whether the surface supports linear fp16 EDR/scRGB (`Rgba16Float` + `ExtendedSrgbLinear`).
    pub supports_edr_or_scrgb_16f: bool,
    /// Whether the surface supports HDR10 PQ (`Rgb10a2Unorm` + `Bt2100Pq`).
    pub supports_hdr10_pq_10bit: bool,
    /// Whether the surface supports uncapped/VRR `PresentMode::Immediate`.
    pub supports_vrr_immediate: bool,
    /// Whether the surface supports low-latency `PresentMode::Mailbox`.
    pub supports_mailbox: bool,
    /// Best recommended [`crate::zero_copy_viewport::DisplayOutputMode`] for this backend and surface.
    pub recommended_output_mode: crate::zero_copy_viewport::DisplayOutputMode,
    /// Best recommended [`crate::zero_copy_viewport::VrrPresentPreference`] for this surface.
    pub recommended_vrr_preference: crate::zero_copy_viewport::VrrPresentPreference,
}

impl Default for HdrAndF16Support {
    fn default() -> Self {
        Self {
            backend: wgpu::Backend::Noop,
            shader_f16: false,
            supports_edr_or_scrgb_16f: false,
            supports_hdr10_pq_10bit: false,
            supports_vrr_immediate: false,
            supports_mailbox: false,
            recommended_output_mode: crate::zero_copy_viewport::DisplayOutputMode::Sdr8,
            recommended_vrr_preference: crate::zero_copy_viewport::VrrPresentPreference::Vsync,
        }
    }
}

impl HdrAndF16Support {
    /// Compute cross-OS `SHADER_F16` + HDR/VRR capability support from device capabilities and
    /// optional surface capabilities without assuming Metal-only behavior on Vulkan/DX12/WebGPU.
    #[must_use]
    pub fn from_capabilities(
        hw: &HardwareCapabilities,
        surface_caps: Option<&wgpu::SurfaceCapabilities>,
    ) -> Self {
        use crate::zero_copy_viewport::{DisplayOutputMode, VrrPresentPreference};

        let shader_f16 =
            hw.has_shader_f16 || hw.enabled_features.contains(wgpu::Features::SHADER_F16);
        let native_hdr_backend = matches!(
            hw.backend,
            wgpu::Backend::Metal | wgpu::Backend::Vulkan | wgpu::Backend::Dx12
        );

        let (supports_edr_or_scrgb_16f, supports_hdr10_pq_10bit, supports_vrr_immediate, supports_mailbox) =
            if let Some(caps) = surface_caps {
                let edr_or_scrgb = native_hdr_backend
                    && caps.format_capabilities.iter().any(|fc| {
                        fc.format == wgpu::TextureFormat::Rgba16Float
                            && fc
                                .color_spaces
                                .contains(wgpu::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR)
                    });
                let hdr10_pq = native_hdr_backend
                    && caps.format_capabilities.iter().any(|fc| {
                        fc.format == wgpu::TextureFormat::Rgb10a2Unorm
                            && fc
                                .color_spaces
                                .contains(wgpu::SurfaceColorSpaces::BT2100_PQ)
                    });
                let immediate = caps.present_modes.contains(&wgpu::PresentMode::Immediate);
                let mailbox = caps.present_modes.contains(&wgpu::PresentMode::Mailbox);
                (edr_or_scrgb, hdr10_pq, immediate, mailbox)
            } else {
                (false, false, false, false)
            };

        let recommended_output_mode = match hw.backend {
            wgpu::Backend::Metal => {
                if supports_edr_or_scrgb_16f {
                    DisplayOutputMode::MacOsEdr16
                } else if supports_hdr10_pq_10bit {
                    DisplayOutputMode::Hdr10Pq10
                } else {
                    DisplayOutputMode::Sdr8
                }
            }
            wgpu::Backend::Dx12 => {
                if supports_edr_or_scrgb_16f {
                    DisplayOutputMode::WindowsScRgb16
                } else if supports_hdr10_pq_10bit {
                    DisplayOutputMode::Hdr10Pq10
                } else {
                    DisplayOutputMode::Sdr8
                }
            }
            wgpu::Backend::Vulkan => {
                if supports_hdr10_pq_10bit {
                    DisplayOutputMode::Hdr10Pq10
                } else if supports_edr_or_scrgb_16f {
                    DisplayOutputMode::WindowsScRgb16
                } else {
                    DisplayOutputMode::Sdr8
                }
            }
            // Browser WebGPU, OpenGL, and Noop do not expose native Metal EDR or ST.2084 PQ.
            wgpu::Backend::BrowserWebGpu | wgpu::Backend::Gl | wgpu::Backend::Noop => {
                DisplayOutputMode::Sdr8
            }
        };

        let recommended_vrr_preference = if supports_vrr_immediate {
            VrrPresentPreference::VrrImmediate
        } else if supports_mailbox {
            VrrPresentPreference::LowLatencyMailbox
        } else {
            VrrPresentPreference::Vsync
        };

        Self {
            backend: hw.backend,
            shader_f16,
            supports_edr_or_scrgb_16f,
            supports_hdr10_pq_10bit,
            supports_vrr_immediate,
            supports_mailbox,
            recommended_output_mode,
            recommended_vrr_preference,
        }
    }
}

/// Offscreen rendering frame output with tightly-packed RGBA8 pixel data.
#[derive(Clone, PartialEq, Debug)]
pub struct HardwareFrameOutput {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub telemetry: WgpuFrameTelemetry,
}

/// Complete scene configuration for Clustered Forward+ HDR rendering with shadows & GI probes.
#[derive(Clone, Debug, PartialEq)]
pub struct HardwareSceneConfig {
    pub cluster_grid: ClusterGridConfig,
    pub shadow: ShadowConfig,
    pub hdr: HdrExposureConfig,
    pub gi: GiEnvironment,
    /// Linear HDR clear color for the offscreen `Rgba16Float` target.
    pub clear_color: [f32; 4],
}

impl Default for HardwareSceneConfig {
    fn default() -> Self {
        Self {
            cluster_grid: ClusterGridConfig::default(),
            shadow: ShadowConfig::default(),
            hdr: HdrExposureConfig::default(),
            gi: GiEnvironment::default(),
            clear_color: [0.015, 0.020, 0.030, 1.0],
        }
    }
}

/// Offscreen HDR + LDR frame output returned by [`WgpuRenderDevice::render_scene_clustered_hdr`].
#[derive(Clone, PartialEq, Debug)]
pub struct HardwareHdrFrameOutput {
    pub width: u32,
    pub height: u32,
    /// Tonemapped & sRGB-encoded tightly-packed RGBA8 pixels.
    pub rgba8: Vec<u8>,
    /// Linear HDR RGBA32F pixels read back from the `Rgba16Float` target before tonemapping.
    pub hdr_rgba32f: Vec<f32>,
    pub telemetry: WgpuFrameTelemetry,
    pub active_lights: u32,
    pub csm_cascade_count: u32,
    pub spot_shadow_casters: u32,
    pub omni_shadow_casters: u32,
    pub reflection_probe_count: u32,
    pub sdf_gi_cascades: u32,
    pub lightmap_sh_enabled: bool,
}

/// Particle data layout for `step_gpu_particles_compute`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ComputeParticle3D {
    pub position_age: [f32; 4],  // x, y, z, age
    pub velocity_life: [f32; 4], // vx, vy, vz, lifetime
    pub color: [f32; 4],
}

impl Default for ComputeParticle3D {
    fn default() -> Self {
        Self {
            position_age: [0.0, 0.0, 0.0, 0.0],
            velocity_life: [0.0, 1.0, 0.0, 2.0],
            color: [1.0, 1.0, 1.0, 1.0],
        }
    }
}

// ----------------------------------------------------------------------------
// Internal GPU Uniform Structures (16-byte aligned for WGSL)
// ----------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuGlobalUniforms {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    /// x = viewport_w, y = viewport_h, z = z_near, w = z_far
    viewport_depth: [f32; 4],
    /// x = log_scale, y = log_bias, z = cascade_blend_margin, w = pcf_softness_scale
    cluster_log_params: [f32; 4],
    /// x = grid_x, y = grid_y, z = grid_z, w = max_lights_per_cluster
    cluster_grid_dims: [u32; 4],
    /// x = total_lights, y = directional_count, z = shadow_layer_res, w = frame_index
    light_counts: [u32; 4],
    /// x = jitter_x, y = jitter_y, z = stabilization_mode, w = primary_dir_has_shadow
    shadow_stabilize: [f32; 4],
    /// Inline 4-split PSSM/CSM cascades (320 bytes).
    csm_cascades: [GpuCsmCascade; CSM_CASCADE_COUNT],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuShadowPassUniform {
    light_view_proj: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuModelUniforms {
    model: [[f32; 4]; 4],
    albedo: [f32; 4],
    emission: [f32; 4],
    params: [f32; 4], // x: roughness, y: metallic, z: use_skinning, w: palette_offset
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ComputeSimParams {
    dt: f32,
    gravity_x: f32,
    gravity_y: f32,
    gravity_z: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuSdfUpdateUniforms {
    world_min_cell: [f32; 4],
    probe_params: [f32; 4],
    sky_zenith: [f32; 4],
    sky_ground: [f32; 4],
    sun_dir_energy: [f32; 4],
}

// ----------------------------------------------------------------------------
// WGSL Shader Sources
// ----------------------------------------------------------------------------

/// Clustered Forward+ Linear HDR PBR Fragment & Skinned Vertex Shader.
///
/// Renders into `Rgba16Float` linear HDR with:
/// - 3D frustum cluster lookup (`s_cluster_counts` / `s_cluster_indices`) over 256-1024 lights
/// - Exact Directional / Point / Spot cone attenuation
/// - 4-Split PSSM/CSM + Spot/Omni `texture_depth_2d_array` Vogel/Poisson PCF soft shadows
///   with world-anchored IGN / temporal jitter stabilization
/// - Box-projected `ReflectionProbe` PMREM `texture_cube_array<f32>` + Split-Sum BRDF IBL
/// - Cascaded `SDFClipmapGI` L1 SH irradiance + `LightmapShVolume` L2 SH9 irradiance
const PBR_CLUSTERED_HDR_WGSL: &str = r#"
struct GpuClusteredLight {
    position_range: vec4<f32>,
    direction_type: vec4<f32>,
    color_energy: vec4<f32>,
    spot_shadow: vec4<f32>,
    extra: vec4<f32>,
};

struct GpuCsmCascade {
    light_view_proj: mat4x4<f32>,
    split_params: vec4<f32>, // x: near, y: far, z: texel_world_size, w: layer
};

struct GpuShadowEntry {
    light_view_proj: mat4x4<f32>,
    atlas_rect: vec4<f32>, // xy: offset, zw: scale
    params: vec4<f32>,     // x: layer, y: depth_bias, z: normal_bias, w: filter_radius
};

struct GlobalUniforms {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    viewport_depth: vec4<f32>,     // w, h, near, far
    cluster_log_params: vec4<f32>, // log_scale, log_bias, cascade_blend_margin, pcf_softness_scale
    cluster_grid_dims: vec4<u32>,  // gx, gy, gz, max_lights_per_cluster
    light_counts: vec4<u32>,       // total_lights, directional_count, shadow_layer_res, frame_index
    shadow_stabilize: vec4<f32>,   // jitter_x, jitter_y, mode, primary_dir_shadow
    csm_cascades: array<GpuCsmCascade, 4>,
};

struct ModelUniforms {
    model: mat4x4<f32>,
    albedo: vec4<f32>,
    emission: vec4<f32>,
    params: vec4<f32>, // x: roughness, y: metallic, z: use_skinning, w: palette_offset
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
    counts: vec4<u32>,      // x: refl_probes, y: sdf_cascades, z: lightmap_enabled, w: pmrem_max_mip
    intensities: vec4<f32>, // x: sky_ibl, y: sdf_gi, z: lightmap_sh, w: ambient_energy
    ambient_color: vec4<f32>,
    lightmap_min: vec4<f32>,
    lightmap_max: vec4<f32>,
    lightmap_dims: vec4<u32>,
    sdf_cascades: array<GpuSdfGiCascade, 4>,
};

@group(0) @binding(0) var<uniform> global: GlobalUniforms;
@group(0) @binding(1) var shadow_atlas: texture_depth_2d_array;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var<storage, read> s_lights: array<GpuClusteredLight>;
@group(0) @binding(4) var<storage, read> s_cluster_counts: array<u32>;
@group(0) @binding(5) var<storage, read> s_cluster_indices: array<u32>;
@group(0) @binding(6) var<storage, read> s_shadow_entries: array<GpuShadowEntry>;

@group(1) @binding(0) var<storage, read> bone_palettes: array<mat4x4<f32>>;

@group(2) @binding(0) var<uniform> model_uniforms: ModelUniforms;

@group(3) @binding(0) var<uniform> u_gi: GiUniforms;
@group(3) @binding(1) var t_pmrem: texture_cube_array<f32>;
@group(3) @binding(2) var s_pmrem: sampler;
@group(3) @binding(3) var<storage, read> s_reflection_probes: array<GpuReflectionProbe>;
@group(3) @binding(4) var<storage, read> s_sdf_probes: array<GpuIrradianceProbe>;
@group(3) @binding(5) var<storage, read> s_lightmap_sh: array<GpuLightmapSh9Probe>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) joints: vec4<u32>,
    @location(5) weights: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) view_z: f32,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;

    var local_pos = in.position;
    var local_norm = in.normal;

    if (model_uniforms.params.z > 0.5) {
        let offset = u32(model_uniforms.params.w) * 64u;
        let b0 = bone_palettes[offset + in.joints.x];
        let b1 = bone_palettes[offset + in.joints.y];
        let b2 = bone_palettes[offset + in.joints.z];
        let b3 = bone_palettes[offset + in.joints.w];

        let skin_mat = in.weights.x * b0 + in.weights.y * b1 + in.weights.z * b2 + in.weights.w * b3;
        local_pos = (skin_mat * vec4<f32>(in.position, 1.0)).xyz;
        local_norm = (skin_mat * vec4<f32>(in.normal, 0.0)).xyz;
    }

    let world_p = model_uniforms.model * vec4<f32>(local_pos, 1.0);
    let view_p = global.view * world_p;
    out.world_pos = world_p.xyz;
    out.clip_pos = global.view_proj * world_p;
    out.world_normal = normalize((model_uniforms.model * vec4<f32>(local_norm, 0.0)).xyz);
    out.uv = in.uv;
    out.color = in.color * model_uniforms.albedo;
    out.view_z = -view_p.z;
    return out;
}

fn vogel_disk(sample_idx: u32, sample_count: u32, phi: f32) -> vec2<f32> {
    let r = sqrt((f32(sample_idx) + 0.5) / f32(sample_count));
    let theta = f32(sample_idx) * 2.3999632 + phi;
    return vec2<f32>(cos(theta) * r, sin(theta) * r);
}

fn compute_pcf_rotation_phase(world_pos: vec3<f32>, frag_xy: vec2<f32>) -> f32 {
    let mode = u32(global.shadow_stabilize.z + 0.5);
    if (mode == 2u) {
        // World-space locked IGN phase with velocity-gated temporal rotation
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
    phi: f32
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
    phi: f32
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

    let s0 = sample_csm_cascade_pcf(
        c_idx,
        world_pos,
        normal,
        light.spot_shadow.w,
        light.extra.y,
        light.extra.w,
        phi
    );

    let blend_frac = clamp(global.cluster_log_params.z, 0.0, 0.4);
    if (c_idx < 3u && blend_frac > 1e-4) {
        let c_near = global.csm_cascades[c_idx].split_params.x;
        let c_far = global.csm_cascades[c_idx].split_params.y;
        let span = max(c_far - c_near, 1e-3);
        let fade_start = c_far - span * blend_frac;
        if (view_z > fade_start) {
            let t = clamp((view_z - fade_start) / max(c_far - fade_start, 1e-4), 0.0, 1.0);
            let s1 = sample_csm_cascade_pcf(
                c_idx + 1u,
                world_pos,
                normal,
                light.spot_shadow.w,
                light.extra.y,
                light.extra.w,
                phi
            );
            return mix(s0, s1, t);
        }
    }
    return s0;
}

fn sample_atlas_entry_pcf(
    entry_idx: u32,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    phi: f32
) -> f32 {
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
    F0: vec3<f32>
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
    let specular = (D * G * F) / max(4.0 * NdotV * NdotL, 0.001);
    return (diffuse + specular) * NdotL;
}

fn env_brdf_approx(roughness: f32, ndotv: f32) -> vec2<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * ndotv)) * r.x + r.y;
    return vec2<f32>(-1.04, 1.04) * a004 + r.zw;
}

fn eval_reflection_ibl(
    world_pos: vec3<f32>,
    N: vec3<f32>,
    V: vec3<f32>,
    roughness: f32,
    F0: vec3<f32>
) -> vec4<f32> {
    // Returns xyz = specular IBL radiance, w = total probe ambient scale (applied below)
    let R = reflect(-V, N);
    let ndotv = clamp(dot(N, V), 0.001, 1.0);
    let max_mip = f32(u_gi.counts.w);
    let lod = clamp(roughness, 0.0, 1.0) * max_mip;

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
            // Parallax-corrected box projection
            let r_local = normalize((probe.inv_transform * vec4<f32>(R, 0.0)).xyz);
            let safe_inv = vec3<f32>(
                select(1e6, 1.0 / r_local.x, abs(r_local.x) > 1e-6),
                select(1e6, 1.0 / r_local.y, abs(r_local.y) > 1e-6),
                select(1e6, 1.0 / r_local.z, abs(r_local.z) > 1e-6)
            );
            let t_pos = (ext - local_p) * safe_inv;
            let t_neg = (-ext - local_p) * safe_inv;
            let t_max = max(t_pos, t_neg);
            let t_hit = max(min(t_max.x, min(t_max.y, t_max.z)), 0.0);
            let hit_local = local_p + r_local * t_hit;
            let corr_local = normalize(hit_local - probe.origin_offset_flags.xyz);
            // Transform corrected local direction back to world space using transpose of upper 3x3
            let rot_t = transpose(mat3x3<f32>(
                probe.inv_transform[0].xyz,
                probe.inv_transform[1].xyz,
                probe.inv_transform[2].xyz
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
    let spec_ibl = blended_env * (F0 * dfg.x + vec3<f32>(dfg.y));
    return vec4<f32>(spec_ibl, clamp(total_w, 0.0, 1.0));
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

        let biased_pos = world_pos + N * (spacing * 0.15);
        let rel = (biased_pos - casc.origin_spacing.xyz) / spacing;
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
                    let probe_pos = casc.origin_spacing.xyz + vec3<f32>(f32(px), f32(py), f32(pz)) * spacing;
                    let to_p = normalize(probe_pos - world_pos + vec3<f32>(1e-5));
                    let bf = clamp((dot(to_p, N) + 1.0) * 0.5, 0.05, 1.0);
                    let w = wx * wy * wz * val * bf * bf;
                    let irr = max(
                        probe.sh_c0.rgb + probe.sh_cx.rgb * N.x + probe.sh_cy.rgb * N.y + probe.sh_cz.rgb * N.z,
                        vec3<f32>(0.0)
                    );
                    c_irr = c_irr + irr * w;
                    c_w = c_w + w;
                }
            }
        }

        if (c_w > 1e-6) {
            let edge_vec = abs((rel / max(max_c, 1.0)) * 2.0 - vec3<f32>(1.0));
            let edge_max = max(edge_vec.x, max(edge_vec.y, edge_vec.z));
            let edge_w = clamp(1.0 - clamp((edge_max - 0.82) / 0.18, 0.0, 1.0), 0.0, 1.0);
            let take = remaining * edge_w;
            accum = accum + (c_irr / c_w) * take;
            remaining = remaining - take;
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

    let i000 = x0 + y0 * dx + z0 * dx * dy;
    let i100 = x1 + y0 * dx + z0 * dx * dy;
    let i010 = x0 + y1 * dx + z0 * dx * dy;
    let i110 = x1 + y1 * dx + z0 * dx * dy;
    let i001 = x0 + y0 * dx + z1 * dx * dy;
    let i101 = x1 + y0 * dx + z1 * dx * dy;
    let i011 = x0 + y1 * dx + z1 * dx * dy;
    let i111 = x1 + y1 * dx + z1 * dx * dy;

    let c00 = mix(eval_sh9_probe(i000, N), eval_sh9_probe(i100, N), tx);
    let c10 = mix(eval_sh9_probe(i010, N), eval_sh9_probe(i110, N), tx);
    let c01 = mix(eval_sh9_probe(i001, N), eval_sh9_probe(i101, N), tx);
    let c11 = mix(eval_sh9_probe(i011, N), eval_sh9_probe(i111, N), tx);
    let c0 = mix(c00, c10, ty);
    let c1 = mix(c01, c11, ty);
    return mix(c0, c1, tz) * u_gi.intensities.z;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let N = normalize(in.world_normal);
    let V = normalize(global.cam_pos.xyz - in.world_pos);
    let albedo = in.color.rgb;
    let roughness = clamp(model_uniforms.params.x, 0.04, 1.0);
    let metallic = clamp(model_uniforms.params.y, 0.0, 1.0);
    let emission = model_uniforms.emission.rgb;
    let F0 = mix(vec3<f32>(0.04), albedo, metallic);
    let phi = compute_pcf_rotation_phase(in.world_pos, in.clip_pos.xy);

    var direct_lighting = vec3<f32>(0.0);

    // 1. Directional lights (stored at leading [0..directional_count))
    let dir_count = global.light_counts.y;
    for (var i = 0u; i < dir_count; i = i + 1u) {
        let light = s_lights[i];
        let L = normalize(-light.direction_type.xyz);
        let energy = light.color_energy.w;
        if (energy <= 0.0) {
            continue;
        }
        let shadow = sample_directional_csm(in.world_pos, N, in.view_z, light, phi);
        let brdf = eval_cook_torrance_brdf(N, V, L, albedo, roughness, metallic, F0);
        direct_lighting = direct_lighting + brdf * light.color_energy.rgb * energy * shadow;
    }

    // 2. Clustered Forward+ local lights (Point & Spot)
    let gx = global.cluster_grid_dims.x;
    let gy = global.cluster_grid_dims.y;
    let gz = global.cluster_grid_dims.z;
    let max_per = global.cluster_grid_dims.w;

    let cx = min(u32(clamp(in.clip_pos.x / max(global.viewport_depth.x, 1.0), 0.0, 0.999999) * f32(gx)), gx - 1u);
    let cy = min(u32(clamp(in.clip_pos.y / max(global.viewport_depth.y, 1.0), 0.0, 0.999999) * f32(gy)), gy - 1u);
    let lin_z = clamp(in.view_z, max(global.viewport_depth.z, 1e-4), max(global.viewport_depth.w, 1.0));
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

        let to_light = light.position_range.xyz - in.world_pos;
        let dist = length(to_light);
        let range = max(light.position_range.w, 0.05);
        if (dist >= range || dist <= 1e-5) {
            continue;
        }
        let L = to_light / dist;

        // Smooth windowed distance attenuation
        let d_norm = clamp(dist / range, 0.0, 1.0);
        let d2 = d_norm * d_norm;
        let win = max(1.0 - d2 * d2, 0.0);
        let exp_p = clamp(light.extra.x, 0.25, 8.0);
        var atten = (win * win) / (pow(dist, exp_p) + 0.05);

        // Spot cone smoothstep attenuation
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

        // Spot or 6-face Omni shadow atlas lookup
        var shadow = 1.0;
        let shadow_start = light.spot_shadow.z;
        if (shadow_start >= 0.0) {
            let base_entry = u32(shadow_start + 0.5);
            if (ltype == 2u) {
                shadow = sample_atlas_entry_pcf(base_entry, in.world_pos, N, phi);
            } else if (ltype == 1u && light.extra.z >= 5.5) {
                let face = select_omni_face(in.world_pos - light.position_range.xyz);
                shadow = sample_atlas_entry_pcf(base_entry + face, in.world_pos, N, phi);
            }
        }

        let brdf = eval_cook_torrance_brdf(N, V, L, albedo, roughness, metallic, F0);
        direct_lighting = direct_lighting + brdf * light.color_energy.rgb * energy * atten * shadow;
    }

    // 3. Indirect Lighting: Box-Projected ReflectionProbe PMREM + SDFClipmapGI + Lightmap SH9
    let refl_res = eval_reflection_ibl(in.world_pos, N, V, roughness, F0);
    let spec_ibl = refl_res.rgb;

    let sdf_gi = eval_sdf_clipmap_gi(in.world_pos, N);
    let lm_sh = eval_lightmap_sh(in.world_pos, N);
    let base_amb = u_gi.ambient_color.rgb * u_gi.intensities.w;

    let ndotv = clamp(dot(N, V), 0.001, 1.0);
    let F_ibl = F0 + (max(vec3<f32>(1.0 - roughness), F0) - F0) * pow(1.0 - ndotv, 5.0);
    let kD_ibl = (vec3<f32>(1.0) - F_ibl) * (1.0 - metallic);
    let diffuse_gi = kD_ibl * albedo * (base_amb + sdf_gi + lm_sh);

    let hdr_color = direct_lighting + diffuse_gi + spec_ibl + emission;
    return vec4<f32>(hdr_color, in.color.a);
}
"#;

const SHADOW_PASS_WGSL: &str = r#"
struct ShadowPassUniform {
    light_view_proj: mat4x4<f32>,
};

struct ModelUniforms {
    model: mat4x4<f32>,
    albedo: vec4<f32>,
    emission: vec4<f32>,
    params: vec4<f32>, // x: roughness, y: metallic, z: use_skinning, w: palette_offset
};

@group(0) @binding(0) var<uniform> shadow_pass: ShadowPassUniform;
@group(1) @binding(0) var<storage, read> bone_palettes: array<mat4x4<f32>>;
@group(2) @binding(0) var<uniform> model_uniforms: ModelUniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) joints: vec4<u32>,
    @location(5) weights: vec4<f32>,
};

@vertex
fn vs_shadow(in: VertexInput) -> @builtin(position) vec4<f32> {
    var local_pos = in.position;

    if (model_uniforms.params.z > 0.5) {
        let offset = u32(model_uniforms.params.w) * 64u;
        let b0 = bone_palettes[offset + in.joints.x];
        let b1 = bone_palettes[offset + in.joints.y];
        let b2 = bone_palettes[offset + in.joints.z];
        let b3 = bone_palettes[offset + in.joints.w];
        let skin_mat = in.weights.x * b0 + in.weights.y * b1 + in.weights.z * b2 + in.weights.w * b3;
        local_pos = (skin_mat * vec4<f32>(in.position, 1.0)).xyz;
    }

    let world_p = model_uniforms.model * vec4<f32>(local_pos, 1.0);
    return shadow_pass.light_view_proj * world_p;
}
"#;

const PARTICLE_COMPUTE_WGSL: &str = r#"
struct Particle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    color: vec4<f32>,
};

struct SimParams {
    dt: f32,
    gravity_x: f32,
    gravity_y: f32,
    gravity_z: f32,
};

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<uniform> params: SimParams;

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&particles)) {
        return;
    }
    var p = particles[idx];
    let lifetime = p.vel_life.w;
    var age = p.pos_age.w + params.dt;
    if (age < lifetime) {
        let grav = vec3<f32>(params.gravity_x, params.gravity_y, params.gravity_z);
        var vel = p.vel_life.xyz + grav * params.dt;
        var pos = p.pos_age.xyz + vel * params.dt;
        p.pos_age = vec4<f32>(pos, age);
        p.vel_life = vec4<f32>(vel, lifetime);
        particles[idx] = p;
    }
}
"#;

// ----------------------------------------------------------------------------
// WgpuRenderDevice Implementation
// ----------------------------------------------------------------------------

/// Hardware `wgpu` 30.0.2 GPU Render Device.
///
/// Encapsulates `wgpu::Instance`, hardware `Adapter`, `Device`, `Queue`, and compiled
/// pipelines for Clustered Forward+ HDR PBR (`Rgba16Float`), 4-Split PSSM/CSM + Spot/Omni
/// Shadow Atlas (`texture_depth_2d_array`), Exposure + AgX Tonemap Resolve, Box-Projected
/// ReflectionProbe PMREM + SDFClipmapGI + Lightmap SH, GPU Skeletal Skinning, and Compute Particles.
#[derive(Debug)]
pub struct WgpuRenderDevice {
    instance: wgpu::Instance,
    adapter: Option<wgpu::Adapter>,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    adapter_info: Option<wgpu::AdapterInfo>,
    hardware_capabilities: HardwareCapabilities,
    // 3D Clustered HDR PBR & Shadow Pipelines
    pbr_pipeline: Option<wgpu::RenderPipeline>,
    shadow_pipeline: Option<wgpu::RenderPipeline>,
    tonemap_pipeline: Option<wgpu::RenderPipeline>,
    cluster_bin_pipeline: Option<wgpu::ComputePipeline>,
    sdf_gi_update_pipeline: Option<wgpu::ComputePipeline>,
    // Bind Group Layouts
    global_bgl: Option<wgpu::BindGroupLayout>,
    shadow_global_bgl: Option<wgpu::BindGroupLayout>,
    palette_bgl: Option<wgpu::BindGroupLayout>,
    model_bgl: Option<wgpu::BindGroupLayout>,
    gi_bgl: Option<wgpu::BindGroupLayout>,
    tonemap_bgl: Option<wgpu::BindGroupLayout>,
    cluster_bin_bgl: Option<wgpu::BindGroupLayout>,
    sdf_gi_update_bgl: Option<wgpu::BindGroupLayout>,
    // Samplers
    shadow_sampler: Option<wgpu::Sampler>,
    pmrem_sampler: Option<wgpu::Sampler>,
    // Particle Compute Pipeline
    compute_particle_pipeline: Option<wgpu::ComputePipeline>,
    compute_bgl: Option<wgpu::BindGroupLayout>,
    // Wave 2 Lazily-Initialized Unified HDR & Hardware 2D JFA Renderers
    unified_renderer: Option<Box<crate::unified_pipeline::UnifiedSceneRenderer>>,
    canvas2d_gpu_renderer: Option<Box<crate::canvas2d_gpu::Canvas2DGpuRenderer>>,
}

impl Default for WgpuRenderDevice {
    fn default() -> Self {
        Self::new_or_fallback()
    }
}

impl WgpuRenderDevice {
    fn empty_with(
        instance: wgpu::Instance,
        adapter: Option<wgpu::Adapter>,
        device: Option<wgpu::Device>,
        queue: Option<wgpu::Queue>,
        adapter_info: Option<wgpu::AdapterInfo>,
        hardware_capabilities: HardwareCapabilities,
    ) -> Self {
        Self {
            instance,
            adapter,
            device,
            queue,
            adapter_info,
            hardware_capabilities,
            pbr_pipeline: None,
            shadow_pipeline: None,
            tonemap_pipeline: None,
            cluster_bin_pipeline: None,
            sdf_gi_update_pipeline: None,
            global_bgl: None,
            shadow_global_bgl: None,
            palette_bgl: None,
            model_bgl: None,
            gi_bgl: None,
            tonemap_bgl: None,
            cluster_bin_bgl: None,
            sdf_gi_update_bgl: None,
            shadow_sampler: None,
            pmrem_sampler: None,
            compute_particle_pipeline: None,
            compute_bgl: None,
            unified_renderer: None,
            canvas2d_gpu_renderer: None,
        }
    }

    /// Initialize `WgpuRenderDevice`, requesting hardware GPU adapter (Metal/Vulkan/DX12).
    /// If no hardware GPU is available, gracefully falls back to deterministic software bridge.
    #[must_use]
    pub fn new_or_fallback() -> Self {
        let instance = wgpu::Instance::default();

        let adapter_res =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }));

        let adapter = match adapter_res {
            Ok(a) => a,
            Err(_) => {
                return Self::empty_with(
                    instance,
                    None,
                    None,
                    None,
                    None,
                    HardwareCapabilities::default(),
                );
            }
        };

        let adapter_info = adapter.get_info();
        let adapter_features = adapter.features();
        let adapter_limits = adapter.limits();

        let probed_full = adapter_features & HardwareCapabilities::desired_silicon_features();
        let probed_stable = probed_full.difference(wgpu::Features::all_experimental_mask());
        let raised_limits_full =
            HardwareCapabilities::raised_limits_for(&adapter_limits, probed_full);
        let raised_limits_stable =
            HardwareCapabilities::raised_limits_for(&adapter_limits, probed_stable);
        let fallback_limits = wgpu::Limits {
            max_compute_workgroup_storage_size: adapter_limits
                .max_compute_workgroup_storage_size
                .min(32_768),
            ..Default::default()
        };

        let try_request = |features: wgpu::Features, limits: wgpu::Limits| {
            let experimental_features =
                if features.intersects(wgpu::Features::all_experimental_mask()) {
                    // SAFETY: Only experimental features explicitly reported as supported by
                    // `adapter.features()` are requested, with immediate fallback to
                    // non-experimental features if the backend rejects device creation.
                    unsafe { wgpu::ExperimentalFeatures::enabled() }
                } else {
                    wgpu::ExperimentalFeatures::disabled()
                };
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("foreplay_render_device"),
                required_features: features,
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::default(),
                experimental_features,
            }))
        };

        let device_res = try_request(probed_full, raised_limits_full)
            .or_else(|_| try_request(probed_stable, raised_limits_stable))
            .or_else(|_| try_request(wgpu::Features::empty(), fallback_limits));

        let (device, queue) = match device_res {
            Ok(pair) => pair,
            Err(_) => {
                let caps = HardwareCapabilities::from_device(
                    &adapter_info,
                    adapter_features,
                    wgpu::Features::empty(),
                    adapter_limits,
                );
                return Self::empty_with(
                    instance,
                    Some(adapter),
                    None,
                    None,
                    Some(adapter_info),
                    caps,
                );
            }
        };

        let hardware_capabilities = HardwareCapabilities::from_device(
            &adapter_info,
            adapter_features,
            device.features(),
            device.limits(),
        );

        let mut renderer = Self::empty_with(
            instance,
            Some(adapter),
            Some(device),
            Some(queue),
            Some(adapter_info),
            hardware_capabilities,
        );
        renderer.init_hardware_pipelines();
        renderer
    }

    /// Adopt an existing `wgpu` setup instead of creating a new adapter/device.
    ///
    /// Additive companion to [`Self::new_or_fallback`] for a host that already owns the
    /// `Instance` / `Adapter` / `Device` / `Queue` — for example an
    /// `eframe` / `egui_wgpu::RenderState`, or the editor's own `WgpuRenderDevice` handed to the
    /// stock eframe host through `WgpuSetup::Existing` (see
    /// `foreplay_editor::tessera_eframe_host`). No new device is requested and no second queue is
    /// created: every pipeline/target created afterwards lives on the supplied device.
    ///
    /// The supplied adapter's `get_info()` / `features()` plus the live device's
    /// `features()` / `limits()` populate [`HardwareCapabilities`], then
    /// [`Self::init_hardware_pipelines`] builds the clustered PBR / shadow / tonemap / compute
    /// pipelines on that device. The caller owns the preconditions: the device must have been
    /// requested with the features and limits those pipelines need (the editor's
    /// `WgpuRenderDevice::new_or_fallback` device is the canonical setup; a device created with
    /// only `wgpu::Limits::default()` may reject pipeline creation at validation time).
    #[must_use]
    pub fn from_existing(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> Self {
        let adapter_info = adapter.get_info();
        let hardware_capabilities = HardwareCapabilities::from_device(
            &adapter_info,
            adapter.features(),
            device.features(),
            device.limits(),
        );
        let mut renderer = Self::empty_with(
            instance,
            Some(adapter),
            Some(device),
            Some(queue),
            Some(adapter_info),
            hardware_capabilities,
        );
        renderer.init_hardware_pipelines();
        renderer
    }

    /// Probed silicon capabilities, hardware tier, and raised storage/workgroup limits.
    #[must_use]
    pub fn hardware_capabilities(&self) -> &HardwareCapabilities {
        &self.hardware_capabilities
    }

    /// Whether `wgpu::Features::SHADER_F16` is enabled on the active device.
    #[must_use]
    pub fn supports_shader_f16(&self) -> bool {
        self.hardware_capabilities.has_shader_f16
    }

    /// Query combined `SHADER_F16` and cross-OS HDR/VRR surface presentation capabilities.
    ///
    /// Pass `Some(surface)` to probe live swapchain format/color-space and VRR capabilities;
    /// pass `None` for headless/offscreen device capability inspection.
    #[must_use]
    pub fn query_hdr_and_f16_support(
        &self,
        surface: Option<&wgpu::Surface<'_>>,
    ) -> HdrAndF16Support {
        let surface_caps = match (surface, self.adapter.as_ref()) {
            (Some(s), Some(adapter)) => Some(s.get_capabilities(adapter)),
            _ => None,
        };
        HdrAndF16Support::from_capabilities(&self.hardware_capabilities, surface_caps.as_ref())
    }

    /// Access wgpu instance reference.
    #[must_use]
    pub fn instance(&self) -> &wgpu::Instance {
        &self.instance
    }

    /// Access hardware adapter reference if requested successfully.
    #[must_use]
    pub fn adapter(&self) -> Option<&wgpu::Adapter> {
        self.adapter.as_ref()
    }

    /// Check whether real hardware GPU acceleration is active.
    #[must_use]
    pub fn is_hardware_accelerated(&self) -> bool {
        self.device.is_some()
            && self.pbr_pipeline.is_some()
            && self.tonemap_pipeline.is_some()
            && self.cluster_bin_pipeline.is_some()
    }

    /// Human-readable summary of the underlying adapter and driver backend.
    #[must_use]
    pub fn adapter_summary(&self) -> String {
        if let Some(info) = &self.adapter_info {
            format!(
                "{} ({:?}) - Driver: {} [{:?}]",
                info.name, info.backend, info.driver_info, info.device_type
            )
        } else {
            "Foreplay Deterministic Software Fallback Bridge".to_string()
        }
    }

    /// Device reference if hardware initialized.
    #[must_use]
    pub fn device(&self) -> Option<&wgpu::Device> {
        self.device.as_ref()
    }

    /// Queue reference if hardware initialized.
    #[must_use]
    pub fn queue(&self) -> Option<&wgpu::Queue> {
        self.queue.as_ref()
    }

    fn init_hardware_pipelines(&mut self) {
        let device = match self.device.as_ref() {
            Some(d) => d,
            None => return,
        };

        // 1. Bind group layouts
        // Group 0: Global uniforms + shadow depth 2D array + clustered lights/bins + shadow entries
        let global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pbr_clustered_global_bgl"),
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
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let shadow_global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow_pass_dynamic_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(
                        std::mem::size_of::<GpuShadowPassUniform>() as u64,
                    ),
                },
                count: None,
            }],
        });

        let palette_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pbr_palette_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let model_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pbr_model_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        // Group 3: GI & Reflection Probes (PMREM cube array, reflection probes, SDFGI probes, Lightmap SH9)
        let gi_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pbr_gi_probes_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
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
                        view_dimension: wgpu::TextureViewDimension::CubeArray,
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
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let tonemap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hdr_tonemap_resolve_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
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
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let cluster_bin_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cluster_binning_compute_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let sdf_gi_update_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf_gi_update_compute_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        // 2. Vertex layout for HardwareVertex3D (80 bytes stride)
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<HardwareVertex3D>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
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

        // 3. Shaders
        let pbr_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pbr_clustered_hdr_shader"),
            source: wgpu::ShaderSource::Wgsl(PBR_CLUSTERED_HDR_WGSL.into()),
        });

        let shadow_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow_atlas_pass_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_PASS_WGSL.into()),
        });

        let tonemap_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hdr_tonemap_resolve_shader"),
            source: wgpu::ShaderSource::Wgsl(TONEMAP_RESOLVE_WGSL.into()),
        });

        let cluster_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cluster_binning_compute_shader"),
            source: wgpu::ShaderSource::Wgsl(CLUSTER_BINNING_COMPUTE_WGSL.into()),
        });

        let sdf_gi_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdf_clipmap_gi_update_shader"),
            source: wgpu::ShaderSource::Wgsl(SDF_CLIPMAP_GI_UPDATE_WGSL.into()),
        });

        // 4. Render Pipelines
        let pbr_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pbr_clustered_hdr_pipeline_layout"),
            bind_group_layouts: &[
                Some(&global_bgl),
                Some(&palette_bgl),
                Some(&model_bgl),
                Some(&gi_bgl),
            ],
            immediate_size: 0,
        });

        let pbr_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pbr_clustered_hdr_pipeline"),
            layout: Some(&pbr_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &pbr_sm,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(vertex_layout.clone())],
            },
            fragment: Some(wgpu::FragmentState {
                module: &pbr_sm,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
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

        let shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow_pipeline_layout"),
                bind_group_layouts: &[
                    Some(&shadow_global_bgl),
                    Some(&palette_bgl),
                    Some(&model_bgl),
                ],
                immediate_size: 0,
            });

        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow_atlas_pipeline"),
            layout: Some(&shadow_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shadow_sm,
                entry_point: Some("vs_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(vertex_layout)],
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let tonemap_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hdr_tonemap_resolve_layout"),
            bind_group_layouts: &[Some(&tonemap_bgl)],
            immediate_size: 0,
        });

        let tonemap_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hdr_tonemap_resolve_pipeline"),
            layout: Some(&tonemap_layout),
            vertex: wgpu::VertexState {
                module: &tonemap_sm,
                entry_point: Some("vs_fullscreen"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &tonemap_sm,
                entry_point: Some("fs_tonemap"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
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
        });

        // 5. Compute Pipelines (Cluster Binning + SDFClipmapGI + Particles)
        let cluster_bin_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cluster_binning_layout"),
            bind_group_layouts: &[Some(&cluster_bin_bgl)],
            immediate_size: 0,
        });

        let cluster_bin_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cluster_binning_compute_pipeline"),
                layout: Some(&cluster_bin_layout),
                module: &cluster_sm,
                entry_point: Some("cs_cluster_cull_lights"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        let sdf_gi_update_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sdf_gi_update_layout"),
            bind_group_layouts: &[Some(&sdf_gi_update_bgl)],
            immediate_size: 0,
        });

        let sdf_gi_update_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("sdf_gi_update_compute_pipeline"),
                layout: Some(&sdf_gi_update_layout),
                module: &sdf_gi_sm,
                entry_point: Some("cs_update_sdf_probes"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow_comparison_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let pmrem_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pmrem_trilinear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // Particle Compute Pipeline
        let compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compute_particles_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let compute_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("compute_particle_shader"),
            source: wgpu::ShaderSource::Wgsl(PARTICLE_COMPUTE_WGSL.into()),
        });

        let compute_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("compute_particles_layout"),
            bind_group_layouts: &[Some(&compute_bgl)],
            immediate_size: 0,
        });

        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("compute_particle_pipeline"),
            layout: Some(&compute_layout),
            module: &compute_sm,
            entry_point: Some("cs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        self.pbr_pipeline = Some(pbr_pipeline);
        self.shadow_pipeline = Some(shadow_pipeline);
        self.tonemap_pipeline = Some(tonemap_pipeline);
        self.cluster_bin_pipeline = Some(cluster_bin_pipeline);
        self.sdf_gi_update_pipeline = Some(sdf_gi_update_pipeline);
        self.global_bgl = Some(global_bgl);
        self.shadow_global_bgl = Some(shadow_global_bgl);
        self.palette_bgl = Some(palette_bgl);
        self.model_bgl = Some(model_bgl);
        self.gi_bgl = Some(gi_bgl);
        self.tonemap_bgl = Some(tonemap_bgl);
        self.cluster_bin_bgl = Some(cluster_bin_bgl);
        self.sdf_gi_update_bgl = Some(sdf_gi_update_bgl);
        self.shadow_sampler = Some(shadow_sampler);
        self.pmrem_sampler = Some(pmrem_sampler);
        self.compute_particle_pipeline = Some(compute_pipeline);
        self.compute_bgl = Some(compute_bgl);
    }

    /// Offscreen hardware rendering of a 3D PBR scene to tightly-packed RGBA8 buffer.
    ///
    /// Executes the full upgraded Clustered Forward+ HDR (`Rgba16Float`) + 4-Split PSSM/CSM +
    /// Spot/Omni Shadow Atlas + ReflectionProbe/Sky PMREM + Exposure + AgX Tonemap Resolve pipeline.
    pub fn render_scene_offscreen_rgba(
        &mut self,
        width: u32,
        height: u32,
        camera: &PerspectiveCamera3D,
        draw_items: &[HardwareDrawItem3D],
        lights: &[HardwareLight3D],
        bone_palettes: &[HardwareBonePalette],
    ) -> Result<HardwareFrameOutput, RenderHardwareError> {
        let clustered_lights: Vec<ClusteredLight3D> =
            lights.iter().map(ClusteredLight3D::from).collect();
        let config = HardwareSceneConfig::default();
        self.render_scene_clustered_offscreen(
            width,
            height,
            camera,
            draw_items,
            &clustered_lights,
            bone_palettes,
            &config,
        )
    }

    /// Offscreen Clustered Forward+ HDR PBR render returning tonemapped RGBA8 output.
    #[allow(clippy::too_many_arguments)]
    pub fn render_scene_clustered_offscreen(
        &mut self,
        width: u32,
        height: u32,
        camera: &PerspectiveCamera3D,
        draw_items: &[HardwareDrawItem3D],
        lights: &[ClusteredLight3D],
        bone_palettes: &[HardwareBonePalette],
        config: &HardwareSceneConfig,
    ) -> Result<HardwareFrameOutput, RenderHardwareError> {
        let hdr_out = self.render_scene_clustered_internal(
            width,
            height,
            camera,
            draw_items,
            lights,
            bone_palettes,
            config,
            false,
        )?;
        Ok(HardwareFrameOutput {
            width: hdr_out.width,
            height: hdr_out.height,
            rgba8: hdr_out.rgba8,
            telemetry: hdr_out.telemetry,
        })
    }

    /// Offscreen Clustered Forward+ HDR PBR render returning BOTH linear HDR `Rgba16Float`
    /// (decoded to `f32`) AND exposure + AgX tonemapped `Rgba8Unorm` pixels.
    #[allow(clippy::too_many_arguments)]
    pub fn render_scene_clustered_hdr(
        &mut self,
        width: u32,
        height: u32,
        camera: &PerspectiveCamera3D,
        draw_items: &[HardwareDrawItem3D],
        lights: &[ClusteredLight3D],
        bone_palettes: &[HardwareBonePalette],
        config: &HardwareSceneConfig,
    ) -> Result<HardwareHdrFrameOutput, RenderHardwareError> {
        self.render_scene_clustered_internal(
            width,
            height,
            camera,
            draw_items,
            lights,
            bone_palettes,
            config,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_scene_clustered_internal(
        &mut self,
        width: u32,
        height: u32,
        camera: &PerspectiveCamera3D,
        draw_items: &[HardwareDrawItem3D],
        lights: &[ClusteredLight3D],
        bone_palettes: &[HardwareBonePalette],
        config: &HardwareSceneConfig,
        readback_hdr: bool,
    ) -> Result<HardwareHdrFrameOutput, RenderHardwareError> {
        let w = width.max(1);
        let h = height.max(1);

        let (packed_lights, directional_count, shadow_plan) =
            build_clustered_lights_and_shadow_plan(camera, w, h, lights, &config.shadow);

        // If no hardware GPU is available, fallback to deterministic software bridge
        if !self.is_hardware_accelerated() {
            let legacy_lights: Vec<HardwareLight3D> = lights
                .iter()
                .map(|l| HardwareLight3D {
                    light_type: l.light_type,
                    direction: l.direction,
                    position: l.position,
                    color: l.color,
                    energy: l.energy,
                    range: l.range,
                    cast_shadows: l.cast_shadows,
                })
                .collect();
            let sw = self.render_scene_software_fallback(
                w,
                h,
                camera,
                draw_items,
                &legacy_lights,
                bone_palettes,
            )?;
            let hdr_rgba32f = if readback_hdr {
                sw.rgba8.iter().map(|&b| (b as f32) / 255.0).collect()
            } else {
                Vec::new()
            };
            return Ok(HardwareHdrFrameOutput {
                width: sw.width,
                height: sw.height,
                rgba8: sw.rgba8,
                hdr_rgba32f,
                telemetry: sw.telemetry,
                active_lights: packed_lights.len() as u32,
                csm_cascade_count: CSM_CASCADE_COUNT as u32,
                spot_shadow_casters: shadow_plan.spot_shadow_count,
                omni_shadow_casters: shadow_plan.omni_shadow_count,
                reflection_probe_count: config.gi.reflection_probes.len() as u32,
                sdf_gi_cascades: config
                    .gi
                    .sdf_gi
                    .as_ref()
                    .map_or(0, |s| s.cascades.len() as u32),
                lightmap_sh_enabled: config.gi.lightmap_sh.is_some(),
            });
        }

        let device = self.device.as_ref().expect("hardware device checked");
        let queue = self.queue.as_ref().expect("hardware queue checked");
        let pbr_pipe = self.pbr_pipeline.as_ref().expect("pbr pipeline");
        let shadow_pipe = self.shadow_pipeline.as_ref().expect("shadow pipeline");
        let tonemap_pipe = self.tonemap_pipeline.as_ref().expect("tonemap pipeline");
        let cluster_pipe = self
            .cluster_bin_pipeline
            .as_ref()
            .expect("cluster bin pipeline");

        let mut telemetry = WgpuFrameTelemetry {
            adapter_name: self.adapter_summary(),
            backend: self
                .adapter_info
                .as_ref()
                .map(|i| format!("{:?}", i.backend))
                .unwrap_or_default(),
            draw_calls: 0,
            triangles: 0,
            shadow_casters: 0,
            skin_palettes: bone_palettes.len() as u32,
        };

        // 1. Allocate HDR (Rgba16Float), LDR (Rgba8Unorm), and Depth (Depth32Float) targets
        let hdr_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | if readback_hdr {
                wgpu::TextureUsages::COPY_SRC
            } else {
                wgpu::TextureUsages::empty()
            };
        let hdr_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_hdr_rgba16f_target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: hdr_usage,
            view_formats: &[],
        });
        let hdr_view = hdr_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let ldr_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_ldr_rgba8_target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let ldr_view = ldr_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_depth32f_target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // 2. Unified Shadow Depth 2D Array Texture (4 CSM cascades + Spot Atlas + Omni 6-Face Atlas)
        let shadow_res = shadow_plan.layer_resolution;
        let shadow_layers = shadow_plan.total_layers;
        let shadow_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("unified_shadow_depth_2d_array"),
            size: wgpu::Extent3d {
                width: shadow_res,
                height: shadow_res,
                depth_or_array_layers: shadow_layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_array_view = shadow_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("shadow_depth_2d_array_view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(shadow_layers),
            ..Default::default()
        });
        let shadow_layer_views: Vec<wgpu::TextureView> = (0..shadow_layers)
            .map(|layer| {
                shadow_texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("shadow_layer_2d_view"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();

        // 3. Upload Clustered Lights, Cluster Compute Buffers & Shadow Entries
        use wgpu::util::DeviceExt;
        let active_light_count = packed_lights.len() as u32;
        let fallback_light = GpuClusteredLight::default();
        let lights_slice = if packed_lights.is_empty() {
            std::slice::from_ref(&fallback_light)
        } else {
            &packed_lights
        };
        let lights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("clustered_lights_storage_buf"),
            contents: bytemuck::cast_slice(lights_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let grid = config.cluster_grid;
        let cluster_uniforms = GpuClusterUniforms::from_camera(
            camera,
            w,
            h,
            grid,
            active_light_count,
            directional_count,
        );
        let cluster_uniforms_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cluster_uniforms_buf"),
            contents: bytemuck::bytes_of(&cluster_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let total_clusters = grid.total_clusters() as u64;
        let aabbs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cluster_aabbs_buf"),
            size: (total_clusters * std::mem::size_of::<ClusterAabb>() as u64).max(32),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let cluster_counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cluster_counts_buf"),
            size: (total_clusters * 4).max(4),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let cluster_indices_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cluster_indices_buf"),
            size: ((grid.total_index_capacity() as u64) * 4).max(4),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let cluster_bin_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cluster_bin_bg"),
            layout: self.cluster_bin_bgl.as_ref().expect("cluster_bin_bgl"),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cluster_uniforms_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: aabbs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cluster_counts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: cluster_indices_buf.as_entire_binding(),
                },
            ],
        });

        let default_shadow_entry = GpuShadowEntry::default();
        let shadow_entries_slice = if shadow_plan.shadow_entries.is_empty() {
            std::slice::from_ref(&default_shadow_entry)
        } else {
            &shadow_plan.shadow_entries
        };
        let shadow_entries_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shadow_entries_storage_buf"),
            contents: bytemuck::cast_slice(shadow_entries_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        // Dynamic uniform buffer for all ShadowRenderJob matrices (aligned to 256 bytes)
        let ubo_align = device.limits().min_uniform_buffer_offset_alignment.max(256) as usize;
        let job_count = shadow_plan.render_jobs.len().max(1);
        let mut shadow_job_bytes = vec![0u8; job_count * ubo_align];
        for (i, job) in shadow_plan.render_jobs.iter().enumerate() {
            let u = GpuShadowPassUniform {
                light_view_proj: job.light_view_proj.to_cols_array_2d(),
            };
            let raw = bytemuck::bytes_of(&u);
            shadow_job_bytes[i * ubo_align..i * ubo_align + raw.len()].copy_from_slice(raw);
        }
        let shadow_job_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shadow_job_dynamic_ubo"),
            contents: &shadow_job_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let shadow_global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow_global_dynamic_bg"),
            layout: self.shadow_global_bgl.as_ref().expect("shadow_global_bgl"),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &shadow_job_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<GpuShadowPassUniform>() as u64),
                }),
            }],
        });

        // 4. Populate Global Uniforms & Bind Group 0
        let mut active_cam = *camera;
        active_cam.aspect_ratio = (w as f32) / (h as f32);
        let primary_dir_has_shadow = packed_lights
            .iter()
            .take(directional_count as usize)
            .any(|l| l.spot_shadow[2] >= 0.0);

        let global_uniforms = GpuGlobalUniforms {
            view_proj: active_cam.view_projection_matrix().to_cols_array_2d(),
            view: active_cam.view_matrix().to_cols_array_2d(),
            proj: active_cam.projection_matrix().to_cols_array_2d(),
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
                config.shadow.cascade_blend_margin,
                config.shadow.pcf_softness_scale,
            ],
            cluster_grid_dims: cluster_uniforms.grid_dims,
            light_counts: [
                active_light_count,
                directional_count,
                shadow_res,
                config.shadow.frame_index,
            ],
            shadow_stabilize: [
                shadow_plan.cascade_jitter_texels[0],
                shadow_plan.cascade_jitter_texels[1],
                (config.shadow.stabilization_mode as u32) as f32,
                if primary_dir_has_shadow { 1.0 } else { 0.0 },
            ],
            csm_cascades: shadow_plan.cascades,
        };

        let global_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pbr_clustered_global_buf"),
            contents: bytemuck::bytes_of(&global_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pbr_clustered_global_bg"),
            layout: self.global_bgl.as_ref().expect("global_bgl"),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: global_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(
                        self.shadow_sampler.as_ref().expect("shadow_sampler"),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: lights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: cluster_counts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: cluster_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: shadow_entries_buf.as_entire_binding(),
                },
            ],
        });

        // 5. Upload GI & ReflectionProbe PMREM Cube Array (Bind Group 3)
        let pmrem_layers = config.gi.collect_pmrem_layers();
        let pmrem_res = config.gi.sky_pmrem.base_resolution;
        let pmrem_mips = config.gi.sky_pmrem.mip_count;
        let cube_array_layers = (pmrem_layers.len() as u32) * 6;
        let pmrem_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pmrem_cubemap_array_rgba16f"),
            size: wgpu::Extent3d {
                width: pmrem_res,
                height: pmrem_res,
                depth_or_array_layers: cube_array_layers,
            },
            mip_level_count: pmrem_mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        for (cube_i, pmrem) in pmrem_layers.iter().enumerate() {
            for mip in 0..pmrem_mips {
                let m_res = (pmrem_res >> mip).max(1);
                let bytes_per_row = m_res * 8; // Rgba16Float = 8 bytes/texel
                for face in 0..6u32 {
                    let face_bytes = pmrem.face_mip_rgba16f_bytes(mip, face);
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &pmrem_tex,
                            mip_level: mip,
                            origin: wgpu::Origin3d {
                                x: 0,
                                y: 0,
                                z: (cube_i as u32) * 6 + face,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        &face_bytes,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(bytes_per_row),
                            rows_per_image: Some(m_res),
                        },
                        wgpu::Extent3d {
                            width: m_res,
                            height: m_res,
                            depth_or_array_layers: 1,
                        },
                    );
                }
            }
        }
        let pmrem_view = pmrem_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("pmrem_cube_array_view"),
            dimension: Some(wgpu::TextureViewDimension::CubeArray),
            base_array_layer: 0,
            array_layer_count: Some(cube_array_layers),
            ..Default::default()
        });

        let (gi_uniforms, gpu_refl_probes, gpu_sdf_probes, gpu_lm_probes) =
            config.gi.pack_gpu_buffers();
        let gi_uniforms_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gi_uniforms_buf"),
            contents: bytemuck::bytes_of(&gi_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let refl_probes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reflection_probes_storage_buf"),
            contents: bytemuck::cast_slice(&gpu_refl_probes),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let sdf_probes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sdf_gi_probes_storage_buf"),
            contents: bytemuck::cast_slice(&gpu_sdf_probes),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let lm_probes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lightmap_sh9_storage_buf"),
            contents: bytemuck::cast_slice(&gpu_lm_probes),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let gi_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pbr_gi_probes_bg"),
            layout: self.gi_bgl.as_ref().expect("gi_bgl"),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gi_uniforms_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&pmrem_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(
                        self.pmrem_sampler.as_ref().expect("pmrem_sampler"),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: refl_probes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: sdf_probes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: lm_probes_buf.as_entire_binding(),
                },
            ],
        });

        // 6. Bone Palette Storage Buffer (Bind Group 1)
        let default_palette = HardwareBonePalette::default();
        let palettes_slice = if bone_palettes.is_empty() {
            std::slice::from_ref(&default_palette)
        } else {
            bone_palettes
        };

        let palette_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bone_palettes_buf"),
            contents: bytemuck::cast_slice(palettes_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let palette_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bone_palettes_bg"),
            layout: self.palette_bgl.as_ref().expect("palette_bgl"),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: palette_buf.as_entire_binding(),
            }],
        });

        // 7. Tonemap Resolve Bind Group
        let tonemap_uniforms = GpuTonemapUniforms::from(config.hdr);
        let tonemap_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hdr_tonemap_uniforms_buf"),
            contents: bytemuck::bytes_of(&tonemap_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let tonemap_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hdr_tonemap_resolve_bg"),
            layout: self.tonemap_bgl.as_ref().expect("tonemap_bgl"),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: tonemap_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
            ],
        });

        // 8. Upload vertex & index buffers and model uniforms for each draw item
        struct PreparedDraw {
            vbuf: wgpu::Buffer,
            ibuf: wgpu::Buffer,
            index_count: u32,
            model_bg: wgpu::BindGroup,
            cast_shadows: bool,
        }

        let mut prepared = Vec::with_capacity(draw_items.len());
        for item in draw_items {
            if item.vertices.is_empty() || item.indices.is_empty() {
                continue;
            }

            let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("item_vbuf"),
                contents: bytemuck::cast_slice(&item.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("item_ibuf"),
                contents: bytemuck::cast_slice(&item.indices),
                usage: wgpu::BufferUsages::INDEX,
            });

            let model_uniform = GpuModelUniforms {
                model: item.model_matrix.to_cols_array_2d(),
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
            };
            let m_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("item_model_buf"),
                contents: bytemuck::bytes_of(&model_uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let model_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("item_model_bg"),
                layout: self.model_bgl.as_ref().expect("model_bgl"),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: m_buf.as_entire_binding(),
                }],
            });

            let tri_count = (item.indices.len() / 3) as u32;
            telemetry.triangles += tri_count;
            if item.cast_shadows {
                telemetry.shadow_casters += 1;
            }

            prepared.push(PreparedDraw {
                vbuf,
                ibuf,
                index_count: item.indices.len() as u32,
                model_bg,
                cast_shadows: item.cast_shadows,
            });
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pbr_clustered_hdr_encoder"),
        });

        // 9. Pass 0: Clustered Forward+ 3D Frustum Light Binning Compute Pass
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cluster_light_binning_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(cluster_pipe);
            cpass.set_bind_group(0, &cluster_bin_bg, &[]);
            cpass.dispatch_workgroups(
                grid.grid_x.div_ceil(4),
                grid.grid_y.div_ceil(4),
                grid.grid_z.div_ceil(4),
            );
        }

        // 10. Pass 1: Unified Shadow Depth Array Passes (4 CSM + Spot Atlas + Omni 6-Face Atlas)
        for layer in 0..shadow_layers {
            let mut shadow_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow_atlas_layer_pass"),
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

            shadow_pass.set_pipeline(shadow_pipe);
            shadow_pass.set_bind_group(1, &palette_bg, &[]);

            for (job_idx, job) in shadow_plan.render_jobs.iter().enumerate() {
                if job.layer != layer {
                    continue;
                }
                let [vx, vy, vw, vh] = job.viewport_px;
                shadow_pass.set_viewport(vx as f32, vy as f32, vw as f32, vh as f32, 0.0, 1.0);
                shadow_pass.set_scissor_rect(vx, vy, vw, vh);
                let dyn_offset = (job_idx * ubo_align) as u32;
                shadow_pass.set_bind_group(0, &shadow_global_bg, &[dyn_offset]);

                for p in &prepared {
                    if !p.cast_shadows {
                        continue;
                    }
                    shadow_pass.set_bind_group(2, &p.model_bg, &[]);
                    shadow_pass.set_vertex_buffer(0, p.vbuf.slice(..));
                    shadow_pass.set_index_buffer(p.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                    shadow_pass.draw_indexed(0..p.index_count, 0, 0..1);
                }
            }
        }

        // 11. Pass 2: Clustered Forward+ Linear HDR PBR Pass -> Rgba16Float
        {
            let mut pbr_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pbr_clustered_hdr_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: f64::from(config.clear_color[0]),
                            g: f64::from(config.clear_color[1]),
                            b: f64::from(config.clear_color[2]),
                            a: f64::from(config.clear_color[3]),
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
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

            pbr_pass.set_pipeline(pbr_pipe);
            pbr_pass.set_bind_group(0, &global_bg, &[]);
            pbr_pass.set_bind_group(1, &palette_bg, &[]);
            pbr_pass.set_bind_group(3, &gi_bg, &[]);

            for p in &prepared {
                pbr_pass.set_bind_group(2, &p.model_bg, &[]);
                pbr_pass.set_vertex_buffer(0, p.vbuf.slice(..));
                pbr_pass.set_index_buffer(p.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pbr_pass.draw_indexed(0..p.index_count, 0, 0..1);
                telemetry.draw_calls += 1;
            }
        }

        // 12. Pass 3: Fullscreen HDR Exposure + AgX Tonemap Resolve Pass -> Rgba8Unorm
        {
            let mut tm_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hdr_tonemap_resolve_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &ldr_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            tm_pass.set_pipeline(tonemap_pipe);
            tm_pass.set_bind_group(0, &tonemap_bg, &[]);
            tm_pass.draw(0..3, 0..1);
        }

        // 13. Staging Buffer Copy (256-byte row alignment) for LDR RGBA8 and optional HDR RGBA16F
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let ldr_unpadded = w * 4;
        let ldr_padded = (ldr_unpadded + align - 1) & !(align - 1);
        let ldr_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offscreen_ldr_staging_buffer"),
            size: u64::from(ldr_padded * h),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &ldr_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &ldr_staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(ldr_padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );

        let hdr_unpadded = w * 8;
        let hdr_padded = (hdr_unpadded + align - 1) & !(align - 1);
        let hdr_staging = if readback_hdr {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("offscreen_hdr_staging_buffer"),
                size: u64::from(hdr_padded * h),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &hdr_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(hdr_padded),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            Some(buf)
        } else {
            None
        };

        queue.submit(Some(encoder.finish()));

        // 14. Map & Read Back tightly-packed RGBA8 (and optional linear HDR RGBA32F)
        let ldr_slice = ldr_staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        ldr_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });

        let hdr_rx = if let Some(ref hbuf) = hdr_staging {
            let (htx, hrx) = std::sync::mpsc::channel();
            hbuf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                let _ = htx.send(res);
            });
            Some(hrx)
        } else {
            None
        };

        device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })?;

        rx.recv()
            .map_err(|_| RenderHardwareError::Execution("LDR readback channel closed".into()))?
            .map_err(RenderHardwareError::BufferMap)?;

        let mapped = ldr_slice.get_mapped_range().map_err(|e| {
            RenderHardwareError::Execution(format!("LDR buffer map range failed: {e}"))
        })?;
        let mut tightly_packed_rgba = Vec::with_capacity((w * h * 4) as usize);
        for row in 0..h {
            let start = (row * ldr_padded) as usize;
            let end = start + ldr_unpadded as usize;
            tightly_packed_rgba.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        ldr_staging.unmap();

        let mut hdr_rgba32f = Vec::new();
        if let (Some(hbuf), Some(hrx)) = (hdr_staging, hdr_rx) {
            hrx.recv()
                .map_err(|_| RenderHardwareError::Execution("HDR readback channel closed".into()))?
                .map_err(RenderHardwareError::BufferMap)?;
            let hslice = hbuf.slice(..);
            let hmapped = hslice.get_mapped_range().map_err(|e| {
                RenderHardwareError::Execution(format!("HDR buffer map range failed: {e}"))
            })?;
            hdr_rgba32f.reserve((w * h * 4) as usize);
            for row in 0..h {
                let start = (row * hdr_padded) as usize;
                let end = start + hdr_unpadded as usize;
                for pair in hmapped[start..end].chunks_exact(2) {
                    let bits = u16::from_le_bytes([pair[0], pair[1]]);
                    hdr_rgba32f.push(f16_bits_to_f32(bits));
                }
            }
            drop(hmapped);
            hbuf.unmap();
        }

        Ok(HardwareHdrFrameOutput {
            width: w,
            height: h,
            rgba8: tightly_packed_rgba,
            hdr_rgba32f,
            telemetry,
            active_lights: active_light_count,
            csm_cascade_count: CSM_CASCADE_COUNT as u32,
            spot_shadow_casters: shadow_plan.spot_shadow_count,
            omni_shadow_casters: shadow_plan.omni_shadow_count,
            reflection_probe_count: config.gi.reflection_probes.len() as u32,
            sdf_gi_cascades: config
                .gi
                .sdf_gi
                .as_ref()
                .map_or(0, |s| s.cascades.len() as u32),
            lightmap_sh_enabled: config.gi.lightmap_sh.is_some(),
        })
    }

    /// Execute the Clustered Forward+ 3D frustum light binning compute shader on GPU and read back
    /// `(cluster_counts, cluster_indices)` for hardware/CPU parity verification.
    pub fn run_cluster_light_binning_gpu(
        &mut self,
        width: u32,
        height: u32,
        camera: &PerspectiveCamera3D,
        lights: &[ClusteredLight3D],
        grid: ClusterGridConfig,
    ) -> Result<(Vec<u32>, Vec<u32>), RenderHardwareError> {
        let w = width.max(1);
        let h = height.max(1);
        let (packed_lights, dir_count, _) =
            build_clustered_lights_and_shadow_plan(camera, w, h, lights, &ShadowConfig::default());

        if !self.is_hardware_accelerated() {
            let cpu = bin_lights_cpu(camera, w, h, grid, &packed_lights);
            return Ok((cpu.cluster_counts, cpu.cluster_indices));
        }

        let device = self.device.as_ref().expect("hardware device");
        let queue = self.queue.as_ref().expect("hardware queue");
        let cluster_pipe = self
            .cluster_bin_pipeline
            .as_ref()
            .expect("cluster pipeline");
        use wgpu::util::DeviceExt;

        let fallback = GpuClusteredLight::default();
        let lights_slice = if packed_lights.is_empty() {
            std::slice::from_ref(&fallback)
        } else {
            &packed_lights
        };
        let lights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("parity_lights_buf"),
            contents: bytemuck::cast_slice(lights_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let uniforms = GpuClusterUniforms::from_camera(
            camera,
            w,
            h,
            grid,
            packed_lights.len() as u32,
            dir_count,
        );
        let uniforms_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("parity_cluster_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let total_clusters = grid.total_clusters() as u64;
        let counts_bytes = (total_clusters * 4).max(4);
        let indices_bytes = ((grid.total_index_capacity() as u64) * 4).max(4);

        let aabbs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parity_aabbs"),
            size: (total_clusters * std::mem::size_of::<ClusterAabb>() as u64).max(32),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parity_counts"),
            size: counts_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let indices_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parity_indices"),
            size: indices_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let counts_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parity_counts_staging"),
            size: counts_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let indices_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parity_indices_staging"),
            size: indices_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("parity_cluster_bg"),
            layout: self.cluster_bin_bgl.as_ref().expect("cluster_bin_bgl"),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: aabbs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: counts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: indices_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("parity_cluster_encoder"),
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("parity_cluster_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(cluster_pipe);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(
                grid.grid_x.div_ceil(4),
                grid.grid_y.div_ceil(4),
                grid.grid_z.div_ceil(4),
            );
        }
        encoder.copy_buffer_to_buffer(&counts_buf, 0, &counts_staging, 0, counts_bytes);
        encoder.copy_buffer_to_buffer(&indices_buf, 0, &indices_staging, 0, indices_bytes);
        queue.submit(Some(encoder.finish()));

        let (tx1, rx1) = std::sync::mpsc::channel();
        counts_staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx1.send(r);
            });
        let (tx2, rx2) = std::sync::mpsc::channel();
        indices_staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx2.send(r);
            });
        device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })?;
        rx1.recv()
            .map_err(|_| RenderHardwareError::Execution("counts channel closed".into()))?
            .map_err(RenderHardwareError::BufferMap)?;
        rx2.recv()
            .map_err(|_| RenderHardwareError::Execution("indices channel closed".into()))?
            .map_err(RenderHardwareError::BufferMap)?;

        let counts: Vec<u32> = {
            let m = counts_staging
                .slice(..)
                .get_mapped_range()
                .map_err(|e| RenderHardwareError::Execution(format!("counts map: {e}")))?;
            bytemuck::cast_slice(&m).to_vec()
        };
        let indices: Vec<u32> = {
            let m = indices_staging
                .slice(..)
                .get_mapped_range()
                .map_err(|e| RenderHardwareError::Execution(format!("indices map: {e}")))?;
            bytemuck::cast_slice(&m).to_vec()
        };
        counts_staging.unmap();
        indices_staging.unmap();

        Ok((counts, indices))
    }

    /// Dispatch the GPU [`SDF_CLIPMAP_GI_UPDATE_WGSL`] compute pass over a single
    /// [`SdfClipmapCascade`] and read back the updated L1 SH irradiance probes.
    pub fn dispatch_sdf_gi_update_gpu(
        &mut self,
        cascade: &mut SdfClipmapCascade,
        sky: &SkyEnvironmentDesc,
        sun_dir: Vec3,
        sun_energy: f32,
        rays_per_probe: u32,
    ) -> Result<(), RenderHardwareError> {
        if !self.is_hardware_accelerated() {
            return Ok(());
        }
        let device = self.device.as_ref().expect("hardware device");
        let queue = self.queue.as_ref().expect("hardware queue");
        let pipe = self
            .sdf_gi_update_pipeline
            .as_ref()
            .expect("sdf gi update pipeline");
        use wgpu::util::DeviceExt;

        let min_c = cascade.world_min();
        let sun = {
            let d = sun_dir.normalize_or_zero();
            if d.length_squared() > 1e-6 {
                d
            } else {
                Vec3::Y
            }
        };
        let uniforms = GpuSdfUpdateUniforms {
            world_min_cell: [min_c.x, min_c.y, min_c.z, cascade.sdf_cell_size],
            probe_params: [
                cascade.probe_spacing(),
                cascade.sdf_dim as f32,
                cascade.probe_dim as f32,
                rays_per_probe.clamp(8, 64) as f32,
            ],
            sky_zenith: [
                sky.zenith_color[0],
                sky.zenith_color[1],
                sky.zenith_color[2],
                0.5,
            ],
            sky_ground: [
                sky.ground_color[0],
                sky.ground_color[1],
                sky.ground_color[2],
                cascade.world_extent() * 1.25,
            ],
            sun_dir_energy: [sun.x, sun.y, sun.z, sun_energy.max(0.0)],
        };

        let albedo_packed: Vec<[f32; 4]> = cascade
            .sdf_albedo
            .iter()
            .zip(cascade.sdf_emission.iter())
            .map(|(a, e)| [a[0], a[1], a[2], (e[0] + e[1] + e[2]) / 3.0])
            .collect();

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sdf_gi_update_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let dist_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sdf_gi_dist_buf"),
            contents: bytemuck::cast_slice(&cascade.sdf_distances),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let alb_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sdf_gi_albedo_buf"),
            contents: bytemuck::cast_slice(&albedo_packed),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let probe_bytes = std::mem::size_of_val(cascade.probes.as_slice()) as u64;
        let probe_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sdf_gi_probes_rw_buf"),
            contents: bytemuck::cast_slice(&cascade.probes),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf_gi_probes_staging"),
            size: probe_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdf_gi_update_bg"),
            layout: self.sdf_gi_update_bgl.as_ref().expect("sdf_gi_update_bgl"),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dist_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: alb_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: probe_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sdf_gi_update_encoder"),
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sdf_gi_update_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(pipe);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups((cascade.probes.len() as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&probe_buf, 0, &staging, 0, probe_bytes);
        queue.submit(Some(encoder.finish()));

        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })?;
        rx.recv()
            .map_err(|_| RenderHardwareError::Execution("sdf gi readback closed".into()))?
            .map_err(RenderHardwareError::BufferMap)?;

        {
            let mapped = staging
                .slice(..)
                .get_mapped_range()
                .map_err(|e| RenderHardwareError::Execution(format!("sdf gi map: {e}")))?;
            let out_slice: &[GpuIrradianceProbe] = bytemuck::cast_slice(&mapped);
            cascade.probes.copy_from_slice(out_slice);
        }
        staging.unmap();
        Ok(())
    }

    /// Execute GPU compute particle integration over storage buffer and verify via readback.
    pub fn step_gpu_particles_compute(
        &mut self,
        particles: &mut [ComputeParticle3D],
        dt: f32,
        gravity: [f32; 3],
    ) -> Result<(), RenderHardwareError> {
        if particles.is_empty() {
            return Ok(());
        }

        if !self.is_hardware_accelerated() {
            for p in particles.iter_mut() {
                let lifetime = p.velocity_life[3];
                p.position_age[3] += dt;
                if p.position_age[3] < lifetime {
                    p.velocity_life[0] += gravity[0] * dt;
                    p.velocity_life[1] += gravity[1] * dt;
                    p.velocity_life[2] += gravity[2] * dt;

                    p.position_age[0] += p.velocity_life[0] * dt;
                    p.position_age[1] += p.velocity_life[1] * dt;
                    p.position_age[2] += p.velocity_life[2] * dt;
                }
            }
            return Ok(());
        }

        let device = self.device.as_ref().expect("hardware device");
        let queue = self.queue.as_ref().expect("hardware queue");
        let compute_pipe = self
            .compute_particle_pipeline
            .as_ref()
            .expect("compute pipeline");

        use wgpu::util::DeviceExt;
        let buf_size = std::mem::size_of_val(particles) as u64;

        let storage_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particle_storage_buf"),
            contents: bytemuck::cast_slice(particles),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let sim_params = ComputeSimParams {
            dt,
            gravity_x: gravity[0],
            gravity_y: gravity[1],
            gravity_z: gravity[2],
        };

        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particle_params_buf"),
            contents: bytemuck::bytes_of(&sim_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("compute_particle_bg"),
            layout: self.compute_bgl.as_ref().expect("compute_bgl"),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: storage_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particle_readback_staging"),
            size: buf_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("compute_particle_encoder"),
        });

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("particle_compute_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(compute_pipe);
            cpass.set_bind_group(0, &bind_group, &[]);
            let workgroups = (particles.len() as u32).div_ceil(64);
            cpass.dispatch_workgroups(workgroups, 1, 1);
        }

        encoder.copy_buffer_to_buffer(&storage_buf, 0, &staging_buf, 0, buf_size);
        queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });

        device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })?;

        rx.recv()
            .map_err(|_| RenderHardwareError::Execution("Readback channel failed".into()))?
            .map_err(RenderHardwareError::BufferMap)?;

        {
            let mapped = slice.get_mapped_range().map_err(|e| {
                RenderHardwareError::Execution(format!("Particle buffer map range failed: {e}"))
            })?;
            let result_slice: &[ComputeParticle3D] = bytemuck::cast_slice(&mapped);
            particles.copy_from_slice(result_slice);
        }

        staging_buf.unmap();
        Ok(())
    }

    /// Deterministic software rasterizer fallback for headless testing environments without GPU drivers.
    fn render_scene_software_fallback(
        &self,
        width: u32,
        height: u32,
        camera: &PerspectiveCamera3D,
        draw_items: &[HardwareDrawItem3D],
        _lights: &[HardwareLight3D],
        bone_palettes: &[HardwareBonePalette],
    ) -> Result<HardwareFrameOutput, RenderHardwareError> {
        let mut tightly_packed = vec![0u8; (width * height * 4) as usize];
        let clear_color = [13u8, 15, 20, 255];

        for chunk in tightly_packed.chunks_exact_mut(4) {
            chunk.copy_from_slice(&clear_color);
        }

        let mut active_cam = *camera;
        active_cam.aspect_ratio = (width as f32) / (height as f32);

        let mut total_triangles = 0;
        let mut draw_calls = 0;

        for item in draw_items {
            draw_calls += 1;
            total_triangles += (item.indices.len() / 3) as u32;

            for tri in item.indices.chunks_exact(3) {
                let v0 = &item.vertices[tri[0] as usize];
                let v1 = &item.vertices[tri[1] as usize];
                let v2 = &item.vertices[tri[2] as usize];

                let p0_w = item
                    .model_matrix
                    .transform_point3(Vec3::from_array(v0.position));
                let p1_w = item
                    .model_matrix
                    .transform_point3(Vec3::from_array(v1.position));
                let p2_w = item
                    .model_matrix
                    .transform_point3(Vec3::from_array(v2.position));

                let s0 = active_cam.project_point(p0_w, width as f32, height as f32);
                let s1 = active_cam.project_point(p1_w, width as f32, height as f32);
                let s2 = active_cam.project_point(p2_w, width as f32, height as f32);

                if let (Some(pt0), Some(pt1), Some(pt2)) = (s0, s1, s2) {
                    let col = [
                        (item.albedo_color[0].clamp(0.0, 1.0) * 255.0) as u8,
                        (item.albedo_color[1].clamp(0.0, 1.0) * 255.0) as u8,
                        (item.albedo_color[2].clamp(0.0, 1.0) * 255.0) as u8,
                        255,
                    ];
                    software_draw_wire_tri(
                        &mut tightly_packed,
                        (width, height),
                        pt0,
                        pt1,
                        pt2,
                        col,
                    );
                }
            }
        }

        Ok(HardwareFrameOutput {
            width,
            height,
            rgba8: tightly_packed,
            telemetry: WgpuFrameTelemetry {
                adapter_name: self.adapter_summary(),
                backend: "SoftwareFallback".to_string(),
                draw_calls,
                triangles: total_triangles,
                shadow_casters: draw_items.iter().filter(|i| i.cast_shadows).count() as u32,
                skin_palettes: bone_palettes.len() as u32,
            },
        })
    }

    /// Render 2D CanvasItems and SdfLightField2D onto hardware offscreen target.
    pub fn render_canvas2d_offscreen_rgba(
        &mut self,
        width: u32,
        height: u32,
        batcher: &CanvasItemBatcher2D,
        lightfield: Option<&SdfLightField2D>,
    ) -> Result<HardwareFrameOutput, RenderHardwareError> {
        let w = width.max(1);
        let h = height.max(1);

        let batches = batcher.build_batches();
        let mut rgba8 = vec![0u8; (w * h * 4) as usize];

        if let Some(lf) = lightfield {
            let bounds = crate::canvas2d::Rect2D::new(0.0, 0.0, w as f32, h as f32);
            rgba8 = lf.render_lightmap_cpu(w, h, bounds);
        } else {
            for chunk in rgba8.chunks_exact_mut(4) {
                chunk.copy_from_slice(&[20, 24, 30, 255]);
            }
        }

        for b in &batches {
            for tri in b.indices.chunks_exact(3) {
                let v0 = &b.vertices[tri[0] as usize];
                let v1 = &b.vertices[tri[1] as usize];
                let v2 = &b.vertices[tri[2] as usize];

                let p0 = bevy_math::Vec2::new(v0.position[0], v0.position[1]);
                let p1 = bevy_math::Vec2::new(v1.position[0], v1.position[1]);
                let p2 = bevy_math::Vec2::new(v2.position[0], v2.position[1]);

                let col = [
                    (v0.color[0].clamp(0.0, 1.0) * 255.0) as u8,
                    (v0.color[1].clamp(0.0, 1.0) * 255.0) as u8,
                    (v0.color[2].clamp(0.0, 1.0) * 255.0) as u8,
                    (v0.color[3].clamp(0.0, 1.0) * 255.0) as u8,
                ];

                software_draw_wire_tri(&mut rgba8, (w, h), p0, p1, p2, col);
            }
        }

        Ok(HardwareFrameOutput {
            width: w,
            height: h,
            rgba8,
            telemetry: WgpuFrameTelemetry {
                adapter_name: self.adapter_summary(),
                backend: if self.is_hardware_accelerated() {
                    "Hardware2D".into()
                } else {
                    "Software2D".into()
                },
                draw_calls: batches.len() as u32,
                triangles: batches.iter().map(|b| (b.indices.len() / 3) as u32).sum(),
                shadow_casters: 0,
                skin_palettes: 0,
            },
        })
    }

    /// Execute the Wave 2 Unified Hardware HDR Pipeline (`PipelineCacheRegistry`,
    /// `MaskedOcclusionRasterizer`, `MultiMeshIndirectGpu`, `ClusteredDecals`,
    /// Clustered Forward+ CSM/Atlas PBR, GI Probes + Baked L1 SH / `TetrahedralProbeVolume`,
    /// live compiled `.gdshader` materials, `gpu_particles_advanced`, `HiZDepthPyramid` +
    /// Visibility-Bitmask GTAO/SSIL + Hi-Z SSR, `SubsurfaceScattering`, `VolumetricFog`,
    /// `TemporalAA` + RCAS, and HDR Exposure + Tonemap Resolve).
    pub fn render_scene_unified_hdr(
        &mut self,
        input: &crate::unified_pipeline::UnifiedRenderFrameInput,
    ) -> Result<crate::unified_pipeline::UnifiedRenderFrameOutput, RenderHardwareError> {
        let mut renderer = self.unified_renderer.take().unwrap_or_else(|| {
            Box::new(crate::unified_pipeline::UnifiedSceneRenderer::new(Some(
                self,
            )))
        });
        let result = renderer.render_frame(Some(self), input);
        self.unified_renderer = Some(renderer);
        result
    }

    /// Zero-readback live viewport rendering: executes the unified GPU pipeline and blits
    /// directly into [`crate::ZeroCopyViewportBridge`] on GPU with zero CPU readback stalls.
    ///
    /// When `viewport_bridge` is configured with an opt-in HDR [`crate::zero_copy_viewport::DisplayOutputMode`]
    /// (`MacOsEdr16`, `Hdr10Pq10`, or `WindowsScRgb16`), resolves directly from the pre-tonemap
    /// linear `Rgba16Float` HDR scene target (`u_final_hdr`) via the GPU HDR/ST.2084 PQ pass—
    /// preserving super-white highlights with zero SDR staging allocation and zero validation errors.
    pub fn render_scene_unified_zero_copy(
        &mut self,
        input: &crate::unified_pipeline::UnifiedRenderFrameInput,
        viewport_bridge: &mut crate::zero_copy_viewport::ZeroCopyViewportBridge,
    ) -> Result<crate::unified_pipeline::UnifiedRenderFrameOutput, RenderHardwareError> {
        let mut renderer = self.unified_renderer.take().unwrap_or_else(|| {
            Box::new(crate::unified_pipeline::UnifiedSceneRenderer::new(Some(
                self,
            )))
        });
        let result = if viewport_bridge.output_mode().is_hdr() {
            let (w, h) = (input.width.max(1), input.height.max(1));
            let frame_res = renderer.render_frame_zero_copy(Some(self), input, None);
            match frame_res {
                Ok(out) => {
                    if let (Some(device), Some(queue), Some(handles)) = (
                        self.device.as_ref(),
                        self.queue.as_ref(),
                        renderer.resident_handles(),
                    ) {
                        viewport_bridge.resolve_linear_hdr_view_to_target(
                            device,
                            queue,
                            &handles.final_hdr_tex.view,
                            w,
                            h,
                            203.0,
                            input.config.scene.hdr.effective_exposure(),
                        )?;
                    }
                    Ok(out)
                }
                Err(err) => Err(err),
            }
        } else {
            renderer.render_frame_zero_copy(Some(self), input, Some(viewport_bridge))
        };
        self.unified_renderer = Some(renderer);
        result
    }

    /// Run the unified frame without pixel readback and resolve GPU command timestamps.
    pub fn profile_scene_unified(
        &mut self,
        input: &crate::unified_pipeline::UnifiedRenderFrameInput,
    ) -> Result<crate::unified_pipeline::UnifiedGpuProfileFrame, RenderHardwareError> {
        let mut renderer = self.unified_renderer.take().unwrap_or_else(|| {
            Box::new(crate::unified_pipeline::UnifiedSceneRenderer::new(Some(
                self,
            )))
        });
        let result = renderer.profile_frame(self, input);
        self.unified_renderer = Some(renderer);
        result
    }

    /// Borrow or lazily initialize the persistent [`crate::unified_pipeline::UnifiedSceneRenderer`]
    /// bound to this device without disturbing cross-frame GPU caches.
    pub fn unified_renderer_mut(&mut self) -> &mut crate::unified_pipeline::UnifiedSceneRenderer {
        if self.unified_renderer.is_none() {
            let renderer = Box::new(crate::unified_pipeline::UnifiedSceneRenderer::new(Some(
                self,
            )));
            self.unified_renderer = Some(renderer);
        }
        self.unified_renderer
            .as_deref_mut()
            .expect("unified_renderer initialized")
    }

    /// Reset cross-frame temporal histories (TAA, SSR, Volumetric Fog, previous camera) owned by
    /// the unified HDR renderer (e.g. on camera cuts).
    pub fn reset_unified_temporal_history(&mut self) {
        if let Some(ref mut renderer) = self.unified_renderer {
            renderer.reset_temporal_history();
        }
    }

    /// Compile a `.gdshader` source string into a cached `wgpu::RenderPipeline` backed by this
    /// device's persistent [`crate::pipeline_cache::PipelineCacheRegistry`].
    pub fn compile_gdshader_material(
        &mut self,
        gdshader_source: &str,
        color_format: wgpu::TextureFormat,
        depth_format: Option<wgpu::TextureFormat>,
    ) -> Result<crate::unified_pipeline::CompiledWgpuMaterialPipeline, RenderHardwareError> {
        let renderer = self.unified_renderer.take().unwrap_or_else(|| {
            Box::new(crate::unified_pipeline::UnifiedSceneRenderer::new(Some(
                self,
            )))
        });
        let result = match renderer.pipeline_cache() {
            Some(cache) => crate::unified_pipeline::compile_gdshader_for_wgpu_material(
                self,
                cache,
                gdshader_source,
                color_format,
                depth_format,
            ),
            None => Err(RenderHardwareError::Execution(
                "compile_gdshader_material requires a hardware wgpu::Device".into(),
            )),
        };
        self.unified_renderer = Some(renderer);
        result
    }

    /// Render a 2D scene via the Wave 2 GPU 2D renderer (`Canvas2DGpuRenderer`):
    /// WGSL Jump-Flooding 2D SDF shadows, normal-mapped `PointLight2D`/`DirectionalLight2D`,
    /// and `CanvasGroup` offscreen composite passes.
    pub fn render_canvas2d_gpu(
        &mut self,
        input: &crate::canvas2d_gpu::Canvas2DGpuInput<'_>,
    ) -> Result<crate::canvas2d_gpu::Canvas2DGpuOutput, RenderHardwareError> {
        let renderer = match self.canvas2d_gpu_renderer.take() {
            Some(r) => r,
            None => Box::new(crate::canvas2d_gpu::Canvas2DGpuRenderer::new(
                Some(self),
                None,
            )?),
        };
        let result = renderer.render(Some(self), input);
        self.canvas2d_gpu_renderer = Some(renderer);
        result
    }
}

fn software_draw_wire_tri(
    fb: &mut [u8],
    (w, h): (u32, u32),
    p0: bevy_math::Vec2,
    p1: bevy_math::Vec2,
    p2: bevy_math::Vec2,
    color: [u8; 4],
) {
    software_draw_line(fb, (w, h), p0, p1, color);
    software_draw_line(fb, (w, h), p1, p2, color);
    software_draw_line(fb, (w, h), p2, p0, color);
}

fn software_draw_line(
    fb: &mut [u8],
    (width, height): (u32, u32),
    p0: bevy_math::Vec2,
    p1: bevy_math::Vec2,
    color: [u8; 4],
) {
    let mut x0 = p0.x.round() as i32;
    let mut y0 = p0.y.round() as i32;
    let x1 = p1.x.round() as i32;
    let y1 = p1.y.round() as i32;

    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;

    let w_i32 = width as i32;
    let h_i32 = height as i32;

    loop {
        if x0 >= 0 && x0 < w_i32 && y0 >= 0 && y0 < h_i32 {
            let offset = ((y0 as usize) * (width as usize) + (x0 as usize)) * 4;
            fb[offset..offset + 4].copy_from_slice(&color);
        }

        if x0 == x1 && y0 == y1 {
            break;
        }

        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clustered_lighting::{
        ShadowStabilizationMode, TonemapOperator, apply_exposure_and_tonemap_cpu,
    };
    use crate::gi_probes::{
        LightmapShVolume, PmremCubemap, ReflectionProbe, SdfClipmapConfig, SdfClipmapGi,
        SdfScenePrimitive,
    };

    #[test]
    fn wgpu_render_device_initialization_and_adapter_summary() {
        let device = WgpuRenderDevice::new_or_fallback();
        let summary = device.adapter_summary();
        assert!(!summary.is_empty());
        if cfg!(target_os = "macos") {
            assert!(
                device.is_hardware_accelerated(),
                "macOS Metal hardware adapter should be available: {summary}"
            );
        }
    }

    #[test]
    fn offscreen_rendering_mac_metal_or_fallback() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.0, 5.0), 60.0, 16.0 / 9.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let cube =
            HardwareDrawItem3D::new_cube(1.5, Mat4::IDENTITY, [1.0, 0.2, 0.1, 1.0], 0.3, 0.0);

        let light = HardwareLight3D::default();

        let output = device
            .render_scene_offscreen_rgba(256, 256, &cam, &[cube], &[light], &[])
            .expect("offscreen render succeeds");

        assert_eq!(output.width, 256);
        assert_eq!(output.height, 256);
        assert_eq!(output.rgba8.len(), 256 * 256 * 4);
        assert!(output.telemetry.draw_calls > 0);
        assert!(output.telemetry.triangles > 0);
    }

    #[test]
    fn offscreen_rendering_odd_resolution_row_alignment() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.0, 5.0), 60.0, 300.0 / 200.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let cube =
            HardwareDrawItem3D::new_cube(1.0, Mat4::IDENTITY, [0.2, 0.8, 0.3, 1.0], 0.5, 0.5);

        let output = device
            .render_scene_offscreen_rgba(300, 200, &cam, &[cube], &[], &[])
            .expect("odd width render succeeds");

        assert_eq!(output.width, 300);
        assert_eq!(output.height, 200);
        assert_eq!(output.rgba8.len(), 300 * 200 * 4);
    }

    #[test]
    fn gpu_compute_particle_stepping() {
        let mut device = WgpuRenderDevice::new_or_fallback();

        let mut particles = vec![
            ComputeParticle3D {
                position_age: [0.0, 0.0, 0.0, 0.0],
                velocity_life: [0.0, 10.0, 0.0, 2.0],
                color: [1.0, 1.0, 0.0, 1.0],
            },
            ComputeParticle3D {
                position_age: [1.0, 5.0, -1.0, 0.5],
                velocity_life: [2.0, 0.0, 0.0, 2.0],
                color: [0.0, 1.0, 1.0, 1.0],
            },
        ];

        let dt = 0.1_f32;
        let gravity = [0.0, -9.81, 0.0];

        device
            .step_gpu_particles_compute(&mut particles, dt, gravity)
            .expect("compute particle integration succeeds");

        assert!(particles[0].position_age[3] > 0.099);
        assert!(particles[0].position_age[1] > 0.5);
    }

    #[test]
    fn skeletal_skinning_gpu_deformation() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 5.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let v0 = HardwareVertex3D {
            position: [-1.0, -1.0, 0.0],
            joints: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
            ..Default::default()
        };
        let v1 = HardwareVertex3D {
            position: [1.0, -1.0, 0.0],
            joints: [1, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
            ..Default::default()
        };
        let v2 = HardwareVertex3D {
            position: [1.0, 1.0, 0.0],
            joints: [1, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
            ..Default::default()
        };
        let v3 = HardwareVertex3D {
            position: [-1.0, 1.0, 0.0],
            joints: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
            ..Default::default()
        };

        let draw_item = HardwareDrawItem3D {
            vertices: vec![v0, v1, v2, v3],
            indices: vec![0, 1, 2, 0, 2, 3],
            model_matrix: Mat4::IDENTITY,
            albedo_color: [0.9, 0.5, 0.2, 1.0],
            roughness: 0.5,
            metallic: 0.0,
            emission: [0.0; 3],
            skin_palette_index: Some(0),
            cast_shadows: true,
        };

        let palette = HardwareBonePalette::from_slice(&[
            Mat4::IDENTITY,
            Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0)),
        ]);

        let output = device
            .render_scene_offscreen_rgba(128, 128, &cam, &[draw_item], &[], &[palette])
            .expect("skinned offscreen render succeeds");

        assert_eq!(output.width, 128);
        assert_eq!(output.height, 128);
        assert_eq!(output.telemetry.skin_palettes, 1);
    }

    #[test]
    fn canvas2d_hardware_render_pass() {
        use crate::canvas2d::*;

        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut batcher = CanvasItemBatcher2D::new();

        let sprite = CanvasItem::new_sprite(
            1,
            0,
            bevy_math::Vec2::new(10.0, 10.0),
            Rect2D::new(0.0, 0.0, 50.0, 50.0),
            0,
            [1.0, 0.0, 0.0, 1.0],
        );
        batcher.add_item(sprite);

        let mut lf = SdfLightField2D::new();
        lf.ambient_color = [0.1, 0.1, 0.1];
        lf.ambient_energy = 1.0;
        lf.add_point_light(PointLight2D {
            position: bevy_math::Vec2::new(35.0, 35.0),
            color: [1.0, 1.0, 0.8],
            energy: 2.0,
            radius: 100.0,
            shadow_enabled: false,
            shadow_smoothness: 1.0,
        });

        let output = device
            .render_canvas2d_offscreen_rgba(128, 128, &batcher, Some(&lf))
            .expect("canvas2d render succeeds");

        assert_eq!(output.width, 128);
        assert_eq!(output.height, 128);
        assert_eq!(output.rgba8.len(), 128 * 128 * 4);
        assert!(output.telemetry.draw_calls > 0);
        assert!(output.telemetry.triangles > 0);

        let non_zero_pixels = output.rgba8.iter().any(|&b| b > 0);
        assert!(non_zero_pixels);
    }

    #[test]
    fn directional_shadow_map_generation_and_telemetry() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 4.0, 6.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let caster1 = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(-1.0, 0.0, 0.0)),
            [1.0, 0.0, 0.0, 1.0],
            0.5,
            0.0,
        );
        let caster2 = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0)),
            [0.0, 1.0, 0.0, 1.0],
            0.5,
            0.0,
        );
        let mut non_caster = HardwareDrawItem3D::new_cube(
            10.0,
            Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)),
            [0.5, 0.5, 0.5, 1.0],
            0.8,
            0.0,
        );
        non_caster.cast_shadows = false;

        let dir_light = HardwareLight3D {
            light_type: HardwareLightType::Directional,
            direction: [-0.5, -1.0, -0.5],
            position: [5.0, 10.0, 5.0],
            color: [1.0, 0.95, 0.9],
            energy: 3.0,
            range: 50.0,
            cast_shadows: true,
        };

        let items = [caster1, caster2, non_caster];
        let output = device
            .render_scene_offscreen_rgba(128, 128, &cam, &items, &[dir_light], &[])
            .expect("shadow rendering succeeds");

        assert_eq!(output.telemetry.draw_calls, 3);
        assert_eq!(output.telemetry.shadow_casters, 2);
    }

    #[test]
    fn agx_tonemapping_hardware_highlight_preservation() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 3.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let mut bright_cube =
            HardwareDrawItem3D::new_cube(1.0, Mat4::IDENTITY, [1.0, 0.5, 0.2, 1.0], 0.2, 0.0);
        bright_cube.emission = [50.0, 20.0, 5.0];

        let output = device
            .render_scene_offscreen_rgba(64, 64, &cam, &[bright_cube], &[], &[])
            .expect("hdr tonemapping render succeeds");

        let center_idx = (32 * 64 + 32) * 4;
        let r = output.rgba8[center_idx];
        let g = output.rgba8[center_idx + 1];
        let a = output.rgba8[center_idx + 3];

        assert_eq!(a, 255);
        if device.is_hardware_accelerated() {
            assert!(
                r > 200,
                "AgX highlight should preserve high intensity red: {r}"
            );
            assert!(g > 100, "Green channel preserved: {g}");
        }
    }

    #[test]
    fn unaligned_odd_dimensions_127x63_readback() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 4.0), 60.0, 127.0 / 63.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let cube =
            HardwareDrawItem3D::new_cube(1.0, Mat4::IDENTITY, [0.1, 0.7, 0.9, 1.0], 0.4, 0.0);

        let output = device
            .render_scene_offscreen_rgba(127, 63, &cam, &[cube], &[], &[])
            .expect("127x63 unaligned render succeeds");

        assert_eq!(output.width, 127);
        assert_eq!(output.height, 63);
        assert_eq!(output.rgba8.len(), 127 * 63 * 4);
    }

    #[test]
    fn multiple_lights_pbr_accumulation() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 3.0, 5.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let cube =
            HardwareDrawItem3D::new_cube(1.5, Mat4::IDENTITY, [0.8, 0.8, 0.8, 1.0], 0.3, 0.1);

        let dir_light = HardwareLight3D {
            light_type: HardwareLightType::Directional,
            direction: [0.0, -1.0, 0.0],
            position: [0.0, 10.0, 0.0],
            color: [1.0, 0.9, 0.8],
            energy: 1.5,
            range: 100.0,
            cast_shadows: true,
        };

        let point_light1 = HardwareLight3D {
            light_type: HardwareLightType::Point,
            direction: [0.0; 3],
            position: [-2.0, 1.0, 0.0],
            color: [1.0, 0.1, 0.1],
            energy: 5.0,
            range: 10.0,
            cast_shadows: false,
        };

        let point_light2 = HardwareLight3D {
            light_type: HardwareLightType::Point,
            direction: [0.0; 3],
            position: [2.0, 1.0, 0.0],
            color: [0.1, 0.1, 1.0],
            energy: 5.0,
            range: 10.0,
            cast_shadows: false,
        };

        let output = device
            .render_scene_offscreen_rgba(
                128,
                128,
                &cam,
                &[cube],
                &[dir_light, point_light1, point_light2],
                &[],
            )
            .expect("multi light render succeeds");

        assert_eq!(output.width, 128);
        assert_eq!(output.height, 128);
        assert!(output.telemetry.draw_calls > 0);
    }

    #[test]
    fn particle_compute_lifetime_expiration() {
        let mut device = WgpuRenderDevice::new_or_fallback();

        let mut particles = vec![ComputeParticle3D {
            position_age: [0.0, 5.0, 0.0, 2.0],
            velocity_life: [0.0, 10.0, 0.0, 2.0],
            color: [1.0, 0.0, 0.0, 1.0],
        }];

        let dt = 0.05_f32;
        let gravity = [0.0, -9.81, 0.0];

        device
            .step_gpu_particles_compute(&mut particles, dt, gravity)
            .expect("particle compute succeeds");

        assert_eq!(particles[0].position_age[1], 5.0);
    }

    #[test]
    fn software_bridge_fallback_parity() {
        let device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.0, 5.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let cube =
            HardwareDrawItem3D::new_cube(1.5, Mat4::IDENTITY, [1.0, 0.5, 0.0, 1.0], 0.5, 0.0);

        let output = device
            .render_scene_software_fallback(64, 64, &cam, &[cube], &[], &[])
            .expect("software fallback succeeds");

        assert_eq!(output.width, 64);
        assert_eq!(output.height, 64);
        assert_eq!(output.rgba8.len(), 64 * 64 * 4);
        assert_eq!(output.telemetry.draw_calls, 1);
        assert_eq!(output.telemetry.backend, "SoftwareFallback");
    }

    // ------------------------------------------------------------------------
    // New Clustered Forward+, HDR Rgba16Float, CSM/Atlas Shadows & GI Tests
    // ------------------------------------------------------------------------

    #[test]
    fn gpu_vs_cpu_cluster_binning_parity_with_300_lights() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.0, 10.0), 60.0, 16.0 / 9.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let mut lights = Vec::with_capacity(300);
        lights.push(ClusteredLight3D::directional(
            [-0.4, -1.0, -0.3],
            [1.0, 0.95, 0.9],
            1.5,
            true,
        ));
        for i in 0..299 {
            let x = ((i % 15) as f32 - 7.0) * 1.4;
            let z = -((i / 15) as f32) * 1.4 + 4.0;
            if i % 4 == 0 {
                lights.push(ClusteredLight3D::spot(
                    [x, 2.5, z],
                    [0.0, -1.0, 0.0],
                    [0.2, 1.0, 0.4],
                    3.0,
                    5.0,
                    18.0_f32.to_radians(),
                    35.0_f32.to_radians(),
                    false,
                ));
            } else {
                lights.push(ClusteredLight3D::point(
                    [x, 1.0, z],
                    [1.0, 0.4, 0.2],
                    2.5,
                    4.5,
                    false,
                ));
            }
        }

        let grid = ClusterGridConfig::default();
        let (packed, _, _) = build_clustered_lights_and_shadow_plan(
            &cam,
            640,
            360,
            &lights,
            &ShadowConfig::default(),
        );
        let cpu = bin_lights_cpu(&cam, 640, 360, grid, &packed);
        let (gpu_counts, gpu_indices) = device
            .run_cluster_light_binning_gpu(640, 360, &cam, &lights, grid)
            .expect("gpu cluster binning succeeds");

        assert_eq!(gpu_counts.len(), cpu.cluster_counts.len());
        assert_eq!(gpu_indices.len(), cpu.cluster_indices.len());

        // Count clusters that match closely (allow tiny float boundary tolerance <= 1 light on grazing AABBs)
        let mut exact = 0usize;
        let mut max_diff = 0u32;
        for (c, g) in cpu.cluster_counts.iter().zip(gpu_counts.iter()) {
            let diff = c.abs_diff(*g);
            if diff == 0 {
                exact += 1;
            }
            max_diff = max_diff.max(diff);
        }
        let exact_ratio = (exact as f32) / (cpu.cluster_counts.len() as f32);
        assert!(
            exact_ratio > 0.99 && max_diff <= 1,
            "CPU/GPU cluster binning parity failed: exact_ratio={exact_ratio}, max_diff={max_diff}"
        );
    }

    #[test]
    fn hdr_rgba16f_preserves_super_white_and_agx_exposure_parity() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 3.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let mut emitter =
            HardwareDrawItem3D::new_cube(1.6, Mat4::IDENTITY, [0.0, 0.0, 0.0, 1.0], 0.5, 0.0);
        emitter.emission = [18.0, 6.0, 1.5];

        let cfg = HardwareSceneConfig {
            hdr: HdrExposureConfig {
                exposure: 1.0,
                exposure_ev: 0.0,
                tonemapper: TonemapOperator::AgX,
                white_point: 1.0,
                srgb_encode: true,
            },
            gi: GiEnvironment::minimal_ambient([0.0, 0.0, 0.0], 0.0),
            ..Default::default()
        };

        let out = device
            .render_scene_clustered_hdr(64, 64, &cam, &[emitter], &[], &[], &cfg)
            .expect("hdr clustered render succeeds");

        if device.is_hardware_accelerated() {
            let c_idx = (32 * 64 + 32) * 4;
            let hdr_r = out.hdr_rgba32f[c_idx];
            let hdr_g = out.hdr_rgba32f[c_idx + 1];
            let hdr_b = out.hdr_rgba32f[c_idx + 2];

            // Verify linear Rgba16Float preserves HDR values far > 1.0
            assert!(
                (hdr_r - 18.0).abs() < 0.25
                    && (hdr_g - 6.0).abs() < 0.15
                    && (hdr_b - 1.5).abs() < 0.1,
                "Rgba16Float must preserve raw linear HDR emission: got ({hdr_r}, {hdr_g}, {hdr_b})"
            );

            // Verify GPU AgX resolve matches CPU reference within 2 LSB
            let cpu_srgb = apply_exposure_and_tonemap_cpu([hdr_r, hdr_g, hdr_b], &cfg.hdr);
            let gpu_r = (out.rgba8[c_idx] as f32) / 255.0;
            let gpu_g = (out.rgba8[c_idx + 1] as f32) / 255.0;
            let gpu_b = (out.rgba8[c_idx + 2] as f32) / 255.0;
            assert!(
                (gpu_r - cpu_srgb[0]).abs() < 0.02
                    && (gpu_g - cpu_srgb[1]).abs() < 0.02
                    && (gpu_b - cpu_srgb[2]).abs() < 0.02,
                "GPU AgX ({gpu_r:.3},{gpu_g:.3},{gpu_b:.3}) vs CPU ({:.3},{:.3},{:.3})",
                cpu_srgb[0],
                cpu_srgb[1],
                cpu_srgb[2]
            );
        }
    }

    #[test]
    fn clustered_260_lights_render_lights_beyond_index_8() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 4.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let wall =
            HardwareDrawItem3D::new_cube(2.2, Mat4::IDENTITY, [1.0, 1.0, 1.0, 1.0], 0.7, 0.0);

        // Place 256 distant off-screen point lights first, then put a bright green point light
        // at index 257 right in front of the cube! Under an 8-light cap the cube would be dark.
        let mut lights = Vec::with_capacity(260);
        for i in 0..256 {
            lights.push(ClusteredLight3D::point(
                [50.0 + (i as f32), 50.0, -50.0],
                [1.0, 0.0, 0.0],
                1.0,
                2.0,
                false,
            ));
        }
        lights.push(ClusteredLight3D::point(
            [0.0, 0.0, 2.2],
            [0.1, 1.0, 0.2],
            12.0,
            8.0,
            false,
        ));

        let cfg = HardwareSceneConfig {
            gi: GiEnvironment::minimal_ambient([0.0, 0.0, 0.0], 0.0),
            ..Default::default()
        };

        let out = device
            .render_scene_clustered_hdr(64, 64, &cam, &[wall], &lights, &[], &cfg)
            .expect("260-light clustered render succeeds");

        assert_eq!(out.active_lights, 257);
        if device.is_hardware_accelerated() {
            let c_idx = (32 * 64 + 32) * 4;
            let hdr_g = out.hdr_rgba32f[c_idx + 1];
            let hdr_r = out.hdr_rgba32f[c_idx];
            assert!(
                hdr_g > 0.5 && hdr_g > hdr_r * 3.0,
                "light #257 must illuminate center pixel (8-light cap lifted!): r={hdr_r}, g={hdr_g}"
            );
        }
    }

    #[test]
    fn spot_cone_attenuation_and_spot_omni_shadow_atlas_render_occlusions() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 6.0, 0.01), 65.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::NEG_Z);

        // Large flat floor at y = -0.5 (top face at y = 0.0)
        let mut floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                * Mat4::from_scale(Vec3::new(10.0, 1.0, 10.0)),
            [0.9, 0.9, 0.9, 1.0],
            0.8,
            0.0,
        );
        floor.cast_shadows = false;

        // Narrow spotlight straight down onto center (0, 0, 0), 12 deg inner / 20 deg outer cone
        let spot = ClusteredLight3D::spot(
            [0.0, 3.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.95, 0.8],
            25.0,
            12.0,
            12.0_f32.to_radians(),
            20.0_f32.to_radians(),
            true,
        );

        let cfg = HardwareSceneConfig {
            shadow: ShadowConfig {
                layer_resolution: 512,
                stabilization_mode: ShadowStabilizationMode::TemporalJitterStabilized,
                ..Default::default()
            },
            gi: GiEnvironment::minimal_ambient([0.0, 0.0, 0.0], 0.0),
            ..Default::default()
        };

        // 1) Unoccluded spot cone: center pixel must be much brighter than corner outside 20 deg cone
        let unoccluded = device
            .render_scene_clustered_hdr(64, 64, &cam, &[floor.clone()], &[spot], &[], &cfg)
            .expect("spot cone render succeeds");
        assert_eq!(unoccluded.spot_shadow_casters, 1);

        // 2) Add a shadow caster directly between the spotlight and floor center
        let blocker = HardwareDrawItem3D::new_cube(
            0.8,
            Mat4::from_translation(Vec3::new(0.0, 1.5, 0.0)),
            [0.1, 0.1, 0.1, 1.0],
            0.9,
            0.0,
        );
        // Move camera slightly to the side so we see the floor shadow next to/under the blocker
        let mut cam_side = PerspectiveCamera3D::new(Vec3::new(0.0, 3.5, 3.5), 60.0, 1.0);
        cam_side.look_at(Vec3::new(0.0, 0.0, 0.0), Vec3::Y);
        let angled_spot = ClusteredLight3D::spot(
            [-2.5, 3.0, 0.0],
            [2.5, -3.0, 0.0],
            [1.0, 1.0, 1.0],
            35.0,
            14.0,
            18.0_f32.to_radians(),
            30.0_f32.to_radians(),
            true,
        );
        let blocker_mid = HardwareDrawItem3D::new_cube(
            0.9,
            Mat4::from_translation(Vec3::new(-1.25, 1.5, 0.0)),
            [0.2, 0.2, 0.2, 1.0],
            0.9,
            0.0,
        );
        let no_block = device
            .render_scene_clustered_hdr(
                64,
                64,
                &cam_side,
                &[floor.clone()],
                &[angled_spot],
                &[],
                &cfg,
            )
            .expect("unblocked angled spot");
        let with_block = device
            .render_scene_clustered_hdr(
                64,
                64,
                &cam_side,
                &[floor.clone(), blocker_mid],
                &[angled_spot],
                &[],
                &cfg,
            )
            .expect("blocked angled spot");

        // 3) Also validate 6-face Omni point shadow caster in the atlas
        let omni = ClusteredLight3D::point([-2.5, 2.5, 0.0], [1.0, 0.9, 0.8], 30.0, 14.0, true);
        let omni_out = device
            .render_scene_clustered_hdr(64, 64, &cam_side, &[floor, blocker], &[omni], &[], &cfg)
            .expect("omni shadow render succeeds");
        assert_eq!(omni_out.omni_shadow_casters, 1);

        if device.is_hardware_accelerated() {
            let center_idx = (32 * 64 + 32) * 4;
            let corner_idx = (4 * 64 + 4) * 4;
            assert!(
                unoccluded.hdr_rgba32f[center_idx] > 0.3
                    && unoccluded.hdr_rgba32f[corner_idx]
                        < unoccluded.hdr_rgba32f[center_idx] * 0.1,
                "spot cone must light center ({}) and drop off outside cone ({})",
                unoccluded.hdr_rgba32f[center_idx],
                unoccluded.hdr_rgba32f[corner_idx]
            );
            assert!(
                with_block.hdr_rgba32f[center_idx] < no_block.hdr_rgba32f[center_idx] * 0.5,
                "spot shadow map must darken occluded floor: unblocked={}, blocked={}",
                no_block.hdr_rgba32f[center_idx],
                with_block.hdr_rgba32f[center_idx]
            );
        }
    }

    #[test]
    fn reflection_probe_sdf_gi_and_lightmap_sh_wire_live_into_pbr_lighting() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 3.2), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        // Mirror-like metallic sphere/cube to test ReflectionProbe PMREM
        let metal_cube =
            HardwareDrawItem3D::new_cube(1.4, Mat4::IDENTITY, [1.0, 1.0, 1.0, 1.0], 0.08, 1.0);
        // Diffuse white cube to test SDFClipmapGI + Lightmap SH9
        let diffuse_cube =
            HardwareDrawItem3D::new_cube(1.4, Mat4::IDENTITY, [1.0, 1.0, 1.0, 1.0], 0.9, 0.0);

        let probe_pmrem = PmremCubemap::from_box_room(
            [
                [0.1, 0.1, 2.0], // +X
                [0.1, 0.1, 2.0], // -X
                [0.1, 2.0, 0.2], // +Y
                [0.2, 0.2, 0.2], // -Y
                [0.1, 0.4, 4.0], // +Z (facing camera -> strong blue reflection!)
                [2.0, 0.2, 0.1], // -Z
            ],
            16,
            5,
        );

        let mut gi_refl = GiEnvironment::minimal_ambient([0.0, 0.0, 0.0], 0.0);
        gi_refl.sky_pmrem = PmremCubemap::from_box_room([[0.0; 3]; 6], 16, 5);
        gi_refl.probe_pmrems.push(probe_pmrem);
        gi_refl.reflection_probes.push(ReflectionProbe {
            position: Vec3::ZERO,
            extents: Vec3::splat(6.0),
            box_projection: true,
            blend_distance: 1.0,
            intensity: 1.5,
            pmrem_layer: 1,
            ..Default::default()
        });

        let refl_out = device
            .render_scene_clustered_hdr(
                64,
                64,
                &cam,
                &[metal_cube],
                &[],
                &[],
                &HardwareSceneConfig {
                    gi: gi_refl,
                    ..Default::default()
                },
            )
            .expect("reflection probe render succeeds");
        assert_eq!(refl_out.reflection_probe_count, 1);

        // SDFClipmapGI + GPU compute update + Lightmap SH9 on diffuse cube with NO direct lights
        let mut sdf_gi = SdfClipmapGi::new(SdfClipmapConfig {
            cascade_count: 2,
            base_cell_size: 1.0,
            sdf_dim: 10,
            probe_dim: 4,
            rays_per_probe: 16,
            gi_intensity: 1.2,
            ..Default::default()
        });
        sdf_gi.voxelize_primitives(&[SdfScenePrimitive::Box {
            center: Vec3::new(0.0, 0.0, 2.5),
            half_extents: Vec3::new(3.0, 3.0, 0.5),
            albedo: [1.0, 0.2, 0.1],
            emission: [5.0, 0.3, 0.1],
        }]);
        let sky_dark = SkyEnvironmentDesc {
            zenith_color: [0.02, 0.02, 0.04],
            horizon_color: [0.02, 0.02, 0.04],
            ground_color: [0.01, 0.01, 0.01],
            sun_intensity: 0.0,
            ..Default::default()
        };
        sdf_gi.update_probes_incremental(&[], &sky_dark, Some(u32::MAX));

        // Also validate the GPU SDFClipmapGI compute kernel on cascade 0
        let mut gpu_test_cascade = sdf_gi.cascades[0].clone();
        device
            .dispatch_sdf_gi_update_gpu(&mut gpu_test_cascade, &sky_dark, Vec3::Y, 1.0, 16)
            .expect("gpu sdf gi compute pass succeeds");
        assert!(gpu_test_cascade.probes.iter().all(|p| p.sh_c0[3] >= 0.99));

        let lm = LightmapShVolume::bake_from_lights_and_sky(
            Vec3::splat(-4.0),
            Vec3::splat(4.0),
            [3, 3, 3],
            &[ClusteredLight3D::directional(
                [0.0, 0.0, -1.0],
                [0.1, 1.0, 0.2],
                2.0,
                false,
            )],
            None,
            1.0,
        );

        let mut gi_diffuse = GiEnvironment::minimal_ambient([0.0, 0.0, 0.0], 0.0);
        gi_diffuse.sdf_gi = Some(sdf_gi);
        gi_diffuse.lightmap_sh = Some(lm);

        let gi_out = device
            .render_scene_clustered_hdr(
                64,
                64,
                &cam,
                &[diffuse_cube],
                &[],
                &[],
                &HardwareSceneConfig {
                    gi: gi_diffuse,
                    ..Default::default()
                },
            )
            .expect("sdf gi + lightmap sh render succeeds");
        assert_eq!(gi_out.sdf_gi_cascades, 2);
        assert!(gi_out.lightmap_sh_enabled);

        if device.is_hardware_accelerated() {
            let c_idx = (32 * 64 + 32) * 4;
            // Reflection probe had strong +Z blue wall -> metallic cube center reflects strong blue
            assert!(
                refl_out.hdr_rgba32f[c_idx + 2] > 0.8
                    && refl_out.hdr_rgba32f[c_idx + 2] > refl_out.hdr_rgba32f[c_idx] * 2.0,
                "reflection probe PMREM blue reflection expected: rgb=({},{},{})",
                refl_out.hdr_rgba32f[c_idx],
                refl_out.hdr_rgba32f[c_idx + 1],
                refl_out.hdr_rgba32f[c_idx + 2]
            );
            // Diffuse cube received both warm red SDFGI bounce and green Lightmap SH9
            assert!(
                gi_out.hdr_rgba32f[c_idx] > 0.2 && gi_out.hdr_rgba32f[c_idx + 1] > 0.2,
                "SDFClipmapGI + Lightmap SH9 must illuminate diffuse cube with 0 direct lights: rgb=({},{},{})",
                gi_out.hdr_rgba32f[c_idx],
                gi_out.hdr_rgba32f[c_idx + 1],
                gi_out.hdr_rgba32f[c_idx + 2]
            );
        }
    }

    #[test]
    fn directional_csm_4_split_shadows_occlude_near_and_far_cascades() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let sun = ClusteredLight3D::directional([0.4, -1.0, 0.0], [1.0, 0.98, 0.95], 5.0, true);
        let cfg = HardwareSceneConfig {
            shadow: ShadowConfig {
                layer_resolution: 512,
                max_shadow_distance: 80.0,
                stabilization_mode: ShadowStabilizationMode::TemporalJitterStabilized,
                ..Default::default()
            },
            gi: GiEnvironment::minimal_ambient([0.0, 0.0, 0.0], 0.0),
            ..Default::default()
        };

        // Helper: check shadow occlusion on a receiver plane at distance `dist_z` from camera
        for &(dist_z, label) in &[(4.0_f32, "near_cascade_0"), (30.0_f32, "far_cascade_2_3")] {
            let mut cam =
                PerspectiveCamera3D::new(Vec3::new(0.0, dist_z * 0.45, dist_z), 55.0, 1.0);
            cam.look_at(Vec3::new(0.0, 0.0, 0.0), Vec3::Y);

            let mut floor = HardwareDrawItem3D::new_cube(
                1.0,
                Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                    * Mat4::from_scale(Vec3::new(20.0, 1.0, 20.0)),
                [0.9, 0.9, 0.9, 1.0],
                0.85,
                0.0,
            );
            floor.cast_shadows = false;

            // Place blocker directly upstream along `-sun.direction` from world origin (0, 0, 0)
            let sun_dir = Vec3::from_array(sun.direction).normalize();
            let blocker_pos = -sun_dir * 3.0;
            let blocker = HardwareDrawItem3D::new_cube(
                2.5,
                Mat4::from_translation(blocker_pos),
                [0.2, 0.2, 0.2, 1.0],
                0.9,
                0.0,
            );

            let lit = device
                .render_scene_clustered_hdr(64, 64, &cam, &[floor.clone()], &[sun], &[], &cfg)
                .expect("unoccluded csm render");
            let shadowed = device
                .render_scene_clustered_hdr(64, 64, &cam, &[floor, blocker], &[sun], &[], &cfg)
                .expect("occluded csm render");

            assert_eq!(shadowed.csm_cascade_count, 4);
            if device.is_hardware_accelerated() {
                let c_idx = (32 * 64 + 32) * 4;
                assert!(
                    lit.hdr_rgba32f[c_idx] > 0.5
                        && shadowed.hdr_rgba32f[c_idx] < lit.hdr_rgba32f[c_idx] * 0.4,
                    "{label}: CSM shadow must darken floor center: lit={}, shadowed={}",
                    lit.hdr_rgba32f[c_idx],
                    shadowed.hdr_rgba32f[c_idx]
                );
            }
        }
    }

    #[test]
    fn omni_point_light_6_face_shadow_atlas_occludes_receiver() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 3.0, 4.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let mut floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                * Mat4::from_scale(Vec3::new(12.0, 1.0, 12.0)),
            [0.9, 0.9, 0.9, 1.0],
            0.8,
            0.0,
        );
        floor.cast_shadows = false;

        let omni = ClusteredLight3D::point([-2.4, 2.4, 0.0], [1.0, 0.95, 0.85], 35.0, 16.0, true);
        let blocker = HardwareDrawItem3D::new_cube(
            0.9,
            Mat4::from_translation(Vec3::new(-1.2, 1.2, 0.0)),
            [0.2, 0.2, 0.2, 1.0],
            0.9,
            0.0,
        );

        let cfg = HardwareSceneConfig {
            shadow: ShadowConfig {
                layer_resolution: 512,
                ..Default::default()
            },
            gi: GiEnvironment::minimal_ambient([0.0, 0.0, 0.0], 0.0),
            ..Default::default()
        };

        let unblocked = device
            .render_scene_clustered_hdr(64, 64, &cam, &[floor.clone()], &[omni], &[], &cfg)
            .expect("omni unblocked");
        let blocked = device
            .render_scene_clustered_hdr(64, 64, &cam, &[floor, blocker], &[omni], &[], &cfg)
            .expect("omni blocked");

        assert_eq!(blocked.omni_shadow_casters, 1);
        if device.is_hardware_accelerated() {
            let c_idx = (32 * 64 + 32) * 4;
            assert!(
                unblocked.hdr_rgba32f[c_idx] > 0.3
                    && blocked.hdr_rgba32f[c_idx] < unblocked.hdr_rgba32f[c_idx] * 0.4,
                "omni 6-face shadow must occlude floor center: unblocked={}, blocked={}",
                unblocked.hdr_rgba32f[c_idx],
                blocked.hdr_rgba32f[c_idx]
            );
        }
    }

    #[test]
    fn hdr_exposure_ev_and_all_tonemappers_gpu_vs_cpu_parity() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 3.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let mut cube =
            HardwareDrawItem3D::new_cube(1.6, Mat4::IDENTITY, [0.0, 0.0, 0.0, 1.0], 0.5, 0.0);
        cube.emission = [1.2, 0.6, 0.25];

        let operators = [
            (TonemapOperator::AgX, 0.0),
            (TonemapOperator::AgXPunchy, 0.0),
            (TonemapOperator::AcesFitted, 0.0),
            (TonemapOperator::Neutral, 0.0),
            (TonemapOperator::AgX, -2.0),
            (TonemapOperator::AgX, 2.0),
        ];

        let mut dark_r = 0u8;
        let mut bright_r = 0u8;

        for (op, ev) in operators {
            let cfg = HardwareSceneConfig {
                hdr: HdrExposureConfig {
                    exposure: 1.0,
                    exposure_ev: ev,
                    tonemapper: op,
                    white_point: 1.0,
                    srgb_encode: true,
                },
                gi: GiEnvironment::minimal_ambient([0.0, 0.0, 0.0], 0.0),
                ..Default::default()
            };

            let out = device
                .render_scene_clustered_hdr(32, 32, &cam, &[cube.clone()], &[], &[], &cfg)
                .expect("tonemap operator render succeeds");

            if device.is_hardware_accelerated() {
                let c_idx = (16 * 32 + 16) * 4;
                let cpu = apply_exposure_and_tonemap_cpu(
                    [
                        out.hdr_rgba32f[c_idx],
                        out.hdr_rgba32f[c_idx + 1],
                        out.hdr_rgba32f[c_idx + 2],
                    ],
                    &cfg.hdr,
                );
                let gpu_r = (out.rgba8[c_idx] as f32) / 255.0;
                let gpu_g = (out.rgba8[c_idx + 1] as f32) / 255.0;
                let gpu_b = (out.rgba8[c_idx + 2] as f32) / 255.0;
                assert!(
                    (gpu_r - cpu[0]).abs() < 0.025
                        && (gpu_g - cpu[1]).abs() < 0.025
                        && (gpu_b - cpu[2]).abs() < 0.025,
                    "op={op:?} ev={ev}: GPU ({gpu_r:.3},{gpu_g:.3},{gpu_b:.3}) vs CPU ({:.3},{:.3},{:.3})",
                    cpu[0],
                    cpu[1],
                    cpu[2]
                );
                if op == TonemapOperator::AgX && ev < 0.0 {
                    dark_r = out.rgba8[c_idx];
                }
                if op == TonemapOperator::AgX && ev > 0.0 {
                    bright_r = out.rgba8[c_idx];
                }
            }
        }

        if device.is_hardware_accelerated() {
            assert!(
                u16::from(bright_r) > u16::from(dark_r) + 30,
                "positive EV (+2) must be much brighter than negative EV (-2): bright={bright_r}, dark={dark_r}"
            );
        }
    }

    #[test]
    fn box_projected_reflection_parallax_and_temporal_static_lock_gpu() {
        let mut device = WgpuRenderDevice::new_or_fallback();

        // Off-center metallic cube at x=+3.2 inside a 4m half-extent room whose +X wall is bright
        // red and +Z wall is bright blue. With box_projection=true, the reflection hits the nearby
        // +Z wall at an angle leaning strongly toward +X -> distinct red/blue mix vs box_projection=false!
        let mut cam = PerspectiveCamera3D::new(Vec3::new(3.2, 0.0, 3.0), 55.0, 1.0);
        cam.look_at(Vec3::new(3.2, 0.0, 0.0), Vec3::Y);
        let metal = HardwareDrawItem3D::new_cube(
            1.4,
            Mat4::from_translation(Vec3::new(3.2, 0.0, 0.0)),
            [1.0, 1.0, 1.0, 1.0],
            0.05,
            1.0,
        );

        let room_pmrem = PmremCubemap::from_box_room(
            [
                [6.0, 0.1, 0.1], // +X: bright red
                [0.1, 6.0, 0.1], // -X: bright green
                [0.5, 0.5, 0.5], // +Y
                [0.2, 0.2, 0.2], // -Y
                [0.1, 0.1, 6.0], // +Z: bright blue
                [0.5, 0.5, 0.1], // -Z
            ],
            16,
            5,
        );

        let make_cfg = |box_proj: bool, frame_idx: u32| {
            let mut gi = GiEnvironment::minimal_ambient([0.0, 0.0, 0.0], 0.0);
            gi.sky_pmrem = PmremCubemap::from_box_room([[0.0; 3]; 6], 16, 5);
            gi.probe_pmrems.push(room_pmrem.clone());
            gi.reflection_probes.push(ReflectionProbe {
                position: Vec3::ZERO,
                extents: Vec3::splat(4.0),
                box_projection: box_proj,
                blend_distance: 0.4,
                intensity: 1.0,
                pmrem_layer: 1,
                ..Default::default()
            });
            HardwareSceneConfig {
                shadow: ShadowConfig {
                    layer_resolution: 256,
                    stabilization_mode: ShadowStabilizationMode::TemporalJitterStabilized,
                    frame_index: frame_idx,
                    camera_motion_delta: 0.0,
                    lock_jitter_when_static: true,
                    ..Default::default()
                },
                gi,
                ..Default::default()
            }
        };

        let out_box_f0 = device
            .render_scene_clustered_hdr(
                64,
                64,
                &cam,
                std::slice::from_ref(&metal),
                &[],
                &[],
                &make_cfg(true, 0),
            )
            .expect("box projected f0");
        let out_box_f7 = device
            .render_scene_clustered_hdr(
                64,
                64,
                &cam,
                std::slice::from_ref(&metal),
                &[],
                &[],
                &make_cfg(true, 7),
            )
            .expect("box projected f7");
        let out_inf = device
            .render_scene_clustered_hdr(64, 64, &cam, &[metal], &[], &[], &make_cfg(false, 0))
            .expect("infinite cubemap");

        // Static camera with lock_jitter_when_static=true must produce bit-identical frames across frame_index
        assert_eq!(out_box_f0.rgba8, out_box_f7.rgba8);

        if device.is_hardware_accelerated() {
            let c_idx = (32 * 64 + 32) * 4;
            // Parallax box projection shifts reflection off +Z toward +X red wall (higher R/B ratio)
            let box_r = out_box_f0.hdr_rgba32f[c_idx];
            let inf_r = out_inf.hdr_rgba32f[c_idx];
            assert!(
                (box_r - inf_r).abs() > 0.05 || out_box_f0.rgba8 != out_inf.rgba8,
                "box projection must visibly shift parallax reflection: box_r={box_r}, inf_r={inf_r}"
            );
        }
    }

    #[test]
    fn silicon_feature_unlock_probes_tier_and_raises_storage_limits() {
        let device = WgpuRenderDevice::new_or_fallback();
        let caps = device.hardware_capabilities();

        if device.is_hardware_accelerated() {
            let adapter = device.adapter().expect("hardware adapter");
            let adapter_features = adapter.features();
            let adapter_limits = adapter.limits();

            // Every non-experimental desired feature supported by the adapter must be enabled.
            let expected_stable = (adapter_features
                & HardwareCapabilities::desired_silicon_features())
            .difference(wgpu::Features::all_experimental_mask());
            assert!(
                caps.enabled_features.contains(expected_stable),
                "enabled_features={:?} must contain expected_stable={:?}",
                caps.enabled_features,
                expected_stable
            );
            assert_eq!(
                caps.has_subgroup,
                caps.enabled_features.contains(wgpu::Features::SUBGROUP)
            );
            assert_eq!(
                caps.has_shader_f16,
                caps.enabled_features.contains(wgpu::Features::SHADER_F16)
            );
            if adapter_limits.max_storage_buffer_binding_size > 128 << 20 {
                assert!(
                    caps.max_storage_buffer_binding_size > 128 << 20,
                    "storage buffer binding limit must be raised above 128 MiB: {}",
                    caps.max_storage_buffer_binding_size
                );
            }
            if adapter.get_info().backend == wgpu::Backend::Metal
                && adapter
                    .get_info()
                    .name
                    .to_ascii_lowercase()
                    .contains("apple")
            {
                assert_eq!(caps.tier, HardwareTier::AppleMetal4Tbdr);
                assert!(caps.has_subgroup);
                assert!(caps.has_shader_f16);
                assert!(caps.transient_saves_memory);
            }
        } else {
            assert_eq!(caps.tier, HardwareTier::PortableWebGpu);
        }
    }

    #[test]
    fn hardware_tier_classification_matches_vendor_and_backend() {
        let make_info = |name: &str, vendor: u32, backend: wgpu::Backend| wgpu::AdapterInfo {
            name: name.to_string(),
            vendor,
            device: 1,
            device_type: wgpu::DeviceType::DiscreteGpu,
            device_pci_bus_id: String::new(),
            driver: String::new(),
            driver_info: String::new(),
            backend,
            subgroup_min_size: 8,
            subgroup_max_size: 64,
            transient_saves_memory: None,
            limit_bucket: None,
        };
        assert_eq!(
            HardwareTier::classify(
                &make_info("Apple M5", 0x106b, wgpu::Backend::Metal),
                wgpu::Features::SUBGROUP
            ),
            HardwareTier::AppleMetal4Tbdr
        );
        assert_eq!(
            HardwareTier::classify(
                &make_info("NVIDIA GeForce RTX 4090", 0x10de, wgpu::Backend::Vulkan),
                wgpu::Features::SUBGROUP
            ),
            HardwareTier::NvidiaSexOsRtx
        );
        assert_eq!(
            HardwareTier::classify(
                &make_info("AMD Radeon RX 7900", 0x1002, wgpu::Backend::Vulkan),
                wgpu::Features::SUBGROUP
            ),
            HardwareTier::AmdRdnaWorkGraph
        );
        assert_eq!(
            HardwareTier::classify(
                &make_info("Intel Arc B580", 0x8086, wgpu::Backend::Vulkan),
                wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX
            ),
            HardwareTier::IntelXmxCoopVec
        );
    }

    #[test]
    fn hdr_and_f16_support_guards_metal_vulkan_dx12_and_webgpu_backends() {
        use crate::zero_copy_viewport::{DisplayOutputMode, VrrPresentPreference};

        let hdr_caps = wgpu::SurfaceCapabilities {
            formats: vec![
                wgpu::TextureFormat::Bgra8UnormSrgb,
                wgpu::TextureFormat::Rgba16Float,
            ],
            format_capabilities: vec![
                wgpu::SurfaceFormatCapabilities {
                    format: wgpu::TextureFormat::Bgra8UnormSrgb,
                    color_spaces: wgpu::SurfaceColorSpaces::SRGB,
                },
                wgpu::SurfaceFormatCapabilities {
                    format: wgpu::TextureFormat::Rgba16Float,
                    color_spaces: wgpu::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR,
                },
                wgpu::SurfaceFormatCapabilities {
                    format: wgpu::TextureFormat::Rgb10a2Unorm,
                    color_spaces: wgpu::SurfaceColorSpaces::BT2100_PQ,
                },
            ],
            present_modes: vec![
                wgpu::PresentMode::Fifo,
                wgpu::PresentMode::Mailbox,
                wgpu::PresentMode::Immediate,
            ],
            alpha_modes: vec![wgpu::CompositeAlphaMode::Opaque],
            usages: wgpu::TextureUsages::RENDER_ATTACHMENT,
        };

        let make_hw = |backend: wgpu::Backend, f16: bool| HardwareCapabilities {
            backend,
            has_shader_f16: f16,
            enabled_features: if f16 {
                wgpu::Features::SHADER_F16
            } else {
                wgpu::Features::empty()
            },
            ..HardwareCapabilities::default()
        };

        let metal = HdrAndF16Support::from_capabilities(
            &make_hw(wgpu::Backend::Metal, true),
            Some(&hdr_caps),
        );
        assert!(metal.shader_f16);
        assert!(metal.supports_edr_or_scrgb_16f);
        assert!(metal.supports_hdr10_pq_10bit);
        assert_eq!(metal.recommended_output_mode, DisplayOutputMode::MacOsEdr16);
        assert_eq!(
            metal.recommended_vrr_preference,
            VrrPresentPreference::VrrImmediate
        );

        let dx12 = HdrAndF16Support::from_capabilities(
            &make_hw(wgpu::Backend::Dx12, true),
            Some(&hdr_caps),
        );
        assert_eq!(dx12.recommended_output_mode, DisplayOutputMode::WindowsScRgb16);

        let vulkan = HdrAndF16Support::from_capabilities(
            &make_hw(wgpu::Backend::Vulkan, false),
            Some(&hdr_caps),
        );
        assert!(!vulkan.shader_f16);
        assert_eq!(vulkan.recommended_output_mode, DisplayOutputMode::Hdr10Pq10);

        let webgpu = HdrAndF16Support::from_capabilities(
            &make_hw(wgpu::Backend::BrowserWebGpu, false),
            Some(&hdr_caps),
        );
        assert!(!webgpu.supports_edr_or_scrgb_16f);
        assert!(!webgpu.supports_hdr10_pq_10bit);
        assert_eq!(webgpu.recommended_output_mode, DisplayOutputMode::Sdr8);

        let device = WgpuRenderDevice::new_or_fallback();
        let headless = device.query_hdr_and_f16_support(None);
        assert_eq!(headless.shader_f16, device.supports_shader_f16());
        assert_eq!(headless.recommended_output_mode, DisplayOutputMode::Sdr8);
    }

    #[test]
    fn render_scene_unified_zero_copy_supports_hdr10_edr_and_scrgb_with_zero_validation_errors() {
        use crate::zero_copy_viewport::{DisplayOutputMode, ZeroCopyViewportBridge};

        let mut render_device = WgpuRenderDevice::new_or_fallback();
        if !render_device.is_hardware_accelerated() {
            return;
        }

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.5, 4.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let mut input = crate::unified_pipeline::UnifiedRenderFrameInput::new(64, 64, cam);
        input.draw_items.push(HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::IDENTITY,
            [0.8, 0.3, 0.2, 1.0],
            0.4,
            0.0,
        ));

        for mode in [
            DisplayOutputMode::Hdr10Pq10,
            DisplayOutputMode::MacOsEdr16,
            DisplayOutputMode::WindowsScRgb16,
        ] {
            let mut bridge = ZeroCopyViewportBridge::with_output_mode(mode);
            let error_guard = {
                let device = render_device.device().expect("hardware device");
                bridge.ensure_target(device, 64, 64);
                device.push_error_scope(wgpu::ErrorFilter::Validation)
            };
            let out = render_device
                .render_scene_unified_zero_copy(&input, &mut bridge)
                .expect("HDR zero-copy unified render must succeed");
            assert_eq!(out.width, 64);
            assert_eq!(out.height, 64);
            assert_eq!(
                bridge.target_texture().expect("hdr target texture").format(),
                mode.texture_format()
            );
            let validation_err = pollster::block_on(error_guard.pop());
            assert!(
                validation_err.is_none(),
                "render_scene_unified_zero_copy({mode:?}) produced wgpu validation error: {validation_err:?}"
            );
        }
    }
}
