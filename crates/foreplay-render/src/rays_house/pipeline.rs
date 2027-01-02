// SPDX-License-Identifier: MPL-2.0
//! Resident Rays House M1–M3 Pre-Tonemap GPU Pipeline (`foreplay-render::rays_house::pipeline`).
//!
//! Orchestrates all three Rays House milestones directly inside [`UnifiedSceneRenderer`] with
//! zero steady-state GPU allocations, zero frame-loop CPU readbacks, and 4K-safe limits:
//! - **Incremental [`GpuSceneContract`] sync**: separates `StructureVersion` (BLAS rebuilds) from
//!   `TransformVersion` (TLAS updates) and `LightVersion` (`LightTree` + `LightRemap`), tracking
//!   `INSTANCE_FLAG_LEANS` / `INSTANCE_FLAG_MOVING_CASTER` / `INSTANCE_FLAG_GLASS_OR_WATER`.
//! - **Milestone 1 (`enable_rt_shadows`)**: dual `WgpuRayQuery` (hardware Metal/DX12/Vulkan RT)
//!   and `Cwbvh8Compute` direct shadow rays + `SoftwareOmm64` filtering.
//! - **Milestone 2 (`enable_restir_di`)**: GPU-resident `LightTree` (`0.125` defensive mixture),
//!   decoupled light picking, motion-vector temporal reprojection, `LightRemap` translation,
//!   geometry validation, moving-caster visibility recheck excluding `INSTANCE_FLAG_LEANS`.
//! - **Milestone 3 (`enable_rt_gi_bounce`, `enable_restir_pg`, `enable_haar_nrc`,
//!   `enable_foreplay_denoiser`, `enable_foreplay_sr`)**: 1-bounce diffuse+specular GI with
//!   `ReSTIR PG` guiding, online GPU `Haar-NRC` train/infer, `RadianceCascadeTier` &
//!   `ContactShadowSdfPass` hooks, `ForeplayDenoiser` (`GlassInFactor`, `SpecularMotionAt`,
//!   Multi-Layer Reservoir Splatting, foliage jitter guard), and `ForeplaySR` upscaling.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_core::causal_field::{ClusterProjectionDelta, WorldFieldCell32};

use crate::PerspectiveCamera3D;
use crate::arbor_nanite_gpu::SoftwareOmm64;
use crate::cine_postprocess::{
    CinemaCartridgeGpuRunner, CinemaStockCartridge, FilmPostConfig, FusedPixSomaCineGpuRunner,
    RealVideoCameraConfig, TemporalCinemaConfig, TemporalCinemaStabilizerGpuRunner,
    WGSL_REAL_VIDEO_CAMERA_PASS,
};
use crate::clob_v2::ClobV2;
use crate::clustered_lighting::ClusteredLight3D;
use crate::gaussian_causal_splats::RelightableCausalSplat48;
use crate::gpu_pathtracer::GpuPathTriangle;
use crate::gpu_scratch::{
    ComputeBinding, FNV1A_64_OFFSET, GpuAllocMetrics, GpuBufferPool, bgl_buffer,
    create_compute_bgl, fnv1a_bytes, fnv1a_mix_u64,
};
use crate::gpu_visbuf_3dgs_sr::{
    ForeplaySrConfig, ForeplaySrPreparedDispatch, ForeplaySrUpscaler,
};
use crate::hybrid_rt_gi::{ContactShadowSdfPass, GpuSdfOccluder};
use crate::lumen_zero::{LumenZeroConfig, RadianceCascadeTier};
use crate::neural_wavelet_gi::WaveletShCoeff16;
use crate::occlusion_cull::Occluder3D;
use crate::sexos_gpu::Cwbvh8Node;
use crate::unified_pipeline::UnifiedRenderFrameInput;
use crate::wavefront_restir::{CompactRestirReservoir16, RESTIR_PG_GRID_CELLS, RestirPgCell};
use crate::wgpu_backend::{HardwareLightType, RenderHardwareError, WgpuRenderDevice};

use super::backend::{
    BackendSyncStats, Cwbvh8ComputeBackend, MAX_SAFE_STORAGE_BINDING_BYTES, RayBackendError,
    RayHitResult, build_relightable_splat_cwbvh8, compute_2d_dispatch_dims,
    compute_image_dispatch_dims,
};
use super::causal_matsynth::{
    CausalEcoFeedback, CausalMatsynthPipeline, CausalMatsynthScene, CausalSurfaceEvalAux,
    MatsynthCausalTile,
};
use super::denoiser::{
    C_FACTOR_FLOOR, DEFAULT_FAST_FRAMES_COUNT, DEFAULT_JITTER_STILLNESS_PX,
    DEFAULT_MAX_HISTORY_LENGTH, DenoiserPixelInput, ForeplayDenoiserUniforms,
    ForeplayDenoiserWeights, MicroSssParams, PIXSOMA_V2_WEIGHT_BYTES,
    PixSomaV2GpuRunner, PixSomaV2Scale, PixSomaV2Weights, PixSomaV2WeightsError,
    PortraitRealismConfig, PortraitSurfaceGuide,
    QuantizedConv3x3UniformWeights, ReflectanceTable16x16, ShortLongLayerState, TemporalMemory8Ch,
    WGSL_PORTRAIT_REALISM_PASS, foreplay_denoiser_temporal_packed_wgsl,
    foreplay_denoiser_unet_packed_wgsl, foreplay_denoiser_unet_packed_wgsl_unrolled,
    micro_sss_pass_packed_wgsl,
};
use super::geometry_fault_loader::{
    FaultBridgeConfig, SceneFaultRingBridge, SceneFaultRingStats,
};
use super::handle_table::{BindingResourceKey, FixedBindingTable, PersistentBindingStats};
use super::haar_nrc::{
    HaarNrcEngine, HaarNrcUniforms, NRC_LEVEL_CAPACITY, NRC_PACKED_FP16_WORDS, NRC_TOTAL_PARAMS,
    NrcQueryVertex, NrcTrainingSample, WGSL_HAAR_NRC_INFER_COMPUTE,
    WGSL_HAAR_NRC_TRAIN_PARALLEL_COMPUTE, pack_mlp_fp16,
};
use super::sun_nrc::{
    SUN_NRC_GPU_DEFAULT_MAX_QUERIES, SunNrcCache, SunNrcGpuRunner, SunNrcGpuTestSnapshot,
};
use super::light_tree::{
    LightTree, LightTreeNode, WGSL_LIGHT_TREE_LEAVES_COMPUTE, WGSL_LIGHT_TREE_LEVELS_COMPUTE,
};
use super::scene_contract::{
    ContractLightEntry, ContractMeshAsset, GPU_INSTANCE_MOVING_CASTER, GpuInstanceRecord,
    GpuMaterialDesc, GpuSceneContract, GpuSceneSnapshot, INVALID_LIGHT_SLOT, InstanceId, LightId,
    MaterialId, MeshId, SceneDirtyState,
};
use super::packed_surface::{
    PackedRaysHouseSurface, WGSL_PACKED_RAYS_HOUSE_SURFACE, WGSL_PACKED_RAYS_HOUSE_SURFACE_CODEC,
};
use super::pixsoma_full_c64::{
    PixSomaFullC64ExternalInputs, PixSomaFullC64GpuRunner, PixSomaFullC64Weights,
};
use super::{
    DenoiserGuideAux, INSTANCE_FLAG_LEANS, INSTANCE_FLAG_NONE, RayBackendKind, RaysHouseLight,
};
#[cfg(test)]
use super::RaysHouseSurface;

fn pipe_common_wgsl() -> String {
    format!(
        "{WGSL_PIPE_COMMON}\n{WGSL_PACKED_RAYS_HOUSE_SURFACE}\n{WGSL_PACKED_RAYS_HOUSE_SURFACE_CODEC}"
    )
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct RayQueryInstanceMeta {
    pub raw_tri_offset: u32,
    pub raw_tri_count: u32,
    pub material_slot: u32,
    pub flags: u32,
    pub leaf_kind: u32,
    pub splat_or_prism_offset: u32,
    pub splat_or_prism_count: u32,
    pub tet_offset: u32,
}

// ============================================================================
// Public Telemetry & Step Output
// ============================================================================

/// Per-frame pass-fusion telemetry recorded by [`RayPipeline::execute_pre_tonemap`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RayPipelinePassFusionStats {
    /// Number of `wgpu::CommandEncoder`s created for the main pre-tonemap frame (`1`).
    pub command_encoders: u32,
    /// Number of `wgpu::ComputePass`es opened (`1` in production when `gpu_marks` is off).
    pub compute_passes: u32,
    /// Total compute dispatches encoded across all active Rays House stages.
    pub dispatches: u32,
    /// Number of `wgpu::Queue::submit` calls issued for the main pre-tonemap frame (`1`).
    pub queue_submits: u32,
}

/// Result emitted by [`RayPipeline::execute_pre_tonemap`] for [`UnifiedRenderFrameOutput`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RayPipelineStepOutput {
    pub rt_shadow_pass_ms: f64,
    pub rt_gi_pass_ms: f64,
    pub denoiser_ms: f64,
    pub rt_backend_used: RayBackendKind,
    pub rt_vram_bytes: u64,
    pub blas_rebuilt: bool,
    pub tlas_updated: bool,
    pub dgf_cluster_count: u32,
    /// Per-frame GPU bind-group creations performed by `RayPipeline` (pooled + external).
    pub bind_group_rebuilds: u64,
    /// Per-frame GPU bind-group cache hits reused without rebuilding (pooled + external).
    pub bind_group_cache_hits: u64,
    /// Opt-in `Sun-NRC v2` encode time in milliseconds (`0.0` when disabled).
    pub sun_nrc_ms: f64,
    /// Whether opt-in `Sun-NRC v2` was enabled on `RayPipeline` for this frame.
    pub sun_nrc_enabled: bool,
    /// Cumulative sparse sample slots submitted to `Sun-NRC v2` training (`0` when disabled).
    pub sun_nrc_samples_trained: u64,
    /// Last `Sun-NRC v2` training loss reported by an explicit test inspection (`None` in normal
    /// zero-readback frames; never stalls the frame loop).
    pub sun_nrc_last_loss: Option<f32>,
    /// Whether opt-in `WGSL_MICRO_SSS_PASS` was dispatched for this frame (`false` when
    /// `micro_sss_params().strength <= 0.0`).
    pub micro_sss_active: bool,
    /// CPU encode time for the opt-in `WGSL_MICRO_SSS_PASS` in milliseconds (`0.0` when disabled).
    pub micro_sss_ms: f64,
    /// Whether the opt-in zero-readback real-video post-lighting chain dispatched this frame
    /// (`false` when disabled or when no post stage is configured).
    pub real_video_post_dispatched: bool,
    /// CPU encode time for the opt-in real-video post-lighting chain in milliseconds (`0.0` when disabled).
    pub real_video_post_encode_ms: f32,
    /// Number of compute passes encoded by the opt-in real-video post-lighting chain (`0` when disabled).
    pub real_video_post_passes_active: u32,
}

/// Opt-in, zero-readback real-video post-lighting chain configuration for [`RayPipeline`].
///
/// Default state is disabled (`enabled == false`), preserving 100% bit-identical baseline outputs
/// with zero GPU allocations and zero extra compute passes. When enabled, any combination of
/// [`PortraitRealismConfig`], [`RealVideoCameraConfig`], [`PixSomaV2Weights`] +
/// [`CinemaStockCartridge`] + [`ClobV2`] executes inside the same post-lighting command buffer as
/// `rh_blit_final_pass`, producing a resident `TEXTURE_BINDING` output accessible via
/// [`RayPipeline::real_video_output_texture`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RealVideoPostConfig {
    /// Master enable switch (default `false`: zero overhead and bit-exact disabled invariance).
    pub enabled: bool,
    /// Optional fused real-camera optics pass (`WGSL_REAL_VIDEO_CAMERA_PASS` / `RealVideoCameraGpuRunner`).
    pub camera: Option<RealVideoCameraConfig>,
    /// Optional photometric portrait realism pass (`WGSL_PORTRAIT_REALISM_PASS` / `PortraitRealismGpuRunner`).
    pub portrait: Option<PortraitRealismConfig>,
    /// Optional ping-pong temporal cinema stabilizer + auto-exposure iris (M11 TAA + M13 auto-exposure; default `None`).
    pub temporal_stabilizer: Option<TemporalCinemaConfig>,
    /// Optional `FPCINE01` photochemical cinema stock cartridge (`FusedPixSomaCineGpuRunner` / `CinemaCartridgeGpuRunner`).
    pub cinema_cartridge: Option<CinemaStockCartridge>,
    /// Optional `CLOB` v2 zero-pixel optical statistics companion payload.
    pub clob_v2: Option<ClobV2>,
    /// Optional `PixSoma-Cine v2` quarter-res neural post-lighting weights (enables fused `FusedPixSomaCineGpuRunner` path).
    pub pixsoma_weights: Option<PixSomaV2Weights>,
    /// Optional full-width `CT12-B` strip-windowed f16 `PixSoma-Cine v2` (`c = 64, K = 3`) weights (default `None`).
    pub pixsoma_full_c64_weights: Option<PixSomaFullC64Weights>,
}

/// Environment variable read by [`RealVideoPostConfig::with_pixsoma_weights_from_env`]
/// to load an external verified `5,472 B` `PixSoma-Cine v2` weight binary at runtime.
pub const PIXSOMA_V2_WEIGHTS_ENV: &str = "FP_PIXSOMA_V2_WEIGHTS_PATH";

impl RealVideoPostConfig {
    /// Ready-to-use alpine daylight cinema preset combining `RealVideoCameraConfig::alpine_action_60fps()`,
    /// `CinemaStockCartridge::alpine_snow_daylight()`, and `PixSomaV2Weights::open_hdr_t4_trained()`.
    #[must_use]
    pub fn alpine_cinema() -> Self {
        Self {
            enabled: true,
            camera: Some(RealVideoCameraConfig::alpine_action_60fps()),
            portrait: None,
            temporal_stabilizer: None,
            cinema_cartridge: Some(CinemaStockCartridge::alpine_snow_daylight()),
            clob_v2: None,
            pixsoma_weights: Some(PixSomaV2Weights::open_hdr_t4_trained()),
            pixsoma_full_c64_weights: None,
        }
    }

    /// Decode and validate a `5,472 B` little-endian `PixSoma-Cine v2` weight payload via
    /// [`PixSomaV2Weights::from_bytes`] and install it on `self.pixsoma_weights`.
    /// Leaves `self.enabled` unchanged so callers opt in explicitly.
    pub fn with_pixsoma_weights_bytes(
        mut self,
        bytes: &[u8],
    ) -> Result<Self, PixSomaV2WeightsError> {
        let weights = PixSomaV2Weights::from_bytes(bytes)?;
        self.pixsoma_weights = Some(weights);
        Ok(self)
    }

    /// Bounded read (`<= 5,473 B`) and strict [`PixSomaV2Weights::from_bytes`] validation
    /// of a `PixSoma-Cine v2` weight file from disk. Leaves `self.enabled` unchanged.
    pub fn load_pixsoma_weights_file(
        self,
        path: impl AsRef<std::path::Path>,
    ) -> Result<Self, RenderHardwareError> {
        use std::io::Read;

        let path = path.as_ref();
        let file = std::fs::File::open(path).map_err(|err| {
            RenderHardwareError::Execution(format!(
                "failed to open PixSoma v2 weights '{}': {err}",
                path.display()
            ))
        })?;
        let max_read = (PIXSOMA_V2_WEIGHT_BYTES as u64).saturating_add(1);
        let mut bytes = Vec::with_capacity(PIXSOMA_V2_WEIGHT_BYTES);
        file.take(max_read).read_to_end(&mut bytes).map_err(|err| {
            RenderHardwareError::Execution(format!(
                "failed to read PixSoma v2 weights '{}': {err}",
                path.display()
            ))
        })?;
        self.with_pixsoma_weights_bytes(&bytes).map_err(|err| {
            RenderHardwareError::Execution(format!(
                "invalid PixSoma v2 weights '{}': {err}",
                path.display()
            ))
        })
    }

    /// If [`PIXSOMA_V2_WEIGHTS_ENV`] is set and non-empty, load and validate that weight file
    /// via [`Self::load_pixsoma_weights_file`]. Returns `Ok(self)` unchanged when unset or blank.
    pub fn with_pixsoma_weights_from_env(self) -> Result<Self, RenderHardwareError> {
        let raw = std::env::var_os(PIXSOMA_V2_WEIGHTS_ENV);
        self.load_pixsoma_weights_env_value(raw.as_deref())
    }

    fn load_pixsoma_weights_env_value(
        self,
        raw: Option<&std::ffi::OsStr>,
    ) -> Result<Self, RenderHardwareError> {
        let Some(os_path) = raw else {
            return Ok(self);
        };
        if os_path.is_empty() {
            return Ok(self);
        }
        if let Some(s) = os_path.to_str() {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(self);
            }
            return self.load_pixsoma_weights_file(trimmed);
        }
        self.load_pixsoma_weights_file(std::path::Path::new(os_path))
    }

    /// Returns `true` when `enabled` is set and at least one post-lighting stage is configured.
    #[inline]
    #[must_use]
    pub fn has_active_stage(&self) -> bool {
        self.enabled
            && (self.camera.is_some()
                || self.portrait.is_some()
                || self.temporal_stabilizer.is_some()
                || self.cinema_cartridge.is_some()
                || self.clob_v2.is_some()
                || self.pixsoma_weights.is_some()
                || self.pixsoma_full_c64_weights.is_some())
    }
}

fn finalize_env_real_video_post_config(
    res: Result<RealVideoPostConfig, RenderHardwareError>,
) -> RealVideoPostConfig {
    match res {
        Ok(mut cfg) => {
            if cfg.pixsoma_weights.is_some() {
                cfg.enabled = true;
            }
            cfg
        }
        Err(err) => {
            eprintln!("[foreplay-render] ignoring invalid {PIXSOMA_V2_WEIGHTS_ENV}: {err}");
            RealVideoPostConfig::default()
        }
    }
}

fn real_video_post_config_from_env() -> RealVideoPostConfig {
    finalize_env_real_video_post_config(RealVideoPostConfig::default().with_pixsoma_weights_from_env())
}

// ============================================================================
// Uniform Structs
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct RayPipelineUniforms {
    /// `[full_w, full_h, trace_w, trace_h]`
    dims: [u32; 4],
    /// `[instance_count, light_count, light_tree_leaf_cap, frame_index]`
    counts: [u32; 4],
    /// `[flags_mask, cwbvh_node_count, cwbvh_tri_count, cwbvh_omm_count]`
    flags_and_bvh: [u32; 4],
    /// `[cam_pos.xyz, shadow_bias]`
    cam_pos_bias: [f32; 4],
    /// `[ambient.rgb, gi_enabled_f32]`
    ambient_gi: [f32; 4],
    /// `[pg_mix_prob, restir_temporal_m, moving_caster_active, denoiser_enabled]`
    restir_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct LightTreeBuildUniforms {
    params: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct RelightSplatPassUniforms {
    dims: [u32; 4],
    counts: [u32; 4],
    cam_pos_bias: [f32; 4],
    ambient_gi: [f32; 4],
    cam_fwd_fov: [f32; 4],
    cam_right_aspect: [f32; 4],
    cam_up_pad: [f32; 4],
}

// ============================================================================
// WGSL Shaders (Clean-Room, <= 8 Storage Buffers Per Stage)
// ============================================================================

const WGSL_PIPE_COMMON: &str = r#"
const INSTANCE_FLAG_LEANS: u32 = 1u;
const INSTANCE_FLAG_MOVING_CASTER: u32 = 2u;
const INSTANCE_FLAG_CUTOUT_OMM: u32 = 4u;
const INSTANCE_FLAG_GLASS_OR_WATER: u32 = 8u;
const SURFACE_FLAG_HISTORY_REJECTED: u32 = 64u;
const SURFACE_FLAG_SAMPLE_SKIPPED: u32 = 128u;
const INSTANCE_FLAG_SUN_DYNAMIC: u32 = 16u;
const SUN_DYNAMIC_FLAGS: u32 = 18u; // MOVING_CASTER | SUN_DYNAMIC: casters missing from the sun bake
const TLAS_MASK_SUN_DYNAMIC: u32 = 2u;
const INVALID_LIGHT_SLOT: u32 = 0xFFFFFFFFu;
const LIGHT_TREE_POWER_SHARE: f32 = 0.125;
const PI: f32 = 3.14159265359;

struct RayPipelineUniforms {
    dims: vec4<u32>,
    counts: vec4<u32>,
    flags_and_bvh: vec4<u32>,
    cam_pos_bias: vec4<f32>,
    ambient_gi: vec4<f32>,
    restir_params: vec4<f32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

// Previous-frame surface for M2 temporal reuse: depth, octahedral normal, instance id
// (16 B instead of the 64 B RaysHouseSurface). From Gemini's Rays House wave 7 work.
struct PackedPrevSurface16 {
    depth: f32,
    normal_oct: u32,
    instance_id: f32,
    pad: u32,
};

fn oct_sign_not_zero(v: vec2<f32>) -> vec2<f32> {
    return select(vec2<f32>(-1.0), vec2<f32>(1.0), v >= vec2<f32>(0.0));
}

fn pack_oct_snorm16x2(n_in: vec3<f32>) -> u32 {
    let len = length(n_in);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), n_in / len, len > 1e-6);
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    var p = n.xy / max(l1, 1e-6);
    if (n.z < 0.0) {
        p = (1.0 - abs(p.yx)) * oct_sign_not_zero(p);
    }
    return pack2x16snorm(clamp(p, vec2<f32>(-1.0), vec2<f32>(1.0)));
}

fn unpack_oct_snorm16x2(packed: u32) -> vec3<f32> {
    let p = unpack2x16snorm(packed);
    var v = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (v.z < 0.0) {
        let folded = (1.0 - abs(v.yx)) * oct_sign_not_zero(v.xy);
        v.x = folded.x;
        v.y = folded.y;
    }
    return normalize(v);
}

struct ClusteredDecalSurface {
    normal_and_valid: vec4<f32>,
    albedo: vec4<f32>,
    orm_and_mask: vec4<f32>,
    emission: vec4<f32>,
};

struct RaysHouseLight {
    pos_radius: vec4<f32>,
    color_power: vec4<f32>,
    dir_kind: vec4<f32>,
};

struct LightTreeNode {
    bounds_min_power: vec4<f32>,
    bounds_max_theta_o: vec4<f32>,
    cone_axis_theta_e: vec4<f32>,
    node_meta: vec4<u32>,
};

struct GpuTransform3x4 {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
};

struct GpuInstanceRecord {
    local_to_world: GpuTransform3x4,
    prev_local_to_world: GpuTransform3x4,
    world_to_local: GpuTransform3x4,
    mesh_slot: u32,
    material_slot: u32,
    flags: u32,
    leaf_kind: u32,
    blas_node_offset: u32,
    blas_node_count: u32,
    tri_offset: u32,
    tri_count: u32,
    omm_offset: u32,
    tet_offset: u32,
    splat_or_prism_offset: u32,
    splat_or_prism_count: u32,
};

struct GpuMaterialDesc {
    albedo_opacity: vec4<f32>,
    emissive_power: vec4<f32>,
    pbr_params: vec4<f32>,
    beer_tint_flags: vec4<f32>,
};

struct GpuPathTriangle {
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
    albedo: vec4<f32>,
    emissive: vec4<f32>,
    material_params: vec4<f32>,
};

struct RayQueryInstanceMeta {
    raw_tri_offset: u32,
    raw_tri_count: u32,
    material_slot: u32,
    flags: u32,
    leaf_kind: u32,
    splat_or_prism_offset: u32,
    splat_or_prism_count: u32,
    tet_offset: u32,
};

struct CompactRestirReservoir16 {
    light_idx: u32,
    weight: f32,
    target_pdf: f32,
    m_count_flags: u32,
};

struct RestirPgCell {
    oct_bins: array<vec4<f32>, 2>,
};

struct DenoiserPixelInput {
    diffuse_rgb_refl_dist: vec4<f32>,
    specular_rgb_reactive: vec4<f32>,
    emissive_pad: vec4<f32>,
};

struct DenoiserGuideAux {
    diffuse_factor_fog: vec4<f32>,
    specular_factor_glass: vec4<f32>,
};

struct RayHitResult {
    pos_t: vec4<f32>,
    normal_inst: vec4<f32>,
    bary_prim_leaf: vec4<f32>,
    albedo_roughness: vec4<f32>,
};

struct NrcTrainingSample {
    pos_weight: vec4<f32>,
    normal_roughness: vec4<f32>,
    target_radiance: vec4<f32>,
};

struct NrcQueryVertex {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
};

fn pcg_hash(v_in: u32) -> u32 {
    var s = v_in * 747796405u + 2891336453u;
    let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(seed: ptr<function, u32>) -> f32 {
    *seed = pcg_hash(*seed);
    return f32(*seed >> 8u) * (1.0 / 16777216.0);
}

fn luma_rgb(c: vec3<f32>) -> f32 {
    return max(0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z, 0.0);
}

fn xf_point(m: GpuTransform3x4, p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(m.row0.xyz, p) + m.row0.w,
        dot(m.row1.xyz, p) + m.row1.w,
        dot(m.row2.xyz, p) + m.row2.w,
    );
}

fn xf_vector(m: GpuTransform3x4, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(m.row0.xyz, v),
        dot(m.row1.xyz, v),
        dot(m.row2.xyz, v),
    );
}

fn xf_normal_inv_transpose(w2l: GpuTransform3x4, n: vec3<f32>) -> vec3<f32> {
    let wn = vec3<f32>(
        w2l.row0.x * n.x + w2l.row1.x * n.y + w2l.row2.x * n.z,
        w2l.row0.y * n.x + w2l.row1.y * n.y + w2l.row2.y * n.z,
        w2l.row0.z * n.x + w2l.row1.z * n.y + w2l.row2.z * n.z,
    );
    let len = length(wn);
    return select(vec3<f32>(0.0, 1.0, 0.0), wn / len, len > 1e-7);
}

fn bary_to_microtri_index(bary: vec3<f32>) -> u32 {
    let bu = clamp(bary.y, 0.0, 1.0);
    let bv = clamp(bary.z, 0.0, 1.0);
    let su = bu * 8.0;
    let sv = bv * 8.0;
    let iv = min(u32(floor(sv)), 7u);
    let max_iu = 7u - iv;
    let iu = min(u32(floor(su)), max_iu);
    let fu = su - f32(iu);
    let fv = sv - f32(iv);
    let upper = select(0u, 1u, (fu + fv > 1.0) && (iu + iv < 7u));
    let row_start = iv * (16u - iv);
    return min(row_start + 2u * iu + upper, 63u);
}

fn eval_software_omm(mask_lo_hi: vec2<u32>, bary: vec3<f32>) -> u32 {
    let idx = bary_to_microtri_index(bary);
    let word = select(mask_lo_hi.x, mask_lo_hi.y, idx >= 32u);
    return (word >> (idx & 31u)) & 1u;
}

struct SplitBrdf {
    diffuse: vec3<f32>,
    specular: vec3<f32>,
};

fn eval_split_ggx_brdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
) -> SplitBrdf {
    let ndotl = max(dot(n, l), 0.0);
    let ndotv = max(dot(n, v), 1e-4);
    if (ndotl <= 0.0) {
        return SplitBrdf(vec3<f32>(0.0), vec3<f32>(0.0));
    }
    let h = normalize(v + l);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);
    let a = max(roughness * roughness, 0.0004);
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * denom * denom + 1e-7);

    let k = roughness + 1.0;
    let k_g = (k * k) * 0.125;
    let gv = ndotv / (ndotv * (1.0 - k_g) + k_g);
    let gl = ndotl / (ndotl * (1.0 - k_g) + k_g);
    let g = gv * gl;

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let f = f0 + (1.0 - f0) * pow(1.0 - vdoth, 5.0);
    let spec = (d * g * f) / max(4.0 * ndotv * ndotl, 1e-4);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diff = kd * albedo / PI;
    return SplitBrdf(diff * ndotl, spec * ndotl);
}

struct LightEval {
    dir: vec3<f32>,
    dist: f32,
    rad: vec3<f32>,
};

fn eval_light_sample(light: RaysHouseLight, world_p: vec3<f32>) -> LightEval {
    let kind = u32(round(light.dir_kind.w));
    if (kind == 1u) {
        return LightEval(normalize(-light.dir_kind.xyz), 1e5, light.color_power.rgb);
    }
    let to_l = light.pos_radius.xyz - world_p;
    let d2 = max(dot(to_l, to_l), 1e-4);
    let dist = sqrt(d2);
    let dir = to_l / dist;
    var rad = light.color_power.rgb;
    if (kind == 2u) {
        let spot_dir = normalize(light.dir_kind.xyz);
        let cos_a = dot(-dir, spot_dir);
        let cone = smoothstep(0.65, 0.92, cos_a);
        rad = rad * cone / d2;
    } else if (kind == 3u) {
        let emit_n = normalize(light.dir_kind.xyz);
        let cos_e = max(dot(emit_n, -dir), 0.0);
        let luma = max(luma_rgb(rad), 1e-5);
        let area_est = max(light.color_power.w / (PI * luma), 1e-4);
        rad = rad * ((cos_e * area_est) / d2);
    } else {
        let r = max(light.pos_radius.w, 1.0);
        let atten = clamp(1.0 - (dist / r) * (dist / r), 0.0, 1.0);
        rad = rad * (atten * atten / d2);
    }
    return LightEval(dir, dist, rad);
}

fn build_onb(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.95);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

fn octant_bin_wgsl(d: vec3<f32>) -> u32 {
    let bx = select(0u, 1u, d.x >= 0.0);
    let by = select(0u, 2u, d.y >= 0.0);
    let bz = select(0u, 4u, d.z >= 0.0);
    return bx | by | bz;
}

fn pg_cell_index_wgsl(pos: vec3<f32>) -> u32 {
    let ix = bitcast<u32>(i32(floor(pos.x * 2.0)));
    let iy = bitcast<u32>(i32(floor(pos.y * 2.0)));
    let iz = bitcast<u32>(i32(floor(pos.z * 2.0)));
    let h = ix * 73856093u ^ iy * 19349663u ^ iz * 83492791u;
    return h & 4095u;
}

fn read_pg_bin(cell: RestirPgCell, bin: u32) -> f32 {
    let v = select(cell.oct_bins[0], cell.oct_bins[1], bin >= 4u);
    let slot = bin & 3u;
    if (slot == 0u) { return v.x; }
    if (slot == 1u) { return v.y; }
    if (slot == 2u) { return v.z; }
    return v.w;
}
"#;

const WGSL_PIPE_CWBVH8_LIB: &str = r#"
struct Cwbvh8NodeGpu {
    p_x: f32,
    p_y: f32,
    p_z: f32,
    e_imask: u32,
    child_base_idx: u32,
    tri_base_idx: u32,
    meta_0: u32,
    meta_1: u32,
    qlo_x0: u32,
    qlo_x1: u32,
    qlo_y0: u32,
    qlo_y1: u32,
    qlo_z0: u32,
    qlo_z1: u32,
    qhi_x0: u32,
    qhi_x1: u32,
    qhi_y0: u32,
    qhi_y1: u32,
    qhi_z0: u32,
    qhi_z1: u32,
};

fn extract_byte8(w0: u32, w1: u32, slot: u32) -> u32 {
    let word = select(w0, w1, slot >= 4u);
    let shift = (slot & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn intersect_aabb_ray(
    ro: vec3<f32>,
    inv_rd: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    t_min_in: f32,
    t_max_in: f32,
) -> vec2<f32> {
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let t_enter = max(max(tmin.x, tmin.y), max(tmin.z, t_min_in));
    let t_exit = min(min(tmax.x, tmax.y), min(tmax.z, t_max_in));
    return vec2<f32>(t_enter, t_exit);
}

struct TraceHitInternal {
    t: f32,
    inst_slot: u32,
    prim_idx: u32,
    bary_u: f32,
    bary_v: f32,
    world_n: vec3<f32>,
    flags: u32,
    mat_slot: u32,
    albedo: vec3<f32>,
    emissive: vec3<f32>,
    roughness: f32,
};
"#;

const WGSL_PIPE_CWBVH8_TRACE_FN: &str = r#"
// Software stand-in for the TLAS cull mask: when set, only sun-dynamic instances are traced.
var<private> g_only_sun_dynamic: bool = false;

fn trace_cwbvh8(world_ro: vec3<f32>, world_rd: vec3<f32>, t_min: f32, t_max: f32, any_hit: bool) -> TraceHitInternal {
    var best = TraceHitInternal(-1.0, 0u, 0u, 0.0, 0.0, vec3<f32>(0.0, 1.0, 0.0), 0u, 0u, vec3<f32>(0.0), vec3<f32>(0.0), 0.5);
    var best_t = t_max;
    let inst_count = u.counts.x;
    let total_nodes = u.flags_and_bvh.y;
    let total_tris = u.flags_and_bvh.z;
    let total_omm = u.flags_and_bvh.w;

    for (var ii: u32 = 0u; ii < inst_count; ii = ii + 1u) {
        let inst = instances[ii];
        if (inst.blas_node_count == 0u || inst.tri_count == 0u) {
            continue;
        }
        if (g_only_sun_dynamic && (inst.flags & SUN_DYNAMIC_FLAGS) == 0u) {
            continue;
        }
        let local_ro = xf_point(inst.world_to_local, world_ro);
        let local_rd = xf_vector(inst.world_to_local, world_rd);
        let inv_rd = 1.0 / select(local_rd, vec3<f32>(1e-6), abs(local_rd) < vec3<f32>(1e-6));
        let use_omm = (inst.flags & INSTANCE_FLAG_CUTOUT_OMM) != 0u;
        var stack: array<u32, 32>;
        var sp: u32 = 1u;
        stack[0] = 0u;

        while (sp > 0u) {
            sp = sp - 1u;
            let rel_node = stack[sp];
            if (rel_node >= inst.blas_node_count) { continue; }
            let abs_node = inst.blas_node_offset + rel_node;
            if (abs_node >= total_nodes) { continue; }
            let node = cwbvh_nodes[abs_node];
            let p = vec3<f32>(node.p_x, node.p_y, node.p_z);
            let step = vec3<f32>(
                bitcast<f32>((node.e_imask & 0xFFu) << 23u),
                bitcast<f32>(((node.e_imask >> 8u) & 0xFFu) << 23u),
                bitcast<f32>(((node.e_imask >> 16u) & 0xFFu) << 23u),
            );
            let imask = (node.e_imask >> 24u) & 0xFFu;

            for (var s: u32 = 0u; s < 8u; s = s + 1u) {
                let meta_b = extract_byte8(node.meta_0, node.meta_1, s);
                if (meta_b == 0u) { continue; }
                let qlo = vec3<f32>(
                    f32(extract_byte8(node.qlo_x0, node.qlo_x1, s)),
                    f32(extract_byte8(node.qlo_y0, node.qlo_y1, s)),
                    f32(extract_byte8(node.qlo_z0, node.qlo_z1, s)),
                );
                let qhi = vec3<f32>(
                    f32(extract_byte8(node.qhi_x0, node.qhi_x1, s)),
                    f32(extract_byte8(node.qhi_y0, node.qhi_y1, s)),
                    f32(extract_byte8(node.qhi_z0, node.qhi_z1, s)),
                );
                let hit_box = intersect_aabb_ray(local_ro, inv_rd, p + qlo * step, p + qhi * step, t_min, best_t);
                if (hit_box.y < hit_box.x) { continue; }

                if ((imask & (1u << s)) != 0u) {
                    let inner_slot = meta_b & 0x1Fu;
                    if (sp < 32u) {
                        stack[sp] = node.child_base_idx + inner_slot;
                        sp = sp + 1u;
                    }
                } else {
                    let leaf_tris = (meta_b >> 5u) & 0x07u;
                    let leaf_off = meta_b & 0x1Fu;
                    let base_tri = node.tri_base_idx + leaf_off;
                    for (var k: u32 = 0u; k < leaf_tris; k = k + 1u) {
                        let rel_tri = base_tri + k;
                        if (rel_tri >= inst.tri_count) { continue; }
                        let abs_tri = inst.tri_offset + rel_tri;
                        if (abs_tri >= total_tris) { continue; }
                        let tri = tris[abs_tri];
                        let e1 = tri.p1.xyz - tri.p0.xyz;
                        let e2 = tri.p2.xyz - tri.p0.xyz;
                        let h = cross(local_rd, e2);
                        let a = dot(e1, h);
                        if (abs(a) < 1e-7) { continue; }
                        let f = 1.0 / a;
                        let sv = local_ro - tri.p0.xyz;
                        let bu = f * dot(sv, h);
                        if (bu < 0.0 || bu > 1.0) { continue; }
                        let q = cross(sv, e1);
                        let bv = f * dot(local_rd, q);
                        if (bv < 0.0 || bu + bv > 1.0) { continue; }
                        let t = f * dot(e2, q);
                        if (t <= t_min || t >= best_t) { continue; }
                        let bw = 1.0 - bu - bv;
                        if (use_omm) {
                            let omm_idx = inst.omm_offset + rel_tri;
                            if (omm_idx < total_omm && eval_software_omm(omm_masks[omm_idx], vec3<f32>(bw, bu, bv)) == 0u) {
                                continue;
                            }
                        }
                        best_t = t;
                        let ln = normalize(tri.n0.xyz * bw + tri.n1.xyz * bu + tri.n2.xyz * bv);
                        best.t = t;
                        best.inst_slot = ii;
                        best.prim_idx = rel_tri;
                        best.bary_u = bu;
                        best.bary_v = bv;
                        best.world_n = xf_normal_inv_transpose(inst.world_to_local, ln);
                        best.flags = inst.flags;
                        best.mat_slot = inst.material_slot;
                        best.albedo = tri.albedo.rgb;
                        best.emissive = tri.emissive.rgb;
                        best.roughness = clamp(tri.material_params.x, 0.04, 1.0);
                        if (any_hit) { return best; }
                    }
                }
            }
        }
    }
    return best;
}
"#;

const WGSL_PIPE_PREP_CWBVH8: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> full_surf: array<RaysHouseSurface>;
@group(0) @binding(2) var<storage, read> instances: array<GpuInstanceRecord>;
@group(0) @binding(3) var<storage, read> cwbvh_nodes: array<Cwbvh8NodeGpu>;
@group(0) @binding(4) var<storage, read> tris: array<GpuPathTriangle>;
@group(0) @binding(5) var<storage, read> omm_masks: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(7) var<storage, read_write> trace_mv: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read> prev_surf: array<PackedRaysHouseSurface>;
"#;

const WGSL_PIPE_PREP_BODY: &str = r#"
// True when last frame's pixel under this one's motion vector shows the same surface: same
// instance, a similar normal and, unless the instance moved, a point on this pixel's plane.
fn history_surface_matches(gid: vec2<u32>, tw: u32, th: u32, surf: RaysHouseSurface, inst_flags: u32) -> bool {
    let p = vec2<f32>(gid) + 0.5 + surf.motion_flags_id.xy;
    if (p.x < 0.0 || p.y < 0.0 || p.x >= f32(tw) || p.y >= f32(th)) { return false; }
    let ps = rh_unpack_surface(prev_surf[min(u32(p.y), th - 1u) * tw + min(u32(p.x), tw - 1u)]);
    if (ps.pos_depth.w < 0.0 || ps.motion_flags_id.w != surf.motion_flags_id.w) { return false; }
    let n = normalize(surf.normal_roughness.xyz);
    if (dot(normalize(ps.normal_roughness.xyz), n) < 0.7) { return false; }
    if ((inst_flags & (INSTANCE_FLAG_MOVING_CASTER | INSTANCE_FLAG_LEANS)) != 0u) { return true; }
    return abs(dot(ps.pos_depth.xyz - surf.pos_depth.xyz, n)) <= 0.02 + 0.01 * surf.pos_depth.w;
}

// Position 0..255 of this pixel in a dither that visits every value over time, so a window of
// k values traces k/256 of the pixels each frame, evenly spread in space and time.
fn sample_window_rank(gid: vec2<u32>, frame: u32) -> u32 {
    let ign = fract(52.9829189 * fract(0.06711056 * f32(gid.x) + 0.00583715 * f32(gid.y)));
    return u32(fract(ign + f32(frame % 1024u) * 0.61803399) * 256.0) & 255u;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fw = u.dims.x;
    let fh = u.dims.y;
    let tw = u.dims.z;
    let th = u.dims.w;
    if (gid.x >= tw || gid.y >= th) { return; }

    let fx = min((gid.x * fw) / max(tw, 1u), fw - 1u);
    let fy = min((gid.y * fh) / max(th, 1u), fh - 1u);
    let fidx = fy * fw + fx;
    let tidx = gid.y * tw + gid.x;

    var surf = full_surf[fidx];
    let scale_x = f32(tw) / f32(max(fw, 1u));
    let scale_y = f32(th) / f32(max(fh, 1u));
    trace_mv[tidx] = vec2<f32>(-surf.motion_flags_id.x * scale_x, -surf.motion_flags_id.y * scale_y);

    if (surf.pos_depth.w < 0.0) {
        trace_surf[tidx] = rh_pack_surface(surf);
        return;
    }

    let preserved_sss_flags = bitcast<u32>(surf.motion_flags_id.z) & 0x0F00u;
    var inst_flags = 0u;
    var inst_id_f = surf.motion_flags_id.w;
    if (u.counts.x > 0u) {
        let to_surf = surf.pos_depth.xyz - u.cam_pos_bias.xyz;
        let dist = length(to_surf);
        if (dist > 1e-4) {
            let rd = to_surf / dist;
            let hit = trace_primary_tag(u.cam_pos_bias.xyz, rd, max(dist - 0.15, 1e-4), dist + 0.15);
            if (hit.x != 0u) {
                inst_flags = hit.y;
                inst_id_f = f32(hit.z);
            }
        }
    }
    surf.motion_flags_id = vec4<f32>(
        surf.motion_flags_id.x * scale_x,
        surf.motion_flags_id.y * scale_y,
        bitcast<f32>(inst_flags | preserved_sss_flags),
        inst_id_f,
    );
    let rejected = (u.flags_and_bvh.x & 1024u) != 0u && u.counts.w > 0u
        && !history_surface_matches(gid.xy, tw, th, surf, inst_flags);
    if (rejected) { inst_flags = inst_flags | SURFACE_FLAG_HISTORY_REJECTED; }
    // Sample window (bits 16..23 = first rank, 24..31 = last rank; both 0 = trace every pixel).
    // Pixels without usable history are always traced, unless the window is strict (bit 11).
    let win_lo = (u.flags_and_bvh.x >> 16u) & 255u;
    let win_hi = u.flags_and_bvh.x >> 24u;
    let strict_window = (u.flags_and_bvh.x & 2048u) != 0u;
    if (win_hi > 0u && (strict_window || (u.counts.w > 0u && !rejected))) {
        let rank = sample_window_rank(gid.xy, u.counts.w);
        if (rank < win_lo || rank > win_hi) { inst_flags = inst_flags | SURFACE_FLAG_SAMPLE_SKIPPED; }
    }
    surf.motion_flags_id.z = bitcast<f32>(inst_flags | preserved_sss_flags);
    trace_surf[tidx] = rh_pack_surface(surf);
}
"#;

const WGSL_PIPE_BUILD_GUIDE: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(2) var<storage, read_write> guides: array<DenoiserGuideAux>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u.dims.z;
    let th = u.dims.w;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    let surf = rh_unpack_surface(trace_surf[tidx]);
    if (surf.pos_depth.w < 0.0) {
        guides[tidx] = DenoiserGuideAux(vec4<f32>(0.0), vec4<f32>(0.0));
        return;
    }
    let albedo = max(surf.albedo_metallic.rgb, vec3<f32>(0.0));
    let metallic = clamp(surf.albedo_metallic.a, 0.0, 1.0);
    let roughness = clamp(surf.normal_roughness.w, 0.04, 1.0);
    let n = normalize(surf.normal_roughness.xyz);
    let v = normalize(u.cam_pos_bias.xyz - surf.pos_depth.xyz);
    let ndotv = clamp(dot(n, v), 0.02, 1.0);
    let df = albedo * (1.0 - metallic);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let fres = pow(1.0 - ndotv, 5.0);
    let sf = f0 + (vec3<f32>(1.0) - f0) * fres * (1.0 - roughness * 0.7);
    let s_flags = bitcast<u32>(surf.motion_flags_id.z);
    let is_glass = (s_flags & INSTANCE_FLAG_GLASS_OR_WATER) != 0u;
    let glass = select(0.0, 0.04 + 0.96 * fres, is_glass);
    guides[tidx] = DenoiserGuideAux(vec4<f32>(df, 1.0), vec4<f32>(sf, glass));
}
"#;

const WGSL_PIPE_M1_DIRECT_CWBVH8: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(2) var<storage, read> instances: array<GpuInstanceRecord>;
@group(0) @binding(3) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(4) var<storage, read> cwbvh_nodes: array<Cwbvh8NodeGpu>;
@group(0) @binding(5) var<storage, read> tris: array<GpuPathTriangle>;
@group(0) @binding(6) var<storage, read> omm_masks: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> full_decal_surf: array<ClusteredDecalSurface>;
@group(0) @binding(8) var<storage, read_write> denoiser_in: array<DenoiserPixelInput>;
"#;

const WGSL_PIPE_M1_DIRECT_RQ: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var tlas: acceleration_structure;
@group(0) @binding(2) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(3) var<storage, read> inst_meta: array<RayQueryInstanceMeta>;
@group(0) @binding(4) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(5) var<storage, read> raw_omm: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read> full_decal_surf: array<ClusteredDecalSurface>;
@group(0) @binding(7) var<storage, read_write> denoiser_in: array<DenoiserPixelInput>;
"#;

/// Static-sun tier lookup shared by M1 and M2: the pre-pass left baked sun visibility for
/// static-on-static shadows; casters missing from the bake (moving or spawned later) still get
/// one shadow ray, restricted to them, so they shadow baked receivers too.
const WGSL_PIPE_SUN_BAKED_VIS: &str = r#"
// Returns the sun visibility for a baked pixel, or -1 when the bake does not apply here.
fn baked_sun_visibility(sun_pre: DenoiserPixelInput, light: RaysHouseLight, l_dir: vec3<f32>, ro: vec3<f32>, t_min: f32, t_max: f32) -> f32 {
    if ((u.flags_and_bvh.x & 256u) == 0u || sun_pre.specular_rgb_reactive.w > -1.5) { return -1.0; }
    if (u32(round(light.dir_kind.w)) != 1u || dot(l_dir, sun_pre.diffuse_rgb_refl_dist.xyz) <= 0.9995) { return -1.0; }
    var vis = sun_pre.diffuse_rgb_refl_dist.w;
    if (vis > 0.0 && (u.flags_and_bvh.x & 512u) != 0u && trace_shadow_sun_dynamic_occluded(ro, l_dir, t_min, t_max)) {
        vis = 0.0;
    }
    return vis;
}
"#;

const WGSL_PIPE_M1_DIRECT_BODY: &str = r#"
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fw = u.dims.x;
    let fh = u.dims.y;
    let tw = u.dims.z;
    let th = u.dims.w;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    let surf = rh_unpack_surface(trace_surf[tidx]);
    if (surf.pos_depth.w < 0.0) {
        denoiser_in[tidx] = DenoiserPixelInput(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        return;
    }
    if ((bitcast<u32>(surf.motion_flags_id.z) & SURFACE_FLAG_SAMPLE_SKIPPED) != 0u) {
        denoiser_in[tidx] = DenoiserPixelInput(vec4<f32>(0.0, 0.0, 0.0, 1.0), vec4<f32>(0.0), vec4<f32>(0.0));
        return;
    }
    // Static-sun tier (flag 256): the sun pre-pass left baked visibility for this pixel.
    let sun_pre = denoiser_in[tidx];

    let fx = min((gid.x * fw) / max(tw, 1u), fw - 1u);
    let fy = min((gid.y * fh) / max(th, 1u), fh - 1u);
    let decal_s = full_decal_surf[fy * fw + fx];

    let pos = surf.pos_depth.xyz;
    let n = normalize(surf.normal_roughness.xyz);
    let roughness = clamp(surf.normal_roughness.w, 0.04, 1.0);
    let albedo = max(surf.albedo_metallic.rgb, vec3<f32>(0.0));
    let metallic = clamp(surf.albedo_metallic.a, 0.0, 1.0);
    let v = normalize(u.cam_pos_bias.xyz - pos);
    let bias = max(u.cam_pos_bias.w, 1e-3);

    var diff_acc = albedo * (1.0 - metallic) * u.ambient_gi.rgb;
    var spec_acc = vec3<f32>(0.0);
    let light_count = u.counts.y;

    for (var li: u32 = 0u; li < light_count; li = li + 1u) {
        let le = eval_light_sample(lights[li], pos);
        let ndotl = dot(n, le.dir);
        if (ndotl > 0.0 && luma_rgb(le.rad) > 1e-6) {
            let shadow_ro = pos + n * bias;
            let shadow_tmax = max(le.dist - bias * 2.0, bias);
            var vis = baked_sun_visibility(sun_pre, lights[li], le.dir, shadow_ro, bias, shadow_tmax);
            if (vis < 0.0) {
                vis = 1.0;
                if (trace_shadow_occluded(shadow_ro, le.dir, bias, shadow_tmax)) { vis = 0.0; }
            }
            if (vis > 0.0) {
                let brdf = eval_split_ggx_brdf(n, v, le.dir, albedo, roughness, metallic);
                diff_acc = diff_acc + brdf.diffuse * le.rad * vis;
                spec_acc = spec_acc + brdf.specular * le.rad * vis;
            }
        }
    }

    denoiser_in[tidx] = DenoiserPixelInput(
        vec4<f32>(diff_acc, 1.0),
        vec4<f32>(spec_acc, 0.0),
        vec4<f32>(max(decal_s.emission.rgb, vec3<f32>(0.0)), roughness),
    );
}
"#;

const WGSL_PIPE_M2_SAMPLE_TEMPORAL: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(2) var<storage, read> prev_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(3) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(4) var<storage, read> light_tree: array<LightTreeNode>;
@group(0) @binding(5) var<storage, read> light_remap: array<u32>;
@group(0) @binding(6) var<storage, read> prev_res: array<CompactRestirReservoir16>;
@group(0) @binding(7) var<storage, read_write> curr_res: array<CompactRestirReservoir16>;

fn light_node_importance(node: LightTreeNode, p: vec3<f32>, n: vec3<f32>) -> f32 {
    let pw = node.bounds_min_power.w;
    if (pw <= 0.0 || node.node_meta.z == 0u) { return 0.0; }
    let bmin = node.bounds_min_power.xyz;
    let bmax = node.bounds_max_theta_o.xyz;
    let center = 0.5 * (bmin + bmax);
    let half_ext = 0.5 * max(bmax - bmin, vec3<f32>(0.0));
    let r2 = dot(half_ext, half_ext);
    let diff = center - p;
    let d2 = max(dot(diff, diff), max(0.25 * r2, 1e-3));
    let dir = diff / sqrt(d2);
    let sin_b = clamp(sqrt(r2) / sqrt(d2), 0.0, 1.0);
    let cos_i = max(dot(n, dir) + sin_b, 0.05);
    return (pw * cos_i) / d2;
}

fn sample_light_tree(p: vec3<f32>, n: vec3<f32>, seed: ptr<function, u32>) -> vec2<f32> {
    let lc = u.counts.y;
    if (lc == 0u) { return vec2<f32>(0.0, 0.0); }
    let leaf_cap = max(u.counts.z, 1u);
    let use_power = rand01(seed) < LIGHT_TREE_POWER_SHARE;
    var slot = 0u;
    var p_tree = 1.0;

    if (use_power) {
        slot = min(u32(floor(rand01(seed) * f32(lc))), lc - 1u);
        p_tree = 1.0 / f32(lc);
    } else {
        var idx = 1u;
        for (var step = 0u; step < 16u; step = step + 1u) {
            if (idx >= leaf_cap) { break; }
            let l_idx = idx * 2u;
            let r_idx = l_idx + 1u;
            if (r_idx >= arrayLength(&light_tree)) { break; }
            let imp_l = light_node_importance(light_tree[l_idx], p, n);
            let imp_r = light_node_importance(light_tree[r_idx], p, n);
            let tot = imp_l + imp_r;
            if (tot <= 1e-12) {
                if (imp_l > 0.0) { idx = l_idx; } else { idx = r_idx; }
            } else {
                let pl = imp_l / tot;
                if (rand01(seed) < pl) {
                    idx = l_idx;
                    p_tree = p_tree * pl;
                } else {
                    idx = r_idx;
                    p_tree = p_tree * max(1.0 - pl, 1e-6);
                }
            }
        }
        let node = light_tree[min(idx, arrayLength(&light_tree) - 1u)];
        if (node.node_meta.x != INVALID_LIGHT_SLOT && node.node_meta.x < lc) {
            slot = node.node_meta.x;
        } else {
            slot = min(u32(floor(rand01(seed) * f32(lc))), lc - 1u);
        }
    }
    let pdf = LIGHT_TREE_POWER_SHARE * (1.0 / f32(lc)) + (1.0 - LIGHT_TREE_POWER_SHARE) * max(p_tree, 1e-4);
    return vec2<f32>(f32(slot), max(pdf, 1e-5));
}

fn eval_target_pdf(light_idx: u32, surf: RaysHouseSurface) -> f32 {
    if (light_idx >= u.counts.y) { return 0.0; }
    let le = eval_light_sample(lights[light_idx], surf.pos_depth.xyz);
    let n = normalize(surf.normal_roughness.xyz);
    let ndotl = max(dot(n, le.dir), 0.0);
    if (ndotl <= 0.0) { return 0.0; }
    let v = normalize(u.cam_pos_bias.xyz - surf.pos_depth.xyz);
    let brdf = eval_split_ggx_brdf(
        n, v, le.dir,
        max(surf.albedo_metallic.rgb, vec3<f32>(0.0)),
        clamp(surf.normal_roughness.w, 0.04, 1.0),
        clamp(surf.albedo_metallic.a, 0.0, 1.0),
    );
    return max(luma_rgb((brdf.diffuse + brdf.specular) * le.rad), 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u.dims.z;
    let th = u.dims.w;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    let surf = rh_unpack_surface(trace_surf[tidx]);
    if (surf.pos_depth.w < 0.0 || u.counts.y == 0u) {
        curr_res[tidx] = CompactRestirReservoir16(INVALID_LIGHT_SLOT, 0.0, 0.0, 0u);
        return;
    }

    var seed = (gid.x + 1u) * 1973u ^ (gid.y + 1u) * 9277u ^ (u.counts.w + 1u) * 26699u;
    var chosen = INVALID_LIGHT_SLOT;
    var w_sum = 0.0;
    var chosen_phat = 0.0;
    var m_cnt = 0u;

    // A skipped pixel draws no new candidates and keeps last frame's reservoir.
    let skipped = (bitcast<u32>(surf.motion_flags_id.z) & SURFACE_FLAG_SAMPLE_SKIPPED) != 0u;
    let candidates = select(4u, 0u, skipped);
    for (var k = 0u; k < candidates; k = k + 1u) {
        let smp = sample_light_tree(surf.pos_depth.xyz, normalize(surf.normal_roughness.xyz), &seed);
        let li = u32(smp.x);
        let phat = eval_target_pdf(li, surf);
        let w = phat / max(smp.y, 1e-6);
        w_sum = w_sum + w;
        m_cnt = m_cnt + 1u;
        if (w > 0.0 && rand01(&seed) * w_sum < w) {
            chosen = li;
            chosen_phat = phat;
        }
    }

    // Temporal reuse via motion vectors + LightRemap + geometry validation
    if (u.counts.w > 0u) {
        let px = f32(gid.x) + 0.5 + surf.motion_flags_id.x;
        let py = f32(gid.y) + 0.5 + surf.motion_flags_id.y;
        if (px >= 0.0 && py >= 0.0 && px < f32(tw) && py < f32(th)) {
            let pidx = clamp(u32(floor(py)), 0u, th - 1u) * tw + clamp(u32(floor(px)), 0u, tw - 1u);
            let psurf = rh_unpack_surface(prev_surf[pidx]);
            let pres = prev_res[pidx];
            let depth_rel = abs(psurf.pos_depth.w - surf.pos_depth.w) / max(surf.pos_depth.w, 1e-3);
            let n_dot = dot(normalize(psurf.normal_roughness.xyz), normalize(surf.normal_roughness.xyz));
            if (psurf.pos_depth.w >= 0.0 && depth_rel < 0.12 && n_dot > 0.90 && pres.light_idx != INVALID_LIGHT_SLOT) {
                var mapped_light = pres.light_idx;
                if (pres.light_idx < arrayLength(&light_remap)) {
                    mapped_light = light_remap[pres.light_idx];
                } else {
                    mapped_light = INVALID_LIGHT_SLOT;
                }
                if (mapped_light != INVALID_LIGHT_SLOT && mapped_light < u.counts.y) {
                    let prev_m = min(pres.m_count_flags & 0xFFFFu, u32(max(u.restir_params.y, 1.0)));
                    let phat_here = eval_target_pdf(mapped_light, surf);
                    let w_temp = phat_here * pres.weight * f32(prev_m);
                    w_sum = w_sum + w_temp;
                    m_cnt = m_cnt + prev_m;
                    if (w_temp > 0.0 && rand01(&seed) * w_sum < w_temp) {
                        chosen = mapped_light;
                        chosen_phat = phat_here;
                    }
                }
            }
        }
    }

    let weight = select(0.0, (w_sum / max(f32(m_cnt), 1.0)) / max(chosen_phat, 1e-8), chosen != INVALID_LIGHT_SLOT && chosen_phat > 1e-8);
    curr_res[tidx] = CompactRestirReservoir16(chosen, weight, chosen_phat, min(m_cnt, 0xFFFFu));
}
"#;

const WGSL_PIPE_M2_VIS_CWBVH8: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(2) var<storage, read> instances: array<GpuInstanceRecord>;
@group(0) @binding(3) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(4) var<storage, read> cwbvh_nodes: array<Cwbvh8NodeGpu>;
@group(0) @binding(5) var<storage, read> tris: array<GpuPathTriangle>;
@group(0) @binding(6) var<storage, read> omm_masks: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> curr_res: array<CompactRestirReservoir16>;
@group(0) @binding(8) var<storage, read> denoiser_in: array<DenoiserPixelInput>;
"#;

const WGSL_PIPE_M2_VIS_RQ: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var tlas: acceleration_structure;
@group(0) @binding(2) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(3) var<storage, read> inst_meta: array<RayQueryInstanceMeta>;
@group(0) @binding(4) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(5) var<storage, read> raw_omm: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> curr_res: array<CompactRestirReservoir16>;
@group(0) @binding(7) var<storage, read> denoiser_in: array<DenoiserPixelInput>;
"#;

const WGSL_PIPE_M2_VIS_BODY: &str = r#"
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u.dims.z;
    let th = u.dims.w;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    var res = curr_res[tidx];
    if (res.light_idx == INVALID_LIGHT_SLOT || res.light_idx >= u.counts.y) { return; }
    let surf = rh_unpack_surface(trace_surf[tidx]);
    if (surf.pos_depth.w < 0.0) { return; }
    if ((bitcast<u32>(surf.motion_flags_id.z) & SURFACE_FLAG_SAMPLE_SKIPPED) != 0u) { return; }

    let le = eval_light_sample(lights[res.light_idx], surf.pos_depth.xyz);
    let n = normalize(surf.normal_roughness.xyz);
    let bias = max(u.cam_pos_bias.w, 1e-3);
    let shadow_ro = surf.pos_depth.xyz + n * bias;
    let shadow_tmax = max(le.dist - bias * 2.0, bias);

    // Static-sun tier: baked visibility (soft, 0..1) replaces the sun shadow ray; casters
    // missing from the bake are traced on top inside baked_sun_visibility.
    let baked = baked_sun_visibility(denoiser_in[tidx], lights[res.light_idx], le.dir, shadow_ro, bias, shadow_tmax);
    if (baked > 0.0 && baked < 1.0) {
        res.weight = res.weight * baked;
        curr_res[tidx] = res;
        return;
    }
    if (baked >= 1.0) { return; }

    if (baked == 0.0 || trace_shadow_occluded(shadow_ro, le.dir, bias, shadow_tmax)) {
        res.weight = 0.0;
        res.target_pdf = 0.0;
        // Moving caster invalidation (suppresses reset if surface itself leans in wind)
        let s_flags = bitcast<u32>(surf.motion_flags_id.z);
        let is_leaning = (s_flags & INSTANCE_FLAG_LEANS) != 0u;
        if (u.restir_params.z > 0.5 && !is_leaning) {
            res.m_count_flags = 1u;
        }
        curr_res[tidx] = res;
    }
}
"#;

const WGSL_PIPE_M2_SPATIAL_SHADE: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(2) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(3) var<storage, read> full_decal_surf: array<ClusteredDecalSurface>;
@group(0) @binding(4) var<storage, read> curr_res: array<CompactRestirReservoir16>;
@group(0) @binding(5) var<storage, read_write> denoiser_in: array<DenoiserPixelInput>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fw = u.dims.x;
    let fh = u.dims.y;
    let tw = u.dims.z;
    let th = u.dims.w;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    let surf = rh_unpack_surface(trace_surf[tidx]);
    if (surf.pos_depth.w < 0.0) {
        denoiser_in[tidx] = DenoiserPixelInput(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        return;
    }

    let fx = min((gid.x * fw) / max(tw, 1u), fw - 1u);
    let fy = min((gid.y * fh) / max(th, 1u), fh - 1u);
    let decal_s = full_decal_surf[fy * fw + fx];

    let center = curr_res[tidx];
    var chosen = center.light_idx;
    var w_sum = center.target_pdf * center.weight * f32(center.m_count_flags & 0xFFFFu);
    var m_cnt = center.m_count_flags & 0xFFFFu;
    var chosen_phat = center.target_pdf;

    var seed = (gid.x + 17u) * 374761393u ^ (gid.y + 31u) * 668265263u ^ (u.counts.w + 7u);
    let n = normalize(surf.normal_roughness.xyz);
    let albedo = max(surf.albedo_metallic.rgb, vec3<f32>(0.0));
    let metallic = clamp(surf.albedo_metallic.a, 0.0, 1.0);
    let roughness = clamp(surf.normal_roughness.w, 0.04, 1.0);
    let v = normalize(u.cam_pos_bias.xyz - surf.pos_depth.xyz);

    let offsets = array<vec2<i32>, 4>(vec2<i32>(-2, 0), vec2<i32>(2, 0), vec2<i32>(0, -2), vec2<i32>(0, 2));
    for (var ni = 0u; ni < 4u; ni = ni + 1u) {
        let nx = i32(gid.x) + offsets[ni].x;
        let ny = i32(gid.y) + offsets[ni].y;
        if (nx < 0 || ny < 0 || nx >= i32(tw) || ny >= i32(th)) { continue; }
        let nidx = u32(ny) * tw + u32(nx);
        let nsurf = rh_unpack_surface(trace_surf[nidx]);
        let nres = curr_res[nidx];
        if (nsurf.pos_depth.w < 0.0 || nres.light_idx == INVALID_LIGHT_SLOT || nres.light_idx >= u.counts.y || nres.weight <= 0.0) {
            continue;
        }
        if (center.weight == 0.0 && nres.light_idx == center.light_idx) {
            continue;
        }
        let d_rel = abs(nsurf.pos_depth.w - surf.pos_depth.w) / max(surf.pos_depth.w, 1e-3);
        let n_dot = dot(normalize(nsurf.normal_roughness.xyz), n);
        if (d_rel > 0.10 || n_dot < 0.90) { continue; }

        let le = eval_light_sample(lights[nres.light_idx], surf.pos_depth.xyz);
        let brdf = eval_split_ggx_brdf(n, v, le.dir, albedo, roughness, metallic);
        let phat = max(luma_rgb((brdf.diffuse + brdf.specular) * le.rad), 0.0);
        let nm = min(nres.m_count_flags & 0xFFFFu, 8u);
        let wn = phat * nres.weight * f32(nm);
        w_sum = w_sum + wn;
        m_cnt = m_cnt + nm;
        if (wn > 0.0 && rand01(&seed) * w_sum < wn) {
            chosen = nres.light_idx;
            chosen_phat = phat;
        }
    }

    var diff_acc = albedo * (1.0 - metallic) * u.ambient_gi.rgb;
    var spec_acc = vec3<f32>(0.0);
    if (chosen != INVALID_LIGHT_SLOT && chosen < u.counts.y && chosen_phat > 1e-8) {
        let final_w = (w_sum / max(f32(m_cnt), 1.0)) / chosen_phat;
        let le = eval_light_sample(lights[chosen], surf.pos_depth.xyz);
        let brdf = eval_split_ggx_brdf(n, v, le.dir, albedo, roughness, metallic);
        diff_acc = diff_acc + brdf.diffuse * le.rad * final_w;
        spec_acc = spec_acc + brdf.specular * le.rad * final_w;
    }

    denoiser_in[tidx] = DenoiserPixelInput(
        vec4<f32>(diff_acc, 1.0),
        vec4<f32>(spec_acc, 0.0),
        vec4<f32>(max(decal_s.emission.rgb, vec3<f32>(0.0)), roughness),
    );
}
"#;

const WGSL_PIPE_SEED_DENOISER_HDR: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(2) var<storage, read> full_hdr: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> denoiser_in: array<DenoiserPixelInput>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fw = u.dims.x;
    let fh = u.dims.y;
    let tw = u.dims.z;
    let th = u.dims.w;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    let surf = rh_unpack_surface(trace_surf[tidx]);
    if (surf.pos_depth.w < 0.0) {
        denoiser_in[tidx] = DenoiserPixelInput(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        return;
    }
    let fx = min((gid.x * fw) / max(tw, 1u), fw - 1u);
    let fy = min((gid.y * fh) / max(th, 1u), fh - 1u);
    let hdr = max(full_hdr[fy * fw + fx].rgb, vec3<f32>(0.0));
    let metallic = clamp(surf.albedo_metallic.a, 0.0, 1.0);
    let diff = hdr * (1.0 - metallic * 0.65);
    let spec = hdr - diff;
    denoiser_in[tidx] = DenoiserPixelInput(
        vec4<f32>(diff, 1.0),
        vec4<f32>(spec, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, clamp(surf.normal_roughness.w, 0.04, 1.0)),
    );
}
"#;

const WGSL_PIPE_M3_BOUNCE_CWBVH8: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(2) var<storage, read> instances: array<GpuInstanceRecord>;
@group(0) @binding(3) var<storage, read> cwbvh_nodes: array<Cwbvh8NodeGpu>;
@group(0) @binding(4) var<storage, read> tris: array<GpuPathTriangle>;
@group(0) @binding(5) var<storage, read> omm_masks: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read> pg_cells: array<RestirPgCell>;
@group(0) @binding(7) var<storage, read_write> bounce_hits: array<RayHitResult>;
"#;

const WGSL_PIPE_M3_BOUNCE_RQ: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var tlas: acceleration_structure;
@group(0) @binding(2) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(3) var<storage, read> inst_meta: array<RayQueryInstanceMeta>;
@group(0) @binding(4) var<storage, read> raw_tris: array<GpuPathTriangle>;
@group(0) @binding(5) var<storage, read> raw_omm: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read> pg_cells: array<RestirPgCell>;
@group(0) @binding(7) var<storage, read_write> bounce_hits: array<RayHitResult>;
"#;

const WGSL_PIPE_M3_BOUNCE_BODY: &str = r#"
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u.dims.z;
    let th = u.dims.w;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    let surf = rh_unpack_surface(trace_surf[tidx]);
    if (surf.pos_depth.w < 0.0) {
        bounce_hits[tidx] = RayHitResult(vec4<f32>(0.0, 0.0, 0.0, -1.0), vec4<f32>(0.0, 1.0, 0.0, 0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        return;
    }

    if ((bitcast<u32>(surf.motion_flags_id.z) & SURFACE_FLAG_SAMPLE_SKIPPED) != 0u) {
        // t = -2: no ray was traced (-1 is a ray that escaped to the sky).
        bounce_hits[tidx] = RayHitResult(vec4<f32>(0.0, 0.0, 0.0, -2.0), vec4<f32>(0.0, 1.0, 0.0, 0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        return;
    }

    let n = normalize(surf.normal_roughness.xyz);
    let pos = surf.pos_depth.xyz;
    let bias = max(u.cam_pos_bias.w, 1e-3);
    var seed = (gid.x + 11u) * 2246822519u ^ (gid.y + 23u) * 3266489917u ^ (u.counts.w + 13u) * 668265263u;

    // Cosine-weighted hemisphere sample blended with ReSTIR PG octahedral cell bias
    let u1 = rand01(&seed);
    let u2 = rand01(&seed);
    let phi = 2.0 * PI * u1;
    let cos_t = sqrt(max(1.0 - u2, 0.0));
    let sin_t = sqrt(u2);
    let onb = build_onb(n);
    var dir = normalize(onb * vec3<f32>(cos(phi) * sin_t, sin(phi) * sin_t, cos_t));

    if (u.restir_params.x > 0.0) {
        let cell = pg_cells[pg_cell_index_wgsl(pos)];
        let cur_b = octant_bin_wgsl(dir);
        let cur_w = read_pg_bin(cell, cur_b);
        var best_b = cur_b;
        var best_w = cur_w;
        for (var b = 0u; b < 8u; b = b + 1u) {
            let bw = read_pg_bin(cell, b);
            if (bw > best_w) {
                best_w = bw;
                best_b = b;
            }
        }
        if (best_w > cur_w * 1.5 && rand01(&seed) < u.restir_params.x) {
            let sx = select(-1.0, 1.0, (best_b & 1u) != 0u);
            let sy = select(-1.0, 1.0, (best_b & 2u) != 0u);
            let sz = select(-1.0, 1.0, (best_b & 4u) != 0u);
            let guided = normalize(vec3<f32>(sx * (0.3 + rand01(&seed)), sy * (0.3 + rand01(&seed)), sz * (0.3 + rand01(&seed))));
            if (dot(guided, n) > 0.08) {
                dir = guided;
            }
        }
    }

    let hit = trace_closest_bounce(pos + n * bias, dir, bias, 1e4);
    if (hit.t < 0.0) {
        // Pack sampled direction in normal_inst.xyz so shade pass can evaluate sky/cascade
        bounce_hits[tidx] = RayHitResult(
            vec4<f32>(dir, -1.0),
            vec4<f32>(n, 0.0),
            vec4<f32>(0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        );
        return;
    }
    let hp = pos + n * bias + dir * hit.t;
    var hn = hit.world_n;
    if (dot(hn, -dir) < 0.0) { hn = -hn; }
    bounce_hits[tidx] = RayHitResult(
        vec4<f32>(hp, hit.t),
        vec4<f32>(hn, bitcast<f32>(hit.inst_slot)),
        vec4<f32>(hit.emissive, bitcast<f32>(hit.mat_slot)),
        vec4<f32>(hit.albedo, hit.roughness),
    );
}
"#;

const WGSL_PIPE_M3_SHADE_CWBVH8: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> bounce_hits: array<RayHitResult>;
@group(0) @binding(2) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(3) var<storage, read> instances: array<GpuInstanceRecord>;
@group(0) @binding(4) var<storage, read> cwbvh_nodes: array<Cwbvh8NodeGpu>;
@group(0) @binding(5) var<storage, read> tris: array<GpuPathTriangle>;
@group(0) @binding(6) var<storage, read> omm_masks: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> bounce_gi: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> nrc_samples: array<NrcTrainingSample>;
"#;

const WGSL_PIPE_M3_SHADE_RQ: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var tlas: acceleration_structure;
@group(0) @binding(2) var<storage, read> bounce_hits: array<RayHitResult>;
@group(0) @binding(3) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(4) var<storage, read> inst_meta: array<RayQueryInstanceMeta>;
@group(0) @binding(5) var<storage, read> raw_omm: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> bounce_gi: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> nrc_samples: array<NrcTrainingSample>;
"#;

const WGSL_PIPE_M3_SHADE_BODY: &str = r#"
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u.dims.z;
    let th = u.dims.w;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    let bh = bounce_hits[tidx];
    if (bh.pos_t.w < 0.0) {
        bounce_gi[tidx] = vec4<f32>(u.ambient_gi.rgb, -1.0);
        if (tidx < arrayLength(&nrc_samples)) {
            nrc_samples[tidx] = NrcTrainingSample(vec4<f32>(0.0), vec4<f32>(0.0, 1.0, 0.0, 1.0), vec4<f32>(0.0));
        }
        return;
    }

    let hp = bh.pos_t.xyz;
    let hn = normalize(bh.normal_inst.xyz);
    let h_albedo = max(bh.albedo_roughness.rgb, vec3<f32>(0.0));
    let h_emissive = max(bh.bary_prim_leaf.xyz, vec3<f32>(0.0));
    let bias = max(u.cam_pos_bias.w, 1e-3);

    var rad_in = h_emissive + h_albedo * u.ambient_gi.rgb;
    let light_count = u.counts.y;
    for (var li = 0u; li < light_count; li = li + 1u) {
        let le = eval_light_sample(lights[li], hp);
        let ndotl = max(dot(hn, le.dir), 0.0);
        if (ndotl > 0.0 && luma_rgb(le.rad) > 1e-6) {
            let shadow_ro = hp + hn * bias;
            let shadow_tmax = max(le.dist - bias * 2.0, bias);
            if (!trace_shadow_occluded(shadow_ro, le.dir, bias, shadow_tmax)) {
                rad_in = rad_in + (h_albedo / PI) * ndotl * le.rad;
            }
        }
    }

    bounce_gi[tidx] = vec4<f32>(rad_in, bh.pos_t.w);
    if (tidx < arrayLength(&nrc_samples)) {
        nrc_samples[tidx] = NrcTrainingSample(
            vec4<f32>(hp, 1.0),
            vec4<f32>(hn, clamp(bh.albedo_roughness.a, 0.02, 1.0)),
            vec4<f32>(rad_in, 0.0),
        );
    }
}
"#;

/// Copies `src` into `dst`, 16 bytes per thread (as many as both hold). 256 threads per
/// workgroup, workgroups laid out by `compute_2d_dispatch_dims`.
const WGSL_PIPE_COPY_VEC4: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<u32>>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = (wg.y * nwg.x + wg.x) * 256u + lid.x;
    if (i < arrayLength(&src) && i < arrayLength(&dst)) {
        dst[i] = src[i];
    }
}
"#;

/// Writes this frame's surfaces as [`PackedPrevSurface16`] for next frame's M2 reuse.
/// From Gemini's Rays House wave 7 work (replaces the 64 B/pixel copy).
const WGSL_PIPE_PACK_PREV_SURF: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(2) var<storage, read_write> prev_surf: array<PackedPrevSurface16>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u.dims.z;
    let th = u.dims.w;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    let p = trace_surf[tidx];
    let di = rh_unpack_depth_instance(p.depth_f16_instance_u16);
    prev_surf[tidx] = PackedPrevSurface16(di.x, p.normal_oct, di.y, 0u);
}
"#;

/// [`WGSL_PIPE_M2_SAMPLE_TEMPORAL`] reading the previous frame as [`PackedPrevSurface16`].
fn m2_sample_temporal_packed_wgsl() -> String {
    let mut s = WGSL_PIPE_M2_SAMPLE_TEMPORAL.to_string();
    for (old, new) in [
        (
            "var<storage, read> prev_surf: array<PackedRaysHouseSurface>;",
            "var<storage, read> prev_surf: array<PackedPrevSurface16>;",
        ),
        (
            "let psurf = rh_unpack_surface(prev_surf[pidx]);",
            "let psurf = prev_surf[pidx];",
        ),
        (
            "abs(psurf.pos_depth.w - surf.pos_depth.w)",
            "abs(psurf.depth - surf.pos_depth.w)",
        ),
        (
            "dot(normalize(psurf.normal_roughness.xyz), normalize(surf.normal_roughness.xyz))",
            "dot(unpack_oct_snorm16x2(psurf.normal_oct), normalize(surf.normal_roughness.xyz))",
        ),
        (
            "if (psurf.pos_depth.w >= 0.0 && ",
            "if (psurf.depth >= 0.0 && ",
        ),
    ] {
        assert!(s.contains(old), "m2 temporal shader changed: {old}");
        s = s.replace(old, new);
    }
    s
}

const WGSL_PIPE_PREP_NRC_QUERIES: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(2) var<storage, read_write> nrc_queries: array<NrcQueryVertex>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u.dims.z;
    let th = u.dims.w;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    let surf = rh_unpack_surface(trace_surf[tidx]);
    nrc_queries[tidx] = NrcQueryVertex(surf.pos_depth, surf.normal_roughness);
}
"#;

const WGSL_PIPE_COMBINE_GI: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(2) var<storage, read> bounce_hits: array<RayHitResult>;
@group(0) @binding(3) var<storage, read> bounce_gi: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> nrc_out: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> rc_out_gi: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> cs_out_shadow: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> pg_cells: array<RestirPgCell>;
@group(0) @binding(8) var<storage, read_write> denoiser_in: array<DenoiserPixelInput>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u.dims.z;
    let th = u.dims.w;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    let surf = rh_unpack_surface(trace_surf[tidx]);
    if (surf.pos_depth.w < 0.0) { return; }
    if ((bitcast<u32>(surf.motion_flags_id.z) & SURFACE_FLAG_SAMPLE_SKIPPED) != 0u) { return; }

    var inp = denoiser_in[tidx];
    // Optional ContactShadowSdfPass reinforcement on direct lighting
    if ((u.flags_and_bvh.x & 128u) != 0u && tidx < arrayLength(&cs_out_shadow)) {
        let cs_v = cs_out_shadow[tidx];
        if (cs_v.w > 0.5) {
            let vis_m = mix(1.0, clamp(cs_v.x, 0.0, 1.0), 0.5);
            inp.diffuse_rgb_refl_dist = vec4<f32>(inp.diffuse_rgb_refl_dist.rgb * vis_m, inp.diffuse_rgb_refl_dist.w);
        }
    }

    let albedo = max(surf.albedo_metallic.rgb, vec3<f32>(0.0));
    let metallic = clamp(surf.albedo_metallic.a, 0.0, 1.0);
    let roughness = clamp(surf.normal_roughness.w, 0.04, 1.0);
    let bgi = bounce_gi[tidx];
    var indirect_in = max(bgi.rgb, vec3<f32>(0.0));
    var refl_dist = max(bgi.w, 1.0);

    // A missed bounce ray escaped to the sky: the shade pass already wrote the sky radiance.
    // (Blending RadianceCascadeTier in here counted the sky twice and added light under a
    // black sky: the full renderer came out 30% brighter than the reference path tracer.)
    if (bgi.w < 0.0) {
        refl_dist = 8.0;
    }

    // Blend Haar-NRC online neural radiance cache
    if ((u.flags_and_bvh.x & 32u) != 0u && tidx < arrayLength(&nrc_out)) {
        let nrc_v = nrc_out[tidx];
        let conf = clamp(nrc_v.w, 0.0, 1.0) * 0.45;
        indirect_in = mix(indirect_in, max(nrc_v.rgb, vec3<f32>(0.0)), conf);
    }

    // Online ReSTIR PG update on primary cell
    if (u.restir_params.x > 0.0 && bgi.w > 0.0) {
        let bh = bounce_hits[tidx];
        let dir = normalize(bh.pos_t.xyz - surf.pos_depth.xyz);
        let bin = octant_bin_wgsl(dir);
        let cidx = pg_cell_index_wgsl(surf.pos_depth.xyz);
        let lum = min(luma_rgb(indirect_in), 32.0);
        let a = 0.12;
        if (bin < 4u) {
            var v = pg_cells[cidx].oct_bins[0];
            if (bin == 0u) { v.x = mix(v.x, lum, a); }
            else if (bin == 1u) { v.y = mix(v.y, lum, a); }
            else if (bin == 2u) { v.z = mix(v.z, lum, a); }
            else { v.w = mix(v.w, lum, a); }
            pg_cells[cidx].oct_bins[0] = v;
        } else {
            var v = pg_cells[cidx].oct_bins[1];
            if (bin == 4u) { v.x = mix(v.x, lum, a); }
            else if (bin == 5u) { v.y = mix(v.y, lum, a); }
            else if (bin == 6u) { v.z = mix(v.z, lum, a); }
            else { v.w = mix(v.w, lum, a); }
            pg_cells[cidx].oct_bins[1] = v;
        }
    }

    let diff_gi = indirect_in * albedo * (1.0 - metallic);
    let spec_gi = indirect_in * mix(vec3<f32>(0.04), albedo, metallic) * (1.0 - roughness * 0.75);
    inp.diffuse_rgb_refl_dist = vec4<f32>(inp.diffuse_rgb_refl_dist.rgb + diff_gi, refl_dist);
    inp.specular_rgb_reactive = vec4<f32>(inp.specular_rgb_reactive.rgb + spec_gi, inp.specular_rgb_reactive.w);
    denoiser_in[tidx] = inp;
}
"#;

const WGSL_PIPE_RESOLVE_TRACE_HDR: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(2) var<storage, read> denoiser_in: array<DenoiserPixelInput>;
@group(0) @binding(3) var<storage, read> denoised_fp16: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> full_hdr: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> trace_hdr: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fw = u.dims.x;
    let fh = u.dims.y;
    let tw = u.dims.z;
    let th = u.dims.w;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    let surf = rh_unpack_surface(trace_surf[tidx]);
    if (surf.pos_depth.w < 0.0) {
        let fx = min((gid.x * fw) / max(tw, 1u), fw - 1u);
        let fy = min((gid.y * fh) / max(th, 1u), fh - 1u);
        let bg = max(full_hdr[fy * fw + fx], vec4<f32>(0.0));
        let inp = denoiser_in[tidx];
        let splat_cov = clamp(inp.specular_rgb_reactive.w, 0.0, 1.0);
        if (splat_cov > 0.001) {
            let splat_rgb = max(inp.diffuse_rgb_refl_dist.rgb + inp.specular_rgb_reactive.rgb + inp.emissive_pad.rgb, vec3<f32>(0.0));
            trace_hdr[tidx] = vec4<f32>(bg.rgb * (1.0 - splat_cov) + splat_rgb, 1.0);
        } else {
            trace_hdr[tidx] = bg;
        }
        return;
    }
    if (u.restir_params.w > 0.5) {
        let packed = denoised_fp16[tidx];
        let rg = unpack2x16float(packed.x);
        let ba = unpack2x16float(packed.y);
        trace_hdr[tidx] = vec4<f32>(max(vec3<f32>(rg.x, rg.y, ba.x), vec3<f32>(0.0)), 1.0);
    } else {
        let inp = denoiser_in[tidx];
        let rgb = max(inp.diffuse_rgb_refl_dist.rgb + inp.specular_rgb_reactive.rgb + inp.emissive_pad.rgb, vec3<f32>(0.0));
        trace_hdr[tidx] = vec4<f32>(rgb, 1.0);
    }
}
"#;

const WGSL_PIPE_BLIT_TO_FINAL: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> src_hdr: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> full_hdr_stor: array<vec4<f32>>;
@group(0) @binding(3) var final_hdr_tex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fw = u.dims.x;
    let fh = u.dims.y;
    if (gid.x >= fw || gid.y >= fh) { return; }
    let idx = gid.y * fw + gid.x;
    let px = vec4<f32>(max(src_hdr[idx].rgb, vec3<f32>(0.0)), 1.0);
    full_hdr_stor[idx] = px;
    textureStore(final_hdr_tex, vec2<i32>(i32(gid.x), i32(gid.y)), px);
}
"#;

const WGSL_PIPE_RQ_HEADER: &str = "enable wgpu_ray_query;\n";

const WGSL_PIPE_RQ_PREP_HELPER: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> full_surf: array<RaysHouseSurface>;
@group(0) @binding(2) var tlas: acceleration_structure;
@group(0) @binding(3) var<storage, read> inst_meta: array<RayQueryInstanceMeta>;
@group(0) @binding(4) var<storage, read> raw_omm: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(6) var<storage, read_write> trace_mv: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read> prev_surf: array<PackedRaysHouseSurface>;

fn trace_primary_tag(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> vec3<u32> {
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(0u, 0xFFu, t_min, t_max, ro, rd));
    let total_omm = arrayLength(&raw_omm);
    while (rayQueryProceed(&rq)) {
        let cand = rayQueryGetCandidateIntersection(&rq);
        if (cand.kind == 1u) {
            let imeta = inst_meta[cand.instance_custom_data];
            if ((imeta.flags & INSTANCE_FLAG_CUTOUT_OMM) != 0u) {
                let omm_idx = imeta.raw_tri_offset + cand.primitive_index;
                if (omm_idx < total_omm) {
                    let bu = cand.barycentrics.x;
                    let bv = cand.barycentrics.y;
                    let bw = 1.0 - bu - bv;
                    if (eval_software_omm(raw_omm[omm_idx], vec3<f32>(bw, bu, bv)) != 0u) {
                        rayQueryConfirmIntersection(&rq);
                    }
                } else {
                    rayQueryConfirmIntersection(&rq);
                }
            } else {
                rayQueryConfirmIntersection(&rq);
            }
        }
    }
    let comm = rayQueryGetCommittedIntersection(&rq);
    if (comm.kind == 0u) {
        return vec3<u32>(0u, 0u, 0u);
    }
    let imeta = inst_meta[comm.instance_custom_data];
    return vec3<u32>(1u, imeta.flags, comm.instance_custom_data);
}
"#;

const WGSL_PIPE_CWBVH8_PREP_HELPER: &str = r#"
fn trace_primary_tag(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> vec3<u32> {
    let h = trace_cwbvh8(ro, rd, t_min, t_max, false);
    if (h.t < 0.0) { return vec3<u32>(0u, 0u, 0u); }
    return vec3<u32>(1u, h.flags, h.inst_slot);
}
"#;

const WGSL_PIPE_CWBVH8_SHADOW_HELPER: &str = r#"
fn trace_shadow_occluded(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> bool {
    let h = trace_cwbvh8(ro, rd, t_min, t_max, true);
    return h.t >= 0.0;
}

// Shadow ray against casters missing from the static-sun bake only.
fn trace_shadow_sun_dynamic_occluded(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> bool {
    g_only_sun_dynamic = true;
    let h = trace_cwbvh8(ro, rd, t_min, t_max, true);
    g_only_sun_dynamic = false;
    return h.t >= 0.0;
}
"#;

const WGSL_PIPE_RQ_SHADOW_HELPER: &str = r#"
fn trace_shadow_occluded(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> bool {
    return trace_shadow_occluded_mask(ro, rd, t_min, t_max, 0xFFu);
}

// Shadow ray against casters missing from the static-sun bake only (TLAS cull mask).
fn trace_shadow_sun_dynamic_occluded(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> bool {
    return trace_shadow_occluded_mask(ro, rd, t_min, t_max, TLAS_MASK_SUN_DYNAMIC);
}

fn trace_shadow_occluded_mask(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32, cull_mask: u32) -> bool {
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, cull_mask, t_min, t_max, ro, rd));
    let total_omm = arrayLength(&raw_omm);
    while (rayQueryProceed(&rq)) {
        let cand = rayQueryGetCandidateIntersection(&rq);
        if (cand.kind == 1u) {
            let imeta = inst_meta[cand.instance_custom_data];
            if ((imeta.flags & INSTANCE_FLAG_CUTOUT_OMM) != 0u) {
                let omm_idx = imeta.raw_tri_offset + cand.primitive_index;
                if (omm_idx < total_omm) {
                    let bu = cand.barycentrics.x;
                    let bv = cand.barycentrics.y;
                    let bw = 1.0 - bu - bv;
                    if (eval_software_omm(raw_omm[omm_idx], vec3<f32>(bw, bu, bv)) != 0u) {
                        rayQueryConfirmIntersection(&rq);
                    }
                } else {
                    rayQueryConfirmIntersection(&rq);
                }
            } else {
                rayQueryConfirmIntersection(&rq);
            }
        }
    }
    let comm = rayQueryGetCommittedIntersection(&rq);
    return comm.kind != 0u;
}
"#;

const WGSL_PIPE_CWBVH8_BOUNCE_HELPER: &str = r#"
fn trace_closest_bounce(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> TraceHitInternal {
    return trace_cwbvh8(ro, rd, t_min, t_max, false);
}
"#;

const WGSL_PIPE_RQ_BOUNCE_HELPER: &str = r#"
struct TraceHitInternal {
    t: f32,
    inst_slot: u32,
    prim_idx: u32,
    bary_u: f32,
    bary_v: f32,
    world_n: vec3<f32>,
    flags: u32,
    mat_slot: u32,
    albedo: vec3<f32>,
    emissive: vec3<f32>,
    roughness: f32,
};

fn trace_closest_bounce(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> TraceHitInternal {
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(0u, 0xFFu, t_min, t_max, ro, rd));
    let total_omm = arrayLength(&raw_omm);
    while (rayQueryProceed(&rq)) {
        let cand = rayQueryGetCandidateIntersection(&rq);
        if (cand.kind == 1u) {
            let imeta = inst_meta[cand.instance_custom_data];
            if ((imeta.flags & INSTANCE_FLAG_CUTOUT_OMM) != 0u) {
                let omm_idx = imeta.raw_tri_offset + cand.primitive_index;
                if (omm_idx < total_omm) {
                    let bu = cand.barycentrics.x;
                    let bv = cand.barycentrics.y;
                    let bw = 1.0 - bu - bv;
                    if (eval_software_omm(raw_omm[omm_idx], vec3<f32>(bw, bu, bv)) != 0u) {
                        rayQueryConfirmIntersection(&rq);
                    }
                } else {
                    rayQueryConfirmIntersection(&rq);
                }
            } else {
                rayQueryConfirmIntersection(&rq);
            }
        }
    }
    let comm = rayQueryGetCommittedIntersection(&rq);
    if (comm.kind == 0u) {
        return TraceHitInternal(-1.0, 0u, 0u, 0.0, 0.0, vec3<f32>(0.0, 1.0, 0.0), 0u, 0u, vec3<f32>(0.0), vec3<f32>(0.0), 0.5);
    }
    let inst_slot = comm.instance_custom_data;
    let imeta = inst_meta[inst_slot];
    let tri = raw_tris[imeta.raw_tri_offset + comm.primitive_index];
    let bu = comm.barycentrics.x;
    let bv = comm.barycentrics.y;
    let bw = 1.0 - bu - bv;
    let ln = normalize(tri.n0.xyz * bw + tri.n1.xyz * bu + tri.n2.xyz * bv);
    let e1 = tri.p1.xyz - tri.p0.xyz;
    let e2 = tri.p2.xyz - tri.p0.xyz;
    let geo_n = normalize(cross(e1, e2));
    let local_n = select(ln, geo_n, length(ln) < 0.1);
    let world_n = normalize(comm.object_to_world * vec4<f32>(local_n, 0.0));
    return TraceHitInternal(
        comm.t,
        inst_slot,
        comm.primitive_index,
        bu,
        bv,
        world_n,
        imeta.flags,
        imeta.material_slot,
        tri.albedo.rgb,
        tri.emissive.rgb,
        clamp(tri.material_params.x, 0.04, 1.0),
    );
}
"#;

const WGSL_PIPE_RELIGHT_SPLAT_LIB: &str = r#"
struct RelightSplatPassUniforms {
    dims: vec4<u32>,
    counts: vec4<u32>,
    cam_pos_bias: vec4<f32>,
    ambient_gi: vec4<f32>,
    cam_fwd_fov: vec4<f32>,
    cam_right_aspect: vec4<f32>,
    cam_up_pad: vec4<f32>,
};

struct RelightableCausalSplat48 {
    pos_x: f32,
    pos_y: f32,
    pos_z: f32,
    rot_spz_u32: u32,
    scale_xy_fp16: u32,
    scale_z_op_fp16: u32,
    albedo_rg11b10_wet: u32,
    normal_oct_snorm16x2: u32,
    pbr_u8x4: u32,
    cluster_binding_idx: u32,
    emissive_rg11b10: u32,
    flags_lod: u32,
};

struct SplatRayHit {
    t: f32,
    alpha: f32,
    splat_idx: u32,
    world_n: vec3<f32>,
};

fn rotate_vec_conj_quat_s(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qc = vec3<f32>(-q.x, -q.y, -q.z);
    let t = 2.0 * cross(qc, v);
    return v + q.w * t + cross(qc, t);
}

fn rotate_vec_quat_s(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qv = vec3<f32>(q.x, q.y, q.z);
    let t = 2.0 * cross(qv, v);
    return v + q.w * t + cross(qv, t);
}

fn unpack_quat_spz_s(packed: u32) -> vec4<f32> {
    let sqrt1_2 = 0.70710678;
    let largest_idx = (packed >> 30u) & 3u;
    let c0 = ((f32(packed & 0x3FFu) - 511.0) / 511.0) * sqrt1_2;
    let c1 = ((f32((packed >> 10u) & 0x3FFu) - 511.0) / 511.0) * sqrt1_2;
    let c2 = ((f32((packed >> 20u) & 0x3FFu) - 511.0) / 511.0) * sqrt1_2;
    let rem_sq = c0 * c0 + c1 * c1 + c2 * c2;
    let largest = sqrt(max(0.0, 1.0 - rem_sq));
    var out = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (largest_idx == 0u) {
        out = vec4<f32>(largest, c0, c1, c2);
    } else if (largest_idx == 1u) {
        out = vec4<f32>(c0, largest, c1, c2);
    } else if (largest_idx == 2u) {
        out = vec4<f32>(c0, c1, largest, c2);
    } else {
        out = vec4<f32>(c0, c1, c2, largest);
    }
    return normalize(out);
}

fn unpack_rg11b10f_s(packed: u32) -> vec3<f32> {
    let r11 = (packed & 0x7FFu) << 4u;
    let g11 = ((packed >> 11u) & 0x7FFu) << 4u;
    let b10 = ((packed >> 22u) & 0x3FFu) << 5u;
    let rg = unpack2x16float(r11 | (g11 << 16u));
    let b = unpack2x16float(b10).x;
    return vec3<f32>(rg.x, rg.y, b);
}

fn unpack_oct_normal_s(packed: u32) -> vec3<f32> {
    let o = unpack2x16snorm(packed);
    let nz = 1.0 - abs(o.x) - abs(o.y);
    var x = o.x;
    var y = o.y;
    if (nz < 0.0) {
        let sx = select(-1.0, 1.0, o.x >= 0.0);
        let sy = select(-1.0, 1.0, o.y >= 0.0);
        x = (1.0 - abs(o.y)) * sx;
        y = (1.0 - abs(o.x)) * sy;
    }
    return normalize(vec3<f32>(x, y, nz));
}

fn unpack_pbr_s(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(packed & 0xFFu) / 255.0,
        f32((packed >> 8u) & 0xFFu) / 255.0,
        f32((packed >> 16u) & 0xFFu) / 255.0,
        f32((packed >> 24u) & 0xFFu) / 255.0,
    );
}

fn intersect_relight_splat(ro: vec3<f32>, rd: vec3<f32>, splat: RelightableCausalSplat48, splat_idx: u32) -> SplatRayHit {
    let center = vec3<f32>(splat.pos_x, splat.pos_y, splat.pos_z);
    let q = unpack_quat_spz_s(splat.rot_spz_u32);
    let sxy = unpack2x16float(splat.scale_xy_fp16);
    let sz_op = unpack2x16float(splat.scale_z_op_fp16);
    let scale = max(vec3<f32>(sxy.x, sxy.y, sz_op.x), vec3<f32>(1e-4));
    let opacity = clamp(sz_op.y, 0.0, 1.0);
    if (opacity <= 1e-4) {
        return SplatRayHit(-1.0, 0.0, splat_idx, vec3<f32>(0.0, 1.0, 0.0));
    }
    let inv_scale = 1.0 / scale;
    let o_local = rotate_vec_conj_quat_s(q, ro - center) * inv_scale;
    let d_local = rotate_vec_conj_quat_s(q, rd) * inv_scale;
    let dd = dot(d_local, d_local);
    if (dd < 1e-8) {
        return SplatRayHit(-1.0, 0.0, splat_idx, vec3<f32>(0.0, 1.0, 0.0));
    }
    let t_star = -dot(o_local, d_local) / dd;
    if (t_star <= 0.0) {
        return SplatRayHit(-1.0, 0.0, splat_idx, vec3<f32>(0.0, 1.0, 0.0));
    }
    let closest = o_local + d_local * t_star;
    let dist_sq = dot(closest, closest);
    if (dist_sq > 9.0) {
        return SplatRayHit(-1.0, 0.0, splat_idx, vec3<f32>(0.0, 1.0, 0.0));
    }
    let alpha = clamp(opacity * exp(-0.5 * dist_sq), 0.0, 0.999);
    if (alpha < 0.002) {
        return SplatRayHit(-1.0, 0.0, splat_idx, vec3<f32>(0.0, 1.0, 0.0));
    }
    let dt_entry = sqrt(max(1.0 - min(dist_sq, 1.0), 0.0) / dd);
    let p_entry_local = o_local + d_local * max(t_star - dt_entry, 0.0);
    let n_ellip_local = p_entry_local * inv_scale;
    let n_ellip = select(-rd, normalize(rotate_vec_quat_s(q, n_ellip_local)), dot(n_ellip_local, n_ellip_local) > 1e-8);
    let splat_n = unpack_oct_normal_s(splat.normal_oct_snorm16x2);
    let world_n = normalize(mix(splat_n, n_ellip, 0.35));
    return SplatRayHit(t_star, alpha, splat_idx, world_n);
}

fn shade_relight_splat_rad(
    s: RelightableCausalSplat48,
    world_p: vec3<f32>,
    world_n_in: vec3<f32>,
    view_dir: vec3<f32>,
    light_count: u32,
    ambient_rgb: vec3<f32>,
) -> vec3<f32> {
    let albedo_raw = unpack_rg11b10f_s(s.albedo_rg11b10_wet);
    let emissive = unpack_rg11b10f_s(s.emissive_rg11b10);
    let pbr = unpack_pbr_s(s.pbr_u8x4);
    let darken = clamp(1.0 - 0.42 * pbr.z, 0.25, 1.0);
    let albedo = albedo_raw * darken;
    let rough = clamp(pbr.x * (1.0 - 0.65 * pbr.z), 0.04, 1.0);
    let metal = clamp(pbr.y, 0.0, 1.0);
    var n = normalize(world_n_in);
    if (dot(n, view_dir) < 0.0) { n = -n; }
    var accum = emissive + albedo * (ambient_rgb + vec3<f32>(0.02));
    for (var li: u32 = 0u; li < light_count; li = li + 1u) {
        let le = eval_light_sample(lights[li], world_p);
        let brdf = eval_split_ggx_brdf(n, view_dir, le.dir, albedo, rough, metal);
        let wrap_diff = (albedo / PI) * max(dot(n, le.dir) * 0.5 + 0.5, 0.12) * 0.35;
        accum = accum + (brdf.diffuse + brdf.specular + wrap_diff) * le.rad;
    }
    return accum;
}
"#;

const WGSL_PIPE_RELIGHT_SPLAT_DIRECT: &str = r#"
@group(0) @binding(0) var<uniform> su: RelightSplatPassUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(2) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(3) var<storage, read> relight_splats: array<RelightableCausalSplat48>;
@group(0) @binding(4) var<storage, read> relight_splat_bvh_nodes: array<Cwbvh8NodeGpu>;
@group(0) @binding(5) var<storage, read_write> denoiser_guide: array<DenoiserGuideAux>;
@group(0) @binding(6) var<storage, read_write> denoiser_in: array<DenoiserPixelInput>;

fn trace_splat_transmittance(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> f32 {
    let splat_cnt = su.counts.y;
    let node_cnt = su.counts.z;
    if (splat_cnt == 0u || node_cnt == 0u) { return 1.0; }
    var transmittance = 1.0;
    let inv_rd = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    var stack: array<u32, 32>;
    var sp: u32 = 1u;
    stack[0] = 0u;
    while (sp > 0u) {
        sp = sp - 1u;
        let node_idx = stack[sp];
        if (node_idx >= node_cnt) { continue; }
        let node = relight_splat_bvh_nodes[node_idx];
        let p = vec3<f32>(node.p_x, node.p_y, node.p_z);
        let step = vec3<f32>(
            bitcast<f32>((node.e_imask & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 8u) & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 16u) & 0xFFu) << 23u),
        );
        let imask = (node.e_imask >> 24u) & 0xFFu;
        for (var s: u32 = 0u; s < 8u; s = s + 1u) {
            let meta_b = extract_byte8(node.meta_0, node.meta_1, s);
            if (meta_b == 0u) { continue; }
            let qlo = vec3<f32>(
                f32(extract_byte8(node.qlo_x0, node.qlo_x1, s)),
                f32(extract_byte8(node.qlo_y0, node.qlo_y1, s)),
                f32(extract_byte8(node.qlo_z0, node.qlo_z1, s)),
            );
            let qhi = vec3<f32>(
                f32(extract_byte8(node.qhi_x0, node.qhi_x1, s)),
                f32(extract_byte8(node.qhi_y0, node.qhi_y1, s)),
                f32(extract_byte8(node.qhi_z0, node.qhi_z1, s)),
            );
            let hit_box = intersect_aabb_ray(ro, inv_rd, p + qlo * step, p + qhi * step, t_min, t_max);
            if (hit_box.y < hit_box.x) { continue; }
            if ((imask & (1u << s)) != 0u) {
                let inner_slot = meta_b & 0x1Fu;
                if (sp < 32u) {
                    stack[sp] = node.child_base_idx + inner_slot;
                    sp = sp + 1u;
                }
            } else {
                let leaf_cnt = (meta_b >> 5u) & 0x07u;
                let leaf_off = meta_b & 0x1Fu;
                let base_s = node.tri_base_idx + leaf_off;
                for (var k: u32 = 0u; k < leaf_cnt; k = k + 1u) {
                    let si = base_s + k;
                    if (si >= splat_cnt) { continue; }
                    let h = intersect_relight_splat(ro, rd, relight_splats[si], si);
                    if (h.t > t_min && h.t < t_max && h.alpha > 0.002) {
                        transmittance = transmittance * (1.0 - h.alpha);
                        if (transmittance < 1e-3) { return 0.0; }
                    }
                }
            }
        }
    }
    return transmittance;
}

struct SplatLayerComposite {
    rgb: vec3<f32>,
    transmittance: f32,
};

fn trace_splat_primary_composite(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> SplatLayerComposite {
    let splat_cnt = su.counts.y;
    let node_cnt = su.counts.z;
    if (splat_cnt == 0u || node_cnt == 0u) { return SplatLayerComposite(vec3<f32>(0.0), 1.0); }
    var hits: array<SplatRayHit, 8>;
    var hit_count: u32 = 0u;
    let inv_rd = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    var stack: array<u32, 32>;
    var sp: u32 = 1u;
    stack[0] = 0u;
    while (sp > 0u) {
        sp = sp - 1u;
        let node_idx = stack[sp];
        if (node_idx >= node_cnt) { continue; }
        let node = relight_splat_bvh_nodes[node_idx];
        let p = vec3<f32>(node.p_x, node.p_y, node.p_z);
        let step = vec3<f32>(
            bitcast<f32>((node.e_imask & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 8u) & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 16u) & 0xFFu) << 23u),
        );
        let imask = (node.e_imask >> 24u) & 0xFFu;
        for (var s: u32 = 0u; s < 8u; s = s + 1u) {
            let meta_b = extract_byte8(node.meta_0, node.meta_1, s);
            if (meta_b == 0u) { continue; }
            let qlo = vec3<f32>(
                f32(extract_byte8(node.qlo_x0, node.qlo_x1, s)),
                f32(extract_byte8(node.qlo_y0, node.qlo_y1, s)),
                f32(extract_byte8(node.qlo_z0, node.qlo_z1, s)),
            );
            let qhi = vec3<f32>(
                f32(extract_byte8(node.qhi_x0, node.qhi_x1, s)),
                f32(extract_byte8(node.qhi_y0, node.qhi_y1, s)),
                f32(extract_byte8(node.qhi_z0, node.qhi_z1, s)),
            );
            let hit_box = intersect_aabb_ray(ro, inv_rd, p + qlo * step, p + qhi * step, t_min, t_max);
            if (hit_box.y < hit_box.x) { continue; }
            if ((imask & (1u << s)) != 0u) {
                let inner_slot = meta_b & 0x1Fu;
                if (sp < 32u) {
                    stack[sp] = node.child_base_idx + inner_slot;
                    sp = sp + 1u;
                }
            } else {
                let leaf_cnt = (meta_b >> 5u) & 0x07u;
                let leaf_off = meta_b & 0x1Fu;
                let base_s = node.tri_base_idx + leaf_off;
                for (var k: u32 = 0u; k < leaf_cnt; k = k + 1u) {
                    let si = base_s + k;
                    if (si >= splat_cnt) { continue; }
                    let h = intersect_relight_splat(ro, rd, relight_splats[si], si);
                    if (h.t > t_min && h.t < t_max && h.alpha > 0.002) {
                        if (hit_count < 8u) {
                            hits[hit_count] = h;
                            hit_count = hit_count + 1u;
                        } else {
                            var worst = 0u;
                            for (var j: u32 = 1u; j < 8u; j = j + 1u) {
                                if (hits[j].t > hits[worst].t) { worst = j; }
                            }
                            if (h.t < hits[worst].t) { hits[worst] = h; }
                        }
                    }
                }
            }
        }
    }
    if (hit_count == 0u) { return SplatLayerComposite(vec3<f32>(0.0), 1.0); }
    for (var i: u32 = 0u; i < hit_count; i = i + 1u) {
        for (var j: u32 = i + 1u; j < hit_count; j = j + 1u) {
            if (hits[j].t < hits[i].t) {
                let tmp = hits[i];
                hits[i] = hits[j];
                hits[j] = tmp;
            }
        }
    }
    var accum = vec3<f32>(0.0);
    var trans = 1.0;
    for (var i: u32 = 0u; i < hit_count; i = i + 1u) {
        let h = hits[i];
        let hp = ro + rd * h.t;
        let rad = shade_relight_splat_rad(relight_splats[h.splat_idx], hp, h.world_n, -rd, su.counts.x, su.ambient_gi.rgb);
        accum = accum + trans * h.alpha * rad;
        trans = trans * (1.0 - h.alpha);
        if (trans < 1e-3) { break; }
    }
    return SplatLayerComposite(accum, trans);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = su.dims.z;
    let th = su.dims.w;
    if (gid.x >= tw || gid.y >= th || su.counts.y == 0u) { return; }
    let tidx = gid.y * tw + gid.x;
    let surf = rh_unpack_surface(trace_surf[tidx]);

    let ndc_x = 2.0 * ((f32(gid.x) + 0.5) / f32(max(tw, 1u))) - 1.0;
    let ndc_y = 1.0 - 2.0 * ((f32(gid.y) + 0.5) / f32(max(th, 1u)));
    let rd_cam = normalize(
        su.cam_fwd_fov.xyz
        + su.cam_right_aspect.xyz * (ndc_x * su.cam_right_aspect.w * su.cam_fwd_fov.w)
        + su.cam_up_pad.xyz * (ndc_y * su.cam_fwd_fov.w)
    );
    let ro = su.cam_pos_bias.xyz;

    if (surf.pos_depth.w < 0.0) {
        let comp = trace_splat_primary_composite(ro, rd_cam, 1e-3, 1e4);
        if (comp.transmittance < 0.999) {
            var inp = denoiser_in[tidx];
            inp.diffuse_rgb_refl_dist = vec4<f32>(comp.rgb, 1.0);
            inp.specular_rgb_reactive = vec4<f32>(0.0, 0.0, 0.0, clamp(1.0 - comp.transmittance, 0.0, 1.0));
            denoiser_in[tidx] = inp;
            if (tidx < arrayLength(&denoiser_guide)) {
                var g = denoiser_guide[tidx];
                g.diffuse_factor_fog.w = comp.transmittance;
                denoiser_guide[tidx] = g;
            }
        }
        return;
    }

    let to_surf = surf.pos_depth.xyz - ro;
    let cam_dist = max(length(to_surf), 1e-3);
    let cam_rd = to_surf / cam_dist;
    let comp = trace_splat_primary_composite(ro, cam_rd, 1e-3, max(cam_dist - 0.01, 1e-3));

    // Beer-Lambert shadow transmittance from surface toward active lights
    var t_shadow = 1.0;
    let lc = min(su.counts.x, 8u);
    if (lc > 0u) {
        let n = normalize(surf.normal_roughness.xyz);
        let bias = max(su.cam_pos_bias.w, 1e-3);
        let s_ro = surf.pos_depth.xyz + n * bias;
        var t_acc = 0.0;
        var w_acc = 0.0;
        for (var li: u32 = 0u; li < lc; li = li + 1u) {
            let le = eval_light_sample(lights[li], surf.pos_depth.xyz);
            let ndl = max(dot(n, le.dir), 0.0);
            if (ndl > 0.0 && luma_rgb(le.rad) > 1e-6) {
                let ts = trace_splat_transmittance(s_ro, le.dir, bias, max(le.dist - bias * 2.0, bias));
                let lw = luma_rgb(le.rad) * ndl;
                t_acc = t_acc + ts * lw;
                w_acc = w_acc + lw;
            }
        }
        if (w_acc > 1e-6) {
            t_shadow = t_acc / w_acc;
        }
    }

    var inp = denoiser_in[tidx];
    let diff_scaled = inp.diffuse_rgb_refl_dist.rgb * t_shadow * comp.transmittance + comp.rgb;
    let spec_scaled = inp.specular_rgb_reactive.rgb * t_shadow * comp.transmittance;
    let reactive = max(inp.specular_rgb_reactive.w, clamp(1.0 - comp.transmittance, 0.0, 1.0));
    inp.diffuse_rgb_refl_dist = vec4<f32>(diff_scaled, inp.diffuse_rgb_refl_dist.w);
    inp.specular_rgb_reactive = vec4<f32>(spec_scaled, reactive);
    denoiser_in[tidx] = inp;

    if (tidx < arrayLength(&denoiser_guide) && comp.transmittance < 0.999) {
        var g = denoiser_guide[tidx];
        g.diffuse_factor_fog.w = min(g.diffuse_factor_fog.w, comp.transmittance);
        denoiser_guide[tidx] = g;
    }
}
"#;

const WGSL_PIPE_RELIGHT_SPLAT_BOUNCE: &str = r#"
@group(0) @binding(0) var<uniform> su: RelightSplatPassUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(2) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(3) var<storage, read> relight_splats: array<RelightableCausalSplat48>;
@group(0) @binding(4) var<storage, read> relight_splat_bvh_nodes: array<Cwbvh8NodeGpu>;
@group(0) @binding(5) var<storage, read> bounce_hits: array<RayHitResult>;
@group(0) @binding(6) var<storage, read_write> bounce_gi: array<vec4<f32>>;

struct BounceSplatComposite {
    rgb: vec3<f32>,
    transmittance: f32,
};

fn trace_splat_bounce_composite(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> BounceSplatComposite {
    let splat_cnt = su.counts.y;
    let node_cnt = su.counts.z;
    if (splat_cnt == 0u || node_cnt == 0u) { return BounceSplatComposite(vec3<f32>(0.0), 1.0); }
    var best_t = t_max;
    var best = SplatRayHit(-1.0, 0.0, 0u, vec3<f32>(0.0, 1.0, 0.0));
    let inv_rd = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    var stack: array<u32, 32>;
    var sp: u32 = 1u;
    stack[0] = 0u;
    while (sp > 0u) {
        sp = sp - 1u;
        let node_idx = stack[sp];
        if (node_idx >= node_cnt) { continue; }
        let node = relight_splat_bvh_nodes[node_idx];
        let p = vec3<f32>(node.p_x, node.p_y, node.p_z);
        let step = vec3<f32>(
            bitcast<f32>((node.e_imask & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 8u) & 0xFFu) << 23u),
            bitcast<f32>(((node.e_imask >> 16u) & 0xFFu) << 23u),
        );
        let imask = (node.e_imask >> 24u) & 0xFFu;
        for (var s: u32 = 0u; s < 8u; s = s + 1u) {
            let meta_b = extract_byte8(node.meta_0, node.meta_1, s);
            if (meta_b == 0u) { continue; }
            let qlo = vec3<f32>(
                f32(extract_byte8(node.qlo_x0, node.qlo_x1, s)),
                f32(extract_byte8(node.qlo_y0, node.qlo_y1, s)),
                f32(extract_byte8(node.qlo_z0, node.qlo_z1, s)),
            );
            let qhi = vec3<f32>(
                f32(extract_byte8(node.qhi_x0, node.qhi_x1, s)),
                f32(extract_byte8(node.qhi_y0, node.qhi_y1, s)),
                f32(extract_byte8(node.qhi_z0, node.qhi_z1, s)),
            );
            let hit_box = intersect_aabb_ray(ro, inv_rd, p + qlo * step, p + qhi * step, t_min, best_t);
            if (hit_box.y < hit_box.x) { continue; }
            if ((imask & (1u << s)) != 0u) {
                let inner_slot = meta_b & 0x1Fu;
                if (sp < 32u) {
                    stack[sp] = node.child_base_idx + inner_slot;
                    sp = sp + 1u;
                }
            } else {
                let leaf_cnt = (meta_b >> 5u) & 0x07u;
                let leaf_off = meta_b & 0x1Fu;
                let base_s = node.tri_base_idx + leaf_off;
                for (var k: u32 = 0u; k < leaf_cnt; k = k + 1u) {
                    let si = base_s + k;
                    if (si >= splat_cnt) { continue; }
                    let h = intersect_relight_splat(ro, rd, relight_splats[si], si);
                    if (h.t > t_min && h.t < best_t && h.alpha >= 0.05) {
                        best_t = h.t;
                        best = h;
                    }
                }
            }
        }
    }
    if (best.t < 0.0) { return BounceSplatComposite(vec3<f32>(0.0), 1.0); }
    let hp = ro + rd * best.t;
    let rad = shade_relight_splat_rad(relight_splats[best.splat_idx], hp, best.world_n, -rd, su.counts.x, su.ambient_gi.rgb);
    return BounceSplatComposite(rad * best.alpha, 1.0 - best.alpha);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = su.dims.z;
    let th = su.dims.w;
    if (gid.x >= tw || gid.y >= th || su.counts.y == 0u) { return; }
    let tidx = gid.y * tw + gid.x;
    let surf = rh_unpack_surface(trace_surf[tidx]);
    if (surf.pos_depth.w < 0.0) { return; }

    let bh = bounce_hits[tidx];
    let n = normalize(surf.normal_roughness.xyz);
    let bias = max(su.cam_pos_bias.w, 1e-3);
    let ro = surf.pos_depth.xyz + n * bias;

    let bounce_dir = select(
        normalize(bh.pos_t.xyz - surf.pos_depth.xyz),
        normalize(bh.pos_t.xyz),
        bh.pos_t.w < 0.0,
    );
    let bounce_tmax = select(bh.pos_t.w, 1e4, bh.pos_t.w < 0.0);
    let b_comp = trace_splat_bounce_composite(ro, bounce_dir, bias, bounce_tmax);

    var gi = bounce_gi[tidx];
    var out_rgb = gi.rgb * b_comp.transmittance + b_comp.rgb;

    // Also evaluate glossy specular reflection ray against RelightableCausalSplat48 BVH8
    let rough = clamp(surf.normal_roughness.w, 0.04, 1.0);
    if (rough < 0.45) {
        let v = normalize(su.cam_pos_bias.xyz - surf.pos_depth.xyz);
        let refl_d = normalize(reflect(-v, n));
        let r_comp = trace_splat_bounce_composite(ro, refl_d, bias, 1e4);
        if (r_comp.transmittance < 0.999) {
            let gloss_w = (1.0 - rough / 0.45);
            out_rgb = out_rgb + r_comp.rgb * gloss_w;
        }
    }

    bounce_gi[tidx] = vec4<f32>(out_rgb, gi.w);
}
"#;

// ============================================================================
// Pipeline & BindGroup Layout Cache
// ============================================================================

#[derive(Debug)]
struct RayPipelineGpuLayouts {
    prep_cwbvh8_bgl: wgpu::BindGroupLayout,
    prep_rq_bgl: wgpu::BindGroupLayout,
    guide_bgl: wgpu::BindGroupLayout,
    m1_cwbvh8_bgl: wgpu::BindGroupLayout,
    m1_rq_bgl: wgpu::BindGroupLayout,
    light_leaves_bgl: wgpu::BindGroupLayout,
    light_levels_bgl: wgpu::BindGroupLayout,
    m2_init_bgl: wgpu::BindGroupLayout,
    m2_vis_cwbvh8_bgl: wgpu::BindGroupLayout,
    m2_vis_rq_bgl: wgpu::BindGroupLayout,
    m2_spatial_bgl: wgpu::BindGroupLayout,
    seed_hdr_bgl: wgpu::BindGroupLayout,
    m3_bounce_cwbvh8_bgl: wgpu::BindGroupLayout,
    m3_bounce_rq_bgl: wgpu::BindGroupLayout,
    m3_shade_cwbvh8_bgl: wgpu::BindGroupLayout,
    m3_shade_rq_bgl: wgpu::BindGroupLayout,
    nrc_prep_bgl: wgpu::BindGroupLayout,
    nrc_train_bgl: wgpu::BindGroupLayout,
    nrc_infer_bgl: wgpu::BindGroupLayout,
    combine_gi_bgl: wgpu::BindGroupLayout,
    denoiser_temp_bgl: wgpu::BindGroupLayout,
    denoiser_unet_bgl: wgpu::BindGroupLayout,
    resolve_hdr_bgl: wgpu::BindGroupLayout,
    copy_vec4_bgl: wgpu::BindGroupLayout,
    pack_prev_surf_bgl: wgpu::BindGroupLayout,
    blit_final_bgl: wgpu::BindGroupLayout,
    relight_splat_direct_bgl: wgpu::BindGroupLayout,
    relight_splat_bounce_bgl: wgpu::BindGroupLayout,
}

#[derive(Debug)]
struct RayPipelineGpuShaders {
    layouts: RayPipelineGpuLayouts,
    prep_cwbvh8: wgpu::ComputePipeline,
    prep_rq: Option<wgpu::ComputePipeline>,
    build_guide: wgpu::ComputePipeline,
    m1_cwbvh8: wgpu::ComputePipeline,
    m1_rq: Option<wgpu::ComputePipeline>,
    light_leaves: wgpu::ComputePipeline,
    light_levels: wgpu::ComputePipeline,
    m2_init: wgpu::ComputePipeline,
    m2_init_packed: wgpu::ComputePipeline,
    pack_prev_surf: wgpu::ComputePipeline,
    m2_vis_cwbvh8: wgpu::ComputePipeline,
    m2_vis_rq: Option<wgpu::ComputePipeline>,
    m2_spatial: wgpu::ComputePipeline,
    seed_hdr: wgpu::ComputePipeline,
    m3_bounce_cwbvh8: wgpu::ComputePipeline,
    m3_bounce_rq: Option<wgpu::ComputePipeline>,
    m3_shade_cwbvh8: wgpu::ComputePipeline,
    m3_shade_rq: Option<wgpu::ComputePipeline>,
    nrc_prep: wgpu::ComputePipeline,
    nrc_train_grad: wgpu::ComputePipeline,
    nrc_train_hash: wgpu::ComputePipeline,
    nrc_train_sgd: wgpu::ComputePipeline,
    nrc_infer: wgpu::ComputePipeline,
    copy_vec4: wgpu::ComputePipeline,
    /// The arrayed (original) inference shader, kept for A/B checks.
    nrc_infer_arrayed: wgpu::ComputePipeline,
    /// Unrolled with `vec4` weights (A/B candidate).
    nrc_infer_vec4: wgpu::ComputePipeline,
    combine_gi: wgpu::ComputePipeline,
    denoiser_temp: wgpu::ComputePipeline,
    denoiser_unet: wgpu::ComputePipeline,
    denoiser_unet_unrolled: wgpu::ComputePipeline,
    resolve_hdr: wgpu::ComputePipeline,
    blit_final: wgpu::ComputePipeline,
    relight_splat_direct: wgpu::ComputePipeline,
    relight_splat_bounce: wgpu::ComputePipeline,
}

impl RayPipelineGpuShaders {
    fn compile(device: &wgpu::Device, ray_query_supported: bool) -> Self {
        use ComputeBinding as CB;
        let cs = wgpu::ShaderStages::COMPUTE;
        let as_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: cs,
            ty: wgpu::BindingType::AccelerationStructure {
                vertex_return: false,
            },
            count: None,
        };
        let bgl_custom = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let make_pipe = |label: &str, bgl: &wgpu::BindGroupLayout, src: &str| {
            let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &sm,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let prep_cwbvh8_bgl = create_compute_bgl(
            device,
            "rh_prep_cwbvh8_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
                CB::StorageRw,
                CB::StorageRo,
            ],
        );
        let prep_rq_bgl = bgl_custom(
            "rh_prep_rq_bgl",
            &[
                bgl_buffer(0, cs, wgpu::BufferBindingType::Uniform),
                bgl_buffer(1, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                as_entry(2),
                bgl_buffer(3, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(4, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(5, cs, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buffer(6, cs, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buffer(7, cs, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        );
        let guide_bgl = create_compute_bgl(
            device,
            "rh_guide_bgl",
            &[CB::Uniform, CB::StorageRo, CB::StorageRw],
        );
        let m1_cwbvh8_bgl = create_compute_bgl(
            device,
            "rh_m1_cwbvh8_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
            ],
        );
        let m1_rq_bgl = bgl_custom(
            "rh_m1_rq_bgl",
            &[
                bgl_buffer(0, cs, wgpu::BufferBindingType::Uniform),
                as_entry(1),
                bgl_buffer(2, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(3, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(4, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(5, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(6, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(7, cs, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        );
        let light_leaves_bgl = create_compute_bgl(
            device,
            "rh_light_leaves_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
            ],
        );
        let light_levels_bgl = bgl_custom(
            "rh_light_levels_bgl",
            &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: cs,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
                bgl_buffer(1, cs, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        );
        let m2_init_bgl = create_compute_bgl(
            device,
            "rh_m2_init_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
            ],
        );
        let m2_vis_cwbvh8_bgl = create_compute_bgl(
            device,
            "rh_m2_vis_cwbvh8_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
                CB::StorageRo,
            ],
        );
        let m2_vis_rq_bgl = bgl_custom(
            "rh_m2_vis_rq_bgl",
            &[
                bgl_buffer(0, cs, wgpu::BufferBindingType::Uniform),
                as_entry(1),
                bgl_buffer(2, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(3, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(4, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(5, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(6, cs, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buffer(7, cs, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        );
        let m2_spatial_bgl = create_compute_bgl(
            device,
            "rh_m2_spatial_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
            ],
        );
        let seed_hdr_bgl = create_compute_bgl(
            device,
            "rh_seed_hdr_bgl",
            &[CB::Uniform, CB::StorageRo, CB::StorageRo, CB::StorageRw],
        );
        let m3_bounce_cwbvh8_bgl = create_compute_bgl(
            device,
            "rh_m3_bounce_cwbvh8_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
            ],
        );
        let m3_bounce_rq_bgl = bgl_custom(
            "rh_m3_bounce_rq_bgl",
            &[
                bgl_buffer(0, cs, wgpu::BufferBindingType::Uniform),
                as_entry(1),
                bgl_buffer(2, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(3, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(4, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(5, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(6, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(7, cs, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        );
        let m3_shade_cwbvh8_bgl = create_compute_bgl(
            device,
            "rh_m3_shade_cwbvh8_bgl",
            &[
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
        let m3_shade_rq_bgl = bgl_custom(
            "rh_m3_shade_rq_bgl",
            &[
                bgl_buffer(0, cs, wgpu::BufferBindingType::Uniform),
                as_entry(1),
                bgl_buffer(2, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(3, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(4, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(5, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(6, cs, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buffer(7, cs, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        );
        let copy_vec4_bgl =
            create_compute_bgl(device, "rh_copy_vec4_bgl", &[CB::StorageRo, CB::StorageRw]);
        let pack_prev_surf_bgl = create_compute_bgl(
            device,
            "rh_pack_prev_surf_bgl",
            &[CB::Uniform, CB::StorageRo, CB::StorageRw],
        );
        let nrc_prep_bgl = create_compute_bgl(
            device,
            "rh_nrc_prep_bgl",
            &[CB::Uniform, CB::StorageRo, CB::StorageRw],
        );
        let nrc_train_bgl = create_compute_bgl(
            device,
            "rh_nrc_train_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRw,
                CB::StorageRw,
                CB::StorageRw,
                CB::StorageRw,
            ],
        );
        let nrc_infer_bgl = create_compute_bgl(
            device,
            "rh_nrc_infer_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
            ],
        );
        let combine_gi_bgl = create_compute_bgl(
            device,
            "rh_combine_gi_bgl",
            &[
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
        let denoiser_temp_bgl = create_compute_bgl(
            device,
            "rh_denoiser_temp_bgl",
            &[
                CB::Uniform,
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
                CB::StorageRo,
                CB::StorageRw,
                CB::StorageRw,
            ],
        );
        let denoiser_unet_bgl = create_compute_bgl(
            device,
            "rh_denoiser_unet_bgl",
            &[
                CB::Uniform,
                CB::Uniform,
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
            ],
        );
        let resolve_hdr_bgl = create_compute_bgl(
            device,
            "rh_resolve_hdr_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
            ],
        );
        let blit_final_bgl = bgl_custom(
            "rh_blit_final_bgl",
            &[
                bgl_buffer(0, cs, wgpu::BufferBindingType::Uniform),
                bgl_buffer(1, cs, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buffer(2, cs, wgpu::BufferBindingType::Storage { read_only: false }),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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
        let relight_splat_direct_bgl = create_compute_bgl(
            device,
            "rh_relight_splat_direct_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
                CB::StorageRw,
            ],
        );
        let relight_splat_bounce_bgl = create_compute_bgl(
            device,
            "rh_relight_splat_bounce_bgl",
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

        let common = pipe_common_wgsl();
        let prep_cwbvh8 = make_pipe(
            "rh_prep_cwbvh8",
            &prep_cwbvh8_bgl,
            &format!(
                "{common}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_PREP_CWBVH8}\n{WGSL_PIPE_CWBVH8_TRACE_FN}\n{WGSL_PIPE_CWBVH8_PREP_HELPER}\n{WGSL_PIPE_PREP_BODY}"
            ),
        );
        let build_guide = make_pipe(
            "rh_build_guide",
            &guide_bgl,
            &format!("{common}\n{WGSL_PIPE_BUILD_GUIDE}"),
        );
        let m1_cwbvh8 = make_pipe(
            "rh_m1_cwbvh8",
            &m1_cwbvh8_bgl,
            &format!(
                "{common}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_M1_DIRECT_CWBVH8}\n{WGSL_PIPE_CWBVH8_TRACE_FN}\n{WGSL_PIPE_CWBVH8_SHADOW_HELPER}\n{WGSL_PIPE_SUN_BAKED_VIS}\n{WGSL_PIPE_M1_DIRECT_BODY}"
            ),
        );
        let light_leaves = make_pipe(
            "rh_light_leaves",
            &light_leaves_bgl,
            WGSL_LIGHT_TREE_LEAVES_COMPUTE,
        );
        let light_levels = make_pipe(
            "rh_light_levels",
            &light_levels_bgl,
            WGSL_LIGHT_TREE_LEVELS_COMPUTE,
        );
        let m2_init = make_pipe(
            "rh_m2_init",
            &m2_init_bgl,
            &format!("{common}\n{WGSL_PIPE_M2_SAMPLE_TEMPORAL}"),
        );
        let m2_init_packed = make_pipe(
            "rh_m2_init_packed",
            &m2_init_bgl,
            &format!("{common}\n{}", m2_sample_temporal_packed_wgsl()),
        );
        let pack_prev_surf = make_pipe(
            "rh_pack_prev_surf",
            &pack_prev_surf_bgl,
            &format!("{common}\n{WGSL_PIPE_PACK_PREV_SURF}"),
        );
        let m2_vis_cwbvh8 = make_pipe(
            "rh_m2_vis_cwbvh8",
            &m2_vis_cwbvh8_bgl,
            &format!(
                "{common}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_M2_VIS_CWBVH8}\n{WGSL_PIPE_CWBVH8_TRACE_FN}\n{WGSL_PIPE_CWBVH8_SHADOW_HELPER}\n{WGSL_PIPE_SUN_BAKED_VIS}\n{WGSL_PIPE_M2_VIS_BODY}"
            ),
        );
        let m2_spatial = make_pipe(
            "rh_m2_spatial",
            &m2_spatial_bgl,
            &format!("{common}\n{WGSL_PIPE_M2_SPATIAL_SHADE}"),
        );
        let seed_hdr = make_pipe(
            "rh_seed_hdr",
            &seed_hdr_bgl,
            &format!("{common}\n{WGSL_PIPE_SEED_DENOISER_HDR}"),
        );
        let m3_bounce_cwbvh8 = make_pipe(
            "rh_m3_bounce_cwbvh8",
            &m3_bounce_cwbvh8_bgl,
            &format!(
                "{common}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_M3_BOUNCE_CWBVH8}\n{WGSL_PIPE_CWBVH8_TRACE_FN}\n{WGSL_PIPE_CWBVH8_BOUNCE_HELPER}\n{WGSL_PIPE_M3_BOUNCE_BODY}"
            ),
        );
        let m3_shade_cwbvh8 = make_pipe(
            "rh_m3_shade_cwbvh8",
            &m3_shade_cwbvh8_bgl,
            &format!(
                "{common}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_M3_SHADE_CWBVH8}\n{WGSL_PIPE_CWBVH8_TRACE_FN}\n{WGSL_PIPE_CWBVH8_SHADOW_HELPER}\n{WGSL_PIPE_M3_SHADE_BODY}"
            ),
        );
        let nrc_prep = make_pipe(
            "rh_nrc_prep",
            &nrc_prep_bgl,
            &format!("{common}\n{WGSL_PIPE_PREP_NRC_QUERIES}"),
        );
        let nrc_train_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rh_nrc_train_parallel"),
            source: wgpu::ShaderSource::Wgsl(WGSL_HAAR_NRC_TRAIN_PARALLEL_COMPUTE.into()),
        });
        let nrc_train_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rh_nrc_train_parallel_pl"),
            bind_group_layouts: &[Some(&nrc_train_bgl)],
            immediate_size: 0,
        });
        let make_nrc_train = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&nrc_train_pl),
                module: &nrc_train_mod,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let nrc_train_grad = make_nrc_train("rh_nrc_train_grad", "cs_grad_accum");
        let nrc_train_hash = make_nrc_train("rh_nrc_train_hash", "cs_hash_update");
        let nrc_train_sgd = make_nrc_train("rh_nrc_train_sgd", "cs_sgd_pack");
        let nrc_infer = make_pipe(
            "rh_nrc_infer",
            &nrc_infer_bgl,
            &super::haar_nrc::haar_nrc_infer_wgsl_unrolled(),
        );
        let copy_vec4 = make_pipe("rh_copy_vec4", &copy_vec4_bgl, WGSL_PIPE_COPY_VEC4);
        let nrc_infer_vec4 = make_pipe(
            "rh_nrc_infer_vec4",
            &nrc_infer_bgl,
            &super::haar_nrc::haar_nrc_infer_wgsl_vec4(),
        );
        let nrc_infer_arrayed = make_pipe(
            "rh_nrc_infer_arrayed",
            &nrc_infer_bgl,
            WGSL_HAAR_NRC_INFER_COMPUTE,
        );
        let combine_gi = make_pipe(
            "rh_combine_gi",
            &combine_gi_bgl,
            &format!("{common}\n{WGSL_PIPE_COMBINE_GI}"),
        );
        let denoiser_temp = make_pipe(
            "rh_denoiser_temp",
            &denoiser_temp_bgl,
            &foreplay_denoiser_temporal_packed_wgsl(),
        );
        let denoiser_unet = make_pipe(
            "rh_denoiser_unet",
            &denoiser_unet_bgl,
            &foreplay_denoiser_unet_packed_wgsl(),
        );
        let denoiser_unet_unrolled = make_pipe(
            "rh_denoiser_unet_unrolled",
            &denoiser_unet_bgl,
            &foreplay_denoiser_unet_packed_wgsl_unrolled(),
        );
        let resolve_hdr = make_pipe(
            "rh_resolve_hdr",
            &resolve_hdr_bgl,
            &format!("{common}\n{WGSL_PIPE_RESOLVE_TRACE_HDR}"),
        );
        let blit_final = make_pipe(
            "rh_blit_final",
            &blit_final_bgl,
            &format!("{common}\n{WGSL_PIPE_BLIT_TO_FINAL}"),
        );
        let relight_splat_direct = make_pipe(
            "rh_relight_splat_direct",
            &relight_splat_direct_bgl,
            &format!(
                "{common}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_RELIGHT_SPLAT_LIB}\n{WGSL_PIPE_RELIGHT_SPLAT_DIRECT}"
            ),
        );
        let relight_splat_bounce = make_pipe(
            "rh_relight_splat_bounce",
            &relight_splat_bounce_bgl,
            &format!(
                "{common}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_RELIGHT_SPLAT_LIB}\n{WGSL_PIPE_RELIGHT_SPLAT_BOUNCE}"
            ),
        );

        let (prep_rq, m1_rq, m2_vis_rq, m3_bounce_rq, m3_shade_rq) = if ray_query_supported {
            (
                Some(make_pipe(
                    "rh_prep_rq",
                    &prep_rq_bgl,
                    &format!(
                        "{WGSL_PIPE_RQ_HEADER}{common}\n{WGSL_PIPE_RQ_PREP_HELPER}\n{WGSL_PIPE_PREP_BODY}"
                    ),
                )),
                Some(make_pipe(
                    "rh_m1_rq",
                    &m1_rq_bgl,
                    &format!(
                        "{WGSL_PIPE_RQ_HEADER}{common}\n{WGSL_PIPE_M1_DIRECT_RQ}\n{WGSL_PIPE_RQ_SHADOW_HELPER}\n{WGSL_PIPE_SUN_BAKED_VIS}\n{WGSL_PIPE_M1_DIRECT_BODY}"
                    ),
                )),
                Some(make_pipe(
                    "rh_m2_vis_rq",
                    &m2_vis_rq_bgl,
                    &format!(
                        "{WGSL_PIPE_RQ_HEADER}{common}\n{WGSL_PIPE_M2_VIS_RQ}\n{WGSL_PIPE_RQ_SHADOW_HELPER}\n{WGSL_PIPE_SUN_BAKED_VIS}\n{WGSL_PIPE_M2_VIS_BODY}"
                    ),
                )),
                Some(make_pipe(
                    "rh_m3_bounce_rq",
                    &m3_bounce_rq_bgl,
                    &format!(
                        "{WGSL_PIPE_RQ_HEADER}{common}\n{WGSL_PIPE_M3_BOUNCE_RQ}\n{WGSL_PIPE_RQ_BOUNCE_HELPER}\n{WGSL_PIPE_M3_BOUNCE_BODY}"
                    ),
                )),
                Some(make_pipe(
                    "rh_m3_shade_rq",
                    &m3_shade_rq_bgl,
                    &format!(
                        "{WGSL_PIPE_RQ_HEADER}{common}\n{WGSL_PIPE_M3_SHADE_RQ}\n{WGSL_PIPE_RQ_SHADOW_HELPER}\n{WGSL_PIPE_M3_SHADE_BODY}"
                    ),
                )),
            )
        } else {
            (None, None, None, None, None)
        };

        Self {
            layouts: RayPipelineGpuLayouts {
                prep_cwbvh8_bgl,
                prep_rq_bgl,
                guide_bgl,
                m1_cwbvh8_bgl,
                m1_rq_bgl,
                light_leaves_bgl,
                light_levels_bgl,
                m2_init_bgl,
                m2_vis_cwbvh8_bgl,
                m2_vis_rq_bgl,
                m2_spatial_bgl,
                seed_hdr_bgl,
                m3_bounce_cwbvh8_bgl,
                m3_bounce_rq_bgl,
                m3_shade_cwbvh8_bgl,
                m3_shade_rq_bgl,
                nrc_prep_bgl,
                nrc_train_bgl,
                nrc_infer_bgl,
                combine_gi_bgl,
                denoiser_temp_bgl,
                denoiser_unet_bgl,
                resolve_hdr_bgl,
                copy_vec4_bgl,
                pack_prev_surf_bgl,
                blit_final_bgl,
                relight_splat_direct_bgl,
                relight_splat_bounce_bgl,
            },
            prep_cwbvh8,
            prep_rq,
            build_guide,
            m1_cwbvh8,
            m1_rq,
            light_leaves,
            light_levels,
            m2_init,
            m2_init_packed,
            pack_prev_surf,
            m2_vis_cwbvh8,
            m2_vis_rq,
            m2_spatial,
            seed_hdr,
            m3_bounce_cwbvh8,
            m3_bounce_rq,
            m3_shade_cwbvh8,
            m3_shade_rq,
            nrc_prep,
            nrc_train_grad,
            nrc_train_hash,
            nrc_train_sgd,
            nrc_infer,
            copy_vec4,
            nrc_infer_arrayed,
            nrc_infer_vec4,
            combine_gi,
            denoiser_temp,
            denoiser_unet,
            denoiser_unet_unrolled,
            resolve_hdr,
            blit_final,
            relight_splat_direct,
            relight_splat_bounce,
        }
    }
}

struct RqBlasEntry {
    blas: wgpu::Blas,
    _vbuf: wgpu::Buffer,
    tri_count: u32,
    has_cutout_omm: bool,
}

impl std::fmt::Debug for RqBlasEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RqBlasEntry")
            .field("tri_count", &self.tri_count)
            .field("has_cutout_omm", &self.has_cutout_omm)
            .finish()
    }
}

// ============================================================================
// Persistent RayPipeline Owned by UnifiedGpuCache
// ============================================================================

/// Persistent GPU-resident Rays House M1–M3 pipeline owned by `UnifiedSceneRenderer`.
/// Haar-NRC inference shader variants (same network; speed and rounding differ).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NrcInferShader {
    /// The original shader: per-thread arrays indexed in loops.
    Arrayed,
    /// Every value named (no arrays), same summation order as `Arrayed`.
    #[default]
    Unrolled,
    /// Unrolled, with `vec4` weights and `dot` per four inputs.
    UnrolledVec4,
}

/// Previous-frame surface kept for M2 temporal reuse: linear depth, octahedral `snorm16x2`
/// normal and instance id, 16 bytes instead of a 64-byte [`RaysHouseSurface`] copy.
/// From Gemini's Rays House wave 7 work.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct PackedPrevSurface16 {
    pub depth: f32,
    pub normal_oct: u32,
    pub instance_id: f32,
    pub pad: u32,
}

const _: () = assert!(std::mem::size_of::<PackedPrevSurface16>() == 16);

/// Shader variants that compute the same thing (speed and float rounding differ).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RayShaderChoice {
    pub nrc_infer: NrcInferShader,
    /// ForeplayDenoiser U-Net with its 3x3 tap loops written out.
    pub denoiser_unet_unrolled: bool,
    /// Keep the previous frame's surfaces as 32 B [`PackedRaysHouseSurface`] records instead
    /// of the 16 B [`PackedPrevSurface16`] (default: 16 B packed).
    pub full_prev_surface: bool,
    /// Make the unified renderer pack every full-resolution pixel into [`RaysHouseSurface`]
    /// records and combine the whole pre-rays HDR frame, instead of only the pixels the
    /// trace resolution reads (default: only those).
    pub full_surface_pack: bool,
    /// Run the unified renderer's own direct, probe and lightmap lighting even when Rays House
    /// relights every surface (ReSTIR DI or RT shadows on). Rays House then reads that lighting
    /// only at sky pixels, where it is the clear colour (default: skip it).
    pub raster_lighting: bool,
}

/// Trace resolution for a `w` x `h` frame: ForeplaySR scales it by `trace_resolution_scale`.
#[must_use]
pub fn trace_dims(cfg: &crate::unified_pipeline::UnifiedRayConfig, w: u32, h: u32) -> (u32, u32) {
    let scale = if cfg.enable_foreplay_sr {
        cfg.trace_resolution_scale.clamp(0.25, 1.0)
    } else {
        1.0
    };
    (
        ((w.max(1) as f32) * scale).round().max(1.0) as u32,
        ((h.max(1) as f32) * scale).round().max(1.0) as u32,
    )
}

const SUN_NRC_PIPE_MAX_SAMPLES_PER_FRAME: u32 = 256;

fn sun_nrc_query_grid(tw: u32, th: u32, max_queries: usize) -> (u32, u32) {
    let tw = tw.max(1);
    let th = th.max(1);
    let max_q = (max_queries.max(1) as u64).min(u32::MAX as u64);
    if (tw as u64) * (th as u64) <= max_q {
        return (tw, th);
    }
    let scale = (max_q as f64 / ((tw as f64) * (th as f64))).sqrt();
    let mut qw = ((tw as f64) * scale).floor().max(1.0) as u32;
    let mut qh = ((th as f64) * scale).floor().max(1.0) as u32;
    qw = qw.min(tw).min(max_q as u32);
    qh = qh.min(th).min((max_q as u32 / qw).max(1));
    while (qw as u64) * (qh as u64) > max_q {
        if qw >= qh && qw > 1 {
            qw -= 1;
        } else if qh > 1 {
            qh -= 1;
        } else {
            break;
        }
    }
    (qw.max(1), qh.max(1))
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct SunNrcPrepUniforms {
    /// `[trace_w, trace_h, sample_count, query_count]`
    dims_counts: [u32; 4],
    /// `[sun_dir.xyz, blend_weight]`
    sun_dir_blend: [f32; 4],
    /// `[cam_pos.xyz, 0.0]`
    cam_pos_pad: [f32; 4],
    /// `[sample_stride, query_w, query_h, frame_index]`
    strides_frame: [u32; 4],
}

const WGSL_PIPE_SUN_NRC_PREP: &str = r#"
struct SunNrcPrepUniforms {
    dims_counts: vec4<u32>,
    sun_dir_blend: vec4<f32>,
    cam_pos_pad: vec4<f32>,
    strides_frame: vec4<u32>,
};

struct SunNrcSample {
    pos_weight: vec4<f32>,
    normal_roughness: vec4<f32>,
    view_sun_vis: vec4<f32>,
    target_sky_vis: vec4<f32>,
    sun_dir: vec4<f32>,
};

struct SunNrcQuery {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    view_sun_vis: vec4<f32>,
    sky_vis_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SunNrcPrepUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(2) var<storage, read> bounce_gi: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_samples: array<SunNrcSample>;
@group(0) @binding(4) var<storage, read_write> out_queries: array<SunNrcQuery>;

fn sn_norm_or(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(fallback, v * inverseSqrt(l2), (l2 > 1e-12) && (l2 < 1e30));
}

fn sn_finite_nonneg(c: vec3<f32>) -> bool {
    return (c.x >= 0.0) && (c.x < 1e30)
        && (c.y >= 0.0) && (c.y < 1e30)
        && (c.z >= 0.0) && (c.z < 1e30);
}

fn sn_query_to_trace_px(qx: u32, qy: u32, qw: u32, qh: u32, tw: u32, th: u32) -> u32 {
    if (qw == tw && qh == th) {
        return qy * tw + qx;
    }
    let fx = ((f32(qx) + 0.5) / f32(qw)) * f32(tw) - 0.5;
    let fy = ((f32(qy) + 0.5) / f32(qh)) * f32(th) - 0.5;
    let px = u32(clamp(round(fx), 0.0, f32(tw - 1u)));
    let py = u32(clamp(round(fy), 0.0, f32(th - 1u)));
    return py * tw + px;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let tw = max(u.dims_counts.x, 1u);
    let th = max(u.dims_counts.y, 1u);
    let trace_pixels = tw * th;
    let sd = sn_norm_or(u.sun_dir_blend.xyz, vec3<f32>(0.0, 1.0, 0.0));

    if (idx < u.dims_counts.z) {
        let stride = max(u.strides_frame.x, 1u);
        let p_idx = (idx * stride + u.strides_frame.w * 17u) % trace_pixels;
        let surf = rh_unpack_surface(trace_surf[p_idx]);
        let bgi = bounce_gi[p_idx];
        let finite_bgi = sn_finite_nonneg(bgi.rgb);
        if (surf.pos_depth.w >= 0.0 && surf.pos_depth.w < 1e30 && bgi.w > 0.0 && bgi.w < 1e30 && finite_bgi) {
            let pos = surf.pos_depth.xyz;
            let n = sn_norm_or(surf.normal_roughness.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let v = sn_norm_or(u.cam_pos_pad.xyz - pos, vec3<f32>(0.0, 0.0, 1.0));
            let rough = clamp(surf.normal_roughness.w, 0.02, 1.0);
            let sun_vis = clamp(dot(n, sd), 0.0, 1.0);
            let sky_vis = clamp(0.5 + 0.5 * n.y, 0.0, 1.0);
            let tgt = clamp(bgi.rgb, vec3<f32>(0.0), vec3<f32>(32.0));
            out_samples[idx] = SunNrcSample(
                vec4<f32>(pos, 1.0),
                vec4<f32>(n, rough),
                vec4<f32>(v, sun_vis),
                vec4<f32>(tgt, sky_vis),
                vec4<f32>(sd, 0.0),
            );
        } else {
            out_samples[idx] = SunNrcSample(
                vec4<f32>(0.0),
                vec4<f32>(0.0, 1.0, 0.0, 1.0),
                vec4<f32>(0.0, 0.0, 1.0, 0.0),
                vec4<f32>(0.0),
                vec4<f32>(sd, 0.0),
            );
        }
    }

    if (idx < u.dims_counts.w) {
        let qw = max(u.strides_frame.y, 1u);
        let qh = max(u.strides_frame.z, 1u);
        let qx = idx % qw;
        let qy = idx / qw;
        let q_pidx = sn_query_to_trace_px(qx, qy, qw, qh, tw, th);
        let surf = rh_unpack_surface(trace_surf[q_pidx]);
        let pos = surf.pos_depth.xyz;
        let n = sn_norm_or(surf.normal_roughness.xyz, vec3<f32>(0.0, 1.0, 0.0));
        let v = sn_norm_or(u.cam_pos_pad.xyz - pos, vec3<f32>(0.0, 0.0, 1.0));
        let rough = clamp(surf.normal_roughness.w, 0.02, 1.0);
        let sun_vis = clamp(dot(n, sd), 0.0, 1.0);
        let sky_vis = clamp(0.5 + 0.5 * n.y, 0.0, 1.0);
        out_queries[idx] = SunNrcQuery(
            surf.pos_depth,
            vec4<f32>(n, rough),
            vec4<f32>(v, sun_vis),
            vec4<f32>(sky_vis, 0.0, 0.0, 0.0),
        );
    }
}
"#;

const WGSL_PIPE_SUN_NRC_BLEND: &str = r#"
struct SunNrcPrepUniforms {
    dims_counts: vec4<u32>,
    sun_dir_blend: vec4<f32>,
    cam_pos_pad: vec4<f32>,
    strides_frame: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: SunNrcPrepUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<PackedRaysHouseSurface>;
@group(0) @binding(2) var<storage, read> sun_nrc_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> bounce_gi: array<vec4<f32>>;

fn sn_norm_or(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(fallback, v * inverseSqrt(l2), (l2 > 1e-12) && (l2 < 1e30));
}

fn sn_finite_nonneg(c: vec3<f32>) -> bool {
    return (c.x >= 0.0) && (c.x < 1e30)
        && (c.y >= 0.0) && (c.y < 1e30)
        && (c.z >= 0.0) && (c.z < 1e30);
}

fn sn_query_to_trace_px(qx: u32, qy: u32, qw: u32, qh: u32, tw: u32, th: u32) -> u32 {
    if (qw == tw && qh == th) {
        return qy * tw + qx;
    }
    let fx = ((f32(qx) + 0.5) / f32(qw)) * f32(tw) - 0.5;
    let fy = ((f32(qy) + 0.5) / f32(qh)) * f32(th) - 0.5;
    let px = u32(clamp(round(fx), 0.0, f32(tw - 1u)));
    let py = u32(clamp(round(fy), 0.0, f32(th - 1u)));
    return py * tw + px;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = max(u.dims_counts.x, 1u);
    let th = max(u.dims_counts.y, 1u);
    let tx = gid.x;
    let ty = gid.y;
    if (tx >= tw || ty >= th) { return; }

    let tidx = ty * tw + tx;
    let surf = rh_unpack_surface(trace_surf[tidx]);
    let bgi = bounce_gi[tidx];
    if (surf.pos_depth.w < 0.0 || surf.pos_depth.w >= 1e30 || bgi.w <= 0.0 || bgi.w >= 1e30) {
        return;
    }

    let qw = max(u.strides_frame.y, 1u);
    let qh = max(u.strides_frame.z, 1u);
    if (u.dims_counts.w < qw * qh) { return; }

    var p = vec3<f32>(0.0);
    if (qw == tw && qh == th) {
        let pred = sun_nrc_out[tidx];
        if (!sn_finite_nonneg(pred.rgb)) { return; }
        p = clamp(pred.rgb, vec3<f32>(0.0), vec3<f32>(32.0));
    } else {
        let c_depth = surf.pos_depth.w;
        let c_n = sn_norm_or(surf.normal_roughness.xyz, vec3<f32>(0.0, 1.0, 0.0));
        let qfx = clamp(((f32(tx) + 0.5) / f32(tw)) * f32(qw) - 0.5, 0.0, f32(qw - 1u));
        let qfy = clamp(((f32(ty) + 0.5) / f32(th)) * f32(qh) - 0.5, 0.0, f32(qh - 1u));
        let qx0 = u32(floor(qfx));
        let qy0 = u32(floor(qfy));
        let qx1 = min(qx0 + 1u, qw - 1u);
        let qy1 = min(qy0 + 1u, qh - 1u);
        let fx = qfx - f32(qx0);
        let fy = qfy - f32(qy0);

        let qxs = array<u32, 4>(qx0, qx1, qx0, qx1);
        let qys = array<u32, 4>(qy0, qy0, qy1, qy1);
        let bws = array<f32, 4>(
            (1.0 - fx) * (1.0 - fy),
            fx * (1.0 - fy),
            (1.0 - fx) * fy,
            fx * fy,
        );

        var sum_pred = vec3<f32>(0.0);
        var sum_w = 0.0;
        for (var ti: u32 = 0u; ti < 4u; ti = ti + 1u) {
            let bw_tap = bws[ti];
            if (bw_tap <= 1e-6) { continue; }
            let qx = qxs[ti];
            let qy = qys[ti];
            let q_pred = sun_nrc_out[qy * qw + qx];
            if (!sn_finite_nonneg(q_pred.rgb)) { continue; }
            let q_pidx = sn_query_to_trace_px(qx, qy, qw, qh, tw, th);
            let q_surf = rh_unpack_surface(trace_surf[q_pidx]);
            if (q_surf.pos_depth.w < 0.0 || q_surf.pos_depth.w >= 1e30) { continue; }
            let d_rel = abs(q_surf.pos_depth.w - c_depth) / max(c_depth, 0.25);
            let w_depth = exp(-d_rel * 8.0);
            let q_n = sn_norm_or(q_surf.normal_roughness.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let nd = clamp(dot(c_n, q_n), 0.0, 1.0);
            let w_norm = (nd * nd) * (nd * nd);
            let w = bw_tap * w_depth * w_norm;
            if (w > 1e-6) {
                sum_pred = sum_pred + clamp(q_pred.rgb, vec3<f32>(0.0), vec3<f32>(32.0)) * w;
                sum_w = sum_w + w;
            }
        }
        if (sum_w <= 1e-5) { return; }
        p = sum_pred / sum_w;
    }

    let bw = clamp(u.sun_dir_blend.w, 0.0, 0.5);
    let base = select(vec3<f32>(0.0), max(bgi.rgb, vec3<f32>(0.0)), sn_finite_nonneg(bgi.rgb));
    bounce_gi[tidx] = vec4<f32>(mix(base, p, bw), bgi.w);
}
"#;

#[derive(Debug)]
struct SunNrcPipeState {
    runner: SunNrcGpuRunner,
    prep_u_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    prep_bgl: wgpu::BindGroupLayout,
    blend_bgl: wgpu::BindGroupLayout,
    prep_pipe: wgpu::ComputePipeline,
    blend_pipe: wgpu::ComputePipeline,
    prep_bg_table: FixedBindingTable<2>,
    prep_bg: Option<wgpu::BindGroup>,
    blend_bg_table: FixedBindingTable<2>,
    blend_bg: Option<wgpu::BindGroup>,
}

impl SunNrcPipeState {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        use ComputeBinding as CB;
        let cache = SunNrcCache::new(512, 42);
        let runner = SunNrcGpuRunner::new(device, queue, &cache);
        let prep_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rh_sun_nrc_prep_u"),
            size: std::mem::size_of::<SunNrcPrepUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_bytes =
            (SUN_NRC_GPU_DEFAULT_MAX_QUERIES * std::mem::size_of::<[f32; 4]>()) as u64;
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rh_sun_nrc_out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let prep_bgl = create_compute_bgl(
            device,
            "rh_sun_nrc_prep_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
                CB::StorageRw,
            ],
        );
        let blend_bgl = create_compute_bgl(
            device,
            "rh_sun_nrc_blend_bgl",
            &[CB::Uniform, CB::StorageRo, CB::StorageRo, CB::StorageRw],
        );

        let make_p = |label: &str, bgl: &wgpu::BindGroupLayout, src: String| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let common = pipe_common_wgsl();
        let prep_pipe = make_p(
            "rh_sun_nrc_prep",
            &prep_bgl,
            format!("{common}\n{WGSL_PIPE_SUN_NRC_PREP}"),
        );
        let blend_pipe = make_p(
            "rh_sun_nrc_blend",
            &blend_bgl,
            format!("{common}\n{WGSL_PIPE_SUN_NRC_BLEND}"),
        );

        Self {
            runner,
            prep_u_buf,
            out_buf,
            prep_bgl,
            blend_bgl,
            prep_pipe,
            blend_pipe,
            prep_bg_table: FixedBindingTable::new(),
            prep_bg: None,
            blend_bg_table: FixedBindingTable::new(),
            blend_bg: None,
        }
    }

    fn vram_bytes(&self) -> u64 {
        self.runner.vram_bytes() + self.prep_u_buf.size() + self.out_buf.size()
    }
}

/// Exact 80-byte uniform layout matching `MicroSssUniforms` in [`super::denoiser::WGSL_MICRO_SSS_PASS`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct MicroSssPipeUniforms {
    params: MicroSssParams,
    cam_pos_pad: [f32; 4],
    dims_pad: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<MicroSssPipeUniforms>() == 80);

/// Lazily initialized GPU state for the opt-in [`super::denoiser::WGSL_MICRO_SSS_PASS`] post-lighting pass.
#[derive(Debug)]
struct MicroSssPipeState {
    u_buf: wgpu::Buffer,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    text_mask_buf: Option<wgpu::Buffer>,
    output_hdr_buf: Option<wgpu::Buffer>,
    buf_dims: (u32, u32),
    buf_alloc_gen: u64,
    bg_table: FixedBindingTable<3>,
    bind_group: Option<wgpu::BindGroup>,
    blit_direct_bg_table: FixedBindingTable<3>,
    blit_direct_bg: Option<wgpu::BindGroup>,
}

impl MicroSssPipeState {
    fn new(device: &wgpu::Device) -> Self {
        use ComputeBinding as CB;
        let u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rh_micro_sss_u"),
            size: std::mem::size_of::<MicroSssPipeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = create_compute_bgl(
            device,
            "rh_micro_sss_bgl",
            &[
                CB::Uniform,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRo,
                CB::StorageRw,
            ],
        );
        let micro_sss_wgsl = micro_sss_pass_packed_wgsl();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rh_micro_sss_pass"),
            source: wgpu::ShaderSource::Wgsl(micro_sss_wgsl.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rh_micro_sss_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rh_micro_sss_pipe"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            u_buf,
            bgl,
            pipeline,
            text_mask_buf: None,
            output_hdr_buf: None,
            buf_dims: (0, 0),
            buf_alloc_gen: 0,
            bg_table: FixedBindingTable::new(),
            bind_group: None,
            blit_direct_bg_table: FixedBindingTable::new(),
            blit_direct_bg: None,
        }
    }

    fn ensure_size(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        let dims = (w.max(1), h.max(1));
        if self.buf_dims == dims && self.text_mask_buf.is_some() && self.output_hdr_buf.is_some() {
            return;
        }
        let n_px = (dims.0 as u64).saturating_mul(dims.1 as u64).max(1);
        let mask_bytes = n_px.saturating_mul(std::mem::size_of::<u32>() as u64);
        let hdr_bytes = n_px.saturating_mul(std::mem::size_of::<[f32; 4]>() as u64);
        self.text_mask_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rh_micro_sss_text_mask"),
            size: mask_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        self.output_hdr_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rh_micro_sss_out_hdr"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }));
        self.buf_dims = dims;
        self.buf_alloc_gen = self.buf_alloc_gen.wrapping_add(1);
    }

    fn write_uniforms(
        &self,
        queue: &wgpu::Queue,
        params: MicroSssParams,
        cam_pos: Vec3,
        w: u32,
        h: u32,
    ) {
        let u = MicroSssPipeUniforms {
            params,
            cam_pos_pad: [cam_pos.x, cam_pos.y, cam_pos.z, 0.0],
            dims_pad: [w, h, 0, 0],
        };
        queue.write_buffer(&self.u_buf, 0, bytemuck::bytes_of(&u));
    }

    fn upload_text_mask(&self, queue: &wgpu::Queue, mask: &[u32]) -> bool {
        let Some(mask_buf) = self.text_mask_buf.as_ref() else {
            return false;
        };
        let Some(expected_px) = (self.buf_dims.0 as usize).checked_mul(self.buf_dims.1 as usize)
        else {
            return false;
        };
        if expected_px == 0 || mask.len() != expected_px {
            return false;
        }
        let bytes = bytemuck::cast_slice(mask);
        if (bytes.len() as u64) > mask_buf.size() {
            return false;
        }
        queue.write_buffer(mask_buf, 0, bytes);
        true
    }

    fn vram_bytes(&self) -> u64 {
        self.u_buf.size()
            + self.text_mask_buf.as_ref().map_or(0, |b| b.size())
            + self.output_hdr_buf.as_ref().map_or(0, |b| b.size())
    }
}

/// Exact 80-byte camera-basis & viewport uniform shared by the zero-readback real-video GPU bridge.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct RealVideoBridgeUniforms {
    dims: [u32; 4],
    cam_origin: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_fwd: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<RealVideoBridgeUniforms>() == 80);

const BRIDGE_FLAG_WRITE_GUIDE: u32 = 1u32;
const BRIDGE_FLAG_WRITE_PORTRAIT: u32 = 1u32 << 1;
const BRIDGE_FLAG_WRITE_PIXSOMA: u32 = 1u32 << 2;
const BRIDGE_FLAG_MASK_HDR_IN_PLACE: u32 = 1u32 << 3;
const BRIDGE_FLAG_WRITE_DEPTH: u32 = 1u32 << 4;
const BRIDGE_FLAG_WRITE_UI_MASK: u32 = 1u32 << 5;

/// Zero-readback single-pass GPU bridge shader packing `RayPipeline`'s resident
/// `full_hdr_stor_buf` + `full_surface_buf` directly into:
/// - camera-space linear HDR (`Rgba16Float` with planar `view_z` / locked-UI sentinel in `.a`),
/// - linear planar depth (`R32Float`),
/// - optional octahedral camera-space normal + motion guide (`Rgba8Snorm`, when camera is active),
/// - optional 16 B/px `PortraitSurfaceGuide` storage records (when portrait is active),
/// - optional 16 B/px `PixSomaV2SurfaceCompact` storage records + `Rgba8Unorm` locked-UI mask
///   (when PixSoma-Cine v2 is active — eliminating `WGSL_RV_BRIDGE_PACK_PIXSOMA`, its 55.4 MiB
///   intermediate 1080p textures, and `PixSomaV2GpuRunner::encode_pack_external_surfaces`).
///
/// Uses strictly `<= 4` storage textures and `<= 4` storage buffers (`Capabilities::empty()` valid).
const WGSL_RV_BRIDGE_PACK_A: &str = r#"
struct RealVideoBridgeUniforms {
    dims: vec4<u32>, // x = w, y = h, z = BRIDGE_FLAG_*, w = 0
    cam_origin: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_fwd: vec4<f32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

struct PortraitSurfaceGuide {
    normal_oct: u32,
    depth: f32,
    albedo_rgb9e5: u32,
    flags_rough_ao: u32,
};

struct PixSomaV2SurfaceCompact {
    normal_oct: u32,
    albedo_rgb9e5: u32,
    motion_f16x2: u32,
    depth_flags_rough: u32,
};

@group(0) @binding(0) var<uniform> u: RealVideoBridgeUniforms;
@group(0) @binding(1) var<storage, read> full_hdr: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> full_surf: array<RaysHouseSurface>;
@group(0) @binding(3) var bridge_hdr_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var bridge_depth_tex: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var bridge_guide_tex: texture_storage_2d<rgba8snorm, write>;
@group(0) @binding(6) var<storage, read_write> portrait_surfaces: array<PortraitSurfaceGuide>;
@group(0) @binding(7) var<storage, read_write> pixsoma_surfaces_out: array<PixSomaV2SurfaceCompact>;
@group(0) @binding(8) var pixsoma_ui_mask_tex: texture_storage_2d<rgba8unorm, write>;

const BRIDGE_FLAG_WRITE_GUIDE: u32 = 1u;
const BRIDGE_FLAG_WRITE_PORTRAIT: u32 = 2u;
const BRIDGE_FLAG_WRITE_PIXSOMA: u32 = 4u;
const BRIDGE_FLAG_MASK_HDR_IN_PLACE: u32 = 8u;
const BRIDGE_FLAG_WRITE_DEPTH: u32 = 16u;
const BRIDGE_FLAG_WRITE_UI_MASK: u32 = 32u;

const SURFACE_FLAG_SSS_SKIN: u32 = 256u;
const SURFACE_FLAG_LOCKED_TEXT_OR_UI: u32 = 1024u;
const PORTRAIT_FLAG_SKIN: u32 = 1u;
const PORTRAIT_FLAG_LOCKED_TEXT: u32 = 2u;
const LOCKED_UI_ALPHA_SENTINEL: f32 = -65000.0;
const F16_MAX_FINITE: f32 = 65504.0;

fn rvb_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn rvb_sanitize_hdr(v: f32) -> f32 {
    return select(0.0, clamp(v, 0.0, 65000.0), rvb_is_finite(v));
}

fn rvb_sanitize_finite(v: f32, fallback: f32) -> f32 {
    return select(fallback, clamp(v, -65000.0, 65000.0), rvb_is_finite(v));
}

// Pure-u32 IEEE-754 binary32 -> binary16 encoder including subnormals
// (matches WGSL_PIXSOMA_V2_PACK_EXTERNAL bit-for-bit; Capabilities::empty() valid).
fn rvb_f32_to_f16_u16(val: f32) -> u32 {
    let clamped = clamp(select(0.0, val, rvb_is_finite(val)), -F16_MAX_FINITE, F16_MAX_FINITE);
    let bits = bitcast<u32>(clamped);
    let sign = (bits >> 16u) & 0x8000u;
    let exp_raw = i32((bits >> 23u) & 0xFFu) - 127;
    let mant = bits & 0x007FFFFFu;
    if (exp_raw < -24) {
        return sign;
    }
    if (exp_raw < -14) {
        let shift = u32(-14 - exp_raw);
        let full_m = mant | 0x00800000u;
        let sub_m = (full_m + (1u << (12u + shift))) >> (13u + shift);
        return sign | min(sub_m, 0x03FFu);
    }
    if (exp_raw > 15) {
        return sign | 0x7BFFu;
    }
    let h_exp = u32(exp_raw + 15) << 10u;
    let h_mant = (mant + 0x00001000u) >> 13u;
    if (h_mant == 0x400u && exp_raw == 15) {
        return sign | 0x7BFFu;
    }
    return sign | min(h_exp + h_mant, 0x7BFFu);
}

fn rvb_pack_f16x2_u32(a: f32, b: f32) -> u32 {
    return rvb_f32_to_f16_u16(a) | (rvb_f32_to_f16_u16(b) << 16u);
}

fn rvb_oct_encode(n_in: vec3<f32>) -> vec2<f32> {
    let len = length(n_in);
    let n = select(vec3<f32>(0.0, 0.0, 1.0), n_in / len, rvb_is_finite(len) && len > 1e-6);
    let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = n.xy * inv_l1;
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = vec2<f32>((1.0 - abs(p.y)) * sx, (1.0 - abs(p.x)) * sy);
    }
    return clamp(p, vec2<f32>(-1.0), vec2<f32>(1.0));
}

fn rvb_pack_rgb9e5(rgb_in: vec3<f32>) -> u32 {
    let r0 = clamp(rvb_sanitize_finite(rgb_in.x, 0.0), 0.0, 65408.0);
    let g0 = clamp(rvb_sanitize_finite(rgb_in.y, 0.0), 0.0, 65408.0);
    let b0 = clamp(rvb_sanitize_finite(rgb_in.z, 0.0), 0.0, 65408.0);
    let max_c = max(r0, max(g0, b0));
    if (max_c <= 1e-7) {
        return 0u;
    }
    let exp_shared = clamp(i32(floor(log2(max_c))) + 16, 0, 31);
    let scale = exp2(f32(24 - exp_shared));
    let r = min(u32(round(r0 * scale)), 511u);
    let g = min(u32(round(g0 * scale)), 511u);
    let b = min(u32(round(b0 * scale)), 511u);
    return r | (g << 9u) | (b << 18u) | (u32(exp_shared) << 27u);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let bridge_flags = u.dims.z;
    let idx = gid.y * w + gid.x;
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let hdr_raw = full_hdr[idx];
    let surf = full_surf[idx];

    var hdr_rgb = vec3<f32>(
        rvb_sanitize_hdr(hdr_raw.x),
        rvb_sanitize_hdr(hdr_raw.y),
        rvb_sanitize_hdr(hdr_raw.z),
    );
    let raw_flags = bitcast<u32>(surf.motion_flags_id.z);
    let is_locked_ui = (raw_flags & SURFACE_FLAG_LOCKED_TEXT_OR_UI) != 0u;
    let is_skin = (raw_flags & SURFACE_FLAG_SSS_SKIN) != 0u;

    // When neither portrait nor camera is active and cinema/PixSoma is active, mask locked-UI
    // pixels with adjacent non-locked scene mean right here in Pass 1 (eliminating the separate
    // rh_rv_mask_cinema_hdr pass and its 15.82 MiB 1080p intermediate texture).
    if (((bridge_flags & BRIDGE_FLAG_MASK_HDR_IN_PLACE) != 0u) && is_locked_ui) {
        let wi = i32(w);
        let hi = i32(h);
        var acc = vec3<f32>(0.0);
        var count = 0.0;
        let offs = array<vec2<i32>, 4>(
            vec2<i32>(1, 0),
            vec2<i32>(-1, 0),
            vec2<i32>(0, 1),
            vec2<i32>(0, -1),
        );
        for (var k = 0u; k < 4u; k = k + 1u) {
            let nc = coord + offs[k];
            if (nc.x < 0 || nc.x >= wi || nc.y < 0 || nc.y >= hi) {
                continue;
            }
            let nidx = u32(nc.y) * w + u32(nc.x);
            let nflags = bitcast<u32>(full_surf[nidx].motion_flags_id.z);
            if ((nflags & SURFACE_FLAG_LOCKED_TEXT_OR_UI) != 0u) {
                continue;
            }
            let nval = full_hdr[nidx];
            acc = acc + vec3<f32>(
                rvb_sanitize_hdr(nval.x),
                rvb_sanitize_hdr(nval.y),
                rvb_sanitize_hdr(nval.z),
            );
            count = count + 1.0;
        }
        hdr_rgb = acc / max(count, 1.0);
    }

    // Exact planar camera-space linear view depth (matches PortraitSurfaceGuide::from_surface).
    var view_z = -1.0;
    if (rvb_is_finite(surf.pos_depth.w)
        && surf.pos_depth.w >= 0.0
        && rvb_is_finite(surf.pos_depth.x)
        && rvb_is_finite(surf.pos_depth.y)
        && rvb_is_finite(surf.pos_depth.z))
    {
        let z = dot(surf.pos_depth.xyz - u.cam_origin.xyz, u.cam_fwd.xyz);
        if (rvb_is_finite(z) && z > 0.0) {
            view_z = clamp(z, 1e-4, 65000.0);
        }
    }

    // Right-handed camera-space normal (+X right, +Y up, +Z toward viewer = -cam_fwd).
    var n_cam = vec3<f32>(0.0, 0.0, 1.0);
    if (rvb_is_finite(surf.normal_roughness.x)
        && rvb_is_finite(surf.normal_roughness.y)
        && rvb_is_finite(surf.normal_roughness.z))
    {
        let wn_len = length(surf.normal_roughness.xyz);
        if (rvb_is_finite(wn_len) && wn_len > 1e-6) {
            let wn = surf.normal_roughness.xyz / wn_len;
            let nc = vec3<f32>(
                dot(wn, u.cam_right.xyz),
                dot(wn, u.cam_up.xyz),
                dot(wn, -u.cam_fwd.xyz),
            );
            let nc_len = length(nc);
            if (rvb_is_finite(nc_len) && nc_len > 1e-6) {
                n_cam = nc / nc_len;
            }
        }
    }

    let oct = rvb_oct_encode(n_cam);
    let oct_packed = pack2x16snorm(oct);
    let mot_x = rvb_sanitize_finite(surf.motion_flags_id.x, 0.0);
    let mot_y = rvb_sanitize_finite(surf.motion_flags_id.y, 0.0);
    let hdr_alpha = select(select(10000.0, view_z, view_z > 0.0), LOCKED_UI_ALPHA_SENTINEL, is_locked_ui);

    textureStore(bridge_hdr_tex, coord, vec4<f32>(hdr_rgb, hdr_alpha));
    if ((bridge_flags & BRIDGE_FLAG_WRITE_DEPTH) != 0u) {
        textureStore(bridge_depth_tex, coord, vec4<f32>(view_z, 0.0, 0.0, 1.0));
    }

    if ((bridge_flags & BRIDGE_FLAG_WRITE_GUIDE) != 0u) {
        textureStore(
            bridge_guide_tex,
            coord,
            vec4<f32>(
                oct.x,
                oct.y,
                clamp(mot_x * (1.0 / 32.0), -1.0, 1.0),
                clamp(mot_y * (1.0 / 32.0), -1.0, 1.0),
            ),
        );
    }

    let need_alb = (bridge_flags & (BRIDGE_FLAG_WRITE_PORTRAIT | BRIDGE_FLAG_WRITE_PIXSOMA)) != 0u;
    var alb_rgb9e5 = 0u;
    var rough = 0.5;
    if (need_alb) {
        alb_rgb9e5 = rvb_pack_rgb9e5(surf.albedo_metallic.rgb);
        rough = clamp(rvb_sanitize_finite(surf.normal_roughness.w, 0.5), 0.0, 1.0);
    }

    if ((bridge_flags & BRIDGE_FLAG_WRITE_PORTRAIT) != 0u) {
        let p_flags = select(0u, PORTRAIT_FLAG_SKIN, is_skin)
            | select(0u, PORTRAIT_FLAG_LOCKED_TEXT, is_locked_ui);
        let rough_u8 = min(u32(round(rough * 255.0)), 255u);
        let sss_u8 = select(0u, 255u, is_skin);
        let flags_rough_ao = p_flags | (rough_u8 << 8u) | (128u << 16u) | (sss_u8 << 24u);
        portrait_surfaces[idx] = PortraitSurfaceGuide(
            oct_packed,
            view_z,
            alb_rgb9e5,
            flags_rough_ao,
        );
    }

    if ((bridge_flags & BRIDGE_FLAG_WRITE_PIXSOMA) != 0u) {
        let ps_flags = select(0u, SURFACE_FLAG_LOCKED_TEXT_OR_UI, is_locked_ui);
        let depth_f16 = rvb_f32_to_f16_u16(clamp(view_z, -F16_MAX_FINITE, F16_MAX_FINITE));
        let rough4 = min(u32(round(rough * 15.0)), 15u);
        pixsoma_surfaces_out[idx] = PixSomaV2SurfaceCompact(
            oct_packed,
            alb_rgb9e5,
            rvb_pack_f16x2_u32(mot_x, mot_y),
            depth_f16 | (ps_flags << 16u) | (rough4 << 28u),
        );
    }
    if ((bridge_flags & (BRIDGE_FLAG_WRITE_PIXSOMA | BRIDGE_FLAG_WRITE_UI_MASK)) != 0u) {
        textureStore(
            pixsoma_ui_mask_tex,
            coord,
            vec4<f32>(select(0.0, 1.0, is_locked_ui), 0.0, 0.0, 1.0),
        );
    }
}
"#;

/// Zero-readback GPU pre-cinema HDR masker replacing `SURFACE_FLAG_LOCKED_TEXT_OR_UI` pixels
/// with the mean of adjacent non-locked scene neighbors (or `0.0`) before cinema downsample/blur
/// so bright HUD/text never leaks glare, halation, DIR, Moffat halo, or CA bleed onto adjacent
/// scene pixels. Non-locked pixels pass through verbatim.
const WGSL_RV_MASK_CINEMA_HDR: &str = r#"
struct RealVideoBridgeUniforms {
    dims: vec4<u32>,
    cam_origin: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_fwd: vec4<f32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: RealVideoBridgeUniforms;
@group(0) @binding(1) var hdr_in: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> full_surf: array<RaysHouseSurface>;
@group(0) @binding(3) var masked_hdr_out: texture_storage_2d<rgba16float, write>;

const SURFACE_FLAG_LOCKED_TEXT_OR_UI: u32 = 1024u;

fn rvm_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn rvm_sanitize_hdr(v: f32) -> f32 {
    return select(0.0, clamp(v, 0.0, 65000.0), rvm_is_finite(v));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let raw_flags = bitcast<u32>(full_surf[idx].motion_flags_id.z);
    if ((raw_flags & SURFACE_FLAG_LOCKED_TEXT_OR_UI) == 0u) {
        textureStore(masked_hdr_out, coord, textureLoad(hdr_in, coord, 0));
        return;
    }

    let wi = i32(w);
    let hi = i32(h);
    var acc = vec3<f32>(0.0);
    var count = 0.0;
    let offs = array<vec2<i32>, 4>(
        vec2<i32>(1, 0),
        vec2<i32>(-1, 0),
        vec2<i32>(0, 1),
        vec2<i32>(0, -1),
    );
    for (var k = 0u; k < 4u; k = k + 1u) {
        let nc = coord + offs[k];
        if (nc.x < 0 || nc.x >= wi || nc.y < 0 || nc.y >= hi) {
            continue;
        }
        let nidx = u32(nc.y) * w + u32(nc.x);
        let nflags = bitcast<u32>(full_surf[nidx].motion_flags_id.z);
        if ((nflags & SURFACE_FLAG_LOCKED_TEXT_OR_UI) != 0u) {
            continue;
        }
        let nval = textureLoad(hdr_in, nc, 0);
        acc = acc + vec3<f32>(
            rvm_sanitize_hdr(nval.x),
            rvm_sanitize_hdr(nval.y),
            rvm_sanitize_hdr(nval.z),
        );
        count = count + 1.0;
    }
    let fill = acc / max(count, 1.0);
    textureStore(masked_hdr_out, coord, vec4<f32>(fill, 1.0));
}
"#;

/// Zero-readback GPU unpack pass converting [`CinemaCartridgeGpuRunner::output_buffer`]
/// (`array<u32>` packed via `pack4x8unorm`) into a resident `Rgba8Unorm` `TEXTURE_BINDING` texture
/// while bypassing cinema grading on `SURFACE_FLAG_LOCKED_TEXT_OR_UI` pixels using full-precision
/// `f32` `full_hdr` clamped to `[0, 1]`.
const WGSL_RV_UNPACK_RGBA8: &str = r#"
struct RealVideoBridgeUniforms {
    dims: vec4<u32>,
    cam_origin: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_fwd: vec4<f32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: RealVideoBridgeUniforms;
@group(0) @binding(1) var<storage, read> packed_rgba8: array<u32>;
@group(0) @binding(2) var<storage, read> full_hdr: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> full_surf: array<RaysHouseSurface>;
@group(0) @binding(4) var out_rgba8_tex: texture_storage_2d<rgba8unorm, write>;

const SURFACE_FLAG_LOCKED_TEXT_OR_UI: u32 = 1024u;

fn rvu_sanitize_unit(v: f32) -> f32 {
    let fin = (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
    return select(0.0, clamp(v, 0.0, 1.0), fin);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let raw_flags = bitcast<u32>(full_surf[idx].motion_flags_id.z);
    if ((raw_flags & SURFACE_FLAG_LOCKED_TEXT_OR_UI) != 0u) {
        let hdr_raw = full_hdr[idx];
        let ui_rgb = vec3<f32>(
            rvu_sanitize_unit(hdr_raw.x),
            rvu_sanitize_unit(hdr_raw.y),
            rvu_sanitize_unit(hdr_raw.z),
        );
        textureStore(out_rgba8_tex, coord, vec4<f32>(ui_rgb, 1.0));
        return;
    }
    let rgba = unpack4x8unorm(packed_rgba8[idx]);
    textureStore(out_rgba8_tex, coord, rgba);
}
"#;

/// Zero-readback GPU pass packing full-precision pixel motion vectors (`motion_flags_id.xy`) into
/// an opt-in `Rgba16Float` texture for [`TemporalCinemaStabilizerGpuRunner`] (keeps
/// `WGSL_RV_BRIDGE_PACK_A` strictly within WebGPU's 4 storage-texture limit and allocates 0 bytes
/// when `temporal_stabilizer` is disabled).
const WGSL_RV_PACK_MOTION: &str = r#"
struct RealVideoBridgeUniforms {
    dims: vec4<u32>,
    cam_origin: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_fwd: vec4<f32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: RealVideoBridgeUniforms;
@group(0) @binding(1) var<storage, read> full_surf: array<RaysHouseSurface>;
@group(0) @binding(2) var motion_out_tex: texture_storage_2d<rgba16float, write>;

fn rvpm_clean(v: f32) -> f32 {
    let fin = (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
    return select(0.0, clamp(v, -65000.0, 65000.0), fin);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let mf = full_surf[idx].motion_flags_id;
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    textureStore(motion_out_tex, coord, vec4<f32>(rvpm_clean(mf.x), rvpm_clean(mf.y), 0.0, 0.0));
}
"#;

/// Zero-readback GPU copy writing [`PixSomaFullC64GpuRunner::output_hdr_buffer`] (`array<vec4<f32>>`)
/// back into the resident `bridge_hdr_tex` (`Rgba16Float`, 0 extra full-res texture VRAM) while
/// preserving `LOCKED_UI_ALPHA_SENTINEL` on `SURFACE_FLAG_LOCKED_TEXT_OR_UI` pixels.
const WGSL_RV_COPY_C64_HDR_TO_TEX: &str = r#"
struct RealVideoBridgeUniforms {
    dims: vec4<u32>,
    cam_origin: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_fwd: vec4<f32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: RealVideoBridgeUniforms;
@group(0) @binding(1) var<storage, read> c64_hdr: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> full_surf: array<RaysHouseSurface>;
@group(0) @binding(3) var dst_hdr_tex: texture_storage_2d<rgba16float, write>;

const SURFACE_FLAG_LOCKED_TEXT_OR_UI: u32 = 1024u;
const LOCKED_UI_ALPHA_SENTINEL: f32 = -65000.0;

fn rvc_clean_hdr(v: f32) -> f32 {
    let fin = (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
    return select(0.0, clamp(v, 0.0, 65000.0), fin);
}

fn rvc_clean_alpha(v: f32) -> f32 {
    let fin = (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
    return select(1.0, clamp(v, -65000.0, 65000.0), fin);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let px = c64_hdr[idx];
    let raw_flags = bitcast<u32>(full_surf[idx].motion_flags_id.z);
    let is_locked_ui = (raw_flags & SURFACE_FLAG_LOCKED_TEXT_OR_UI) != 0u;
    let alpha = select(rvc_clean_alpha(px.w), LOCKED_UI_ALPHA_SENTINEL, is_locked_ui);
    textureStore(
        dst_hdr_tex,
        coord,
        vec4<f32>(rvc_clean_hdr(px.x), rvc_clean_hdr(px.y), rvc_clean_hdr(px.z), alpha),
    );
}
"#;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum RealVideoOutputKind {
    #[default]
    None,
    BridgeHdr,
    PortraitHdr,
    CameraHdr,
    TemporalHdr,
    FusedCineRgba8,
    CinemaRgba8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RealVideoVramBreakdown {
    uniform_and_dummy_bytes: u64,
    bridge_core_bytes: u64,
    portrait_bytes: u64,
    camera_bytes: u64,
    cinema_mask_bytes: u64,
    pixsoma_ui_mask_bytes: u64,
    temporal_motion_bytes: u64,
    temporal_runner_bytes: u64,
    pixsoma_c64_runner_bytes: u64,
    pixsoma_runner_bytes: u64,
    fused_cine_bytes: u64,
    cinema_bytes: u64,
}

impl RealVideoVramBreakdown {
    #[inline]
    fn bridge_bytes(self) -> u64 {
        self.bridge_core_bytes
            + self.portrait_bytes
            + self.camera_bytes
            + self.cinema_mask_bytes
            + self.pixsoma_ui_mask_bytes
            + self.temporal_motion_bytes
    }

    #[inline]
    fn total_bytes(self) -> u64 {
        self.uniform_and_dummy_bytes
            + self.bridge_bytes()
            + self.temporal_runner_bytes
            + self.pixsoma_c64_runner_bytes
            + self.pixsoma_runner_bytes
            + self.fused_cine_bytes
            + self.cinema_bytes
    }
}

#[derive(Debug)]
struct RealVideoCoreTargets {
    width: u32,
    height: u32,
    bridge_hdr_tex: wgpu::Texture,
    bridge_hdr_view: wgpu::TextureView,
    bridge_depth_view: Option<wgpu::TextureView>,
}

#[derive(Debug)]
struct RealVideoPortraitTargets {
    portrait_surfaces_buf: wgpu::Buffer,
    portrait_out_tex: wgpu::Texture,
    portrait_out_view: wgpu::TextureView,
    portrait_bg: wgpu::BindGroup,
}

#[derive(Debug)]
struct RealVideoCameraTargets {
    q_w: u32,
    q_h: u32,
    mask_w: u32,
    mask_h: u32,
    bridge_guide_view: wgpu::TextureView,
    mask_a_view: wgpu::TextureView,
    mask_b_view: wgpu::TextureView,
    camera_out_tex: Option<wgpu::Texture>,
    camera_out_view: Option<wgpu::TextureView>,
    camera_dilate_bg: wgpu::BindGroup,
    camera_mask_bg: Option<wgpu::BindGroup>,
    camera_main_bg: Option<wgpu::BindGroup>,
    camera_bg_key: Option<(u64, u8)>,
}

#[derive(Debug)]
struct RealVideoCinemaMaskTargets {
    cinema_masked_hdr_view: wgpu::TextureView,
}

#[derive(Debug)]
struct RealVideoPixSomaUiMask {
    ui_mask_view: wgpu::TextureView,
    vram_bytes: u64,
}

/// Lazily initialized GPU state for the opt-in zero-readback real-video post-lighting chain.
///
/// Reuses the canonical upstream shaders [`WGSL_PORTRAIT_REALISM_PASS`] and
/// [`WGSL_REAL_VIDEO_CAMERA_PASS`] (with `PRESERVE_INPUT_ALPHA = true`) directly on GPU-resident
/// bridge resources (avoiding CPU readbacks) while directly driving
/// [`TemporalCinemaStabilizerGpuRunner`], [`PixSomaFullC64GpuRunner`], [`PixSomaV2GpuRunner`]
/// (via [`PixSomaV2GpuRunner::new_external`] with compact surfaces written directly in
/// `WGSL_RV_BRIDGE_PACK_A`), [`FusedPixSomaCineGpuRunner`] (with `FLAG_HAS_UI_MASK` eliminating
/// both pre-cinema HDR masking and post-cinema UI restore bounces), and
/// [`CinemaCartridgeGpuRunner`].
/// Every optional stage's VRAM is gated strictly on its active [`RealVideoPostConfig`] field.
#[derive(Debug)]
struct RealVideoPostPipeState {
    bridge_u_buf: wgpu::Buffer,
    portrait_u_buf: wgpu::Buffer,
    camera_u_buf: wgpu::Buffer,
    linear_sampler: wgpu::Sampler,
    dummy_depth_view: wgpu::TextureView,
    dummy_guide_view: wgpu::TextureView,
    dummy_ui_mask_view: wgpu::TextureView,
    dummy_motion_view: wgpu::TextureView,
    dummy_portrait_surfaces_buf: wgpu::Buffer,
    dummy_pixsoma_surfaces_buf: wgpu::Buffer,
    bridge_a_bgl: wgpu::BindGroupLayout,
    bridge_a_pipe: wgpu::ComputePipeline,
    portrait_bgl: wgpu::BindGroupLayout,
    portrait_pipe: wgpu::ComputePipeline,
    camera_mask_bgl: wgpu::BindGroupLayout,
    camera_mask_pipe: wgpu::ComputePipeline,
    camera_dilate_bgl: wgpu::BindGroupLayout,
    camera_dilate_pipe: wgpu::ComputePipeline,
    camera_main_bgl: wgpu::BindGroupLayout,
    camera_main_pipe: wgpu::ComputePipeline,
    pack_motion_bgl: wgpu::BindGroupLayout,
    pack_motion_pipe: wgpu::ComputePipeline,
    copy_c64_hdr_bgl: wgpu::BindGroupLayout,
    copy_c64_hdr_pipe: wgpu::ComputePipeline,
    cinema_mask_hdr_bgl: wgpu::BindGroupLayout,
    cinema_mask_hdr_pipe: wgpu::ComputePipeline,
    unpack_rgba8_bgl: wgpu::BindGroupLayout,
    unpack_rgba8_pipe: wgpu::ComputePipeline,
    core_targets: Option<RealVideoCoreTargets>,
    portrait_targets: Option<RealVideoPortraitTargets>,
    camera_targets: Option<RealVideoCameraTargets>,
    temporal_motion_view: Option<wgpu::TextureView>,
    temporal_runner: Option<TemporalCinemaStabilizerGpuRunner>,
    temporal_out_views: Vec<(usize, wgpu::TextureView)>,
    last_temporal_hdr_key: Option<(u64, u8)>,
    last_temporal_config: Option<TemporalCinemaConfig>,
    pixsoma_c64_runner: Option<PixSomaFullC64GpuRunner>,
    last_c64_hdr_key: Option<(u64, u8)>,
    last_c64_weights: Option<PixSomaFullC64Weights>,
    cinema_mask_targets: Option<RealVideoCinemaMaskTargets>,
    pixsoma_ui_mask: Option<RealVideoPixSomaUiMask>,
    pixsoma_runner: Option<PixSomaV2GpuRunner>,
    fused_cine_runner: Option<FusedPixSomaCineGpuRunner>,
    last_pixsoma_hdr_key: Option<(u64, u8)>,
    last_pixsoma_weights: Option<PixSomaV2Weights>,
    last_fused_cartridge: Option<CinemaStockCartridge>,
    last_fused_clob: Option<Option<ClobV2>>,
    cinema_runner: Option<CinemaCartridgeGpuRunner>,
    cinema_out_tex: Option<wgpu::Texture>,
    cinema_out_view: Option<wgpu::TextureView>,
    last_cinema_hdr_key: Option<(u64, u8)>,
    last_cinema_cartridge: Option<CinemaStockCartridge>,
    last_cinema_clob: Option<Option<ClobV2>>,
    alloc_gen: u64,
    bridge_a_bg_table: FixedBindingTable<4>,
    bridge_a_bg: Option<wgpu::BindGroup>,
    pack_motion_bg_table: FixedBindingTable<2>,
    pack_motion_bg: Option<wgpu::BindGroup>,
    copy_c64_hdr_bg_table: FixedBindingTable<2>,
    copy_c64_hdr_bg: Option<wgpu::BindGroup>,
    cinema_mask_hdr_bg_table: FixedBindingTable<3>,
    cinema_mask_hdr_bg: Option<wgpu::BindGroup>,
    cinema_unpack_bg_table: FixedBindingTable<3>,
    cinema_unpack_bg: Option<wgpu::BindGroup>,
    last_output: RealVideoOutputKind,
}

impl RealVideoPostPipeState {
    fn new(device: &wgpu::Device) -> Self {
        let uniform_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let tex_entry = |binding: u32, filterable: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let stex_entry = |binding: u32, format: wgpu::TextureFormat| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };

        let bridge_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rh_rv_bridge_u"),
            size: std::mem::size_of::<RealVideoBridgeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let portrait_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rh_rv_portrait_u"),
            size: std::mem::size_of::<PortraitRealismConfig>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let camera_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rh_rv_camera_u"),
            size: std::mem::size_of::<RealVideoCameraConfig>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rh_rv_linear_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let mk_dummy_tex = |label: &str, format: wgpu::TextureFormat| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            tex.create_view(&wgpu::TextureViewDescriptor::default())
        };
        let dummy_depth_view = mk_dummy_tex("rh_rv_dummy_depth", wgpu::TextureFormat::R32Float);
        let dummy_guide_view = mk_dummy_tex("rh_rv_dummy_guide", wgpu::TextureFormat::Rgba8Snorm);
        let dummy_ui_mask_view =
            mk_dummy_tex("rh_rv_dummy_ui_mask", wgpu::TextureFormat::Rgba8Unorm);
        let dummy_motion_view =
            mk_dummy_tex("rh_rv_dummy_motion", wgpu::TextureFormat::Rgba16Float);
        let dummy_portrait_surfaces_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rh_rv_dummy_portrait_surf"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dummy_pixsoma_surfaces_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rh_rv_dummy_pixsoma_surf"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let mk_pipe = |label: &str,
                       module: &wgpu::ShaderModule,
                       entry: &str,
                       bgl: &wgpu::BindGroupLayout| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let bridge_a_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rh_rv_bridge_pack_a_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_RV_BRIDGE_PACK_A.into()),
        });
        let bridge_a_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rh_rv_bridge_pack_a_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                stex_entry(3, wgpu::TextureFormat::Rgba16Float),
                stex_entry(4, wgpu::TextureFormat::R32Float),
                stex_entry(5, wgpu::TextureFormat::Rgba8Snorm),
                storage_entry(6, false),
                storage_entry(7, false),
                stex_entry(8, wgpu::TextureFormat::Rgba8Unorm),
            ],
        });
        let bridge_a_pipe = mk_pipe("rh_rv_bridge_pack_a", &bridge_a_mod, "main", &bridge_a_bgl);

        let portrait_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rh_rv_portrait_realism_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_PORTRAIT_REALISM_PASS.into()),
        });
        let portrait_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rh_rv_portrait_realism_bgl"),
            entries: &[
                uniform_entry(0),
                tex_entry(1, false),
                storage_entry(2, true),
                stex_entry(3, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let portrait_pipe = mk_pipe("rh_rv_portrait_realism", &portrait_mod, "main", &portrait_bgl);

        let camera_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rh_rv_camera_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_REAL_VIDEO_CAMERA_PASS.into()),
        });
        let camera_mask_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rh_rv_camera_mask_bgl"),
            entries: &[
                uniform_entry(0),
                tex_entry(1, false),
                stex_entry(8, wgpu::TextureFormat::Rgba8Unorm),
            ],
        });
        let camera_dilate_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rh_rv_camera_dilate_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex_entry(7, true),
                stex_entry(8, wgpu::TextureFormat::Rgba8Unorm),
            ],
        });
        let camera_main_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rh_rv_camera_main_bgl"),
            entries: &[
                uniform_entry(0),
                tex_entry(1, false),
                tex_entry(2, false),
                tex_entry(3, false),
                stex_entry(6, wgpu::TextureFormat::Rgba16Float),
                tex_entry(7, true),
            ],
        });
        let camera_mask_pipe = mk_pipe(
            "rh_rv_camera_starburst_mask",
            &camera_mod,
            "cs_starburst_mask",
            &camera_mask_bgl,
        );
        let camera_dilate_pipe = mk_pipe(
            "rh_rv_camera_starburst_dilate",
            &camera_mod,
            "cs_starburst_dilate",
            &camera_dilate_bgl,
        );
        let camera_main_pipe = {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rh_rv_camera_main"),
                bind_group_layouts: &[Some(&camera_main_bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("rh_rv_camera_main"),
                layout: Some(&pl),
                module: &camera_mod,
                entry_point: Some("cs_real_video_camera"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("PRESERVE_INPUT_ALPHA", 1.0)],
                    ..Default::default()
                },
                cache: None,
            })
        };

        let pack_motion_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rh_rv_pack_motion_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_RV_PACK_MOTION.into()),
        });
        let pack_motion_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rh_rv_pack_motion_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                stex_entry(2, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let pack_motion_pipe = mk_pipe(
            "rh_rv_pack_motion",
            &pack_motion_mod,
            "main",
            &pack_motion_bgl,
        );

        let copy_c64_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rh_rv_copy_c64_hdr_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_RV_COPY_C64_HDR_TO_TEX.into()),
        });
        let copy_c64_hdr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rh_rv_copy_c64_hdr_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                stex_entry(3, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let copy_c64_hdr_pipe = mk_pipe(
            "rh_rv_copy_c64_hdr",
            &copy_c64_mod,
            "main",
            &copy_c64_hdr_bgl,
        );

        let mask_hdr_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rh_rv_mask_cinema_hdr_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_RV_MASK_CINEMA_HDR.into()),
        });
        let cinema_mask_hdr_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("rh_rv_mask_cinema_hdr_bgl"),
                entries: &[
                    uniform_entry(0),
                    tex_entry(1, false),
                    storage_entry(2, true),
                    stex_entry(3, wgpu::TextureFormat::Rgba16Float),
                ],
            });
        let cinema_mask_hdr_pipe = mk_pipe(
            "rh_rv_mask_cinema_hdr",
            &mask_hdr_mod,
            "main",
            &cinema_mask_hdr_bgl,
        );

        let unpack_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rh_rv_unpack_rgba8_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_RV_UNPACK_RGBA8.into()),
        });
        let unpack_rgba8_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rh_rv_unpack_rgba8_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                stex_entry(4, wgpu::TextureFormat::Rgba8Unorm),
            ],
        });
        let unpack_rgba8_pipe = mk_pipe(
            "rh_rv_unpack_rgba8",
            &unpack_mod,
            "main",
            &unpack_rgba8_bgl,
        );

        Self {
            bridge_u_buf,
            portrait_u_buf,
            camera_u_buf,
            linear_sampler,
            dummy_depth_view,
            dummy_guide_view,
            dummy_ui_mask_view,
            dummy_motion_view,
            dummy_portrait_surfaces_buf,
            dummy_pixsoma_surfaces_buf,
            bridge_a_bgl,
            bridge_a_pipe,
            portrait_bgl,
            portrait_pipe,
            camera_mask_bgl,
            camera_mask_pipe,
            camera_dilate_bgl,
            camera_dilate_pipe,
            camera_main_bgl,
            camera_main_pipe,
            pack_motion_bgl,
            pack_motion_pipe,
            copy_c64_hdr_bgl,
            copy_c64_hdr_pipe,
            cinema_mask_hdr_bgl,
            cinema_mask_hdr_pipe,
            unpack_rgba8_bgl,
            unpack_rgba8_pipe,
            core_targets: None,
            portrait_targets: None,
            camera_targets: None,
            temporal_motion_view: None,
            temporal_runner: None,
            temporal_out_views: Vec::new(),
            last_temporal_hdr_key: None,
            last_temporal_config: None,
            pixsoma_c64_runner: None,
            last_c64_hdr_key: None,
            last_c64_weights: None,
            cinema_mask_targets: None,
            pixsoma_ui_mask: None,
            pixsoma_runner: None,
            fused_cine_runner: None,
            last_pixsoma_hdr_key: None,
            last_pixsoma_weights: None,
            last_fused_cartridge: None,
            last_fused_clob: None,
            cinema_runner: None,
            cinema_out_tex: None,
            cinema_out_view: None,
            last_cinema_hdr_key: None,
            last_cinema_cartridge: None,
            last_cinema_clob: None,
            alloc_gen: 0,
            bridge_a_bg_table: FixedBindingTable::new(),
            bridge_a_bg: None,
            pack_motion_bg_table: FixedBindingTable::new(),
            pack_motion_bg: None,
            copy_c64_hdr_bg_table: FixedBindingTable::new(),
            copy_c64_hdr_bg: None,
            cinema_mask_hdr_bg_table: FixedBindingTable::new(),
            cinema_mask_hdr_bg: None,
            cinema_unpack_bg_table: FixedBindingTable::new(),
            cinema_unpack_bg: None,
            last_output: RealVideoOutputKind::None,
        }
    }

    fn clear_resolution_targets(&mut self) {
        self.core_targets = None;
        self.portrait_targets = None;
        self.camera_targets = None;
        self.temporal_motion_view = None;
        self.temporal_runner = None;
        self.temporal_out_views.clear();
        self.last_temporal_hdr_key = None;
        self.last_temporal_config = None;
        self.pixsoma_c64_runner = None;
        self.last_c64_hdr_key = None;
        self.last_c64_weights = None;
        self.cinema_mask_targets = None;
        self.pixsoma_ui_mask = None;
        self.pixsoma_runner = None;
        self.fused_cine_runner = None;
        self.last_pixsoma_hdr_key = None;
        self.last_pixsoma_weights = None;
        self.last_fused_cartridge = None;
        self.last_fused_clob = None;
        self.cinema_runner = None;
        self.cinema_out_tex = None;
        self.cinema_out_view = None;
        self.last_cinema_hdr_key = None;
        self.last_cinema_cartridge = None;
        self.last_cinema_clob = None;
        self.bridge_a_bg = None;
        self.pack_motion_bg = None;
        self.copy_c64_hdr_bg = None;
        self.cinema_mask_hdr_bg = None;
        self.cinema_unpack_bg = None;
        self.alloc_gen = self.alloc_gen.wrapping_add(1);
    }

    fn ensure_core_size(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self
            .core_targets
            .as_ref()
            .is_some_and(|t| t.width == w && t.height == h)
        {
            return;
        }
        self.clear_resolution_targets();
        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let bridge_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rh_rv_bridge_hdr"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let bridge_hdr_view = bridge_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.core_targets = Some(RealVideoCoreTargets {
            width: w,
            height: h,
            bridge_hdr_tex,
            bridge_hdr_view,
            bridge_depth_view: None,
        });
    }

    fn sync_stage_allocations(
        &mut self,
        device: &wgpu::Device,
        w: u32,
        h: u32,
        config: &RealVideoPostConfig,
        pixsoma_temporal_reset_pending: &mut bool,
    ) {
        let has_portrait = config.portrait.is_some();
        let has_camera = config.camera.is_some();
        let has_temporal = config.temporal_stabilizer.is_some();
        let has_pixsoma_c64 = config.pixsoma_full_c64_weights.is_some();
        let has_pixsoma = config.pixsoma_weights.is_some();
        let need_standalone_cinema =
            !has_pixsoma && (config.cinema_cartridge.is_some() || config.clob_v2.is_some());
        let has_spare_hdr_for_pixsoma_mask =
            has_portrait || has_camera || (has_temporal && !has_pixsoma_c64);
        let need_cinema_mask_tex = (has_pixsoma && !has_spare_hdr_for_pixsoma_mask)
            || (need_standalone_cinema
                && (has_portrait || has_camera || has_temporal || has_pixsoma_c64));
        let need_ui_mask = has_pixsoma || has_pixsoma_c64;
        let need_depth = has_camera || has_pixsoma || need_standalone_cinema || has_pixsoma_c64;
        let need_camera_out_tex = has_camera && !has_portrait;

        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let rw_tex_usage = wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
        let mk_tex = |label: &str, size: wgpu::Extent3d, format: wgpu::TextureFormat, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let mut changed = false;

        if let Some(core) = self.core_targets.as_mut() {
            if need_depth {
                if core.bridge_depth_view.is_none() {
                    let bridge_depth_tex = mk_tex(
                        "rh_rv_bridge_depth",
                        extent,
                        wgpu::TextureFormat::R32Float,
                        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    );
                    core.bridge_depth_view =
                        Some(bridge_depth_tex.create_view(&wgpu::TextureViewDescriptor::default()));
                    changed = true;
                }
            } else if core.bridge_depth_view.take().is_some() {
                changed = true;
            }
        }

        if has_portrait {
            if self.portrait_targets.is_none()
                && let Some(core) = self.core_targets.as_ref()
            {
                let portrait_surfaces_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rh_rv_portrait_surfaces"),
                    size: u64::from(w)
                        .saturating_mul(u64::from(h))
                        .saturating_mul(std::mem::size_of::<PortraitSurfaceGuide>() as u64)
                        .max(16),
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let portrait_out_tex = mk_tex(
                    "rh_rv_portrait_out",
                    extent,
                    wgpu::TextureFormat::Rgba16Float,
                    rw_tex_usage,
                );
                let portrait_out_view =
                    portrait_out_tex.create_view(&wgpu::TextureViewDescriptor::default());
                let portrait_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rh_rv_portrait_bg"),
                    layout: &self.portrait_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.portrait_u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&core.bridge_hdr_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: portrait_surfaces_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&portrait_out_view),
                        },
                    ],
                });
                self.portrait_targets = Some(RealVideoPortraitTargets {
                    portrait_surfaces_buf,
                    portrait_out_tex,
                    portrait_out_view,
                    portrait_bg,
                });
                changed = true;
            }
        } else if self.portrait_targets.take().is_some() {
            changed = true;
        }

        if has_camera {
            if self.camera_targets.is_none() {
                let q_w = w.div_ceil(4);
                let q_h = h.div_ceil(4);
                let mask_w = w.div_ceil(8);
                let mask_h = h.div_ceil(8);
                let bridge_guide_tex = mk_tex(
                    "rh_rv_bridge_guide",
                    extent,
                    wgpu::TextureFormat::Rgba8Snorm,
                    wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                );
                let bridge_guide_view =
                    bridge_guide_tex.create_view(&wgpu::TextureViewDescriptor::default());
                let mask_a_tex = mk_tex(
                    "rh_rv_camera_mask_a",
                    wgpu::Extent3d {
                        width: q_w,
                        height: q_h,
                        depth_or_array_layers: 1,
                    },
                    wgpu::TextureFormat::Rgba8Unorm,
                    wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                );
                let mask_b_tex = mk_tex(
                    "rh_rv_camera_mask_b",
                    wgpu::Extent3d {
                        width: mask_w,
                        height: mask_h,
                        depth_or_array_layers: 1,
                    },
                    wgpu::TextureFormat::Rgba8Unorm,
                    wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                );
                let mask_a_view = mask_a_tex.create_view(&wgpu::TextureViewDescriptor::default());
                let mask_b_view = mask_b_tex.create_view(&wgpu::TextureViewDescriptor::default());
                let (camera_out_tex, camera_out_view) = if need_camera_out_tex {
                    let t = mk_tex(
                        "rh_rv_camera_out",
                        extent,
                        wgpu::TextureFormat::Rgba16Float,
                        rw_tex_usage,
                    );
                    let v = t.create_view(&wgpu::TextureViewDescriptor::default());
                    (Some(t), Some(v))
                } else {
                    (None, None)
                };
                let camera_dilate_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rh_rv_cam_dilate_bg"),
                    layout: &self.camera_dilate_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::TextureView(&mask_a_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: wgpu::BindingResource::TextureView(&mask_b_view),
                        },
                    ],
                });
                self.camera_targets = Some(RealVideoCameraTargets {
                    q_w,
                    q_h,
                    mask_w,
                    mask_h,
                    bridge_guide_view,
                    mask_a_view,
                    mask_b_view,
                    camera_out_tex,
                    camera_out_view,
                    camera_dilate_bg,
                    camera_mask_bg: None,
                    camera_main_bg: None,
                    camera_bg_key: None,
                });
                changed = true;
            } else if let Some(cam_t) = self.camera_targets.as_mut() {
                if need_camera_out_tex && cam_t.camera_out_tex.is_none() {
                    let t = mk_tex(
                        "rh_rv_camera_out",
                        extent,
                        wgpu::TextureFormat::Rgba16Float,
                        rw_tex_usage,
                    );
                    let v = t.create_view(&wgpu::TextureViewDescriptor::default());
                    cam_t.camera_out_tex = Some(t);
                    cam_t.camera_out_view = Some(v);
                    cam_t.camera_main_bg = None;
                    cam_t.camera_bg_key = None;
                    changed = true;
                } else if !need_camera_out_tex && cam_t.camera_out_tex.take().is_some() {
                    cam_t.camera_out_view = None;
                    cam_t.camera_main_bg = None;
                    cam_t.camera_bg_key = None;
                    changed = true;
                }
            }
        } else if self.camera_targets.take().is_some() {
            changed = true;
        }

        if has_temporal {
            if self.temporal_motion_view.is_none() {
                let mot_tex = mk_tex(
                    "rh_rv_temporal_motion",
                    extent,
                    wgpu::TextureFormat::Rgba16Float,
                    wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                );
                self.temporal_motion_view =
                    Some(mot_tex.create_view(&wgpu::TextureViewDescriptor::default()));
                self.pack_motion_bg = None;
                self.last_temporal_hdr_key = None;
                changed = true;
            }
        } else {
            if self.temporal_motion_view.take().is_some() {
                self.pack_motion_bg = None;
                changed = true;
            }
            if self.temporal_runner.take().is_some() {
                self.temporal_out_views.clear();
                self.last_temporal_hdr_key = None;
                self.last_temporal_config = None;
                changed = true;
            }
        }

        if !has_pixsoma_c64 && self.pixsoma_c64_runner.take().is_some() {
            self.last_c64_hdr_key = None;
            self.last_c64_weights = None;
            self.copy_c64_hdr_bg = None;
            changed = true;
        }

        if need_cinema_mask_tex {
            if self.cinema_mask_targets.is_none() {
                let cinema_masked_hdr_tex = mk_tex(
                    "rh_rv_cinema_masked_hdr",
                    extent,
                    wgpu::TextureFormat::Rgba16Float,
                    wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                );
                let cinema_masked_hdr_view =
                    cinema_masked_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
                self.cinema_mask_targets = Some(RealVideoCinemaMaskTargets {
                    cinema_masked_hdr_view,
                });
                self.cinema_mask_hdr_bg = None;
                changed = true;
            }
        } else if self.cinema_mask_targets.take().is_some() {
            self.cinema_mask_hdr_bg = None;
            changed = true;
        }

        if need_ui_mask {
            if self.pixsoma_ui_mask.is_none() {
                let ui_tex = mk_tex(
                    "rh_rv_ps_ui_mask",
                    extent,
                    wgpu::TextureFormat::Rgba8Unorm,
                    wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                );
                let ui_mask_view = ui_tex.create_view(&wgpu::TextureViewDescriptor::default());
                self.pixsoma_ui_mask = Some(RealVideoPixSomaUiMask {
                    ui_mask_view,
                    vram_bytes: u64::from(w) * u64::from(h) * 4,
                });
                self.last_pixsoma_hdr_key = None;
                self.last_c64_hdr_key = None;
                changed = true;
            }
        } else if self.pixsoma_ui_mask.take().is_some() {
            changed = true;
        }

        if !has_pixsoma {
            if self.pixsoma_runner.take().is_some() {
                self.last_pixsoma_hdr_key = None;
                self.last_pixsoma_weights = None;
                changed = true;
            }
            if self.fused_cine_runner.take().is_some() {
                self.last_fused_cartridge = None;
                self.last_fused_clob = None;
                changed = true;
            }
        }

        if !has_pixsoma && !has_temporal && !has_pixsoma_c64 {
            *pixsoma_temporal_reset_pending = false;
        }

        if !need_standalone_cinema && self.cinema_runner.take().is_some() {
            self.cinema_out_tex = None;
            self.cinema_out_view = None;
            self.cinema_unpack_bg = None;
            self.last_cinema_hdr_key = None;
            self.last_cinema_cartridge = None;
            self.last_cinema_clob = None;
            changed = true;
        }

        if changed {
            self.alloc_gen = self.alloc_gen.wrapping_add(1);
            self.bridge_a_bg = None;
            self.cinema_mask_hdr_bg = None;
            self.last_temporal_hdr_key = None;
            self.last_c64_hdr_key = None;
            self.last_pixsoma_hdr_key = None;
            self.last_cinema_hdr_key = None;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_post_chain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        config: &RealVideoPostConfig,
        active_cam: &PerspectiveCamera3D,
        width: u32,
        height: u32,
        frame_index: u32,
        pixsoma_temporal_reset_pending: &mut bool,
        full_surface_buf: &wgpu::Buffer,
        full_hdr_stor_buf: &wgpu::Buffer,
        surface_key_tag: u64,
        hdr_key_tag: u64,
    ) -> Result<u32, RenderHardwareError> {
        let w = width.max(1);
        let h = height.max(1);
        self.ensure_core_size(device, w, h);
        self.sync_stage_allocations(device, w, h, config, pixsoma_temporal_reset_pending);

        let has_portrait = config.portrait.is_some();
        let has_camera = config.camera.is_some();
        let has_temporal = config.temporal_stabilizer.is_some();
        let has_pixsoma_c64 = config.pixsoma_full_c64_weights.is_some();
        let has_pixsoma = config.pixsoma_weights.is_some();
        let need_standalone_cinema =
            !has_pixsoma && (config.cinema_cartridge.is_some() || config.clob_v2.is_some());
        let mask_hdr_in_place = need_standalone_cinema
            && !has_portrait
            && !has_camera
            && !has_temporal
            && !has_pixsoma_c64;
        let need_depth = has_camera || has_pixsoma || need_standalone_cinema || has_pixsoma_c64;
        let reset_temporal_now = *pixsoma_temporal_reset_pending;

        let mut bridge_flags = 0u32;
        if has_camera {
            bridge_flags |= BRIDGE_FLAG_WRITE_GUIDE;
        }
        if has_portrait {
            bridge_flags |= BRIDGE_FLAG_WRITE_PORTRAIT;
        }
        if has_pixsoma {
            bridge_flags |= BRIDGE_FLAG_WRITE_PIXSOMA;
        }
        if has_pixsoma || has_pixsoma_c64 {
            bridge_flags |= BRIDGE_FLAG_WRITE_UI_MASK;
        }
        if need_depth {
            bridge_flags |= BRIDGE_FLAG_WRITE_DEPTH;
        }
        if mask_hdr_in_place {
            bridge_flags |= BRIDGE_FLAG_MASK_HDR_IN_PLACE;
        }

        // Ensure PixSomaV2GpuRunner exists BEFORE building bridge_a_bg so Pass 1 writes
        // directly into pixsoma.surfaces_buffer() with zero intermediate textures or copy passes.
        if let Some(weights) = config.pixsoma_weights.as_ref() {
            if self.pixsoma_runner.is_none() {
                self.pixsoma_runner = Some(PixSomaV2GpuRunner::new_external(
                    device,
                    w,
                    h,
                    weights,
                    PixSomaV2Scale::Quarter,
                ));
                self.last_pixsoma_weights = Some(weights.clone());
                self.last_pixsoma_hdr_key = None;
                self.bridge_a_bg = None;
            } else {
                if self.last_pixsoma_weights.as_ref() != Some(weights) {
                    if let Some(ps) = self.pixsoma_runner.as_ref() {
                        ps.set_weights(queue, weights);
                    }
                    self.last_pixsoma_weights = Some(weights.clone());
                }
                if reset_temporal_now && let Some(ps) = self.pixsoma_runner.as_mut() {
                    ps.reset_temporal(queue);
                }
            }
        }

        let norm_or = |v: Vec3, fallback: Vec3| -> Vec3 {
            if v.is_finite() && v.length_squared() > 1e-8 {
                v.normalize()
            } else {
                fallback
            }
        };
        let cam_right = norm_or(active_cam.rotation * Vec3::X, Vec3::X);
        let cam_up = norm_or(active_cam.rotation * Vec3::Y, Vec3::Y);
        let cam_fwd = norm_or(active_cam.rotation * Vec3::NEG_Z, Vec3::NEG_Z);
        let bridge_u = RealVideoBridgeUniforms {
            dims: [w, h, bridge_flags, 0],
            cam_origin: [active_cam.position.x, active_cam.position.y, active_cam.position.z, 0.0],
            cam_right: [cam_right.x, cam_right.y, cam_right.z, 0.0],
            cam_up: [cam_up.x, cam_up.y, cam_up.z, 0.0],
            cam_fwd: [cam_fwd.x, cam_fwd.y, cam_fwd.z, 0.0],
        };
        queue.write_buffer(&self.bridge_u_buf, 0, bytemuck::bytes_of(&bridge_u));

        let wg8_x = w.div_ceil(8);
        let wg8_y = h.div_ceil(8);
        let wg16_x = w.div_ceil(16);
        let wg8h_y = h.div_ceil(8);
        let mut passes_active = 0u32;

        // 1. Single zero-readback GPU bridge pass: packs HDR + planar depth + optional camera
        //    guide + optional PortraitSurfaceGuide + optional PixSomaV2SurfaceCompact & UI mask.
        let bridge_a_keys = [
            BindingResourceKey::new(1, hdr_key_tag, full_hdr_stor_buf.size()),
            BindingResourceKey::new(2, surface_key_tag, full_surface_buf.size()),
            BindingResourceKey::new(3, self.alloc_gen, (u64::from(w) << 32) | u64::from(h)),
            BindingResourceKey::new(4, u64::from(bridge_flags), 0),
        ];
        if self.bridge_a_bg_table.sync_if_dirty(&bridge_a_keys) || self.bridge_a_bg.is_none() {
            let core = self.core_targets.as_ref().ok_or_else(|| {
                RenderHardwareError::Execution("missing real-video core targets".into())
            })?;
            let depth_view = core
                .bridge_depth_view
                .as_ref()
                .unwrap_or(&self.dummy_depth_view);
            let guide_view = self
                .camera_targets
                .as_ref()
                .map_or(&self.dummy_guide_view, |c| &c.bridge_guide_view);
            let portrait_buf = self
                .portrait_targets
                .as_ref()
                .map_or(&self.dummy_portrait_surfaces_buf, |p| &p.portrait_surfaces_buf);
            let pixsoma_buf = self
                .pixsoma_runner
                .as_ref()
                .map_or(&self.dummy_pixsoma_surfaces_buf, PixSomaV2GpuRunner::surfaces_buffer);
            let ui_mask_view = self
                .pixsoma_ui_mask
                .as_ref()
                .map_or(&self.dummy_ui_mask_view, |m| &m.ui_mask_view);
            self.bridge_a_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rh_rv_bridge_pack_a_bg"),
                layout: &self.bridge_a_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.bridge_u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: full_hdr_stor_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: full_surface_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&core.bridge_hdr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(guide_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: portrait_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: pixsoma_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(ui_mask_view),
                    },
                ],
            }));
        }
        {
            let bg = self.bridge_a_bg.as_ref().ok_or_else(|| {
                RenderHardwareError::Execution("missing real-video bridge bind group".into())
            })?;
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_rv_bridge_pack_a"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.bridge_a_pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(wg8_x, wg8_y, 1);
        }
        passes_active += 1;

        // Track which resident Rgba16Float HDR texture feeds the next stage:
        // 0 = bridge_hdr_view, 1 = portrait_out_view, 2 = camera_out_view, 3 = cinema_masked_hdr_view.
        let mut hdr_tag: u8 = 0;

        // 2. Optional Stage 1: Photometric Portrait Realism (preserves .a depth / locked-UI sentinel).
        if let Some(portrait_cfg) = config.portrait {
            let sanitized = portrait_cfg.sanitized(w, h, frame_index);
            queue.write_buffer(&self.portrait_u_buf, 0, bytemuck::bytes_of(&sanitized));
            let portrait = self.portrait_targets.as_ref().ok_or_else(|| {
                RenderHardwareError::Execution("missing real-video portrait targets".into())
            })?;
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_rv_portrait_realism"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.portrait_pipe);
            pass.set_bind_group(0, &portrait.portrait_bg, &[]);
            pass.dispatch_workgroups(wg16_x, wg8h_y, 1);
            hdr_tag = 1;
            passes_active += 1;
        }

        // 3. Optional Stage 2: Fused Real-Video Camera Optics (M2/M3/M8/M10/M14) with
        //    PRESERVE_INPUT_ALPHA = true so planar depth & LOCKED_UI_ALPHA_SENTINEL stay intact.
        //    When portrait ran first (hdr_tag == 1), camera writes back into core.bridge_hdr_view
        //    (ping-pong, saving 15.82 MiB @ 1080p); otherwise writes into camera_out_view.
        if let Some(mut cam_cfg) = config.camera {
            cam_cfg.frame_index = cam_cfg.frame_index.wrapping_add(frame_index);
            queue.write_buffer(&self.camera_u_buf, 0, bytemuck::bytes_of(&cam_cfg));
            let core = self.core_targets.as_ref().ok_or_else(|| {
                RenderHardwareError::Execution("missing real-video core targets".into())
            })?;
            let depth_view = core
                .bridge_depth_view
                .as_ref()
                .ok_or_else(|| {
                    RenderHardwareError::Execution("missing bridge depth view for camera".into())
                })?;
            let cam_t = self.camera_targets.as_mut().ok_or_else(|| {
                RenderHardwareError::Execution("missing real-video camera targets".into())
            })?;
            let ping_pong_to_bridge = hdr_tag == 1;
            let desired_key = (self.alloc_gen, hdr_tag);
            if cam_t.camera_bg_key != Some(desired_key)
                || cam_t.camera_mask_bg.is_none()
                || cam_t.camera_main_bg.is_none()
            {
                let hdr_v = if ping_pong_to_bridge {
                    &self
                        .portrait_targets
                        .as_ref()
                        .ok_or_else(|| {
                            RenderHardwareError::Execution(
                                "missing portrait targets for camera input".into(),
                            )
                        })?
                        .portrait_out_view
                } else {
                    &core.bridge_hdr_view
                };
                let dst_v = if ping_pong_to_bridge {
                    &core.bridge_hdr_view
                } else {
                    cam_t.camera_out_view.as_ref().ok_or_else(|| {
                        RenderHardwareError::Execution("missing camera output view".into())
                    })?
                };
                cam_t.camera_mask_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rh_rv_cam_mask_bg"),
                    layout: &self.camera_mask_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.camera_u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(hdr_v),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: wgpu::BindingResource::TextureView(&cam_t.mask_a_view),
                        },
                    ],
                }));
                cam_t.camera_main_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rh_rv_cam_main_bg"),
                    layout: &self.camera_main_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.camera_u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(hdr_v),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(depth_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&cam_t.bridge_guide_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(dst_v),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::TextureView(&cam_t.mask_b_view),
                        },
                    ],
                }));
                cam_t.camera_bg_key = Some(desired_key);
            }
            let use_mask =
                cam_cfg.starburst_strength.is_finite() && cam_cfg.starburst_strength > 1e-5;
            if use_mask {
                let mask_bg = cam_t.camera_mask_bg.as_ref().ok_or_else(|| {
                    RenderHardwareError::Execution("missing camera mask bind group".into())
                })?;
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("rh_rv_camera_starburst_mask"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.camera_mask_pipe);
                    pass.set_bind_group(0, mask_bg, &[]);
                    pass.dispatch_workgroups(cam_t.q_w.div_ceil(16), cam_t.q_h.div_ceil(8), 1);
                }
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("rh_rv_camera_starburst_dilate"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.camera_dilate_pipe);
                    pass.set_bind_group(0, &cam_t.camera_dilate_bg, &[]);
                    pass.dispatch_workgroups(
                        cam_t.mask_w.div_ceil(16),
                        cam_t.mask_h.div_ceil(8),
                        1,
                    );
                }
                passes_active += 2;
            }
            let main_bg = cam_t.camera_main_bg.as_ref().ok_or_else(|| {
                RenderHardwareError::Execution("missing camera main bind group".into())
            })?;
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rh_rv_camera_main"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.camera_main_pipe);
                pass.set_bind_group(0, main_bg, &[]);
                pass.dispatch_workgroups(wg16_x, wg8h_y, 1);
            }
            hdr_tag = if ping_pong_to_bridge { 0 } else { 2 };
            passes_active += 1;
        }

        // 3.5. Optional Stage 2.5: Opt-in Temporal Cinema Stabilizer + Auto-Exposure Iris (M11 + M13).
        if let Some(t_cfg) = config.temporal_stabilizer {
            let mot_keys = [
                BindingResourceKey::new(1, surface_key_tag, full_surface_buf.size()),
                BindingResourceKey::new(2, self.alloc_gen, (u64::from(w) << 32) | u64::from(h)),
            ];
            if self.pack_motion_bg_table.sync_if_dirty(&mot_keys) || self.pack_motion_bg.is_none()
            {
                let mot_view = self.temporal_motion_view.as_ref().ok_or_else(|| {
                    RenderHardwareError::Execution("missing temporal motion view".into())
                })?;
                self.pack_motion_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rh_rv_pack_motion_bg"),
                    layout: &self.pack_motion_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.bridge_u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: full_surface_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(mot_view),
                        },
                    ],
                }));
            }
            {
                let bg = self.pack_motion_bg.as_ref().ok_or_else(|| {
                    RenderHardwareError::Execution("missing pack motion bind group".into())
                })?;
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rh_rv_pack_motion"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pack_motion_pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wg8_x, wg8_y, 1);
            }
            passes_active += 1;

            let freshly_created = self.temporal_runner.is_none();
            if freshly_created {
                self.temporal_runner =
                    Some(TemporalCinemaStabilizerGpuRunner::new_external(device, queue, w, h));
                self.temporal_out_views.clear();
                self.last_temporal_hdr_key = None;
                self.last_temporal_config = None;
            }
            let core = self.core_targets.as_ref().ok_or_else(|| {
                RenderHardwareError::Execution("missing real-video core targets".into())
            })?;
            let mot_view = self.temporal_motion_view.as_ref().ok_or_else(|| {
                RenderHardwareError::Execution("missing temporal motion view".into())
            })?;
            let src_hdr_view = match hdr_tag {
                1 => &self
                    .portrait_targets
                    .as_ref()
                    .ok_or_else(|| {
                        RenderHardwareError::Execution(
                            "missing portrait target for temporal stabilizer".into(),
                        )
                    })?
                    .portrait_out_view,
                2 => self
                    .camera_targets
                    .as_ref()
                    .and_then(|c| c.camera_out_view.as_ref())
                    .ok_or_else(|| {
                        RenderHardwareError::Execution(
                            "missing camera target for temporal stabilizer".into(),
                        )
                    })?,
                _ => &core.bridge_hdr_view,
            };
            let temporal = self.temporal_runner.as_mut().ok_or_else(|| {
                RenderHardwareError::Execution("missing TemporalCinemaStabilizerGpuRunner".into())
            })?;
            let desired_t_key = (self.alloc_gen, hdr_tag);
            let rebound = self.last_temporal_hdr_key != Some(desired_t_key);
            if rebound {
                temporal.bind_external_inputs(device, queue, src_hdr_view, mot_view, None);
                self.last_temporal_hdr_key = Some(desired_t_key);
            }
            if reset_temporal_now && !freshly_created {
                if !rebound {
                    temporal.reset_history();
                }
                temporal.reset_exposure(queue);
            }
            if self.last_temporal_config != Some(t_cfg) {
                temporal.set_config(queue, &t_cfg);
                self.last_temporal_config = Some(t_cfg);
            }
            temporal.set_frame_index(queue, t_cfg.frame_index.wrapping_add(frame_index));
            temporal.encode_resident(enc);
            passes_active += if t_cfg.auto_exposure_enabled != 0 {
                3
            } else {
                1
            };
            let out_tex = temporal.output_texture();
            let ptr_key = (out_tex as *const wgpu::Texture) as usize;
            let slot = if let Some(idx) = self
                .temporal_out_views
                .iter()
                .position(|(k, _)| *k == ptr_key)
            {
                idx
            } else {
                let idx = self.temporal_out_views.len();
                self.temporal_out_views.push((
                    ptr_key,
                    out_tex.create_view(&wgpu::TextureViewDescriptor::default()),
                ));
                idx
            };
            hdr_tag = 4 + (slot as u8).min(1);
        }

        // 3.75. Optional Stage 2.75: Opt-in full-width CT12-B PixSomaFullC64GpuRunner (strip-windowed f16).
        if let Some(c64_weights) = config.pixsoma_full_c64_weights.as_ref() {
            let freshly_created = self.pixsoma_c64_runner.is_none();
            if freshly_created {
                self.pixsoma_c64_runner =
                    Some(PixSomaFullC64GpuRunner::new(device, queue, w, h, c64_weights));
                self.last_c64_weights = Some(c64_weights.clone());
                self.last_c64_hdr_key = None;
                self.copy_c64_hdr_bg = None;
            } else {
                if self.last_c64_weights.as_ref() != Some(c64_weights) {
                    if let Some(c64) = self.pixsoma_c64_runner.as_ref() {
                        c64.set_weights(queue, c64_weights);
                    }
                    self.last_c64_weights = Some(c64_weights.clone());
                }
                if reset_temporal_now && let Some(c64) = self.pixsoma_c64_runner.as_mut() {
                    c64.reset_temporal(queue);
                }
            }
            let core = self.core_targets.as_ref().ok_or_else(|| {
                RenderHardwareError::Execution("missing real-video core targets".into())
            })?;
            let depth_view = core.bridge_depth_view.as_ref().ok_or_else(|| {
                RenderHardwareError::Execution("missing bridge depth view for PixSomaFullC64".into())
            })?;
            let ui_mask = self.pixsoma_ui_mask.as_ref().ok_or_else(|| {
                RenderHardwareError::Execution("missing UI mask view for PixSomaFullC64".into())
            })?;
            let src_hdr_view = match hdr_tag {
                1 => &self
                    .portrait_targets
                    .as_ref()
                    .ok_or_else(|| {
                        RenderHardwareError::Execution(
                            "missing portrait target for PixSomaFullC64".into(),
                        )
                    })?
                    .portrait_out_view,
                2 => self
                    .camera_targets
                    .as_ref()
                    .and_then(|c| c.camera_out_view.as_ref())
                    .ok_or_else(|| {
                        RenderHardwareError::Execution(
                            "missing camera target for PixSomaFullC64".into(),
                        )
                    })?,
                4 | 5 => self
                    .temporal_out_views
                    .get((hdr_tag - 4) as usize)
                    .map(|(_, v)| v)
                    .ok_or_else(|| {
                        RenderHardwareError::Execution(
                            "missing temporal output view for PixSomaFullC64".into(),
                        )
                    })?,
                _ => &core.bridge_hdr_view,
            };
            let c64 = self.pixsoma_c64_runner.as_mut().ok_or_else(|| {
                RenderHardwareError::Execution("missing PixSomaFullC64GpuRunner".into())
            })?;
            let desired_c64_key = (self.alloc_gen, hdr_tag);
            if self.last_c64_hdr_key != Some(desired_c64_key) {
                c64.bind_external_inputs(
                    device,
                    queue,
                    PixSomaFullC64ExternalInputs {
                        hdr_view: src_hdr_view,
                        depth_view,
                        motion_view: &self.dummy_motion_view,
                        normal_view: None,
                        albedo_rough_view: None,
                        locked_ui_mask_view: Some(&ui_mask.ui_mask_view),
                        depth_is_ndc_01: false,
                        depth_near_far: [0.1, 1000.0],
                    },
                );
                self.last_c64_hdr_key = Some(desired_c64_key);
            }
            c64.encode_resident(enc);
            passes_active += 2;

            let copy_keys = [
                BindingResourceKey::new(1, self.alloc_gen, (u64::from(w) << 32) | u64::from(h)),
                BindingResourceKey::new(2, surface_key_tag, full_surface_buf.size()),
            ];
            if self.copy_c64_hdr_bg_table.sync_if_dirty(&copy_keys)
                || self.copy_c64_hdr_bg.is_none()
            {
                let out_buf = self
                    .pixsoma_c64_runner
                    .as_ref()
                    .ok_or_else(|| {
                        RenderHardwareError::Execution(
                            "missing PixSomaFullC64GpuRunner output".into(),
                        )
                    })?
                    .output_hdr_buffer();
                let core = self.core_targets.as_ref().ok_or_else(|| {
                    RenderHardwareError::Execution("missing real-video core targets".into())
                })?;
                self.copy_c64_hdr_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rh_rv_copy_c64_hdr_bg"),
                    layout: &self.copy_c64_hdr_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.bridge_u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: out_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: full_surface_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&core.bridge_hdr_view),
                        },
                    ],
                }));
            }
            {
                let bg = self.copy_c64_hdr_bg.as_ref().ok_or_else(|| {
                    RenderHardwareError::Execution("missing copy c64 hdr bind group".into())
                })?;
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rh_rv_copy_c64_hdr"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.copy_c64_hdr_pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wg8_x, wg8_y, 1);
            }
            hdr_tag = 0;
            passes_active += 1;
        }

        // Clear deferred temporal reset once all active temporal stages have applied it.
        *pixsoma_temporal_reset_pending = false;

        // 4. Suppress bright locked-UI pixels for:
        //    (a) standalone CinemaCartridgeGpuRunner when another stage ran after bridge_pack_a, and
        //    (b) PixSomaV2GpuRunner's quarter-res tile_lum & stem neighborhood (reusing a dead
        //        Rgba16Float target whenever portrait/camera/temporal ran -> 0 extra VRAM on
        //        alpine_cinema & full_3_stage!) while FusedPixSomaCineGpuRunner still reads the
        //        unmasked HDR + FLAG_HAS_UI_MASK directly (zero restore pass, zero fused_out_tex!).
        let run_mask_for_pixsoma = has_pixsoma;
        let run_mask_for_standalone = need_standalone_cinema && !mask_hdr_in_place;
        let mut pixsoma_masked_dst_tag: u8 = hdr_tag;
        if run_mask_for_pixsoma || run_mask_for_standalone {
            let dst_tag: u8 = if run_mask_for_standalone {
                3
            } else if hdr_tag != 0 {
                0 // core.bridge_hdr_view is dead after portrait/camera/temporal
            } else if has_portrait {
                1 // portrait_out_view is dead after camera ping-pong or c64
            } else if has_camera {
                2 // camera_out_view is dead after c64
            } else {
                3 // dedicated cinema_masked_hdr_view (only when no spare Rgba16Float exists)
            };
            let mask_hdr_keys = [
                BindingResourceKey::new(1, (u64::from(hdr_tag) << 8) | u64::from(dst_tag), self.alloc_gen),
                BindingResourceKey::new(2, surface_key_tag, full_surface_buf.size()),
                BindingResourceKey::new(3, self.alloc_gen, (u64::from(w) << 32) | u64::from(h)),
            ];
            if self.cinema_mask_hdr_bg_table.sync_if_dirty(&mask_hdr_keys)
                || self.cinema_mask_hdr_bg.is_none()
            {
                let core = self.core_targets.as_ref().ok_or_else(|| {
                    RenderHardwareError::Execution("missing real-video core targets".into())
                })?;
                let src_hdr_view = match hdr_tag {
                    1 => &self
                        .portrait_targets
                        .as_ref()
                        .ok_or_else(|| {
                            RenderHardwareError::Execution(
                                "missing portrait target for cinema mask".into(),
                            )
                        })?
                        .portrait_out_view,
                    2 => self
                        .camera_targets
                        .as_ref()
                        .and_then(|c| c.camera_out_view.as_ref())
                        .ok_or_else(|| {
                            RenderHardwareError::Execution(
                                "missing camera target for cinema mask".into(),
                            )
                        })?,
                    4 | 5 => self
                        .temporal_out_views
                        .get((hdr_tag - 4) as usize)
                        .map(|(_, v)| v)
                        .ok_or_else(|| {
                            RenderHardwareError::Execution(
                                "missing temporal target for cinema mask".into(),
                            )
                        })?,
                    _ => &core.bridge_hdr_view,
                };
                let dst_hdr_view = match dst_tag {
                    0 => &core.bridge_hdr_view,
                    1 => &self
                        .portrait_targets
                        .as_ref()
                        .ok_or_else(|| {
                            RenderHardwareError::Execution(
                                "missing portrait target as PixSoma mask destination".into(),
                            )
                        })?
                        .portrait_out_view,
                    2 => self
                        .camera_targets
                        .as_ref()
                        .and_then(|c| c.camera_out_view.as_ref())
                        .ok_or_else(|| {
                            RenderHardwareError::Execution(
                                "missing camera target as PixSoma mask destination".into(),
                            )
                        })?,
                    _ => &self
                        .cinema_mask_targets
                        .as_ref()
                        .ok_or_else(|| {
                            RenderHardwareError::Execution("missing cinema mask target".into())
                        })?
                        .cinema_masked_hdr_view,
                };
                self.cinema_mask_hdr_bg =
                    Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("rh_rv_mask_cinema_hdr_bg"),
                        layout: &self.cinema_mask_hdr_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.bridge_u_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(src_hdr_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: full_surface_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(dst_hdr_view),
                            },
                        ],
                    }));
            }
            {
                let bg = self.cinema_mask_hdr_bg.as_ref().ok_or_else(|| {
                    RenderHardwareError::Execution("missing cinema mask bind group".into())
                })?;
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rh_rv_mask_cinema_hdr"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.cinema_mask_hdr_pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wg8_x, wg8_y, 1);
            }
            if run_mask_for_standalone {
                hdr_tag = 3;
            } else {
                pixsoma_masked_dst_tag = dst_tag;
            }
            passes_active += 1;
        }

        // 5. Optional Stage 3: Fused PixSoma-Cine v2 + FPCINE01 + CLOB v2 (PixSomaV2 receives
        //    locked-UI-masked HDR so bright HUD never bleeds into tile_lum/stem; FusedPixSomaCine
        //    receives unmasked HDR + FLAG_HAS_UI_MASK -> zero restore pass, zero fused_out_tex!),
        //    or standalone FPCINE01 + CLOB v2.
        if has_pixsoma {
            if self.fused_cine_runner.is_none() {
                self.fused_cine_runner =
                    Some(FusedPixSomaCineGpuRunner::new_external(device, queue, w, h));
                self.last_fused_cartridge = None;
                self.last_fused_clob = None;
                self.last_pixsoma_hdr_key = None;
            }

            let core = self.core_targets.as_ref().ok_or_else(|| {
                RenderHardwareError::Execution("missing real-video core targets".into())
            })?;
            let depth_view = core.bridge_depth_view.as_ref().ok_or_else(|| {
                RenderHardwareError::Execution("missing bridge depth view for fused cinema".into())
            })?;
            let ui_mask = self.pixsoma_ui_mask.as_ref().ok_or_else(|| {
                RenderHardwareError::Execution("missing PixSoma UI mask target".into())
            })?;
            let cinema_hdr_view = match hdr_tag {
                1 => &self
                    .portrait_targets
                    .as_ref()
                    .ok_or_else(|| {
                        RenderHardwareError::Execution(
                            "missing portrait target for fused cinema".into(),
                        )
                    })?
                    .portrait_out_view,
                2 => self
                    .camera_targets
                    .as_ref()
                    .and_then(|c| c.camera_out_view.as_ref())
                    .ok_or_else(|| {
                        RenderHardwareError::Execution(
                            "missing camera target for fused cinema".into(),
                        )
                    })?,
                4 | 5 => self
                    .temporal_out_views
                    .get((hdr_tag - 4) as usize)
                    .map(|(_, v)| v)
                    .ok_or_else(|| {
                        RenderHardwareError::Execution(
                            "missing temporal target for fused cinema".into(),
                        )
                    })?,
                _ => &core.bridge_hdr_view,
            };
            let pixsoma_hdr_view = match pixsoma_masked_dst_tag {
                0 => &core.bridge_hdr_view,
                1 => &self
                    .portrait_targets
                    .as_ref()
                    .ok_or_else(|| {
                        RenderHardwareError::Execution(
                            "missing portrait target for PixSoma masked HDR".into(),
                        )
                    })?
                    .portrait_out_view,
                2 => self
                    .camera_targets
                    .as_ref()
                    .and_then(|c| c.camera_out_view.as_ref())
                    .ok_or_else(|| {
                        RenderHardwareError::Execution(
                            "missing camera target for PixSoma masked HDR".into(),
                        )
                    })?,
                _ => &self
                    .cinema_mask_targets
                    .as_ref()
                    .ok_or_else(|| {
                        RenderHardwareError::Execution(
                            "missing cinema masked HDR target for PixSoma".into(),
                        )
                    })?
                    .cinema_masked_hdr_view,
            };
            let pixsoma = self.pixsoma_runner.as_mut().ok_or_else(|| {
                RenderHardwareError::Execution("missing PixSomaV2GpuRunner".into())
            })?;
            let fused = self.fused_cine_runner.as_mut().ok_or_else(|| {
                RenderHardwareError::Execution("missing FusedPixSomaCineGpuRunner".into())
            })?;

            let desired_hdr_key = (self.alloc_gen, (hdr_tag << 4) | pixsoma_masked_dst_tag);
            if self.last_pixsoma_hdr_key != Some(desired_hdr_key) {
                pixsoma.bind_external_hdr(device, pixsoma_hdr_view);
                let aux = pixsoma.quarter_aux_views().ok_or_else(|| {
                    RenderHardwareError::Execution(
                        "quarter-scale PixSomaV2GpuRunner missing quarter_aux_views".into(),
                    )
                })?;
                fused.bind_pixsoma_inputs_with_mask(
                    device,
                    queue,
                    cinema_hdr_view,
                    aux,
                    Some(depth_view),
                    Some(&ui_mask.ui_mask_view),
                );
                self.last_pixsoma_hdr_key = Some(desired_hdr_key);
            }

            let desired_cartridge = config
                .cinema_cartridge
                .clone()
                .unwrap_or_else(CinemaStockCartridge::neutral);
            if self.last_fused_cartridge.as_ref() != Some(&desired_cartridge) {
                fused.set_cartridge(queue, &desired_cartridge, &FilmPostConfig::default(), None);
                self.last_fused_cartridge = Some(desired_cartridge);
            }
            if self.last_fused_clob != Some(config.clob_v2) {
                fused.set_clob_v2(queue, config.clob_v2.as_ref());
                self.last_fused_clob = Some(config.clob_v2);
            }
            fused.set_frame_index(queue, u64::from(frame_index));

            fused.encode_full_frame(pixsoma, enc, false);
            passes_active += fused.passes_active();
            self.last_output = RealVideoOutputKind::FusedCineRgba8;
        } else if need_standalone_cinema {
            if self.cinema_runner.is_none() {
                let runner = CinemaCartridgeGpuRunner::new(device, queue, w, h);
                let out_tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("rh_rv_cinema_out_rgba8"),
                    size: wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());
                self.cinema_runner = Some(runner);
                self.cinema_out_tex = Some(out_tex);
                self.cinema_out_view = Some(out_view);
                self.cinema_unpack_bg = None;
                self.last_cinema_hdr_key = None;
                self.last_cinema_cartridge = None;
                self.last_cinema_clob = None;
            }

            let core = self.core_targets.as_ref().ok_or_else(|| {
                RenderHardwareError::Execution("missing real-video core targets".into())
            })?;
            let depth_view = core.bridge_depth_view.as_ref().ok_or_else(|| {
                RenderHardwareError::Execution(
                    "missing bridge depth view for standalone cinema".into(),
                )
            })?;
            let cinema_hdr_view = if hdr_tag == 3 {
                &self
                    .cinema_mask_targets
                    .as_ref()
                    .ok_or_else(|| {
                        RenderHardwareError::Execution(
                            "missing cinema masked HDR target".into(),
                        )
                    })?
                    .cinema_masked_hdr_view
            } else {
                &core.bridge_hdr_view
            };
            let cine = self.cinema_runner.as_mut().ok_or_else(|| {
                RenderHardwareError::Execution("missing CinemaCartridgeGpuRunner".into())
            })?;
            let desired_hdr_key = (self.alloc_gen, hdr_tag);
            if self.last_cinema_hdr_key != Some(desired_hdr_key) {
                cine.bind_external_hdr(device, cinema_hdr_view, Some(depth_view));
                self.last_cinema_hdr_key = Some(desired_hdr_key);
            }
            let desired_cartridge = config
                .cinema_cartridge
                .clone()
                .unwrap_or_else(CinemaStockCartridge::neutral);
            if self.last_cinema_cartridge.as_ref() != Some(&desired_cartridge) {
                cine.set_cartridge(queue, &desired_cartridge, &FilmPostConfig::default(), None);
                self.last_cinema_cartridge = Some(desired_cartridge);
            }
            if self.last_cinema_clob != Some(config.clob_v2) {
                cine.set_clob_v2(queue, config.clob_v2.as_ref());
                self.last_cinema_clob = Some(config.clob_v2);
            }
            cine.set_frame_index(queue, u64::from(frame_index));

            cine.encode_passes(enc);
            let cine_passes = cine.passes_active();

            let unpack_keys = [
                BindingResourceKey::new(2, hdr_key_tag, full_hdr_stor_buf.size()),
                BindingResourceKey::new(3, surface_key_tag, full_surface_buf.size()),
                BindingResourceKey::new(4, self.alloc_gen, (u64::from(w) << 32) | u64::from(h)),
            ];
            if self.cinema_unpack_bg_table.sync_if_dirty(&unpack_keys)
                || self.cinema_unpack_bg.is_none()
            {
                let out_buf = self
                    .cinema_runner
                    .as_ref()
                    .ok_or_else(|| {
                        RenderHardwareError::Execution(
                            "missing CinemaCartridgeGpuRunner output".into(),
                        )
                    })?
                    .output_buffer();
                let out_view = self.cinema_out_view.as_ref().ok_or_else(|| {
                    RenderHardwareError::Execution("missing cinema output texture view".into())
                })?;
                self.cinema_unpack_bg =
                    Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("rh_rv_cinema_unpack_bg"),
                        layout: &self.unpack_rgba8_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.bridge_u_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: out_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: full_hdr_stor_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: full_surface_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(out_view),
                            },
                        ],
                    }));
            }
            {
                let bg = self.cinema_unpack_bg.as_ref().ok_or_else(|| {
                    RenderHardwareError::Execution("missing cinema unpack bind group".into())
                })?;
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rh_rv_cinema_unpack_rgba8"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.unpack_rgba8_pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wg8_x, wg8_y, 1);
            }
            passes_active += cine_passes + 1;
            self.last_output = RealVideoOutputKind::CinemaRgba8;
        } else {
            self.last_output = match hdr_tag {
                0 => RealVideoOutputKind::BridgeHdr,
                1 => RealVideoOutputKind::PortraitHdr,
                2 => RealVideoOutputKind::CameraHdr,
                4 | 5 => RealVideoOutputKind::TemporalHdr,
                _ => RealVideoOutputKind::None,
            };
        }

        Ok(passes_active)
    }

    fn output_texture(&self) -> Option<&wgpu::Texture> {
        match self.last_output {
            RealVideoOutputKind::None => None,
            RealVideoOutputKind::BridgeHdr => {
                self.core_targets.as_ref().map(|c| &c.bridge_hdr_tex)
            }
            RealVideoOutputKind::PortraitHdr => {
                self.portrait_targets.as_ref().map(|p| &p.portrait_out_tex)
            }
            RealVideoOutputKind::CameraHdr => self
                .camera_targets
                .as_ref()
                .and_then(|c| c.camera_out_tex.as_ref()),
            RealVideoOutputKind::TemporalHdr => self
                .temporal_runner
                .as_ref()
                .map(TemporalCinemaStabilizerGpuRunner::output_texture),
            RealVideoOutputKind::FusedCineRgba8 => self
                .fused_cine_runner
                .as_ref()
                .map(FusedPixSomaCineGpuRunner::output_texture),
            RealVideoOutputKind::CinemaRgba8 => self.cinema_out_tex.as_ref(),
        }
    }

    fn vram_breakdown(&self) -> RealVideoVramBreakdown {
        let mut bd = RealVideoVramBreakdown {
            uniform_and_dummy_bytes: self.bridge_u_buf.size()
                + self.portrait_u_buf.size()
                + self.camera_u_buf.size()
                + self.dummy_portrait_surfaces_buf.size()
                + self.dummy_pixsoma_surfaces_buf.size()
                + 20, // 1x1 dummy textures: depth(4) + guide(4) + ui_mask(4) + motion(8)
            ..RealVideoVramBreakdown::default()
        };
        if let Some(core) = self.core_targets.as_ref() {
            let px = u64::from(core.width) * u64::from(core.height);
            // bridge_hdr(8) + optional bridge_depth(4)
            bd.bridge_core_bytes = px * if core.bridge_depth_view.is_some() { 12 } else { 8 };
        }
        if let Some(p) = self.portrait_targets.as_ref()
            && let Some(core) = self.core_targets.as_ref()
        {
            let px = u64::from(core.width) * u64::from(core.height);
            // portrait_out(8) + portrait_surfaces_buf(16) = 24 B/px
            bd.portrait_bytes = px * 8 + p.portrait_surfaces_buf.size();
        }
        if let Some(c) = self.camera_targets.as_ref()
            && let Some(core) = self.core_targets.as_ref()
        {
            let px = u64::from(core.width) * u64::from(core.height);
            let q_px = u64::from(c.q_w) * u64::from(c.q_h);
            let m_px = u64::from(c.mask_w) * u64::from(c.mask_h);
            // bridge_guide(4) + optional camera_out(8) + mask_a(q*4) + mask_b(m*4)
            let out_bpp = if c.camera_out_tex.is_some() { 8 } else { 0 };
            bd.camera_bytes = px * (4 + out_bpp) + (q_px + m_px) * 4;
        }
        if self.temporal_motion_view.is_some()
            && let Some(core) = self.core_targets.as_ref()
        {
            let px = u64::from(core.width) * u64::from(core.height);
            bd.temporal_motion_bytes = px * 8;
        }
        if let Some(t) = self.temporal_runner.as_ref() {
            bd.temporal_runner_bytes = t.resident_vram_bytes();
        }
        if let Some(c64) = self.pixsoma_c64_runner.as_ref() {
            bd.pixsoma_c64_runner_bytes = c64.resident_vram_bytes();
        }
        if self.cinema_mask_targets.is_some()
            && let Some(core) = self.core_targets.as_ref()
        {
            let px = u64::from(core.width) * u64::from(core.height);
            // cinema_masked_hdr(8)
            bd.cinema_mask_bytes = px * 8;
        }
        if let Some(ui) = self.pixsoma_ui_mask.as_ref() {
            bd.pixsoma_ui_mask_bytes = ui.vram_bytes;
        }
        if let Some(ps) = self.pixsoma_runner.as_ref() {
            bd.pixsoma_runner_bytes = ps.resident_vram_bytes();
        }
        if let Some(fused) = self.fused_cine_runner.as_ref() {
            bd.fused_cine_bytes = fused.resident_vram_bytes();
        }
        if let Some(cine) = self.cinema_runner.as_ref() {
            let px = u64::from(cine.width()) * u64::from(cine.height());
            let q_px = u64::from(cine.width().div_ceil(4)) * u64::from(cine.height().div_ceil(4));
            bd.cinema_bytes = cine.output_buffer().size() + px * 4 + q_px * 6 * 8;
        }
        bd
    }

    fn vram_bytes(&self) -> u64 {
        self.vram_breakdown().total_bytes()
    }
}

#[derive(Clone, Copy, Debug)]
struct LightTreePreparedBuild {
    leaf_cap: usize,
    levels_count: u32,
    ubo_align: usize,
}

#[derive(Clone, Copy, Debug)]
struct SunNrcFramePlan {
    sample_count: u32,
    effective_query_count: u32,
    blend_weight: f32,
    train_read_idx: usize,
    infer_read_idx: usize,
}

#[derive(Clone, Copy, Debug)]
struct FusedFramePlan {
    tw: u32,
    th: u32,
    wg_x: u32,
    wg_y: u32,
    full_wg_x: u32,
    full_wg_y: u32,
    trace_pixels: usize,
    nrc_samp_count: usize,
    surf_bytes: u64,
    even: bool,
    use_rq: bool,
    enable_restir_di: bool,
    enable_rt_shadows: bool,
    enable_haar_nrc: bool,
    enable_foreplay_denoiser: bool,
    gi_active: bool,
    need_den: bool,
    need_prev_surf: bool,
    use_full_prev: bool,
    sun_bake_on: bool,
    has_relight_splats: bool,
    has_occluders: bool,
    micro_sss_active: bool,
    light_tree_build: Option<LightTreePreparedBuild>,
    sun_nrc_plan: Option<SunNrcFramePlan>,
    sr_prepared: Option<ForeplaySrPreparedDispatch>,
    blit_bg_key: Option<&'static str>,
}

struct FusedFrameRefs<'a> {
    shaders: &'a RayPipelineGpuShaders,
    pool: &'a GpuBufferPool,
    causal_matsynth: &'a CausalMatsynthPipeline,
    static_sun: &'a super::sun_time_bake::StaticSunTier,
    sun_nrc_state: Option<&'a SunNrcPipeState>,
    radiance_cascade: Option<&'a RadianceCascadeTier>,
    rc_ext_bg: Option<&'a wgpu::BindGroup>,
    contact_shadow: Option<&'a ContactShadowSdfPass>,
    cs_ext_bg: Option<&'a wgpu::BindGroup>,
    micro_sss_state: Option<&'a MicroSssPipeState>,
    sr_upscaler: Option<&'a ForeplaySrUpscaler>,
    shader_choice: RayShaderChoice,
}

#[derive(Default)]
struct FusedFrameTimings {
    rt_shadow_pass_ms: f64,
    rt_gi_pass_ms: f64,
    denoiser_encode_ms: f64,
    sun_nrc_ms: f64,
    micro_sss_ms: f64,
}

/// Cursor multiplexing the entire Rays House frame into **one** `wgpu::ComputePass` in production
/// (`gpu_marks == None`), or scoped per-stage `ComputePass`es interleaved with
/// `RayGpuMarks::mark(&mut enc, slot)` when GPU timestamp profiling is enabled.
enum FusedPassHost<'a> {
    Single {
        pass: wgpu::ComputePass<'a>,
        dispatches: &'a mut u32,
    },
    Marked {
        enc: &'a mut wgpu::CommandEncoder,
        marks: &'a mut super::gpu_marks::RayGpuMarks,
        compute_passes: &'a mut u32,
        dispatches: &'a mut u32,
    },
}

impl<'a> FusedPassHost<'a> {
    #[inline]
    fn run_stage<F>(&mut self, label: &'static str, f: F)
    where
        F: for<'p, 'q> FnOnce(&'p mut wgpu::ComputePass<'q>, &'p mut u32),
    {
        match self {
            Self::Single { pass, dispatches } => {
                f(pass, *dispatches);
            }
            Self::Marked {
                enc,
                compute_passes,
                dispatches,
                ..
            } => {
                **compute_passes += 1;
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: None,
                });
                f(&mut pass, *dispatches);
            }
        }
    }

    #[inline]
    fn mark(&mut self, name: &'static str) {
        if let Self::Marked { enc, marks, .. } = self {
            marks.mark(enc, name);
        }
    }
}

fn encode_rays_house_frame_stages(
    host: &mut FusedPassHost<'_>,
    refs: &FusedFrameRefs<'_>,
    plan: &FusedFramePlan,
    timings: &mut FusedFrameTimings,
) {
    let shaders = refs.shaders;
    let pool = refs.pool;

    // 0. Optional GPU LightTree build fused ahead of M2 consumers
    if let Some(lt) = plan.light_tree_build {
        host.run_stage("rh_light_tree_build_pass", |pass, dispatches| {
            pass.set_pipeline(&shaders.light_leaves);
            pass.set_bind_group(0, pool.bind_group("bg_rh_lt_leaves"), &[]);
            let (wx, wy) = compute_2d_dispatch_dims(lt.leaf_cap as u32, 64);
            pass.dispatch_workgroups(wx, wy, 1);
            *dispatches += 1;

            let levels_bg = pool.bind_group("bg_rh_lt_levels");
            pass.set_pipeline(&shaders.light_levels);
            for (i, d) in (0..lt.levels_count).rev().enumerate() {
                let level_len = 1u32 << d;
                pass.set_bind_group(0, levels_bg, &[(i * lt.ubo_align) as u32]);
                let (lwx, lwy) = compute_2d_dispatch_dims(level_len, 64);
                pass.dispatch_workgroups(lwx, lwy, 1);
                *dispatches += 1;
            }
        });
        host.mark("light_tree");
    }

    // 1. Prep + MatSynth Eval + Guide + M1/M2 Direct RT + RelightSplat Direct
    let t_shadow = Instant::now();
    host.run_stage("rh_prep_guide_pass", |pass, dispatches| {
        if plan.use_rq {
            pass.set_pipeline(shaders.prep_rq.as_ref().unwrap());
            pass.set_bind_group(0, pool.bind_group("bg_rh_prep_rq"), &[]);
        } else {
            pass.set_pipeline(&shaders.prep_cwbvh8);
            pass.set_bind_group(0, pool.bind_group("bg_rh_prep_cwbvh8"), &[]);
        }
        pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
        *dispatches += 1;
    });
    host.mark("prep_primary");

    if refs.causal_matsynth.is_active() {
        host.run_stage("cm_eval_pass", |pass, dispatches| {
            if refs
                .causal_matsynth
                .encode_eval_into_pass(pass, pool, plan.tw, plan.th)
            {
                *dispatches += 1;
            }
        });
        host.mark("matsynth_eval");
    }

    if plan.need_den {
        host.run_stage("rh_guide_pass", |pass, dispatches| {
            pass.set_pipeline(&shaders.build_guide);
            pass.set_bind_group(0, pool.bind_group("bg_rh_guide"), &[]);
            pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
            *dispatches += 1;
        });
        host.mark("guide");
    }

    if plan.enable_restir_di {
        let bg_init_key = if plan.even {
            "bg_rh_m2_init_a"
        } else {
            "bg_rh_m2_init_b"
        };
        let bg_vis_key = if plan.use_rq {
            if plan.even {
                "bg_rh_m2_vis_rq_a"
            } else {
                "bg_rh_m2_vis_rq_b"
            }
        } else if plan.even {
            "bg_rh_m2_vis_cwbvh8_a"
        } else {
            "bg_rh_m2_vis_cwbvh8_b"
        };
        let bg_spat_key = if plan.even {
            "bg_rh_m2_spat_a"
        } else {
            "bg_rh_m2_spat_b"
        };
        if plan.sun_bake_on {
            host.run_stage("rh_static_sun_prepass", |pass, dispatches| {
                if refs.static_sun.encode_into_pass(pass, pool, plan.tw, plan.th) {
                    *dispatches += 1;
                }
            });
            host.mark("sun_prepass");
        }
        host.run_stage("rh_m2_restir_di_pass", |pass, dispatches| {
            pass.set_pipeline(if plan.use_full_prev {
                &shaders.m2_init
            } else {
                &shaders.m2_init_packed
            });
            pass.set_bind_group(0, pool.bind_group(bg_init_key), &[]);
            pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
            *dispatches += 1;
        });
        host.mark("m2_init");
        host.run_stage("rh_m2_vis_pass", |pass, dispatches| {
            if plan.use_rq {
                pass.set_pipeline(shaders.m2_vis_rq.as_ref().unwrap());
            } else {
                pass.set_pipeline(&shaders.m2_vis_cwbvh8);
            }
            pass.set_bind_group(0, pool.bind_group(bg_vis_key), &[]);
            pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
            *dispatches += 1;
        });
        host.mark("m2_visibility");
        host.run_stage("rh_m2_spatial_pass", |pass, dispatches| {
            pass.set_pipeline(&shaders.m2_spatial);
            pass.set_bind_group(0, pool.bind_group(bg_spat_key), &[]);
            pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
            *dispatches += 1;
        });
        host.mark("m2_spatial_shade");
    } else if plan.enable_rt_shadows {
        if plan.sun_bake_on {
            host.run_stage("rh_static_sun_prepass", |pass, dispatches| {
                if refs.static_sun.encode_into_pass(pass, pool, plan.tw, plan.th) {
                    *dispatches += 1;
                }
            });
            host.mark("sun_prepass");
        }
        host.run_stage("rh_m1_rt_shadows_pass", |pass, dispatches| {
            if plan.use_rq {
                pass.set_pipeline(shaders.m1_rq.as_ref().unwrap());
                pass.set_bind_group(0, pool.bind_group("bg_rh_m1_rq"), &[]);
            } else {
                pass.set_pipeline(&shaders.m1_cwbvh8);
                pass.set_bind_group(0, pool.bind_group("bg_rh_m1_cwbvh8"), &[]);
            }
            pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
            *dispatches += 1;
        });
        host.mark("m1_shadows");
    } else {
        host.run_stage("rh_seed_denoiser_pass", |pass, dispatches| {
            pass.set_pipeline(&shaders.seed_hdr);
            pass.set_bind_group(0, pool.bind_group("bg_rh_seed_hdr"), &[]);
            pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
            *dispatches += 1;
        });
    }

    if plan.has_relight_splats {
        host.run_stage("rh_relight_splat_direct_pass", |pass, dispatches| {
            pass.set_pipeline(&shaders.relight_splat_direct);
            pass.set_bind_group(0, pool.bind_group("bg_rh_splat_direct"), &[]);
            pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
            *dispatches += 1;
        });
        host.mark("splat_direct");
    }

    if plan.enable_rt_shadows || plan.enable_restir_di {
        timings.rt_shadow_pass_ms = (t_shadow.elapsed().as_secs_f64() * 1000.0).max(1e-6);
    }

    // 2. Milestone 3: 1-Bounce RT GI + ReSTIR PG + Haar-NRC + Sun-NRC + RadianceCascade + ContactShadow
    if plan.gi_active {
        let t_gi = Instant::now();
        host.run_stage("rh_m3_bounce_pass", |pass, dispatches| {
            if plan.use_rq {
                pass.set_pipeline(shaders.m3_bounce_rq.as_ref().unwrap());
                pass.set_bind_group(0, pool.bind_group("bg_rh_m3_bounce_rq"), &[]);
            } else {
                pass.set_pipeline(&shaders.m3_bounce_cwbvh8);
                pass.set_bind_group(0, pool.bind_group("bg_rh_m3_bounce_cwbvh8"), &[]);
            }
            pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
            *dispatches += 1;
        });
        host.mark("m3_bounce_trace");

        host.run_stage("rh_m3_shade_pass", |pass, dispatches| {
            if plan.use_rq {
                pass.set_pipeline(shaders.m3_shade_rq.as_ref().unwrap());
                pass.set_bind_group(0, pool.bind_group("bg_rh_m3_shade_rq"), &[]);
            } else {
                pass.set_pipeline(&shaders.m3_shade_cwbvh8);
                pass.set_bind_group(0, pool.bind_group("bg_rh_m3_shade_cwbvh8"), &[]);
            }
            pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
            *dispatches += 1;
        });
        host.mark("m3_bounce_shade");

        if plan.enable_haar_nrc {
            let (n_wx, n_wy) = compute_2d_dispatch_dims(plan.trace_pixels as u32, 64);
            let samp_wg = (plan.nrc_samp_count as u32).div_ceil(64).max(1);
            let pack_wg = (NRC_PACKED_FP16_WORDS as u32).div_ceil(64);
            host.run_stage("rh_m3_haar_nrc_prep_pass", |pass, dispatches| {
                pass.set_pipeline(&shaders.nrc_prep);
                pass.set_bind_group(0, pool.bind_group("bg_rh_nrc_prep"), &[]);
                pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
                *dispatches += 1;
            });
            host.mark("nrc_prep");

            host.run_stage("rh_m3_haar_nrc_train_pass", |pass, dispatches| {
                let train_bg = pool.bind_group("bg_rh_nrc_train");
                pass.set_pipeline(&shaders.nrc_train_grad);
                pass.set_bind_group(0, train_bg, &[]);
                pass.dispatch_workgroups(samp_wg, 1, 1);

                pass.set_pipeline(&shaders.nrc_train_hash);
                pass.set_bind_group(0, train_bg, &[]);
                pass.dispatch_workgroups(4, 1, 1);

                pass.set_pipeline(&shaders.nrc_train_sgd);
                pass.set_bind_group(0, train_bg, &[]);
                pass.dispatch_workgroups(pack_wg, 1, 1);
                *dispatches += 3;
            });
            host.mark("nrc_train");

            host.run_stage("rh_m3_haar_nrc_infer_pass", |pass, dispatches| {
                pass.set_pipeline(match refs.shader_choice.nrc_infer {
                    NrcInferShader::Arrayed => &shaders.nrc_infer_arrayed,
                    NrcInferShader::Unrolled => &shaders.nrc_infer,
                    NrcInferShader::UnrolledVec4 => &shaders.nrc_infer_vec4,
                });
                pass.set_bind_group(0, pool.bind_group("bg_rh_nrc_infer"), &[]);
                pass.dispatch_workgroups(n_wx, n_wy, 1);
                *dispatches += 1;
            });
            host.mark("nrc_infer");
        }

        if let (Some(sn_plan), Some(st)) = (plan.sun_nrc_plan, refs.sun_nrc_state) {
            let t_sn_enc = Instant::now();
            host.run_stage("rh_sun_nrc_pass", |pass, dispatches| {
                pass.set_pipeline(&st.prep_pipe);
                pass.set_bind_group(0, st.prep_bg.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups(
                    sn_plan
                        .sample_count
                        .max(sn_plan.effective_query_count)
                        .div_ceil(64)
                        .max(1),
                    1,
                    1,
                );
                *dispatches += 1;

                if sn_plan.sample_count > 0 {
                    st.runner.encode_train_step_into_pass(
                        pass,
                        sn_plan.train_read_idx,
                        sn_plan.sample_count,
                    );
                    *dispatches += 4;
                }
                if sn_plan.blend_weight > 0.0 {
                    st.runner.encode_infer_into_pass(
                        pass,
                        sn_plan.infer_read_idx,
                        sn_plan.effective_query_count,
                    );
                    *dispatches += 1;

                    pass.set_pipeline(&st.blend_pipe);
                    pass.set_bind_group(0, st.blend_bg.as_ref().unwrap(), &[]);
                    pass.dispatch_workgroups(plan.tw.div_ceil(8), plan.th.div_ceil(8), 1);
                    *dispatches += 1;
                }
            });
            host.mark("sun_nrc");
            timings.sun_nrc_ms += t_sn_enc.elapsed().as_secs_f64() * 1000.0;
        }

        if let (Some(rc), Some(rc_bg)) = (refs.radiance_cascade, refs.rc_ext_bg) {
            host.run_stage("cs_radiance_cascade_tier_pass", |pass, dispatches| {
                rc.encode_bound_packed_into_pass(pass, rc_bg, plan.tw, plan.th);
                *dispatches += 1;
            });
            host.mark("radiance_cascade");
        }

        if plan.has_occluders
            && let (Some(cs_pass), Some(cs_bg)) = (refs.contact_shadow, refs.cs_ext_bg)
        {
            host.run_stage("cs_contact_shadow_sdf_pass", |pass, dispatches| {
                cs_pass.encode_bound_packed_into_pass(pass, cs_bg, plan.tw, plan.th);
                *dispatches += 1;
            });
            host.mark("contact_shadows");
        }

        if plan.has_relight_splats {
            host.run_stage("rh_relight_splat_bounce_pass", |pass, dispatches| {
                pass.set_pipeline(&shaders.relight_splat_bounce);
                pass.set_bind_group(0, pool.bind_group("bg_rh_splat_bounce"), &[]);
                pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
                *dispatches += 1;
            });
            host.mark("splat_bounce");
        }

        host.run_stage("rh_m3_combine_gi_pass", |pass, dispatches| {
            pass.set_pipeline(&shaders.combine_gi);
            pass.set_bind_group(0, pool.bind_group("bg_rh_combine_gi"), &[]);
            pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
            *dispatches += 1;
        });
        host.mark("combine_gi");
        timings.rt_gi_pass_ms = (t_gi.elapsed().as_secs_f64() * 1000.0).max(1e-6);
    }

    // 3. MatSynth Shade + ForeplayDenoiser + Resolve + MicroSSS + Feedback + PrevSurf + ForeplaySR + Blit
    let t_den = Instant::now();
    if refs.causal_matsynth.is_active() {
        host.run_stage("cm_shade_pass", |pass, dispatches| {
            if refs
                .causal_matsynth
                .encode_shade_into_pass(pass, pool, plan.tw, plan.th)
            {
                *dispatches += 1;
            }
        });
        host.mark("matsynth_shade");
    }

    if plan.enable_foreplay_denoiser {
        let bg_dt = if plan.even {
            "bg_rh_den_temp_a"
        } else {
            "bg_rh_den_temp_b"
        };
        let bg_du = if plan.even {
            "bg_rh_den_unet_a"
        } else {
            "bg_rh_den_unet_b"
        };
        host.run_stage("rh_foreplay_denoiser_pass", |pass, dispatches| {
            pass.set_pipeline(&shaders.denoiser_temp);
            pass.set_bind_group(0, pool.bind_group(bg_dt), &[]);
            pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
            *dispatches += 1;
        });
        host.mark("denoiser_temporal");

        host.run_stage("rh_foreplay_denoiser_unet_pass", |pass, dispatches| {
            pass.set_pipeline(if refs.shader_choice.denoiser_unet_unrolled {
                &shaders.denoiser_unet_unrolled
            } else {
                &shaders.denoiser_unet
            });
            pass.set_bind_group(0, pool.bind_group(bg_du), &[]);
            pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
            *dispatches += 1;
        });
        host.mark("denoiser_unet");
    }

    host.run_stage("rh_resolve_trace_hdr_pass", |pass, dispatches| {
        pass.set_pipeline(&shaders.resolve_hdr);
        pass.set_bind_group(0, pool.bind_group("bg_rh_resolve_hdr"), &[]);
        pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
        *dispatches += 1;
    });
    host.mark("resolve_trace_hdr");

    if plan.micro_sss_active
        && let Some(st) = refs.micro_sss_state
    {
        let t_sss_enc = Instant::now();
        host.run_stage("rh_micro_sss_pass", |pass, dispatches| {
            pass.set_pipeline(&st.pipeline);
            pass.set_bind_group(0, st.bind_group.as_ref().expect("bg_rh_micro_sss"), &[]);
            pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
            *dispatches += 1;
        });
        host.mark("micro_sss");
        timings.micro_sss_ms += t_sss_enc.elapsed().as_secs_f64() * 1000.0;
    }

    if refs.causal_matsynth.needs_radiative_feedback() {
        host.run_stage("cm_radiative_feedback_pass", |pass, dispatches| {
            *dispatches += refs
                .causal_matsynth
                .encode_radiative_feedback_into_pass(pass, pool, plan.tw, plan.th);
        });
        host.mark("matsynth_feedback");
    }

    if plan.need_prev_surf && !plan.use_full_prev {
        host.run_stage("rh_pack_prev_surf_pass", |pass, dispatches| {
            pass.set_pipeline(&shaders.pack_prev_surf);
            pass.set_bind_group(0, pool.bind_group("bg_rh_pack_prev_surf"), &[]);
            pass.dispatch_workgroups(plan.wg_x, plan.wg_y, 1);
            *dispatches += 1;
        });
        host.mark("copy_prev_surface");
    } else if plan.need_prev_surf {
        let (cx, cy) = compute_2d_dispatch_dims((plan.surf_bytes / 16) as u32, 256);
        host.run_stage("rh_copy_prev_surf_pass", |pass, dispatches| {
            pass.set_pipeline(&shaders.copy_vec4);
            pass.set_bind_group(0, pool.bind_group("bg_rh_copy_prev_surf"), &[]);
            pass.dispatch_workgroups(cx, cy, 1);
            *dispatches += 1;
        });
        host.mark("copy_prev_surface");
    }

    if let (Some(sr_prep), Some(sr)) = (plan.sr_prepared, refs.sr_upscaler) {
        host.run_stage("rh_foreplay_sr_pass", |pass, dispatches| {
            sr.encode_prepared_into_pass(pass, sr_prep);
            *dispatches += 2;
        });
        host.mark("upscale_sr_and_gap");
    }

    host.run_stage("rh_blit_final_pass", |pass, dispatches| {
        pass.set_pipeline(&shaders.blit_final);
        if let Some(blit_key) = plan.blit_bg_key {
            pass.set_bind_group(0, pool.bind_group(blit_key), &[]);
        } else {
            let sss_bg = refs
                .micro_sss_state
                .and_then(|s| s.blit_direct_bg.as_ref())
                .expect("bg_rh_blit_direct_sss");
            pass.set_bind_group(0, sss_bg, &[]);
        }
        pass.dispatch_workgroups(plan.full_wg_x, plan.full_wg_y, 1);
        *dispatches += 1;
    });
    host.mark("blit_final");

    timings.denoiser_encode_ms = t_den.elapsed().as_secs_f64() * 1000.0;
}

#[derive(Debug)]
pub struct RayPipeline {
    contract: GpuSceneContract,
    shaders: Option<Arc<RayPipelineGpuShaders>>,
    pool: GpuBufferPool,
    // Incremental scene sync state (O(1) key lookup + zero steady-state scratch allocations)
    mesh_by_hash: HashMap<u64, MeshId>,
    mat_by_hash: HashMap<u64, MaterialId>,
    draw_instance_map: HashMap<u64, InstanceId>,
    scratch_desired_instances: HashMap<u64, InstanceId>,
    mm_instance_ids: Vec<Vec<InstanceId>>,
    light_ids: Vec<(LightId, RaysHouseLight)>,
    scratch_combustion_lights: Vec<RaysHouseLight>,
    scratch_sdf_occs: Vec<GpuSdfOccluder>,
    last_synced_versions: SceneDirtyState,
    last_synced_rq_versions: SceneDirtyState,
    cached_snapshot: GpuSceneSnapshot,
    cached_light_tree_leaf_cap: u32,
    last_light_tree_version: u64,
    // Hardware WgpuRayQuery AS cache (0 steady-state rebuilds)
    rq_blas: Vec<Option<RqBlasEntry>>,
    rq_tlas: Option<wgpu::Tlas>,
    rq_tlas_cap: u32,
    rq_tlas_gen: u64,
    // Composable M3 sub-engines
    radiance_cascade: Option<RadianceCascadeTier>,
    rc_ext_bg: Option<wgpu::BindGroup>,
    rc_ext_bg_table: FixedBindingTable<1>,
    contact_shadow: Option<ContactShadowSdfPass>,
    cs_ext_bg: Option<wgpu::BindGroup>,
    cs_ext_bg_table: FixedBindingTable<2>,
    nrc_seed: HaarNrcEngine,
    nrc_initialized: bool,
    denoiser_lut: ReflectanceTable16x16,
    denoiser_qw: QuantizedConv3x3UniformWeights,
    custom_denoiser_qw: Option<QuantizedConv3x3UniformWeights>,
    denoiser_static_uploaded: bool,
    sr_upscaler: Option<ForeplaySrUpscaler>,
    causal_matsynth: CausalMatsynthPipeline,
    static_sun: super::sun_time_bake::StaticSunTier,
    /// Draw items (stable keys) that are inside the attached sun bake: the ones present and
    /// still when the grid was attached, minus any that moved since. `None` = capture on the
    /// next scene sync.
    sun_baked_keys: Option<std::collections::HashSet<u64>>,
    combustion_light_ids: Vec<(LightId, RaysHouseLight)>,
    last_combustion_light_count: u32,
    relight_splats: Vec<RelightableCausalSplat48>,
    relight_splat_bvh_nodes: Vec<Cwbvh8Node>,
    relight_splats_reordered: Vec<RelightableCausalSplat48>,
    relight_splat_count: u32,
    relight_splat_bvh_node_count: u32,
    relight_splats_dirty: bool,
    relight_splats_placeholders_init: bool,
    // Temporal history state
    prev_trace_dims: (u32, u32),
    ray_frame_index: u32,
    prev_cam: Option<PerspectiveCamera3D>,
    prev_jitter: [f32; 2],
    last_dgf_cluster_count: u32,
    last_blas_rebuilt: bool,
    last_tlas_updated: bool,
    has_moving_caster: bool,
    /// Some instance is missing from the static-sun bake (flag bit 512 in the uniforms).
    has_sun_dynamic: bool,
    /// Optional per-stage GPU timestamps (diagnostics; off by default).
    gpu_marks: Option<super::gpu_marks::RayGpuMarks>,
    /// Which Haar-NRC inference shader runs (A/B checks).
    shader_choice: RayShaderChoice,
    /// Opt-in live `Sun-NRC v2` time-of-day diffuse-bounce cache (default `false`).
    sun_nrc_enabled: bool,
    sun_nrc_samples_trained: u64,
    sun_nrc_last_loss: Option<f32>,
    sun_nrc_state: Option<Box<SunNrcPipeState>>,
    /// Opt-in dual-lobe Burley micro-SSS, cavity AO, and clearcoat/sheen parameters
    /// (default `strength == 0.0`: zero GPU cost and bit-exact disabled parity).
    micro_sss_params: MicroSssParams,
    micro_sss_state: Option<Box<MicroSssPipeState>>,
    /// Opt-in zero-readback real-video post-lighting chain configuration (default disabled:
    /// zero GPU allocations and 100% bit-exact baseline parity).
    real_video_post_config: RealVideoPostConfig,
    real_video_post_state: Option<Box<RealVideoPostPipeState>>,
    /// Deferred flag set by [`Self::reset_temporal_history`] so retained `PixSomaV2GpuRunner`
    /// streaming temporal buffers are cleared via `reset_temporal(queue)` before next inference.
    pixsoma_temporal_reset_pending: bool,
    /// Opt-in bounded-VRAM demand-paging geometry fault ring (`None` by default, 0 overhead).
    geometry_fault_ring: Option<SceneFaultRingBridge>,
    /// Share of the pixels that trace rays each frame (`None` = all).
    sample_window: Option<super::future_light::SampleWindow>,
    /// Reject history that belonged to another surface.
    per_pixel_history: bool,
    /// Bumped when this pipeline moves to another renderer, so bind groups that hold the old
    /// renderer's buffers are rebuilt.
    external_epoch: u64,
    pg_cells_initialized: bool,
    light_tree_ready: bool,
    rc_dummy_initialized: bool,
    scene_placeholders_initialized: bool,
    nrc_uniforms_ready: bool,
    last_fusion_stats: RayPipelinePassFusionStats,
}

impl Default for RayPipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl RayPipeline {
    /// Construct an empty `RayPipeline` (GPU shaders/buffers initialize lazily on first hardware run).
    #[must_use]
    pub fn new() -> Self {
        Self {
            contract: GpuSceneContract::new(),
            shaders: None,
            pool: GpuBufferPool::new(),
            mesh_by_hash: HashMap::new(),
            mat_by_hash: HashMap::new(),
            draw_instance_map: HashMap::new(),
            scratch_desired_instances: HashMap::new(),
            mm_instance_ids: Vec::new(),
            light_ids: Vec::new(),
            scratch_combustion_lights: Vec::new(),
            scratch_sdf_occs: Vec::new(),
            last_synced_versions: SceneDirtyState::default(),
            last_synced_rq_versions: SceneDirtyState::default(),
            cached_snapshot: GpuSceneSnapshot::default(),
            cached_light_tree_leaf_cap: 1,
            last_light_tree_version: 0,
            rq_blas: Vec::new(),
            rq_tlas: None,
            rq_tlas_cap: 0,
            rq_tlas_gen: 0,
            radiance_cascade: None,
            rc_ext_bg: None,
            rc_ext_bg_table: FixedBindingTable::new(),
            contact_shadow: None,
            cs_ext_bg: None,
            cs_ext_bg_table: FixedBindingTable::new(),
            nrc_seed: HaarNrcEngine::default_with_ambient([0.005, 0.005, 0.005]),
            nrc_initialized: false,
            denoiser_lut: ReflectanceTable16x16::precompute(),
            denoiser_qw: QuantizedConv3x3UniformWeights::bilateral_unet_default(),
            custom_denoiser_qw: None,
            denoiser_static_uploaded: false,
            sr_upscaler: None,
            causal_matsynth: CausalMatsynthPipeline::new(),
            static_sun: super::sun_time_bake::StaticSunTier::default(),
            sun_baked_keys: None,
            combustion_light_ids: Vec::new(),
            last_combustion_light_count: 0,
            relight_splats: Vec::new(),
            relight_splat_bvh_nodes: Vec::new(),
            relight_splats_reordered: Vec::new(),
            relight_splat_count: 0,
            relight_splat_bvh_node_count: 0,
            relight_splats_dirty: false,
            relight_splats_placeholders_init: false,
            prev_trace_dims: (0, 0),
            ray_frame_index: 0,
            prev_cam: None,
            prev_jitter: [0.0, 0.0],
            last_dgf_cluster_count: 0,
            last_blas_rebuilt: false,
            last_tlas_updated: false,
            has_moving_caster: false,
            has_sun_dynamic: false,
            gpu_marks: None,
            shader_choice: RayShaderChoice::default(),
            sun_nrc_enabled: false,
            sun_nrc_samples_trained: 0,
            sun_nrc_last_loss: None,
            sun_nrc_state: None,
            micro_sss_params: MicroSssParams::default(),
            micro_sss_state: None,
            real_video_post_config: real_video_post_config_from_env(),
            real_video_post_state: None,
            pixsoma_temporal_reset_pending: false,
            geometry_fault_ring: None,
            sample_window: None,
            per_pixel_history: true,
            external_epoch: 0,
            pg_cells_initialized: false,
            light_tree_ready: false,
            rc_dummy_initialized: false,
            scene_placeholders_initialized: false,
            nrc_uniforms_ready: false,
            last_fusion_stats: RayPipelinePassFusionStats::default(),
        }
    }

    /// Pass-fusion telemetry (command encoders, compute passes, dispatches, queue submits)
    /// recorded on the most recent [`Self::execute_pre_tonemap`] frame.
    #[inline]
    #[must_use]
    pub const fn last_frame_fusion_stats(&self) -> RayPipelinePassFusionStats {
        self.last_fusion_stats
    }

    /// Borrow the underlying incremental [`GpuSceneContract`].
    #[inline]
    #[must_use]
    pub const fn contract(&self) -> &GpuSceneContract {
        &self.contract
    }

    /// Hot-load trained or custom `.fprd` [`ForeplayDenoiserWeights`] into `rh_denoiser_unet`
    /// for the next and subsequent [`Self::execute_pre_tonemap`] frames with zero steady-state allocations.
    pub fn set_denoiser_weights(&mut self, weights: &ForeplayDenoiserWeights) {
        let qw = weights.to_uniform_weights();
        self.custom_denoiser_qw = Some(qw);
        self.denoiser_qw = qw;
        self.denoiser_static_uploaded = false;
    }

    /// Store live advected [`RelightableCausalSplat48`]s on `RayPipeline`, build their 8-wide
    /// `Cwbvh8` BVH8, and wire them into BVH8 shadow + bounce + Layer-1 splatting inside
    /// [`Self::execute_pre_tonemap`].
    pub fn set_relightable_causal_splats(&mut self, splats: Vec<RelightableCausalSplat48>) {
        let (bvh_nodes, reordered) = build_relightable_splat_cwbvh8(&splats);
        self.relight_splat_count = reordered.len() as u32;
        self.relight_splat_bvh_node_count = bvh_nodes.len() as u32;
        self.relight_splat_bvh_nodes = bvh_nodes;
        self.relight_splats_reordered = reordered;
        self.relight_splats = splats;
        self.relight_splats_dirty = true;
    }

    /// Inspect currently attached [`RelightableCausalSplat48`]s.
    #[inline]
    #[must_use]
    pub fn relightable_causal_splats(&self) -> &[RelightableCausalSplat48] {
        &self.relight_splats
    }

    /// Mirror attached [`RelightableCausalSplat48`]s into a [`Cwbvh8ComputeBackend`] BVH8.
    pub fn sync_relightable_splats_to_backend(
        &self,
        backend: &mut Cwbvh8ComputeBackend,
    ) -> Result<BackendSyncStats, RayBackendError> {
        backend.sync_relightable_causal_splats(&self.relight_splats)
    }

    /// Attach or replace the Causal Matsynth scene (`MatsynthCausalTile`s, `WorldFieldCell32`s,
    /// `ResponseCardGpu128`s, and `ClusterProjectionDelta`s) for GPU evaluation & radiative feedback.
    pub fn set_causal_matsynth_scene(&mut self, scene: CausalMatsynthScene) {
        self.causal_matsynth.set_scene(scene);
    }

    /// Attach Gaussian relief for one tile. Macro geometry supplies visibility and ray tracing.
    /// The unified renderer publishes accepted 1:1 intersections to its resolved scene depth.
    pub fn set_causal_matsynth_gaussian_scene(
        &mut self,
        scene: CausalMatsynthScene,
        tile_index: u32,
        max_lobes: usize,
    ) -> bool {
        self.causal_matsynth
            .set_gaussian_scene(scene, tile_index, max_lobes)
    }

    /// Compare a rock's fitted Gaussian relief with its MatSynth source before using it.
    pub fn set_rock_matsynth_relief_scene(
        &mut self,
        scene: CausalMatsynthScene,
        tile_index: u32,
        max_lobes: usize,
        max_rms_error_m: f32,
    ) -> Option<super::causal_matsynth::rock_material::RockReliefFit> {
        self.causal_matsynth
            .set_rock_relief_scene(scene, tile_index, max_lobes, max_rms_error_m)
    }

    /// Convenience helper to attach Causal Matsynth tiles, cells, and deformation deltas.
    pub fn set_causal_tiles(
        &mut self,
        tiles: Vec<MatsynthCausalTile>,
        cells: Vec<WorldFieldCell32>,
        deltas: Vec<ClusterProjectionDelta>,
    ) {
        self.causal_matsynth
            .set_scene(CausalMatsynthScene::new(tiles, cells, deltas));
    }

    /// Update only the `WorldFieldCell32` and `ClusterProjectionDelta` buffers.
    pub fn update_causal_cells(
        &mut self,
        cells: Vec<WorldFieldCell32>,
        deltas: Vec<ClusterProjectionDelta>,
    ) {
        self.causal_matsynth.update_cells_and_deltas(cells, deltas);
    }

    /// Detach any active Causal Matsynth scene.
    /// Attach a baked [`super::sun_time_bake::StaticSunGrid`]: static receivers at least
    /// `far_dist` metres from the camera take the sun's shadow from the bake (zero rays) in
    /// the M1 shadow pass; nearer pixels, moving-caster receivers and every other light keep
    /// exact shadow rays. `dec`/`hour` are the sun's declination and hour angle (radians); the
    /// scene's directional light must point along `-grid.sun_dir(dec, hour)` to use the bake.
    ///
    /// The draw items present (and not moving) at the next frame are taken to be the baked
    /// geometry. Draw items added later, and baked ones once they move, become sun-dynamic
    /// ([`super::INSTANCE_FLAG_SUN_DYNAMIC`]): they keep shadow rays as receivers and cast
    /// shadows onto baked receivers through one extra shadow ray restricted to them (TLAS mask
    /// [`super::TLAS_MASK_SUN_DYNAMIC`]). A baked caster that moves leaves its baked shadow
    /// behind until the grid is re-baked. Works in M1 and in M2 (ReSTIR DI).
    pub fn set_static_sun_grid(
        &mut self,
        grid: super::sun_time_bake::StaticSunGrid,
        dec: f32,
        hour: f32,
        far_dist: f32,
    ) {
        self.static_sun.set(grid, dec, hour, far_dist);
        self.sun_baked_keys = None;
    }

    /// Move the sun along its path (no re-bake).
    pub fn set_static_sun_time(&mut self, dec: f32, hour: f32) {
        self.static_sun.set_time(dec, hour);
    }

    /// Unit direction to the sun for the attached grid's current time.
    #[must_use]
    pub fn static_sun_dir(&self) -> Option<Vec3> {
        self.static_sun.sun_dir()
    }

    /// Drop the static-sun bake (back to shadow rays everywhere).
    /// Switch per-stage GPU timestamps on or off. Returns whether they are on (they stay
    /// off when the device lacks `TIMESTAMP_QUERY_INSIDE_ENCODERS`).
    pub fn set_gpu_marks(&mut self, device: &wgpu::Device, on: bool) -> bool {
        if !on {
            self.gpu_marks = None;
        } else if self.gpu_marks.is_none() {
            self.gpu_marks = super::gpu_marks::RayGpuMarks::new(device);
        }
        self.gpu_marks.is_some()
    }

    /// Choose the Haar-NRC inference shader (default [`NrcInferShader::Unrolled`]). All compute
    /// the same network; they differ in speed and float rounding. For A/B checks.
    pub fn set_nrc_infer_shader(&mut self, shader: NrcInferShader) {
        self.shader_choice.nrc_infer = shader;
    }

    /// Choose every shader variant at once (A/B checks).
    pub fn set_shader_choice(&mut self, choice: RayShaderChoice) {
        self.shader_choice = choice;
    }

    #[must_use]
    pub fn shader_choice(&self) -> RayShaderChoice {
        self.shader_choice
    }

    /// Enable or disable the opt-in live `Sun-NRC v2` dynamic time-of-day diffuse-bounce cache
    /// (default `false`). When disabled, zero `Sun-NRC` GPU buffers, shaders, or passes run and
    /// rendered output is bit-for-bit identical to baseline. Active whenever `gi_active` is true
    /// (`enable_rt_gi_bounce`, `enable_haar_nrc`, or `enable_restir_pg`).
    ///
    /// Disabling after a session intentionally retains the lazy `SunNrcPipeState` allocation (and
    /// learned weights/hash memory) so toggling back on incurs zero reallocation or shader
    /// recompile; retained bytes remain accounted for in `rt_vram_bytes` until this pipeline is
    /// dropped.
    pub fn set_sun_nrc_enabled(&mut self, enabled: bool) {
        self.sun_nrc_enabled = enabled;
    }

    /// Configure the opt-in [`super::denoiser::WGSL_MICRO_SSS_PASS`] post-lighting pass (default
    /// [`MicroSssParams::disabled`] with `strength == 0.0`).
    ///
    /// When `params.strength <= 0.0` (or non-finite), dispatch is skipped completely with zero
    /// GPU cost and bit-exact disabled parity.
    pub fn set_micro_sss_params(&mut self, params: MicroSssParams) {
        self.micro_sss_params = params;
    }

    /// Read the currently configured opt-in [`MicroSssParams`].
    #[inline]
    #[must_use]
    pub const fn micro_sss_params(&self) -> MicroSssParams {
        self.micro_sss_params
    }

    /// Configure the opt-in zero-readback real-video post-lighting chain (`PortraitRealism`,
    /// `RealVideoCamera`, `PixSoma-Cine v2`, `FPCINE01`, `CLOB` v2).
    ///
    /// Default is disabled (`enabled == false`), preserving bit-exact baseline lighting outputs
    /// with zero GPU allocations.
    pub fn set_real_video_post_config(&mut self, config: RealVideoPostConfig) {
        self.real_video_post_config = config;
        if !self.real_video_post_config.has_active_stage() {
            if let Some(st) = self.real_video_post_state.as_mut() {
                st.last_output = RealVideoOutputKind::None;
            }
        }
    }

    /// Inspect the currently configured [`RealVideoPostConfig`].
    #[inline]
    #[must_use]
    pub fn real_video_post_config(&self) -> &RealVideoPostConfig {
        &self.real_video_post_config
    }

    /// Opt in to a bounded-VRAM [`SceneFaultRingBridge`] for demand-paged geometry streaming
    /// (`None` by default for zero overhead when unused).
    pub fn enable_geometry_fault_ring(
        &mut self,
        config: FaultBridgeConfig,
        vram_budget_bytes: Option<u64>,
        max_queued_faults: Option<usize>,
    ) {
        let mut ring = SceneFaultRingBridge::new(config);
        if let Some(budget) = vram_budget_bytes {
            ring = ring.with_vram_budget(budget);
        }
        if let Some(cap) = max_queued_faults {
            ring = ring.with_max_queued_faults(cap);
        }
        self.geometry_fault_ring = Some(ring);
    }

    /// Disable and drop the opt-in [`SceneFaultRingBridge`].
    pub fn disable_geometry_fault_ring(&mut self) {
        self.geometry_fault_ring = None;
    }

    /// Borrow the opt-in [`SceneFaultRingBridge`] if enabled.
    #[inline]
    #[must_use]
    pub fn geometry_fault_ring(&self) -> Option<&SceneFaultRingBridge> {
        self.geometry_fault_ring.as_ref()
    }

    /// Mutably borrow the opt-in [`SceneFaultRingBridge`] if enabled.
    #[inline]
    #[must_use]
    pub fn geometry_fault_ring_mut(&mut self) -> Option<&mut SceneFaultRingBridge> {
        self.geometry_fault_ring.as_mut()
    }

    /// Snapshot explicit [`SceneFaultRingStats`] if the geometry fault ring is enabled.
    #[inline]
    #[must_use]
    pub fn geometry_fault_ring_stats(&self) -> Option<SceneFaultRingStats> {
        self.geometry_fault_ring
            .as_ref()
            .map(SceneFaultRingBridge::stats)
    }

    /// Validate and install a `5,472 B` `PixSoma-Cine v2` weight payload onto
    /// `self.real_video_post_config.pixsoma_weights` atomically via
    /// [`PixSomaV2Weights::from_bytes`]. On error, leaves existing config unchanged.
    pub fn set_pixsoma_weights_bytes(&mut self, bytes: &[u8]) -> Result<(), PixSomaV2WeightsError> {
        let next = self
            .real_video_post_config
            .clone()
            .with_pixsoma_weights_bytes(bytes)?;
        self.real_video_post_config = next;
        Ok(())
    }

    /// Read, validate (`5,472 B` via [`PixSomaV2Weights::from_bytes`]), and install a
    /// `PixSoma-Cine v2` weight file onto `self.real_video_post_config.pixsoma_weights`
    /// atomically. On error, leaves existing config unchanged.
    pub fn load_pixsoma_weights_file(
        &mut self,
        path: impl AsRef<std::path::Path>,
    ) -> Result<(), RenderHardwareError> {
        let next = self
            .real_video_post_config
            .clone()
            .load_pixsoma_weights_file(path)?;
        self.real_video_post_config = next;
        Ok(())
    }

    /// Borrow the resident GPU output texture (`TEXTURE_BINDING | STORAGE_BINDING | COPY_SRC`)
    /// produced by the opt-in real-video post-lighting chain on the last frame for zero-readback
    /// presentation (`None` when disabled or not yet dispatched).
    #[must_use]
    pub fn real_video_output_texture(&self) -> Option<&wgpu::Texture> {
        if !self.real_video_post_config.has_active_stage() {
            return None;
        }
        self.real_video_post_state
            .as_ref()
            .and_then(|st| st.output_texture())
    }

    /// Upload an explicit per-pixel lock mask (`mask[i] != 0` locks pixel `i`) into the live
    /// micro-SSS `@binding(3)` buffer so HUD, logo, and signage callers can lock pixels without
    /// setting per-mesh `SURFACE_FLAG_LOCKED_TEXT_OR_UI` flags.
    ///
    /// Strictly bounds-checked and non-panicking: returns `false` and gracefully no-ops when
    /// micro-SSS is disabled (`strength <= 0.0` or non-finite), GPU buffers have not been
    /// initialized by a frame yet, or `mask.len()` does not match the live trace buffer
    /// dimensions (`tw * th`).
    pub fn set_micro_sss_text_mask(&mut self, queue: &wgpu::Queue, mask: &[u32]) -> bool {
        if !(self.micro_sss_params.strength.is_finite() && self.micro_sss_params.strength > 0.0) {
            return false;
        }
        let Some(st) = self.micro_sss_state.as_ref() else {
            return false;
        };
        st.upload_text_mask(queue, mask)
    }

    /// Whether opt-in `Sun-NRC v2` is enabled on this pipeline.
    #[inline]
    #[must_use]
    pub const fn sun_nrc_enabled(&self) -> bool {
        self.sun_nrc_enabled
    }

    /// Cumulative sparse sample slots submitted to `Sun-NRC v2` GPU training.
    #[inline]
    #[must_use]
    pub const fn sun_nrc_samples_trained(&self) -> u64 {
        self.sun_nrc_samples_trained
    }

    /// Last `Sun-NRC v2` training loss captured via [`Self::inspect_sun_nrc_for_test`].
    /// Always `None` unless explicitly inspected so steady-state frames stay readback-free.
    #[inline]
    #[must_use]
    pub const fn sun_nrc_last_loss(&self) -> Option<f32> {
        self.sun_nrc_last_loss
    }

    /// Number of sun-angle jumps past [`super::sun_nrc::SUN_NRC_SUN_JUMP_COS`] detected by
    /// the resident `Sun-NRC v2` runner.
    #[inline]
    #[must_use]
    pub fn sun_nrc_jumps_detected(&self) -> u32 {
        self.sun_nrc_state
            .as_ref()
            .map_or(0, |s| s.runner.sun_jumps_detected)
    }

    /// Explicit blocking inspection helper for tests/tools only (never called during
    /// [`Self::execute_pre_tonemap`]). Reads GPU `Sun-NRC v2` weights, hash snapshot, and
    /// last loss, updating [`Self::sun_nrc_last_loss`].
    pub fn inspect_sun_nrc_for_test(
        &mut self,
        queue: &wgpu::Queue,
    ) -> Option<SunNrcGpuTestSnapshot> {
        let st = self.sun_nrc_state.as_ref()?;
        let snap = st.runner.sync_to_cpu_for_test(queue);
        self.sun_nrc_last_loss = Some(snap.last_loss);
        Some(snap)
    }

    /// Whether the unified renderer must run its own lighting passes: Rays House leaves some
    /// surface pixels to them (neither ReSTIR DI nor RT shadows), a full-frame reader is active,
    /// or the `raster_lighting` switch is on.
    #[must_use]
    pub fn needs_raster_lighting(&self, cfg: &crate::unified_pipeline::UnifiedRayConfig) -> bool {
        self.shader_choice.raster_lighting
            || self.needs_full_rays_surface()
            || !(cfg.enable_restir_di || cfg.enable_rt_shadows)
    }

    /// Whether the unified renderer must pack every full-resolution pixel: the full-pack switch
    /// is on, Causal Matsynth's Gaussian depth resolve reads the whole surface buffer, or the
    /// opt-in real-video post-lighting chain reads full-resolution surfaces.
    #[must_use]
    pub fn needs_full_rays_surface(&self) -> bool {
        self.shader_choice.full_surface_pack
            || self.causal_matsynth.is_active()
            || self.real_video_post_config.has_active_stage()
    }

    /// Read the last frame's per-stage GPU times. Waits for the GPU.
    pub fn read_gpu_marks(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<super::gpu_marks::RayGpuFrameMarks> {
        self.gpu_marks.as_mut()?.read(device, queue)
    }

    pub fn clear_static_sun_grid(&mut self) {
        self.static_sun.clear();
        self.sun_baked_keys = None;
    }

    pub fn clear_causal_matsynth_scene(&mut self) {
        self.causal_matsynth.clear_scene();
    }

    /// True if Causal Matsynth GPU evaluation is active.
    #[inline]
    #[must_use]
    pub fn causal_matsynth_active(&self) -> bool {
        self.causal_matsynth.is_active()
    }

    /// Number of dynamic blackbody combustion lights injected into `GpuSceneContract` / `LightTree`.
    #[inline]
    #[must_use]
    pub const fn last_combustion_light_count(&self) -> u32 {
        self.last_combustion_light_count
    }

    /// Explicit blocking readback of GPU-resident [`WorldFieldCell32`] and [`CausalEcoFeedback`]
    /// (for tests/tools only; never invoked inside [`Self::execute_pre_tonemap`]).
    pub fn readback_causal_state(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<(Vec<WorldFieldCell32>, Vec<CausalEcoFeedback>), RenderHardwareError> {
        self.causal_matsynth
            .readback_cells_and_eco(device, queue, &mut self.pool)
    }

    /// Explicit blocking readback of per-pixel [`CausalSurfaceEvalAux`] from the last frame
    /// (for tests/tools only; never invoked inside [`Self::execute_pre_tonemap`]).
    pub fn readback_causal_aux(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tw: u32,
        th: u32,
    ) -> Result<Vec<CausalSurfaceEvalAux>, RenderHardwareError> {
        let count = (tw as usize) * (th as usize);
        let bytes = (count * std::mem::size_of::<CausalSurfaceEvalAux>()) as u64;
        if bytes == 0 {
            return Ok(Vec::new());
        }
        self.pool.ensure_readback(device, "cm_aux_rb", bytes);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cm_aux_rb_enc"),
        });
        enc.copy_buffer_to_buffer(
            self.pool.buffer("cm_surface_aux"),
            0,
            self.pool.buffer("cm_aux_rb"),
            0,
            bytes,
        );
        queue.submit(Some(enc.finish()));
        let rb = self.pool.buffer("cm_aux_rb");
        readback_mapped_pod_vec::<CausalSurfaceEvalAux>(device, rb, bytes, "cm_aux_rb")
    }

    /// Read accepted Gaussian intersections from the last frame in trace-resolution order.
    /// Each pixel is `[coarse_ray_distance_m, corrected_ray_distance_m, local_height_m, hit]`.
    /// The unified renderer also uses these intersections to resolve its shared scene depth.
    pub fn readback_causal_gaussian_depths(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<[f32; 4]>, RenderHardwareError> {
        let [w, h] = self.causal_matsynth.gaussian_debug_dimensions();
        let bytes = u64::from(w) * u64::from(h) * std::mem::size_of::<[f32; 4]>() as u64;
        if bytes == 0 {
            return Ok(Vec::new());
        }
        self.pool
            .ensure_readback(device, "cm_gaussian_depth_rb", bytes);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cm_gaussian_depth_rb_enc"),
        });
        let readback = self.pool.buffer("cm_gaussian_depth_rb");
        enc.copy_buffer_to_buffer(self.pool.buffer("cm_gaussian_depth"), 0, readback, 0, bytes);
        queue.submit(Some(enc.finish()));
        readback_mapped_pod_vec::<[f32; 4]>(device, readback, bytes, "cm_gaussian_depth_rb")
    }

    pub(crate) fn causal_gaussian_depth_samples(
        &self,
        dimensions: [u32; 2],
    ) -> Option<&wgpu::Buffer> {
        (dimensions == self.causal_matsynth.gaussian_debug_dimensions())
            .then(|| self.pool.buffer("cm_gaussian_depth"))
    }

    /// Cumulative GPU texture/buffer/bind-group metrics across `RayPipeline` & `ForeplaySR`.
    #[must_use]
    pub fn metrics(&self) -> GpuAllocMetrics {
        let mut m = self.pool.metrics();
        if let Some(sr) = &self.sr_upscaler {
            m = m.add(sr.gpu_alloc_metrics());
        }
        m
    }

    /// Cumulative bind-group reuse/rebuild stats across pooled and external `FixedBindingTable` caches.
    #[must_use]
    pub fn binding_stats(&self) -> PersistentBindingStats {
        let m = self.pool.metrics();
        let rc = self.rc_ext_bg_table.stats();
        let cs = self.cs_ext_bg_table.stats();
        let (sn_hits, sn_rebuilds, sn_live, sn_dirty, sn_epoch, sn_built) = self
            .sun_nrc_state
            .as_ref()
            .map_or((0, 0, 0, 0, 0, 0), |s| {
                let p = s.prep_bg_table.stats();
                let b = s.blend_bg_table.stats();
                (
                    p.hits.saturating_add(b.hits),
                    p.rebuilds.saturating_add(b.rebuilds),
                    p.live_entries.saturating_add(b.live_entries),
                    p.dirty_entries.saturating_add(b.dirty_entries),
                    p.epoch.saturating_add(b.epoch),
                    p.built_epoch.saturating_add(b.built_epoch),
                )
            });
        let (sss_hits, sss_rebuilds, sss_live, sss_dirty, sss_epoch, sss_built) = self
            .micro_sss_state
            .as_ref()
            .map_or((0, 0, 0, 0, 0, 0), |s| {
                let p = s.bg_table.stats();
                let b = s.blit_direct_bg_table.stats();
                (
                    p.hits.saturating_add(b.hits),
                    p.rebuilds.saturating_add(b.rebuilds),
                    p.live_entries.saturating_add(b.live_entries),
                    p.dirty_entries.saturating_add(b.dirty_entries),
                    p.epoch.saturating_add(b.epoch),
                    p.built_epoch.saturating_add(b.built_epoch),
                )
            });
        let (rv_hits, rv_rebuilds, rv_live, rv_dirty, rv_epoch, rv_built) = self
            .real_video_post_state
            .as_ref()
            .map_or((0, 0, 0, 0, 0, 0), |s| {
                let tables = [
                    s.bridge_a_bg_table.stats(),
                    s.pack_motion_bg_table.stats(),
                    s.copy_c64_hdr_bg_table.stats(),
                    s.cinema_mask_hdr_bg_table.stats(),
                    s.cinema_unpack_bg_table.stats(),
                ];
                tables.into_iter().fold((0u64, 0u64, 0u32, 0u32, 0u64, 0u64), |acc, t| {
                    (
                        acc.0.saturating_add(t.hits),
                        acc.1.saturating_add(t.rebuilds),
                        acc.2.saturating_add(t.live_entries),
                        acc.3.saturating_add(t.dirty_entries),
                        acc.4.saturating_add(t.epoch),
                        acc.5.saturating_add(t.built_epoch),
                    )
                })
            });
        let ext_hits = rc
            .hits
            .saturating_add(cs.hits)
            .saturating_add(sn_hits)
            .saturating_add(sss_hits)
            .saturating_add(rv_hits);
        let ext_rebuilds = rc
            .rebuilds
            .saturating_add(cs.rebuilds)
            .saturating_add(sn_rebuilds)
            .saturating_add(sss_rebuilds)
            .saturating_add(rv_rebuilds);
        PersistentBindingStats {
            hits: m.bind_group_reuses.saturating_add(ext_hits),
            rebuilds: m.bind_groups_created.saturating_add(ext_rebuilds),
            table_uploads: ext_rebuilds,
            bind_group_rebuilds: m.bind_groups_created.saturating_add(ext_rebuilds),
            unchanged_checks: m.bind_group_reuses.saturating_add(ext_hits),
            stale_rejections: 0,
            live_entries: rc
                .live_entries
                .saturating_add(cs.live_entries)
                .saturating_add(sn_live)
                .saturating_add(sss_live)
                .saturating_add(rv_live),
            dirty_entries: rc
                .dirty_entries
                .saturating_add(cs.dirty_entries)
                .saturating_add(sn_dirty)
                .saturating_add(sss_dirty)
                .saturating_add(rv_dirty),
            epoch: rc
                .epoch
                .saturating_add(cs.epoch)
                .saturating_add(sn_epoch)
                .saturating_add(sss_epoch)
                .saturating_add(rv_epoch),
            built_epoch: rc
                .built_epoch
                .saturating_add(cs.built_epoch)
                .saturating_add(sn_built)
                .saturating_add(sss_built)
                .saturating_add(rv_built),
        }
    }

    /// Trace only the pixels inside `window` each frame; the others keep their history.
    /// Needs the denoiser. `None` traces every pixel.
    pub fn set_sample_window(&mut self, window: Option<super::future_light::SampleWindow>) {
        self.sample_window = window;
    }

    /// Decide per pixel how much history to keep (on by default): none where another surface was
    /// before, and only as much as the light still supports where neighbouring pixels agree that
    /// it changed. Off, each pixel takes its own noise for a change, light from other surfaces
    /// is carried along, and any moving object or light cuts the whole screen to two frames.
    pub fn set_per_pixel_history(&mut self, on: bool) {
        self.per_pixel_history = on;
    }

    /// Reuse `other`'s compiled shaders, so a second pipeline costs no compile time.
    pub fn share_shaders_from(&mut self, other: &Self) {
        if self.shaders.is_none() {
            self.shaders.clone_from(&other.shaders);
        }
    }

    /// Take over what `other` has learned about the light in the room (light cache and guided
    /// bounce directions). Both must have drawn a frame.
    pub(crate) fn copy_learned_light_from(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        other: &Self,
    ) {
        if !(self.nrc_initialized && other.nrc_initialized) {
            return;
        }
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rh_copy_learned_light"),
        });
        for name in [
            "rh_pg_cells",
            "rh_nrc_cells",
            "rh_nrc_w_sgd",
            "rh_nrc_w_ema",
        ] {
            let (from, to) = (other.pool.buffer(name), self.pool.buffer(name));
            enc.copy_buffer_to_buffer(from, 0, to, 0, from.size().min(to.size()));
        }
        queue.submit(Some(enc.finish()));
    }

    /// `true` when content is attached that lives only in this pipeline (causal scene, sun bake,
    /// relightable splats, custom denoiser weights), so a second pipeline would not match it.
    #[must_use]
    pub fn has_attached_content(&self) -> bool {
        self.causal_matsynth.is_active()
            || self.static_sun.is_active()
            || !self.relight_splats.is_empty()
            || self.custom_denoiser_qw.is_some()
            || self.sun_nrc_enabled
            || self.real_video_post_config.enabled
    }

    /// Per-pixel surface records of the last frame, trace resolution, row by row (tools and
    /// tests only: waits for the GPU). The flags hold
    /// [`super::SURFACE_FLAG_SAMPLE_SKIPPED`] and [`super::SURFACE_FLAG_HISTORY_REJECTED`].
    pub fn readback_trace_surfaces(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<super::RaysHouseSurface>, RenderHardwareError> {
        let (tw, th) = self.prev_trace_dims;
        let count = (tw as usize) * (th as usize);
        if count == 0 {
            return Ok(Vec::new());
        }
        let bytes = PackedRaysHouseSurface::byte_size_for_pixels(count);
        self.pool.ensure_readback(device, "rh_trace_surf_rb", bytes);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rh_trace_surf_rb_enc"),
        });
        enc.copy_buffer_to_buffer(
            self.pool.buffer("rh_trace_surf"),
            0,
            self.pool.buffer("rh_trace_surf_rb"),
            0,
            bytes,
        );
        queue.submit(Some(enc.finish()));
        let rb = self.pool.buffer("rh_trace_surf_rb");
        let packed =
            readback_mapped_pod_vec::<PackedRaysHouseSurface>(device, rb, bytes, "rh_trace_surf_rb")?;
        let out = packed
            .into_iter()
            .map(PackedRaysHouseSurface::to_surface)
            .collect();
        Ok(out)
    }

    /// Call after moving this pipeline into another renderer.
    pub(crate) fn mark_moved_to_new_renderer(&mut self) {
        // A large odd step: the new renderer's buffer tag plus the new epoch must not equal the
        // old tag plus the old epoch, and buffer tags of two renderers often match.
        self.external_epoch = self.external_epoch.wrapping_add(0x9E37_79B9_7F4A_7C15);
    }

    /// Clear temporal histories (camera cut / scene reset).
    ///
    /// Deliberately does not clear `sun_nrc_state`: `Sun-NRC v2` caches world-space indirect
    /// transport independently of camera cuts and handles sudden sun jumps via
    /// [`super::sun_nrc::SUN_NRC_SUN_JUMP_COS`] decay.
    pub fn reset_temporal_history(&mut self) {
        self.ray_frame_index = 0;
        self.prev_cam = None;
        self.prev_jitter = [0.0, 0.0];
        if let Some(sr) = &mut self.sr_upscaler {
            sr.reset_history();
        }
        self.pixsoma_temporal_reset_pending = true;
    }

    /// Incrementally synchronize `input.draw_items`, `input.draw_item_extras`,
    /// `input.multimeshes`, and `input.lights` into [`GpuSceneContract`] preserving
    /// `StructureVersion` vs `TransformVersion` and [`LightRemap`] continuity.
    pub fn sync_scene_from_unified(&mut self, input: &UnifiedRenderFrameInput) -> SceneDirtyState {
        self.scratch_desired_instances.clear();
        let mut any_moving_caster = false;
        let mut any_sun_dynamic = false;
        let sun_active = self.static_sun.is_active();
        let capture_sun_bake = sun_active && self.sun_baked_keys.is_none();
        if capture_sun_bake {
            self.sun_baked_keys = Some(std::collections::HashSet::new());
        }

        for (idx, item) in input.draw_items.iter().enumerate() {
            if item.vertices.is_empty() || item.indices.len() < 3 {
                continue;
            }
            let extra = input.draw_item_extras.get(idx).copied().unwrap_or_default();
            let stable_key = extra
                .stable_instance_id
                .unwrap_or_else(|| 0x1000_0000_u64.wrapping_add(idx as u64));

            // Hash local mesh geometry so identical meshes reuse 1 BLAS
            let mut m_hash = FNV1A_64_OFFSET;
            fnv1a_mix_u64(&mut m_hash, item.vertices.len() as u64);
            fnv1a_mix_u64(&mut m_hash, item.indices.len() as u64);
            for v in &item.vertices {
                for f in v.position {
                    fnv1a_mix_u64(&mut m_hash, u64::from(f.to_bits()));
                }
            }
            for &i in &item.indices {
                fnv1a_mix_u64(&mut m_hash, u64::from(i));
            }
            let mesh_id = match self.mesh_by_hash.get(&m_hash).copied() {
                Some(id) => id,
                None => {
                    let id = self.contract.alloc_mesh_id();
                    let tris = build_path_tris_from_indexed(
                        &item.vertices,
                        &item.indices,
                        item.albedo_color,
                        item.emission,
                        item.roughness,
                        item.metallic,
                    );
                    let asset = ContractMeshAsset::from_triangles(id, tris, None);
                    self.contract.upsert_mesh(asset);
                    self.mesh_by_hash.insert(m_hash, id);
                    id
                }
            };

            // Hash material parameters (non-structural MaterialVersion)
            let mut mat_h = FNV1A_64_OFFSET;
            for c in item.albedo_color {
                fnv1a_mix_u64(&mut mat_h, u64::from(c.to_bits()));
            }
            for e in item.emission {
                fnv1a_mix_u64(&mut mat_h, u64::from(e.to_bits()));
            }
            fnv1a_mix_u64(&mut mat_h, u64::from(item.roughness.to_bits()));
            fnv1a_mix_u64(&mut mat_h, u64::from(item.metallic.to_bits()));
            let mat_id = match self.mat_by_hash.get(&mat_h).copied() {
                Some(id) => id,
                None => {
                    let id = self.contract.alloc_material_id();
                    let mut desc = GpuMaterialDesc::default();
                    desc.albedo_opacity = item.albedo_color;
                    desc.emissive_power =
                        [item.emission[0], item.emission[1], item.emission[2], 1.0];
                    desc.pbr_params = [
                        item.roughness.clamp(0.02, 1.0),
                        item.metallic.clamp(0.0, 1.0),
                        1.5,
                        0.0,
                    ];
                    self.contract.upsert_material(id, desc);
                    self.mat_by_hash.insert(mat_h, id);
                    id
                }
            };

            let mut flags = extra.instance_flags & !super::INSTANCE_FLAG_SUN_DYNAMIC;
            let moved_from_extra = extra
                .prev_model_matrix
                .is_some_and(|pm| pm != item.model_matrix);
            let existing = self.draw_instance_map.get(&stable_key).copied();
            let prev_entry = existing.and_then(|id| self.contract.instance(id)).cloned();
            let prev_l2w = prev_entry.as_ref().map(|e| e.local_to_world);
            if sun_active && (flags & INSTANCE_FLAG_LEANS) == 0 {
                let moved = moved_from_extra
                    || prev_l2w.is_some_and(|m| m != item.model_matrix)
                    || (flags & GPU_INSTANCE_MOVING_CASTER) != 0;
                let baked = self.sun_baked_keys.as_mut().expect("captured above");
                if capture_sun_bake && !moved {
                    baked.insert(stable_key);
                } else if moved {
                    baked.remove(&stable_key);
                }
                if !baked.contains(&stable_key) {
                    flags |= super::INSTANCE_FLAG_SUN_DYNAMIC;
                    any_sun_dynamic = true;
                }
            }
            if let Some(inst_id) = existing {
                let moved_since_prev = prev_l2w.is_some_and(|m| m != item.model_matrix);
                if (moved_from_extra || moved_since_prev) && (flags & INSTANCE_FLAG_LEANS) == 0 {
                    flags |= GPU_INSTANCE_MOVING_CASTER;
                    any_moving_caster = true;
                } else if (flags & GPU_INSTANCE_MOVING_CASTER) != 0
                    && (flags & INSTANCE_FLAG_LEANS) == 0
                {
                    any_moving_caster = true;
                }

                if prev_entry.is_some_and(|e| {
                    e.mesh_id == mesh_id && e.material_id == mat_id && e.flags == flags
                }) {
                    self.contract
                        .set_instance_transform(inst_id, item.model_matrix);
                } else {
                    self.contract.upsert_instance(
                        inst_id,
                        mesh_id,
                        mat_id,
                        item.model_matrix,
                        flags,
                    );
                }
                if let Some(prev_id) = self.scratch_desired_instances.insert(stable_key, inst_id)
                    && prev_id != inst_id
                {
                    self.contract.remove_instance(prev_id);
                }
            } else {
                if (moved_from_extra || (flags & GPU_INSTANCE_MOVING_CASTER) != 0)
                    && (flags & INSTANCE_FLAG_LEANS) == 0
                {
                    flags |= GPU_INSTANCE_MOVING_CASTER;
                    any_moving_caster = true;
                }
                let inst_id = self.contract.alloc_instance_id();
                self.contract
                    .upsert_instance(inst_id, mesh_id, mat_id, item.model_matrix, flags);
                if let Some(prev_id) = self.scratch_desired_instances.insert(stable_key, inst_id)
                    && prev_id != inst_id
                {
                    self.contract.remove_instance(prev_id);
                }
            }
        }

        // Remove draw instances that disappeared (O(N) via HashMap lookup)
        for (&old_key, &old_id) in &self.draw_instance_map {
            if !self.scratch_desired_instances.contains_key(&old_key) {
                self.contract.remove_instance(old_id);
            }
        }
        std::mem::swap(&mut self.draw_instance_map, &mut self.scratch_desired_instances);
        self.scratch_desired_instances.clear();

        // MultiMesh instances sync (in-place reuse -> 0 steady-state Vec allocations)
        if self.mm_instance_ids.len() > input.multimeshes.len() {
            for old_vec in self.mm_instance_ids.drain(input.multimeshes.len()..) {
                for old_id in old_vec {
                    self.contract.remove_instance(old_id);
                }
            }
        }
        if self.mm_instance_ids.len() < input.multimeshes.len() {
            self.mm_instance_ids
                .resize_with(input.multimeshes.len(), Vec::new);
        }
        for (mm_idx, mm_draw) in input.multimeshes.iter().enumerate() {
            if mm_draw.vertices.is_empty() || mm_draw.indices.len() < 3 {
                for old_id in self.mm_instance_ids[mm_idx].drain(..) {
                    self.contract.remove_instance(old_id);
                }
                continue;
            }
            let mut m_hash = FNV1A_64_OFFSET;
            fnv1a_mix_u64(&mut m_hash, 0xBB00_0000_u64 | (mm_idx as u64));
            fnv1a_mix_u64(&mut m_hash, mm_draw.vertices.len() as u64);
            fnv1a_mix_u64(&mut m_hash, mm_draw.indices.len() as u64);
            for v in &mm_draw.vertices {
                for f in v.position {
                    fnv1a_mix_u64(&mut m_hash, u64::from(f.to_bits()));
                }
            }
            let mesh_id = match self.mesh_by_hash.get(&m_hash).copied() {
                Some(id) => id,
                None => {
                    let id = self.contract.alloc_mesh_id();
                    let tris = build_path_tris_from_indexed(
                        &mm_draw.vertices,
                        &mm_draw.indices,
                        [1.0, 1.0, 1.0, 1.0],
                        mm_draw.emission,
                        mm_draw.roughness,
                        mm_draw.metallic,
                    );
                    self.contract
                        .upsert_mesh(ContractMeshAsset::from_triangles(id, tris, None));
                    self.mesh_by_hash.insert(m_hash, id);
                    id
                }
            };
            let insts = mm_draw.multimesh.instances();
            let cur_ids = &mut self.mm_instance_ids[mm_idx];
            if cur_ids.len() > insts.len() {
                for old_id in cur_ids.drain(insts.len()..) {
                    self.contract.remove_instance(old_id);
                }
            }
            for (ii, inst) in insts.iter().enumerate() {
                let xf = Mat4::from_cols_array_2d(&[
                    [
                        inst.transform.row0[0],
                        inst.transform.row1[0],
                        inst.transform.row2[0],
                        0.0,
                    ],
                    [
                        inst.transform.row0[1],
                        inst.transform.row1[1],
                        inst.transform.row2[1],
                        0.0,
                    ],
                    [
                        inst.transform.row0[2],
                        inst.transform.row1[2],
                        inst.transform.row2[2],
                        0.0,
                    ],
                    [
                        inst.transform.row0[3],
                        inst.transform.row1[3],
                        inst.transform.row2[3],
                        1.0,
                    ],
                ]);
                let mut mat_h = FNV1A_64_OFFSET;
                for c in inst.color {
                    fnv1a_mix_u64(&mut mat_h, u64::from(c.to_bits()));
                }
                fnv1a_mix_u64(&mut mat_h, u64::from(mm_draw.roughness.to_bits()));
                fnv1a_mix_u64(&mut mat_h, u64::from(mm_draw.metallic.to_bits()));
                let mat_id = match self.mat_by_hash.get(&mat_h).copied() {
                    Some(id) => id,
                    None => {
                        let id = self.contract.alloc_material_id();
                        let mut desc = GpuMaterialDesc::default();
                        desc.albedo_opacity = inst.color;
                        desc.emissive_power = [
                            mm_draw.emission[0],
                            mm_draw.emission[1],
                            mm_draw.emission[2],
                            1.0,
                        ];
                        desc.pbr_params = [
                            mm_draw.roughness.clamp(0.02, 1.0),
                            mm_draw.metallic.clamp(0.0, 1.0),
                            1.5,
                            0.0,
                        ];
                        self.contract.upsert_material(id, desc);
                        self.mat_by_hash.insert(mat_h, id);
                        id
                    }
                };
                if let Some(&id) = cur_ids.get(ii) {
                    if self
                        .contract
                        .instance(id)
                        .is_some_and(|e| e.mesh_id == mesh_id && e.material_id == mat_id)
                    {
                        self.contract.set_instance_transform(id, xf);
                    } else {
                        self.contract
                            .upsert_instance(id, mesh_id, mat_id, xf, INSTANCE_FLAG_NONE);
                    }
                } else {
                    let id = self.contract.alloc_instance_id();
                    self.contract
                        .upsert_instance(id, mesh_id, mat_id, xf, INSTANCE_FLAG_NONE);
                    cur_ids.push(id);
                }
            }
        }

        // Incremental Light sync in place preserving LightRemap continuity (0 steady-state allocs)
        if self.light_ids.len() > input.lights.len() {
            for &(old_lid, _) in self.light_ids.iter().skip(input.lights.len()) {
                self.contract.remove_light(old_lid);
            }
            self.light_ids.truncate(input.lights.len());
        }
        for (li, src_l) in input.lights.iter().enumerate() {
            let rl = clustered_to_rays_light(src_l);
            if let Some(&mut (lid, ref mut prev_rl)) = self.light_ids.get_mut(li) {
                if *prev_rl != rl {
                    self.contract.upsert_light(ContractLightEntry {
                        id: lid,
                        light: rl,
                        tri_vertices: None,
                        source_instance: None,
                    });
                    *prev_rl = rl;
                }
            } else {
                let lid = self.contract.alloc_light_id();
                self.contract.upsert_light(ContractLightEntry {
                    id: lid,
                    light: rl,
                    tri_vertices: None,
                    source_instance: None,
                });
                self.light_ids.push((lid, rl));
            }
        }

        // Incremental dynamic combustion lights extracted from Causal Matsynth -> LightTree (0 steady-state allocs)
        self.causal_matsynth
            .fill_combustion_lights(&mut self.scratch_combustion_lights);
        let comb_len = self.scratch_combustion_lights.len();
        self.last_combustion_light_count = comb_len as u32;
        if self.combustion_light_ids.len() > comb_len {
            for &(old_lid, _) in self.combustion_light_ids.iter().skip(comb_len) {
                self.contract.remove_light(old_lid);
            }
            self.combustion_light_ids.truncate(comb_len);
        }
        for (ci, &cl) in self.scratch_combustion_lights.iter().enumerate() {
            if let Some(&mut (lid, ref mut prev_cl)) = self.combustion_light_ids.get_mut(ci) {
                if *prev_cl != cl {
                    self.contract.upsert_light(ContractLightEntry {
                        id: lid,
                        light: cl,
                        tri_vertices: None,
                        source_instance: None,
                    });
                    *prev_cl = cl;
                }
            } else {
                let lid = self.contract.alloc_light_id();
                self.contract.upsert_light(ContractLightEntry {
                    id: lid,
                    light: cl,
                    tri_vertices: None,
                    source_instance: None,
                });
                self.combustion_light_ids.push((lid, cl));
            }
        }
        self.has_moving_caster = any_moving_caster;
        self.has_sun_dynamic = any_moving_caster || any_sun_dynamic;

        self.contract.versions()
    }

    /// Execute the resident Rays House M1–M3 pipeline directly into `u_linear_hdr_stor` and
    /// `u_final_hdr_view` (`Rgba16Float`) prior to Stage 13 tonemapping with **zero CPU readbacks**
    /// and **zero steady-state GPU allocations**.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_pre_tonemap(
        &mut self,
        _dev_wrap: &WgpuRenderDevice,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &UnifiedRenderFrameInput,
        active_cam: &PerspectiveCamera3D,
        jitter_px: [f32; 2],
        full_surface_buf: &wgpu::Buffer,
        full_decal_surf_buf: &wgpu::Buffer,
        full_hdr_stor_buf: &wgpu::Buffer,
        final_hdr_tex_view: &wgpu::TextureView,
        surface_buf_tag: u64,
        final_hdr_tex_tag: u64,
    ) -> Result<RayPipelineStepOutput, RenderHardwareError> {
        let binding_stats_before = self.binding_stats();
        let ray_cfg = &input.config.rays;
        let w = input.width.max(1);
        let h = input.height.max(1);
        let ray_query_hw = device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
        let resolved_backend = match ray_cfg.backend {
            RayBackendKind::WgpuRayQuery if ray_query_hw => RayBackendKind::WgpuRayQuery,
            RayBackendKind::WgpuRayQuery | RayBackendKind::SexOsSatin => {
                RayBackendKind::ComputeCwbvh8
            }
            RayBackendKind::ComputeCwbvh8 => RayBackendKind::ComputeCwbvh8,
        };

        if self.shaders.is_none() {
            self.shaders = Some(Arc::new(RayPipelineGpuShaders::compile(
                device,
                ray_query_hw,
            )));
        }

        // Ensure fallback scene buffers exist once before any snapshot upload
        self.ensure_scene_placeholder_buffers(device, queue);

        // 1. Incremental GpuSceneContract sync (zero duplicate scene copies)
        let versions = self.sync_scene_from_unified(input);
        let struct_changed = versions.needs_structure_rebuild(self.last_synced_versions);
        let xf_changed = versions.needs_transform_update(self.last_synced_versions);
        let mat_changed = versions.needs_material_update(self.last_synced_versions);
        let light_changed = versions.needs_light_rebuild(self.last_synced_versions);

        if versions != self.last_synced_versions {
            self.cached_snapshot = self.contract.compile_snapshot();
            self.upload_snapshot_to_pool(
                device,
                queue,
                struct_changed,
                xf_changed,
                mat_changed,
                light_changed,
            )?;
            self.last_synced_versions = versions;
            self.last_blas_rebuilt = struct_changed;
            self.last_tlas_updated = struct_changed || xf_changed;
        } else {
            self.last_blas_rebuilt = false;
            self.last_tlas_updated = false;
        }

        if resolved_backend == RayBackendKind::WgpuRayQuery {
            let need_rq_sync = versions != self.last_synced_rq_versions
                || self.rq_tlas.is_none()
                || (self.rq_blas.is_empty() && !self.cached_snapshot.instances.is_empty());
            if need_rq_sync {
                let rq_struct = versions.needs_structure_rebuild(self.last_synced_rq_versions)
                    || self.rq_tlas.is_none()
                    || (self.rq_blas.is_empty() && !self.cached_snapshot.instances.is_empty());
                let rq_xf = versions.needs_transform_update(self.last_synced_rq_versions);
                self.sync_ray_query_as(device, queue, rq_struct);
                self.last_synced_rq_versions = versions;
                self.last_blas_rebuilt |= rq_struct;
                self.last_tlas_updated |= rq_struct || rq_xf;
            }
        }

        let snap_inst_len = self.cached_snapshot.instances.len() as u32;
        let snap_lights_len = self.cached_snapshot.lights.len() as u32;
        let snap_nodes_len = self.cached_snapshot.cwbvh_nodes.len() as u32;
        let snap_tris_len = self.cached_snapshot.cwbvh_tris.len() as u32;
        let snap_omm_len = self.cached_snapshot.cwbvh_omm_masks.len() as u32;
        self.last_dgf_cluster_count = self
            .contract
            .meshes()
            .values()
            .map(|m| m.dgf_clusters.len() as u32)
            .sum();

        // 2. Trace resolution & ForeplaySR config
        let scale = if ray_cfg.enable_foreplay_sr {
            ray_cfg.trace_resolution_scale.clamp(0.25, 1.0)
        } else {
            1.0
        };
        let (tw, th) = trace_dims(ray_cfg, w, h);
        let trace_pixels = (tw as usize) * (th as usize);
        let full_pixels = (w as usize) * (h as usize);

        let use_sr = ray_cfg.enable_foreplay_sr && (tw != w || th != h);
        if use_sr {
            let needs_sr = self.sr_upscaler.as_ref().is_none_or(|sr| {
                sr.config().output_width != w
                    || sr.config().output_height != h
                    || sr.config().render_width != tw
                    || sr.config().render_height != th
            });
            if needs_sr {
                self.sr_upscaler =
                    Some(ForeplaySrUpscaler::new(ForeplaySrConfig::new(w, h, scale)));
            }
        }

        // 3. Ensure persistent feature-gated trace-resolution buffers in GpuBufferPool (4K-safe <= 128 MiB)
        let gi_active =
            ray_cfg.enable_rt_gi_bounce || ray_cfg.enable_haar_nrc || ray_cfg.enable_restir_pg;
        let need_m2 = ray_cfg.enable_restir_di;
        let need_den = ray_cfg.enable_foreplay_denoiser;
        let need_nrc = ray_cfg.enable_haar_nrc;

        let surf_bytes = PackedRaysHouseSurface::byte_size_for_pixels(trace_pixels).max(64);
        let mv_bytes = (trace_pixels * std::mem::size_of::<[f32; 2]>()).max(16) as u64;
        let res_bytes = if need_m2 {
            (trace_pixels * std::mem::size_of::<CompactRestirReservoir16>()).max(32) as u64
        } else {
            64
        };
        let need_prev_surf = need_m2 || (need_den && self.per_pixel_history);
        let use_full_prev =
            self.shader_choice.full_prev_surface || (need_den && self.per_pixel_history);
        let prev_surf_bytes = if !need_prev_surf {
            64
        } else if use_full_prev {
            surf_bytes
        } else {
            (trace_pixels * std::mem::size_of::<PackedPrevSurface16>()).max(64) as u64
        };
        let guide_bytes = if need_den || self.relight_splat_count > 0 {
            (trace_pixels * std::mem::size_of::<DenoiserGuideAux>()).max(32) as u64
        } else {
            64
        };
        let din_bytes = (trace_pixels * std::mem::size_of::<DenoiserPixelInput>()).max(48) as u64;
        let mem8_bytes = if need_den {
            (trace_pixels * std::mem::size_of::<TemporalMemory8Ch>()).max(32) as u64
        } else {
            64
        };
        let state_bytes = if need_den {
            (trace_pixels * std::mem::size_of::<ShortLongLayerState>()).max(16) as u64
        } else {
            64
        };
        let rd_bytes = if need_den {
            (trace_pixels * 8).max(16) as u64
        } else {
            64
        };
        let trace_hdr_bytes = (trace_pixels * std::mem::size_of::<[f32; 4]>()).max(16) as u64;
        let hit_bytes = if gi_active {
            (trace_pixels * std::mem::size_of::<RayHitResult>()).max(64) as u64
        } else {
            64
        };
        let bounce_gi_bytes = if gi_active { trace_hdr_bytes } else { 64 };
        let nrc_q_bytes = if need_nrc {
            (trace_pixels * std::mem::size_of::<NrcQueryVertex>()).max(32) as u64
        } else {
            64
        };
        let nrc_out_bytes = if need_nrc { trace_hdr_bytes } else { 64 };
        let nrc_samp_count = trace_pixels.min(1024);
        let nrc_s_bytes = if need_nrc {
            (nrc_samp_count * std::mem::size_of::<NrcTrainingSample>()).max(48) as u64
        } else {
            64
        };

        if surf_bytes > MAX_SAFE_STORAGE_BINDING_BYTES {
            return Err(RenderHardwareError::Execution(format!(
                "Rays House trace surface buffer {surf_bytes} B exceeds 128 MiB limit"
            )));
        }

        self.pool.ensure_storage(
            device,
            "rh_trace_surf",
            surf_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool.ensure_storage(
            device,
            "rh_prev_surf",
            prev_surf_bytes,
            wgpu::BufferUsages::COPY_DST,
        );
        self.pool
            .ensure_storage(device, "rh_trace_mv", mv_bytes, wgpu::BufferUsages::empty());
        self.pool.ensure_storage(
            device,
            "rh_denoiser_guide",
            guide_bytes,
            wgpu::BufferUsages::empty(),
        );
        self.pool.ensure_storage(
            device,
            "rh_denoiser_in",
            din_bytes,
            wgpu::BufferUsages::empty(),
        );
        self.pool.ensure_storage(
            device,
            "rh_trace_hdr",
            trace_hdr_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool.ensure_storage(
            device,
            "rh_di_res_a",
            res_bytes,
            wgpu::BufferUsages::empty(),
        );
        self.pool.ensure_storage(
            device,
            "rh_di_res_b",
            res_bytes,
            wgpu::BufferUsages::empty(),
        );
        self.pool
            .ensure_storage(device, "rh_mem8_a", mem8_bytes, wgpu::BufferUsages::empty());
        self.pool
            .ensure_storage(device, "rh_mem8_b", mem8_bytes, wgpu::BufferUsages::empty());
        self.pool.ensure_storage(
            device,
            "rh_state_a",
            state_bytes,
            wgpu::BufferUsages::empty(),
        );
        self.pool.ensure_storage(
            device,
            "rh_state_b",
            state_bytes,
            wgpu::BufferUsages::empty(),
        );
        self.pool.ensure_storage(
            device,
            "rh_react_detail",
            rd_bytes,
            wgpu::BufferUsages::empty(),
        );
        self.pool.ensure_storage(
            device,
            "rh_denoised_fp16",
            rd_bytes,
            wgpu::BufferUsages::empty(),
        );
        self.pool.ensure_storage(
            device,
            "rh_bounce_hits",
            hit_bytes,
            wgpu::BufferUsages::empty(),
        );
        self.pool.ensure_storage(
            device,
            "rh_bounce_gi",
            bounce_gi_bytes,
            wgpu::BufferUsages::empty(),
        );
        self.pool.ensure_storage(
            device,
            "rh_nrc_queries",
            nrc_q_bytes,
            wgpu::BufferUsages::empty(),
        );
        self.pool.ensure_storage(
            device,
            "rh_nrc_out",
            nrc_out_bytes,
            wgpu::BufferUsages::empty(),
        );
        self.pool.ensure_storage(
            device,
            "rh_nrc_samples",
            nrc_s_bytes,
            wgpu::BufferUsages::empty(),
        );

        if !self.pg_cells_initialized {
            let init_pg = vec![RestirPgCell::uniform(); RESTIR_PG_GRID_CELLS];
            self.pool.write_slice(
                device,
                queue,
                "rh_pg_cells",
                &init_pg,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            self.pg_cells_initialized = true;
        }

        if !self.nrc_initialized {
            let flat_cells = self.nrc_seed.hash_grid.flatten_cells();
            let sgd_fp16 = pack_mlp_fp16(&self.nrc_seed.weights_sgd);
            let ema_fp16 = pack_mlp_fp16(&self.nrc_seed.weights_ema);
            let dummy_wv = [WaveletShCoeff16::default()];
            let wv_slice = if self.nrc_seed.wavelet_fallback.tile.coeffs.is_empty() {
                &dummy_wv[..]
            } else {
                &self.nrc_seed.wavelet_fallback.tile.coeffs[..]
            };
            self.pool.write_slice(
                device,
                queue,
                "rh_nrc_cells",
                &flat_cells,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            self.pool.write_slice(
                device,
                queue,
                "rh_nrc_w_sgd",
                &sgd_fp16,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            self.pool.write_slice(
                device,
                queue,
                "rh_nrc_w_ema",
                &ema_fp16,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            self.pool.write_slice(
                device,
                queue,
                "rh_nrc_wavelet",
                wv_slice,
                wgpu::BufferUsages::STORAGE,
            );
            let zero_grads = vec![0_i32; NRC_TOTAL_PARAMS];
            self.pool.write_slice(
                device,
                queue,
                "rh_nrc_grad_q16",
                &zero_grads,
                wgpu::BufferUsages::STORAGE,
            );
            self.nrc_initialized = true;
        }

        if !self.denoiser_static_uploaded {
            let mut lut_vec4 = [[0.0_f32; 4]; 128];
            for i in 0..128 {
                let a = self.denoiser_lut.entries[i * 2];
                let b = self.denoiser_lut.entries[i * 2 + 1];
                lut_vec4[i] = [a[0], a[1], b[0], b[1]];
            }
            let qw = self.custom_denoiser_qw.unwrap_or(self.denoiser_qw);
            self.pool.write_slice(
                device,
                queue,
                "rh_den_lut",
                &lut_vec4,
                wgpu::BufferUsages::UNIFORM,
            );
            self.pool
                .write_pod(device, queue, "rh_den_qw", &qw, wgpu::BufferUsages::UNIFORM);
            self.denoiser_static_uploaded = true;
        }

        if !self.relight_splats_placeholders_init || self.relight_splats_dirty {
            let dummy_s = [RelightableCausalSplat48::default()];
            let s_slice = if self.relight_splats_reordered.is_empty() {
                &dummy_s[..]
            } else {
                &self.relight_splats_reordered[..]
            };
            self.pool.write_slice(
                device,
                queue,
                "rh_relight_splats",
                s_slice,
                wgpu::BufferUsages::STORAGE,
            );
            let dummy_n = [Cwbvh8Node::default()];
            let n_slice = if self.relight_splat_bvh_nodes.is_empty() {
                &dummy_n[..]
            } else {
                &self.relight_splat_bvh_nodes[..]
            };
            self.pool.write_slice(
                device,
                queue,
                "rh_relight_splat_bvh",
                n_slice,
                wgpu::BufferUsages::STORAGE,
            );
            self.relight_splats_placeholders_init = true;
            self.relight_splats_dirty = false;
        }

        if self.prev_trace_dims != (tw, th) {
            self.ray_frame_index = 0;
            self.prev_trace_dims = (tw, th);
        }

        // 4. Prepare GPU LightTree before writing `rh_u` so `cached_light_tree_leaf_cap` is fresh
        // on frame 0 (dispatches are fused into the main frame ComputePass; 0 readbacks).
        let need_light_tree = ray_cfg.enable_restir_di
            && (snap_lights_len > 0 && versions.light_version.0 != self.last_light_tree_version);
        let light_tree_build = if need_light_tree {
            let prepared = self.prepare_light_tree_gpu(device, queue);
            self.last_light_tree_version = versions.light_version.0;
            self.light_tree_ready = true;
            Some(prepared)
        } else {
            if !self.light_tree_ready {
                let dummy = [LightTreeNode::default(); 2];
                self.pool.write_slice(
                    device,
                    queue,
                    "rh_light_tree",
                    &dummy,
                    wgpu::BufferUsages::STORAGE,
                );
                self.light_tree_ready = true;
            }
            None
        };

        // 5. Write per-frame uniforms
        let amb_c = input.config.scene.gi.ambient_color;
        let amb_e = input.config.scene.gi.ambient_energy;
        let sun_bake_on =
            self.static_sun.is_active() && (ray_cfg.enable_rt_shadows || ray_cfg.enable_restir_di);
        let flags_mask = u32::from(ray_cfg.enable_rt_shadows)
            | (u32::from(ray_cfg.enable_restir_di) << 1)
            | (u32::from(ray_cfg.enable_rt_gi_bounce) << 2)
            | (u32::from(ray_cfg.enable_foreplay_denoiser) << 3)
            | (u32::from(ray_cfg.enable_foreplay_sr) << 4)
            | (u32::from(ray_cfg.enable_haar_nrc) << 5)
            | (u32::from(ray_cfg.enable_restir_pg) << 6)
            | (u32::from(!input.occluders.is_empty()) << 7)
            | (u32::from(sun_bake_on) << 8)
            | (u32::from(sun_bake_on && self.has_sun_dynamic) << 9)
            | (u32::from(need_den && self.per_pixel_history) << 10)
            | match self.sample_window {
                Some(win) if need_den => win.flag_bits(),
                _ => 0,
            };

        let pipe_u = RayPipelineUniforms {
            dims: [w, h, tw, th],
            counts: [
                snap_inst_len,
                snap_lights_len,
                self.cached_light_tree_leaf_cap,
                self.ray_frame_index,
            ],
            flags_and_bvh: [flags_mask, snap_nodes_len, snap_tris_len, snap_omm_len],
            cam_pos_bias: [
                active_cam.position.x,
                active_cam.position.y,
                active_cam.position.z,
                1e-3,
            ],
            ambient_gi: [
                amb_c[0] * amb_e,
                amb_c[1] * amb_e,
                amb_c[2] * amb_e,
                if gi_active { 1.0 } else { 0.0 },
            ],
            restir_params: [
                if ray_cfg.enable_restir_pg { 0.55 } else { 0.0 },
                if light_changed && self.per_pixel_history {
                    1.0
                } else {
                    20.0
                },
                if self.has_moving_caster { 1.0 } else { 0.0 },
                if ray_cfg.enable_foreplay_denoiser {
                    1.0
                } else {
                    0.0
                },
            ],
        };
        self.pool
            .write_pod(device, queue, "rh_u", &pipe_u, wgpu::BufferUsages::UNIFORM);

        let prev_cam = self.prev_cam.unwrap_or(*active_cam);
        let prev_view_inv = prev_cam.view_matrix().inverse();
        let pright = prev_view_inv.x_axis.truncate().normalize_or_zero();
        let pup = prev_view_inv.y_axis.truncate().normalize_or_zero();
        let pfwd = (-prev_view_inv.z_axis.truncate()).normalize_or_zero();
        let pfov = (prev_cam.fov_y_radians * 0.5).tan().max(0.1);
        let den_u = ForeplayDenoiserUniforms {
            dims: [
                tw,
                th,
                self.ray_frame_index,
                u32::from(self.has_moving_caster || light_changed)
                    | (u32::from(self.per_pixel_history) << 1),
            ],
            jitter_xy: [
                jitter_px[0],
                jitter_px[1],
                self.prev_jitter[0],
                self.prev_jitter[1],
            ],
            cam_pos_floor: [
                active_cam.position.x,
                active_cam.position.y,
                active_cam.position.z,
                C_FACTOR_FLOOR,
            ],
            prev_cam_pos_fov: [
                prev_cam.position.x,
                prev_cam.position.y,
                prev_cam.position.z,
                pfov,
            ],
            prev_cam_fwd_aspect: [pfwd.x, pfwd.y, pfwd.z, (tw as f32) / (th as f32)],
            prev_cam_right_still: [pright.x, pright.y, pright.z, DEFAULT_JITTER_STILLNESS_PX],
            prev_cam_up_fast: [pup.x, pup.y, pup.z, 0.35],
            temporal_params: [
                DEFAULT_MAX_HISTORY_LENGTH,
                DEFAULT_FAST_FRAMES_COUNT,
                0.85,
                0.15,
            ],
        };
        self.pool.write_pod(
            device,
            queue,
            "rh_den_u",
            &den_u,
            wgpu::BufferUsages::UNIFORM,
        );

        if ray_cfg.enable_haar_nrc {
            let [nx, ny, nz] = self.nrc_seed.wavelet_fallback.tile.grid_dims;
            let wmin = Vec3::from_array(self.nrc_seed.wavelet_fallback.tile.world_min);
            let wmax = Vec3::from_array(self.nrc_seed.wavelet_fallback.tile.world_max);
            let ext = (wmax - wmin).max(Vec3::splat(1e-4));
            let ny_nz = (ny & 0xFFFF) | ((nz & 0xFFFF) << 16);
            let nrc_train_u = HaarNrcUniforms {
                counts: [
                    nrc_samp_count as u32,
                    NRC_LEVEL_CAPACITY as u32,
                    self.nrc_seed.wavelet_fallback.tile.coeffs.len() as u32,
                    self.ray_frame_index,
                ],
                train_params: [
                    self.nrc_seed.config.learning_rate,
                    self.nrc_seed.config.ema_alpha,
                    self.nrc_seed.config.cold_confidence_samples,
                    self.nrc_seed.config.l2_reg,
                ],
                wavelet_min_nx: [wmin.x, wmin.y, wmin.z, nx as f32],
                wavelet_inv_ext: [1.0 / ext.x, 1.0 / ext.y, 1.0 / ext.z, f32::from_bits(ny_nz)],
            };
            let nrc_infer_u = HaarNrcUniforms {
                counts: [
                    trace_pixels as u32,
                    NRC_LEVEL_CAPACITY as u32,
                    self.nrc_seed.wavelet_fallback.tile.coeffs.len() as u32,
                    self.ray_frame_index,
                ],
                ..nrc_train_u
            };
            self.pool.write_pod(
                device,
                queue,
                "rh_nrc_train_u",
                &nrc_train_u,
                wgpu::BufferUsages::UNIFORM,
            );
            self.pool.write_pod(
                device,
                queue,
                "rh_nrc_infer_u",
                &nrc_infer_u,
                wgpu::BufferUsages::UNIFORM,
            );
            self.nrc_uniforms_ready = true;
        }

        // Prepare RadianceCascadeTier & ContactShadowSdfPass composable helpers when GI active
        // (hoist ALL uniform writes + BG checks before opening the fused encoder/pass).
        if gi_active {
            let rc_needed = self.radiance_cascade.is_none();
            if rc_needed {
                self.radiance_cascade = Some(RadianceCascadeTier::new(device, tw, th, 16));
            }
            let surf_gen = self.pool.generation_hash(&["rh_trace_surf"], &[], &[]);
            let surf_size = self.pool.buffer("rh_trace_surf").size();
            let rc_keys = [BindingResourceKey::new(1, surf_gen, surf_size)];
            if self.rc_ext_bg_table.sync_if_dirty(&rc_keys) || self.rc_ext_bg.is_none() {
                let rc = self.radiance_cascade.as_ref().unwrap();
                self.rc_ext_bg = Some(rc.create_external_surface_bind_group(
                    device,
                    self.pool.buffer("rh_trace_surf"),
                    None,
                ));
            }
            if let Some(rc) = &self.radiance_cascade {
                let mut lz_cfg = LumenZeroConfig::default();
                lz_cfg.width = tw;
                lz_cfg.height = th;
                lz_cfg.sky_zenith = [
                    (amb_c[0] * amb_e).max(0.002),
                    (amb_c[1] * amb_e).max(0.002),
                    (amb_c[2] * amb_e).max(0.002),
                ];
                rc.write_bound_uniforms(queue, &lz_cfg, u64::from(self.ray_frame_index), 0);
            }

            if !input.occluders.is_empty() {
                if self.contact_shadow.is_none() {
                    self.contact_shadow = Some(ContactShadowSdfPass::new(device, tw, th, 64));
                }
                self.scratch_sdf_occs.clear();
                self.scratch_sdf_occs
                    .extend(input.occluders.iter().take(64).map(|o| {
                        let c = o.transform.w_axis.truncate();
                        let he = match o.occluder {
                            Occluder3D::Box(ref b) => b.size * 0.5,
                            Occluder3D::Sphere(ref s) => Vec3::splat(s.radius),
                            Occluder3D::Quad(ref q) => {
                                Vec3::new(q.size.x * 0.5, q.size.y * 0.5, 0.1)
                            }
                            Occluder3D::Polygon(_) | Occluder3D::Array(_) => {
                                let mesh = o.occluder.to_mesh();
                                let mut bmin = Vec3::splat(f32::INFINITY);
                                let mut bmax = Vec3::splat(f32::NEG_INFINITY);
                                for v in &mesh.vertices {
                                    bmin = bmin.min(*v);
                                    bmax = bmax.max(*v);
                                }
                                if mesh.vertices.is_empty() {
                                    Vec3::splat(0.5)
                                } else {
                                    ((bmax - bmin) * 0.5).max(Vec3::splat(0.05))
                                }
                            }
                        };
                        GpuSdfOccluder::box_occluder(c, he, Vec3::splat(0.7), 0.7)
                    }));
                self.pool.write_slice(
                    device,
                    queue,
                    "rh_sdf_occluders",
                    &self.scratch_sdf_occs,
                    wgpu::BufferUsages::STORAGE,
                );
                let occ_gen = self.pool.generation_hash(&["rh_sdf_occluders"], &[], &[]);
                let cs_keys = [
                    BindingResourceKey::new(1, surf_gen, surf_size),
                    BindingResourceKey::new(
                        2,
                        occ_gen,
                        self.pool.buffer("rh_sdf_occluders").size(),
                    ),
                ];
                if self.cs_ext_bg_table.sync_if_dirty(&cs_keys) || self.cs_ext_bg.is_none() {
                    let cs_pass = self.contact_shadow.as_ref().unwrap();
                    self.cs_ext_bg = Some(cs_pass.create_external_surface_bind_group(
                        device,
                        self.pool.buffer("rh_trace_surf"),
                        Some(self.pool.buffer("rh_sdf_occluders")),
                    ));
                }
                if let Some(cs_pass) = &self.contact_shadow {
                    let sun_dir = input
                        .lights
                        .iter()
                        .find(|l| l.light_type == HardwareLightType::Directional)
                        .map_or(Vec3::new(0.4, 0.8, 0.4), |l| {
                            -Vec3::from_array(l.direction)
                        });
                    cs_pass.write_bound_uniforms(
                        queue,
                        tw,
                        th,
                        sun_dir,
                        2.0,
                        input.occluders.len().min(64) as u32,
                        8,
                    );
                }
            }
        }
        if !self.rc_dummy_initialized {
            let d = [[0.0_f32; 4]; 64];
            self.pool.write_slice(
                device,
                queue,
                "rh_rc_dummy",
                &d,
                wgpu::BufferUsages::STORAGE,
            );
            self.rc_dummy_initialized = true;
        }

        // 6. Ensure cached BindGroups (0 steady-state allocs)
        self.ensure_pipeline_bind_groups(
            device,
            resolved_backend,
            full_surface_buf,
            full_decal_surf_buf,
            full_hdr_stor_buf,
            surface_buf_tag,
        );

        let cm_sun_dir = input
            .lights
            .iter()
            .find(|l| l.light_type == HardwareLightType::Directional)
            .map_or_else(
                || Vec3::new(0.4, 0.85, 0.3).normalize(),
                |l| (-Vec3::from_array(l.direction)).normalize_or(Vec3::Y),
            );
        self.causal_matsynth.prepare_frame(
            device,
            queue,
            &mut self.pool,
            tw,
            th,
            active_cam.position,
            cm_sun_dir,
            self.ray_frame_index,
        );
        if sun_bake_on {
            self.static_sun.prepare_frame(
                device,
                queue,
                &mut self.pool,
                tw,
                th,
                active_cam.position,
            );
        }

        let has_relight_splats =
            self.relight_splat_count > 0 && self.relight_splat_bvh_node_count > 0;
        if has_relight_splats {
            let cam_view_inv = active_cam.view_matrix().inverse();
            let cright = cam_view_inv.x_axis.truncate().normalize_or_zero();
            let cup = cam_view_inv.y_axis.truncate().normalize_or_zero();
            let cfwd = (-cam_view_inv.z_axis.truncate()).normalize_or_zero();
            let ctan = (active_cam.fov_y_radians * 0.5).tan().max(0.05);
            let splat_u = RelightSplatPassUniforms {
                dims: [w, h, tw, th],
                counts: [
                    snap_lights_len,
                    self.relight_splat_count,
                    self.relight_splat_bvh_node_count,
                    self.ray_frame_index,
                ],
                cam_pos_bias: [
                    active_cam.position.x,
                    active_cam.position.y,
                    active_cam.position.z,
                    1e-3,
                ],
                ambient_gi: [
                    amb_c[0] * amb_e,
                    amb_c[1] * amb_e,
                    amb_c[2] * amb_e,
                    if gi_active { 1.0 } else { 0.0 },
                ],
                cam_fwd_fov: [cfwd.x, cfwd.y, cfwd.z, ctan],
                cam_right_aspect: [
                    cright.x,
                    cright.y,
                    cright.z,
                    (tw as f32) / (th.max(1) as f32),
                ],
                cam_up_pad: [cup.x, cup.y, cup.z, 0.0],
            };
            self.pool.write_pod(
                device,
                queue,
                "rh_relight_splat_u",
                &splat_u,
                wgpu::BufferUsages::UNIFORM,
            );
            let layouts = &self.shaders.as_ref().unwrap().layouts;
            let _ = self.pool.ensure_buffer_bind_group(
                device,
                "bg_rh_splat_direct",
                &layouts.relight_splat_direct_bgl,
                &[
                    "rh_relight_splat_u",
                    "rh_trace_surf",
                    "rh_lights",
                    "rh_relight_splats",
                    "rh_relight_splat_bvh",
                    "rh_denoiser_guide",
                    "rh_denoiser_in",
                ],
            );
            let _ = self.pool.ensure_buffer_bind_group(
                device,
                "bg_rh_splat_bounce",
                &layouts.relight_splat_bounce_bgl,
                &[
                    "rh_relight_splat_u",
                    "rh_trace_surf",
                    "rh_lights",
                    "rh_relight_splats",
                    "rh_relight_splat_bvh",
                    "rh_bounce_hits",
                    "rh_bounce_gi",
                ],
            );
        }

        let even = (self.ray_frame_index & 1) == 0;
        let (wg_x, wg_y) = compute_image_dispatch_dims(tw, th);
        let (full_wg_x, full_wg_y) = compute_image_dispatch_dims(w, h);
        let use_rq = resolved_backend == RayBackendKind::WgpuRayQuery
            && self.shaders.as_ref().is_some_and(|s| s.prep_rq.is_some());

        let micro_sss_active =
            self.micro_sss_params.strength.is_finite() && self.micro_sss_params.strength > 0.0;

        let mut timings = FusedFrameTimings::default();

        // Hoist Sun-NRC v2 uniform writes, bind groups, and ping-pong state before opening encoder.
        let sun_nrc_plan = if gi_active && self.sun_nrc_enabled {
            let t_sn_setup = Instant::now();
            let st = self
                .sun_nrc_state
                .get_or_insert_with(|| Box::new(SunNrcPipeState::new(device, queue)));
            let sun_dir = input
                .lights
                .iter()
                .find(|l| l.light_type == HardwareLightType::Directional)
                .map(|l| -Vec3::from_array(l.direction))
                .or_else(|| self.static_sun.sun_dir())
                .unwrap_or(Vec3::new(0.4, 0.8, 0.4))
                .normalize_or(Vec3::Y);
            let sample_count = trace_pixels
                .min(SUN_NRC_PIPE_MAX_SAMPLES_PER_FRAME as usize)
                .min(st.runner.max_samples) as u32;
            let (query_w, query_h) = sun_nrc_query_grid(tw, th, st.runner.max_queries);
            let sample_stride = ((trace_pixels as u32) / sample_count.max(1)).max(1);
            let warmup = (st.runner.adam_step as f32 / 12.0).clamp(0.0, 1.0);
            let blend_weight = 0.25 * warmup;
            // Skip query prep, inference, and blend passes on warmup frame 0 (blend_weight == 0).
            let effective_query_count = if blend_weight > 0.0 {
                query_w.saturating_mul(query_h)
            } else {
                0
            };
            let prep_u = SunNrcPrepUniforms {
                dims_counts: [tw, th, sample_count, effective_query_count],
                sun_dir_blend: [sun_dir.x, sun_dir.y, sun_dir.z, blend_weight],
                cam_pos_pad: [
                    active_cam.position.x,
                    active_cam.position.y,
                    active_cam.position.z,
                    0.0,
                ],
                strides_frame: [sample_stride, query_w, query_h, self.ray_frame_index],
            };
            queue.write_buffer(&st.prep_u_buf, 0, bytemuck::bytes_of(&prep_u));

            let surf_buf = self.pool.buffer("rh_trace_surf");
            let bgi_buf = self.pool.buffer("rh_bounce_gi");
            let surf_gen = self.pool.generation_hash(&["rh_trace_surf"], &[], &[]);
            let bgi_gen = self.pool.generation_hash(&["rh_bounce_gi"], &[], &[]);
            let bg_keys = [
                BindingResourceKey::new(1, surf_gen, surf_buf.size()),
                BindingResourceKey::new(2, bgi_gen, bgi_buf.size()),
            ];
            if st.prep_bg_table.sync_if_dirty(&bg_keys) || st.prep_bg.is_none() {
                st.prep_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_rh_sun_nrc_prep"),
                    layout: &st.prep_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: st.prep_u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: surf_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: bgi_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: st.runner.samples_buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: st.runner.queries_buffer().as_entire_binding(),
                        },
                    ],
                }));
            }
            if blend_weight > 0.0
                && (st.blend_bg_table.sync_if_dirty(&bg_keys) || st.blend_bg.is_none())
            {
                st.blend_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_rh_sun_nrc_blend"),
                    layout: &st.blend_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: st.prep_u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: surf_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: st.out_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: bgi_buf.as_entire_binding(),
                        },
                    ],
                }));
            }

            let train_read_idx = if sample_count > 0 {
                let (read_idx, _sun_jumped) = st.runner.prepare_train_step_gpu(
                    queue,
                    sample_count,
                    sun_dir,
                    0.0025,
                    0.35,
                );
                self.sun_nrc_samples_trained = self
                    .sun_nrc_samples_trained
                    .saturating_add(u64::from(sample_count));
                read_idx
            } else {
                0
            };
            let infer_read_idx = if blend_weight > 0.0 {
                st.runner
                    .prepare_infer_gpu(queue, effective_query_count, sun_dir, &st.out_buf)
            } else {
                0
            };
            timings.sun_nrc_ms = t_sn_setup.elapsed().as_secs_f64() * 1000.0;
            Some(SunNrcFramePlan {
                sample_count,
                effective_query_count,
                blend_weight,
                train_read_idx,
                infer_read_idx,
            })
        } else {
            None
        };

        // Hoist Micro-SSS buffer sizing, uniform writes, and bind group before opening encoder.
        if micro_sss_active {
            let t_sss_setup = Instant::now();
            let st = self
                .micro_sss_state
                .get_or_insert_with(|| Box::new(MicroSssPipeState::new(device)));
            st.ensure_size(device, tw, th);
            st.write_uniforms(queue, self.micro_sss_params, active_cam.position, tw, th);
            let hdr_buf = self.pool.buffer("rh_trace_hdr");
            let surf_buf = self.pool.buffer("rh_trace_surf");
            let hdr_gen = self.pool.generation_hash(&["rh_trace_hdr"], &[], &[]);
            let surf_gen = self.pool.generation_hash(&["rh_trace_surf"], &[], &[]);
            let out_buf = st.output_hdr_buf.as_ref().expect("micro_sss_out_hdr");
            let mask_buf = st.text_mask_buf.as_ref().expect("micro_sss_text_mask");
            let bg_keys = [
                BindingResourceKey::new(1, hdr_gen, hdr_buf.size()),
                BindingResourceKey::new(2, surf_gen, surf_buf.size()),
                BindingResourceKey::new(4, st.buf_alloc_gen, out_buf.size()),
            ];
            if st.bg_table.sync_if_dirty(&bg_keys) || st.bind_group.is_none() {
                st.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_rh_micro_sss"),
                    layout: &st.bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: st.u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: hdr_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: surf_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: mask_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: out_buf.as_entire_binding(),
                        },
                    ],
                }));
            }
            timings.micro_sss_ms = t_sss_setup.elapsed().as_secs_f64() * 1000.0;
        }

        // Hoist ForeplaySR preparation + BlitFinal bind group before opening encoder.
        let t_sr_setup = Instant::now();
        let (sr_prepared, blit_bg_key) = if use_sr {
            let sr = self.sr_upscaler.as_mut().expect("sr_upscaler");
            let sr_prep = {
                let trace_mv_buf = self.pool.buffer("rh_trace_mv");
                let (trace_hdr_buf, sr_in_tag) = if micro_sss_active {
                    let st = self.micro_sss_state.as_ref().expect("micro_sss_state");
                    let out_buf = st.output_hdr_buf.as_ref().expect("micro_sss_out_hdr");
                    let tag = self.pool.generation_hash(
                        &["rh_trace_mv"],
                        &[],
                        &[1, out_buf.size(), st.buf_alloc_gen],
                    );
                    (out_buf, tag)
                } else {
                    let buf = self.pool.buffer("rh_trace_hdr");
                    let tag = self
                        .pool
                        .generation_hash(&["rh_trace_hdr", "rh_trace_mv"], &[], &[]);
                    (buf, tag)
                };
                sr.prepare_resident_buffers(device, queue, trace_hdr_buf, trace_mv_buf, sr_in_tag)
            };
            let sr_final_buf = sr.final_hdr_buffer();
            let blit_gen = self.pool.generation_hash(
                &["rh_u"],
                &[],
                &[
                    1,
                    final_hdr_tex_tag.wrapping_add(self.external_epoch),
                    sr_final_buf.size(),
                    full_hdr_stor_buf.size(),
                ],
            );
            let bgl = &self.shaders.as_ref().unwrap().layouts.blit_final_bgl;
            let _ = self
                .pool
                .ensure_bind_group_with("bg_rh_blit_sr", blit_gen, |v| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("bg_rh_blit_sr"),
                        layout: bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: v.buf("rh_u").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: sr_final_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: full_hdr_stor_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(final_hdr_tex_view),
                            },
                        ],
                    })
                });
            (Some(sr_prep), Some("bg_rh_blit_sr"))
        } else if micro_sss_active {
            let bgl = &self.shaders.as_ref().unwrap().layouts.blit_final_bgl;
            let u_buf = self.pool.buffer("rh_u");
            let u_gen = self.pool.generation_hash(&["rh_u"], &[], &[]);
            let st = self.micro_sss_state.as_mut().expect("micro_sss_state");
            let sss_out_buf = st.output_hdr_buf.as_ref().expect("micro_sss_out_hdr");
            let blit_keys = [
                BindingResourceKey::new(0, u_gen, u_buf.size()),
                BindingResourceKey::new(1, st.buf_alloc_gen, sss_out_buf.size()),
                BindingResourceKey::new(2, final_hdr_tex_tag, full_hdr_stor_buf.size()),
            ];
            if st.blit_direct_bg_table.sync_if_dirty(&blit_keys) || st.blit_direct_bg.is_none() {
                st.blit_direct_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_rh_blit_direct_sss"),
                    layout: bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: sss_out_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: full_hdr_stor_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(final_hdr_tex_view),
                        },
                    ],
                }));
            }
            (None, None)
        } else {
            let blit_gen = self.pool.generation_hash(
                &["rh_u", "rh_trace_hdr"],
                &[],
                &[
                    0,
                    final_hdr_tex_tag.wrapping_add(self.external_epoch),
                    full_hdr_stor_buf.size(),
                ],
            );
            let bgl = &self.shaders.as_ref().unwrap().layouts.blit_final_bgl;
            let _ = self
                .pool
                .ensure_bind_group_with("bg_rh_blit_direct", blit_gen, |v| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("bg_rh_blit_direct"),
                        layout: bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: v.buf("rh_u").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: v.buf("rh_trace_hdr").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: full_hdr_stor_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(final_hdr_tex_view),
                            },
                        ],
                    })
                });
            (None, Some("bg_rh_blit_direct"))
        };
        let sr_setup_ms = if use_sr {
            t_sr_setup.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };

        // 7. Single Fused CommandEncoder + Single ComputePass (production) + Single queue.submit()
        let plan = FusedFramePlan {
            tw,
            th,
            wg_x,
            wg_y,
            full_wg_x,
            full_wg_y,
            trace_pixels,
            nrc_samp_count,
            surf_bytes,
            even,
            use_rq,
            enable_restir_di: ray_cfg.enable_restir_di,
            enable_rt_shadows: ray_cfg.enable_rt_shadows,
            enable_haar_nrc: ray_cfg.enable_haar_nrc,
            enable_foreplay_denoiser: ray_cfg.enable_foreplay_denoiser,
            gi_active,
            need_den,
            need_prev_surf,
            use_full_prev,
            sun_bake_on,
            has_relight_splats,
            has_occluders: !input.occluders.is_empty(),
            micro_sss_active,
            light_tree_build,
            sun_nrc_plan,
            sr_prepared,
            blit_bg_key,
        };

        let mut compute_passes = 0u32;
        let mut dispatches = 0u32;
        let mut real_video_post_dispatched = false;
        let mut real_video_post_encode_ms = 0.0_f32;
        let mut real_video_post_passes_active = 0_u32;
        let real_video_post_active = self.real_video_post_config.has_active_stage();
        let submit_ms = {
            #[cfg(debug_assertions)]
            let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rh_fused_frame_enc"),
            });

            // Hoist all encoder-level buffer clears before opening the fused ComputePass.
            // Verified hazard-free: neither buffer is accessed earlier in the frame.
            if self.causal_matsynth.needs_radiative_feedback() {
                enc.clear_buffer(self.pool.buffer("cm_cell_accum"), 0, None);
            }
            if let Some(sr) = self.sr_upscaler.as_ref().filter(|_| sr_prepared.is_some()) {
                enc.clear_buffer(sr.stats_buffer(), 0, None);
            }

            {
                let refs = FusedFrameRefs {
                    shaders: self.shaders.as_ref().expect("shaders"),
                    pool: &self.pool,
                    causal_matsynth: &self.causal_matsynth,
                    static_sun: &self.static_sun,
                    sun_nrc_state: self.sun_nrc_state.as_deref(),
                    radiance_cascade: self.radiance_cascade.as_ref(),
                    rc_ext_bg: self.rc_ext_bg.as_ref(),
                    contact_shadow: self.contact_shadow.as_ref(),
                    cs_ext_bg: self.cs_ext_bg.as_ref(),
                    micro_sss_state: self.micro_sss_state.as_deref(),
                    sr_upscaler: self.sr_upscaler.as_ref(),
                    shader_choice: self.shader_choice,
                };

                if let Some(marks) = self.gpu_marks.as_mut() {
                    marks.begin_frame();
                    marks.mark(&mut enc, "frame_start");
                    let mut host = FusedPassHost::Marked {
                        enc: &mut enc,
                        marks,
                        compute_passes: &mut compute_passes,
                        dispatches: &mut dispatches,
                    };
                    encode_rays_house_frame_stages(&mut host, &refs, &plan, &mut timings);
                } else {
                    compute_passes = 1;
                    let pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("rh_fused_frame_pass"),
                        timestamp_writes: None,
                    });
                    let mut host = FusedPassHost::Single {
                        pass,
                        dispatches: &mut dispatches,
                    };
                    encode_rays_house_frame_stages(&mut host, &refs, &plan, &mut timings);
                }
            }

            if real_video_post_active {
                let t_rv = Instant::now();
                let rv_state = self
                    .real_video_post_state
                    .get_or_insert_with(|| Box::new(RealVideoPostPipeState::new(device)));
                let surf_key = surface_buf_tag.wrapping_add(self.external_epoch);
                let hdr_key = final_hdr_tex_tag.wrapping_add(self.external_epoch);
                real_video_post_passes_active = rv_state.encode_post_chain(
                    device,
                    queue,
                    &mut enc,
                    &self.real_video_post_config,
                    active_cam,
                    w,
                    h,
                    self.ray_frame_index,
                    &mut self.pixsoma_temporal_reset_pending,
                    full_surface_buf,
                    full_hdr_stor_buf,
                    surf_key,
                    hdr_key,
                )?;
                real_video_post_dispatched = real_video_post_passes_active > 0;
                real_video_post_encode_ms = (t_rv.elapsed().as_secs_f64() * 1000.0) as f32;
                compute_passes += real_video_post_passes_active;
                dispatches += real_video_post_passes_active;
                if let Some(marks) = self.gpu_marks.as_mut() {
                    marks.mark(&mut enc, "real_video_post");
                }
            } else if let Some(rv_state) = self.real_video_post_state.as_mut() {
                rv_state.last_output = RealVideoOutputKind::None;
            }

            let t_sub = Instant::now();
            queue.submit(Some(enc.finish()));
            #[cfg(debug_assertions)]
            if let Some(err) = pollster::block_on(error_scope.pop()) {
                return Err(RenderHardwareError::Execution(format!(
                    "Rays House fused frame validation error: {err}"
                )));
            }
            t_sub.elapsed().as_secs_f64() * 1000.0
        };

        self.last_fusion_stats = RayPipelinePassFusionStats {
            command_encoders: 1,
            compute_passes,
            dispatches,
            queue_submits: 1,
        };

        let rt_shadow_pass_ms = timings.rt_shadow_pass_ms;
        let rt_gi_pass_ms = timings.rt_gi_pass_ms;
        let sun_nrc_ms = if plan.sun_nrc_plan.is_some() {
            timings.sun_nrc_ms.max(1e-6)
        } else {
            0.0
        };
        let micro_sss_ms = if micro_sss_active {
            timings.micro_sss_ms
        } else {
            0.0
        };
        let denoiser_ms = if ray_cfg.enable_foreplay_denoiser || ray_cfg.enable_foreplay_sr {
            (timings.denoiser_encode_ms + sr_setup_ms + submit_ms).max(1e-6)
        } else {
            0.0
        };

        self.prev_cam = Some(*active_cam);
        self.prev_jitter = jitter_px;
        self.ray_frame_index = self.ray_frame_index.wrapping_add(1);

        let live_trace_bytes = surf_bytes
            + prev_surf_bytes
            + mv_bytes
            + guide_bytes
            + din_bytes
            + trace_hdr_bytes
            + res_bytes * 2
            + mem8_bytes * 2
            + state_bytes * 2
            + rd_bytes * 2
            + hit_bytes
            + bounce_gi_bytes
            + nrc_q_bytes
            + nrc_out_bytes
            + nrc_s_bytes;
        let live_scene_bytes = [
            "rh_instances",
            "rh_materials",
            "rh_lights",
            "rh_light_remap",
            "rh_cwbvh_nodes",
            "rh_cwbvh_tris",
            "rh_cwbvh_omm",
            "rh_raw_tris",
            "rh_raw_omm",
            "rh_inst_meta",
            "rh_light_tree",
        ]
        .iter()
        .map(|k| self.pool.buffer(k).size())
        .sum::<u64>();
        let live_blas_bytes: u64 = self
            .rq_blas
            .iter()
            .filter_map(|e| e.as_ref().map(|b| b._vbuf.size()))
            .sum();
        let live_sr_bytes = if use_sr {
            (full_pixels as u64) * 16 * 3
        } else {
            0
        };
        let live_rc_cs_bytes = self
            .radiance_cascade
            .as_ref()
            .map_or(0, |r| r.output_buffer().size())
            + self
                .contact_shadow
                .as_ref()
                .map_or(0, |c| c.output_buffer().size());
        let splat_vram_bytes = if has_relight_splats {
            self.pool.buffer("rh_relight_splats").size()
                + self.pool.buffer("rh_relight_splat_bvh").size()
                + self.pool.buffer("rh_relight_splat_u").size()
        } else {
            0
        };
        let rt_vram_bytes = live_trace_bytes
            + live_scene_bytes
            + live_blas_bytes
            + live_sr_bytes
            + live_rc_cs_bytes
            + splat_vram_bytes
            + self.causal_matsynth.vram_bytes(&self.pool)
            + self.static_sun.vram_bytes()
            + self
                .sun_nrc_state
                .as_ref()
                .map_or(0, |s| s.vram_bytes())
            + self
                .micro_sss_state
                .as_ref()
                .map_or(0, |s| s.vram_bytes())
            + self
                .real_video_post_state
                .as_ref()
                .map_or(0, |s| s.vram_bytes());

        let binding_stats_after = self.binding_stats();
        Ok(RayPipelineStepOutput {
            rt_shadow_pass_ms,
            rt_gi_pass_ms,
            denoiser_ms,
            rt_backend_used: resolved_backend,
            rt_vram_bytes,
            blas_rebuilt: self.last_blas_rebuilt,
            tlas_updated: self.last_tlas_updated,
            dgf_cluster_count: self.last_dgf_cluster_count,
            bind_group_rebuilds: binding_stats_after
                .bind_group_rebuilds
                .saturating_sub(binding_stats_before.bind_group_rebuilds),
            bind_group_cache_hits: binding_stats_after
                .hits
                .saturating_sub(binding_stats_before.hits),
            sun_nrc_ms,
            sun_nrc_enabled: self.sun_nrc_enabled && gi_active,
            sun_nrc_samples_trained: if self.sun_nrc_enabled && gi_active {
                self.sun_nrc_samples_trained
            } else {
                0
            },
            sun_nrc_last_loss: if self.sun_nrc_enabled && gi_active {
                self.sun_nrc_last_loss
            } else {
                None
            },
            micro_sss_active,
            micro_sss_ms,
            real_video_post_dispatched,
            real_video_post_encode_ms,
            real_video_post_passes_active,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_snapshot_to_pool(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        struct_changed: bool,
        xf_changed: bool,
        mat_changed: bool,
        light_changed: bool,
    ) -> Result<(), RenderHardwareError> {
        let snap = &self.cached_snapshot;
        if struct_changed || xf_changed {
            let dummy_i = [GpuInstanceRecord::default()];
            let i_slice = if snap.instances.is_empty() {
                &dummy_i[..]
            } else {
                &snap.instances[..]
            };
            self.pool.write_slice(
                device,
                queue,
                "rh_instances",
                i_slice,
                wgpu::BufferUsages::STORAGE,
            );
        }
        if struct_changed || mat_changed {
            let dummy_m = [GpuMaterialDesc::default()];
            let m_slice = if snap.materials.is_empty() {
                &dummy_m[..]
            } else {
                &snap.materials[..]
            };
            self.pool.write_slice(
                device,
                queue,
                "rh_materials",
                m_slice,
                wgpu::BufferUsages::STORAGE,
            );
        }
        if struct_changed || light_changed {
            let dummy_l = [RaysHouseLight::default()];
            let l_slice = if snap.lights.is_empty() {
                &dummy_l[..]
            } else {
                &snap.lights[..]
            };
            self.pool.write_slice(
                device,
                queue,
                "rh_lights",
                l_slice,
                wgpu::BufferUsages::STORAGE,
            );

            let remap_src = &snap.light_remap.translate_light_index;
            let dummy_r = [INVALID_LIGHT_SLOT];
            let r_slice = if remap_src.is_empty() {
                &dummy_r[..]
            } else {
                &remap_src[..]
            };
            self.pool.write_slice(
                device,
                queue,
                "rh_light_remap",
                r_slice,
                wgpu::BufferUsages::STORAGE,
            );
        }
        if struct_changed {
            let dummy_n = [Cwbvh8Node::default()];
            let n_slice = if snap.cwbvh_nodes.is_empty() {
                &dummy_n[..]
            } else {
                &snap.cwbvh_nodes[..]
            };
            self.pool.write_slice(
                device,
                queue,
                "rh_cwbvh_nodes",
                n_slice,
                wgpu::BufferUsages::STORAGE,
            );

            let dummy_t = [GpuPathTriangle::default()];
            let t_slice = if snap.cwbvh_tris.is_empty() {
                &dummy_t[..]
            } else {
                &snap.cwbvh_tris[..]
            };
            self.pool.write_slice(
                device,
                queue,
                "rh_cwbvh_tris",
                t_slice,
                wgpu::BufferUsages::STORAGE,
            );

            let dummy_o = [SoftwareOmm64::all_opaque()];
            let o_slice = if snap.cwbvh_omm_masks.is_empty() {
                &dummy_o[..]
            } else {
                &snap.cwbvh_omm_masks[..]
            };
            self.pool.write_slice(
                device,
                queue,
                "rh_cwbvh_omm",
                o_slice,
                wgpu::BufferUsages::STORAGE,
            );

            let rt_slice = if snap.raw_tris.is_empty() {
                &dummy_t[..]
            } else {
                &snap.raw_tris[..]
            };
            self.pool.write_slice(
                device,
                queue,
                "rh_raw_tris",
                rt_slice,
                wgpu::BufferUsages::STORAGE,
            );

            let ro_slice = if snap.raw_omm_masks.is_empty() {
                &dummy_o[..]
            } else {
                &snap.raw_omm_masks[..]
            };
            self.pool.write_slice(
                device,
                queue,
                "rh_raw_omm",
                ro_slice,
                wgpu::BufferUsages::STORAGE,
            );
        }

        Ok(())
    }

    fn sync_ray_query_as(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        struct_changed: bool,
    ) {
        let snap = &self.cached_snapshot;
        let mut metas = Vec::with_capacity(snap.instances.len().max(1));
        for inst in &snap.instances {
            let slice = snap.mesh_slices[inst.mesh_slot as usize];
            metas.push(RayQueryInstanceMeta {
                raw_tri_offset: slice.raw_tri_offset,
                raw_tri_count: slice.raw_tri_count,
                material_slot: inst.material_slot,
                flags: inst.flags,
                leaf_kind: inst.leaf_kind,
                splat_or_prism_offset: inst.splat_or_prism_offset,
                splat_or_prism_count: inst.splat_or_prism_count,
                tet_offset: inst.tet_offset,
            });
        }
        if metas.is_empty() {
            metas.push(RayQueryInstanceMeta::default());
        }
        self.pool.write_slice(
            device,
            queue,
            "rh_inst_meta",
            &metas,
            wgpu::BufferUsages::STORAGE,
        );

        if struct_changed {
            self.rq_blas.clear();
            for (m_idx, slice) in snap.mesh_slices.iter().enumerate() {
                let start = slice.raw_tri_offset as usize;
                let count = slice.raw_tri_count as usize;
                if count == 0 {
                    self.rq_blas.push(None);
                    continue;
                }
                let mut verts: Vec<[f32; 3]> = Vec::with_capacity(count * 3);
                for tri in &snap.raw_tris[start..start + count] {
                    verts.push([tri.p0[0], tri.p0[1], tri.p0[2]]);
                    verts.push([tri.p1[0], tri.p1[1], tri.p1[2]]);
                    verts.push([tri.p2[0], tri.p2[1], tri.p2[2]]);
                }
                let vbuf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rh_pipe_blas_verts"),
                    size: (verts.len() * 12) as u64,
                    usage: wgpu::BufferUsages::BLAS_INPUT
                        | wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&vbuf, 0, bytemuck::cast_slice(&verts));
                let geom_flags = if slice.has_cutout_omm {
                    wgpu::AccelerationStructureGeometryFlags::empty()
                } else {
                    wgpu::AccelerationStructureGeometryFlags::OPAQUE
                };
                let size_desc = wgpu::BlasTriangleGeometrySizeDescriptor {
                    vertex_format: wgpu::VertexFormat::Float32x3,
                    vertex_count: (count * 3) as u32,
                    index_format: None,
                    index_count: None,
                    flags: geom_flags,
                };
                let blas = device.create_blas(
                    &wgpu::CreateBlasDescriptor {
                        label: Some(&format!("rh_pipe_blas_{m_idx}")),
                        flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                        update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                    },
                    wgpu::BlasGeometrySizeDescriptors::Triangles {
                        descriptors: vec![size_desc],
                    },
                );
                self.rq_blas.push(Some(RqBlasEntry {
                    blas,
                    _vbuf: vbuf,
                    tri_count: count as u32,
                    has_cutout_omm: slice.has_cutout_omm,
                }));
            }
        }

        let req_inst = (snap.instances.len() as u32).max(1);
        if self.rq_tlas.is_none() || req_inst > self.rq_tlas_cap {
            let cap = req_inst.next_power_of_two();
            self.rq_tlas = Some(device.create_tlas(&wgpu::CreateTlasDescriptor {
                label: Some("rh_pipe_tlas"),
                max_instances: cap,
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
                    | wgpu::AccelerationStructureFlags::ALLOW_UPDATE,
                update_mode: wgpu::AccelerationStructureUpdateMode::PreferUpdate,
            }));
            self.rq_tlas_cap = cap;
            self.rq_tlas_gen = self.rq_tlas_gen.wrapping_add(1);
        }

        let tlas = self.rq_tlas.as_mut().unwrap();
        for slot in tlas.get_mut_slice(0..self.rq_tlas_cap as usize).unwrap() {
            *slot = None;
        }
        for (idx, inst) in snap.instances.iter().enumerate() {
            if let Some(Some(entry)) = self.rq_blas.get(inst.mesh_slot as usize) {
                let mask = snap.instance_cull_masks.get(idx).copied().unwrap_or(0xFF);
                tlas[idx] = Some(wgpu::TlasInstance::new(
                    &entry.blas,
                    inst.local_to_world.to_wgpu_row_major_12(),
                    idx as u32,
                    mask,
                ));
            }
        }

        let mut size_descs = Vec::new();
        let mut blas_descs = Vec::new();
        if struct_changed {
            for entry_opt in &self.rq_blas {
                if let Some(entry) = entry_opt {
                    let geom_flags = if entry.has_cutout_omm {
                        wgpu::AccelerationStructureGeometryFlags::empty()
                    } else {
                        wgpu::AccelerationStructureGeometryFlags::OPAQUE
                    };
                    size_descs.push(wgpu::BlasTriangleGeometrySizeDescriptor {
                        vertex_format: wgpu::VertexFormat::Float32x3,
                        vertex_count: entry.tri_count * 3,
                        index_format: None,
                        index_count: None,
                        flags: geom_flags,
                    });
                } else {
                    size_descs.push(wgpu::BlasTriangleGeometrySizeDescriptor {
                        vertex_format: wgpu::VertexFormat::Float32x3,
                        vertex_count: 0,
                        index_format: None,
                        index_count: None,
                        flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
                    });
                }
            }
            for (i, entry_opt) in self.rq_blas.iter().enumerate() {
                if let Some(entry) = entry_opt {
                    blas_descs.push(wgpu::BlasBuildEntry {
                        blas: &entry.blas,
                        geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                            wgpu::BlasTriangleGeometry {
                                size: &size_descs[i],
                                vertex_buffer: &entry._vbuf,
                                first_vertex: 0,
                                vertex_stride: 12,
                                index_buffer: None,
                                first_index: None,
                                transform_buffer: None,
                                transform_buffer_offset: None,
                            },
                        ]),
                    });
                }
            }
        }

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rh_pipe_as_build_enc"),
        });
        enc.build_acceleration_structures(
            blas_descs.iter(),
            std::iter::once(self.rq_tlas.as_ref().unwrap()),
        );
        queue.submit(Some(enc.finish()));
    }

    fn ensure_scene_placeholder_buffers(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.scene_placeholders_initialized {
            return;
        }
        self.pool.write_slice(
            device,
            queue,
            "rh_instances",
            &[GpuInstanceRecord::default()],
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "rh_materials",
            &[GpuMaterialDesc::default()],
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "rh_lights",
            &[RaysHouseLight::default()],
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "rh_light_remap",
            &[INVALID_LIGHT_SLOT],
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "rh_cwbvh_nodes",
            &[Cwbvh8Node::default()],
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "rh_cwbvh_tris",
            &[GpuPathTriangle::default()],
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "rh_cwbvh_omm",
            &[SoftwareOmm64::all_opaque()],
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "rh_raw_tris",
            &[GpuPathTriangle::default()],
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "rh_raw_omm",
            &[SoftwareOmm64::all_opaque()],
            wgpu::BufferUsages::STORAGE,
        );
        self.pool.write_slice(
            device,
            queue,
            "rh_inst_meta",
            &[RayQueryInstanceMeta::default()],
            wgpu::BufferUsages::STORAGE,
        );
        self.scene_placeholders_initialized = true;
    }

    fn prepare_light_tree_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> LightTreePreparedBuild {
        let prep = LightTree::build_cpu(&self.cached_snapshot.lights);
        let leaf_cap = prep.leaf_capacity.max(1);
        self.cached_light_tree_leaf_cap = leaf_cap as u32;
        let total_nodes = leaf_cap * 2;
        let node_bytes = (total_nodes * std::mem::size_of::<LightTreeNode>()).max(64) as u64;

        let dummy_m = [0u32];
        let m2o = if prep.morton_to_orig.is_empty() {
            &dummy_m[..]
        } else {
            &prep.morton_to_orig[..]
        };
        let mc = if prep.morton_codes.is_empty() {
            &dummy_m[..]
        } else {
            &prep.morton_codes[..]
        };

        self.pool
            .write_slice(device, queue, "rh_lt_m2o", m2o, wgpu::BufferUsages::STORAGE);
        self.pool
            .write_slice(device, queue, "rh_lt_mc", mc, wgpu::BufferUsages::STORAGE);
        self.pool.ensure_storage(
            device,
            "rh_light_tree",
            node_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );

        let n_lights = self.cached_snapshot.lights.len() as u32;
        let leaves_u = LightTreeBuildUniforms {
            params: [n_lights, leaf_cap as u32, 0, 0],
        };
        self.pool.write_pod(
            device,
            queue,
            "rh_lt_leaves_u",
            &leaves_u,
            wgpu::BufferUsages::UNIFORM,
        );

        let levels_count = leaf_cap.trailing_zeros();
        let ubo_align = device.limits().min_uniform_buffer_offset_alignment.max(16) as usize;
        let slots = (levels_count as usize).max(1);
        let mut level_bytes = vec![0u8; slots * ubo_align];
        for (i, d) in (0..levels_count).rev().enumerate() {
            let level_start = 1u32 << d;
            let level_len = 1u32 << d;
            let u = LightTreeBuildUniforms {
                params: [n_lights, leaf_cap as u32, level_start, level_len],
            };
            level_bytes[i * ubo_align..i * ubo_align + 16].copy_from_slice(bytemuck::bytes_of(&u));
        }
        self.pool.write_bytes(
            device,
            queue,
            "rh_lt_levels_u",
            &level_bytes,
            wgpu::BufferUsages::UNIFORM,
        );

        let leaves_bgl = &self.shaders.as_ref().unwrap().layouts.light_leaves_bgl;
        let _ = self.pool.ensure_buffer_bind_group(
            device,
            "bg_rh_lt_leaves",
            leaves_bgl,
            &[
                "rh_lt_leaves_u",
                "rh_lights",
                "rh_lt_m2o",
                "rh_lt_mc",
                "rh_light_tree",
            ],
        );
        let levels_bgl = &self.shaders.as_ref().unwrap().layouts.light_levels_bgl;
        let levels_gen = self
            .pool
            .generation_hash(&["rh_lt_levels_u", "rh_light_tree"], &[], &[]);
        let _ = self
            .pool
            .ensure_bind_group_with("bg_rh_lt_levels", levels_gen, |v| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_rh_lt_levels"),
                    layout: levels_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: v.buf("rh_lt_levels_u"),
                                offset: 0,
                                size: wgpu::BufferSize::new(16),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: v.buf("rh_light_tree").as_entire_binding(),
                        },
                    ],
                })
            });

        LightTreePreparedBuild {
            leaf_cap,
            levels_count,
            ubo_align,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_pipeline_bind_groups(
        &mut self,
        device: &wgpu::Device,
        resolved_backend: RayBackendKind,
        full_surface_buf: &wgpu::Buffer,
        full_decal_surf_buf: &wgpu::Buffer,
        full_hdr_stor_buf: &wgpu::Buffer,
        surface_buf_tag: u64,
    ) {
        let layouts = &self.shaders.as_ref().unwrap().layouts;
        let ext_tag = fnv1a_bytes(
            &surface_buf_tag
                .rotate_left(17)
                .wrapping_add(self.external_epoch)
                .to_le_bytes(),
        );

        // Prep
        if resolved_backend == RayBackendKind::WgpuRayQuery {
            if let Some(tlas) = &self.rq_tlas {
                let g = self.pool.generation_hash(
                    &[
                        "rh_u",
                        "rh_inst_meta",
                        "rh_raw_omm",
                        "rh_trace_surf",
                        "rh_trace_mv",
                        "rh_prev_surf",
                    ],
                    &[],
                    &[ext_tag, self.rq_tlas_gen],
                );
                let bgl = &layouts.prep_rq_bgl;
                let _ = self.pool.ensure_bind_group_with("bg_rh_prep_rq", g, |v| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("bg_rh_prep_rq"),
                        layout: bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: v.buf("rh_u").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: full_surface_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: tlas.as_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: v.buf("rh_inst_meta").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: v.buf("rh_raw_omm").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: v.buf("rh_trace_surf").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: v.buf("rh_trace_mv").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: v.buf("rh_prev_surf").as_entire_binding(),
                            },
                        ],
                    })
                });
            }
        } else {
            let g = self.pool.generation_hash(
                &[
                    "rh_u",
                    "rh_instances",
                    "rh_cwbvh_nodes",
                    "rh_cwbvh_tris",
                    "rh_cwbvh_omm",
                    "rh_trace_surf",
                    "rh_trace_mv",
                    "rh_prev_surf",
                ],
                &[],
                &[ext_tag],
            );
            let bgl = &layouts.prep_cwbvh8_bgl;
            let _ = self
                .pool
                .ensure_bind_group_with("bg_rh_prep_cwbvh8", g, |v| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("bg_rh_prep_cwbvh8"),
                        layout: bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: v.buf("rh_u").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: full_surface_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: v.buf("rh_instances").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: v.buf("rh_cwbvh_nodes").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: v.buf("rh_cwbvh_tris").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: v.buf("rh_cwbvh_omm").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: v.buf("rh_trace_surf").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: v.buf("rh_trace_mv").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 8,
                                resource: v.buf("rh_prev_surf").as_entire_binding(),
                            },
                        ],
                    })
                });
        }

        let guide_bgl = &self.shaders.as_ref().unwrap().layouts.guide_bgl;
        let _ = self.pool.ensure_buffer_bind_group(
            device,
            "bg_rh_guide",
            guide_bgl,
            &["rh_u", "rh_trace_surf", "rh_denoiser_guide"],
        );

        // M1
        if resolved_backend == RayBackendKind::WgpuRayQuery {
            if let Some(tlas) = &self.rq_tlas {
                let g = self.pool.generation_hash(
                    &[
                        "rh_u",
                        "rh_trace_surf",
                        "rh_inst_meta",
                        "rh_lights",
                        "rh_raw_omm",
                        "rh_denoiser_in",
                    ],
                    &[],
                    &[ext_tag, self.rq_tlas_gen],
                );
                let bgl = &self.shaders.as_ref().unwrap().layouts.m1_rq_bgl;
                let _ = self.pool.ensure_bind_group_with("bg_rh_m1_rq", g, |v| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("bg_rh_m1_rq"),
                        layout: bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: v.buf("rh_u").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: tlas.as_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: v.buf("rh_trace_surf").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: v.buf("rh_inst_meta").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: v.buf("rh_lights").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: v.buf("rh_raw_omm").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: full_decal_surf_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: v.buf("rh_denoiser_in").as_entire_binding(),
                            },
                        ],
                    })
                });
            }
        } else {
            let g = self.pool.generation_hash(
                &[
                    "rh_u",
                    "rh_trace_surf",
                    "rh_instances",
                    "rh_lights",
                    "rh_cwbvh_nodes",
                    "rh_cwbvh_tris",
                    "rh_cwbvh_omm",
                    "rh_denoiser_in",
                ],
                &[],
                &[ext_tag],
            );
            let bgl = &self.shaders.as_ref().unwrap().layouts.m1_cwbvh8_bgl;
            let _ = self.pool.ensure_bind_group_with("bg_rh_m1_cwbvh8", g, |v| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_rh_m1_cwbvh8"),
                    layout: bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: v.buf("rh_u").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: v.buf("rh_trace_surf").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: v.buf("rh_instances").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: v.buf("rh_lights").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: v.buf("rh_cwbvh_nodes").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: v.buf("rh_cwbvh_tris").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: v.buf("rh_cwbvh_omm").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: full_decal_surf_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: v.buf("rh_denoiser_in").as_entire_binding(),
                        },
                    ],
                })
            });
        }

        // M2 ping-pong
        for (bg_init, bg_vis_c, bg_vis_r, bg_spat, prev_r, curr_r) in [
            (
                "bg_rh_m2_init_a",
                "bg_rh_m2_vis_cwbvh8_a",
                "bg_rh_m2_vis_rq_a",
                "bg_rh_m2_spat_a",
                "rh_di_res_b",
                "rh_di_res_a",
            ),
            (
                "bg_rh_m2_init_b",
                "bg_rh_m2_vis_cwbvh8_b",
                "bg_rh_m2_vis_rq_b",
                "bg_rh_m2_spat_b",
                "rh_di_res_a",
                "rh_di_res_b",
            ),
        ] {
            let init_bgl = &self.shaders.as_ref().unwrap().layouts.m2_init_bgl;
            let _ = self.pool.ensure_buffer_bind_group(
                device,
                bg_init,
                init_bgl,
                &[
                    "rh_u",
                    "rh_trace_surf",
                    "rh_prev_surf",
                    "rh_lights",
                    "rh_light_tree",
                    "rh_light_remap",
                    prev_r,
                    curr_r,
                ],
            );

            if resolved_backend == RayBackendKind::WgpuRayQuery {
                if let Some(tlas) = &self.rq_tlas {
                    let g = self.pool.generation_hash(
                        &[
                            "rh_u",
                            "rh_trace_surf",
                            "rh_inst_meta",
                            "rh_lights",
                            "rh_raw_omm",
                            curr_r,
                            "rh_denoiser_in",
                        ],
                        &[],
                        &[self.rq_tlas_gen],
                    );
                    let bgl = &self.shaders.as_ref().unwrap().layouts.m2_vis_rq_bgl;
                    let _ = self.pool.ensure_bind_group_with(bg_vis_r, g, |v| {
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some(bg_vis_r),
                            layout: bgl,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: v.buf("rh_u").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: tlas.as_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: v.buf("rh_trace_surf").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: v.buf("rh_inst_meta").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: v.buf("rh_lights").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 5,
                                    resource: v.buf("rh_raw_omm").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 6,
                                    resource: v.buf(curr_r).as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 7,
                                    resource: v.buf("rh_denoiser_in").as_entire_binding(),
                                },
                            ],
                        })
                    });
                }
            } else {
                let vis_bgl = &self.shaders.as_ref().unwrap().layouts.m2_vis_cwbvh8_bgl;
                let _ = self.pool.ensure_buffer_bind_group(
                    device,
                    bg_vis_c,
                    vis_bgl,
                    &[
                        "rh_u",
                        "rh_trace_surf",
                        "rh_instances",
                        "rh_lights",
                        "rh_cwbvh_nodes",
                        "rh_cwbvh_tris",
                        "rh_cwbvh_omm",
                        curr_r,
                        "rh_denoiser_in",
                    ],
                );
            }

            let spat_g = self.pool.generation_hash(
                &[
                    "rh_u",
                    "rh_trace_surf",
                    "rh_lights",
                    curr_r,
                    "rh_denoiser_in",
                ],
                &[],
                &[ext_tag],
            );
            let spat_bgl = &self.shaders.as_ref().unwrap().layouts.m2_spatial_bgl;
            let _ = self.pool.ensure_bind_group_with(bg_spat, spat_g, |v| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(bg_spat),
                    layout: spat_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: v.buf("rh_u").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: v.buf("rh_trace_surf").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: v.buf("rh_lights").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: full_decal_surf_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: v.buf(curr_r).as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: v.buf("rh_denoiser_in").as_entire_binding(),
                        },
                    ],
                })
            });
        }

        // Seed HDR fallback
        let seed_g = self.pool.generation_hash(
            &["rh_u", "rh_trace_surf", "rh_denoiser_in"],
            &[],
            &[ext_tag],
        );
        let seed_bgl = &self.shaders.as_ref().unwrap().layouts.seed_hdr_bgl;
        let _ = self
            .pool
            .ensure_bind_group_with("bg_rh_seed_hdr", seed_g, |v| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_rh_seed_hdr"),
                    layout: seed_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: v.buf("rh_u").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: v.buf("rh_trace_surf").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: full_hdr_stor_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: v.buf("rh_denoiser_in").as_entire_binding(),
                        },
                    ],
                })
            });

        // M3 Bounce + Shade + NRC + Combine
        if resolved_backend == RayBackendKind::WgpuRayQuery {
            if let Some(tlas) = &self.rq_tlas {
                let bg_b = self.pool.generation_hash(
                    &[
                        "rh_u",
                        "rh_trace_surf",
                        "rh_inst_meta",
                        "rh_raw_tris",
                        "rh_raw_omm",
                        "rh_pg_cells",
                        "rh_bounce_hits",
                    ],
                    &[],
                    &[self.rq_tlas_gen],
                );
                let bgl_b = &self.shaders.as_ref().unwrap().layouts.m3_bounce_rq_bgl;
                let _ = self
                    .pool
                    .ensure_bind_group_with("bg_rh_m3_bounce_rq", bg_b, |v| {
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("bg_rh_m3_bounce_rq"),
                            layout: bgl_b,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: v.buf("rh_u").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: tlas.as_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: v.buf("rh_trace_surf").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: v.buf("rh_inst_meta").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: v.buf("rh_raw_tris").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 5,
                                    resource: v.buf("rh_raw_omm").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 6,
                                    resource: v.buf("rh_pg_cells").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 7,
                                    resource: v.buf("rh_bounce_hits").as_entire_binding(),
                                },
                            ],
                        })
                    });
                let bg_s = self.pool.generation_hash(
                    &[
                        "rh_u",
                        "rh_bounce_hits",
                        "rh_lights",
                        "rh_inst_meta",
                        "rh_raw_omm",
                        "rh_bounce_gi",
                        "rh_nrc_samples",
                    ],
                    &[],
                    &[self.rq_tlas_gen],
                );
                let bgl_s = &self.shaders.as_ref().unwrap().layouts.m3_shade_rq_bgl;
                let _ = self
                    .pool
                    .ensure_bind_group_with("bg_rh_m3_shade_rq", bg_s, |v| {
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("bg_rh_m3_shade_rq"),
                            layout: bgl_s,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: v.buf("rh_u").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: tlas.as_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: v.buf("rh_bounce_hits").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: v.buf("rh_lights").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: v.buf("rh_inst_meta").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 5,
                                    resource: v.buf("rh_raw_omm").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 6,
                                    resource: v.buf("rh_bounce_gi").as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 7,
                                    resource: v.buf("rh_nrc_samples").as_entire_binding(),
                                },
                            ],
                        })
                    });
            }
        } else {
            let b_bgl = &self.shaders.as_ref().unwrap().layouts.m3_bounce_cwbvh8_bgl;
            let _ = self.pool.ensure_buffer_bind_group(
                device,
                "bg_rh_m3_bounce_cwbvh8",
                b_bgl,
                &[
                    "rh_u",
                    "rh_trace_surf",
                    "rh_instances",
                    "rh_cwbvh_nodes",
                    "rh_cwbvh_tris",
                    "rh_cwbvh_omm",
                    "rh_pg_cells",
                    "rh_bounce_hits",
                ],
            );
            let s_bgl = &self.shaders.as_ref().unwrap().layouts.m3_shade_cwbvh8_bgl;
            let _ = self.pool.ensure_buffer_bind_group(
                device,
                "bg_rh_m3_shade_cwbvh8",
                s_bgl,
                &[
                    "rh_u",
                    "rh_bounce_hits",
                    "rh_lights",
                    "rh_instances",
                    "rh_cwbvh_nodes",
                    "rh_cwbvh_tris",
                    "rh_cwbvh_omm",
                    "rh_bounce_gi",
                    "rh_nrc_samples",
                ],
            );
        }

        if self.nrc_uniforms_ready {
            let nrc_prep_bgl = &self.shaders.as_ref().unwrap().layouts.nrc_prep_bgl;
            let _ = self.pool.ensure_buffer_bind_group(
                device,
                "bg_rh_nrc_prep",
                nrc_prep_bgl,
                &["rh_u", "rh_trace_surf", "rh_nrc_queries"],
            );
            let nrc_train_bgl = &self.shaders.as_ref().unwrap().layouts.nrc_train_bgl;
            let _ = self.pool.ensure_buffer_bind_group(
                device,
                "bg_rh_nrc_train",
                nrc_train_bgl,
                &[
                    "rh_nrc_train_u",
                    "rh_nrc_samples",
                    "rh_nrc_cells",
                    "rh_nrc_w_sgd",
                    "rh_nrc_w_ema",
                    "rh_nrc_grad_q16",
                ],
            );
            let nrc_infer_bgl = &self.shaders.as_ref().unwrap().layouts.nrc_infer_bgl;
            let _ = self.pool.ensure_buffer_bind_group(
                device,
                "bg_rh_nrc_infer",
                nrc_infer_bgl,
                &[
                    "rh_nrc_infer_u",
                    "rh_nrc_queries",
                    "rh_nrc_cells",
                    "rh_nrc_w_ema",
                    "rh_nrc_wavelet",
                    "rh_nrc_out",
                ],
            );
        }

        // Combine GI
        let (rc_size, rc_ext_buf) = match self.radiance_cascade.as_ref() {
            Some(rc) => (rc.output_buffer().size(), Some(rc.output_buffer())),
            None => (self.pool.buffer("rh_rc_dummy").size(), None),
        };
        let (cs_size, cs_ext_buf) = match self.contact_shadow.as_ref() {
            Some(cs_p) => (cs_p.output_buffer().size(), Some(cs_p.output_buffer())),
            None => (self.pool.buffer("rh_rc_dummy").size(), None),
        };
        let comb_g = self.pool.generation_hash(
            &[
                "rh_u",
                "rh_trace_surf",
                "rh_bounce_hits",
                "rh_bounce_gi",
                "rh_nrc_out",
                "rh_pg_cells",
                "rh_denoiser_in",
            ],
            &[],
            &[
                rc_size,
                cs_size,
                self.rc_ext_bg_table.built_epoch(),
                self.cs_ext_bg_table.built_epoch(),
            ],
        );
        let comb_bgl = &self.shaders.as_ref().unwrap().layouts.combine_gi_bgl;
        let _ = self
            .pool
            .ensure_bind_group_with("bg_rh_combine_gi", comb_g, |v| {
                let rc_res = rc_ext_buf.unwrap_or_else(|| v.buf("rh_rc_dummy"));
                let cs_res = cs_ext_buf.unwrap_or_else(|| v.buf("rh_rc_dummy"));
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_rh_combine_gi"),
                    layout: comb_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: v.buf("rh_u").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: v.buf("rh_trace_surf").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: v.buf("rh_bounce_hits").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: v.buf("rh_bounce_gi").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: v.buf("rh_nrc_out").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: rc_res.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: cs_res.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: v.buf("rh_pg_cells").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: v.buf("rh_denoiser_in").as_entire_binding(),
                        },
                    ],
                })
            });

        // ForeplayDenoiser ping-pong
        for (bg_dt, bg_du, pm, cm, ps, cs_k) in [
            (
                "bg_rh_den_temp_a",
                "bg_rh_den_unet_a",
                "rh_mem8_b",
                "rh_mem8_a",
                "rh_state_b",
                "rh_state_a",
            ),
            (
                "bg_rh_den_temp_b",
                "bg_rh_den_unet_b",
                "rh_mem8_a",
                "rh_mem8_b",
                "rh_state_a",
                "rh_state_b",
            ),
        ] {
            let dt_bgl = &self.shaders.as_ref().unwrap().layouts.denoiser_temp_bgl;
            let _ = self.pool.ensure_buffer_bind_group(
                device,
                bg_dt,
                dt_bgl,
                &[
                    "rh_den_u",
                    "rh_den_lut",
                    "rh_trace_surf",
                    "rh_denoiser_guide",
                    "rh_denoiser_in",
                    pm,
                    cm,
                    ps,
                    cs_k,
                    "rh_react_detail",
                ],
            );
            let du_bgl = &self.shaders.as_ref().unwrap().layouts.denoiser_unet_bgl;
            let _ = self.pool.ensure_buffer_bind_group(
                device,
                bg_du,
                du_bgl,
                &[
                    "rh_den_u",
                    "rh_den_lut",
                    "rh_den_qw",
                    "rh_trace_surf",
                    "rh_denoiser_guide",
                    "rh_denoiser_in",
                    cm,
                    "rh_denoised_fp16",
                ],
            );
        }

        // Copy of this frame's surfaces for next frame's M2 reuse (compute copy; see
        // WGSL_PIPE_COPY_VEC4). Used only when M2 runs.
        {
            let copy_bgl = &self.shaders.as_ref().unwrap().layouts.copy_vec4_bgl;
            let _ = self.pool.ensure_buffer_bind_group(
                device,
                "bg_rh_copy_prev_surf",
                copy_bgl,
                &["rh_trace_surf", "rh_prev_surf"],
            );
            let pack_bgl = &self.shaders.as_ref().unwrap().layouts.pack_prev_surf_bgl;
            let _ = self.pool.ensure_buffer_bind_group(
                device,
                "bg_rh_pack_prev_surf",
                pack_bgl,
                &["rh_u", "rh_trace_surf", "rh_prev_surf"],
            );
        }

        // Resolve Trace HDR
        let res_g = self.pool.generation_hash(
            &[
                "rh_u",
                "rh_trace_surf",
                "rh_denoiser_in",
                "rh_denoised_fp16",
                "rh_trace_hdr",
            ],
            &[],
            &[ext_tag],
        );
        let res_bgl = &self.shaders.as_ref().unwrap().layouts.resolve_hdr_bgl;
        let _ = self
            .pool
            .ensure_bind_group_with("bg_rh_resolve_hdr", res_g, |v| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_rh_resolve_hdr"),
                    layout: res_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: v.buf("rh_u").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: v.buf("rh_trace_surf").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: v.buf("rh_denoiser_in").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: v.buf("rh_denoised_fp16").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: full_hdr_stor_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: v.buf("rh_trace_hdr").as_entire_binding(),
                        },
                    ],
                })
            });
    }
}

/// Complete a `map_async` readback without deadlocking on poll failure or unmapping an unmapped
/// buffer (`wgpu 30` Idle-safe contract: `unmap()` runs ONLY when the callback delivered
/// `Ok(Ok(()))`).
fn complete_mapped_read<P, U, E, R, F>(
    label: &str,
    poll_result: Result<P, E>,
    rx: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    unmap: U,
    read_mapped: F,
) -> Result<R, RenderHardwareError>
where
    E: std::fmt::Display,
    U: FnOnce(),
    F: FnOnce() -> Result<R, RenderHardwareError>,
{
    match poll_result {
        Ok(_) => match rx.recv() {
            Ok(Ok(())) => {
                let res = read_mapped();
                unmap();
                res
            }
            Ok(Err(e)) => Err(RenderHardwareError::Execution(format!("{label} map: {e}"))),
            Err(e) => Err(RenderHardwareError::Execution(format!("{label} recv: {e}"))),
        },
        Err(poll_err) => {
            // Non-blocking drain: never deadlock if poll failed before firing the callback, and
            // unmap ONLY if the buffer actually transitioned into the Mapped state (`Ok(Ok(()))`).
            if matches!(rx.try_recv(), Ok(Ok(()))) {
                unmap();
            }
            Err(RenderHardwareError::Execution(format!(
                "{label} poll: {poll_err}"
            )))
        }
    }
}

/// Alignment-safe, panic-free `Pod` copy from a mapped byte slice.
fn copy_pod_slice_checked<T: bytemuck::Pod>(
    label: &str,
    bytes: &[u8],
) -> Result<Vec<T>, RenderHardwareError> {
    let elem_size = std::mem::size_of::<T>();
    if elem_size == 0 || bytes.is_empty() {
        return Ok(Vec::new());
    }
    if bytes.len() % elem_size != 0 {
        return Err(RenderHardwareError::Execution(format!(
            "{label} byte length {} is not a multiple of element size {elem_size}",
            bytes.len()
        )));
    }
    let count = bytes.len() / elem_size;
    let mut out = vec![T::zeroed(); count];
    bytemuck::cast_slice_mut(&mut out).copy_from_slice(bytes);
    Ok(out)
}

/// Map `buffer[0..bytes]` for reading, poll `device` with Idle-safe error handling, copy typed
/// `Pod` elements without assuming mapped-range alignment, and unmap only when mapped.
fn readback_mapped_pod_vec<T: bytemuck::Pod>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    bytes: u64,
    label: &str,
) -> Result<Vec<T>, RenderHardwareError> {
    if bytes == 0 {
        return Ok(Vec::new());
    }
    let slice = buffer.slice(0..bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let poll_res = device.poll(wgpu::PollType::wait_indefinitely());
    complete_mapped_read(
        label,
        poll_res,
        rx,
        || buffer.unmap(),
        || {
            let range = slice
                .get_mapped_range()
                .map_err(|e| RenderHardwareError::Execution(format!("{label} range: {e}")))?;
            copy_pod_slice_checked::<T>(label, &range)
        },
    )
}

#[cfg(test)]
fn readback_mapped_bytes(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    bytes: u64,
    label: &str,
) -> Result<Vec<u8>, RenderHardwareError> {
    readback_mapped_pod_vec::<u8>(device, buffer, bytes, label)
}

fn build_path_tris_from_indexed(
    vertices: &[crate::wgpu_backend::HardwareVertex3D],
    indices: &[u32],
    albedo: [f32; 4],
    emission: [f32; 3],
    roughness: f32,
    metallic: f32,
) -> Vec<GpuPathTriangle> {
    let mut out = Vec::with_capacity(indices.len() / 3);
    for tri in indices.chunks_exact(3) {
        let (Some(v0), Some(v1), Some(v2)) = (
            vertices.get(tri[0] as usize),
            vertices.get(tri[1] as usize),
            vertices.get(tri[2] as usize),
        ) else {
            continue;
        };
        let mul_c = [
            (v0.color[0] + v1.color[0] + v2.color[0]) / 3.0 * albedo[0],
            (v0.color[1] + v1.color[1] + v2.color[1]) / 3.0 * albedo[1],
            (v0.color[2] + v1.color[2] + v2.color[2]) / 3.0 * albedo[2],
            albedo[3],
        ];
        out.push(GpuPathTriangle {
            p0: [v0.position[0], v0.position[1], v0.position[2], 1.0],
            p1: [v1.position[0], v1.position[1], v1.position[2], 1.0],
            p2: [v2.position[0], v2.position[1], v2.position[2], 1.0],
            n0: [v0.normal[0], v0.normal[1], v0.normal[2], 0.0],
            n1: [v1.normal[0], v1.normal[1], v1.normal[2], 0.0],
            n2: [v2.normal[0], v2.normal[1], v2.normal[2], 0.0],
            albedo: mul_c,
            emissive: [emission[0], emission[1], emission[2], 0.0],
            material_params: [
                roughness.clamp(0.02, 1.0),
                metallic.clamp(0.0, 1.0),
                0.0,
                0.0,
            ],
        });
    }
    out
}

fn clustered_to_rays_light(l: &ClusteredLight3D) -> RaysHouseLight {
    let kind = match l.light_type {
        HardwareLightType::Point => 0.0,
        HardwareLightType::Directional => 1.0,
        HardwareLightType::Spot => 2.0,
    };
    let rad = [
        l.color[0] * l.energy,
        l.color[1] * l.energy,
        l.color[2] * l.energy,
    ];
    let luma = (0.2126 * rad[0] + 0.7152 * rad[1] + 0.0722 * rad[2]).max(0.0);
    let power = if l.light_type == HardwareLightType::Directional {
        luma * 100.0
    } else {
        luma * 4.0 * std::f32::consts::PI
    };
    RaysHouseLight {
        pos_radius: [
            l.position[0],
            l.position[1],
            l.position[2],
            l.range.max(0.1),
        ],
        color_power: [rad[0], rad[1], rad[2], power],
        dir_kind: [l.direction[0], l.direction[1], l.direction[2], kind],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unified_pipeline::UnifiedDrawExtras;
    use crate::wgpu_backend::HardwareDrawItem3D;

    #[test]
    fn incremental_contract_sync_separates_structure_vs_transform_and_preserves_light_remap() {
        let mut pipe = RayPipeline::new();
        let cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.0, 5.0), 55.0, 1.0);
        let floor = HardwareDrawItem3D::new_cube(2.0, Mat4::IDENTITY, [0.8; 4], 0.5, 0.0);
        let foliage = HardwareDrawItem3D::new_cube(
            0.5,
            Mat4::from_translation(Vec3::new(0.5, 1.0, 0.0)),
            [0.2, 0.8, 0.2, 1.0],
            0.7,
            0.0,
        );

        let mut input = UnifiedRenderFrameInput::new(32, 32, cam);
        input.draw_items = vec![floor.clone(), foliage.clone()];
        input.draw_item_extras = vec![
            UnifiedDrawExtras {
                stable_instance_id: Some(10),
                ..Default::default()
            },
            UnifiedDrawExtras {
                stable_instance_id: Some(20),
                instance_flags: INSTANCE_FLAG_LEANS,
                ..Default::default()
            },
        ];
        input.lights = vec![
            ClusteredLight3D::point([1.0, 3.0, 1.0], [1.0, 0.9, 0.8], 8.0, 12.0, false),
            ClusteredLight3D::point([-1.0, 3.0, 1.0], [0.4, 0.6, 1.0], 6.0, 12.0, false),
        ];

        let v0 = pipe.sync_scene_from_unified(&input);
        assert!(v0.structure_version.0 > 0);

        // Move foliage slightly -> TransformVersion bumps, StructureVersion MUST NOT bump!
        input.draw_items[1].model_matrix = Mat4::from_translation(Vec3::new(0.55, 1.0, 0.0));
        let v1 = pipe.sync_scene_from_unified(&input);
        assert_eq!(
            v1.structure_version, v0.structure_version,
            "Transform edit must not rebuild BLAS"
        );
        assert!(v1.transform_version > v0.transform_version);

        // Remove second light -> LightVersion bumps and LightRemap invalidates slot 1 cleanly
        input.lights.pop();
        let v2 = pipe.sync_scene_from_unified(&input);
        assert!(v2.light_version > v1.light_version);
        assert_eq!(pipe.contract().light_remap().translate_light_index[0], 0);
        assert_eq!(
            pipe.contract().light_remap().translate_light_index[1],
            INVALID_LIGHT_SLOT
        );
    }

    fn avg_hdr_box(hdr: &[f32], w: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> [f32; 3] {
        let mut sum = [0.0_f64; 3];
        let mut cnt = 0_u64;
        for y in y0..y1 {
            for x in x0..x1 {
                let i = ((y * w + x) as usize) * 4;
                sum[0] += f64::from(hdr[i]);
                sum[1] += f64::from(hdr[i + 1]);
                sum[2] += f64::from(hdr[i + 2]);
                cnt += 1;
            }
        }
        let d = (cnt.max(1)) as f64;
        [
            (sum[0] / d) as f32,
            (sum[1] / d) as f32,
            (sum[2] / d) as f32,
        ]
    }

    #[test]
    fn pipeline_m1_lit_vs_occluded_dual_backends_metal() {
        use crate::unified_pipeline::{
            UnifiedPipelineConfig, UnifiedRayConfig, UnifiedSceneRenderer,
        };
        let device = WgpuRenderDevice::new_or_fallback();
        if !device.is_hardware_accelerated() {
            return;
        }
        let has_rq = device.device().is_some_and(|d| {
            d.features()
                .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        });

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.2, 5.2), 55.0, 1.0);
        cam.look_at(Vec3::new(0.0, 0.0, 0.0), Vec3::Y);

        let floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                * Mat4::from_scale(Vec3::new(7.0, 0.2, 5.0)),
            [0.85, 0.85, 0.85, 1.0],
            0.7,
            0.0,
        );
        // Tall blocker casting full-Z shadow onto the right (+X) half of the floor
        let blocker = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.2, 0.7, 0.0))
                * Mat4::from_scale(Vec3::new(0.8, 2.2, 4.8)),
            [0.3, 0.3, 0.35, 1.0],
            0.6,
            0.0,
        );

        for backend in [RayBackendKind::ComputeCwbvh8, RayBackendKind::WgpuRayQuery] {
            if backend == RayBackendKind::WgpuRayQuery && !has_rq {
                continue;
            }
            let mut renderer = UnifiedSceneRenderer::new(Some(&device));
            let mut input = UnifiedRenderFrameInput::new(64, 64, cam);
            input.draw_items = vec![floor.clone(), blocker.clone()];
            // Directional light shining from -X/+Y toward +X/-Y so left floor (-X) is lit and right floor (+X) is occluded
            input.lights = vec![ClusteredLight3D::directional(
                Vec3::new(0.7, -0.75, 0.0).normalize().to_array(),
                [1.0, 0.96, 0.9],
                5.0,
                false,
            )];
            let mut cfg = UnifiedPipelineConfig::default();
            cfg.enable_occlusion_culling = false;
            cfg.enable_decals = false;
            cfg.enable_ssgi = false;
            cfg.enable_ssr = false;
            cfg.enable_sss = false;
            cfg.enable_volumetric_fog = false;
            cfg.enable_taa = false;
            cfg.scene.gi.ambient_energy = 0.02;
            cfg.rays = UnifiedRayConfig {
                enable_rt_shadows: true,
                backend,
                ..Default::default()
            };
            input.config = cfg;

            let out = renderer
                .capture_frame_with_blocking_readback(Some(&device), &input)
                .expect("M1 live render");
            assert_eq!(out.rt_backend_used, Some(backend));
            assert!(out.rt_shadow_pass_ms > 0.0);

            let lit = avg_hdr_box(&out.hdr_rgba32f, 64, 10, 38, 22, 46);
            let shad = avg_hdr_box(&out.hdr_rgba32f, 64, 42, 38, 52, 46);
            assert!(
                lit[0] > shad[0] * 2.5 && lit[0] > 0.5,
                "Backend {backend:?}: M1 lit floor ({lit:?}) must significantly exceed RT-occluded floor ({shad:?})"
            );
        }
    }

    #[test]
    fn pipeline_m2_light_switch_moving_blocker_and_foliage_stability_metal() {
        use crate::unified_pipeline::{
            UnifiedPipelineConfig, UnifiedRayConfig, UnifiedSceneRenderer,
        };
        let device = WgpuRenderDevice::new_or_fallback();
        if !device.is_hardware_accelerated() {
            return;
        }
        let mut renderer = UnifiedSceneRenderer::new(Some(&device));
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
        let foliage = HardwareDrawItem3D::new_cube(
            0.6,
            Mat4::from_translation(Vec3::new(-1.6, 0.0, 0.5)),
            [0.3, 0.85, 0.3, 1.0],
            0.6,
            0.0,
        );
        let mut blocker = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(-4.0, 0.6, 0.0))
                * Mat4::from_scale(Vec3::new(0.9, 2.2, 2.0)),
            [0.25, 0.25, 0.3, 1.0],
            0.6,
            0.0,
        );

        let mut cfg = UnifiedPipelineConfig::default();
        cfg.enable_occlusion_culling = false;
        cfg.enable_decals = false;
        cfg.enable_ssgi = false;
        cfg.enable_ssr = false;
        cfg.enable_sss = false;
        cfg.enable_volumetric_fog = false;
        cfg.enable_taa = false;
        cfg.scene.gi.ambient_energy = 0.02;
        cfg.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            enable_restir_di: true,
            enable_foreplay_denoiser: true,
            backend: RayBackendKind::ComputeCwbvh8,
            ..Default::default()
        };

        let mut input = UnifiedRenderFrameInput::new(64, 64, cam);
        input.draw_items = vec![floor.clone(), foliage.clone(), blocker.clone()];
        input.draw_item_extras = vec![
            UnifiedDrawExtras {
                stable_instance_id: Some(1),
                ..Default::default()
            },
            UnifiedDrawExtras {
                stable_instance_id: Some(2),
                instance_flags: INSTANCE_FLAG_LEANS,
                ..Default::default()
            },
            UnifiedDrawExtras {
                stable_instance_id: Some(3),
                ..Default::default()
            },
        ];
        // Frame 0..=1: Warm red-orange light A
        input.lights = vec![ClusteredLight3D::directional(
            [0.0, -1.0, 0.0],
            [1.0, 0.25, 0.15],
            5.0,
            false,
        )];
        input.config = cfg.clone();

        for f in 0..=1 {
            input.config.frame_index = f;
            let _ = renderer
                .capture_frame_with_blocking_readback(Some(&device), &input)
                .expect("M2 phase A");
        }
        let out_a = renderer
            .capture_frame_with_blocking_readback(Some(&device), &input)
            .expect("M2 phase A steady");
        let center_a = avg_hdr_box(&out_a.hdr_rgba32f, 64, 28, 36, 36, 44);
        assert!(
            center_a[0] > center_a[2] * 2.0,
            "Warm red light A must make center floor red-dominant: {center_a:?}"
        );

        // Frame 2..=5: Dynamic light switch (replace red light with cool blue light + foliage sways slightly)
        input.lights = vec![ClusteredLight3D::directional(
            [0.0, -1.0, 0.0],
            [0.15, 0.35, 1.0],
            5.0,
            false,
        )];
        input.draw_items[1].model_matrix = Mat4::from_translation(Vec3::new(-1.55, 0.0, 0.5));
        let mut out_b = out_a;
        for f in 2..=5u32 {
            input.config.frame_index = f;
            out_b = renderer
                .capture_frame_with_blocking_readback(Some(&device), &input)
                .expect("M2 phase B");
        }
        let center_b = avg_hdr_box(&out_b.hdr_rgba32f, 64, 28, 36, 36, 44);
        assert!(
            center_b[2] > center_b[0] * 1.5,
            "Switched blue light B must shift center floor to blue-dominant: {center_b:?}"
        );

        // Frame 6..=7: Moving blocker slides overhead above center floor -> fast_frames drops immediately ~0.5x on frame 6 and <0.35x on frame 7
        blocker.model_matrix = Mat4::from_translation(Vec3::new(0.0, 1.2, 0.0))
            * Mat4::from_scale(Vec3::new(2.0, 0.4, 4.8));
        input.draw_items[2] = blocker;
        input.draw_item_extras[2].prev_model_matrix = Some(
            Mat4::from_translation(Vec3::new(-4.0, 0.6, 0.0))
                * Mat4::from_scale(Vec3::new(0.9, 2.2, 2.0)),
        );
        input.config.frame_index = 6;
        let out_c = renderer
            .capture_frame_with_blocking_readback(Some(&device), &input)
            .expect("M2 phase C1 blocked");
        let center_c = avg_hdr_box(&out_c.hdr_rgba32f, 64, 28, 38, 36, 46);
        assert!(
            center_c[2] < center_b[2] * 0.58,
            "Moving overhead blocker frame 1 must trigger fast shadow drop (~0.5x): unblocked={center_b:?}, blocked={center_c:?}"
        );
        input.config.frame_index = 7;
        let out_d = renderer
            .capture_frame_with_blocking_readback(Some(&device), &input)
            .expect("M2 phase C2 blocked");
        let center_d = avg_hdr_box(&out_d.hdr_rgba32f, 64, 28, 38, 36, 46);
        assert!(
            center_d[2] < center_b[2] * 0.35,
            "Moving overhead blocker frame 2 must converge deep into shadow (<0.35x): unblocked={center_b:?}, blocked2={center_d:?}"
        );
    }

    #[test]
    fn pipeline_m3_bounce_color_bleed_denoiser_nrc_sr_and_zero_steady_alloc_metal() {
        use crate::unified_pipeline::{
            UnifiedPipelineConfig, UnifiedRayConfig, UnifiedSceneRenderer,
        };
        let device = WgpuRenderDevice::new_or_fallback();
        if !device.is_hardware_accelerated() {
            return;
        }

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.9, 3.6), 55.0, 1.0);
        cam.look_at(Vec3::new(-0.2, -0.1, 0.0), Vec3::Y);

        // Left wall: vibrant red lit on its upper half; Floor: white; Right low wall: blocks direct light onto white floor
        let red_wall = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(-1.2, 0.5, 0.0))
                * Mat4::from_scale(Vec3::new(0.2, 2.4, 5.0)),
            [0.98, 0.02, 0.02, 1.0],
            0.85,
            0.0,
        );
        let white_receiver = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.3, 0.0))
                * Mat4::from_scale(Vec3::new(2.6, 0.2, 5.0)),
            [0.92, 0.92, 0.92, 1.0],
            0.85,
            0.0,
        );
        // Right shadow-caster blocking direct light onto white_receiver while upper red_wall stays directly lit
        let right_blocker = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(1.2, 0.25, 0.0))
                * Mat4::from_scale(Vec3::new(0.2, 1.0, 5.0)),
            [0.25, 0.25, 0.25, 1.0],
            0.8,
            0.0,
        );

        let mut base_cfg = UnifiedPipelineConfig::default();
        base_cfg.enable_occlusion_culling = false;
        base_cfg.enable_decals = false;
        base_cfg.enable_ssgi = false;
        base_cfg.enable_ssr = false;
        base_cfg.enable_sss = false;
        base_cfg.enable_volumetric_fog = false;
        base_cfg.enable_taa = false;
        base_cfg.scene.gi.ambient_energy = 0.01;

        let mut input = UnifiedRenderFrameInput::new(64, 64, cam);
        input.draw_items = vec![red_wall, white_receiver, right_blocker];
        // Angled light illuminating the upper red_wall while white_receiver lies in right_blocker's umbra
        input.lights = vec![ClusteredLight3D::directional(
            Vec3::new(-0.85, -0.52, 0.0).normalize().to_array(),
            [1.0, 0.98, 0.95],
            9.0,
            false,
        )];

        // Baseline M1-only (no bounce) vs Full M3 (RT GI + PG + Haar-NRC + ForeplayDenoiser + ForeplaySR 0.5x)
        input.config = base_cfg.clone();
        input.config.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            backend: RayBackendKind::ComputeCwbvh8,
            ..Default::default()
        };
        let mut r_m1 = UnifiedSceneRenderer::new(Some(&device));
        let out_m1 = r_m1
            .capture_frame_with_blocking_readback(Some(&device), &input)
            .expect("M1 baseline");

        input.config.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            enable_restir_di: true,
            enable_rt_gi_bounce: true,
            enable_restir_pg: true,
            enable_haar_nrc: true,
            enable_foreplay_denoiser: true,
            enable_foreplay_sr: true,
            trace_resolution_scale: 0.5,
            backend: RayBackendKind::ComputeCwbvh8,
            ..Default::default()
        };
        let mut r_m3 = UnifiedSceneRenderer::new(Some(&device));
        for f in 0..=2u32 {
            input.config.frame_index = f;
            let _ = r_m3
                .capture_frame_with_blocking_readback(Some(&device), &input)
                .expect("M3 warmup");
        }
        input.config.frame_index = 3;
        let out_m3 = r_m3
            .capture_frame_with_blocking_readback(Some(&device), &input)
            .expect("M3 full");

        let m1_px = avg_hdr_box(&out_m1.hdr_rgba32f, 64, 20, 36, 34, 44);
        let m3_px = avg_hdr_box(&out_m3.hdr_rgba32f, 64, 20, 36, 34, 44);
        assert!(
            m3_px[0] > m1_px[0] + 0.03 && m3_px[0] > m3_px[2] * 1.25,
            "M3 1-bounce red wall color bleed must warm the shaded white floor: m1={m1_px:?}, m3={m3_px:?}"
        );
        assert!(out_m3.rt_gi_pass_ms > 0.0 && out_m3.denoiser_ms > 0.0 && out_m3.rt_vram_bytes > 0);

        // Switch to live zero-copy GPU-only path and assert 0 steady-state GPU allocations
        for f in 4..=5u32 {
            input.config.frame_index = f;
            let zc = r_m3
                .render_frame_zero_copy(Some(&device), &input, None)
                .expect("M3 zero-copy prime");
            assert!(
                zc.hdr_rgba32f.is_empty() && zc.rgba8.is_empty(),
                "zero-copy must emit no CPU readbacks"
            );
        }
        let m_before = r_m3.gpu_alloc_metrics();
        for f in 6..=9u32 {
            input.config.frame_index = f;
            let zc = r_m3
                .render_frame_zero_copy(Some(&device), &input, None)
                .expect("M3 zero-copy steady");
            assert!(zc.hdr_rgba32f.is_empty() && zc.rgba8.is_empty());
        }
        let delta = r_m3.gpu_alloc_metrics().delta_since(m_before);
        assert_eq!(
            (
                delta.textures_created,
                delta.buffers_created,
                delta.bind_groups_created,
                delta.buffer_bytes_allocated,
            ),
            (0, 0, 0, 0),
            "Full Rays House M3 steady-state frames must allocate 0 GPU resources: {delta:?}"
        );
    }

    #[test]
    fn pipeline_backend_switch_cwbvh8_to_ray_query_and_back_same_renderer_metal() {
        use crate::unified_pipeline::{
            UnifiedPipelineConfig, UnifiedRayConfig, UnifiedSceneRenderer,
        };
        let device = WgpuRenderDevice::new_or_fallback();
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
        let mut cfg = UnifiedPipelineConfig::default();
        cfg.enable_occlusion_culling = false;
        cfg.enable_decals = false;
        cfg.enable_ssgi = false;
        cfg.enable_ssr = false;
        cfg.enable_sss = false;
        cfg.enable_volumetric_fog = false;
        cfg.enable_taa = false;
        cfg.scene.gi.ambient_energy = 0.02;
        input.config = cfg;

        let mut renderer = UnifiedSceneRenderer::new(Some(&device));
        let sequence: Vec<RayBackendKind> = if has_rq {
            vec![
                RayBackendKind::ComputeCwbvh8,
                RayBackendKind::WgpuRayQuery,
                RayBackendKind::ComputeCwbvh8,
                RayBackendKind::WgpuRayQuery,
            ]
        } else {
            vec![RayBackendKind::ComputeCwbvh8, RayBackendKind::ComputeCwbvh8]
        };

        let mut vram_m1 = 0_u64;
        for (step, backend) in sequence.iter().copied().enumerate() {
            // Also move the blocker slightly while on step 2 (ComputeCwbvh8) so step 3 (WgpuRayQuery) verifies TLAS re-sync
            if step == 2 {
                input.draw_items[1].model_matrix =
                    Mat4::from_translation(Vec3::new(0.25, 0.7, 0.0))
                        * Mat4::from_scale(Vec3::new(0.8, 2.2, 4.8));
            }
            input.config.frame_index = step as u32;
            input.config.rays = UnifiedRayConfig {
                enable_rt_shadows: true,
                backend,
                ..Default::default()
            };
            let out = renderer
                .capture_frame_with_blocking_readback(Some(&device), &input)
                .expect("backend switch render");
            assert_eq!(out.rt_backend_used, Some(backend));
            vram_m1 = out.rt_vram_bytes;
            let lit = avg_hdr_box(&out.hdr_rgba32f, 64, 10, 38, 22, 46);
            let shad = avg_hdr_box(&out.hdr_rgba32f, 64, 42, 38, 52, 46);
            assert!(
                lit[0] > shad[0] * 2.5 && lit[0] > 0.5,
                "Step {step} ({backend:?}) lit={lit:?} must exceed occluded={shad:?}"
            );
        }

        // Verify feature-gated live VRAM grows when full M2+M3+Denoiser stack is enabled vs M1-only
        input.config.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            enable_restir_di: true,
            enable_rt_gi_bounce: true,
            enable_foreplay_denoiser: true,
            enable_haar_nrc: true,
            enable_restir_pg: true,
            trace_resolution_scale: 1.0,
            backend: RayBackendKind::ComputeCwbvh8,
            ..Default::default()
        };
        let out_full = renderer
            .capture_frame_with_blocking_readback(Some(&device), &input)
            .expect("full stack render");
        assert!(
            out_full.rt_vram_bytes > vram_m1 * 2,
            "Feature-gated M1-only VRAM ({vram_m1}) must be well below full M1+M2+M3+Denoiser stack ({})",
            out_full.rt_vram_bytes
        );
    }

    fn build_raycast_surfaces_for_items(
        cam: &PerspectiveCamera3D,
        w: u32,
        h: u32,
        items: &[HardwareDrawItem3D],
    ) -> Vec<RaysHouseSurface> {
        let view_inv = cam.view_matrix().inverse();
        let right = view_inv.x_axis.truncate().normalize_or_zero();
        let up = view_inv.y_axis.truncate().normalize_or_zero();
        let fwd = (-view_inv.z_axis.truncate()).normalize_or_zero();
        let tan_half = (cam.fov_y_radians * 0.5).tan();
        let aspect = (w as f32) / (h.max(1) as f32);

        let mut world_tris: Vec<([Vec3; 3], Vec3, [f32; 3], f32, f32, u32)> = Vec::new();
        for (inst_id, item) in items.iter().enumerate() {
            let mm = item.model_matrix;
            for tri in item.indices.chunks_exact(3) {
                let v0 = &item.vertices[tri[0] as usize];
                let v1 = &item.vertices[tri[1] as usize];
                let v2 = &item.vertices[tri[2] as usize];
                let p0 = mm.transform_point3(Vec3::from_array(v0.position));
                let p1 = mm.transform_point3(Vec3::from_array(v1.position));
                let p2 = mm.transform_point3(Vec3::from_array(v2.position));
                let gn = (p1 - p0).cross(p2 - p0).normalize_or_zero();
                world_tris.push((
                    [p0, p1, p2],
                    gn,
                    [
                        item.albedo_color[0],
                        item.albedo_color[1],
                        item.albedo_color[2],
                    ],
                    item.roughness,
                    item.metallic,
                    inst_id as u32,
                ));
            }
        }

        let mut out = vec![
            RaysHouseSurface {
                pos_depth: [0.0, 0.0, 0.0, -1.0],
                normal_roughness: [0.0, 1.0, 0.0, 0.5],
                albedo_metallic: [0.0, 0.0, 0.0, 0.0],
                motion_flags_id: [0.0; 4],
            };
            (w as usize) * (h as usize)
        ];

        for py in 0..h {
            let ndc_y = 1.0 - 2.0 * ((py as f32 + 0.5) / (h as f32));
            for px in 0..w {
                let ndc_x = 2.0 * ((px as f32 + 0.5) / (w as f32)) - 1.0;
                let rd = (fwd + right * (ndc_x * aspect * tan_half) + up * (ndc_y * tan_half))
                    .normalize();
                let mut best_t = f32::INFINITY;
                let mut best_hit: Option<(Vec3, Vec3, [f32; 3], f32, f32, u32)> = None;
                for (pts, gn, alb, rgh, met, iid) in &world_tris {
                    let e1 = pts[1] - pts[0];
                    let e2 = pts[2] - pts[0];
                    let h_vec = rd.cross(e2);
                    let a = e1.dot(h_vec);
                    if a.abs() < 1e-7 {
                        continue;
                    }
                    let f = 1.0 / a;
                    let s = cam.position - pts[0];
                    let u = f * s.dot(h_vec);
                    if !(0.0..=1.0).contains(&u) {
                        continue;
                    }
                    let q = s.cross(e1);
                    let v = f * rd.dot(q);
                    if v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let t = f * e2.dot(q);
                    if t > 1e-4 && t < best_t {
                        best_t = t;
                        let mut n = *gn;
                        if n.dot(-rd) < 0.0 {
                            n = -n;
                        }
                        best_hit = Some((cam.position + rd * t, n, *alb, *rgh, *met, *iid));
                    }
                }
                if let Some((hp, hn, alb, rgh, met, iid)) = best_hit {
                    let depth = (hp - cam.position).dot(fwd).max(0.01);
                    out[(py * w + px) as usize] = RaysHouseSurface {
                        pos_depth: [hp.x, hp.y, hp.z, depth],
                        normal_roughness: [hn.x, hn.y, hn.z, rgh],
                        albedo_metallic: [alb[0], alb[1], alb[2], met],
                        motion_flags_id: [0.0, 0.0, 0.0, iid as f32],
                    };
                }
            }
        }
        out
    }

    fn execute_causal_pipeline_and_readback(
        dev_wrap: &WgpuRenderDevice,
        pipe: &mut RayPipeline,
        input: &UnifiedRenderFrameInput,
        frames: u32,
    ) -> (
        Vec<f32>,
        Vec<crate::rays_house::causal_matsynth::CausalSurfaceEvalAux>,
        GpuAllocMetrics,
    ) {
        use wgpu::util::DeviceExt;
        let device = dev_wrap.device().expect("device");
        let queue = dev_wrap.queue().expect("queue");
        let w = input.width;
        let h = input.height;
        let n_px = (w as usize) * (h as usize);

        let surfaces = build_raycast_surfaces_for_items(&input.camera, w, h, &input.draw_items);
        let full_surface_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cm_test_surf"),
            contents: bytemuck::cast_slice(&surfaces),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let decal_zeros = vec![0u8; n_px * 64];
        let full_decal_surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cm_test_decal"),
            contents: &decal_zeros,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hdr_bytes = (n_px * 16) as u64;
        let full_hdr_stor_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cm_test_hdr"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let final_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cm_test_final_tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let final_view = final_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // 2 warmup frames, then track steady-state allocations over remaining frames
        let mut steady_start = None;
        for f in 0..frames {
            if f == 2 {
                steady_start = Some(pipe.metrics());
            }
            let _ = pipe
                .execute_pre_tonemap(
                    dev_wrap,
                    device,
                    queue,
                    input,
                    &input.camera,
                    [0.0, 0.0],
                    &full_surface_buf,
                    &full_decal_surf_buf,
                    &full_hdr_stor_buf,
                    &final_view,
                    0xCAFE_BABE,
                    0xDEAD_BEEF,
                )
                .expect("execute_pre_tonemap causal");
        }
        let alloc_delta = steady_start
            .map(|s| pipe.metrics().delta_since(s))
            .unwrap_or_default();

        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cm_test_hdr_rb"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cm_test_hdr_rb_enc"),
        });
        enc.copy_buffer_to_buffer(&full_hdr_stor_buf, 0, &rb, 0, hdr_bytes);
        queue.submit(Some(enc.finish()));
        let hdr: Vec<f32> = readback_mapped_pod_vec(device, &rb, hdr_bytes, "cm_test_hdr_rb")
            .expect("cm_test_hdr_rb readback");

        let aux = pipe
            .readback_causal_aux(device, queue, w, h)
            .expect("readback_causal_aux");
        (hdr, aux, alloc_delta)
    }

    #[test]
    fn causal_matsynth_fissure_hydroporosity_pools_clearcoat_in_cracks_only_metal() {
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use foreplay_core::causal_field::{ResponseCardId, WorldFieldCellUnpacked};

        let dev = WgpuRenderDevice::new_or_fallback();
        if !dev.is_hardware_accelerated() {
            return;
        }
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.35, 0.75), 50.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.1, 0.0))
                * Mat4::from_scale(Vec3::new(1.2, 0.2, 1.2)),
            [0.7, 0.7, 0.7, 1.0],
            0.7,
            0.0,
        );
        let mut input = UnifiedRenderFrameInput::new(64, 64, cam);
        input.draw_items = vec![floor];
        // Specular reflection light from behind tile toward camera
        input.lights = vec![ClusteredLight3D::directional(
            Vec3::new(0.0, -0.82, 0.57).normalize().to_array(),
            [1.0, 0.98, 0.95],
            5.5,
            false,
        )];
        let mut cfg = UnifiedPipelineConfig::default();
        cfg.scene.gi.ambient_energy = 0.06;
        cfg.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            ..Default::default()
        };
        input.config = cfg;

        let card_id = ResponseCardId::WetBasalt.as_u16();
        let tile = MatsynthCausalTile::procedural_stone_fissures(Vec3::ZERO, 1.0, 0, card_id, 0)
            .with_world_center(Vec3::ZERO);

        // Wet state: water pools strictly inside low-height fissures
        let wet_cell = WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            temperature_c: 16.0,
            moisture: 0.88,
            liquid_fraction: 0.45,
            water_depth_m: 0.015,
            response_palette_id: card_id,
            ..Default::default()
        });
        let mut wet_scene = CausalMatsynthScene::new(
            vec![tile],
            vec![wet_cell],
            vec![ClusterProjectionDelta::identity()],
        );
        wet_scene.enable_radiative_feedback = false;
        let mut pipe_wet = RayPipeline::new();
        pipe_wet.set_causal_matsynth_scene(wet_scene);
        let (_hdr_wet, aux_wet, _) =
            execute_causal_pipeline_and_readback(&dev, &mut pipe_wet, &input, 1);

        // Dry baseline
        let dry_cell = WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            temperature_c: 24.0,
            moisture: 0.0,
            liquid_fraction: 0.0,
            water_depth_m: 0.0,
            response_palette_id: card_id,
            ..Default::default()
        });
        let mut dry_scene = CausalMatsynthScene::new(
            vec![tile],
            vec![dry_cell],
            vec![ClusterProjectionDelta::identity()],
        );
        dry_scene.enable_radiative_feedback = false;
        let mut pipe_dry = RayPipeline::new();
        pipe_dry.set_causal_matsynth_scene(dry_scene);
        let (_hdr_dry, aux_dry, _) =
            execute_causal_pipeline_and_readback(&dev, &mut pipe_dry, &input, 1);

        // Center pixel (32, 32) lands in the fissure (u~0.5, v~0.5); corner pixel (22, 22) lands on raised stone crest
        let crack_wet = aux_wet[32 * 64 + 32];
        let crest_wet = aux_wet[22 * 64 + 22];
        let crack_dry = aux_dry[32 * 64 + 32];
        assert!(crack_wet.cheb_shadow_irid[3] > 0.5 && crest_wet.cheb_shadow_irid[3] > 0.5);
        assert!(
            crack_wet.clearcoat_sheen[0] > 0.85 && crack_wet.clearcoat_sheen[1] < 0.05,
            "Wet fissure must saturate clearcoat_strength->1.0 & roughness->0.02: {:?}",
            crack_wet.clearcoat_sheen
        );
        assert!(
            crest_wet.clearcoat_sheen[0] < 0.15,
            "Raised stone crest must remain dry & porous: {:?}",
            crest_wet.clearcoat_sheen
        );
        assert!(
            crack_wet.diffuse_ao[0] < crack_dry.diffuse_ao[0] * 0.72,
            "Porosity darkening must darken wet fissure ({:?}) vs dry ({:?})",
            crack_wet.diffuse_ao,
            crack_dry.diffuse_ao
        );
    }

    #[test]
    fn causal_matsynth_combustion_chars_cracks_and_injects_light_tree_point_light_metal() {
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use foreplay_core::causal_field::{ResponseCardId, WorldFieldCellUnpacked};

        let dev = WgpuRenderDevice::new_or_fallback();
        if !dev.is_hardware_accelerated() {
            return;
        }
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.3, 2.2), 55.0, 1.0);
        cam.look_at(Vec3::new(0.0, 0.25, 0.0), Vec3::Y);

        // Floor carrying the burning bark tile + unlit neutral white back wall
        let floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.1, 0.0))
                * Mat4::from_scale(Vec3::new(2.2, 0.2, 2.2)),
            [0.5, 0.4, 0.3, 1.0],
            0.8,
            0.0,
        );
        let white_wall = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, 0.65, -0.75))
                * Mat4::from_scale(Vec3::new(2.2, 1.5, 0.15)),
            [0.92, 0.92, 0.92, 1.0],
            0.85,
            0.0,
        );

        let mut input = UnifiedRenderFrameInput::new(64, 64, cam);
        input.draw_items = vec![floor, white_wall];
        // NO scene lights! Only the combustion point light injected into LightTree!
        input.lights = Vec::new();
        let mut cfg = UnifiedPipelineConfig::default();
        cfg.scene.gi.ambient_energy = 0.005;
        cfg.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            enable_restir_di: true,
            ..Default::default()
        };
        input.config = cfg;

        let card_id = ResponseCardId::DryTimber.as_u16();
        let tile = MatsynthCausalTile::procedural_wood_bark(Vec3::ZERO, 1.2, 0, card_id, 0)
            .with_world_center(Vec3::new(0.0, 0.0, 0.0));
        let burning_cell = WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            temperature_c: 820.0,
            moisture: 0.02,
            fuel: 0.90,
            carbonization: 0.45,
            response_palette_id: card_id,
            ..Default::default()
        });
        let mut scene = CausalMatsynthScene::new(
            vec![tile],
            vec![burning_cell],
            vec![ClusterProjectionDelta::identity()],
        );
        scene.enable_radiative_feedback = false;

        let mut pipe = RayPipeline::new();
        pipe.set_causal_matsynth_scene(scene);
        let (hdr_burn, aux_burn, _) =
            execute_causal_pipeline_and_readback(&dev, &mut pipe, &input, 3);
        assert_eq!(pipe.last_combustion_light_count(), 1);

        // White wall at upper-center (y in 18..28, x in 24..40) must be warmly lit by the injected LightTree point light
        let wall_lit = avg_hdr_box(&hdr_burn, 64, 24, 18, 40, 28);
        assert!(
            wall_lit[0] > 0.25 && wall_lit[0] > wall_lit[2] * 2.2,
            "Injected combustion LightTree point light must warmly illuminate unlit white wall: {wall_lit:?}"
        );

        // Burning bark tile itself must emit blackbody crack glow & char diffuse albedo
        let bark_px = aux_burn[44 * 64 + 32];
        assert!(bark_px.cheb_shadow_irid[3] > 0.5);
        assert!(
            bark_px.emissive_aniso_r[0] > 0.5
                && bark_px.emissive_aniso_r[0] > bark_px.emissive_aniso_r[2] * 2.0,
            "Burning bark tile must emit orange-red blackbody glow: {:?}",
            bark_px.emissive_aniso_r
        );
    }

    #[test]
    fn causal_matsynth_holoprism_halley_self_shadowing_valleys_vs_crests_metal() {
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use foreplay_core::causal_field::ResponseCardId;

        let dev = WgpuRenderDevice::new_or_fallback();
        if !dev.is_hardware_accelerated() {
            return;
        }
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.5, 0.35), 48.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.1, 0.0))
                * Mat4::from_scale(Vec3::new(1.2, 0.2, 1.2)),
            [0.8, 0.8, 0.8, 1.0],
            0.55,
            0.0,
        );
        let tile = MatsynthCausalTile::procedural_holoprism_ridges(
            Vec3::ZERO,
            1.0,
            0,
            ResponseCardId::Granite.as_u16(),
            0,
            0.075,
        )
        .with_world_center(Vec3::ZERO);

        let mut cfg = UnifiedPipelineConfig::default();
        cfg.scene.gi.ambient_energy = 0.02;
        cfg.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            ..Default::default()
        };

        // 1) Grazing light -> ridge crests catch light while valley (u=0.5) self-shadows via HoloPrism Halley
        let mut input_grazing = UnifiedRenderFrameInput::new(64, 64, cam);
        input_grazing.draw_items = vec![floor.clone()];
        input_grazing.lights = vec![ClusteredLight3D::directional(
            Vec3::new(-0.97, -0.22, 0.0).normalize().to_array(),
            [1.0, 0.98, 0.95],
            5.0,
            false,
        )];
        input_grazing.config = cfg.clone();

        let mut scene_g = CausalMatsynthScene::new(
            vec![tile],
            vec![WorldFieldCell32::with_card(ResponseCardId::Granite, 18.0)],
            vec![ClusterProjectionDelta::identity()],
        );
        scene_g.enable_radiative_feedback = false;
        let mut pipe_g = RayPipeline::new();
        pipe_g.set_causal_matsynth_scene(scene_g);
        let (_hdr_g, aux_g, _) =
            execute_causal_pipeline_and_readback(&dev, &mut pipe_g, &input_grazing, 1);

        // 2) Overhead light -> valley unoccluded
        let mut input_top = input_grazing.clone();
        input_top.lights = vec![ClusteredLight3D::directional(
            [0.0, -1.0, 0.0],
            [1.0, 0.98, 0.95],
            5.0,
            false,
        )];
        let mut scene_t = CausalMatsynthScene::new(
            vec![tile],
            vec![WorldFieldCell32::with_card(ResponseCardId::Granite, 18.0)],
            vec![ClusterProjectionDelta::identity()],
        );
        scene_t.enable_radiative_feedback = false;
        let mut pipe_t = RayPipeline::new();
        pipe_t.set_causal_matsynth_scene(scene_t);
        let (_hdr_t, aux_t, _) =
            execute_causal_pipeline_and_readback(&dev, &mut pipe_t, &input_top, 1);

        // Valley near center (u~0.5 => x=32, y=36) vs left ridge crest (u~0.02 => x=9, y=36)
        let valley_grazing = aux_g[36 * 64 + 32].cheb_shadow_irid[1];
        let crest_grazing = aux_g[36 * 64 + 9].cheb_shadow_irid[1];
        let valley_top = aux_t[36 * 64 + 32].cheb_shadow_irid[1];
        assert!(
            valley_top > 0.85 && crest_grazing > 0.85 && valley_grazing < crest_grazing * 0.25,
            "HoloPrism Halley self-shadowing must darken valley under grazing sun: valley_top={valley_top}, crest_grazing={crest_grazing}, valley_grazing={valley_grazing}"
        );
    }

    #[test]
    fn causal_matsynth_gaussian_live_preview_depth_and_shading_metal() {
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use foreplay_core::causal_field::ResponseCardId;

        let dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (dev.device(), dev.queue()) else {
            eprintln!("Gaussian live preview skipped: {}", dev.adapter_summary());
            return;
        };
        if device.limits().max_storage_buffers_per_shader_stage < 8 {
            eprintln!("Gaussian live preview requires eight compute storage bindings");
            return;
        }
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.5, 0.35), 43.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.1, 0.0))
                * Mat4::from_scale(Vec3::new(1.4, 0.2, 1.4)),
            [0.8, 0.8, 0.8, 1.0],
            0.55,
            0.0,
        );
        let tile = MatsynthCausalTile::procedural_holoprism_ridges(
            Vec3::ZERO,
            1.0,
            0,
            ResponseCardId::Granite.as_u16(),
            0,
            0.025,
        )
        .with_world_center(Vec3::ZERO);
        let fitted = tile.fit_gaussian_relief(20).unwrap();
        let mut cfg = UnifiedPipelineConfig::default();
        cfg.scene.gi.ambient_energy = 0.04;
        cfg.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            ..Default::default()
        };
        let mut input = UnifiedRenderFrameInput::new(64, 64, cam);
        input.draw_items = vec![floor];
        input.lights = vec![ClusteredLight3D::directional(
            Vec3::new(-0.72, -0.55, 0.1).normalize().to_array(),
            [1.0, 0.98, 0.95],
            3.0,
            false,
        )];
        input.config = cfg;
        let mut scene = CausalMatsynthScene::new(
            vec![tile],
            vec![WorldFieldCell32::with_card(ResponseCardId::Granite, 18.0)],
            vec![ClusterProjectionDelta::identity()],
        );
        scene.enable_radiative_feedback = false;

        let mut baseline = RayPipeline::new();
        baseline.set_causal_matsynth_scene(scene.clone());
        let (hdr_baseline, _, _) =
            execute_causal_pipeline_and_readback(&dev, &mut baseline, &input, 1);
        assert!(
            baseline
                .readback_causal_gaussian_depths(device, queue)
                .unwrap()
                .is_empty()
        );

        let mut preview = RayPipeline::new();
        assert!(preview.set_causal_matsynth_gaussian_scene(scene, 0, 20));
        let (hdr, _, _) = execute_causal_pipeline_and_readback(&dev, &mut preview, &input, 1);
        let depth = preview
            .readback_causal_gaussian_depths(device, queue)
            .unwrap();
        assert_eq!(depth.len(), 64 * 64);
        if std::env::var_os("FOREPLAY_GAUSSIAN_PREVIEW_CAPTURE").is_some() {
            for (i, [coarse, corrected, _, hit]) in depth.iter().copied().enumerate() {
                let pixel = 4 * i;
                println!(
                    "gaussian_preview,{i},{},{},{},{},{},{},{},{}",
                    hdr_baseline[pixel],
                    hdr_baseline[pixel + 1],
                    hdr_baseline[pixel + 2],
                    hdr[pixel],
                    hdr[pixel + 1],
                    hdr[pixel + 2],
                    corrected - coarse,
                    hit,
                );
            }
        }
        let coarse_surfaces =
            build_raycast_surfaces_for_items(&input.camera, 64, 64, &input.draw_items);
        let (t, b, n) = tile.tangent_frame();
        let world_to_local = bevy_math::Mat3::from_cols(t, b, n).transpose();
        let eye_local = world_to_local * (input.camera.position - tile.world_origin());
        let (mut hits, mut visible_changes, mut max_error) = (0, 0, 0.0_f32);
        for (i, [coarse_depth, depth_m, _, hit]) in depth.into_iter().enumerate() {
            if hit < 0.5 {
                continue;
            }
            let p = Vec3::from_slice(&coarse_surfaces[i].pos_depth[..3]);
            let ray = p - input.camera.position;
            assert!((coarse_depth - ray.length()).abs() < 1e-4);
            let expected = fitted
                .intersect_local(eye_local, world_to_local * ray, 5.0)
                .unwrap();
            max_error = max_error.max((depth_m - expected.distance_m).abs());
            hits += 1;
            if (hdr[4 * i] - hdr_baseline[4 * i]).abs() > 0.002 {
                visible_changes += 1;
            }
        }
        println!(
            "{}: {hits} bounded Gaussian preview hits, {visible_changes} changed HDR pixels, max depth error {max_error:.3e} m",
            dev.adapter_summary()
        );
        assert!(hits > 100 && visible_changes > 25 && max_error < 2e-5);
    }

    #[test]
    fn causal_matsynth_deformation_tensor_f_inv_ruts_and_anisotropy_metal() {
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use foreplay_core::causal_field::{ResponseCardId, WorldFieldCellUnpacked};

        let dev = WgpuRenderDevice::new_or_fallback();
        if !dev.is_hardware_accelerated() {
            return;
        }
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.8, 1.35), 52.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.1, 0.0))
                * Mat4::from_scale(Vec3::new(2.4, 0.2, 1.4)),
            [0.75, 0.75, 0.75, 1.0],
            0.65,
            0.0,
        );
        let mut input = UnifiedRenderFrameInput::new(64, 64, cam);
        input.draw_items = vec![floor];
        input.lights = vec![ClusteredLight3D::directional(
            Vec3::new(0.0, -0.78, 0.62).normalize().to_array(),
            [1.0, 0.98, 0.95],
            5.0,
            false,
        )];
        let mut cfg = UnifiedPipelineConfig::default();
        cfg.scene.gi.ambient_energy = 0.04;
        cfg.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            ..Default::default()
        };
        input.config = cfg;

        let card_id = ResponseCardId::MuddyLoam.as_u16();
        // Left tile: compacted sheared rut (F compresses Y, shears X along Y)
        let tile_rut =
            MatsynthCausalTile::procedural_deformable_track(Vec3::ZERO, 1.0, 0, card_id, 0)
                .with_world_center(Vec3::new(-0.55, 0.0, 0.0));
        // Right tile: loose churned edge (identity F, high looseness)
        let tile_loose =
            MatsynthCausalTile::procedural_deformable_track(Vec3::ZERO, 1.0, 1, card_id, 1)
                .with_world_center(Vec3::new(0.55, 0.0, 0.0));

        let cell_rut = WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            compaction: 0.94,
            looseness: 0.06,
            moisture: 0.35,
            rut_depth_m: 0.025,
            response_palette_id: card_id,
            ..Default::default()
        });
        let cell_loose = WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            compaction: 0.14,
            looseness: 0.90,
            moisture: 0.25,
            rut_depth_m: 0.0,
            response_palette_id: card_id,
            ..Default::default()
        });

        let f_shear = bevy_math::Mat3::from_cols(
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.68, 0.55, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        let delta_rut = ClusterProjectionDelta::from_deformation_gradient(f_shear, 1.6, &cell_rut);
        let delta_loose = ClusterProjectionDelta::identity();

        let mut scene = CausalMatsynthScene::new(
            vec![tile_rut, tile_loose],
            vec![cell_rut, cell_loose],
            vec![delta_rut, delta_loose],
        );
        scene.enable_radiative_feedback = false;
        let mut pipe = RayPipeline::new();
        pipe.set_causal_matsynth_scene(scene);
        let (hdr, aux, _) = execute_causal_pipeline_and_readback(&dev, &mut pipe, &input, 1);

        // Left pixel (x=18, y=36) in compacted sheared rut vs right pixel (x=46, y=36) in loose edge
        let rut_aux = aux[36 * 64 + 18];
        let loose_aux = aux[36 * 64 + 46];
        assert!(rut_aux.cheb_shadow_irid[3] > 0.5 && loose_aux.cheb_shadow_irid[3] > 0.5);

        let rut_rx = rut_aux.cheb_shadow_irid[2];
        let rut_ry = rut_aux.emissive_aniso_r[3];
        let loose_rx = loose_aux.cheb_shadow_irid[2];
        assert!(
            rut_rx < loose_rx * 0.65 && (rut_rx - rut_ry).abs() > 0.03,
            "Compacted F-sheared rut must be glossier & anisotropic: rut=({rut_rx}, {rut_ry}) vs loose_rx={loose_rx}"
        );
        let left_hdr = avg_hdr_box(&hdr, 64, 14, 32, 24, 42);
        let right_hdr = avg_hdr_box(&hdr, 64, 40, 32, 50, 42);
        assert!(
            left_hdr[0] > right_hdr[0] * 1.15,
            "Compacted rut specular highlight ({left_hdr:?}) must exceed loose churned edge ({right_hdr:?})"
        );
    }

    #[test]
    fn causal_matsynth_chebyshev_glints_structural_color_and_radiative_drying_zero_alloc_metal() {
        use crate::fabric_optics::FabricWeavePreset;
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use foreplay_core::causal_field::{ResponseCardId, WorldFieldCellUnpacked};

        let dev = WgpuRenderDevice::new_or_fallback();
        if !dev.is_hardware_accelerated() {
            return;
        }

        // Part A: Structural-color ChebyshevBrdf64 + Charlie sheen + Micro-glints on SilkSatin
        let mut cam_fab = PerspectiveCamera3D::new(Vec3::new(0.0, 1.35, 0.85), 50.0, 1.0);
        cam_fab.look_at(Vec3::ZERO, Vec3::Y);
        let floor_fab = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.1, 0.0))
                * Mat4::from_scale(Vec3::new(1.2, 0.2, 1.2)),
            [0.6, 0.2, 0.3, 1.0],
            0.3,
            0.0,
        );
        let mut input_fab = UnifiedRenderFrameInput::new(64, 64, cam_fab);
        input_fab.draw_items = vec![floor_fab];
        input_fab.lights = vec![ClusteredLight3D::directional(
            Vec3::new(0.0, -0.80, 0.60).normalize().to_array(),
            [1.0, 1.0, 1.0],
            6.0,
            false,
        )];
        let mut cfg_fab = UnifiedPipelineConfig::default();
        cfg_fab.scene.gi.ambient_energy = 0.04;
        cfg_fab.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            ..Default::default()
        };
        input_fab.config = cfg_fab;

        let silk_plain = MatsynthCausalTile::procedural_fabric_patch(
            Vec3::ZERO,
            1.0,
            0,
            ResponseCardId::Granite.as_u16(),
            0,
            FabricWeavePreset::SilkSatin,
            0.0,
        )
        .with_world_center(Vec3::ZERO);
        let silk_irid = MatsynthCausalTile::procedural_fabric_patch(
            Vec3::ZERO,
            1.0,
            0,
            ResponseCardId::Granite.as_u16(),
            0,
            FabricWeavePreset::SilkSatin,
            465.0,
        )
        .with_world_center(Vec3::ZERO);

        let mut pipe_plain = RayPipeline::new();
        let mut s_plain = CausalMatsynthScene::new(
            vec![silk_plain],
            vec![WorldFieldCell32::with_card(ResponseCardId::Granite, 20.0)],
            vec![ClusterProjectionDelta::identity()],
        );
        s_plain.enable_radiative_feedback = false;
        pipe_plain.set_causal_matsynth_scene(s_plain);
        let (hdr_plain, aux_plain, _) =
            execute_causal_pipeline_and_readback(&dev, &mut pipe_plain, &input_fab, 1);

        let mut pipe_irid = RayPipeline::new();
        let mut s_irid = CausalMatsynthScene::new(
            vec![silk_irid],
            vec![WorldFieldCell32::with_card(ResponseCardId::Granite, 20.0)],
            vec![ClusterProjectionDelta::identity()],
        );
        s_irid.enable_radiative_feedback = false;
        pipe_irid.set_causal_matsynth_scene(s_irid);
        let (hdr_irid, _, _) =
            execute_causal_pipeline_and_readback(&dev, &mut pipe_irid, &input_fab, 1);

        let px_plain = avg_hdr_box(&hdr_plain, 64, 24, 24, 40, 40);
        let px_irid = avg_hdr_box(&hdr_irid, 64, 24, 24, 40, 40);
        let any_glint = aux_plain.iter().any(|a| a.aniso_t_glint[3] > 0.05);
        assert!(
            any_glint,
            "Stochastic micro-facet glints must fire on SilkSatin patch"
        );
        let color_shift = (px_plain[0] - px_irid[0]).abs()
            + (px_plain[1] - px_irid[1]).abs()
            + (px_plain[2] - px_irid[2]).abs();
        assert!(
            color_shift > 0.05,
            "Structural thin-film iridescence must measurably shift specular RGB: plain={px_plain:?}, irid={px_irid:?}"
        );

        // Part B: Bidirectional Optical->Causal Radiative Drying + Zero Steady-State Allocations
        let mut cam_dry = PerspectiveCamera3D::new(Vec3::new(0.0, 2.2, 2.4), 52.0, 1.0);
        cam_dry.look_at(Vec3::ZERO, Vec3::Y);
        let floor_dry = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.1, 0.0))
                * Mat4::from_scale(Vec3::new(3.2, 0.2, 1.6)),
            [0.35, 0.35, 0.35, 1.0],
            0.7,
            0.0,
        );
        // Tall canopy/rock blocker casting shadow onto the RIGHT tile (+0.85, 0, 0) while LEFT (-0.85, 0, 0) is sunlit
        let canopy = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(1.35, 0.9, 0.0))
                * Mat4::from_scale(Vec3::new(0.9, 1.6, 2.0)),
            [0.15, 0.2, 0.15, 1.0],
            0.8,
            0.0,
        );
        let mut input_dry = UnifiedRenderFrameInput::new(64, 64, cam_dry);
        input_dry.draw_items = vec![floor_dry, canopy];
        input_dry.lights = vec![ClusteredLight3D::directional(
            Vec3::new(-0.55, -0.83, 0.0).normalize().to_array(),
            [1.0, 0.97, 0.92],
            8.0,
            false,
        )];
        let mut cfg_dry = UnifiedPipelineConfig::default();
        cfg_dry.scene.gi.ambient_energy = 0.02;
        cfg_dry.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            ..Default::default()
        };
        input_dry.config = cfg_dry;

        let card_id = ResponseCardId::WetBasalt.as_u16();
        let tile_sun =
            MatsynthCausalTile::procedural_stone_fissures(Vec3::ZERO, 1.0, 0, card_id, 0)
                .with_world_center(Vec3::new(-0.85, 0.0, 0.0));
        let tile_shade =
            MatsynthCausalTile::procedural_stone_fissures(Vec3::ZERO, 1.0, 1, card_id, 0)
                .with_world_center(Vec3::new(0.85, 0.0, 0.0));

        let init_wet = WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            temperature_c: 18.0,
            moisture: 0.80,
            liquid_fraction: 0.40,
            water_depth_m: 0.014,
            response_palette_id: card_id,
            ..Default::default()
        });
        let mut dry_scene = CausalMatsynthScene::new(
            vec![tile_sun, tile_shade],
            vec![init_wet, init_wet],
            vec![ClusterProjectionDelta::identity()],
        );
        dry_scene.dt_sec = 0.65;
        dry_scene.enable_radiative_feedback = true;

        let mut pipe_dry = RayPipeline::new();
        pipe_dry.set_causal_matsynth_scene(dry_scene);
        let (_hdr_fb, _aux_fb, alloc_delta) =
            execute_causal_pipeline_and_readback(&dev, &mut pipe_dry, &input_dry, 12);
        assert_eq!(
            (
                alloc_delta.textures_created,
                alloc_delta.buffers_created,
                alloc_delta.bind_groups_created,
                alloc_delta.buffer_bytes_allocated,
            ),
            (0, 0, 0, 0),
            "Causal Matsynth + Radiative Drying steady-state frames must allocate 0 GPU resources: {alloc_delta:?}"
        );

        let (cells_after, eco_after) = pipe_dry
            .readback_causal_state(dev.device().unwrap(), dev.queue().unwrap())
            .expect("readback_causal_state");
        let u_sun = cells_after[0].unpack_all();
        let u_shade = cells_after[1].unpack_all();
        assert!(
            u_sun.temperature_c > u_shade.temperature_c + 2.0,
            "Sunlit tile must heat up via absorbed irradiance: sun={}C vs shade={}C",
            u_sun.temperature_c,
            u_shade.temperature_c
        );
        assert!(
            u_sun.moisture < u_shade.moisture - 0.05 && u_sun.water_depth_m < u_shade.water_depth_m,
            "Sunlit puddle must evaporate moisture faster than shaded canopy floor: sun=({}, {}m) vs shade=({}, {}m)",
            u_sun.moisture,
            u_sun.water_depth_m,
            u_shade.moisture,
            u_shade.water_depth_m
        );
        assert!(
            eco_after[1].moss_affinity > eco_after[0].moss_affinity,
            "Shaded damp canopy floor must retain higher moss_affinity ({}) than sunlit drying stone ({})",
            eco_after[1].moss_affinity,
            eco_after[0].moss_affinity
        );
    }

    #[test]
    fn pipeline_set_denoiser_weights_and_relightable_causal_splats_bvh8_zero_alloc_metal() {
        use crate::gaussian_causal_splats::CausalMaterialKind;
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use wgpu::util::DeviceExt;

        let dev = WgpuRenderDevice::new_or_fallback();
        if !dev.is_hardware_accelerated() {
            return;
        }
        let device = dev.device().unwrap();
        let queue = dev.queue().unwrap();

        let w = 64u32;
        let h = 64u32;
        let n_px = (w as usize) * (h as usize);
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.8, 3.0), 50.0, 1.0);
        cam.look_at(Vec3::new(0.0, 0.0, 0.0), Vec3::Y);

        // Glossy floor to receive Beer-Lambert splat shadows + reflect glowing causal splats
        let floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.1, 0.0))
                * Mat4::from_scale(Vec3::new(4.0, 0.2, 4.0)),
            [0.85, 0.85, 0.85, 1.0],
            0.12,
            0.0,
        );
        let mut input = UnifiedRenderFrameInput::new(w, h, cam);
        input.draw_items = vec![floor];
        input.lights = vec![ClusteredLight3D::directional(
            [0.0, -1.0, 0.0],
            [1.0, 0.98, 0.95],
            5.0,
            false,
        )];
        let mut cfg = UnifiedPipelineConfig::default();
        cfg.scene.gi.ambient_energy = 0.02;
        cfg.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            enable_rt_gi_bounce: true,
            enable_foreplay_denoiser: true,
            ..Default::default()
        };
        input.config = cfg;

        let surfaces = build_raycast_surfaces_for_items(&cam, w, h, &input.draw_items);
        let full_surface_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("splat_test_surf"),
            contents: bytemuck::cast_slice(&surfaces),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let full_decal_surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("splat_test_decal"),
            contents: &vec![0u8; n_px * 64],
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hdr_bytes = (n_px * 16) as u64;
        let full_hdr_stor_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splat_test_hdr"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let final_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("splat_test_final_tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let final_view = final_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splat_test_hdr_rb"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let read_hdr = |pipe: &mut RayPipeline,
                        inp: &UnifiedRenderFrameInput,
                        frames: u32|
         -> (Vec<f32>, GpuAllocMetrics, u64) {
            let mut m_start = None;
            let mut last_vram = 0u64;
            for f in 0..frames {
                if f == 2 {
                    m_start = Some(pipe.metrics());
                }
                let out = pipe
                    .execute_pre_tonemap(
                        &dev,
                        device,
                        queue,
                        inp,
                        &inp.camera,
                        [0.0, 0.0],
                        &full_surface_buf,
                        &full_decal_surf_buf,
                        &full_hdr_stor_buf,
                        &final_view,
                        0x1234_5678,
                        0x9ABC_DEF0,
                    )
                    .expect("execute_pre_tonemap");
                last_vram = out.rt_vram_bytes;
            }
            let delta = m_start
                .map(|s| pipe.metrics().delta_since(s))
                .unwrap_or_default();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("splat_test_rb_enc"),
            });
            enc.copy_buffer_to_buffer(&full_hdr_stor_buf, 0, &rb, 0, hdr_bytes);
            queue.submit(Some(enc.finish()));
            let hdr: Vec<f32> = readback_mapped_pod_vec(device, &rb, hdr_bytes, "splat_test_rb")
                .expect("splat_test_rb readback");
            (hdr, delta, last_vram)
        };

        // 1. Baseline with hot-loaded ForeplayDenoiserWeights (no splats)
        let mut pipe = RayPipeline::new();
        let weights = ForeplayDenoiserWeights::bilateral_baseline();
        pipe.set_denoiser_weights(&weights);
        let (hdr_base, _, vram_base) = read_hdr(&mut pipe, &input, 3);
        let base_center = avg_hdr_box(&hdr_base, w, 30, 30, 34, 34);
        assert!(
            base_center[0] > 0.3,
            "Baseline lit floor must be bright: {base_center:?}"
        );

        // 2. Attach RelightableCausalSplat48 BVH8:
        //    - Overhead shadow-casting Smoke/Canopy splat at (0, 1.5, 0) occluding floor center
        //    - Bright glowing red splat positioned on the glossy reflection path at (0, 0.95, -1.55)
        let shadow_splat = RelightableCausalSplat48::new(
            Vec3::new(0.0, 1.5, 0.0),
            bevy_math::Quat::IDENTITY,
            Vec3::new(0.75, 0.35, 0.75),
            0.98,
            [0.2, 0.2, 0.2],
            Vec3::Y,
            0.8,
            0.0,
            0.0,
            0.0,
            0,
            [0.0, 0.0, 0.0],
            0,
            0,
            CausalMaterialKind::Smoke,
        );
        let glow_splat = RelightableCausalSplat48::new(
            Vec3::new(0.0, 0.95, -1.55),
            bevy_math::Quat::IDENTITY,
            Vec3::new(0.55, 0.55, 0.55),
            0.98,
            [1.0, 0.08, 0.04],
            Vec3::Z,
            0.4,
            0.0,
            0.0,
            0.0,
            0,
            [4.5, 0.25, 0.05],
            0,
            0,
            CausalMaterialKind::Foliage,
        );
        pipe.set_relightable_causal_splats(vec![shadow_splat, glow_splat]);
        assert_eq!(pipe.relightable_causal_splats().len(), 2);

        // Hot-reload weights again and run 5 frames (2 warmup + 3 steady-state) -> assert 0 steady-state allocs!
        let fprd_bytes = weights.to_bytes();
        let reloaded_weights =
            ForeplayDenoiserWeights::from_bytes(&fprd_bytes).expect(".fprd decode");
        pipe.set_denoiser_weights(&reloaded_weights);

        let (hdr_splat, alloc_delta, vram_splat) = read_hdr(&mut pipe, &input, 5);
        assert!(
            vram_splat > vram_base,
            "Splat BVH8 must account for live splat VRAM"
        );
        assert_eq!(
            (
                alloc_delta.textures_created,
                alloc_delta.buffers_created,
                alloc_delta.bind_groups_created,
                alloc_delta.buffer_bytes_allocated,
            ),
            (0, 0, 0, 0),
            "set_denoiser_weights + set_relightable_causal_splats steady-state frames must allocate 0 GPU resources: {alloc_delta:?}"
        );

        // Verify shadow occlusion under overhead splat & glossy red reflection off floor + glowing splat over sky
        let shadowed_center = avg_hdr_box(&hdr_splat, w, 30, 30, 34, 34);
        let base_luma = 0.2126 * base_center[0] + 0.7152 * base_center[1] + 0.0722 * base_center[2];
        let shad_luma =
            0.2126 * shadowed_center[0] + 0.7152 * shadowed_center[1] + 0.0722 * shadowed_center[2];
        // 0.55 was tuned while missed bounce rays also blended in radiance cascades, which
        // halved the sky fill everywhere (base 1.49, shadow 0.60). With the sky counted once
        // (the full renderer now matches the reference path tracer within 6% energy) the open
        // sky still lights the floor under the small splat: base 1.28, shadow 0.72.
        assert!(
            shad_luma < base_luma * 0.65,
            "RelightableCausalSplat48 BVH8 must cast Beer-Lambert shadow onto floor: base={base_luma:.4}, shadowed={shad_luma:.4}"
        );
        // Glossy floor reflection area at (x=28..36, y=24..30) picks up glowing red splat radiance
        let refl_px = avg_hdr_box(&hdr_splat, w, 28, 24, 36, 30);
        let base_refl = avg_hdr_box(&hdr_base, w, 28, 24, 36, 30);
        assert!(
            refl_px[0] > base_refl[0] + 0.05 && refl_px[0] > refl_px[2] * 1.4,
            "Glossy floor bounce must reflect glowing red RelightableCausalSplat48: refl={refl_px:?} vs base={base_refl:?}"
        );
    }

    #[test]
    fn sun_nrc_live_pipeline_dawn_noon_dusk_and_disabled_parity_metal() {
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use wgpu::util::DeviceExt;

        let dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (dev.device(), dev.queue()) else {
            eprintln!("Sun-NRC live pipeline test skipped: {}", dev.adapter_summary());
            return;
        };
        if !dev.is_hardware_accelerated() {
            return;
        }

        let w = 64u32;
        let h = 64u32;
        let n_px = (w * h) as usize;
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.5, 4.6), 55.0, 1.0);
        cam.look_at(Vec3::new(0.0, 0.4, -0.5), Vec3::Y);

        let floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                * Mat4::from_scale(Vec3::new(6.0, 0.2, 6.0)),
            [0.85, 0.85, 0.85, 1.0],
            0.75,
            0.0,
        );
        let red_wall = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(-2.4, 1.1, 0.0))
                * Mat4::from_scale(Vec3::new(0.25, 3.0, 6.0)),
            [0.92, 0.14, 0.08, 1.0],
            0.85,
            0.0,
        );
        let blue_wall = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(2.4, 1.1, 0.0))
                * Mat4::from_scale(Vec3::new(0.25, 3.0, 6.0)),
            [0.10, 0.28, 0.92, 1.0],
            0.85,
            0.0,
        );
        let back_wall = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, 1.1, -2.6))
                * Mat4::from_scale(Vec3::new(5.2, 3.0, 0.25)),
            [0.82, 0.82, 0.82, 1.0],
            0.85,
            0.0,
        );
        let items = vec![floor, red_wall, blue_wall, back_wall];
        let surfaces = build_raycast_surfaces_for_items(&cam, w, h, &items);

        let full_surface_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sun_nrc_pipe_surf"),
            contents: bytemuck::cast_slice(&surfaces),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let full_decal_surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sun_nrc_pipe_decal"),
            contents: &vec![0u8; n_px * 64],
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hdr_bytes = (n_px * 16) as u64;
        let full_hdr_stor_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sun_nrc_pipe_hdr"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let final_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sun_nrc_pipe_final_tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let final_view = final_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sun_nrc_pipe_hdr_rb"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let make_input = |sun_dir: Vec3, frame_index: u32| {
            let mut input = UnifiedRenderFrameInput::new(w, h, cam);
            input.draw_items = items.clone();
            input.lights = vec![ClusteredLight3D::directional(
                (-sun_dir).normalize().to_array(),
                [1.0, 0.96, 0.90],
                6.0,
                false,
            )];
            let mut cfg = UnifiedPipelineConfig::default();
            cfg.frame_index = frame_index;
            cfg.enable_occlusion_culling = false;
            cfg.enable_decals = false;
            cfg.enable_ssgi = false;
            cfg.enable_ssr = false;
            cfg.enable_sss = false;
            cfg.enable_volumetric_fog = false;
            cfg.enable_taa = false;
            cfg.scene.gi.ambient_energy = 0.04;
            cfg.rays = UnifiedRayConfig {
                enable_rt_shadows: true,
                enable_restir_di: true,
                enable_rt_gi_bounce: true,
                enable_foreplay_denoiser: false,
                backend: RayBackendKind::ComputeCwbvh8,
                ..Default::default()
            };
            input.config = cfg;
            input
        };

        let read_hdr = |queue: &wgpu::Queue| -> Vec<f32> {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sun_nrc_pipe_rb_enc"),
            });
            enc.copy_buffer_to_buffer(&full_hdr_stor_buf, 0, &rb, 0, hdr_bytes);
            queue.submit(Some(enc.finish()));
            readback_mapped_pod_vec::<f32>(device, &rb, hdr_bytes, "sun_nrc_pipe_rb")
                .expect("sun_nrc_pipe_rb readback")
        };

        let run_step = |pipe: &mut RayPipeline, sun_dir: Vec3, frame_index: u32| {
            let inp = make_input(sun_dir, frame_index);
            pipe.execute_pre_tonemap(
                &dev,
                device,
                queue,
                &inp,
                &inp.camera,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0x1111_2222,
                0x3333_4444,
            )
            .expect("execute_pre_tonemap")
        };

        let dawn = Vec3::new(0.92, 0.24, -0.30).normalize();
        let noon = Vec3::new(0.05, 0.98, 0.19).normalize();
        let dusk = Vec3::new(-0.90, 0.18, 0.40).normalize();

        // 1. Disabled parity: default sun_nrc_enabled == false, zero state, bit-for-bit identical.
        //    Run pipe_off_a in lockstep with pipe_on (12 Dawn + 10 Noon + 10 Dusk) so both have
        //    the exact same ray_frame_index (identical 1-SPP bounce RNG seeds) at each phase.
        let mut pipe_off_a = RayPipeline::new();
        assert!(!pipe_off_a.sun_nrc_enabled());
        let phase_specs = [(dawn, 12u32), (noon, 10u32), (dusk, 10u32)];
        let mut base_hdrs = Vec::new();
        let mut lock_frame = 0u32;
        for (phase_idx, (sun, count)) in phase_specs.into_iter().enumerate() {
            let mut out_a = RayPipelineStepOutput::default();
            for _ in 0..count {
                out_a = run_step(&mut pipe_off_a, sun, lock_frame);
                lock_frame += 1;
            }
            let hdr_a = read_hdr(queue);
            assert!(!out_a.sun_nrc_enabled);
            assert_eq!(out_a.sun_nrc_ms, 0.0);
            assert_eq!(out_a.sun_nrc_samples_trained, 0);
            assert_eq!(out_a.sun_nrc_last_loss, None);
            assert!(pipe_off_a.sun_nrc_state.is_none());
            assert_eq!(pipe_off_a.sun_nrc_jumps_detected(), 0);
            // Verify bit-for-bit disabled parity on a fresh matching pair.
            let mut pa = RayPipeline::new();
            let mut pb = RayPipeline::new();
            let _ = run_step(&mut pa, sun, phase_idx as u32);
            let ha = read_hdr(queue);
            let _ = run_step(&mut pb, sun, phase_idx as u32);
            let hb = read_hdr(queue);
            assert_eq!(
                bytemuck::cast_slice::<f32, u32>(&ha),
                bytemuck::cast_slice::<f32, u32>(&hb),
                "disabled Sun-NRC must be bit-for-bit identical at phase {phase_idx}"
            );
            base_hdrs.push(hdr_a);
        }

        // 2. Enabled live Dawn -> Noon -> Dusk with zero steady-state readbacks/allocs.
        let mut pipe_on = RayPipeline::new();
        pipe_on.set_sun_nrc_enabled(true);
        assert!(pipe_on.sun_nrc_enabled());

        let mut dawn_losses = Vec::with_capacity(12);
        let mut frame = 0u32;
        let mut m_before = None;
        let mut bg_rebuilds_steady = 0u64;
        for step in 0..12u32 {
            if step == 2 {
                m_before = Some(pipe_on.metrics());
            }
            let out = run_step(&mut pipe_on, dawn, frame);
            frame += 1;
            if step >= 2 {
                bg_rebuilds_steady += out.bind_group_rebuilds;
            }
            assert!(out.sun_nrc_enabled);
            assert!(out.sun_nrc_ms > 0.0 && out.sun_nrc_ms.is_finite());
            assert!(out.sun_nrc_samples_trained > 0);
            let snap = pipe_on
                .inspect_sun_nrc_for_test(queue)
                .expect("Sun-NRC snapshot");
            assert!(snap.last_active > 0);
            assert!(snap.last_loss.is_finite());
            dawn_losses.push(snap.last_loss);
        }
        let alloc_delta = pipe_on.metrics().delta_since(m_before.unwrap());
        assert_eq!(
            (
                alloc_delta.textures_created,
                alloc_delta.buffers_created,
                alloc_delta.bind_groups_created,
                alloc_delta.buffer_bytes_allocated,
            ),
            (0, 0, 0, 0),
            "Sun-NRC steady-state frames must allocate 0 GPU resources: {alloc_delta:?}"
        );
        assert_eq!(
            bg_rebuilds_steady, 0,
            "Sun-NRC steady-state frames must trigger 0 bind-group rebuilds"
        );

        let eval_phase = |hdr: &[f32], base: &[f32]| -> (u32, f64) {
            let mut non_finite = 0u32;
            let mut sq = 0.0_f64;
            for (&g, &b) in hdr.iter().zip(base.iter()) {
                if !g.is_finite() {
                    non_finite += 1;
                }
                let d = (g - b) as f64;
                sq += d * d;
            }
            let rmse = (sq / hdr.len().max(1) as f64).sqrt();
            (non_finite, rmse)
        };

        let hdr_dawn = read_hdr(queue);
        let (nf_dawn, rmse_dawn) = eval_phase(&hdr_dawn, &base_hdrs[0]);
        assert_eq!(nf_dawn, 0, "Dawn HDR produced non-finite values");
        assert!(
            rmse_dawn > 0.0 && rmse_dawn < 0.25,
            "Dawn RMSE vs baseline GI must be active and bounded: {rmse_dawn}"
        );

        // Noon (triggers sun jump #1 past SUN_NRC_SUN_JUMP_COS)
        let mut last_out = RayPipelineStepOutput::default();
        for _ in 0..10 {
            last_out = run_step(&mut pipe_on, noon, frame);
            frame += 1;
        }
        let noon_jumps = pipe_on.sun_nrc_jumps_detected();
        assert!(
            noon_jumps >= 1,
            "Dawn->Noon must trigger Sun-NRC sun jump detection: jumps={noon_jumps}"
        );
        let hdr_noon = read_hdr(queue);
        let (nf_noon, rmse_noon) = eval_phase(&hdr_noon, &base_hdrs[1]);
        assert_eq!(nf_noon, 0, "Noon HDR produced non-finite values");
        assert!(
            rmse_noon > 0.0 && rmse_noon < 0.25,
            "Noon RMSE vs baseline GI must be active and bounded: {rmse_noon}"
        );

        // Dusk (triggers sun jump #2 past SUN_NRC_SUN_JUMP_COS)
        for _ in 0..10 {
            last_out = run_step(&mut pipe_on, dusk, frame);
            frame += 1;
        }
        let dusk_jumps = pipe_on.sun_nrc_jumps_detected();
        assert!(
            dusk_jumps >= 2,
            "Noon->Dusk must trigger Sun-NRC sun jump detection: jumps={dusk_jumps}"
        );
        let hdr_dusk = read_hdr(queue);
        let (nf_dusk, rmse_dusk) = eval_phase(&hdr_dusk, &base_hdrs[2]);
        assert_eq!(nf_dusk, 0, "Dusk HDR produced non-finite values");
        assert!(
            rmse_dusk > 0.0 && rmse_dusk < 0.25,
            "Dusk RMSE vs baseline GI must be active and bounded: {rmse_dusk}"
        );
        let snap_dusk = pipe_on
            .inspect_sun_nrc_for_test(queue)
            .expect("dusk snapshot");
        assert!(last_out.sun_nrc_samples_trained >= 32 * 256);
        assert_eq!(pipe_on.sun_nrc_last_loss(), Some(snap_dusk.last_loss));

        // 3. End-to-end RayPipeline optimizer convergence on deterministic 1-SPP targets
        //    (reset_temporal_history keeps ray_frame_index=0 so bounce RNG and sample stride
        //    stay fixed, isolating Sun-NRC optimization from 1-SPP Monte Carlo variance).
        let mut pipe_conv = RayPipeline::new();
        pipe_conv.set_sun_nrc_enabled(true);
        let mut conv_losses = Vec::with_capacity(10);
        for _ in 0..10u32 {
            pipe_conv.reset_temporal_history();
            let _ = run_step(&mut pipe_conv, dawn, 0);
            let snap = pipe_conv
                .inspect_sun_nrc_for_test(queue)
                .expect("conv snapshot");
            assert!(snap.last_active > 0 && snap.last_loss.is_finite());
            conv_losses.push(snap.last_loss);
        }
        eprintln!("[SUN-NRC PIPELINE conv_losses] {conv_losses:?}");
        assert!(
            conv_losses.last().copied().unwrap() < conv_losses[0] * 0.85,
            "Sun-NRC deterministic RayPipeline loss must drop >15% over 10 steps: {conv_losses:?}"
        );
        for pair in conv_losses.windows(2) {
            assert!(
                pair[1] <= pair[0],
                "Sun-NRC deterministic loss must decrease strictly monotonically over 10 steps: {conv_losses:?}"
            );
        }

        println!(
            "[SUN-NRC PIPELINE METAL] adapter={} | samples={} | jumps={} | conv_loss {:.5}->{:.5} (after_hash {:.5}->{:.5}) | live_dawn_loss={:.5}->{:.5} | rmse dawn={:.4} noon={:.4} dusk={:.4} | sun_nrc_ms={:.3} | non_finite=0 | disabled_parity=exact",
            dev.adapter_summary(),
            last_out.sun_nrc_samples_trained,
            dusk_jumps,
            conv_losses[0],
            conv_losses[9],
            conv_losses[1],
            conv_losses[9],
            dawn_losses[0],
            dawn_losses[11],
            rmse_dawn,
            rmse_noon,
            rmse_dusk,
            last_out.sun_nrc_ms,
        );
    }

    #[test]
    fn sun_nrc_live_pipeline_upsampled_128x72_metal() {
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use wgpu::util::DeviceExt;

        // Verify aspect-preserving query grid stays strictly bounded within max_queries (4096).
        for (tw, th) in [
            (64u32, 64u32),
            (128, 72),
            (320, 180),
            (1280, 720),
            (1920, 1080),
            (3840, 2160),
            (10_000, 1),
            (1, 10_000),
        ] {
            let (qw, qh) = sun_nrc_query_grid(tw, th, SUN_NRC_GPU_DEFAULT_MAX_QUERIES);
            assert!(qw >= 1 && qh >= 1 && qw <= tw && qh <= th);
            assert!((qw as usize) * (qh as usize) <= SUN_NRC_GPU_DEFAULT_MAX_QUERIES);
            if (tw as usize) * (th as usize) <= SUN_NRC_GPU_DEFAULT_MAX_QUERIES {
                assert_eq!((qw, qh), (tw, th));
            }
        }

        let dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (dev.device(), dev.queue()) else {
            eprintln!("Sun-NRC 128x72 test skipped: {}", dev.adapter_summary());
            return;
        };
        if !dev.is_hardware_accelerated() {
            return;
        }

        let w = 128u32;
        let h = 72u32;
        let n_px = (w * h) as usize;
        assert!(n_px > SUN_NRC_GPU_DEFAULT_MAX_QUERIES);
        let (qw, qh) = sun_nrc_query_grid(w, h, SUN_NRC_GPU_DEFAULT_MAX_QUERIES);
        assert_eq!((qw, qh), (85, 48));

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.5, 4.6), 55.0, w as f32 / h as f32);
        cam.look_at(Vec3::new(0.0, 0.4, -0.5), Vec3::Y);

        let floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                * Mat4::from_scale(Vec3::new(6.0, 0.2, 6.0)),
            [0.85, 0.85, 0.85, 1.0],
            0.75,
            0.0,
        );
        let red_wall = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(-2.4, 1.1, 0.0))
                * Mat4::from_scale(Vec3::new(0.25, 3.0, 6.0)),
            [0.92, 0.14, 0.08, 1.0],
            0.85,
            0.0,
        );
        let blue_wall = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(2.4, 1.1, 0.0))
                * Mat4::from_scale(Vec3::new(0.25, 3.0, 6.0)),
            [0.10, 0.28, 0.92, 1.0],
            0.85,
            0.0,
        );
        let back_wall = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, 1.1, -2.6))
                * Mat4::from_scale(Vec3::new(5.2, 3.0, 0.25)),
            [0.82, 0.82, 0.82, 1.0],
            0.85,
            0.0,
        );
        let items = vec![floor, red_wall, blue_wall, back_wall];
        let surfaces = build_raycast_surfaces_for_items(&cam, w, h, &items);

        let full_surface_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sun_nrc_128x72_surf"),
            contents: bytemuck::cast_slice(&surfaces),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let full_decal_surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sun_nrc_128x72_decal"),
            contents: &vec![0u8; n_px * 64],
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hdr_bytes = (n_px * 16) as u64;
        let full_hdr_stor_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sun_nrc_128x72_hdr"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let final_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sun_nrc_128x72_final_tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let final_view = final_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sun_nrc_128x72_hdr_rb"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let dawn = Vec3::new(0.92, 0.24, -0.30).normalize();
        let make_input = |frame_index: u32, gi_bounce: bool| {
            let mut input = UnifiedRenderFrameInput::new(w, h, cam);
            input.draw_items = items.clone();
            input.lights = vec![ClusteredLight3D::directional(
                (-dawn).normalize().to_array(),
                [1.0, 0.96, 0.90],
                6.0,
                false,
            )];
            let mut cfg = UnifiedPipelineConfig::default();
            cfg.frame_index = frame_index;
            cfg.enable_occlusion_culling = false;
            cfg.enable_decals = false;
            cfg.enable_ssgi = false;
            cfg.enable_ssr = false;
            cfg.enable_sss = false;
            cfg.enable_volumetric_fog = false;
            cfg.enable_taa = false;
            cfg.scene.gi.ambient_energy = 0.04;
            cfg.rays = UnifiedRayConfig {
                enable_rt_shadows: true,
                enable_restir_di: true,
                enable_rt_gi_bounce: gi_bounce,
                enable_foreplay_denoiser: false,
                backend: RayBackendKind::ComputeCwbvh8,
                ..Default::default()
            };
            input.config = cfg;
            input
        };

        let read_hdr = |queue: &wgpu::Queue| -> Vec<f32> {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sun_nrc_128x72_rb_enc"),
            });
            enc.copy_buffer_to_buffer(&full_hdr_stor_buf, 0, &rb, 0, hdr_bytes);
            queue.submit(Some(enc.finish()));
            readback_mapped_pod_vec::<f32>(device, &rb, hdr_bytes, "sun_nrc_pipe_rb")
                .expect("sun_nrc_pipe_rb readback")
        };

        let run_step = |pipe: &mut RayPipeline, frame_index: u32, gi_bounce: bool| {
            let inp = make_input(frame_index, gi_bounce);
            pipe.execute_pre_tonemap(
                &dev,
                device,
                queue,
                &inp,
                &inp.camera,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0x1111_2222,
                0x3333_4444,
            )
            .expect("execute_pre_tonemap")
        };

        // Baseline (Sun-NRC disabled) for 8 lockstep frames.
        let mut pipe_off = RayPipeline::new();
        let _ = run_step(&mut pipe_off, 0, true);
        let base_f0 = read_hdr(queue);
        for frame in 1..8u32 {
            let _ = run_step(&mut pipe_off, frame, true);
        }
        let base_f7 = read_hdr(queue);

        // Enabled at 128x72 (> 4096 px): frame 0 warms up without infer/blend; frames 1..7 blend
        // depth/normal-aware bilinearly upsampled 85x48 predictions across all 9,216 pixels.
        let mut pipe_on = RayPipeline::new();
        pipe_on.set_sun_nrc_enabled(true);
        let out0 = run_step(&mut pipe_on, 0, true);
        let on_f0 = read_hdr(queue);
        assert!(out0.sun_nrc_enabled);
        assert_eq!(out0.sun_nrc_samples_trained, 256);
        assert_eq!(
            bytemuck::cast_slice::<f32, u32>(&on_f0),
            bytemuck::cast_slice::<f32, u32>(&base_f0),
            "warmup frame 0 (blend_weight == 0.0) must skip infer/blend and match baseline"
        );
        assert!(
            pipe_on
                .sun_nrc_state
                .as_ref()
                .is_some_and(|s| s.blend_bg.is_none()),
            "warmup frame 0 must not allocate blend bind group before blend_weight > 0.0"
        );

        let mut m_before = None;
        let mut bg_rebuilds_steady = 0u64;
        let mut out_last = RayPipelineStepOutput::default();
        for frame in 1..8u32 {
            if frame == 2 {
                m_before = Some(pipe_on.metrics());
            }
            out_last = run_step(&mut pipe_on, frame, true);
            if frame >= 2 {
                bg_rebuilds_steady += out_last.bind_group_rebuilds;
            }
        }
        let alloc_delta = pipe_on.metrics().delta_since(m_before.unwrap());
        assert_eq!(
            (
                alloc_delta.textures_created,
                alloc_delta.buffers_created,
                alloc_delta.bind_groups_created,
                alloc_delta.buffer_bytes_allocated,
            ),
            (0, 0, 0, 0),
            "128x72 Sun-NRC steady-state must allocate 0 GPU resources: {alloc_delta:?}"
        );
        assert_eq!(bg_rebuilds_steady, 0);

        let on_f7 = read_hdr(queue);
        let mut non_finite = 0u32;
        let mut changed_px = 0u32;
        let mut sq = 0.0_f64;
        for (px_on, px_base) in on_f7.chunks_exact(4).zip(base_f7.chunks_exact(4)) {
            let mut px_diff = false;
            for c in 0..4 {
                if !px_on[c].is_finite() {
                    non_finite += 1;
                }
                let d = (px_on[c] - px_base[c]) as f64;
                if d.abs() > 1e-6 {
                    px_diff = true;
                }
                sq += d * d;
            }
            if px_diff {
                changed_px += 1;
            }
        }
        let rmse = (sq / on_f7.len() as f64).sqrt();
        assert_eq!(non_finite, 0, "128x72 upsampled Sun-NRC produced non-finite HDR");
        assert!(
            changed_px > 0 && rmse > 0.0 && rmse < 0.25,
            "128x72 upsampled Sun-NRC must produce live bounded change: changed_px={changed_px}, rmse={rmse}"
        );
        assert!(out_last.sun_nrc_enabled);
        assert_eq!(out_last.sun_nrc_samples_trained, 8 * 256);

        // When gi_active is false, telemetry must report sun_nrc_enabled == false.
        let out_no_gi = run_step(&mut pipe_on, 8, false);
        assert!(pipe_on.sun_nrc_enabled());
        assert!(!out_no_gi.sun_nrc_enabled);
        assert_eq!(out_no_gi.sun_nrc_samples_trained, 0);
        assert_eq!(out_no_gi.sun_nrc_last_loss, None);

        println!(
            "[SUN-NRC 128x72 METAL] grid={}x{} | changed_px={}/{} | rmse={:.4} | non_finite=0 | warmup_skip=exact | gi_off_telemetry=false",
            qw, qh, changed_px, n_px, rmse
        );
    }

    fn write_ppm_p6(path: &std::path::Path, w: u32, h: u32, hdr: &[[f32; 4]], gain: f32) {
        use std::io::Write;
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut bytes = Vec::with_capacity(32 + (w as usize) * (h as usize) * 3);
        let _ = write!(&mut bytes, "P6\n{w} {h}\n255\n");
        let to_srgb_u8 = |v: f32| -> u8 {
            let c = if v.is_finite() {
                (v * gain).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let s = if c <= 0.003_130_8 {
                c * 12.92
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            };
            (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        };
        for px in hdr {
            bytes.push(to_srgb_u8(px[0]));
            bytes.push(to_srgb_u8(px[1]));
            bytes.push(to_srgb_u8(px[2]));
        }
        std::fs::write(path, &bytes).expect("write PPM");
    }

    fn write_ppm_diff_p6(
        path: &std::path::Path,
        w: u32,
        h: u32,
        off: &[[f32; 4]],
        on: &[[f32; 4]],
        amp: f32,
    ) {
        use std::io::Write;
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut bytes = Vec::with_capacity(32 + (w as usize) * (h as usize) * 3);
        let _ = write!(&mut bytes, "P6\n{w} {h}\n255\n");
        for (a, b) in off.iter().zip(on.iter()) {
            for c in 0..3 {
                let d = if a[c].is_finite() && b[c].is_finite() {
                    ((b[c] - a[c]).abs() * amp).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                bytes.push((d * 255.0 + 0.5) as u8);
            }
        }
        std::fs::write(path, &bytes).expect("write diff PPM");
    }

    fn bitmap_glyph_5x7(ch: char) -> [u8; 7] {
        match ch {
            'S' => [0b01110, 0b10001, 0b10000, 0b01110, 0b00001, 0b10001, 0b01110],
            'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
            'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
            '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
            '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
            'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
            'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
            _ => [0; 7],
        }
    }

    fn text_hit(x: u32, y: u32, ox: u32, oy: u32, label: &str, scale: u32) -> bool {
        if x < ox || y < oy {
            return false;
        }
        let lx = (x - ox) / scale;
        let ly = (y - oy) / scale;
        if ly >= 7 {
            return false;
        }
        let stride = 6u32;
        let ci = (lx / stride) as usize;
        let col = lx % stride;
        if col >= 5 {
            return false;
        }
        let Some(ch) = label.chars().nth(ci) else {
            return false;
        };
        let rows = bitmap_glyph_5x7(ch);
        (rows[ly as usize] & (1 << (4 - col))) != 0
    }

    #[test]
    fn micro_sss_metal_parity_and_visual_dump() {
        use super::super::denoiser::{
            SURFACE_FLAG_CLEARCOAT_SHEEN, SURFACE_FLAG_LOCKED_TEXT_OR_UI, SURFACE_FLAG_SSS_SKIN,
            SURFACE_FLAG_SSS_SNOW, apply_micro_sss_cpu,
        };
        use wgpu::util::DeviceExt;

        let dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (dev.device(), dev.queue()) else {
            eprintln!("Micro-SSS Metal parity test skipped: {}", dev.adapter_summary());
            return;
        };
        if !dev.is_hardware_accelerated() {
            return;
        }

        let w = 128u32;
        let h = 96u32;
        let n = (w * h) as usize;
        let cam_pos = Vec3::new(0.0, 0.0, 6.0);

        // 128x96 four-quadrant proof scene:
        // - TL (0..64, 0..48):   Warm skin cheek & sharp shadow terminator (SURFACE_FLAG_SSS_SKIN)
        // - TR (64..128, 0..48): Cool snow rim & concave trench crease (SURFACE_FLAG_SSS_SNOW)
        // - BL (0..64, 48..96):  Crisp white-on-dark pixel text (SURFACE_FLAG_LOCKED_TEXT_OR_UI + text_mask)
        // - BR (64..128, 48..96): Glossy clearcoat visor highlight band (SURFACE_FLAG_CLEARCOAT_SHEEN)
        let mut surfaces = Vec::with_capacity(n);
        let mut hdr_in = Vec::with_capacity(n);
        let mut text_mask_u8 = vec![0u8; n];
        let mut text_mask_u32 = vec![0u32; n];

        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let left = x < 64;
                let top = y < 48;
                let px = (x as f32 - 63.5) * 0.04;
                let py = (47.5 - y as f32) * 0.04;

                let (pos_depth, normal_roughness, albedo_metallic, flags, rgb) = match (left, top) {
                    (true, true) => {
                        // Warm skin cheek with smooth curved normal and crisp terminator.
                        let u = (x as f32 - 31.5) / 28.0;
                        let v = (y as f32 - 23.5) / 22.0;
                        let n = Vec3::new(u * 0.45, -v * 0.30, 1.0).normalize();
                        let lit = if x < 31 {
                            1.0_f32
                        } else if x == 31 {
                            0.55_f32
                        } else {
                            0.08_f32
                        };
                        let skin = [0.92 * lit + 0.03, 0.56 * lit + 0.015, 0.40 * lit + 0.01];
                        (
                            [px, py, -0.10 * (u * u + v * v), 4.0],
                            [n.x, n.y, n.z, 0.42],
                            [0.88, 0.58, 0.44, 0.0],
                            SURFACE_FLAG_SSS_SKIN,
                            skin,
                        )
                    }
                    (false, true) => {
                        // Cool alpine snow rim (left half) + concave V-trench crease (right half).
                        let lx = x - 64;
                        let dist_trench = (lx as f32 - 42.0).abs();
                        let (z, n, lit) = if dist_trench < 9.0 {
                            let s = if (lx as f32) < 42.0 { 1.0 } else { -1.0 };
                            let slope = (1.0 - dist_trench / 9.0) * 0.72;
                            let nz = (1.0 - slope * slope).max(0.2).sqrt();
                            let n = Vec3::new(s * slope, 0.0, nz).normalize();
                            let depth_dip = -0.35 * (1.0 - dist_trench / 9.0);
                            (depth_dip, n, 0.78)
                        } else {
                            let rim = if lx < 18 {
                                0.95
                            } else if lx < 22 {
                                0.16
                            } else {
                                0.80
                            };
                            (0.0, Vec3::Z, rim)
                        };
                        let snow = [0.76 * lit + 0.02, 0.86 * lit + 0.03, 1.00 * lit + 0.04];
                        (
                            [px, py, z, 4.0 - z],
                            [n.x, n.y, n.z, 0.55],
                            [0.86, 0.92, 0.99, 0.0],
                            SURFACE_FLAG_SSS_SNOW,
                            snow,
                        )
                    }
                    (true, false) => {
                        // High-contrast skin-flagged background with locked crisp white-on-dark text.
                        let in_box = x >= 4 && x < 60 && y >= 54 && y < 90;
                        let glyph_flag = text_hit(x, y, 8, 59, "SSS", 2)
                            || text_hit(x, y, 28, 75, "0.00", 1);
                        let glyph_mask = text_hit(x, y, 8, 75, "OK", 1);
                        let mut flags = SURFACE_FLAG_SSS_SKIN | SURFACE_FLAG_CLEARCOAT_SHEEN;
                        let rgb = if glyph_flag {
                            flags |= SURFACE_FLAG_LOCKED_TEXT_OR_UI;
                            [1.0, 1.0, 1.0]
                        } else if glyph_mask {
                            text_mask_u8[idx] = 1;
                            text_mask_u32[idx] = 1;
                            [0.95, 0.98, 1.0]
                        } else if in_box {
                            if (x / 4 + y / 4) % 2 == 0 {
                                [0.06, 0.05, 0.07]
                            } else {
                                [0.46, 0.22, 0.16]
                            }
                        } else {
                            [0.80, 0.44, 0.30]
                        };
                        (
                            [px, py, 0.0, 4.0],
                            [0.0, 0.0, 1.0, 0.22],
                            [0.85, 0.52, 0.40, 0.0],
                            flags,
                            rgb,
                        )
                    }
                    (false, false) => {
                        // Glossy convex clearcoat visor band with exact analytic normal so
                        // cavity_ao == 1.0 and grazing Fresnel sheen is purely positive.
                        let vx = (x as f32 - 95.5) * 0.04 * 1.6;
                        let vy = (71.5 - y as f32) * 0.04 * 1.2;
                        let k_x = 1.15_f32;
                        let k_y = 0.18_f32;
                        let z = -0.5 * (k_x * vx * vx + k_y * vy * vy);
                        let n = Vec3::new(k_x * vx, k_y * vy, 1.0).normalize();
                        let lx = (x as f32 - 95.5) / 30.0;
                        let ly = (y as f32 - 71.5) / 22.0;
                        let band = (-(lx * 1.4 - ly * 0.9).powi(2) * 14.0).exp();
                        let rgb = [
                            0.18 + 0.80 * band,
                            0.24 + 0.82 * band,
                            0.36 + 0.84 * band,
                        ];
                        (
                            [px * 1.6, py * 1.2, z, 4.0 - z],
                            [n.x, n.y, n.z, 0.08],
                            [0.18, 0.24, 0.34, 0.0],
                            SURFACE_FLAG_CLEARCOAT_SHEEN,
                            rgb,
                        )
                    }
                };

                // Thin dark divider crosshairs so the 4 regions read clearly in visual proof.
                let is_divider = x == 63 || x == 64 || y == 47 || y == 48;
                let (final_flags, final_rgb) = if is_divider {
                    (SURFACE_FLAG_LOCKED_TEXT_OR_UI, [0.12, 0.14, 0.18])
                } else {
                    (flags, rgb)
                };

                surfaces.push(RaysHouseSurface {
                    pos_depth,
                    normal_roughness,
                    albedo_metallic,
                    motion_flags_id: [0.0, 0.0, f32::from_bits(final_flags), idx as f32],
                });
                hdr_in.push([final_rgb[0], final_rgb[1], final_rgb[2], 1.0]);
            }
        }

        let mut st = MicroSssPipeState::new(device);
        st.ensure_size(device, w, h);
        let in_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("micro_sss_test_in"),
            contents: bytemuck::cast_slice(&hdr_in),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let packed_surfaces: Vec<PackedRaysHouseSurface> = surfaces
            .iter()
            .map(PackedRaysHouseSurface::from_surface)
            .collect();
        let surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("micro_sss_test_surf"),
            contents: bytemuck::cast_slice(&packed_surfaces),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_buf = st.output_hdr_buf.as_ref().unwrap();
        let mask_buf = st.text_mask_buf.as_ref().unwrap();
        queue.write_buffer(mask_buf, 0, bytemuck::cast_slice(&text_mask_u32));
        let hdr_bytes = (n * 16) as u64;
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("micro_sss_test_rb"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("micro_sss_test_bg"),
            layout: &st.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: st.u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: in_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: surf_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: mask_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let dispatch_and_read = |params: MicroSssParams| -> Vec<[f32; 4]> {
            st.write_uniforms(queue, params, cam_pos, w, h);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("micro_sss_test_enc"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("micro_sss_test_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&st.pipeline);
                pass.set_bind_group(0, &bg, &[]);
                let (wg_x, wg_y) = compute_image_dispatch_dims(w, h);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            enc.copy_buffer_to_buffer(out_buf, 0, &rb, 0, hdr_bytes);
            queue.submit(Some(enc.finish()));
            readback_mapped_pod_vec::<[f32; 4]>(device, &rb, hdr_bytes, "micro_sss_rb")
                .expect("micro_sss_rb readback")
        };

        // 1. Disabled strength == 0.0 must be bit-exact identity on both CPU and GPU.
        let disabled = MicroSssParams::disabled();
        let cpu_off = apply_micro_sss_cpu(w, h, &hdr_in, &surfaces, Some(&text_mask_u8), cam_pos, &disabled);
        let gpu_off = dispatch_and_read(disabled);
        assert_eq!(
            bytemuck::cast_slice::<[f32; 4], u32>(&cpu_off),
            bytemuck::cast_slice::<[f32; 4], u32>(&hdr_in),
            "CPU disabled micro-SSS must be bit-exact identity"
        );
        assert_eq!(
            bytemuck::cast_slice::<[f32; 4], u32>(&gpu_off),
            bytemuck::cast_slice::<[f32; 4], u32>(&hdr_in),
            "GPU disabled micro-SSS must be bit-exact identity"
        );

        // 2. Enabled strength == 1.0: strict CPU<->GPU parity on real Metal.
        let enabled = MicroSssParams::portrait_and_snow_preset(1.0);
        let cpu_on = apply_micro_sss_cpu(w, h, &hdr_in, &surfaces, Some(&text_mask_u8), cam_pos, &enabled);
        let gpu_on = dispatch_and_read(enabled);

        let mut max_abs = 0.0_f32;
        let mut locked_text_max_drift = 0.0_f32;
        let mut non_finite = 0u32;
        let mut locked_px_count = 0u32;
        for i in 0..n {
            let flags = surfaces[i].motion_flags_id[2].to_bits();
            let is_locked =
                (flags & SURFACE_FLAG_LOCKED_TEXT_OR_UI) != 0 || text_mask_u8[i] != 0;
            for c in 0..4 {
                let g = gpu_on[i][c];
                let r = cpu_on[i][c];
                if !g.is_finite() || !r.is_finite() {
                    non_finite += 1;
                    continue;
                }
                max_abs = max_abs.max((g - r).abs());
                if is_locked {
                    locked_text_max_drift = locked_text_max_drift.max((g - hdr_in[i][c]).abs());
                    assert_eq!(
                        g.to_bits(),
                        hdr_in[i][c].to_bits(),
                        "locked pixel {i} ch {c} drifted on GPU"
                    );
                }
            }
            if is_locked {
                locked_px_count += 1;
            }
        }
        assert_eq!(non_finite, 0, "micro-SSS produced non-finite HDR values");
        assert_eq!(locked_text_max_drift, 0.0, "locked text/UI must have 0.0 drift");
        assert!(
            max_abs < 1e-3,
            "CPU<->GPU micro-SSS parity exceeded 1e-3: max_abs={max_abs}"
        );

        if let Some(dir) = std::env::var_os("RH_DUMP_SSS_DIR") {
            let dir = std::path::PathBuf::from(dir);
            write_ppm_p6(&dir.join("sss_off.ppm"), w, h, &gpu_off, 1.0);
            write_ppm_p6(&dir.join("sss_on.ppm"), w, h, &gpu_on, 1.0);
            write_ppm_diff_p6(&dir.join("sss_diff_x8.ppm"), w, h, &gpu_off, &gpu_on, 8.0);
        }

        // Confirm all 4 quadrants actually exercised live visual change.
        let skin_shadow_idx = (24 * w + 33) as usize;
        let snow_trench_idx = (24 * w + 106) as usize;
        let coat_edge_idx = (72 * w + 124) as usize;
        let skin_delta = gpu_on[skin_shadow_idx][0] - hdr_in[skin_shadow_idx][0];
        let trench_delta = gpu_on[snow_trench_idx][1] - hdr_in[snow_trench_idx][1];
        let coat_delta = gpu_on[coat_edge_idx][2] - hdr_in[coat_edge_idx][2];
        assert!(skin_delta > 0.01, "expected warm skin bleed into shadow, got {skin_delta}");
        assert!(trench_delta < -0.05, "expected cavity AO darkening in trench, got {trench_delta}");
        assert!(coat_delta > 0.002, "expected clearcoat grazing sheen, got {coat_delta}");

        println!(
            "[MICRO-SSS 128x96 METAL] max_abs={max_abs:.6} | locked_text_max_drift={locked_text_max_drift:.6} ({locked_px_count} px) | non_finite={non_finite} | skin_r_bleed={skin_delta:+.4} | trench_ao={trench_delta:+.4} | coat_sheen={coat_delta:+.4}"
        );
    }

    #[test]
    fn micro_sss_ray_pipeline_opt_in_and_steady_state() {
        use super::super::denoiser::SURFACE_FLAG_SSS_SKIN;
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use wgpu::util::DeviceExt;

        let dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (dev.device(), dev.queue()) else {
            eprintln!("Micro-SSS RayPipeline test skipped: {}", dev.adapter_summary());
            return;
        };
        if !dev.is_hardware_accelerated() {
            return;
        }

        let w = 64u32;
        let h = 48u32;
        let n_px = (w * h) as usize;
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.2, 4.2), 55.0, w as f32 / h as f32);
        cam.look_at(Vec3::new(0.0, 0.3, -0.5), Vec3::Y);
        let floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                * Mat4::from_scale(Vec3::new(6.0, 0.2, 6.0)),
            [0.82, 0.62, 0.50, 1.0],
            0.65,
            0.0,
        );
        let wall = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, 0.8, -1.6))
                * Mat4::from_scale(Vec3::new(4.0, 2.6, 0.25)),
            [0.88, 0.52, 0.40, 1.0],
            0.50,
            0.0,
        );
        let items = vec![floor, wall];
        let mut surfaces = build_raycast_surfaces_for_items(&cam, w, h, &items);
        for s in &mut surfaces {
            if s.pos_depth[3] >= 0.0 {
                let flags = s.motion_flags_id[2].to_bits() | SURFACE_FLAG_SSS_SKIN;
                s.motion_flags_id[2] = f32::from_bits(flags);
            }
        }

        let full_surface_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("micro_sss_pipe_surf"),
            contents: bytemuck::cast_slice(&surfaces),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let full_decal_surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("micro_sss_pipe_decal"),
            contents: &vec![0u8; n_px * 64],
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hdr_bytes = (n_px * 16) as u64;
        let full_hdr_stor_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("micro_sss_pipe_hdr"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let final_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("micro_sss_pipe_final_tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let final_view = final_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("micro_sss_pipe_rb"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let make_input_with_sr = |frame_index: u32, enable_sr: bool, trace_scale: f32| {
            let mut input = UnifiedRenderFrameInput::new(w, h, cam);
            input.draw_items = items.clone();
            input.lights = vec![ClusteredLight3D::directional(
                Vec3::new(-0.6, -0.7, -0.3).normalize().to_array(),
                [1.0, 0.94, 0.88],
                5.0,
                false,
            )];
            let mut cfg = UnifiedPipelineConfig::default();
            cfg.frame_index = frame_index;
            cfg.enable_occlusion_culling = false;
            cfg.enable_decals = false;
            cfg.enable_ssgi = false;
            cfg.enable_ssr = false;
            cfg.enable_sss = false;
            cfg.enable_volumetric_fog = false;
            cfg.enable_taa = false;
            cfg.scene.gi.ambient_energy = 0.05;
            cfg.rays = UnifiedRayConfig {
                enable_rt_shadows: true,
                enable_restir_di: true,
                enable_rt_gi_bounce: false,
                enable_foreplay_denoiser: false,
                enable_foreplay_sr: enable_sr,
                trace_resolution_scale: trace_scale,
                backend: RayBackendKind::ComputeCwbvh8,
                ..Default::default()
            };
            input.config = cfg;
            input
        };

        let read_hdr = |queue: &wgpu::Queue| -> Vec<f32> {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("micro_sss_pipe_rb_enc"),
            });
            enc.copy_buffer_to_buffer(&full_hdr_stor_buf, 0, &rb, 0, hdr_bytes);
            queue.submit(Some(enc.finish()));
            readback_mapped_pod_vec::<f32>(device, &rb, hdr_bytes, "sr_hdr_rb")
                .expect("sr_hdr_rb readback")
        };

        let run_step_sr = |pipe: &mut RayPipeline, frame_index: u32, enable_sr: bool, scale: f32| {
            let input = make_input_with_sr(frame_index, enable_sr, scale);
            pipe.execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0xAAAA_BBBB,
                0xCCCC_DDDD,
            )
            .expect("execute_pre_tonemap")
        };
        let run_step = |pipe: &mut RayPipeline, frame_index: u32| {
            run_step_sr(pipe, frame_index, false, 1.0)
        };

        // 1. Default disabled parity: zero state, zero GPU cost, bit-exact identity.
        let mut pipe_a = RayPipeline::new();
        let mut pipe_b = RayPipeline::new();
        assert_eq!(pipe_a.micro_sss_params().strength, 0.0);
        // Uploading a mask while disabled/uninitialized must safely return false (no panic).
        let ones_mask = vec![1u32; n_px];
        assert!(!pipe_a.set_micro_sss_text_mask(queue, &ones_mask));
        let out_a = run_step(&mut pipe_a, 0);
        let hdr_a = read_hdr(queue);
        let out_b = run_step(&mut pipe_b, 0);
        let hdr_b = read_hdr(queue);
        assert!(!out_a.micro_sss_active && !out_b.micro_sss_active);
        assert_eq!(out_a.micro_sss_ms, 0.0);
        assert!(pipe_a.micro_sss_state.is_none());
        assert_eq!(
            bytemuck::cast_slice::<f32, u32>(&hdr_a),
            bytemuck::cast_slice::<f32, u32>(&hdr_b),
            "disabled micro-SSS must be bit-for-bit identical"
        );

        // 2. Enabled steady state: output actually changes, zero pool allocs, zero bg rebuilds.
        let mut pipe_on = RayPipeline::new();
        pipe_on.set_micro_sss_params(MicroSssParams::portrait_and_snow_preset(1.0));
        // Before first frame initializes GPU buffers, upload must still safely return false.
        assert!(!pipe_on.set_micro_sss_text_mask(queue, &ones_mask));
        let mut m_before = None;
        let mut bg_rebuilds_steady = 0u64;
        let mut hdr_on_frame0 = Vec::new();
        for frame in 0..4u32 {
            if frame == 2 {
                m_before = Some(pipe_on.metrics());
            }
            let out = run_step(&mut pipe_on, frame);
            assert!(out.micro_sss_active);
            assert!(out.micro_sss_ms >= 0.0 && out.micro_sss_ms.is_finite());
            if frame == 0 {
                hdr_on_frame0 = read_hdr(queue);
            }
            if frame >= 2 {
                bg_rebuilds_steady += out.bind_group_rebuilds;
            }
        }
        let alloc_delta = pipe_on.metrics().delta_since(m_before.unwrap());
        assert_eq!(
            (
                alloc_delta.textures_created,
                alloc_delta.buffers_created,
                alloc_delta.bind_groups_created,
                alloc_delta.buffer_bytes_allocated,
            ),
            (0, 0, 0, 0),
            "steady-state micro-SSS must allocate 0 pool resources: {alloc_delta:?}"
        );
        assert_eq!(
            bg_rebuilds_steady, 0,
            "steady-state micro-SSS must trigger 0 bind-group rebuilds"
        );
        let hdr_on = read_hdr(queue);
        assert!(hdr_on.iter().all(|v| v.is_finite()));
        assert_ne!(
            bytemuck::cast_slice::<f32, u32>(&hdr_on_frame0),
            bytemuck::cast_slice::<f32, u32>(&hdr_a),
            "enabled micro-SSS must visibly change frame-0 HDR output"
        );

        // 3. Direct @binding(3) text_mask upload API: bounds check + lock parity.
        let bad_mask = vec![1u32; n_px - 1];
        assert!(!pipe_on.set_micro_sss_text_mask(queue, &bad_mask));
        assert!(pipe_on.set_micro_sss_text_mask(queue, &ones_mask));
        pipe_on.reset_temporal_history();
        let out_locked = run_step(&mut pipe_on, 0);
        assert!(out_locked.micro_sss_active);
        let hdr_locked = read_hdr(queue);
        assert_eq!(
            bytemuck::cast_slice::<f32, u32>(&hdr_locked),
            bytemuck::cast_slice::<f32, u32>(&hdr_a),
            "full text_mask lock via set_micro_sss_text_mask must be bit-exact with disabled"
        );
        let zero_mask = vec![0u32; n_px];
        assert!(pipe_on.set_micro_sss_text_mask(queue, &zero_mask));

        // 4. OFF -> ON -> OFF round-trip is bit-exact with initial disabled output.
        pipe_on.set_micro_sss_params(MicroSssParams::disabled());
        assert!(!pipe_on.set_micro_sss_text_mask(queue, &ones_mask));
        pipe_on.reset_temporal_history();
        let out_off = run_step(&mut pipe_on, 0);
        let hdr_off2 = read_hdr(queue);
        assert!(!out_off.micro_sss_active);
        assert_eq!(out_off.micro_sss_ms, 0.0);
        assert_eq!(
            bytemuck::cast_slice::<f32, u32>(&hdr_off2),
            bytemuck::cast_slice::<f32, u32>(&hdr_a),
            "OFF -> ON -> OFF round-trip must be bit-exact"
        );

        // 5. ForeplaySR (use_sr == true) + micro_sss_active == true runs cleanly with 0 non-finite.
        let mut pipe_sr = RayPipeline::new();
        pipe_sr.set_micro_sss_params(MicroSssParams::portrait_and_snow_preset(1.0));
        let out_sr0 = run_step_sr(&mut pipe_sr, 0, true, 0.5);
        assert!(out_sr0.micro_sss_active);
        assert!(out_sr0.micro_sss_ms >= 0.0 && out_sr0.micro_sss_ms.is_finite());
        let (tw, th) = (w / 2, h / 2);
        let sr_mask = vec![0u32; (tw * th) as usize];
        assert!(!pipe_sr.set_micro_sss_text_mask(queue, &ones_mask));
        assert!(pipe_sr.set_micro_sss_text_mask(queue, &sr_mask));
        let out_sr1 = run_step_sr(&mut pipe_sr, 1, true, 0.5);
        assert!(out_sr1.micro_sss_active);
        let hdr_sr = read_hdr(queue);
        let non_finite_sr = hdr_sr.iter().filter(|v| !v.is_finite()).count();
        assert_eq!(
            non_finite_sr, 0,
            "use_sr + micro_sss must produce 0 non-finite HDR values"
        );
    }

    #[test]
    fn packed_surface_pipeline_shaders_validate_in_naga() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        let common = pipe_common_wgsl();
        let shaders = [
            (
                "rh_prep_cwbvh8",
                format!(
                    "{common}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_PREP_CWBVH8}\n{WGSL_PIPE_CWBVH8_TRACE_FN}\n{WGSL_PIPE_CWBVH8_PREP_HELPER}\n{WGSL_PIPE_PREP_BODY}"
                ),
            ),
            ("rh_build_guide", format!("{common}\n{WGSL_PIPE_BUILD_GUIDE}")),
            (
                "rh_m1_cwbvh8",
                format!(
                    "{common}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_M1_DIRECT_CWBVH8}\n{WGSL_PIPE_CWBVH8_TRACE_FN}\n{WGSL_PIPE_CWBVH8_SHADOW_HELPER}\n{WGSL_PIPE_SUN_BAKED_VIS}\n{WGSL_PIPE_M1_DIRECT_BODY}"
                ),
            ),
            ("rh_m2_init", format!("{common}\n{WGSL_PIPE_M2_SAMPLE_TEMPORAL}")),
            (
                "rh_m2_init_packed",
                format!("{common}\n{}", m2_sample_temporal_packed_wgsl()),
            ),
            (
                "rh_pack_prev_surf",
                format!("{common}\n{WGSL_PIPE_PACK_PREV_SURF}"),
            ),
            (
                "rh_m2_vis_cwbvh8",
                format!(
                    "{common}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_M2_VIS_CWBVH8}\n{WGSL_PIPE_CWBVH8_TRACE_FN}\n{WGSL_PIPE_CWBVH8_SHADOW_HELPER}\n{WGSL_PIPE_SUN_BAKED_VIS}\n{WGSL_PIPE_M2_VIS_BODY}"
                ),
            ),
            (
                "rh_m2_spatial",
                format!("{common}\n{WGSL_PIPE_M2_SPATIAL_SHADE}"),
            ),
            (
                "rh_seed_hdr",
                format!("{common}\n{WGSL_PIPE_SEED_DENOISER_HDR}"),
            ),
            (
                "rh_m3_bounce_cwbvh8",
                format!(
                    "{common}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_M3_BOUNCE_CWBVH8}\n{WGSL_PIPE_CWBVH8_TRACE_FN}\n{WGSL_PIPE_CWBVH8_BOUNCE_HELPER}\n{WGSL_PIPE_M3_BOUNCE_BODY}"
                ),
            ),
            (
                "rh_m3_shade_cwbvh8",
                format!(
                    "{common}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_M3_SHADE_CWBVH8}\n{WGSL_PIPE_CWBVH8_TRACE_FN}\n{WGSL_PIPE_CWBVH8_SHADOW_HELPER}\n{WGSL_PIPE_M3_SHADE_BODY}"
                ),
            ),
            (
                "rh_nrc_prep",
                format!("{common}\n{WGSL_PIPE_PREP_NRC_QUERIES}"),
            ),
            ("rh_combine_gi", format!("{common}\n{WGSL_PIPE_COMBINE_GI}")),
            (
                "rh_resolve_hdr",
                format!("{common}\n{WGSL_PIPE_RESOLVE_TRACE_HDR}"),
            ),
            ("rh_blit_final", format!("{common}\n{WGSL_PIPE_BLIT_TO_FINAL}")),
            (
                "rh_relight_splat_direct",
                format!(
                    "{common}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_RELIGHT_SPLAT_LIB}\n{WGSL_PIPE_RELIGHT_SPLAT_DIRECT}"
                ),
            ),
            (
                "rh_relight_splat_bounce",
                format!(
                    "{common}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_RELIGHT_SPLAT_LIB}\n{WGSL_PIPE_RELIGHT_SPLAT_BOUNCE}"
                ),
            ),
            (
                "rh_sun_nrc_prep",
                format!("{common}\n{WGSL_PIPE_SUN_NRC_PREP}"),
            ),
            (
                "rh_sun_nrc_blend",
                format!("{common}\n{WGSL_PIPE_SUN_NRC_BLEND}"),
            ),
        ];

        for (label, src) in shaders {
            let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|err| {
                panic!("[{label}] Naga parse failed:\n{}", err.emit_to_string(&src))
            });
            Validator::new(
                ValidationFlags::all(),
                Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            )
            .validate(&module)
            .unwrap_or_else(|err| panic!("[{label}] Naga validation failed: {err:?}"));
        }

        // Verify byte budgets: 1080p = 63.28 MiB, 1440p = 112.50 MiB (< 128 MiB binding cap).
        assert_eq!(
            PackedRaysHouseSurface::byte_size_for_pixels(1920 * 1080),
            66_355_200
        );
        assert!(
            PackedRaysHouseSurface::byte_size_for_pixels(2560 * 1440)
                < MAX_SAFE_STORAGE_BINDING_BYTES
        );
    }

    #[test]
    fn real_video_bridge_shaders_validate_in_naga() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        let shaders = [
            ("rh_rv_bridge_pack_a", WGSL_RV_BRIDGE_PACK_A),
            ("rh_rv_mask_cinema_hdr", WGSL_RV_MASK_CINEMA_HDR),
            ("rh_rv_unpack_rgba8", WGSL_RV_UNPACK_RGBA8),
            ("rh_rv_pack_motion", WGSL_RV_PACK_MOTION),
            ("rh_rv_copy_c64_hdr", WGSL_RV_COPY_C64_HDR_TO_TEX),
        ];
        for (label, src) in shaders {
            let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|err| {
                panic!("[{label}] Naga parse failed:\n{}", err.emit_to_string(src))
            });
            Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|err| panic!("[{label}] Naga validation failed: {err:?}"));
        }

        let def = RealVideoPostConfig::default();
        assert!(!def.enabled);
        assert!(!def.has_active_stage());
        assert!(def.camera.is_none());
        assert!(def.portrait.is_none());
        assert!(def.temporal_stabilizer.is_none());
        assert!(def.cinema_cartridge.is_none());
        assert!(def.clob_v2.is_none());
        assert!(def.pixsoma_weights.is_none());
        assert!(def.pixsoma_full_c64_weights.is_none());

        let alpine = RealVideoPostConfig::alpine_cinema();
        assert!(alpine.enabled);
        assert!(alpine.has_active_stage());
        assert_eq!(
            alpine.camera,
            Some(RealVideoCameraConfig::alpine_action_60fps())
        );
        assert_eq!(
            alpine.cinema_cartridge,
            Some(CinemaStockCartridge::alpine_snow_daylight())
        );
        assert_eq!(
            alpine.pixsoma_weights,
            Some(PixSomaV2Weights::open_hdr_t4_trained())
        );

        // Full-surface invariant: needs_full_rays_surface() must stay false when default OFF or
        // enabled with zero active stages, and turn true whenever any real-video stage is active.
        let mut pipe = RayPipeline::new();
        assert!(!pipe.needs_full_rays_surface());
        pipe.set_real_video_post_config(RealVideoPostConfig {
            enabled: true,
            ..RealVideoPostConfig::default()
        });
        assert!(!pipe.needs_full_rays_surface());
        pipe.set_real_video_post_config(RealVideoPostConfig::alpine_cinema());
        assert!(pipe.needs_full_rays_surface());
        pipe.set_real_video_post_config(RealVideoPostConfig {
            enabled: true,
            cinema_cartridge: Some(CinemaStockCartridge::alpine_snow_daylight()),
            ..RealVideoPostConfig::default()
        });
        assert!(pipe.needs_full_rays_surface());
        pipe.set_real_video_post_config(RealVideoPostConfig::default());
        assert!(!pipe.needs_full_rays_surface());

        // Opt-in SceneFaultRingBridge hook: default OFF (None), clean enable/stats/disable lifecycle.
        assert!(pipe.geometry_fault_ring().is_none());
        assert!(pipe.geometry_fault_ring_stats().is_none());
        pipe.enable_geometry_fault_ring(
            FaultBridgeConfig::default(),
            Some(64 * 1024 * 1024),
            Some(128),
        );
        assert!(pipe.geometry_fault_ring().is_some());
        let ring_stats = pipe.geometry_fault_ring_stats().expect("ring stats present");
        assert_eq!(
            (ring_stats.hits, ring_stats.misses, ring_stats.bytes_resident, ring_stats.drops),
            (0, 0, 0, 0)
        );
        pipe.disable_geometry_fault_ring();
        assert!(pipe.geometry_fault_ring().is_none());
    }

    #[test]
    fn real_video_default_off_bit_exact_invariance() {
        use super::super::denoiser::{SURFACE_FLAG_LOCKED_TEXT_OR_UI, SURFACE_FLAG_SSS_SKIN};
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use wgpu::util::DeviceExt;

        let dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (dev.device(), dev.queue()) else {
            eprintln!("real_video_default_off test skipped: {}", dev.adapter_summary());
            return;
        };
        if !dev.is_hardware_accelerated() {
            return;
        }

        let w = 64u32;
        let h = 48u32;
        let n_px = (w * h) as usize;
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.2, 4.2), 55.0, w as f32 / h as f32);
        cam.look_at(Vec3::new(0.0, 0.3, -0.5), Vec3::Y);
        let floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                * Mat4::from_scale(Vec3::new(6.0, 0.2, 6.0)),
            [0.82, 0.62, 0.50, 1.0],
            0.65,
            0.0,
        );
        let wall = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, 0.8, -1.6))
                * Mat4::from_scale(Vec3::new(4.0, 2.6, 0.25)),
            [0.88, 0.52, 0.40, 1.0],
            0.50,
            0.0,
        );
        let items = vec![floor, wall];
        let mut surfaces = build_raycast_surfaces_for_items(&cam, w, h, &items);
        for (idx, s) in surfaces.iter_mut().enumerate() {
            if idx < 16 {
                let flags = s.motion_flags_id[2].to_bits() | SURFACE_FLAG_LOCKED_TEXT_OR_UI;
                s.motion_flags_id[2] = f32::from_bits(flags);
            } else if s.pos_depth[3] >= 0.0 {
                let flags = s.motion_flags_id[2].to_bits() | SURFACE_FLAG_SSS_SKIN;
                s.motion_flags_id[2] = f32::from_bits(flags);
            }
        }

        let full_surface_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rv_off_surf"),
            contents: bytemuck::cast_slice(&surfaces),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let full_decal_surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rv_off_decal"),
            contents: &vec![0u8; n_px * 64],
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hdr_bytes = (n_px * 16) as u64;
        let full_hdr_stor_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rv_off_hdr"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let final_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rv_off_final_tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let final_view = final_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rv_off_rb"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut input = UnifiedRenderFrameInput::new(w, h, cam);
        input.draw_items = items;
        input.lights = vec![ClusteredLight3D::directional(
            Vec3::new(-0.5, -0.8, -0.3).normalize().to_array(),
            [1.0, 0.96, 0.90],
            6.0,
            false,
        )];
        let mut cfg = UnifiedPipelineConfig::default();
        cfg.enable_occlusion_culling = false;
        cfg.enable_decals = false;
        cfg.enable_ssgi = false;
        cfg.enable_ssr = false;
        cfg.enable_sss = false;
        cfg.enable_volumetric_fog = false;
        cfg.enable_taa = false;
        cfg.scene.gi.ambient_energy = 0.08;
        cfg.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            enable_restir_di: true,
            enable_rt_gi_bounce: false,
            enable_foreplay_denoiser: false,
            enable_foreplay_sr: false,
            trace_resolution_scale: 1.0,
            backend: RayBackendKind::ComputeCwbvh8,
            ..Default::default()
        };
        input.config = cfg;

        let read_hdr = || -> Vec<u32> {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rv_off_rb_enc"),
            });
            enc.copy_buffer_to_buffer(&full_hdr_stor_buf, 0, &rb, 0, hdr_bytes);
            queue.submit(Some(enc.finish()));
            readback_mapped_pod_vec::<u32>(device, &rb, hdr_bytes, "rv_u32_rb")
                .expect("rv_u32_rb readback")
        };

        let mut pipe_a = RayPipeline::new();
        let mut pipe_b = RayPipeline::new();
        let mut pipe_empty = RayPipeline::new();
        pipe_empty.set_real_video_post_config(RealVideoPostConfig {
            enabled: true,
            ..RealVideoPostConfig::default()
        });

        assert_eq!(pipe_a.real_video_post_config(), &RealVideoPostConfig::default());
        assert!(pipe_a.real_video_output_texture().is_none());

        let out_a = pipe_a
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0x1111_2222,
                0x3333_4444,
            )
            .expect("pipe_a step");
        let bits_a = read_hdr();

        let out_b = pipe_b
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0x1111_2222,
                0x3333_4444,
            )
            .expect("pipe_b step");
        let bits_b = read_hdr();

        let out_empty = pipe_empty
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0x1111_2222,
                0x3333_4444,
            )
            .expect("pipe_empty step");
        let bits_empty = read_hdr();

        assert!(!out_a.real_video_post_dispatched);
        assert_eq!(out_a.real_video_post_passes_active, 0);
        assert_eq!(out_a.real_video_post_encode_ms, 0.0);
        assert!(pipe_a.real_video_output_texture().is_none());
        assert!(pipe_a.real_video_post_state.is_none());
        assert!(!pipe_a.needs_full_rays_surface());
        assert_eq!(pipe_a.last_frame_fusion_stats().command_encoders, 1);
        assert_eq!(pipe_a.last_frame_fusion_stats().compute_passes, 1);
        assert_eq!(pipe_a.last_frame_fusion_stats().queue_submits, 1);

        assert!(!out_b.real_video_post_dispatched);
        assert!(!out_empty.real_video_post_dispatched);
        assert_eq!(out_empty.real_video_post_passes_active, 0);
        assert!(pipe_empty.real_video_output_texture().is_none());
        assert!(pipe_empty.real_video_post_state.is_none());

        assert_eq!(bits_a, bits_b, "default OFF must be bit-for-bit identical");
        assert_eq!(
            bits_a, bits_empty,
            "enabled with zero stages must be bit-for-bit identical to OFF"
        );
    }

    #[test]
    fn real_video_opt_in_alpine_cinema_and_full_chain_gpu() {
        use super::super::denoiser::{SURFACE_FLAG_LOCKED_TEXT_OR_UI, SURFACE_FLAG_SSS_SKIN};
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use wgpu::util::DeviceExt;

        let dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (dev.device(), dev.queue()) else {
            eprintln!("real_video_opt_in GPU test skipped: {}", dev.adapter_summary());
            return;
        };
        if !dev.is_hardware_accelerated() {
            return;
        }

        let make_scene_targets = |w: u32, h: u32| {
            let n_px = (w * h) as usize;
            let mut cam =
                PerspectiveCamera3D::new(Vec3::new(0.0, 1.3, 4.4), 52.0, w as f32 / h as f32);
            cam.look_at(Vec3::new(0.0, 0.4, -0.5), Vec3::Y);
            let floor = HardwareDrawItem3D::new_cube(
                1.0,
                Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                    * Mat4::from_scale(Vec3::new(7.0, 0.2, 7.0)),
                [0.92, 0.94, 0.98, 1.0],
                0.35,
                0.0,
            );
            let figure = HardwareDrawItem3D::new_cube(
                1.0,
                Mat4::from_translation(Vec3::new(0.0, 0.7, -1.4))
                    * Mat4::from_scale(Vec3::new(2.2, 2.2, 0.35)),
                [0.86, 0.56, 0.44, 1.0],
                0.45,
                0.0,
            );
            let items = vec![floor, figure];
            let mut surfaces = build_raycast_surfaces_for_items(&cam, w, h, &items);
            for (idx, s) in surfaces.iter_mut().enumerate() {
                if idx < 8 {
                    let flags = s.motion_flags_id[2].to_bits() | SURFACE_FLAG_LOCKED_TEXT_OR_UI;
                    s.motion_flags_id[2] = f32::from_bits(flags);
                } else if s.pos_depth[3] >= 0.0 {
                    let flags = s.motion_flags_id[2].to_bits() | SURFACE_FLAG_SSS_SKIN;
                    s.motion_flags_id[2] = f32::from_bits(flags);
                }
            }
            let full_surface_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rv_gpu_surf"),
                contents: bytemuck::cast_slice(&surfaces),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let full_decal_surf_buf =
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rv_gpu_decal"),
                    contents: &vec![0u8; n_px * 64],
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let hdr_bytes = (n_px * 16) as u64;
            let full_hdr_stor_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rv_gpu_hdr"),
                size: hdr_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let final_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("rv_gpu_final_tex"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let final_view = final_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
            (
                cam,
                items,
                full_surface_buf,
                full_decal_surf_buf,
                full_hdr_stor_buf,
                final_hdr_tex,
                final_view,
            )
        };

        let make_input = |w: u32, h: u32, cam: PerspectiveCamera3D, items: &[HardwareDrawItem3D], frame_index: u32| {
            let mut input = UnifiedRenderFrameInput::new(w, h, cam);
            input.draw_items = items.to_vec();
            input.lights = vec![ClusteredLight3D::directional(
                Vec3::new(-0.45, -0.82, -0.35).normalize().to_array(),
                [1.0, 0.97, 0.92],
                8.5,
                false,
            )];
            let mut cfg = UnifiedPipelineConfig::default();
            cfg.frame_index = frame_index;
            cfg.enable_occlusion_culling = false;
            cfg.enable_decals = false;
            cfg.enable_ssgi = false;
            cfg.enable_ssr = false;
            cfg.enable_sss = false;
            cfg.enable_volumetric_fog = false;
            cfg.enable_taa = false;
            cfg.scene.gi.ambient_energy = 0.12;
            cfg.rays = UnifiedRayConfig {
                enable_rt_shadows: true,
                enable_restir_di: true,
                enable_rt_gi_bounce: false,
                enable_foreplay_denoiser: false,
                enable_foreplay_sr: false,
                trace_resolution_scale: 1.0,
                backend: RayBackendKind::ComputeCwbvh8,
                ..Default::default()
            };
            input.config = cfg;
            input
        };

        let readback_tex_bytes = |tex: &wgpu::Texture, bytes_per_pixel: u32| -> Vec<u8> {
            let tw = tex.width();
            let th = tex.height();
            let unpadded_bpr = tw * bytes_per_pixel;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_bpr = unpadded_bpr.div_ceil(align) * align;
            let size = u64::from(padded_bpr) * u64::from(th);
            let rb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rv_tex_rb"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rv_tex_rb_enc"),
            });
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &rb,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bpr),
                        rows_per_image: Some(th),
                    },
                },
                wgpu::Extent3d {
                    width: tw,
                    height: th,
                    depth_or_array_layers: 1,
                },
            );
            queue.submit(Some(enc.finish()));
            let data = readback_mapped_bytes(device, &rb, rb.size(), "rv_tex_rb")
                .expect("rv_tex_rb readback");
            let mut tight = Vec::with_capacity((unpadded_bpr * th) as usize);
            for y in 0..th as usize {
                let row_start = y * (padded_bpr as usize);
                tight.extend_from_slice(&data[row_start..row_start + unpadded_bpr as usize]);
            }
            tight
        };

        let readback_hdr_non_finite = |buf: &wgpu::Buffer| -> usize {
            let rb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rv_hdr_nf_rb"),
                size: buf.size(),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rv_hdr_nf_enc"),
            });
            enc.copy_buffer_to_buffer(buf, 0, &rb, 0, buf.size());
            queue.submit(Some(enc.finish()));
            let floats = readback_mapped_pod_vec::<f32>(device, &rb, buf.size(), "rv_hdr_nf_rb")
                .expect("rv_hdr_nf_rb readback");
            floats.iter().filter(|v| !v.is_finite()).count()
        };

        let (w1, h1) = (64u32, 48u32);
        let (cam1, items1, surf1, decal1, hdr1, _ftex1, fview1) = make_scene_targets(w1, h1);

        // 1. 1-line opt-in: alpine_cinema() + steady-state zero-alloc / zero-bg-rebuild check.
        let mut pipe = RayPipeline::new();
        pipe.set_real_video_post_config(RealVideoPostConfig::alpine_cinema());
        assert!(pipe.real_video_post_config().enabled);

        let mut steady_rebuilds = 0u64;
        let mut metrics_before = None;
        let mut last_out = RayPipelineStepOutput::default();
        for frame in 0..4u32 {
            if frame == 2 {
                metrics_before = Some(pipe.metrics());
            }
            let input = make_input(w1, h1, cam1, &items1, frame);
            last_out = pipe
                .execute_pre_tonemap(
                    &dev,
                    device,
                    queue,
                    &input,
                    &cam1,
                    [0.0, 0.0],
                    &surf1,
                    &decal1,
                    &hdr1,
                    &fview1,
                    0xAAAA_0001,
                    0xBBBB_0001,
                )
                .expect("alpine_cinema step");
            assert!(last_out.real_video_post_dispatched);
            assert!(last_out.real_video_post_passes_active >= 1);
            assert!(
                last_out.real_video_post_encode_ms >= 0.0
                    && last_out.real_video_post_encode_ms.is_finite()
            );
            let out_tex = pipe
                .real_video_output_texture()
                .expect("real_video_output_texture present");
            assert!(out_tex.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING));
            assert_eq!((out_tex.width(), out_tex.height()), (w1, h1));
            assert_eq!(out_tex.format(), wgpu::TextureFormat::Rgba8Unorm);
            if frame >= 2 {
                steady_rebuilds += last_out.bind_group_rebuilds;
            }
        }
        let alloc_delta = pipe.metrics().delta_since(metrics_before.unwrap());
        assert_eq!(
            (
                alloc_delta.textures_created,
                alloc_delta.buffers_created,
                alloc_delta.bind_groups_created,
                alloc_delta.buffer_bytes_allocated,
            ),
            (0, 0, 0, 0),
            "steady-state alpine_cinema must allocate 0 pool resources"
        );
        assert_eq!(
            steady_rebuilds, 0,
            "steady-state alpine_cinema must perform 0 bind-group rebuilds"
        );
        assert_eq!(readback_hdr_non_finite(&hdr1), 0);
        let alpine_rgba = readback_tex_bytes(pipe.real_video_output_texture().unwrap(), 4);
        let alpine_non_zero = alpine_rgba
            .chunks_exact(4)
            .filter(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
            .count();
        assert!(
            alpine_non_zero > 0,
            "alpine_cinema output texture must contain lit non-zero pixels"
        );

        // 2. Resize (64x48 -> 96x64) + frame_index increment with zero panics and clean steady state.
        let (w2, h2) = (96u32, 64u32);
        let (cam2, items2, surf2, decal2, hdr2, _ftex2, fview2) = make_scene_targets(w2, h2);
        let mut out_resize = RayPipelineStepOutput::default();
        for frame in 4..6u32 {
            let input = make_input(w2, h2, cam2, &items2, frame);
            out_resize = pipe
                .execute_pre_tonemap(
                    &dev,
                    device,
                    queue,
                    &input,
                    &cam2,
                    [0.0, 0.0],
                    &surf2,
                    &decal2,
                    &hdr2,
                    &fview2,
                    0xAAAA_0002,
                    0xBBBB_0002,
                )
                .expect("resize step");
            assert!(out_resize.real_video_post_dispatched);
            assert!(out_resize.real_video_post_passes_active >= 1);
            let tex = pipe.real_video_output_texture().expect("resized output tex");
            assert_eq!((tex.width(), tex.height()), (w2, h2));
            assert!(tex.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING));
        }
        assert_eq!(
            out_resize.bind_group_rebuilds, 0,
            "second frame after resize must stabilize with 0 bind-group rebuilds"
        );
        assert_eq!(readback_hdr_non_finite(&hdr2), 0);

        // 3. Full 3-stage chain: PortraitRealism + RealVideoCamera + PixSoma + FPCINE01 + CLOB v2.
        pipe.set_real_video_post_config(RealVideoPostConfig {
            enabled: true,
            camera: Some(RealVideoCameraConfig::alpine_action_60fps()),
            portrait: Some(PortraitRealismConfig::cinema_portrait()),
            cinema_cartridge: Some(CinemaStockCartridge::alpine_snow_daylight()),
            clob_v2: Some(ClobV2::neutral_identity()),
            pixsoma_weights: Some(PixSomaV2Weights::open_hdr_t4_trained()),
            ..RealVideoPostConfig::default()
        });
        let input_full = make_input(w2, h2, cam2, &items2, 6);
        let out_full = pipe
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input_full,
                &cam2,
                [0.0, 0.0],
                &surf2,
                &decal2,
                &hdr2,
                &fview2,
                0xAAAA_0002,
                0xBBBB_0002,
            )
            .expect("full chain step");
        assert!(out_full.real_video_post_dispatched);
        assert!(out_full.real_video_post_passes_active >= 6);
        let full_tex = pipe.real_video_output_texture().expect("full chain tex");
        assert_eq!(full_tex.format(), wgpu::TextureFormat::Rgba8Unorm);
        assert!(full_tex.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING));

        // 4. HDR-only chain (Portrait + Camera -> Rgba16Float): verify exact f16 non_finite == 0.
        pipe.set_real_video_post_config(RealVideoPostConfig {
            enabled: true,
            camera: Some(RealVideoCameraConfig::alpine_action_60fps()),
            portrait: Some(PortraitRealismConfig::cinema_portrait()),
            ..RealVideoPostConfig::default()
        });
        let input_hdr = make_input(w2, h2, cam2, &items2, 7);
        let out_hdr = pipe
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input_hdr,
                &cam2,
                [0.0, 0.0],
                &surf2,
                &decal2,
                &hdr2,
                &fview2,
                0xAAAA_0002,
                0xBBBB_0002,
            )
            .expect("hdr-only chain step");
        assert!(out_hdr.real_video_post_dispatched);
        assert!(out_hdr.real_video_post_passes_active >= 3);
        let hdr_tex = pipe.real_video_output_texture().expect("hdr output tex");
        assert_eq!(hdr_tex.format(), wgpu::TextureFormat::Rgba16Float);
        assert!(hdr_tex.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING));
        let f16_bytes = readback_tex_bytes(hdr_tex, 8);
        let f16_lanes: &[u16] = bytemuck::cast_slice(&f16_bytes);
        let non_finite_f16 = f16_lanes
            .iter()
            .filter(|&&bits| (bits & 0x7C00) == 0x7C00)
            .count();
        assert_eq!(
            non_finite_f16, 0,
            "Rgba16Float real-video output must contain 0 non-finite lanes"
        );

        // 5. Cinema-only (without PixSoma weights) -> CinemaCartridgeGpuRunner + unpack to Rgba8Unorm.
        pipe.set_real_video_post_config(RealVideoPostConfig {
            enabled: true,
            camera: Some(RealVideoCameraConfig::alpine_action_60fps()),
            cinema_cartridge: Some(CinemaStockCartridge::alpine_snow_daylight()),
            ..RealVideoPostConfig::default()
        });
        let input_cine = make_input(w2, h2, cam2, &items2, 8);
        let out_cine = pipe
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input_cine,
                &cam2,
                [0.0, 0.0],
                &surf2,
                &decal2,
                &hdr2,
                &fview2,
                0xAAAA_0002,
                0xBBBB_0002,
            )
            .expect("cinema-only chain step");
        assert!(out_cine.real_video_post_dispatched);
        let cine_tex = pipe.real_video_output_texture().expect("cinema-only tex");
        assert_eq!(cine_tex.format(), wgpu::TextureFormat::Rgba8Unorm);
        assert!(cine_tex.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING));

        // 6. Toggle OFF cleans output accessor and telemetry immediately.
        pipe.set_real_video_post_config(RealVideoPostConfig::default());
        assert!(pipe.real_video_output_texture().is_none());
        let input_off = make_input(w2, h2, cam2, &items2, 9);
        let out_off = pipe
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input_off,
                &cam2,
                [0.0, 0.0],
                &surf2,
                &decal2,
                &hdr2,
                &fview2,
                0xAAAA_0002,
                0xBBBB_0002,
            )
            .expect("toggle-off step");
        assert!(!out_off.real_video_post_dispatched);
        assert_eq!(out_off.real_video_post_passes_active, 0);
        assert_eq!(out_off.real_video_post_encode_ms, 0.0);
        assert!(pipe.real_video_output_texture().is_none());

        println!(
            "[REAL-VIDEO RAYPIPELINE GPU] adapter={} | alpine_passes={} encode_ms={:.3} | full_passes={} | non_finite_f16={} | resize=64x48->96x64 ok | steady_rebuilds=0",
            dev.adapter_summary(),
            last_out.real_video_post_passes_active,
            last_out.real_video_post_encode_ms,
            out_full.real_video_post_passes_active,
            non_finite_f16
        );
    }

    #[test]
    fn real_video_opt_in_standalone_cinema_locked_ui_gpu() {
        use super::super::denoiser::SURFACE_FLAG_LOCKED_TEXT_OR_UI;
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use wgpu::util::DeviceExt;

        let dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (dev.device(), dev.queue()) else {
            eprintln!("real_video_standalone_cinema_locked_ui test skipped: {}", dev.adapter_summary());
            return;
        };
        if !dev.is_hardware_accelerated() {
            return;
        }

        let w = 64u32;
        let h = 48u32;
        let n_px = (w * h) as usize;
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.8, 3.6), 50.0, w as f32 / h as f32);
        cam.look_at(Vec3::new(0.0, 0.5, -1.0), Vec3::Y);
        let wall = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, 0.5, -1.2))
                * Mat4::from_scale(Vec3::new(5.0, 4.0, 0.3)),
            [0.42, 0.28, 0.16, 1.0],
            0.65,
            0.0,
        );
        let items = vec![wall];
        let mut surfaces = build_raycast_surfaces_for_items(&cam, w, h, &items);

        // Lock a central 12x8 HUD/text patch directly on lit geometry so we verify both:
        // (1) locked-UI pixels preserve raw clamped linear HDR (0 cinema/LUT/grain drift), and
        // (2) adjacent non-locked lit pixels receive genuine cinema stock grading.
        let mut locked_indices = Vec::new();
        let mut unlocked_lit_indices = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let in_hud = (26..38).contains(&x) && (20..28).contains(&y);
                if in_hud && surfaces[idx].pos_depth[3] >= 0.0 {
                    let flags = surfaces[idx].motion_flags_id[2].to_bits()
                        | SURFACE_FLAG_LOCKED_TEXT_OR_UI;
                    surfaces[idx].motion_flags_id[2] = f32::from_bits(flags);
                    locked_indices.push(idx);
                } else if surfaces[idx].pos_depth[3] >= 0.0 {
                    unlocked_lit_indices.push(idx);
                }
            }
        }
        assert!(
            locked_indices.len() >= 32 && unlocked_lit_indices.len() >= 64,
            "scene must cover both locked HUD pixels and unlocked lit geometry"
        );

        let full_surface_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rv_lock_surf"),
            contents: bytemuck::cast_slice(&surfaces),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let full_decal_surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rv_lock_decal"),
            contents: &vec![0u8; n_px * 64],
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hdr_bytes = (n_px * 16) as u64;
        let full_hdr_stor_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rv_lock_hdr"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let final_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rv_lock_final_tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let final_view = final_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut input = UnifiedRenderFrameInput::new(w, h, cam);
        input.draw_items = items;
        input.lights = vec![ClusteredLight3D::directional(
            Vec3::new(-0.2, -0.3, -0.9).normalize().to_array(),
            [1.0, 0.94, 0.86],
            4.5,
            false,
        )];
        let mut cfg = UnifiedPipelineConfig::default();
        cfg.enable_occlusion_culling = false;
        cfg.enable_decals = false;
        cfg.enable_ssgi = false;
        cfg.enable_ssr = false;
        cfg.enable_sss = false;
        cfg.enable_volumetric_fog = false;
        cfg.enable_taa = false;
        cfg.scene.gi.ambient_energy = 0.06;
        cfg.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            enable_restir_di: true,
            enable_rt_gi_bounce: false,
            enable_foreplay_denoiser: false,
            enable_foreplay_sr: false,
            trace_resolution_scale: 1.0,
            backend: RayBackendKind::ComputeCwbvh8,
            ..Default::default()
        };
        input.config = cfg;

        let read_hdr_vec4 = || -> Vec<[f32; 4]> {
            let rb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rv_lock_hdr_rb"),
                size: hdr_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rv_lock_hdr_rb_enc"),
            });
            enc.copy_buffer_to_buffer(&full_hdr_stor_buf, 0, &rb, 0, hdr_bytes);
            queue.submit(Some(enc.finish()));
            readback_mapped_pod_vec::<[f32; 4]>(device, &rb, hdr_bytes, "rv_lock_hdr_rb")
                .expect("rv_lock_hdr_rb readback")
        };

        let read_rgba8 = |tex: &wgpu::Texture| -> Vec<[u8; 4]> {
            let unpadded_bpr = w * 4;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_bpr = unpadded_bpr.div_ceil(align) * align;
            let rb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rv_lock_rgba8_rb"),
                size: u64::from(padded_bpr) * u64::from(h),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rv_lock_rgba8_rb_enc"),
            });
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &rb,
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
            queue.submit(Some(enc.finish()));
            let data = readback_mapped_bytes(device, &rb, rb.size(), "rv_lock_rgba8_rb")
                .expect("rv_lock_rgba8_rb readback");
            let mut out = Vec::with_capacity(n_px);
            for y in 0..h as usize {
                let row = &data[y * (padded_bpr as usize)..y * (padded_bpr as usize) + (unpadded_bpr as usize)];
                for px in row.chunks_exact(4) {
                    out.push([px[0], px[1], px[2], px[3]]);
                }
            }
            out
        };

        // 1. Standalone cinema-only mode (camera: None, portrait: None, pixsoma_weights: None).
        let mut pipe = RayPipeline::new();
        pipe.set_real_video_post_config(RealVideoPostConfig {
            enabled: true,
            cinema_cartridge: Some(CinemaStockCartridge::alpine_snow_daylight()),
            ..RealVideoPostConfig::default()
        });
        assert!(pipe.needs_full_rays_surface());

        let out_cine = pipe
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0xCAFE_0001,
                0xBEEF_0001,
            )
            .expect("standalone cinema step");
        assert!(out_cine.real_video_post_dispatched);
        assert!(out_cine.real_video_post_passes_active >= 2);
        assert_eq!(pipe.last_frame_fusion_stats().command_encoders, 1);
        assert_eq!(pipe.last_frame_fusion_stats().queue_submits, 1);

        let raw_hdr = read_hdr_vec4();
        let cine_rgba = read_rgba8(pipe.real_video_output_texture().expect("cinema output tex"));

        let mut max_locked_drift_u8 = 0u8;
        let mut max_unlocked_diff_u8 = 0u8;
        for &idx in &locked_indices {
            let hpx = raw_hdr[idx];
            let got = cine_rgba[idx];
            for c in 0..3 {
                let expected = (hpx[c].clamp(0.0, 1.0) * 255.0).round() as u8;
                max_locked_drift_u8 = max_locked_drift_u8.max(got[c].abs_diff(expected));
            }
            assert_eq!(got[3], 255);
        }
        for &idx in &unlocked_lit_indices {
            let hpx = raw_hdr[idx];
            let got = cine_rgba[idx];
            for c in 0..3 {
                let raw_u8 = (hpx[c].clamp(0.0, 1.0) * 255.0).round() as u8;
                max_unlocked_diff_u8 = max_unlocked_diff_u8.max(got[c].abs_diff(raw_u8));
            }
        }
        assert!(
            max_locked_drift_u8 <= 1,
            "standalone cinema must preserve SURFACE_FLAG_LOCKED_TEXT_OR_UI pixels (max_drift={max_locked_drift_u8} LSB)"
        );
        assert!(
            max_unlocked_diff_u8 >= 10,
            "standalone cinema must visibly grade non-locked lit pixels (max_unlocked_diff={max_unlocked_diff_u8} LSB)"
        );

        // 2. Fused alpine_cinema() mode must also preserve locked-UI pixels cleanly.
        pipe.set_real_video_post_config(RealVideoPostConfig::alpine_cinema());
        let out_fused = pipe
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0xCAFE_0001,
                0xBEEF_0001,
            )
            .expect("fused alpine_cinema locked-UI step");
        assert!(out_fused.real_video_post_dispatched);
        assert!(
            pipe.real_video_post_state
                .as_ref()
                .and_then(|st| st.fused_cine_runner.as_ref())
                .is_some_and(FusedPixSomaCineGpuRunner::has_ui_mask),
            "fused cinema stage must enable CINEMA_GPU_FLAG_HAS_UI_MASK with forwarded GPU lock mask"
        );
        assert_eq!(pipe.last_frame_fusion_stats().command_encoders, 1);
        assert_eq!(pipe.last_frame_fusion_stats().queue_submits, 1);
        let fused_rgba = read_rgba8(pipe.real_video_output_texture().expect("fused output tex"));
        let mut max_fused_locked_drift_u8 = 0u8;
        for &idx in &locked_indices {
            let hpx = raw_hdr[idx];
            let got = fused_rgba[idx];
            for c in 0..3 {
                let expected = (hpx[c].clamp(0.0, 1.0) * 255.0).round() as u8;
                max_fused_locked_drift_u8 = max_fused_locked_drift_u8.max(got[c].abs_diff(expected));
            }
            assert_eq!(got[3], 255);
        }
        assert!(
            max_fused_locked_drift_u8 <= 1,
            "fused alpine_cinema must preserve SURFACE_FLAG_LOCKED_TEXT_OR_UI pixels (max_drift={max_fused_locked_drift_u8} LSB)"
        );

        println!(
            "[REAL-VIDEO LOCKED-UI GPU] standalone_locked_drift={max_locked_drift_u8} LSB | fused_locked_drift={max_fused_locked_drift_u8} LSB | scene_grade_diff={max_unlocked_diff_u8} LSB | cmd_enc=1 submits=1"
        );
    }

    #[test]
    fn real_video_pixsoma_weights_runtime_loader_and_validation() {
        struct TempFileGuard(std::path::PathBuf);
        impl Drop for TempFileGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let trained = PixSomaV2Weights::open_hdr_t4_trained();
        let valid_bytes = trained.to_bytes();
        assert_eq!(valid_bytes.len(), PIXSOMA_V2_WEIGHT_BYTES);

        // 1. Valid in-memory load preserves enabled=false until caller opts in.
        let cfg_disabled = RealVideoPostConfig::default()
            .with_pixsoma_weights_bytes(&valid_bytes)
            .expect("valid 5472 B payload must load");
        assert!(!cfg_disabled.enabled);
        assert!(!cfg_disabled.has_active_stage());
        assert_eq!(cfg_disabled.pixsoma_weights.as_ref(), Some(&trained));

        let mut pipe = RayPipeline::new();
        pipe.set_pixsoma_weights_bytes(&valid_bytes)
            .expect("RayPipeline::set_pixsoma_weights_bytes succeeds");
        assert!(!pipe.needs_full_rays_surface());
        pipe.real_video_post_config.enabled = true;
        assert!(pipe.needs_full_rays_surface());

        // 2. Invalid payloads fail loudly and leave prior weights untouched (atomicity).
        let short = vec![0x3Fu8; 12];
        assert!(matches!(
            pipe.set_pixsoma_weights_bytes(&short),
            Err(PixSomaV2WeightsError::ByteLengthMismatch {
                expected: PIXSOMA_V2_WEIGHT_BYTES,
                actual: 12
            })
        ));
        let zeros = vec![0u8; PIXSOMA_V2_WEIGHT_BYTES];
        assert_eq!(
            pipe.set_pixsoma_weights_bytes(&zeros),
            Err(PixSomaV2WeightsError::AllZeroPayload)
        );
        let mut with_nan = valid_bytes.clone();
        with_nan[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(
            pipe.set_pixsoma_weights_bytes(&with_nan),
            Err(PixSomaV2WeightsError::NonFiniteScalar { index: 0 })
        );
        let mut with_subnormal = valid_bytes.clone();
        with_subnormal[8..12].copy_from_slice(&1.0e-40_f32.to_le_bytes());
        assert_eq!(
            pipe.set_pixsoma_weights_bytes(&with_subnormal),
            Err(PixSomaV2WeightsError::SubnormalScalar { index: 2 })
        );
        assert_eq!(
            pipe.real_video_post_config().pixsoma_weights.as_ref(),
            Some(&trained),
            "rejected payloads must not clobber installed weights"
        );

        // 3. Disk file loader & env-value path (bounded read, zero unsafe env mutation).
        let pid = std::process::id();
        let valid_path = std::env::temp_dir().join(format!("fp_pixsoma_valid_{pid}.bin"));
        let oversize_path = std::env::temp_dir().join(format!("fp_pixsoma_oversize_{pid}.bin"));
        let missing_path = std::env::temp_dir().join(format!("fp_pixsoma_missing_{pid}.bin"));
        let _g1 = TempFileGuard(valid_path.clone());
        let _g2 = TempFileGuard(oversize_path.clone());
        let _ = std::fs::remove_file(&missing_path);

        std::fs::write(&valid_path, &valid_bytes).expect("write temp valid weights");
        let mut oversize = valid_bytes.clone();
        oversize.push(0);
        std::fs::write(&oversize_path, &oversize).expect("write temp oversize weights");

        let from_file = RealVideoPostConfig::default()
            .load_pixsoma_weights_file(&valid_path)
            .expect("load valid temp file");
        assert_eq!(from_file.pixsoma_weights.as_ref(), Some(&trained));

        let mut pipe2 = RayPipeline::new();
        pipe2
            .load_pixsoma_weights_file(&valid_path)
            .expect("RayPipeline::load_pixsoma_weights_file succeeds");
        assert_eq!(
            pipe2.real_video_post_config().pixsoma_weights.as_ref(),
            Some(&trained)
        );
        assert!(pipe2.load_pixsoma_weights_file(&oversize_path).is_err());
        assert!(pipe2.load_pixsoma_weights_file(&missing_path).is_err());
        assert_eq!(
            pipe2.real_video_post_config().pixsoma_weights.as_ref(),
            Some(&trained)
        );

        assert_eq!(
            RealVideoPostConfig::default()
                .load_pixsoma_weights_env_value(None)
                .expect("None env is no-op")
                .pixsoma_weights,
            None
        );
        assert_eq!(
            RealVideoPostConfig::default()
                .load_pixsoma_weights_env_value(Some(std::ffi::OsStr::new("   ")))
                .expect("blank env is no-op")
                .pixsoma_weights,
            None
        );
        assert_eq!(
            RealVideoPostConfig::default()
                .load_pixsoma_weights_env_value(Some(valid_path.as_os_str()))
                .expect("valid env path loads weights")
                .pixsoma_weights
                .as_ref(),
            Some(&trained)
        );
        assert!(
            RealVideoPostConfig::default()
                .load_pixsoma_weights_env_value(Some(missing_path.as_os_str()))
                .is_err()
        );

        // 4. Optional local CT12-A / Open-HDR verified binary check (never committed to git).
        let local_bin = std::path::Path::new(
            "/tmp/rayshouse-open-hdr-verified/pixsoma_v2_fused_weights.bin",
        );
        if local_bin.exists() {
            let loaded = RealVideoPostConfig::default()
                .load_pixsoma_weights_file(local_bin)
                .expect("load verified local pixsoma_v2_fused_weights.bin");
            assert_eq!(loaded.pixsoma_weights.as_ref(), Some(&trained));
        }
    }

    #[test]
    fn real_video_reset_temporal_history_clears_pixsoma_state_gpu() {
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use wgpu::util::DeviceExt;

        let dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (dev.device(), dev.queue()) else {
            eprintln!("real_video_reset_temporal test skipped: {}", dev.adapter_summary());
            return;
        };
        if !dev.is_hardware_accelerated() {
            return;
        }

        let w = 64u32;
        let h = 48u32;
        let n_px = (w * h) as usize;
        let hdr_bytes = (n_px * 16) as u64;

        let build_scene = |albedo: [f32; 4], light_energy: f32, tag_label: &str| {
            let mut cam =
                PerspectiveCamera3D::new(Vec3::new(0.0, 0.9, 3.8), 52.0, w as f32 / h as f32);
            cam.look_at(Vec3::new(0.0, 0.4, -1.0), Vec3::Y);
            let wall = HardwareDrawItem3D::new_cube(
                1.0,
                Mat4::from_translation(Vec3::new(0.0, 0.5, -1.3))
                    * Mat4::from_scale(Vec3::new(5.0, 4.0, 0.3)),
                albedo,
                0.55,
                0.0,
            );
            let items = vec![wall];
            let surfaces = build_raycast_surfaces_for_items(&cam, w, h, &items);
            let surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(tag_label),
                contents: bytemuck::cast_slice(&surfaces),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let decal_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rv_rst_decal"),
                contents: &vec![0u8; n_px * 64],
                usage: wgpu::BufferUsages::STORAGE,
            });
            let hdr_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rv_rst_hdr"),
                size: hdr_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let final_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("rv_rst_final_tex"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let final_view = final_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let mut input = UnifiedRenderFrameInput::new(w, h, cam);
            input.draw_items = items;
            input.lights = vec![ClusteredLight3D::directional(
                Vec3::new(-0.3, -0.5, -0.8).normalize().to_array(),
                [1.0, 0.96, 0.90],
                light_energy,
                false,
            )];
            let mut cfg = UnifiedPipelineConfig::default();
            cfg.enable_occlusion_culling = false;
            cfg.enable_decals = false;
            cfg.enable_ssgi = false;
            cfg.enable_ssr = false;
            cfg.enable_sss = false;
            cfg.enable_volumetric_fog = false;
            cfg.enable_taa = false;
            cfg.scene.gi.ambient_energy = 0.08;
            cfg.rays = UnifiedRayConfig {
                enable_rt_shadows: true,
                enable_restir_di: true,
                enable_rt_gi_bounce: false,
                enable_foreplay_denoiser: false,
                enable_foreplay_sr: false,
                trace_resolution_scale: 1.0,
                backend: RayBackendKind::ComputeCwbvh8,
                ..Default::default()
            };
            input.config = cfg;
            (cam, input, surf_buf, decal_buf, hdr_buf, final_tex, final_view)
        };

        let read_rgba8 = |tex: &wgpu::Texture| -> Vec<u8> {
            let unpadded_bpr = w * 4;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_bpr = unpadded_bpr.div_ceil(align) * align;
            let rb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rv_rst_rb"),
                size: u64::from(padded_bpr) * u64::from(h),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rv_rst_rb_enc"),
            });
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &rb,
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
            queue.submit(Some(enc.finish()));
            let data = readback_mapped_bytes(device, &rb, rb.size(), "rv_rst_rb")
                .expect("rv_rst_rb readback");
            let mut out = Vec::with_capacity((unpadded_bpr * h) as usize);
            for y in 0..h as usize {
                let s = y * (padded_bpr as usize);
                out.extend_from_slice(&data[s..s + (unpadded_bpr as usize)]);
            }
            out
        };

        let (cam_a, input_a, surf_a, decal_a, hdr_a, _ft_a, fv_a) =
            build_scene([0.25, 0.85, 0.95, 1.0], 20.0, "rv_rst_surf_a");
        let (cam_b, input_b, surf_b, decal_b, hdr_b, _ft_b, fv_b) =
            build_scene([0.75, 0.40, 0.25, 1.0], 3.0, "rv_rst_surf_b");

        // 1. Dirty pipe_cut with 3 frames of bright Scene A, then trigger a camera cut.
        let mut pipe_cut = RayPipeline::new();
        pipe_cut.set_real_video_post_config(RealVideoPostConfig::alpine_cinema());
        for _ in 0..3 {
            pipe_cut
                .execute_pre_tonemap(
                    &dev,
                    device,
                    queue,
                    &input_a,
                    &cam_a,
                    [0.0, 0.0],
                    &surf_a,
                    &decal_a,
                    &hdr_a,
                    &fv_a,
                    0xD100_0001,
                    0xD200_0001,
                )
                .expect("scene A warmup");
        }
        assert!(!pipe_cut.pixsoma_temporal_reset_pending);

        pipe_cut.reset_temporal_history();
        assert!(
            pipe_cut.pixsoma_temporal_reset_pending,
            "reset_temporal_history must arm deferred PixSoma temporal reset"
        );

        pipe_cut
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input_b,
                &cam_b,
                [0.0, 0.0],
                &surf_b,
                &decal_b,
                &hdr_b,
                &fv_b,
                0xD100_0002,
                0xD200_0002,
            )
            .expect("scene B after camera cut");
        assert!(
            !pipe_cut.pixsoma_temporal_reset_pending,
            "deferred PixSoma temporal reset must clear once executed"
        );
        let cut_rgba = read_rgba8(pipe_cut.real_video_output_texture().expect("cut output tex"));

        // 2. Compare bit-for-bit against a brand-new RayPipeline running Scene B frame 0.
        let mut pipe_fresh = RayPipeline::new();
        pipe_fresh.set_real_video_post_config(RealVideoPostConfig::alpine_cinema());
        pipe_fresh
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input_b,
                &cam_b,
                [0.0, 0.0],
                &surf_b,
                &decal_b,
                &hdr_b,
                &fv_b,
                0xD100_0002,
                0xD200_0002,
            )
            .expect("scene B fresh");
        let fresh_rgba =
            read_rgba8(pipe_fresh.real_video_output_texture().expect("fresh output tex"));

        assert_eq!(
            cut_rgba, fresh_rgba,
            "camera-cut reset_temporal_history must match a fresh RayPipeline bit-for-bit"
        );
        println!(
            "[REAL-VIDEO TEMPORAL RESET GPU] camera_cut_vs_fresh_diff=0 bytes ({} bytes checked)",
            cut_rgba.len()
        );
    }

    #[test]
    fn real_video_post_config_from_env_wiring() {
        let dir = std::env::temp_dir().join(format!(
            "fp_g3_pixsoma_env_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let valid_path = dir.join("pixsoma_v2.bin");
        let bad_path = dir.join("bad_pixsoma_v2.bin");
        let bytes = PixSomaV2Weights::open_hdr_t4_trained().to_bytes();
        std::fs::write(&valid_path, &bytes).expect("write valid weights");
        std::fs::write(&bad_path, b"corrupt").expect("write invalid weights");

        // Unset and blank leave real-video post disabled with zero allocations.
        let unset = finalize_env_real_video_post_config(
            RealVideoPostConfig::default().load_pixsoma_weights_env_value(None),
        );
        assert!(!unset.enabled && !unset.has_active_stage() && unset.pixsoma_weights.is_none());

        let blank = finalize_env_real_video_post_config(
            RealVideoPostConfig::default()
                .load_pixsoma_weights_env_value(Some(std::ffi::OsStr::new("   "))),
        );
        assert!(!blank.enabled && !blank.has_active_stage() && blank.pixsoma_weights.is_none());

        // Invalid path/payload falls back cleanly to disabled default without panicking.
        let bad = finalize_env_real_video_post_config(
            RealVideoPostConfig::default()
                .load_pixsoma_weights_env_value(Some(bad_path.as_os_str())),
        );
        assert!(!bad.enabled && !bad.has_active_stage() && bad.pixsoma_weights.is_none());

        // Valid 5,472 B weights activate the opt-in post-lighting path.
        let loaded = finalize_env_real_video_post_config(
            RealVideoPostConfig::default()
                .load_pixsoma_weights_env_value(Some(valid_path.as_os_str())),
        );
        assert!(loaded.enabled && loaded.has_active_stage());
        assert_eq!(
            loaded.pixsoma_weights.as_ref().map(PixSomaV2Weights::to_bytes),
            Some(bytes)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_video_vram_footprint_and_collapsed_bridge_parity_gpu() {
        use super::super::denoiser::{
            PixSomaV2SurfaceCompact, SURFACE_FLAG_LOCKED_TEXT_OR_UI,
        };
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use wgpu::util::DeviceExt;

        // Legacy (pre-collapse, unconditional RealVideoPostTargets + 4-tex pixsoma_bridge_tex)
        // 1080p bridge VRAM accounting helper for apples-to-apples BEFORE vs AFTER comparison.
        let legacy_bridge_bytes = |w: u32, h: u32, has_pixsoma: bool| -> u64 {
            let px = u64::from(w) * u64::from(h);
            let q_px = u64::from(w.div_ceil(4)) * u64::from(h.div_ceil(4));
            let m_px = u64::from(w.div_ceil(8)) * u64::from(h.div_ceil(8));
            // bridge_hdr(8) + depth(4) + guide(4) + cinema_masked_hdr(8) + portrait_out(8) + camera_out(8)
            // + portrait_surfaces_buf(16) + camera mask_a(q*4) + camera mask_b(m*4)
            let targets = px * 56 + (q_px + m_px) * 4;
            // motion(8) + normal(8) + albedo_rough(8) + ui_mask(4) = 28 B/px
            let ps_bridge = if has_pixsoma { px * 28 } else { 0 };
            targets + ps_bridge
        };

        let dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (dev.device(), dev.queue()) else {
            eprintln!(
                "real_video_vram_footprint test skipped: {}",
                dev.adapter_summary()
            );
            return;
        };
        if !dev.is_hardware_accelerated() {
            return;
        }

        // 1. Default OFF must allocate 0 bytes.
        let pipe_off = RayPipeline::new();
        assert!(pipe_off.real_video_post_state.is_none());

        // 2. Measure actual 1080p VRAM breakdown across every stage combination.
        let (w_hd, h_hd) = (1920u32, 1080u32);
        let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
        let mut rv = RealVideoPostPipeState::new(device);
        let mut reset_pending = false;
        rv.ensure_core_size(device, w_hd, h_hd);

        let configs: [(&str, RealVideoPostConfig); 6] = [
            (
                "portrait_only",
                RealVideoPostConfig {
                    enabled: true,
                    portrait: Some(PortraitRealismConfig::cinema_portrait()),
                    ..RealVideoPostConfig::default()
                },
            ),
            (
                "camera_only",
                RealVideoPostConfig {
                    enabled: true,
                    camera: Some(RealVideoCameraConfig::alpine_action_60fps()),
                    ..RealVideoPostConfig::default()
                },
            ),
            (
                "cinema_only",
                RealVideoPostConfig {
                    enabled: true,
                    cinema_cartridge: Some(CinemaStockCartridge::alpine_snow_daylight()),
                    ..RealVideoPostConfig::default()
                },
            ),
            (
                "pixsoma_plus_cinema",
                RealVideoPostConfig {
                    enabled: true,
                    cinema_cartridge: Some(CinemaStockCartridge::alpine_snow_daylight()),
                    pixsoma_weights: Some(PixSomaV2Weights::open_hdr_t4_trained()),
                    ..RealVideoPostConfig::default()
                },
            ),
            ("alpine_cinema", RealVideoPostConfig::alpine_cinema()),
            (
                "full_3_stage",
                RealVideoPostConfig {
                    enabled: true,
                    camera: Some(RealVideoCameraConfig::alpine_action_60fps()),
                    portrait: Some(PortraitRealismConfig::cinema_portrait()),
                    cinema_cartridge: Some(CinemaStockCartridge::alpine_snow_daylight()),
                    clob_v2: Some(ClobV2::neutral_identity()),
                    pixsoma_weights: Some(PixSomaV2Weights::open_hdr_t4_trained()),
                    ..RealVideoPostConfig::default()
                },
            ),
        ];

        for (label, cfg) in &configs {
            rv.sync_stage_allocations(device, w_hd, h_hd, cfg, &mut reset_pending);
            let before_bridge = legacy_bridge_bytes(w_hd, h_hd, cfg.pixsoma_weights.is_some());
            let bd = rv.vram_breakdown();
            let after_bridge = bd.bridge_bytes();
            assert!(
                after_bridge < before_bridge,
                "{label}: expected bridge VRAM reduction ({after_bridge} vs {before_bridge})"
            );
            assert_eq!(bd.portrait_bytes > 0, cfg.portrait.is_some(), "{label} portrait gate");
            assert_eq!(bd.camera_bytes > 0, cfg.camera.is_some(), "{label} camera gate");
            assert_eq!(
                bd.pixsoma_ui_mask_bytes > 0,
                cfg.pixsoma_weights.is_some() || cfg.pixsoma_full_c64_weights.is_some(),
                "{label} pixsoma_ui_mask gate"
            );
            assert_eq!(bd.temporal_motion_bytes, 0, "{label} temporal default OFF");
            assert_eq!(bd.temporal_runner_bytes, 0, "{label} temporal runner default OFF");
            assert_eq!(bd.pixsoma_c64_runner_bytes, 0, "{label} c64 runner default OFF");
            let has_spare_for_ps = cfg.portrait.is_some()
                || cfg.camera.is_some()
                || (cfg.temporal_stabilizer.is_some() && cfg.pixsoma_full_c64_weights.is_none());
            let need_standalone_cine = cfg.pixsoma_weights.is_none()
                && (cfg.cinema_cartridge.is_some() || cfg.clob_v2.is_some());
            let need_mask_tex = (cfg.pixsoma_weights.is_some() && !has_spare_for_ps)
                || (need_standalone_cine
                    && (cfg.portrait.is_some()
                        || cfg.camera.is_some()
                        || cfg.temporal_stabilizer.is_some()
                        || cfg.pixsoma_full_c64_weights.is_some()));
            assert_eq!(bd.cinema_mask_bytes > 0, need_mask_tex, "{label} cinema_mask gate");
            println!(
                "[RV VRAM 1080p] {label:20} | bridge BEFORE={:6.2} MiB ({before_bridge} B) -> AFTER={:6.2} MiB ({after_bridge} B) | saved={:6.2} MiB ({:+.1}%) | core={:.2} port={:.2} cam={:.2} cmask={:.2} uimask={:.2}",
                mib(before_bridge),
                mib(after_bridge),
                mib(before_bridge - after_bridge),
                -((before_bridge - after_bridge) as f64) * 100.0 / (before_bridge as f64),
                mib(bd.bridge_core_bytes),
                mib(bd.portrait_bytes),
                mib(bd.camera_bytes),
                mib(bd.cinema_mask_bytes),
                mib(bd.pixsoma_ui_mask_bytes),
            );
        }

        // Verify PixSomaV2GpuRunner::new_external() skips full-res internal Rgba16F HDR tex
        // AND FusedPixSomaCineGpuRunner::new_external() skips full-res depth/mask/readback
        // (-17.80 MiB at 1080p: 31.66 MiB -> 13.86 MiB)!
        let ps_weights = PixSomaV2Weights::open_hdr_t4_trained();
        let ps_ext = PixSomaV2GpuRunner::new_external(
            device,
            w_hd,
            h_hd,
            &ps_weights,
            PixSomaV2Scale::Quarter,
        );
        assert_eq!(ps_ext.has_internal_fullres_hdr(), (false, false));
        let fused_int = FusedPixSomaCineGpuRunner::new(device, queue, w_hd, h_hd);
        let fused_ext = FusedPixSomaCineGpuRunner::new_external(device, queue, w_hd, h_hd);
        let fused_int_bytes = fused_int.resident_vram_bytes();
        let fused_ext_bytes = fused_ext.resident_vram_bytes();
        assert!(
            fused_ext_bytes < fused_int_bytes,
            "FusedPixSomaCineGpuRunner::new_external must save VRAM ({fused_ext_bytes} vs {fused_int_bytes})"
        );
        rv.sync_stage_allocations(
            device,
            w_hd,
            h_hd,
            &RealVideoPostConfig::alpine_cinema(),
            &mut reset_pending,
        );
        let alpine_after_bridge = rv.vram_breakdown().bridge_bytes();
        let alpine_before_ext_cine = alpine_after_bridge + ps_ext.resident_vram_bytes() + fused_int_bytes;
        let alpine_after_total = alpine_after_bridge + ps_ext.resident_vram_bytes() + fused_ext_bytes;
        println!(
            "[RV VRAM 1080p] alpine_cinema TOTAL | BEFORE(new)={:6.2} MiB ({alpine_before_ext_cine} B) -> AFTER(new_external)={:6.2} MiB ({alpine_after_total} B) | SAVED={:6.2} MiB ({} B) | fused={:.2}->{:.2} MiB | passes=9",
            mib(alpine_before_ext_cine),
            mib(alpine_after_total),
            mib(alpine_before_ext_cine - alpine_after_total),
            alpine_before_ext_cine - alpine_after_total,
            mib(fused_int_bytes),
            mib(fused_ext_bytes),
        );
        assert!(
            alpine_after_total < alpine_before_ext_cine,
            "alpine_cinema total VRAM must drop ({alpine_after_total} vs {alpine_before_ext_cine})"
        );

        // Verify TemporalCinemaStabilizerGpuRunner::new_external() skips full-res hdr_in, motion,
        // and lazy readback staging at 1080p for both alpine_cinema+temporal and full_3_stage+temporal!
        let temp_int = TemporalCinemaStabilizerGpuRunner::new(device, queue, w_hd, h_hd);
        let temp_ext = TemporalCinemaStabilizerGpuRunner::new_external(device, queue, w_hd, h_hd);
        let temp_int_bytes = temp_int.resident_vram_bytes();
        let temp_ext_bytes = temp_ext.resident_vram_bytes();
        assert!(
            temp_ext_bytes < temp_int_bytes,
            "TemporalCinemaStabilizerGpuRunner::new_external must save VRAM ({temp_ext_bytes} vs {temp_int_bytes})"
        );

        let alpine_temp_cfg = RealVideoPostConfig {
            temporal_stabilizer: Some(TemporalCinemaConfig::default()),
            ..RealVideoPostConfig::alpine_cinema()
        };
        rv.sync_stage_allocations(device, w_hd, h_hd, &alpine_temp_cfg, &mut reset_pending);
        let alpine_temp_bridge = rv.vram_breakdown().bridge_bytes();
        let alpine_temp_before =
            alpine_temp_bridge + ps_ext.resident_vram_bytes() + fused_int_bytes + temp_int_bytes;
        let alpine_temp_after =
            alpine_temp_bridge + ps_ext.resident_vram_bytes() + fused_ext_bytes + temp_ext_bytes;
        println!(
            "[RV VRAM 1080p] alpine_cinema+TAA   | BEFORE(new)={:6.2} MiB ({alpine_temp_before} B) -> AFTER(new_external)={:6.2} MiB ({alpine_temp_after} B) | SAVED={:6.2} MiB ({} B) | temporal={:.2}->{:.2} MiB",
            mib(alpine_temp_before),
            mib(alpine_temp_after),
            mib(alpine_temp_before - alpine_temp_after),
            alpine_temp_before - alpine_temp_after,
            mib(temp_int_bytes),
            mib(temp_ext_bytes),
        );
        assert!(alpine_temp_after < alpine_temp_before);

        let full_3_cfg = RealVideoPostConfig {
            enabled: true,
            camera: Some(RealVideoCameraConfig::alpine_action_60fps()),
            portrait: Some(PortraitRealismConfig::cinema_portrait()),
            cinema_cartridge: Some(CinemaStockCartridge::alpine_snow_daylight()),
            clob_v2: Some(ClobV2::neutral_identity()),
            pixsoma_weights: Some(PixSomaV2Weights::open_hdr_t4_trained()),
            ..RealVideoPostConfig::default()
        };
        rv.sync_stage_allocations(device, w_hd, h_hd, &full_3_cfg, &mut reset_pending);
        let full_3_bridge = rv.vram_breakdown().bridge_bytes();
        let full_3_before = full_3_bridge + ps_ext.resident_vram_bytes() + fused_int_bytes;
        let full_3_after = full_3_bridge + ps_ext.resident_vram_bytes() + fused_ext_bytes;
        println!(
            "[RV VRAM 1080p] full_3_stage TOTAL  | BEFORE(new)={:6.2} MiB ({full_3_before} B) -> AFTER(new_external)={:6.2} MiB ({full_3_after} B) | SAVED={:6.2} MiB ({} B) | fused={:.2}->{:.2} MiB",
            mib(full_3_before),
            mib(full_3_after),
            mib(full_3_before - full_3_after),
            full_3_before - full_3_after,
            mib(fused_int_bytes),
            mib(fused_ext_bytes),
        );
        assert!(full_3_after < full_3_before);

        let full_3_temp_cfg = RealVideoPostConfig {
            temporal_stabilizer: Some(TemporalCinemaConfig::default()),
            ..full_3_cfg
        };
        rv.sync_stage_allocations(device, w_hd, h_hd, &full_3_temp_cfg, &mut reset_pending);
        let full_3_temp_bridge = rv.vram_breakdown().bridge_bytes();
        let full_3_temp_before =
            full_3_temp_bridge + ps_ext.resident_vram_bytes() + fused_int_bytes + temp_int_bytes;
        let full_3_temp_after =
            full_3_temp_bridge + ps_ext.resident_vram_bytes() + fused_ext_bytes + temp_ext_bytes;
        println!(
            "[RV VRAM 1080p] full_3_stage+TAA    | BEFORE(new)={:6.2} MiB ({full_3_temp_before} B) -> AFTER(new_external)={:6.2} MiB ({full_3_temp_after} B) | SAVED={:6.2} MiB ({} B) | temporal={:.2}->{:.2} MiB",
            mib(full_3_temp_before),
            mib(full_3_temp_after),
            mib(full_3_temp_before - full_3_temp_after),
            full_3_temp_before - full_3_temp_after,
            mib(temp_int_bytes),
            mib(temp_ext_bytes),
        );
        assert!(full_3_temp_after < full_3_temp_before);

        drop(temp_int);
        drop(temp_ext);
        drop(fused_int);
        drop(fused_ext);
        drop(ps_ext);
        drop(rv);

        // 3. Direct PixSomaV2SurfaceCompact packing parity (collapsed Pass 1 vs CPU reference).
        let (w, h) = (32u32, 24u32);
        let n_px = (w * h) as usize;
        let mut cam =
            PerspectiveCamera3D::new(Vec3::new(0.0, 1.0, 4.0), 50.0, w as f32 / h as f32);
        cam.look_at(Vec3::new(0.0, 0.5, -1.0), Vec3::Y);
        let wall = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, 0.5, -1.2))
                * Mat4::from_scale(Vec3::new(4.0, 3.0, 0.3)),
            [0.65, 0.45, 0.30, 1.0],
            0.35,
            0.0,
        );
        let items = vec![wall];
        let mut surfaces = build_raycast_surfaces_for_items(&cam, w, h, &items);
        let mut locked_count = 0usize;
        for (i, s) in surfaces.iter_mut().enumerate() {
            s.motion_flags_id[0] = ((i % 7) as f32) - 3.0;
            s.motion_flags_id[1] = (((i / 7) % 5) as f32) - 2.0;
            if i < 16 {
                let flags = s.motion_flags_id[2].to_bits() | SURFACE_FLAG_LOCKED_TEXT_OR_UI;
                s.motion_flags_id[2] = f32::from_bits(flags);
                locked_count += 1;
            }
        }
        assert_eq!(locked_count, 16);

        let full_surface_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rv_par_surf"),
            contents: bytemuck::cast_slice(&surfaces),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let full_decal_surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rv_par_decal"),
            contents: &vec![0u8; n_px * 64],
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hdr_bytes = (n_px * 16) as u64;
        let full_hdr_stor_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rv_par_hdr"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let final_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rv_par_final_tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let final_view = final_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut input = UnifiedRenderFrameInput::new(w, h, cam);
        input.draw_items = items;
        input.lights = vec![ClusteredLight3D::directional(
            Vec3::new(-0.35, -0.65, -0.65).normalize().to_array(),
            [1.0, 0.96, 0.90],
            6.0,
            false,
        )];
        let mut cfg = UnifiedPipelineConfig::default();
        cfg.enable_occlusion_culling = false;
        cfg.enable_decals = false;
        cfg.enable_ssgi = false;
        cfg.enable_ssr = false;
        cfg.enable_sss = false;
        cfg.enable_volumetric_fog = false;
        cfg.enable_taa = false;
        cfg.scene.gi.ambient_energy = 0.1;
        cfg.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            enable_restir_di: true,
            enable_rt_gi_bounce: false,
            enable_foreplay_denoiser: false,
            enable_foreplay_sr: false,
            trace_resolution_scale: 1.0,
            backend: RayBackendKind::ComputeCwbvh8,
            ..Default::default()
        };
        input.config = cfg;

        let mut pipe = RayPipeline::new();
        pipe.set_real_video_post_config(RealVideoPostConfig::alpine_cinema());
        let step_out = pipe
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0xABCD_0001,
                0xABCD_0002,
            )
            .expect("collapsed alpine_cinema step");
        assert!(step_out.real_video_post_dispatched);
        let ps_runner = pipe
            .real_video_post_state
            .as_ref()
            .and_then(|s| s.pixsoma_runner.as_ref())
            .expect("pixsoma_runner present");
        assert_eq!(ps_runner.has_internal_fullres_hdr(), (false, false));
        assert_eq!(ps_runner.surfaces_buffer().size(), (n_px * 16) as u64);

        // Read back directly-packed PixSomaV2SurfaceCompact output via a COPY_SRC test buffer
        // (PixSomaV2GpuRunner::surfaces_buffer() is STORAGE | COPY_DST without COPY_SRC).
        let readback_surf_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rv_par_sbuf_dst"),
            size: (n_px * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rv_par_sbuf_rb"),
            size: readback_surf_buf.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        {
            let rv_st = pipe
                .real_video_post_state
                .as_ref()
                .expect("real_video_post_state present");
            let core = rv_st.core_targets.as_ref().expect("core_targets present");
            let ui_mask = rv_st.pixsoma_ui_mask.as_ref().expect("ui_mask present");
            let cam_right = (cam.rotation * Vec3::X).normalize();
            let cam_up = (cam.rotation * Vec3::Y).normalize();
            let cam_fwd_u = (cam.rotation * Vec3::NEG_Z).normalize();
            let bu = RealVideoBridgeUniforms {
                dims: [
                    w,
                    h,
                    BRIDGE_FLAG_WRITE_PIXSOMA
                        | BRIDGE_FLAG_WRITE_DEPTH
                        | BRIDGE_FLAG_WRITE_UI_MASK,
                    0,
                ],
                cam_origin: [cam.position.x, cam.position.y, cam.position.z, 0.0],
                cam_right: [cam_right.x, cam_right.y, cam_right.z, 0.0],
                cam_up: [cam_up.x, cam_up.y, cam_up.z, 0.0],
                cam_fwd: [cam_fwd_u.x, cam_fwd_u.y, cam_fwd_u.z, 0.0],
            };
            queue.write_buffer(&rv_st.bridge_u_buf, 0, bytemuck::bytes_of(&bu));
            let depth_v = core
                .bridge_depth_view
                .as_ref()
                .unwrap_or(&rv_st.dummy_depth_view);
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rv_par_bridge_bg"),
                layout: &rv_st.bridge_a_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: rv_st.bridge_u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: full_hdr_stor_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: full_surface_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&core.bridge_hdr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(depth_v),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&rv_st.dummy_guide_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: rv_st.dummy_portrait_surfaces_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: readback_surf_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(&ui_mask.ui_mask_view),
                    },
                ],
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rv_par_sbuf_enc"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rv_par_bridge_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&rv_st.bridge_a_pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            }
            enc.copy_buffer_to_buffer(&readback_surf_buf, 0, &rb, 0, readback_surf_buf.size());
            queue.submit(Some(enc.finish()));
        }
        let packed: Vec<PixSomaV2SurfaceCompact> =
            readback_mapped_pod_vec(device, &rb, rb.size(), "rv_sbuf_rb")
                .expect("rv_sbuf_rb readback");
        assert_eq!(packed.len(), n_px);

        let f16_to_f32 = |bits: u16| -> f32 {
            let s = u32::from(bits & 0x8000) << 16;
            let e = u32::from((bits >> 10) & 0x1F);
            let m = u32::from(bits & 0x03FF);
            if e == 0 {
                let mag = (m as f32) * 5.960_464_5e-8;
                if s != 0 { -mag } else { mag }
            } else if e == 31 {
                f32::NAN
            } else {
                f32::from_bits(s | ((e + 112) << 23) | (m << 13))
            }
        };
        let cam_fwd = (cam.rotation * Vec3::NEG_Z).normalize();
        let mut max_depth_err = 0.0f32;
        let mut max_mot_err = 0.0f32;
        let mut locked_flag_ok = 0usize;
        for (i, (surf, cp)) in surfaces.iter().zip(packed.iter()).enumerate() {
            let depth_f16 = (cp.depth_flags_rough & 0xFFFF) as u16;
            let flags = (cp.depth_flags_rough >> 16) & 0x0FFF;
            let rough4 = cp.depth_flags_rough >> 28;
            let decoded_d = f16_to_f32(depth_f16);
            assert!(decoded_d.is_finite(), "pixel {i} non-finite depth");

            let expected_z = if surf.pos_depth[3] >= 0.0 {
                let p = Vec3::new(surf.pos_depth[0], surf.pos_depth[1], surf.pos_depth[2]);
                let z = (p - cam.position).dot(cam_fwd);
                if z > 0.0 { z.clamp(1e-4, 65000.0) } else { -1.0 }
            } else {
                -1.0
            };
            max_depth_err = max_depth_err.max((decoded_d - expected_z).abs());

            let mx = f16_to_f32((cp.motion_f16x2 & 0xFFFF) as u16);
            let my = f16_to_f32((cp.motion_f16x2 >> 16) as u16);
            assert!(mx.is_finite() && my.is_finite(), "pixel {i} non-finite motion");
            max_mot_err = max_mot_err.max((mx - surf.motion_flags_id[0]).abs());
            max_mot_err = max_mot_err.max((my - surf.motion_flags_id[1]).abs());

            let expect_locked = (surf.motion_flags_id[2].to_bits() & SURFACE_FLAG_LOCKED_TEXT_OR_UI) != 0;
            let got_locked = (flags & SURFACE_FLAG_LOCKED_TEXT_OR_UI) != 0;
            assert_eq!(got_locked, expect_locked, "pixel {i} locked UI flag mismatch");
            if got_locked {
                locked_flag_ok += 1;
            }
            let expect_rough4 = (surf.normal_roughness[3].clamp(0.0, 1.0) * 15.0).round().min(15.0) as u32;
            assert_eq!(rough4, expect_rough4, "pixel {i} rough4 mismatch");
        }
        assert_eq!(locked_flag_ok, 16);
        assert!(max_depth_err < 0.01, "max_depth_err={max_depth_err}");
        assert!(max_mot_err < 0.01, "max_mot_err={max_mot_err}");

        // Opt-in latency gate for Apple M5 benchmarking (skipped by default).
        if let Ok(raw_budget) = std::env::var("FP_ASSERT_REAL_VIDEO_M5_MS")
            && let Ok(budget_ms) = raw_budget.parse::<f32>()
        {
            assert!(
                step_out.real_video_post_encode_ms <= budget_ms,
                "real_video_post_encode_ms {:.3} > budget {:.3}",
                step_out.real_video_post_encode_ms,
                budget_ms
            );
        }

        // Verify alpine_cinema passes collapsed: bridge(1) + camera(3) + mask_for_pixsoma(1, 0 B extra VRAM) + fused(4) = 9
        // (down from 10 after deleting WGSL_RV_RESTORE_LOCKED_UI_RGBA8 & reusing dead bridge_hdr_tex for PixSoma masking).
        let alpine_passes = step_out.real_video_post_passes_active;
        println!(
            "[RV COLLAPSED BRIDGE PARITY] alpine_passes={alpine_passes} | encode_ms={:.3} | max_depth_err={max_depth_err:.6} | max_mot_err={max_mot_err:.6} | locked_ok={locked_flag_ok}",
            step_out.real_video_post_encode_ms
        );
        assert!(
            alpine_passes <= 9,
            "expected collapsed alpine_cinema passes <= 9 (got {alpine_passes})"
        );
    }

    #[test]
    fn real_video_opt_in_temporal_and_pixsoma_c64_gpu() {
        use super::super::denoiser::SURFACE_FLAG_LOCKED_TEXT_OR_UI;
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use wgpu::util::DeviceExt;

        let dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (dev.device(), dev.queue()) else {
            eprintln!("real_video_opt_in_temporal_and_pixsoma_c64_gpu skipped: {}", dev.adapter_summary());
            return;
        };
        if !dev.is_hardware_accelerated() {
            return;
        }

        let (w, h) = (32u32, 24u32);
        let n_px = (w * h) as usize;
        let mut cam =
            PerspectiveCamera3D::new(Vec3::new(0.0, 0.8, 3.6), 50.0, w as f32 / h as f32);
        cam.look_at(Vec3::new(0.0, 0.5, -1.0), Vec3::Y);
        let wall = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, 0.5, -1.2))
                * Mat4::from_scale(Vec3::new(5.0, 4.0, 0.3)),
            [0.52, 0.36, 0.22, 1.0],
            0.55,
            0.0,
        );
        let items = vec![wall];
        let mut surfaces = build_raycast_surfaces_for_items(&cam, w, h, &items);
        let mut locked_indices = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                if (12..20).contains(&x) && (8..14).contains(&y) && surfaces[idx].pos_depth[3] >= 0.0
                {
                    let flags = surfaces[idx].motion_flags_id[2].to_bits()
                        | SURFACE_FLAG_LOCKED_TEXT_OR_UI;
                    surfaces[idx].motion_flags_id[2] = f32::from_bits(flags);
                    locked_indices.push(idx);
                }
            }
        }
        assert!(locked_indices.len() >= 16);

        let full_surface_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rv_tc64_surf"),
            contents: bytemuck::cast_slice(&surfaces),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let full_decal_surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rv_tc64_decal"),
            contents: &vec![0u8; n_px * 64],
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hdr_bytes = (n_px * 16) as u64;
        let full_hdr_stor_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rv_tc64_hdr"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let final_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rv_tc64_final"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let final_view = final_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut input = UnifiedRenderFrameInput::new(w, h, cam);
        input.draw_items = items;
        input.lights = vec![ClusteredLight3D::directional(
            Vec3::new(-0.2, -0.4, -0.85).normalize().to_array(),
            [1.0, 0.95, 0.88],
            4.0,
            false,
        )];
        let mut cfg = UnifiedPipelineConfig::default();
        cfg.enable_occlusion_culling = false;
        cfg.enable_decals = false;
        cfg.enable_ssgi = false;
        cfg.enable_ssr = false;
        cfg.enable_sss = false;
        cfg.enable_volumetric_fog = false;
        cfg.enable_taa = false;
        cfg.scene.gi.ambient_energy = 0.08;
        cfg.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            enable_restir_di: true,
            enable_rt_gi_bounce: false,
            enable_foreplay_denoiser: false,
            enable_foreplay_sr: false,
            trace_resolution_scale: 1.0,
            backend: RayBackendKind::ComputeCwbvh8,
            ..Default::default()
        };
        input.config = cfg;

        let read_tex_bytes = |tex: &wgpu::Texture, bpp: u32| -> Vec<u8> {
            let unpadded = w * bpp;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded = unpadded.div_ceil(align) * align;
            let rb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rv_tc64_rb"),
                size: u64::from(padded) * u64::from(h),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rv_tc64_rb_enc"),
            });
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &rb,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            queue.submit(Some(enc.finish()));
            let data = readback_mapped_bytes(device, &rb, rb.size(), "rv_rb")
                .expect("rv_rb readback");
            let mut out = Vec::with_capacity((unpadded * h) as usize);
            for y in 0..h as usize {
                let s = y * (padded as usize);
                out.extend_from_slice(&data[s..s + (unpadded as usize)]);
            }
            out
        };

        // 1. Opt-in TemporalCinemaStabilizerGpuRunner (M11 TAA + M13 auto-exposure) after camera
        //    (verifying PRESERVE_INPUT_ALPHA preserves depth & locked-UI sentinel through camera!).
        let temporal_cfg = RealVideoPostConfig {
            enabled: true,
            camera: Some(RealVideoCameraConfig::alpine_action_60fps()),
            temporal_stabilizer: Some(TemporalCinemaConfig::real_video_60fps()),
            ..RealVideoPostConfig::default()
        };
        let mut pipe_t = RayPipeline::new();
        pipe_t.set_real_video_post_config(temporal_cfg.clone());
        for f in 0..2 {
            input.config.scene.shadow.frame_index = f;
            let out = pipe_t
                .execute_pre_tonemap(
                    &dev,
                    device,
                    queue,
                    &input,
                    &cam,
                    [0.0, 0.0],
                    &full_surface_buf,
                    &full_decal_surf_buf,
                    &full_hdr_stor_buf,
                    &final_view,
                    0xD100_0001,
                    0xD100_0002,
                )
                .expect("temporal frame");
            assert!(out.real_video_post_dispatched);
        }
        // Camera cut reset must match a fresh RayPipeline bit-for-bit (0 B diff).
        pipe_t.reset_temporal_history();
        input.config.scene.shadow.frame_index = 0;
        pipe_t
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0xD100_0001,
                0xD100_0002,
            )
            .expect("temporal cut frame");
        let t_cut_bytes =
            read_tex_bytes(pipe_t.real_video_output_texture().expect("temporal out"), 8);
        let t_lanes: &[u16] = bytemuck::cast_slice(&t_cut_bytes);
        let t_non_finite = t_lanes.iter().filter(|&&b| (b & 0x7C00) == 0x7C00).count();
        assert_eq!(t_non_finite, 0, "temporal output must have 0 non-finite lanes");

        let mut pipe_t_fresh = RayPipeline::new();
        pipe_t_fresh.set_real_video_post_config(temporal_cfg);
        pipe_t_fresh
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0xD100_0001,
                0xD100_0002,
            )
            .expect("temporal fresh frame");
        let t_fresh_bytes = read_tex_bytes(
            pipe_t_fresh.real_video_output_texture().expect("temporal fresh out"),
            8,
        );
        let t_diff_bytes = t_cut_bytes
            .iter()
            .zip(t_fresh_bytes.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(t_diff_bytes, 0, "temporal camera-cut diff must be 0 B");

        // Verify live temporal_runner stayed on the external seam (never allocated full-res internal
        // hdr_in/motion/readback staging) and vram_breakdown() delegates to its live resident bytes.
        let t_live_bytes = pipe_t
            .real_video_post_state
            .as_ref()
            .expect("real_video_post_state active")
            .vram_breakdown()
            .temporal_runner_bytes;
        let t_legacy_bytes =
            TemporalCinemaStabilizerGpuRunner::new(device, queue, w, h).resident_vram_bytes();
        let t_ext_expected =
            TemporalCinemaStabilizerGpuRunner::new_external(device, queue, w, h)
                .resident_vram_bytes();
        assert_eq!(
            t_live_bytes, t_ext_expected,
            "live temporal_runner must stay on new_external VRAM ({t_live_bytes} vs {t_ext_expected})"
        );
        assert!(
            t_live_bytes < t_legacy_bytes,
            "live external temporal_runner must use less VRAM than new() ({t_live_bytes} vs {t_legacy_bytes})"
        );

        // 1b. Camera cut coinciding with a stage-allocation change (toggling portrait ON while
        //     retaining temporal_stabilizer) must STILL reset auto-exposure independently of
        //     external-input rebinding (0 B diff vs a fresh RayPipeline).
        let temporal_plus_portrait_cfg = RealVideoPostConfig {
            enabled: true,
            camera: Some(RealVideoCameraConfig::alpine_action_60fps()),
            portrait: Some(PortraitRealismConfig::cinema_portrait()),
            temporal_stabilizer: Some(TemporalCinemaConfig::real_video_60fps()),
            ..RealVideoPostConfig::default()
        };
        pipe_t.set_real_video_post_config(temporal_plus_portrait_cfg.clone());
        pipe_t.reset_temporal_history();
        input.config.scene.shadow.frame_index = 0;
        pipe_t
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0xD100_0001,
                0xD100_0002,
            )
            .expect("temporal rebind+cut frame");
        let t_rebind_cut_bytes = read_tex_bytes(
            pipe_t.real_video_output_texture().expect("temporal rebind+cut out"),
            8,
        );
        let mut pipe_tp_fresh = RayPipeline::new();
        pipe_tp_fresh.set_real_video_post_config(temporal_plus_portrait_cfg);
        pipe_tp_fresh
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0xD100_0001,
                0xD100_0002,
            )
            .expect("temporal+portrait fresh frame");
        let t_tp_fresh_bytes = read_tex_bytes(
            pipe_tp_fresh
                .real_video_output_texture()
                .expect("temporal+portrait fresh out"),
            8,
        );
        let t_rebind_cut_diff = t_rebind_cut_bytes
            .iter()
            .zip(t_tp_fresh_bytes.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            t_rebind_cut_diff, 0,
            "temporal exposure reset must still apply when coinciding with stage rebind"
        );

        // 2. Opt-in PixSomaFullC64GpuRunner (CT12-B strip-windowed f16).
        let c64_cfg = RealVideoPostConfig {
            enabled: true,
            pixsoma_full_c64_weights: Some(PixSomaFullC64Weights::deterministic_test_baseline()),
            ..RealVideoPostConfig::default()
        };
        let mut pipe_c64 = RayPipeline::new();
        pipe_c64.set_real_video_post_config(c64_cfg.clone());
        for f in 0..2 {
            input.config.scene.shadow.frame_index = f;
            let out = pipe_c64
                .execute_pre_tonemap(
                    &dev,
                    device,
                    queue,
                    &input,
                    &cam,
                    [0.0, 0.0],
                    &full_surface_buf,
                    &full_decal_surf_buf,
                    &full_hdr_stor_buf,
                    &final_view,
                    0xD200_0001,
                    0xD200_0002,
                )
                .expect("c64 frame");
            assert!(out.real_video_post_dispatched);
        }
        pipe_c64.reset_temporal_history();
        input.config.scene.shadow.frame_index = 0;
        pipe_c64
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0xD200_0001,
                0xD200_0002,
            )
            .expect("c64 cut frame");
        let c64_cut_bytes =
            read_tex_bytes(pipe_c64.real_video_output_texture().expect("c64 out"), 8);
        let c64_lanes: &[u16] = bytemuck::cast_slice(&c64_cut_bytes);
        let c64_non_finite = c64_lanes.iter().filter(|&&b| (b & 0x7C00) == 0x7C00).count();
        assert_eq!(c64_non_finite, 0, "c64 output must have 0 non-finite lanes");

        let mut pipe_c64_fresh = RayPipeline::new();
        pipe_c64_fresh.set_real_video_post_config(c64_cfg);
        pipe_c64_fresh
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0xD200_0001,
                0xD200_0002,
            )
            .expect("c64 fresh frame");
        let c64_fresh_bytes = read_tex_bytes(
            pipe_c64_fresh.real_video_output_texture().expect("c64 fresh out"),
            8,
        );
        let c64_diff_bytes = c64_cut_bytes
            .iter()
            .zip(c64_fresh_bytes.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(c64_diff_bytes, 0, "c64 camera-cut diff must be 0 B");

        println!(
            "[RV OPT-IN TEMPORAL + C64 GPU] temporal: non_finite={t_non_finite} cut_diff={t_diff_bytes} B | c64: non_finite={c64_non_finite} cut_diff={c64_diff_bytes} B"
        );
    }

    #[test]
    fn real_video_readback_idle_safe_error_paths_never_deadlock_or_unmap_unmapped() {
        use std::cell::Cell;

        // 1. Poll Ok + Map Ok -> reads payload and unmaps exactly once.
        let unmaps = Cell::new(0u32);
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(Ok(())).unwrap();
        let val = complete_mapped_read(
            "ok_case",
            Ok::<(), &str>(()),
            rx,
            || unmaps.set(unmaps.get() + 1),
            || Ok(42u32),
        )
        .expect("ok readback must succeed");
        assert_eq!(val, 42);
        assert_eq!(unmaps.get(), 1);

        // 2. Poll Ok + Map Ok + read_mapped Err -> still unmaps exactly once.
        let unmaps = Cell::new(0u32);
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(Ok(())).unwrap();
        let err = complete_mapped_read::<(), _, &str, u32, _>(
            "read_err",
            Ok(()),
            rx,
            || unmaps.set(unmaps.get() + 1),
            || Err(RenderHardwareError::Execution("bad range".into())),
        )
        .unwrap_err();
        assert!(format!("{err}").contains("bad range"));
        assert_eq!(unmaps.get(), 1);

        // 3. Poll Ok + Map Err(BufferAsyncError) -> MUST NOT unmap (wgpu 30 Idle-safe).
        let unmaps = Cell::new(0u32);
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(Err(wgpu::BufferAsyncError)).unwrap();
        let err = complete_mapped_read::<(), _, &str, u32, _>(
            "map_err",
            Ok(()),
            rx,
            || unmaps.set(unmaps.get() + 1),
            || Ok(0),
        )
        .unwrap_err();
        assert!(format!("{err}").contains("map_err map"));
        assert_eq!(unmaps.get(), 0);

        // 4. Poll Ok + disconnected sender -> MUST NOT unmap or panic.
        let unmaps = Cell::new(0u32);
        let (tx, rx) = std::sync::mpsc::channel();
        drop(tx);
        let err = complete_mapped_read::<(), _, &str, u32, _>(
            "recv_disc",
            Ok(()),
            rx,
            || unmaps.set(unmaps.get() + 1),
            || Ok(0),
        )
        .unwrap_err();
        assert!(format!("{err}").contains("recv_disc recv"));
        assert_eq!(unmaps.get(), 0);

        // 5. Poll Err + callback never fired (tx still alive) -> MUST NOT block/deadlock or unmap.
        let unmaps = Cell::new(0u32);
        let (_tx_alive, rx) = std::sync::mpsc::channel();
        let err = complete_mapped_read::<(), _, &str, u32, _>(
            "poll_err_empty",
            Err("device lost"),
            rx,
            || unmaps.set(unmaps.get() + 1),
            || Ok(0),
        )
        .unwrap_err();
        assert!(format!("{err}").contains("poll_err_empty poll"));
        assert_eq!(unmaps.get(), 0);

        // 6. Poll Err + callback already delivered Err(BufferAsyncError) -> MUST NOT unmap.
        let unmaps = Cell::new(0u32);
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(Err(wgpu::BufferAsyncError)).unwrap();
        let err = complete_mapped_read::<(), _, &str, u32, _>(
            "poll_err_map_err",
            Err("timeout"),
            rx,
            || unmaps.set(unmaps.get() + 1),
            || Ok(0),
        )
        .unwrap_err();
        assert!(format!("{err}").contains("poll_err_map_err poll"));
        assert_eq!(unmaps.get(), 0);

        // 7. Poll Err + callback already delivered Ok(()) -> unmaps once to avoid leaking mapped state.
        let unmaps = Cell::new(0u32);
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(Ok(())).unwrap();
        let err = complete_mapped_read::<(), _, &str, u32, _>(
            "poll_err_already_mapped",
            Err("late poll error"),
            rx,
            || unmaps.set(unmaps.get() + 1),
            || Ok(0),
        )
        .unwrap_err();
        assert!(format!("{err}").contains("poll_err_already_mapped poll"));
        assert_eq!(unmaps.get(), 1);

        // 8. Alignment-safe Pod copy: unaligned sub-slice succeeds, non-multiple length errors cleanly.
        let mut raw = vec![0u8; 13];
        raw[1..5].copy_from_slice(&1.25f32.to_ne_bytes());
        raw[5..9].copy_from_slice(&(-3.5f32).to_ne_bytes());
        let unaligned: Vec<f32> =
            copy_pod_slice_checked("unaligned_f32", &raw[1..9]).expect("unaligned copy");
        assert_eq!(unaligned, vec![1.25f32, -3.5f32]);
        let bad_len = copy_pod_slice_checked::<f32>("odd_len", &raw[0..3]).unwrap_err();
        assert!(format!("{bad_len}").contains("not a multiple of element size"));
    }
}
