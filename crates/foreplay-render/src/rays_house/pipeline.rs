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
use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_core::causal_field::{ClusterProjectionDelta, WorldFieldCell32};

use crate::PerspectiveCamera3D;
use crate::arbor_nanite_gpu::SoftwareOmm64;
use crate::clustered_lighting::ClusteredLight3D;
use crate::gaussian_causal_splats::RelightableCausalSplat48;
use crate::gpu_pathtracer::{GpuPathCamera, GpuPathTriangle};
use crate::gpu_scratch::{
    ComputeBinding, FNV1A_64_OFFSET, GpuAllocMetrics, GpuBufferPool, bgl_buffer,
    create_compute_bgl, fnv1a_bytes, fnv1a_mix_u64,
};
use crate::gpu_visbuf_3dgs_sr::{ForeplaySrConfig, ForeplaySrUpscaler};
use crate::hybrid_rt_gi::{ContactShadowSdfPass, GpuSdfOccluder};
use crate::lumen_zero::{LumenZeroConfig, RadianceCascadeTier};
use crate::neural_wavelet_gi::WaveletShCoeff16;
use crate::occlusion_cull::Occluder3D;
use crate::sexos_gpu::Cwbvh8Node;
use crate::unified_pipeline::{UnifiedRayConfig, UnifiedRenderFrameInput};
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
    ForeplayDenoiserWeights, QuantizedConv3x3UniformWeights, ReflectanceTable16x16,
    ShortLongLayerState, TemporalMemory8Ch, WGSL_FOREPLAY_DENOISER_FUSED_TEMP_SPATIAL,
    WGSL_FOREPLAY_DENOISER_TEMPORAL_COMPUTE, WGSL_FOREPLAY_DENOISER_UNET_COMPUTE,
};
use super::haar_nrc::{
    HaarNrcEngine, HaarNrcUniforms, NRC_LEVEL_CAPACITY, NrcQueryVertex, NrcTrainingSample,
    WGSL_HAAR_NRC_INFER_COMPUTE, WGSL_HAAR_NRC_TRAIN_COMPUTE, pack_mlp_fp16,
};
use super::handle_table::{GpuHandle, PersistentBindTable, ResourceKind};
use super::light_tree::{
    LightTree, LightTreeNode, WGSL_LIGHT_TREE_LEAVES_COMPUTE, WGSL_LIGHT_TREE_LEVELS_COMPUTE,
};
use super::pathtracing_turbo::{
    PathTracingTurbo, TurboPtConfig, TurboPtIndirectBuffers, TurboPtIndirectCompactor,
    TurboPtStats, WGSL_TURBO_PT_TRACE_COMPUTE, build_turbo_bvh2, build_turbo_light_cdf,
};
use super::sasos_world_slab::DemandPagedRayFaultRing;
use super::scene_contract::{
    ContractLightEntry, ContractMeshAsset, GPU_INSTANCE_MOVING_CASTER, GpuInstanceRecord,
    GpuMaterialDesc, GpuSceneContract, GpuSceneSnapshot, INVALID_LIGHT_SLOT, InstanceId, LightId,
    MaterialId, MeshId, SceneDirtyState,
};
use super::soma_fwht_kivi::temporal_surface_memory_bytes;
use super::soma_had8_nrc::{Had8BasisAtom, Had8ZoState, step_adasign_had8_cpu};
use super::soma_hologram_rt::{
    DEFAULT_HOLO_CELL_SIZE_M, HandbookOccluder, HoloBakeSample, HoloRecallResult,
    HolographicEgmLobe16KPackedF16, ShadowHandbookTable, SurpriseGateCritic,
};
use super::soma_jepa_causal::{
    MULTI_RES_V2_CELL_SIZES_M, MultiResHoloGrid16K, MultiResHoloGridSample, WelfordSurpriseGate,
};
use super::soma_looped_cfg_denoise::{
    LOOPED_CFG_DEFAULT_HDR_CAP, LOOPED_CFG_DEFAULT_NORMAL_POW, LOOPED_CFG_DEFAULT_PLANE_SIGMA,
    LOOPED_CFG_WORKGROUP_SHARED_BYTES, LoopedCfgUniforms,
};
use super::soma_procrustes_delta::{
    PROCRUSTES_DELTA_TILE44_BYTES, ProcrustesGauge8, fit_procrustes_gauge8, procrustes_4k_bytes,
};
use super::soma_xnor_cull::{XnorDesc32, xnor_prefilter_top_k_32};
use super::volumetric_plumes::{
    VolumetricPlume64, VolumetricPlumeCompositor, VolumetricPlumeUniforms,
};
use super::{
    DenoiserGuideAux, INSTANCE_FLAG_GLASS_OR_WATER, INSTANCE_FLAG_LEANS, INSTANCE_FLAG_NONE,
    RayBackendKind, RaysHouseLight, RaysHouseSurface,
};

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

/// Default translation distance threshold (meters) for automatic camera-cut invalidation.
pub const DEFAULT_CAMERA_CUT_DIST_M: f32 = 2.0;
/// Default cosine-angle threshold for automatic camera-cut invalidation (`~45 deg`).
pub const DEFAULT_CAMERA_CUT_COS_ANGLE: f32 = 0.707_106_77;

/// Detect a hard camera cut (teleport or snap turn) between consecutive frames.
///
/// Returns `true` when either the camera origin jumps by at least `dist_thresh_m`,
/// the camera forward direction turns past `cos_angle_thresh`, or any camera component
/// is non-finite.
#[must_use]
pub fn detect_camera_cut(
    prev: &PerspectiveCamera3D,
    curr: &PerspectiveCamera3D,
    dist_thresh_m: f32,
    cos_angle_thresh: f32,
) -> bool {
    if !prev.position.is_finite() || !curr.position.is_finite() {
        return true;
    }
    let dist_thresh = dist_thresh_m.max(0.0);
    if prev.position.distance_squared(curr.position) >= dist_thresh * dist_thresh {
        return true;
    }
    let prev_fwd = (prev.rotation * Vec3::NEG_Z).normalize_or_zero();
    let curr_fwd = (curr.rotation * Vec3::NEG_Z).normalize_or_zero();
    if prev_fwd.length_squared() < 1e-6 || curr_fwd.length_squared() < 1e-6 {
        return true;
    }
    prev_fwd.dot(curr_fwd) < cos_angle_thresh
}

/// Exact 0-frame multiplicative dimmer/switch reweighting for temporal GI/lighting history.
///
/// Scales accumulated history radiance `history_rgb` by the analytic light-luminance ratio
/// weighted by `dominant_share` (`r` clamped to `[0, 1]`):
/// `H' = H * ((1 - r) + r * E_t / max(E_{t-1}, eps))`
///
/// Non-finite inputs are sanitized and outputs are clamped to finite non-negative values so
/// dimmer snaps, light switches, or near-zero previous luminances never inject NaN/Inf.
#[must_use]
pub fn analytic_light_ratio_reweight(
    history_rgb: [f32; 3],
    prev_light_luma: f32,
    curr_light_luma: f32,
    dominant_share: f32,
) -> [f32; 3] {
    const EPS: f32 = 1e-6;
    const MAX_RATIO: f32 = 1_000.0;

    let r = if dominant_share.is_finite() {
        dominant_share.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let prev_e = if prev_light_luma.is_finite() {
        prev_light_luma.max(EPS)
    } else {
        EPS
    };
    let curr_e = if curr_light_luma.is_finite() {
        curr_light_luma.max(0.0)
    } else {
        0.0
    };
    let ratio = (curr_e / prev_e).clamp(0.0, MAX_RATIO);
    let scale = ((1.0 - r) + r * ratio).max(0.0);

    let scale_ch = |c: f32| -> f32 {
        if c.is_finite() {
            let v = c.max(0.0) * scale;
            if v.is_finite() { v } else { 0.0 }
        } else {
            0.0
        }
    };

    [
        scale_ch(history_rgb[0]),
        scale_ch(history_rgb[1]),
        scale_ch(history_rgb[2]),
    ]
}

/// Compact 16-byte previous-frame surface record for ReSTIR DI temporal reuse.
///
/// Replaces a full 64-byte [`RaysHouseSurface`] copy per pixel (`4x` VRAM and write-BW reduction):
/// temporal validation only reads linear depth, surface normal (octahedral `snorm16x2`), and
/// instance ID.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct PackedPrevSurface16 {
    pub depth: f32,
    pub normal_oct: u32,
    pub instance_id: f32,
    pub pad: u32,
}

const _: () = assert!(std::mem::size_of::<PackedPrevSurface16>() == 16);

/// Compact 32-byte 1-bounce GI hit record replacing 64-byte [`RayHitResult`] inside `pipeline.rs`.
///
/// Preserves exact `f32` world hit position & distance `t`, octahedral `snorm16x2` normal,
/// `fp16` albedo & roughness, and shared-exponent `rgb9e5` HDR emissive radiance (`[0, 65408]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct PackedBounceHit32 {
    pub pos_t: [f32; 4],
    pub normal_oct: u32,
    pub albedo_rg: u32,
    pub albedo_b_rough: u32,
    pub emissive_rgb9e5: u32,
}

const _: () = assert!(std::mem::size_of::<PackedBounceHit32>() == 32);

/// Exact per-buffer and aggregate trace-resolution VRAM budget for [`RayPipeline`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RaysHouseVramReport {
    pub output_width: u32,
    pub output_height: u32,
    pub trace_width: u32,
    pub trace_height: u32,
    pub effective_scale: f32,
    pub auto_clamped_to_128mib: bool,
    pub use_sr: bool,
    pub trace_surf_bytes: u64,
    pub prev_surf_bytes: u64,
    pub trace_mv_bytes: u64,
    pub denoiser_guide_bytes: u64,
    pub denoiser_in_bytes: u64,
    pub trace_hdr_bytes: u64,
    pub di_reservoirs_bytes: u64,
    pub denoiser_mem8_bytes: u64,
    pub denoiser_state_bytes: u64,
    pub nrc_out_bytes: u64,
    pub nrc_samples_bytes: u64,
    /// Shared transient slot `rh_scratch_a` (`bounce_hits` / `denoised_fp16` / `soma_queries`).
    pub scratch_a_bytes: u64,
    /// Shared transient slot `rh_scratch_b` (`nrc_queries` / `react_detail` / `turbo_fallback`).
    pub scratch_b_bytes: u64,
    pub soma_aux_bytes: u64,
    pub total_bytes: u64,
    pub max_single_binding_bytes: u64,
    pub baseline_unoptimized_bytes: u64,
    pub fits_128mib_per_binding: bool,
}

impl RaysHouseVramReport {
    /// Total allocated trace-resolution VRAM in MiB (`bytes / 1024^2`).
    #[must_use]
    pub fn total_mb(&self) -> f64 {
        (self.total_bytes as f64) / (1024.0 * 1024.0)
    }

    /// Baseline unoptimized trace-resolution VRAM in MiB (`bytes / 1024^2`).
    #[must_use]
    pub fn baseline_mb(&self) -> f64 {
        (self.baseline_unoptimized_bytes as f64) / (1024.0 * 1024.0)
    }

    /// Exact byte savings compared to the unoptimized independent-buffer layout.
    #[must_use]
    pub fn savings_bytes(&self) -> u64 {
        self.baseline_unoptimized_bytes
            .saturating_sub(self.total_bytes)
    }

    /// Percentage reduction compared to the unoptimized independent-buffer layout.
    #[must_use]
    pub fn savings_pct(&self) -> f64 {
        if self.baseline_unoptimized_bytes == 0 {
            0.0
        } else {
            (self.savings_bytes() as f64) * 100.0 / (self.baseline_unoptimized_bytes as f64)
        }
    }
}

/// Compute safe `(trace_w, trace_h, effective_scale, auto_clamped)` guaranteeing
/// `trace_w * trace_h * size_of::<RaysHouseSurface>() <= MAX_SAFE_STORAGE_BINDING_BYTES`.
#[must_use]
pub fn clamp_trace_dims_to_storage_limit(
    width: u32,
    height: u32,
    requested_scale: f32,
    enable_sr: bool,
) -> (u32, u32, f32, bool) {
    let w = width.max(1);
    let h = height.max(1);
    let base_scale = if enable_sr {
        requested_scale.clamp(0.25, 1.0)
    } else {
        1.0
    };
    let max_pixels =
        (MAX_SAFE_STORAGE_BINDING_BYTES / (std::mem::size_of::<RaysHouseSurface>() as u64)).max(1);
    let mut tw = ((w as f32) * base_scale).round().max(1.0) as u32;
    let mut th = ((h as f32) * base_scale).round().max(1.0) as u32;
    let raw_pixels = (tw as u64) * (th as u64);
    if raw_pixels <= max_pixels {
        return (tw, th, base_scale, false);
    }
    let ratio = ((max_pixels as f64) / (raw_pixels as f64)).sqrt();
    let eff_scale = (base_scale * (ratio as f32)).clamp(0.125, 1.0);
    tw = ((w as f32) * eff_scale).floor().max(1.0) as u32;
    th = ((h as f32) * eff_scale).floor().max(1.0) as u32;
    while (tw as u64) * (th as u64) > max_pixels {
        if tw >= th && tw > 1 {
            tw -= 1;
        } else if th > 1 {
            th -= 1;
        } else {
            break;
        }
    }
    let final_scale = ((tw as f32) / (w as f32)).min((th as f32) / (h as f32));
    (tw, th, final_scale, true)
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

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct HandleTableFrameIds {
    geo_slot: u32,
    aux_slot: u32,
    out_slot: u32,
    element_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct SomaFusedUniforms {
    /// `[trace_w, trace_h, frame_index, handbook_occ_count]`
    dims_frame_occ: [u32; 4],
    /// `[cell_size_m, inv_cell_size_m, max_t, 0.0]`
    cell_params: [f32; 4],
    /// Surprise critic weights `[grad, temporal, handbook_conflict, bank_var]`
    surprise_weights: [f32; 4],
    /// `[surprise_threshold, temporal_deadzone, variance_deadzone, 0.0]`
    surprise_thresholds: [f32; 4],
    /// `xyz` = normalized direction toward primary light, `w` = `f32::from_bits(light_id)`
    light_dir_id: [f32; 4],
    /// `xyz` = linear ambient GI color (`ambient_color * ambient_energy`), `w` = fill weight
    ambient_fill: [f32; 4],
    /// `xyz` = warm 1-bounce primary light indirect estimate, `w` = `0.0`
    bounce_fill: [f32; 4],
}

/// Single fused `MultiResHoloGrid16K v2 eval + .handbook clamp + hysteretic surprise + HDR apply`
/// compute kernel (`16` px/thread = `1024` px/WG) with sky-only workgroup early-out.
///
/// Eliminates:
/// - `rh_scratch_a` full-res `64 B/px` query buffer R+W (`265.4 MiB` saved at 1080p)
/// - `rh_soma_metrics` full-res `16 B/px` buffer R+W (`66.4 MiB` saved at 1080p; replaced by
///   per-workgroup `atomic<u32>` count -> `8.1 KiB` total write at 1080p)
/// - Duplicate `rh_trace_surf` read (`132.7 MiB` saved at 1080p)
/// - Duplicate `rh_soma_out_rad` read (`33.2 MiB` saved at 1080p)
/// - 16 KiB SRAM reload on sky-only workgroups (`wg_has_geo` early-out)
/// - 2 inter-pass barriers and separate `queue.submit()`.
const WGSL_SOMA_FUSED_PACK_EVAL_APPLY: &str = r#"
struct SomaFusedUniforms {
    dims_frame_occ: vec4<u32>,
    cell_params: vec4<f32>,
    surprise_weights: vec4<f32>,
    surprise_thresholds: vec4<f32>,
    light_dir_id: vec4<f32>,
    ambient_fill: vec4<f32>,
    bounce_fill: vec4<f32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

struct HandbookOccluder {
    center_flags: vec4<f32>,
    half_extents_kind: vec4<f32>,
    axis_x_pad: vec4<f32>,
    axis_z_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SomaFusedUniforms;
@group(0) @binding(1) var<storage, read> grid_words: array<u32, 4096>;
@group(0) @binding(2) var<storage, read> handbook: array<HandbookOccluder>;
@group(0) @binding(3) var<storage, read> surfaces: array<RaysHouseSurface>;
@group(0) @binding(4) var<storage, read_write> hdr_io: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_radiance: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> out_surprise: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_wg_clamped: array<u32>;

// Exact 16 KiB workgroup-resident MultiResHoloGrid16K v2 (8,192 x f16 in 4,096 x u32).
var<workgroup> wg_grid: array<u32, 4096>;
var<workgroup> wg_clamped_count: atomic<u32>;
var<workgroup> wg_has_geo: atomic<u32>;

const OFF_VIS_SPATIAL: u32 = 0u;
const OFF_VIS_OCT: u32 = 3712u;
const OFF_GI_Y: u32 = 4048u;
const OFF_GI_CO: u32 = 5968u;
const OFF_GI_CG: u32 = 6864u;
const OFF_ROOM_TINT: u32 = 7760u;
const OFF_META: u32 = 8144u;
const META_VIS_K: u32 = 10u;
const META_VIS_LO: u32 = 11u;
const META_VIS_HI: u32 = 12u;
const META_CHROMA_EN: u32 = 13u;

fn soma_mix_u32(val: u32) -> u32 {
    var x = val;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-clamp(x, -30.0, 30.0)));
}

fn read_wg_f16(slot: u32) -> f32 {
    if (slot >= 8192u) {
        return 0.0;
    }
    let packed = wg_grid[slot >> 1u];
    let pair = unpack2x16float(packed);
    let v = select(pair.x, pair.y, (slot & 1u) != 0u);
    return select(0.0, v, is_finite_f32(v));
}

fn read_cell_size(meta_offset: u32, idx: u32) -> f32 {
    var def = 0.5;
    if (idx == 0u) { def = 4.0; }
    else if (idx == 1u) { def = 2.0; }
    else if (idx == 2u) { def = 1.0; }
    let v = read_wg_f16(OFF_META + meta_offset + idx);
    if (is_finite_f32(v) && v >= 0.05) {
        return v;
    }
    return def;
}

fn multi_res_grid_hash3(ix: i32, iy: i32, iz: i32, mask: u32, salt: u32) -> u32 {
    let h = soma_mix_u32(
        (bitcast<u32>(ix) * 73856093u)
        ^ (bitcast<u32>(iy) * 19349663u)
        ^ (bitcast<u32>(iz) * 83492791u)
        ^ salt
    );
    return h & mask;
}

fn multi_res_room_hash(room_id: u32) -> u32 {
    let h = soma_mix_u32((room_id * 0x9e3779b9u) ^ 0xa1b2c3d4u);
    return h & 127u;
}

fn eval_spatial_pyramid(pos: vec3<f32>, base_off: u32, meta_off: u32, is_gi: bool) -> f32 {
    let vis_sizes = array<u32, 4>(128u, 512u, 1024u, 2048u);
    let gi_sizes = array<u32, 4>(128u, 256u, 512u, 1024u);
    let vis_salts = array<u32, 4>(0x1011a1u, 0x2022b2u, 0x3033c3u, 0x4044d4u);
    let gi_salts = array<u32, 4>(0x7077e7u, 0x8088f8u, 0x909909u, 0xa0aa1au);

    var acc = 0.0;
    var table_off = base_off;
    for (var lvl = 0u; lvl < 4u; lvl = lvl + 1u) {
        let cell = max(read_cell_size(meta_off, lvl), 0.05);
        let gx = clamp(pos.x / cell, -1.0e6, 1.0e6);
        let gy = clamp(pos.y / cell, -1.0e6, 1.0e6);
        let gz = clamp(pos.z / cell, -1.0e6, 1.0e6);
        let bx = i32(floor(gx));
        let by = i32(floor(gy));
        let bz = i32(floor(gz));
        let fx = clamp(gx - f32(bx), 0.0, 1.0);
        let fy = clamp(gy - f32(by), 0.0, 1.0);
        let fz = clamp(gz - f32(bz), 0.0, 1.0);

        let table_sz = select(vis_sizes[lvl], gi_sizes[lvl], is_gi);
        let mask = table_sz - 1u;
        let salt = select(vis_salts[lvl], gi_salts[lvl], is_gi);
        for (var dz = 0i; dz <= 1i; dz = dz + 1i) {
            let wz = select(fz, 1.0 - fz, dz == 0i);
            for (var dy = 0i; dy <= 1i; dy = dy + 1i) {
                let wyz = select(fy, 1.0 - fy, dy == 0i) * wz;
                for (var dx = 0i; dx <= 1i; dx = dx + 1i) {
                    let wx = select(fx, 1.0 - fx, dx == 0i);
                    let slot = table_off + multi_res_grid_hash3(bx + dx, by + dy, bz + dz, mask, salt);
                    acc = acc + read_wg_f16(slot) * (wx * wyz);
                }
            }
        }
        table_off = table_off + table_sz;
    }
    return acc;
}

fn eval_chroma_pair(pos: vec3<f32>, meta_off: u32) -> vec2<f32> {
    let sizes = array<u32, 3>(128u, 256u, 512u);
    let salts = array<u32, 3>(0xb0bb2bu, 0xc0cc3cu, 0xd0dd4du);
    var co = 0.0;
    var cg = 0.0;
    var rel_off = 0u;
    for (var lvl = 0u; lvl < 3u; lvl = lvl + 1u) {
        let cell = max(read_cell_size(meta_off, lvl), 0.05);
        let gx = clamp(pos.x / cell, -1.0e6, 1.0e6);
        let gy = clamp(pos.y / cell, -1.0e6, 1.0e6);
        let gz = clamp(pos.z / cell, -1.0e6, 1.0e6);
        let bx = i32(floor(gx));
        let by = i32(floor(gy));
        let bz = i32(floor(gz));
        let fx = clamp(gx - f32(bx), 0.0, 1.0);
        let fy = clamp(gy - f32(by), 0.0, 1.0);
        let fz = clamp(gz - f32(bz), 0.0, 1.0);

        let table_sz = sizes[lvl];
        let mask = table_sz - 1u;
        let salt = salts[lvl];
        for (var dz = 0i; dz <= 1i; dz = dz + 1i) {
            let wz = select(fz, 1.0 - fz, dz == 0i);
            for (var dy = 0i; dy <= 1i; dy = dy + 1i) {
                let wyz = select(fy, 1.0 - fy, dy == 0i) * wz;
                for (var dx = 0i; dx <= 1i; dx = dx + 1i) {
                    let wx = select(fx, 1.0 - fx, dx == 0i);
                    let w = wx * wyz;
                    let h_slot = rel_off + multi_res_grid_hash3(bx + dx, by + dy, bz + dz, mask, salt);
                    co = co + read_wg_f16(OFF_GI_CO + h_slot) * w;
                    cg = cg + read_wg_f16(OFF_GI_CG + h_slot) * w;
                }
            }
        }
        rel_off = rel_off + table_sz;
    }
    return vec2<f32>(co, cg);
}

fn eval_oct_pyramid(normal: vec3<f32>) -> f32 {
    let l1 = max(abs(normal.x) + abs(normal.y) + abs(normal.z), 1e-6);
    var ox = normal.x / l1;
    var oy = normal.y / l1;
    if (normal.z < 0.0) {
        let sx = select(-1.0, 1.0, ox >= 0.0);
        let sy = select(-1.0, 1.0, oy >= 0.0);
        let tx = (1.0 - abs(oy)) * sx;
        let ty = (1.0 - abs(ox)) * sy;
        ox = tx;
        oy = ty;
    }
    let u_oct = clamp(ox * 0.5 + 0.5, 0.0, 1.0);
    let v_oct = clamp(oy * 0.5 + 0.5, 0.0, 1.0);

    let ress = array<u32, 3>(4u, 8u, 16u);
    var acc = 0.0;
    var table_off = OFF_VIS_OCT;
    for (var lvl = 0u; lvl < 3u; lvl = lvl + 1u) {
        let res = ress[lvl];
        let res_m1 = f32(res - 1u);
        let max_c = res_m1 - 1e-4;
        let gx = clamp(u_oct * res_m1, 0.0, max_c);
        let gy = clamp(v_oct * res_m1, 0.0, max_c);
        let x0 = u32(floor(gx));
        let y0 = u32(floor(gy));
        let fx = gx - f32(x0);
        let fy = gy - f32(y0);
        let x1 = min(x0 + 1u, res - 1u);
        let y1 = min(y0 + 1u, res - 1u);

        let i00 = table_off + y0 * res + x0;
        let i10 = table_off + y0 * res + x1;
        let i01 = table_off + y1 * res + x0;
        let i11 = table_off + y1 * res + x1;
        acc = acc
            + read_wg_f16(i00) * ((1.0 - fx) * (1.0 - fy))
            + read_wg_f16(i10) * (fx * (1.0 - fy))
            + read_wg_f16(i01) * ((1.0 - fx) * fy)
            + read_wg_f16(i11) * (fx * fy);
        table_off = table_off + res * res;
    }
    return acc;
}

fn intersects_occluder(occ: HandbookOccluder, origin: vec3<f32>, dir: vec3<f32>, max_t: f32) -> bool {
    let flags = bitcast<u32>(occ.center_flags.w);
    if ((flags & 1u) == 0u) {
        return false;
    }
    let kind = bitcast<u32>(occ.half_extents_kind.w);
    let center = occ.center_flags.xyz;
    let half = occ.half_extents_kind.xyz;
    var ro = origin - center;
    var rd = dir;
    if (kind == 1u) {
        let ax = occ.axis_x_pad.xyz;
        let az = occ.axis_z_pad.xyz;
        let ay_raw = cross(az, ax);
        let ay_len = length(ay_raw);
        let ay = select(vec3<f32>(0.0, 1.0, 0.0), ay_raw / ay_len, ay_len > 1e-6);
        let d = origin - center;
        ro = vec3<f32>(dot(d, ax), dot(d, ay), dot(d, az));
        rd = vec3<f32>(dot(dir, ax), dot(dir, ay), dot(dir, az));
    }

    var tmin = 0.001;
    var tmax = max_t;
    for (var axis: u32 = 0u; axis < 3u; axis = axis + 1u) {
        let o = ro[axis];
        let d = rd[axis];
        let h = half[axis];
        if (abs(d) < 1e-7) {
            if (o < -h || o > h) {
                return false;
            }
        } else {
            let inv_d = 1.0 / d;
            var t1 = (-h - o) * inv_d;
            var t2 = (h - o) * inv_d;
            if (t1 > t2) {
                let tmp = t1;
                t1 = t2;
                t2 = tmp;
            }
            tmin = max(tmin, t1);
            tmax = min(tmax, t2);
            if (tmin > tmax) {
                return false;
            }
        }
    }
    return true;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    let w = u.dims_frame_occ.x;
    let h = u.dims_frame_occ.y;
    let total_px = w * h;
    let linear_wg = wg_id.y * 256u + wg_id.x;
    let base_idx = linear_wg * 1024u;

    if (local_idx == 0u) {
        atomicStore(&wg_has_geo, 0u);
        atomicStore(&wg_clamped_count, 0u);
    }
    workgroupBarrier();

    // Sky-only workgroup early-out: skip loading all 4,096 x u32 (16 KiB) into SRAM on pure-sky tiles.
    var local_has_geo: u32 = 0u;
    for (var item: u32 = 0u; item < 16u; item = item + 1u) {
        let idx = base_idx + item * 64u + local_idx;
        if (idx >= total_px) {
            break;
        }
        if (surfaces[idx].pos_depth.w >= 0.0) {
            local_has_geo = 1u;
            break;
        }
    }
    if (local_has_geo != 0u) {
        atomicOr(&wg_has_geo, 1u);
    }
    workgroupBarrier();

    let has_geo = atomicLoad(&wg_has_geo);
    if (has_geo != 0u) {
        for (var i: u32 = local_idx; i < 4096u; i = i + 64u) {
            wg_grid[i] = grid_words[i];
        }
    }
    workgroupBarrier();

    if (has_geo == 0u) {
        for (var item: u32 = 0u; item < 16u; item = item + 1u) {
            let idx = base_idx + item * 64u + local_idx;
            if (idx >= total_px) {
                break;
            }
            out_radiance[idx] = vec4<f32>(0.0);
            out_surprise[idx] = 0u;
        }
        if (local_idx == 0u) {
            out_wg_clamped[linear_wg] = 0u;
        }
    } else {
        let frame_idx = u.dims_frame_occ.z;
        let occ_count = u.dims_frame_occ.w;
        let l_dir = u.light_dir_id.xyz;
        let l_len = length(l_dir);
        let l_unit = select(vec3<f32>(0.0), l_dir / l_len, l_len > 1e-6);
        var local_clamped: u32 = 0u;

        for (var item: u32 = 0u; item < 16u; item = item + 1u) {
            let idx = base_idx + item * 64u + local_idx;
            if (idx >= total_px) {
                break;
            }

            let surf = surfaces[idx];
            // Fast sky early-out within mixed workgroups: zero pyramid/handbook/HDR traffic.
            if (surf.pos_depth.w < 0.0) {
                out_radiance[idx] = vec4<f32>(0.0);
                out_surprise[idx] = 0u;
                continue;
            }

            let pos = surf.pos_depth.xyz;
            let safe_pos = select(
                vec3<f32>(0.0),
                pos,
                is_finite_f32(pos.x) && is_finite_f32(pos.y) && is_finite_f32(pos.z),
            );
            let normal = surf.normal_roughness.xyz;
            let n_len = length(normal);
            let n_unit = select(vec3<f32>(0.0), normal / n_len, n_len > 1e-6);

            let curr = hdr_io[idx];
            let py = idx / w;
            let px = idx - py * w;
            let rx = min(px + 1u, w - 1u);
            let dy = min(py + 1u, h - 1u);
            let s_r = surfaces[py * w + rx];
            let s_d = surfaces[dy * w + px];
            // Strictly read-only geometric depth+normal gradient (zero cross-workgroup HDR race).
            let gx = abs(max(s_r.pos_depth.w, 0.0) - surf.pos_depth.w)
                + length(s_r.normal_roughness.xyz - normal);
            let gy = abs(max(s_d.pos_depth.w, 0.0) - surf.pos_depth.w)
                + length(s_d.normal_roughness.xyz - normal);
            let grad = gx + gy;

            let prev = select(vec4<f32>(0.0, 0.0, 0.0, -1.0), out_radiance[idx], frame_idx > 0u);

            // MultiResHoloGrid16K v2 evaluation (4-level trilinear spatial vis + 3-level dense oct normal
            // + dual-logistic sharp-edge readout + 4-level GI_Y + 3-level Co/Cg chroma + room_id tint).
            let raw_id_f = surf.motion_flags_id.w;
            let room_id = select(
                0u,
                u32(max(raw_id_f, 0.0)) & 0x7fu,
                is_finite_f32(raw_id_f) && raw_id_f >= 0.0,
            );
            let vis_sp = eval_spatial_pyramid(safe_pos, OFF_VIS_SPATIAL, 2u, false);
            let vis_nr = eval_oct_pyramid(n_unit);
            let vis_k = read_wg_f16(OFF_META + META_VIS_K);
            var holo_vis = 0.0;
            if (vis_k > 0.0) {
                let vis_lo = read_wg_f16(OFF_META + META_VIS_LO);
                let vis_hi = read_wg_f16(OFF_META + META_VIS_HI);
                let p_sp = sigmoid(vis_k * vis_sp);
                var dir_v = vis_hi;
                if (vis_hi - vis_lo >= 0.05) {
                    dir_v = vis_lo + (vis_hi - vis_lo) * sigmoid(vis_nr);
                }
                holo_vis = clamp(p_sp * dir_v, 0.0, 1.0);
            } else {
                holo_vis = clamp(vis_sp * vis_nr, 0.0, 1.0);
            }

            let gi_sp = eval_spatial_pyramid(safe_pos, OFF_GI_Y, 6u, true);
            let c0 = read_wg_f16(OFF_META);
            let c1 = read_wg_f16(OFF_META + 1u);
            let vm = c0 + c1 * holo_vis;
            let scale = gi_sp * vm;
            let r_base = OFF_ROOM_TINT + multi_res_room_hash(room_id) * 3u;
            var tr = read_wg_f16(r_base);
            var tg = read_wg_f16(r_base + 1u);
            var tb = read_wg_f16(r_base + 2u);
            if (tr + tg + tb < 1e-5) {
                let r0 = OFF_ROOM_TINT + multi_res_room_hash(0u) * 3u;
                tr = read_wg_f16(r0);
                tg = read_wg_f16(r0 + 1u);
                tb = read_wg_f16(r0 + 2u);
            }
            var diff_r = tr * scale;
            var diff_g = tg * scale;
            var diff_b = tb * scale;
            if (read_wg_f16(OFF_META + META_CHROMA_EN) > 0.5) {
                let cc = eval_chroma_pair(safe_pos, 6u);
                let vm_c = max(vm, 0.05);
                let co = cc.x * vm_c;
                let cg = cc.y * vm_c;
                diff_r = diff_r + 0.5 * co - (1.0 / 3.0) * cg;
                diff_g = diff_g + (2.0 / 3.0) * cg;
                diff_b = diff_b - 0.5 * co - (1.0 / 3.0) * cg;
            }
            diff_r = max(diff_r, 0.0);
            diff_g = max(diff_g, 0.0);
            diff_b = max(diff_b, 0.0);
            // Smooth shadow-transition epistemic proxy peaking at holo_vis = 0.5.
            let edge_unc = 4.0 * holo_vis * (1.0 - holo_vis);
            let bank_var = max(edge_unc * 0.25, 0.0);

            // Tier 2: ShadowHandbookTable exact hard occlusion clamp (E_hard = infinity).
            var handbook_hit = false;
            let origin = safe_pos + n_unit * 0.01;
            for (var oi: u32 = 0u; oi < occ_count; oi = oi + 1u) {
                if (intersects_occluder(handbook[oi], origin, l_unit, u.cell_params.z)) {
                    handbook_hit = true;
                    break;
                }
            }
            let clamped_vis = select(holo_vis, 0.0, handbook_hit);
            let clamped_r = select(diff_r, 0.0, handbook_hit);
            let clamped_g = select(diff_g, 0.0, handbook_hit);
            let clamped_b = select(diff_b, 0.0, handbook_hit);

            // Tier 3: EMA-free LeJEPA SurpriseGateCritic with Schmitt-trigger hysteresis
            // (`enter = surprise_thresholds.x`, `exit = surprise_thresholds.w = cfg.theta_off`).
            // Cold-start `frame_idx == 0` uses `temporal_delta = 0.0` so we never latch all pixels ON;
            // comparing `clamped_*` to `prev` (`out_radiance`) avoids pinning `.handbook`-clamped pixels.
            var temporal_delta = 0.0;
            if (prev.w >= 0.0) {
                let dr = abs(clamped_r - prev.x);
                let dg = abs(clamped_g - prev.y);
                let db = abs(clamped_b - prev.z);
                let dv = abs(clamped_vis - prev.w);
                let raw = (dr + dg + db) * 0.33333334 + dv;
                temporal_delta = max(raw - u.surprise_thresholds.y, 0.0);
            }
            let handbook_conflict = select(0.0, abs(holo_vis - clamped_vis), handbook_hit);
            let gated_var = max(bank_var - u.surprise_thresholds.z, 0.0);
            let surprise = u.surprise_weights.x * max(grad, 0.0)
                + u.surprise_weights.y * temporal_delta
                + u.surprise_weights.z * handbook_conflict
                + u.surprise_weights.w * gated_var;
            let prev_fire = select(0u, out_surprise[idx] & 1u, frame_idx > 0u);
            let enter_thresh = u.surprise_thresholds.x;
            let exit_thresh = select(
                enter_thresh,
                min(u.surprise_thresholds.w, enter_thresh),
                u.surprise_thresholds.w > 0.0,
            );
            let active_thresh = select(enter_thresh, exit_thresh, prev_fire != 0u);
            let fire = select(0u, 1u, surprise >= active_thresh);

            out_radiance[idx] = vec4<f32>(clamped_r, clamped_g, clamped_b, clamped_vis);
            out_surprise[idx] = fire;

            let albedo = max(surf.albedo_metallic.rgb, vec3<f32>(0.0));
            let metallic = clamp(surf.albedo_metallic.a, 0.0, 1.0);
            let roughness = clamp(surf.normal_roughness.w, 0.04, 1.0);
            let hemi = 0.35 + 0.65 * clamp(n_unit.y * 0.5 + 0.5, 0.0, 1.0);
            if (handbook_hit) {
                local_clamped = local_clamped + 1u;
                // Woodshop direct-only clamp: zero leaked sun/direct holographic bounce while
                // preserving ambient, sky, and specular reflections already seeded in `curr.rgb`
                // (`rh_m1`/`rh_m2_spatial` already add `u.ambient_gi.rgb * albedo * (1.0 - metallic)`).
                hdr_io[idx] = vec4<f32>(max(curr.rgb, vec3<f32>(0.0)), curr.a);
            } else {
                // Incremental 1-bounce diffuse + specular indirect fill only: `rh_m1` /
                // `rh_m2_spatial` already seed `u.ambient_gi.rgb * albedo * (1.0 - metallic)`
                // into `curr.rgb`, so never re-add `u.ambient_fill.rgb * hemi`.
                // On sparse island bakes (`cell_params.w < 1024`), apply MultiResHoloGrid16K v2 as
                // a bounded energy-preserving ratio modulation around `bounce_fill` so unbaked hash
                // buckets never stamp dark voxel blotches over waterfalls, plunge pools, cliffs, or
                // foliage; on dense bakes subtract the already-seeded ambient term cleanly.
                let sun_wrap = clamp(dot(n_unit, l_unit) * 0.5 + 0.5, 0.15, 1.0);
                let bounce_fill = u.bounce_fill.rgb * (0.45 + 0.55 * sun_wrap);
                let holo_rgb = vec3<f32>(clamped_r, clamped_g, clamped_b);
                let holo_lum = dot(holo_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
                let bounce_lum = max(dot(bounce_fill, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-3);
                let var_conf = clamp(1.0 - edge_unc * 0.5, 0.0, 1.0);
                let energy_conf = smoothstep(0.002, 0.04, holo_lum);
                let dense_mode = u.cell_params.w >= 1024.0;
                var indirect_in = bounce_fill;
                if (dense_mode) {
                    let holo_conf = var_conf * energy_conf;
                    let holo_bounce = max(holo_rgb - u.ambient_fill.rgb * hemi, vec3<f32>(0.0));
                    indirect_in = mix(bounce_fill, holo_bounce, holo_conf);
                } else {
                    let mod_ratio = clamp(holo_lum / bounce_lum, 0.85, 1.18);
                    let sparse_w = 0.25 * var_conf * energy_conf;
                    indirect_in = bounce_fill * mix(1.0, mod_ratio, sparse_w);
                }
                let diff_gi = indirect_in * albedo * (1.0 - metallic);
                let spec_gi = indirect_in
                    * mix(vec3<f32>(0.04), albedo, metallic)
                    * (1.0 - roughness * 0.75);
                let indirect = diff_gi + spec_gi;
                hdr_io[idx] = vec4<f32>(max(curr.rgb + indirect, vec3<f32>(0.0)), curr.a);
            }
        }

        if (local_clamped > 0u) {
            atomicAdd(&wg_clamped_count, local_clamped);
        }
    }
    workgroupBarrier();
    if (has_geo != 0u && local_idx == 0u) {
        out_wg_clamped[linear_wg] = atomicLoad(&wg_clamped_count);
    }
}
"#;

// ============================================================================
// WGSL Shaders (Clean-Room, <= 8 Storage Buffers Per Stage)
// ============================================================================

const WGSL_PIPE_COMMON: &str = r#"
const INSTANCE_FLAG_LEANS: u32 = 1u;
const INSTANCE_FLAG_MOVING_CASTER: u32 = 2u;
const INSTANCE_FLAG_CUTOUT_OMM: u32 = 4u;
const INSTANCE_FLAG_GLASS_OR_WATER: u32 = 8u;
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

struct PackedPrevSurface16 {
    depth: f32,
    normal_oct: u32,
    instance_id: f32,
    pad: u32,
};

struct PackedBounceHit32 {
    pos_t: vec4<f32>,
    normal_oct: u32,
    albedo_rg: u32,
    albedo_b_rough: u32,
    emissive_rgb9e5: u32,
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

fn oct_sign_not_zero(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        select(-1.0, 1.0, v.x >= 0.0),
        select(-1.0, 1.0, v.y >= 0.0),
    );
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

fn pack_rgb9e5(rgb_in: vec3<f32>) -> u32 {
    let c = clamp(rgb_in, vec3<f32>(0.0), vec3<f32>(65408.0));
    let max_c = max(max(c.r, c.g), c.b);
    if (max_c < 1.5258789e-5) {
        return 0u;
    }
    let exp_raw = i32(floor(log2(max_c))) + 15 + 1;
    let exp_biased = clamp(exp_raw, 0, 31);
    let denom = exp2(f32(exp_biased - 15 - 9));
    let max_m = max_c / denom;
    let exp_final = select(exp_biased, min(exp_biased + 1, 31), max_m >= 512.0);
    let scale = 1.0 / exp2(f32(exp_final - 15 - 9));
    let r = min(u32(floor(c.r * scale + 0.5)), 511u);
    let g = min(u32(floor(c.g * scale + 0.5)), 511u);
    let b = min(u32(floor(c.b * scale + 0.5)), 511u);
    return r | (g << 9u) | (b << 18u) | (u32(exp_final) << 27u);
}

fn unpack_rgb9e5(packed: u32) -> vec3<f32> {
    let exp_biased = i32((packed >> 27u) & 31u);
    let scale = exp2(f32(exp_biased - 15 - 9));
    let r = f32(packed & 511u) * scale;
    let g = f32((packed >> 9u) & 511u) * scale;
    let b = f32((packed >> 18u) & 511u) * scale;
    return vec3<f32>(r, g, b);
}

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
fn trace_cwbvh8(world_ro: vec3<f32>, world_rd: vec3<f32>, t_min: f32, t_max: f32, any_hit: bool) -> TraceHitInternal {
    var best = TraceHitInternal(-1.0, 0u, 0u, 0.0, 0.0, vec3<f32>(0.0, 1.0, 0.0), 0u, 0u, vec3<f32>(0.0), vec3<f32>(0.0), 0.5);
    var best_t = t_max;
    let inst_count = u.counts.x;
    let total_nodes = u.flags_and_bvh.y;
    let total_tris = u.flags_and_bvh.z;
    let total_omm = u.flags_and_bvh.w;
    let world_inv_rd =
        1.0 / select(world_rd, vec3<f32>(1e-6), abs(world_rd) < vec3<f32>(1e-6));

    for (var ii: u32 = 0u; ii < inst_count; ii = ii + 1u) {
        let inst = instances[ii];
        if (inst.blas_node_count == 0u || inst.tri_count == 0u) {
            continue;
        }
        // Conservative world-space AABB slab cull via Arvo transform of BLAS root bounds.
        if (inst.blas_node_offset < total_nodes) {
            let root = cwbvh_nodes[inst.blas_node_offset];
            let rp = vec3<f32>(root.p_x, root.p_y, root.p_z);
            let rstep = vec3<f32>(
                bitcast<f32>((root.e_imask & 0xFFu) << 23u),
                bitcast<f32>(((root.e_imask >> 8u) & 0xFFu) << 23u),
                bitcast<f32>(((root.e_imask >> 16u) & 0xFFu) << 23u),
            );
            var lmin = rp + rstep * 255.0;
            var lmax = rp;
            var any_child = false;
            for (var cs: u32 = 0u; cs < 8u; cs = cs + 1u) {
                if (extract_byte8(root.meta_0, root.meta_1, cs) == 0u) { continue; }
                let qlo = vec3<f32>(
                    f32(extract_byte8(root.qlo_x0, root.qlo_x1, cs)),
                    f32(extract_byte8(root.qlo_y0, root.qlo_y1, cs)),
                    f32(extract_byte8(root.qlo_z0, root.qlo_z1, cs)),
                );
                let qhi = vec3<f32>(
                    f32(extract_byte8(root.qhi_x0, root.qhi_x1, cs)),
                    f32(extract_byte8(root.qhi_y0, root.qhi_y1, cs)),
                    f32(extract_byte8(root.qhi_z0, root.qhi_z1, cs)),
                );
                lmin = min(lmin, rp + qlo * rstep);
                lmax = max(lmax, rp + qhi * rstep);
                any_child = true;
            }
            if (any_child) {
                let lc = (lmin + lmax) * 0.5;
                let le = (lmax - lmin) * 0.5;
                let m = inst.local_to_world;
                let wc = xf_point(m, lc);
                let we = vec3<f32>(
                    dot(abs(m.row0.xyz), le),
                    dot(abs(m.row1.xyz), le),
                    dot(abs(m.row2.xyz), le),
                ) + vec3<f32>(1e-4);
                let w_hit = intersect_aabb_ray(world_ro, world_inv_rd, wc - we, wc + we, t_min, best_t);
                if (w_hit.y < w_hit.x) {
                    continue;
                }
            }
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
@group(0) @binding(6) var<storage, read_write> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(7) var<storage, read_write> trace_mv: array<vec2<f32>>;

"#;

const WGSL_PIPE_PREP_BODY: &str = r#"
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
    if ((u.flags_and_bvh.x & 16u) != 0u && tidx < arrayLength(&trace_mv)) {
        trace_mv[tidx] = vec2<f32>(-surf.motion_flags_id.x * scale_x, -surf.motion_flags_id.y * scale_y);
    }

    if (surf.pos_depth.w < 0.0) {
        trace_surf[tidx] = surf;
        return;
    }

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
        bitcast<f32>(inst_flags),
        inst_id_f,
    );
    trace_surf[tidx] = surf;
}
"#;

const WGSL_PIPE_BUILD_GUIDE: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(2) var<storage, read_write> guides: array<DenoiserGuideAux>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u.dims.z;
    let th = u.dims.w;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    let surf = trace_surf[tidx];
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
@group(0) @binding(1) var<storage, read> trace_surf: array<RaysHouseSurface>;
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
@group(0) @binding(2) var<storage, read> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(3) var<storage, read> inst_meta: array<RayQueryInstanceMeta>;
@group(0) @binding(4) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(5) var<storage, read> raw_omm: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read> full_decal_surf: array<ClusteredDecalSurface>;
@group(0) @binding(7) var<storage, read_write> denoiser_in: array<DenoiserPixelInput>;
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
    let surf = trace_surf[tidx];
    if (surf.pos_depth.w < 0.0) {
        denoiser_in[tidx] = DenoiserPixelInput(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        return;
    }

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
            if (!trace_shadow_occluded(shadow_ro, le.dir, bias, shadow_tmax)) {
                let brdf = eval_split_ggx_brdf(n, v, le.dir, albedo, roughness, metallic);
                diff_acc = diff_acc + brdf.diffuse * le.rad;
                spec_acc = spec_acc + brdf.specular * le.rad;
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
@group(0) @binding(1) var<storage, read> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(2) var<storage, read> prev_surf: array<PackedPrevSurface16>;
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
    let surf = trace_surf[tidx];
    if (surf.pos_depth.w < 0.0 || u.counts.y == 0u) {
        curr_res[tidx] = CompactRestirReservoir16(INVALID_LIGHT_SLOT, 0.0, 0.0, 0u);
        return;
    }

    var seed = (gid.x + 1u) * 1973u ^ (gid.y + 1u) * 9277u ^ (u.counts.w + 1u) * 26699u;
    var chosen = INVALID_LIGHT_SLOT;
    var w_sum = 0.0;
    var chosen_phat = 0.0;
    var m_cnt = 0u;

    for (var k = 0u; k < 4u; k = k + 1u) {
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
            let psurf = prev_surf[pidx];
            let pres = prev_res[pidx];
            let depth_rel = abs(psurf.depth - surf.pos_depth.w) / max(surf.pos_depth.w, 1e-3);
            let n_dot = dot(unpack_oct_snorm16x2(psurf.normal_oct), normalize(surf.normal_roughness.xyz));
            let same_inst = abs(psurf.instance_id - surf.motion_flags_id.w) < 0.5;
            if (psurf.depth >= 0.0 && same_inst && depth_rel < 0.12 && n_dot > 0.90 && pres.light_idx != INVALID_LIGHT_SLOT) {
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
@group(0) @binding(1) var<storage, read> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(2) var<storage, read> instances: array<GpuInstanceRecord>;
@group(0) @binding(3) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(4) var<storage, read> cwbvh_nodes: array<Cwbvh8NodeGpu>;
@group(0) @binding(5) var<storage, read> tris: array<GpuPathTriangle>;
@group(0) @binding(6) var<storage, read> omm_masks: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> curr_res: array<CompactRestirReservoir16>;
"#;

const WGSL_PIPE_M2_VIS_RQ: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var tlas: acceleration_structure;
@group(0) @binding(2) var<storage, read> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(3) var<storage, read> inst_meta: array<RayQueryInstanceMeta>;
@group(0) @binding(4) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(5) var<storage, read> raw_omm: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> curr_res: array<CompactRestirReservoir16>;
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
    let surf = trace_surf[tidx];
    if (surf.pos_depth.w < 0.0) { return; }

    let le = eval_light_sample(lights[res.light_idx], surf.pos_depth.xyz);
    let n = normalize(surf.normal_roughness.xyz);
    let bias = max(u.cam_pos_bias.w, 1e-3);
    let shadow_ro = surf.pos_depth.xyz + n * bias;
    let shadow_tmax = max(le.dist - bias * 2.0, bias);

    if (trace_shadow_occluded(shadow_ro, le.dir, bias, shadow_tmax)) {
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
@group(0) @binding(1) var<storage, read> trace_surf: array<RaysHouseSurface>;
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
    let surf = trace_surf[tidx];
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
        let nsurf = trace_surf[nidx];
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
@group(0) @binding(1) var<storage, read> trace_surf: array<RaysHouseSurface>;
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
    let surf = trace_surf[tidx];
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
@group(0) @binding(1) var<storage, read> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(2) var<storage, read> instances: array<GpuInstanceRecord>;
@group(0) @binding(3) var<storage, read> cwbvh_nodes: array<Cwbvh8NodeGpu>;
@group(0) @binding(4) var<storage, read> tris: array<GpuPathTriangle>;
@group(0) @binding(5) var<storage, read> omm_masks: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read> pg_cells: array<RestirPgCell>;
@group(0) @binding(7) var<storage, read_write> bounce_hits: array<PackedBounceHit32>;
"#;

const WGSL_PIPE_M3_BOUNCE_RQ: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var tlas: acceleration_structure;
@group(0) @binding(2) var<storage, read> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(3) var<storage, read> inst_meta: array<RayQueryInstanceMeta>;
@group(0) @binding(4) var<storage, read> raw_tris: array<GpuPathTriangle>;
@group(0) @binding(5) var<storage, read> raw_omm: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read> pg_cells: array<RestirPgCell>;
@group(0) @binding(7) var<storage, read_write> bounce_hits: array<PackedBounceHit32>;
"#;

const WGSL_PIPE_M3_BOUNCE_BODY: &str = r#"
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u.dims.z;
    let th = u.dims.w;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    let surf = trace_surf[tidx];
    if (surf.pos_depth.w < 0.0) {
        bounce_hits[tidx] = PackedBounceHit32(vec4<f32>(0.0, 0.0, 0.0, -1.0), 0u, 0u, 0u, 0u);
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
        bounce_hits[tidx] = PackedBounceHit32(
            vec4<f32>(dir, -1.0),
            pack_oct_snorm16x2(n),
            0u,
            pack2x16float(vec2<f32>(0.0, 1.0)),
            0u,
        );
        return;
    }
    let hp = pos + n * bias + dir * hit.t;
    var hn = hit.world_n;
    if (dot(hn, -dir) < 0.0) { hn = -hn; }
    bounce_hits[tidx] = PackedBounceHit32(
        vec4<f32>(hp, hit.t),
        pack_oct_snorm16x2(hn),
        pack2x16float(max(hit.albedo.rg, vec2<f32>(0.0))),
        pack2x16float(vec2<f32>(max(hit.albedo.b, 0.0), clamp(hit.roughness, 0.02, 1.0))),
        pack_rgb9e5(max(hit.emissive, vec3<f32>(0.0))),
    );
}
"#;

const WGSL_PIPE_M3_SHADE_CWBVH8: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> bounce_hits: array<PackedBounceHit32>;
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
@group(0) @binding(2) var<storage, read> bounce_hits: array<PackedBounceHit32>;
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
    let hn = unpack_oct_snorm16x2(bh.normal_oct);
    let alb_rg = unpack2x16float(bh.albedo_rg);
    let alb_b_r = unpack2x16float(bh.albedo_b_rough);
    let h_albedo = max(vec3<f32>(alb_rg.x, alb_rg.y, alb_b_r.x), vec3<f32>(0.0));
    let h_rough = clamp(alb_b_r.y, 0.02, 1.0);
    let h_emissive = max(unpack_rgb9e5(bh.emissive_rgb9e5), vec3<f32>(0.0));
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
            vec4<f32>(hn, h_rough),
            vec4<f32>(rad_in, 0.0),
        );
    }
}
"#;

const WGSL_PIPE_PACK_PREV_SURF: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(2) var<storage, read_write> prev_surf: array<PackedPrevSurface16>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u.dims.z;
    let th = u.dims.w;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    let surf = trace_surf[tidx];
    prev_surf[tidx] = PackedPrevSurface16(
        surf.pos_depth.w,
        pack_oct_snorm16x2(surf.normal_roughness.xyz),
        surf.motion_flags_id.w,
        0u,
    );
}
"#;

const WGSL_PIPE_PREP_NRC_QUERIES: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(2) var<storage, read_write> nrc_queries: array<NrcQueryVertex>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u.dims.z;
    let th = u.dims.w;
    if (gid.x >= tw || gid.y >= th) { return; }
    let tidx = gid.y * tw + gid.x;
    let surf = trace_surf[tidx];
    nrc_queries[tidx] = NrcQueryVertex(surf.pos_depth, surf.normal_roughness);
}
"#;

const WGSL_PIPE_COMBINE_GI: &str = r#"
@group(0) @binding(0) var<uniform> u: RayPipelineUniforms;
@group(0) @binding(1) var<storage, read> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(2) var<storage, read> bounce_hits: array<PackedBounceHit32>;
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
    let surf = trace_surf[tidx];
    if (surf.pos_depth.w < 0.0) { return; }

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

    // Blend RadianceCascadeTier cold/mid sky fallback when bounce missed
    if (bgi.w < 0.0 && tidx < arrayLength(&rc_out_gi)) {
        let rc_v = max(rc_out_gi[tidx].rgb, vec3<f32>(0.0));
        indirect_in = mix(indirect_in, rc_v, 0.5);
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
@group(0) @binding(1) var<storage, read> trace_surf: array<RaysHouseSurface>;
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
    let surf = trace_surf[tidx];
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
@group(0) @binding(5) var<storage, read_write> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(6) var<storage, read_write> trace_mv: array<vec2<f32>>;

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
"#;

const WGSL_PIPE_RQ_SHADOW_HELPER: &str = r#"
fn trace_shadow_occluded(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> bool {
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xFFu, t_min, t_max, ro, rd));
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
@group(0) @binding(1) var<storage, read> trace_surf: array<RaysHouseSurface>;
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
    let surf = trace_surf[tidx];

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
@group(0) @binding(1) var<storage, read> trace_surf: array<RaysHouseSurface>;
@group(0) @binding(2) var<storage, read> lights: array<RaysHouseLight>;
@group(0) @binding(3) var<storage, read> relight_splats: array<RelightableCausalSplat48>;
@group(0) @binding(4) var<storage, read> relight_splat_bvh_nodes: array<Cwbvh8NodeGpu>;
@group(0) @binding(5) var<storage, read> bounce_hits: array<PackedBounceHit32>;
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
    let surf = trace_surf[tidx];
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
    blit_final_bgl: wgpu::BindGroupLayout,
    relight_splat_direct_bgl: wgpu::BindGroupLayout,
    relight_splat_bounce_bgl: wgpu::BindGroupLayout,
    pack_prev_surf_bgl: wgpu::BindGroupLayout,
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
    m2_vis_cwbvh8: wgpu::ComputePipeline,
    m2_vis_rq: Option<wgpu::ComputePipeline>,
    m2_spatial: wgpu::ComputePipeline,
    seed_hdr: wgpu::ComputePipeline,
    m3_bounce_cwbvh8: wgpu::ComputePipeline,
    m3_bounce_rq: Option<wgpu::ComputePipeline>,
    m3_shade_cwbvh8: wgpu::ComputePipeline,
    m3_shade_rq: Option<wgpu::ComputePipeline>,
    nrc_prep: wgpu::ComputePipeline,
    nrc_train: wgpu::ComputePipeline,
    nrc_infer: wgpu::ComputePipeline,
    combine_gi: wgpu::ComputePipeline,
    denoiser_temp: wgpu::ComputePipeline,
    denoiser_unet: wgpu::ComputePipeline,
    resolve_hdr: wgpu::ComputePipeline,
    blit_final: wgpu::ComputePipeline,
    relight_splat_direct: wgpu::ComputePipeline,
    relight_splat_bounce: wgpu::ComputePipeline,
    pack_prev_surf: wgpu::ComputePipeline,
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
        let pack_prev_surf_bgl = create_compute_bgl(
            device,
            "rh_pack_prev_surf_bgl",
            &[CB::Uniform, CB::StorageRo, CB::StorageRw],
        );

        let prep_cwbvh8 = make_pipe(
            "rh_prep_cwbvh8",
            &prep_cwbvh8_bgl,
            &format!(
                "{WGSL_PIPE_COMMON}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_PREP_CWBVH8}\n{WGSL_PIPE_CWBVH8_TRACE_FN}\n{WGSL_PIPE_CWBVH8_PREP_HELPER}\n{WGSL_PIPE_PREP_BODY}"
            ),
        );
        let build_guide = make_pipe(
            "rh_build_guide",
            &guide_bgl,
            &format!("{WGSL_PIPE_COMMON}\n{WGSL_PIPE_BUILD_GUIDE}"),
        );
        let m1_cwbvh8 = make_pipe(
            "rh_m1_cwbvh8",
            &m1_cwbvh8_bgl,
            &format!(
                "{WGSL_PIPE_COMMON}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_M1_DIRECT_CWBVH8}\n{WGSL_PIPE_CWBVH8_TRACE_FN}\n{WGSL_PIPE_CWBVH8_SHADOW_HELPER}\n{WGSL_PIPE_M1_DIRECT_BODY}"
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
            &format!("{WGSL_PIPE_COMMON}\n{WGSL_PIPE_M2_SAMPLE_TEMPORAL}"),
        );
        let m2_vis_cwbvh8 = make_pipe(
            "rh_m2_vis_cwbvh8",
            &m2_vis_cwbvh8_bgl,
            &format!(
                "{WGSL_PIPE_COMMON}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_M2_VIS_CWBVH8}\n{WGSL_PIPE_CWBVH8_TRACE_FN}\n{WGSL_PIPE_CWBVH8_SHADOW_HELPER}\n{WGSL_PIPE_M2_VIS_BODY}"
            ),
        );
        let m2_spatial = make_pipe(
            "rh_m2_spatial",
            &m2_spatial_bgl,
            &format!("{WGSL_PIPE_COMMON}\n{WGSL_PIPE_M2_SPATIAL_SHADE}"),
        );
        let seed_hdr = make_pipe(
            "rh_seed_hdr",
            &seed_hdr_bgl,
            &format!("{WGSL_PIPE_COMMON}\n{WGSL_PIPE_SEED_DENOISER_HDR}"),
        );
        let m3_bounce_cwbvh8 = make_pipe(
            "rh_m3_bounce_cwbvh8",
            &m3_bounce_cwbvh8_bgl,
            &format!(
                "{WGSL_PIPE_COMMON}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_M3_BOUNCE_CWBVH8}\n{WGSL_PIPE_CWBVH8_TRACE_FN}\n{WGSL_PIPE_CWBVH8_BOUNCE_HELPER}\n{WGSL_PIPE_M3_BOUNCE_BODY}"
            ),
        );
        let m3_shade_cwbvh8 = make_pipe(
            "rh_m3_shade_cwbvh8",
            &m3_shade_cwbvh8_bgl,
            &format!(
                "{WGSL_PIPE_COMMON}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_M3_SHADE_CWBVH8}\n{WGSL_PIPE_CWBVH8_TRACE_FN}\n{WGSL_PIPE_CWBVH8_SHADOW_HELPER}\n{WGSL_PIPE_M3_SHADE_BODY}"
            ),
        );
        let nrc_prep = make_pipe(
            "rh_nrc_prep",
            &nrc_prep_bgl,
            &format!("{WGSL_PIPE_COMMON}\n{WGSL_PIPE_PREP_NRC_QUERIES}"),
        );
        let nrc_train = make_pipe("rh_nrc_train", &nrc_train_bgl, WGSL_HAAR_NRC_TRAIN_COMPUTE);
        let nrc_infer = make_pipe("rh_nrc_infer", &nrc_infer_bgl, WGSL_HAAR_NRC_INFER_COMPUTE);
        let combine_gi = make_pipe(
            "rh_combine_gi",
            &combine_gi_bgl,
            &format!("{WGSL_PIPE_COMMON}\n{WGSL_PIPE_COMBINE_GI}"),
        );
        let denoiser_temp = make_pipe(
            "rh_denoiser_temp",
            &denoiser_temp_bgl,
            WGSL_FOREPLAY_DENOISER_TEMPORAL_COMPUTE,
        );
        let denoiser_unet = make_pipe(
            "rh_denoiser_unet",
            &denoiser_unet_bgl,
            WGSL_FOREPLAY_DENOISER_UNET_COMPUTE,
        );
        let resolve_hdr = make_pipe(
            "rh_resolve_hdr",
            &resolve_hdr_bgl,
            &format!("{WGSL_PIPE_COMMON}\n{WGSL_PIPE_RESOLVE_TRACE_HDR}"),
        );
        let blit_final = make_pipe(
            "rh_blit_final",
            &blit_final_bgl,
            &format!("{WGSL_PIPE_COMMON}\n{WGSL_PIPE_BLIT_TO_FINAL}"),
        );
        let relight_splat_direct = make_pipe(
            "rh_relight_splat_direct",
            &relight_splat_direct_bgl,
            &format!(
                "{WGSL_PIPE_COMMON}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_RELIGHT_SPLAT_LIB}\n{WGSL_PIPE_RELIGHT_SPLAT_DIRECT}"
            ),
        );
        let relight_splat_bounce = make_pipe(
            "rh_relight_splat_bounce",
            &relight_splat_bounce_bgl,
            &format!(
                "{WGSL_PIPE_COMMON}\n{WGSL_PIPE_CWBVH8_LIB}\n{WGSL_PIPE_RELIGHT_SPLAT_LIB}\n{WGSL_PIPE_RELIGHT_SPLAT_BOUNCE}"
            ),
        );
        let pack_prev_surf = make_pipe(
            "rh_pack_prev_surf",
            &pack_prev_surf_bgl,
            &format!("{WGSL_PIPE_COMMON}\n{WGSL_PIPE_PACK_PREV_SURF}"),
        );

        let (prep_rq, m1_rq, m2_vis_rq, m3_bounce_rq, m3_shade_rq) = if ray_query_supported {
            (
                Some(make_pipe(
                    "rh_prep_rq",
                    &prep_rq_bgl,
                    &format!(
                        "{WGSL_PIPE_RQ_HEADER}{WGSL_PIPE_COMMON}\n{WGSL_PIPE_RQ_PREP_HELPER}\n{WGSL_PIPE_PREP_BODY}"
                    ),
                )),
                Some(make_pipe(
                    "rh_m1_rq",
                    &m1_rq_bgl,
                    &format!(
                        "{WGSL_PIPE_RQ_HEADER}{WGSL_PIPE_COMMON}\n{WGSL_PIPE_M1_DIRECT_RQ}\n{WGSL_PIPE_RQ_SHADOW_HELPER}\n{WGSL_PIPE_M1_DIRECT_BODY}"
                    ),
                )),
                Some(make_pipe(
                    "rh_m2_vis_rq",
                    &m2_vis_rq_bgl,
                    &format!(
                        "{WGSL_PIPE_RQ_HEADER}{WGSL_PIPE_COMMON}\n{WGSL_PIPE_M2_VIS_RQ}\n{WGSL_PIPE_RQ_SHADOW_HELPER}\n{WGSL_PIPE_M2_VIS_BODY}"
                    ),
                )),
                Some(make_pipe(
                    "rh_m3_bounce_rq",
                    &m3_bounce_rq_bgl,
                    &format!(
                        "{WGSL_PIPE_RQ_HEADER}{WGSL_PIPE_COMMON}\n{WGSL_PIPE_M3_BOUNCE_RQ}\n{WGSL_PIPE_RQ_BOUNCE_HELPER}\n{WGSL_PIPE_M3_BOUNCE_BODY}"
                    ),
                )),
                Some(make_pipe(
                    "rh_m3_shade_rq",
                    &m3_shade_rq_bgl,
                    &format!(
                        "{WGSL_PIPE_RQ_HEADER}{WGSL_PIPE_COMMON}\n{WGSL_PIPE_M3_SHADE_RQ}\n{WGSL_PIPE_RQ_SHADOW_HELPER}\n{WGSL_PIPE_M3_SHADE_BODY}"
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
                blit_final_bgl,
                relight_splat_direct_bgl,
                relight_splat_bounce_bgl,
                pack_prev_surf_bgl,
            },
            prep_cwbvh8,
            prep_rq,
            build_guide,
            m1_cwbvh8,
            m1_rq,
            light_leaves,
            light_levels,
            m2_init,
            m2_vis_cwbvh8,
            m2_vis_rq,
            m2_spatial,
            seed_hdr,
            m3_bounce_cwbvh8,
            m3_bounce_rq,
            m3_shade_cwbvh8,
            m3_shade_rq,
            nrc_prep,
            nrc_train,
            nrc_infer,
            combine_gi,
            denoiser_temp,
            denoiser_unet,
            resolve_hdr,
            blit_final,
            relight_splat_direct,
            relight_splat_bounce,
            pack_prev_surf,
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
#[derive(Debug)]
pub struct RayPipeline {
    contract: GpuSceneContract,
    shaders: Option<RayPipelineGpuShaders>,
    pool: GpuBufferPool,
    // Incremental scene sync state
    mesh_by_hash: HashMap<u64, MeshId>,
    mat_by_hash: HashMap<u64, MaterialId>,
    draw_instance_ids: Vec<(u64, InstanceId)>,
    mm_instance_ids: Vec<Vec<InstanceId>>,
    light_ids: Vec<(LightId, RaysHouseLight)>,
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
    rc_ext_bg_key: (u64, u32),
    contact_shadow: Option<ContactShadowSdfPass>,
    cs_ext_bg: Option<wgpu::BindGroup>,
    cs_ext_bg_key: (u64, u32),
    nrc_seed: HaarNrcEngine,
    nrc_initialized: bool,
    denoiser_lut: ReflectanceTable16x16,
    denoiser_qw: QuantizedConv3x3UniformWeights,
    custom_denoiser_qw: Option<QuantizedConv3x3UniformWeights>,
    denoiser_static_uploaded: bool,
    sr_upscaler: Option<ForeplaySrUpscaler>,
    causal_matsynth: CausalMatsynthPipeline,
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
    prev_dominant_light_luma: Option<f32>,
    last_light_reweight_ratio: f32,
    last_dgf_cluster_count: u32,
    last_blas_rebuilt: bool,
    last_tlas_updated: bool,
    has_moving_caster: bool,
    pg_cells_initialized: bool,
    light_tree_ready: bool,
    rc_dummy_initialized: bool,
    scene_placeholders_initialized: bool,
    nrc_uniforms_ready: bool,
    // Persistent bindless handle table with epoch-gated bind-group caching (0 steady-state rebuilds)
    handle_table: PersistentBindTable,
    ht_cached_bg: Option<wgpu::BindGroup>,
    ht_handles: [GpuHandle; 4],
    ht_tracked_keys: [(u64, u64); 4],
    // Opt-in live moonshot mode toggles & execution telemetry (default false to preserve M1-M3 baseline)
    soma_hologram_enabled: bool,
    soma_hologram_frames: u64,
    soma_lobe: HolographicEgmLobe16KPackedF16,
    soma_multi_res_grid: MultiResHoloGrid16K,
    soma_multi_res_grid_hash: u64,
    soma_multi_res_sample_count: u32,
    soma_surprise_gate: WelfordSurpriseGate,
    soma_last_cam_energy: f32,
    soma_last_welford_z: f32,
    soma_last_welford_fallback: bool,
    soma_welford_fallbacks: u64,
    soma_handbook: ShadowHandbookTable,
    soma_critic: SurpriseGateCritic,
    soma_lobe_hash: u64,
    soma_handbook_hash: u64,
    soma_synced_versions: SceneDirtyState,
    soma_fused_pipe: Option<wgpu::ComputePipeline>,
    soma_fused_bgl: Option<wgpu::BindGroupLayout>,
    soma_queries_dispatched: u64,
    soma_handbook_occluder_count: u32,
    turbo_pt_enabled: bool,
    turbo_pt_frames: u64,
    turbo_pt_pipe: Option<wgpu::ComputePipeline>,
    turbo_pt_bgl: Option<wgpu::BindGroupLayout>,
    turbo_pt_compactor: TurboPtIndirectCompactor,
    turbo_synced_versions: SceneDirtyState,
    turbo_bvh_node_count: u32,
    turbo_tri_count: u32,
    turbo_light_count: u32,
    turbo_light_cdf_len: usize,
    turbo_mask_ones_cap: usize,
    turbo_last_stats: TurboPtStats,
    sasos_fault_ring_enabled: bool,
    sasos_fault_ring: DemandPagedRayFaultRing,
    sasos_frames_pumped: u64,
    use_fused_denoiser: bool,
    fused_den_pipe: Option<wgpu::ComputePipeline>,
    fused_denoiser_dispatches: u64,
    volumetric_plumes: Vec<VolumetricPlume64>,
    volumetric_compositor: VolumetricPlumeCompositor,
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
            draw_instance_ids: Vec::new(),
            mm_instance_ids: Vec::new(),
            light_ids: Vec::new(),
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
            rc_ext_bg_key: (0, 0),
            contact_shadow: None,
            cs_ext_bg: None,
            cs_ext_bg_key: (0, 0),
            nrc_seed: HaarNrcEngine::default_with_ambient([0.005, 0.005, 0.005]),
            nrc_initialized: false,
            denoiser_lut: ReflectanceTable16x16::precompute(),
            denoiser_qw: QuantizedConv3x3UniformWeights::bilateral_unet_default(),
            custom_denoiser_qw: None,
            denoiser_static_uploaded: false,
            sr_upscaler: None,
            causal_matsynth: CausalMatsynthPipeline::new(),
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
            prev_dominant_light_luma: None,
            last_light_reweight_ratio: 1.0,
            last_dgf_cluster_count: 0,
            last_blas_rebuilt: false,
            last_tlas_updated: false,
            has_moving_caster: false,
            pg_cells_initialized: false,
            light_tree_ready: false,
            rc_dummy_initialized: false,
            scene_placeholders_initialized: false,
            nrc_uniforms_ready: false,
            handle_table: PersistentBindTable::with_capacity(4),
            ht_cached_bg: None,
            ht_handles: [GpuHandle::INVALID; 4],
            ht_tracked_keys: [(0, 0); 4],
            soma_hologram_enabled: false,
            soma_hologram_frames: 0,
            soma_lobe: HolographicEgmLobe16KPackedF16::zeroed(),
            soma_multi_res_grid: MultiResHoloGrid16K::zeroed(),
            soma_multi_res_grid_hash: 0,
            soma_multi_res_sample_count: 0,
            soma_surprise_gate: WelfordSurpriseGate::new(2.5, 0.02),
            soma_last_cam_energy: -1.0,
            soma_last_welford_z: 0.0,
            soma_last_welford_fallback: false,
            soma_welford_fallbacks: 0,
            soma_handbook: ShadowHandbookTable::new(),
            soma_critic: SurpriseGateCritic::default(),
            soma_lobe_hash: 0,
            soma_handbook_hash: 0,
            soma_synced_versions: SceneDirtyState::default(),
            soma_fused_pipe: None,
            soma_fused_bgl: None,
            soma_queries_dispatched: 0,
            soma_handbook_occluder_count: 0,
            turbo_pt_enabled: false,
            turbo_pt_frames: 0,
            turbo_pt_pipe: None,
            turbo_pt_bgl: None,
            turbo_pt_compactor: TurboPtIndirectCompactor::new(),
            turbo_synced_versions: SceneDirtyState::default(),
            turbo_bvh_node_count: 0,
            turbo_tri_count: 0,
            turbo_light_count: 0,
            turbo_light_cdf_len: 0,
            turbo_mask_ones_cap: 0,
            turbo_last_stats: TurboPtStats::default(),
            sasos_fault_ring_enabled: false,
            sasos_fault_ring: DemandPagedRayFaultRing::default(),
            sasos_frames_pumped: 0,
            use_fused_denoiser: false,
            fused_den_pipe: None,
            fused_denoiser_dispatches: 0,
            volumetric_plumes: Vec::new(),
            volumetric_compositor: VolumetricPlumeCompositor::new(),
        }
    }

    /// Borrow the live [`PersistentBindTable`] backing steady-state slab handles.
    #[inline]
    #[must_use]
    pub const fn handle_table(&self) -> &PersistentBindTable {
        &self.handle_table
    }

    /// Mutably borrow the live [`PersistentBindTable`] (e.g. to register additional slots).
    #[inline]
    pub fn handle_table_mut(&mut self) -> &mut PersistentBindTable {
        &mut self.handle_table
    }

    /// Cached persistent bind group referencing `(table, geo, aux, out, frame_ids)`.
    #[inline]
    #[must_use]
    pub fn handle_table_bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.ht_cached_bg
            .as_ref()
            .or_else(|| self.handle_table.cached_bind_group())
    }

    /// Total bind-group rebuilds performed by [`PersistentBindTable`] (should remain constant in steady state).
    #[inline]
    #[must_use]
    pub const fn handle_table_rebuilds(&self) -> u64 {
        self.handle_table.rebuild_count()
    }

    /// Replace the active post-G-buffer [`VolumetricPlume64`] list (waterfall mist, rainbow
    /// spray, campfire flames) composited depth-aware in-place over `rh_trace_hdr`.
    pub fn set_volumetric_plumes(&mut self, plumes: Vec<VolumetricPlume64>) {
        self.volumetric_plumes = plumes;
    }

    /// Number of active [`VolumetricPlume64`] volumes queued for depth-aware compositing.
    #[inline]
    #[must_use]
    pub fn volumetric_plume_count(&self) -> usize {
        self.volumetric_plumes.len()
    }

    /// Total steady-state cache hits served by [`PersistentBindTable`] with zero rebuilds.
    #[inline]
    #[must_use]
    pub const fn handle_table_hits(&self) -> u64 {
        self.handle_table.hit_count()
    }

    /// Number of currently live handles registered in [`PersistentBindTable`].
    #[inline]
    #[must_use]
    pub const fn handle_table_live_entries(&self) -> u32 {
        self.handle_table.live_count()
    }

    /// FNV-1a content hash of the active packed `f16x2` Soma Hologram lobe (`0` until baked).
    #[inline]
    #[must_use]
    pub const fn soma_lobe_hash(&self) -> u64 {
        self.soma_lobe_hash
    }

    /// FNV-1a content hash of the active `16 KiB` [`MultiResHoloGrid16K`] (`0` until baked).
    #[inline]
    #[must_use]
    pub const fn soma_multi_res_grid_hash(&self) -> u64 {
        self.soma_multi_res_grid_hash
    }

    /// Total frames where [`WelfordSurpriseGate`] signaled an epistemic surprise fallback.
    #[inline]
    #[must_use]
    pub const fn soma_welford_fallbacks(&self) -> u64 {
        self.soma_welford_fallbacks
    }

    /// Most recent z-score emitted by [`WelfordSurpriseGate`].
    #[inline]
    #[must_use]
    pub const fn soma_last_welford_z(&self) -> f32 {
        self.soma_last_welford_z
    }

    /// Whether the most recent frame triggered a [`WelfordSurpriseGate`] fallback.
    #[inline]
    #[must_use]
    pub const fn soma_last_welford_fallback(&self) -> bool {
        self.soma_last_welford_fallback
    }

    /// Query the baked [`MultiResHoloGrid16K`] trilinear indirect GI cache.
    #[inline]
    #[must_use]
    pub fn soma_multi_res_query(
        &self,
        pos: Vec3,
        normal: Vec3,
        room_id: u32,
    ) -> HoloRecallResult {
        self.soma_multi_res_grid.query_trilinear(pos, normal, room_id)
    }

    /// FNV-1a content hash of the active `ShadowHandbookTable` (`0` until synced).
    #[inline]
    #[must_use]
    pub const fn soma_handbook_hash(&self) -> u64 {
        self.soma_handbook_hash
    }

    /// Number of real `.handbook` occluders uploaded for Soma hard-occlusion clamping.
    #[inline]
    #[must_use]
    pub const fn soma_handbook_occluder_count(&self) -> u32 {
        self.soma_handbook_occluder_count
    }

    /// Total pixel queries evaluated on GPU by `WGSL_SOMA_HOLOGRAM_F16X2_EVAL`.
    #[inline]
    #[must_use]
    pub const fn soma_queries_dispatched(&self) -> u64 {
        self.soma_queries_dispatched
    }

    /// Number of BVH2 nodes compiled by `build_turbo_bvh2` for `PathTracingTurbo`.
    #[inline]
    #[must_use]
    pub const fn turbo_pt_bvh_node_count(&self) -> u32 {
        self.turbo_bvh_node_count
    }

    /// Number of triangles uploaded to `PathTracingTurbo`.
    #[inline]
    #[must_use]
    pub const fn turbo_pt_tri_count(&self) -> u32 {
        self.turbo_tri_count
    }

    /// Length of the power-weighted light CDF compiled by `build_turbo_light_cdf`.
    #[inline]
    #[must_use]
    pub const fn turbo_pt_light_cdf_len(&self) -> usize {
        self.turbo_light_cdf_len
    }

    /// Last read-back [`TurboPtStats`] snapshot (updated only via [`Self::readback_turbo_pt_stats`]).
    #[inline]
    #[must_use]
    pub const fn turbo_pt_last_stats(&self) -> TurboPtStats {
        self.turbo_last_stats
    }

    /// Explicit blocking readback of GPU atomic [`TurboPtStats`] (for tests/tools only;
    /// never called inside [`Self::execute_pre_tonemap`]).
    pub fn readback_turbo_pt_stats(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<TurboPtStats, RenderHardwareError> {
        let bytes = std::mem::size_of::<TurboPtStats>() as u64;
        self.pool.ensure_readback(device, "rh_turbo_stats_rb", bytes);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rh_turbo_stats_rb_enc"),
        });
        enc.copy_buffer_to_buffer(
            self.pool.buffer("rh_turbo_stats"),
            0,
            self.pool.buffer("rh_turbo_stats_rb"),
            0,
            bytes,
        );
        queue.submit(Some(enc.finish()));
        let rb = self.pool.buffer("rh_turbo_stats_rb");
        let slice = rb.slice(0..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| RenderHardwareError::Execution(format!("turbo stats recv: {e}")))?
            .map_err(|e| RenderHardwareError::Execution(format!("turbo stats map: {e:?}")))?;
        let data = slice
            .get_mapped_range()
            .map_err(|e| RenderHardwareError::Execution(format!("turbo stats range: {e}")))?;
        let stats = *bytemuck::from_bytes::<TurboPtStats>(&data[..bytes as usize]);
        drop(data);
        rb.unmap();
        self.turbo_last_stats = stats;
        Ok(stats)
    }

    /// Explicit blocking readback returning `(surprised_pixels, handbook_clamped_pixels)` from
    /// the last Soma Hologram GPU dispatch (for tests/tools only; never called inside
    /// [`Self::execute_pre_tonemap`]).
    pub fn readback_soma_summary(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tw: u32,
        th: u32,
    ) -> Result<(u32, u32), RenderHardwareError> {
        let count = (tw as usize) * (th as usize);
        let wg_count = (count as u32).div_ceil(1024).max(1) as usize;
        let mask_bytes = (count * std::mem::size_of::<u32>()) as u64;
        let wg_bytes = (wg_count * std::mem::size_of::<u32>()).max(16) as u64;
        self.pool
            .ensure_readback(device, "rh_soma_mask_rb", mask_bytes);
        self.pool
            .ensure_readback(device, "rh_soma_wg_clamped_rb", wg_bytes);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rh_soma_summary_rb_enc"),
        });
        enc.copy_buffer_to_buffer(
            self.pool.buffer("rh_soma_surprise_mask"),
            0,
            self.pool.buffer("rh_soma_mask_rb"),
            0,
            mask_bytes,
        );
        enc.copy_buffer_to_buffer(
            self.pool.buffer("rh_soma_wg_clamped"),
            0,
            self.pool.buffer("rh_soma_wg_clamped_rb"),
            0,
            wg_bytes,
        );
        queue.submit(Some(enc.finish()));

        let read_buf = |key: &str, len: u64| -> Result<Vec<u8>, RenderHardwareError> {
            let rb = self.pool.buffer(key);
            let slice = rb.slice(0..len);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()
                .map_err(|e| RenderHardwareError::Execution(format!("soma rb recv: {e}")))?
                .map_err(|e| RenderHardwareError::Execution(format!("soma rb map: {e:?}")))?;
            let data = slice
                .get_mapped_range()
                .map_err(|e| RenderHardwareError::Execution(format!("soma rb range: {e}")))?;
            let out = data[..len as usize].to_vec();
            drop(data);
            rb.unmap();
            Ok(out)
        };

        let mask_raw = read_buf("rh_soma_mask_rb", mask_bytes)?;
        let wg_raw = read_buf("rh_soma_wg_clamped_rb", wg_bytes)?;
        let mask: &[u32] = bytemuck::cast_slice(&mask_raw);
        let wg_counts: &[u32] = bytemuck::cast_slice(&wg_raw);
        let surprised = mask.iter().filter(|&&v| v != 0).count() as u32;
        let clamped: u32 = wg_counts[..wg_count].iter().copied().sum();
        Ok((surprised, clamped))
    }

    /// Whether the opt-in Soma Hologram live mode is enabled (defaults to `false`).
    #[inline]
    #[must_use]
    pub const fn soma_hologram_enabled(&self) -> bool {
        self.soma_hologram_enabled
    }

    /// Enable or disable the opt-in Soma Hologram live mode.
    #[inline]
    pub fn set_soma_hologram_enabled(&mut self, enabled: bool) {
        self.soma_hologram_enabled = enabled;
    }

    /// Compute the exact trace-resolution VRAM budget for `(width, height)` and `ray_cfg`
    /// with default optional mode toggles (`use_fused_denoiser = false`,
    /// `soma_hologram_enabled = false`, `turbo_pt_enabled = false`).
    #[must_use]
    pub fn estimate_trace_vram_bytes(
        width: u32,
        height: u32,
        ray_cfg: &UnifiedRayConfig,
    ) -> RaysHouseVramReport {
        Self::estimate_trace_vram_bytes_with_modes(width, height, ray_cfg, false, false, false, false)
    }

    /// Compute the exact trace-resolution VRAM budget including optional mode toggles and splats.
    #[must_use]
    pub fn estimate_trace_vram_bytes_with_modes(
        width: u32,
        height: u32,
        ray_cfg: &UnifiedRayConfig,
        use_fused_denoiser: bool,
        soma_hologram_enabled: bool,
        turbo_pt_enabled: bool,
        has_relight_splats: bool,
    ) -> RaysHouseVramReport {
        let (tw, th, eff_scale, auto_clamped) = clamp_trace_dims_to_storage_limit(
            width,
            height,
            ray_cfg.trace_resolution_scale,
            ray_cfg.enable_foreplay_sr,
        );
        let trace_pixels = (tw as usize) * (th as usize);
        let use_sr = (ray_cfg.enable_foreplay_sr || auto_clamped) && (tw != width || th != height);

        let gi_active =
            ray_cfg.enable_rt_gi_bounce || ray_cfg.enable_haar_nrc || ray_cfg.enable_restir_pg;
        let need_m2 = ray_cfg.enable_restir_di;
        let need_den = ray_cfg.enable_foreplay_denoiser;
        let need_nrc = ray_cfg.enable_haar_nrc;

        let trace_surf_bytes =
            (trace_pixels * std::mem::size_of::<RaysHouseSurface>()).max(64) as u64;
        let prev_surf_bytes = if need_m2 {
            (trace_pixels * std::mem::size_of::<PackedPrevSurface16>()).max(64) as u64
        } else {
            64
        };
        let trace_mv_bytes = if use_sr {
            (trace_pixels * std::mem::size_of::<[f32; 2]>()).max(16) as u64
        } else {
            64
        };
        let denoiser_guide_bytes = if need_den || has_relight_splats {
            (trace_pixels * std::mem::size_of::<DenoiserGuideAux>()).max(32) as u64
        } else {
            64
        };
        let denoiser_in_bytes =
            (trace_pixels * std::mem::size_of::<DenoiserPixelInput>()).max(48) as u64;
        let trace_hdr_bytes = (trace_pixels * std::mem::size_of::<[f32; 4]>()).max(16) as u64;
        let res_each = if need_m2 {
            (trace_pixels * std::mem::size_of::<CompactRestirReservoir16>()).max(32) as u64
        } else {
            64
        };
        let mem8_each = if need_den {
            (trace_pixels * std::mem::size_of::<TemporalMemory8Ch>()).max(32) as u64
        } else {
            64
        };
        let state_each = if need_den {
            (trace_pixels * std::mem::size_of::<ShortLongLayerState>()).max(16) as u64
        } else {
            64
        };
        let nrc_out_bytes = if need_nrc { trace_hdr_bytes } else { 64 };
        let nrc_samp_count = trace_pixels.min(1024);
        let nrc_samples_bytes = if need_nrc {
            (nrc_samp_count * std::mem::size_of::<NrcTrainingSample>()).max(48) as u64
        } else {
            64
        };

        // Transient slot `rh_scratch_a`: strictly disjoint across Encoder 2 -> Encoder 3 -> Encoder 3b.
        //   Encoder 2: `bounce_hits` (`PackedBounceHit32`, 32 B/px)
        //   Encoder 3: `denoised_fp16` (8 B/px)
        //   Encoder 3b: `soma_queries` (`SomaPixelQuery`, 64 B/px)
        let hit_req = if gi_active {
            (trace_pixels * std::mem::size_of::<PackedBounceHit32>()).max(64) as u64
        } else {
            64
        };
        let den_fp16_req = if need_den {
            (trace_pixels * 8).max(16) as u64
        } else {
            64
        };
        let soma_q_req = 64u64;
        let scratch_a_bytes = hit_req.max(den_fp16_req).max(soma_q_req).max(64);

        // Transient slot `rh_scratch_b`: strictly disjoint across Encoder 2 -> Encoder 3/4 -> Encoder 3c.
        //   Encoder 2: `nrc_queries` (`NrcQueryVertex`, 32 B/px)
        //   Encoder 3/4: `react_detail` (8 B/px, only when non-fused denoiser + ForeplaySR)
        //   Encoder 3c: `turbo_fallback_dummy` (16 B/px, only when Turbo PT runs without Soma)
        let nrc_q_req = if need_nrc {
            (trace_pixels * std::mem::size_of::<NrcQueryVertex>()).max(32) as u64
        } else {
            64
        };
        let react_req = if need_den && !use_fused_denoiser && use_sr {
            (trace_pixels * 8).max(16) as u64
        } else {
            64
        };
        let turbo_fb_req = if turbo_pt_enabled && !soma_hologram_enabled {
            (trace_pixels * 16).max(16) as u64
        } else {
            64
        };
        let scratch_b_bytes = nrc_q_req.max(react_req).max(turbo_fb_req).max(64);

        let soma_aux_bytes = if soma_hologram_enabled {
            let rad_bytes = (trace_pixels * 16).max(16) as u64;
            let mask_bytes = (trace_pixels * 4).max(16) as u64;
            let wg_bytes = ((trace_pixels as u32).div_ceil(1024).max(1) as u64 * 4).max(16);
            rad_bytes + mask_bytes + wg_bytes
        } else {
            0
        };

        let di_reservoirs_bytes = res_each * 2;
        let denoiser_mem8_bytes = mem8_each * 2;
        let denoiser_state_bytes = state_each * 2;
        let total_bytes = trace_surf_bytes
            + prev_surf_bytes
            + trace_mv_bytes
            + denoiser_guide_bytes
            + denoiser_in_bytes
            + trace_hdr_bytes
            + di_reservoirs_bytes
            + denoiser_mem8_bytes
            + denoiser_state_bytes
            + nrc_out_bytes
            + nrc_samples_bytes
            + scratch_a_bytes
            + scratch_b_bytes
            + soma_aux_bytes;

        let mut max_single = trace_surf_bytes
            .max(prev_surf_bytes)
            .max(trace_mv_bytes)
            .max(denoiser_guide_bytes)
            .max(denoiser_in_bytes)
            .max(trace_hdr_bytes)
            .max(res_each)
            .max(mem8_each)
            .max(state_each)
            .max(nrc_out_bytes)
            .max(nrc_samples_bytes)
            .max(scratch_a_bytes)
            .max(scratch_b_bytes);
        if soma_hologram_enabled {
            max_single = max_single.max((trace_pixels * 16).max(16) as u64);
        }

        // Baseline unoptimized formula (raw requested trace dims, 19+ independent buffers, no packing/aliasing)
        let base_scale = if ray_cfg.enable_foreplay_sr {
            ray_cfg.trace_resolution_scale.clamp(0.25, 1.0)
        } else {
            1.0
        };
        let raw_tw = ((width.max(1) as f32) * base_scale).round().max(1.0) as usize;
        let raw_th = ((height.max(1) as f32) * base_scale).round().max(1.0) as usize;
        let raw_px = raw_tw * raw_th;
        let b_surf = (raw_px * std::mem::size_of::<RaysHouseSurface>()).max(64) as u64;
        let b_prev = if need_m2 { b_surf } else { 64 };
        let b_mv = (raw_px * std::mem::size_of::<[f32; 2]>()).max(16) as u64;
        let b_guide = if need_den || has_relight_splats {
            (raw_px * std::mem::size_of::<DenoiserGuideAux>()).max(32) as u64
        } else {
            64
        };
        let b_din = (raw_px * std::mem::size_of::<DenoiserPixelInput>()).max(48) as u64;
        let b_hdr = (raw_px * std::mem::size_of::<[f32; 4]>()).max(16) as u64;
        let b_res = if need_m2 {
            (raw_px * std::mem::size_of::<CompactRestirReservoir16>()).max(32) as u64 * 2
        } else {
            128
        };
        let b_mem8 = if need_den {
            (raw_px * std::mem::size_of::<TemporalMemory8Ch>()).max(32) as u64 * 2
        } else {
            128
        };
        let b_state = if need_den {
            (raw_px * std::mem::size_of::<ShortLongLayerState>()).max(16) as u64 * 2
        } else {
            128
        };
        let b_rd = if need_den {
            (raw_px * 8).max(16) as u64 * 2
        } else {
            128
        };
        let b_hit = if gi_active {
            (raw_px * std::mem::size_of::<RayHitResult>()).max(64) as u64
        } else {
            64
        };
        let b_bgi = if gi_active { b_hdr } else { 64 };
        let b_nrc_q = if need_nrc {
            (raw_px * std::mem::size_of::<NrcQueryVertex>()).max(32) as u64
        } else {
            64
        };
        let b_nrc_out = if need_nrc { b_hdr } else { 64 };
        let b_nrc_s = if need_nrc {
            (raw_px.min(1024) * std::mem::size_of::<NrcTrainingSample>()).max(48) as u64
        } else {
            64
        };
        let b_soma = if soma_hologram_enabled {
            (raw_px * 64).max(64) as u64
                + (raw_px * 16).max(16) as u64 * 2
                + (raw_px * 4).max(16) as u64
        } else {
            0
        };
        let b_turbo_fb = if turbo_pt_enabled && !soma_hologram_enabled {
            (raw_px * 16).max(16) as u64
        } else {
            0
        };
        let baseline_unoptimized_bytes = b_surf
            + b_prev
            + b_mv
            + b_guide
            + b_din
            + b_hdr
            + b_res
            + b_mem8
            + b_state
            + b_rd
            + b_hit
            + b_bgi
            + b_nrc_q
            + b_nrc_out
            + b_nrc_s
            + b_soma
            + b_turbo_fb;

        RaysHouseVramReport {
            output_width: width,
            output_height: height,
            trace_width: tw,
            trace_height: th,
            effective_scale: eff_scale,
            auto_clamped_to_128mib: auto_clamped,
            use_sr,
            trace_surf_bytes,
            prev_surf_bytes,
            trace_mv_bytes,
            denoiser_guide_bytes,
            denoiser_in_bytes,
            trace_hdr_bytes,
            di_reservoirs_bytes,
            denoiser_mem8_bytes,
            denoiser_state_bytes,
            nrc_out_bytes,
            nrc_samples_bytes,
            scratch_a_bytes,
            scratch_b_bytes,
            soma_aux_bytes,
            total_bytes,
            max_single_binding_bytes: max_single,
            baseline_unoptimized_bytes,
            fits_128mib_per_binding: max_single <= MAX_SAFE_STORAGE_BINDING_BYTES,
        }
    }

    /// Number of `execute_pre_tonemap` frames executed with Soma Hologram mode enabled.
    #[inline]
    #[must_use]
    pub const fn soma_hologram_frames(&self) -> u64 {
        self.soma_hologram_frames
    }

    /// Whether the opt-in Turbo Path Tracing live mode is enabled (defaults to `false`).
    #[inline]
    #[must_use]
    pub const fn turbo_pt_enabled(&self) -> bool {
        self.turbo_pt_enabled
    }

    /// Enable or disable the opt-in Turbo Path Tracing live mode.
    #[inline]
    pub fn set_turbo_pt_enabled(&mut self, enabled: bool) {
        self.turbo_pt_enabled = enabled;
    }

    /// Number of `execute_pre_tonemap` frames executed with Turbo Path Tracing mode enabled.
    #[inline]
    #[must_use]
    pub const fn turbo_pt_frames(&self) -> u64 {
        self.turbo_pt_frames
    }

    /// Whether the opt-in SASOS Fault Ring live mode is enabled (defaults to `false`).
    #[inline]
    #[must_use]
    pub const fn sasos_fault_ring_enabled(&self) -> bool {
        self.sasos_fault_ring_enabled
    }

    /// Enable or disable the opt-in SASOS Fault Ring live mode.
    #[inline]
    pub fn set_sasos_fault_ring_enabled(&mut self, enabled: bool) {
        self.sasos_fault_ring_enabled = enabled;
    }

    /// Number of frames pumped through [`DemandPagedRayFaultRing::pump_frame`].
    #[inline]
    #[must_use]
    pub const fn sasos_frames_pumped(&self) -> u64 {
        self.sasos_frames_pumped
    }

    /// Borrow the live [`DemandPagedRayFaultRing`] owned by this pipeline.
    #[inline]
    #[must_use]
    pub const fn sasos_fault_ring(&self) -> &DemandPagedRayFaultRing {
        &self.sasos_fault_ring
    }

    /// Mutably borrow the live [`DemandPagedRayFaultRing`] to enqueue demand-paged fault tokens.
    #[inline]
    pub fn sasos_fault_ring_mut(&mut self) -> &mut DemandPagedRayFaultRing {
        &mut self.sasos_fault_ring
    }

    /// Compare uncompressed `TemporalMemory8Ch` (`32 B/px`) against `FWHT-64` + 4 FP16 anchor
    /// Q4 tile storage (`6.5 B/px`, keeping native `4K` under the `128 MiB` binding wall).
    #[inline]
    #[must_use]
    pub const fn fwht64_temporal_memory_budget(&self, width: u32, height: u32) -> (u64, u64) {
        temporal_surface_memory_bytes(width, height)
    }

    /// Compare uncompressed `TemporalMemory8Ch` (`32 B/px`) against `ProcrustesDeltaTile44`
    /// (`44 B / 8 px = 5.5 B/px`, `43.51 MiB` @ `4K`) gauge-aligned temporal compression.
    #[inline]
    #[must_use]
    pub const fn procrustes_temporal_memory_budget(&self, width: u32, height: u32) -> (u64, u64) {
        let _ = PROCRUSTES_DELTA_TILE44_BYTES;
        procrustes_4k_bytes(width, height)
    }

    /// Fit an `SO(8)` centered scaled Procrustes gauge aligning `src` probe vectors to `dst`.
    #[inline]
    #[must_use]
    pub fn fit_temporal_procrustes_gauge(
        &self,
        src: &[[f32; 8]],
        dst: &[[f32; 8]],
    ) -> (ProcrustesGauge8, f32) {
        fit_procrustes_gauge8(src, dst)
    }

    /// Apply one zero-backprop `AdaSign-Newton-Had8 ZO` step to a `1.00-bit` NRC coordinate state.
    #[inline]
    pub fn step_had8_nrc_zo(
        &self,
        state: &mut Had8ZoState,
        loss_pairs: &[[f32; 2]; 8],
        eps: f32,
        lr: f32,
        beta2: f32,
    ) {
        let _ = size_of::<Had8BasisAtom>();
        step_adasign_had8_cpu(state, loss_pairs, eps, lr, beta2);
    }

    /// Build sanitized uniforms for the `Looped-Organ K=3` + `CFG-Spectral` denoiser
    /// (`0` extra G-buffer VRAM, `LOOPED_CFG_WORKGROUP_SHARED_BYTES = 6,400 B`).
    #[inline]
    #[must_use]
    pub fn looped_cfg_denoise_uniforms(&self, w: u32, h: u32, k: u32, lambda: f32) -> LoopedCfgUniforms {
        let _ = LOOPED_CFG_WORKGROUP_SHARED_BYTES;
        LoopedCfgUniforms::new(
            w,
            h,
            k,
            lambda,
            LOOPED_CFG_DEFAULT_PLANE_SIGMA,
            LOOPED_CFG_DEFAULT_NORMAL_POW,
            LOOPED_CFG_DEFAULT_HDR_CAP,
        )
    }

    /// Pre-filter 32-D signed surface/light/probe descriptors via 1-bit `XNOR-POPCNT` Hamming
    /// retrieval (`LK-M17-r001`) before exact cosine/BRDF evaluation.
    #[inline]
    #[must_use]
    pub fn xnor_prefilter_top_k(
        &self,
        query: XnorDesc32,
        candidates: &[XnorDesc32],
        top_k: usize,
    ) -> Vec<u32> {
        xnor_prefilter_top_k_32(query, candidates, top_k)
    }

    /// Whether the single-pass fused temporal-spatial denoiser is enabled (defaults to `false`).
    #[inline]
    #[must_use]
    pub const fn use_fused_denoiser(&self) -> bool {
        self.use_fused_denoiser
    }

    /// Enable or disable the single-pass fused temporal-spatial denoiser (`WGSL_FOREPLAY_DENOISER_FUSED_TEMP_SPATIAL`).
    #[inline]
    pub fn set_use_fused_denoiser(&mut self, enabled: bool) {
        self.use_fused_denoiser = enabled;
    }

    /// Number of single-pass fused denoiser compute dispatches executed by this pipeline.
    #[inline]
    #[must_use]
    pub const fn fused_denoiser_dispatches(&self) -> u64 {
        self.fused_denoiser_dispatches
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

    /// Most recent analytic dimmer/switch history reweight ratio applied when lighting changed
    /// without a camera cut (`1.0` when unchanged or reset).
    #[inline]
    #[must_use]
    pub const fn last_light_reweight_ratio(&self) -> f32 {
        self.last_light_reweight_ratio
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
        let slice = rb.slice(0..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| RenderHardwareError::Execution(format!("cm_aux_rb recv: {e}")))?
            .map_err(|e| RenderHardwareError::Execution(format!("cm_aux_rb map: {e}")))?;
        let range = slice
            .get_mapped_range()
            .map_err(|e| RenderHardwareError::Execution(format!("cm_aux_rb range: {e}")))?;
        let out: Vec<CausalSurfaceEvalAux> = bytemuck::cast_slice(&range).to_vec();
        drop(range);
        rb.unmap();
        Ok(out)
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
        let slice = readback.slice(0..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| RenderHardwareError::Execution(format!("cm_gaussian_depth_rb recv: {e}")))?
            .map_err(|e| {
                RenderHardwareError::Execution(format!("cm_gaussian_depth_rb map: {e}"))
            })?;
        let range = slice.get_mapped_range().map_err(|e| {
            RenderHardwareError::Execution(format!("cm_gaussian_depth_rb range: {e}"))
        })?;
        let out = bytemuck::cast_slice(&range).to_vec();
        drop(range);
        readback.unmap();
        Ok(out)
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

    /// Clear temporal histories (camera cut / scene reset).
    pub fn reset_temporal_history(&mut self) {
        self.ray_frame_index = 0;
        self.prev_cam = None;
        self.prev_jitter = [0.0, 0.0];
        self.prev_dominant_light_luma = None;
        self.last_light_reweight_ratio = 1.0;
        if let Some(sr) = &mut self.sr_upscaler {
            sr.reset_history();
        }
    }

    /// Incrementally synchronize `input.draw_items`, `input.draw_item_extras`,
    /// `input.multimeshes`, and `input.lights` into [`GpuSceneContract`] preserving
    /// `StructureVersion` vs `TransformVersion` and [`LightRemap`] continuity.
    pub fn sync_scene_from_unified(&mut self, input: &UnifiedRenderFrameInput) -> SceneDirtyState {
        let mut desired_instances: Vec<(u64, InstanceId)> =
            Vec::with_capacity(input.draw_items.len());
        let mut any_moving_caster = false;

        for (idx, item) in input.draw_items.iter().enumerate() {
            if item.vertices.is_empty() || item.indices.len() < 3 {
                continue;
            }
            let extra = input.draw_item_extras.get(idx).copied().unwrap_or_default();
            let stable_key = extra
                .stable_instance_id
                .unwrap_or_else(|| 0x1000_0000_u64.wrapping_add(idx as u64));

            let item_ior: f32 = if (extra.instance_flags & INSTANCE_FLAG_GLASS_OR_WATER) != 0 {
                1.33
            } else if item.albedo_color[3] < 0.9 {
                1.5
            } else {
                0.0
            };

            // Hash local mesh geometry (+ dielectric IOR) so identical meshes reuse 1 BLAS
            // without aliasing opaque geometry against glass/water casters.
            let mut m_hash = FNV1A_64_OFFSET;
            fnv1a_mix_u64(&mut m_hash, item.vertices.len() as u64);
            fnv1a_mix_u64(&mut m_hash, item.indices.len() as u64);
            fnv1a_mix_u64(&mut m_hash, u64::from(item_ior.to_bits()));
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
                        item_ior,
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
            fnv1a_mix_u64(&mut mat_h, u64::from(item_ior.to_bits()));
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
                        if item_ior > 0.0 { item_ior } else { 1.5 },
                        0.0,
                    ];
                    self.contract.upsert_material(id, desc);
                    self.mat_by_hash.insert(mat_h, id);
                    id
                }
            };

            let mut flags = extra.instance_flags;
            let moved_from_extra = extra
                .prev_model_matrix
                .is_some_and(|pm| pm != item.model_matrix);
            let existing = self
                .draw_instance_ids
                .iter()
                .find(|&&(k, _)| k == stable_key)
                .map(|&(_, id)| id);
            if let Some(inst_id) = existing {
                let prev_entry = self.contract.instance(inst_id).cloned();
                let moved_since_prev = prev_entry
                    .as_ref()
                    .is_some_and(|e| e.local_to_world != item.model_matrix);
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
                desired_instances.push((stable_key, inst_id));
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
                desired_instances.push((stable_key, inst_id));
            }
        }

        // Remove draw instances that disappeared
        for &(old_key, old_id) in &self.draw_instance_ids {
            if !desired_instances.iter().any(|&(k, _)| k == old_key) {
                self.contract.remove_instance(old_id);
            }
        }
        self.draw_instance_ids = desired_instances;

        // MultiMesh instances sync
        let mut new_mm_ids: Vec<Vec<InstanceId>> = Vec::with_capacity(input.multimeshes.len());
        for (mm_idx, mm_draw) in input.multimeshes.iter().enumerate() {
            if mm_draw.vertices.is_empty() || mm_draw.indices.len() < 3 {
                new_mm_ids.push(Vec::new());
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
                        0.0,
                    );
                    self.contract
                        .upsert_mesh(ContractMeshAsset::from_triangles(id, tris, None));
                    self.mesh_by_hash.insert(m_hash, id);
                    id
                }
            };
            let prev_ids = self
                .mm_instance_ids
                .get(mm_idx)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let insts = mm_draw.multimesh.instances();
            let mut cur_ids = Vec::with_capacity(insts.len());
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
                if let Some(&id) = prev_ids.get(ii) {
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
                    cur_ids.push(id);
                } else {
                    let id = self.contract.alloc_instance_id();
                    self.contract
                        .upsert_instance(id, mesh_id, mat_id, xf, INSTANCE_FLAG_NONE);
                    cur_ids.push(id);
                }
            }
            for &old_id in prev_ids.iter().skip(insts.len()) {
                self.contract.remove_instance(old_id);
            }
            new_mm_ids.push(cur_ids);
        }
        for old_vec in self.mm_instance_ids.iter().skip(input.multimeshes.len()) {
            for &old_id in old_vec {
                self.contract.remove_instance(old_id);
            }
        }
        self.mm_instance_ids = new_mm_ids;

        // Incremental Light sync preserving LightRemap continuity across additions/deletions
        let desired_lights: Vec<RaysHouseLight> =
            input.lights.iter().map(clustered_to_rays_light).collect();
        let mut new_light_ids: Vec<(LightId, RaysHouseLight)> =
            Vec::with_capacity(desired_lights.len());
        let mut removed_any = false;
        if self.light_ids.len() > desired_lights.len() {
            for &(old_lid, _) in self.light_ids.iter().skip(desired_lights.len()) {
                self.contract.remove_light(old_lid);
                removed_any = true;
            }
        }
        for (li, &rl) in desired_lights.iter().enumerate() {
            if let Some(&(lid, prev_rl)) = self.light_ids.get(li) {
                if prev_rl != rl {
                    self.contract.upsert_light(ContractLightEntry {
                        id: lid,
                        light: rl,
                        tri_vertices: None,
                        source_instance: None,
                    });
                }
                new_light_ids.push((lid, rl));
            } else {
                let lid = self.contract.alloc_light_id();
                self.contract.upsert_light(ContractLightEntry {
                    id: lid,
                    light: rl,
                    tri_vertices: None,
                    source_instance: None,
                });
                new_light_ids.push((lid, rl));
            }
        }
        let _ = removed_any;
        self.light_ids = new_light_ids;

        // Incremental dynamic combustion lights extracted from Causal Matsynth burning cells -> LightTree
        let desired_comb = self.causal_matsynth.combustion_lights();
        self.last_combustion_light_count = desired_comb.len() as u32;
        if self.combustion_light_ids.len() > desired_comb.len() {
            for &(old_lid, _) in self.combustion_light_ids.iter().skip(desired_comb.len()) {
                self.contract.remove_light(old_lid);
            }
        }
        let mut new_comb_ids: Vec<(LightId, RaysHouseLight)> =
            Vec::with_capacity(desired_comb.len());
        for (ci, &cl) in desired_comb.iter().enumerate() {
            if let Some(&(lid, prev_cl)) = self.combustion_light_ids.get(ci) {
                if prev_cl != cl {
                    self.contract.upsert_light(ContractLightEntry {
                        id: lid,
                        light: cl,
                        tri_vertices: None,
                        source_instance: None,
                    });
                }
                new_comb_ids.push((lid, cl));
            } else {
                let lid = self.contract.alloc_light_id();
                self.contract.upsert_light(ContractLightEntry {
                    id: lid,
                    light: cl,
                    tri_vertices: None,
                    source_instance: None,
                });
                new_comb_ids.push((lid, cl));
            }
        }
        self.combustion_light_ids = new_comb_ids;
        self.has_moving_caster = any_moving_caster;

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
            self.shaders = Some(RayPipelineGpuShaders::compile(device, ray_query_hw));
        }

        // Ensure fallback scene buffers exist once before any snapshot upload
        self.ensure_scene_placeholder_buffers(device, queue);

        // Pump live SASOS demand-paged ray fault ring
        if self.sasos_fault_ring_enabled {
            let _receipt = self.sasos_fault_ring.pump_frame(self.ray_frame_index, true);
            self.sasos_frames_pumped = self.sasos_frames_pumped.saturating_add(1);
        }

        // 1. Incremental GpuSceneContract sync (zero duplicate scene copies)
        let versions = self.sync_scene_from_unified(input);
        let struct_changed = versions.needs_structure_rebuild(self.last_synced_versions);
        let xf_changed = versions.needs_transform_update(self.last_synced_versions);
        let mat_changed = versions.needs_material_update(self.last_synced_versions);
        let light_changed = versions.needs_light_rebuild(self.last_synced_versions);

        // 1b. Automatic camera-cut broadcast: hard teleports/snap-turns invalidate temporal
        //     history across denoiser, ReSTIR, and ForeplaySR on frame 0 (no cross-shot smears).
        let camera_cut = self.prev_cam.is_some_and(|prev| {
            detect_camera_cut(
                &prev,
                active_cam,
                DEFAULT_CAMERA_CUT_DIST_M,
                DEFAULT_CAMERA_CUT_COS_ANGLE,
            )
        });
        if camera_cut {
            self.reset_temporal_history();
        }
        // Track dominant light dimmer/switch steps without a camera cut via exact 0-frame
        // multiplicative analytic ratio reweighting.
        let mut curr_dominant_light_luma = 0.0_f32;
        let mut total_light_luma = 0.0_f32;
        for l in &input.lights {
            let luma = (0.2126 * l.color[0] + 0.7152 * l.color[1] + 0.0722 * l.color[2]).max(0.0)
                * l.energy.max(0.0);
            if luma.is_finite() {
                curr_dominant_light_luma = curr_dominant_light_luma.max(luma);
                total_light_luma += luma;
            }
        }
        if !camera_cut && light_changed {
            if let Some(prev_luma) = self.prev_dominant_light_luma
                && prev_luma > 0.0
            {
                let dominant_share = if total_light_luma > 0.0 {
                    (curr_dominant_light_luma / total_light_luma).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                self.last_light_reweight_ratio = analytic_light_ratio_reweight(
                    [1.0, 1.0, 1.0],
                    prev_luma,
                    curr_dominant_light_luma,
                    dominant_share,
                )[0];
            } else {
                self.last_light_reweight_ratio = 1.0;
            }
        } else {
            self.last_light_reweight_ratio = 1.0;
        }
        self.prev_dominant_light_luma = Some(curr_dominant_light_luma);
        let invalidate_history = self.has_moving_caster || light_changed || camera_cut;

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

        // 2. Trace resolution & ForeplaySR config (auto-clamped to <= 128 MiB per storage binding)
        let vram_report = Self::estimate_trace_vram_bytes_with_modes(
            w,
            h,
            ray_cfg,
            self.use_fused_denoiser,
            self.soma_hologram_enabled,
            self.turbo_pt_enabled,
            self.relight_splat_count > 0,
        );
        let tw = vram_report.trace_width;
        let th = vram_report.trace_height;
        let scale = vram_report.effective_scale;
        let trace_pixels = (tw as usize) * (th as usize);
        let full_pixels = (w as usize) * (h as usize);

        let use_sr = vram_report.use_sr;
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

        // 3. Ensure persistent feature-gated & lifetime-aliased trace buffers in GpuBufferPool.
        // Work-substitution: when Soma-Hologram RT is active, its 16 KiB packed f16x2 lobe +
        // .handbook hard-occlusion clamp substitutes for the redundant M3 RT GI / NRC / PG bounce.
        let gi_active = !self.soma_hologram_enabled
            && (ray_cfg.enable_rt_gi_bounce || ray_cfg.enable_haar_nrc || ray_cfg.enable_restir_pg);
        let need_m2 = ray_cfg.enable_restir_di;
        let need_den = ray_cfg.enable_foreplay_denoiser;
        let nrc_samp_count = trace_pixels.min(1024);

        let surf_bytes = vram_report.trace_surf_bytes;
        let prev_surf_bytes = vram_report.prev_surf_bytes;
        let mv_bytes = vram_report.trace_mv_bytes;
        let res_bytes = vram_report.di_reservoirs_bytes / 2;
        let guide_bytes = vram_report.denoiser_guide_bytes;
        let din_bytes = vram_report.denoiser_in_bytes;
        let mem8_bytes = vram_report.denoiser_mem8_bytes / 2;
        let state_bytes = vram_report.denoiser_state_bytes / 2;
        let trace_hdr_bytes = vram_report.trace_hdr_bytes;
        let nrc_out_bytes = vram_report.nrc_out_bytes;
        let nrc_s_bytes = vram_report.nrc_samples_bytes;
        let scratch_a_bytes = vram_report.scratch_a_bytes;
        let scratch_b_bytes = vram_report.scratch_b_bytes;

        debug_assert!(
            vram_report.fits_128mib_per_binding,
            "Rays House trace binding {} B exceeds 128 MiB limit",
            vram_report.max_single_binding_bytes
        );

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
            wgpu::BufferUsages::empty(),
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
            "rh_scratch_a",
            scratch_a_bytes,
            wgpu::BufferUsages::empty(),
        );
        self.pool.ensure_storage(
            device,
            "rh_scratch_b",
            scratch_b_bytes,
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
                wgpu::BufferUsages::STORAGE,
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
                wgpu::BufferUsages::STORAGE,
            );
            self.pool.write_slice(
                device,
                queue,
                "rh_nrc_w_sgd",
                &sgd_fp16,
                wgpu::BufferUsages::STORAGE,
            );
            self.pool.write_slice(
                device,
                queue,
                "rh_nrc_w_ema",
                &ema_fp16,
                wgpu::BufferUsages::STORAGE,
            );
            self.pool.write_slice(
                device,
                queue,
                "rh_nrc_wavelet",
                wv_slice,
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

        // 4. Write per-frame uniforms
        let amb_c = input.config.scene.gi.ambient_color;
        let amb_e = input.config.scene.gi.ambient_energy;
        let flags_mask = u32::from(ray_cfg.enable_rt_shadows)
            | (u32::from(ray_cfg.enable_restir_di) << 1)
            | (u32::from(ray_cfg.enable_rt_gi_bounce) << 2)
            | (u32::from(ray_cfg.enable_foreplay_denoiser) << 3)
            | (u32::from(use_sr) << 4)
            | (u32::from(ray_cfg.enable_haar_nrc) << 5)
            | (u32::from(ray_cfg.enable_restir_pg) << 6)
            | (u32::from(!input.occluders.is_empty()) << 7);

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
                20.0,
                if invalidate_history { 1.0 } else { 0.0 },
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
            dims: [tw, th, self.ray_frame_index, u32::from(invalidate_history)],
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

        // 5. Build GPU LightTree if needed (0 readbacks)
        let need_light_tree = ray_cfg.enable_restir_di
            && (snap_lights_len > 0 && versions.light_version.0 != self.last_light_tree_version);
        if need_light_tree {
            self.build_light_tree_gpu(device, queue);
            self.last_light_tree_version = versions.light_version.0;
            self.light_tree_ready = true;
        } else if !self.light_tree_ready {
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

        // Prepare RadianceCascadeTier & ContactShadowSdfPass composable helpers when GI active
        if gi_active {
            let rc_needed = self.radiance_cascade.is_none();
            if rc_needed {
                self.radiance_cascade = Some(RadianceCascadeTier::new(device, tw, th, 16));
            }
            let surf_gen = self.pool.generation_hash(&["rh_trace_surf"], &[], &[]);
            if self.rc_ext_bg_key != (surf_gen, 0) || self.rc_ext_bg.is_none() {
                let rc = self.radiance_cascade.as_ref().unwrap();
                self.rc_ext_bg = Some(rc.create_external_surface_bind_group(
                    device,
                    self.pool.buffer("rh_trace_surf"),
                    None,
                ));
                self.rc_ext_bg_key = (surf_gen, 0);
            }

            if !input.occluders.is_empty() {
                if self.contact_shadow.is_none() {
                    self.contact_shadow = Some(ContactShadowSdfPass::new(device, tw, th, 64));
                }
                let sdf_occs: Vec<GpuSdfOccluder> = input
                    .occluders
                    .iter()
                    .take(64)
                    .map(|o| {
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
                    })
                    .collect();
                self.pool.write_slice(
                    device,
                    queue,
                    "rh_sdf_occluders",
                    &sdf_occs,
                    wgpu::BufferUsages::STORAGE,
                );
                let cs_gen =
                    self.pool
                        .generation_hash(&["rh_trace_surf", "rh_sdf_occluders"], &[], &[]);
                if self.cs_ext_bg_key != (cs_gen, 0) || self.cs_ext_bg.is_none() {
                    let cs_pass = self.contact_shadow.as_ref().unwrap();
                    self.cs_ext_bg = Some(cs_pass.create_external_surface_bind_group(
                        device,
                        self.pool.buffer("rh_trace_surf"),
                        Some(self.pool.buffer("rh_sdf_occluders")),
                    ));
                    self.cs_ext_bg_key = (cs_gen, 0);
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

        // 6. Ensure cached BindGroups (0 steady-state allocs) + sync PersistentBindTable
        self.ensure_pipeline_bind_groups(
            device,
            resolved_backend,
            full_surface_buf,
            full_decal_surf_buf,
            full_hdr_stor_buf,
            surface_buf_tag,
        );
        self.sync_persistent_handle_table(device, queue, tw * th);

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
                    "rh_scratch_a",
                    "rh_trace_hdr",
                ],
            );
        }

        if self.use_fused_denoiser && need_den {
            let dt_bgl = &self.shaders.as_ref().unwrap().layouts.denoiser_temp_bgl;
            if self.fused_den_pipe.is_none() {
                let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("rh_denoiser_fused_sm"),
                    source: wgpu::ShaderSource::Wgsl(
                        WGSL_FOREPLAY_DENOISER_FUSED_TEMP_SPATIAL.into(),
                    ),
                });
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("rh_denoiser_fused_pl"),
                    bind_group_layouts: &[Some(dt_bgl)],
                    immediate_size: 0,
                });
                self.fused_den_pipe = Some(device.create_compute_pipeline(
                    &wgpu::ComputePipelineDescriptor {
                        label: Some("rh_denoiser_fused_pipe"),
                        layout: Some(&pl),
                        module: &sm,
                        entry_point: Some("main"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    },
                ));
            }
            for (bg_df, pm, cm, ps, cs_k) in [
                (
                    "bg_rh_den_fused_a",
                    "rh_mem8_b",
                    "rh_mem8_a",
                    "rh_state_b",
                    "rh_state_a",
                ),
                (
                    "bg_rh_den_fused_b",
                    "rh_mem8_a",
                    "rh_mem8_b",
                    "rh_state_a",
                    "rh_state_b",
                ),
            ] {
                let _ = self.pool.ensure_buffer_bind_group(
                    device,
                    bg_df,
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
                        "rh_scratch_a",
                    ],
                );
            }
        }

        let even = (self.ray_frame_index & 1) == 0;
        let di_prev_key = if even { "rh_di_res_b" } else { "rh_di_res_a" };
        let di_curr_key = if even { "rh_di_res_a" } else { "rh_di_res_b" };
        let mem_prev_key = if even { "rh_mem8_b" } else { "rh_mem8_a" };
        let mem_curr_key = if even { "rh_mem8_a" } else { "rh_mem8_b" };
        let st_prev_key = if even { "rh_state_b" } else { "rh_state_a" };
        let st_curr_key = if even { "rh_state_a" } else { "rh_state_b" };

        let (wg_x, wg_y) = compute_image_dispatch_dims(tw, th);
        let (full_wg_x, full_wg_y) = compute_image_dispatch_dims(w, h);
        let shaders = self.shaders.as_ref().expect("shaders");
        let use_rq = resolved_backend == RayBackendKind::WgpuRayQuery && shaders.prep_rq.is_some();

        let mut rt_shadow_pass_ms = 0.0_f64;
        let mut rt_gi_pass_ms = 0.0_f64;
        let mut denoiser_ms = 0.0_f64;

        // 7 + 8 + 9: Single fused command encoder for Prep + M1/M2 + M3 GI + Denoise/Resolve
        // + Soma + TurboPT + Volumetrics (+ Blit when `!use_sr`), collapsing 4 -> 1 GPU submit
        // on the common path (`2` textual `queue.submit()` sites when `use_sr` invokes SR's submit).
        // Safe because every `queue.write_buffer`/`pool.write_*` inside RC, CS, Soma, TurboPT, and
        // Volumetrics targets buffers private to those passes (never read by an earlier pass).
        let t_shadow = Instant::now();
        let scope = cfg!(debug_assertions)
            .then(|| device.push_error_scope(wgpu::ErrorFilter::Validation));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rh_frame_encoder"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_prep_guide_pass"),
                timestamp_writes: None,
            });
            if use_rq {
                pass.set_pipeline(shaders.prep_rq.as_ref().unwrap());
                pass.set_bind_group(0, self.pool.bind_group("bg_rh_prep_rq"), &[]);
            } else {
                pass.set_pipeline(&shaders.prep_cwbvh8);
                pass.set_bind_group(0, self.pool.bind_group("bg_rh_prep_cwbvh8"), &[]);
            }
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        if self.causal_matsynth.is_active() {
            self.causal_matsynth
                .encode_eval_pass(&mut enc, &self.pool, tw, th);
        }

        if need_den {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_guide_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&shaders.build_guide);
            pass.set_bind_group(0, self.pool.bind_group("bg_rh_guide"), &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        if ray_cfg.enable_restir_di {
            let bg_init_key = if even {
                "bg_rh_m2_init_a"
            } else {
                "bg_rh_m2_init_b"
            };
            let bg_vis_key = if use_rq {
                if even {
                    "bg_rh_m2_vis_rq_a"
                } else {
                    "bg_rh_m2_vis_rq_b"
                }
            } else if even {
                "bg_rh_m2_vis_cwbvh8_a"
            } else {
                "bg_rh_m2_vis_cwbvh8_b"
            };
            let bg_spat_key = if even {
                "bg_rh_m2_spat_a"
            } else {
                "bg_rh_m2_spat_b"
            };
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_m2_restir_di_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&shaders.m2_init);
            pass.set_bind_group(0, self.pool.bind_group(bg_init_key), &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);

            if use_rq {
                pass.set_pipeline(shaders.m2_vis_rq.as_ref().unwrap());
            } else {
                pass.set_pipeline(&shaders.m2_vis_cwbvh8);
            }
            pass.set_bind_group(0, self.pool.bind_group(bg_vis_key), &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);

            pass.set_pipeline(&shaders.m2_spatial);
            pass.set_bind_group(0, self.pool.bind_group(bg_spat_key), &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        } else if ray_cfg.enable_rt_shadows {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_m1_rt_shadows_pass"),
                timestamp_writes: None,
            });
            if use_rq {
                pass.set_pipeline(shaders.m1_rq.as_ref().unwrap());
                pass.set_bind_group(0, self.pool.bind_group("bg_rh_m1_rq"), &[]);
            } else {
                pass.set_pipeline(&shaders.m1_cwbvh8);
                pass.set_bind_group(0, self.pool.bind_group("bg_rh_m1_cwbvh8"), &[]);
            }
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        } else {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_seed_denoiser_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&shaders.seed_hdr);
            pass.set_bind_group(0, self.pool.bind_group("bg_rh_seed_hdr"), &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        if has_relight_splats {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_relight_splat_direct_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&shaders.relight_splat_direct);
            pass.set_bind_group(0, self.pool.bind_group("bg_rh_splat_direct"), &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        if ray_cfg.enable_rt_shadows || ray_cfg.enable_restir_di {
            rt_shadow_pass_ms = t_shadow.elapsed().as_secs_f64() * 1000.0;
        }

        // 8. Milestone 3: 1-Bounce RT GI + ReSTIR PG + Haar-NRC + RadianceCascadeTier + ContactShadowSdfPass
        if gi_active {
            let t_gi = Instant::now();
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rh_m3_bounce_shade_pass"),
                    timestamp_writes: None,
                });
                if use_rq {
                    pass.set_pipeline(shaders.m3_bounce_rq.as_ref().unwrap());
                    pass.set_bind_group(0, self.pool.bind_group("bg_rh_m3_bounce_rq"), &[]);
                } else {
                    pass.set_pipeline(&shaders.m3_bounce_cwbvh8);
                    pass.set_bind_group(0, self.pool.bind_group("bg_rh_m3_bounce_cwbvh8"), &[]);
                }
                pass.dispatch_workgroups(wg_x, wg_y, 1);

                if use_rq {
                    pass.set_pipeline(shaders.m3_shade_rq.as_ref().unwrap());
                    pass.set_bind_group(0, self.pool.bind_group("bg_rh_m3_shade_rq"), &[]);
                } else {
                    pass.set_pipeline(&shaders.m3_shade_cwbvh8);
                    pass.set_bind_group(0, self.pool.bind_group("bg_rh_m3_shade_cwbvh8"), &[]);
                }
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }

            if ray_cfg.enable_haar_nrc {
                let (n_wx, n_wy) = compute_2d_dispatch_dims(trace_pixels as u32, 64);
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rh_m3_haar_nrc_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&shaders.nrc_prep);
                pass.set_bind_group(0, self.pool.bind_group("bg_rh_nrc_prep"), &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);

                pass.set_pipeline(&shaders.nrc_train);
                pass.set_bind_group(0, self.pool.bind_group("bg_rh_nrc_train"), &[]);
                pass.dispatch_workgroups(1, 1, 1);

                pass.set_pipeline(&shaders.nrc_infer);
                pass.set_bind_group(0, self.pool.bind_group("bg_rh_nrc_infer"), &[]);
                pass.dispatch_workgroups(n_wx, n_wy, 1);
            }

            if let (Some(rc), Some(rc_bg)) = (&self.radiance_cascade, &self.rc_ext_bg) {
                let mut lz_cfg = LumenZeroConfig::default();
                lz_cfg.width = tw;
                lz_cfg.height = th;
                lz_cfg.sky_zenith = [
                    (amb_c[0] * amb_e).max(0.002),
                    (amb_c[1] * amb_e).max(0.002),
                    (amb_c[2] * amb_e).max(0.002),
                ];
                rc.encode_bound_pass(
                    queue,
                    &mut enc,
                    rc_bg,
                    &lz_cfg,
                    u64::from(self.ray_frame_index),
                    0,
                );
            }
            if !input.occluders.is_empty()
                && let (Some(cs_pass), Some(cs_bg)) = (&self.contact_shadow, &self.cs_ext_bg)
            {
                let sun_dir = input
                    .lights
                    .iter()
                    .find(|l| l.light_type == HardwareLightType::Directional)
                    .map_or(Vec3::new(0.4, 0.8, 0.4), |l| -Vec3::from_array(l.direction));
                cs_pass.encode_bound_pass(
                    queue,
                    &mut enc,
                    cs_bg,
                    tw,
                    th,
                    sun_dir,
                    2.0,
                    input.occluders.len().min(64) as u32,
                    8,
                );
            }

            if has_relight_splats {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rh_relight_splat_bounce_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&shaders.relight_splat_bounce);
                pass.set_bind_group(0, self.pool.bind_group("bg_rh_splat_bounce"), &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }

            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rh_m3_combine_gi_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&shaders.combine_gi);
                pass.set_bind_group(0, self.pool.bind_group("bg_rh_combine_gi"), &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            rt_gi_pass_ms = t_gi.elapsed().as_secs_f64() * 1000.0;
        }

        // 9. Causal Matsynth Shade + ForeplayDenoiser + Resolve + Radiative Drying Feedback + ForeplaySR + Blit
        let t_den = Instant::now();
        if self.causal_matsynth.is_active() {
            self.causal_matsynth
                .encode_shade_pass(&mut enc, &self.pool, tw, th);
        }
        if ray_cfg.enable_foreplay_denoiser {
            if self.use_fused_denoiser {
                let bg_df = if even {
                    "bg_rh_den_fused_a"
                } else {
                    "bg_rh_den_fused_b"
                };
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rh_foreplay_denoiser_fused_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(self.fused_den_pipe.as_ref().expect("fused_den_pipe"));
                pass.set_bind_group(0, self.pool.bind_group(bg_df), &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
                self.fused_denoiser_dispatches =
                    self.fused_denoiser_dispatches.saturating_add(1);
            } else {
                let bg_dt = if even {
                    "bg_rh_den_temp_a"
                } else {
                    "bg_rh_den_temp_b"
                };
                let bg_du = if even {
                    "bg_rh_den_unet_a"
                } else {
                    "bg_rh_den_unet_b"
                };
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rh_foreplay_denoiser_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&shaders.denoiser_temp);
                pass.set_bind_group(0, self.pool.bind_group(bg_dt), &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);

                pass.set_pipeline(&shaders.denoiser_unet);
                pass.set_bind_group(0, self.pool.bind_group(bg_du), &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_resolve_trace_hdr_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&shaders.resolve_hdr);
            pass.set_bind_group(0, self.pool.bind_group("bg_rh_resolve_hdr"), &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        if self.causal_matsynth.is_active() {
            self.causal_matsynth
                .encode_radiative_feedback_pass(&mut enc, &self.pool, tw, th);
        }
        if need_m2 {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_pack_prev_surf_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&shaders.pack_prev_surf);
            pass.set_bind_group(0, self.pool.bind_group("bg_rh_pack_prev_surf"), &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        // 9b. Real opt-in GPU Soma-Hologram RT (MultiResHoloGrid16K v2 + .handbook direct-only clamp
        //     + hysteretic surprise gate) encoded directly into `rh_frame_encoder`.
        if self.soma_hologram_enabled {
            self.execute_soma_hologram_pass(device, queue, &mut enc, input, versions, tw, th)?;
        }
        // 9c. Real opt-in GPU PathTracingTurbo (BVH2 + HeroWavelength4 + power-weighted CDF +
        //     optional Soma surprise-mask fusion + firefly roll-off) folded into the same encoder.
        if self.turbo_pt_enabled {
            self.execute_turbo_pt_pass(
                device, queue, &mut enc, input, active_cam, versions, tw, th,
            )?;
        }
        // 9d. Depth-aware volumetric plume compositor (waterfall mist, 42° rainbow spray,
        //     3D buoyant campfire flames) folded into the same encoder — zero extra `queue.submit()`.
        if !self.volumetric_plumes.is_empty() {
            let fwd = (active_cam.rotation * Vec3::NEG_Z).normalize_or(Vec3::NEG_Z);
            let up = (active_cam.rotation * Vec3::Y).normalize_or(Vec3::Y);
            let right = fwd.cross(up).normalize_or(Vec3::X);
            let tan_half = (active_cam.fov_y_radians * 0.5).tan().max(1e-3);
            let sun_dir = input
                .lights
                .first()
                .map_or(Vec3::new(0.45, 0.78, 0.42).normalize(), |l| {
                    if l.light_type == HardwareLightType::Directional {
                        (-Vec3::from_array(l.direction)).normalize_or(Vec3::Y)
                    } else {
                        Vec3::from_array(l.position).normalize_or(Vec3::Y)
                    }
                });
            let vol_u = VolumetricPlumeUniforms {
                cam_origin_time: [
                    active_cam.position.x,
                    active_cam.position.y,
                    active_cam.position.z,
                    (self.ray_frame_index as f32) / 60.0,
                ],
                cam_forward_tan_half: [fwd.x, fwd.y, fwd.z, tan_half],
                cam_right_aspect: [right.x, right.y, right.z, (tw as f32) / (th.max(1) as f32)],
                cam_up_pad: [up.x, up.y, up.z, 0.0],
                sun_dir_g: [sun_dir.x, sun_dir.y, sun_dir.z, 0.55],
                dims_count: [tw, th, self.volumetric_plumes.len() as u32, self.ray_frame_index],
            };
            self.volumetric_compositor.encode_composite(
                device,
                queue,
                &mut self.pool,
                &mut enc,
                &vol_u,
                &self.volumetric_plumes,
            );
        }
        // 9e. When SR is off, fold `blit_final` directly into `rh_frame_encoder` (1 submit/frame).
        if !use_sr {
            let blit_bgl = &self.shaders.as_ref().unwrap().layouts.blit_final_bgl;
            let blit_gen = self.pool.generation_hash(
                &["rh_u", "rh_trace_hdr"],
                &[],
                &[0, final_hdr_tex_tag, full_hdr_stor_buf.size()],
            );
            let _ = self
                .pool
                .ensure_bind_group_with("bg_rh_blit_direct", blit_gen, |v| {
                    build_blit_bind_group(
                        device,
                        "bg_rh_blit_direct",
                        blit_bgl,
                        v.buf("rh_u"),
                        v.buf("rh_trace_hdr"),
                        full_hdr_stor_buf,
                        final_hdr_tex_view,
                    )
                });
            let shaders = self.shaders.as_ref().unwrap();
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_blit_final_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&shaders.blit_final);
            pass.set_bind_group(0, self.pool.bind_group("bg_rh_blit_direct"), &[]);
            pass.dispatch_workgroups(full_wg_x, full_wg_y, 1);
        }
        queue.submit(Some(enc.finish()));
        if let Some(scope) = scope
            && let Some(err) = pollster::block_on(scope.pop())
        {
            return Err(RenderHardwareError::Execution(format!(
                "Rays House frame validation error: {err}"
            )));
        }

        // Upscale via ForeplaySR if trace_resolution_scale < 1.0, then blit straight to u_final_hdr
        if use_sr {
            let blit_bgl = &self.shaders.as_ref().unwrap().layouts.blit_final_bgl;
            let sr = self.sr_upscaler.as_mut().expect("sr_upscaler");
            let trace_hdr_buf = self.pool.buffer("rh_trace_hdr");
            let trace_mv_buf = self.pool.buffer("rh_trace_mv");
            let pass_react = need_den && !self.use_fused_denoiser;
            let reactive_detail_buf = if pass_react {
                Some(self.pool.buffer("rh_scratch_b"))
            } else {
                None
            };
            let sr_in_tag = if pass_react {
                self.pool.generation_hash(
                    &["rh_trace_hdr", "rh_trace_mv", "rh_scratch_b"],
                    &[],
                    &[1],
                )
            } else {
                self.pool
                    .generation_hash(&["rh_trace_hdr", "rh_trace_mv"], &[], &[0])
            };
            let sr_res = sr.upscale_resident_buffers_with_reactive(
                device,
                queue,
                trace_hdr_buf,
                trace_mv_buf,
                reactive_detail_buf,
                sr_in_tag,
            )?;
            let sr_final_buf = sr_res.final_hdr_buf;
            let blit_gen = self.pool.generation_hash(
                &["rh_u"],
                &[],
                &[
                    1,
                    final_hdr_tex_tag,
                    sr_final_buf.size(),
                    full_hdr_stor_buf.size(),
                ],
            );
            let _ = self
                .pool
                .ensure_bind_group_with("bg_rh_blit_sr", blit_gen, |v| {
                    build_blit_bind_group(
                        device,
                        "bg_rh_blit_sr",
                        blit_bgl,
                        v.buf("rh_u"),
                        sr_final_buf,
                        full_hdr_stor_buf,
                        final_hdr_tex_view,
                    )
                });
            let shaders = self.shaders.as_ref().unwrap();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rh_blit_final_encoder"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rh_blit_final_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&shaders.blit_final);
                pass.set_bind_group(0, self.pool.bind_group("bg_rh_blit_sr"), &[]);
                pass.dispatch_workgroups(full_wg_x, full_wg_y, 1);
            }
            queue.submit(Some(enc.finish()));
        }

        if ray_cfg.enable_foreplay_denoiser || ray_cfg.enable_foreplay_sr {
            denoiser_ms = t_den.elapsed().as_secs_f64() * 1000.0;
        }

        self.prev_cam = Some(*active_cam);
        self.prev_jitter = jitter_px;
        self.ray_frame_index = self.ray_frame_index.wrapping_add(1);
        let _ = (
            di_prev_key,
            di_curr_key,
            mem_prev_key,
            mem_curr_key,
            st_prev_key,
            st_curr_key,
        );

        let live_trace_bytes = vram_report.total_bytes;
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
            + self.causal_matsynth.vram_bytes(&self.pool);

        Ok(RayPipelineStepOutput {
            rt_shadow_pass_ms,
            rt_gi_pass_ms,
            denoiser_ms,
            rt_backend_used: resolved_backend,
            rt_vram_bytes,
            blas_rebuilt: self.last_blas_rebuilt,
            tlas_updated: self.last_tlas_updated,
            dgf_cluster_count: self.last_dgf_cluster_count,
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

    fn build_light_tree_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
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

        let shaders = self.shaders.as_ref().unwrap();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rh_light_tree_build_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_light_tree_leaves_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&shaders.light_leaves);
            pass.set_bind_group(0, self.pool.bind_group("bg_rh_lt_leaves"), &[]);
            let (wx, wy) = compute_2d_dispatch_dims(leaf_cap as u32, 64);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        for (i, d) in (0..levels_count).rev().enumerate() {
            let level_len = 1u32 << d;
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_light_tree_levels_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&shaders.light_levels);
            pass.set_bind_group(
                0,
                self.pool.bind_group("bg_rh_lt_levels"),
                &[(i * ubo_align) as u32],
            );
            let (wx, wy) = compute_2d_dispatch_dims(level_len, 64);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        queue.submit(Some(enc.finish()));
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
        let ext_tag = fnv1a_bytes(&surface_buf_tag.to_le_bytes());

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
                        "rh_scratch_a",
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
                                    resource: v.buf("rh_scratch_a").as_entire_binding(),
                                },
                            ],
                        })
                    });
                let bg_s = self.pool.generation_hash(
                    &[
                        "rh_u",
                        "rh_scratch_a",
                        "rh_lights",
                        "rh_inst_meta",
                        "rh_raw_omm",
                        "rh_trace_hdr",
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
                                    resource: v.buf("rh_scratch_a").as_entire_binding(),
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
                                    resource: v.buf("rh_trace_hdr").as_entire_binding(),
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
                    "rh_scratch_a",
                ],
            );
            let s_bgl = &self.shaders.as_ref().unwrap().layouts.m3_shade_cwbvh8_bgl;
            let _ = self.pool.ensure_buffer_bind_group(
                device,
                "bg_rh_m3_shade_cwbvh8",
                s_bgl,
                &[
                    "rh_u",
                    "rh_scratch_a",
                    "rh_lights",
                    "rh_instances",
                    "rh_cwbvh_nodes",
                    "rh_cwbvh_tris",
                    "rh_cwbvh_omm",
                    "rh_trace_hdr",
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
                &["rh_u", "rh_trace_surf", "rh_scratch_b"],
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
                ],
            );
            let nrc_infer_bgl = &self.shaders.as_ref().unwrap().layouts.nrc_infer_bgl;
            let _ = self.pool.ensure_buffer_bind_group(
                device,
                "bg_rh_nrc_infer",
                nrc_infer_bgl,
                &[
                    "rh_nrc_infer_u",
                    "rh_scratch_b",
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
                "rh_scratch_a",
                "rh_trace_hdr",
                "rh_nrc_out",
                "rh_pg_cells",
                "rh_denoiser_in",
            ],
            &[],
            &[rc_size, cs_size, self.rc_ext_bg_key.0, self.cs_ext_bg_key.0],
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
                            resource: v.buf("rh_scratch_a").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: v.buf("rh_trace_hdr").as_entire_binding(),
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
                    "rh_scratch_b",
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
                    "rh_scratch_a",
                ],
            );
        }

        // Resolve Trace HDR
        let res_g = self.pool.generation_hash(
            &[
                "rh_u",
                "rh_trace_surf",
                "rh_denoiser_in",
                "rh_scratch_a",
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
                            resource: v.buf("rh_scratch_a").as_entire_binding(),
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

        // Compact PackedPrevSurface16 update (replaces full 64 B/px copy)
        let pack_prev_bgl = &self.shaders.as_ref().unwrap().layouts.pack_prev_surf_bgl;
        let _ = self.pool.ensure_buffer_bind_group(
            device,
            "bg_rh_pack_prev_surf",
            pack_prev_bgl,
            &["rh_u", "rh_trace_surf", "rh_prev_surf"],
        );
    }

    fn sync_persistent_handle_table(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        element_count: u32,
    ) {
        const SLOTS: [(&str, ResourceKind); 4] = [
            ("rh_instances", ResourceKind::GeoSlab),
            ("rh_denoiser_guide", ResourceKind::AuxSlab),
            ("rh_trace_hdr", ResourceKind::OutSlab),
            ("rh_u", ResourceKind::Uniform),
        ];

        let mut changed = false;
        for (idx, (buf_key, kind)) in SLOTS.iter().enumerate() {
            let gen_hash = self.pool.generation_hash(&[buf_key], &[], &[]);
            let size_bytes = self.pool.buffer(buf_key).size();
            let tracked = (gen_hash, size_bytes);
            if !self.ht_handles[idx].is_valid() || self.ht_tracked_keys[idx] != tracked {
                if self.ht_handles[idx].is_valid() {
                    self.handle_table.free(self.ht_handles[idx]);
                }
                let size_u32 = size_bytes.min(u32::MAX as u64) as u32;
                self.ht_handles[idx] = self.handle_table.register(0, size_u32, *kind);
                self.ht_tracked_keys[idx] = tracked;
                changed = true;
            }
        }

        // Size `rh_ht_table` dynamically from `slot_count().max(4) * 16` so registering
        // a 5th+ slot grows the pool buffer instead of overflowing `table_buf`.
        let required_table_bytes = self.handle_table.required_table_bytes();
        let prev_table_gen = self.pool.generation_hash(&["rh_ht_table"], &[], &[]);
        self.pool.ensure_storage(
            device,
            "rh_ht_table",
            required_table_bytes,
            wgpu::BufferUsages::COPY_DST,
        );
        let new_table_gen = self.pool.generation_hash(&["rh_ht_table"], &[], &[]);
        if new_table_gen != prev_table_gen && !self.handle_table.needs_rebuild() {
            self.handle_table.invalidate_bind_group();
        }
        self.pool.ensure_buffer(
            device,
            "rh_ht_frame_ids",
            std::mem::size_of::<HandleTableFrameIds>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );

        let needs_rebuild = changed || self.handle_table.needs_rebuild();
        if needs_rebuild {
            let frame_ids = HandleTableFrameIds {
                geo_slot: self.ht_handles[0].slot,
                aux_slot: self.ht_handles[1].slot,
                out_slot: self.ht_handles[2].slot,
                element_count,
            };
            queue.write_buffer(
                self.pool.buffer("rh_ht_frame_ids"),
                0,
                bytemuck::bytes_of(&frame_ids),
            );
        }

        let table_buf = self.pool.buffer("rh_ht_table");
        let geo_buf = self.pool.buffer("rh_instances");
        let aux_buf = self.pool.buffer("rh_denoiser_guide");
        let out_buf = self.pool.buffer("rh_trace_hdr");
        let frame_ids_buf = self.pool.buffer("rh_ht_frame_ids");
        let rebuilt = self.handle_table.needs_rebuild();
        let cached_bg = self.handle_table.ensure_bind_group(
            device,
            queue,
            table_buf,
            geo_buf,
            aux_buf,
            out_buf,
            frame_ids_buf,
        );
        if rebuilt || self.ht_cached_bg.is_none() {
            self.ht_cached_bg = Some(cached_bg.clone());
        }
    }

    fn execute_soma_hologram_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        input: &UnifiedRenderFrameInput,
        versions: SceneDirtyState,
        tw: u32,
        th: u32,
    ) -> Result<(), RenderHardwareError> {
        let n_px = (tw as usize) * (th as usize);
        let rad_bytes = (n_px * 16).max(16) as u64;
        let mask_bytes = (n_px * 4).max(16) as u64;
        let total_wg = (n_px as u32).div_ceil(1024).max(1);
        let wg_clamped_bytes = (total_wg as u64 * 4).max(16);

        // 1. Lazily compile single fused Soma Hologram pack+eval+apply compute pipeline (once).
        if self.soma_fused_pipe.is_none() {
            let bgl = create_compute_bgl(
                device,
                "rh_soma_fused_bgl",
                &[
                    ComputeBinding::Uniform,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRw,
                    ComputeBinding::StorageRw,
                    ComputeBinding::StorageRw,
                    ComputeBinding::StorageRw,
                ],
            );
            let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rh_soma_fused_sm"),
                source: wgpu::ShaderSource::Wgsl(WGSL_SOMA_FUSED_PACK_EVAL_APPLY.into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rh_soma_fused_pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            self.soma_fused_pipe = Some(device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some("rh_soma_fused_pipe"),
                    layout: Some(&pl),
                    module: &sm,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                },
            ));
            self.soma_fused_bgl = Some(bgl);
        }

        // Primary light direction toward the light source for hashing + handbook checks.
        let (primary_dir, primary_rgb) = input
            .lights
            .first()
            .map_or((Vec3::new(0.0, 1.0, 0.0), [1.0, 1.0, 1.0]), |l| {
                let d = if l.light_type == HardwareLightType::Directional {
                    (-Vec3::from_array(l.direction)).normalize_or(Vec3::Y)
                } else {
                    Vec3::from_array(l.position).normalize_or(Vec3::Y)
                };
                let e = l.energy.clamp(0.0, 8.0);
                (d, [l.color[0] * e, l.color[1] * e, l.color[2] * e])
            });

        // 2. Bake real 16 KiB packed f16x2 lobe + MultiResHoloGrid16K + ShadowHandbookTable when scene changes or unbaked.
        let mut rebaked_grid_rmse = 0.0_f32;
        if self.soma_multi_res_grid_hash == 0 || self.soma_synced_versions != versions {
            let mut handbook = ShadowHandbookTable::new();
            for occ in input.occluders.iter().take(64) {
                let center = occ.transform.w_axis.truncate();
                let col_x = occ.transform.x_axis.truncate();
                let col_y = occ.transform.y_axis.truncate();
                let col_z = occ.transform.z_axis.truncate();
                let sx = col_x.length();
                let sy = col_y.length();
                let sz = col_z.length();
                let base_he = match occ.occluder {
                    Occluder3D::Box(ref b) => b.size * 0.5,
                    Occluder3D::Sphere(ref s) => Vec3::splat(s.radius),
                    Occluder3D::Quad(ref q) => Vec3::new(q.size.x * 0.5, q.size.y * 0.5, 0.1),
                    Occluder3D::Polygon(_) | Occluder3D::Array(_) => Vec3::splat(0.5),
                };
                let he = Vec3::new(
                    base_he.x * sx.max(1e-4),
                    base_he.y * sy.max(1e-4),
                    base_he.z * sz.max(1e-4),
                )
                .max(Vec3::splat(0.05));
                let ax = if sx > 1e-5 { col_x / sx } else { Vec3::X };
                let mut az = if sz > 1e-5 { col_z / sz } else { Vec3::Z };
                if az.cross(ax).dot(col_y) < 0.0 {
                    az = -az;
                }
                let is_axis_aligned = ax.dot(Vec3::X) > 0.9999
                    && az.dot(Vec3::Z) > 0.9999
                    && az.cross(ax).dot(Vec3::Y) > 0.9999;
                let entry = if is_axis_aligned {
                    HandbookOccluder::aabb(center, he, true)
                } else {
                    HandbookOccluder::obb(center, he, ax, az, false, true)
                };
                handbook.push(entry);
            }
            let real_occ_count = handbook.occluders.len() as u32;
            let upload_occs: Vec<HandbookOccluder> = if handbook.occluders.is_empty() {
                vec![HandbookOccluder::aabb(
                    Vec3::new(0.0, -1000.0, 0.0),
                    Vec3::splat(0.05),
                    false,
                )]
            } else {
                handbook.occluders.clone()
            };

            let sample_cap = input.draw_items.len().clamp(1, 16) * 9;
            let mut samples = Vec::with_capacity(sample_cap);
            let mut grid_samples = Vec::with_capacity(sample_cap);
            let amb = [
                (input.config.scene.gi.ambient_color[0] * input.config.scene.gi.ambient_energy)
                    .max(0.04),
                (input.config.scene.gi.ambient_color[1] * input.config.scene.gi.ambient_energy)
                    .max(0.04),
                (input.config.scene.gi.ambient_color[2] * input.config.scene.gi.ambient_energy)
                    .max(0.04),
            ];
            let base_indirect = [
                (amb[0] + primary_rgb[0] * 0.08).min(2.0),
                (amb[1] + primary_rgb[1] * 0.08).min(2.0),
                (amb[2] + primary_rgb[2] * 0.08).min(2.0),
            ];
            for item in input.draw_items.iter().take(16) {
                let c = item.model_matrix.w_axis.truncate();
                for iz in -1..=1 {
                    for ix in -1..=1 {
                        let p = Vec3::new(
                            c.x + (ix as f32) * DEFAULT_HOLO_CELL_SIZE_M,
                            c.y + 0.1,
                            c.z + (iz as f32) * DEFAULT_HOLO_CELL_SIZE_M,
                        );
                        let vis = if handbook.is_occluded(p + Vec3::Y * 0.02, primary_dir, 64.0) {
                            0.0
                        } else {
                            1.0
                        };
                        let rgb = [
                            base_indirect[0] * vis + amb[0] * 0.5,
                            base_indirect[1] * vis + amb[1] * 0.5,
                            base_indirect[2] * vis + amb[2] * 0.5,
                        ];
                        samples.push(HoloBakeSample::new(p, Vec3::Y, primary_dir, 0, vis, rgb));
                        grid_samples.push(MultiResHoloGridSample::new(p, Vec3::Y, 0, vis, rgb));
                    }
                }
            }
            if samples.is_empty() {
                samples.push(HoloBakeSample::new(
                    Vec3::ZERO,
                    Vec3::Y,
                    primary_dir,
                    0,
                    1.0,
                    base_indirect,
                ));
                grid_samples.push(MultiResHoloGridSample::new(
                    Vec3::ZERO,
                    Vec3::Y,
                    0,
                    1.0,
                    base_indirect,
                ));
            }

            let (multi_res_grid, grid_rmse) = MultiResHoloGrid16K::bake_from_samples(
                &grid_samples,
                MULTI_RES_V2_CELL_SIZES_M,
                2,
            );
            rebaked_grid_rmse = grid_rmse;
            self.soma_multi_res_sample_count = grid_samples.len() as u32;
            for (s, gs) in samples.iter_mut().zip(grid_samples.iter()) {
                let smooth = multi_res_grid.query_trilinear(gs.pos, gs.normal, gs.room_id);
                s.indirect_rgb = [
                    (0.5 * s.indirect_rgb[0] + 0.5 * smooth.indirect_rgb[0]).clamp(0.0, 4.0),
                    (0.5 * s.indirect_rgb[1] + 0.5 * smooth.indirect_rgb[1]).clamp(0.0, 4.0),
                    (0.5 * s.indirect_rgb[2] + 0.5 * smooth.indirect_rgb[2]).clamp(0.0, 4.0),
                ];
            }

            let (lobe, _rmse) = HolographicEgmLobe16KPackedF16::pack_from_samples(
                &samples,
                DEFAULT_HOLO_CELL_SIZE_M,
                4,
            );
            self.soma_lobe_hash = lobe.content_hash_fnv1a();
            self.soma_multi_res_grid_hash = multi_res_grid.content_hash_fnv1a();
            self.soma_handbook_hash = handbook.content_hash_fnv1a();
            self.soma_handbook_occluder_count = real_occ_count;
            self.soma_lobe = lobe;
            self.soma_multi_res_grid = multi_res_grid;
            self.soma_handbook = handbook;
            self.soma_synced_versions = versions;

            self.pool.write_slice(
                device,
                queue,
                "rh_soma_multi_res_grid",
                &self.soma_multi_res_grid.words,
                wgpu::BufferUsages::STORAGE,
            );
            self.pool.write_slice(
                device,
                queue,
                "rh_soma_handbook",
                &upload_occs,
                wgpu::BufferUsages::STORAGE,
            );
        }

        // Update Welford epistemic surprise gate from live MultiResHoloGrid16K recall (zero readback, zero alloc).
        let cam_recall = self
            .soma_multi_res_grid
            .query_trilinear(input.camera.position, Vec3::Y, 0);
        let energy_delta = if self.soma_last_cam_energy >= 0.0 {
            (cam_recall.energy - self.soma_last_cam_energy).abs()
        } else {
            0.0
        };
        self.soma_last_cam_energy = cam_recall.energy;
        let (welford_z, welford_fallback) = self
            .soma_surprise_gate
            .observe_and_gate(energy_delta + rebaked_grid_rmse);
        self.soma_last_welford_z = welford_z;
        self.soma_last_welford_fallback = welford_fallback;
        if welford_fallback {
            self.soma_welford_fallbacks = self.soma_welford_fallbacks.saturating_add(1);
        }

        // 3. Ensure per-pixel Soma aux buffers (no `rh_scratch_a`, no full-res `rh_soma_metrics`).
        self.pool.ensure_storage(
            device,
            "rh_soma_out_rad",
            rad_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool.ensure_storage(
            device,
            "rh_soma_surprise_mask",
            mask_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.pool.ensure_storage(
            device,
            "rh_soma_wg_clamped",
            wg_clamped_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );

        let amb_raw = [
            (input.config.scene.gi.ambient_color[0] * input.config.scene.gi.ambient_energy)
                .max(0.0),
            (input.config.scene.gi.ambient_color[1] * input.config.scene.gi.ambient_energy)
                .max(0.0),
            (input.config.scene.gi.ambient_color[2] * input.config.scene.gi.ambient_energy)
                .max(0.0),
        ];
        // Analytic 1-bounce primary light indirect fill matching M3's `h_albedo / PI * ndotl * le`.
        let bounce_fill = [
            (primary_rgb[0] * 0.08).min(2.0),
            (primary_rgb[1] * 0.08).min(2.0),
            (primary_rgb[2] * 0.08).min(2.0),
        ];
        let cfg = &self.soma_critic.config;
        let fused_u = SomaFusedUniforms {
            dims_frame_occ: [
                tw,
                th,
                self.ray_frame_index,
                self.soma_handbook_occluder_count,
            ],
            cell_params: [
                DEFAULT_HOLO_CELL_SIZE_M,
                1.0 / DEFAULT_HOLO_CELL_SIZE_M,
                64.0,
                self.soma_multi_res_sample_count as f32,
            ],
            surprise_weights: cfg.weights,
            surprise_thresholds: [
                cfg.surprise_threshold,
                cfg.temporal_deadzone,
                cfg.variance_deadzone,
                cfg.effective_theta_off(),
            ],
            light_dir_id: [
                primary_dir.x,
                primary_dir.y,
                primary_dir.z,
                f32::from_bits(0u32),
            ],
            ambient_fill: [amb_raw[0], amb_raw[1], amb_raw[2], 1.0],
            bounce_fill: [bounce_fill[0], bounce_fill[1], bounce_fill[2], 0.0],
        };
        self.pool.write_pod(
            device,
            queue,
            "rh_soma_fused_u",
            &fused_u,
            wgpu::BufferUsages::UNIFORM,
        );

        let bg = self.pool.ensure_buffer_bind_group(
            device,
            "bg_rh_soma_fused",
            self.soma_fused_bgl.as_ref().expect("soma_fused_bgl"),
            &[
                "rh_soma_fused_u",
                "rh_soma_multi_res_grid",
                "rh_soma_handbook",
                "rh_trace_surf",
                "rh_trace_hdr",
                "rh_soma_out_rad",
                "rh_soma_surprise_mask",
                "rh_soma_wg_clamped",
            ],
        );

        // 4. Encode single fused MultiResHoloGrid16K v2 16 KiB workgroup eval -> HDR apply into caller's encoder.
        let eval_wg_x = total_wg.min(256);
        let eval_wg_y = total_wg.div_ceil(256);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_soma_fused_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(self.soma_fused_pipe.as_ref().expect("soma_fused_pipe"));
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(eval_wg_x, eval_wg_y, 1);
        }

        self.soma_hologram_frames = self.soma_hologram_frames.saturating_add(1);
        self.soma_queries_dispatched = self.soma_queries_dispatched.saturating_add(n_px as u64);
        Ok(())
    }

    fn execute_turbo_pt_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        input: &UnifiedRenderFrameInput,
        active_cam: &PerspectiveCamera3D,
        versions: SceneDirtyState,
        tw: u32,
        th: u32,
    ) -> Result<(), RenderHardwareError> {
        let n_px = (tw as usize) * (th as usize);

        // 1. Lazily compile PathTracingTurbo WGSL compute pipeline (once).
        if self.turbo_pt_pipe.is_none() {
            let bgl = create_compute_bgl(
                device,
                "rh_turbo_pt_bgl",
                &[
                    ComputeBinding::Uniform,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRw,
                    ComputeBinding::StorageRw,
                    ComputeBinding::StorageRo,
                    ComputeBinding::StorageRo,
                ],
            );
            let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rh_turbo_pt_sm"),
                source: wgpu::ShaderSource::Wgsl(WGSL_TURBO_PT_TRACE_COMPUTE.into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rh_turbo_pt_pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            self.turbo_pt_pipe = Some(device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some("rh_turbo_pt_pipe"),
                    layout: Some(&pl),
                    module: &sm,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                },
            ));
            self.turbo_pt_bgl = Some(bgl);
        }

        // 2. Build world-space BVH2 + power-weighted light CDF when scene changes or unbuilt.
        if self.turbo_bvh_node_count == 0 || self.turbo_synced_versions != versions {
            // `GpuPathTriangle` is 144 B (9 x vec4<f32>): 128 MiB / 144 B = 932,067 tris;
            // cap at 524,288 tris (72.0 MiB tris, <= 32.0 MiB worst-case BVH2 at 32 B/node)
            // so 367,883 Fernbank tris fit 100% under the safe WebGPU storage binding limit.
            const MAX_TURBO_TRIS_BY_BYTES: usize =
                MAX_SAFE_STORAGE_BINDING_BYTES as usize / std::mem::size_of::<GpuPathTriangle>();
            const MAX_TURBO_TRIS_SAFE: usize = if MAX_TURBO_TRIS_BY_BYTES < 524_288 {
                MAX_TURBO_TRIS_BY_BYTES
            } else {
                524_288
            };
            let max_storage_bytes = MAX_SAFE_STORAGE_BINDING_BYTES
                .min(device.limits().max_storage_buffer_binding_size);
            let turbo_tri_cap = (max_storage_bytes as usize
                / std::mem::size_of::<GpuPathTriangle>())
            .min(MAX_TURBO_TRIS_SAFE)
            .max(1);
            let snap = &self.cached_snapshot;
            let mut world_tris: Vec<GpuPathTriangle> = Vec::new();
            'collect_tris: for inst in &snap.instances {
                let Some(slice) = snap.mesh_slices.get(inst.mesh_slot as usize) else {
                    continue;
                };
                let start = slice.raw_tri_offset as usize;
                let end = start.saturating_add(slice.raw_tri_count as usize);
                if end > snap.raw_tris.len() {
                    continue;
                }
                let xf = inst.local_to_world;
                let m4 = xf.to_mat4();
                let m3 = bevy_math::Mat3::from_cols(
                    m4.x_axis.truncate(),
                    m4.y_axis.truncate(),
                    m4.z_axis.truncate(),
                );
                let normal_xf = if m3.determinant().abs() > 1e-10 {
                    m3.inverse().transpose()
                } else {
                    m3
                };
                let inst_mat = snap.materials.get(inst.material_slot as usize);
                let inst_ior = if (inst.flags & INSTANCE_FLAG_GLASS_OR_WATER) != 0 {
                    inst_mat
                        .map(|m| m.pbr_params[2])
                        .filter(|&ior| ior > 1.01)
                        .unwrap_or(1.33)
                } else if let Some(m) = inst_mat {
                    if m.albedo_opacity[3] < 0.9 || m.pbr_params[3] > 0.0 {
                        m.pbr_params[2].max(1.33)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                for tri in &snap.raw_tris[start..end] {
                    if world_tris.len() >= turbo_tri_cap {
                        break 'collect_tris;
                    }
                    let p0 = xf.transform_point(Vec3::new(tri.p0[0], tri.p0[1], tri.p0[2]));
                    let p1 = xf.transform_point(Vec3::new(tri.p1[0], tri.p1[1], tri.p1[2]));
                    let p2 = xf.transform_point(Vec3::new(tri.p2[0], tri.p2[1], tri.p2[2]));
                    let n0 = (normal_xf * Vec3::new(tri.n0[0], tri.n0[1], tri.n0[2]))
                        .normalize_or(Vec3::Y);
                    let n1 = (normal_xf * Vec3::new(tri.n1[0], tri.n1[1], tri.n1[2]))
                        .normalize_or(Vec3::Y);
                    let n2 = (normal_xf * Vec3::new(tri.n2[0], tri.n2[1], tri.n2[2]))
                        .normalize_or(Vec3::Y);
                    let mut material_params = tri.material_params;
                    if material_params[2] <= 1.01 && inst_ior > 1.01 {
                        material_params[2] = inst_ior;
                    }
                    world_tris.push(GpuPathTriangle {
                        p0: [p0.x, p0.y, p0.z, 1.0],
                        p1: [p1.x, p1.y, p1.z, 1.0],
                        p2: [p2.x, p2.y, p2.z, 1.0],
                        n0: [n0.x, n0.y, n0.z, 0.0],
                        n1: [n1.x, n1.y, n1.z, 0.0],
                        n2: [n2.x, n2.y, n2.z, 0.0],
                        albedo: tri.albedo,
                        emissive: tri.emissive,
                        material_params,
                    });
                }
            }
            if world_tris.is_empty() {
                world_tris.push(GpuPathTriangle {
                    p0: [-1.0, -1000.0, -1.0, 1.0],
                    p1: [1.0, -1000.0, -1.0, 1.0],
                    p2: [0.0, -1000.0, 1.0, 1.0],
                    n0: [0.0, 1.0, 0.0, 0.0],
                    n1: [0.0, 1.0, 0.0, 0.0],
                    n2: [0.0, 1.0, 0.0, 0.0],
                    albedo: [0.0, 0.0, 0.0, 1.0],
                    emissive: [0.0, 0.0, 0.0, 0.0],
                    material_params: [0.5, 0.0, 1.0, 0.0],
                });
            }
            let (bvh_nodes, reordered_tris) = build_turbo_bvh2(&world_tris);
            let tris_bytes = std::mem::size_of_val(reordered_tris.as_slice()) as u64;
            let bvh_bytes = std::mem::size_of_val(bvh_nodes.as_slice()) as u64;
            if tris_bytes > max_storage_bytes || bvh_bytes > max_storage_bytes {
                return Err(RenderHardwareError::Execution(format!(
                    "TurboPT buffers exceed safe storage binding limit: tris={tris_bytes}B bvh={bvh_bytes}B limit={max_storage_bytes}B"
                )));
            }

            // Convert directional lights to distant point lights with distance-squared compensation.
            let mut turbo_lights: Vec<RaysHouseLight> = snap
                .lights
                .iter()
                .map(|l| {
                    if (l.dir_kind[3] - 1.0).abs() < 0.25 {
                        let toward = (-Vec3::new(l.dir_kind[0], l.dir_kind[1], l.dir_kind[2]))
                            .normalize_or(Vec3::Y);
                        let dist = 100.0_f32;
                        let scale = dist * dist;
                        RaysHouseLight {
                            pos_radius: [toward.x * dist, toward.y * dist, toward.z * dist, 1.0],
                            color_power: [
                                l.color_power[0] * scale,
                                l.color_power[1] * scale,
                                l.color_power[2] * scale,
                                l.color_power[3],
                            ],
                            dir_kind: l.dir_kind,
                        }
                    } else {
                        *l
                    }
                })
                .collect();
            let light_cdf = build_turbo_light_cdf(&turbo_lights);
            let upload_lights = if turbo_lights.is_empty() {
                turbo_lights.push(RaysHouseLight::default());
                0u32
            } else {
                turbo_lights.len() as u32
            };
            let upload_cdf = if light_cdf.is_empty() {
                vec![1.0_f32]
            } else {
                light_cdf.clone()
            };

            self.turbo_bvh_node_count = bvh_nodes.len() as u32;
            self.turbo_tri_count = reordered_tris.len() as u32;
            self.turbo_light_count = upload_lights;
            self.turbo_light_cdf_len = light_cdf.len();
            self.turbo_synced_versions = versions;

            self.pool.write_slice(
                device,
                queue,
                "rh_turbo_tris",
                &reordered_tris,
                wgpu::BufferUsages::STORAGE,
            );
            self.pool.write_slice(
                device,
                queue,
                "rh_turbo_bvh",
                &bvh_nodes,
                wgpu::BufferUsages::STORAGE,
            );
            self.pool.write_slice(
                device,
                queue,
                "rh_turbo_lights",
                &turbo_lights,
                wgpu::BufferUsages::STORAGE,
            );
            self.pool.write_slice(
                device,
                queue,
                "rh_turbo_light_cdf",
                &upload_cdf,
                wgpu::BufferUsages::STORAGE,
            );
        }

        // 3. Ensure stats buffer (reset atomics each frame) and standalone fallback buffers if Soma off.
        let stats_bytes = std::mem::size_of::<TurboPtStats>() as u64;
        self.pool.ensure_storage(
            device,
            "rh_turbo_stats",
            stats_bytes,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        );
        queue.write_buffer(
            self.pool.buffer("rh_turbo_stats"),
            0,
            bytemuck::bytes_of(&TurboPtStats::default()),
        );

        let use_soma_gate = self.soma_hologram_enabled;
        let (bg_key, mask_key, fallback_key) = if use_soma_gate {
            (
                "bg_rh_turbo_pt_soma",
                "rh_soma_surprise_mask",
                "rh_soma_out_rad",
            )
        } else {
            if self.turbo_mask_ones_cap != n_px.max(1) {
                let ones = vec![1u32; n_px.max(1)];
                self.pool.write_slice(
                    device,
                    queue,
                    "rh_turbo_mask_ones",
                    &ones,
                    wgpu::BufferUsages::STORAGE,
                );
                self.turbo_mask_ones_cap = n_px.max(1);
            }
            (
                "bg_rh_turbo_pt_full",
                "rh_turbo_mask_ones",
                "rh_scratch_b",
            )
        };

        let fwd = (active_cam.rotation * Vec3::NEG_Z).normalize_or(Vec3::NEG_Z);
        let up = (active_cam.rotation * Vec3::Y).normalize_or(Vec3::Y);
        let amb = [
            (input.config.scene.gi.ambient_color[0] * input.config.scene.gi.ambient_energy)
                .max(0.02),
            (input.config.scene.gi.ambient_color[1] * input.config.scene.gi.ambient_energy)
                .max(0.02),
            (input.config.scene.gi.ambient_color[2] * input.config.scene.gi.ambient_energy)
                .max(0.02),
        ];
        let pt_cfg = TurboPtConfig {
            camera: GpuPathCamera {
                origin: active_cam.position,
                target: active_cam.position + fwd,
                up,
                fov_y_radians: active_cam.fov_y_radians,
                aspect_ratio: (tw as f32) / (th.max(1) as f32),
                aperture: 0.0,
                focus_dist: 1.0,
            },
            width: tw,
            height: th,
            frame_index: self.ray_frame_index,
            max_bounces: 2,
            spp: 1,
            sky_radiance: amb,
            firefly_threshold: 32.0,
            use_caustics: true,
            use_surprise_mask: use_soma_gate,
            residual_blend_weight: 1.0,
            ..TurboPtConfig::default()
        };
        let mut uniforms =
            PathTracingTurbo::build_uniforms(&pt_cfg, self.turbo_tri_count, self.turbo_light_count);
        // Preserve-direct composite mode: keep denoised direct-lit `rh_trace_hdr` intact on
        // skipped pixels and blend PT indirect/caustic residual additively on traced pixels.
        uniforms.blend_params[3] = 1.0;
        self.pool.write_pod(
            device,
            queue,
            "rh_turbo_u",
            &uniforms,
            wgpu::BufferUsages::UNIFORM,
        );

        if use_soma_gate {
            // 2-pass LK-M5/LK-M14-r003 indirect-dispatch worklist compaction:
            // compact surprised pixels into a tight worklist and dispatch ONLY active WGs
            // (eliminating ~93.8% dead threads at 1080p!).
            self.turbo_pt_compactor.encode_compact_and_trace(
                device,
                queue,
                enc,
                tw,
                th,
                true,
                true,
                false,
                TurboPtIndirectBuffers {
                    uniforms: self.pool.buffer("rh_turbo_u"),
                    triangles: self.pool.buffer("rh_turbo_tris"),
                    lights: self.pool.buffer("rh_turbo_lights"),
                    surprise_mask: self.pool.buffer(mask_key),
                    hologram_fallback: self.pool.buffer(fallback_key),
                    out_hdr: self.pool.buffer("rh_trace_hdr"),
                    stats: self.pool.buffer("rh_turbo_stats"),
                    bvh_nodes: self.pool.buffer("rh_turbo_bvh"),
                    light_cdf: self.pool.buffer("rh_turbo_light_cdf"),
                },
            );
        } else {
            let bg = self.pool.ensure_buffer_bind_group(
                device,
                bg_key,
                self.turbo_pt_bgl.as_ref().expect("turbo_pt_bgl"),
                &[
                    "rh_turbo_u",
                    "rh_turbo_tris",
                    "rh_turbo_lights",
                    mask_key,
                    fallback_key,
                    "rh_trace_hdr",
                    "rh_turbo_stats",
                    "rh_turbo_bvh",
                    "rh_turbo_light_cdf",
                ],
            );

            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rh_turbo_pt_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(self.turbo_pt_pipe.as_ref().expect("turbo_pt_pipe"));
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(tw.div_ceil(8), th.div_ceil(8), 1);
        }

        self.turbo_pt_frames = self.turbo_pt_frames.saturating_add(1);
        Ok(())
    }
}

fn build_blit_bind_group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    u_buf: &wgpu::Buffer,
    src_hdr_buf: &wgpu::Buffer,
    dst_hdr_buf: &wgpu::Buffer,
    dst_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: u_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: src_hdr_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: dst_hdr_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(dst_view),
            },
        ],
    })
}

fn build_path_tris_from_indexed(
    vertices: &[crate::wgpu_backend::HardwareVertex3D],
    indices: &[u32],
    albedo: [f32; 4],
    emission: [f32; 3],
    roughness: f32,
    metallic: f32,
    ior: f32,
) -> Vec<GpuPathTriangle> {
    let mut out = Vec::with_capacity(indices.len() / 3);
    let safe_ior = if ior.is_finite() { ior.max(0.0) } else { 0.0 };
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
                safe_ior,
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
        let slice = rb.slice(0..hdr_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let hdr_range = slice.get_mapped_range().unwrap();
        let hdr: Vec<f32> = bytemuck::cast_slice(&hdr_range).to_vec();
        drop(hdr_range);
        rb.unmap();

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
        assert!(crack_wet.cheb_shadow_irid()[3] > 0.5 && crest_wet.cheb_shadow_irid()[3] > 0.5);
        assert!(
            crack_wet.clearcoat_sheen()[0] > 0.85 && crack_wet.clearcoat_sheen()[1] < 0.05,
            "Wet fissure must saturate clearcoat_strength->1.0 & roughness->0.02: {:?}",
            crack_wet.clearcoat_sheen()
        );
        assert!(
            crest_wet.clearcoat_sheen()[0] < 0.15,
            "Raised stone crest must remain dry & porous: {:?}",
            crest_wet.clearcoat_sheen()
        );
        assert!(
            crack_wet.diffuse_ao()[0] < crack_dry.diffuse_ao()[0] * 0.72,
            "Porosity darkening must darken wet fissure ({:?}) vs dry ({:?})",
            crack_wet.diffuse_ao(),
            crack_dry.diffuse_ao()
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
        assert!(bark_px.cheb_shadow_irid()[3] > 0.5);
        assert!(
            bark_px.emissive_aniso_r()[0] > 0.5
                && bark_px.emissive_aniso_r()[0] > bark_px.emissive_aniso_r()[2] * 2.0,
            "Burning bark tile must emit orange-red blackbody glow: {:?}",
            bark_px.emissive_aniso_r()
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
        let valley_grazing = aux_g[36 * 64 + 32].cheb_shadow_irid()[1];
        let crest_grazing = aux_g[36 * 64 + 9].cheb_shadow_irid()[1];
        let valley_top = aux_t[36 * 64 + 32].cheb_shadow_irid()[1];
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
        assert!(rut_aux.cheb_shadow_irid()[3] > 0.5 && loose_aux.cheb_shadow_irid()[3] > 0.5);

        let rut_rx = rut_aux.cheb_shadow_irid()[2];
        let rut_ry = rut_aux.emissive_aniso_r()[3];
        let loose_rx = loose_aux.cheb_shadow_irid()[2];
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
        let any_glint = aux_plain.iter().any(|a| a.aniso_t_glint()[3] > 0.05);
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
            let slice = rb.slice(0..hdr_bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv().unwrap().unwrap();
            let hdr_range = slice.get_mapped_range().unwrap();
            let hdr: Vec<f32> = bytemuck::cast_slice(&hdr_range).to_vec();
            drop(hdr_range);
            rb.unmap();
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
        assert!(
            shad_luma < base_luma * 0.55,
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
    fn detect_camera_cut_triggers_on_teleport_or_snap_turn() {
        let base = PerspectiveCamera3D {
            position: Vec3::new(0.0, 2.0, 5.0),
            rotation: bevy_math::Quat::IDENTITY,
            fov_y_radians: 60.0_f32.to_radians(),
            aspect_ratio: 16.0 / 9.0,
            near: 0.1,
            far: 1000.0,
        };

        // Small smooth motion should NOT trigger a camera cut.
        let smooth_move = PerspectiveCamera3D {
            position: base.position + Vec3::new(0.25, 0.0, -0.1),
            rotation: bevy_math::Quat::from_rotation_y(5.0_f32.to_radians()),
            ..base
        };
        assert!(!detect_camera_cut(
            &base,
            &smooth_move,
            DEFAULT_CAMERA_CUT_DIST_M,
            DEFAULT_CAMERA_CUT_COS_ANGLE
        ));

        // Teleport beyond distance threshold MUST trigger a cut.
        let teleport = PerspectiveCamera3D {
            position: base.position + Vec3::new(3.5, 0.0, 0.0),
            ..base
        };
        assert!(detect_camera_cut(
            &base,
            &teleport,
            DEFAULT_CAMERA_CUT_DIST_M,
            DEFAULT_CAMERA_CUT_COS_ANGLE
        ));

        // Snap turn beyond angle threshold MUST trigger a cut.
        let snap_turn = PerspectiveCamera3D {
            rotation: bevy_math::Quat::from_rotation_y(75.0_f32.to_radians()),
            ..base
        };
        assert!(detect_camera_cut(
            &base,
            &snap_turn,
            DEFAULT_CAMERA_CUT_DIST_M,
            DEFAULT_CAMERA_CUT_COS_ANGLE
        ));

        // Non-finite camera position MUST trigger a cut.
        let nan_cam = PerspectiveCamera3D {
            position: Vec3::new(f32::NAN, 0.0, 0.0),
            ..base
        };
        assert!(detect_camera_cut(
            &base,
            &nan_cam,
            DEFAULT_CAMERA_CUT_DIST_M,
            DEFAULT_CAMERA_CUT_COS_ANGLE
        ));
    }

    #[test]
    fn analytic_light_ratio_reweight_scales_dimmer_step_in_zero_frames() {
        let history = [4.0_f32, 2.5, 1.0];

        // 10x step-dim on dominant light (r = 1.0) must match 0.1x within < 1% relative error.
        let dimmed = analytic_light_ratio_reweight(history, 10.0, 1.0, 1.0);
        for (actual, orig) in dimmed.iter().zip(history.iter()) {
            let expected = orig * 0.1;
            let rel_err = (actual - expected).abs() / expected;
            assert!(
                rel_err < 0.01,
                "10x step-dim exceeded 1% error: actual={actual} expected={expected} rel_err={rel_err}"
            );
        }

        // Untouched lights (dominant_share = 0.0) must remain unchanged.
        let untouched = analytic_light_ratio_reweight(history, 10.0, 1.0, 0.0);
        assert_eq!(untouched, history);

        // Partial dominance (r = 0.5) blends untouched and dimmed contributions linearly.
        let partial = analytic_light_ratio_reweight(history, 10.0, 1.0, 0.5);
        for (actual, orig) in partial.iter().zip(history.iter()) {
            let expected = orig * 0.55;
            let rel_err = (actual - expected).abs() / expected;
            assert!(
                rel_err < 0.01,
                "partial dimmer blend exceeded 1% error: actual={actual} expected={expected} rel_err={rel_err}"
            );
        }

        // Hard switch-off (curr = 0.0) clears dominant history in 0 frames.
        assert_eq!(
            analytic_light_ratio_reweight(history, 10.0, 0.0, 1.0),
            [0.0, 0.0, 0.0]
        );

        // Non-finite and negative inputs must be safely clamped to finite non-negative outputs.
        let safe = analytic_light_ratio_reweight([f32::NAN, -3.0, f32::INFINITY], 0.0, 5.0, 1.0);
        for ch in safe {
            assert!(
                ch.is_finite() && ch >= 0.0,
                "expected finite non-negative output, got {ch}"
            );
        }
    }

    #[test]
    fn live_moonshot_toggles_default_false_and_roundtrip() {
        let mut pipe = RayPipeline::new();
        assert!(!pipe.soma_hologram_enabled());
        assert!(!pipe.turbo_pt_enabled());
        assert!(!pipe.sasos_fault_ring_enabled());

        pipe.set_soma_hologram_enabled(true);
        assert!(pipe.soma_hologram_enabled());
        assert!(!pipe.turbo_pt_enabled());
        assert!(!pipe.sasos_fault_ring_enabled());

        pipe.set_turbo_pt_enabled(true);
        assert!(pipe.turbo_pt_enabled());

        pipe.set_sasos_fault_ring_enabled(true);
        assert!(pipe.sasos_fault_ring_enabled());

        pipe.set_soma_hologram_enabled(false);
        pipe.set_turbo_pt_enabled(false);
        pipe.set_sasos_fault_ring_enabled(false);
        assert!(!pipe.soma_hologram_enabled());
        assert!(!pipe.turbo_pt_enabled());
        assert!(!pipe.sasos_fault_ring_enabled());
        assert!(!pipe.use_fused_denoiser());
        assert_eq!(pipe.soma_hologram_frames(), 0);
        assert_eq!(pipe.turbo_pt_frames(), 0);
        assert_eq!(pipe.sasos_frames_pumped(), 0);
        assert_eq!(pipe.fused_denoiser_dispatches(), 0);
        assert_eq!(pipe.handle_table_rebuilds(), 0);
        assert_eq!(pipe.handle_table_hits(), 0);
        assert_eq!(pipe.handle_table_live_entries(), 0);
        assert_eq!(pipe.soma_lobe_hash(), 0);
        assert_eq!(pipe.soma_queries_dispatched(), 0);
        assert_eq!(pipe.turbo_pt_bvh_node_count(), 0);
        assert_eq!(pipe.turbo_pt_tri_count(), 0);
        assert_eq!(pipe.turbo_pt_light_cdf_len(), 0);

        pipe.set_use_fused_denoiser(true);
        assert!(pipe.use_fused_denoiser());
        pipe.set_use_fused_denoiser(false);
        assert!(!pipe.use_fused_denoiser());
    }

    #[test]
    fn cynic_live_wiring_fused_denoiser_and_sasos_ring_execute_in_pipeline() {
        use crate::occlusion_cull::{BoxOccluder3D, OccluderInstance3D};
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

        let floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.1, 0.0))
                * Mat4::from_scale(Vec3::new(4.0, 0.2, 4.0)),
            [0.85, 0.85, 0.85, 1.0],
            0.25,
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
        cfg.scene.gi.ambient_energy = 0.05;
        cfg.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            enable_rt_gi_bounce: true,
            enable_foreplay_denoiser: true,
            ..Default::default()
        };
        input.config = cfg;

        let surfaces = build_raycast_surfaces_for_items(&cam, w, h, &input.draw_items);
        let full_surface_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cynic_fused_surf"),
            contents: bytemuck::cast_slice(&surfaces),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let full_decal_surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cynic_fused_decal"),
            contents: &vec![0u8; n_px * 64],
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hdr_bytes = (n_px * 16) as u64;
        let full_hdr_stor_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cynic_fused_hdr"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let final_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cynic_fused_final_tex"),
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
            label: Some("cynic_fused_hdr_rb"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let read_hdr = |device: &wgpu::Device, queue: &wgpu::Queue| -> Vec<f32> {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cynic_fused_rb_enc"),
            });
            enc.copy_buffer_to_buffer(&full_hdr_stor_buf, 0, &rb, 0, hdr_bytes);
            queue.submit(Some(enc.finish()));
            let slice = rb.slice(0..hdr_bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv().unwrap().unwrap();
            let hdr_range = slice.get_mapped_range().unwrap();
            let out: Vec<f32> = bytemuck::cast_slice(&hdr_range).to_vec();
            drop(hdr_range);
            rb.unmap();
            out
        };

        // 1. Baseline disabled (fused + sasos only) + PersistentBindTable steady-state check.
        let mut base_pipe = RayPipeline::new();
        base_pipe.set_use_fused_denoiser(true);
        base_pipe.set_sasos_fault_ring_enabled(true);
        base_pipe
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &input.camera,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0xC1C0_0001,
                0xC1C0_0002,
            )
            .expect("baseline frame 0");
        let ht_rebuilds_f0 = base_pipe.handle_table_rebuilds();
        let bg_created_f0 = base_pipe.metrics().bind_groups_created;
        assert_eq!(base_pipe.handle_table_live_entries(), 4);
        assert_eq!(ht_rebuilds_f0, 1, "initial frame must build handle table once");

        base_pipe
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &input.camera,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0xC1C0_0001,
                0xC1C0_0002,
            )
            .expect("baseline frame 1");
        assert_eq!(
            base_pipe.handle_table_rebuilds(),
            ht_rebuilds_f0,
            "steady frame must perform 0 PersistentBindTable rebuilds"
        );
        assert!(
            base_pipe.handle_table_hits() >= 1,
            "steady frame must record PersistentBindTable cache hits"
        );
        assert_eq!(
            base_pipe.metrics().bind_groups_created,
            bg_created_f0,
            "steady frame must create 0 new pool bind groups"
        );
        assert_eq!(base_pipe.soma_hologram_frames(), 0);
        assert_eq!(base_pipe.turbo_pt_frames(), 0);
        let hdr_base = read_hdr(device, queue);

        // 2. Real Soma-Hologram RT alone (with a .handbook occluder casting hard shadow strip).
        let mut soma_input = input.clone();
        soma_input.occluders = vec![OccluderInstance3D {
            occluder: Occluder3D::Box(BoxOccluder3D {
                size: Vec3::new(0.8, 0.4, 0.8),
            }),
            transform: Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0)),
            bake_mask: 0xFFFF_FFFF,
            enabled: true,
        }];
        let mut soma_pipe = RayPipeline::new();
        soma_pipe.set_use_fused_denoiser(true);
        soma_pipe.set_soma_hologram_enabled(true);
        for _ in 0..2 {
            soma_pipe
                .execute_pre_tonemap(
                    &dev,
                    device,
                    queue,
                    &soma_input,
                    &soma_input.camera,
                    [0.0, 0.0],
                    &full_surface_buf,
                    &full_decal_surf_buf,
                    &full_hdr_stor_buf,
                    &final_view,
                    0xC1C0_0001,
                    0xC1C0_0002,
                )
                .expect("soma frame");
        }
        assert_eq!(soma_pipe.soma_hologram_frames(), 2);
        assert_ne!(soma_pipe.soma_lobe_hash(), 0, "Soma 16 KiB lobe must be baked");
        assert_eq!(soma_pipe.soma_handbook_occluder_count(), 1);
        assert_ne!(soma_pipe.soma_handbook_hash(), 0);
        assert_eq!(soma_pipe.soma_queries_dispatched(), (2 * n_px) as u64);
        let (_soma_surprised, soma_clamped) = soma_pipe
            .readback_soma_summary(device, queue, w, h)
            .expect("readback_soma_summary");
        assert!(
            soma_clamped > 0,
            "Soma .handbook occluder above floor must hard-clamp at least 1 pixel, got 0"
        );
        let hdr_soma = read_hdr(device, queue);
        let soma_diff: f32 = hdr_soma
            .iter()
            .zip(hdr_base.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            soma_diff > 1.0,
            "Soma-Hologram RT must measurably modulate HDR output vs disabled baseline, diff={soma_diff}"
        );

        // 3. Combined live wiring: fused denoiser + SASOS ring + Soma-Hologram RT + PathTracingTurbo.
        let mut pipe = RayPipeline::new();
        pipe.set_use_fused_denoiser(true);
        pipe.set_sasos_fault_ring_enabled(true);
        pipe.set_soma_hologram_enabled(true);
        pipe.set_turbo_pt_enabled(true);

        for _ in 0..2 {
            pipe.execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &input.camera,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0xC1C0_0001,
                0xC1C0_0002,
            )
            .expect("execute_pre_tonemap fused + sasos + soma + turbo");
        }

        assert_eq!(pipe.fused_denoiser_dispatches(), 2);
        assert_eq!(pipe.sasos_frames_pumped(), 2);
        assert_eq!(pipe.soma_hologram_frames(), 2);
        assert_eq!(pipe.turbo_pt_frames(), 2);
        assert_eq!(pipe.handle_table_rebuilds(), 1);
        assert!(pipe.handle_table_hits() >= 1);
        assert!(pipe.turbo_pt_bvh_node_count() > 0);
        assert!(pipe.turbo_pt_tri_count() > 0);
        assert_eq!(pipe.turbo_pt_light_cdf_len(), input.lights.len());
        let pt_stats = pipe
            .readback_turbo_pt_stats(device, queue)
            .expect("readback_turbo_pt_stats");
        assert_eq!(
            pt_stats.traced_pixels + pt_stats.skipped_pixels,
            n_px as u32,
            "TurboPT stats must account for every pixel: {pt_stats:?}"
        );
        assert!(
            pt_stats.total_rays > 0,
            "TurboPT must actually trace rays on GPU: {pt_stats:?}"
        );

        let hdr = read_hdr(device, queue);
        assert_eq!(hdr.len(), n_px * 4);
        for (i, &v) in hdr.iter().enumerate() {
            assert!(
                v.is_finite() && v >= 0.0,
                "combined pipeline HDR output non-finite or negative at float {i}: {v}"
            );
        }
        let turbo_diff: f32 = hdr
            .iter()
            .zip(hdr_base.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            turbo_diff > 1.0,
            "TurboPT + Soma must measurably differ from disabled baseline, diff={turbo_diff}"
        );
        let center = avg_hdr_box(&hdr, w, 28, 28, 36, 36);
        let center_luma = 0.2126 * center[0] + 0.7152 * center[1] + 0.0722 * center[2];
        assert!(
            center_luma > 0.01,
            "combined pipeline lit floor center luminance should be positive, got {center_luma} ({center:?})"
        );

        // 4. Standalone PathTracingTurbo (soma=false) traces 100% of pixels with BVH2 + light CDF.
        let mut turbo_only = RayPipeline::new();
        turbo_only.set_turbo_pt_enabled(true);
        turbo_only
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &input.camera,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0xC1C0_0001,
                0xC1C0_0002,
            )
            .expect("turbo only frame 0");
        let solo_stats = turbo_only
            .readback_turbo_pt_stats(device, queue)
            .expect("solo turbo stats");
        assert_eq!(solo_stats.traced_pixels, n_px as u32);
        assert_eq!(solo_stats.skipped_pixels, 0);
        assert!(solo_stats.total_rays >= n_px as u32);
        let hdr_turbo = read_hdr(device, queue);
        let solo_diff: f32 = hdr_turbo
            .iter()
            .zip(hdr_base.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            solo_diff > 1.0,
            "Standalone TurboPT must measurably differ from baseline, diff={solo_diff}"
        );
        println!(
            "S2 live proof: ht_rebuilds={} ht_hits={} soma_clamped={} soma_diff={soma_diff:.2} turbo_diff={turbo_diff:.2} solo_diff={solo_diff:.2} pt_stats={pt_stats:?} solo_stats={solo_stats:?}",
            pipe.handle_table_rebuilds(),
            pipe.handle_table_hits(),
            soma_clamped
        );
    }

    #[test]
    fn handle_table_grows_beyond_four_slots_without_panic_or_steady_rebuilds() {
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use wgpu::util::DeviceExt;

        let dev = WgpuRenderDevice::new_or_fallback();
        if !dev.is_hardware_accelerated() {
            return;
        }
        let device = dev.device().unwrap();
        let queue = dev.queue().unwrap();

        let w = 16u32;
        let h = 16u32;
        let n_px = (w as usize) * (h as usize);
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.5, 2.5), 50.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let mut input = UnifiedRenderFrameInput::new(w, h, cam);
        input.draw_items = vec![HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::IDENTITY,
            [0.8, 0.8, 0.8, 1.0],
            0.3,
            0.0,
        )];
        input.lights = vec![ClusteredLight3D::directional(
            [0.0, -1.0, 0.0],
            [1.0, 1.0, 1.0],
            3.0,
            false,
        )];
        let mut cfg = UnifiedPipelineConfig::default();
        cfg.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            ..Default::default()
        };
        input.config = cfg;

        let surfaces = build_raycast_surfaces_for_items(&cam, w, h, &input.draw_items);
        let full_surface_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ht_grow_surf"),
            contents: bytemuck::cast_slice(&surfaces),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let full_decal_surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ht_grow_decal"),
            contents: &vec![0u8; n_px * 64],
            usage: wgpu::BufferUsages::STORAGE,
        });
        let full_hdr_stor_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ht_grow_hdr"),
            size: (n_px * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let final_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ht_grow_final"),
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

        let mut pipe = RayPipeline::new();
        // Pre-register 6 extra slots so total live slots after sync is >= 10 (> 4 / > 64 B).
        for i in 0..6u64 {
            let h_extra = pipe
                .handle_table_mut()
                .register(i * 16, 16, ResourceKind::GeoSlab);
            assert!(h_extra.is_valid());
        }
        assert_eq!(pipe.handle_table().slot_count(), 6);

        pipe.execute_pre_tonemap(
            &dev,
            device,
            queue,
            &input,
            &input.camera,
            [0.0, 0.0],
            &full_surface_buf,
            &full_decal_surf_buf,
            &full_hdr_stor_buf,
            &final_view,
            0x0A0B_0001,
            0x0A0B_0002,
        )
        .expect("frame 0 with 10 handle slots must not panic");

        assert!(pipe.handle_table().slot_count() >= 10);
        assert!(pipe.handle_table_live_entries() >= 10);
        assert!(pipe.handle_table_bind_group().is_some());
        let rebuilds_after_grow = pipe.handle_table_rebuilds();
        let hits_before_steady = pipe.handle_table_hits();

        // Register 2 more slots (12 total) to verify dynamic growth of rh_ht_table mid-run.
        for i in 0..2u64 {
            pipe.handle_table_mut()
                .register((10 + i) * 16, 16, ResourceKind::AuxSlab);
        }
        pipe.execute_pre_tonemap(
            &dev,
            device,
            queue,
            &input,
            &input.camera,
            [0.0, 0.0],
            &full_surface_buf,
            &full_decal_surf_buf,
            &full_hdr_stor_buf,
            &final_view,
            0x0A0B_0001,
            0x0A0B_0002,
        )
        .expect("frame 1 after dynamic growth to 12 slots must not panic");
        assert!(pipe.handle_table_rebuilds() > rebuilds_after_grow);
        let rebuilds_settled = pipe.handle_table_rebuilds();

        // Steady-state frame must perform 0 rebuilds and bump cache hit counter.
        pipe.execute_pre_tonemap(
            &dev,
            device,
            queue,
            &input,
            &input.camera,
            [0.0, 0.0],
            &full_surface_buf,
            &full_decal_surf_buf,
            &full_hdr_stor_buf,
            &final_view,
            0x0A0B_0001,
            0x0A0B_0002,
        )
        .expect("frame 2 steady state");
        assert_eq!(
            pipe.handle_table_rebuilds(),
            rebuilds_settled,
            "steady-state frame with >= 12 slots must do 0 handle-table rebuilds"
        );
        assert!(pipe.handle_table_hits() > hits_before_steady);
        assert!(pipe.handle_table_bind_group().is_some());
    }

    #[test]
    fn soma_jepa_causal_grid_and_obb_occluder_wire_in_pipeline() {
        use crate::occlusion_cull::{BoxOccluder3D, OccluderInstance3D};
        use crate::unified_pipeline::{UnifiedPipelineConfig, UnifiedRayConfig};
        use wgpu::util::DeviceExt;

        let dev = WgpuRenderDevice::new_or_fallback();
        if !dev.is_hardware_accelerated() {
            return;
        }
        let device = dev.device().unwrap();
        let queue = dev.queue().unwrap();

        let w = 32u32;
        let h = 32u32;
        let n_px = (w as usize) * (h as usize);
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.8, 3.0), 50.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let mut input = UnifiedRenderFrameInput::new(w, h, cam);
        input.draw_items = vec![HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.1, 0.0))
                * Mat4::from_scale(Vec3::new(4.0, 0.2, 4.0)),
            [0.8, 0.8, 0.8, 1.0],
            0.3,
            0.0,
        )];
        input.lights = vec![ClusteredLight3D::directional(
            [0.0, -1.0, 0.0],
            [1.0, 0.95, 0.9],
            4.0,
            false,
        )];
        // 45-degree rotated box occluder above floor must emit HandbookOccluder::obb.
        input.occluders = vec![OccluderInstance3D {
            occluder: Occluder3D::Box(BoxOccluder3D {
                size: Vec3::new(1.2, 0.3, 0.4),
            }),
            transform: Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0))
                * Mat4::from_rotation_y(std::f32::consts::FRAC_PI_4),
            bake_mask: 0xFFFF_FFFF,
            enabled: true,
        }];
        let mut cfg = UnifiedPipelineConfig::default();
        cfg.rays = UnifiedRayConfig {
            enable_rt_shadows: true,
            ..Default::default()
        };
        input.config = cfg;

        let surfaces = build_raycast_surfaces_for_items(&cam, w, h, &input.draw_items);
        let full_surface_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sj_surf"),
            contents: bytemuck::cast_slice(&surfaces),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let full_decal_surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sj_decal"),
            contents: &vec![0u8; n_px * 64],
            usage: wgpu::BufferUsages::STORAGE,
        });
        let full_hdr_stor_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sj_hdr"),
            size: (n_px * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let final_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sj_final"),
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

        let mut pipe = RayPipeline::new();
        pipe.set_soma_hologram_enabled(true);
        pipe.execute_pre_tonemap(
            &dev,
            device,
            queue,
            &input,
            &input.camera,
            [0.0, 0.0],
            &full_surface_buf,
            &full_decal_surf_buf,
            &full_hdr_stor_buf,
            &final_view,
            0x5A11_0001,
            0x5A11_0002,
        )
        .expect("soma_jepa_causal frame 0");

        assert_ne!(pipe.soma_multi_res_grid_hash(), 0);
        let q = pipe.soma_multi_res_query(Vec3::new(0.0, 0.1, 0.0), Vec3::Y, 0);
        assert!(q.visibility.is_finite() && (0.0..=1.0).contains(&q.visibility));
        assert!(pipe.soma_last_welford_z().is_finite());
        assert_eq!(pipe.soma_handbook_occluder_count(), 1);
        assert_eq!(
            pipe.soma_handbook.occluders[0].kind(),
            super::super::soma_hologram_rt::HANDBOOK_KIND_OBB,
            "45-degree rotated occluder must be stored as HandbookOccluder::obb"
        );
        let (_surprised, clamped) = pipe
            .readback_soma_summary(device, queue, w, h)
            .expect("soma summary");
        assert!(clamped > 0, "rotated OBB occluder must hard-clamp pixels");
    }

    #[test]
    fn pipeline_vram_1080p_and_4k_budget_proof() {
        use crate::unified_pipeline::UnifiedRayConfig;

        let all_on = UnifiedRayConfig {
            enable_rt_shadows: true,
            enable_restir_di: true,
            enable_rt_gi_bounce: true,
            enable_restir_pg: true,
            enable_haar_nrc: true,
            enable_foreplay_denoiser: true,
            enable_foreplay_sr: true,
            trace_resolution_scale: 1.0,
            ..Default::default()
        };

        let r1080 = RayPipeline::estimate_trace_vram_bytes(1920, 1080, &all_on);
        let r1080_soma = RayPipeline::estimate_trace_vram_bytes_with_modes(
            1920, 1080, &all_on, true, true, true, false,
        );
        let r1440 = RayPipeline::estimate_trace_vram_bytes(2560, 1440, &all_on);
        let r4k = RayPipeline::estimate_trace_vram_bytes(3840, 2160, &all_on);
        let mut sr_half = all_on;
        sr_half.trace_resolution_scale = 0.5;
        let r4k_sr = RayPipeline::estimate_trace_vram_bytes(3840, 2160, &sr_half);

        println!(
            "VRAM 1080p (M1-M3 ALL ON): {:.2} MiB -> {:.2} MiB (saved {:.2} MiB / {:.1}%, max_binding={:.2} MiB, fits={})",
            r1080.baseline_mb(),
            r1080.total_mb(),
            (r1080.savings_bytes() as f64) / (1024.0 * 1024.0),
            r1080.savings_pct(),
            (r1080.max_single_binding_bytes as f64) / (1024.0 * 1024.0),
            r1080.fits_128mib_per_binding
        );
        println!(
            "VRAM 1080p (ALL ON + Fused+Soma+Turbo): {:.2} MiB -> {:.2} MiB (saved {:.2} MiB / {:.1}%, max_binding={:.2} MiB)",
            r1080_soma.baseline_mb(),
            r1080_soma.total_mb(),
            (r1080_soma.savings_bytes() as f64) / (1024.0 * 1024.0),
            r1080_soma.savings_pct(),
            (r1080_soma.max_single_binding_bytes as f64) / (1024.0 * 1024.0),
        );
        println!(
            "VRAM 1440p (auto-clamped {}x{} scale={:.3}): {:.2} MiB -> {:.2} MiB (saved {:.1}%, max_binding={:.2} MiB, fits={})",
            r1440.trace_width,
            r1440.trace_height,
            r1440.effective_scale,
            r1440.baseline_mb(),
            r1440.total_mb(),
            r1440.savings_pct(),
            (r1440.max_single_binding_bytes as f64) / (1024.0 * 1024.0),
            r1440.fits_128mib_per_binding
        );
        println!(
            "VRAM 4K (auto-clamped {}x{} scale={:.3}): {:.2} MiB -> {:.2} MiB (saved {:.1}%, max_binding={:.2} MiB, fits={})",
            r4k.trace_width,
            r4k.trace_height,
            r4k.effective_scale,
            r4k.baseline_mb(),
            r4k.total_mb(),
            r4k.savings_pct(),
            (r4k.max_single_binding_bytes as f64) / (1024.0 * 1024.0),
            r4k.fits_128mib_per_binding
        );
        println!(
            "VRAM 4K SR 0.5x ({}x{}): {:.2} MiB -> {:.2} MiB (saved {:.1}%, max_binding={:.2} MiB, fits={})",
            r4k_sr.trace_width,
            r4k_sr.trace_height,
            r4k_sr.baseline_mb(),
            r4k_sr.total_mb(),
            r4k_sr.savings_pct(),
            (r4k_sr.max_single_binding_bytes as f64) / (1024.0 * 1024.0),
            r4k_sr.fits_128mib_per_binding
        );

        // Exact struct size invariants
        assert_eq!(std::mem::size_of::<PackedPrevSurface16>(), 16);
        assert_eq!(std::mem::size_of::<PackedBounceHit32>(), 32);

        // >= 20% real cut at native 1080p (all M1-M3 features ON)
        assert!(r1080.savings_pct() >= 20.0, "expected >= 20% cut at 1080p, got {:.2}%", r1080.savings_pct());
        assert!(r1080_soma.savings_pct() >= 24.0, "expected >= 24% cut at 1080p+Soma, got {:.2}%", r1080_soma.savings_pct());

        // Strict <= 128 MiB per-binding guarantee across 1080p, 1440p, 4K, and 4K SR
        assert!(r1080.fits_128mib_per_binding && !r1080.auto_clamped_to_128mib);
        assert!(r1080_soma.fits_128mib_per_binding);
        assert!(r1440.fits_128mib_per_binding && r1440.auto_clamped_to_128mib && r1440.use_sr);
        assert!(r4k.fits_128mib_per_binding && r4k.auto_clamped_to_128mib && r4k.use_sr);
        assert!(r4k_sr.fits_128mib_per_binding && !r4k_sr.auto_clamped_to_128mib && r4k_sr.use_sr);

        // Disabled features stay lazy (~64 B placeholders)
        let minimal = RayPipeline::estimate_trace_vram_bytes(1920, 1080, &UnifiedRayConfig::default());
        assert_eq!(minimal.prev_surf_bytes, 64);
        assert_eq!(minimal.di_reservoirs_bytes, 128);
        assert_eq!(minimal.denoiser_mem8_bytes, 128);
        assert_eq!(minimal.scratch_a_bytes, 64);
        assert_eq!(minimal.scratch_b_bytes, 64);
        assert_eq!(minimal.trace_mv_bytes, 64);
    }
}
