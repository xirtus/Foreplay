// SPDX-License-Identifier: MPL-2.0
//! Rays House M1–M3 Proving Ground, Stress Suite & Interactive RT Runner (`fernbank_island`).
//!
//! Exercises Foreplay's hardware-resident `wgpu` 30 ray-tracing pipeline end-to-end on
//! Apple Silicon Metal (`WgpuRenderDevice::render_scene_unified_hdr`, `Cwbvh8ComputeBackend`,
//! `WgpuRayQueryBackend`, `ForeplayDenoiser`, and `ReferencePathTracer`):
//! - **M1 Shadow Fixtures:** Analytic sun + moving blocker, emissive panel, and alpha-cutout
//!   foliage (`SoftwareOmm64`), comparing `ComputeCwbvh8` and `WgpuRayQuery`, checking numeric
//!   lit-vs-occluded linear HDR values, and writing PNG + Radiance `.hdr` captures.
//! - **M2 4-Stress Dynamic Scenes:** (a) swinging door, (b) light switch toggle (`FastFrames`),
//!   (c) fast camera pan, (d) windblown foliage (`INSTANCE_FLAG_LEANS`), measuring settle frames
//!   and temporal stability across multi-frame sequences.
//! - **M3 Fernbank Interior-to-Exterior Route:** Repeatable multi-station camera route from
//!   subterranean Dark-Ops / Tartarus SDF Cave -> sunlit exterior foliage -> waterfall plunge
//!   pool caustics -> coastal streaming boundary, emitting linear `.hdr` + RGBA8 `.png` + JSON scorecard.

#![forbid(unsafe_code)]

use std::f32::consts::{PI, TAU};
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

use bevy_math::{Mat3, Mat4, Quat, Vec2, Vec3};
use foreplay_core::causal_field::{
    ClusterProjectionDelta, ResponseCardId, WorldFieldCell32, WorldFieldCellUnpacked,
};
use foreplay_core::pcg_graph::gradient_noise_2d;
use foreplay_flora::grow::{BarkVertex, TreeModel, grow as grow_flora_tree};
use foreplay_flora::omm::LeafQuadOmmGpu;
use foreplay_flora::species::{self, Species};
use foreplay_flora::splat::{RelightableFloraSplat48, unpack_f16x2};
use foreplay_matsynth::grow as grow_matsynth;
use foreplay_matsynth::material::Material as MatsynthMaterial;
use foreplay_render::arbor_nanite_gpu::{SoftwareOmm64, bake_software_omm_64};
use foreplay_render::clustered_decals::{DecalTextureAtlas, PbrDecalDesc};
use foreplay_render::gaussian_causal_splats::{
    CausalFieldUniforms, CausalGaussianSplat, CausalGaussianSplatPipeline, CausalMaterialKind,
    CausalShockwave, CausalSplatAnchor, RelightableCausalSplat48,
};
use foreplay_render::gpu_pathtracer::{GpuPathCamera, GpuPathTriangle};
use foreplay_render::multimesh_indirect::{AffineTransform3x4, MultiMesh3D, MultiMeshLodDesc};
use foreplay_render::rays_house::backend::{
    Cwbvh8ComputeBackend, DirectLightingConfig, RayBackend, WgpuRayQueryBackend,
};
use foreplay_render::rays_house::causal_matsynth::{
    CausalMatsynthScene, MATSYNTH_TILE_DIM, MATSYNTH_TILE_TEXELS, MatsynthCausalTile,
    extract_combustion_lights,
};
use foreplay_render::rays_house::denoiser::{
    DenoiserPixelInput, DenoiserTrainingConfig, DenoiserTrainingSample, ForeplayDenoiser,
    ForeplayDenoiserConfig, ForeplayDenoiserWeights,
};
use foreplay_render::rays_house::pipeline::RayPipeline;
use foreplay_render::rays_house::reference_pt::{
    ReferencePathTracer, ReferencePtConfig, compute_linear_hdr_metrics,
};
use foreplay_render::rays_house::scene_contract::{
    ContractLightEntry, ContractMeshAsset, GPU_INSTANCE_CUTOUT_OMM, GpuMaterialDesc,
    GpuSceneContract,
};
use foreplay_render::rays_house::{
    DenoiserGuideAux, INSTANCE_FLAG_CUTOUT_OMM, INSTANCE_FLAG_GLASS_OR_WATER, INSTANCE_FLAG_LEANS,
    INSTANCE_FLAG_MOVING_CASTER, RayBackendKind, RaysHouseLight, RaysHouseSurface,
};
use foreplay_render::unified_pipeline::UnifiedRayConfig;
use foreplay_render::{
    ClusteredLight3D, GiEnvironment, HardwareDrawItem3D, HardwareVertex3D, PerspectiveCamera3D,
    PmremCubemap, RealVideoPostConfig, UnifiedDrawExtras, UnifiedMultiMeshDraw,
    UnifiedPipelineConfig, UnifiedReadbackMode, UnifiedRenderFrameInput, UnifiedRenderFrameOutput,
    WgpuRenderDevice,
};
use neptune::water::{
    JerlovWaterOptics, OceanWaveField, UnderwaterMeniscusAndCaustics, UnderwaterMeniscusConfig,
    WaterImpactField,
};
use serde::Serialize;

use super::types::{
    BUNKER_DOOR_POS, CameraFrame, DARK_OPS_CORE_POS, DynamicInstance, HARBOR_VILLAGE_POS,
    PLUNGE_POOL_POS, SDF_CAVE_POS, SEA_LEVEL_M, SURF_COVE_POS, WeatherPreset,
};
use super::world_gen::IslandWorld;

#[path = "rt_proving_ground/gaussian_relief_capture.rs"]
mod gaussian_relief_capture;
pub use gaussian_relief_capture::run_gaussian_relief_capture;

// ============================================================================
// Public Scorecard & Telemetry Types
// ============================================================================

#[derive(Clone, Debug, Serialize)]
pub struct HdrMetricsSummary {
    pub mean_luma: f64,
    pub max_luma: f64,
    pub non_finite_count: usize,
    pub active_pixels: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct M1FixtureBackendReport {
    pub requested_backend: String,
    pub active_backend: String,
    pub lit_luma: f64,
    pub occluded_luma: f64,
    pub contrast_ratio: f64,
    pub rt_shadow_pass_ms: f64,
    pub rt_vram_bytes: u64,
    pub passed: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct M1SuiteReport {
    pub analytic_sun_cwbvh8: M1FixtureBackendReport,
    pub analytic_sun_rayquery: M1FixtureBackendReport,
    pub emissive_panel_cwbvh8: M1FixtureBackendReport,
    pub emissive_panel_rayquery: M1FixtureBackendReport,
    pub omm_foliage_cwbvh8: M1FixtureBackendReport,
    pub omm_foliage_rayquery: M1FixtureBackendReport,
    pub omm_reference_pt_psnr_hdr: f64,
    pub passed: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct M2StressCaseReport {
    pub name: String,
    pub frames_run: usize,
    pub settle_frames: usize,
    pub peak_frame_delta: f64,
    pub settled_frame_delta: f64,
    pub peak_fast_frames: f32,
    pub preserved_history_len: f32,
    pub clamped_history_len: f32,
    pub mean_unified_ms: f64,
    pub non_finite_count: usize,
    pub passed: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct M2StressSuiteReport {
    pub swinging_door: M2StressCaseReport,
    pub light_switch_toggle: M2StressCaseReport,
    pub fast_camera_pan: M2StressCaseReport,
    pub windblown_foliage: M2StressCaseReport,
    pub passed: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct M3StationReport {
    pub index: usize,
    pub name: String,
    pub zone_label: String,
    pub camera_eye: [f32; 3],
    pub camera_target: [f32; 3],
    pub draw_items: usize,
    pub triangles: u32,
    pub active_lights: u32,
    pub flora_trees: usize,
    pub flora_leaf_quads: usize,
    pub matsynth_decals: usize,
    pub causal_matsynth_tiles: usize,
    pub causal_combustion_lights: u32,
    pub causal_radiative_drying_delta: f32,
    pub causal_splats_advected: u32,
    pub neptune_water_vertices: usize,
    pub rt_backend_used: String,
    pub rt_shadow_pass_ms: f64,
    pub rt_gi_pass_ms: f64,
    pub denoiser_ms: f64,
    pub total_frame_ms: f64,
    pub rt_vram_bytes: u64,
    pub hdr_metrics: HdrMetricsSummary,
    pub streaming_light_remapped: bool,
    pub real_video_enabled: bool,
    pub real_video_post_active: bool,
    pub real_video_cut_reset: bool,
    pub real_video_output_dims: Option<[u32; 2]>,
}

#[derive(Clone, Debug, Serialize)]
pub struct M3RouteReport {
    pub stations: Vec<M3StationReport>,
    pub structure_version_transitions: u64,
    pub light_remap_preserved_sun: bool,
    pub passed: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct RtProvingGroundScorecard {
    pub adapter_name: String,
    pub hardware_gpu: bool,
    pub ray_query_supported: bool,
    pub width: u32,
    pub height: u32,
    pub real_video_enabled: bool,
    pub fprd_trained_epochs: u32,
    pub fprd_baseline_rmse: f64,
    pub fprd_quantized_rmse: f64,
    pub fprd_bytes_len: usize,
    pub m1: M1SuiteReport,
    pub m2: M2StressSuiteReport,
    pub m3: M3RouteReport,
    pub total_elapsed_ms: f64,
    pub all_passed: bool,
}

// ============================================================================
// Opt-in `--real-video` Post-Chain Flag & Toggle Helpers (default OFF)
// ============================================================================

/// CLI flag enabling `RealVideoPostConfig::alpine_cinema()` on `RayPipeline`.
pub const REAL_VIDEO_FLAG: &str = "--real-video";

/// CLI flag scrubbing physical solar elevation and azimuth (`0.0..=24.0` hours).
pub const SUN_HOUR_FLAG: &str = "--sun-hour";

/// CLI flag enabling the unified Dream Stack hero preset (`RealVideoPostConfig::alpine_cinema()`
/// + `enable_haar_nrc = true` + structured JSON frame-time/VRAM telemetry).
pub const DREAM_STACK_FLAG: &str = "--dream-stack";

/// Physical solar direction, color, intensity, and sky ambient for a given local solar hour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolarAtmosphereState {
    pub sun_hour: f32,
    pub elevation_deg: f32,
    pub azimuth_deg: f32,
    /// Unit vector pointing from scene toward the sun/moon light source.
    pub dir_to_light: Vec3,
    /// Unit light travel direction (pointing from light source onto the scene).
    pub light_travel_dir: Vec3,
    pub sun_color: [f32; 3],
    pub sun_intensity: f32,
    pub sky_ambient: [f32; 3],
    pub sky_ambient_intensity: f32,
}

/// Structured per-frame telemetry emitted as JSON when `--dream-stack` is enabled.
#[derive(Clone, Debug, Serialize)]
pub struct DreamStackTelemetry {
    pub dream_stack_enabled: bool,
    pub real_video_enabled: bool,
    pub haar_nrc_enabled: bool,
    pub sun_hour: Option<f32>,
    pub sun_elevation_deg: Option<f32>,
    pub sun_azimuth_deg: Option<f32>,
    pub frame_index: u32,
    pub total_frame_ms: f64,
    pub rt_shadow_pass_ms: f64,
    pub rt_gi_pass_ms: f64,
    pub denoiser_ms: f64,
    pub rt_vram_bytes: u64,
    pub rt_vram_mib: f64,
    pub real_video_post_active: bool,
    pub mean_luminance: Option<f64>,
    pub non_finite_pixels: Option<usize>,
}

/// Measure HDR mean luminance and non-finite pixel count when a CPU HDR readback is present.
///
/// Returns `(None, None)` on `ZeroCopyGpuOnly` frames where `hdr_rgba32f` is empty (so JSON
/// telemetry emits `null` rather than falsely claiming a black finite frame).
#[must_use]
fn hdr_telemetry_metrics(hdr_rgba32f: &[f32]) -> (Option<f64>, Option<usize>) {
    if hdr_rgba32f.len() < 4 {
        (None, None)
    } else {
        let metrics = summarize_hdr(hdr_rgba32f);
        (Some(metrics.mean_luma), Some(metrics.non_finite_count))
    }
}

fn is_value_taking_cli_flag(token: &str) -> bool {
    matches!(
        token,
        "--capture"
            | "--rt-capture"
            | "--rt-gaussian-relief"
            | "--paved-replay"
            | "--terrain-benchmark"
            | "--terrain-recipe"
            | "--terrain-live"
            | "--terrain-live-review"
            | "--rocky-shore-capture"
            | "--rocky-shore-frames"
            | "--rocky-shore-compare"
            | "--sun-hour"
    )
}

/// Parse `--real-video` from CLI arguments without false positives inside values or after `--`.
#[must_use]
pub fn real_video_enabled_from_args<I, S>(args: I) -> bool
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut skip_next = false;
    for arg in args {
        let token = arg.as_ref();
        if skip_next {
            skip_next = false;
            continue;
        }
        if token == "--" {
            break;
        }
        if is_value_taking_cli_flag(token) {
            skip_next = true;
            continue;
        }
        if token == REAL_VIDEO_FLAG {
            return true;
        }
    }
    false
}

/// Parse `--dream-stack` from CLI arguments without false positives inside values or after `--`.
#[must_use]
pub fn dream_stack_enabled_from_args<I, S>(args: I) -> bool
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut skip_next = false;
    for arg in args {
        let token = arg.as_ref();
        if skip_next {
            skip_next = false;
            continue;
        }
        if token == "--" {
            break;
        }
        if is_value_taking_cli_flag(token) {
            skip_next = true;
            continue;
        }
        if token == DREAM_STACK_FLAG {
            return true;
        }
    }
    false
}

/// Parse `--sun-hour <0..24>` (or `--sun-hour=<0..24>`) from CLI arguments.
///
/// Returns `None` when absent, non-finite, or outside `[0.0, 24.0]`.
#[must_use]
pub fn sun_hour_from_args<I, S>(args: I) -> Option<f32>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let parse_valid = |raw: &str| -> Option<f32> {
        let v = raw.parse::<f32>().ok()?;
        (v.is_finite() && (0.0..=24.0).contains(&v)).then_some(v)
    };
    let mut iter = args.into_iter();
    let mut skip_next = false;
    while let Some(arg) = iter.next() {
        let token = arg.as_ref();
        if skip_next {
            skip_next = false;
            continue;
        }
        if token == "--" {
            break;
        }
        if token == SUN_HOUR_FLAG {
            let next = iter.next()?;
            return parse_valid(next.as_ref());
        }
        if let Some(val) = token.strip_prefix("--sun-hour=") {
            return parse_valid(val);
        }
        if is_value_taking_cli_flag(token) {
            skip_next = true;
        }
    }
    None
}

/// Returns `true` when `--real-video` was passed on the process command line.
#[must_use]
pub fn real_video_enabled() -> bool {
    real_video_enabled_from_args(std::env::args().skip(1))
}

/// Returns `true` when `--dream-stack` was passed on the process command line.
#[must_use]
pub fn dream_stack_enabled() -> bool {
    dream_stack_enabled_from_args(std::env::args().skip(1))
}

/// Returns the parsed `--sun-hour <0..24>` override when passed on the process command line.
#[must_use]
pub fn sun_hour_override() -> Option<f32> {
    sun_hour_from_args(std::env::args().skip(1))
}

/// Compute physical solar elevation, azimuth, transmittance tint, and sky ambient for `hour` in `[0, 24]`.
#[must_use]
pub fn solar_state_for_hour(hour: f32) -> SolarAtmosphereState {
    let h = if hour.is_finite() {
        hour.rem_euclid(24.0)
    } else {
        12.0
    };
    let hour_angle = (h - 12.0) * (std::f32::consts::PI / 12.0);
    let lat = 38.0_f32.to_radians();
    let dec = 20.0_f32.to_radians();
    let sin_el = (lat.sin() * dec.sin() + lat.cos() * dec.cos() * hour_angle.cos()).clamp(-1.0, 1.0);
    let el_rad = sin_el.asin();
    let cos_el = el_rad.cos().max(1.0e-4);
    let cos_az = ((dec.sin() - lat.sin() * sin_el) / (lat.cos() * cos_el)).clamp(-1.0, 1.0);
    let mut az_rad = cos_az.acos();
    if hour_angle.sin() > 0.0 {
        az_rad = std::f32::consts::TAU - az_rad;
    }

    let raw_to_sun = Vec3::new(
        el_rad.cos() * az_rad.sin(),
        el_rad.sin(),
        el_rad.cos() * az_rad.cos(),
    )
    .normalize_or_zero();
    let elevation_deg = el_rad.to_degrees();
    let azimuth_deg = az_rad.to_degrees();

    let (dir_to_light, sun_color, sun_intensity, sky_ambient, sky_ambient_intensity) =
        if elevation_deg <= 0.0 {
            // Night: cool silver-blue moonlight from an elevated arc so shadows remain well-defined.
            let moon_dir = Vec3::new(-0.32, 0.58, -0.75).normalize();
            (
                moon_dir,
                [0.34, 0.46, 0.72],
                0.42,
                [0.014, 0.022, 0.042],
                0.045,
            )
        } else {
            // Smooth atmospheric air-mass tint from warm golden hour (0..25 deg) to crisp zenith.
            let t = (elevation_deg / 28.0).clamp(0.0, 1.0);
            let s = t * t * (3.0 - 2.0 * t);
            let lerp3 = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
                [
                    a[0] + (b[0] - a[0]) * s,
                    a[1] + (b[1] - a[1]) * s,
                    a[2] + (b[2] - a[2]) * s,
                ]
            };
            let sun_rgb = lerp3([1.0, 0.54, 0.22], [1.0, 0.97, 0.91]);
            let sky_rgb = lerp3([0.20, 0.12, 0.08], [0.10, 0.16, 0.28]);
            let intensity = 1.35 + (3.65 - 1.35) * s;
            let amb_i = 0.09 + (0.15 - 0.09) * s;
            (raw_to_sun, sun_rgb, intensity, sky_rgb, amb_i)
        };

    SolarAtmosphereState {
        sun_hour: h,
        elevation_deg,
        azimuth_deg,
        dir_to_light,
        light_travel_dir: (-dir_to_light).normalize_or_zero(),
        sun_color,
        sun_intensity,
        sky_ambient,
        sky_ambient_intensity,
    }
}

/// Apply a `--sun-hour` solar state to directional scene lights and sky ambient configuration.
pub fn apply_sun_hour_to_lights_and_config(
    sun_hour: f32,
    inside_bunker: bool,
    lights: &mut Vec<ClusteredLight3D>,
    cfg: &mut UnifiedPipelineConfig,
) -> SolarAtmosphereState {
    let solar = solar_state_for_hour(sun_hour);
    let eff_intensity = if inside_bunker {
        (solar.sun_intensity * 0.35).max(0.20)
    } else {
        solar.sun_intensity
    };
    let sun_light = ClusteredLight3D::directional(
        solar.light_travel_dir.to_array(),
        solar.sun_color,
        eff_intensity,
        true,
    );
    if let Some(first) = lights.first_mut() {
        *first = sun_light;
    } else {
        lights.push(sun_light);
    }
    if !inside_bunker {
        cfg.scene.gi =
            GiEnvironment::minimal_ambient(solar.sky_ambient, solar.sky_ambient_intensity);
        cfg.scene.clear_color = [
            solar.sky_ambient[0],
            solar.sky_ambient[1],
            solar.sky_ambient[2],
            1.0,
        ];
    }
    solar
}

/// Toggle `RealVideoPostConfig` on `ray_pipe` with zero churn when default-OFF.
pub fn apply_real_video_post_config(ray_pipe: &mut RayPipeline, enabled: bool) -> bool {
    if enabled {
        ray_pipe.set_real_video_post_config(RealVideoPostConfig::alpine_cinema());
        true
    } else {
        if ray_pipe.real_video_post_config().enabled {
            ray_pipe.set_real_video_post_config(RealVideoPostConfig::default());
        }
        false
    }
}

/// Detect camera cuts (large translation or sharp view-direction jump) requiring temporal reset.
#[must_use]
pub fn is_camera_cut(prev: &PerspectiveCamera3D, next: &PerspectiveCamera3D) -> bool {
    let pos_jump_sq = prev.position.distance_squared(next.position);
    if !pos_jump_sq.is_finite() || pos_jump_sq > 100.0 {
        return true;
    }
    let prev_fwd = prev.rotation * Vec3::NEG_Z;
    let next_fwd = next.rotation * Vec3::NEG_Z;
    let dot = prev_fwd.normalize_or_zero().dot(next_fwd.normalize_or_zero());
    !dot.is_finite() || dot < 0.5
}

fn readback_rgba8_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
) -> Result<Vec<u8>, String> {
    if tex.format() != wgpu::TextureFormat::Rgba8Unorm {
        return Err(format!(
            "expected Rgba8Unorm real_video_output_texture, got {:?}",
            tex.format()
        ));
    }
    let tw = tex.width();
    let th = tex.height();
    let bpp = 4u32;
    let unpadded_bpr = tw * bpp;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let size = u64::from(padded_bpr) * u64::from(th);
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fernbank_real_video_rb"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("fernbank_real_video_rb_enc"),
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
    let slice = rb.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("real-video readback device poll failed: {e}"))?;
    rx.recv()
        .map_err(|e| format!("real-video readback channel closed: {e}"))?
        .map_err(|e| format!("real-video readback map failed: {e}"))?;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format!("real-video readback mapped range failed: {e}"))?;
    let mut packed = Vec::with_capacity((unpadded_bpr * th) as usize);
    for row in 0..th as usize {
        let start = row * padded_bpr as usize;
        packed.extend_from_slice(&mapped[start..start + unpadded_bpr as usize]);
    }
    drop(mapped);
    rb.unmap();
    Ok(packed)
}

// ============================================================================
// Interactive Windowed Rays House Runner (`R` key / `--rays`)
// ============================================================================

#[derive(Clone, Debug)]
pub struct InteractiveRayStats {
    pub backend_used: Option<RayBackendKind>,
    pub rt_shadow_pass_ms: f64,
    pub rt_gi_pass_ms: f64,
    pub denoiser_ms: f64,
    pub total_frame_ms: f64,
    pub rt_vram_bytes: u64,
    pub real_video_active: bool,
    pub real_video_cut_reset: bool,
}

pub struct InteractiveRaysRunner {
    enabled: bool,
    real_video_enabled: bool,
    real_video_applied: bool,
    dream_stack_enabled: bool,
    sun_hour: Option<f32>,
    backend: RayBackendKind,
    device: Option<WgpuRenderDevice>,
    prev_camera: Option<PerspectiveCamera3D>,
    frame_index: u32,
    last_stats: Option<InteractiveRayStats>,
    last_dream_stack_telemetry: Option<DreamStackTelemetry>,
    cached_world_items: Vec<HardwareDrawItem3D>,
}

impl InteractiveRaysRunner {
    #[must_use]
    pub fn new(enabled: bool) -> Self {
        let dream = dream_stack_enabled();
        Self::new_with_real_video(enabled, real_video_enabled() || dream)
            .with_dream_stack(dream)
            .with_sun_hour(sun_hour_override())
    }

    #[must_use]
    pub fn new_with_real_video(enabled: bool, real_video_enabled: bool) -> Self {
        Self {
            enabled,
            real_video_enabled,
            real_video_applied: false,
            dream_stack_enabled: false,
            sun_hour: None,
            backend: RayBackendKind::WgpuRayQuery,
            device: None,
            prev_camera: None,
            frame_index: 0,
            last_stats: None,
            last_dream_stack_telemetry: None,
            cached_world_items: Vec::new(),
        }
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[must_use]
    pub const fn real_video_enabled(&self) -> bool {
        self.real_video_enabled
    }

    #[must_use]
    pub const fn dream_stack_enabled(&self) -> bool {
        self.dream_stack_enabled
    }

    #[must_use]
    pub const fn sun_hour(&self) -> Option<f32> {
        self.sun_hour
    }

    #[must_use]
    pub fn with_real_video(mut self, enabled: bool) -> Self {
        self.real_video_enabled = enabled;
        self
    }

    #[must_use]
    pub fn with_dream_stack(mut self, enabled: bool) -> Self {
        self.dream_stack_enabled = enabled;
        if enabled {
            self.real_video_enabled = true;
        }
        self
    }

    #[must_use]
    pub fn with_sun_hour(mut self, sun_hour: Option<f32>) -> Self {
        self.sun_hour = sun_hour.filter(|h| h.is_finite() && (0.0..=24.0).contains(h));
        self
    }

    #[must_use]
    pub const fn last_stats(&self) -> Option<&InteractiveRayStats> {
        self.last_stats.as_ref()
    }

    #[must_use]
    pub const fn last_dream_stack_telemetry(&self) -> Option<&DreamStackTelemetry> {
        self.last_dream_stack_telemetry.as_ref()
    }

    pub fn toggle(&mut self) -> bool {
        self.enabled = !self.enabled;
        if !self.enabled {
            self.last_stats = None;
        }
        self.enabled
    }

    pub fn cycle_backend(&mut self) -> RayBackendKind {
        self.backend = match self.backend {
            RayBackendKind::WgpuRayQuery => RayBackendKind::ComputeCwbvh8,
            _ => RayBackendKind::WgpuRayQuery,
        };
        self.backend
    }

    /// Executes a non-blocking `ZeroCopyGpuOnly` unified HDR + Rays House frame over
    /// a compact local island window around `cam.eye`.
    pub fn step_frame(
        &mut self,
        world: &IslandWorld,
        cam: &CameraFrame,
        weather: WeatherPreset,
        time_s: f32,
        instances: &[(usize, DynamicInstance)],
    ) -> Result<Option<InteractiveRayStats>, String> {
        if !self.enabled {
            return Ok(None);
        }
        let device = self
            .device
            .get_or_insert_with(WgpuRenderDevice::new_or_fallback);

        if self.cached_world_items.is_empty() {
            // Coarse island shell so interactive toggle stays well within 60 Hz budget
            self.cached_world_items
                .push(build_terrain_patch_item(world, Vec2::ZERO, 260.0, 28));
        }

        let w = 320u32;
        let h = 180u32;
        let aspect = (w as f32) / (h as f32);
        let mut pcam = PerspectiveCamera3D::new(cam.eye, cam.fov_deg, aspect);
        pcam.near = cam.near.max(0.05);
        pcam.far = cam.far.max(100.0);
        pcam.look_at(cam.target, cam.up);

        let mut draw_items = self.cached_world_items.clone();
        // Add up to 16 nearest dynamic prop boxes for live moving-caster interaction
        let mut nearby: Vec<(f32, &DynamicInstance)> = instances
            .iter()
            .map(|(_, inst)| {
                let p = Vec3::new(inst.model_col3[0], inst.model_col3[1], inst.model_col3[2]);
                (p.distance_squared(cam.eye), inst)
            })
            .collect();
        nearby.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, inst) in nearby.into_iter().take(16) {
            let m = Mat4::from_cols(
                inst.model_col0.into(),
                inst.model_col1.into(),
                inst.model_col2.into(),
                inst.model_col3.into(),
            );
            draw_items.push(HardwareDrawItem3D::new_cube(1.2, m, inst.color, 0.45, 0.05));
        }

        let mut input = UnifiedRenderFrameInput::new(w, h, pcam);
        input.prev_camera = self.prev_camera;
        input.draw_extras_fill_len(draw_items.len());
        input.draw_items = draw_items;
        input.lights = weather_to_clustered_lights(weather, cam.inside_bunker);
        input.config = interactive_ray_pipeline_config(self.backend, time_s, self.frame_index);
        if self.dream_stack_enabled {
            input.config.rays.enable_haar_nrc = true;
        }
        let solar_state = self.sun_hour.map(|h| {
            apply_sun_hour_to_lights_and_config(
                h,
                cam.inside_bunker,
                &mut input.lights,
                &mut input.config,
            )
        });

        let real_video_on = self.real_video_enabled || self.dream_stack_enabled;
        let real_video_cut_reset = if real_video_on || self.real_video_applied {
            let ray_pipe = device.unified_renderer_mut().ray_pipeline_mut();
            let active = apply_real_video_post_config(ray_pipe, real_video_on);
            self.real_video_applied = active;
            let cut = active
                && self
                    .prev_camera
                    .as_ref()
                    .is_some_and(|prev| is_camera_cut(prev, &pcam));
            if cut {
                ray_pipe.reset_temporal_history();
            }
            cut
        } else {
            false
        };

        let out = device
            .render_scene_unified_hdr(&input)
            .map_err(|e| format!("Interactive Rays House frame error: {e}"))?;

        let real_video_active = real_video_on
            && device
                .unified_renderer_mut()
                .ray_pipeline()
                .is_some_and(|rp| {
                    rp.real_video_post_config().enabled && rp.real_video_output_texture().is_some()
                });

        if self.dream_stack_enabled {
            let (mean_luminance, non_finite_pixels) = hdr_telemetry_metrics(&out.hdr_rgba32f);
            let telemetry = DreamStackTelemetry {
                dream_stack_enabled: true,
                real_video_enabled: real_video_on,
                haar_nrc_enabled: input.config.rays.enable_haar_nrc,
                sun_hour: solar_state.map(|s| s.sun_hour),
                sun_elevation_deg: solar_state.map(|s| s.elevation_deg),
                sun_azimuth_deg: solar_state.map(|s| s.azimuth_deg),
                frame_index: self.frame_index,
                total_frame_ms: out.total_frame_ms,
                rt_shadow_pass_ms: out.rt_shadow_pass_ms,
                rt_gi_pass_ms: out.rt_gi_pass_ms,
                denoiser_ms: out.denoiser_ms,
                rt_vram_bytes: out.rt_vram_bytes,
                rt_vram_mib: out.rt_vram_bytes as f64 / (1024.0 * 1024.0),
                real_video_post_active: real_video_active,
                mean_luminance,
                non_finite_pixels,
            };
            if let Ok(json) = serde_json::to_string(&telemetry) {
                println!("[DreamStackJSON] {json}");
            }
            self.last_dream_stack_telemetry = Some(telemetry);
        } else if self.real_video_enabled {
            println!(
                "[RealVideo] frame={} backend={:?} total={:.2}ms shadow={:.2}ms gi={:.2}ms denoise={:.2}ms post_active={} cut_reset={}",
                self.frame_index,
                out.rt_backend_used,
                out.total_frame_ms,
                out.rt_shadow_pass_ms,
                out.rt_gi_pass_ms,
                out.denoiser_ms,
                real_video_active,
                real_video_cut_reset,
            );
        }

        self.prev_camera = Some(pcam);
        self.frame_index = self.frame_index.wrapping_add(1);

        let stats = InteractiveRayStats {
            backend_used: out.rt_backend_used,
            rt_shadow_pass_ms: out.rt_shadow_pass_ms,
            rt_gi_pass_ms: out.rt_gi_pass_ms,
            denoiser_ms: out.denoiser_ms,
            total_frame_ms: out.total_frame_ms,
            rt_vram_bytes: out.rt_vram_bytes,
            real_video_active,
            real_video_cut_reset,
        };
        self.last_stats = Some(stats.clone());
        Ok(Some(stats))
    }
}

trait InputExtrasExt {
    fn draw_extras_fill_len(&mut self, len: usize);
}

impl InputExtrasExt for UnifiedRenderFrameInput {
    fn draw_extras_fill_len(&mut self, len: usize) {
        self.draw_item_extras.clear();
        self.draw_item_extras
            .resize(len, UnifiedDrawExtras::default());
    }
}

// ============================================================================
// Entrypoints for `--rt-verify`, `--rt-capture <DIR>`, `--rt-benchmark`
// ============================================================================

pub fn run_rt_verify() -> Result<(), String> {
    let scorecard = execute_proving_ground(None, 192, 128)?;
    print_scorecard_summary(&scorecard);
    if !scorecard.all_passed {
        return Err("Rays House M1–M3 Proving Ground verification failed".to_string());
    }
    Ok(())
}

pub fn run_rt_capture(out_dir: &Path, width: u32, height: u32) -> Result<(), String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create capture dir {}: {e}", out_dir.display()))?;
    let w = width.clamp(128, 1920);
    let h = height.clamp(96, 1080);
    let scorecard = execute_proving_ground(Some(out_dir), w, h)?;
    let json_path = out_dir.join("scorecard.json");
    let json = serde_json::to_string_pretty(&scorecard)
        .map_err(|e| format!("failed to serialize scorecard: {e}"))?;
    std::fs::write(&json_path, json)
        .map_err(|e| format!("failed to write {}: {e}", json_path.display()))?;
    print_scorecard_summary(&scorecard);
    println!("Saved Rays House scorecard -> {}", json_path.display());
    if !scorecard.all_passed {
        return Err("Rays House M1–M3 capture run reported failing checks".to_string());
    }
    Ok(())
}

pub fn run_rt_benchmark(out_dir: Option<&Path>, width: u32, height: u32) -> Result<(), String> {
    let w = width.clamp(160, 1920);
    let h = height.clamp(90, 1080);
    let scorecard = execute_proving_ground(out_dir, w, h)?;
    if let Some(dir) = out_dir {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create benchmark dir {}: {e}", dir.display()))?;
        let json_path = dir.join("benchmark_scorecard.json");
        let json = serde_json::to_string_pretty(&scorecard)
            .map_err(|e| format!("failed to serialize benchmark scorecard: {e}"))?;
        std::fs::write(&json_path, json)
            .map_err(|e| format!("failed to write {}: {e}", json_path.display()))?;
        println!("Saved benchmark scorecard -> {}", json_path.display());
    }
    print_scorecard_summary(&scorecard);
    if !scorecard.all_passed {
        return Err("Rays House M1–M3 benchmark reported failing checks".to_string());
    }
    Ok(())
}

fn execute_proving_ground(
    capture_dir: Option<&Path>,
    width: u32,
    height: u32,
) -> Result<RtProvingGroundScorecard, String> {
    let dream_stack = dream_stack_enabled();
    execute_proving_ground_full(
        capture_dir,
        width,
        height,
        real_video_enabled() || dream_stack,
        dream_stack,
        sun_hour_override(),
    )
}

fn execute_proving_ground_with_options(
    capture_dir: Option<&Path>,
    width: u32,
    height: u32,
    real_video: bool,
) -> Result<RtProvingGroundScorecard, String> {
    execute_proving_ground_full(capture_dir, width, height, real_video, false, None)
}

fn execute_proving_ground_full(
    capture_dir: Option<&Path>,
    width: u32,
    height: u32,
    real_video: bool,
    dream_stack: bool,
    sun_hour: Option<f32>,
) -> Result<RtProvingGroundScorecard, String> {
    let t0 = Instant::now();
    let mut device = WgpuRenderDevice::new_or_fallback();
    let adapter_name = device.adapter_summary();
    let hardware_gpu = device.is_hardware_accelerated();
    let ray_query_supported = device.device().is_some_and(|d| {
        d.features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    });

    let fprd = trained_fprd_preset();
    let m1 = run_m1_shadow_fixtures(&mut device, capture_dir, width, height)?;
    let m2 = run_m2_stress_suite(&mut device, capture_dir, width, height)?;
    let m3 = run_m3_fernbank_route_with_options(
        &mut device,
        capture_dir,
        width,
        height,
        real_video || dream_stack,
        dream_stack,
        sun_hour,
    )?;

    let all_passed = m1.passed && m2.passed && m3.passed;
    Ok(RtProvingGroundScorecard {
        adapter_name,
        hardware_gpu,
        ray_query_supported,
        width,
        height,
        real_video_enabled: real_video,
        fprd_trained_epochs: fprd.weights.trained_epochs,
        fprd_baseline_rmse: fprd.baseline_rmse,
        fprd_quantized_rmse: fprd.final_quantized_rmse,
        fprd_bytes_len: fprd.fprd_bytes.len(),
        m1,
        m2,
        m3,
        total_elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        all_passed,
    })
}

// ============================================================================
// M1: Shadow Fixtures (Analytic Sun, Emissive Panel, SoftwareOmm64 Foliage)
// ============================================================================

fn run_m1_shadow_fixtures(
    device: &mut WgpuRenderDevice,
    capture_dir: Option<&Path>,
    width: u32,
    height: u32,
) -> Result<M1SuiteReport, String> {
    let m1_dir = capture_dir.map(|d| d.join("m1"));
    if let Some(dir) = &m1_dir {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
    }

    let hw = device.is_hardware_accelerated();
    let aspect = (width as f32) / (height.max(1) as f32);
    let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 3.0, 5.5), 58.0, aspect);
    cam.look_at(Vec3::ZERO, Vec3::Y);

    let cx0 = width / 2 - 4.min(width / 4);
    let cy0 = height / 2 - 4.min(height / 4);
    let cx1 = (cx0 + 8).min(width);
    let cy1 = (cy0 + 8).min(height);

    // ---- M1a: Analytic Sun + Moving Blocker ----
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
    let blocker_lit = HardwareDrawItem3D::new_cube(
        2.2,
        Mat4::from_translation(Vec3::new(9.5, 2.0, 0.0)),
        [0.2, 0.2, 0.22, 1.0],
        0.85,
        0.0,
    );
    let blocker_occ = HardwareDrawItem3D::new_cube(
        2.2,
        Mat4::from_translation(-sun_dir * 2.5),
        [0.2, 0.2, 0.22, 1.0],
        0.85,
        0.0,
    );

    let mut run_m1a_backend =
        |backend: RayBackendKind, tag: &str| -> Result<M1FixtureBackendReport, String> {
            let mut inp_lit = UnifiedRenderFrameInput::new(width, height, cam);
            inp_lit.draw_items = vec![floor.clone(), blocker_lit.clone()];
            inp_lit.draw_extras_fill_len(2);
            inp_lit.lights = vec![sun];
            inp_lit.config = m1_shadow_only_ray_config(backend, 0.0, 0);

            let out_lit = device
                .render_scene_unified_hdr(&inp_lit)
                .map_err(|e| format!("M1a lit ({tag}) failed: {e}"))?;

            let mut inp_occ = inp_lit;
            inp_occ.draw_items = vec![floor.clone(), blocker_occ.clone()];
            inp_occ.config.frame_index = 1;
            let out_occ = device
                .render_scene_unified_hdr(&inp_occ)
                .map_err(|e| format!("M1a occ ({tag}) failed: {e}"))?;

            if let Some(dir) = &m1_dir {
                save_unified_outputs(dir, &format!("m1a_sun_lit_{tag}"), &out_lit)?;
                save_unified_outputs(dir, &format!("m1a_sun_occ_{tag}"), &out_occ)?;
            }

            let lit_luma = avg_hdr_luma(&out_lit.hdr_rgba32f, width, cx0, cy0, cx1, cy1);
            let occ_luma = avg_hdr_luma(&out_occ.hdr_rgba32f, width, cx0, cy0, cx1, cy1);
            let passed = if hw {
                lit_luma > 0.45 && occ_luma < lit_luma * 0.40
            } else {
                true
            };
            Ok(M1FixtureBackendReport {
                requested_backend: format!("{backend:?}"),
                active_backend: format!("{:?}", out_occ.rt_backend_used.unwrap_or(backend)),
                lit_luma,
                occluded_luma: occ_luma,
                contrast_ratio: lit_luma / occ_luma.max(1e-4),
                rt_shadow_pass_ms: out_occ.rt_shadow_pass_ms,
                rt_vram_bytes: out_occ.rt_vram_bytes,
                passed,
            })
        };

    let analytic_sun_cwbvh8 = run_m1a_backend(RayBackendKind::ComputeCwbvh8, "cwbvh8")?;
    let analytic_sun_rayquery = run_m1a_backend(RayBackendKind::WgpuRayQuery, "rayquery")?;

    // ---- M1b: Emissive Panel + Moving Blocker ----
    let mut panel = HardwareDrawItem3D::new_cube(
        1.0,
        Mat4::from_translation(Vec3::new(0.0, 3.2, 0.0))
            * Mat4::from_scale(Vec3::new(2.2, 0.16, 2.2)),
        [1.0, 0.9, 0.7, 1.0],
        0.5,
        0.0,
    );
    panel.emission = [16.0, 13.0, 9.5];
    panel.cast_shadows = false;
    let panel_light = ClusteredLight3D::spot(
        [0.0, 2.9, 0.0],
        [0.0, -1.0, 0.0],
        [1.0, 0.88, 0.70],
        32.0,
        14.0,
        0.45,
        0.98,
        true,
    );
    let panel_blocker_off = HardwareDrawItem3D::new_cube(
        1.6,
        Mat4::from_translation(Vec3::new(8.0, 1.4, 0.0)),
        [0.15, 0.15, 0.18, 1.0],
        0.85,
        0.0,
    );
    let panel_blocker_on = HardwareDrawItem3D::new_cube(
        2.0,
        Mat4::from_translation(Vec3::new(0.0, 1.4, 0.0)),
        [0.15, 0.15, 0.18, 1.0],
        0.85,
        0.0,
    );

    let mut run_m1b_backend =
        |backend: RayBackendKind, tag: &str| -> Result<M1FixtureBackendReport, String> {
            let mut inp_lit = UnifiedRenderFrameInput::new(width, height, cam);
            inp_lit.draw_items = vec![floor.clone(), panel.clone(), panel_blocker_off.clone()];
            inp_lit.draw_extras_fill_len(3);
            inp_lit.lights = vec![panel_light];
            inp_lit.config = m1_shadow_only_ray_config(backend, 0.0, 0);

            let out_lit = device
                .render_scene_unified_hdr(&inp_lit)
                .map_err(|e| format!("M1b lit ({tag}) failed: {e}"))?;

            let mut inp_occ = inp_lit;
            inp_occ.draw_items = vec![floor.clone(), panel.clone(), panel_blocker_on.clone()];
            inp_occ.config.frame_index = 1;
            let out_occ = device
                .render_scene_unified_hdr(&inp_occ)
                .map_err(|e| format!("M1b occ ({tag}) failed: {e}"))?;

            if let Some(dir) = &m1_dir {
                save_unified_outputs(dir, &format!("m1b_emissive_lit_{tag}"), &out_lit)?;
                save_unified_outputs(dir, &format!("m1b_emissive_occ_{tag}"), &out_occ)?;
            }

            let lit_luma = avg_hdr_luma(&out_lit.hdr_rgba32f, width, cx0, cy0, cx1, cy1);
            let occ_luma = avg_hdr_luma(&out_occ.hdr_rgba32f, width, cx0, cy0, cx1, cy1);
            let passed = if hw {
                lit_luma > 0.45 && occ_luma < lit_luma * 0.40
            } else {
                true
            };
            Ok(M1FixtureBackendReport {
                requested_backend: format!("{backend:?}"),
                active_backend: format!("{:?}", out_occ.rt_backend_used.unwrap_or(backend)),
                lit_luma,
                occluded_luma: occ_luma,
                contrast_ratio: lit_luma / occ_luma.max(1e-4),
                rt_shadow_pass_ms: out_occ.rt_shadow_pass_ms,
                rt_vram_bytes: out_occ.rt_vram_bytes,
                passed,
            })
        };

    let emissive_panel_cwbvh8 = run_m1b_backend(RayBackendKind::ComputeCwbvh8, "cwbvh8")?;
    let emissive_panel_rayquery = run_m1b_backend(RayBackendKind::WgpuRayQuery, "rayquery")?;

    // ---- M1c: Alpha-Cutout Foliage (`SoftwareOmm64`) on Cwbvh8 + WgpuRayQuery + ReferencePT + Unified ----
    let (omm_foliage_cwbvh8, omm_foliage_rayquery, omm_reference_pt_psnr_hdr) =
        run_m1c_software_omm_fixture(device, m1_dir.as_deref(), width, height)?;

    let passed = analytic_sun_cwbvh8.passed
        && analytic_sun_rayquery.passed
        && emissive_panel_cwbvh8.passed
        && emissive_panel_rayquery.passed
        && omm_foliage_cwbvh8.passed
        && omm_foliage_rayquery.passed;

    Ok(M1SuiteReport {
        analytic_sun_cwbvh8,
        analytic_sun_rayquery,
        emissive_panel_cwbvh8,
        emissive_panel_rayquery,
        omm_foliage_cwbvh8,
        omm_foliage_rayquery,
        omm_reference_pt_psnr_hdr,
        passed,
    })
}

fn run_m1c_software_omm_fixture(
    device: &mut WgpuRenderDevice,
    m1_dir: Option<&Path>,
    width: u32,
    height: u32,
) -> Result<(M1FixtureBackendReport, M1FixtureBackendReport, f64), String> {
    let hw = device.is_hardware_accelerated();
    let omm_w = 64u32;
    let omm_h = 64u32;

    let leaf_mask = bake_software_omm_64(0.5, |bary| {
        // Fern frond / serrated leaf alpha pattern across barycentric domain
        let u = bary[1];
        let v = bary[2];
        let spine = (u - 0.35).abs() + (v - 0.35).abs();
        if spine < 0.28 { 1.0 } else { 0.0 }
    });

    let build_omm_scene = |mask: SoftwareOmm64| {
        let mut scene = GpuSceneContract::new();
        let floor_mesh = scene.alloc_mesh_id();
        let leaf_mesh = scene.alloc_mesh_id();
        let floor_mat = scene.alloc_material_id();
        let leaf_mat = scene.alloc_material_id();
        scene.upsert_material(
            floor_mat,
            GpuMaterialDesc::pbr([0.85, 0.85, 0.85], 0.8, 0.0),
        );
        scene.upsert_material(leaf_mat, GpuMaterialDesc::pbr([0.15, 0.55, 0.18], 0.6, 0.0));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            floor_mesh,
            make_quad_tris(4.0, 0.0, [0.0, 1.0, 0.0]),
            None,
        ));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            leaf_mesh,
            make_quad_tris(1.1, 0.0, [0.0, 1.0, 0.0]),
            Some(vec![mask, mask]),
        ));
        let fi = scene.alloc_instance_id();
        let li = scene.alloc_instance_id();
        scene.upsert_instance(fi, floor_mesh, floor_mat, Mat4::IDENTITY, 0);
        scene.upsert_instance(
            li,
            leaf_mesh,
            leaf_mat,
            Mat4::from_translation(Vec3::new(0.0, 1.8, 0.0)),
            GPU_INSTANCE_CUTOUT_OMM,
        );
        let lid = scene.alloc_light_id();
        scene.upsert_light(ContractLightEntry {
            id: lid,
            light: RaysHouseLight {
                pos_radius: [0.0, 3.6, 0.0, 0.1],
                color_power: [32.0, 32.0, 32.0, 32.0],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            },
            tri_vertices: None,
            source_instance: None,
        });
        scene
    };

    let cam_pt = GpuPathCamera {
        origin: Vec3::new(0.0, 2.2, 4.2),
        target: Vec3::new(0.0, 0.2, 0.0),
        up: Vec3::Y,
        fov_y_radians: 55.0_f32.to_radians(),
        aspect_ratio: 1.0,
        aperture: 0.0,
        focus_dist: 4.2,
    };
    let cfg_pt = DirectLightingConfig {
        camera: cam_pt,
        width: omm_w,
        height: omm_h,
        shadow_bias: 1e-3,
        ambient_sky: [0.01, 0.015, 0.02],
    };

    let mut cwbvh_backend = Cwbvh8ComputeBackend::new(device);
    let mut rq_backend = WgpuRayQueryBackend::new(device);

    let mut scene_transp = build_omm_scene(SoftwareOmm64::all_transparent());
    let mut scene_opaque = build_omm_scene(SoftwareOmm64::all_opaque());
    let mut scene_leaf = build_omm_scene(leaf_mask);

    cwbvh_backend
        .sync_scene(&mut scene_transp)
        .map_err(|e| format!("M1c cwbvh transp sync: {e}"))?;
    let out_transp_c = cwbvh_backend
        .render_direct_lit_hdr(&cfg_pt)
        .map_err(|e| format!("M1c cwbvh transp render: {e}"))?;

    rq_backend
        .sync_scene(&mut scene_transp)
        .map_err(|e| format!("M1c rq transp sync: {e}"))?;
    let out_transp_r = rq_backend
        .render_direct_lit_hdr(&cfg_pt)
        .map_err(|e| format!("M1c rq transp render: {e}"))?;

    cwbvh_backend
        .sync_scene(&mut scene_opaque)
        .map_err(|e| format!("M1c cwbvh opaque sync: {e}"))?;
    let out_opaque_c = cwbvh_backend
        .render_direct_lit_hdr(&cfg_pt)
        .map_err(|e| format!("M1c cwbvh opaque render: {e}"))?;

    rq_backend
        .sync_scene(&mut scene_opaque)
        .map_err(|e| format!("M1c rq opaque sync: {e}"))?;
    let out_opaque_r = rq_backend
        .render_direct_lit_hdr(&cfg_pt)
        .map_err(|e| format!("M1c rq opaque render: {e}"))?;

    cwbvh_backend
        .sync_scene(&mut scene_leaf)
        .map_err(|e| format!("M1c cwbvh leaf sync: {e}"))?;
    let out_leaf_c = cwbvh_backend
        .render_direct_lit_hdr(&cfg_pt)
        .map_err(|e| format!("M1c cwbvh leaf render: {e}"))?;

    rq_backend
        .sync_scene(&mut scene_leaf)
        .map_err(|e| format!("M1c rq leaf sync: {e}"))?;
    let out_leaf_r = rq_backend
        .render_direct_lit_hdr(&cfg_pt)
        .map_err(|e| format!("M1c rq leaf render: {e}"))?;

    // Cross-check against ReferencePathTracer on transparent vs opaque OMM
    let pt = ReferencePathTracer::new();
    let ref_transp = pt.render(
        &mut scene_transp,
        &ReferencePtConfig {
            camera: cam_pt,
            width: omm_w,
            height: omm_h,
            spp: 4,
            max_bounces: 1,
            sky_radiance: [0.01, 0.015, 0.02],
            shadow_bias: 1e-3,
            seed: 42,
            clamp_radiance: 100.0,
        },
    );
    let metrics = compute_linear_hdr_metrics(&out_transp_c.linear_hdr_rgba32f, &ref_transp.pixels);

    // Also render multi-blade foliage canopy through `WgpuRenderDevice::render_scene_unified_hdr`
    let aspect = (width as f32) / (height.max(1) as f32);
    let mut u_cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.8, 5.2), 55.0, aspect);
    u_cam.look_at(Vec3::new(0.0, 0.6, 0.0), Vec3::Y);
    let mut u_floor = HardwareDrawItem3D::new_cube(
        1.0,
        Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
            * Mat4::from_scale(Vec3::new(12.0, 1.0, 12.0)),
        [0.82, 0.80, 0.75, 1.0],
        0.85,
        0.0,
    );
    u_floor.cast_shadows = false;
    let foliage_blade_a = HardwareDrawItem3D::new_cube(
        1.0,
        Mat4::from_translation(Vec3::new(-0.35, 1.6, 0.0))
            * Mat4::from_rotation_z(0.28)
            * Mat4::from_scale(Vec3::new(1.1, 0.08, 0.45)),
        [0.14, 0.48, 0.16, 1.0],
        0.65,
        0.0,
    );
    let foliage_blade_b = HardwareDrawItem3D::new_cube(
        1.0,
        Mat4::from_translation(Vec3::new(0.35, 1.65, 0.15))
            * Mat4::from_rotation_z(-0.24)
            * Mat4::from_scale(Vec3::new(1.1, 0.08, 0.45)),
        [0.18, 0.56, 0.20, 1.0],
        0.65,
        0.0,
    );
    let u_sun = ClusteredLight3D::directional([0.2, -1.0, -0.15], [1.0, 0.98, 0.92], 4.8, true);

    for (backend, tag) in [
        (RayBackendKind::ComputeCwbvh8, "cwbvh8"),
        (RayBackendKind::WgpuRayQuery, "rayquery"),
    ] {
        let mut inp = UnifiedRenderFrameInput::new(width, height, u_cam);
        inp.draw_items = vec![
            u_floor.clone(),
            foliage_blade_a.clone(),
            foliage_blade_b.clone(),
        ];
        inp.draw_extras_fill_len(3);
        inp.lights = vec![u_sun];
        inp.config = dark_capture_ray_config(backend, 0.0, 0);
        let out_u = device
            .render_scene_unified_hdr(&inp)
            .map_err(|e| format!("M1c unified foliage ({tag}) failed: {e}"))?;
        if let Some(dir) = m1_dir {
            save_unified_outputs(dir, &format!("m1c_unified_foliage_{tag}"), &out_u)?;
        }
    }

    if let Some(dir) = m1_dir {
        save_hdr_pixels_png_and_rgbe(
            dir,
            "m1c_omm_transp_cwbvh8",
            omm_w,
            omm_h,
            &out_transp_c.linear_hdr_rgba32f,
        )?;
        save_hdr_pixels_png_and_rgbe(
            dir,
            "m1c_omm_opaque_cwbvh8",
            omm_w,
            omm_h,
            &out_opaque_c.linear_hdr_rgba32f,
        )?;
        save_hdr_pixels_png_and_rgbe(
            dir,
            "m1c_omm_leaf_cwbvh8",
            omm_w,
            omm_h,
            &out_leaf_c.linear_hdr_rgba32f,
        )?;
        save_hdr_pixels_png_and_rgbe(
            dir,
            "m1c_omm_leaf_rayquery",
            omm_w,
            omm_h,
            &out_leaf_r.linear_hdr_rgba32f,
        )?;
    }

    let center_idx = ((omm_h / 2) * omm_w + (omm_w / 2)) as usize;
    let luma4 = |px: [f32; 4]| {
        0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2])
    };
    let transp_c = luma4(out_transp_c.linear_hdr_rgba32f[center_idx]);
    let opaque_c = luma4(out_opaque_c.linear_hdr_rgba32f[center_idx]);
    let transp_r = luma4(out_transp_r.linear_hdr_rgba32f[center_idx]);
    let opaque_r = luma4(out_opaque_r.linear_hdr_rgba32f[center_idx]);
    let _leaf_c = luma4(out_leaf_c.linear_hdr_rgba32f[center_idx]);
    let _leaf_r = luma4(out_leaf_r.linear_hdr_rgba32f[center_idx]);

    let pass_c = if hw {
        transp_c > 0.35 && opaque_c < 0.03
    } else {
        true
    };
    let pass_r = if hw {
        transp_r > 0.35 && opaque_r < 0.03 && (transp_c - transp_r).abs() < 0.05
    } else {
        true
    };

    let rep_c = M1FixtureBackendReport {
        requested_backend: "ComputeCwbvh8".into(),
        active_backend: format!("{:?}", out_opaque_c.telemetry.backend_used),
        lit_luma: transp_c,
        occluded_luma: opaque_c,
        contrast_ratio: transp_c / opaque_c.max(1e-4),
        rt_shadow_pass_ms: out_opaque_c.telemetry.elapsed_ms,
        rt_vram_bytes: out_opaque_c.telemetry.resident_storage_bytes,
        passed: pass_c,
    };
    let rep_r = M1FixtureBackendReport {
        requested_backend: "WgpuRayQuery".into(),
        active_backend: format!("{:?}", out_opaque_r.telemetry.backend_used),
        lit_luma: transp_r,
        occluded_luma: opaque_r,
        contrast_ratio: transp_r / opaque_r.max(1e-4),
        rt_shadow_pass_ms: out_opaque_r.telemetry.elapsed_ms,
        rt_vram_bytes: out_opaque_r.telemetry.resident_storage_bytes,
        passed: pass_r,
    };
    Ok((rep_c, rep_r, metrics.psnr_hdr))
}

// ============================================================================
// M2: 4-Stress Dynamic Scenes (Swinging Door, Light Switch, Fast Pan, Wind Foliage)
// ============================================================================

fn run_m2_stress_suite(
    device: &mut WgpuRenderDevice,
    capture_dir: Option<&Path>,
    width: u32,
    height: u32,
) -> Result<M2StressSuiteReport, String> {
    let m2_dir = capture_dir.map(|d| d.join("m2"));
    if let Some(dir) = &m2_dir {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
    }

    let swinging_door = run_m2a_swinging_door(device, m2_dir.as_deref(), width, height)?;
    let light_switch_toggle = run_m2b_light_switch(device, m2_dir.as_deref(), width, height)?;
    let fast_camera_pan = run_m2c_fast_pan(device, m2_dir.as_deref(), width, height)?;
    let windblown_foliage = run_m2d_windblown_foliage(device, m2_dir.as_deref(), width, height)?;

    let passed = swinging_door.passed
        && light_switch_toggle.passed
        && fast_camera_pan.passed
        && windblown_foliage.passed;

    Ok(M2StressSuiteReport {
        swinging_door,
        light_switch_toggle,
        fast_camera_pan,
        windblown_foliage,
        passed,
    })
}

fn run_m2a_swinging_door(
    device: &mut WgpuRenderDevice,
    m2_dir: Option<&Path>,
    width: u32,
    height: u32,
) -> Result<M2StressCaseReport, String> {
    let aspect = (width as f32) / (height.max(1) as f32);
    let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.8, 6.0), 56.0, aspect);
    cam.look_at(Vec3::new(0.0, 1.0, 0.0), Vec3::Y);

    let mut floor = HardwareDrawItem3D::new_cube(
        1.0,
        Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
            * Mat4::from_scale(Vec3::new(14.0, 1.0, 14.0)),
        [0.75, 0.75, 0.78, 1.0],
        0.8,
        0.0,
    );
    floor.cast_shadows = false;
    let sun = ClusteredLight3D::directional([0.45, -1.0, -0.2], [1.0, 0.96, 0.90], 4.5, true);

    let mut denoiser = ForeplayDenoiser::new(32, 32, ForeplayDenoiserConfig::default());
    denoiser.load_weights(&trained_fprd_preset().weights);
    let mut prev_door_mat = door_pivot_matrix(0.0);
    let mut prev_luma = 0.0_f64;
    let mut peak_delta = 0.0_f64;
    let mut settled_delta = 0.0_f64;
    let mut settle_frames = 0usize;
    let mut total_ms = 0.0_f64;
    let mut non_finite = 0usize;
    let mut last_settled_out: Option<UnifiedRenderFrameOutput> = None;

    const SWING_END: usize = 8;
    const TOTAL_FRAMES: usize = 16;

    for f in 0..TOTAL_FRAMES {
        let angle = if f <= SWING_END {
            (f as f32 / SWING_END as f32) * 1.15
        } else {
            1.15
        };
        let door_mat = door_pivot_matrix(angle);
        let door = HardwareDrawItem3D::new_cube(1.0, door_mat, [0.52, 0.30, 0.16, 1.0], 0.6, 0.0);

        let mut inp = UnifiedRenderFrameInput::new(width, height, cam);
        inp.prev_camera = Some(cam);
        inp.draw_items = vec![floor.clone(), door];
        inp.draw_item_extras = vec![
            UnifiedDrawExtras::default(),
            UnifiedDrawExtras {
                prev_model_matrix: Some(prev_door_mat),
                reactive_mask: if f <= SWING_END { 0.85 } else { 0.0 },
                ..UnifiedDrawExtras::default()
            },
        ];
        inp.lights = vec![sun];
        inp.config =
            dark_capture_ray_config(RayBackendKind::WgpuRayQuery, (f as f32) / 60.0, f as u32);
        inp.config.enable_taa = true;

        let out = device
            .render_scene_unified_hdr(&inp)
            .map_err(|e| format!("M2a frame {f} failed: {e}"))?;
        total_ms += out.total_frame_ms;
        non_finite += count_non_finite(&out.hdr_rgba32f);

        // Step ForeplayDenoiser with moving_caster_active during door motion
        denoiser.config.moving_caster_active = f <= SWING_END;
        let shadow_factor = 0.25 + 0.65 * (angle / 1.15);
        let _d_out = step_synthetic_denoiser(
            device,
            &mut denoiser,
            0.0,
            0.0,
            shadow_factor,
            INSTANCE_FLAG_MOVING_CASTER,
            INSTANCE_FLAG_MOVING_CASTER,
        );

        let luma = mean_hdr_luma(&out.hdr_rgba32f);
        if f > 0 {
            let rel_delta = (luma - prev_luma).abs() / prev_luma.max(1e-3);
            peak_delta = peak_delta.max(rel_delta);
            if f > SWING_END {
                settled_delta = rel_delta;
                if rel_delta > 0.025 {
                    settle_frames = f - SWING_END;
                }
            }
        }
        prev_luma = luma;
        prev_door_mat = door_mat;

        if let Some(dir) = m2_dir {
            if f == 0 || f == SWING_END {
                save_unified_outputs(dir, &format!("m2a_door_swing_{f:02}"), &out)?;
            }
        }
        if f + 1 == TOTAL_FRAMES {
            last_settled_out = Some(out);
        }
    }

    if let (Some(dir), Some(out)) = (m2_dir, &last_settled_out) {
        save_unified_outputs(dir, "m2a_door_settled", out)?;
    }

    let preserved_history_len = denoiser.temporal_memory()[0].diff_rgb_history_len[3];
    let passed = non_finite == 0 && settle_frames <= 4;
    Ok(M2StressCaseReport {
        name: "M2a_SwingingDoor".into(),
        frames_run: TOTAL_FRAMES,
        settle_frames,
        peak_frame_delta: peak_delta,
        settled_frame_delta: settled_delta,
        peak_fast_frames: 0.0,
        preserved_history_len,
        clamped_history_len: preserved_history_len,
        mean_unified_ms: total_ms / (TOTAL_FRAMES as f64),
        non_finite_count: non_finite,
        passed,
    })
}

fn run_m2b_light_switch(
    device: &mut WgpuRenderDevice,
    m2_dir: Option<&Path>,
    width: u32,
    height: u32,
) -> Result<M2StressCaseReport, String> {
    let aspect = (width as f32) / (height.max(1) as f32);
    let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.5, 5.5), 55.0, aspect);
    cam.look_at(Vec3::new(0.0, 0.5, 0.0), Vec3::Y);

    let mut floor = HardwareDrawItem3D::new_cube(
        1.0,
        Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
            * Mat4::from_scale(Vec3::new(12.0, 1.0, 12.0)),
        [0.82, 0.82, 0.82, 1.0],
        0.75,
        0.0,
    );
    floor.cast_shadows = false;
    let table_cube = HardwareDrawItem3D::new_cube(
        1.2,
        Mat4::from_translation(Vec3::new(0.0, 0.6, 0.0)),
        [0.75, 0.25, 0.2, 1.0],
        0.4,
        0.1,
    );

    let mut denoiser = ForeplayDenoiser::new(32, 32, ForeplayDenoiserConfig::default());
    denoiser.load_weights(&trained_fprd_preset().weights);
    const SWITCH_FRAME: usize = 6;
    const TOTAL_FRAMES: usize = 16;

    let mut prev_luma = 0.0_f64;
    let mut peak_delta = 0.0_f64;
    let mut settled_delta = 0.0_f64;
    let mut settle_frames = 0usize;
    let mut peak_fast_frames = 0.0_f32;
    let mut total_ms = 0.0_f64;
    let mut non_finite = 0usize;
    let mut last_out: Option<UnifiedRenderFrameOutput> = None;

    for f in 0..TOTAL_FRAMES {
        let switched_on = f >= SWITCH_FRAME;
        let fill = ClusteredLight3D::point(
            [0.0, 3.2, 1.5],
            [1.0, 0.92, 0.80],
            if switched_on { 18.0 } else { 0.8 },
            16.0,
            true,
        );

        let mut inp = UnifiedRenderFrameInput::new(width, height, cam);
        inp.prev_camera = Some(cam);
        inp.draw_items = vec![floor.clone(), table_cube.clone()];
        inp.draw_extras_fill_len(2);
        inp.lights = vec![fill];
        inp.config =
            dark_capture_ray_config(RayBackendKind::WgpuRayQuery, (f as f32) / 60.0, f as u32);
        inp.config.enable_taa = true;

        let out = device
            .render_scene_unified_hdr(&inp)
            .map_err(|e| format!("M2b frame {f} failed: {e}"))?;
        total_ms += out.total_frame_ms;
        non_finite += count_non_finite(&out.hdr_rgba32f);

        let rad = if switched_on { 8.0 } else { 0.4 };
        let _d_out = step_synthetic_denoiser(device, &mut denoiser, 0.0, 0.0, rad, 0, 0);
        peak_fast_frames =
            peak_fast_frames.max(denoiser.temporal_memory()[0].spec_rgb_fast_frames[3]);

        let luma = mean_hdr_luma(&out.hdr_rgba32f);
        if f > 0 {
            let rel_delta = (luma - prev_luma).abs() / prev_luma.max(1e-3);
            peak_delta = peak_delta.max(rel_delta);
            if f > SWITCH_FRAME {
                settled_delta = rel_delta;
                if rel_delta > 0.05 {
                    settle_frames = f - SWITCH_FRAME;
                }
            }
        }
        prev_luma = luma;

        if let Some(dir) = m2_dir {
            if f + 1 == SWITCH_FRAME {
                save_unified_outputs(dir, "m2b_switch_off", &out)?;
            } else if f == SWITCH_FRAME {
                save_unified_outputs(dir, "m2b_switch_on_f0", &out)?;
            }
        }
        if f + 1 == TOTAL_FRAMES {
            last_out = Some(out);
        }
    }

    if let (Some(dir), Some(out)) = (m2_dir, &last_out) {
        save_unified_outputs(dir, "m2b_switch_settled", out)?;
    }

    let hist = denoiser.temporal_memory()[0].diff_rgb_history_len[3];
    let passed = non_finite == 0 && peak_fast_frames >= 3.0 && settle_frames <= 4;
    Ok(M2StressCaseReport {
        name: "M2b_LightSwitchToggle".into(),
        frames_run: TOTAL_FRAMES,
        settle_frames,
        peak_frame_delta: peak_delta,
        settled_frame_delta: settled_delta,
        peak_fast_frames,
        preserved_history_len: hist,
        clamped_history_len: hist,
        mean_unified_ms: total_ms / (TOTAL_FRAMES as f64),
        non_finite_count: non_finite,
        passed,
    })
}

fn run_m2c_fast_pan(
    device: &mut WgpuRenderDevice,
    m2_dir: Option<&Path>,
    width: u32,
    height: u32,
) -> Result<M2StressCaseReport, String> {
    let aspect = (width as f32) / (height.max(1) as f32);
    let mut floor = HardwareDrawItem3D::new_cube(
        1.0,
        Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
            * Mat4::from_scale(Vec3::new(16.0, 1.0, 16.0)),
        [0.65, 0.68, 0.72, 1.0],
        0.75,
        0.0,
    );
    floor.cast_shadows = false;
    let pillar_a = HardwareDrawItem3D::new_cube(
        1.0,
        Mat4::from_translation(Vec3::new(-2.0, 1.2, 0.0))
            * Mat4::from_scale(Vec3::new(0.9, 2.4, 0.9)),
        [0.85, 0.45, 0.2, 1.0],
        0.4,
        0.0,
    );
    let pillar_b = HardwareDrawItem3D::new_cube(
        1.0,
        Mat4::from_translation(Vec3::new(2.2, 1.4, -1.2))
            * Mat4::from_scale(Vec3::new(1.0, 2.8, 1.0)),
        [0.2, 0.55, 0.85, 1.0],
        0.35,
        0.2,
    );
    let sun = ClusteredLight3D::directional([-0.35, -1.0, -0.4], [1.0, 0.97, 0.92], 4.2, true);

    let pan_cam = |yaw_deg: f32| {
        let r = 6.2_f32;
        let rad = yaw_deg.to_radians();
        let eye = Vec3::new(rad.sin() * r, 2.6, rad.cos() * r);
        let mut c = PerspectiveCamera3D::new(eye, 58.0, aspect);
        c.look_at(Vec3::new(0.0, 0.8, 0.0), Vec3::Y);
        c
    };

    const PAN_END: usize = 8;
    const TOTAL_FRAMES: usize = 16;

    let mut prev_cam = pan_cam(0.0);
    let mut prev_luma = 0.0_f64;
    let mut peak_delta = 0.0_f64;
    let mut settled_delta = 0.0_f64;
    let mut settle_frames = 0usize;
    let mut total_ms = 0.0_f64;
    let mut non_finite = 0usize;
    let mut denoiser = ForeplayDenoiser::new(32, 32, ForeplayDenoiserConfig::default());
    denoiser.load_weights(&trained_fprd_preset().weights);
    let mut last_out: Option<UnifiedRenderFrameOutput> = None;

    for f in 0..TOTAL_FRAMES {
        let yaw = if f <= PAN_END {
            (f as f32) * 5.0
        } else {
            (PAN_END as f32) * 5.0
        };
        let cam = pan_cam(yaw);

        let mut inp = UnifiedRenderFrameInput::new(width, height, cam);
        inp.prev_camera = Some(prev_cam);
        inp.draw_items = vec![floor.clone(), pillar_a.clone(), pillar_b.clone()];
        inp.draw_extras_fill_len(3);
        inp.lights = vec![sun];
        inp.config =
            dark_capture_ray_config(RayBackendKind::WgpuRayQuery, (f as f32) / 60.0, f as u32);
        inp.config.enable_taa = true;

        let out = device
            .render_scene_unified_hdr(&inp)
            .map_err(|e| format!("M2c frame {f} failed: {e}"))?;
        total_ms += out.total_frame_ms;
        non_finite += count_non_finite(&out.hdr_rgba32f);

        let motion_x = if f <= PAN_END { 4.5 } else { 0.0 };
        let _d_out = step_synthetic_denoiser(device, &mut denoiser, motion_x, 0.0, 1.0, 0, 0);

        let luma = mean_hdr_luma(&out.hdr_rgba32f);
        if f > 0 {
            let rel_delta = (luma - prev_luma).abs() / prev_luma.max(1e-3);
            peak_delta = peak_delta.max(rel_delta);
            if f > PAN_END {
                settled_delta = rel_delta;
                if rel_delta > 0.02 {
                    settle_frames = f - PAN_END;
                }
            }
        }
        prev_luma = luma;
        prev_cam = cam;

        if let Some(dir) = m2_dir {
            if f == PAN_END / 2 {
                save_unified_outputs(dir, "m2c_pan_mid", &out)?;
            }
        }
        if f + 1 == TOTAL_FRAMES {
            last_out = Some(out);
        }
    }

    if let (Some(dir), Some(out)) = (m2_dir, &last_out) {
        save_unified_outputs(dir, "m2c_pan_settled", out)?;
    }

    let hist = denoiser.temporal_memory()[0].diff_rgb_history_len[3];
    let passed = non_finite == 0 && settle_frames <= 3;
    Ok(M2StressCaseReport {
        name: "M2c_FastCameraPan".into(),
        frames_run: TOTAL_FRAMES,
        settle_frames,
        peak_frame_delta: peak_delta,
        settled_frame_delta: settled_delta,
        peak_fast_frames: 0.0,
        preserved_history_len: hist,
        clamped_history_len: hist,
        mean_unified_ms: total_ms / (TOTAL_FRAMES as f64),
        non_finite_count: non_finite,
        passed,
    })
}

fn run_m2d_windblown_foliage(
    device: &mut WgpuRenderDevice,
    m2_dir: Option<&Path>,
    width: u32,
    height: u32,
) -> Result<M2StressCaseReport, String> {
    let aspect = (width as f32) / (height.max(1) as f32);
    let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.6, 5.6), 55.0, aspect);
    cam.look_at(Vec3::new(0.0, 0.8, 0.0), Vec3::Y);

    let mut floor = HardwareDrawItem3D::new_cube(
        1.0,
        Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
            * Mat4::from_scale(Vec3::new(14.0, 1.0, 14.0)),
        [0.45, 0.52, 0.35, 1.0],
        0.85,
        0.0,
    );
    floor.cast_shadows = false;
    let sun = ClusteredLight3D::directional([-0.3, -1.0, -0.25], [1.0, 0.96, 0.88], 4.6, true);

    let mut denoiser = ForeplayDenoiser::new(32, 32, ForeplayDenoiserConfig::default());
    denoiser.load_weights(&trained_fprd_preset().weights);
    const TOTAL_FRAMES: usize = 12;

    let mut prev_leaf_mats = [Mat4::IDENTITY; 3];
    let mut prev_luma = 0.0_f64;
    let mut peak_delta = 0.0_f64;
    let mut settled_delta = 0.0_f64;
    let mut total_ms = 0.0_f64;
    let mut non_finite = 0usize;
    let mut last_out: Option<UnifiedRenderFrameOutput> = None;

    for f in 0..TOTAL_FRAMES {
        let t = (f as f32) * 0.28;
        let mut draw_items = vec![floor.clone()];
        let mut extras = vec![UnifiedDrawExtras::default()];

        for k in 0..3 {
            let phase = t + (k as f32) * 0.9;
            let lean = phase.sin() * 0.14;
            let x_off = (k as f32 - 1.0) * 1.3;
            let mat = Mat4::from_translation(Vec3::new(x_off, 1.5, 0.0))
                * Mat4::from_rotation_z(lean)
                * Mat4::from_scale(Vec3::new(1.1, 0.12, 0.8));
            draw_items.push(HardwareDrawItem3D::new_cube(
                1.0,
                mat,
                [0.18, 0.55, 0.22, 1.0],
                0.65,
                0.0,
            ));
            extras.push(UnifiedDrawExtras {
                prev_model_matrix: if f == 0 {
                    None
                } else {
                    Some(prev_leaf_mats[k])
                },
                ..UnifiedDrawExtras::default()
            });
            prev_leaf_mats[k] = mat;
        }

        let mut inp = UnifiedRenderFrameInput::new(width, height, cam);
        inp.prev_camera = Some(cam);
        inp.draw_items = draw_items;
        inp.draw_item_extras = extras;
        inp.lights = vec![sun];
        inp.config =
            dark_capture_ray_config(RayBackendKind::WgpuRayQuery, (f as f32) / 60.0, f as u32);
        inp.config.enable_taa = true;

        let out = device
            .render_scene_unified_hdr(&inp)
            .map_err(|e| format!("M2d frame {f} failed: {e}"))?;
        total_ms += out.total_frame_ms;
        non_finite += count_non_finite(&out.hdr_rgba32f);

        // Activate moving_caster after warmup: left half rigid (clamped), right half INSTANCE_FLAG_LEANS (preserved!)
        denoiser.config.moving_caster_active = f >= 6;
        let _d_out = step_synthetic_denoiser(
            device,
            &mut denoiser,
            0.08,
            -0.06,
            1.0,
            0,
            INSTANCE_FLAG_LEANS,
        );

        let luma = mean_hdr_luma(&out.hdr_rgba32f);
        if f > 0 {
            let rel_delta = (luma - prev_luma).abs() / prev_luma.max(1e-3);
            peak_delta = peak_delta.max(rel_delta);
            settled_delta = rel_delta;
        }
        prev_luma = luma;

        if let Some(dir) = m2_dir {
            if f == 0 {
                save_unified_outputs(dir, "m2d_foliage_wind_00", &out)?;
            }
        }
        if f + 1 == TOTAL_FRAMES {
            last_out = Some(out);
        }
    }

    if let (Some(dir), Some(out)) = (m2_dir, &last_out) {
        save_unified_outputs(dir, "m2d_foliage_wind_settled", out)?;
    }

    let clamped_hist = denoiser.temporal_memory()[0].diff_rgb_history_len[3];
    let leans_hist = denoiser.temporal_memory()[16 + 1].diff_rgb_history_len[3];
    let passed = non_finite == 0 && clamped_hist <= 3.1 && leans_hist > clamped_hist + 2.0;

    Ok(M2StressCaseReport {
        name: "M2d_WindblownFoliageLeans".into(),
        frames_run: TOTAL_FRAMES,
        settle_frames: 0,
        peak_frame_delta: peak_delta,
        settled_frame_delta: settled_delta,
        peak_fast_frames: 0.0,
        preserved_history_len: leans_hist,
        clamped_history_len: clamped_hist,
        mean_unified_ms: total_ms / (TOTAL_FRAMES as f64),
        non_finite_count: non_finite,
        passed,
    })
}

// ============================================================================
// M3: Fernbank Interior-to-Exterior Route + Streaming Boundary
// ============================================================================

fn run_m3_fernbank_route(
    device: &mut WgpuRenderDevice,
    capture_dir: Option<&Path>,
    width: u32,
    height: u32,
    real_video: bool,
) -> Result<M3RouteReport, String> {
    run_m3_fernbank_route_with_options(device, capture_dir, width, height, real_video, false, None)
}

fn run_m3_fernbank_route_with_options(
    device: &mut WgpuRenderDevice,
    capture_dir: Option<&Path>,
    width: u32,
    height: u32,
    real_video: bool,
    dream_stack: bool,
    sun_hour: Option<f32>,
) -> Result<M3RouteReport, String> {
    let m3_dir = capture_dir.map(|d| d.join("m3"));
    if let Some(dir) = &m3_dir {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
    }

    let world = IslandWorld::new(super::types::ISLAND_SEED);
    let aspect = (width as f32) / (height.max(1) as f32);
    let flora = flora_cache();
    let matsynth = matsynth_bundle();
    let fprd = trained_fprd_preset();
    let splat_pipeline = device.device().map(CausalGaussianSplatPipeline::new);

    // Track persistent `GpuSceneContract` across the interior-to-exterior streaming boundary
    let mut streaming_contract = GpuSceneContract::new();
    let sun_id = streaming_contract.alloc_light_id();
    let interior_light_id = streaming_contract.alloc_light_id();
    let bunker_mesh_id = streaming_contract.alloc_mesh_id();
    let coast_mesh_id = streaming_contract.alloc_mesh_id();
    let flora_leaf_mesh_id = streaming_contract.alloc_mesh_id();
    let default_mat_id = streaming_contract.alloc_material_id();
    let flora_mat_id = streaming_contract.alloc_material_id();

    streaming_contract.upsert_material(
        default_mat_id,
        GpuMaterialDesc::pbr([0.5, 0.5, 0.5], 0.6, 0.0),
    );
    streaming_contract.upsert_material(
        flora_mat_id,
        GpuMaterialDesc::pbr([0.18, 0.48, 0.14], 0.52, 0.0),
    );
    streaming_contract.upsert_mesh(ContractMeshAsset::from_triangles(
        bunker_mesh_id,
        make_quad_tris(8.0, 4.0, [0.0, 1.0, 0.0]),
        None,
    ));
    streaming_contract.upsert_mesh(ContractMeshAsset::from_triangles(
        coast_mesh_id,
        make_quad_tris(12.0, 0.0, [0.0, 1.0, 0.0]),
        None,
    ));
    let oak_omm_render: Vec<SoftwareOmm64> = flora
        .oak
        .leaf_omm
        .omm2
        .iter()
        .map(|m| SoftwareOmm64::from_u64(m.to_u64()))
        .collect();
    streaming_contract.upsert_mesh(ContractMeshAsset::from_triangles(
        flora_leaf_mesh_id,
        make_quad_tris(1.4, 2.2, [0.0, 1.0, 0.0]),
        Some(oak_omm_render),
    ));
    let bunker_inst_id = streaming_contract.alloc_instance_id();
    streaming_contract.upsert_instance(
        bunker_inst_id,
        bunker_mesh_id,
        default_mat_id,
        Mat4::from_translation(DARK_OPS_CORE_POS),
        0,
    );
    let flora_inst_id = streaming_contract.alloc_instance_id();
    streaming_contract.upsert_instance(
        flora_inst_id,
        flora_leaf_mesh_id,
        flora_mat_id,
        Mat4::from_translation(BUNKER_DOOR_POS + Vec3::new(-4.0, 0.0, -10.0)),
        GPU_INSTANCE_CUTOUT_OMM | INSTANCE_FLAG_LEANS,
    );
    streaming_contract.upsert_light(ContractLightEntry {
        id: interior_light_id,
        light: RaysHouseLight {
            pos_radius: [
                DARK_OPS_CORE_POS.x,
                DARK_OPS_CORE_POS.y + 3.0,
                DARK_OPS_CORE_POS.z,
                0.25,
            ],
            color_power: [0.3, 0.9, 1.0, 16.0],
            dir_kind: [0.0, -1.0, 0.0, 0.0],
        },
        tri_vertices: None,
        source_instance: None,
    });
    streaming_contract.upsert_light(ContractLightEntry {
        id: sun_id,
        light: RaysHouseLight {
            pos_radius: [0.0, 100.0, 0.0, 0.02],
            color_power: [4.5, 4.2, 3.8, 12.0],
            dir_kind: [-0.45, -0.78, -0.42, 1.0],
        },
        tri_vertices: None,
        source_instance: None,
    });
    let v_start = streaming_contract.versions().structure_version.0;
    let sun_slot_before = streaming_contract
        .light_remap()
        .current_slot(sun_id)
        .ok_or("missing sun slot before streaming")?;

    struct StationSpec {
        name: &'static str,
        zone_label: &'static str,
        eye: Vec3,
        target: Vec3,
        weather: WeatherPreset,
        inside_bunker: bool,
        cross_streaming_boundary: bool,
    }

    let stations = [
        StationSpec {
            name: "dark_ops_interior",
            zone_label: "Tactical Command Core",
            eye: DARK_OPS_CORE_POS + Vec3::new(-6.0, 2.0, -6.0),
            target: DARK_OPS_CORE_POS + Vec3::new(3.0, 1.6, 3.0),
            weather: WeatherPreset::CoastalSun,
            inside_bunker: true,
            cross_streaming_boundary: false,
        },
        StationSpec {
            name: "cave_bunker_threshold",
            zone_label: "Tartarus SDF Cave / Bunker Threshold",
            eye: BUNKER_DOOR_POS + Vec3::new(-3.5, 1.8, 4.5),
            target: BUNKER_DOOR_POS + Vec3::new(4.0, 2.4, -14.0),
            weather: WeatherPreset::CoastalSun,
            inside_bunker: true,
            cross_streaming_boundary: false,
        },
        StationSpec {
            name: "sunlit_exterior_foliage",
            zone_label: "Sunlit Coastal Foliage & Basalt Cliff",
            eye: BUNKER_DOOR_POS + Vec3::new(14.0, 4.5, -24.0),
            target: BUNKER_DOOR_POS + Vec3::new(-8.0, 3.0, -6.0),
            weather: WeatherPreset::CoastalSun,
            inside_bunker: false,
            cross_streaming_boundary: false,
        },
        StationSpec {
            name: "plunge_pool_caustics",
            zone_label: "Waterfall Plunge Pool & Caustics",
            eye: PLUNGE_POOL_POS + Vec3::new(16.0, 9.5, -28.0),
            target: PLUNGE_POOL_POS + Vec3::new(0.0, 0.5, 4.0),
            weather: WeatherPreset::CoastalSun,
            inside_bunker: false,
            cross_streaming_boundary: false,
        },
        StationSpec {
            name: "streaming_boundary_cove",
            zone_label: "SW Surf Cove Streaming Boundary",
            eye: SURF_COVE_POS + Vec3::new(-22.0, 8.5, -26.0),
            target: SURF_COVE_POS + Vec3::new(8.0, 1.5, 8.0),
            weather: WeatherPreset::CoastalSun,
            inside_bunker: false,
            cross_streaming_boundary: true,
        },
        StationSpec {
            name: "harbor_golden_hour",
            zone_label: "SE Timber Harbor Village (Golden Hour)",
            eye: HARBOR_VILLAGE_POS + Vec3::new(36.0, 14.0, -44.0),
            target: HARBOR_VILLAGE_POS + Vec3::new(-6.0, 2.5, 6.0),
            weather: WeatherPreset::GoldenHour,
            inside_bunker: false,
            cross_streaming_boundary: false,
        },
    ];

    let mut reports = Vec::with_capacity(stations.len());
    let mut prev_cam: Option<PerspectiveCamera3D> = None;
    let mut light_remap_preserved_sun = true;
    let mut structure_version_transitions = 0u64;

    for (idx, st) in stations.iter().enumerate() {
        let mut cam = PerspectiveCamera3D::new(st.eye, 56.0, aspect);
        cam.near = 0.2;
        cam.far = 650.0;
        cam.look_at(st.target, Vec3::Y);

        let mut streaming_remapped = false;
        if st.cross_streaming_boundary {
            streaming_contract.remove_instance(bunker_inst_id);
            streaming_contract.remove_light(interior_light_id);
            let coast_inst = streaming_contract.alloc_instance_id();
            streaming_contract.upsert_instance(
                coast_inst,
                coast_mesh_id,
                default_mat_id,
                Mat4::from_translation(SURF_COVE_POS),
                0,
            );
            let v_after = streaming_contract.versions().structure_version.0;
            structure_version_transitions = v_after.saturating_sub(v_start);
            let sun_slot_after = streaming_contract.light_remap().translate(sun_slot_before);
            streaming_remapped = sun_slot_after.is_some() && structure_version_transitions > 0;
            light_remap_preserved_sun &= streaming_remapped;
        }

        let mut scene = build_station_scene(
            device,
            splat_pipeline.as_ref(),
            &world,
            flora,
            matsynth,
            &cam,
            st.target,
            st.weather,
            st.inside_bunker,
            idx,
            (idx as f32) * 0.5,
        );
        let cm_scene = build_station_causal_matsynth_scene(
            &world,
            matsynth,
            Vec2::new(
                (cam.position.x + st.target.x) * 0.5,
                (cam.position.z + st.target.z) * 0.5,
            ),
            st.inside_bunker,
            idx,
        );
        let causal_matsynth_tiles = cm_scene.tiles.len();
        let combustion_lights =
            extract_combustion_lights(&cm_scene.tiles, &cm_scene.cells, &cm_scene.cards);
        let causal_combustion_lights = combustion_lights.len() as u32;
        for cl in combustion_lights.iter().take(4) {
            let max_c = cl.color_power[0]
                .max(cl.color_power[1])
                .max(cl.color_power[2])
                .max(1e-3);
            scene.lights.push(ClusteredLight3D::point(
                [cl.pos_radius[0], cl.pos_radius[1] + 0.45, cl.pos_radius[2]],
                [
                    cl.color_power[0] / max_c,
                    cl.color_power[1] / max_c,
                    cl.color_power[2] / max_c,
                ],
                (cl.color_power[3] * 0.45).clamp(1.2, 8.5),
                12.0,
                false,
            ));
        }

        let matsynth_decals = scene.decals.len();
        let flora_trees = scene.flora_trees;
        let flora_leaf_quads = scene.flora_leaf_quads;
        let causal_splats_advected = scene.causal_splats_advected;
        let neptune_water_vertices = scene.neptune_water_vertices;

        let mut inp = UnifiedRenderFrameInput::new(width, height, cam);
        inp.prev_camera = prev_cam;
        inp.draw_items = scene.draw_items;
        inp.draw_item_extras = scene.draw_extras;
        inp.multimeshes = scene.multimeshes;
        inp.lights = scene.lights;
        inp.decals = scene.decals;
        inp.decal_atlas = scene.decal_atlas;
        inp.config = route_ray_pipeline_config(
            RayBackendKind::WgpuRayQuery,
            (idx as f32) * 0.5,
            idx as u32,
            st.inside_bunker,
            st.weather,
        );
        if dream_stack {
            inp.config.rays.enable_haar_nrc = true;
        }
        let solar_state = sun_hour.map(|h| {
            apply_sun_hour_to_lights_and_config(
                h,
                st.inside_bunker,
                &mut inp.lights,
                &mut inp.config,
            )
        });

        let init_temp_c = cm_scene
            .cells
            .first()
            .map_or(0.0, |c| c.unpack_all().temperature_c);
        let real_video_cut_reset = {
            let ray_pipe = device.unified_renderer_mut().ray_pipeline_mut();
            ray_pipe.set_denoiser_weights(&fprd.weights);
            ray_pipe.set_causal_matsynth_scene(cm_scene.clone());
            ray_pipe.set_relightable_causal_splats(scene.relightable_splats);
            if real_video {
                apply_real_video_post_config(ray_pipe, true);
                let cut = prev_cam
                    .as_ref()
                    .is_some_and(|prev| is_camera_cut(prev, &cam));
                if cut {
                    ray_pipe.reset_temporal_history();
                }
                cut
            } else {
                false
            }
        };

        let out = device
            .render_scene_unified_hdr(&inp)
            .map_err(|e| format!("M3 station {} ({}) failed: {e}", idx, st.name))?;

        let (real_video_post_active, real_video_output_dims, real_video_rgba8) = if real_video {
            let wdev_opt = device.device().cloned();
            let wq_opt = device.queue().cloned();
            let (tex_dims, rgba_res) = match (
                wdev_opt,
                wq_opt,
                device.unified_renderer_mut().ray_pipeline(),
            ) {
                (Some(wdev), Some(wq), Some(rp))
                    if rp.real_video_post_config().enabled =>
                {
                    if let Some(tex) = rp.real_video_output_texture() {
                        let dims = [tex.width(), tex.height()];
                        let bytes = if m3_dir.is_some() {
                            Some(readback_rgba8_texture(&wdev, &wq, tex))
                        } else {
                            None
                        };
                        (Some(dims), bytes)
                    } else {
                        (None, None)
                    }
                }
                _ => (None, None),
            };
            let rgba = match rgba_res {
                Some(Ok(bytes)) => Some(bytes),
                Some(Err(err)) => {
                    return Err(format!(
                        "M3 station {} ({}) real-video readback failed: {err}",
                        idx, st.name
                    ));
                }
                None => None,
            };
            (tex_dims.is_some(), tex_dims, rgba)
        } else {
            (false, None, None)
        };

        let causal_combustion_lights = causal_combustion_lights.max(
            device
                .unified_renderer_mut()
                .ray_pipeline_mut()
                .last_combustion_light_count(),
        );
        let causal_radiative_drying_delta =
            if let (Some(wdev), Some(wq)) = (device.device().cloned(), device.queue().cloned()) {
                device
                    .unified_renderer_mut()
                    .ray_pipeline_mut()
                    .readback_causal_state(&wdev, &wq)
                    .ok()
                    .and_then(|(cells_after, _)| {
                        cells_after
                            .first()
                            .map(|c| (c.unpack_all().temperature_c - init_temp_c).abs())
                    })
                    .unwrap_or(0.0)
            } else {
                0.0
            };

        let metrics = summarize_hdr(&out.hdr_rgba32f);
        if dream_stack {
            let (mean_luminance, non_finite_pixels) = hdr_telemetry_metrics(&out.hdr_rgba32f);
            let telemetry = DreamStackTelemetry {
                dream_stack_enabled: true,
                real_video_enabled: real_video,
                haar_nrc_enabled: inp.config.rays.enable_haar_nrc,
                sun_hour: solar_state.map(|s| s.sun_hour),
                sun_elevation_deg: solar_state.map(|s| s.elevation_deg),
                sun_azimuth_deg: solar_state.map(|s| s.azimuth_deg),
                frame_index: idx as u32,
                total_frame_ms: out.total_frame_ms,
                rt_shadow_pass_ms: out.rt_shadow_pass_ms,
                rt_gi_pass_ms: out.rt_gi_pass_ms,
                denoiser_ms: out.denoiser_ms,
                rt_vram_bytes: out.rt_vram_bytes,
                rt_vram_mib: out.rt_vram_bytes as f64 / (1024.0 * 1024.0),
                real_video_post_active,
                mean_luminance,
                non_finite_pixels,
            };
            if let Ok(json) = serde_json::to_string(&telemetry) {
                println!("[DreamStackJSON] {json}");
            }
        }
        if let Some(dir) = &m3_dir {
            save_unified_outputs(dir, &format!("station_{idx:02}_{}", st.name), &out)?;
            if let (Some([rv_w, rv_h]), Some(rv_bytes)) =
                (real_video_output_dims, real_video_rgba8)
            {
                let rv_path = dir.join(format!("station_{idx:02}_{}_real_video.png", st.name));
                let img = image::RgbaImage::from_raw(rv_w, rv_h, rv_bytes).ok_or_else(|| {
                    format!("failed to build RgbaImage for station_{idx:02}_{}_real_video", st.name)
                })?;
                img.save(&rv_path)
                    .map_err(|e| format!("failed to save {}: {e}", rv_path.display()))?;
            }
        }

        reports.push(M3StationReport {
            index: idx,
            name: st.name.into(),
            zone_label: st.zone_label.into(),
            camera_eye: st.eye.to_array(),
            camera_target: st.target.to_array(),
            draw_items: inp.draw_items.len(),
            triangles: out.telemetry.triangles,
            active_lights: out.active_lights,
            flora_trees,
            flora_leaf_quads,
            matsynth_decals,
            causal_matsynth_tiles,
            causal_combustion_lights,
            causal_radiative_drying_delta,
            causal_splats_advected,
            neptune_water_vertices,
            rt_backend_used: out
                .rt_backend_used
                .map_or_else(|| "None".into(), |b| format!("{b:?}")),
            rt_shadow_pass_ms: out.rt_shadow_pass_ms,
            rt_gi_pass_ms: out.rt_gi_pass_ms,
            denoiser_ms: out.denoiser_ms,
            total_frame_ms: out.total_frame_ms,
            rt_vram_bytes: out.rt_vram_bytes,
            hdr_metrics: metrics,
            streaming_light_remapped: streaming_remapped,
            real_video_enabled: real_video,
            real_video_post_active,
            real_video_cut_reset,
            real_video_output_dims,
        });
        prev_cam = Some(cam);
    }

    let hw = device.is_hardware_accelerated();
    let all_finite = reports.iter().all(|r| r.hdr_metrics.non_finite_count == 0);
    let all_lit = if hw {
        reports.iter().all(|r| r.hdr_metrics.mean_luma > 0.005)
    } else {
        true
    };
    let rt_active = if hw {
        reports
            .iter()
            .all(|r| r.rt_backend_used != "None" && r.rt_vram_bytes > 0)
    } else {
        true
    };

    Ok(M3RouteReport {
        stations: reports,
        structure_version_transitions,
        light_remap_preserved_sun,
        passed: all_finite && all_lit && rt_active && light_remap_preserved_sun,
    })
}

// ============================================================================
// Matsynth PBR Atlas, Botanical Flora Cache, Neptune Water & Causal Splat Builders
// ============================================================================

struct MatsynthLayer {
    material: MatsynthMaterial,
    normals: Vec<[f32; 3]>,
    ao: Vec<f32>,
}

impl MatsynthLayer {
    fn from_name(name: &str, size: usize, seed: u64) -> Self {
        let material = grow_matsynth(name, size, seed)
            .unwrap_or_else(|| panic!("known matsynth material '{name}'"));
        let normals = material.normals();
        let ao = material.ao().d;
        Self {
            material,
            normals,
            ao,
        }
    }

    fn sample(&self, u: f32, v: f32) -> ([f32; 3], [f32; 3], f32, f32) {
        let n = self.material.n;
        let nf = n as f32;
        let fx = u.rem_euclid(1.0) * nf;
        let fy = v.rem_euclid(1.0) * nf;
        let x0 = (fx.floor() as usize) % n;
        let y0 = (fy.floor() as usize) % n;
        let x1 = (x0 + 1) % n;
        let y1 = (y0 + 1) % n;
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();

        let idx00 = y0 * n + x0;
        let idx10 = y0 * n + x1;
        let idx01 = y1 * n + x0;
        let idx11 = y1 * n + x1;

        let bilerp = |a: f32, b: f32, c: f32, d: f32| -> f32 {
            let top = a + (b - a) * tx;
            let bot = c + (d - c) * tx;
            top + (bot - top) * ty
        };

        let a00 = self.material.albedo[idx00];
        let a10 = self.material.albedo[idx10];
        let a01 = self.material.albedo[idx01];
        let a11 = self.material.albedo[idx11];
        let albedo = [
            bilerp(a00[0], a10[0], a01[0], a11[0]),
            bilerp(a00[1], a10[1], a01[1], a11[1]),
            bilerp(a00[2], a10[2], a01[2], a11[2]),
        ];

        let n00 = self.normals[idx00];
        let n10 = self.normals[idx10];
        let n01 = self.normals[idx01];
        let n11 = self.normals[idx11];
        let norm = Vec3::new(
            bilerp(n00[0], n10[0], n01[0], n11[0]),
            bilerp(n00[1], n10[1], n01[1], n11[1]),
            bilerp(n00[2], n10[2], n01[2], n11[2]),
        )
        .normalize_or_zero();

        let r = bilerp(
            self.material.rough.d[idx00],
            self.material.rough.d[idx10],
            self.material.rough.d[idx01],
            self.material.rough.d[idx11],
        )
        .clamp(0.05, 1.0);
        let ao = bilerp(
            self.ao[idx00],
            self.ao[idx10],
            self.ao[idx01],
            self.ao[idx11],
        )
        .clamp(0.2, 1.0);

        (albedo, norm.to_array(), r, ao)
    }

    fn cavity_at(&self, u: f32, v: f32) -> f32 {
        let n = self.material.n;
        let nf = n as f32;
        let x = ((u.rem_euclid(1.0) * nf).floor() as usize) % n;
        let y = ((v.rem_euclid(1.0) * nf).floor() as usize) % n;
        let idx = y * n + x;
        let (lo, hi) = self.material.height.range();
        let span = (hi - lo).max(1e-4);
        ((self.material.height.d[idx] - lo) / span).clamp(0.0, 1.0)
    }

    /// Bilinearly sample the real MatSynth height field, normalised to its full range.
    ///
    /// The causal tile stores height in metres with a caller-chosen amplitude.  Sampling
    /// roughness as a stand-in for height makes the relief describe specular response
    /// instead of geometry, so keep this path tied to `Material.height`.
    fn normalized_height_at(&self, u: f32, v: f32) -> f32 {
        let n = self.material.n;
        let nf = n as f32;
        let fx = u.rem_euclid(1.0) * nf;
        let fy = v.rem_euclid(1.0) * nf;
        let x0 = (fx.floor() as usize) % n;
        let y0 = (fy.floor() as usize) % n;
        let x1 = (x0 + 1) % n;
        let y1 = (y0 + 1) % n;
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();
        let d = &self.material.height.d;
        let bilerp = |a: f32, b: f32, c: f32, e: f32| -> f32 {
            let top = a + (b - a) * tx;
            let bot = c + (e - c) * tx;
            top + (bot - top) * ty
        };
        let h = bilerp(
            d[y0 * n + x0],
            d[y0 * n + x1],
            d[y1 * n + x0],
            d[y1 * n + x1],
        );
        let (lo, hi) = self.material.height.range();
        let span = (hi - lo).max(1e-4);
        ((h - lo) / span).clamp(0.0, 1.0)
    }
}

struct MatsynthPbrBundle {
    forest_floor: MatsynthLayer,
    bark: MatsynthLayer,
    rock_face: MatsynthLayer,
    mud_leaves: MatsynthLayer,
    decal_atlas: DecalTextureAtlas,
}

fn matsynth_bundle() -> &'static MatsynthPbrBundle {
    static BUNDLE: OnceLock<MatsynthPbrBundle> = OnceLock::new();
    BUNDLE.get_or_init(|| {
        const TEX_DIM: usize = 128;
        let forest_floor = MatsynthLayer::from_name("forest_floor", TEX_DIM, 0xF32B_A401);
        let bark = MatsynthLayer::from_name("bark", TEX_DIM, 0xB42C_1007);
        let rock_face = MatsynthLayer::from_name("rock_face", TEX_DIM, 0x50C4_FA99);
        let mud_leaves = MatsynthLayer::from_name("mud_leaves", TEX_DIM, 0x1E4F_5521);

        let mut albedo_texels = Vec::with_capacity(TEX_DIM * TEX_DIM * 4);
        for layer in [&forest_floor, &bark, &rock_face, &mud_leaves] {
            for (i, rgb) in layer.material.albedo.iter().enumerate() {
                let ao = layer.ao[i].clamp(0.35, 1.0);
                albedo_texels.push([rgb[0] * ao, rgb[1] * ao, rgb[2] * ao, 1.0]);
            }
        }
        let decal_atlas = DecalTextureAtlas {
            width: TEX_DIM as u32,
            height: TEX_DIM as u32,
            layer_count: 4,
            albedo_texels,
        };

        MatsynthPbrBundle {
            forest_floor,
            bark,
            rock_face,
            mud_leaves,
            decal_atlas,
        }
    })
}

struct FloraSpeciesMesh {
    bark_template: HardwareDrawItem3D,
    leaf_template: HardwareDrawItem3D,
    leaf_quad_count: usize,
    leaf_omm: LeafQuadOmmGpu,
    _canopy_splats: Vec<RelightableFloraSplat48>,
}

struct FloraBotanicalCache {
    oak: FloraSpeciesMesh,
    pine: FloraSpeciesMesh,
    birch: FloraSpeciesMesh,
    hazel: FloraSpeciesMesh,
    fern: FloraSpeciesMesh,
    palm_trunk: HardwareDrawItem3D,
    palm_fronds: HardwareDrawItem3D,
}

fn decode_flora_oct(packed: u32) -> Vec3 {
    let sx = (packed & 0xFFFF) as i16 as f32 / 32767.0;
    let sz = ((packed >> 16) & 0xFFFF) as i16 as f32 / 32767.0;
    let sy = 1.0 - sx.abs() - sz.abs();
    let (x, z) = if sy < 0.0 {
        (
            (1.0 - sz.abs()) * if sx >= 0.0 { 1.0 } else { -1.0 },
            (1.0 - sx.abs()) * if sz >= 0.0 { 1.0 } else { -1.0 },
        )
    } else {
        (sx, sz)
    };
    Vec3::new(x, sy, z).normalize_or_zero()
}

fn build_species_mesh(
    sp: &Species,
    seed: u64,
    species_id: u8,
    max_leaves: usize,
    bark_mat: &MatsynthLayer,
    autumn_mix: f32,
) -> FloraSpeciesMesh {
    let model: TreeModel = grow_flora_tree(sp, seed);
    let leaf_omm = model.bake_leaf_omm(sp);
    let canopy_splats = model.bake_canopy_splats(sp, species_id, 48);

    // Compact bark up to LOD level 1 (>= 1.2 cm limbs, trunk + primary/secondary boughs)
    let bark_idx_end = (model.bark_counts[1] as usize)
        .min(model.bark_index.len())
        .max((model.bark_counts[2] as usize).min(model.bark_index.len()));
    let bark_slice = &model.bark_index[..bark_idx_end];

    let mut remap = vec![u32::MAX; model.bark.len()];
    let mut bark_vertices = Vec::with_capacity(bark_slice.len() / 2);
    let mut bark_indices = Vec::with_capacity(bark_slice.len());

    for &orig_idx in bark_slice {
        let oi = orig_idx as usize;
        if oi >= model.bark.len() {
            continue;
        }
        let mut new_i = remap[oi];
        if new_i == u32::MAX {
            let bv: BarkVertex = model.bark[oi];
            let n = decode_flora_oct(bv.normal);
            let [u, v] = unpack_f16x2(bv.uv);
            let ao = ((bv.wind & 0xFF) as f32 / 255.0).clamp(0.30, 1.0);
            let (tex_rgb, _, _, tex_ao) = bark_mat.sample(u * 1.5, v * 0.45);
            let c = [
                (tex_rgb[0] * 0.55 + sp.bark[0] * 0.45) * ao * (0.7 + 0.3 * tex_ao),
                (tex_rgb[1] * 0.55 + sp.bark[1] * 0.45) * ao * (0.7 + 0.3 * tex_ao),
                (tex_rgb[2] * 0.55 + sp.bark[2] * 0.45) * ao * (0.7 + 0.3 * tex_ao),
                1.0,
            ];
            new_i = bark_vertices.len() as u32;
            remap[oi] = new_i;
            bark_vertices.push(HardwareVertex3D {
                position: bv.pos,
                normal: n.to_array(),
                uv: [u, v],
                color: c,
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
        bark_indices.push(new_i);
    }

    let bark_template = HardwareDrawItem3D {
        vertices: bark_vertices,
        indices: bark_indices,
        model_matrix: Mat4::IDENTITY,
        albedo_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.88,
        metallic: 0.0,
        emission: [0.0; 3],
        skin_palette_index: None,
        cast_shadows: true,
    };

    // Rank-pruned individual botanical leaf blades with area conservation `1 / sqrt(fraction)`
    let total_leaves = model.leaves.len().max(1);
    let kept_leaves = model.leaves.len().min(max_leaves);
    let area_scale = ((total_leaves as f32) / (kept_leaves.max(1) as f32))
        .sqrt()
        .clamp(1.0, 2.95);

    let mut leaf_vertices = Vec::with_capacity(kept_leaves * 4);
    let mut leaf_indices = Vec::with_capacity(kept_leaves * 6);

    for &leaf in model.leaves.iter().take(kept_leaves) {
        let base = Vec3::from_array(leaf.pos);
        let axis = decode_flora_oct(leaf.axis);
        let mut norm = decode_flora_oct(leaf.normal);
        if norm.y < 0.0 {
            norm = -norm;
        }
        let mut side = axis.cross(norm).normalize_or_zero();
        if side.length_squared() < 1e-5 {
            side = axis.any_orthonormal_vector();
        }
        let ao = (((leaf.rank_ao >> 16) & 0xFF) as f32 / 255.0).clamp(0.35, 1.0);
        let tint_t = ((leaf.rank_ao >> 24) & 0xFF) as f32 / 255.0;
        let width_aspect = (((leaf.wind >> 16) & 0xFF) as f32 / 127.0).clamp(0.28, 1.2);
        let curl = (((leaf.wind >> 24) & 0xFF) as f32 / 255.0) * 0.25;

        let len = leaf.size * area_scale;
        let half_w = len * width_aspect * 0.55;

        let p0 = base;
        let p1 = base + axis * (len * 0.45) - side * half_w + norm * (len * curl * 0.25);
        let p2 = base + axis * len - Vec3::Y * (len * curl * 0.4);
        let p3 = base + axis * (len * 0.45) + side * half_w + norm * (len * curl * 0.25);

        // Rich seasonal chlorophyll blend (spring -> summer -> optional golden autumn)
        let s_col = Vec3::from_array(sp.leaf_spring);
        let m_col = Vec3::from_array(sp.leaf_summer);
        let a_col = Vec3::from_array(sp.leaf_autumn);
        let base_c = s_col
            .lerp(m_col, 0.45 + 0.50 * tint_t)
            .lerp(a_col, autumn_mix * tint_t)
            * 0.72;
        let col_tip = (base_c * (0.96 * ao + 0.12)).to_array();
        let col_base = (base_c * (0.72 * ao + 0.06)).to_array();

        let v0 = leaf_vertices.len() as u32;
        leaf_vertices.push(HardwareVertex3D {
            position: p0.to_array(),
            normal: norm.to_array(),
            uv: [0.0, 0.0],
            color: [col_base[0], col_base[1], col_base[2], 1.0],
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        });
        leaf_vertices.push(HardwareVertex3D {
            position: p1.to_array(),
            normal: (norm * 0.85 - side * 0.35).normalize().to_array(),
            uv: [-1.0, 0.45],
            color: [col_tip[0], col_tip[1], col_tip[2], 1.0],
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        });
        leaf_vertices.push(HardwareVertex3D {
            position: p2.to_array(),
            normal: norm.to_array(),
            uv: [0.0, 1.0],
            color: [col_tip[0] * 1.08, col_tip[1] * 1.08, col_tip[2] * 1.08, 1.0],
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        });
        leaf_vertices.push(HardwareVertex3D {
            position: p3.to_array(),
            normal: (norm * 0.85 + side * 0.35).normalize().to_array(),
            uv: [1.0, 0.45],
            color: [col_tip[0], col_tip[1], col_tip[2], 1.0],
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        });
        leaf_indices.extend_from_slice(&[v0, v0 + 1, v0 + 2, v0, v0 + 2, v0 + 3]);
    }

    let leaf_template = HardwareDrawItem3D {
        vertices: leaf_vertices,
        indices: leaf_indices,
        model_matrix: Mat4::IDENTITY,
        albedo_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.48,
        metallic: 0.0,
        emission: [0.0; 3],
        skin_palette_index: None,
        cast_shadows: true,
    };

    FloraSpeciesMesh {
        bark_template,
        leaf_template,
        leaf_quad_count: kept_leaves,
        leaf_omm,
        _canopy_splats: canopy_splats,
    }
}

fn build_dryad_palm_templates(
    bark_mat: &MatsynthLayer,
) -> (HardwareDrawItem3D, HardwareDrawItem3D) {
    let mut t_verts = Vec::new();
    let mut t_idx = Vec::new();
    let mut f_verts = Vec::new();
    let mut f_idx = Vec::new();

    // Curved segmented palm trunk (height ~8.2 m, lean ~1.8 m along +X)
    let rings = 9usize;
    let sides = 6usize;
    let height = 8.2_f32;
    let mut centers = Vec::with_capacity(rings + 1);
    let mut radii = Vec::with_capacity(rings + 1);
    for i in 0..=rings {
        let t = i as f32 / rings as f32;
        let arch = 1.75 * (t * t * 0.85 + t * 0.15);
        centers.push(Vec3::new(arch, height * t, 0.0));
        let root_swell = if t < 0.2 {
            1.0 + 0.55 * (1.0 - t / 0.2).powi(2)
        } else {
            1.0
        };
        let ring_bulge = if i % 2 == 1 && i > 0 && i < rings {
            1.08
        } else {
            0.95
        };
        radii.push((0.26 - 0.12 * t) * root_swell * ring_bulge);
    }

    for (i, (&c, &r)) in centers.iter().zip(radii.iter()).enumerate() {
        let t = i as f32 / rings as f32;
        let tang = if i + 1 < centers.len() {
            (centers[i + 1] - c).normalize_or_zero()
        } else {
            (c - centers[i - 1]).normalize_or_zero()
        };
        let right = tang.cross(Vec3::Z).normalize_or_zero();
        let fwd = right.cross(tang).normalize_or_zero();
        let ring_shade = if i % 2 == 1 { 0.92 } else { 0.76 };
        for s in 0..=sides {
            let a = (s as f32 / sides as f32) * TAU;
            let n = (right * a.cos() + fwd * a.sin()).normalize_or_zero();
            let u = s as f32 / sides as f32;
            let (tex_rgb, _, _, ao) = bark_mat.sample(u, t * 3.0);
            t_verts.push(HardwareVertex3D {
                position: (c + n * r).to_array(),
                normal: n.to_array(),
                uv: [u, t * 3.0],
                color: [
                    (tex_rgb[0] * 0.65 + 0.16) * ring_shade * ao,
                    (tex_rgb[1] * 0.65 + 0.11) * ring_shade * ao,
                    (tex_rgb[2] * 0.65 + 0.07) * ring_shade * ao,
                    1.0,
                ],
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
    }
    let stride = (sides + 1) as u32;
    for i in 0..rings as u32 {
        let r0 = i * stride;
        let r1 = (i + 1) * stride;
        for s in 0..sides as u32 {
            t_idx.extend_from_slice(&[r0 + s, r0 + s + 1, r1 + s + 1, r0 + s, r1 + s + 1, r1 + s]);
        }
    }

    // 14 arched V-folded pinnate fronds
    let crown = *centers.last().unwrap();
    for f in 0..14usize {
        let is_upper = f >= 7;
        let az = (f as f32) * 2.399_963_2;
        let dir = Vec3::new(az.cos(), 0.0, az.sin());
        let perp = Vec3::new(-dir.z, 0.0, dir.x);
        let len = if is_upper { 3.3 } else { 3.8 };
        let lift = if is_upper { 0.72 } else { 0.30 };
        let droop = if is_upper { -0.35 } else { -1.35 };
        let segs = 5usize;
        let mut spine = [Vec3::ZERO; 6];
        let mut hw = [0.0f32; 6];
        let mut vd = [0.0f32; 6];
        for s in 0..=segs {
            let t = s as f32 / segs as f32;
            let y_off = lift * t * (1.0 - 0.55 * t) + droop * t * t;
            let reach = len * (t * 0.92 + 0.08 * t.sqrt());
            spine[s] = crown + Vec3::Y * 0.1 + dir * reach + Vec3::Y * y_off;
            let env = (t * PI).sin().max(0.0).powf(0.65);
            hw[s] = (0.06 + 0.55 * env) * (len / 4.0);
            vd[s] = 0.05 + 0.22 * env;
        }
        for s in 0..segs {
            let t0 = s as f32 / segs as f32;
            let t1 = (s + 1) as f32 / segs as f32;
            let c0 = spine[s];
            let c1 = spine[s + 1];
            let l0 = c0 - perp * hw[s] - Vec3::Y * vd[s];
            let l1 = c1 - perp * hw[s + 1] - Vec3::Y * vd[s + 1];
            let r0 = c0 + perp * hw[s] - Vec3::Y * vd[s];
            let r1 = c1 + perp * hw[s + 1] - Vec3::Y * vd[s + 1];

            let col = if is_upper {
                [0.24 + 0.08 * t1, 0.48 + 0.12 * t1, 0.14, 1.0]
            } else {
                [0.16 + 0.06 * t1, 0.36 + 0.10 * t1, 0.10, 1.0]
            };

            let nl = ((c1 - c0).cross(l0 - c0)).normalize_or_zero();
            let nl = if nl.y < 0.0 { -nl } else { nl };
            let nr = ((r0 - c0).cross(c1 - c0)).normalize_or_zero();
            let nr = if nr.y < 0.0 { -nr } else { nr };

            let base_l = f_verts.len() as u32;
            for (p, uv) in [
                (c0, [0.5, t0]),
                (c1, [0.5, t1]),
                (l1, [0.0, t1]),
                (l0, [0.0, t0]),
            ] {
                f_verts.push(HardwareVertex3D {
                    position: p.to_array(),
                    normal: nl.to_array(),
                    uv,
                    color: col,
                    joints: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
            f_idx.extend_from_slice(&[
                base_l,
                base_l + 1,
                base_l + 2,
                base_l,
                base_l + 2,
                base_l + 3,
            ]);

            let base_r = f_verts.len() as u32;
            for (p, uv) in [
                (c0, [0.5, t0]),
                (r0, [1.0, t0]),
                (r1, [1.0, t1]),
                (c1, [0.5, t1]),
            ] {
                f_verts.push(HardwareVertex3D {
                    position: p.to_array(),
                    normal: nr.to_array(),
                    uv,
                    color: col,
                    joints: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
            f_idx.extend_from_slice(&[
                base_r,
                base_r + 1,
                base_r + 2,
                base_r,
                base_r + 2,
                base_r + 3,
            ]);
        }
    }

    (
        HardwareDrawItem3D {
            vertices: t_verts,
            indices: t_idx,
            model_matrix: Mat4::IDENTITY,
            albedo_color: [1.0; 4],
            roughness: 0.85,
            metallic: 0.0,
            emission: [0.0; 3],
            skin_palette_index: None,
            cast_shadows: true,
        },
        HardwareDrawItem3D {
            vertices: f_verts,
            indices: f_idx,
            model_matrix: Mat4::IDENTITY,
            albedo_color: [1.0; 4],
            roughness: 0.50,
            metallic: 0.0,
            emission: [0.0; 3],
            skin_palette_index: None,
            cast_shadows: true,
        },
    )
}

struct FprdPresetStats {
    weights: ForeplayDenoiserWeights,
    fprd_bytes: Vec<u8>,
    baseline_rmse: f64,
    final_quantized_rmse: f64,
}

fn trained_fprd_preset() -> &'static FprdPresetStats {
    static FPRD: OnceLock<FprdPresetStats> = OnceLock::new();
    FPRD.get_or_init(|| {
        let mut scene = GpuSceneContract::new();
        let floor_m = scene.alloc_mesh_id();
        let wall_m = scene.alloc_mesh_id();
        let box_m = scene.alloc_mesh_id();
        let floor_mat = scene.alloc_material_id();
        let foliage_mat = scene.alloc_material_id();
        let rock_mat = scene.alloc_material_id();

        scene.upsert_material(
            floor_mat,
            GpuMaterialDesc::pbr([0.28, 0.24, 0.18], 0.85, 0.0),
        );
        scene.upsert_material(
            foliage_mat,
            GpuMaterialDesc::pbr([0.16, 0.42, 0.14], 0.55, 0.0),
        );
        scene.upsert_material(
            rock_mat,
            GpuMaterialDesc::pbr([0.36, 0.38, 0.42], 0.35, 0.1),
        );

        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            floor_m,
            make_quad_tris(4.0, 0.0, [0.0, 1.0, 0.0]),
            None,
        ));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            wall_m,
            make_quad_tris(3.0, 1.8, [0.0, 1.0, 0.0]),
            None,
        ));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            box_m,
            make_quad_tris(1.2, 0.9, [0.0, 1.0, 0.0]),
            None,
        ));

        let i_floor = scene.alloc_instance_id();
        let i_wall = scene.alloc_instance_id();
        let i_box = scene.alloc_instance_id();
        scene.upsert_instance(i_floor, floor_m, floor_mat, Mat4::IDENTITY, 0);
        scene.upsert_instance(
            i_wall,
            wall_m,
            foliage_mat,
            Mat4::from_translation(Vec3::new(0.0, 0.0, -2.5)) * Mat4::from_rotation_x(0.45),
            0,
        );
        scene.upsert_instance(
            i_box,
            box_m,
            rock_mat,
            Mat4::from_translation(Vec3::new(0.4, 0.15, -0.4)),
            0,
        );

        let sun_id = scene.alloc_light_id();
        scene.upsert_light(ContractLightEntry {
            id: sun_id,
            light: RaysHouseLight {
                pos_radius: [4.0, 8.0, 4.0, 0.35],
                color_power: [12.0, 11.0, 9.5, 14.0],
                dir_kind: [-0.4, -0.8, -0.4, 0.0],
            },
            tri_vertices: None,
            source_instance: None,
        });

        let cam0 = GpuPathCamera {
            origin: Vec3::new(0.0, 2.2, 3.6),
            target: Vec3::new(0.0, 0.6, -0.6),
            up: Vec3::Y,
            fov_y_radians: 52.0_f32.to_radians(),
            aspect_ratio: 1.0,
            aperture: 0.0,
            focus_dist: 4.0,
        };
        let cam1 = GpuPathCamera {
            origin: Vec3::new(-0.6, 2.0, 3.4),
            target: Vec3::new(0.2, 0.7, -0.6),
            ..cam0
        };
        let crops = vec![
            DenoiserTrainingSample::from_reference_pathtracer(&mut scene, cam0, 24, 24, 16, 101),
            DenoiserTrainingSample::from_reference_pathtracer(&mut scene, cam1, 24, 24, 16, 202),
        ];
        let report = ForeplayDenoiser::train_weights_from_reference(
            &crops,
            &DenoiserTrainingConfig {
                epochs: 25,
                learning_rate: 0.018,
                batch_tiles: 8,
                rel_mse_weight: 0.04,
                seed: 777,
            },
        );
        let fprd_bytes = report.weights.to_bytes();
        let decoded = ForeplayDenoiserWeights::from_bytes(&fprd_bytes)
            .expect(".fprd checksum and roundtrip must verify");
        FprdPresetStats {
            weights: decoded,
            fprd_bytes,
            baseline_rmse: report.baseline_rmse,
            final_quantized_rmse: report.final_quantized_rmse,
        }
    })
}

fn matsynth_layer_to_causal_tile(
    layer: &MatsynthLayer,
    center: Vec3,
    size_m: f32,
    cell_index: u32,
    response_card_id: ResponseCardId,
    cluster_delta_idx: u32,
    height_amp: f32,
) -> MatsynthCausalTile {
    let mut tile = MatsynthCausalTile::new(
        Vec3::ZERO,
        size_m,
        cell_index,
        response_card_id as u16,
        cluster_delta_idx,
    )
    .with_world_center(center);

    let mut heights = [0.0f32; MATSYNTH_TILE_TEXELS];
    let mut albedos = [[0.0f32; 3]; MATSYNTH_TILE_TEXELS];
    let mut roughs = [0.5f32; MATSYNTH_TILE_TEXELS];
    let mut aos = [1.0f32; MATSYNTH_TILE_TEXELS];
    let mut grains = [[1.0f32, 0.0]; MATSYNTH_TILE_TEXELS];

    for y in 0..MATSYNTH_TILE_DIM {
        for x in 0..MATSYNTH_TILE_DIM {
            let u = (x as f32 + 0.5) / (MATSYNTH_TILE_DIM as f32);
            let v = (y as f32 + 0.5) / (MATSYNTH_TILE_DIM as f32);
            let idx = y * MATSYNTH_TILE_DIM + x;
            let (rgb, _norm, sampled_rough, ao) = layer.sample(u, v);
            let h = layer.normalized_height_at(u, v);
            let rough = sampled_rough.clamp(0.05, 0.98);
            let h_dx = layer.normalized_height_at(u + 1.0 / 32.0, v);
            let h_dz = layer.normalized_height_at(u, v + 1.0 / 32.0);
            let gx = (h_dx - h) * 8.0;
            let gz = (h_dz - h) * 8.0;
            let g_len = (gx * gx + gz * gz).sqrt();
            let grain = if g_len > 1e-4 {
                [-gz / g_len, gx / g_len]
            } else {
                [1.0, 0.0]
            };
            heights[idx] = (h - 0.5) * height_amp;
            albedos[idx] = rgb;
            roughs[idx] = rough;
            aos[idx] = ao;
            grains[idx] = grain;
        }
    }
    tile.set_fields(&heights, &albedos, &roughs, &aos, &grains, None);
    tile
}

fn build_station_causal_matsynth_scene(
    world: &IslandWorld,
    matsynth: &MatsynthPbrBundle,
    focus_xz: Vec2,
    inside_bunker: bool,
    station_idx: usize,
) -> CausalMatsynthScene {
    let ground_y = world.terrain_height(focus_xz.x, focus_xz.y);
    let is_plunge_pool = !inside_bunker
        && (focus_xz - Vec2::new(PLUNGE_POOL_POS.x, PLUNGE_POOL_POS.z)).length() < 55.0;
    let bank = |x, z| Vec3::new(x, world.terrain_height(x, z), z);

    let wet_center = if is_plunge_pool {
        // The opaque basalt tile belongs to the bank. Centering it on the
        // water stage assigns its hard-edged footprint to the liquid surface.
        bank(24.0, -16.0)
    } else {
        Vec3::new(focus_xz.x, ground_y, focus_xz.y)
    };
    let tile_wet = matsynth_layer_to_causal_tile(
        &matsynth.rock_face,
        wet_center,
        14.0,
        0,
        ResponseCardId::WetBasalt,
        0,
        0.045,
    );
    let cell_wet = WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
        temperature_c: 19.0,
        moisture: if is_plunge_pool || station_idx == 4 {
            0.94
        } else {
            0.58
        },
        liquid_fraction: if is_plunge_pool || station_idx == 4 {
            0.85
        } else {
            0.18
        },
        water_depth_m: if is_plunge_pool || station_idx == 4 {
            0.018
        } else {
            0.004
        },
        response_palette_id: ResponseCardId::WetBasalt as u16,
        ..Default::default()
    });

    let rut_center = if is_plunge_pool {
        bank(30.0, -41.0)
    } else {
        Vec3::new(focus_xz.x + 1.5, ground_y, focus_xz.y + 3.0)
    };
    let tile_rut = matsynth_layer_to_causal_tile(
        &matsynth.mud_leaves,
        rut_center,
        10.0,
        1,
        ResponseCardId::MuddyLoam,
        1,
        0.035,
    );
    let cell_rut = WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
        temperature_c: 22.0,
        moisture: 0.72,
        compaction: 0.84,
        looseness: 0.14,
        rut_depth_m: 0.14,
        response_palette_id: ResponseCardId::MuddyLoam as u16,
        ..Default::default()
    });
    let f_shear = Mat3::from_cols(
        Vec3::new(1.06, 0.0, 0.0),
        Vec3::new(0.24, 0.76, 0.28),
        Vec3::new(0.0, 0.0, 1.04),
    );
    let delta_rut = ClusterProjectionDelta::from_deformation_gradient(f_shear, 1.55, &cell_rut);

    let ember_anchor = if station_idx == 0 {
        DARK_OPS_CORE_POS + Vec3::new(1.5, 0.2, 2.2)
    } else if station_idx == 1 {
        BUNKER_DOOR_POS + Vec3::new(1.8, 0.3, -3.5)
    } else if is_plunge_pool {
        bank(-26.0, -32.0)
    } else {
        Vec3::new(focus_xz.x - 4.0, ground_y, focus_xz.y - 3.0)
    };
    let tile_ember = matsynth_layer_to_causal_tile(
        &matsynth.bark,
        ember_anchor,
        6.0,
        2,
        ResponseCardId::CharredWood,
        0,
        0.030,
    );
    let is_burning = inside_bunker || station_idx <= 1;
    let cell_ember = WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
        temperature_c: if is_burning { 690.0 } else { 24.0 },
        moisture: if is_burning { 0.02 } else { 0.35 },
        fuel: if is_burning { 0.88 } else { 0.40 },
        carbonization: if is_burning { 0.60 } else { 0.05 },
        response_palette_id: ResponseCardId::CharredWood as u16,
        ..Default::default()
    });

    let mut scene = CausalMatsynthScene::new(
        vec![tile_wet, tile_rut, tile_ember],
        vec![cell_wet, cell_rut, cell_ember],
        vec![ClusterProjectionDelta::identity(), delta_rut],
    );
    scene.dt_sec = 0.5;
    scene.ambient_temp_c = if inside_bunker { 22.0 } else { 26.0 };
    scene.enable_radiative_feedback = true;
    scene
}

fn flora_cache() -> &'static FloraBotanicalCache {
    static CACHE: OnceLock<FloraBotanicalCache> = OnceLock::new();
    CACHE.get_or_init(|| {
        let ms = matsynth_bundle();
        let oak = build_species_mesh(&species::OAK, 0xA001, 0, 1400, &ms.bark, 0.14);
        let pine = build_species_mesh(&species::PINE, 0xB002, 5, 1100, &ms.bark, 0.0);
        let birch = build_species_mesh(&species::BIRCH, 0xC003, 2, 1200, &ms.bark, 0.25);
        let hazel = build_species_mesh(&species::HAZEL, 0xD004, 7, 550, &ms.bark, 0.12);
        let fern = build_species_mesh(&species::FERN, 0xE005, 6, 72, &ms.bark, 0.0);
        let (palm_trunk, palm_fronds) = build_dryad_palm_templates(&ms.bark);
        FloraBotanicalCache {
            oak,
            pine,
            birch,
            hazel,
            fern,
            palm_trunk,
            palm_fronds,
        }
    })
}

struct M3StationScene {
    draw_items: Vec<HardwareDrawItem3D>,
    draw_extras: Vec<UnifiedDrawExtras>,
    multimeshes: Vec<UnifiedMultiMeshDraw>,
    lights: Vec<ClusteredLight3D>,
    decals: Vec<PbrDecalDesc>,
    decal_atlas: DecalTextureAtlas,
    flora_trees: usize,
    flora_leaf_quads: usize,
    causal_splats_advected: u32,
    relightable_splats: Vec<RelightableCausalSplat48>,
    neptune_water_vertices: usize,
}

fn push_item_with_extras(
    items: &mut Vec<HardwareDrawItem3D>,
    extras: &mut Vec<UnifiedDrawExtras>,
    item: HardwareDrawItem3D,
    extra: UnifiedDrawExtras,
) {
    items.push(item);
    extras.push(extra);
}

fn build_pcg_volcanic_boulder_item(
    center: Vec3,
    scale: Vec3,
    yaw: f32,
    wetness: f32,
    ember_glow: f32,
    seed: u64,
    rock_layer: &MatsynthLayer,
) -> HardwareDrawItem3D {
    // Subdivided octahedron displaced by rock_face Matsynth height + basalt crevices
    let base_dirs = [
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    let faces = [
        [0, 2, 4],
        [0, 4, 3],
        [0, 3, 5],
        [0, 5, 2],
        [1, 4, 2],
        [1, 3, 4],
        [1, 5, 3],
        [1, 2, 5],
    ];

    let mut verts = Vec::with_capacity(48);
    let mut idxs = Vec::with_capacity(96);
    let rot = Mat4::from_rotation_y(yaw);

    for tri in faces {
        let a = base_dirs[tri[0]];
        let b = base_dirs[tri[1]];
        let c = base_dirs[tri[2]];
        let m_ab = ((a + b) * 0.5).normalize();
        let m_bc = ((b + c) * 0.5).normalize();
        let m_ca = ((c + a) * 0.5).normalize();

        for sub in [
            [a, m_ab, m_ca],
            [m_ab, b, m_bc],
            [m_ca, m_bc, c],
            [m_ab, m_bc, m_ca],
        ] {
            let base_v = verts.len() as u32;
            let mut sub_pos = [Vec3::ZERO; 3];
            let mut sub_uv = [[0.0_f32; 2]; 3];
            for (k, &dir) in sub.iter().enumerate() {
                let u = dir.x * 0.5 + dir.y * 0.35 + ((seed & 0xFF) as f32) * 0.01;
                let v = dir.z * 0.5 + dir.y * 0.25;
                let h = rock_layer.cavity_at(u, v);
                let disp = 0.78 + 0.36 * h;
                let local = dir * scale * disp;
                sub_pos[k] = center + rot.transform_vector3(local);
                sub_uv[k] = [u, v];
            }
            let fn_norm = (sub_pos[1] - sub_pos[0])
                .cross(sub_pos[2] - sub_pos[0])
                .normalize_or_zero();
            for k in 0..3 {
                let (tex_rgb, _, _, ao) = rock_layer.sample(sub_uv[k][0], sub_uv[k][1]);
                let wet_darken = 1.0 - 0.45 * wetness;
                let moss_t = ((fn_norm.y - 0.42) * 1.8).clamp(0.0, 0.75) * (1.0 - ember_glow);
                let mut rgb = [
                    tex_rgb[0] * ao * wet_darken * (1.0 - moss_t) + 0.14 * moss_t,
                    tex_rgb[1] * ao * wet_darken * (1.0 - moss_t) + 0.34 * moss_t,
                    tex_rgb[2] * ao * wet_darken * (1.0 - moss_t) + 0.10 * moss_t,
                ];
                if ember_glow > 0.01 {
                    let fissure = (1.0
                        - rock_layer.cavity_at(sub_uv[k][0] * 2.0, sub_uv[k][1] * 2.0))
                    .powf(2.2)
                        * ember_glow;
                    rgb[0] += fissure * 1.4;
                    rgb[1] += fissure * 0.35;
                    rgb[2] += fissure * 0.05;
                }
                verts.push(HardwareVertex3D {
                    position: sub_pos[k].to_array(),
                    normal: fn_norm.to_array(),
                    uv: sub_uv[k],
                    color: [rgb[0], rgb[1], rgb[2], 1.0],
                    joints: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
            idxs.extend_from_slice(&[base_v, base_v + 1, base_v + 2]);
        }
    }

    HardwareDrawItem3D {
        vertices: verts,
        indices: idxs,
        model_matrix: Mat4::IDENTITY,
        albedo_color: [1.0; 4],
        roughness: (0.86 - 0.68 * wetness).clamp(0.12, 0.92),
        metallic: 0.04,
        emission: if ember_glow > 0.01 {
            [ember_glow * 1.15, ember_glow * 0.28, ember_glow * 0.04]
        } else {
            [0.0; 3]
        },
        skin_palette_index: None,
        cast_shadows: true,
    }
}

fn build_neptune_water_items(
    world: &IslandWorld,
    focus_xz: Vec2,
    is_plunge_pool: bool,
    time_s: f32,
) -> (Vec<HardwareDrawItem3D>, usize) {
    let mut water_items = Vec::new();
    let grid_n = 48usize;
    let half_ext = if is_plunge_pool { 44.0 } else { 68.0 };
    let step = (half_ext * 2.0) / (grid_n as f32);

    let mut wave_field = if is_plunge_pool {
        OceanWaveField::calm_lagoon()
    } else {
        OceanWaveField::default()
    };
    let water_base_y = if is_plunge_pool {
        PLUNGE_POOL_POS.y
    } else {
        SEA_LEVEL_M
    };
    wave_field.base_level = water_base_y;

    let mut impacts = WaterImpactField::new();
    if is_plunge_pool {
        for cascade in super::waterfall::CASCADES {
            let impact = cascade.impact();
            let scale = cascade.half_width / 5.25;
            impacts.push_impact(Vec2::new(impact.x, impact.z), 0.16 * scale, 4.2, 6.0, 0.25);
        }
        impacts.step(0.6 + time_s * 0.3);
    } else {
        impacts.push_impact(
            Vec2::new(SURF_COVE_POS.x, SURF_COVE_POS.z),
            0.18,
            5.0,
            8.0,
            0.2,
        );
        impacts.step(0.5 + time_s * 0.2);
    }

    let optics = JerlovWaterOptics::default();
    let mut verts = Vec::with_capacity((grid_n + 1) * (grid_n + 1));
    let mut idxs = Vec::with_capacity(grid_n * grid_n * 6);
    let mut wet_mask = Vec::with_capacity((grid_n + 1) * (grid_n + 1));

    for iz in 0..=grid_n {
        let z = focus_xz.y - half_ext + (iz as f32) * step;
        for ix in 0..=grid_n {
            let x = focus_xz.x - half_ext + (ix as f32) * step;
            let sample = wave_field.sample_surface_with_impacts(x, z, time_s, &impacts);
            let (position, normal, depth, wet) = if is_plunge_pool {
                // Keep Neptune ripple normals on the same support and water stage
                // experienced by the player in the pool and its river outlet.
                let fluid = world.sample_fluid(Vec3::new(x, PLUNGE_POOL_POS.y, z), time_s);
                (
                    Vec3::new(x, fluid.height, z),
                    (fluid.normal + (sample.normal - Vec3::Y) * 0.75).normalize_or(Vec3::Y),
                    fluid.depth,
                    !fluid.in_dry_tunnel && fluid.depth > 0.008,
                )
            } else {
                let bed_y = world.terrain_height(x, z);
                (
                    Vec3::new(
                        x + sample.displacement.x * 0.25,
                        sample.height,
                        z + sample.displacement.z * 0.25,
                    ),
                    sample.normal,
                    (sample.height - bed_y).max(0.0),
                    sample.height >= bed_y - 0.35,
                )
            };
            wet_mask.push(wet);
            let trans = optics.transmittance(depth * 1.35);
            let shallow_sand = Vec3::new(0.16, 0.40, 0.38);
            let deep_teal = Vec3::new(0.02, 0.14, 0.22);
            let water_rgb = deep_teal.lerp(shallow_sand, trans.y.clamp(0.0, 1.0));
            let foam = sample.foam.max(if is_plunge_pool {
                let d_imp = Vec2::new(x, z + 22.5).length();
                ((10.5 - d_imp) / 10.5).clamp(0.0, 0.85)
            } else {
                ((0.55 - depth) / 0.55).clamp(0.0, 0.65)
            });
            let final_rgb = water_rgb.lerp(Vec3::new(0.84, 0.91, 0.96), foam * 0.72);

            verts.push(HardwareVertex3D {
                position: position.to_array(),
                normal: normal.to_array(),
                uv: [x * 0.08, z * 0.08],
                color: [final_rgb.x, final_rgb.y, final_rgb.z, 1.0],
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
    }

    let stride = (grid_n + 1) as u32;
    let mut active_vert_set = vec![false; verts.len()];
    for iz in 0..grid_n as u32 {
        for ix in 0..grid_n as u32 {
            let i0 = (iz * stride + ix) as usize;
            let i1 = i0 + 1;
            let i2 = i0 + stride as usize;
            let i3 = i2 + 1;
            let quad_is_wet = wet_mask[i0] || wet_mask[i1] || wet_mask[i2] || wet_mask[i3];
            for triangle in [[i0, i2, i1], [i1, i2, i3]] {
                let triangle_is_wet = if is_plunge_pool {
                    triangle.iter().all(|&index| wet_mask[index])
                } else {
                    quad_is_wet
                };
                if triangle_is_wet {
                    idxs.extend(triangle.map(|index| index as u32));
                    for index in triangle {
                        active_vert_set[index] = true;
                    }
                }
            }
        }
    }
    let vert_count = active_vert_set.iter().filter(|&&b| b).count();
    if !idxs.is_empty() {
        water_items.push(HardwareDrawItem3D {
            vertices: verts,
            indices: idxs,
            model_matrix: Mat4::IDENTITY,
            albedo_color: [1.0; 4],
            roughness: 0.04,
            metallic: 0.05,
            emission: [0.0; 3],
            skin_palette_index: None,
            cast_shadows: false,
        });
    }

    // The deferred proxy uses vertex colors and normals for the falling streaks.
    if is_plunge_pool {
        let mut w_verts = Vec::new();
        let mut w_idxs = Vec::new();
        for (index, cascade) in super::waterfall::CASCADES.into_iter().enumerate() {
            cascade.append_ribbon_with_columns(48, &mut w_verts, &mut w_idxs, |vertex| {
                let across = vertex.uv.x;
                let fall = vertex.uv.y;
                let seed = 0x32ca_5cad + index as u64;
                let sheets = gradient_noise_2d(across * 13.0, fall * 2.4 - time_s * 0.85, seed);
                let fibers = gradient_noise_2d(
                    across * 31.0 + sheets * 0.5,
                    fall * 5.0 - time_s * 2.2,
                    seed + 16,
                );
                let strand = (0.46 + 0.48 * sheets + 0.35 * fibers).clamp(0.0, 1.0);
                let foam = (0.68 * strand.powi(2) + 0.34 * vertex.foam).clamp(0.0, 1.0);
                let color = Vec3::new(0.04, 0.13, 0.20).lerp(Vec3::new(0.82, 0.93, 1.0), foam);
                let normal = (vertex.normal + Vec3::new(fibers * 0.22, sheets * 0.08, 0.0))
                    .normalize_or(vertex.normal);
                HardwareVertex3D {
                    position: vertex.position.to_array(),
                    normal: normal.to_array(),
                    uv: vertex.uv.to_array(),
                    color: [color.x, color.y, color.z, 1.0],
                    joints: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                }
            });
        }
        water_items.push(HardwareDrawItem3D {
            vertices: w_verts,
            indices: w_idxs,
            model_matrix: Mat4::IDENTITY,
            albedo_color: [1.0; 4],
            roughness: 0.24,
            metallic: 0.0,
            emission: [0.0; 3],
            skin_palette_index: None,
            cast_shadows: false,
        });
    }

    (water_items, vert_count)
}

fn advect_and_build_causal_splat_items(
    device: &WgpuRenderDevice,
    splat_pipe: Option<&CausalGaussianSplatPipeline>,
    focus_xz: Vec2,
    is_plunge_pool: bool,
    station_idx: usize,
    cam_eye: Vec3,
    cam_target: Vec3,
    time_s: f32,
) -> (
    Vec<(HardwareDrawItem3D, UnifiedDrawExtras)>,
    Vec<RelightableCausalSplat48>,
    u32,
) {
    let mut splats = Vec::with_capacity(220);
    let mut anchors = Vec::with_capacity(220);

    // 1. Waterfall / breaking-surf spray micro-droplets ONLY near plunge pool or surf cove
    let is_surf_cove = station_idx == 4;
    let mist_center = if is_plunge_pool {
        Vec3::new(0.0, PLUNGE_POOL_POS.y + 0.9, -22.5)
    } else {
        Vec3::new(SURF_COVE_POS.x, SEA_LEVEL_M + 0.35, SURF_COVE_POS.z)
    };
    let mist_count = if is_plunge_pool {
        120
    } else if is_surf_cove {
        56
    } else {
        0
    };
    for i in 0..mist_count {
        let fi = i as f32;
        let ang = fi * 2.399_963_2;
        let rad = if is_plunge_pool {
            1.8 + (fi / mist_count as f32) * 11.0
        } else {
            2.5 + (fi / mist_count as f32) * 14.0
        };
        let pos = mist_center
            + Vec3::new(
                ang.cos() * rad,
                (fi * 0.43).sin().abs() * if is_plunge_pool { 3.2 } else { 0.85 },
                ang.sin() * rad * 0.65,
            );
        let vel = Vec3::new(
            ang.cos() * 1.6,
            1.4 + (fi % 5.0) * 0.35,
            ang.sin() * 1.6 - 1.2,
        );
        splats.push(CausalGaussianSplat::new(
            pos,
            vel,
            Vec3::new(0.065, 0.065, 0.065),
            Quat::from_rotation_y(ang),
            [0.74, 0.86, 0.94],
            0.55,
            CausalMaterialKind::WaterMist,
            0.9,
            0.8,
            (fi * 0.05) % 1.0,
        ));
        anchors.push(CausalSplatAnchor::free());
    }

    // 2. Drifting botanical leaves & litter (CausalMaterialKind::Foliage)
    let leaf_count = 96usize;
    for i in 0..leaf_count {
        let fi = i as f32;
        let ang = fi * 2.399_963_2 + 0.7;
        let rad = 5.0 + (fi / leaf_count as f32) * 20.0;
        let pos = Vec3::new(
            focus_xz.x + ang.cos() * rad,
            (cam_target.y + 1.5) + (fi * 0.61).sin().abs() * 5.0,
            focus_xz.y + ang.sin() * rad,
        );
        let tint = if i % 3 == 0 {
            [0.36, 0.24, 0.05]
        } else if i % 3 == 1 {
            [0.10, 0.32, 0.06]
        } else {
            [0.20, 0.36, 0.07]
        };
        splats.push(CausalGaussianSplat::new(
            pos,
            Vec3::new(1.4, -0.35, 0.8),
            Vec3::new(0.14, 0.03, 0.10),
            Quat::from_euler(bevy_math::EulerRot::YXZ, ang, 0.3, (fi * 0.4).sin() * 0.5),
            tint,
            0.95,
            CausalMaterialKind::Foliage,
            0.6,
            1.4,
            (fi * 0.07) % 1.0,
        ));
        anchors.push(CausalSplatAnchor::anchored(pos, 1.8));
    }

    let mut field_u = CausalFieldUniforms {
        dt: 0.05,
        time: time_s,
        splat_count: splats.len() as u32,
        shockwave_count: 1,
        wind_dir_gust: [2.6, 0.35, -1.2, 0.65],
        wind_vortex_center_omega: [mist_center.x, mist_center.y, mist_center.z, 1.8],
        fluid_current_vel_level: [0.0, -0.5, -2.5, PLUNGE_POOL_POS.y + 0.5],
        gravity_stretch: [0.0, -3.2, 0.0, 0.20],
        scale_clamp: [0.04, 1.2, 2.8, 3.0],
        ..CausalFieldUniforms::default()
    };
    field_u.shockwaves[0] = CausalShockwave::new(mist_center, 2.0, 4.5, 4.0, 6.0, 0.4 + time_s);

    let advected: Vec<CausalGaussianSplat> =
        if let (Some(wdev), Some(wq), Some(pipe)) = (device.device(), device.queue(), splat_pipe) {
            let mut cam = PerspectiveCamera3D::new(cam_eye, 56.0, 1.5);
            cam.look_at(cam_target, Vec3::Y);
            pipe.execute_frame(wdev, wq, &splats, &anchors, &field_u, &cam, 64, 64)
                .map(|o| o.advected_splats)
                .unwrap_or(splats)
        } else {
            splats
        };

    let advected_count = advected.len() as u32;
    let relightable_splats: Vec<RelightableCausalSplat48> = advected
        .iter()
        .map(|sp| {
            let is_mist = sp.material_kind() == CausalMaterialKind::WaterMist;
            let n = if is_mist {
                (cam_eye - sp.position()).normalize_or(Vec3::Y)
            } else {
                (sp.rotation() * Vec3::Y).normalize_or(Vec3::Y)
            };
            let mut rs = RelightableCausalSplat48::from_causal_splat(
                sp,
                n,
                if is_mist { 0.08 } else { 0.48 },
                0.0,
                0,
            );
            if is_mist {
                // High wetness for refractive/mist spray sheen
                rs.pbr_u8x4 = (rs.pbr_u8x4 & 0x0000_FFFF) | (210u32 << 16) | (160u32 << 24);
            }
            rs
        })
        .collect();
    let oct_dirs = [
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    let oct_faces = [
        [0, 2, 4],
        [0, 4, 3],
        [0, 3, 5],
        [0, 5, 2],
        [1, 4, 2],
        [1, 3, 4],
        [1, 5, 3],
        [1, 2, 5],
    ];

    let mut mist_verts = Vec::new();
    let mut mist_idx = Vec::new();
    let mut leaf_verts = Vec::new();
    let mut leaf_idx = Vec::new();

    for sp in &advected {
        let p = sp.position();
        let sc = sp.scale();
        let col = sp.color_rgb();
        match sp.material_kind() {
            CausalMaterialKind::WaterMist => {
                // Fine 0.05..0.09 m octahedral spray micro-droplets
                let r = sc.x.clamp(0.045, 0.085);
                let base_v = mist_verts.len() as u32;
                for dir in oct_dirs {
                    mist_verts.push(HardwareVertex3D {
                        position: (p + dir * r).to_array(),
                        normal: dir.to_array(),
                        uv: [0.5, 0.5],
                        color: [col[0], col[1], col[2], 1.0],
                        joints: [0; 4],
                        weights: [1.0, 0.0, 0.0, 0.0],
                    });
                }
                for f in oct_faces {
                    mist_idx.extend_from_slice(&[base_v + f[0], base_v + f[1], base_v + f[2]]);
                }
            }
            _ => {
                let rot = sp.rotation();
                let ax = rot * Vec3::X * sc.x.max(0.11);
                let side = rot * Vec3::Z * sc.z.max(0.08);
                let n = (rot * Vec3::Y).normalize_or_zero();
                let base_v = leaf_verts.len() as u32;
                for wp in [p - ax, p - side, p + ax, p + side] {
                    leaf_verts.push(HardwareVertex3D {
                        position: wp.to_array(),
                        normal: n.to_array(),
                        uv: [0.5, 0.5],
                        color: [col[0], col[1], col[2], 1.0],
                        joints: [0; 4],
                        weights: [1.0, 0.0, 0.0, 0.0],
                    });
                }
                leaf_idx.extend_from_slice(&[
                    base_v,
                    base_v + 1,
                    base_v + 2,
                    base_v,
                    base_v + 2,
                    base_v + 3,
                ]);
            }
        }
    }

    let mut out = Vec::new();
    if !mist_verts.is_empty() {
        out.push((
            HardwareDrawItem3D {
                vertices: mist_verts,
                indices: mist_idx,
                model_matrix: Mat4::IDENTITY,
                albedo_color: [1.0; 4],
                roughness: 0.08,
                metallic: 0.0,
                emission: [0.04, 0.06, 0.08],
                skin_palette_index: None,
                cast_shadows: false,
            },
            UnifiedDrawExtras {
                instance_flags: INSTANCE_FLAG_GLASS_OR_WATER,
                reactive_mask: 0.8,
                ..UnifiedDrawExtras::default()
            },
        ));
    }
    if !leaf_verts.is_empty() {
        out.push((
            HardwareDrawItem3D {
                vertices: leaf_verts,
                indices: leaf_idx,
                model_matrix: Mat4::IDENTITY,
                albedo_color: [1.0; 4],
                roughness: 0.5,
                metallic: 0.0,
                emission: [0.0; 3],
                skin_palette_index: None,
                cast_shadows: true,
            },
            UnifiedDrawExtras {
                instance_flags: INSTANCE_FLAG_LEANS,
                sss_strength: 0.35,
                ..UnifiedDrawExtras::default()
            },
        ));
    }

    (out, relightable_splats, advected_count)
}

#[allow(clippy::too_many_arguments)]
fn build_station_scene(
    device: &WgpuRenderDevice,
    splat_pipeline: Option<&CausalGaussianSplatPipeline>,
    world: &IslandWorld,
    flora: &FloraBotanicalCache,
    matsynth: &MatsynthPbrBundle,
    cam: &PerspectiveCamera3D,
    target: Vec3,
    weather: WeatherPreset,
    inside_bunker: bool,
    station_idx: usize,
    time_s: f32,
) -> M3StationScene {
    let eye = cam.position;
    let mut items = Vec::with_capacity(96);
    let mut extras = Vec::with_capacity(96);
    let mut decals = Vec::with_capacity(24);
    let focus_xz = Vec2::new((eye.x + target.x) * 0.5, (eye.z + target.z) * 0.5);
    let is_plunge_pool =
        (focus_xz - Vec2::new(PLUNGE_POOL_POS.x, PLUNGE_POOL_POS.z)).length() < 55.0;

    // 1. High-resolution Matsynth terrain patch with rut tracks & Neptune chromatic caustics
    let mut terrain = build_terrain_patch_item_detailed(
        world,
        matsynth,
        focus_xz,
        72.0,
        64,
        is_plunge_pool,
        time_s,
    );
    terrain.cast_shadows = false;
    push_item_with_extras(
        &mut items,
        &mut extras,
        terrain,
        UnifiedDrawExtras::default(),
    );

    // Wheel-rut mud_leaves decal track along trail in sunlit foliage / cove
    if !inside_bunker && !is_plunge_pool {
        for r_i in -1..=1 {
            let rz = focus_xz.y + (r_i as f32) * 8.5;
            let ry = world.terrain_height(focus_xz.x, rz);
            let mut rut_decal = PbrDecalDesc::new(
                Vec3::new(focus_xz.x, ry, rz),
                Vec3::new(7.5, 3.0, 7.5),
                [0.52, 0.44, 0.34, 0.55],
            );
            rut_decal.atlas_layer = 3; // mud_leaves
            rut_decal.albedo_mix = 0.55;
            rut_decal.orm = [0.75, 0.34, 0.0];
            rut_decal.orm_mix = 0.55;
            decals.push(rut_decal);
        }
    }

    // 2. Neptune refractive water + waterfall nappe ribbons (`INSTANCE_FLAG_GLASS_OR_WATER`)
    let mut neptune_water_vertices = 0usize;
    if !inside_bunker || station_idx >= 2 {
        let (water_items, w_verts) =
            build_neptune_water_items(world, focus_xz, is_plunge_pool, time_s);
        neptune_water_vertices = w_verts;
        for wi in water_items {
            push_item_with_extras(
                &mut items,
                &mut extras,
                wi,
                UnifiedDrawExtras {
                    instance_flags: INSTANCE_FLAG_GLASS_OR_WATER,
                    reactive_mask: 0.72,
                    ..UnifiedDrawExtras::default()
                },
            );
        }
    }

    // 3. Dark-Ops Interior, Cave Threshold & Heated Embers + Wet Basalt Boulders
    if inside_bunker {
        items.push(HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(DARK_OPS_CORE_POS + Vec3::new(0.0, 5.2, 0.0))
                * Mat4::from_scale(Vec3::new(18.0, 0.5, 18.0)),
            [0.14, 0.16, 0.19, 1.0],
            0.55,
            0.35,
        ));
        extras.push(UnifiedDrawExtras::default());
        items.push(HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(DARK_OPS_CORE_POS + Vec3::new(-8.5, 2.5, 0.0))
                * Mat4::from_scale(Vec3::new(0.6, 5.2, 18.0)),
            [0.16, 0.18, 0.22, 1.0],
            0.5,
            0.3,
        ));
        extras.push(UnifiedDrawExtras::default());
        items.push(HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(DARK_OPS_CORE_POS + Vec3::new(8.5, 2.5, 0.0))
                * Mat4::from_scale(Vec3::new(0.6, 5.2, 18.0)),
            [0.16, 0.18, 0.22, 1.0],
            0.5,
            0.3,
        ));
        extras.push(UnifiedDrawExtras::default());
        // Enclosed bunker back wall + dark concrete floor slab so exterior sky never bleeds behind core
        items.push(HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(DARK_OPS_CORE_POS + Vec3::new(0.0, 2.5, 8.8))
                * Mat4::from_scale(Vec3::new(18.0, 5.4, 0.8)),
            [0.12, 0.14, 0.17, 1.0],
            0.60,
            0.25,
        ));
        extras.push(UnifiedDrawExtras::default());
        items.push(HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(DARK_OPS_CORE_POS + Vec3::new(0.0, -0.25, 0.0))
                * Mat4::from_scale(Vec3::new(18.0, 0.5, 18.0)),
            [0.11, 0.12, 0.14, 1.0],
            0.70,
            0.15,
        ));
        extras.push(UnifiedDrawExtras::default());
        let mut strip = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(DARK_OPS_CORE_POS + Vec3::new(0.0, 4.7, 0.0))
                * Mat4::from_scale(Vec3::new(8.0, 0.18, 0.4)),
            [0.2, 0.9, 1.0, 1.0],
            0.2,
            0.0,
        );
        strip.emission = [1.8, 5.4, 6.8];
        push_item_with_extras(&mut items, &mut extras, strip, UnifiedDrawExtras::default());

        // Heated / glowing volcanic ember clusters in Dark-Ops & Cave threshold
        let ember_anchor = if station_idx == 0 {
            DARK_OPS_CORE_POS + Vec3::new(1.5, 0.2, 2.2)
        } else {
            BUNKER_DOOR_POS + Vec3::new(1.8, 0.3, -3.5)
        };
        for k in 0..4 {
            let off = Vec3::new(((k as f32) - 1.5) * 2.4, 0.0, ((k % 2) as f32 - 0.5) * 2.0);
            let boulder = build_pcg_volcanic_boulder_item(
                ember_anchor + off,
                Vec3::new(0.95, 0.65, 0.85),
                k as f32 * 0.9,
                0.08,
                0.85,
                0xE3B3_0001 + k as u64,
                &matsynth.rock_face,
            );
            push_item_with_extras(
                &mut items,
                &mut extras,
                boulder,
                UnifiedDrawExtras::default(),
            );

            let mut ember_decal = PbrDecalDesc::new(
                ember_anchor + off,
                Vec3::new(2.8, 1.6, 2.8),
                [0.22, 0.07, 0.03, 0.85],
            );
            ember_decal.atlas_layer = 2;
            ember_decal.emission = [1.4, 0.35, 0.06];
            ember_decal.emission_energy = 0.85;
            decals.push(ember_decal);
        }

        // Cave basalt rocks near SDF cave
        for k in 0..4 {
            let x = SDF_CAVE_POS.x + ((k as f32) - 1.5) * 4.2;
            let y = world.terrain_height(x, SDF_CAVE_POS.z) + 0.9;
            let rock = build_pcg_volcanic_boulder_item(
                Vec3::new(x, y, SDF_CAVE_POS.z),
                Vec3::new(2.0, 1.4, 1.8),
                k as f32 * 0.7,
                0.35,
                0.25,
                0xCAFE_1000 + k as u64,
                &matsynth.rock_face,
            );
            push_item_with_extras(&mut items, &mut extras, rock, UnifiedDrawExtras::default());
        }
    }

    // Wet basalt fissure boulders around plunge pool & cove
    if is_plunge_pool || station_idx >= 4 {
        let ring_center = if is_plunge_pool {
            Vec2::new(PLUNGE_POOL_POS.x, PLUNGE_POOL_POS.z)
        } else {
            focus_xz
        };
        let count = if is_plunge_pool { 12 } else { 6 };
        for i in 0..count {
            let a = (i as f32 / count as f32) * TAU + 0.25;
            if is_plunge_pool && (a + PI * 0.5).abs() < 0.35 {
                continue;
            }
            let r = if is_plunge_pool {
                20.5 + (i % 3) as f32 * 2.4
            } else {
                22.0 + (i % 2) as f32 * 5.0
            };
            let bx = ring_center.x + a.cos() * r;
            let bz = ring_center.y + a.sin() * r;
            let by = world.terrain_height(bx, bz);
            let sc = Vec3::new(
                1.8 + (i % 3) as f32 * 0.55,
                1.2 + (i % 2) as f32 * 0.45,
                1.7 + (i % 3) as f32 * 0.4,
            );
            let rock = build_pcg_volcanic_boulder_item(
                Vec3::new(bx, by + sc.y * 0.22, bz),
                sc,
                a,
                if is_plunge_pool { 0.92 } else { 0.65 },
                0.0,
                0xBA5A_1700 + i as u64,
                &matsynth.rock_face,
            );
            push_item_with_extras(&mut items, &mut extras, rock, UnifiedDrawExtras::default());
        }
    }

    // 4. Real `foreplay_flora` botanical trees + `SoftwareOmm64` leaf quads + Dryad coastal palms (`INSTANCE_FLAG_LEANS`)
    let mut flora_trees = 0usize;
    let mut flora_leaf_quads = 0usize;
    let tree_slots: [(Vec2, u8, f32); 8] = if station_idx == 2 {
        // Station 2 (sunlit_exterior_foliage): place lush hero oaks, birches, pines & hazels right in camera view
        [
            (Vec2::new(34.0, -24.0), 0, 0.72), // Hero Oak
            (Vec2::new(28.0, -18.0), 1, 0.68), // Pine
            (Vec2::new(41.0, -22.0), 2, 0.70), // Birch
            (Vec2::new(25.0, -28.0), 0, 0.65), // Oak
            (Vec2::new(37.0, -31.0), 3, 1.15), // Hazel shrub
            (Vec2::new(45.0, -28.0), 1, 0.65), // Pine
            (Vec2::new(31.0, -33.0), 4, 1.35), // Fern rosette
            (Vec2::new(39.0, -26.0), 4, 1.25), // Fern rosette
        ]
    } else if is_plunge_pool {
        // Station 3 (plunge_pool_caustics): frame cliff shoulders & riverbanks
        [
            (Vec2::new(-23.0, -28.0), 0, 0.72),
            (Vec2::new(23.0, -26.0), 1, 0.72),
            (Vec2::new(-21.0, -40.0), 2, 0.68),
            (Vec2::new(22.0, -39.0), 0, 0.68),
            (Vec2::new(-16.0, -33.0), 4, 1.4),
            (Vec2::new(15.0, -34.0), 4, 1.4),
            (Vec2::new(-26.0, -18.0), 1, 0.75),
            (Vec2::new(26.0, -18.0), 2, 0.75),
        ]
    } else {
        // Coastal / threshold stations: mix of palms, pines, oaks, hazels & ferns
        let mut out = [(Vec2::ZERO, 0u8, 0.7f32); 8];
        for k in 0..8usize {
            let ang = (k as f32) * 0.785 + (station_idx as f32) * 0.35;
            let dist = 11.0 + ((k % 3) as f32) * 6.5;
            let p = focus_xz + Vec2::new(ang.cos() * dist, ang.sin() * dist);
            let kind = if station_idx >= 4 && k % 2 == 0 {
                5 // Dryad coastal coconut palm
            } else {
                (k % 5) as u8
            };
            out[k] = (p, kind, if kind == 4 { 1.3 } else { 0.72 });
        }
        out
    };

    for (idx_t, (pos_xz, kind, scale_f)) in tree_slots.iter().enumerate() {
        let py = world.terrain_height(pos_xz.x, pos_xz.y);
        if py < 0.25 {
            continue;
        }
        let rot_y = (idx_t as f32) * 1.17 + (station_idx as f32) * 0.4;
        let model_mat = Mat4::from_translation(Vec3::new(pos_xz.x, py - 0.12, pos_xz.y))
            * Mat4::from_rotation_y(rot_y)
            * Mat4::from_scale(Vec3::splat(*scale_f));

        if *kind == 5 {
            let mut trunk = flora.palm_trunk.clone();
            trunk.model_matrix = model_mat;
            push_item_with_extras(
                &mut items,
                &mut extras,
                trunk,
                UnifiedDrawExtras {
                    instance_flags: INSTANCE_FLAG_LEANS,
                    ..UnifiedDrawExtras::default()
                },
            );
            let mut fronds = flora.palm_fronds.clone();
            fronds.model_matrix = model_mat;
            push_item_with_extras(
                &mut items,
                &mut extras,
                fronds,
                UnifiedDrawExtras {
                    instance_flags: INSTANCE_FLAG_LEANS | INSTANCE_FLAG_CUTOUT_OMM,
                    sss_strength: 0.45,
                    ..UnifiedDrawExtras::default()
                },
            );
            flora_trees += 1;
            flora_leaf_quads += 140;
            continue;
        }

        let sp_mesh = match kind {
            0 => &flora.oak,
            1 => &flora.pine,
            2 => &flora.birch,
            3 => &flora.hazel,
            _ => &flora.fern,
        };
        let mut bark = sp_mesh.bark_template.clone();
        bark.model_matrix = model_mat;
        push_item_with_extras(
            &mut items,
            &mut extras,
            bark,
            UnifiedDrawExtras {
                instance_flags: INSTANCE_FLAG_LEANS,
                ..UnifiedDrawExtras::default()
            },
        );

        let mut leaves = sp_mesh.leaf_template.clone();
        leaves.model_matrix = model_mat;
        push_item_with_extras(
            &mut items,
            &mut extras,
            leaves,
            UnifiedDrawExtras {
                instance_flags: INSTANCE_FLAG_LEANS | INSTANCE_FLAG_CUTOUT_OMM,
                sss_strength: 0.45,
                ..UnifiedDrawExtras::default()
            },
        );
        flora_trees += 1;
        flora_leaf_quads += sp_mesh.leaf_quad_count;
    }

    // 5. GPU-advected `CausalGaussianSplat` -> `RelightableCausalSplat48` waterfall mist & leaf litter
    let (splat_items, relightable_splats, causal_splats_advected) =
        if !inside_bunker || station_idx >= 2 {
            advect_and_build_causal_splat_items(
                device,
                splat_pipeline,
                focus_xz,
                is_plunge_pool,
                station_idx,
                eye,
                target,
                time_s,
            )
        } else {
            (Vec::new(), Vec::new(), 0)
        };
    for (item, extra) in splat_items {
        push_item_with_extras(&mut items, &mut extras, item, extra);
    }

    // 6. Boats / harbor timber structures when near cove or harbor + MultiMesh grass tufts
    let mut multimeshes = Vec::new();
    if station_idx >= 4 {
        for b in 0..3 {
            let bx = focus_xz.x + ((b as f32) - 1.0) * 11.0;
            let bz = focus_xz.y + 6.0;
            push_item_with_extras(
                &mut items,
                &mut extras,
                HardwareDrawItem3D::new_cube(
                    1.0,
                    Mat4::from_translation(Vec3::new(bx, 0.45, bz))
                        * Mat4::from_rotation_y((b as f32) * 0.4)
                        * Mat4::from_scale(Vec3::new(4.8, 1.1, 2.0)),
                    [0.92, 0.94, 0.96, 1.0],
                    0.35,
                    0.1,
                ),
                UnifiedDrawExtras::default(),
            );
        }
    }
    if !inside_bunker {
        let mut grass_mm = MultiMesh3D::new(96, vec![MultiMeshLodDesc::new(3, 0, 0, 120.0)]);
        grass_mm.set_local_bounds_sphere(Vec3::new(0.0, 0.5, 0.0), 0.75);
        for gi in 0..96usize {
            let a = (gi as f32) * 2.399_963_2;
            let r = 3.0 + (gi as f32 / 96.0) * 26.0;
            let gx = focus_xz.x + a.cos() * r;
            let gz = focus_xz.y + a.sin() * r;
            let gy = world.terrain_height(gx, gz);
            let h = if gy > 1.2 {
                0.42 + (gi % 3) as f32 * 0.14
            } else {
                0.001
            };
            let xf = AffineTransform3x4::from_trs(
                Vec3::new(gx, gy, gz),
                Quat::from_rotation_y(a),
                Vec3::new(0.14, h, 0.14),
            );
            grass_mm.set_instance(gi, xf, [0.12, 0.34, 0.08, 1.0], [0.0; 4]);
        }
        // Tapered crossed meadow grass blades (zero blocky cubes)
        let blade_verts = vec![
            HardwareVertex3D {
                position: [-0.35, 0.0, 0.0],
                normal: [0.0, 0.3, 0.95],
                uv: [0.0, 0.0],
                color: [0.08, 0.24, 0.05, 1.0],
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            },
            HardwareVertex3D {
                position: [0.35, 0.0, 0.0],
                normal: [0.0, 0.3, 0.95],
                uv: [1.0, 0.0],
                color: [0.08, 0.24, 0.05, 1.0],
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            },
            HardwareVertex3D {
                position: [0.08, 1.0, 0.18],
                normal: [0.0, 0.4, 0.9],
                uv: [0.5, 1.0],
                color: [0.22, 0.46, 0.11, 1.0],
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            },
            HardwareVertex3D {
                position: [0.0, 0.0, -0.35],
                normal: [0.95, 0.3, 0.0],
                uv: [0.0, 0.0],
                color: [0.08, 0.24, 0.05, 1.0],
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            },
            HardwareVertex3D {
                position: [0.0, 0.0, 0.35],
                normal: [0.95, 0.3, 0.0],
                uv: [1.0, 0.0],
                color: [0.08, 0.24, 0.05, 1.0],
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            },
            HardwareVertex3D {
                position: [-0.14, 0.95, 0.06],
                normal: [0.9, 0.4, 0.0],
                uv: [0.5, 1.0],
                color: [0.20, 0.44, 0.10, 1.0],
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            },
        ];
        multimeshes.push(UnifiedMultiMeshDraw {
            multimesh: grass_mm,
            vertices: blade_verts,
            indices: vec![0, 1, 2, 3, 4, 5],
            roughness: 0.68,
            metallic: 0.0,
            emission: [0.0; 3],
            cast_shadows: false,
        });
    }

    let lights = weather_to_clustered_lights(weather, inside_bunker);
    M3StationScene {
        draw_items: items,
        draw_extras: extras,
        multimeshes,
        lights,
        decals,
        decal_atlas: matsynth.decal_atlas.clone(),
        flora_trees,
        flora_leaf_quads,
        causal_splats_advected,
        relightable_splats,
        neptune_water_vertices,
    }
}

fn build_terrain_patch_item(
    world: &IslandWorld,
    center_xz: Vec2,
    half_extent: f32,
    grid_n: usize,
) -> HardwareDrawItem3D {
    build_terrain_patch_item_detailed(
        world,
        matsynth_bundle(),
        center_xz,
        half_extent,
        grid_n,
        false,
        0.0,
    )
}

fn build_terrain_patch_item_detailed(
    world: &IslandWorld,
    matsynth: &MatsynthPbrBundle,
    center_xz: Vec2,
    half_extent: f32,
    grid_n: usize,
    eval_caustics: bool,
    time_s: f32,
) -> HardwareDrawItem3D {
    let n = grid_n.max(4);
    let step = (half_extent * 2.0) / (n as f32);
    let mut vertices = Vec::with_capacity((n + 1) * (n + 1));
    let mut indices = Vec::with_capacity(n * n * 6);
    let caustics_eval = UnderwaterMeniscusAndCaustics::new(
        UnderwaterMeniscusConfig::default(),
        JerlovWaterOptics::default(),
    );
    let sun_dir = Vec3::new(0.45, 0.78, 0.42).normalize();

    for iz in 0..=n {
        let z = center_xz.y - half_extent + (iz as f32) * step;
        for ix in 0..=n {
            let x = center_xz.x - half_extent + (ix as f32) * step;
            let mut y = world.terrain_height(x, z);
            let norm = world.terrain_normal(x, z).normalize_or_zero();
            let mat = world.surface_material(x, z);

            // Keep the gameplay basin as the caustic receiver. The rut remains
            // a local presentation detail on the dry exterior trail.
            let d_pool = Vec2::new(x - PLUNGE_POOL_POS.x, z - PLUNGE_POOL_POS.z).length();
            let rut_offset = (z + 27.0 + (x - 36.0) * 0.28).abs();
            let in_rut = rut_offset > 0.55 && rut_offset < 1.15 && y > 1.2 && y < 12.0;
            if in_rut {
                y -= 0.14;
            }

            let u = x * 0.12;
            let v = z * 0.12;
            let mut color = match mat {
                super::types::MAT_SAND => {
                    let (rgb, _, _, ao) = matsynth.forest_floor.sample(u, v);
                    let wet = if y < 1.1 { 0.68 } else { 1.0 };
                    [
                        (0.68 + rgb[0] * 0.28) * ao * wet,
                        (0.60 + rgb[1] * 0.24) * ao * wet,
                        (0.44 + rgb[2] * 0.20) * ao * wet,
                        1.0,
                    ]
                }
                super::types::MAT_GRASS_MOSS => {
                    let layer = if in_rut {
                        &matsynth.mud_leaves
                    } else {
                        &matsynth.forest_floor
                    };
                    let (rgb, _, _, ao) = layer.sample(u, v);
                    [rgb[0] * ao, rgb[1] * ao, rgb[2] * ao, 1.0]
                }
                super::types::MAT_BASALT_CLIFF => {
                    let (rgb, _, _, ao) = matsynth.rock_face.sample(u, v);
                    let pool_wet = if d_pool < 28.0 { 0.58 } else { 1.0 };
                    [
                        rgb[0] * ao * pool_wet,
                        rgb[1] * ao * pool_wet,
                        rgb[2] * ao * pool_wet,
                        1.0,
                    ]
                }
                super::types::MAT_ASPHALT_ROAD => [0.16, 0.17, 0.19, 1.0],
                _ => {
                    let (rgb, _, _, ao) = matsynth.mud_leaves.sample(u, v);
                    [rgb[0] * ao, rgb[1] * ao, rgb[2] * ao, 1.0]
                }
            };

            if eval_caustics && d_pool < 22.0 {
                let water = world.sample_fluid(Vec3::new(x, PLUNGE_POOL_POS.y, z), time_s);
                if !water.in_dry_tunnel && water.depth > 0.05 {
                    let ca = caustics_eval.evaluate_caustics(
                        Vec3::new(x, y, z),
                        water.height,
                        water.normal,
                        sun_dir,
                        water.foam_density * 0.45,
                        time_s,
                    );
                    color[0] = (color[0] + ca.rgb.x * 0.65).min(1.8);
                    color[1] = (color[1] + ca.rgb.y * 0.72).min(1.8);
                    color[2] = (color[2] + ca.rgb.z * 0.78).min(1.8);
                }
            }

            vertices.push(HardwareVertex3D {
                position: [x, y, z],
                normal: norm.to_array(),
                uv: [ix as f32 / n as f32, iz as f32 / n as f32],
                color,
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
    }

    let stride = (n + 1) as u32;
    for iz in 0..n as u32 {
        for ix in 0..n as u32 {
            let i0 = iz * stride + ix;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }

    HardwareDrawItem3D {
        vertices,
        indices,
        model_matrix: Mat4::IDENTITY,
        albedo_color: [1.0, 1.0, 1.0, 1.0],
        roughness: if eval_caustics { 0.42 } else { 0.80 },
        metallic: 0.0,
        emission: [0.0; 3],
        skin_palette_index: None,
        cast_shadows: false,
    }
}

fn weather_to_clustered_lights(
    weather: WeatherPreset,
    inside_bunker: bool,
) -> Vec<ClusteredLight3D> {
    let mut lights = Vec::new();
    match weather {
        WeatherPreset::CoastalSun => {
            lights.push(ClusteredLight3D::directional(
                [-0.45, -0.78, -0.42],
                [1.0, 0.96, 0.88],
                if inside_bunker { 1.2 } else { 3.4 },
                true,
            ));
        }
        WeatherPreset::GoldenHour => {
            lights.push(ClusteredLight3D::directional(
                [-0.78, -0.26, -0.56],
                [1.0, 0.68, 0.36],
                3.2,
                true,
            ));
        }
        WeatherPreset::TropicalStorm => {
            lights.push(ClusteredLight3D::directional(
                [-0.28, -0.88, 0.35],
                [0.62, 0.70, 0.84],
                2.5,
                true,
            ));
        }
    }
    if inside_bunker {
        lights.push(ClusteredLight3D::point(
            [
                DARK_OPS_CORE_POS.x,
                DARK_OPS_CORE_POS.y + 3.2,
                DARK_OPS_CORE_POS.z,
            ],
            [0.25, 0.90, 1.0],
            14.0,
            24.0,
            true,
        ));
        lights.push(ClusteredLight3D::point(
            [
                BUNKER_DOOR_POS.x,
                BUNKER_DOOR_POS.y + 2.5,
                BUNKER_DOOR_POS.z,
            ],
            [1.0, 0.65, 0.25],
            10.0,
            18.0,
            false,
        ));
    }
    lights
}

fn m1_shadow_only_ray_config(
    backend: RayBackendKind,
    time_seconds: f32,
    frame_index: u32,
) -> UnifiedPipelineConfig {
    let mut cfg = dark_capture_ray_config(backend, time_seconds, frame_index);
    cfg.rays.enable_rt_gi_bounce = false;
    cfg.rays.enable_haar_nrc = false;
    cfg.rays.enable_foreplay_denoiser = false;
    cfg
}

fn dark_capture_ray_config(
    backend: RayBackendKind,
    time_seconds: f32,
    frame_index: u32,
) -> UnifiedPipelineConfig {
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
    cfg.readback_mode = UnifiedReadbackMode::BlockingCapture;
    cfg.time_seconds = time_seconds;
    cfg.frame_index = frame_index;
    cfg.rays = UnifiedRayConfig {
        enable_rt_shadows: true,
        enable_restir_di: true,
        enable_rt_gi_bounce: true,
        enable_foreplay_denoiser: true,
        enable_foreplay_sr: false,
        backend,
        trace_resolution_scale: 0.5,
        enable_haar_nrc: true,
        enable_restir_pg: false,
        enable_dgf_clusters: true,
    };
    cfg
}

fn route_ray_pipeline_config(
    backend: RayBackendKind,
    time_seconds: f32,
    frame_index: u32,
    inside_bunker: bool,
    weather: WeatherPreset,
) -> UnifiedPipelineConfig {
    let mut cfg = UnifiedPipelineConfig::default();
    let ambient = if inside_bunker {
        [0.015, 0.02, 0.03]
    } else if weather == WeatherPreset::GoldenHour {
        [0.18, 0.12, 0.09]
    } else {
        [0.09, 0.15, 0.25]
    };
    cfg.scene.gi =
        GiEnvironment::minimal_ambient(ambient, if inside_bunker { 0.025 } else { 0.13 });
    cfg.scene.clear_color = [ambient[0], ambient[1], ambient[2], 1.0];
    cfg.scene.shadow.layer_resolution = 1024;
    cfg.enable_ssgi = true;
    cfg.enable_ssr = !inside_bunker;
    cfg.enable_sss = !inside_bunker;
    cfg.enable_volumetric_fog = true;
    cfg.enable_decals = true;
    cfg.enable_taa = true;
    cfg.readback_mode = UnifiedReadbackMode::BlockingCapture;
    cfg.time_seconds = time_seconds;
    cfg.frame_index = frame_index;
    cfg.rays = UnifiedRayConfig {
        enable_rt_shadows: true,
        enable_restir_di: true,
        enable_rt_gi_bounce: true,
        enable_foreplay_denoiser: true,
        enable_foreplay_sr: false,
        backend,
        trace_resolution_scale: 0.5,
        enable_haar_nrc: true,
        enable_restir_pg: false,
        enable_dgf_clusters: true,
    };
    cfg
}

fn interactive_ray_pipeline_config(
    backend: RayBackendKind,
    time_seconds: f32,
    frame_index: u32,
) -> UnifiedPipelineConfig {
    let mut cfg = route_ray_pipeline_config(
        backend,
        time_seconds,
        frame_index,
        false,
        WeatherPreset::CoastalSun,
    );
    cfg.readback_mode = UnifiedReadbackMode::ZeroCopyGpuOnly;
    cfg.enable_ssgi = false;
    cfg.enable_ssr = false;
    cfg.enable_volumetric_fog = false;
    cfg.enable_taa = false;
    cfg
}

fn door_pivot_matrix(angle_rad: f32) -> Mat4 {
    let hinge = Vec3::new(-1.0, 0.0, 0.0);
    Mat4::from_translation(hinge)
        * Mat4::from_rotation_y(angle_rad)
        * Mat4::from_translation(Vec3::new(1.0, 1.1, 0.0))
        * Mat4::from_scale(Vec3::new(2.0, 2.2, 0.2))
}

fn step_synthetic_denoiser(
    device: &WgpuRenderDevice,
    denoiser: &mut ForeplayDenoiser,
    motion_x: f32,
    motion_y: f32,
    radiance: f32,
    left_flags: u32,
    right_flags: u32,
) -> foreplay_render::rays_house::denoiser::DenoiserFrameOutput {
    let w = 32u32;
    let h = 32u32;
    let n = (w * h) as usize;
    let mut surfaces = vec![
        RaysHouseSurface {
            pos_depth: [0.0, 0.0, -3.0, 4.0],
            normal_roughness: [0.0, 0.0, 1.0, 0.65],
            albedo_metallic: [0.65, 0.65, 0.65, 0.0],
            motion_flags_id: [motion_x, motion_y, f32::from_bits(left_flags), 1.0],
        };
        n
    ];
    for y in 0..h {
        for x in (w / 2)..w {
            surfaces[(y * w + x) as usize].motion_flags_id[2] = f32::from_bits(right_flags);
        }
    }
    let guides = vec![
        DenoiserGuideAux {
            diffuse_factor_fog: [0.65, 0.65, 0.65, 1.0],
            specular_factor_glass: [0.04, 0.04, 0.04, 0.0],
        };
        n
    ];
    let noisy = vec![
        DenoiserPixelInput {
            diffuse_rgb_refl_dist: [radiance, radiance, radiance, 2.0],
            specular_rgb_reactive: [0.05 * radiance, 0.05 * radiance, 0.05 * radiance, 0.0],
            emissive_pad: [0.0; 4],
        };
        n
    ];
    let cam = GpuPathCamera::default();
    denoiser.denoise_frame(device, &surfaces, &guides, &noisy, &cam, [0.05, -0.05])
}

fn make_quad_tris(half: f32, y: f32, normal: [f32; 3]) -> Vec<GpuPathTriangle> {
    let albedo = [0.85, 0.85, 0.85, 1.0];
    let emissive = [0.0; 4];
    let mat = [0.7, 0.0, 1.5, 0.0];
    let n = [normal[0], normal[1], normal[2], 0.0];
    vec![
        GpuPathTriangle {
            p0: [-half, y, -half, 1.0],
            p1: [half, y, -half, 1.0],
            p2: [half, y, half, 1.0],
            n0: n,
            n1: n,
            n2: n,
            albedo,
            emissive,
            material_params: mat,
        },
        GpuPathTriangle {
            p0: [-half, y, -half, 1.0],
            p1: [half, y, half, 1.0],
            p2: [-half, y, half, 1.0],
            n0: n,
            n1: n,
            n2: n,
            albedo,
            emissive,
            material_params: mat,
        },
    ]
}

fn avg_hdr_luma(hdr_rgba32f: &[f32], width: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> f64 {
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    let height = (hdr_rgba32f.len() / 4) as u32 / width.max(1);
    for y in y0..y1.min(height) {
        for x in x0..x1.min(width) {
            let base = ((y * width + x) * 4) as usize;
            if base + 2 < hdr_rgba32f.len() {
                sum += 0.2126 * f64::from(hdr_rgba32f[base])
                    + 0.7152 * f64::from(hdr_rgba32f[base + 1])
                    + 0.0722 * f64::from(hdr_rgba32f[base + 2]);
                count += 1;
            }
        }
    }
    sum / (count.max(1) as f64)
}

fn mean_hdr_luma(hdr_rgba32f: &[f32]) -> f64 {
    summarize_hdr(hdr_rgba32f).mean_luma
}

fn count_non_finite(hdr_rgba32f: &[f32]) -> usize {
    hdr_rgba32f.iter().filter(|v| !v.is_finite()).count()
}

fn summarize_hdr(hdr_rgba32f: &[f32]) -> HdrMetricsSummary {
    let mut sum = 0.0_f64;
    let mut max_l = 0.0_f64;
    let mut non_finite = 0usize;
    let mut active = 0usize;
    let px_count = hdr_rgba32f.len() / 4;
    for px in hdr_rgba32f.chunks_exact(4) {
        if !px[0].is_finite() || !px[1].is_finite() || !px[2].is_finite() || !px[3].is_finite() {
            non_finite += 1;
            continue;
        }
        let l = 0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]);
        sum += l;
        max_l = max_l.max(l);
        if l > 1e-4 {
            active += 1;
        }
    }
    HdrMetricsSummary {
        mean_luma: if px_count > 0 {
            sum / (px_count as f64)
        } else {
            0.0
        },
        max_luma: max_l,
        non_finite_count: non_finite,
        active_pixels: active,
    }
}

fn save_unified_outputs(
    dir: &Path,
    stem: &str,
    out: &UnifiedRenderFrameOutput,
) -> Result<(), String> {
    let png_path = dir.join(format!("{stem}.png"));
    let img = image::RgbaImage::from_raw(out.width, out.height, out.rgba8.clone())
        .ok_or_else(|| format!("failed to build RgbaImage for {stem}"))?;
    img.save(&png_path)
        .map_err(|e| format!("failed to save {}: {e}", png_path.display()))?;

    let hdr_path = dir.join(format!("{stem}.hdr"));
    save_radiance_rgbe(&hdr_path, out.width, out.height, &out.hdr_rgba32f)?;
    Ok(())
}

fn save_hdr_pixels_png_and_rgbe(
    dir: &Path,
    stem: &str,
    width: u32,
    height: u32,
    pixels: &[[f32; 4]],
) -> Result<(), String> {
    let mut flat = Vec::with_capacity(pixels.len() * 4);
    let mut rgba8 = Vec::with_capacity(pixels.len() * 4);
    for &[r, g, b, a] in pixels {
        flat.extend_from_slice(&[r, g, b, a]);
        let srgb = foreplay_render::pbr_gi::agx_tonemap_srgb([r, g, b]);
        rgba8.push((srgb[0].clamp(0.0, 1.0) * 255.0).round() as u8);
        rgba8.push((srgb[1].clamp(0.0, 1.0) * 255.0).round() as u8);
        rgba8.push((srgb[2].clamp(0.0, 1.0) * 255.0).round() as u8);
        rgba8.push((a.clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    let png_path = dir.join(format!("{stem}.png"));
    let img = image::RgbaImage::from_raw(width, height, rgba8)
        .ok_or_else(|| format!("failed to build RgbaImage for {stem}"))?;
    img.save(&png_path)
        .map_err(|e| format!("failed to save {}: {e}", png_path.display()))?;

    let hdr_path = dir.join(format!("{stem}.hdr"));
    save_radiance_rgbe(&hdr_path, width, height, &flat)?;
    Ok(())
}

/// Writes an uncompressed Radiance `.hdr` (RGBE) image preserving pre-tonemap linear HDR radiance.
fn save_radiance_rgbe(
    path: &Path,
    width: u32,
    height: u32,
    hdr_rgba32f: &[f32],
) -> Result<(), String> {
    let mut f =
        File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    writeln!(
        f,
        "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}"
    )
    .map_err(|e| format!("failed to write HDR header {}: {e}", path.display()))?;

    let mut row_bytes = Vec::with_capacity((width as usize) * 4);
    for y in 0..height as usize {
        row_bytes.clear();
        for x in 0..width as usize {
            let base = (y * width as usize + x) * 4;
            let r = hdr_rgba32f.get(base).copied().unwrap_or(0.0).max(0.0);
            let g = hdr_rgba32f.get(base + 1).copied().unwrap_or(0.0).max(0.0);
            let b = hdr_rgba32f.get(base + 2).copied().unwrap_or(0.0).max(0.0);
            let max_c = r.max(g).max(b);
            if max_c < 1e-32 {
                row_bytes.extend_from_slice(&[0, 0, 0, 0]);
            } else {
                let exp = max_c.log2().floor() as i32 + 1;
                let scale = 256.0 * (-exp as f32).exp2();
                row_bytes.push((r * scale).clamp(0.0, 255.0) as u8);
                row_bytes.push((g * scale).clamp(0.0, 255.0) as u8);
                row_bytes.push((b * scale).clamp(0.0, 255.0) as u8);
                row_bytes.push((exp + 128).clamp(0, 255) as u8);
            }
        }
        f.write_all(&row_bytes)
            .map_err(|e| format!("failed to write HDR pixels {}: {e}", path.display()))?;
    }
    Ok(())
}

fn print_scorecard_summary(sc: &RtProvingGroundScorecard) {
    println!("=== Rays House M1–M3 Proving Ground Scorecard ===");
    println!(
        "Adapter: {} | hw_gpu={} | ray_query_supported={} | res={}x{} | real_video={} | .fprd(epochs={}, base_rmse={:.4}, qat_rmse={:.4}, {} B) | total={:.1} ms",
        sc.adapter_name,
        sc.hardware_gpu,
        sc.ray_query_supported,
        sc.width,
        sc.height,
        sc.real_video_enabled,
        sc.fprd_trained_epochs,
        sc.fprd_baseline_rmse,
        sc.fprd_quantized_rmse,
        sc.fprd_bytes_len,
        sc.total_elapsed_ms,
    );
    println!(
        "  [M1a Sun]      Cwbvh8(lit={:.3}, occ={:.3}, ratio={:.1}x) | RayQuery(lit={:.3}, occ={:.3}, backend={})",
        sc.m1.analytic_sun_cwbvh8.lit_luma,
        sc.m1.analytic_sun_cwbvh8.occluded_luma,
        sc.m1.analytic_sun_cwbvh8.contrast_ratio,
        sc.m1.analytic_sun_rayquery.lit_luma,
        sc.m1.analytic_sun_rayquery.occluded_luma,
        sc.m1.analytic_sun_rayquery.active_backend,
    );
    println!(
        "  [M1b Emissive] Cwbvh8(lit={:.3}, occ={:.3}) | RayQuery(lit={:.3}, occ={:.3})",
        sc.m1.emissive_panel_cwbvh8.lit_luma,
        sc.m1.emissive_panel_cwbvh8.occluded_luma,
        sc.m1.emissive_panel_rayquery.lit_luma,
        sc.m1.emissive_panel_rayquery.occluded_luma,
    );
    println!(
        "  [M1c OMM64]    Cwbvh8(transp={:.3}, opaque={:.3}) | RayQuery(transp={:.3}, opaque={:.3}) | RefPT PSNR={:.2} dB",
        sc.m1.omm_foliage_cwbvh8.lit_luma,
        sc.m1.omm_foliage_cwbvh8.occluded_luma,
        sc.m1.omm_foliage_rayquery.lit_luma,
        sc.m1.omm_foliage_rayquery.occluded_luma,
        sc.m1.omm_reference_pt_psnr_hdr,
    );
    for case in [
        &sc.m2.swinging_door,
        &sc.m2.light_switch_toggle,
        &sc.m2.fast_camera_pan,
        &sc.m2.windblown_foliage,
    ] {
        println!(
            "  [M2 {:<25}] settle={} frames | peak_delta={:.3} | fast_frames={:.1} | hist={:.1}/{:.1} | pass={}",
            case.name,
            case.settle_frames,
            case.peak_frame_delta,
            case.peak_fast_frames,
            case.preserved_history_len,
            case.clamped_history_len,
            case.passed,
        );
    }
    for st in &sc.m3.stations {
        let rv_status = if st.real_video_enabled {
            match st.real_video_output_dims {
                Some([w, h]) => format!(
                    "on(active={},cut_reset={},tex={}x{})",
                    st.real_video_post_active, st.real_video_cut_reset, w, h
                ),
                None => format!(
                    "on(active={},cut_reset={},tex=none)",
                    st.real_video_post_active, st.real_video_cut_reset
                ),
            }
        } else {
            "off".to_string()
        };
        println!(
            "  [M3 Station {} {:<24}] backend={:<13} frame={:.2}ms shadow={:.2}ms gi={:.2}ms denoise={:.2}ms rv={} vram={:.2}MB luma={:.3} trees={} leaves={} decals={} cm_tiles={} cm_lights={} cm_dT={:.3}C splats={} water_v={}",
            st.index,
            st.name,
            st.rt_backend_used,
            st.total_frame_ms,
            st.rt_shadow_pass_ms,
            st.rt_gi_pass_ms,
            st.denoiser_ms,
            rv_status,
            (st.rt_vram_bytes as f64) / (1024.0 * 1024.0),
            st.hdr_metrics.mean_luma,
            st.flora_trees,
            st.flora_leaf_quads,
            st.matsynth_decals,
            st.causal_matsynth_tiles,
            st.causal_combustion_lights,
            st.causal_radiative_drying_delta,
            st.causal_splats_advected,
            st.neptune_water_vertices,
        );
    }
    println!(
        "Result: all_passed={} | M1={} M2={} M3={}",
        sc.all_passed, sc.m1.passed, sc.m2.passed, sc.m3.passed
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matsynth_causal_tile_height_comes_from_material_height_not_roughness() {
        let layer = MatsynthLayer::from_name("rock_face", 128, 0x50C4_FA99);
        let tile = matsynth_layer_to_causal_tile(
            &layer,
            Vec3::ZERO,
            2.0,
            0,
            ResponseCardId::WetBasalt,
            0,
            0.045,
        );
        let n = layer.material.n;
        let stride = n / MATSYNTH_TILE_DIM;
        let (lo, hi) = layer.material.height.range();
        let span = (hi - lo).max(1e-4);
        let mut differs_from_roughness = false;
        for y in 0..MATSYNTH_TILE_DIM {
            for x in 0..MATSYNTH_TILE_DIM {
                let sx = x * stride + stride / 2;
                let sy = y * stride + stride / 2;
                let height_n = ((layer.material.height.d[sy * n + sx] - lo) / span).clamp(0.0, 1.0);
                let expected = (height_n - 0.5) * 0.045;
                let actual = tile.texels[y * MATSYNTH_TILE_DIM + x].albedo_height[3];
                assert!(
                    (actual - expected).abs() <= 2e-5,
                    "causal tile height at ({x},{y}) must come from Material.height: actual={actual}, expected={expected}, height_n={height_n}"
                );
                let rough_based =
                    (layer.material.rough.d[sy * n + sx].clamp(0.05, 1.0) - 0.5) * 0.045;
                if (rough_based - expected).abs() > 0.002 {
                    differs_from_roughness = true;
                }
            }
        }
        assert!(
            differs_from_roughness,
            "regression fixture must distinguish the old roughness-as-height wiring"
        );
    }

    #[test]
    fn neptune_plunge_pool_uses_gameplay_water_stage_and_wet_support() {
        let world = IslandWorld::new(super::super::types::ISLAND_SEED);
        let time_s = 1.5;
        let focus = Vec2::new(PLUNGE_POOL_POS.x, PLUNGE_POOL_POS.z);
        let (items, water_vertices) = build_neptune_water_items(&world, focus, true, time_s);
        assert_eq!(items.len(), 2);
        assert!(water_vertices > 100);
        let water = &items[0];
        for &index in &water.indices {
            let point = Vec3::from_array(water.vertices[index as usize].position);
            let sample = world.sample_fluid(Vec3::new(point.x, PLUNGE_POOL_POS.y, point.z), time_s);
            assert!(!sample.in_dry_tunnel && sample.depth > 0.008);
            assert!((point.y - sample.height).abs() < 1.0e-5);
        }
        let scene = build_station_causal_matsynth_scene(&world, matsynth_bundle(), focus, false, 3);
        for tile in scene.tiles {
            let center = tile.world_center();
            let half = tile.size_m() * 0.5;
            for offset_x in [-half, 0.0, half] {
                for offset_z in [-half, 0.0, half] {
                    let point =
                        Vec3::new(center.x + offset_x, PLUNGE_POOL_POS.y, center.z + offset_z);
                    assert!(
                        world.sample_fluid(point, time_s).depth <= 0.008,
                        "material tile overlaps the wet surface at {point:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn real_video_flag_parsing_defaults_off_and_respects_boundaries() {
        assert!(!real_video_enabled_from_args([] as [&str; 0]));
        assert!(!real_video_enabled_from_args(["--rt-verify"]));
        assert!(real_video_enabled_from_args(["--real-video"]));
        assert!(real_video_enabled_from_args([
            "--rt-capture",
            "/tmp/out",
            "--real-video",
        ]));
        assert!(real_video_enabled_from_args([
            "--real-video",
            "--rt-capture",
            "/tmp/out",
        ]));
        assert!(!real_video_enabled_from_args([
            "--rt-capture",
            "--real-video",
        ]));
        assert!(!real_video_enabled_from_args([
            "--capture",
            "--real-video",
        ]));
        assert!(!real_video_enabled_from_args(["--", "--real-video"]));
    }

    #[test]
    fn real_video_toggle_and_camera_cut_detection() {
        let mut pipe = RayPipeline::new();
        assert!(!pipe.real_video_post_config().enabled);
        assert!(!apply_real_video_post_config(&mut pipe, false));
        assert!(!pipe.real_video_post_config().enabled);
        assert!(apply_real_video_post_config(&mut pipe, true));
        assert_eq!(
            pipe.real_video_post_config(),
            &RealVideoPostConfig::alpine_cinema()
        );
        assert!(pipe.real_video_post_config().enabled);
        assert!(!apply_real_video_post_config(&mut pipe, false));
        assert!(!pipe.real_video_post_config().enabled);

        let mut cam_a = PerspectiveCamera3D::new(Vec3::new(0.0, 2.0, 0.0), 56.0, 16.0 / 9.0);
        cam_a.look_at(Vec3::new(0.0, 2.0, -10.0), Vec3::Y);
        let mut cam_small_move =
            PerspectiveCamera3D::new(Vec3::new(1.0, 2.0, -1.0), 56.0, 16.0 / 9.0);
        cam_small_move.look_at(Vec3::new(1.0, 2.0, -11.0), Vec3::Y);
        let mut cam_jump = PerspectiveCamera3D::new(Vec3::new(25.0, 2.0, 0.0), 56.0, 16.0 / 9.0);
        cam_jump.look_at(Vec3::new(25.0, 2.0, -10.0), Vec3::Y);
        let mut cam_turn = PerspectiveCamera3D::new(Vec3::new(0.0, 2.0, 0.0), 56.0, 16.0 / 9.0);
        cam_turn.look_at(Vec3::new(0.0, 2.0, 10.0), Vec3::Y);
        assert!(!is_camera_cut(&cam_a, &cam_small_move));
        assert!(is_camera_cut(&cam_a, &cam_jump));
        assert!(is_camera_cut(&cam_a, &cam_turn));

        let runner_off = InteractiveRaysRunner::new_with_real_video(true, false);
        assert!(!runner_off.real_video_enabled());
        let runner_on = InteractiveRaysRunner::new_with_real_video(true, true);
        assert!(runner_on.real_video_enabled());
    }

    #[test]
    fn rays_house_m1_m2_m3_proving_ground_passes_on_metal() {
        let scorecard = execute_proving_ground_with_options(None, 96, 64, false)
            .expect("proving ground runs");
        assert!(!scorecard.real_video_enabled);
        assert!(scorecard.m3.stations.iter().all(|s| !s.real_video_post_active));
        assert!(scorecard.m1.passed, "M1 failed: {:?}", scorecard.m1);
        assert!(scorecard.m2.passed, "M2 failed: {:?}", scorecard.m2);
        assert!(scorecard.m3.passed, "M3 failed: {:?}", scorecard.m3);
        assert!(scorecard.all_passed);
    }

    #[test]
    fn rays_house_m3_real_video_post_chain_runs_on_metal() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        let m3 = run_m3_fernbank_route(&mut device, None, 96, 64, true)
            .expect("M3 real-video route runs");
        assert!(m3.passed, "M3 real-video failed: {:?}", m3);
        assert_eq!(m3.stations.len(), 6);
        assert!(m3.stations.iter().all(|s| s.real_video_enabled));
        if device.is_hardware_accelerated() {
            assert!(
                m3.stations.iter().all(|s| {
                    s.real_video_post_active && s.real_video_output_dims == Some([96, 64])
                }),
                "expected active 96x64 real-video output on all stations: {:?}",
                m3.stations
            );
            assert!(
                m3.stations.iter().skip(1).all(|s| s.real_video_cut_reset),
                "expected camera-cut temporal reset on station transitions"
            );
        }
    }

    #[test]
    fn dream_stack_and_sun_hour_cli_flag_parsing_defaults_and_solar_math() {
        // Defaults remain OFF / None.
        assert!(!dream_stack_enabled_from_args([] as [&str; 0]));
        assert!(!dream_stack_enabled_from_args(["--rt-verify"]));
        assert_eq!(sun_hour_from_args([] as [&str; 0]), None);
        assert_eq!(sun_hour_from_args(["--rt-verify"]), None);

        // Positive flag parsing & value-boundary safety.
        assert!(dream_stack_enabled_from_args(["--dream-stack"]));
        assert!(dream_stack_enabled_from_args([
            "--sun-hour",
            "17.5",
            "--dream-stack",
        ]));
        assert!(!dream_stack_enabled_from_args([
            "--rt-capture",
            "--dream-stack",
        ]));
        assert!(!dream_stack_enabled_from_args(["--", "--dream-stack"]));
        assert!(!real_video_enabled_from_args(["--sun-hour", "--real-video"]));

        assert_eq!(sun_hour_from_args(["--sun-hour", "6.5"]), Some(6.5));
        assert_eq!(sun_hour_from_args(["--sun-hour=12.0"]), Some(12.0));
        assert_eq!(sun_hour_from_args(["--sun-hour", "0.0"]), Some(0.0));
        assert_eq!(sun_hour_from_args(["--sun-hour", "24.0"]), Some(24.0));
        assert_eq!(sun_hour_from_args(["--sun-hour", "-1.0"]), None);
        assert_eq!(sun_hour_from_args(["--sun-hour", "25.0"]), None);
        assert_eq!(sun_hour_from_args(["--sun-hour", "NaN"]), None);
        assert_eq!(sun_hour_from_args(["--", "--sun-hour", "12.0"]), None);
        assert_eq!(
            sun_hour_from_args(["--rt-capture", "--sun-hour", "12.0"]),
            None
        );

        // Physical solar elevation & intensity ordering: Noon > Golden Hour > Night.
        let noon = solar_state_for_hour(12.0);
        let golden = solar_state_for_hour(17.75);
        let night = solar_state_for_hour(1.5);
        assert!(noon.elevation_deg > 50.0);
        assert!(golden.elevation_deg > 0.0 && golden.elevation_deg < noon.elevation_deg);
        assert!(night.elevation_deg < 0.0);
        assert!(noon.sun_intensity > golden.sun_intensity);
        assert!(golden.sun_intensity > night.sun_intensity);
        // Golden hour has warmer R/B ratio than midday zenith.
        let golden_warmth = golden.sun_color[0] / golden.sun_color[2].max(1e-4);
        let noon_warmth = noon.sun_color[0] / noon.sun_color[2].max(1e-4);
        assert!(
            golden_warmth > noon_warmth + 0.5,
            "expected warmer golden-hour tint ({golden_warmth:.2} vs {noon_warmth:.2})"
        );
        for s in [noon, golden, night] {
            assert!(s.dir_to_light.is_finite());
            assert!((s.dir_to_light.length() - 1.0).abs() < 1e-4);
            assert!(s.light_travel_dir.is_finite());
            assert!((s.light_travel_dir.length() - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn dream_stack_hero_sun_hour_scrub_metal_radiance_shift_and_zero_validation_errors() {
        let mut device = WgpuRenderDevice::new_or_fallback();
        if !device.is_hardware_accelerated() {
            return;
        }
        let wdev = device.device().expect("metal device").clone();
        let scope = wdev.push_error_scope(wgpu::ErrorFilter::Validation);

        let world = IslandWorld::new(super::super::types::ISLAND_SEED);
        let flora = flora_cache();
        let matsynth = matsynth_bundle();
        let fprd = trained_fprd_preset();
        let (w, h) = (96u32, 64u32);
        let aspect = (w as f32) / (h as f32);
        let eye = HARBOR_VILLAGE_POS + Vec3::new(36.0, 14.0, -44.0);
        let target = HARBOR_VILLAGE_POS + Vec3::new(-6.0, 2.5, 6.0);
        let mut cam = PerspectiveCamera3D::new(eye, 56.0, aspect);
        cam.near = 0.2;
        cam.far = 650.0;
        cam.look_at(target, Vec3::Y);

        let base_scene = build_station_scene(
            &device,
            None,
            &world,
            flora,
            matsynth,
            &cam,
            target,
            WeatherPreset::CoastalSun,
            false,
            0,
            0.0,
        );

        let mut render_at_hour = |hour: f32, frame_idx: u32| -> (DreamStackTelemetry, [f32; 3]) {
            let mut inp = UnifiedRenderFrameInput::new(w, h, cam);
            inp.draw_items = base_scene.draw_items.clone();
            inp.draw_item_extras = base_scene.draw_extras.clone();
            inp.multimeshes = base_scene.multimeshes.clone();
            inp.lights = base_scene.lights.clone();
            inp.decals = base_scene.decals.clone();
            inp.decal_atlas = base_scene.decal_atlas.clone();
            inp.config = route_ray_pipeline_config(
                RayBackendKind::WgpuRayQuery,
                frame_idx as f32 * 0.5,
                frame_idx,
                false,
                WeatherPreset::CoastalSun,
            );
            inp.config.rays.enable_haar_nrc = true;
            let solar = apply_sun_hour_to_lights_and_config(
                hour,
                false,
                &mut inp.lights,
                &mut inp.config,
            );

            {
                let ray_pipe = device.unified_renderer_mut().ray_pipeline_mut();
                ray_pipe.set_denoiser_weights(&fprd.weights);
                apply_real_video_post_config(ray_pipe, true);
                ray_pipe.reset_temporal_history();
            }

            let out = device
                .render_scene_unified_hdr(&inp)
                .expect("dream-stack hero frame must render cleanly");
            let metrics = summarize_hdr(&out.hdr_rgba32f);
            assert_eq!(
                metrics.non_finite_count, 0,
                "sun_hour={hour} produced non-finite HDR pixels"
            );

            let (mut r_sum, mut g_sum, mut b_sum) = (0.0f64, 0.0f64, 0.0f64);
            let mut n_px = 0usize;
            for px in out.hdr_rgba32f.chunks_exact(4) {
                if px[0].is_finite() && px[1].is_finite() && px[2].is_finite() {
                    r_sum += f64::from(px[0].max(0.0));
                    g_sum += f64::from(px[1].max(0.0));
                    b_sum += f64::from(px[2].max(0.0));
                    n_px += 1;
                }
            }
            let mean_rgb = [
                (r_sum / n_px.max(1) as f64) as f32,
                (g_sum / n_px.max(1) as f64) as f32,
                (b_sum / n_px.max(1) as f64) as f32,
            ];

            let real_video_post_active = device
                .unified_renderer_mut()
                .ray_pipeline()
                .is_some_and(|rp| {
                    rp.real_video_post_config().enabled
                        && rp
                            .real_video_output_texture()
                            .is_some_and(|t| t.width() == w && t.height() == h)
                });
            assert!(
                real_video_post_active,
                "dream-stack must activate real-video alpine_cinema post chain at sun_hour={hour}"
            );

            let (mean_luminance, non_finite_pixels) = hdr_telemetry_metrics(&out.hdr_rgba32f);
            let telemetry = DreamStackTelemetry {
                dream_stack_enabled: true,
                real_video_enabled: true,
                haar_nrc_enabled: inp.config.rays.enable_haar_nrc,
                sun_hour: Some(solar.sun_hour),
                sun_elevation_deg: Some(solar.elevation_deg),
                sun_azimuth_deg: Some(solar.azimuth_deg),
                frame_index: frame_idx,
                total_frame_ms: out.total_frame_ms,
                rt_shadow_pass_ms: out.rt_shadow_pass_ms,
                rt_gi_pass_ms: out.rt_gi_pass_ms,
                denoiser_ms: out.denoiser_ms,
                rt_vram_bytes: out.rt_vram_bytes,
                rt_vram_mib: out.rt_vram_bytes as f64 / (1024.0 * 1024.0),
                real_video_post_active,
                mean_luminance,
                non_finite_pixels,
            };
            let json = serde_json::to_string(&telemetry).expect("telemetry JSON serialize");
            assert!(json.contains("\"dream_stack_enabled\":true"));
            assert!(json.contains("\"haar_nrc_enabled\":true"));
            assert!(json.contains("\"non_finite_pixels\":0"));
            println!("[DreamStackHeroTest] hour={hour:.2} json={json}");
            (telemetry, mean_rgb)
        };

        let (noon_t, noon_rgb) = render_at_hour(12.0, 0);
        let (golden_t, golden_rgb) = render_at_hour(17.75, 1);
        let (night_t, _night_rgb) = render_at_hour(1.5, 2);

        let noon_luma = noon_t.mean_luminance.expect("noon mean_luminance measured");
        let golden_luma = golden_t
            .mean_luminance
            .expect("golden mean_luminance measured");
        let night_luma = night_t
            .mean_luminance
            .expect("night mean_luminance measured");
        assert!(
            noon_luma > night_luma * 1.5,
            "noon ({noon_luma}) must be significantly brighter than night ({night_luma})"
        );
        assert!(
            golden_luma > night_luma * 1.2,
            "golden hour ({golden_luma}) must be brighter than night ({night_luma})"
        );
        let golden_rb = golden_rgb[0] / golden_rgb[2].max(1e-4);
        let noon_rb = noon_rgb[0] / noon_rgb[2].max(1e-4);
        assert!(
            golden_rb > noon_rb,
            "golden hour R/B ({golden_rb:.3}) must be warmer than noon R/B ({noon_rb:.3})"
        );

        let val_err = pollster::block_on(scope.pop());
        assert!(
            val_err.is_none(),
            "dream-stack hero sun-hour scrub produced wgpu validation error: {val_err:?}"
        );
    }

    #[test]
    fn dream_stack_telemetry_emits_null_when_hdr_readback_is_empty() {
        // ZeroCopyGpuOnly frames have an empty hdr_rgba32f buffer -> unmeasured metrics must be None / JSON null.
        let (empty_luma, empty_nf) = hdr_telemetry_metrics(&[]);
        assert_eq!(empty_luma, None);
        assert_eq!(empty_nf, None);
        let unmeasured = DreamStackTelemetry {
            dream_stack_enabled: true,
            real_video_enabled: true,
            haar_nrc_enabled: true,
            sun_hour: Some(12.0),
            sun_elevation_deg: Some(72.0),
            sun_azimuth_deg: Some(180.0),
            frame_index: 0,
            total_frame_ms: 8.5,
            rt_shadow_pass_ms: 0.2,
            rt_gi_pass_ms: 0.4,
            denoiser_ms: 1.1,
            rt_vram_bytes: 1_048_576,
            rt_vram_mib: 1.0,
            real_video_post_active: true,
            mean_luminance: empty_luma,
            non_finite_pixels: empty_nf,
        };
        let json_empty = serde_json::to_string(&unmeasured).expect("serialize unmeasured");
        assert!(
            json_empty.contains("\"mean_luminance\":null")
                && json_empty.contains("\"non_finite_pixels\":null"),
            "empty hdr_rgba32f must serialize as JSON null, got: {json_empty}"
        );

        // Populated HDR buffer reports exact measured luminance and non-finite count.
        let hdr = [0.5_f32, 0.5, 0.5, 1.0, f32::NAN, 0.0, 0.0, 1.0];
        let (meas_luma, meas_nf) = hdr_telemetry_metrics(&hdr);
        assert!(
            meas_luma.is_some_and(|v| (v - 0.25).abs() < 1e-5),
            "expected mean_luma=0.25 across 2 pixels (1 finite @ 0.5 + 1 NaN), got {meas_luma:?}"
        );
        assert_eq!(meas_nf, Some(1));
    }
}
