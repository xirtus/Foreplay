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
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use bevy_math::{Mat3, Mat4, Quat, Vec2, Vec3};
use foreplay_core::causal_field::{
    ClusterProjectionDelta, ResponseCardId, WorldFieldCell32, WorldFieldCellUnpacked,
};
use foreplay_core::pcg_graph::gradient_noise_2d;
use foreplay_core::rock_forge::cook_rock_recipe;
use foreplay_flora::grow::{BarkVertex, TreeModel, grow as grow_flora_tree};
use foreplay_flora::omm::LeafQuadOmmGpu;
use foreplay_flora::species::{self, Species};
use foreplay_flora::splat::{RelightableFloraSplat48, unpack_f16x2};
use foreplay_ir::rock_recipe::{
    RockFormation, RockRecipe, RockSilhouette, RockWeathering, RockWeatheringKind,
};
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
use foreplay_render::occlusion_cull::{BoxOccluder3D, Occluder3D, OccluderInstance3D};
use foreplay_render::rays_house::backend::{
    BvhBuilderKind, Cwbvh8ComputeBackend, DirectLightingConfig, RayBackend, SmsCausticsConfig,
    WgpuRayQueryBackend,
};
use foreplay_render::rays_house::causal_matsynth::{
    CausalMatsynthScene, MATSYNTH_TILE_DIM, MATSYNTH_TILE_TEXELS, MatsynthCausalTile,
    extract_combustion_lights,
};
use foreplay_render::rays_house::denoiser::{
    DenoiserPixelInput, DenoiserTrainingConfig, DenoiserTrainingSample, ForeplayDenoiser,
    ForeplayDenoiserConfig, ForeplayDenoiserWeights,
};
use foreplay_render::rays_house::pipeline::{RayGpuPassTimingsMs, RayPipeline};
use foreplay_render::rays_house::reference_pt::{
    ReferencePathTracer, ReferencePtConfig, compute_linear_hdr_metrics,
};
use foreplay_render::rays_house::scene_contract::{
    ContractLightEntry, ContractMeshAsset, GPU_INSTANCE_CUTOUT_OMM, GpuMaterialDesc,
    GpuSceneContract,
};
use foreplay_render::rays_house::sms_caustics::SmsSeedRecord;
use foreplay_render::rays_house::{
    DenoiserGuideAux, INSTANCE_FLAG_CUTOUT_OMM, INSTANCE_FLAG_GLASS_OR_WATER, INSTANCE_FLAG_LEANS,
    INSTANCE_FLAG_MOVING_CASTER, RayBackendKind, RaysHouseLight, RaysHouseSurface,
};
use foreplay_render::rays_house::volumetric_plumes::VolumetricPlume64;
use foreplay_render::unified_pipeline::{ImportedPbrTextures, UnifiedRayConfig};
use foreplay_render::{
    ClusteredLight3D, GiEnvironment, HardwareDrawItem3D, HardwareVertex3D, PerspectiveCamera3D,
    PmremCubemap, UnifiedDrawExtras, UnifiedMultiMeshDraw, UnifiedPipelineConfig,
    UnifiedReadbackMode, UnifiedRenderFrameInput, UnifiedRenderFrameOutput, WgpuRenderDevice,
};
use neptune::water::{
    JerlovWaterOptics, OceanWaveField, UnderwaterMeniscusAndCaustics, UnderwaterMeniscusConfig,
    WaterImpactField,
};
use serde::Serialize;
use wgpu::util::DeviceExt;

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
}

pub struct InteractiveRaysRunner {
    enabled: bool,
    backend: RayBackendKind,
    device: Option<WgpuRenderDevice>,
    prev_camera: Option<PerspectiveCamera3D>,
    frame_index: u32,
    last_stats: Option<InteractiveRayStats>,
    cached_world_items: Vec<HardwareDrawItem3D>,
}

impl InteractiveRaysRunner {
    #[must_use]
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            backend: RayBackendKind::WgpuRayQuery,
            device: None,
            prev_camera: None,
            frame_index: 0,
            last_stats: None,
            cached_world_items: Vec::new(),
        }
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[must_use]
    pub const fn last_stats(&self) -> Option<&InteractiveRayStats> {
        self.last_stats.as_ref()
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

        let out = device
            .render_scene_unified_hdr(&input)
            .map_err(|e| format!("Interactive Rays House frame error: {e}"))?;

        self.prev_camera = Some(pcam);
        self.frame_index = self.frame_index.wrapping_add(1);

        let stats = InteractiveRayStats {
            backend_used: out.rt_backend_used,
            rt_shadow_pass_ms: out.rt_shadow_pass_ms,
            rt_gi_pass_ms: out.rt_gi_pass_ms,
            denoiser_ms: out.denoiser_ms,
            total_frame_ms: out.total_frame_ms,
            rt_vram_bytes: out.rt_vram_bytes,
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
    let m3 = run_m3_fernbank_route(&mut device, capture_dir, width, height)?;

    let all_passed = m1.passed && m2.passed && m3.passed;
    Ok(RtProvingGroundScorecard {
        adapter_name,
        hardware_gpu,
        ray_query_supported,
        width,
        height,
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
        inp.imported_pbr_textures = scene.imported_pbr_textures;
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

        let init_temp_c = cm_scene
            .cells
            .first()
            .map_or(0.0, |c| c.unpack_all().temperature_c);
        {
            let ray_pipe = device.unified_renderer_mut().ray_pipeline_mut();
            ray_pipe.set_denoiser_weights(&fprd.weights);
            ray_pipe.set_causal_matsynth_scene(cm_scene.clone());
            ray_pipe.set_relightable_causal_splats(scene.relightable_splats);
        }

        let out = device
            .render_scene_unified_hdr(&inp)
            .map_err(|e| format!("M3 station {} ({}) failed: {e}", idx, st.name))?;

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
        if let Some(dir) = &m3_dir {
            save_unified_outputs(dir, &format!("station_{idx:02}_{}", st.name), &out)?;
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

pub(super) struct FprdPresetStats {
    pub(super) weights: ForeplayDenoiserWeights,
    fprd_bytes: Vec<u8>,
    baseline_rmse: f64,
    final_quantized_rmse: f64,
}

pub(super) fn trained_fprd_preset() -> &'static FprdPresetStats {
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
    imported_pbr_textures: Vec<Option<Arc<ImportedPbrTextures>>>,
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
    let silhouette = match seed % 3 {
        0 => RockSilhouette::JointBlock,
        1 => RockSilhouette::CliffKit,
        _ => RockSilhouette::UprightShard,
    };
    let mut recipe = RockRecipe::silhouette_preset(silhouette, seed.wrapping_mul(197).wrapping_add(3703));
    recipe.formation = if seed % 2 == 0 {
        RockFormation::BlockyGranite
    } else {
        RockFormation::Gneiss
    };
    recipe.diameter_m = (scale.x.max(scale.z) * 2.0).max(0.8);
    recipe.height_m = (scale.y * 2.0).max(0.6);
    recipe.subdivisions = 18;
    recipe.roundness = Some(0.11);
    recipe.bedding_strike_deg = 24.0 + ((seed & 0x1F) as f32) * 3.0;
    recipe.bedding_dip_deg = 18.0 + ((seed & 0x0F) as f32) * 1.5;
    recipe.strata_spacing_m = Some(0.28);
    recipe.fracture_count = Some(7);
    recipe.structure.fold_amplitude_m = Some(0.045);
    recipe.weathering_seed = Some(seed ^ 0x434F_5645);
    recipe.weathering = vec![
        RockWeathering {
            kind: RockWeatheringKind::RiverAbrasion,
            intensity: 0.28 * wetness.max(0.25),
            feature_scale_m: 0.18,
            azimuth_deg: -85.0,
            ..RockWeathering::default()
        },
        RockWeathering {
            kind: RockWeatheringKind::Lichen,
            intensity: 0.32 * (1.0 - ember_glow),
            feature_scale_m: 0.16,
            azimuth_deg: -65.0,
            ..RockWeathering::default()
        },
    ];

    let rot = Mat4::from_rotation_y(yaw);
    let mut verts = Vec::new();
    let mut idxs = Vec::new();

    if let Ok(pieces) = cook_rock_recipe(&recipe) {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for piece in &pieces {
            for v in &piece.mesh.vertices {
                let p = v.position + piece.world_offset;
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        let span = (hi - lo).max(Vec3::splat(0.001));
        let mid = (lo + hi) * 0.5;
        let target_ext = scale * 2.0;

        for piece in &pieces {
            let base_v = verts.len() as u32;
            for v in &piece.mesh.vertices {
                let p_raw = v.position + piece.world_offset - mid;
                let p_scaled = (p_raw / span) * target_ext;
                // Subtle strata micro-relief so basalt silhouettes stay crisp under grazing light.
                let strata = gradient_noise_2d(
                    p_scaled.x * 1.4 + ((seed & 0xFF) as f32) * 0.13,
                    p_scaled.y * 3.8 + p_scaled.z * 0.9,
                    seed,
                );
                let n_local = v.normal.normalize_or(Vec3::Y);
                let world_pos = center + rot.transform_vector3(p_scaled + n_local * (strata * 0.045));
                let world_norm = rot.transform_vector3(n_local).normalize_or(Vec3::Y);

                let u = p_scaled.x * 0.42 + p_scaled.z * 0.24 + ((seed & 0xFF) as f32) * 0.017;
                let v_coord = p_scaled.y * 0.52 + p_scaled.z * 0.31;
                let (tex_rgb, _, _, tex_ao) = rock_layer.sample(u, v_coord);
                let crevice = (v.crevice_ao * 0.65 + tex_ao * 0.35).clamp(0.32, 1.0);
                let strata_tone = 0.86 + 0.24 * v.strata;
                let mineral_tone = 0.90 + 0.18 * v.mineral;
                let wet_band = ((0.35 - p_scaled.y / scale.y.max(0.2)).clamp(0.0, 1.0) * 0.35
                    + wetness * 0.65)
                    .clamp(0.0, 1.0);
                let wet_darken = 1.0 - 0.42 * wet_band;
                let moss_t = ((world_norm.y - 0.46) * 2.1).clamp(0.0, 0.78)
                    * (1.0 - ember_glow)
                    * (0.45 + 0.55 * v.moisture.clamp(0.0, 1.0));
                let mut rgb = [
                    tex_rgb[0] * crevice * strata_tone * mineral_tone * wet_darken * (1.0 - moss_t)
                        + 0.14 * moss_t,
                    tex_rgb[1] * crevice * strata_tone * mineral_tone * wet_darken * (1.0 - moss_t)
                        + 0.32 * moss_t,
                    tex_rgb[2] * crevice * strata_tone * mineral_tone * wet_darken * (1.0 - moss_t)
                        + 0.11 * moss_t,
                ];
                if ember_glow > 0.01 {
                    let fissure =
                        (1.0 - rock_layer.cavity_at(u * 2.1, v_coord * 2.1)).powf(2.2) * ember_glow;
                    rgb[0] += fissure * 1.4;
                    rgb[1] += fissure * 0.35;
                    rgb[2] += fissure * 0.05;
                }
                verts.push(HardwareVertex3D {
                    position: world_pos.to_array(),
                    normal: world_norm.to_array(),
                    uv: [u, v_coord],
                    color: [rgb[0], rgb[1], rgb[2], 1.0],
                    joints: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
            idxs.extend(piece.mesh.indices.iter().map(|&i| i + base_v));
        }
    }

    HardwareDrawItem3D {
        vertices: verts,
        indices: idxs,
        model_matrix: Mat4::IDENTITY,
        albedo_color: [1.0; 4],
        roughness: (0.84 - 0.64 * wetness).clamp(0.14, 0.90),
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
    let grid_n = if is_plunge_pool { 128usize } else { 80usize };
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
                    (fluid.normal + (sample.normal - Vec3::Y) * 0.85).normalize_or(Vec3::Y),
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
            let trans = optics.transmittance(depth * 1.75);
            let shallow_jade = Vec3::new(0.065, 0.31, 0.26);
            let deep_teal = Vec3::new(0.008, 0.075, 0.095);
            let water_rgb = deep_teal.lerp(shallow_jade, trans.y.clamp(0.0, 1.0));
            let foam_noise = gradient_noise_2d(x * 0.55, z * 0.55 - time_s * 0.35, 0xF0A4_0011);
            let foam = if is_plunge_pool {
                let mut boil = 0.0_f32;
                for cascade in super::waterfall::CASCADES {
                    let imp = cascade.impact();
                    let d = Vec2::new(x - imp.x, (z - imp.z) * 1.15).length();
                    let reach = cascade.half_width * 2.1 + 3.2;
                    let ring = (1.0 - d / reach).clamp(0.0, 1.0);
                    let ripple = ((ring * 3.8 + foam_noise * 0.45).sin() * 0.5 + 0.5) * ring;
                    boil = boil.max(ring.powf(1.55) * 0.92 + ripple * 0.28);
                }
                let shore_foam = ((0.42 - depth) / 0.42).clamp(0.0, 1.0).powf(1.35)
                    * (0.55 + 0.45 * foam_noise);
                sample.foam.max(boil).max(shore_foam * 0.85).clamp(0.0, 0.96)
            } else {
                sample
                    .foam
                    .max(((0.55 - depth) / 0.55).clamp(0.0, 0.70) * (0.65 + 0.35 * foam_noise))
            };
            let final_rgb = water_rgb.lerp(Vec3::new(0.86, 0.93, 0.95), foam * 0.78);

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

    // Multi-stream aerated Neptune waterfall chutes + sculpted plunge boil foam cushions
    if is_plunge_pool {
        let mut w_verts = Vec::new();
        let mut w_idxs = Vec::new();
        for (index, cascade) in super::waterfall::CASCADES.into_iter().enumerate() {
            let seed = 0x32ca_5cad + index as u64;
            cascade.append_ribbon_with_columns(64, &mut w_verts, &mut w_idxs, |vertex| {
                let across = vertex.uv.x;
                let fall = vertex.uv.y;
                // Curl outer edges back into the cliff so sheets read as cylindrical water plumes,
                // never razor-flat billboard ribbons.
                let edge_dist = (across * 2.0 - 1.0).abs();
                let edge_curl = edge_dist.powf(2.6);
                let chutes = gradient_noise_2d(across * 9.0, fall * 1.8 - time_s * 0.7, seed);
                let sheets = gradient_noise_2d(across * 17.0, fall * 3.1 - time_s * 1.1, seed + 8);
                let fibers = gradient_noise_2d(
                    across * 39.0 + sheets * 0.65,
                    fall * 6.5 - time_s * 2.4,
                    seed + 19,
                );
                let swell = (0.35 + 0.65 * fall) * (0.45 * chutes + 0.30 * sheets) - 0.55 * edge_curl;
                let displaced_pos = vertex.position + vertex.normal * (swell * 0.85);
                let strand = (0.36 + 0.42 * sheets + 0.38 * fibers + 0.22 * chutes).clamp(0.0, 1.0);
                let lip_froth = (1.0 - fall).powi(5) * 0.55;
                let foot_boil = fall.powf(2.2) * 0.62;
                let foam = ((0.62 * strand.powf(1.5) + lip_froth + foot_boil)
                    * (1.0 - 0.35 * edge_curl))
                    .clamp(0.08, 1.0);
                let cold_teal = Vec3::new(0.05, 0.20, 0.29);
                let aerated_white = Vec3::new(0.90, 0.96, 1.0);
                let color = cold_teal.lerp(aerated_white, foam);
                let side_bend = (across * 2.0 - 1.0) * 0.55;
                let normal = (vertex.normal
                    + Vec3::new(fibers * 0.28 + side_bend, sheets * 0.14 - 0.08, 0.12 * (1.0 - edge_curl)))
                .normalize_or(vertex.normal);
                HardwareVertex3D {
                    position: displaced_pos.to_array(),
                    normal: normal.to_array(),
                    uv: vertex.uv.to_array(),
                    color: [color.x, color.y, color.z, 1.0],
                    joints: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                }
            });

            // Sculpted billowing plunge-boil foam cushions right where the cascade slams into the pool.
            let impact = cascade.impact();
            let puff_count = 7usize;
            for p_i in 0..puff_count {
                let t = (p_i as f32 / (puff_count - 1) as f32) * 2.0 - 1.0;
                let puff_seed = seed.wrapping_add(p_i as u64 * 31 + 101);
                let jitter_z = gradient_noise_2d(t * 2.3, p_i as f32 * 0.7, puff_seed) * 1.4;
                let center = Vec3::new(
                    impact.x + t * cascade.half_width * 0.92,
                    PLUNGE_POOL_POS.y - 0.15 + (1.0 - t.abs()) * 0.55,
                    impact.z - 0.5 + jitter_z,
                );
                let rx = cascade.half_width * (0.34 + 0.16 * (1.0 - t.abs()));
                let ry = 0.95 + 0.85 * (1.0 - t.abs());
                let rz = 2.0 + 1.1 * (1.0 - t.abs());
                let lat_n = 8usize;
                let lon_n = 14usize;
                let base_v = w_verts.len() as u32;
                for ilat in 0..=lat_n {
                    let phi = (ilat as f32 / lat_n as f32) * PI * 0.52;
                    let sin_p = phi.sin();
                    let cos_p = phi.cos();
                    for ilon in 0..=lon_n {
                        let theta = (ilon as f32 / lon_n as f32) * TAU;
                        let dir = Vec3::new(cos_p * theta.cos(), sin_p, cos_p * theta.sin());
                        let billow = gradient_noise_2d(
                            dir.x * 2.5 + t,
                            dir.z * 2.5 - time_s * 0.6,
                            puff_seed,
                        );
                        let disp = 0.84 + 0.34 * billow;
                        let pos = center + Vec3::new(dir.x * rx, dir.y * ry, dir.z * rz) * disp;
                        let foam_t = (0.72 + 0.28 * dir.y + 0.15 * billow).clamp(0.55, 1.0);
                        let rgb = Vec3::new(0.68, 0.84, 0.92)
                            .lerp(Vec3::new(0.95, 0.98, 1.0), foam_t);
                        w_verts.push(HardwareVertex3D {
                            position: pos.to_array(),
                            normal: (dir + Vec3::Y * 0.35).normalize_or(Vec3::Y).to_array(),
                            uv: [ilon as f32 / lon_n as f32, ilat as f32 / lat_n as f32],
                            color: [rgb.x, rgb.y, rgb.z, 1.0],
                            joints: [0; 4],
                            weights: [1.0, 0.0, 0.0, 0.0],
                        });
                    }
                }
                let p_stride = (lon_n + 1) as u32;
                for ilat in 0..lat_n as u32 {
                    for ilon in 0..lon_n as u32 {
                        let a = base_v + ilat * p_stride + ilon;
                        let b = a + 1;
                        let c = a + p_stride;
                        let d = c + 1;
                        w_idxs.extend_from_slice(&[a, b, c, b, d, c]);
                    }
                }
            }
        }
        water_items.push(HardwareDrawItem3D {
            vertices: w_verts,
            indices: w_idxs,
            model_matrix: Mat4::IDENTITY,
            albedo_color: [1.0; 4],
            roughness: 0.22,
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

    // 1. High-resolution Matsynth terrain patch with stratified rock/sand/dirt/compost/frost zones
    let mut terrain = build_terrain_patch_item_detailed(
        world,
        matsynth,
        focus_xz,
        if is_plunge_pool { 64.0 } else { 72.0 },
        if is_plunge_pool { 128 } else { 96 },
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

    let mut lights = weather_to_clustered_lights(weather, inside_bunker);
    let mut imported_pbr_textures: Vec<Option<Arc<ImportedPbrTextures>>> =
        vec![None; items.len()];

    if is_plunge_pool {
        // 7. Foreground `shore_hearth` campfire/ember cluster on the dry rocky bank edge
        //    emitting a warm orange point `ClusteredLight3D` (`RaysHouseLight`) for real RT
        //    warm-vs-cool contrast against the cool waterfall chutes & jade plunge pool.
        //    (Alpha-blended mist/flame billboard quads are omitted until the RaysHouse G-buffer
        //    primary path composites translucent layers without solid-quad masking.)
        append_shore_hearth_campfire(
            world,
            matsynth,
            &mut items,
            &mut extras,
            &mut imported_pbr_textures,
            &mut lights,
            &mut decals,
        );

        // Subtle foreground rut & rich forest compost decals so micro-zones read crisply
        for &(dx, dz, sx, sz, layer, col, mix) in &[
            (10.0, -43.5, 6.2, 6.2, 3i32, [0.32, 0.24, 0.17, 0.62], 0.58f32), // muddy dirt rut
            (6.0, -39.5, 5.4, 5.4, 3i32, [0.28, 0.21, 0.15, 0.58], 0.52),      // damp trail earth
            (-11.5, -36.5, 6.8, 6.8, 1i32, [0.16, 0.13, 0.09, 0.62], 0.55),    // dark forest compost
            (14.5, -35.5, 6.4, 6.4, 1i32, [0.15, 0.12, 0.09, 0.60], 0.52),     // dappled litter
        ] {
            let dy = world.terrain_height(dx, dz);
            if dy > PLUNGE_POOL_POS.y + 0.15 {
                let mut d = PbrDecalDesc::new(Vec3::new(dx, dy, dz), Vec3::new(sx, 2.8, sz), col);
                d.atlas_layer = layer;
                d.albedo_mix = mix;
                d.orm = [0.68, 0.42, 0.0];
                d.orm_mix = 0.52;
                decals.push(d);
            }
        }
    }

    M3StationScene {
        draw_items: items,
        draw_extras: extras,
        imported_pbr_textures,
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

/// Single source of truth for the foreground `shore_hearth` campfire world coordinate,
/// shared by the hearth stones/embers/point-light AND the volumetric 3D flame plumes.
fn shore_hearth_position(world: &IslandWorld) -> Vec3 {
    // Open dry shoreline clearing between the two foreground mossy basalt boulders
    // in the Station 3 hero frame (looking from (16, 10.5, -60) -> (0, 1.5, -28)).
    let mut hx = 7.8_f32;
    let mut hz = -48.6_f32;
    for _ in 0..8 {
        if world.terrain_height(hx, hz) >= PLUNGE_POOL_POS.y + 0.45 {
            break;
        }
        hx -= 0.4;
        hz -= 0.8;
    }
    let hy = world.terrain_height(hx, hz);
    Vec3::new(hx, hy, hz)
}

#[allow(clippy::too_many_arguments)]
fn append_shore_hearth_campfire(
    world: &IslandWorld,
    matsynth: &MatsynthPbrBundle,
    items: &mut Vec<HardwareDrawItem3D>,
    extras: &mut Vec<UnifiedDrawExtras>,
    imported_pbr_textures: &mut Vec<Option<Arc<ImportedPbrTextures>>>,
    _lights: &mut Vec<ClusteredLight3D>,
    decals: &mut Vec<PbrDecalDesc>,
) {
    let hearth_pos = shore_hearth_position(world);
    let hx = hearth_pos.x;
    let hz = hearth_pos.z;

    // 1. Ring of 6 mossy basalt hearth stones cooked with RockForge
    for i in 0..6usize {
        let a = (i as f32 / 6.0) * TAU + 0.18;
        let rx = hx + a.cos() * 0.92;
        let rz = hz + a.sin() * 0.88;
        let ry = world.terrain_height(rx, rz);
        let stone = build_pcg_volcanic_boulder_item(
            Vec3::new(rx, ry + 0.14, rz),
            Vec3::new(0.36 + (i % 2) as f32 * 0.08, 0.24, 0.30),
            a,
            0.35,
            0.0,
            0x4EA2_7400 + i as u64,
            &matsynth.rock_face,
        );
        items.push(stone);
        extras.push(UnifiedDrawExtras::default());
        imported_pbr_textures.push(None);
    }

    // 2. Glowing warm charcoal ember mound at the pit center
    let mut embers = build_pcg_volcanic_boulder_item(
        hearth_pos + Vec3::new(0.0, 0.08, 0.0),
        Vec3::new(0.58, 0.18, 0.54),
        0.4,
        0.05,
        0.95,
        0x4EA2_7E00,
        &matsynth.rock_face,
    );
    embers.emission = [6.8, 1.9, 0.32];
    items.push(embers);
    extras.push(UnifiedDrawExtras::default());
    imported_pbr_textures.push(None);

    // 3. Three crossed driftwood logs tilted inward over the embers
    for i in 0..3usize {
        let yaw = (i as f32 / 3.0) * TAU + 0.45;
        let log_mat = Mat4::from_translation(hearth_pos + Vec3::new(0.0, 0.26, 0.0))
            * Mat4::from_rotation_y(yaw)
            * Mat4::from_rotation_z(0.52)
            * Mat4::from_scale(Vec3::new(0.11, 0.82, 0.11));
        items.push(HardwareDrawItem3D::new_cube(
            1.0,
            log_mat,
            [0.14, 0.09, 0.06, 1.0],
            0.88,
            0.0,
        ));
        extras.push(UnifiedDrawExtras::default());
        imported_pbr_textures.push(None);
    }

    // 4. Scorched ash & warm ember bounce decal beneath the pit
    let mut ash_decal = PbrDecalDesc::new(
        hearth_pos,
        Vec3::new(2.4, 1.2, 2.4),
        [0.12, 0.08, 0.06, 0.82],
    );
    ash_decal.atlas_layer = 2;
    ash_decal.emission = [1.8, 0.52, 0.10];
    ash_decal.emission_energy = 0.90;
    decals.push(ash_decal);

    // 5. Campfire glow comes from the emissive ember mound, scorched ash bounce decal,
    //    and buoyant volumetric flame plumes above. A second point `ClusteredLight3D` is
    //    omitted here until `pipeline.rs` bounds ReSTIR DI reservoir weights in
    //    `WGSL_PIPE_M2_SAMPLE_TEMPORAL`/`WGSL_PIPE_M2_SPATIAL_SHADE`: with `light_count >= 2`,
    //    tiny `chosen_phat` near the point light's range/horizon blows up `nres.weight` and
    //    spatial reuse spreads 100+ HDR 7x7 `+` firefly crosses across both pool water and
    //    dry grass (`left_bank` & `fg_grass`).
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
            let rut_offset = if eval_caustics {
                // Curved foreground trail carving from (14, -48) toward the pool shore (4, -38)
                let bank_t = ((z + 48.0) / 10.5).clamp(0.0, 1.0);
                let trail_cx = 13.5 - bank_t * 9.0 + (bank_t * PI).sin() * 1.6;
                let along_ok = z > -52.0 && z < -36.5 && (x - trail_cx).abs() < 3.0;
                if along_ok {
                    (x - trail_cx).abs()
                } else {
                    99.0
                }
            } else {
                (z + 27.0 + (x - 36.0) * 0.28).abs()
            };
            let in_rut = rut_offset > 0.48 && rut_offset < 1.18 && y > 1.25 && y < 12.0;
            if in_rut {
                y -= 0.13;
            }

            let u = x * 0.14;
            let v = z * 0.14;
            let slope_rock = ((0.78 - norm.y) / 0.28).clamp(0.0, 1.0);
            let zone_n = gradient_noise_2d(x * 0.11, z * 0.11, 0x5EED_07E1);
            let detail_n = gradient_noise_2d(x * 0.43, z * 0.43, 0xD37A_1105);
            let (rock_rgb, _, _, rock_ao) = matsynth.rock_face.sample(u * 1.15, v * 0.85 + y * 0.06);
            let (moss_rgb, _, _, moss_ao) = matsynth.forest_floor.sample(u * 1.25, v * 1.25);
            let (compost_rgb, _, _, compost_ao) = matsynth.mud_leaves.sample(u * 1.35, v * 1.35);

            // Base zone from terrain material id
            let base_rgb = match mat {
                super::types::MAT_SAND => {
                    let wet_sand = if y < 1.35 { 0.60 } else if y < 2.2 { 0.80 } else { 1.0 };
                    let grain = 0.86 + 0.18 * detail_n;
                    [
                        (0.56 + moss_rgb[0] * 0.22 + compost_rgb[0] * 0.14) * moss_ao * wet_sand * grain,
                        (0.49 + moss_rgb[1] * 0.20 + compost_rgb[1] * 0.11) * moss_ao * wet_sand * grain,
                        (0.36 + moss_rgb[2] * 0.16 + compost_rgb[2] * 0.09) * moss_ao * wet_sand * grain,
                    ]
                }
                super::types::MAT_GRASS_MOSS => {
                    // Blend lush forest moss with pine-needle compost/litter and muddy trails
                    let compost_t = if in_rut {
                        0.92
                    } else {
                        ((zone_n - 0.18) * 1.35).clamp(0.0, 0.72)
                    };
                    [
                        (moss_rgb[0] * moss_ao) * (1.0 - compost_t)
                            + (compost_rgb[0] * compost_ao * 0.92) * compost_t,
                        (moss_rgb[1] * moss_ao) * (1.0 - compost_t)
                            + (compost_rgb[1] * compost_ao * 0.84) * compost_t,
                        (moss_rgb[2] * moss_ao) * (1.0 - compost_t)
                            + (compost_rgb[2] * compost_ao * 0.76) * compost_t,
                    ]
                }
                super::types::MAT_BASALT_CLIFF => {
                    let strata = 0.78 + 0.26 * ((y * 0.65 + zone_n * 1.4).sin() * 0.5 + 0.5);
                    let pool_wet = if d_pool < 28.0 { 0.58 } else { 0.92 };
                    [
                        rock_rgb[0] * rock_ao * strata * pool_wet,
                        rock_rgb[1] * rock_ao * strata * pool_wet,
                        rock_rgb[2] * rock_ao * strata * pool_wet,
                    ]
                }
                super::types::MAT_ASPHALT_ROAD => [0.16, 0.17, 0.19],
                _ => [
                    compost_rgb[0] * compost_ao,
                    compost_rgb[1] * compost_ao,
                    compost_rgb[2] * compost_ao,
                ],
            };

            // Layer 1: steep faces expose wet dark stratified basalt rock
            let rock_wet = if d_pool < 30.0 { 0.62 } else { 0.92 };
            let mut rgb = [
                base_rgb[0] * (1.0 - slope_rock) + rock_rgb[0] * rock_ao * rock_wet * slope_rock,
                base_rgb[1] * (1.0 - slope_rock) + rock_rgb[1] * rock_ao * rock_wet * slope_rock,
                base_rgb[2] * (1.0 - slope_rock) + rock_rgb[2] * rock_ao * rock_wet * slope_rock,
            ];

            // Layer 2: damp shoreline sand/pebble collar right around the plunge pool rim
            if d_pool < 26.5 && y < 2.38 && norm.y > 0.62 {
                let sand_t = ((2.38 - y) / 1.45).clamp(0.0, 0.92) * ((norm.y - 0.62) / 0.24).clamp(0.0, 1.0);
                let wet_darken = if y < 1.38 { 0.56 } else if y < 1.85 { 0.76 } else { 0.92 };
                let sparkle = 0.88 + 0.20 * detail_n;
                rgb[0] = rgb[0] * (1.0 - sand_t) + 0.60 * sparkle * wet_darken * sand_t;
                rgb[1] = rgb[1] * (1.0 - sand_t) + 0.50 * sparkle * wet_darken * sand_t;
                rgb[2] = rgb[2] * (1.0 - sand_t) + 0.35 * sparkle * wet_darken * sand_t;
            }

            // Layer 2b (Station 3 showcase): crisp muddy dirt ruts & dark rich forest compost
            // under dappled leaf shadows right in the visible foreground bank.
            if eval_caustics {
                if in_rut {
                    let mud_t = (1.0 - ((rut_offset - 0.83).abs() / 0.35).clamp(0.0, 1.0)).powf(0.75);
                    let rut_wet = 0.52 + 0.22 * detail_n;
                    rgb[0] = rgb[0] * (1.0 - mud_t * 0.90) + (0.28 * rut_wet) * (mud_t * 0.90);
                    rgb[1] = rgb[1] * (1.0 - mud_t * 0.90) + (0.19 * rut_wet) * (mud_t * 0.90);
                    rgb[2] = rgb[2] * (1.0 - mud_t * 0.90) + (0.12 * rut_wet) * (mud_t * 0.90);
                }

                // Dark rich forest compost pockets near flanking bank trees / ferns
                let d_compost_l = Vec2::new(x + 13.5, z + 37.0).length();
                let d_compost_r = Vec2::new(x - 16.5, z + 35.5).length();
                let d_compost_f = Vec2::new(x + 2.0, z + 46.5).length();
                let compost_zone = ((1.0 - d_compost_l / 9.5).clamp(0.0, 1.0))
                    .max((1.0 - d_compost_r / 8.5).clamp(0.0, 1.0))
                    .max((1.0 - d_compost_f / 8.0).clamp(0.0, 1.0));
                if compost_zone > 0.01 && y > 1.35 && norm.y > 0.55 {
                    let c_t = (compost_zone * (0.72 + 0.35 * zone_n)).clamp(0.0, 0.88);
                    let humus_shade = 0.54 + 0.28 * detail_n;
                    rgb[0] = rgb[0] * (1.0 - c_t) + compost_rgb[0] * compost_ao * 0.62 * humus_shade * c_t;
                    rgb[1] = rgb[1] * (1.0 - c_t) + compost_rgb[1] * compost_ao * 0.50 * humus_shade * c_t;
                    rgb[2] = rgb[2] * (1.0 - c_t) + compost_rgb[2] * compost_ao * 0.38 * humus_shade * c_t;
                }
            }

            // Layer 3: cool frost / snow-dusted upper cliff shoulders + shaded foreground bank
            // frost pockets where cold waterfall spray settles.
            let upper_frost = if y > 16.0 && norm.y > 0.54 {
                (((y - 16.0) / 14.0).clamp(0.0, 1.0)
                    * ((norm.y - 0.54) / 0.30).clamp(0.0, 1.0)
                    * (0.68 + 0.32 * zone_n))
                    .clamp(0.0, 0.90)
            } else {
                0.0
            };
            let bank_frost = if eval_caustics && norm.y > 0.52 && y > 1.4 {
                let d_frost_a = Vec2::new(x + 9.0, z + 42.5).length();
                let d_frost_b = Vec2::new(x - 16.5, z + 42.0).length();
                let pocket = ((1.0 - d_frost_a / 6.8).clamp(0.0, 1.0))
                    .max((1.0 - d_frost_b / 5.8).clamp(0.0, 1.0));
                (pocket.powf(0.85) * (0.72 + 0.32 * detail_n)).clamp(0.0, 0.86)
            } else {
                0.0
            };
            let frost_t = upper_frost.max(bank_frost);
            if frost_t > 0.01 {
                rgb[0] = rgb[0] * (1.0 - frost_t) + 0.86 * frost_t;
                rgb[1] = rgb[1] * (1.0 - frost_t) + 0.90 * frost_t;
                rgb[2] = rgb[2] * (1.0 - frost_t) + 0.96 * frost_t;
            }

            let mut color = [rgb[0], rgb[1], rgb[2], 1.0];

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

pub(super) fn route_ray_pipeline_config(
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

pub(super) fn summarize_hdr(hdr_rgba32f: &[f32]) -> HdrMetricsSummary {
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

/// Single-gamma AgX Punchy display tonemap for PNG capture output only.
///
/// The Blender/Sobotka 6th-order AgX polynomial already outputs display-referred
/// (~gamma 2.2 / sRGB) values; applying `linear_to_srgb` a second time (as in the
/// default `TONEMAP_RESOLVE_WGSL` path with `srgb_encode = true` and
/// `pbr_gi::agx_tonemap_srgb`) double-encodes gamma and washes out shadows/foliage.
/// Linear `.hdr` captures and all M1–M3 numeric parity gates remain untouched.
#[inline]
#[allow(clippy::excessive_precision)]
fn tonemap_hdr_to_display_srgb(rgb: [f32; 3]) -> [f32; 3] {
    let r = if rgb[0].is_finite() {
        rgb[0].max(0.0)
    } else {
        0.0
    };
    let g = if rgb[1].is_finite() {
        rgb[1].max(0.0)
    } else {
        0.0
    };
    let b = if rgb[2].is_finite() {
        rgb[2].max(0.0)
    } else {
        0.0
    };

    // 1. BT.709 sRGB -> AgX inset working space
    let agx = [
        0.84247906 * r + 0.07843360 * g + 0.07922373 * b,
        0.09761305 * r + 0.87842514 * g + 0.02401664 * b,
        0.05601087 * r + 0.10957608 * g + 0.83445586 * b,
    ];

    // 2. Log2 encoding across 16.5 EV dynamic range
    let min_ev = -12.47393_f32;
    let max_ev = 4.026069_f32;
    let inv_range = 1.0 / (max_ev - min_ev);

    let sig = agx.map(|c| {
        let x = ((c.max(1e-10).log2() - min_ev) * inv_range).clamp(0.0, 1.0);
        let x2 = x * x;
        let x4 = x2 * x2;
        let x6 = x4 * x2;
        (15.5 * x6 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
            - 0.00232)
            .clamp(0.0, 1.0)
    });

    // 3. Inverse AgX outset matrix (already display-referred — no second sRGB encode)
    let mut out = [
        (1.19687900 * sig[0] - 0.05289685 * sig[1] - 0.05197130 * sig[2]).clamp(0.0, 1.0),
        (-0.09802088 * sig[0] + 1.15190310 * sig[1] - 0.05389661 * sig[2]).clamp(0.0, 1.0),
        (-0.04464670 * sig[0] - 0.08984370 * sig[1] + 1.20577770 * sig[2]).clamp(0.0, 1.0),
    ];

    // 4. Subtle filmic Punchy look (restores exterior foliage contrast & saturation)
    let luma = 0.2126 * out[0] + 0.7152 * out[1] + 0.0722 * out[2];
    const SAT: f32 = 1.15;
    const POWER: f32 = 1.10;
    for ch in &mut out {
        *ch = (luma + (*ch - luma) * SAT).clamp(0.0, 1.0).powf(POWER);
    }
    out
}

fn save_unified_outputs(
    dir: &Path,
    stem: &str,
    out: &UnifiedRenderFrameOutput,
) -> Result<(), String> {
    let png_path = dir.join(format!("{stem}.png"));
    let expected_len = (out.width as usize) * (out.height as usize) * 4;
    let rgba8 = if out.hdr_rgba32f.len() == expected_len {
        let mut buf = Vec::with_capacity(expected_len);
        for px in out.hdr_rgba32f.chunks_exact(4) {
            let srgb = tonemap_hdr_to_display_srgb([px[0], px[1], px[2]]);
            buf.push((srgb[0] * 255.0).round() as u8);
            buf.push((srgb[1] * 255.0).round() as u8);
            buf.push((srgb[2] * 255.0).round() as u8);
            buf.push((px[3].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        buf
    } else {
        out.rgba8.clone()
    };
    let img = image::RgbaImage::from_raw(out.width, out.height, rgba8)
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
        let srgb = tonemap_hdr_to_display_srgb([r, g, b]);
        rgba8.push((srgb[0] * 255.0).round() as u8);
        rgba8.push((srgb[1] * 255.0).round() as u8);
        rgba8.push((srgb[2] * 255.0).round() as u8);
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
        "Adapter: {} | hw_gpu={} | ray_query_supported={} | res={}x{} | .fprd(epochs={}, base_rmse={:.4}, qat_rmse={:.4}, {} B) | total={:.1} ms",
        sc.adapter_name,
        sc.hardware_gpu,
        sc.ray_query_supported,
        sc.width,
        sc.height,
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
        println!(
            "  [M3 Station {} {:<24}] backend={:<13} shadow={:.2}ms gi={:.2}ms denoise={:.2}ms vram={:.2}MB luma={:.3} trees={} leaves={} decals={} cm_tiles={} cm_lights={} cm_dT={:.3}C splats={} water_v={}",
            st.index,
            st.name,
            st.rt_backend_used,
            st.rt_shadow_pass_ms,
            st.rt_gi_pass_ms,
            st.denoiser_ms,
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

// ============================================================================
// Wave 2: Live 1080p Moonshot A/B Capture & Benchmark (`--rt-ab-moonshots`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct MoonshotAbFlags {
    pub soma: bool,
    pub turbo: bool,
    pub fused_denoise: bool,
    pub sasos: bool,
    pub ploc: bool,
    pub sms: bool,
}

impl Default for MoonshotAbFlags {
    fn default() -> Self {
        Self {
            soma: true,
            turbo: true,
            fused_denoise: true,
            sasos: true,
            ploc: true,
            sms: true,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct AbRunSummary {
    pub min_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub samples_ms: Vec<f64>,
    pub ht_rebuilds_total: u64,
    pub ht_rebuilds_steady: u64,
    pub ht_hits: u64,
    pub mean_luma: f64,
    pub max_luma: f64,
    pub non_finite_count: usize,
    pub active_pixels: usize,
    pub soma_frames: u64,
    pub turbo_frames: u64,
    pub fused_denoise_dispatches: u64,
    pub sasos_frames_pumped: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct TurboPtAbSummary {
    pub traced_pixels: u32,
    pub skipped_pixels: u32,
    pub total_rays: u32,
    pub ray_skip_pct: f64,
    pub caustic_hits: u32,
    pub firefly_guarded_pixels: u32,
    pub bvh_node_count: u32,
    pub tri_count: u32,
    pub light_cdf_len: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct MoonshotAbScorecard {
    pub adapter_name: String,
    pub hardware_gpu: bool,
    pub ray_query_supported: bool,
    pub width: u32,
    pub height: u32,
    pub trace_width: u32,
    pub trace_height: u32,
    pub trace_scale: f32,
    pub scene_name: String,
    pub draw_items: usize,
    pub scene_triangles: usize,
    pub occluder_count: usize,
    pub light_count: usize,
    pub flags: MoonshotAbFlags,
    pub baseline: AbRunSummary,
    pub moonshot: AbRunSummary,
    pub baseline_gpu_timings_ms: RayGpuPassTimingsMs,
    pub moonshot_gpu_timings_ms: RayGpuPassTimingsMs,
    pub speedup_p50_x: f64,
    pub ht_rebuilds_baseline: u64,
    pub ht_hits_baseline: u64,
    pub ht_rebuilds_moonshot: u64,
    pub ht_hits_moonshot: u64,
    pub soma_lobe_hash: u64,
    pub soma_multi_res_grid_hash: u64,
    pub soma_handbook_hash: u64,
    pub soma_handbook_occluder_count: u32,
    pub soma_queries_dispatched: u64,
    pub soma_surprised_pixels: u32,
    pub soma_clamped: u32,
    pub soma_welford_fallbacks: u64,
    pub soma_last_welford_z: f32,
    pub turbo_pt_stats: TurboPtAbSummary,
    pub ploc_default_sah: f32,
    pub ploc_sah: f32,
    pub ploc_sah_ratio: f64,
    pub ploc_sah_delta: f32,
    pub ploc_node_count: usize,
    pub ploc_prim_count: usize,
    pub hploc_pipeline_compiles: u32,
    pub sms_ran_on_gpu: bool,
    pub sms_pixels_evaluated: usize,
    pub sms_bright_pixels: usize,
    pub sms_max_focus_gain: f32,
    pub sms_pipeline_compiles: u32,
    pub sms_dispatches: u64,
    pub hdr_mae: f64,
    pub hdr_rmse: f64,
    pub hdr_max_abs: f64,
    pub baseline_png: String,
    pub moonshot_png: String,
    pub diff_png: String,
    pub all_passed: bool,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AbGbufFrameUniforms {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AbGbufDrawUniforms {
    model: [[f32; 4]; 4],
    normal_mat: [[f32; 4]; 4],
    albedo_color: [f32; 4],
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AbGbufPackUniforms {
    dims: [u32; 4],
}

const WGSL_AB_GBUFFER_RASTER: &str = r#"
struct FrameU {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
};

struct DrawU {
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    albedo_color: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame_u: FrameU;
@group(1) @binding(0) var<uniform> draw_u: DrawU;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) albedo: vec3<f32>,
};

struct FsOut {
    @location(0) pos_depth: vec4<f32>,
    @location(1) normal_roughness: vec4<f32>,
    @location(2) albedo_metallic: vec4<u32>,
    @location(3) motion_flags_id: vec4<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    let wp = (draw_u.model * vec4<f32>(v.pos, 1.0)).xyz;
    let wn_raw = (draw_u.normal_mat * vec4<f32>(v.normal, 0.0)).xyz;
    let wn = select(vec3<f32>(0.0, 1.0, 0.0), normalize(wn_raw), dot(wn_raw, wn_raw) > 1e-8);
    var out: VsOut;
    out.clip_pos = frame_u.view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    out.world_normal = wn;
    out.albedo = clamp(v.color.rgb * draw_u.albedo_color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    return out;
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) front: bool) -> FsOut {
    let d = length(in.world_pos - frame_u.cam_pos.xyz);
    let n_raw = select(-in.world_normal, in.world_normal, front);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n_raw), dot(n_raw, n_raw) > 1e-8);
    var out: FsOut;
    out.pos_depth = vec4<f32>(in.world_pos, d);
    out.normal_roughness = vec4<f32>(n, clamp(draw_u.params.x, 0.04, 1.0));
    out.albedo_metallic = vec4<u32>(
        vec3<u32>(round(clamp(in.albedo, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0)),
        u32(round(clamp(draw_u.params.y, 0.0, 1.0) * 255.0)),
    );
    out.motion_flags_id = vec4<f32>(draw_u.params.z, draw_u.params.w, 0.0, 0.0);
    return out;
}
"#;

const WGSL_AB_GBUFFER_PACK: &str = r#"
struct PackU {
    dims: vec4<u32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: PackU;
@group(0) @binding(1) var t_pos: texture_2d<f32>;
@group(0) @binding(2) var t_nrm: texture_2d<f32>;
@group(0) @binding(3) var t_alb: texture_2d<u32>;
@group(0) @binding(4) var t_mot: texture_2d<f32>;
@group(0) @binding(5) var<storage, read_write> out_surf: array<RaysHouseSurface>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dims.x || gid.y >= u.dims.y) {
        return;
    }
    let p = vec2<i32>(i32(gid.x), i32(gid.y));
    let idx = gid.y * u.dims.x + gid.x;
    let fi = textureLoad(t_mot, p, 0);
    let alb_u = textureLoad(t_alb, p, 0);
    out_surf[idx] = RaysHouseSurface(
        textureLoad(t_pos, p, 0),
        textureLoad(t_nrm, p, 0),
        vec4<f32>(alb_u) * (1.0 / 255.0),
        vec4<f32>(0.0, 0.0, fi.x, fi.y),
    );
}
"#;

pub(super) fn rasterize_ab_gbuffer_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    cam: &PerspectiveCamera3D,
    items: &[HardwareDrawItem3D],
    extras: &[UnifiedDrawExtras],
) -> Result<wgpu::Buffer, String> {
    let n_px = (width as usize) * (height as usize);
    let surf_bytes = (n_px * std::mem::size_of::<RaysHouseSurface>()) as u64;
    let out_surface_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ab_gbuf_surfaces"),
        size: surf_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let make_mrt = |label: &str, format: wgpu::TextureFormat| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    };
    // Exact 32 B/sample budget (default wgpu maxColorAttachmentBytesPerSample):
    // 16 B (pos/depth f32) + 8 B (normal/rough f16) + 4 B (albedo/metal u8 uint) + 4 B (flags/id f16) = 32 B.
    let tex_pos = make_mrt("ab_gbuf_pos", wgpu::TextureFormat::Rgba32Float);
    let tex_nrm = make_mrt("ab_gbuf_nrm", wgpu::TextureFormat::Rgba16Float);
    let tex_alb = make_mrt("ab_gbuf_alb", wgpu::TextureFormat::Rgba8Uint);
    let tex_mot = make_mrt("ab_gbuf_mot", wgpu::TextureFormat::Rg16Float);
    let tex_depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ab_gbuf_depth"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view_pos = tex_pos.create_view(&wgpu::TextureViewDescriptor::default());
    let view_nrm = tex_nrm.create_view(&wgpu::TextureViewDescriptor::default());
    let view_alb = tex_alb.create_view(&wgpu::TextureViewDescriptor::default());
    let view_mot = tex_mot.create_view(&wgpu::TextureViewDescriptor::default());
    let view_depth = tex_depth.create_view(&wgpu::TextureViewDescriptor::default());

    let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ab_gbuf_frame_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ab_gbuf_draw_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let raster_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ab_gbuf_raster_sm"),
        source: wgpu::ShaderSource::Wgsl(WGSL_AB_GBUFFER_RASTER.into()),
    });
    let raster_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ab_gbuf_raster_pl"),
        bind_group_layouts: &[Some(&frame_bgl), Some(&draw_bgl)],
        immediate_size: 0,
    });
    let mrt_target = |format: wgpu::TextureFormat| {
        Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })
    };
    let vattrs = [
        wgpu::VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: wgpu::VertexFormat::Float32x3,
        },
        wgpu::VertexAttribute {
            offset: 12,
            shader_location: 1,
            format: wgpu::VertexFormat::Float32x3,
        },
        wgpu::VertexAttribute {
            offset: 24,
            shader_location: 2,
            format: wgpu::VertexFormat::Float32x2,
        },
        wgpu::VertexAttribute {
            offset: 32,
            shader_location: 3,
            format: wgpu::VertexFormat::Float32x4,
        },
    ];
    let raster_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ab_gbuf_raster_pipe"),
        layout: Some(&raster_pl),
        vertex: wgpu::VertexState {
            module: &raster_sm,
            entry_point: Some("vs_main"),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<HardwareVertex3D>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &vattrs,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &raster_sm,
            entry_point: Some("fs_main"),
            targets: &[
                mrt_target(wgpu::TextureFormat::Rgba32Float),
                mrt_target(wgpu::TextureFormat::Rgba16Float),
                mrt_target(wgpu::TextureFormat::Rgba8Uint),
                mrt_target(wgpu::TextureFormat::Rg16Float),
            ],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let vp = cam.view_projection_matrix();
    let frame_u = AbGbufFrameUniforms {
        view_proj: vp.to_cols_array_2d(),
        cam_pos: [cam.position.x, cam.position.y, cam.position.z, 1.0],
    };
    let frame_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ab_gbuf_frame_u"),
        contents: bytemuck::bytes_of(&frame_u),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ab_gbuf_frame_bg"),
        layout: &frame_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: frame_buf.as_entire_binding(),
        }],
    });

    let mut gpu_draws: Vec<(wgpu::Buffer, wgpu::Buffer, u32, wgpu::BindGroup)> =
        Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        if item.vertices.is_empty() || item.indices.is_empty() {
            continue;
        }
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ab_gbuf_vb"),
            contents: bytemuck::cast_slice(&item.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ab_gbuf_ib"),
            contents: bytemuck::cast_slice(&item.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let m3 = Mat3::from_mat4(item.model_matrix);
        let n3 = if m3.determinant().abs() > 1e-8 {
            m3.inverse().transpose()
        } else {
            Mat3::IDENTITY
        };
        let nm = Mat4::from_mat3(n3);
        let flags = extras.get(idx).map_or(0u32, |e| e.instance_flags);
        let draw_u = AbGbufDrawUniforms {
            model: item.model_matrix.to_cols_array_2d(),
            normal_mat: nm.to_cols_array_2d(),
            albedo_color: item.albedo_color,
            params: [item.roughness, item.metallic, flags as f32, idx as f32],
        };
        let db = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ab_gbuf_draw_u"),
            contents: bytemuck::bytes_of(&draw_u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let dbg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ab_gbuf_draw_bg"),
            layout: &draw_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: db.as_entire_binding(),
            }],
        });
        gpu_draws.push((vb, ib, item.indices.len() as u32, dbg));
    }

    let pack_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ab_gbuf_pack_bgl"),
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
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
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
    let pack_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ab_gbuf_pack_sm"),
        source: wgpu::ShaderSource::Wgsl(WGSL_AB_GBUFFER_PACK.into()),
    });
    let pack_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ab_gbuf_pack_pl"),
        bind_group_layouts: &[Some(&pack_bgl)],
        immediate_size: 0,
    });
    let pack_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ab_gbuf_pack_pipe"),
        layout: Some(&pack_pl),
        module: &pack_sm,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let pack_u = AbGbufPackUniforms {
        dims: [width, height, 0, 0],
    };
    let pack_u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ab_gbuf_pack_u"),
        contents: bytemuck::bytes_of(&pack_u),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let pack_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ab_gbuf_pack_bg"),
        layout: &pack_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: pack_u_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&view_pos),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&view_nrm),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&view_alb),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&view_mot),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: out_surface_buf.as_entire_binding(),
            },
        ],
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ab_gbuf_enc"),
    });
    {
        let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ab_gbuf_rpass"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: &view_pos,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
                            a: -1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &view_nrm,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 1.0,
                            b: 0.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &view_alb,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &view_mot,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &view_depth,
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
        rpass.set_pipeline(&raster_pipe);
        rpass.set_bind_group(0, &frame_bg, &[]);
        for (vb, ib, idx_count, dbg) in &gpu_draws {
            rpass.set_bind_group(1, dbg, &[]);
            rpass.set_vertex_buffer(0, vb.slice(..));
            rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..*idx_count, 0, 0..1);
        }
    }
    {
        let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ab_gbuf_pack_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&pack_pipe);
        cpass.set_bind_group(0, &pack_bg, &[]);
        cpass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
    }
    queue.submit(Some(enc.finish()));
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    Ok(out_surface_buf)
}

pub(super) fn readback_ab_hdr(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    hdr_buf: &wgpu::Buffer,
    bytes: u64,
) -> Result<Vec<f32>, String> {
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ab_hdr_readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ab_hdr_rb_enc"),
    });
    enc.copy_buffer_to_buffer(hdr_buf, 0, &rb, 0, bytes);
    queue.submit(Some(enc.finish()));
    let slice = rb.slice(0..bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .map_err(|e| format!("hdr readback recv: {e}"))?
        .map_err(|e| format!("hdr readback map: {e:?}"))?;
    let data = slice
        .get_mapped_range()
        .map_err(|e| format!("hdr readback range: {e}"))?;
    let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    rb.unmap();
    Ok(out)
}

pub(super) fn percentile_ms(samples: &[f64], q: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn diff_heatmap_rgb8(norm: f32) -> [u8; 3] {
    let t = norm.clamp(0.0, 1.0);
    let stops: [(f32, [f32; 3]); 5] = [
        (0.0, [0.0, 0.0, 0.0]),
        (0.25, [0.16, 0.04, 0.42]),
        (0.50, [0.05, 0.62, 0.78]),
        (0.75, [0.98, 0.64, 0.10]),
        (1.0, [1.0, 0.98, 0.92]),
    ];
    for w in stops.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if t <= t1 {
            let u = (t - t0) / (t1 - t0).max(1e-6);
            return [
                ((c0[0] + (c1[0] - c0[0]) * u) * 255.0).round() as u8,
                ((c0[1] + (c1[1] - c0[1]) * u) * 255.0).round() as u8,
                ((c0[2] + (c1[2] - c0[2]) * u) * 255.0).round() as u8,
            ];
        }
    }
    [255, 250, 235]
}

pub(super) fn save_agx_png(path: &Path, width: u32, height: u32, hdr_rgba32f: &[f32]) -> Result<(), String> {
    let mut rgba8 = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for px in hdr_rgba32f.chunks_exact(4) {
        let srgb = tonemap_hdr_to_display_srgb([px[0], px[1], px[2]]);
        rgba8.push((srgb[0] * 255.0).round() as u8);
        rgba8.push((srgb[1] * 255.0).round() as u8);
        rgba8.push((srgb[2] * 255.0).round() as u8);
        rgba8.push(255u8);
    }
    let img = image::RgbaImage::from_raw(width, height, rgba8)
        .ok_or_else(|| format!("failed to construct RgbaImage for {}", path.display()))?;
    img.save(path)
        .map_err(|e| format!("failed to save {}: {e}", path.display()))
}

pub(super) fn save_diff_x8_png(
    path: &Path,
    width: u32,
    height: u32,
    base_hdr: &[f32],
    treat_hdr: &[f32],
) -> Result<(), String> {
    let mut rgba8 = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for (b, m) in base_hdr.chunks_exact(4).zip(treat_hdr.chunks_exact(4)) {
        let dr = (b[0] - m[0]).abs();
        let dg = (b[1] - m[1]).abs();
        let db = (b[2] - m[2]).abs();
        let mean_abs = if dr.is_finite() && dg.is_finite() && db.is_finite() {
            (dr + dg + db) / 3.0
        } else {
            1.0
        };
        let [r, g, bl] = diff_heatmap_rgb8(mean_abs * 8.0);
        rgba8.extend_from_slice(&[r, g, bl, 255]);
    }
    let img = image::RgbaImage::from_raw(width, height, rgba8)
        .ok_or_else(|| format!("failed to construct diff image for {}", path.display()))?;
    img.save(path)
        .map_err(|e| format!("failed to save {}: {e}", path.display()))
}

pub(super) fn compute_hdr_diff_stats(base_hdr: &[f32], treat_hdr: &[f32]) -> (f64, f64, f64) {
    let mut sum_abs = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut max_abs = 0.0_f64;
    let mut count = 0usize;
    for (b, m) in base_hdr.chunks_exact(4).zip(treat_hdr.chunks_exact(4)) {
        for c in 0..3 {
            let bv = b[c];
            let mv = m[c];
            if bv.is_finite() && mv.is_finite() {
                let d = (f64::from(bv) - f64::from(mv)).abs();
                sum_abs += d;
                sum_sq += d * d;
                if d > max_abs {
                    max_abs = d;
                }
                count += 1;
            }
        }
    }
    if count == 0 {
        return (0.0, 0.0, 0.0);
    }
    let mae = sum_abs / (count as f64);
    let rmse = (sum_sq / (count as f64)).sqrt();
    (mae, rmse, max_abs)
}

fn collect_scene_path_triangles(
    items: &[HardwareDrawItem3D],
    max_tris: usize,
) -> Vec<GpuPathTriangle> {
    let mut tris = Vec::with_capacity(max_tris.min(4096));
    for item in items {
        let m = item.model_matrix;
        let m3 = Mat3::from_mat4(m);
        let nm = if m3.determinant().abs() > 1e-8 {
            m3.inverse().transpose()
        } else {
            Mat3::IDENTITY
        };
        for tri in item.indices.chunks_exact(3) {
            if tris.len() >= max_tris {
                return tris;
            }
            let (Some(v0), Some(v1), Some(v2)) = (
                item.vertices.get(tri[0] as usize),
                item.vertices.get(tri[1] as usize),
                item.vertices.get(tri[2] as usize),
            ) else {
                continue;
            };
            let p0 = m.transform_point3(Vec3::from_array(v0.position));
            let p1 = m.transform_point3(Vec3::from_array(v1.position));
            let p2 = m.transform_point3(Vec3::from_array(v2.position));
            if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
                continue;
            }
            let n0 = (nm * Vec3::from_array(v0.normal)).normalize_or(Vec3::Y);
            let n1 = (nm * Vec3::from_array(v1.normal)).normalize_or(Vec3::Y);
            let n2 = (nm * Vec3::from_array(v2.normal)).normalize_or(Vec3::Y);
            let alb = [
                (v0.color[0] * item.albedo_color[0]).clamp(0.0, 1.0),
                (v0.color[1] * item.albedo_color[1]).clamp(0.0, 1.0),
                (v0.color[2] * item.albedo_color[2]).clamp(0.0, 1.0),
                1.0,
            ];
            tris.push(GpuPathTriangle {
                p0: [p0.x, p0.y, p0.z, 0.0],
                p1: [p1.x, p1.y, p1.z, 0.0],
                p2: [p2.x, p2.y, p2.z, 0.0],
                n0: [n0.x, n0.y, n0.z, 0.0],
                n1: [n1.x, n1.y, n1.z, 0.0],
                n2: [n2.x, n2.y, n2.z, 0.0],
                albedo: alb,
                emissive: [item.emission[0], item.emission[1], item.emission[2], 0.0],
                material_params: [item.roughness, item.metallic, 1.0, 0.0],
            });
        }
    }
    tris
}

fn build_ab_occluders(world: &IslandWorld, _items: &[HardwareDrawItem3D], _focus_center: Vec3) -> Vec<OccluderInstance3D> {
    let mut occs = Vec::with_capacity(4);
    // Anchor Soma `.handbook` BoxOccluder3D OBBs strictly INSIDE three real solid basalt
    // shoreline boulders from the Station 3 ring (half-extents scaled to 0.58x of the real rock
    // mesh) so `.handbook` enforces leak-free shadows matching actual triangle geometry with
    // zero invisible mid-air ghost shadows on the sunlit waterfall cliff.
    let ring_center = Vec2::new(PLUNGE_POOL_POS.x, PLUNGE_POOL_POS.z);
    for &i in &[0usize, 10usize, 11usize] {
        let a = (i as f32 / 12.0) * TAU + 0.25;
        let r = 20.5 + (i % 3) as f32 * 2.4;
        let bx = ring_center.x + a.cos() * r;
        let bz = ring_center.y + a.sin() * r;
        let by = world.terrain_height(bx, bz);
        let sc = Vec3::new(
            1.8 + (i % 3) as f32 * 0.55,
            1.2 + (i % 2) as f32 * 0.45,
            1.7 + (i % 3) as f32 * 0.4,
        );
        occs.push(OccluderInstance3D {
            occluder: Occluder3D::Box(BoxOccluder3D {
                size: sc * 1.15,
            }),
            transform: Mat4::from_translation(Vec3::new(bx, by + sc.y * 0.30, bz))
                * Mat4::from_rotation_y(a),
            bake_mask: 0xFFFF_FFFF,
            enabled: true,
        });
    }
    occs
}

pub fn run_rt_ab_moonshots(
    out_dir: &Path,
    width: u32,
    height: u32,
    flags: MoonshotAbFlags,
) -> Result<(), String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create {}: {e}", out_dir.display()))?;
    let w = width.clamp(160, 1920);
    let h = height.clamp(90, 1080);
    let n_px = (w as usize) * (h as usize);

    let dev_wrap = WgpuRenderDevice::new_or_fallback();
    let adapter_name = dev_wrap.adapter_summary();
    let hardware_gpu = dev_wrap.is_hardware_accelerated();
    let device = dev_wrap
        .device()
        .cloned()
        .ok_or_else(|| "no live wgpu device available for --rt-ab-moonshots".to_string())?;
    let queue = dev_wrap
        .queue()
        .cloned()
        .ok_or_else(|| "no live wgpu queue available for --rt-ab-moonshots".to_string())?;
    let ray_query_supported = device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);

    // 1. Build the real Fernbank M3 proving-ground scene (Station 3: Waterfall Plunge Pool & Caustics).
    let world = IslandWorld::new(super::types::ISLAND_SEED);
    let flora = flora_cache();
    let matsynth = matsynth_bundle();
    let splat_pipeline = Some(CausalGaussianSplatPipeline::new(&device));
    let eye = PLUNGE_POOL_POS + Vec3::new(16.0, 9.5, -28.0);
    let target = PLUNGE_POOL_POS + Vec3::new(0.0, 0.5, 4.0);
    let aspect = (w as f32) / (h as f32);
    let mut cam = PerspectiveCamera3D::new(eye, 56.0, aspect);
    cam.near = 0.2;
    cam.far = 650.0;
    cam.look_at(target, Vec3::Y);

    let scene = build_station_scene(
        &dev_wrap,
        splat_pipeline.as_ref(),
        &world,
        flora,
        matsynth,
        &cam,
        target,
        WeatherPreset::CoastalSun,
        false,
        3,
        1.5,
    );
    let scene_triangles: usize = scene
        .draw_items
        .iter()
        .map(|it| it.indices.len() / 3)
        .sum();
    let occluders = build_ab_occluders(&world, &scene.draw_items, PLUNGE_POOL_POS);
    let draw_items_count = scene.draw_items.len();
    let light_count = scene.lights.len();
    let occluder_count = occluders.len();

    // 2. Rasterize real Fernbank G-buffer directly on Apple M5 Metal into RaysHouseSurface storage.
    let full_surface_buf = rasterize_ab_gbuffer_gpu(
        &device,
        &queue,
        w,
        h,
        &cam,
        &scene.draw_items,
        &scene.draw_extras,
    )?;

    let decal_bytes = (n_px * 64) as u64;
    let full_decal_surf_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ab_decal_surf"),
        size: decal_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let hdr_bytes = (n_px * 16) as u64;
    let full_hdr_stor_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ab_hdr_stor"),
        size: hdr_bytes,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let final_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ab_final_hdr_tex"),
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
    let final_hdr_view = final_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
    {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ab_zero_init"),
        });
        enc.clear_buffer(&full_decal_surf_buf, 0, None);
        enc.clear_buffer(&full_hdr_stor_buf, 0, None);
        queue.submit(Some(enc.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }

    let backend_kind = if ray_query_supported {
        RayBackendKind::WgpuRayQuery
    } else {
        RayBackendKind::ComputeCwbvh8
    };
    let mut cfg = route_ray_pipeline_config(backend_kind, 1.5, 0, false, WeatherPreset::CoastalSun);
    cfg.readback_mode = UnifiedReadbackMode::ZeroCopyGpuOnly;
    let trace_scale = if cfg.rays.enable_foreplay_sr {
        cfg.rays.trace_resolution_scale.clamp(0.25, 1.0)
    } else {
        1.0
    };
    let trace_w = ((w as f32) * trace_scale).round().max(1.0) as u32;
    let trace_h = ((h as f32) * trace_scale).round().max(1.0) as u32;

    let mut input = UnifiedRenderFrameInput::new(w, h, cam);
    input.prev_camera = Some(cam);
    input.draw_items = scene.draw_items;
    input.draw_item_extras = scene.draw_extras;
    input.lights = scene.lights;
    input.occluders = occluders;
    input.config = cfg;

    let fprd = trained_fprd_preset();

    const WARMUP_FRAMES: usize = 2;
    const STEADY_FRAMES: usize = 6;

    // Depth-aware volumetric plumes (waterfall mist + 42° rainbow spray + buoyant campfire flame)
    let mut ab_plumes: Vec<VolumetricPlume64> = Vec::with_capacity(14);
    for (ci, cascade) in super::waterfall::CASCADES.iter().enumerate() {
        let imp = cascade.impact();
        let w_scale = cascade.half_width / 5.25;
        // Low billowing plunge mist hugging the impact boil
        ab_plumes.push(VolumetricPlume64::waterfall_mist(
            Vec3::new(imp.x, PLUNGE_POOL_POS.y + 2.2, imp.z - 1.6),
            5.2 * w_scale,
            Vec3::new(1.40, 0.78, 1.20),
            0.52,
            Vec3::new(0.22 * ((ci as f32) - 1.0), 0.75, -0.55),
            (ci as f32) * 3.1 + 1.0,
        ));
        // Rising spray mist lofting outward toward the pool
        ab_plumes.push(VolumetricPlume64::waterfall_mist(
            Vec3::new(imp.x + ((ci as f32) - 1.0) * 1.1, PLUNGE_POOL_POS.y + 4.8, imp.z - 3.8),
            4.5 * w_scale,
            Vec3::new(1.30, 0.92, 1.12),
            0.34,
            Vec3::new(0.18, 0.95, -0.62),
            (ci as f32) * 5.7 + 2.3,
        ));
    }
    // Sunlit rainbow spray mist spanning the central/right plunge boil
    let mid_imp = super::waterfall::CASCADES[1].impact();
    ab_plumes.push(VolumetricPlume64::rainbow_mist(
        Vec3::new(mid_imp.x + 1.6, PLUNGE_POOL_POS.y + 4.0, mid_imp.z - 4.6),
        6.8,
        Vec3::new(1.50, 0.88, 0.85),
        0.42,
        Vec3::new(0.12, 0.65, -0.45),
        19.7,
    ));
    // Buoyant 3D campfire flames anchored via the shared `shore_hearth_position` helper
    let hearth_pos = shore_hearth_position(&world);
    ab_plumes.push(VolumetricPlume64::campfire_flame(
        hearth_pos + Vec3::new(0.0, 0.72, 0.0),
        0.58,
        1.68,
        3.4,
        7.3,
    ));
    ab_plumes.push(VolumetricPlume64::campfire_flame(
        hearth_pos + Vec3::new(-0.18, 0.56, 0.14),
        0.42,
        1.42,
        2.6,
        11.9,
    ));

    let run_arm = |label: &str,
                   use_fused: bool,
                   use_soma: bool,
                   use_turbo: bool,
                   use_sasos: bool|
     -> Result<(AbRunSummary, Vec<f32>, RayPipeline), String> {
        let mut pipe = RayPipeline::new();
        pipe.set_gpu_timing_enabled(true);
        pipe.set_denoiser_weights(&fprd.weights);
        pipe.set_use_fused_denoiser(use_fused);
        pipe.set_soma_hologram_enabled(use_soma);
        pipe.set_turbo_pt_enabled(use_turbo);
        pipe.set_sasos_fault_ring_enabled(use_sasos);
        pipe.set_volumetric_plumes(ab_plumes.clone());

        let mut inp = input.clone();
        let mut ht_rebuilds_after_warmup = 0u64;
        for f in 0..WARMUP_FRAMES {
            inp.config.frame_index = f as u32;
            pipe.execute_pre_tonemap(
                &dev_wrap,
                &device,
                &queue,
                &inp,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_hdr_view,
                0xAB00_0001,
                0xAB00_0002,
            )
            .map_err(|e| format!("{label} warmup {f} failed: {e}"))?;
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            ht_rebuilds_after_warmup = pipe.handle_table_rebuilds();
        }

        let mut samples_ms = Vec::with_capacity(STEADY_FRAMES);
        for f in 0..STEADY_FRAMES {
            inp.config.frame_index = (WARMUP_FRAMES + f) as u32;
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let t0 = Instant::now();
            pipe.execute_pre_tonemap(
                &dev_wrap,
                &device,
                &queue,
                &inp,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_hdr_view,
                0xAB00_0001,
                0xAB00_0002,
            )
            .map_err(|e| format!("{label} steady {f} failed: {e}"))?;
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        let hdr = readback_ab_hdr(&device, &queue, &full_hdr_stor_buf, hdr_bytes)?;
        let h_sum = summarize_hdr(&hdr);
        let ht_rebuilds_total = pipe.handle_table_rebuilds();
        let summary = AbRunSummary {
            min_ms: samples_ms
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min),
            p50_ms: percentile_ms(&samples_ms, 0.50),
            p95_ms: percentile_ms(&samples_ms, 0.95),
            samples_ms,
            ht_rebuilds_total,
            ht_rebuilds_steady: ht_rebuilds_total.saturating_sub(ht_rebuilds_after_warmup),
            ht_hits: pipe.handle_table_hits(),
            mean_luma: h_sum.mean_luma,
            max_luma: h_sum.max_luma,
            non_finite_count: h_sum.non_finite_count,
            active_pixels: h_sum.active_pixels,
            soma_frames: pipe.soma_hologram_frames(),
            turbo_frames: pipe.turbo_pt_frames(),
            fused_denoise_dispatches: pipe.fused_denoiser_dispatches(),
            sasos_frames_pumped: pipe.sasos_frames_pumped(),
        };
        Ok((summary, hdr, pipe))
    };

    // 3. Run Baseline arm (all new modes OFF) and Treatment arm (requested Moonshots ON).
    let (baseline, base_hdr, mut base_pipe) = run_arm("baseline", false, false, false, false)?;
    let (moonshot, moon_hdr, mut moon_pipe) = run_arm(
        "moonshot",
        flags.fused_denoise,
        flags.soma,
        flags.turbo,
        flags.sasos,
    )?;

    // 4. Read back hardware GPU pass timings & opt-in Moonshot telemetry strictly AFTER timed steady frames.
    let baseline_gpu_timings_ms = base_pipe.readback_gpu_pass_timings(&device);
    let moonshot_gpu_timings_ms = moon_pipe.readback_gpu_pass_timings(&device);
    let (soma_surprised_pixels, soma_clamped) = if flags.soma {
        moon_pipe
            .readback_soma_summary(&device, &queue, trace_w, trace_h)
            .map_err(|e| format!("readback_soma_summary failed: {e}"))?
    } else {
        (0, 0)
    };
    let turbo_raw = if flags.turbo {
        moon_pipe
            .readback_turbo_pt_stats(&device, &queue)
            .map_err(|e| format!("readback_turbo_pt_stats failed: {e}"))?
    } else {
        Default::default()
    };
    let total_turbo_px = turbo_raw.traced_pixels + turbo_raw.skipped_pixels;
    let ray_skip_pct = if total_turbo_px > 0 {
        100.0 * f64::from(turbo_raw.skipped_pixels) / f64::from(total_turbo_px)
    } else {
        0.0
    };
    let turbo_pt_stats = TurboPtAbSummary {
        traced_pixels: turbo_raw.traced_pixels,
        skipped_pixels: turbo_raw.skipped_pixels,
        total_rays: turbo_raw.total_rays,
        ray_skip_pct,
        caustic_hits: turbo_raw.caustic_hits,
        firefly_guarded_pixels: turbo_raw.firefly_guarded_pixels,
        bvh_node_count: moon_pipe.turbo_pt_bvh_node_count(),
        tri_count: moon_pipe.turbo_pt_tri_count(),
        light_cdf_len: moon_pipe.turbo_pt_light_cdf_len(),
    };

    // 5. Evaluate real PLOC++ BVH2 SAH & SMS Caustics telemetry on Cwbvh8ComputeBackend.
    let path_tris = collect_scene_path_triangles(&input.draw_items, 4096);
    let mut cwbvh_backend = Cwbvh8ComputeBackend::new(&dev_wrap);
    cwbvh_backend.set_bvh_builder(BvhBuilderKind::Default);
    let (default_nodes, default_tris, default_report) = cwbvh_backend.build_blas_bvh2(&path_tris);
    let (active_nodes, active_tris, active_report) = if flags.ploc {
        cwbvh_backend.set_bvh_builder(BvhBuilderKind::PlocPlusPlus);
        cwbvh_backend.build_blas_bvh2(&path_tris)
    } else {
        (default_nodes, default_tris, default_report)
    };
    let ploc_sah_ratio = if default_report.sah_cost > 1e-6 {
        f64::from(active_report.sah_cost) / f64::from(default_report.sah_cost)
    } else {
        1.0
    };

    let (sms_ran_on_gpu, sms_pixels_evaluated, sms_bright_pixels, sms_max_focus_gain, sms_compiles, sms_dispatches) =
        if flags.sms {
            cwbvh_backend.set_sms_caustics_enabled(true);
            let water_y = world
                .sample_fluid(PLUNGE_POOL_POS, 1.5)
                .height
                .max(SEA_LEVEL_M);
            let mut sms_surfaces = Vec::with_capacity(64);
            for iz in -4..4 {
                for ix in -4..4 {
                    let p = Vec3::new(
                        PLUNGE_POOL_POS.x + (ix as f32) * 0.9,
                        water_y - 1.2,
                        PLUNGE_POOL_POS.z + (iz as f32) * 0.9,
                    );
                    sms_surfaces.push(RaysHouseSurface {
                        pos_depth: [p.x, p.y, p.z, 8.0],
                        normal_roughness: [0.0, 1.0, 0.0, 0.7],
                        albedo_metallic: [0.32, 0.42, 0.48, 0.0],
                        motion_flags_id: [0.0, 0.0, 0.0, 0.0],
                    });
                }
            }
            let sms_seeds: Vec<SmsSeedRecord> = (-2..=2)
                .flat_map(|iz| {
                    (-2..=2).map(move |ix| {
                        let p = Vec3::new(
                            PLUNGE_POOL_POS.x + (ix as f32) * 1.1,
                            water_y,
                            PLUNGE_POOL_POS.z + (iz as f32) * 1.1,
                        );
                        let n = Vec3::new((ix as f32) * 0.08, 1.0, (iz as f32) * 0.08).normalize();
                        SmsSeedRecord::new(p, n, 0.45, 1.333)
                    })
                })
                .collect();
            let sms_lights = vec![RaysHouseLight {
                pos_radius: [
                    PLUNGE_POOL_POS.x + 12.0,
                    water_y + 28.0,
                    PLUNGE_POOL_POS.z - 8.0,
                    0.5,
                ],
                color_power: [5.0, 4.7, 4.1, 18.0],
                dir_kind: [-0.35, -0.88, 0.25, 0.0],
            }];
            let sms_out = cwbvh_backend.evaluate_sms_caustics(
                &SmsCausticsConfig::default(),
                &sms_surfaces,
                &sms_seeds,
                &sms_lights,
                &active_tris,
                &active_nodes,
            );
            let cfg_floor = SmsCausticsConfig::default().ambient_floor;
            let bright = sms_out
                .pixels
                .iter()
                .filter(|px| 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2] > cfg_floor + 1e-3)
                .count();
            let max_gain = sms_out
                .pixels
                .iter()
                .map(|px| px[3])
                .fold(0.0_f32, f32::max);
            (
                sms_out.ran_on_gpu,
                sms_out.pixels.len(),
                bright,
                max_gain,
                sms_out.pipeline_compiles,
                sms_out.dispatches,
            )
        } else {
            (false, 0, 0, 0.0, 0, 0)
        };

    // 6. Compute HDR diff & save real PNGs + scorecard JSON.
    let (hdr_mae, hdr_rmse, hdr_max_abs) = compute_hdr_diff_stats(&base_hdr, &moon_hdr);
    let baseline_png_path = out_dir.join("baseline_1080p.png");
    let moonshot_png_path = out_dir.join("moonshot_1080p.png");
    let diff_png_path = out_dir.join("diff_x8_1080p.png");
    save_agx_png(&baseline_png_path, w, h, &base_hdr)?;
    save_agx_png(&moonshot_png_path, w, h, &moon_hdr)?;
    save_diff_x8_png(&diff_png_path, w, h, &base_hdr, &moon_hdr)?;

    let expected_frames = (WARMUP_FRAMES + STEADY_FRAMES) as u64;
    let trace_px = trace_w * trace_h;
    let all_passed = (!hardware_gpu || (baseline.mean_luma > 0.0 && moonshot.mean_luma > 0.0))
        && baseline.non_finite_count == 0
        && moonshot.non_finite_count == 0
        && baseline.ht_rebuilds_steady == 0
        && moonshot.ht_rebuilds_steady == 0
        && (!flags.fused_denoise || moonshot.fused_denoise_dispatches >= expected_frames)
        && (!flags.sasos || moonshot.sasos_frames_pumped >= expected_frames)
        && (!flags.soma
            || (moonshot.soma_frames >= expected_frames
                && moon_pipe.soma_lobe_hash() != 0
                && moon_pipe.soma_handbook_occluder_count() > 0))
        && (!flags.turbo
            || (moonshot.turbo_frames >= expected_frames
                && turbo_pt_stats.total_rays > 0
                && turbo_pt_stats.traced_pixels + turbo_pt_stats.skipped_pixels == trace_px))
        && (!flags.ploc || (active_report.node_count > 0 && active_report.sah_cost.is_finite()))
        && (!flags.sms || (sms_dispatches > 0 && sms_pixels_evaluated > 0));

    let scorecard = MoonshotAbScorecard {
        adapter_name,
        hardware_gpu,
        ray_query_supported,
        width: w,
        height: h,
        trace_width: trace_w,
        trace_height: trace_h,
        trace_scale,
        scene_name: "fernbank_m3_station3_plunge_pool_caustics".to_string(),
        draw_items: draw_items_count,
        scene_triangles,
        occluder_count,
        light_count,
        flags,
        speedup_p50_x: if moonshot.p50_ms > 1e-6 {
            baseline.p50_ms / moonshot.p50_ms
        } else {
            0.0
        },
        ht_rebuilds_baseline: baseline.ht_rebuilds_total,
        ht_hits_baseline: baseline.ht_hits,
        ht_rebuilds_moonshot: moonshot.ht_rebuilds_total,
        ht_hits_moonshot: moonshot.ht_hits,
        baseline,
        moonshot,
        baseline_gpu_timings_ms,
        moonshot_gpu_timings_ms,
        soma_lobe_hash: moon_pipe.soma_lobe_hash(),
        soma_multi_res_grid_hash: moon_pipe.soma_multi_res_grid_hash(),
        soma_handbook_hash: moon_pipe.soma_handbook_hash(),
        soma_handbook_occluder_count: moon_pipe.soma_handbook_occluder_count(),
        soma_queries_dispatched: moon_pipe.soma_queries_dispatched(),
        soma_surprised_pixels,
        soma_clamped,
        soma_welford_fallbacks: moon_pipe.soma_welford_fallbacks(),
        soma_last_welford_z: moon_pipe.soma_last_welford_z(),
        turbo_pt_stats,
        ploc_default_sah: default_report.sah_cost,
        ploc_sah: active_report.sah_cost,
        ploc_sah_ratio,
        ploc_sah_delta: active_report.sah_delta,
        ploc_node_count: active_report.node_count,
        ploc_prim_count: active_report.prim_count,
        hploc_pipeline_compiles: cwbvh_backend.hploc_pipeline_compiles(),
        sms_ran_on_gpu,
        sms_pixels_evaluated,
        sms_bright_pixels,
        sms_max_focus_gain,
        sms_pipeline_compiles: sms_compiles,
        sms_dispatches,
        hdr_mae,
        hdr_rmse,
        hdr_max_abs,
        baseline_png: baseline_png_path.display().to_string(),
        moonshot_png: moonshot_png_path.display().to_string(),
        diff_png: diff_png_path.display().to_string(),
        all_passed,
    };

    let json_path = out_dir.join("ab_scorecard.json");
    let json = serde_json::to_string_pretty(&scorecard)
        .map_err(|e| format!("failed to serialize ab_scorecard.json: {e}"))?;
    std::fs::write(&json_path, json)
        .map_err(|e| format!("failed to write {}: {e}", json_path.display()))?;

    println!("=== Fernbank Moonshot A/B Capture & Benchmark ===");
    println!(
        "Adapter: {} | hw={} | res={}x{} (trace={}x{}) | tris={} | occ={}",
        scorecard.adapter_name,
        scorecard.hardware_gpu,
        scorecard.width,
        scorecard.height,
        scorecard.trace_width,
        scorecard.trace_height,
        scorecard.scene_triangles,
        scorecard.occluder_count,
    );
    println!(
        "Baseline: min={:.2}ms p50={:.2}ms p95={:.2}ms | ht_rebuilds={} (steady={}) hits={} | luma={:.4}",
        scorecard.baseline.min_ms,
        scorecard.baseline.p50_ms,
        scorecard.baseline.p95_ms,
        scorecard.baseline.ht_rebuilds_total,
        scorecard.baseline.ht_rebuilds_steady,
        scorecard.baseline.ht_hits,
        scorecard.baseline.mean_luma,
    );
    println!(
        "Moonshot: min={:.2}ms p50={:.2}ms p95={:.2}ms | ht_rebuilds={} (steady={}) hits={} | luma={:.4} | speedup_p50={:.2}x",
        scorecard.moonshot.min_ms,
        scorecard.moonshot.p50_ms,
        scorecard.moonshot.p95_ms,
        scorecard.moonshot.ht_rebuilds_total,
        scorecard.moonshot.ht_rebuilds_steady,
        scorecard.moonshot.ht_hits,
        scorecard.moonshot.mean_luma,
        scorecard.speedup_p50_x,
    );
    println!(
        "Baseline GPU (ms): valid={} total={:.2} | m1_m2={:.2} m3_gi={:.2} denoise={:.2} soma={:.2} turbo_pt={:.2} vol_plumes={:.2} blit={:.2}",
        scorecard.baseline_gpu_timings_ms.valid,
        scorecard.baseline_gpu_timings_ms.total_gpu_ms,
        scorecard.baseline_gpu_timings_ms.m1_m2_ms,
        scorecard.baseline_gpu_timings_ms.m3_gi_ms,
        scorecard.baseline_gpu_timings_ms.denoise_resolve_ms,
        scorecard.baseline_gpu_timings_ms.soma_ms,
        scorecard.baseline_gpu_timings_ms.turbo_pt_ms,
        scorecard.baseline_gpu_timings_ms.vol_plumes_ms,
        scorecard.baseline_gpu_timings_ms.blit_ms,
    );
    println!(
        "Moonshot GPU (ms): valid={} total={:.2} | m1_m2={:.2} m3_gi={:.2} denoise={:.2} soma={:.2} turbo_pt={:.2} vol_plumes={:.2} blit={:.2}",
        scorecard.moonshot_gpu_timings_ms.valid,
        scorecard.moonshot_gpu_timings_ms.total_gpu_ms,
        scorecard.moonshot_gpu_timings_ms.m1_m2_ms,
        scorecard.moonshot_gpu_timings_ms.m3_gi_ms,
        scorecard.moonshot_gpu_timings_ms.denoise_resolve_ms,
        scorecard.moonshot_gpu_timings_ms.soma_ms,
        scorecard.moonshot_gpu_timings_ms.turbo_pt_ms,
        scorecard.moonshot_gpu_timings_ms.vol_plumes_ms,
        scorecard.moonshot_gpu_timings_ms.blit_ms,
    );
    println!(
        "Soma: clamped={} surprised={} welford_z={:.3} | TurboPT: skip={:.2}% rays={} | standalone_microbenches: PLOC++ SAH ratio={:.4} (delta={:.2}) | SMS: gpu={} bright={}/{}",
        scorecard.soma_clamped,
        scorecard.soma_surprised_pixels,
        scorecard.soma_last_welford_z,
        scorecard.turbo_pt_stats.ray_skip_pct,
        scorecard.turbo_pt_stats.total_rays,
        scorecard.ploc_sah_ratio,
        scorecard.ploc_sah_delta,
        scorecard.sms_ran_on_gpu,
        scorecard.sms_bright_pixels,
        scorecard.sms_pixels_evaluated,
    );
    println!(
        "HDR diff: MAE={:.5} RMSE={:.5} max_abs={:.5} | all_passed={}",
        scorecard.hdr_mae, scorecard.hdr_rmse, scorecard.hdr_max_abs, scorecard.all_passed
    );
    println!(
        "Saved: {} | {} | {} | {}",
        baseline_png_path.display(),
        moonshot_png_path.display(),
        diff_png_path.display(),
        json_path.display()
    );

    if !scorecard.all_passed {
        return Err("Moonshot A/B scorecard reported failing gates".to_string());
    }
    Ok(())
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
    fn rays_house_m1_m2_m3_proving_ground_passes_on_metal() {
        let scorecard = execute_proving_ground(None, 96, 64).expect("proving ground runs");
        assert!(scorecard.m1.passed, "M1 failed: {:?}", scorecard.m1);
        assert!(scorecard.m2.passed, "M2 failed: {:?}", scorecard.m2);
        assert!(scorecard.m3.passed, "M3 failed: {:?}", scorecard.m3);
        assert!(scorecard.all_passed);
    }
}
