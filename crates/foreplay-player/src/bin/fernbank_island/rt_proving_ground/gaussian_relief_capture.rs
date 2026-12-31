// SPDX-License-Identifier: MPL-2.0

use super::{
    CausalMatsynthScene, ClusterProjectionDelta, ClusteredLight3D, GiEnvironment, IslandWorld,
    PerspectiveCamera3D, RayBackendKind, ResponseCardId, UnifiedRenderFrameInput, Vec2, Vec3,
    WgpuRenderDevice, WorldFieldCell32, WorldFieldCellUnpacked, build_terrain_patch_item,
    dark_capture_ray_config, matsynth_bundle, matsynth_layer_to_causal_tile, save_unified_outputs,
};
use crate::fernbank_island::types::{ISLAND_SEED, MAT_BASALT_CLIFF};
use bevy_math::Vec4;
use foreplay_render::rays_house::causal_matsynth::MAX_GAUSSIAN_RELIEF_LOBES;
use serde::Serialize;
use std::path::Path;

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;
const TILE_SIZE_M: f32 = 1.8;
const HEIGHT_AMPLITUDE_M: f32 = 0.045;
const DEFAULT_LOBE_BUDGET: usize = 24;
const DEPTH_IMAGE_LIMIT_M: f32 = 0.03;
/// Environment knobs for a reproducible parameter sweep. The output directory is still supplied
/// on the command line (`--rt-gaussian-relief <dir>`); use one directory per sweep point because
/// every run overwrites the same filenames.
const LOBE_BUDGET_ENV: &str = "FOREPLAY_GAUSSIAN_RELIEF_LOBES";
const HEIGHT_AMPLITUDE_ENV: &str = "FOREPLAY_GAUSSIAN_RELIEF_HEIGHT_AMP_M";

fn env_usize(name: &str) -> Result<Option<usize>, String> {
    match std::env::var(name) {
        Ok(value) => value
            .trim()
            .parse::<usize>()
            .map(Some)
            .map_err(|err| format!("{name}={value:?} is not a non-negative integer: {err}")),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(err) => Err(format!("{name} is not readable as UTF-8: {err}")),
    }
}

fn env_f32(name: &str) -> Result<Option<f32>, String> {
    match std::env::var(name) {
        Ok(value) => value
            .trim()
            .parse::<f32>()
            .map(Some)
            .map_err(|err| format!("{name}={value:?} is not a finite number: {err}")),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(err) => Err(format!("{name} is not readable as UTF-8: {err}")),
    }
}

/// Capture one landscape patch with the same camera and field cell in both relief modes.
pub fn run_gaussian_relief_capture(dir: &Path) -> Result<(), String> {
    let requested_lobe_budget = env_usize(LOBE_BUDGET_ENV)?.unwrap_or(DEFAULT_LOBE_BUDGET);
    if requested_lobe_budget == 0 {
        return Err(format!("{LOBE_BUDGET_ENV} must be at least 1"));
    }
    let effective_lobe_budget = requested_lobe_budget.min(MAX_GAUSSIAN_RELIEF_LOBES);
    let height_amplitude_m = env_f32(HEIGHT_AMPLITUDE_ENV)?.unwrap_or(HEIGHT_AMPLITUDE_M);
    if !height_amplitude_m.is_finite() || height_amplitude_m <= 0.0 {
        return Err(format!(
            "{HEIGHT_AMPLITUDE_ENV} must be finite and positive"
        ));
    }
    let mut device = WgpuRenderDevice::new_or_fallback();
    let (gpu, queue) = device
        .device()
        .zip(device.queue())
        .map(|(gpu, queue)| (gpu.clone(), queue.clone()))
        .ok_or("the Gaussian relief capture requires a wgpu adapter")?;
    if gpu.limits().max_storage_buffers_per_shader_stage < 8 {
        return Err("the Gaussian relief capture requires eight compute storage bindings".into());
    }

    let world = IslandWorld::new(ISLAND_SEED);
    let (center, normal) = select_basalt_patch(&world)?;
    let mut tile = matsynth_layer_to_causal_tile(
        &matsynth_bundle().rock_face,
        center,
        TILE_SIZE_M,
        0,
        ResponseCardId::WetBasalt,
        0,
        height_amplitude_m,
    );
    tile.base_normal_aniso[..3].copy_from_slice(&normal.to_array());
    tile = tile.with_world_center(center);
    tile.recompile_holoprism_and_brdf(None);
    let (tangent, bitangent, _) = tile.tangent_frame();
    let authored_height_bounds_m = [tile.height_bounds_f0[0], tile.height_bounds_f0[1]];
    let cell = WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
        temperature_c: 19.0,
        moisture: 0.58,
        liquid_fraction: 0.18,
        water_depth_m: 0.004,
        response_palette_id: ResponseCardId::WetBasalt as u16,
        ..Default::default()
    });
    let mut scene = CausalMatsynthScene::new(
        vec![tile],
        vec![cell],
        vec![ClusterProjectionDelta::identity()],
    );
    scene.enable_radiative_feedback = false;

    let geometry = build_terrain_patch_item(&world, Vec2::new(center.x, center.z), 2.4, 48);
    let macro_plane_sample_max_m = geometry
        .vertices
        .iter()
        .map(|vertex| Vec3::from_array(vertex.position) - center)
        .filter(|offset| {
            offset.dot(tangent).abs() <= 0.5 * TILE_SIZE_M
                && offset.dot(bitangent).abs() <= 0.5 * TILE_SIZE_M
        })
        .map(|offset| offset.dot(normal).abs())
        .fold(0.0_f32, f32::max);
    if macro_plane_sample_max_m > 0.5 * height_amplitude_m {
        return Err(format!(
            "selected basalt has {macro_plane_sample_max_m:.5} m of macro curvature against the local tile plane"
        ));
    }

    let mut camera = PerspectiveCamera3D::new(
        center + 3.1 * normal + 0.24 * tangent,
        37.0,
        WIDTH as f32 / HEIGHT as f32,
    );
    camera.look_at(center, bitangent);
    camera.far = 16.0;
    let mut input = UnifiedRenderFrameInput::new(WIDTH, HEIGHT, camera);
    input.draw_items.push(geometry);
    let light_toward_surface = -(0.57 * normal + 0.75 * tangent + 0.32 * bitangent).normalize();
    input.lights.push(ClusteredLight3D::directional(
        light_toward_surface.to_array(),
        [1.0, 0.91, 0.79],
        3.4,
        true,
    ));
    input.config = dark_capture_ray_config(RayBackendKind::ComputeCwbvh8, 0.0, 0);
    input.config.scene.gi = GiEnvironment::minimal_ambient([0.09, 0.13, 0.19], 0.16);
    input.config.rays.trace_resolution_scale = 1.0;
    input.config.rays.enable_rt_gi_bounce = false;
    input.config.rays.enable_foreplay_denoiser = false;
    input.config.rays.enable_haar_nrc = false;
    input.config.rays.enable_dgf_clusters = false;

    device
        .unified_renderer_mut()
        .ray_pipeline_mut()
        .set_causal_matsynth_scene(scene.clone());
    let baseline = device
        .render_scene_unified_hdr(&input)
        .map_err(|err| format!("HoloPrism render: {err}"))?;
    let renderer = device.unified_renderer_mut();
    renderer.reset_temporal_history();
    if !renderer
        .ray_pipeline_mut()
        .set_causal_matsynth_gaussian_scene(scene, 0, effective_lobe_budget)
    {
        return Err("the selected MatSynth tile could not be fitted".into());
    }
    let gaussian = device
        .render_scene_unified_hdr(&input)
        .map_err(|err| format!("Gaussian relief render: {err}"))?;
    let depths = device
        .unified_renderer_mut()
        .ray_pipeline_mut()
        .readback_causal_gaussian_depths(&gpu, &queue)
        .map_err(|err| format!("Gaussian relief diagnostic readback: {err}"))?;
    let pixels = (WIDTH * HEIGHT) as usize;
    if depths.len() != pixels
        || baseline.hdr_rgba32f.len() != pixels * 4
        || gaussian.hdr_rgba32f.len() != pixels * 4
    {
        return Err("Gaussian relief capture returned incomplete readbacks".into());
    }
    if baseline.depth_ndc.len() != pixels || gaussian.depth_ndc.len() != pixels {
        return Err("the matched relief modes returned incomplete shared depths".into());
    }

    let projection = camera.projection_matrix();
    let inverse_projection = projection.inverse();
    let view_depth =
        |ndc| (camera.near * camera.far) / (camera.far - ndc * (camera.far - camera.near));
    let mut accepted = 0;
    let mut squared_correction = 0.0_f64;
    let mut max_abs_correction = 0.0_f32;
    let mut max_abs_height = 0.0_f32;
    let mut changed_hdr = 0;
    let mut changed_shared_depth = 0;
    let mut max_shared_ndc_error = 0.0_f32;
    let mut depth_image = image::RgbImage::new(WIDTH, HEIGHT);
    for (index, ((diagnostic, base_hdr), relief_hdr)) in depths
        .iter()
        .zip(baseline.hdr_rgba32f.chunks_exact(4))
        .zip(gaussian.hdr_rgba32f.chunks_exact(4))
        .enumerate()
    {
        let [coarse, corrected, height, hit] = *diagnostic;
        let base_ndc = baseline.depth_ndc[index];
        let resolved_ndc = gaussian.depth_ndc[index];
        if !diagnostic
            .iter()
            .chain(base_hdr)
            .chain(relief_hdr)
            .all(|sample| sample.is_finite())
        {
            return Err("the matched relief modes returned a nonfinite sample".into());
        }
        if !(0.0..=1.0).contains(&base_ndc) || !(0.0..=1.0).contains(&resolved_ndc) {
            return Err("the matched relief modes returned invalid shared depth".into());
        }
        if hit != 1.0 {
            if base_ndc != resolved_ndc {
                return Err("an unaccepted pixel changed shared depth".into());
            }
            continue;
        }
        let x = index as u32 % WIDTH;
        let y = index as u32 / WIDTH;
        let pixel_ndc = Vec4::new(
            2.0 * (x as f32 + 0.5) / WIDTH as f32 - 1.0,
            1.0 - 2.0 * (y as f32 + 0.5) / HEIGHT as f32,
            0.5,
            1.0,
        );
        let view_h = inverse_projection * pixel_ndc;
        let view_ray = (view_h.truncate() / view_h.w).normalize();
        let projected = projection * (view_ray * corrected).extend(1.0);
        let expected_ndc = projected.z / projected.w;
        if !expected_ndc.is_finite() {
            return Err("the independently projected depth was nonfinite".into());
        }
        max_shared_ndc_error = max_shared_ndc_error.max((expected_ndc - resolved_ndc).abs());
        changed_shared_depth += usize::from(base_ndc != resolved_ndc);
        let correction = corrected - coarse;
        accepted += 1;
        squared_correction += f64::from(correction).powi(2);
        max_abs_correction = max_abs_correction.max(correction.abs());
        max_abs_height = max_abs_height.max(height.abs());
        changed_hdr +=
            usize::from((0..3).any(|rgb| (base_hdr[rgb] - relief_hdr[rgb]).abs() > 0.002));
        let shared_correction = (view_depth(resolved_ndc) - view_depth(base_ndc)) / -view_ray.z;
        let strength = (shared_correction.abs() / DEPTH_IMAGE_LIMIT_M).min(1.0);
        let mark = (90.0 + 165.0 * strength).round() as u8;
        let color = if shared_correction >= 0.0 {
            [mark, 90, 90]
        } else {
            [90, 90, mark]
        };
        depth_image.put_pixel(x, y, image::Rgb(color));
    }
    if accepted == 0
        || changed_hdr == 0
        || changed_shared_depth == 0
        || max_shared_ndc_error > 2.0e-6
    {
        return Err(format!(
            "Gaussian relief failed the shared depth comparison. Accepted {accepted}, HDR changed {changed_hdr}, depth changed {changed_shared_depth}, maximum NDC error {max_shared_ndc_error:.3e}"
        ));
    }

    let fit_diagnostics = measure_fit_diagnostics(&tile, effective_lobe_budget)?;
    let receipt = GaussianReliefReceipt {
        adapter: device.adapter_summary(),
        width: WIDTH,
        height: HEIGHT,
        island_seed: ISLAND_SEED,
        basalt_center_world_m: center.to_array(),
        tile_size_m: TILE_SIZE_M,
        requested_lobe_budget,
        effective_lobe_budget,
        lobe_budget_cap: MAX_GAUSSIAN_RELIEF_LOBES,
        lobe_budget_clamped: requested_lobe_budget > MAX_GAUSSIAN_RELIEF_LOBES,
        height_amplitude_m,
        authored_height_bounds_m,
        macro_plane_sample_max_m,
        accepted_pixels: accepted,
        accepted_pixels_hdr_delta_over_0_002: changed_hdr,
        accepted_max_abs_local_height_m: max_abs_height,
        gaussian_minus_macro_ray_distance_rms_m: (squared_correction / accepted as f64).sqrt(),
        gaussian_minus_macro_ray_distance_max_abs_m: max_abs_correction,
        signed_depth_image_clamp_m: DEPTH_IMAGE_LIMIT_M,
        shared_depth_changed_pixels: changed_shared_depth,
        shared_depth_max_ndc_error: max_shared_ndc_error,
        fit_diagnostics,
    };
    std::fs::create_dir_all(dir).map_err(|err| format!("create capture directory: {err}"))?;
    save_unified_outputs(dir, "fernbank_holoprism", &baseline)?;
    save_unified_outputs(dir, "fernbank_gaussian", &gaussian)?;
    depth_image
        .save(dir.join("fernbank_gaussian_depth_delta.png"))
        .map_err(|err| format!("save depth delta: {err}"))?;
    let json = serde_json::to_string_pretty(&receipt)
        .map_err(|err| format!("serialize Gaussian relief receipt: {err}"))?;
    std::fs::write(dir.join("gaussian_relief_receipt.json"), &json)
        .map_err(|err| format!("save Gaussian relief receipt: {err}"))?;
    println!("{json}");
    Ok(())
}

/// Offline, side-effect-free comparison of the fitted lobe field against its two possible
/// targets: the 16x16 texel array (node interpolation used by the fit) and the compiled
/// HoloPrism cosine-Chebyshev field that the baseline actually shades. `cell_center_remapped`
/// evaluates HoloPrism at the cell-center coordinate its DCT coefficients were fitted from,
/// which is the alternate convention to the node-aligned `uv_of_texel` used by the Gaussian fit.
#[derive(Serialize)]
struct FitDiagnostics {
    fitted_lobe_count: usize,
    dense_grid: u32,
    texel_node_height_rms_residual_m: f64,
    texel_node_height_max_abs_residual_m: f32,
    dense_fit_vs_holoprism_height_rms_m: f64,
    dense_fit_vs_holoprism_height_max_abs_m: f32,
    dense_fit_vs_holoprism_slope_rms_per_m: f64,
    dense_fit_vs_holoprism_slope_max_abs_per_m: f32,
    dense_fit_vs_remapped_holoprism_height_rms_m: f64,
    dense_holoprism_vs_texel_bilinear_height_rms_m: f64,
    dense_remapped_holoprism_vs_texel_bilinear_height_rms_m: f64,
    gaussian_height_bounds_m: [f64; 2],
    gaussian_eval_env_amp_m: f32,
    holoprism_amplitude_m: f32,
    gaussian_slope_bound_uv: f32,
    holoprism_lipschitz_slope_bound_uv: f32,
    gaussian_eval_ao_slope_term: f32,
    holoprism_eval_ao_slope_term: f32,
}

fn measure_fit_diagnostics(
    tile: &super::MatsynthCausalTile,
    effective_lobe_budget: usize,
) -> Result<FitDiagnostics, String> {
    let fit = tile
        .fit_gaussian_relief(effective_lobe_budget)
        .ok_or("the diagnostic Gaussian fit failed")?;
    let size_m = TILE_SIZE_M;
    let dim = super::MATSYNTH_TILE_DIM;
    let mut node_sq = 0.0_f64;
    let mut node_max = 0.0_f32;
    for index in 0..super::MATSYNTH_TILE_TEXELS {
        let uv = Vec2::new(
            (index % dim) as f32 / (dim - 1) as f32,
            (index / dim) as f32 / (dim - 1) as f32,
        );
        let expected = tile.texels[index].albedo_height[3];
        let model = fit
            .sample(uv * size_m, [0.0; 3])
            .ok_or("the diagnostic Gaussian fit query was out of range")?
            .height_m;
        let delta = model - expected;
        node_sq += f64::from(delta).powi(2);
        node_max = node_max.max(delta.abs());
    }
    let node_rms = (node_sq / super::MATSYNTH_TILE_TEXELS as f64).sqrt();
    let dense_grid = 64_u32;
    let mut fit_vs_holo_sq = 0.0_f64;
    let mut fit_vs_holo_max = 0.0_f32;
    let mut slope_sq = 0.0_f64;
    let mut slope_max = 0.0_f32;
    let mut fit_vs_remap_sq = 0.0_f64;
    let mut holo_vs_bilinear_sq = 0.0_f64;
    let mut remap_vs_bilinear_sq = 0.0_f64;
    for y in 0..dense_grid {
        for x in 0..dense_grid {
            let uv = Vec2::new(
                (x as f32 + 0.5) / dense_grid as f32,
                (y as f32 + 0.5) / dense_grid as f32,
            );
            let sample = fit
                .sample(uv * size_m, [0.0; 3])
                .ok_or("the dense diagnostic Gaussian fit query was out of range")?;
            let jet = tile.holoprism.eval_jet2_nyquist(uv, 0.0);
            let remap_uv = uv * ((dim - 1) as f32 / dim as f32) + Vec2::splat(0.5 / dim as f32);
            let remapped_jet = tile.holoprism.eval_jet2_nyquist(remap_uv, 0.0);
            let bilinear = tile.height_m_at_uv(uv.x, uv.y);
            let delta = sample.height_m - jet.height_m;
            fit_vs_holo_sq += f64::from(delta).powi(2);
            fit_vs_holo_max = fit_vs_holo_max.max(delta.abs());
            let slope_delta = Vec2::new(
                sample.slope.x * size_m - jet.dh_du,
                sample.slope.y * size_m - jet.dh_dv,
            );
            let slope_sq_elem = f64::from(slope_delta.x).powi(2) + f64::from(slope_delta.y).powi(2);
            slope_sq += slope_sq_elem;
            slope_max = slope_max.max(slope_sq_elem.sqrt() as f32);
            let remap_delta = sample.height_m - remapped_jet.height_m;
            fit_vs_remap_sq += f64::from(remap_delta).powi(2);
            holo_vs_bilinear_sq += f64::from(jet.height_m - bilinear).powi(2);
            remap_vs_bilinear_sq += f64::from(remapped_jet.height_m - bilinear).powi(2);
        }
    }
    let dense_samples = f64::from(dense_grid * dense_grid);
    let gaussian_height_bounds_m = fit.height_bounds_m();
    let gaussian_eval_env_amp_m = tile.height_bounds_f0[0]
        .abs()
        .max(tile.height_bounds_f0[1].abs());
    let holoprism_amplitude_m = tile.holoprism.amplitude_m;
    let gaussian_slope_bound_uv = (fit.maximum_slope() * f64::from(size_m)) as f32;
    let holoprism_lipschitz_slope_bound_uv = tile.holoprism.lipschitz_max_slope;
    // The eval shader's AO formula is `clamp(1 - 0.55 * depth_def * slope_term)`, with
    // `slope_term = clamp(lip_s / (lip_s + 2), 0, 1)` and the Lipschitz value above as `lip_s`.
    let ao_slope_term = |lip: f32| (lip / (lip + 2.0)).clamp(0.0, 1.0);
    Ok(FitDiagnostics {
        fitted_lobe_count: fit.lobe_count(),
        dense_grid,
        texel_node_height_rms_residual_m: node_rms,
        texel_node_height_max_abs_residual_m: node_max,
        dense_fit_vs_holoprism_height_rms_m: (fit_vs_holo_sq / dense_samples).sqrt(),
        dense_fit_vs_holoprism_height_max_abs_m: fit_vs_holo_max,
        dense_fit_vs_holoprism_slope_rms_per_m: (slope_sq / dense_samples).sqrt(),
        dense_fit_vs_holoprism_slope_max_abs_per_m: slope_max,
        dense_fit_vs_remapped_holoprism_height_rms_m: (fit_vs_remap_sq / dense_samples).sqrt(),
        dense_holoprism_vs_texel_bilinear_height_rms_m: (holo_vs_bilinear_sq / dense_samples)
            .sqrt(),
        dense_remapped_holoprism_vs_texel_bilinear_height_rms_m: (remap_vs_bilinear_sq
            / dense_samples)
            .sqrt(),
        gaussian_height_bounds_m,
        gaussian_eval_env_amp_m,
        holoprism_amplitude_m,
        gaussian_slope_bound_uv,
        holoprism_lipschitz_slope_bound_uv,
        gaussian_eval_ao_slope_term: ao_slope_term(gaussian_slope_bound_uv),
        holoprism_eval_ao_slope_term: ao_slope_term(holoprism_lipschitz_slope_bound_uv),
    })
}

/// Finds a native basalt surface whose curvature is small over a tangent-space tile.
fn select_basalt_patch(world: &IslandWorld) -> Result<(Vec3, Vec3), String> {
    let mut best: Option<(f32, Vec3, Vec3)> = None;
    for x in (-168..=168).step_by(6) {
        for z in (-168..=168).step_by(6) {
            let (x, z) = (x as f32, z as f32);
            let y = world.terrain_height(x, z);
            let normal = world.terrain_normal(x, z);
            if y <= 2.5
                || !(0.55..0.72).contains(&normal.y)
                || world.surface_material(x, z) != MAT_BASALT_CLIFF
            {
                continue;
            }
            let mut error = 0.0_f32;
            for dx in [-1.1, -0.55, 0.0, 0.55, 1.1] {
                for dz in [-1.1, -0.55, 0.0, 0.55, 1.1] {
                    let sample_y = world.terrain_height(x + dx, z + dz);
                    error = error.max(Vec3::new(dx, sample_y - y, dz).dot(normal).abs());
                }
            }
            if best.is_none_or(|(best_error, _, _)| error < best_error) {
                best = Some((error, Vec3::new(x, y, z), normal));
            }
        }
    }
    best.map(|(_, center, normal)| (center, normal))
        .ok_or_else(|| "no native basalt terrain patch met the capture placement bounds".into())
}

#[derive(Serialize)]
struct GaussianReliefReceipt {
    adapter: String,
    width: u32,
    height: u32,
    island_seed: u64,
    basalt_center_world_m: [f32; 3],
    tile_size_m: f32,
    requested_lobe_budget: usize,
    effective_lobe_budget: usize,
    lobe_budget_cap: usize,
    lobe_budget_clamped: bool,
    height_amplitude_m: f32,
    authored_height_bounds_m: [f32; 2],
    macro_plane_sample_max_m: f32,
    accepted_pixels: usize,
    accepted_pixels_hdr_delta_over_0_002: usize,
    accepted_max_abs_local_height_m: f32,
    gaussian_minus_macro_ray_distance_rms_m: f64,
    gaussian_minus_macro_ray_distance_max_abs_m: f32,
    signed_depth_image_clamp_m: f32,
    shared_depth_changed_pixels: usize,
    shared_depth_max_ndc_error: f32,
    fit_diagnostics: FitDiagnostics,
}
