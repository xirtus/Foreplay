// SPDX-License-Identifier: MPL-2.0

use super::{
    CausalMatsynthScene, ClusterProjectionDelta, ClusteredLight3D, GiEnvironment, IslandWorld,
    PerspectiveCamera3D, RayBackendKind, ResponseCardId, UnifiedRenderFrameInput, Vec2, Vec3,
    WgpuRenderDevice, WorldFieldCell32, WorldFieldCellUnpacked, build_terrain_patch_item,
    dark_capture_ray_config, matsynth_bundle, matsynth_layer_to_causal_tile, save_unified_outputs,
};
use crate::types::{ISLAND_SEED, MAT_BASALT_CLIFF};
use bevy_math::Vec4;
use serde::Serialize;
use std::path::Path;

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;
const TILE_SIZE_M: f32 = 1.8;
const HEIGHT_AMPLITUDE_M: f32 = 0.045;
const LOBE_BUDGET: usize = 24;
const DEPTH_IMAGE_LIMIT_M: f32 = 0.03;

/// Capture one landscape patch with the same camera and field cell in both relief modes.
pub fn run_gaussian_relief_capture(dir: &Path) -> Result<(), String> {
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
        HEIGHT_AMPLITUDE_M,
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
    if macro_plane_sample_max_m > 0.5 * HEIGHT_AMPLITUDE_M {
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
        .set_causal_matsynth_gaussian_scene(scene, 0, LOBE_BUDGET)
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

    let receipt = GaussianReliefReceipt {
        adapter: device.adapter_summary(),
        width: WIDTH,
        height: HEIGHT,
        island_seed: ISLAND_SEED,
        basalt_center_world_m: center.to_array(),
        tile_size_m: TILE_SIZE_M,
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
}
