// SPDX-License-Identifier: MPL-2.0
//! Route proof for the validated MatSynth trim-sheet mip-tail contract via the
//! reusable production-facing loader/cache
//! (`foreplay_player::trim_mip_tail_materials::TrimMipTailMaterialSet`).
//!
//! Unlike the earlier engine proof (which rebuilt `ImportedPbrTextures` from
//! manifest paths inside the proof binary on every upload), this binary has no
//! per-level mip code of its own: it calls the library loader once, which
//! validates the manifest, re-hashes/dimension-checks every referenced PNG,
//! builds the four `ImportedImage`s with `with_mip_levels` and hands back one
//! cached `Arc<ImportedPbrTextures>` per region. The same `Arc`s are then bound
//! to 12 separate quads laid out at the baseline atlas physical layout and
//! drawn in **one** real unified-renderer frame, repeatedly, to show the
//! persistent-material path (renderer `ImportedMaterialCache` keyed by Arc
//! pointer identity) reuses the uploaded textures and bind groups.
//!
//! Honest scope: this is a route proof that consumes the loader from a real
//! unified frame; it does not wire the loader into the live player main loop,
//! does not touch the packed 0 px-gutter atlas and performs no mip generation.

#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bevy_math::{Mat4, Vec3};
use foreplay_ir::trim_sheet::TrimSheetSpec;
use foreplay_player::trim_mip_tail_materials::{TrimMipTailMaterialSet, sha256_hex};
use foreplay_render::{
    ClusteredLight3D, GiEnvironment, GpuAllocMetrics, HardwareDrawItem3D, HardwareVertex3D,
    ImportedPbrTextures, PerspectiveCamera3D, PmremCubemap, UnifiedPipelineConfig,
    UnifiedRenderFrameInput, UnifiedSceneRenderer, WgpuRenderDevice,
};
use image::RgbaImage;
use serde_json::{Value, json};

const USAGE: &str = "\
matsynth_trim_mip_tail_route — load the validated per-region mip-tail contract through the
reusable TrimMipTailMaterialSet loader/cache and draw all regions in one unified-renderer frame

USAGE:
    cargo run -p foreplay-player --bin matsynth_trim_mip_tail_route --locked -- \\
        --fixture <dir> --manifest <mip_tail_manifest.json> --out <dir> [--render-width <px>]

    --fixture <dir>     matsynth-trim-baseline-fixture dir (trim_sheet_spec.json); the loader
                        validates the contract against this spec (validate_against_spec)
    --manifest <path>   mip_tail_manifest.json; artifact paths resolve relative to its dir
    --out <dir>         Output directory (created if missing)
    --render-width <px> Frame width (default 1024 -> 1024x512 for the 4 m x 2 m sheet)
";

/// 1024 px across the 4 m sheet = 256 px/m; every region's 768 px/m level 0 is
/// therefore minified 3x, so the hardware trilinear sampler uses the chain.
const DEFAULT_RENDER_WIDTH: u32 = 1024;
/// Number of times the exact same cached material set is rendered. Frame 1 is
/// the cold upload; later frames measure whether GPU resources are reused.
const FRAMES: usize = 3;

#[derive(Clone, Debug)]
struct Args {
    fixture: PathBuf,
    manifest: PathBuf,
    out: PathBuf,
    render_width: u32,
}

fn parse_args() -> Result<Args, String> {
    let mut fixture = None;
    let mut manifest = None;
    let mut out = None;
    let mut render_width = DEFAULT_RENDER_WIDTH;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            "--fixture" => {
                fixture = Some(PathBuf::from(args.next().ok_or("--fixture needs a path")?))
            }
            "--manifest" => {
                manifest = Some(PathBuf::from(args.next().ok_or("--manifest needs a path")?))
            }
            "--out" => out = Some(PathBuf::from(args.next().ok_or("--out needs a path")?)),
            "--render-width" => {
                render_width = args
                    .next()
                    .ok_or("--render-width needs a number")?
                    .parse::<u32>()
                    .map_err(|_| "--render-width must be a positive integer")?;
            }
            other => return Err(format!("unknown argument '{other}'\n{USAGE}")),
        }
    }
    let fixture = fixture.ok_or("--fixture <dir> is required")?;
    let manifest = manifest.ok_or("--manifest <mip_tail_manifest.json> is required")?;
    let out = out.ok_or("--out <dir> is required")?;
    if render_width == 0 {
        return Err("--render-width must be positive".into());
    }
    Ok(Args {
        fixture,
        manifest,
        out,
        render_width,
    })
}

fn route_config() -> UnifiedPipelineConfig {
    let mut config = UnifiedPipelineConfig::default();
    config.scene.gi = GiEnvironment::minimal_ambient([0.05, 0.06, 0.075], 0.18);
    config.scene.gi.sky_pmrem = PmremCubemap::from_box_room([[0.0; 3]; 6], 16, 5);
    config.scene.clear_color = [0.0, 0.0, 0.0, 1.0];
    config.scene.shadow.layer_resolution = 512;
    config.enable_ssgi = false;
    config.enable_ssr = false;
    config.enable_sss = false;
    config.enable_volumetric_fog = false;
    config.enable_decals = false;
    config.enable_taa = false;
    config
}

fn camera_for_sheet(
    physical_width_m: f32,
    physical_height_m: f32,
    out_w: u32,
    out_h: u32,
) -> PerspectiveCamera3D {
    let fov_y = 30.0_f32.to_radians();
    let aspect = out_w as f32 / out_h as f32;
    let tan = (fov_y * 0.5).tan();
    let margin = 1.06;
    let d_h = (physical_height_m * 0.5 * margin) / tan;
    let d_w = (physical_width_m * 0.5 * margin) / (tan * aspect);
    let distance = d_h.max(d_w).max(0.1);
    let mut camera = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, distance), 30.0, aspect);
    camera.look_at(Vec3::ZERO, Vec3::Y);
    camera
}

/// One quad in the XY plane, centred at `(cx, cy)`, top-left of the texture at
/// UV (0, 0), CCW when viewed from +Z.
fn quad_at(center_x: f32, center_y: f32, width: f32, height: f32) -> HardwareDrawItem3D {
    let half_width = width * 0.5;
    let half_height = height * 0.5;
    let vertices = vec![
        HardwareVertex3D {
            position: [center_x - half_width, center_y - half_height, 0.0],
            uv: [0.0, 1.0],
            normal: [0.0, 0.0, 1.0],
            ..Default::default()
        },
        HardwareVertex3D {
            position: [center_x + half_width, center_y - half_height, 0.0],
            uv: [1.0, 1.0],
            normal: [0.0, 0.0, 1.0],
            ..Default::default()
        },
        HardwareVertex3D {
            position: [center_x + half_width, center_y + half_height, 0.0],
            uv: [1.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            ..Default::default()
        },
        HardwareVertex3D {
            position: [center_x - half_width, center_y + half_height, 0.0],
            uv: [0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            ..Default::default()
        },
    ];
    HardwareDrawItem3D {
        vertices,
        indices: vec![0, 1, 2, 0, 2, 3],
        model_matrix: Mat4::IDENTITY,
        albedo_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 1.0,
        metallic: 0.0,
        emission: [0.0, 0.0, 0.0],
        skin_palette_index: None,
        cast_shadows: false,
    }
}

fn save_rgba(output: &[u8], width: u32, height: u32, path: &Path) -> Result<(), Box<dyn Error>> {
    let image = RgbaImage::from_raw(width, height, output.to_vec())
        .ok_or("renderer returned an unexpected RGBA byte count")?;
    image.save(path)?;
    Ok(())
}

fn gpu_metrics_json(metrics: GpuAllocMetrics) -> Value {
    json!({
        "buffers_created": metrics.buffers_created,
        "textures_created": metrics.textures_created,
        "bind_groups_created": metrics.bind_groups_created,
        "buffer_bytes_allocated": metrics.buffer_bytes_allocated,
        "buffer_reuses": metrics.buffer_reuses,
        "texture_reuses": metrics.texture_reuses,
        "bind_group_reuses": metrics.bind_group_reuses,
    })
}

fn artifact_record(path: &Path, role: &str) -> Result<Value, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let (width, height) = image::image_dimensions(path)?;
    Ok(json!({
        "role": role,
        "file": path.file_name().and_then(|name| name.to_str()).unwrap_or_default(),
        "width": width,
        "height": height,
        "bytes": bytes.len(),
        "sha256": sha256_hex(&bytes),
    }))
}

fn nonblack_pixels(rgba8: &[u8]) -> u64 {
    rgba8
        .chunks_exact(4)
        .filter(|pixel| pixel[..3].iter().any(|value| *value != 0))
        .count() as u64
}

fn mean_rgb(rgba8: &[u8]) -> f64 {
    let mut sum = 0_u64;
    let mut count = 0_u64;
    for pixel in rgba8.chunks_exact(4) {
        for value in &pixel[..3] {
            sum += u64::from(*value);
            count += 1;
        }
    }
    sum as f64 / count.max(1) as f64
}

fn main() {
    if let Err(error) = run() {
        eprintln!("matsynth_trim_mip_tail_route: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = parse_args().map_err(std::io::Error::other)?;
    let spec_bytes = fs::read(args.fixture.join("trim_sheet_spec.json"))?;
    let spec: TrimSheetSpec = serde_json::from_slice(&spec_bytes)?;
    spec.validate().map_err(std::io::Error::other)?;
    let manifest_bytes = fs::read(&args.manifest)?;

    // The route: one library call validates the contract, re-reads every
    // manifest-referenced PNG (bytes / SHA-256 / dimensions), decodes all
    // levels with the contract's channel packing and caches one
    // Arc<ImportedPbrTextures> per region. No per-level code lives in the binary.
    let set = TrimMipTailMaterialSet::load(&args.manifest, Some(&spec))?;
    let report = set
        .validation_report()
        .ok_or("loader returned no spec validation report")?;
    let verification = set.verification();

    let sheet_width_m = spec.physical_width_m;
    let sheet_height_m = spec.physical_height_m;
    let out_w = args.render_width;
    let out_h = ((out_w as f32 * sheet_height_m / sheet_width_m).round()).max(1.0) as u32;

    let mut input = UnifiedRenderFrameInput::new(
        out_w,
        out_h,
        camera_for_sheet(sheet_width_m, sheet_height_m, out_w, out_h),
    );
    input.config = route_config();
    input.lights.push(ClusteredLight3D::directional(
        [0.58, -0.48, -0.66],
        [1.0, 0.95, 0.85],
        3.4,
        false,
    ));

    let mut placements = Vec::with_capacity(set.len());
    let mut cached_arcs: Vec<Arc<ImportedPbrTextures>> = Vec::with_capacity(set.len());
    for region in set.regions() {
        let spec_region = spec
            .regions
            .iter()
            .find(|candidate| candidate.id == region.region_id)
            .ok_or_else(|| format!("region '{}' is not in trim_sheet_spec", region.region_id))?;
        let physical = &spec_region.physical_rect;
        let center_x = physical.x + physical.width * 0.5 - sheet_width_m * 0.5;
        let center_y = sheet_height_m * 0.5 - (physical.y + physical.height * 0.5);
        input
            .draw_items
            .push(quad_at(center_x, center_y, physical.width, physical.height));
        let material = set
            .material(&region.region_id)
            .ok_or_else(|| format!("no cached material for '{}'", region.region_id))?;
        // Same Arc as the set holds -> same identity the renderer cache keys on.
        assert!(
            Arc::ptr_eq(&material, &region.material),
            "loader returned a different material Arc for {}",
            region.region_id
        );
        cached_arcs.push(Arc::clone(&material));
        input.imported_pbr_textures.push(Some(material));
        placements.push(json!({
            "region_id": region.region_id,
            "spec_region_id": spec_region.id,
            "physical_rect_m": {
                "x": physical.x, "y": physical.y,
                "width": physical.width, "height": physical.height,
            },
            "world_center": [center_x, center_y],
            "source_px": [region.width, region.height],
            "mip_levels": region.mip_level_count,
            "render_px_width_estimate": out_w as f32 * physical.width / sheet_width_m,
            "render_px_height_estimate": out_h as f32 * physical.height / sheet_height_m,
            "width_minification": (region.width as f32 / (out_w as f32 * physical.width / sheet_width_m)),
            "wrap": {"u": region.wrap_u, "v": region.wrap_v},
            "cached_material_arc_reused": true,
        }));
    }
    if input.draw_items.len() != set.len() || input.imported_pbr_textures.len() != set.len() {
        return Err("draw/material count mismatch".into());
    }
    if cached_arcs.len() != set.len() {
        return Err("cached material Arc count mismatch".into());
    }
    // Before any frame: set field + retained draw-list copy + frame input slot.
    let strong_counts_before_render: Vec<usize> = set
        .regions()
        .iter()
        .map(|region| Arc::strong_count(&region.material))
        .collect();
    let strong_count_before_min = strong_counts_before_render
        .iter()
        .copied()
        .min()
        .unwrap_or(0);
    let strong_count_before_max = strong_counts_before_render
        .iter()
        .copied()
        .max()
        .unwrap_or(0);

    fs::create_dir_all(&args.out)?;
    let device = WgpuRenderDevice::new_or_fallback();
    if !device.is_hardware_accelerated() {
        return Err("matsynth_trim_mip_tail_route requires a hardware GPU".into());
    }
    let mut renderer = UnifiedSceneRenderer::new(Some(&device));
    let metrics_before = renderer.gpu_alloc_metrics();

    let mut frames = Vec::with_capacity(FRAMES);
    let mut previous_metrics = metrics_before;
    for frame_index in 0..FRAMES {
        let output = renderer.render_frame(Some(&device), &input)?;
        if !output.used_hardware_gpu {
            return Err(format!(
                "unified renderer did not use the hardware GPU (frame {})",
                frame_index + 1
            )
            .into());
        }
        let now_metrics = renderer.gpu_alloc_metrics();
        let delta = now_metrics.delta_since(previous_metrics);
        previous_metrics = now_metrics;
        let sha = sha256_hex(&output.rgba8);
        if frame_index == 0 {
            save_rgba(
                &output.rgba8,
                out_w,
                out_h,
                &args.out.join("mip_tail_route_frame.png"),
            )?;
        }
        frames.push(json!({
            "frame": frame_index + 1,
            "width": output.width,
            "height": output.height,
            "used_hardware_gpu": output.used_hardware_gpu,
            "total_frame_ms": output.total_frame_ms,
            "rgba8_bytes": output.rgba8.len(),
            "rgba8_sha256": sha,
            "nonblack_pixels": nonblack_pixels(&output.rgba8),
            "mean_rgb_u8": mean_rgb(&output.rgba8),
            "gpu_alloc_delta": gpu_metrics_json(delta),
        }));
        eprintln!(
            "frame {} ({out_w}x{out_h}): textures_created +{}, bind_groups_created +{}, \
             buffers_created +{}, rgba8 sha256 {}",
            frame_index + 1,
            delta.textures_created,
            delta.bind_groups_created,
            delta.buffers_created,
            sha
        );
    }
    let metrics_after = previous_metrics;
    let first_sha = frames[0]["rgba8_sha256"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    let identical_frames = frames
        .iter()
        .all(|frame| frame["rgba8_sha256"].as_str() == Some(first_sha.as_str()));
    let steady_state_deltas: Vec<Value> = frames
        .iter()
        .skip(1)
        .map(|frame| frame["gpu_alloc_delta"].clone())
        .collect();
    let steady_state_zero_pool_allocations = frames.iter().skip(1).all(|frame| {
        frame["gpu_alloc_delta"]["textures_created"].as_u64() == Some(0)
            && frame["gpu_alloc_delta"]["bind_groups_created"].as_u64() == Some(0)
            && frame["gpu_alloc_delta"]["buffers_created"].as_u64() == Some(0)
    });
    // References held right now: the set's own field, the retained draw-list
    // copy, and the frame input's slot (the temporary clone below not counted).
    let strong_counts: Vec<usize> = set
        .regions()
        .iter()
        .map(|region| Arc::strong_count(&region.material))
        .collect();
    let strong_count_min = strong_counts.iter().copied().min().unwrap_or(0);
    let strong_count_max = strong_counts.iter().copied().max().unwrap_or(0);
    // The identity the renderer's ImportedMaterialCache is keyed by: after all
    // frames the set still hands back the same Arc that the frame input held.
    let arc_identity_after_frames = set.regions().iter().all(|region| {
        let again = set.material(&region.region_id).expect("cached material");
        Arc::ptr_eq(&again, &region.material)
            && cached_arcs
                .iter()
                .any(|cached| Arc::ptr_eq(cached, &region.material))
    });

    let frame_path = args.out.join("mip_tail_route_frame.png");
    let artifacts = vec![artifact_record(
        &frame_path,
        "route_frame_all_12_regions_cached_materials",
    )?];

    let manifest_json = json!({
        "schema": "foreplay.matsynth_trim_mip_tail_route",
        "format_version": 1,
        "date": "2026-12-21",
        "kind": "reusable_loader_material_set_one_unified_renderer_frame",
        "route": {
            "loader_module": "foreplay_player::trim_mip_tail_materials",
            "loader_api": "TrimMipTailMaterialSet::load(&manifest_path, Some(&spec))",
            "loader_holds": "Arc<ImportedPbrTextures> per region (four maps, full with_mip_levels chain)",
            "material_identity": "TrimMipTailMaterialSet::material(region_id) returns a clone of the same cached Arc; the renderer's ImportedMaterialCache keys bind groups by Arc::as_ptr",
            "reused_cached_arcs": cached_arcs.len(),
            "per_level_code_in_this_binary": false,
            "manifest_referenced_pngs_verified_by_loader": verification.files_checked,
            "arc_identity_after_frames": {
                "regions_checked": cached_arcs.len(),
                "set_vs_draw_list_arc_ptr_eq": arc_identity_after_frames,
                "arc_strong_count_before_render": {
                    "min": strong_count_before_min, "max": strong_count_before_max,
                },
                "arc_strong_count_after_frames": {
                    "min": strong_count_min, "max": strong_count_max,
                },
                "renderer_cache_key": "Arc::as_ptr(&ImportedPbrTextures) as usize; ImportedMaterialCache::prepare only calls ImportedMaterialLayout::material (the upload) when the key is missing",
                "imported_material_allocations_counted_by_pool_metrics": false,
                "note": "GpuAllocMetrics instruments the renderer's pooled textures/buffers/bind groups. The imported-material bind group and its textures are created via device.create_* inside ImportedMaterialLayout::material and are not counted by it. Material-cache reuse therefore rests on the stable Arc identity plus the pointer-keyed ImportedMaterialCache; the pooled metrics show the renderer itself reaches steady state on frame 2.",
            },
        },
        "adapter": device.adapter_summary(),
        "contract": {
            "manifest": args.manifest.display().to_string(),
            "manifest_sha256": sha256_hex(&manifest_bytes),
            "source_asset_id": set.manifest().source_asset_id,
            "max_mip_level": set.manifest().max_mip_level,
            "sampling": set.manifest().sampling,
            "validation_report": report,
        },
        "file_verification": verification,
        "loader": {
            "regions_loaded": set.len(),
            "maps_per_region": 4,
            "mip_levels_per_map": set.manifest().max_mip_level + 1,
            "validated_against_spec": true,
            "cached_materials": cached_arcs.len(),
        },
        "render": {
            "renderer": "UnifiedSceneRenderer::render_frame (hardware GPU path)",
            "frame": "12 separate quads at the baseline atlas physical layout, each with its own cached per-region ImportedPbrTextures (no atlas texture)",
            "render_width_px": out_w,
            "render_height_px": out_h,
            "sheet_physical_m": [sheet_width_m, sheet_height_m],
            "render_px_per_m": out_w as f32 / sheet_width_m,
            "source_level0_px_per_m": 768.0,
            "width_minification": 768.0 / (out_w as f32 / sheet_width_m),
            "camera": {
                "projection": "perspective",
                "fov_y_degrees": 30.0,
                "world_plane": "XY",
                "top_left_uv": [0.0, 0.0],
                "margin": 1.06,
                "direction": [0.0, 0.0, 1.0],
            },
            "directional_light_travel_direction_world": [0.58, -0.48, -0.66],
            "directional_light_color": [1.0, 0.95, 0.85],
            "directional_light_energy": 3.4,
            "sampler": "uv_sampler from the region wrap bits (U Repeat when wrap_u, V Repeat when wrap_v; W ClampToEdge); Linear mag/min, Linear mipmap",
            "roughness_packing": "luma in G, clean 255 in B (draw metallic factor 0)",
            "ao_packing": "luma replicated in R (shader samples .r; attenuates indirect lighting only)",
        },
        "placements": placements,
        "frames": frames,
        "gpu_alloc_metrics": {
            "before": gpu_metrics_json(metrics_before),
            "after_all_frames": gpu_metrics_json(metrics_after),
            "steady_state_deltas": steady_state_deltas,
            "first_frame_delta": frames[0]["gpu_alloc_delta"].clone(),
            "steady_state_zero_pooled_allocations": steady_state_zero_pool_allocations,
        },
        "totals": {
            "frames_rendered": FRAMES,
            "regions_drawn_per_frame": set.len(),
            "cached_materials_reused_across_frames": cached_arcs.len(),
            "identical_frame_rgba8_across_all_frames": identical_frames,
            "first_frame_rgba8_sha256": first_sha,
        },
        "artifacts": artifacts,
        "limitations": [
            "Route proof only: the reusable loader exists in the foreplay-player library and is consumed here; the live player main loop / runtime does not call it yet.",
            "One textured 12-quad frame in the real unified renderer with proof_config() (SSGI/SSR/SSS/fog/decals/TAA disabled); not a full scene or mesh bake.",
            "Per-region mip tail only: the packed 12-region atlas is not repacked, still has 0 px gutter, and is not sampled across regions.",
            "No anisotropic filtering, mip bias, compressed textures, streaming, POM/parallax, GI-shadow or quality/performance claim; frame timings include cold pipeline setup.",
            "The higher mip levels are validated and uploaded; the hardware trilinear sampler chooses its LOD from screen-space derivatives (width_minification is an estimate, not a sampler read).",
        ],
    });
    fs::write(
        args.out.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest_json)?,
    )?;
    println!(
        "loaded {} regions / {} artifacts verified; drew {} quads in {} frame(s) at {}x{}; \
         steady-state zero pooled allocations: {}; identical frames: {}",
        set.len(),
        verification.files_checked,
        set.len(),
        FRAMES,
        out_w,
        out_h,
        steady_state_zero_pool_allocations,
        identical_frames
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nonblack_pixels_ignores_alpha_only_differences() {
        let rgba = [
            0, 0, 0, 255, // black
            0, 0, 0, 0, // black, different alpha
            1, 0, 0, 255, // nonblack
            0, 0, 0, 255,
        ];
        assert_eq!(nonblack_pixels(&rgba), 1);
    }

    #[test]
    fn sheet_camera_frames_the_full_physical_sheet() {
        let camera = camera_for_sheet(4.0, 2.0, 1024, 512);
        assert!(camera.position.z > 3.0);
    }
}
