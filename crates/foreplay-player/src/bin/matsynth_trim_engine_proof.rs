// SPDX-License-Identifier: MPL-2.0
//! Real Foreplay unified-renderer proof for the MatSynth trim-sheet fixture.
//!
//! Unlike `matsynth_trim_proof` (an intentionally small CPU preview), this binary
//! uploads the authored albedo, tangent-normal and roughness maps through the
//! production `ImportedPbrTextures` path, draws a single world-space quad in the
//! unified HDR renderer, and captures paired **albedo-only** and
//! **albedo+normal+roughness** frames with the same camera and directional light.
//!
//! What this proves: the generated trim maps are accepted by the real engine
//! material path and the normal/roughness maps change the real rendered pixels.
//! With `--mips <mips-v1-dir>` it also uploads the per-region height-aware mip
//! chain through `ImportedImage::with_mip_levels` and captures the same small
//! render with the chain off vs on. What it does not prove: no imported AO (not
//! supported by this path), no POM, shadows, GI or performance claim.

#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bevy_math::{Mat4, Vec3};
use foreplay_ir::trim_sheet::TrimSheetSpec;
use foreplay_render::{
    ClusteredLight3D, GiEnvironment, HardwareDrawItem3D, HardwareVertex3D, ImportedImage,
    ImportedPbrTextures, PerspectiveCamera3D, PmremCubemap, UnifiedPipelineConfig,
    UnifiedRenderFrameInput, UnifiedSceneRenderer, WgpuRenderDevice,
};
use image::{Rgb, RgbImage, RgbaImage};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const USAGE: &str = "\
matsynth_trim_engine_proof — real unified-renderer proof for a trim fixture

USAGE:
    cargo run -p foreplay-player --bin matsynth_trim_engine_proof --locked -- \\
        --fixture <dir> --out <dir> [--mips <mips-v1-dir>]
        [--render-width <px>] [--region <id>]...

    --fixture <dir>   Directory written by matsynth_trim_builder
    --out <dir>       Output directory (created if missing)
    --region <id>     Region id to render; repeat for several. Defaults to
                      trim_mid_medieval_blocks_05 and trim_bottom_cobblestone_01.
    --mips <dir>      Optional matsynth_trim_mips output root. Uploads albedo,
                      normal-from-height and roughness mip chains.
    --render-width <px>  Output width (default 1024; use e.g. 192 with --mips
                      to make the hardware sampler choose a minified mip).
";

const DEFAULT_REGIONS: [&str; 2] = ["trim_mid_medieval_blocks_05", "trim_bottom_cobblestone_01"];

#[derive(Clone, Debug)]
struct Args {
    fixture: PathBuf,
    out: PathBuf,
    regions: Vec<String>,
    mips: Option<PathBuf>,
    render_width: u32,
}

#[derive(Clone, Debug, Default)]
struct MipChain {
    albedo: Vec<Vec<u8>>,
    normal: Vec<Vec<u8>>,
    roughness: Vec<Vec<u8>>,
}

#[derive(Clone, Debug)]
struct RegionCrop {
    id: String,
    width: u32,
    height: u32,
    physical_width_m: f32,
    physical_height_m: f32,
    wrap_u: bool,
    wrap_v: bool,
    albedo_rgba: Vec<u8>,
    normal_rgba: Vec<u8>,
    roughness_rgba: Vec<u8>,
    mips: Option<MipChain>,
}

fn sha256(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn parse_args() -> Result<Args, String> {
    let mut fixture = None;
    let mut out = None;
    let mut regions = Vec::new();
    let mut mips = None;
    let mut render_width = 1024_u32;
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
            "--out" => out = Some(PathBuf::from(args.next().ok_or("--out needs a path")?)),
            "--region" => regions.push(args.next().ok_or("--region needs an id")?),
            "--mips" => {
                mips = Some(PathBuf::from(
                    args.next().ok_or("--mips needs a directory")?,
                ))
            }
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
    let out = out.ok_or("--out <dir> is required")?;
    if regions.is_empty() {
        regions = DEFAULT_REGIONS.iter().map(|s| s.to_string()).collect();
    }
    if render_width == 0 {
        return Err("--render-width must be positive".into());
    }
    Ok(Args {
        fixture,
        out,
        regions,
        mips,
        render_width,
    })
}

fn load_region(
    fixture: &Path,
    spec: &TrimSheetSpec,
    region_id: &str,
    mips_root: Option<&Path>,
) -> Result<RegionCrop, Box<dyn Error>> {
    let region = spec
        .regions
        .iter()
        .find(|r| r.id == region_id)
        .ok_or_else(|| format!("region '{region_id}' is not in trim_sheet_spec"))?;
    let albedo = image::open(fixture.join("albedo_srgb.png"))?.to_rgb8();
    let normal = image::open(fixture.join("normal_gl.png"))?.to_rgb8();
    let roughness = image::open(fixture.join("roughness.png"))?.to_luma8();
    if albedo.dimensions() != (spec.pixel_width, spec.pixel_height)
        || normal.dimensions() != (spec.pixel_width, spec.pixel_height)
        || roughness.dimensions() != (spec.pixel_width, spec.pixel_height)
    {
        return Err("map dimensions do not match trim_sheet_spec".into());
    }
    let px = &region.pixel_rect;
    let n = (px.width * px.height) as usize;
    let mut albedo_rgba = Vec::with_capacity(n * 4);
    let mut normal_rgba = Vec::with_capacity(n * 4);
    let mut roughness_rgba = Vec::with_capacity(n * 4);
    for y in px.y..px.y + px.height {
        for x in px.x..px.x + px.width {
            let a = albedo.get_pixel(x, y);
            albedo_rgba.extend_from_slice(&[a[0], a[1], a[2], 255]);
            let nrm = normal.get_pixel(x, y);
            normal_rgba.extend_from_slice(&[nrm[0], nrm[1], nrm[2], 255]);
            let r = roughness.get_pixel(x, y)[0];
            roughness_rgba.extend_from_slice(&[0, r, 0, 255]);
        }
    }
    let mut mips = None;
    if let Some(root) = mips_root {
        let dir = root.join("mips").join(region_id);
        let mut chain = MipChain::default();
        let mut level = 1_u32;
        loop {
            let albedo_path = dir.join(format!("mip_{level}_albedo.png"));
            if !albedo_path.exists() {
                break;
            }
            let mw = (px.width >> level).max(1);
            let mh = (px.height >> level).max(1);
            let albedo_img = image::open(&albedo_path)?.to_rgb8();
            let normal_img =
                image::open(dir.join(format!("mip_{level}_normal_from_height.png")))?.to_rgb8();
            let roughness_img =
                image::open(dir.join(format!("mip_{level}_roughness.png")))?.to_luma8();
            if albedo_img.dimensions() != (mw, mh)
                || normal_img.dimensions() != (mw, mh)
                || roughness_img.dimensions() != (mw, mh)
            {
                return Err(format!("mip {level} for {region_id} has wrong dimensions").into());
            }
            let mut albedo_rgba = Vec::with_capacity((mw * mh * 4) as usize);
            for p in albedo_img.as_raw().chunks_exact(3) {
                albedo_rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
            }
            chain.albedo.push(albedo_rgba);
            // RGB8 -> RGBA8 (preserve raw normal components).
            let mut normal_rgba = Vec::with_capacity((mw * mh * 4) as usize);
            for p in normal_img.as_raw().chunks_exact(3) {
                normal_rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
            }
            chain.normal.push(normal_rgba);
            chain.roughness.push(
                roughness_img
                    .into_raw()
                    .into_iter()
                    .flat_map(|v| [0, v, 0, 255])
                    .collect(),
            );
            level += 1;
            if level > 12 {
                return Err("mip chain exceeds the supported sanity bound".into());
            }
        }
        if level == 1 {
            return Err(
                format!("--mips supplied but no mip_1_albedo.png found for {region_id}").into(),
            );
        }
        mips = Some(chain);
    }
    Ok(RegionCrop {
        id: region.id.clone(),
        width: px.width,
        height: px.height,
        physical_width_m: region.physical_rect.width,
        physical_height_m: region.physical_rect.height,
        wrap_u: region.wrap_u,
        wrap_v: region.wrap_v,
        albedo_rgba,
        normal_rgba,
        roughness_rgba,
        mips,
    })
}

fn region_sampler(wrap_u: bool, wrap_v: bool) -> wgpu::SamplerDescriptor<'static> {
    wgpu::SamplerDescriptor {
        label: Some("trim_engine_proof_region_sampler"),
        address_mode_u: if wrap_u {
            wgpu::AddressMode::Repeat
        } else {
            wgpu::AddressMode::ClampToEdge
        },
        address_mode_v: if wrap_v {
            wgpu::AddressMode::Repeat
        } else {
            wgpu::AddressMode::ClampToEdge
        },
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    }
}

fn image_from_rgba(width: u32, height: u32, rgba: &[u8]) -> Result<ImportedImage, String> {
    ImportedImage::new(width, height, rgba.to_vec())
        .ok_or_else(|| "ImportedImage rejected the crop payload".to_owned())
}

fn quad_for_region(crop: &RegionCrop) -> HardwareDrawItem3D {
    let hw = crop.physical_width_m * 0.5;
    let hh = crop.physical_height_m * 0.5;
    let vertices = vec![
        // CCW when viewed from +Z. Top-left of the image has UV (0, 0).
        HardwareVertex3D {
            position: [-hw, -hh, 0.0],
            uv: [0.0, 1.0],
            normal: [0.0, 0.0, 1.0],
            ..Default::default()
        },
        HardwareVertex3D {
            position: [hw, -hh, 0.0],
            uv: [1.0, 1.0],
            normal: [0.0, 0.0, 1.0],
            ..Default::default()
        },
        HardwareVertex3D {
            position: [hw, hh, 0.0],
            uv: [1.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            ..Default::default()
        },
        HardwareVertex3D {
            position: [-hw, hh, 0.0],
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

fn proof_config() -> UnifiedPipelineConfig {
    let mut cfg = UnifiedPipelineConfig::default();
    cfg.scene.gi = GiEnvironment::minimal_ambient([0.05, 0.06, 0.075], 0.18);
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

fn camera_for(crop: &RegionCrop, out_w: u32, out_h: u32) -> PerspectiveCamera3D {
    let fov_y = 30.0_f32.to_radians();
    let aspect = out_w as f32 / out_h as f32;
    let tan = (fov_y * 0.5).tan();
    let margin = 1.06;
    let d_h = (crop.physical_height_m * 0.5 * margin) / tan;
    let d_w = (crop.physical_width_m * 0.5 * margin) / (tan * aspect);
    let distance = d_h.max(d_w).max(0.1);
    let mut camera = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, distance), 30.0, aspect);
    camera.look_at(Vec3::ZERO, Vec3::Y);
    camera
}

fn save_rgba(output: &[u8], width: u32, height: u32, path: &Path) -> Result<(), Box<dyn Error>> {
    let image = RgbaImage::from_raw(width, height, output.to_vec())
        .ok_or("renderer returned an unexpected RGBA byte count")?;
    image.save(path)?;
    Ok(())
}

fn side_by_side(left: &RgbImage, right: &RgbImage) -> RgbImage {
    let (w, h) = left.dimensions();
    let mut out = RgbImage::new(w * 2 + 4, h);
    for y in 0..h {
        for x in 0..w {
            out.put_pixel(x, y, *left.get_pixel(x, y));
            out.put_pixel(w + 4 + x, y, *right.get_pixel(x, y));
        }
        for x in w..w + 4 {
            out.put_pixel(x, y, Rgb([255, 255, 255]));
        }
    }
    out
}

fn artifact_record(path: &Path, role: &str) -> Result<Value, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let dimensions = image::image_dimensions(path)?;
    Ok(json!({
        "role": role,
        "file": path.file_name().and_then(|s| s.to_str()).unwrap_or_default(),
        "width": dimensions.0,
        "height": dimensions.1,
        "bytes": bytes.len(),
        "sha256": sha256(&bytes),
    }))
}

fn render_region(
    device: &WgpuRenderDevice,
    renderer: &mut UnifiedSceneRenderer,
    crop: &RegionCrop,
    out: &Path,
    requested_width: u32,
) -> Result<Value, Box<dyn Error>> {
    let out_w = requested_width;
    let out_h = ((out_w * crop.height + crop.width / 2) / crop.width).max(1);
    let camera = camera_for(crop, out_w, out_h);
    let mut input = UnifiedRenderFrameInput::new(out_w, out_h, camera);
    input.config = proof_config();
    input.draw_items.push(quad_for_region(crop));
    input.lights.push(ClusteredLight3D::directional(
        [0.58, -0.48, -0.66],
        [1.0, 0.95, 0.85],
        3.4,
        false,
    ));

    let albedo_image = image_from_rgba(crop.width, crop.height, &crop.albedo_rgba)?;
    input.imported_pbr_textures = vec![Some(Arc::new(ImportedPbrTextures {
        albedo: Some(albedo_image),
        uv_sampler: Some(region_sampler(crop.wrap_u, crop.wrap_v)),
        ..Default::default()
    }))];
    let flat = renderer.render_frame(Some(device), &input)?;
    if !flat.used_hardware_gpu {
        return Err("unified renderer did not use the hardware GPU".into());
    }

    let full_maps = ImportedPbrTextures {
        albedo: Some(image_from_rgba(crop.width, crop.height, &crop.albedo_rgba)?),
        normal: Some(image_from_rgba(crop.width, crop.height, &crop.normal_rgba)?),
        roughness: Some(image_from_rgba(
            crop.width,
            crop.height,
            &crop.roughness_rgba,
        )?),
        // This proof compares albedo/normal/roughness only; no AO map, as before AO existed.
        ambient_occlusion: None,
        uv_sampler: Some(region_sampler(crop.wrap_u, crop.wrap_v)),
    };
    input.imported_pbr_textures = vec![Some(Arc::new(full_maps))];
    let full = renderer.render_frame(Some(device), &input)?;
    if !full.used_hardware_gpu {
        return Err("unified renderer did not use the hardware GPU (full material)".into());
    }

    let flat_path = out.join(format!("engine_flat_{}.png", crop.id));
    let full_path = out.join(format!("engine_full_{}.png", crop.id));
    let comparison_path = out.join(format!("engine_comparison_{}.png", crop.id));
    save_rgba(&flat.rgba8, out_w, out_h, &flat_path)?;
    save_rgba(&full.rgba8, out_w, out_h, &full_path)?;
    let flat_rgb = rgba8_to_rgb(&flat.rgba8, out_w, out_h);
    let full_rgb = rgba8_to_rgb(&full.rgba8, out_w, out_h);
    side_by_side(&flat_rgb, &full_rgb).save(&comparison_path)?;

    let mut artifacts = vec![
        artifact_record(&flat_path, "flat_albedo_only")?,
        artifact_record(&full_path, "full_albedo_normal_roughness")?,
        artifact_record(&comparison_path, "comparison")?,
    ];
    let mut mip_record = Value::Null;
    if let Some(chain) = &crop.mips {
        let albedo = image_from_rgba(crop.width, crop.height, &crop.albedo_rgba)?
            .with_mip_levels(chain.albedo.clone())
            .ok_or("ImportedImage rejected the albedo mip chain")?;
        let normal = image_from_rgba(crop.width, crop.height, &crop.normal_rgba)?
            .with_mip_levels(chain.normal.clone())
            .ok_or("ImportedImage rejected the normal mip chain")?;
        let roughness = image_from_rgba(crop.width, crop.height, &crop.roughness_rgba)?
            .with_mip_levels(chain.roughness.clone())
            .ok_or("ImportedImage rejected the roughness mip chain")?;
        input.imported_pbr_textures = vec![Some(Arc::new(ImportedPbrTextures {
            albedo: Some(albedo),
            normal: Some(normal),
            roughness: Some(roughness),
            ambient_occlusion: None,
            uv_sampler: Some(region_sampler(crop.wrap_u, crop.wrap_v)),
        }))];
        let mip_full = renderer.render_frame(Some(device), &input)?;
        if !mip_full.used_hardware_gpu {
            return Err("unified renderer did not use the hardware GPU (mip chain)".into());
        }
        let mips_path = out.join(format!("engine_mips_on_{}.png", crop.id));
        save_rgba(&mip_full.rgba8, out_w, out_h, &mips_path)?;
        let mip_rgb = rgba8_to_rgb(&mip_full.rgba8, out_w, out_h);
        let mips_comparison_path = out.join(format!("engine_mips_comparison_{}.png", crop.id));
        side_by_side(&full_rgb, &mip_rgb).save(&mips_comparison_path)?;
        artifacts.push(artifact_record(&mips_path, "full_with_mips")?);
        artifacts.push(artifact_record(
            &mips_comparison_path,
            "mips_off_vs_on_comparison",
        )?);
        mip_record = json!({
            "level_count": 1 + chain.albedo.len(),
            "textures_with_mips": ["albedo", "normal_from_height", "roughness"],
            "mip_filter": "trilinear imported-material sampler (mipmap_filter=Linear)",
            "mips_off_vs_on_mean_abs_rgb_u8": mean_abs_rgb(&full.rgba8, &mip_full.rgba8),
            "mips_off_vs_on_changed_pixels": changed_rgb_pixels(&full.rgba8, &mip_full.rgba8),
            "mips_enabled_frame_total_ms": mip_full.total_frame_ms,
        });
    }
    Ok(json!({
        "region_id": crop.id,
        "source_crop_px": [crop.width, crop.height],
        "render_px": [out_w, out_h],
        "physical_size_m": [crop.physical_width_m, crop.physical_height_m],
        "flat_albedo_only_mean_abs_rgb_u8": mean_abs_rgb(&flat.rgba8, &full.rgba8),
        "flat_vs_full_changed_pixels": changed_rgb_pixels(&flat.rgba8, &full.rgba8),
        "total_pixels": out_w * out_h,
        "flat_frame_total_ms": flat.total_frame_ms,
        "full_frame_total_ms": full.total_frame_ms,
        "used_hardware_gpu": full.used_hardware_gpu,
        "mips": mip_record,
        "artifacts": artifacts,
    }))
}

fn rgba8_to_rgb(rgba: &[u8], width: u32, height: u32) -> RgbImage {
    let mut out = RgbImage::new(width, height);
    for (i, pixel) in rgba.chunks_exact(4).enumerate() {
        out.put_pixel(
            (i as u32) % width,
            (i as u32) / width,
            Rgb([pixel[0], pixel[1], pixel[2]]),
        );
    }
    out
}

fn mean_abs_rgb(a: &[u8], b: &[u8]) -> f64 {
    let mut sum = 0_u64;
    let mut count = 0_u64;
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for k in 0..3 {
            sum += u64::from(pa[k].abs_diff(pb[k]));
            count += 1;
        }
    }
    sum as f64 / count.max(1) as f64
}

fn changed_rgb_pixels(a: &[u8], b: &[u8]) -> u64 {
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(pa, pb)| pa[..3] != pb[..3])
        .count() as u64
}

fn main() {
    if let Err(error) = run() {
        eprintln!("matsynth_trim_engine_proof: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = parse_args().map_err(std::io::Error::other)?;
    let spec: TrimSheetSpec =
        serde_json::from_slice(&fs::read(args.fixture.join("trim_sheet_spec.json"))?)?;
    spec.validate().map_err(std::io::Error::other)?;
    fs::create_dir_all(&args.out)?;

    let device = WgpuRenderDevice::new_or_fallback();
    if !device.is_hardware_accelerated() {
        return Err("matsynth_trim_engine_proof requires a hardware GPU".into());
    }
    let mut renderer = UnifiedSceneRenderer::new(Some(&device));

    let mut records = Vec::new();
    for id in &args.regions {
        let crop = load_region(&args.fixture, &spec, id, args.mips.as_deref())?;
        records.push(render_region(
            &device,
            &mut renderer,
            &crop,
            &args.out,
            args.render_width,
        )?);
    }
    let limitations = if args.mips.is_some() {
        vec![
            "One textured quad in the real unified renderer, not a full scene or mesh bake.",
            "ImportedPbrTextures has no AO map: local AO is not part of this render.",
            "Mip chains are per-region only; the packed atlas still has zero gutter and must not be sampled across regions.",
            "No POM/parallax, anisotropic filtering, compressed textures, GI, shadow map, streaming or performance claim.",
            "No comparison to external AAA references.",
        ]
    } else {
        vec![
            "One textured quad in the real unified renderer, not a full scene or mesh bake.",
            "ImportedPbrTextures has no AO map: local AO is not part of this render.",
            "No POM/parallax, mip/gutter chain, GI, shadow map, texture streaming or performance claim.",
            "No comparison to external AAA references.",
        ]
    };
    let manifest = json!({
        "schema": "foreplay.matsynth_trim_engine_proof",
        "schema_version": 1,
        "date": "2026-12-21",
        "kind": "real_unified_renderer_textured_quad_capture",
        "adapter": device.adapter_summary(),
        "fixture": args.fixture,
        "camera": {
            "projection": "perspective",
            "fov_y_degrees": 30.0,
            "world_plane": "XY",
            "top_left_uv": [0.0, 0.0],
        },
        "directional_light_travel_direction_world": [0.58, -0.48, -0.66],
        "directional_light_color": [1.0, 0.95, 0.85],
        "directional_light_energy": 3.4,
        "materials": {
            "flat": "ImportedPbrTextures albedo only",
            "full": "ImportedPbrTextures albedo + tangent normal + roughness (G)",
            "with_mips": "same full material with per-region mip chains via ImportedImage::with_mip_levels",
            "uv_sampler": "per-region sampler from TrimSheetSpec wrap flags: U=wrap_u, V=wrap_v; linear/trilinear",
        },
        "mip_source": args.mips,
        "regions": records,
        "limitations": limitations,
    });
    fs::write(
        args.out.join("engine_proof_manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    let mut html = String::from(
        "<!doctype html><meta charset=\"utf-8\"><title>MatSynth engine proof</title>\
         <style>body{font:14px system-ui;background:#111;color:#eee;margin:24px;max-width:1500px}\
         .pair{margin:24px 0;padding:12px;border:1px solid #333;border-radius:8px}\
         .pair img{width:100%;height:auto;display:block}.cap{color:#b9b9b9}\
         code{color:#f0c987}</style>\
         <h1>MatSynth trim — real unified renderer proof</h1>\
         <p>CPU-generated fixture maps sampled through <code>ImportedPbrTextures</code> in the real Foreplay unified renderer. \
         Same camera and directional light for both panels.</p>",
    );
    for record in manifest["regions"].as_array().cloned().unwrap_or_default() {
        let id = record["region_id"].as_str().unwrap_or_default();
        html.push_str(&format!(
            "<div class=\"pair\"><h2>{id}</h2><img src=\"engine_comparison_{id}.png\" alt=\"engine proof\">\
             <p class=\"cap\">Left: albedo-only engine capture. Right: albedo + tangent normal + roughness. \
             No AO, POM, mip chain, GI or shadows in this proof.</p></div>"
        ));
        if record["mips"].is_object() {
            html.push_str(&format!(
                "<div class=\"pair\"><h2>{id} — minified mip comparison</h2>\
                 <img src=\"engine_mips_comparison_{id}.png\" alt=\"mip comparison\">\
                 <p class=\"cap\">Left: full material with level-0 maps only. \
                 Right: same shader with uploaded per-region height-aware mip chains (trilinear). \
                 Small render width forces the sampler into a minified mip.</p></div>"
            ));
        }
    }
    fs::write(args.out.join("index.html"), html)?;
    Ok(())
}
