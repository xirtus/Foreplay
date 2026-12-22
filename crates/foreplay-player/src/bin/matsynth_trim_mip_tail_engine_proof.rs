// SPDX-License-Identifier: MPL-2.0
//! Real unified-renderer consumer proof for the validated per-region trim-sheet
//! mip-tail contract (`foreplay_ir::trim_mip_tail`).
//!
//! The contract (`docs/design/matsynth-trim-mip-tail-contract-v1`) covers all 12
//! MatSynth baseline regions with 7 standalone levels each (84 levels, 336 PNG
//! artifacts). This binary consumes that manifest directly:
//!
//! 1. parse `TrimMipTailManifest` with the `foreplay_ir` type and validate it
//!    against the fixture's `TrimSheetSpec` (`validate_against_spec`);
//! 2. re-read every manifest-referenced PNG (bytes, SHA-256, dimensions);
//! 3. for each selected region decode the manifest paths into RGBA8 and upload
//!    albedo / normal / roughness / AO through the production
//!    `ImportedImage::with_mip_levels` + `ImportedPbrTextures.uv_sampler` path;
//! 4. render the same textured quad in the real `UnifiedSceneRenderer` twice:
//!    level-0-only maps (mip tail off) and the 7-level per-region tail (on);
//! 5. write per-region off/on/comparison/diff PNGs, `manifest.json` and
//!    `index.html`, recording hashes, dimensions and pixels-per-metre.
//!
//! The proof does not repack the packed 12-region atlas (still 0 px gutter) and
//! makes no quality ranking or performance claim.

#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bevy_math::{Mat4, Vec3};
use foreplay_ir::trim_mip_tail::{
    TrimMipTailArtifact, TrimMipTailLevel, TrimMipTailManifest, TrimMipTailRegion,
};
use foreplay_ir::trim_sheet::{TrimSheetRegion, TrimSheetSpec};
use foreplay_render::{
    ClusteredLight3D, GiEnvironment, HardwareDrawItem3D, HardwareVertex3D, ImportedImage,
    ImportedPbrTextures, PerspectiveCamera3D, PmremCubemap, UnifiedPipelineConfig,
    UnifiedRenderFrameInput, UnifiedSceneRenderer, WgpuRenderDevice,
};
use image::{GenericImageView, Rgb, RgbImage, RgbaImage};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const USAGE: &str = "\
matsynth_trim_mip_tail_engine_proof — real unified-renderer consumer proof for the
validated per-region MatSynth mip-tail contract (all 12 regions by default)

USAGE:
    cargo run -p foreplay-player --bin matsynth_trim_mip_tail_engine_proof --locked -- \\
        --fixture <dir> --manifest <mip_tail_manifest.json> --out <dir> \\
        [--region <id>]... [--render-width <px>]

    --fixture <dir>     matsynth_trim_baseline_fixture dir (trim_sheet_spec.json)
    --manifest <path>   TrimMipTailManifest; artifact paths resolve relative to it
    --out <dir>         Output directory (created if missing)
    --region <id>       Render only this region; repeatable. Default: every manifest
                        region (all 12). Contract + file validation still covers
                        the whole manifest.
    --render-width <px> Output width (default 192: small enough that the hardware
                        trilinear sampler minifies the region's own mip tail)
";

/// 192 px wide keeps the top (2 m wide) regions at 96 px/m, i.e. ~8x minified
/// from the 768 px/m level-0 source, so the hardware sampler selects mips.
const DEFAULT_RENDER_WIDTH: u32 = 192;

#[derive(Clone, Debug)]
struct Args {
    fixture: PathBuf,
    manifest: PathBuf,
    out: PathBuf,
    regions: Vec<String>,
    render_width: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Channel {
    Albedo,
    Normal,
    Roughness,
    Ao,
}

impl Channel {
    const ALL: [Channel; 4] = [
        Channel::Albedo,
        Channel::Normal,
        Channel::Roughness,
        Channel::Ao,
    ];

    fn key(self) -> &'static str {
        match self {
            Channel::Albedo => "albedo",
            Channel::Normal => "normal_from_height",
            Channel::Roughness => "roughness",
            Channel::Ao => "ao",
        }
    }

    fn artifact<'a>(self, level: &'a TrimMipTailLevel) -> &'a TrimMipTailArtifact {
        match self {
            Channel::Albedo => &level.albedo,
            Channel::Normal => &level.normal_from_height,
            Channel::Roughness => &level.roughness,
            Channel::Ao => &level.ao,
        }
    }
}

#[derive(Clone, Debug)]
struct LevelPayload {
    width: u32,
    height: u32,
    /// Tightly packed RGBA8 for this level (level 0 is the base image).
    rgba: Vec<u8>,
}

#[derive(Clone, Debug, Default)]
struct RegionMaps {
    albedo: Vec<LevelPayload>,
    normal: Vec<LevelPayload>,
    roughness: Vec<LevelPayload>,
    ao: Vec<LevelPayload>,
}

impl RegionMaps {
    fn channel(&self, channel: Channel) -> &[LevelPayload] {
        match channel {
            Channel::Albedo => &self.albedo,
            Channel::Normal => &self.normal,
            Channel::Roughness => &self.roughness,
            Channel::Ao => &self.ao,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct FileVerification {
    files_checked: usize,
    dimension_checks: usize,
    total_bytes: u64,
}

impl FileVerification {
    fn to_json(&self) -> Value {
        json!({
            "files_checked": self.files_checked,
            "dimension_checks": self.dimension_checks,
            "total_bytes": self.total_bytes,
            "sha256_mismatches": 0,
            "byte_length_mismatches": 0,
            "dimension_mismatches": 0,
        })
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

fn parse_args() -> Result<Args, String> {
    let mut fixture = None;
    let mut manifest = None;
    let mut out = None;
    let mut regions: Vec<String> = Vec::new();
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
            "--region" => {
                let id = args.next().ok_or("--region needs an id")?;
                if !regions.contains(&id) {
                    regions.push(id);
                }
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
    let manifest = manifest.ok_or("--manifest <mip_tail_manifest.json> is required")?;
    let out = out.ok_or("--out <dir> is required")?;
    if render_width == 0 {
        return Err("--render-width must be positive".into());
    }
    Ok(Args {
        fixture,
        manifest,
        out,
        regions,
        render_width,
    })
}

/// Re-read every manifest-referenced artifact and compare byte length, SHA-256
/// and PNG dimensions with the typed contract (same obligations as the
/// generator's `validate` subcommand).
fn verify_artifacts(
    manifest: &TrimMipTailManifest,
    root: &Path,
) -> Result<FileVerification, Box<dyn Error>> {
    let mut verification = FileVerification::default();
    for region in &manifest.regions {
        for level in &region.levels {
            for channel in Channel::ALL {
                let artifact = channel.artifact(level);
                let full_path = root.join(&artifact.path);
                let bytes = fs::read(&full_path).map_err(|error| {
                    format!(
                        "{} mip {} {}: cannot read {}: {error}",
                        region.region_id,
                        level.level,
                        channel.key(),
                        full_path.display()
                    )
                })?;
                if bytes.len() as u64 != artifact.bytes {
                    return Err(format!(
                        "{}: manifest bytes {} != file bytes {}",
                        artifact.path,
                        artifact.bytes,
                        bytes.len()
                    )
                    .into());
                }
                let digest = sha256_hex(&bytes);
                if digest != artifact.sha256 {
                    return Err(format!(
                        "{}: sha256 mismatch (manifest {}, file {digest})",
                        artifact.path, artifact.sha256
                    )
                    .into());
                }
                let (width, height) = image::image_dimensions(&full_path)?;
                if width != level.width || height != level.height {
                    return Err(format!(
                        "{}: png is {width}x{height}, manifest says {}x{}",
                        artifact.path, level.width, level.height
                    )
                    .into());
                }
                verification.files_checked += 1;
                verification.dimension_checks += 1;
                verification.total_bytes += artifact.bytes;
            }
        }
    }
    Ok(verification)
}

/// Decode one manifest-contained level PNG into tightly packed RGBA8.
///
/// Channel packing matches the existing imported-material proof:
/// * albedo and normal are RGB8 with alpha 255;
/// * roughness is luma in G with a clean 255 metalness channel (the draw's
///   metallic factor is 0, so roughness-only maps keep their semantics);
/// * AO is luma replicated in R (the shader samples `.r`).
fn decode_level_payload(
    level: &TrimMipTailLevel,
    channel: Channel,
    bytes: &[u8],
) -> Result<LevelPayload, String> {
    let image = image::load_from_memory(bytes).map_err(|error| {
        format!(
            "mip {} {}: PNG decode failed: {error}",
            level.level,
            channel.key()
        )
    })?;
    let (width, height) = image.dimensions();
    if width != level.width || height != level.height {
        return Err(format!(
            "mip {} {}: decoded {width}x{height}, manifest says {}x{}",
            level.level,
            channel.key(),
            level.width,
            level.height
        ));
    }
    let pixel_count = (width as usize) * (height as usize);
    let mut rgba = Vec::with_capacity(pixel_count * 4);
    match channel {
        Channel::Albedo | Channel::Normal => {
            for pixel in image.to_rgb8().as_raw().chunks_exact(3) {
                rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
            }
        }
        Channel::Roughness => {
            for value in image.to_luma8().into_raw() {
                rgba.extend_from_slice(&[0, value, 255, 255]);
            }
        }
        Channel::Ao => {
            for value in image.to_luma8().into_raw() {
                rgba.extend_from_slice(&[value, value, value, 255]);
            }
        }
    }
    if rgba.len() != pixel_count * 4 {
        return Err(format!(
            "mip {} {}: unexpected decoded payload length {}",
            level.level,
            channel.key(),
            rgba.len()
        ));
    }
    Ok(LevelPayload {
        width,
        height,
        rgba,
    })
}

/// Read the manifest-referenced level PNGs for one region (paths come from the
/// manifest, not from a reconstructed naming convention).
fn load_region_maps(
    manifest_dir: &Path,
    region: &TrimMipTailRegion,
) -> Result<RegionMaps, Box<dyn Error>> {
    let mut maps = RegionMaps::default();
    for level in &region.levels {
        for channel in Channel::ALL {
            let artifact = channel.artifact(level);
            let full_path = manifest_dir.join(&artifact.path);
            let bytes = fs::read(&full_path).map_err(|error| {
                format!(
                    "{} mip {} {}: cannot read {}: {error}",
                    region.region_id,
                    level.level,
                    channel.key(),
                    full_path.display()
                )
            })?;
            let payload = decode_level_payload(level, channel, &bytes)
                .map_err(|reason| format!("{} mip {}: {reason}", region.region_id, level.level))?;
            match channel {
                Channel::Albedo => maps.albedo.push(payload),
                Channel::Normal => maps.normal.push(payload),
                Channel::Roughness => maps.roughness.push(payload),
                Channel::Ao => maps.ao.push(payload),
            }
        }
    }
    Ok(maps)
}

fn region_sampler(wrap_u: bool, wrap_v: bool) -> wgpu::SamplerDescriptor<'static> {
    wgpu::SamplerDescriptor {
        label: Some("trim_mip_tail_engine_proof_region_sampler"),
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

fn channel_image(levels: &[LevelPayload], with_mips: bool) -> Result<ImportedImage, String> {
    let base = levels
        .first()
        .ok_or_else(|| "channel has no level-0 payload".to_string())?;
    let image = ImportedImage::new(base.width, base.height, base.rgba.clone())
        .ok_or_else(|| "ImportedImage rejected the level-0 payload".to_string())?;
    if !with_mips {
        return Ok(image);
    }
    let levels: Vec<Vec<u8>> = levels[1..].iter().map(|level| level.rgba.clone()).collect();
    image
        .with_mip_levels(levels)
        .ok_or_else(|| "ImportedImage::with_mip_levels rejected the manifest chain".to_string())
}

fn imported_material(
    maps: &RegionMaps,
    with_mips: bool,
    include_ao: bool,
    wrap_u: bool,
    wrap_v: bool,
) -> Result<ImportedPbrTextures, String> {
    Ok(ImportedPbrTextures {
        albedo: Some(channel_image(&maps.albedo, with_mips)?),
        normal: Some(channel_image(&maps.normal, with_mips)?),
        roughness: Some(channel_image(&maps.roughness, with_mips)?),
        ambient_occlusion: if include_ao {
            Some(channel_image(&maps.ao, with_mips)?)
        } else {
            None
        },
        uv_sampler: Some(region_sampler(wrap_u, wrap_v)),
    })
}

fn quad_for_region(physical_width_m: f32, physical_height_m: f32) -> HardwareDrawItem3D {
    let half_width = physical_width_m * 0.5;
    let half_height = physical_height_m * 0.5;
    let vertices = vec![
        // CCW when viewed from +Z. Top-left of the image has UV (0, 0).
        HardwareVertex3D {
            position: [-half_width, -half_height, 0.0],
            uv: [0.0, 1.0],
            normal: [0.0, 0.0, 1.0],
            ..Default::default()
        },
        HardwareVertex3D {
            position: [half_width, -half_height, 0.0],
            uv: [1.0, 1.0],
            normal: [0.0, 0.0, 1.0],
            ..Default::default()
        },
        HardwareVertex3D {
            position: [half_width, half_height, 0.0],
            uv: [1.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            ..Default::default()
        },
        HardwareVertex3D {
            position: [-half_width, half_height, 0.0],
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

fn camera_for(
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

fn save_rgba(output: &[u8], width: u32, height: u32, path: &Path) -> Result<(), Box<dyn Error>> {
    let image = RgbaImage::from_raw(width, height, output.to_vec())
        .ok_or("renderer returned an unexpected RGBA byte count")?;
    image.save(path)?;
    Ok(())
}

fn rgba8_to_rgb(rgba: &[u8], width: u32, height: u32) -> RgbImage {
    let mut out = RgbImage::new(width, height);
    for (index, pixel) in rgba.chunks_exact(4).enumerate() {
        out.put_pixel(
            (index as u32) % width,
            (index as u32) / width,
            Rgb([pixel[0], pixel[1], pixel[2]]),
        );
    }
    out
}

fn side_by_side(left: &RgbImage, right: &RgbImage) -> RgbImage {
    let (width, height) = left.dimensions();
    let mut out = RgbImage::new(width * 2 + 4, height);
    for y in 0..height {
        for x in 0..width {
            out.put_pixel(x, y, *left.get_pixel(x, y));
            out.put_pixel(width + 4 + x, y, *right.get_pixel(x, y));
        }
        for x in width..width + 4 {
            out.put_pixel(x, y, Rgb([255, 255, 255]));
        }
    }
    out
}

/// Max-channel absolute RGB difference, amplified for visibility (mip off->on).
fn difference_image(
    before: &[u8],
    after: &[u8],
    width: u32,
    height: u32,
    amplify: u32,
) -> RgbImage {
    let mut out = RgbImage::new(width, height);
    for (index, (left, right)) in before
        .chunks_exact(4)
        .zip(after.chunks_exact(4))
        .enumerate()
    {
        let delta = (0..3)
            .map(|channel| left[channel].abs_diff(right[channel]))
            .max()
            .unwrap_or(0);
        let value = (u32::from(delta) * amplify).min(255) as u8;
        out.put_pixel(
            (index as u32) % width,
            (index as u32) / width,
            Rgb([value, value, value]),
        );
    }
    out
}

fn changed_rgb_pixels(before: &[u8], after: &[u8]) -> u64 {
    before
        .chunks_exact(4)
        .zip(after.chunks_exact(4))
        .filter(|(left, right)| left[..3] != right[..3])
        .count() as u64
}

fn changed_rgb_pixels_ge(before: &[u8], after: &[u8], threshold: u8) -> u64 {
    before
        .chunks_exact(4)
        .zip(after.chunks_exact(4))
        .filter(|(left, right)| {
            (0..3).any(|channel| left[channel].abs_diff(right[channel]) >= threshold)
        })
        .count() as u64
}

fn mean_abs_rgb(before: &[u8], after: &[u8]) -> f64 {
    let mut sum = 0_u64;
    let mut count = 0_u64;
    for (left, right) in before.chunks_exact(4).zip(after.chunks_exact(4)) {
        for channel in 0..3 {
            sum += u64::from(left[channel].abs_diff(right[channel]));
            count += 1;
        }
    }
    sum as f64 / count.max(1) as f64
}

fn max_abs_rgb(before: &[u8], after: &[u8]) -> u32 {
    before
        .chunks_exact(4)
        .zip(after.chunks_exact(4))
        .map(|(left, right)| {
            (0..3)
                .map(|channel| u32::from(left[channel].abs_diff(right[channel])))
                .max()
                .unwrap_or(0)
        })
        .max()
        .unwrap_or(0)
}

fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

fn delta_record(before: &[u8], after: &[u8], total_pixels: u64) -> Value {
    let changed = changed_rgb_pixels(before, after);
    json!({
        "changed_pixels": changed,
        "total_pixels": total_pixels,
        "changed_pixel_ratio": if total_pixels == 0 {
            0.0
        } else {
            changed as f64 / total_pixels as f64
        },
        "changed_pixels_ge_8": changed_rgb_pixels_ge(before, after, 8),
        "mean_abs_rgb_u8": mean_abs_rgb(before, after),
        "max_abs_rgb_u8": max_abs_rgb(before, after),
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

#[allow(clippy::too_many_arguments)]
fn render_region(
    device: &WgpuRenderDevice,
    renderer: &mut UnifiedSceneRenderer,
    spec_region: &TrimSheetRegion,
    manifest_region: &TrimMipTailRegion,
    maps: &RegionMaps,
    out: &Path,
    requested_width: u32,
) -> Result<Value, Box<dyn Error>> {
    let source_width = manifest_region.levels[0].width;
    let source_height = manifest_region.levels[0].height;
    let physical_width_m = spec_region.physical_rect.width;
    let physical_height_m = spec_region.physical_rect.height;
    let out_w = requested_width;
    let out_h = ((out_w * source_height + source_width / 2) / source_width).max(1);
    let camera = camera_for(physical_width_m, physical_height_m, out_w, out_h);
    let mut input = UnifiedRenderFrameInput::new(out_w, out_h, camera);
    input.config = proof_config();
    input
        .draw_items
        .push(quad_for_region(physical_width_m, physical_height_m));
    input.lights.push(ClusteredLight3D::directional(
        [0.58, -0.48, -0.66],
        [1.0, 0.95, 0.85],
        3.4,
        false,
    ));

    let total_pixels = u64::from(out_w) * u64::from(out_h);
    let offline = manifest_region
        .levels
        .first()
        .map(|level| level.level)
        .unwrap_or(0);
    assert_eq!(offline, 0, "validated manifests start at level 0");
    let level_count = manifest_region.levels.len();

    // 1) mip tail OFF: the same four maps, level 0 only (no with_mip_levels).
    input.imported_pbr_textures = vec![Some(Arc::new(imported_material(
        maps,
        false,
        true,
        spec_region.wrap_u,
        spec_region.wrap_v,
    )?))];
    let off = renderer.render_frame(Some(device), &input)?;
    if !off.used_hardware_gpu {
        return Err("unified renderer did not use the hardware GPU (mip tail off)".into());
    }

    // 2) mip tail ON: albedo/normal/roughness/AO base + manifest levels 1..=6.
    input.imported_pbr_textures = vec![Some(Arc::new(imported_material(
        maps,
        true,
        true,
        spec_region.wrap_u,
        spec_region.wrap_v,
    )?))];
    let on = renderer.render_frame(Some(device), &input)?;
    if !on.used_hardware_gpu {
        return Err("unified renderer did not use the hardware GPU (mip tail on)".into());
    }

    // 3) AO isolation: same 7-level chain on every map, AO map omitted.
    input.imported_pbr_textures = vec![Some(Arc::new(imported_material(
        maps,
        true,
        false,
        spec_region.wrap_u,
        spec_region.wrap_v,
    )?))];
    let without_ao = renderer.render_frame(Some(device), &input)?;
    if !without_ao.used_hardware_gpu {
        return Err("unified renderer did not use the hardware GPU (AO isolation)".into());
    }

    let off_path = out.join(format!(
        "mip_tail_engine_off_{}.png",
        manifest_region.region_id
    ));
    let on_path = out.join(format!(
        "mip_tail_engine_on_{}.png",
        manifest_region.region_id
    ));
    let comparison_path = out.join(format!(
        "mip_tail_engine_comparison_{}.png",
        manifest_region.region_id
    ));
    let diff_path = out.join(format!(
        "mip_tail_engine_diff_{}.png",
        manifest_region.region_id
    ));

    save_rgba(&off.rgba8, out_w, out_h, &off_path)?;
    save_rgba(&on.rgba8, out_w, out_h, &on_path)?;
    let off_rgb = rgba8_to_rgb(&off.rgba8, out_w, out_h);
    let on_rgb = rgba8_to_rgb(&on.rgba8, out_w, out_h);
    side_by_side(&off_rgb, &on_rgb).save(&comparison_path)?;
    difference_image(&off.rgba8, &on.rgba8, out_w, out_h, 4).save(&diff_path)?;

    let hierarchy: Vec<Value> = manifest_region
        .levels
        .iter()
        .map(|level| {
            json!({
                "level": level.level,
                "width": level.width,
                "height": level.height,
                "width_ppx_per_m": round2(level.width as f64 / physical_width_m as f64),
                "height_ppx_per_m": round2(level.height as f64 / physical_height_m as f64),
                "height_min_m": level.height_min_m,
                "height_max_m": level.height_max_m,
                "artifact_bytes": {
                    "albedo": level.albedo.bytes,
                    "normal_from_height": level.normal_from_height.bytes,
                    "roughness": level.roughness.bytes,
                    "ao": level.ao.bytes,
                },
                "artifact_sha256": {
                    "albedo": level.albedo.sha256,
                    "normal_from_height": level.normal_from_height.sha256,
                    "roughness": level.roughness.sha256,
                    "ao": level.ao.sha256,
                },
            })
        })
        .collect();

    let width_minification = source_width as f64 / out_w as f64;
    let artifacts = vec![
        artifact_record(&off_path, "mip_tail_off_level0_only")?,
        artifact_record(&on_path, "mip_tail_on_all_levels")?,
        artifact_record(&comparison_path, "mip_tail_off_vs_on_comparison")?,
        artifact_record(&diff_path, "mip_tail_off_vs_on_diff_x4_max_channel")?,
    ];

    Ok(json!({
        "region_id": manifest_region.region_id,
        "source_px": [source_width, source_height],
        "physical_size_m": [physical_width_m, physical_height_m],
        "wrap": { "u": spec_region.wrap_u, "v": spec_region.wrap_v },
        "render_px": [out_w, out_h],
        "ppx_per_m": {
            "level0_width": round2(source_width as f64 / physical_width_m as f64),
            "level0_height": round2(source_height as f64 / physical_height_m as f64),
            "render_width": round2(out_w as f64 / physical_width_m as f64),
            "render_height": round2(out_h as f64 / physical_height_m as f64),
            "width_minification": round2(width_minification),
            "estimated_lod": round2(width_minification.log2()),
        },
        "mip_levels_uploaded": level_count,
        "mip_maps_uploaded": ["albedo", "normal_from_height", "roughness", "ao"],
        "mip_hierarchy": hierarchy,
        "mips_off_vs_on": delta_record(&off.rgba8, &on.rgba8, total_pixels),
        "ao_on_vs_without_ao": delta_record(&without_ao.rgba8, &on.rgba8, total_pixels),
        "frame_total_ms": {
            "mip_tail_off": off.total_frame_ms,
            "mip_tail_on": on.total_frame_ms,
            "mip_tail_on_without_ao": without_ao.total_frame_ms,
        },
        "used_hardware_gpu": true,
        "artifacts": artifacts,
    }))
}

fn push_region_html(html: &mut String, record: &Value) {
    let id = record["region_id"].as_str().unwrap_or_default();
    let source = &record["source_px"];
    let render = &record["render_px"];
    let delta = &record["mips_off_vs_on"];
    let ppx = &record["ppx_per_m"];
    let _ = write!(
        html,
        "<div class=\"pair\"><h2>{id}</h2>\
         <img src=\"mip_tail_engine_comparison_{id}.png\" alt=\"mip tail off vs on for {id}\">\
         <p class=\"cap\">Left: level-0 maps only (mip tail off). Right: same albedo + tangent normal + roughness + AO \
         maps with the manifest's 7-level per-region chain uploaded through <code>ImportedImage::with_mip_levels</code> \
         and the region's <code>ImportedPbrTextures.uv_sampler</code> (U wrap={}, V wrap={}). \
         Source {}×{}; render {}×{}; level-0 {} px/m, render {} px/m, estimated LOD {:.2}.</p>\
         <p class=\"cap\">Changed pixels: {} / {} ({:.1}%) · mean abs RGB Δ {:.2}/255 · max Δ {} · \
         chain levels uploaded: {} per map (4 maps).</p>\
         <img src=\"mip_tail_engine_diff_{id}.png\" alt=\"off vs on absolute difference, x4\">\
         <p class=\"cap\">Abs max-channel diff off→on, ×4 amplified (black = identical).</p></div>",
        record["wrap"]["u"],
        record["wrap"]["v"],
        source[0],
        source[1],
        render[0],
        render[1],
        ppx["level0_width"].as_f64().unwrap_or_default(),
        ppx["render_width"].as_f64().unwrap_or_default(),
        ppx["estimated_lod"].as_f64().unwrap_or_default(),
        delta["changed_pixels"].as_u64().unwrap_or_default(),
        delta["total_pixels"].as_u64().unwrap_or_default(),
        100.0 * delta["changed_pixel_ratio"].as_f64().unwrap_or_default(),
        delta["mean_abs_rgb_u8"].as_f64().unwrap_or_default(),
        delta["max_abs_rgb_u8"].as_u64().unwrap_or_default(),
        record["mip_levels_uploaded"].as_u64().unwrap_or_default(),
    );
}

fn write_index(
    out: &Path,
    manifest: &Value,
    report: &Value,
    verification: &Value,
) -> Result<(), Box<dyn Error>> {
    let regions = manifest["regions"].as_array().cloned().unwrap_or_default();
    let totals = &manifest["totals"];
    let mut html = String::new();
    html.push_str(
        "<!doctype html><meta charset=\"utf-8\"><title>MatSynth mip-tail engine proof</title>\
         <style>body{font:14px system-ui;background:#111;color:#eee;margin:24px;max-width:1600px}\
         h1{font-size:22px}h2{font-size:17px;margin:0 0 8px}\
         table{border-collapse:collapse;width:100%;margin:16px 0}\
         th,td{border:1px solid #333;padding:4px 6px;text-align:right}th:first-child,td:first-child{text-align:left}\
         .pair{margin:24px 0;padding:12px;border:1px solid #333;border-radius:8px}\
         .pair img{width:100%;height:auto;display:block;margin-top:8px}\
         .cap{color:#b9b9b9;margin:8px 0}code{color:#f0c987}\
         .note{color:#b9b9b9;border-left:3px solid #555;padding-left:12px}</style>\
         <h1>MatSynth trim — 12-region per-region mip-tail engine proof (v1)</h1>\
         <p>Consumer proof for the validated <code>TrimMipTailManifest</code> contract: the manifest is parsed by the \
         <code>foreplay_ir</code> type, validated against the fixture <code>TrimSheetSpec</code>, every referenced PNG \
         is re-hashed, and the manifest's 7-level per-region chains are uploaded to the real Foreplay unified renderer \
         via <code>ImportedImage::with_mip_levels</code> + <code>ImportedPbrTextures.uv_sampler</code>. \
         Same geometry, camera, light and shader for both captures; only the uploaded mip chain differs.</p>",
    );
    let _ = write!(
        html,
        "<p class=\"note\">Contract: {} regions · {} levels · {} artifacts · {} bytes · \
         files checked {} · sha256/bytes/dimension mismatches 0. \
         Sampling scope <code>{}</code> · cross-region gutter proof required <code>{}</code> · \
         atlas gutter required px <code>{}</code>. \
         This proof does <b>not</b> repack the 0 px-gutter packed atlas.</p>",
        report["region_count"],
        report["level_count"],
        report["artifact_count"],
        report["total_artifact_bytes"],
        verification["files_checked"],
        manifest["contract"]["sampling"]["scope"]
            .as_str()
            .unwrap_or_default(),
        manifest["contract"]["sampling"]["cross_region_gutter_proof_required"],
        report["atlas_gutter_required_px"],
    );
    let _ = write!(
        html,
        "<p>Captured regions: {} of {} · on-chain uploaded levels: {} · off: {} · \
         off→on changed pixels: {} / {} ({:.2}%).</p>",
        totals["regions_rendered"],
        totals["regions_in_contract"],
        totals["mip_levels_uploaded_on"],
        totals["mip_levels_uploaded_off"],
        totals["changed_pixels"],
        totals["total_pixels"],
        100.0 * totals["changed_pixel_ratio"].as_f64().unwrap_or_default(),
    );
    html.push_str(
        "<table><thead><tr><th>Region</th><th>Source px</th><th>Render px</th><th>L0 px/m</th>\
         <th>Render px/m</th><th>Est. LOD</th><th>Changed px</th><th>Changed %</th>\
         <th>Mean |ΔRGB|</th><th>Max Δ</th></tr></thead><tbody>",
    );
    for record in &regions {
        let id = record["region_id"].as_str().unwrap_or_default();
        let delta = &record["mips_off_vs_on"];
        let ppx = &record["ppx_per_m"];
        let _ = write!(
            html,
            "<tr><td>{id}</td><td>{}×{}</td><td>{}×{}</td><td>{}</td><td>{}</td><td>{:.2}</td>\
             <td>{}</td><td>{:.1}%</td><td>{:.2}</td><td>{}</td></tr>",
            record["source_px"][0],
            record["source_px"][1],
            record["render_px"][0],
            record["render_px"][1],
            ppx["level0_width"],
            ppx["render_width"],
            ppx["estimated_lod"].as_f64().unwrap_or_default(),
            delta["changed_pixels"],
            100.0 * delta["changed_pixel_ratio"].as_f64().unwrap_or_default(),
            delta["mean_abs_rgb_u8"].as_f64().unwrap_or_default(),
            delta["max_abs_rgb_u8"],
        );
    }
    html.push_str("</tbody></table>");
    for record in &regions {
        push_region_html(&mut html, record);
    }
    html.push_str(
        "<p class=\"cap\">Limits: one textured quad in the real unified renderer, not a full scene or mesh bake; \
         no anisotropic filtering, POM/parallax, compressed textures, GI/shadow or streaming claim; \
         no image-quality ranking or performance claim; the packed 12-region atlas is unchanged and still has 0 px gutter. \
         Full hashes, dimensions and the per-level hierarchy are in <code>manifest.json</code>.</p>",
    );
    fs::write(out.join("index.html"), html)?;
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("matsynth_trim_mip_tail_engine_proof: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = parse_args().map_err(std::io::Error::other)?;
    let spec: TrimSheetSpec =
        serde_json::from_slice(&fs::read(args.fixture.join("trim_sheet_spec.json"))?)?;
    spec.validate().map_err(std::io::Error::other)?;
    let manifest_bytes = fs::read(&args.manifest)?;
    let manifest: TrimMipTailManifest = serde_json::from_slice(&manifest_bytes)?;
    let report = manifest.validate_against_spec(&spec)?;
    let manifest_dir = args
        .manifest
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let verification = verify_artifacts(&manifest, manifest_dir)?;
    let verification_value = verification.to_json();

    // Resolve regions (manifest order); default is every manifest region.
    let mut selected: Vec<(&TrimMipTailRegion, &TrimSheetRegion)> = Vec::new();
    if args.regions.is_empty() {
        for region in &manifest.regions {
            let spec_region = spec
                .regions
                .iter()
                .find(|candidate| candidate.id == region.region_id)
                .ok_or_else(|| {
                    format!("region '{}' is not in trim_sheet_spec", region.region_id)
                })?;
            selected.push((region, spec_region));
        }
    } else {
        for requested in &args.regions {
            let region = manifest
                .regions
                .iter()
                .find(|candidate| &candidate.region_id == requested)
                .ok_or_else(|| {
                    let known: Vec<&str> = manifest
                        .regions
                        .iter()
                        .map(|region| region.region_id.as_str())
                        .collect();
                    format!(
                        "--region '{requested}' is not in the manifest; known regions: {}",
                        known.join(", ")
                    )
                })?;
            let spec_region = spec
                .regions
                .iter()
                .find(|candidate| candidate.id == region.region_id)
                .ok_or_else(|| {
                    format!("region '{}' is not in trim_sheet_spec", region.region_id)
                })?;
            selected.push((region, spec_region));
        }
    }

    fs::create_dir_all(&args.out)?;
    let device = WgpuRenderDevice::new_or_fallback();
    if !device.is_hardware_accelerated() {
        return Err("matsynth_trim_mip_tail_engine_proof requires a hardware GPU".into());
    }
    let mut renderer = UnifiedSceneRenderer::new(Some(&device));

    let mut records = Vec::with_capacity(selected.len());
    let mut total_levels_uploaded_on: u64 = 0;
    let mut total_levels_uploaded_off: u64 = 0;
    for (manifest_region, spec_region) in &selected {
        let maps = load_region_maps(manifest_dir, manifest_region)?;
        let record = render_region(
            &device,
            &mut renderer,
            spec_region,
            manifest_region,
            &maps,
            &args.out,
            args.render_width,
        )?;
        eprintln!(
            "rendered {} ({} levels × 4 maps, {}×{}): changed pixels {} / {}",
            manifest_region.region_id,
            manifest_region.levels.len(),
            record["render_px"][0],
            record["render_px"][1],
            record["mips_off_vs_on"]["changed_pixels"],
            record["mips_off_vs_on"]["total_pixels"],
        );
        let levels = manifest_region.levels.len() as u64;
        total_levels_uploaded_on += levels * 4;
        total_levels_uploaded_off += 4;
        records.push(record);
    }

    let total_pixels: u64 = records
        .iter()
        .map(|record| {
            record["mips_off_vs_on"]["total_pixels"]
                .as_u64()
                .unwrap_or(0)
        })
        .sum();
    let changed_pixels: u64 = records
        .iter()
        .map(|record| {
            record["mips_off_vs_on"]["changed_pixels"]
                .as_u64()
                .unwrap_or(0)
        })
        .sum();
    let changed_ge_8: u64 = records
        .iter()
        .map(|record| {
            record["mips_off_vs_on"]["changed_pixels_ge_8"]
                .as_u64()
                .unwrap_or(0)
        })
        .sum();
    let mean_of_region_means: f64 = if records.is_empty() {
        0.0
    } else {
        records
            .iter()
            .map(|record| {
                record["mips_off_vs_on"]["mean_abs_rgb_u8"]
                    .as_f64()
                    .unwrap_or(0.0)
            })
            .sum::<f64>()
            / records.len() as f64
    };
    let ao_changed: u64 = records
        .iter()
        .map(|record| {
            record["ao_on_vs_without_ao"]["changed_pixels"]
                .as_u64()
                .unwrap_or(0)
        })
        .sum();
    let regions_rendered = records.len() as u64;

    let manifest_json = json!({
        "schema": "foreplay.matsynth_trim_mip_tail_engine_proof",
        "format_version": 1,
        "date": "2026-12-21",
        "kind": "real_unified_renderer_minified_per_region_mip_tail_capture",
        "adapter": device.adapter_summary(),
        "fixture": args.fixture.display().to_string(),
        "contract": {
            "manifest": args.manifest.display().to_string(),
            "manifest_sha256": sha256_hex(&manifest_bytes),
            "source_asset_id": manifest.source_asset_id,
            "max_mip_level": manifest.max_mip_level,
            "sampling": manifest.sampling,
            "validation_report": report,
        },
        "file_verification": verification_value.clone(),
        "render": {
            "renderer": "UnifiedSceneRenderer::render_frame (hardware GPU path)",
            "render_width_px": args.render_width,
            "camera": {
                "projection": "perspective",
                "fov_y_degrees": 30.0,
                "world_plane": "XY",
                "top_left_uv": [0.0, 0.0],
                "margin": 1.06,
            },
            "directional_light_travel_direction_world": [0.58, -0.48, -0.66],
            "directional_light_color": [1.0, 0.95, 0.85],
            "directional_light_energy": 3.4,
            "mip_tail_off": "ImportedPbrTextures albedo + tangent normal + roughness (G) + ambient_occlusion (R); level-0 ImportedImage only; uv_sampler from spec wrap bits",
            "mip_tail_on": "same four maps, each base ImportedImage built from manifest level 0 and with_mip_levels(manifest levels 1..=max_mip_level), bound with ImportedPbrTextures.uv_sampler from spec wrap bits",
            "uv_sampler": {
                "address_mode_u": "Repeat when wrap_u else ClampToEdge",
                "address_mode_v": "Repeat when wrap_v else ClampToEdge",
                "address_mode_w": "ClampToEdge",
                "mag_filter": "Linear",
                "min_filter": "Linear",
                "mipmap_filter": "Linear",
            },
            "roughness_packing": "luma in G, clean 255 in B (metallic draw factor 0)",
            "ao_packing": "luma replicated in R (shader samples .r; attenuates indirect lighting only)",
            "ppx_per_m_formula": "width_px / physical_width_m at the named level; render uses the same region physical size",
        },
        "totals": {
            "regions_in_contract": report.region_count,
            "regions_rendered": regions_rendered,
            "all_contract_regions_rendered": regions_rendered == report.region_count as u64,
            "levels_per_region": manifest.max_mip_level + 1,
            "mip_levels_uploaded_on": total_levels_uploaded_on,
            "mip_levels_uploaded_off": total_levels_uploaded_off,
            "total_pixels": total_pixels,
            "changed_pixels": changed_pixels,
            "changed_pixel_ratio": if total_pixels == 0 { 0.0 } else { changed_pixels as f64 / total_pixels as f64 },
            "changed_pixels_ge_8": changed_ge_8,
            "mean_of_region_mean_abs_rgb_u8": mean_of_region_means,
            "ao_on_vs_without_ao_changed_pixels": ao_changed,
        },
        "regions": records,
        "limitations": [
            "One textured quad in the real unified renderer, not a full scene or mesh bake.",
            "Per-region mip tail only: the packed 12-region atlas is not repacked, still has 0 px gutter, and is not sampled across regions here.",
            "Sampler uv_sampler uses the region wrap bits (U Repeat, V ClampToEdge); no anisotropic filtering, mip bias or compressed textures.",
            "No POM/parallax, GI, shadow, streaming, quality-ranking or performance claim; frame timings include cold pipeline setup.",
            "AO is uploaded and sampled on the same with_mip_levels path but only attenuates indirect lighting, so its 8-bit contribution in this lighting rig is small.",
            "The higher mip levels are validated and uploaded; the hardware trilinear sampler chooses its LOD from screen-space derivatives (estimated_lod is a width ratio, not an instrumented sampler read)."
        ],
    });
    fs::write(
        args.out.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest_json)?,
    )?;
    write_index(
        &args.out,
        &manifest_json,
        &json!(report),
        &verification_value,
    )?;
    println!(
        "validated contract: {} regions, {} levels, {} artifacts, {} bytes; files checked {}; \
         rendered {} region(s) at width {}; changed pixels {} / {}",
        report.region_count,
        report.level_count,
        report.artifact_count,
        report.total_artifact_bytes,
        verification.files_checked,
        records.len(),
        args.render_width,
        changed_pixels,
        total_pixels
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_hex_matches_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn changed_pixel_metrics_count_rgb_differences_only() {
        let before = [0_u8, 0, 0, 255, 10, 20, 30, 255, 100, 100, 100, 255];
        let after = [0_u8, 0, 0, 0, 11, 20, 30, 255, 100, 110, 100, 255];
        assert_eq!(changed_rgb_pixels(&before, &after), 2);
        assert_eq!(changed_rgb_pixels_ge(&before, &after, 1), 2);
        assert_eq!(changed_rgb_pixels_ge(&before, &after, 2), 1);
        assert_eq!(changed_rgb_pixels_ge(&before, &after, 11), 0);
        assert_eq!(max_abs_rgb(&before, &after), 10);
        assert!((mean_abs_rgb(&before, &after) - (1.0 + 10.0) / 9.0).abs() < 1e-12);
    }

    /// Consumer-side test: the committed contract manifest validates against the
    /// committed spec and every one of its 336 manifest-referenced PNGs decodes
    /// into the expected level payloads for all 12 regions.
    #[test]
    fn committed_contract_loads_all_12_regions_and_full_mip_hierarchy() {
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let docs = crate_root.join("../../docs/design/matsynth-trim-mip-tail-contract-v1");
        let spec: TrimSheetSpec = serde_json::from_slice(
            &fs::read(
                crate_root
                    .join("../../docs/design/matsynth-trim-baseline-fixture/trim_sheet_spec.json"),
            )
            .expect("read fixture spec"),
        )
        .expect("parse fixture spec");
        let manifest_bytes = fs::read(docs.join("mip_tail_manifest.json")).expect("read manifest");
        let manifest: TrimMipTailManifest =
            serde_json::from_slice(&manifest_bytes).expect("parse committed mip-tail manifest");
        let report = manifest
            .validate_against_spec(&spec)
            .expect("committed manifest validates against fixture spec");
        assert_eq!(report.region_count, 12);
        assert_eq!(report.level_count, 84);
        assert_eq!(report.artifact_count, 336);
        let verification = verify_artifacts(&manifest, &docs).expect("artifacts re-hash");
        assert_eq!(verification.files_checked, 336);
        assert_eq!(verification.total_bytes, report.total_artifact_bytes);

        let mut levels_loaded = 0usize;
        for region in &manifest.regions {
            let maps = load_region_maps(&docs, region).expect("load all manifest paths");
            let expected_levels = manifest.max_mip_level as usize + 1;
            for channel in Channel::ALL {
                let chain = maps.channel(channel);
                assert_eq!(
                    chain.len(),
                    expected_levels,
                    "{} chain length",
                    region.region_id
                );
                for (index, (payload, level)) in chain.iter().zip(region.levels.iter()).enumerate()
                {
                    assert_eq!(
                        (payload.width, payload.height),
                        (level.width, level.height),
                        "{} {} level {index} dimensions",
                        region.region_id,
                        channel.key()
                    );
                    assert_eq!(
                        payload.rgba.len() as u64,
                        u64::from(level.width) * u64::from(level.height) * 4,
                        "{} {} level {index} payload size",
                        region.region_id,
                        channel.key()
                    );
                }
                levels_loaded += chain.len();
            }
        }
        assert_eq!(levels_loaded, 336);
    }
}
