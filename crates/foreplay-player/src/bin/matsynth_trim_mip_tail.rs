// SPDX-License-Identifier: MPL-2.0
//! Generate and validate a per-region trim-sheet mip-tail contract (R4).
//!
//! The packed 12-region MatSynth baseline atlas has 0 px gutter, so an
//! atlas-resident bilinear sampler is not safe past mip 0 (a region needs
//! `2^(M+1)` px of padding to sample through mip M: 128 px for mip 6). This tool
//! produces the already-demonstrated safe alternative for **every** region of the
//! trim sheet: a standalone per-region mip tail whose levels are filtered only
//! from that region's own texels (wrap-U, clamp-V as authored by the spec).
//!
//! It writes the typed, validated manifest from `foreplay_ir::trim_mip_tail`
//! together with every chain PNG and a validation report. `validate` re-checks an
//! existing manifest against the trim-sheet spec, re-hashes every artifact, and
//! compares each PNG's dimensions with the manifest.
//!
//! Chain filtering (same as the demo):
//!   * albedo is filtered in linear space and re-encoded to sRGB;
//!   * height is filtered in metres;
//!   * tangent normals are regenerated from the filtered metric height;
//!   * roughness and AO are box-filtered.
//!
//! This is a CPU cook-side diagnostic contract, not a renderer/performance claim.

#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use foreplay_ir::trim_mip_tail::{
    TRIM_MIP_TAIL_FORMAT_VERSION, TRIM_MIP_TAIL_MAX_MIP_LEVEL, TRIM_MIP_TAIL_SCHEMA,
    TrimMipTailArtifact, TrimMipTailLevel, TrimMipTailManifest, TrimMipTailRegion,
    TrimMipTailSampling, TrimMipTailSamplingScope, trim_mip_tail_dimension,
};
use foreplay_ir::trim_sheet::{TrimSheetRegion, TrimSheetSpec};
use image::{Rgb, RgbImage};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const USAGE: &str = "\
matsynth_trim_mip_tail — generate/validate the per-region trim-sheet mip-tail contract

USAGE:
    cargo run -p foreplay-player --bin matsynth_trim_mip_tail --locked -- \\
        generate --fixture <dir> --out <dir> [--max-mip 6]

    cargo run -p foreplay-player --bin matsynth_trim_mip_tail --locked -- \\
        validate --fixture <dir> --manifest <path> [--files-root <dir>] [--report <path>]

    --fixture <dir>    Directory written by matsynth_trim_builder
    --max-mip <n>      Highest mip level to build for every region (default 6)
    --files-root <dir> Root for manifest-relative artifact paths (default: manifest's directory)
    --report <path>    Write the validation report JSON (validate subcommand)
";

const DEFAULT_MAX_MIP: u32 = 6;
const CONTENT_CHANNELS: [&str; 4] = ["albedo", "normal_from_height", "roughness", "ao"];

#[derive(Clone, Debug)]
enum Command {
    Generate {
        fixture: PathBuf,
        out: PathBuf,
        max_mip: u32,
    },
    Validate {
        fixture: PathBuf,
        manifest: PathBuf,
        files_root: Option<PathBuf>,
        report: Option<PathBuf>,
    },
}

#[derive(Clone, Debug)]
struct ChainLevel {
    width: u32,
    height: u32,
    albedo_linear: Vec<[f32; 3]>,
    albedo_srgb: Vec<[f32; 3]>,
    normal_from_height: Vec<[f32; 3]>,
    roughness: Vec<f32>,
    ao: Vec<f32>,
    height_m: Vec<f32>,
}

type HeightImage = image::ImageBuffer<image::Luma<u16>, Vec<u16>>;

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-8);
    [v[0] / l, v[1] / l, v[2] / l]
}

fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn parse_args() -> Result<Command, String> {
    let mut args = std::env::args().skip(1);
    let Some(command) = args.next() else {
        return Err(USAGE.to_owned());
    };
    match command.as_str() {
        "--help" | "-h" => {
            print!("{USAGE}");
            std::process::exit(0);
        }
        "generate" => {
            let mut fixture = None;
            let mut out = None;
            let mut max_mip = DEFAULT_MAX_MIP;
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--fixture" => {
                        fixture = Some(PathBuf::from(take_value(&mut args, "--fixture")?));
                    }
                    "--out" => out = Some(PathBuf::from(take_value(&mut args, "--out")?)),
                    "--max-mip" => {
                        max_mip = take_value(&mut args, "--max-mip")?
                            .parse::<u32>()
                            .map_err(|_| "--max-mip must be a nonnegative integer")?;
                    }
                    other => return Err(format!("unknown argument '{other}'\n{USAGE}")),
                }
            }
            if max_mip > TRIM_MIP_TAIL_MAX_MIP_LEVEL {
                return Err(format!(
                    "--max-mip must be <= {TRIM_MIP_TAIL_MAX_MIP_LEVEL}"
                ));
            }
            Ok(Command::Generate {
                fixture: fixture.ok_or("--fixture <dir> is required")?,
                out: out.ok_or("--out <dir> is required")?,
                max_mip,
            })
        }
        "validate" => {
            let mut fixture = None;
            let mut manifest = None;
            let mut files_root = None;
            let mut report = None;
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--fixture" => {
                        fixture = Some(PathBuf::from(take_value(&mut args, "--fixture")?));
                    }
                    "--manifest" => {
                        manifest = Some(PathBuf::from(take_value(&mut args, "--manifest")?));
                    }
                    "--files-root" => {
                        files_root = Some(PathBuf::from(take_value(&mut args, "--files-root")?));
                    }
                    "--report" => {
                        report = Some(PathBuf::from(take_value(&mut args, "--report")?));
                    }
                    other => return Err(format!("unknown argument '{other}'\n{USAGE}")),
                }
            }
            Ok(Command::Validate {
                fixture: fixture.ok_or("--fixture <dir> is required")?,
                manifest: manifest.ok_or("--manifest <path> is required")?,
                files_root,
                report,
            })
        }
        other => Err(format!("unknown subcommand '{other}'\n{USAGE}")),
    }
}

fn take_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("{flag} needs a value"))
}

fn downsample_scalar(
    src: &[f32],
    w: u32,
    h: u32,
    wrap_u: bool,
    wrap_v: bool,
) -> Result<(Vec<f32>, u32, u32), String> {
    if w % 2 != 0 || h % 2 != 0 {
        return Err(format!("cannot box-downsample odd dimensions {w}x{h}"));
    }
    let nw = w / 2;
    let nh = h / 2;
    let mut out = Vec::with_capacity((nw * nh) as usize);
    for y in 0..nh {
        for x in 0..nw {
            let mut sum = 0.0;
            for dy in 0..2 {
                for dx in 0..2 {
                    let mut sx = 2 * x + dx;
                    let mut sy = 2 * y + dy;
                    if wrap_u && sx >= w {
                        sx -= w;
                    }
                    if wrap_v && sy >= h {
                        sy -= h;
                    }
                    sum += src[(sy * w + sx) as usize];
                }
            }
            out.push(sum * 0.25);
        }
    }
    Ok((out, nw, nh))
}

fn downsample_vec3(
    src: &[[f32; 3]],
    w: u32,
    h: u32,
    wrap_u: bool,
    wrap_v: bool,
) -> Result<(Vec<[f32; 3]>, u32, u32), String> {
    if w % 2 != 0 || h % 2 != 0 {
        return Err(format!("cannot box-downsample odd dimensions {w}x{h}"));
    }
    let nw = w / 2;
    let nh = h / 2;
    let mut out = Vec::with_capacity((nw * nh) as usize);
    for y in 0..nh {
        for x in 0..nw {
            let mut sum = [0.0_f32; 3];
            for dy in 0..2 {
                for dx in 0..2 {
                    let mut sx = 2 * x + dx;
                    let mut sy = 2 * y + dy;
                    if wrap_u && sx >= w {
                        sx -= w;
                    }
                    if wrap_v && sy >= h {
                        sy -= h;
                    }
                    let p = src[(sy * w + sx) as usize];
                    sum[0] += p[0];
                    sum[1] += p[1];
                    sum[2] += p[2];
                }
            }
            out.push([sum[0] * 0.25, sum[1] * 0.25, sum[2] * 0.25]);
        }
    }
    Ok((out, nw, nh))
}

fn normals_from_height(
    height_m: &[f32],
    w: u32,
    h: u32,
    spacing_m: f32,
    wrap_u: bool,
    wrap_v: bool,
) -> Vec<[f32; 3]> {
    let mut out = Vec::with_capacity((w * h) as usize);
    let iw = w as i32;
    let ih = h as i32;
    for y in 0..ih {
        for x in 0..iw {
            let (xm, xp) = if wrap_u {
                ((x - 1).rem_euclid(iw), (x + 1).rem_euclid(iw))
            } else {
                ((x - 1).max(0), (x + 1).min(iw - 1))
            };
            let (ym, yp) = if wrap_v {
                ((y - 1).rem_euclid(ih), (y + 1).rem_euclid(ih))
            } else {
                ((y - 1).max(0), (y + 1).min(ih - 1))
            };
            let dx = if wrap_u {
                2.0
            } else {
                (xp - xm).max(1) as f32
            };
            let dy = if wrap_v {
                2.0
            } else {
                (yp - ym).max(1) as f32
            };
            let dhdx = (height_m[(y * iw + xp) as usize] - height_m[(y * iw + xm) as usize])
                / (dx * spacing_m);
            let dhdy_up = (height_m[(ym * iw + x) as usize] - height_m[(yp * iw + x) as usize])
                / (dy * spacing_m);
            out.push(normalize3([-dhdx, -dhdy_up, 1.0]));
        }
    }
    out
}

fn height_range(height: &[f32]) -> (f32, f32) {
    height.iter().fold(
        (f32::INFINITY, f32::NEG_INFINITY),
        |(lo, hi), value| (lo.min(*value), hi.max(*value)),
    )
}

fn write_level_png(level: &ChainLevel, path: &Path, which: &str) -> Result<(), Box<dyn Error>> {
    let mut image = RgbImage::new(level.width, level.height);
    for y in 0..level.height {
        for x in 0..level.width {
            let i = (y * level.width + x) as usize;
            let rgb = match which {
                "albedo" => {
                    let p = level.albedo_srgb[i];
                    Rgb([
                        (p[0] * 255.0 + 0.5) as u8,
                        (p[1] * 255.0 + 0.5) as u8,
                        (p[2] * 255.0 + 0.5) as u8,
                    ])
                }
                "normal_from_height" => {
                    let p = level.normal_from_height[i];
                    Rgb([
                        ((p[0] * 0.5 + 0.5) * 255.0 + 0.5) as u8,
                        ((p[1] * 0.5 + 0.5) * 255.0 + 0.5) as u8,
                        ((p[2] * 0.5 + 0.5) * 255.0 + 0.5) as u8,
                    ])
                }
                "roughness" => {
                    let c = (level.roughness[i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    Rgb([c, c, c])
                }
                "ao" => {
                    let c = (level.ao[i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    Rgb([c, c, c])
                }
                _ => return Err("unknown level png kind".into()),
            };
            image.put_pixel(x, y, rgb);
        }
    }
    image.save(path)?;
    Ok(())
}

fn artifact_record(out: &Path, relative: &str) -> Result<TrimMipTailArtifact, Box<dyn Error>> {
    let bytes = fs::read(out.join(relative))?;
    Ok(TrimMipTailArtifact {
        path: relative.to_owned(),
        bytes: bytes.len() as u64,
        sha256: sha256_hex(&bytes),
    })
}

#[allow(clippy::too_many_arguments)]
fn build_region(
    region: &TrimSheetRegion,
    albedo: &RgbImage,
    roughness: &image::GrayImage,
    ao: &image::GrayImage,
    height: &HeightImage,
    height_min_m: f32,
    height_max_m: f32,
    out: &Path,
    max_mip: u32,
) -> Result<TrimMipTailRegion, Box<dyn Error>> {
    let rect = region.pixel_rect;
    let width0 = rect.width;
    let height0 = rect.height;
    let px_per_m = width0 as f32 / region.physical_rect.width;
    let range_m = height_max_m - height_min_m;

    let mut albedo_linear = Vec::with_capacity((width0 * height0) as usize);
    let mut albedo_srgb = Vec::with_capacity((width0 * height0) as usize);
    let mut rough = Vec::with_capacity((width0 * height0) as usize);
    let mut ao_samples = Vec::with_capacity((width0 * height0) as usize);
    let mut height_m = Vec::with_capacity((width0 * height0) as usize);
    for y in rect.y..rect.y + rect.height {
        for x in rect.x..rect.x + rect.width {
            let a = albedo.get_pixel(x, y);
            albedo_linear.push([
                srgb_to_linear(a[0] as f32 / 255.0),
                srgb_to_linear(a[1] as f32 / 255.0),
                srgb_to_linear(a[2] as f32 / 255.0),
            ]);
            albedo_srgb.push([
                a[0] as f32 / 255.0,
                a[1] as f32 / 255.0,
                a[2] as f32 / 255.0,
            ]);
            rough.push(roughness.get_pixel(x, y)[0] as f32 / 255.0);
            ao_samples.push(ao.get_pixel(x, y)[0] as f32 / 255.0);
            height_m.push(
                height_min_m + (height.get_pixel(x, y)[0] as f32 / 65535.0) * range_m,
            );
        }
    }
    let normal_from_height =
        normals_from_height(&height_m, width0, height0, 1.0 / px_per_m, region.wrap_u, region.wrap_v);
    let mut level = ChainLevel {
        width: width0,
        height: height0,
        albedo_linear,
        albedo_srgb,
        normal_from_height,
        roughness: rough,
        ao: ao_samples,
        height_m,
    };

    let dir = out.join("mips").join(&region.id);
    fs::create_dir_all(&dir)?;
    let mut levels = Vec::with_capacity(max_mip as usize + 1);
    for level_index in 0..=max_mip {
        let (min_m, max_m) = height_range(&level.height_m);
        let base_rel = format!("mips/{}/mip_{level_index}", region.id);
        let albedo_rel = format!("{base_rel}_albedo.png");
        let normal_rel = format!("{base_rel}_normal_from_height.png");
        let roughness_rel = format!("{base_rel}_roughness.png");
        let ao_rel = format!("{base_rel}_ao.png");
        write_level_png(&level, &out.join(&albedo_rel), "albedo")?;
        write_level_png(&level, &out.join(&normal_rel), "normal_from_height")?;
        write_level_png(&level, &out.join(&roughness_rel), "roughness")?;
        write_level_png(&level, &out.join(&ao_rel), "ao")?;
        levels.push(TrimMipTailLevel {
            level: level_index,
            width: level.width,
            height: level.height,
            height_min_m: min_m,
            height_max_m: max_m,
            albedo: artifact_record(out, &albedo_rel)?,
            normal_from_height: artifact_record(out, &normal_rel)?,
            roughness: artifact_record(out, &roughness_rel)?,
            ao: artifact_record(out, &ao_rel)?,
        });
        if level_index == max_mip {
            break;
        }
        let (new_albedo, nw, nh) = downsample_vec3(
            &level.albedo_linear,
            level.width,
            level.height,
            region.wrap_u,
            region.wrap_v,
        )?;
        let (new_rough, _, _) = downsample_scalar(
            &level.roughness,
            level.width,
            level.height,
            region.wrap_u,
            region.wrap_v,
        )?;
        let (new_ao, _, _) = downsample_scalar(
            &level.ao,
            level.width,
            level.height,
            region.wrap_u,
            region.wrap_v,
        )?;
        let (new_height, _, _) = downsample_scalar(
            &level.height_m,
            level.width,
            level.height,
            region.wrap_u,
            region.wrap_v,
        )?;
        let spacing_m = (1u64 << (level_index + 1)) as f32 / px_per_m;
        let new_normal_from_height = normals_from_height(
            &new_height,
            nw,
            nh,
            spacing_m,
            region.wrap_u,
            region.wrap_v,
        );
        let new_srgb = new_albedo
            .iter()
            .map(|p| {
                [
                    linear_to_srgb(p[0]),
                    linear_to_srgb(p[1]),
                    linear_to_srgb(p[2]),
                ]
            })
            .collect();
        level = ChainLevel {
            width: nw,
            height: nh,
            albedo_linear: new_albedo,
            albedo_srgb: new_srgb,
            normal_from_height: new_normal_from_height,
            roughness: new_rough,
            ao: new_ao,
            height_m: new_height,
        };
    }
    Ok(TrimMipTailRegion {
        region_id: region.id.clone(),
        base_pixel_rect: rect,
        wrap_u: region.wrap_u,
        wrap_v: region.wrap_v,
        levels,
    })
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

fn verify_artifacts(
    manifest: &TrimMipTailManifest,
    root: &Path,
) -> Result<FileVerification, Box<dyn Error>> {
    let mut verification = FileVerification::default();
    for region in &manifest.regions {
        for level in &region.levels {
            let artifacts = [
                (CONTENT_CHANNELS[0], &level.albedo),
                (CONTENT_CHANNELS[1], &level.normal_from_height),
                (CONTENT_CHANNELS[2], &level.roughness),
                (CONTENT_CHANNELS[3], &level.ao),
            ];
            for (channel, artifact) in artifacts {
                let full_path = root.join(&artifact.path);
                let bytes = fs::read(&full_path).map_err(|error| {
                    format!(
                        "{} {channel} ({}): cannot read {}: {error}",
                        region.region_id,
                        level.level,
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

fn generate(fixture: &Path, out: &Path, max_mip: u32) -> Result<(), Box<dyn Error>> {
    if max_mip > TRIM_MIP_TAIL_MAX_MIP_LEVEL {
        return Err(format!(
            "max_mip {max_mip} exceeds {TRIM_MIP_TAIL_MAX_MIP_LEVEL}"
        )
        .into());
    }
    let spec: TrimSheetSpec =
        serde_json::from_slice(&fs::read(fixture.join("trim_sheet_spec.json"))?)?;
    spec.validate().map_err(std::io::Error::other)?;
    let fixture_manifest: Value =
        serde_json::from_slice(&fs::read(fixture.join("trim_sheet_manifest.json"))?)?;
    let height_min_m = fixture_manifest["height"]["min_m"]
        .as_f64()
        .ok_or("manifest height.min_m")? as f32;
    let height_max_m = fixture_manifest["height"]["max_m"]
        .as_f64()
        .ok_or("manifest height.max_m")? as f32;

    let albedo = image::open(fixture.join("albedo_srgb.png"))?.to_rgb8();
    let roughness = image::open(fixture.join("roughness.png"))?.to_luma8();
    let ao = image::open(fixture.join("ao.png"))?.to_luma8();
    let height = image::open(fixture.join("height16.png"))?.to_luma16();

    fs::create_dir_all(out)?;
    let mut regions = Vec::with_capacity(spec.regions.len());
    for region in &spec.regions {
        let built = build_region(
            region,
            &albedo,
            &roughness,
            &ao,
            &height,
            height_min_m,
            height_max_m,
            out,
            max_mip,
        )?;
        regions.push(built);
    }
    let manifest = TrimMipTailManifest {
        schema: TRIM_MIP_TAIL_SCHEMA.to_owned(),
        format_version: TRIM_MIP_TAIL_FORMAT_VERSION,
        source_asset_id: spec.asset_id.clone(),
        max_mip_level: max_mip,
        sampling: TrimMipTailSampling {
            scope: TrimMipTailSamplingScope::RegionIsolated,
            separate_texture_per_region: true,
            cross_region_gutter_proof_required: false,
        },
        regions,
    };
    let report = manifest.validate_against_spec(&spec)?;
    let verification = verify_artifacts(&manifest, out)?;

    fs::write(
        out.join("mip_tail_manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    let validation = json!({
        "schema": "foreplay.matsynth_trim_mip_tail_validation",
        "format_version": 1,
        "manifest": "mip_tail_manifest.json",
        "contract": report,
        "file_verification": verification.to_json(),
    });
    fs::write(
        out.join("mip_tail_validation.json"),
        serde_json::to_vec_pretty(&validation)?,
    )?;
    println!(
        "wrote {}: {} regions, {} levels, {} artifacts, {} bytes; contract validated; files re-hashed",
        out.join("mip_tail_manifest.json").display(),
        report.region_count,
        report.level_count,
        report.artifact_count,
        report.total_artifact_bytes
    );
    Ok(())
}

fn validate(
    fixture: &Path,
    manifest_path: &Path,
    files_root: Option<&Path>,
    report_path: Option<&Path>,
) -> Result<(), Box<dyn Error>> {
    let spec: TrimSheetSpec =
        serde_json::from_slice(&fs::read(fixture.join("trim_sheet_spec.json"))?)?;
    let manifest: TrimMipTailManifest = serde_json::from_slice(&fs::read(manifest_path)?)?;
    let report = manifest.validate_against_spec(&spec)?;
    let default_root = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let root = files_root.unwrap_or(default_root);
    let verification = verify_artifacts(&manifest, root)?;
    if let Some(report_path) = report_path {
        let validation = json!({
            "schema": "foreplay.matsynth_trim_mip_tail_validation",
            "format_version": 1,
            "manifest": manifest_path.display().to_string(),
            "contract": report,
            "file_verification": verification.to_json(),
        });
        if let Some(parent) = report_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(report_path, serde_json::to_vec_pretty(&validation)?)?;
    }
    println!(
        "valid: {} regions, {} levels, {} artifacts, {} bytes; scope={:?}; \
         cross_region_gutter_proof_required={}; atlas_gutter_required_px={}",
        report.region_count,
        report.level_count,
        report.artifact_count,
        report.total_artifact_bytes,
        report.sampling_scope,
        report.cross_region_gutter_proof_required,
        report.atlas_gutter_required_px
    );
    Ok(())
}

fn run() -> Result<(), Box<dyn Error>> {
    match parse_args().map_err(std::io::Error::other)? {
        Command::Generate {
            fixture,
            out,
            max_mip,
        } => generate(&fixture, &out, max_mip),
        Command::Validate {
            fixture,
            manifest,
            files_root,
            report,
        } => validate(&fixture, &manifest, files_root.as_deref(), report.as_deref()),
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("matsynth_trim_mip_tail: {error}");
        std::process::exit(1);
    }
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
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn flat_metric_height_yields_up_normal() {
        let height = vec![0.25_f32; 16];
        let normals = normals_from_height(&height, 4, 4, 0.01, false, false);
        for n in normals {
            assert!((n[0]).abs() < 1e-7 && (n[1]).abs() < 1e-7 && (n[2] - 1.0).abs() < 1e-7);
        }
    }

    #[test]
    fn box_scalar_averages_four_source_texels_per_output() {
        let src = [1.0_f32, 3.0, 5.0, 7.0];
        let (mean, w, h) = downsample_scalar(&src, 2, 2, false, false).unwrap();
        assert_eq!((w, h), (1, 1));
        assert!((mean[0] - 4.0).abs() < 1e-6);
        let grid = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let (quad, w, h) = downsample_scalar(&grid, 4, 2, false, false).unwrap();
        assert_eq!((w, h), (2, 1));
        assert!((quad[0] - 3.5).abs() < 1e-6 && (quad[1] - 5.5).abs() < 1e-6);
        assert!(downsample_scalar(&grid, 4, 1, false, false).is_err());
    }

    #[test]
    fn slope_sign_matches_gl_tangent_convention() {
        let mut height = vec![0.0_f32; 16];
        for y in 0..4 {
            for x in 0..4 {
                height[y * 4 + x] = x as f32 * 0.01;
            }
        }
        let n = normals_from_height(&height, 4, 4, 0.01, false, false);
        assert!(n[5][0] < -0.5, "normal should lean toward -x: {:?}", n[5]);
    }

    #[test]
    fn committed_mip_tail_manifest_validates_against_fixture_and_files() {
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let docs = crate_root.join("../../docs/design/matsynth-trim-mip-tail-contract-v1");
        let spec_path = crate_root
            .join("../../docs/design/matsynth-trim-baseline-fixture/trim_sheet_spec.json");
        let spec: TrimSheetSpec =
            serde_json::from_slice(&fs::read(&spec_path).expect("read fixture spec"))
                .expect("parse fixture spec");
        let manifest: TrimMipTailManifest = serde_json::from_slice(
            &fs::read(docs.join("mip_tail_manifest.json")).expect("read committed manifest"),
        )
        .expect("parse committed manifest");
        let report = manifest
            .validate_against_spec(&spec)
            .expect("committed manifest must validate against the fixture spec");
        assert_eq!(report.region_count, 12);
        assert_eq!(report.max_mip_level, 6);
        assert_eq!(report.level_count, 84);
        assert_eq!(report.artifact_count, 336);
        assert!(!report.cross_region_gutter_proof_required);
        assert_eq!(report.atlas_gutter_required_px, 0);
        let verification = verify_artifacts(&manifest, &docs)
            .expect("committed artifacts must match manifest hashes and dimensions");
        assert_eq!(verification.files_checked, report.artifact_count);
        assert_eq!(verification.total_bytes, report.total_artifact_bytes);
    }

    #[test]
    fn committed_validation_report_matches_manifest_summary() {
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let docs = crate_root.join("../../docs/design/matsynth-trim-mip-tail-contract-v1");
        let report: Value = serde_json::from_slice(
            &fs::read(docs.join("mip_tail_validation.json")).expect("read validation report"),
        )
        .expect("parse validation report");
        assert_eq!(report["contract"]["region_count"], 12);
        assert_eq!(report["contract"]["max_mip_level"], 6);
        assert_eq!(report["contract"]["artifact_count"], 336);
        assert_eq!(report["contract"]["atlas_gutter_required_px"], 0);
        assert_eq!(
            report["contract"]["cross_region_gutter_proof_required"],
            false
        );
        assert_eq!(report["file_verification"]["files_checked"], 336);
    }
}
