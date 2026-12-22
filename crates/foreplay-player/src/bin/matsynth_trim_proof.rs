// SPDX-License-Identifier: MPL-2.0
//! CPU-only visual proof for the MatSynth trim-sheet baseline fixture.
//!
//! This is deliberately *not* a production renderer. It loads the level-0 maps
//! written by `matsynth_trim_builder`, crops authored regions, and produces a
//! matched three-way capture per region:
//!
//! 1. flat albedo (the control),
//! 2. raking-light tangent-normal + AO + roughness shading,
//! 3. the same shading with a small parallax ray-march against height.
//!
//! It records the light/view vectors, height range, normal-vs-height gradient
//! angle and artifact hashes in `proof_manifest.json`, plus an HTML contact
//! sheet. No GPU, GI, shadow map, mip-map, bake or POM self-shadow is claimed.

#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use foreplay_ir::trim_sheet::TrimSheetSpec;
use image::{Rgb, RgbImage};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const USAGE: &str = "\
matsynth_trim_proof — CPU raking-light/parallax proof for a trim fixture

USAGE:
    cargo run -p foreplay-player --bin matsynth_trim_proof --locked -- \\
        --fixture <dir> --out <dir> [--region <id>]...

    --fixture <dir>   Directory written by matsynth_trim_builder
    --out <dir>       Output directory (created if missing)
    --region <id>     Region id to render; repeat for several. Defaults to
                      trim_mid_medieval_blocks_05 and trim_bottom_cobblestone_01.
    --parallax <uv>   Max height-driven UV shift for the parallax view
                      (default 0.035; CPU preview only)
    --help            Show this text
";

const DEFAULT_REGIONS: [&str; 2] = ["trim_mid_medieval_blocks_05", "trim_bottom_cobblestone_01"];

const LIGHT_X: f32 = -0.58;
const LIGHT_Y: f32 = 0.48;
const LIGHT_Z: f32 = 0.66;
const VIEW_X: f32 = -0.40;
const VIEW_Y: f32 = 0.34;
const VIEW_Z: f32 = 0.85;
const PARALLAX_LAYERS: usize = 24;

#[derive(Clone, Debug)]
struct Atlas {
    width: u32,
    height: u32,
    albedo_srgb: Vec<u8>,
    albedo_linear: Vec<[f32; 3]>,
    normal: Vec<[f32; 3]>,
    roughness: Vec<f32>,
    ao: Vec<f32>,
    height_m: Vec<f32>,
}

#[derive(Clone, Debug)]
struct RegionView {
    id: String,
    recipe: String,
    seed: u64,
    width: u32,
    height: u32,
    albedo_srgb: Vec<u8>,
    albedo_linear: Vec<[f32; 3]>,
    normal: Vec<[f32; 3]>,
    roughness: Vec<f32>,
    ao: Vec<f32>,
    height_m: Vec<f32>,
    height_norm: Vec<f32>,
    height_min_m: f32,
    height_max_m: f32,
    px_per_m: f32,
}

#[derive(Clone, Debug)]
struct ProofArgs {
    fixture: PathBuf,
    out: PathBuf,
    regions: Vec<String>,
    parallax_uv: f32,
}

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

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = dot3(v, v).sqrt().max(1e-8);
    [v[0] / l, v[1] / l, v[2] / l]
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn validate_spec(spec: &TrimSheetSpec) -> Result<(), String> {
    spec.validate()
        .map_err(|e| format!("invalid trim_sheet_spec: {e}"))?;
    spec.validate_full_coverage()
        .map_err(|e| format!("trim sheet does not fully cover its atlas: {e}"))
}

fn load_atlas(fixture: &Path) -> Result<(Atlas, TrimSheetSpec, f32, f32), Box<dyn Error>> {
    let spec_bytes = fs::read(fixture.join("trim_sheet_spec.json"))?;
    let spec: TrimSheetSpec = serde_json::from_slice(&spec_bytes)?;
    validate_spec(&spec)?;
    let manifest: Value =
        serde_json::from_slice(&fs::read(fixture.join("trim_sheet_manifest.json"))?)?;
    let min_m = manifest["height"]["min_m"]
        .as_f64()
        .ok_or("manifest is missing height.min_m")? as f32;
    let max_m = manifest["height"]["max_m"]
        .as_f64()
        .ok_or("manifest is missing height.max_m")? as f32;
    if !(max_m.is_finite() && min_m.is_finite() && max_m > min_m) {
        return Err("manifest height range is invalid".into());
    }

    let albedo_img = image::open(fixture.join("albedo_srgb.png"))?.to_rgb8();
    let normal_img = image::open(fixture.join("normal_gl.png"))?.to_rgb8();
    let rough_img = image::open(fixture.join("roughness.png"))?.to_luma8();
    let ao_img = image::open(fixture.join("ao.png"))?.to_luma8();
    let height_img = image::open(fixture.join("height16.png"))?.to_luma16();
    let w = spec.pixel_width;
    let h = spec.pixel_height;
    if albedo_img.dimensions() != (w, h)
        || normal_img.dimensions() != (w, h)
        || rough_img.dimensions() != (w, h)
        || ao_img.dimensions() != (w, h)
        || height_img.dimensions() != (w, h)
    {
        return Err("one or more atlas maps do not match trim_sheet_spec pixel dimensions".into());
    }

    let n = (w as usize) * (h as usize);
    let mut albedo_linear = Vec::with_capacity(n);
    for p in albedo_img.as_raw().chunks_exact(3) {
        albedo_linear.push([
            srgb_to_linear(f32::from(p[0]) / 255.0),
            srgb_to_linear(f32::from(p[1]) / 255.0),
            srgb_to_linear(f32::from(p[2]) / 255.0),
        ]);
    }
    let mut normal = Vec::with_capacity(n);
    for p in normal_img.as_raw().chunks_exact(3) {
        normal.push(normalize3([
            f32::from(p[0]) / 127.5 - 1.0,
            f32::from(p[1]) / 127.5 - 1.0,
            f32::from(p[2]) / 127.5 - 1.0,
        ]));
    }
    let roughness = rough_img
        .as_raw()
        .iter()
        .map(|v| f32::from(*v) / 255.0)
        .collect();
    let ao = ao_img
        .as_raw()
        .iter()
        .map(|v| f32::from(*v) / 255.0)
        .collect();
    let height_range = max_m - min_m;
    let height_m = height_img
        .as_raw()
        .iter()
        .map(|v| min_m + (f32::from(*v) / 65535.0) * height_range)
        .collect();

    Ok((
        Atlas {
            width: w,
            height: h,
            albedo_srgb: albedo_img.into_raw(),
            albedo_linear,
            normal,
            roughness,
            ao,
            height_m,
        },
        spec,
        min_m,
        max_m,
    ))
}

fn crop_region(atlas: &Atlas, spec: &TrimSheetSpec, region_id: &str) -> Result<RegionView, String> {
    let region = spec
        .regions
        .iter()
        .find(|r| r.id == region_id)
        .ok_or_else(|| format!("region '{region_id}' is not in trim_sheet_spec"))?;
    let px = &region.pixel_rect;
    let ax = atlas.width as usize;
    let mut albedo_srgb = Vec::with_capacity((px.width * px.height * 3) as usize);
    let mut albedo_linear = Vec::with_capacity((px.width * px.height) as usize);
    let mut normal = Vec::with_capacity((px.width * px.height) as usize);
    let mut roughness = Vec::with_capacity((px.width * px.height) as usize);
    let mut ao = Vec::with_capacity((px.width * px.height) as usize);
    let mut height_m = Vec::with_capacity((px.width * px.height) as usize);
    for y in px.y..px.y + px.height {
        for x in px.x..px.x + px.width {
            let di = (y as usize) * ax + x as usize;
            albedo_srgb.extend_from_slice(&atlas.albedo_srgb[di * 3..di * 3 + 3]);
            albedo_linear.push(atlas.albedo_linear[di]);
            normal.push(atlas.normal[di]);
            roughness.push(atlas.roughness[di]);
            ao.push(atlas.ao[di]);
            height_m.push(atlas.height_m[di]);
        }
    }
    let (hmin, hmax) = height_m
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &h| {
            (lo.min(h), hi.max(h))
        });
    if !(hmin.is_finite() && hmax.is_finite() && hmax > hmin) {
        return Err(format!("region '{region_id}' has no usable height range"));
    }
    let span = hmax - hmin;
    let height_norm = height_m
        .iter()
        .map(|h| ((h - hmin) / span).clamp(0.0, 1.0))
        .collect();
    let px_per_m = px.width as f32 / region.physical_rect.width;
    Ok(RegionView {
        id: region.id.clone(),
        recipe: region.material_recipe.clone(),
        seed: region.seed,
        width: px.width,
        height: px.height,
        albedo_srgb,
        albedo_linear,
        normal,
        roughness,
        ao,
        height_m,
        height_norm,
        height_min_m: hmin,
        height_max_m: hmax,
        px_per_m,
    })
}

fn bilinear_scalar(v: &[f32], w: u32, h: u32, x: f32, y: f32) -> f32 {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = x - x0 as f32;
    let ty = y - y0 as f32;
    let a = v[(y0 * w + x0) as usize];
    let b = v[(y0 * w + x1) as usize];
    let c = v[(y1 * w + x0) as usize];
    let d = v[(y1 * w + x1) as usize];
    (a + (b - a) * tx) + ((c + (d - c) * tx) - (a + (b - a) * tx)) * ty
}

fn bilinear_vec3(v: &[[f32; 3]], w: u32, h: u32, x: f32, y: f32) -> [f32; 3] {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = x - x0 as f32;
    let ty = y - y0 as f32;
    let mut out = [0.0; 3];
    for k in 0..3 {
        let a = v[(y0 * w + x0) as usize][k];
        let b = v[(y0 * w + x1) as usize][k];
        let c = v[(y1 * w + x0) as usize][k];
        let d = v[(y1 * w + x1) as usize][k];
        out[k] = (a + (b - a) * tx) + ((c + (d - c) * tx) - (a + (b - a) * tx)) * ty;
    }
    out
}

fn shade(
    albedo: [f32; 3],
    normal: [f32; 3],
    roughness: f32,
    ao: f32,
    light: [f32; 3],
    view: [f32; 3],
) -> [u8; 3] {
    let n = normalize3(normal);
    let ndl = dot3(n, light).max(0.0);
    let half = normalize3(add3(light, view));
    let ndh = dot3(n, half).max(0.0);
    let r = roughness.clamp(0.04, 1.0);
    let spec_exp = (2.0 / (r * r * r * r).max(1e-4)).clamp(2.0, 2048.0) - 2.0;
    let spec = ndh.powf(spec_exp) * (0.04 + 0.10 * (1.0 - r)) * ndl;
    let occ = ao.clamp(0.15, 1.0);
    let illum = 0.24 * occ + 0.98 * ndl * (0.32 + 0.68 * occ);
    let light_col = [1.0, 0.95, 0.85];
    let mut c = [0.0; 3];
    for k in 0..3 {
        c[k] = albedo[k] * illum * light_col[k] + spec * light_col[k];
        // ACES-like tone curve; input is scene-linear, display transform is sRGB.
        let x = c[k].max(0.0);
        c[k] = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
        c[k] = linear_to_srgb(c[k].clamp(0.0, 1.0));
    }
    [
        (c[0] * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
        (c[1] * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
        (c[2] * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
    ]
}

/// Map a surface-height fraction to a parallax UV offset. Returns an array-space
/// coordinate (x, y) in pixels. The tangent-space view's +Y is up, while image
/// rows grow down, hence the sign on Y.
fn parallax_sample(
    region: &RegionView,
    x: f32,
    y: f32,
    view: [f32; 3],
    max_uv_shift: f32,
    layers: usize,
) -> (f32, f32) {
    let w = region.width as f32;
    let h = region.height as f32;
    let direction = [view[0] / view[2], -view[1] / view[2]];
    let shift_px = [
        direction[0] * max_uv_shift * w,
        direction[1] * max_uv_shift * h,
    ];
    let step = [shift_px[0] / layers as f32, shift_px[1] / layers as f32];
    let mut uv = [x, y];
    let mut layer_depth = 0.0;
    let layer_step = 1.0 / layers as f32;
    let mut sampled_height = bilinear_scalar(
        &region.height_norm,
        region.width,
        region.height,
        uv[0],
        uv[1],
    );
    let mut steps = 0;
    while layer_depth < sampled_height && steps < layers {
        uv[0] -= step[0];
        uv[1] -= step[1];
        sampled_height = bilinear_scalar(
            &region.height_norm,
            region.width,
            region.height,
            uv[0],
            uv[1],
        );
        layer_depth += layer_step;
        steps += 1;
    }
    let prev_uv = [uv[0] + step[0], uv[1] + step[1]];
    let prev_depth = (layer_depth - layer_step).max(0.0);
    let prev_h = bilinear_scalar(
        &region.height_norm,
        region.width,
        region.height,
        prev_uv[0],
        prev_uv[1],
    );
    let after = sampled_height - layer_depth;
    let before = prev_h - prev_depth;
    let denom = after - before;
    let t = if denom.abs() > 1e-7 {
        (after / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (
        prev_uv[0] + (uv[0] - prev_uv[0]) * t,
        prev_uv[1] + (uv[1] - prev_uv[1]) * t,
    )
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (i16::from(*x) - i16::from(*y)).abs() as f32)
        .sum::<f32>()
        / (a.len().max(1) as f32)
}

/// Compare the stored tangent normal with the finite-difference height normal
/// on interior pixels. Reports median and p95 unsigned angular error, degrees.
fn normal_height_angle(region: &RegionView) -> (f32, f32) {
    let w = region.width as i32;
    let h = region.height as i32;
    let texel_m = 1.0 / region.px_per_m.max(1e-6);
    let mut angles = Vec::new();
    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let i = (y * w + x) as usize;
            let dx = (region.height_m[i + 1] - region.height_m[i - 1]) / (2.0 * texel_m);
            let dy_up = (region.height_m[i - w as usize] - region.height_m[i + w as usize])
                / (2.0 * texel_m);
            let predicted = normalize3([-dx, -dy_up, 1.0]);
            let stored = region.normal[i];
            let c = dot3(predicted, stored).clamp(-1.0, 1.0);
            angles.push(c.acos().to_degrees());
        }
    }
    if angles.is_empty() {
        return (f32::NAN, f32::NAN);
    }
    angles.sort_by(|a, b| a.total_cmp(b));
    let median = angles[angles.len() / 2];
    let p95 = angles[((angles.len() as f32 * 0.95) as usize).min(angles.len() - 1)];
    (median, p95)
}

fn sha256_file(path: &Path) -> Result<String, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Ok(format!("{:x}", h.finalize()))
}

fn parse_args() -> Result<ProofArgs, String> {
    let mut fixture = None;
    let mut out = None;
    let mut regions = Vec::new();
    let mut parallax_uv = 0.035_f32;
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
            "--parallax" => {
                parallax_uv = args
                    .next()
                    .ok_or("--parallax needs a number")?
                    .parse::<f32>()
                    .map_err(|_| "--parallax must be a finite positive number")?;
            }
            other => return Err(format!("unknown argument '{other}'\n{USAGE}")),
        }
    }
    if !parallax_uv.is_finite() || parallax_uv <= 0.0 || parallax_uv > 0.25 {
        return Err("--parallax must be in (0, 0.25]".into());
    }
    let fixture = fixture.ok_or("--fixture <dir> is required")?;
    let out = out.ok_or("--out <dir> is required")?;
    if regions.is_empty() {
        regions = DEFAULT_REGIONS.iter().map(|s| s.to_string()).collect();
    }
    Ok(ProofArgs {
        fixture,
        out,
        regions,
        parallax_uv,
    })
}

fn render_region(
    region: &RegionView,
    out: &Path,
    args: &ProofArgs,
) -> Result<Value, Box<dyn Error>> {
    let w = region.width;
    let h = region.height;
    let n_px = (w * h) as usize;
    let light = normalize3([LIGHT_X, LIGHT_Y, LIGHT_Z]);
    let view = normalize3([VIEW_X, VIEW_Y, VIEW_Z]);
    let mut flat = RgbImage::new(w, h);
    let mut shaded = RgbImage::new(w, h);
    let mut parallax = RgbImage::new(w, h);

    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) as usize;
            let flat_px = [
                region.albedo_srgb[i * 3],
                region.albedo_srgb[i * 3 + 1],
                region.albedo_srgb[i * 3 + 2],
            ];
            flat.put_pixel(x, y, Rgb(flat_px));
            let s = shade(
                region.albedo_linear[i],
                region.normal[i],
                region.roughness[i],
                region.ao[i],
                light,
                view,
            );
            shaded.put_pixel(x, y, Rgb(s));

            let (sx, sy) = parallax_sample(
                region,
                x as f32,
                y as f32,
                view,
                args.parallax_uv,
                PARALLAX_LAYERS,
            );
            let albedo = bilinear_vec3(&region.albedo_linear, w, h, sx, sy);
            let normal = normalize3(bilinear_vec3(&region.normal, w, h, sx, sy));
            let rough = bilinear_scalar(&region.roughness, w, h, sx, sy);
            let ao = bilinear_scalar(&region.ao, w, h, sx, sy);
            parallax.put_pixel(x, y, Rgb(shade(albedo, normal, rough, ao, light, view)));
        }
    }

    let flat_path = out.join(format!("flat_{}.png", region.id));
    let shaded_path = out.join(format!("shaded_{}.png", region.id));
    let parallax_path = out.join(format!("parallax_{}.png", region.id));
    flat.save(&flat_path)?;
    shaded.save(&shaded_path)?;
    parallax.save(&parallax_path)?;

    let mut comparison = RgbImage::new(w * 3 + 8, h);
    for y in 0..h {
        for x in 0..w {
            comparison.put_pixel(x, y, *flat.get_pixel(x, y));
            comparison.put_pixel(w + 4 + x, y, *shaded.get_pixel(x, y));
            comparison.put_pixel((w + 4) * 2 + x, y, *parallax.get_pixel(x, y));
        }
        for x in [
            w,
            w + 1,
            w + 2,
            w + 3,
            (w + 4) * 2,
            (w + 4) * 2 + 1,
            (w + 4) * 2 + 2,
            (w + 4) * 2 + 3,
        ] {
            comparison.put_pixel(x, y, Rgb([255, 255, 255]));
        }
    }
    let comparison_path = out.join(format!("comparison_{}.png", region.id));
    comparison.save(&comparison_path)?;

    let (angle_median, angle_p95) = normal_height_angle(region);
    let mut artifacts = Vec::new();
    for (role, path) in [
        ("flat", &flat_path),
        ("shaded", &shaded_path),
        ("parallax", &parallax_path),
        ("comparison", &comparison_path),
    ] {
        let out_w = if role == "comparison" {
            comparison.width()
        } else {
            w
        };
        artifacts.push(json!({
            "role": role,
            "file": path.file_name().and_then(|s| s.to_str()).unwrap_or_default(),
            "width": out_w,
            "height": h,
            "sha256": sha256_file(path)?,
        }));
    }

    let record = json!({
        "region_id": region.id,
        "recipe": region.recipe,
        "seed": region.seed,
        "width": w,
        "height": h,
        "px_per_m": region.px_per_m,
        "height_min_m": region.height_min_m,
        "height_max_m": region.height_max_m,
        "height_range_m": region.height_max_m - region.height_min_m,
        "normal_vs_height_angle_median_deg": angle_median,
        "normal_vs_height_angle_p95_deg": angle_p95,
        "flat_vs_shaded_mean_abs_u8": mean_abs_diff(flat.as_raw(), shaded.as_raw()),
        "flat_vs_parallax_mean_abs_u8": mean_abs_diff(flat.as_raw(), parallax.as_raw()),
        "shaded_vs_parallax_mean_abs_u8": mean_abs_diff(shaded.as_raw(), parallax.as_raw()),
        "artifacts": artifacts,
        "n_pixels": n_px,
    });
    Ok(record)
}

fn write_contact_sheet(records: &[Value], out: &Path) -> Result<(), Box<dyn Error>> {
    let mut html = String::from(
        "<!doctype html><meta charset=\"utf-8\"><title>MatSynth trim proof</title>\
         <style>body{font:14px system-ui;background:#111;color:#eee;margin:24px;max-width:1500px}\
         .pair{margin:24px 0;padding:12px;border:1px solid #333;border-radius:8px}\
         .pair img{width:100%;height:auto;display:block}\
         .cap{color:#b9b9b9;margin:6px 0 14px}code{color:#f0c987}</style>\
         <h1>MatSynth trim-sheet proof — flat → raking-light material → parallax</h1>\
         <p>CPU-only, level-0 atlas. These are captures, not an AAA-quality or performance claim.</p>",
    );
    for record in records {
        let id = record["region_id"].as_str().unwrap_or_default();
        let recipe = record["recipe"].as_str().unwrap_or_default();
        let comp = format!("comparison_{id}.png");
        let angle = record["normal_vs_height_angle_median_deg"]
            .as_f64()
            .unwrap_or(f64::NAN);
        html.push_str(&format!(
            "<div class=\"pair\"><h2>{id}</h2><p class=\"cap\">recipe <code>{recipe}</code> · \
             {:.2} px/m · height range {:.4} m · normal-vs-height median angle {:.2}°</p>\
             <img src=\"{comp}\" alt=\"{id} comparison\">\
             <p class=\"cap\">Left: flat albedo (control). Middle: tangent-normal + AO + roughness, raking light. \
             Right: same shading with CPU parallax against height. No self-shadow, mip or GI pass.</p>\
             <p><a href=\"flat_{id}.png\">flat</a> · <a href=\"shaded_{id}.png\">shaded</a> · \
             <a href=\"parallax_{id}.png\">parallax</a></p></div>",
            record["px_per_m"].as_f64().unwrap_or(f64::NAN),
            record["height_range_m"].as_f64().unwrap_or(f64::NAN),
            angle
        ));
    }
    fs::write(out.join("index.html"), html)?;
    Ok(())
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = parse_args().map_err(std::io::Error::other)?;
    let (atlas, spec, _, _) = load_atlas(&args.fixture)?;
    fs::create_dir_all(&args.out)?;
    let light = normalize3([LIGHT_X, LIGHT_Y, LIGHT_Z]);
    let view = normalize3([VIEW_X, VIEW_Y, VIEW_Z]);
    let mut records = Vec::new();
    for id in &args.regions {
        let region = crop_region(&atlas, &spec, id).map_err(std::io::Error::other)?;
        let record = render_region(&region, &args.out, &args)?;
        records.push(record);
    }
    let manifest = json!({
        "schema": "foreplay.matsynth_trim_proof",
        "schema_version": 1,
        "date": "2026-12-21",
        "kind": "cpu_preview_level0_no_self_shadow_no_mips_no_gi",
        "fixture": args.fixture,
        "atlas_px": [atlas.width, atlas.height],
        "regions": records,
        "light_vector_tangent": light,
        "view_vector_tangent": view,
        "parallax_max_uv_shift": args.parallax_uv,
        "parallax_layers": PARALLAX_LAYERS,
        "shading": "albedo_linear * (0.24*AO + 0.98*NdotL*(0.32+0.68*AO)) + Blinn spec; ACES-like tone; sRGB",
        "limitations": [
            "CPU preview, not the Foreplay real-time renderer or a GPU capture.",
            "Level-0 maps only; no mip chain, gutter, bake, GI, shadow map, POM self-shadow or silhouette change.",
            "Parallax is a bounded integer-layer CPU march for preview value only.",
            "No claimed comparison to Assassin's Creed, Unreal or other external references."
        ],
        "artifacts": [
            "index.html",
            "proof_manifest.json"
        ],
    });
    fs::write(
        args.out.join("proof_manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    write_contact_sheet(
        &manifest["regions"].as_array().cloned().unwrap_or_default(),
        &args.out,
    )?;
    println!(
        "wrote {} region proof(s) to {} (CPU preview only)",
        args.regions.len(),
        args.out.display()
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("matsynth_trim_proof: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shading_changes_flat_control_and_keeps_output_in_range() {
        let albedo = [0.25, 0.20, 0.15];
        let normal = normalize3([0.2, 0.3, 0.9]);
        let lit = shade(
            albedo,
            normal,
            0.6,
            0.8,
            normalize3([-0.58, 0.48, 0.66]),
            [0.0, 0.0, 1.0],
        );
        assert!(
            lit.iter().any(|&v| v > 0),
            "shaded output must not be black"
        );
        let unlit = [
            linear_to_srgb(albedo[0]),
            linear_to_srgb(albedo[1]),
            linear_to_srgb(albedo[2]),
        ];
        let flat = [
            (unlit[0] * 255.0 + 0.5) as u8,
            (unlit[1] * 255.0 + 0.5) as u8,
            (unlit[2] * 255.0 + 0.5) as u8,
        ];
        assert_ne!(lit, flat, "lighting must change the flat control");
    }

    #[test]
    fn srgb_roundtrip_is_stable_for_known_points() {
        for c in [0.0_f32, 0.01, 0.18, 0.5, 1.0] {
            let r = linear_to_srgb(srgb_to_linear(c));
            assert!((r - c).abs() < 1e-5, "{c} -> {r}");
        }
    }

    #[test]
    fn bilinear_scalar_clamps_and_interpolates() {
        let v = [0.0_f32, 1.0, 2.0, 3.0];
        assert!((bilinear_scalar(&v, 2, 2, 0.5, 0.5) - 1.5).abs() < 1e-6);
        assert!((bilinear_scalar(&v, 2, 2, -4.0, -4.0) - 0.0).abs() < 1e-6);
    }
}
