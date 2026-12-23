// SPDX-License-Identifier: MPL-2.0
//! Height-aware trim-sheet mip demo plus a gutter audit for the packed baseline atlas.
//!
//! This is a CPU cook-side diagnostic, not a renderer/performance claim. For each
//! selected region it builds a per-region mip chain (level 0..=6):
//!   * albedo is filtered in linear space and re-encoded to sRGB;
//!   * height is filtered in metres;
//!   * tangent normals are regenerated from the filtered metric height;
//!   * roughness and AO are box-filtered.
//! A naive vector-downsampled normal is kept alongside, so the manifest can report
//! the angular difference between the two approaches.
//!
//! The packed baseline atlas has zero gutter. This tool does not silently claim
//! the atlas can be sampled directionally across region borders: it records each
//! region's available border gap, flags it against the `2^(M+1)` gutter rule, and
//! demonstrates the per-region mip-tail alternative (each region has its own
//! mip chain, so no filter tap can reach another region).

#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use foreplay_ir::trim_sheet::TrimSheetSpec;
use image::{Rgb, RgbImage};
use serde_json::{Value, json};

const USAGE: &str = "\
matsynth_trim_mips — per-region height-aware mip chain + packed-atlas gutter audit

USAGE:
    cargo run -p foreplay-player --bin matsynth_trim_mips --locked -- \\
        --fixture <dir> --out <dir> [--max-mip 6] [--region <id>]...

    --fixture <dir>   Directory written by matsynth_trim_builder
    --out <dir>       Output directory (created if missing)
    --max-mip <n>     Highest mip level to build (default 6)
    --region <id>     Region to build mips for; repeat for several. Defaults to
                      trim_mid_medieval_blocks_05 and trim_bottom_cobblestone_01.
";
const DEFAULT_REGIONS: [&str; 2] = ["trim_mid_medieval_blocks_05", "trim_bottom_cobblestone_01"];

#[derive(Clone, Debug)]
struct Args {
    fixture: PathBuf,
    out: PathBuf,
    regions: Vec<String>,
    max_mip: u32,
}

#[derive(Clone, Debug)]
struct Level {
    width: u32,
    height: u32,
    albedo_linear: Vec<[f32; 3]>,
    albedo_srgb: Vec<[f32; 3]>,
    normal_from_height: Vec<[f32; 3]>,
    naive_normal: Vec<[f32; 3]>,
    roughness: Vec<f32>,
    ao: Vec<f32>,
    height_m: Vec<f32>,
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

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-8);
    [v[0] / l, v[1] / l, v[2] / l]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn parse_args() -> Result<Args, String> {
    let mut fixture = None;
    let mut out = None;
    let mut regions = Vec::new();
    let mut max_mip = 6_u32;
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
            "--max-mip" => {
                max_mip = args
                    .next()
                    .ok_or("--max-mip needs a number")?
                    .parse::<u32>()
                    .map_err(|_| "--max-mip must be a nonnegative integer")?;
            }
            other => return Err(format!("unknown argument '{other}'\n{USAGE}")),
        }
    }
    if max_mip > 8 {
        return Err("--max-mip must be <= 8 for this diagnostic".into());
    }
    let fixture = fixture.ok_or("--fixture <dir> is required")?;
    let out = out.ok_or("--out <dir> is required")?;
    if regions.is_empty() {
        regions = DEFAULT_REGIONS.iter().map(|s| s.to_string()).collect();
    }
    Ok(Args {
        fixture,
        out,
        regions,
        max_mip,
    })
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
                    // At full-cover atlas borders we only filter within the region;
                    // wrap is used only when the authored region actually tiles.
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
            let dx = if wrap_u { 2.0 } else { (xp - xm).max(1) as f32 };
            let dy = if wrap_v { 2.0 } else { (yp - ym).max(1) as f32 };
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
    height
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(*v), hi.max(*v))
        })
}

fn angular_difference_deg(a: &[[f32; 3]], b: &[[f32; 3]]) -> (f32, f32) {
    let mut values: Vec<f32> = a
        .iter()
        .zip(b)
        .map(|(x, y)| dot3(*x, *y).clamp(-1.0, 1.0).acos().to_degrees())
        .collect();
    values.sort_by(|x, y| x.total_cmp(y));
    let median = values[values.len() / 2];
    let p95 = values[((values.len() as f32 * 0.95) as usize).min(values.len() - 1)];
    (median, p95)
}

fn region_gutter_px(spec: &TrimSheetSpec) -> Vec<Value> {
    // Minimum empty border gap of a region to another region or the atlas edge.
    // The baseline fixture touches other regions on every side -> gap 0.
    let mut rows = Vec::new();
    for region in &spec.regions {
        let r = &region.pixel_rect;
        let mut min_gap =
            r.x.min(r.y)
                .min(spec.pixel_width - (r.x + r.width))
                .min(spec.pixel_height - (r.y + r.height));
        for other in &spec.regions {
            if other.id == region.id {
                continue;
            }
            let o = &other.pixel_rect;
            let x_overlap = r.x < o.x + o.width && o.x < r.x + r.width;
            let y_overlap = r.y < o.y + o.height && o.y < r.y + r.height;
            if x_overlap {
                if o.y >= r.y + r.height {
                    min_gap = min_gap.min(o.y - (r.y + r.height));
                } else if r.y >= o.y + o.height {
                    min_gap = min_gap.min(r.y - (o.y + o.height));
                }
            }
            if y_overlap {
                if o.x >= r.x + r.width {
                    min_gap = min_gap.min(o.x - (r.x + r.width));
                } else if r.x >= o.x + o.width {
                    min_gap = min_gap.min(r.x - (o.x + o.width));
                }
            }
        }
        rows.push(json!({
            "region_id": region.id,
            "min_border_gap_px": min_gap,
            "required_padding_for_mip0_px": 2,
            "required_padding_for_mip6_px": 128,
            "safe_for_atlas_sampler_through_mip6": min_gap >= 128,
        }));
    }
    rows
}

fn write_level_png(level: &Level, path: &Path, which: &str) -> Result<(), Box<dyn Error>> {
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
                "normal_naive" => {
                    let p = level.naive_normal[i];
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
                _ => return Err("unknown level png kind".into()),
            };
            image.put_pixel(x, y, rgb);
        }
    }
    image.save(path)?;
    Ok(())
}

fn build_region(
    spec: &TrimSheetSpec,
    fixture: &Path,
    out: &Path,
    region_id: &str,
    max_mip: u32,
) -> Result<Value, Box<dyn Error>> {
    let region = spec
        .regions
        .iter()
        .find(|r| r.id == region_id)
        .ok_or_else(|| format!("unknown region {region_id}"))?;
    let w0 = region.pixel_rect.width;
    let h0 = region.pixel_rect.height;
    let px_per_m = w0 as f32 / region.physical_rect.width;
    let albedo = image::open(fixture.join("albedo_srgb.png"))?.to_rgb8();
    let normal = image::open(fixture.join("normal_gl.png"))?.to_rgb8();
    let roughness = image::open(fixture.join("roughness.png"))?.to_luma8();
    let ao = image::open(fixture.join("ao.png"))?.to_luma8();
    let height = image::open(fixture.join("height16.png"))?.to_luma16();
    let manifest: Value =
        serde_json::from_slice(&fs::read(fixture.join("trim_sheet_manifest.json"))?)?;
    let min_m = manifest["height"]["min_m"]
        .as_f64()
        .ok_or("manifest height.min_m")? as f32;
    let max_m = manifest["height"]["max_m"]
        .as_f64()
        .ok_or("manifest height.max_m")? as f32;
    let range = max_m - min_m;
    let mut albedo_linear = Vec::with_capacity((w0 * h0) as usize);
    let mut albedo_srgb = Vec::with_capacity((w0 * h0) as usize);
    let mut naive_normal = Vec::with_capacity((w0 * h0) as usize);
    let mut rough = Vec::with_capacity((w0 * h0) as usize);
    let mut aos = Vec::with_capacity((w0 * h0) as usize);
    let mut height_m = Vec::with_capacity((w0 * h0) as usize);
    let px = &region.pixel_rect;
    for y in px.y..px.y + px.height {
        for x in px.x..px.x + px.width {
            let a = albedo.get_pixel(x, y);
            let lin = [
                srgb_to_linear(a[0] as f32 / 255.0),
                srgb_to_linear(a[1] as f32 / 255.0),
                srgb_to_linear(a[2] as f32 / 255.0),
            ];
            albedo_linear.push(lin);
            albedo_srgb.push([
                a[0] as f32 / 255.0,
                a[1] as f32 / 255.0,
                a[2] as f32 / 255.0,
            ]);
            let n = normal.get_pixel(x, y);
            naive_normal.push(normalize3([
                n[0] as f32 / 127.5 - 1.0,
                n[1] as f32 / 127.5 - 1.0,
                n[2] as f32 / 127.5 - 1.0,
            ]));
            rough.push(roughness.get_pixel(x, y)[0] as f32 / 255.0);
            aos.push(ao.get_pixel(x, y)[0] as f32 / 255.0);
            height_m.push(min_m + (height.get_pixel(x, y)[0] as f32 / 65535.0) * range);
        }
    }
    let normal_from_height = normals_from_height(
        &height_m,
        w0,
        h0,
        1.0 / px_per_m,
        region.wrap_u,
        region.wrap_v,
    );
    let mut level = Level {
        width: w0,
        height: h0,
        albedo_linear,
        albedo_srgb,
        normal_from_height,
        naive_normal,
        roughness: rough,
        ao: aos,
        height_m,
    };
    let dir = out.join("mips").join(region_id);
    fs::create_dir_all(&dir)?;
    let mut levels = Vec::new();
    for l in 0..=max_mip {
        let (lo, hi) = height_range(&level.height_m);
        let (median, p95) = angular_difference_deg(&level.normal_from_height, &level.naive_normal);
        let base_name = format!("mip_{l}");
        write_level_png(
            &level,
            &dir.join(format!("{base_name}_albedo.png")),
            "albedo",
        )?;
        write_level_png(
            &level,
            &dir.join(format!("{base_name}_normal_from_height.png")),
            "normal_from_height",
        )?;
        write_level_png(
            &level,
            &dir.join(format!("{base_name}_normal_naive.png")),
            "normal_naive",
        )?;
        write_level_png(
            &level,
            &dir.join(format!("{base_name}_roughness.png")),
            "roughness",
        )?;
        levels.push(json!({
            "level": l,
            "width": level.width,
            "height": level.height,
            "height_min_m": lo,
            "height_max_m": hi,
            "normal_from_height_vs_naive_median_deg": median,
            "normal_from_height_vs_naive_p95_deg": p95,
            "albedo": format!("mips/{region_id}/{base_name}_albedo.png"),
            "normal_from_height": format!("mips/{region_id}/{base_name}_normal_from_height.png"),
            "normal_naive": format!("mips/{region_id}/{base_name}_normal_naive.png"),
            "roughness": format!("mips/{region_id}/{base_name}_roughness.png"),
        }));
        if l == max_mip {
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
        let (new_naive, _, _) = downsample_vec3(
            &level.naive_normal,
            level.width,
            level.height,
            region.wrap_u,
            region.wrap_v,
        )?;
        let new_naive = new_naive.into_iter().map(normalize3).collect();
        let spacing_m = (1u64 << (l + 1)) as f32 / px_per_m;
        let new_normal_from_height =
            normals_from_height(&new_height, nw, nh, spacing_m, region.wrap_u, region.wrap_v);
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
        level = Level {
            width: nw,
            height: nh,
            albedo_linear: new_albedo,
            albedo_srgb: new_srgb,
            normal_from_height: new_normal_from_height,
            naive_normal: new_naive,
            roughness: new_rough,
            ao: new_ao,
            height_m: new_height,
        };
    }
    Ok(json!({
        "region_id": region_id,
        "recipe": region.material_recipe,
        "px_per_m": px_per_m,
        "wrap_u": region.wrap_u,
        "wrap_v": region.wrap_v,
        "max_mip": max_mip,
        "levels": levels,
    }))
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = parse_args().map_err(std::io::Error::other)?;
    let spec: TrimSheetSpec =
        serde_json::from_slice(&fs::read(args.fixture.join("trim_sheet_spec.json"))?)?;
    spec.validate().map_err(std::io::Error::other)?;
    spec.validate_full_coverage()
        .map_err(std::io::Error::other)?;
    fs::create_dir_all(&args.out)?;
    let mut region_records = Vec::new();
    for id in &args.regions {
        region_records.push(build_region(
            &spec,
            &args.fixture,
            &args.out,
            id,
            args.max_mip,
        )?);
    }
    let gutter = region_gutter_px(&spec);
    let any_safe = gutter.iter().any(|r| {
        r["safe_for_atlas_sampler_through_mip6"]
            .as_bool()
            .unwrap_or(false)
    });
    let manifest = json!({
        "schema": "foreplay.matsynth_trim_mip_audit",
        "schema_version": 1,
        "date": "2026-12-21",
        "state": "diagnostic_demo_not_an_atlas_sampler_implementation",
        "fixture": args.fixture,
        "max_mip": args.max_mip,
        "height_aware_filtering": "box filter height in metres then regenerate tangent normals; compare to box-filtered vectors + normalise",
        "gutter_rule": "padding_px >= 2^(M+1) to sample through mip M; current packed baseline has 0",
        "region_gutter_audit": gutter,
        "atlas_padding_has_any_safe_region_through_mip6": any_safe,
        "per_region_demo": region_records,
        "limitations": [
            "Per-region mips are a diagnostic implementation with wrap_u and clamp_v, not an atlas-resident GPU mip chain.",
            "No anisotropic sampling, mip bias, texture compression or seam-lighting measurement was run.",
            "The packed 12-region atlas has zero gutter; it should not be sampled with a cross-region bilinear atlas sampler without repacking or a separate per-region mip tail.",
            "Normal-from-height comparison is an angular sanity check, not an image-quality claim."
        ],
    });
    fs::write(
        args.out.join("mip_audit_manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    let mut html = String::from(
        "<!doctype html><meta charset=\"utf-8\"><title>MatSynth trim mip audit</title>\
         <style>body{font:14px system-ui;background:#111;color:#eee;margin:24px;max-width:1500px}\
         .row{display:flex;gap:12px;flex-wrap:wrap;align-items:flex-start}\
         figure{margin:0;padding:8px;background:#181818;border:1px solid #333}\
         figure img{display:block;image-rendering:pixelated;max-width:100%}figcaption{color:#bbb;font-size:12px;margin-top:4px}\
         code{color:#f0c987}</style>\
         <h1>MatSynth trim — per-region height-aware mip demo</h1>\
         <p>Diagnostic only: the packed baseline has zero gutter. These per-region mip tails are the bleed-safe alternative.</p>",
    );
    for record in manifest["per_region_demo"]
        .as_array()
        .cloned()
        .unwrap_or_default()
    {
        let id = record["region_id"].as_str().unwrap_or_default();
        html.push_str(&format!("<h2>{id}</h2><div class=\"row\">"));
        for level in record["levels"].as_array().cloned().unwrap_or_default() {
            let l = level["level"].as_u64().unwrap_or(0);
            let w = level["width"].as_u64().unwrap_or(0);
            let h = level["height"].as_u64().unwrap_or(0);
            let nf = level["normal_from_height"].as_str().unwrap_or_default();
            let nn = level["normal_naive"].as_str().unwrap_or_default();
            html.push_str(&format!(
                "<figure><img src=\"{nf}\" alt=\"mip {l} normal from height\" style=\"width:{}px\"><figcaption>mip {l} · {w}×{h}<br>normal from height<br><a href=\"{nn}\">naive</a></figcaption></figure>",
                (w * 2).clamp(96, 420)
            ));
        }
        html.push_str("</div>");
    }
    fs::write(args.out.join("index.html"), html)?;
    println!(
        "wrote per-region mips and gutter audit to {} (diagnostic only)",
        args.out.display()
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("matsynth_trim_mips: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        // Height rises along +x -> surface normal leans toward -x.
        let mut height = vec![0.0_f32; 16];
        for y in 0..4 {
            for x in 0..4 {
                height[y * 4 + x] = x as f32 * 0.01;
            }
        }
        let n = normals_from_height(&height, 4, 4, 0.01, false, false);
        assert!(
            n[1 * 4 + 1][0] < -0.5,
            "normal should lean toward -x: {:?}",
            n[5]
        );
    }
}
