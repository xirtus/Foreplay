// SPDX-License-Identifier: MPL-2.0

//! Computes `hair_metrics.json` for a pinned hair capture pair.
//!
//! The groomed capture and the groomless reference must use the same camera,
//! lights, document and resolution (the `--strand-budget 0` capture is the
//! reference). Counts and timings are parsed from the editor log written by
//! `foreplay-editor --persona-source ... --strand-budget N`.
//!
//! Usage:
//!   persona_hair_metrics --groomed PATH --baseline PATH --log PATH --out PATH
//!
//! Metrics (all defined in docs/persona/research/hair-research.md §2):
//! - hair_mask_px: pixels whose RGB differs from the baseline by > 2/255
//! - chroma: mean CIELAB a*, b* and C = sqrt(a*^2 + b*^2) over the mask
//! - spec_ratio: p95 / p50 of linear relative luminance over the mask
//! - hairline_arc_frac: fraction of a fixed forehead-arc sample that is hair
//! - hf_luma_energy: mean squared 1-px Laplacian of linear luminance
//! - rendered_curves / packed_segments / segment_bytes / preview_ms

use std::{env, fs, path::Path, path::PathBuf, process};

// Fixed forehead arc in the 512^2 pinned front capture. The ellipse hugs the
// measured hairline of the 20,000-curve capture (top y ~= 155 at x = 256;
// ends ~= (202, 190) and (310, 190)); it is deliberately fixed so the metric
// measures hairline coverage, not a re-fitted boundary.
const HAIRLINE_ARC_CENTER: (f64, f64) = (256.0, 236.0);
const HAIRLINE_ARC_RADII: (f64, f64) = (66.0, 81.0);
const HAIRLINE_ARC_START_DEG: f64 = 215.0;
const HAIRLINE_ARC_END_DEG: f64 = 325.0;
const HAIRLINE_ARC_SAMPLES: usize = 97;

struct Args {
    groomed: PathBuf,
    baseline: PathBuf,
    log: Option<PathBuf>,
    out: Option<PathBuf>,
}

fn next_value(args: &[String], index: &mut usize, flag: &str) -> Result<String, String> {
    *index += 1;
    args.get(*index)
        .cloned()
        .ok_or_else(|| format!("{flag} needs a value"))
}

fn parse_args() -> Result<Args, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut groomed = None;
    let mut baseline = None;
    let mut log = None;
    let mut out = None;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--groomed" => groomed = Some(PathBuf::from(next_value(&args, &mut index, "--groomed")?)),
            "--baseline" => {
                baseline = Some(PathBuf::from(next_value(&args, &mut index, "--baseline")?))
            }
            "--log" => log = Some(PathBuf::from(next_value(&args, &mut index, "--log")?)),
            "--out" => out = Some(PathBuf::from(next_value(&args, &mut index, "--out")?)),
            other => return Err(format!("unknown argument {other:?}")),
        }
        index += 1;
    }
    Ok(Args {
        groomed: groomed.ok_or("--groomed PATH is required")?,
        baseline: baseline.ok_or("--baseline PATH is required")?,
        log,
        out,
    })
}

fn srgb_to_linear(channel: u8) -> f64 {
    let c = f64::from(channel) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn luminance(rgb: [u8; 3]) -> f64 {
    0.212_639_0 * srgb_to_linear(rgb[0])
        + 0.715_168_6 * srgb_to_linear(rgb[1])
        + 0.072_175_1 * srgb_to_linear(rgb[2])
}

fn lab(rgb: [u8; 3]) -> (f64, f64, f64) {
    let r = srgb_to_linear(rgb[0]);
    let g = srgb_to_linear(rgb[1]);
    let b = srgb_to_linear(rgb[2]);
    let x = (0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b) / 0.950_47;
    let y = 0.212_672_9 * r + 0.715_152_2 * g + 0.072_175_0 * b;
    let z = (0.019_333_9 * r + 0.119_192_0 * g + 0.950_304_1 * b) / 1.088_83;
    let f = |t: f64| {
        if t > 216.0 / 24_389.0 {
            t.cbrt()
        } else {
            // t / (3 * (6/29)^2) + 4/29
            (841.0 / 108.0) * t + 4.0 / 29.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

fn find_number(log: &str, prefix: &str) -> Option<f64> {
    let line = log.lines().find(|line| line.starts_with(prefix))?;
    let tail = &line[prefix.len()..];
    tail.split(|ch: char| !(ch.is_ascii_digit() || ch == '.' || ch == '-'))
        .find(|token| !token.is_empty())
        .and_then(|token| token.parse().ok())
}

#[derive(Default)]
struct LogStats {
    rendered_curves: Option<u64>,
    packed_curves: Option<u64>,
    pinned_roots: Option<u64>,
    packed_segments: Option<u64>,
    segment_bytes: Option<u64>,
    segment_capacity_bytes: Option<u64>,
    preview_ms: Option<f64>,
    capture_wall_ms: Option<f64>,
}

fn parse_log(path: &Path) -> Result<LogStats, String> {
    let log = fs::read_to_string(path).map_err(|error| error.to_string())?;
    let mut stats = LogStats::default();
    if let Some(line) = log.lines().find(|line| line.starts_with("Authored groom · ")) {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        // Authored groom · N rendered curves · M packed · K pinned roots
        stats.rendered_curves = tokens.get(3).and_then(|t| t.parse().ok());
        stats.packed_curves = tokens.get(7).and_then(|t| t.parse().ok());
        stats.pinned_roots = tokens.get(10).and_then(|t| t.parse().ok());
    }
    if let Some(line) = log
        .lines()
        .find(|line| line.starts_with("Authored groom segments · "))
    {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        // Authored groom segments · N packed segments · B bytes · C capacity bytes
        stats.packed_segments = tokens.get(4).and_then(|t| t.parse().ok());
        stats.segment_bytes = tokens.get(8).and_then(|t| t.parse().ok());
        stats.segment_capacity_bytes = tokens.get(11).and_then(|t| t.parse().ok());
    }
    stats.preview_ms = find_number(&log, "Preview capture · ");
    stats.capture_wall_ms = find_number(&log, "Capture wall · ");
    Ok(stats)
}

fn main() {
    if let Err(error) = run() {
        eprintln!("persona_hair_metrics: {error}");
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let groomed = image::open(&args.groomed)
        .map_err(|error| error.to_string())?
        .to_rgba8();
    let baseline = image::open(&args.baseline)
        .map_err(|error| error.to_string())?
        .to_rgba8();
    if groomed.dimensions() != baseline.dimensions() {
        return Err(format!(
            "capture size mismatch: {:?} vs {:?}",
            groomed.dimensions(),
            baseline.dimensions()
        ));
    }
    let (width, height) = groomed.dimensions();
    let (w, h) = (width as usize, height as usize);
    let pixels = w * h;
    let gp = groomed.as_raw();
    let bp = baseline.as_raw();

    let mut mask = vec![false; pixels];
    let mut mask_px = 0usize;
    for i in 0..pixels {
        let o = i * 4;
        let differs = (0..3).any(|c| gp[o + c].abs_diff(bp[o + c]) > 2);
        mask[i] = differs;
        mask_px += usize::from(differs);
    }
    if mask_px == 0 {
        return Err("empty hair mask (groomed and baseline are identical)".into());
    }

    let mut luma_values = Vec::with_capacity(mask_px);
    let mut luma_grid = vec![f64::NAN; pixels];
    let (mut sum_l, mut sum_a, mut sum_b, mut sum_chroma) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..pixels {
        if !mask[i] {
            continue;
        }
        let o = i * 4;
        let rgb = [gp[o], gp[o + 1], gp[o + 2]];
        let y = luminance(rgb);
        luma_grid[i] = y;
        luma_values.push(y);
        let (l, a, b) = lab(rgb);
        sum_l += l;
        sum_a += a;
        sum_b += b;
        sum_chroma += (a * a + b * b).sqrt();
    }
    let n = mask_px as f64;
    luma_values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p50 = percentile(&luma_values, 50.0);
    let p95 = percentile(&luma_values, 95.0);

    // Mean squared 1-px Laplacian over mask pixels whose 4 neighbours are also mask.
    let mut hf_sum = 0.0f64;
    let mut hf_count = 0usize;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            if !mask[i] {
                continue;
            }
            let (l, r, u, d) = (i - 1, i + 1, i - w, i + w);
            if !(mask[l] && mask[r] && mask[u] && mask[d]) {
                continue;
            }
            let laplacian = 4.0 * luma_grid[i]
                - luma_grid[l]
                - luma_grid[r]
                - luma_grid[u]
                - luma_grid[d];
            hf_sum += laplacian * laplacian;
            hf_count += 1;
        }
    }
    let hf_luma_energy = if hf_count > 0 {
        hf_sum / hf_count as f64
    } else {
        f64::NAN
    };

    // Fixed forehead hairline arc, sampled at 97 points (angles in degrees, y down).
    let mut covered = 0usize;
    for sample in 0..HAIRLINE_ARC_SAMPLES {
        let t = f64::from(sample as u32) / (HAIRLINE_ARC_SAMPLES - 1) as f64;
        let deg = HAIRLINE_ARC_START_DEG + (HAIRLINE_ARC_END_DEG - HAIRLINE_ARC_START_DEG) * t;
        let rad = deg.to_radians();
        let x = (HAIRLINE_ARC_CENTER.0 + HAIRLINE_ARC_RADII.0 * rad.cos()).round();
        let y = (HAIRLINE_ARC_CENTER.1 + HAIRLINE_ARC_RADII.1 * rad.sin()).round();
        if x >= 0.0 && y >= 0.0 && (x as usize) < w && (y as usize) < h {
            covered += usize::from(mask[y as usize * w + x as usize]);
        }
    }
    let hairline_arc_frac = covered as f64 / HAIRLINE_ARC_SAMPLES as f64;

    let stats = match &args.log {
        Some(path) => parse_log(path)?,
        None => LogStats::default(),
    };

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str("  \"schema\": \"foreplay.hair-metrics/1\",\n");
    json.push_str(&format!(
        "  \"groomed\": {:?},\n  \"baseline\": {:?},\n  \"width\": {width},\n  \"height\": {height},\n",
        args.groomed.display().to_string(),
        args.baseline.display().to_string()
    ));
    json.push_str(&format!("  \"hair_mask_px\": {mask_px},\n"));
    json.push_str(&format!(
        "  \"hair_mask_frac\": {:.6},\n",
        mask_px as f64 / pixels as f64
    ));
    json.push_str(&format!("  \"mean_lab_l\": {:.4},\n", sum_l / n));
    json.push_str(&format!("  \"mean_lab_a\": {:.4},\n", sum_a / n));
    json.push_str(&format!("  \"mean_lab_b\": {:.4},\n", sum_b / n));
    json.push_str(&format!("  \"mean_chroma_ab\": {:.4},\n", sum_chroma / n));
    json.push_str(&format!("  \"luma_p50\": {p50:.6},\n"));
    json.push_str(&format!("  \"luma_p95\": {p95:.6},\n"));
    json.push_str(&format!("  \"spec_ratio\": {:.6},\n", p95 / p50));
    json.push_str(&format!(
        "  \"hairline_arc_samples\": {HAIRLINE_ARC_SAMPLES},\n  \"hairline_arc_covered\": {covered},\n  \"hairline_arc_frac\": {hairline_arc_frac:.6},\n"
    ));
    json.push_str(&format!("  \"hf_luma_samples\": {hf_count},\n"));
    json.push_str(&format!("  \"hf_luma_energy\": {hf_luma_energy:.9},\n"));
    let option_u64 = |value: Option<u64>| {
        value.map_or_else(|| "null".to_string(), |v| v.to_string())
    };
    let option_f64 = |value: Option<f64>| {
        value.map_or_else(|| "null".to_string(), |v| format!("{v:.3}"))
    };
    json.push_str(&format!(
        "  \"rendered_curves\": {},\n  \"packed_curves\": {},\n  \"pinned_roots\": {},\n",
        option_u64(stats.rendered_curves),
        option_u64(stats.packed_curves),
        option_u64(stats.pinned_roots)
    ));
    json.push_str(&format!(
        "  \"packed_segments\": {},\n  \"segment_bytes\": {},\n  \"segment_capacity_bytes\": {},\n",
        option_u64(stats.packed_segments),
        option_u64(stats.segment_bytes),
        option_u64(stats.segment_capacity_bytes)
    ));
    json.push_str(&format!(
        "  \"preview_ms\": {},\n  \"capture_wall_ms\": {}\n}}\n",
        option_f64(stats.preview_ms),
        option_f64(stats.capture_wall_ms)
    ));

    match &args.out {
        Some(path) => {
            fs::write(path, json).map_err(|error| error.to_string())?;
            println!("{}", path.display());
        }
        None => print!("{json}"),
    }
    Ok(())
}
