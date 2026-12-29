// SPDX-License-Identifier: MPL-2.0
//! Flora forest viewer.
//!
//! `flora_forest` opens a window (fly with WASD + mouse or a gamepad).
//! `flora_forest --capture DIR [--views floor,vista,...]` renders stills
//! headless. Options: `--seed N --trees N --understory N --width W --height H
//! --season PHASE --hour H --rain R --snow --years N --msaa N
//! --haze AMOUNT --wind STRENGTH --frames N --bench-json PATH --baseline PATH`
//! (with several frames each view is filmed, 15 a second).

use foreplay_flora::env::Env;
use foreplay_flora::render::{FloraRenderer, GpuFrameTimings, Quality, Show, View};
use foreplay_flora::views;
use foreplay_flora::world::WorldConfig;
use std::fmt::Write as _;
use std::path::PathBuf;

#[derive(Debug, Default)]
struct Args {
    capture: Option<PathBuf>,
    views: Vec<String>,
    width: u32,
    height: u32,
    seed: u64,
    trees: Option<usize>,
    understory: Option<usize>,
    season: Option<f32>,
    hour: Option<f32>,
    rain: Option<f32>,
    haze: Option<f32>,
    wind: Option<f32>,
    frames: u32,
    snow: bool,
    years: f32,
    msaa: Option<u32>,
    tag: String,
    bench_json: Option<PathBuf>,
    baseline: Option<PathBuf>,
}

#[derive(Clone, Debug)]
struct BenchView {
    view: String,
    tag: String,
    frames: u32,
    wall_ms: f32,
    gt: GpuFrameTimings,
}

#[derive(Clone, Debug)]
struct BaselineView {
    view: String,
    total_ms: f32,
    main_ms: f32,
    shadow0_ms: f32,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn json_field_value<'a>(obj: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let pos = obj.find(&needle)?;
    let after = obj[pos + needle.len()..].trim_start();
    Some(after.strip_prefix(':')?.trim_start())
}

fn json_string_field(obj: &str, key: &str) -> Option<String> {
    let val = json_field_value(obj, key)?.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = val.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => {
                let esc = chars.next()?;
                match esc {
                    '"' | '\\' | '/' => out.push(esc),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    other => out.push(other),
                }
            }
            other => out.push(other),
        }
    }
    None
}

fn json_f32_field(obj: &str, key: &str) -> Option<f32> {
    let val = json_field_value(obj, key)?;
    let end = val
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(val.len());
    val[..end].parse().ok()
}

fn parse_baseline(text: &str) -> Vec<BaselineView> {
    let mut out = Vec::new();
    let Some(vpos) = text.find("\"views\"") else {
        return out;
    };
    let rest = &text[vpos..];
    let Some(arr_start) = rest.find('[') else {
        return out;
    };
    let mut s = &rest[arr_start + 1..];
    while let Some(obj_start) = s.find('{') {
        if let Some(arr_end) = s.find(']') {
            if arr_end < obj_start {
                break;
            }
        }
        let after = &s[obj_start + 1..];
        let Some(obj_end) = after.find('}') else {
            break;
        };
        let obj = &after[..obj_end];
        if let Some(view) = json_string_field(obj, "view") {
            out.push(BaselineView {
                view,
                total_ms: json_f32_field(obj, "total_ms").unwrap_or(0.0),
                main_ms: json_f32_field(obj, "main_ms").unwrap_or(0.0),
                shadow0_ms: json_f32_field(obj, "shadow0_ms").unwrap_or(0.0),
            });
        }
        s = &after[obj_end + 1..];
    }
    out
}

fn format_bench_json(
    seed: u64,
    trees: usize,
    understory: usize,
    width: u32,
    height: u32,
    msaa: u32,
    archetypes: usize,
    leaves_total: usize,
    impostor_kept_ratio: f32,
    views: &[BenchView],
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"seed\": {seed},");
    let _ = writeln!(out, "  \"trees\": {trees},");
    let _ = writeln!(out, "  \"understory\": {understory},");
    let _ = writeln!(out, "  \"width\": {width},");
    let _ = writeln!(out, "  \"height\": {height},");
    let _ = writeln!(out, "  \"msaa\": {msaa},");
    let _ = writeln!(out, "  \"archetypes\": {archetypes},");
    let _ = writeln!(out, "  \"leaves_total\": {leaves_total},");
    let _ = writeln!(out, "  \"impostor_kept_ratio\": {impostor_kept_ratio:.4},");
    let _ = writeln!(out, "  \"views\": [");
    for (i, v) in views.iter().enumerate() {
        let comma = if i + 1 < views.len() { "," } else { "" };
        let gt = v.gt;
        let _ = writeln!(
            out,
            "    {{\"view\": \"{}\", \"tag\": \"{}\", \"frames\": {}, \"wall_ms\": {:.3}, \"cull_ms\": {:.3}, \"shadow0_ms\": {:.3}, \"shadow1_ms\": {:.3}, \"main_ms\": {:.3}, \"shafts_ms\": {:.3}, \"post_ms\": {:.3}, \"total_ms\": {:.3}}}{comma}",
            json_escape(&v.view),
            json_escape(&v.tag),
            v.frames,
            v.wall_ms,
            gt.cull_ms,
            gt.shadow0_ms,
            gt.shadow1_ms,
            gt.main_ms,
            gt.shafts_ms,
            gt.post_ms,
            gt.total_ms,
        );
    }
    let _ = writeln!(out, "  ]");
    let _ = writeln!(out, "}}");
    out
}

fn parse() -> Args {
    let mut a = Args { width: 1280, height: 720, seed: 1, frames: 1, ..Default::default() };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let next = |i: usize| v.get(i + 1).cloned().unwrap_or_default();
        match v[i].as_str() {
            "--capture" => a.capture = Some(PathBuf::from(next(i))),
            "--views" => a.views = next(i).split(',').map(str::to_string).collect(),
            "--width" => a.width = next(i).parse().unwrap_or(1280),
            "--height" => a.height = next(i).parse().unwrap_or(720),
            "--seed" => a.seed = next(i).parse().unwrap_or(1),
            "--trees" => a.trees = next(i).parse().ok(),
            "--understory" => a.understory = next(i).parse().ok(),
            "--season" => a.season = next(i).parse().ok(),
            "--hour" => a.hour = next(i).parse().ok(),
            "--rain" => a.rain = next(i).parse().ok(),
            "--haze" => a.haze = next(i).parse().ok(),
            "--wind" => a.wind = next(i).parse().ok(),
            "--frames" => a.frames = next(i).parse().unwrap_or(1).max(1),
            "--years" => a.years = next(i).parse().unwrap_or(0.0),
            "--msaa" => a.msaa = next(i).parse().ok(),
            "--tag" => a.tag = next(i),
            "--bench-json" => a.bench_json = Some(PathBuf::from(next(i))),
            "--baseline" => a.baseline = Some(PathBuf::from(next(i))),
            "--snow" => {
                a.snow = true;
                i += 1;
                continue;
            }
            "--stats" => {
                print_stats();
                std::process::exit(0);
            }
            other => {
                eprintln!("unknown option {other}");
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    a
}

fn print_stats() {
    for sp in foreplay_flora::species::ALL {
        let t0 = std::time::Instant::now();
        let t = foreplay_flora::grow::grow(&sp, 1);
        println!("{:7} h={:5.1} r={:5.1} trunk={:.2} leaves={:6} bark_tris={:6} levels={:?} {:?}", sp.name, t.height, t.radius, t.trunk_radius, t.leaves.len(), t.bark_index.len() / 3, t.bark_counts.map(|c| c / 3), t0.elapsed());
    }
}

fn main() {
    let args = parse();
    let mut cfg = WorldConfig { seed: args.seed, ..Default::default() };
    if let Some(n) = args.trees {
        cfg.trees = n;
    }
    if let Some(n) = args.understory {
        cfg.understory = n;
    }
    let t0 = std::time::Instant::now();
    let (models, mut forest) = foreplay_flora::build_world(cfg);
    let (t, u, _) = forest.counts();
    eprintln!("[flora] world seed {}: {} trees, {} understory plants, grown in {:.1?}", args.seed, t, u, t0.elapsed());
    {
        let mut per = [0usize; foreplay_flora::species::ALL.len()];
        for p in &forest.plants {
            per[p.species as usize] += 1;
        }
        let list: Vec<String> = foreplay_flora::species::ALL.iter().zip(per).map(|(s, n)| format!("{} {}", s.name, n)).collect();
        eprintln!("[flora] species: {}", list.join(", "));
    }
    if args.years > 0.0 {
        let mut left = args.years;
        while left > 0.0 {
            let step = left.min(1.0);
            // enough real time that trees dying this year finish falling
            forest.step(step, 10.0);
            left -= step;
        }
        forest.step(0.0, 10.0);
        let s = forest.stats;
        eprintln!("[flora] after {} years: {} died, {} rotted away, {} sprouted", args.years, s.died, s.rotted, s.sprouted);
    }
    let mut env = Env::default();
    if let Some(s) = args.season {
        env.season = s;
    }
    if let Some(h) = args.hour {
        env.hour = h;
    }
    if let Some(r) = args.rain {
        env.rain = r;
        env.wetness = (r * 1.5).min(1.0);
    }
    if args.snow {
        env.snow_weather = true;
        env.snow_pack = 0.9;
    }
    env.time = 12.0;
    if let Some(h) = args.haze {
        env.haze = h;
    }
    if let Some(w) = args.wind {
        env.wind = w;
    }
    let mut quality = Quality::default();
    if let Some(m) = args.msaa {
        quality.msaa = m;
    }
    match args.capture {
        Some(dir) => {
            let (device, queue) = FloraRenderer::headless().expect("gpu");
            let t0 = std::time::Instant::now();
            let mut r = FloraRenderer::new(device, queue, &models, &forest, wgpu::TextureFormat::Rgba8Unorm, quality);
            eprintln!("[flora] renderer ready in {:.1?}", t0.elapsed());
            std::fs::create_dir_all(&dir).expect("capture dir");
            let names: Vec<String> = if args.views.is_empty() { views::NAMES.iter().map(|s| s.to_string()).collect() } else { args.views.clone() };
            let mut bench_views = Vec::with_capacity(names.len());
            for name in names {
                let Some(s) = views::spot(&forest, &name) else {
                    eprintln!("[flora] no spot for {name}");
                    continue;
                };
                let above = s.pos.y - forest.terrain.height(s.pos.x, s.pos.z);
                let view = View { pos: s.pos, forward: s.forward(), fov_y: 55f32.to_radians(), width: args.width, height: args.height, above_ground: above };
                let tag = if args.tag.is_empty() { String::new() } else { format!("_{}", args.tag) };
                let mut env = env.clone();
                let mut first_gt = None;
                let mut last_gt = None;
                let mut last_wall_ms = 0.0_f32;
                for f in 0..args.frames {
                    let t0 = std::time::Instant::now();
                    let img = r.render_image(&view, &env.light(), Show::default());
                    let number = if args.frames > 1 { format!("_{f:04}") } else { String::new() };
                    let file = dir.join(format!("{name}{tag}{number}.png"));
                    img.save(&file).expect("save");
                    let elapsed = t0.elapsed();
                    last_wall_ms = elapsed.as_secs_f32() * 1000.0;
                    if let Some(gt) = r.last_gpu_timings {
                        if f == 0 {
                            first_gt = Some(gt);
                        }
                        last_gt = Some(gt);
                        eprintln!(
                            "[flora] {} ({:.1?}) | gpu={:.2}ms [cull={:.2} sh0={:.2} sh1={:.2} main={:.2} shafts={:.2} post={:.2}]",
                            file.display(),
                            elapsed,
                            gt.total_ms,
                            gt.cull_ms,
                            gt.shadow0_ms,
                            gt.shadow1_ms,
                            gt.main_ms,
                            gt.shafts_ms,
                            gt.post_ms,
                        );
                    } else {
                        eprintln!("[flora] {} ({:.1?})", file.display(), elapsed);
                    }
                    env.step(1.0 / 15.0);
                }
                if args.frames > 1 {
                    if let (Some(f0), Some(fl)) = (first_gt, last_gt) {
                        eprintln!(
                            "[flora] {name} ({} frames) | f0={:.2}ms [sh0={:.2} sh1={:.2}] -> f{}={:.2}ms [cull={:.2} sh0={:.2} sh1={:.2} main={:.2} shafts={:.2} post={:.2}]",
                            args.frames,
                            f0.total_ms,
                            f0.shadow0_ms,
                            f0.shadow1_ms,
                            args.frames - 1,
                            fl.total_ms,
                            fl.cull_ms,
                            fl.shadow0_ms,
                            fl.shadow1_ms,
                            fl.main_ms,
                            fl.shafts_ms,
                            fl.post_ms,
                        );
                    }
                }
                bench_views.push(BenchView {
                    view: name,
                    tag: args.tag.clone(),
                    frames: args.frames,
                    wall_ms: last_wall_ms,
                    gt: last_gt.unwrap_or_default(),
                });
            }
            if let Some(ref bench_path) = args.bench_json {
                if let Some(parent) = bench_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                }
                let json = format_bench_json(
                    args.seed,
                    t,
                    u,
                    args.width,
                    args.height,
                    quality.msaa,
                    r.stats.archetypes,
                    r.stats.leaves_total,
                    r.impostor_kept_ratio,
                    &bench_views,
                );
                if let Err(e) = std::fs::write(bench_path, json) {
                    eprintln!("[flora] failed to write {}: {e}", bench_path.display());
                } else {
                    eprintln!("[flora] wrote benchmark JSON {}", bench_path.display());
                }
            }
            if let Some(ref base_path) = args.baseline {
                match std::fs::read_to_string(base_path) {
                    Ok(text) => {
                        let base_views = parse_baseline(&text);
                        eprintln!("[flora] baseline comparison ({}):", base_path.display());
                        eprintln!(
                            "[flora]   {:<12} {:>10} {:>10} {:>8} {:>10} {:>10} {:>10} {:>10}",
                            "view", "base_tot", "curr_tot", "speedup", "base_main", "curr_main", "base_sh0", "curr_sh0"
                        );
                        let mut matched = 0usize;
                        for curr in &bench_views {
                            if let Some(base) = base_views.iter().find(|b| b.view == curr.view) {
                                let speedup = if curr.gt.total_ms > 0.0 {
                                    base.total_ms / curr.gt.total_ms
                                } else {
                                    0.0
                                };
                                eprintln!(
                                    "[flora]   {:<12} {:>8.2}ms {:>8.2}ms {:>7.2}x {:>8.2}ms {:>8.2}ms {:>8.2}ms {:>8.2}ms",
                                    curr.view,
                                    base.total_ms,
                                    curr.gt.total_ms,
                                    speedup,
                                    base.main_ms,
                                    curr.gt.main_ms,
                                    base.shadow0_ms,
                                    curr.gt.shadow0_ms,
                                );
                                matched += 1;
                            }
                        }
                        if matched == 0 {
                            eprintln!("[flora]   (no matching views found)");
                        }
                    }
                    Err(e) => {
                        eprintln!("[flora] failed to read baseline {}: {e}", base_path.display());
                    }
                }
            }
        }
        None => {
            let viewer = foreplay_flora::viewer::Viewer::new(models, forest, env, quality);
            if let Err(e) = viewer.run() {
                eprintln!("[flora] {e}");
                std::process::exit(1);
            }
        }
    }
}
