// SPDX-License-Identifier: MPL-2.0
//! Flora forest viewer.
//!
//! `flora_forest` opens a window (fly with WASD + mouse or a gamepad).
//! `flora_forest --capture DIR [--views floor,vista,...]` renders stills
//! headless. Options: `--seed N --trees N --understory N --width W --height H
//! --season PHASE --hour H --rain R --snow --years N --msaa N
//! --haze AMOUNT --wind STRENGTH --frames N` (with several frames each view is filmed, 15 a second).

use foreplay_flora::env::Env;
use foreplay_flora::render::{FloraRenderer, Quality, Show, View};
use foreplay_flora::views;
use foreplay_flora::world::WorldConfig;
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
                for f in 0..args.frames {
                    let t0 = std::time::Instant::now();
                    let img = r.render_image(&view, &env.light(), Show::default());
                    let number = if args.frames > 1 { format!("_{f:04}") } else { String::new() };
                    let file = dir.join(format!("{name}{tag}{number}.png"));
                    img.save(&file).expect("save");
                    if let Some(gt) = r.last_gpu_timings {
                        if f == 0 {
                            first_gt = Some(gt);
                        }
                        last_gt = Some(gt);
                        eprintln!(
                            "[flora] {} ({:.1?}) | gpu={:.2}ms [cull={:.2} sh0={:.2} sh1={:.2} main={:.2} shafts={:.2} post={:.2}]",
                            file.display(),
                            t0.elapsed(),
                            gt.total_ms,
                            gt.cull_ms,
                            gt.shadow0_ms,
                            gt.shadow1_ms,
                            gt.main_ms,
                            gt.shafts_ms,
                            gt.post_ms,
                        );
                    } else {
                        eprintln!("[flora] {} ({:.1?})", file.display(), t0.elapsed());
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
