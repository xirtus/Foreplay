//! Fernbank Island — SupraSurfer showcase.
//!
//!   suprasurfer_island --capture DIR [--views substr,substr] [--width 1920 --height 1080 --ss 1.5]
//!   suprasurfer_island --play [--spawn plaza|surf_beach|harbor|lookout|falls|lake]
//!                      [--width 1600 --height 900] [--scale 1.0] [--budget-ms 16.7 | --fixed-res]
//!   suprasurfer_island --play-script FILE.json --capture DIR [--spawn NAME]
//!                      [--width 960 --height 540] [--scale 1.0] [--bench FRAMES]
use foreplay_showcase::play::app::{bench, run_script, run_window, PlayScript, WindowConfig};
use foreplay_showcase::play::game::IslandGame;
use foreplay_showcase::{render::Renderer, scene::Scene, views};
use std::path::PathBuf;
use std::sync::Arc;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut dir: Option<PathBuf> = None;
    let mut filter: Vec<String> = Vec::new();
    let (mut w, mut h, mut ss) = (None::<u32>, None::<u32>, 1.5f32);
    let mut play = false;
    let mut script: Option<PathBuf> = None;
    let mut spawn = "plaza".to_string();
    let mut scale = 1.0f32;
    let mut budget: Option<f32> = Some(1000.0 / 60.0);
    let mut bench_frames = 0u32;
    let mut i = 1;
    let val = |i: usize| -> String { args.get(i + 1).cloned().unwrap_or_else(|| panic!("{} needs a value", args[i])) };
    while i < args.len() {
        match args[i].as_str() {
            "--capture" => { dir = Some(PathBuf::from(val(i))); i += 1; }
            "--views" => { filter = val(i).split(',').map(|x| x.to_string()).collect(); i += 1; }
            "--width" => { w = Some(val(i).parse().expect("--width")); i += 1; }
            "--height" => { h = Some(val(i).parse().expect("--height")); i += 1; }
            "--ss" => { ss = val(i).parse().expect("--ss"); i += 1; }
            "--play" => play = true,
            "--play-script" => { script = Some(PathBuf::from(val(i))); i += 1; }
            "--spawn" => { spawn = val(i); i += 1; }
            "--scale" => { scale = val(i).parse().expect("--scale"); i += 1; }
            "--budget-ms" => { budget = Some(val(i).parse().expect("--budget-ms")); i += 1; }
            "--fixed-res" => budget = None,
            "--bench" => { bench_frames = val(i).parse().expect("--bench"); i += 1; }
            // read by play::weather::WeatherSystem::from_args
            "--time" | "--time-scale" | "--weather" => i += 1,
            "--weather-cycle" => {}
            // read by render::visbuf::requested (visibility-buffer static geometry)
            "--visbuf" | "--no-visbuf" => {}
            other => eprintln!("[main] ignoring argument {other}"),
        }
        i += 1;
    }

    if let Some(path) = script {
        let script = PlayScript::load(&path).unwrap_or_else(|e| panic!("{e}"));
        let dir = dir.unwrap_or_else(|| PathBuf::from("captures/play"));
        let mut scene = Scene::build();
        foreplay_showcase::play::flora::extract(&mut scene);
        let scene = Arc::new(scene);
        let mut r = Renderer::new(&scene).expect("renderer");
        let mut game = IslandGame::new(scene.clone(), &spawn);
        let t = std::time::Instant::now();
        let shots = run_script(&mut r, &mut game, &script, &dir, w.unwrap_or(960), h.unwrap_or(540), scale).unwrap_or_else(|e| panic!("{e}"));
        let n = shots.len().max(1) as f32;
        eprintln!("[main] {} shots in {:?}, mean frame {:.0} ms", shots.len(), t.elapsed(), shots.iter().map(|s| s.frame_ms).sum::<f32>() / n);
        if bench_frames > 0 {
            let t_end = script.ticks() as f32 / 120.0;
            let ms = bench(&mut r, &mut game, t_end, bench_frames, w.unwrap_or(960), h.unwrap_or(540), scale);
            let med = |mut v: Vec<f32>| {
                v.sort_by(f32::total_cmp);
                v[v.len() / 2]
            };
            eprintln!(
                "[main] live bench {} frames @ {}x{} scale {scale}: first {:.0} ms, median {:.0} ms (CPU encode median {:.1} ms)",
                ms.len(), w.unwrap_or(960), h.unwrap_or(540), ms[0].0, med(ms.iter().map(|m| m.0).collect()), med(ms.iter().map(|m| m.1).collect())
            );
        }
        return;
    }

    if play {
        let mut scene = Scene::build();
        foreplay_showcase::play::flora::extract(&mut scene);
        let scene = Arc::new(scene);
        let game = IslandGame::new(scene.clone(), &spawn);
        let cfg = WindowConfig { width: w.unwrap_or(1600), height: h.unwrap_or(900), render_scale: scale, budget_ms: budget, ..Default::default() };
        if let Err(e) = run_window(scene, game, cfg) {
            eprintln!("[main] play: {e}");
            std::process::exit(1);
        }
        return;
    }

    let (w, h) = (w.unwrap_or(1920), h.unwrap_or(1080));
    let dir = dir.unwrap_or_else(|| PathBuf::from("captures"));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let scene = Scene::build();
    let t = std::time::Instant::now();
    let mut r = Renderer::new(&scene).expect("renderer");
    eprintln!("[main] renderer ready {:?}", t.elapsed());
    for view in views::all(&scene.layout) {
        if !filter.is_empty() && !filter.iter().any(|f| view.name.contains(f.as_str())) {
            continue;
        }
        let t = std::time::Instant::now();
        let img = r.render(&view, w, h, ss);
        let path = dir.join(format!("{}.png", view.name));
        img.save(&path).expect("save");
        eprintln!("[main] {} in {:?}", path.display(), t.elapsed());
    }
}
