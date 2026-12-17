//! Fernbank Island — SupraSurfer showcase.
//!
//!   suprasurfer_island --capture DIR [--views substr,substr] [--width 1920 --height 1080 --ss 1.5]
use foreplay_showcase::{render::Renderer, scene::Scene, views};
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut dir: Option<PathBuf> = None;
    let mut filter: Vec<String> = Vec::new();
    let (mut w, mut h, mut ss) = (1920u32, 1080u32, 1.5f32);
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--capture" => { dir = args.get(i + 1).map(PathBuf::from); i += 1; }
            "--views" => { filter = args.get(i + 1).map(|s| s.split(',').map(|x| x.to_string()).collect()).unwrap_or_default(); i += 1; }
            "--width" => { w = args[i + 1].parse().unwrap(); i += 1; }
            "--height" => { h = args[i + 1].parse().unwrap(); i += 1; }
            "--ss" => { ss = args[i + 1].parse().unwrap(); i += 1; }
            _ => {}
        }
        i += 1;
    }
    let dir = dir.unwrap_or_else(|| PathBuf::from("captures"));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let scene = Scene::build();
    let t = std::time::Instant::now();
    let r = Renderer::new(&scene).expect("renderer");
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
