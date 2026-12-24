// SPDX-License-Identifier: MPL-2.0
//! Pictures of the sea plants in water, on sand and RockForge rock.
//!
//! `cargo run --release -p foreplay-seaflora --example sea_gallery -- OUT_DIR [--size 1600x1000]
//! [--time 3] [--frames 1] VIEW...`. Views: a plant's name, `meadow`, `raft`, `reef`, `levels`.
mod gpu;
mod scene;

use scene::Scene;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let out = std::path::PathBuf::from(args.next().ok_or("give a folder for the pictures")?);
    std::fs::create_dir_all(&out)?;
    let (mut size, mut time, mut frames, mut views) = ([1600_u32, 1000], 3.0_f32, 1, Vec::new());
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--size" => {
                let v = value()?;
                let (w, h) = v.split_once('x').ok_or("--size 1600x1000")?;
                size = [w.parse()?, h.parse()?];
            }
            "--time" => time = value()?.parse()?,
            "--frames" => frames = value()?.parse()?,
            _ => views.push(a),
        }
    }
    let gpu = gpu::Gpu::new()?;
    for view in &views {
        let scene = Scene::named(view).ok_or(format!("no view called {view}"))?;
        println!(
            "{view}: {} triangles in {} plants",
            scene.triangles(),
            scene.plants()
        );
        let ready = gpu.load(&scene);
        for f in 0..frames {
            let name = if frames == 1 {
                format!("{view}.png")
            } else {
                format!("{view}-{f:04}.png")
            };
            gpu.picture(&scene, &ready, size, time + f as f32 / 24.0)?
                .save(out.join(name))?;
        }
    }
    Ok(())
}
