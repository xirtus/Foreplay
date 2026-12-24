// SPDX-License-Identifier: MPL-2.0
//! Pictures of the sea plants in water, on sand and RockForge rock.
//!
//! `cargo run --release -p foreplay-seaflora --example sea_gallery -- OUT_DIR [--size 1600x1000]
//! [--time 3] [--frames 1] VIEW...`. Views: a plant's name, `meadow`, `raft`, `reef`, `levels`.
//! A plant's own view also takes its dials: `--set length=70 --set softness=0 --colour 0.1,0.02,0.06
//! --material "Thin film"`.
mod gpu;
mod scene;

use foreplay_seaflora::{Dial, MATERIALS, SeaPlant, Style};
use scene::Scene;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let out = std::path::PathBuf::from(args.next().ok_or("give a folder for the pictures")?);
    std::fs::create_dir_all(&out)?;
    let (mut size, mut time, mut frames, mut views) = ([1600_u32, 1000], 3.0_f32, 1, Vec::new());
    let (mut dials, mut colour, mut material) = (Vec::new(), None, None);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--size" => {
                let v = value()?;
                let (w, h) = v.split_once('x').ok_or("--size 1600x1000")?;
                size = [w.parse()?, h.parse()?];
            }
            "--set" => {
                let v = value()?;
                let (key, to) = v.split_once('=').ok_or("--set length=70")?;
                let dial = Dial::from_key(key).ok_or(format!("no dial called {key}"))?;
                dials.push((dial, to.parse::<f32>()?));
            }
            "--colour" => {
                let v = value()?;
                let c: Vec<f32> = v.split(',').map(str::parse).collect::<Result<_, _>>()?;
                colour = Some(<[f32; 3]>::try_from(c).map_err(|_| "--colour 0.1,0.2,0.3")?);
            }
            "--material" => {
                let v = value()?;
                let found = MATERIALS.iter().find(|(_, name)| *name == v);
                material = Some(found.ok_or(format!("no material called {v}"))?.0);
            }
            "--time" => time = value()?.parse()?,
            "--frames" => frames = value()?.parse()?,
            _ => views.push(a),
        }
    }
    let gpu = gpu::Gpu::new()?;
    for view in &views {
        let plant = SeaPlant::ALL.into_iter().find(|p| p.slug() == view);
        let scene = if let Some(plant) = plant {
            let mut style = Style::new(plant);
            for &(dial, to) in &dials {
                style
                    .set(dial, to)
                    .ok_or(format!("{view} has no {}", dial.key()))?;
            }
            (style.colour, style.material) = (colour, material);
            Scene::portrait(&style)
        } else {
            Scene::named(view).ok_or(format!("no view called {view}"))?
        };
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
