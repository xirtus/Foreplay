//! Pictures of the forest floor: `soilpatch --shots DIR`.
//! Scenes: the floor dry, close on moss and leaves, a dug pit with its heap, footprints in the
//! moss, and the same floor after rain.
use foreplay_soil::render::{Renderer, Shot};
use foreplay_soil::{Horizon, Soil};
use std::path::{Path, PathBuf};

fn save(dir: &Path, name: &str, shot: &Shot, rgba: Vec<u8>) {
    let img = image::RgbaImage::from_raw(shot.width, shot.height, rgba).expect("picture size");
    let rgb = image::DynamicImage::ImageRgba8(img).to_rgb8();
    let path = dir.join(format!("{name}.png"));
    rgb.save(&path).expect("write picture");
    println!("wrote {}", path.display());
}

fn main() {
    let mut dir = PathBuf::from("soil-shots");
    let mut size = (1920u32, 1080u32);
    let mut samples = 2u32;
    let mut only: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--shots" => dir = PathBuf::from(args.next().expect("--shots DIR")),
            "--size" => {
                let s = args.next().expect("--size WxH");
                let (w, h) = s.split_once('x').expect("WxH");
                size = (w.parse().expect("width"), h.parse().expect("height"));
            }
            "--samples" => samples = args.next().expect("--samples N").parse().expect("N"),
            "--only" => only = args.next(),
            _ => {
                eprintln!("soilpatch [--shots DIR] [--size WxH] [--samples N] [--only NAME]");
                std::process::exit(2);
            }
        }
    }
    std::fs::create_dir_all(&dir).expect("make shots dir");
    let r = Renderer::new().expect("graphics");
    let want = |name: &str| only.as_deref().is_none_or(|o| name.starts_with(o));
    let base = Shot {
        width: size.0,
        height: size.1,
        samples,
        ..Default::default()
    };

    // 6 m of forest floor at 1 cm, with a path across it
    let mut soil = Soil::forest(600, 0.01, 11, true);
    let t0 = std::time::Instant::now();
    let wide = Shot {
        eye: [0.3, 1.05, 1.75],
        target: [0.0, 0.0, -0.1],
        fov: 42.0,
        ..base
    };
    if want("1-floor") {
        save(
            &dir,
            "1-floor-dry",
            &wide,
            r.draw(&soil, &Shot { wet: 0.0, ..wide }),
        );
        println!("  {:.1} s", t0.elapsed().as_secs_f32());
    }
    // close on the moss and leaves
    let (mx, mz) = moss_spot(&soil);
    let close = Shot {
        eye: [mx + 0.22, soil.height(mx, mz) + 0.30, mz + 0.30],
        target: [mx, soil.height(mx, mz), mz],
        fov: 38.0,
        ..base
    };
    if want("2-close") {
        save(
            &dir,
            "2-close-moss-litter",
            &close,
            r.draw(&soil, &Shot { wet: 0.0, ..close }),
        );
    }
    // a trench: 45 cm deep, its far wall a soil profile; the spoil heaped behind the near side
    let (px, pz) = (0.55, -0.55);
    let rim = soil.height(px, pz);
    let mut spoil = foreplay_soil::Spoil::default();
    for s in 0..15 {
        let x = px - 0.35 + s as f32 * 0.05;
        spoil.add(&soil.dig(x, pz, 0.13, 0.45));
    }
    // thrown out along the near side, a spadeful at a time, as a digger does
    let mut part = spoil;
    for q in 0..foreplay_soil::LAYERS {
        part.kg[q] /= 9.0;
    }
    for s in 0..9 {
        let x = px - 0.48 + s as f32 * 0.12;
        soil.spill(x, pz + 0.70 + 0.04 * ((s * 7) % 3) as f32, 0.13, &part);
    }
    let pit = Shot {
        eye: [px + 0.05, rim + 0.80, pz - 0.50],
        target: [px, rim - 0.30, pz + 0.13],
        fov: 42.0,
        sun: [0.10, 0.80, -0.60],
        sun_strength: 1.8,
        exposure: 1.2,
        canopy: 0.35,
        ..base
    };
    if want("3-pit") {
        save(
            &dir,
            "3-trench-profile",
            &pit,
            r.draw(&soil, &Shot { wet: 0.0, ..pit }),
        );
    }
    let heap = Shot {
        eye: [px - 1.25, rim + 0.95, pz + 1.55],
        target: [px + 0.05, rim - 0.05, pz + 0.3],
        fov: 45.0,
        ..base
    };
    if want("3-heap") {
        save(
            &dir,
            "3-trench-and-heap",
            &heap,
            r.draw(&soil, &Shot { wet: 0.0, ..heap }),
        );
    }
    // footprints across the moss
    let (fx, fz) = (mx - 0.1, mz);
    for s in 0..4 {
        let x = fx - 0.36 + s as f32 * 0.33;
        let z = fz + if s % 2 == 0 { 0.09 } else { -0.09 };
        soil.apply_contact(&foreplay_ground::GroundContact::foot([x, z], 0.0, [0.135, 0.052], 85.0));
    }
    let prints = Shot {
        eye: [fx + 0.1, soil.height(fx, fz) + 0.75, fz + 0.85],
        target: [fx, soil.height(fx, fz), fz],
        fov: 40.0,
        ..base
    };
    if want("4-prints") {
        save(
            &dir,
            "4-footprints-moss",
            &prints,
            r.draw(&soil, &Shot { wet: 0.0, ..prints }),
        );
    }
    // 35 minutes of 25 mm/h rain, then the same views wet
    for _ in 0..(35 * 60 / 5) {
        soil.step(5.0, 25.0);
    }
    let overcast = Shot {
        sun_strength: 0.9,
        sky_colour: [0.55, 0.60, 0.64],
        canopy: 0.0,
        ..base
    };
    if want("5-wet") {
        save(
            &dir,
            "5-floor-after-rain",
            &wide,
            r.draw(
                &soil,
                &Shot {
                    eye: wide.eye,
                    target: wide.target,
                    fov: wide.fov,
                    ..overcast
                },
            ),
        );
        save(
            &dir,
            "5-trench-after-rain",
            &heap,
            r.draw(
                &soil,
                &Shot {
                    eye: heap.eye,
                    target: heap.target,
                    fov: heap.fov,
                    ..overcast
                },
            ),
        );
        save(
            &dir,
            "5-close-after-rain",
            &close,
            r.draw(
                &soil,
                &Shot {
                    eye: close.eye,
                    target: close.target,
                    fov: close.fov,
                    ..overcast
                },
            ),
        );
        save(
            &dir,
            "5-footprints-after-rain",
            &prints,
            r.draw(
                &soil,
                &Shot {
                    eye: prints.eye,
                    target: prints.target,
                    fov: prints.fov,
                    ..overcast
                },
            ),
        );
    }
    let m = soil.mass();
    println!(
        "books: moss {:.1} kg, litter {:.1}, humus {:.1}, topsoil {:.0}, subsoil {:.0}; water {:.1} l; deepest puddle {:.1} mm",
        m[0],
        m[1],
        m[2],
        m[3],
        m[4],
        soil.water() * 1000.0,
        soil.deepest_film() * 1000.0
    );
}

/// The middle of the thickest moss near the centre.
fn moss_spot(s: &Soil) -> (f32, f32) {
    let mut best = (0.0f32, 0.0f32, 0.0f32);
    for j in (s.n / 4)..(3 * s.n / 4) {
        for i in (s.n / 4)..(3 * s.n / 4) {
            let k = s.idx(i, j);
            if s.surface_horizon(k) != Horizon::Moss {
                continue;
            }
            let (x, z) = s.centre(i, j);
            let score = s.t[k][0] - 0.02 * (x * x + z * z).sqrt();
            if score > best.2 {
                best = (x, z, score);
            }
        }
    }
    (best.0, best.1)
}
