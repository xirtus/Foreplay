// SPDX-License-Identifier: MPL-2.0
//! A station of the cross as a window against the sky: `station OUT.png NUMBER [--grey] [--per DOTS] [--bare] [--panel] [--near X Y HIGH] [--keep FILE]`: with `--keep` the lit scene is
//! kept, and painted again from the file the next time. `field PAGE` in place of the number is a panel of three medallions, `frame` and a number the frame alone.
use bevy_math::{vec2, vec3};
use foreplay_tableau::stage::{Dot, View};
use foreplay_tableau::stations::{PANEL, Scene, WINDOW, cartoon, clear_bars, field, light, scene, set};
use matsynth::material::to_srgb;

fn save(v: &View) -> Vec<u8> {
    let mut b: Vec<u8> = v.size.iter().flat_map(|n| (*n as u32).to_le_bytes()).collect();
    for d in &v.dots {
        for f in [d.light, d.open, d.tint.x, d.tint.y, d.tint.z, d.face.x, d.face.y, d.face.z, d.depth, f32::from(d.piece), f32::from(d.stuff), d.on.x, d.on.y] {
            b.extend(f.to_le_bytes());
        }
    }
    b
}

fn load(b: &[u8]) -> View {
    let n = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let dots = b[8..]
        .chunks_exact(52)
        .map(|c| {
            let f = |i: usize| f32::from_le_bytes([c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]]);
            Dot { light: f(0), open: f(1), tint: vec3(f(2), f(3), f(4)), face: vec3(f(5), f(6), f(7)), depth: f(8), piece: f(9) as u16, stuff: f(10) as u8, on: vec2(f(11), f(12)) }
        })
        .collect();
    View { size: [n(0) as usize, n(4) as usize], dots }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let plain = args[1] == "field";
    let empty = args[1] == "frame";
    let number: usize = args[if plain || empty { 2 } else { 1 }].parse().expect("a number from 0 to 16, or `field` or `frame` and a number");
    let grey = args.iter().any(|a| a == "--grey");
    let per: f32 = args.iter().position(|a| a == "--per").map_or(800.0, |i| args[i + 1].parse().expect("dots to the metre"));
    let window = if args.iter().any(|a| a == "--panel") { PANEL } else { WINDOW };
    let t = std::time::Instant::now();
    let kept = args.iter().position(|a| a == "--keep").map(|i| args[i + 1].clone());
    let mut v = match kept.as_ref().and_then(|k| std::fs::read(k).ok()) {
        Some(b) => load(&b),
        None if plain => field(&window, per * 2.0, number),
        None if empty => light(&Scene { things: Vec::new(), at: vec3(0.0, 1.0, 0.0), high: 2.0, lamp: vec3(0.0, 1.0, 1.0), glow: None }, &window, per * 2.0),
        None => {
            let mut s = scene(number);
            if let Some(i) = args.iter().position(|a| a == "--near") {
                let f = |k: usize| args[i + k].parse::<f32>().expect("metres of the scene");
                (s.at, s.high) = (vec3(f(1), f(2), 0.0), f(3));
            }
            println!("dressed {:.1?}", t.elapsed());
            let v = light(&s, &window, per * 2.0);
            if let Some(k) = kept {
                std::fs::write(k, save(&v)).expect("keep");
            }
            v
        }
    };
    if !plain && !args.iter().any(|a| a == "--bare") {
        set(&mut v, &window, number);
    }
    println!("framed {:.1?}", t.elapsed());
    let [wide, high] = v.size.map(|n| n / 2);
    println!("lit {:.1?}", t.elapsed());
    if grey {
        image::RgbImage::from_fn(wide as u32, high as u32, |x, y| {
            let d = v.dots[(2 * y as usize) * 2 * wide + 2 * x as usize];
            image::Rgb((d.tint * d.light).to_array().map(|c| (to_srgb(c.min(1.0)) * 255.0) as u8))
        })
        .save(&args[0])
        .expect("save");
        return;
    }
    let mut c = cartoon(&v, window.high);
    if window == WINDOW {
        c.bars = clear_bars(&v, window.high, &c.bars);
        println!("bars at {:.2?}", c.bars);
    }
    let p = c.leaded();
    println!("painted {:.1?}", t.elapsed());
    let [w, h] = p.size;
    image::RgbImage::from_fn(w as u32, h as u32, |x, y| image::Rgb(p.dots[(h - 1 - y as usize) * w + x as usize].albedo.map(|c| (to_srgb((c * 1.05).min(1.0)) * 255.0 + 0.5) as u8))).save(&args[0]).expect("save");
}
