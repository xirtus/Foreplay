// SPDX-License-Identifier: MPL-2.0
//! Grows a sand sea and writes a shaded map of it and a view across it, to judge shapes without a
//! graphics card.
//!
//! `cargo run --release -p foreplay-sand --example dunemap -- OUT [depth] [great] [turning] [finer] [seed]`
use foreplay_sand::dunes::{Dunes, Sea};
use std::io::Write;

fn slope(d: &Dunes, x: f32, z: f32) -> [f32; 2] {
    let c = d.cell();
    [(d.height(x + c, z) - d.height(x - c, z)) / (2.0 * c), (d.height(x, z + c) - d.height(x, z - c)) / (2.0 * c)]
}

fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let num = |i: usize, d: f32| a.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let usual = Sea::default();
    let sea = Sea { depth: num(1, usual.depth), great: [num(2, usual.great[0]), usual.great[1]], turning: num(3, usual.turning), seed: num(5, 5.0) as u32, ..usual };
    let t = std::time::Instant::now();
    let d = sea.grow(num(4, 1.0) as u32);
    let n = d.side();
    let hs: Vec<f32> = (0..n * n).map(|i| d.ground(i)).collect();
    let (lo, hi) = hs.iter().fold((f32::MAX, f32::MIN), |(a, b), &h| (a.min(h), b.max(h)));
    // flat: less than 2 degrees over ten metres
    let flat = (0..4096).filter(|k| {
        let (x, z) = ((k % 64) as f32 * 16.0, (k / 64) as f32 * 16.0);
        ((d.height(x + 5.0, z) - d.height(x - 5.0, z)).powi(2) + (d.height(x, z + 5.0) - d.height(x, z - 5.0)).powi(2)).sqrt() < 0.35
    });
    println!("{:.1} s, heights {lo:.1} to {hi:.1} m, flat {:.1} %, bare {:.1} %", t.elapsed().as_secs_f32(), flat.count() as f32 / 40.96, d.sand.iter().filter(|s| **s < 0.05).count() as f32 / (n * n) as f32 * 100.0);
    let out = a.first().map_or("dunes", |v| v);
    let light = |x: f32, z: f32| {
        let [a, b] = slope(&d, x, z);
        ((a * 0.8 + b * 0.35 + 0.42) / (1.0 + a * a + b * b).sqrt()).clamp(0.0, 1.0)
    };
    let mut f = std::fs::File::create(format!("{out}-map.pgm"))?;
    write!(f, "P5 1024 1024 255\n")?;
    let step = sea.size / 1024.0;
    f.write_all(&(0..1024 * 1024).map(|i| (light((i % 1024) as f32 * step, (i / 1024) as f32 * step) * 255.0) as u8).collect::<Vec<_>>())?;
    // from a crest looking at the great dune, marching over the ground
    let (w, h) = (1000usize, 700usize);
    let c = sea.great_at();
    let (ex, ez) = (c[0] - 330.0, c[1] + 330.0);
    let ey = (0..81).map(|k| d.height(ex + (k % 9) as f32 * 4.0, ez + (k / 9) as f32 * 4.0)).fold(0.0, f32::max) + 14.0;
    let mut px = vec![215u8; w * h];
    for x in 0..w {
        let a = -std::f32::consts::FRAC_PI_4 + (x as f32 / w as f32 - 0.5) * 0.9;
        let (mut top, mut r) = (h as i32, 4.0f32);
        while r < 900.0 && top > 0 {
            let (px_x, px_z) = (ex + a.cos() * r, ez + a.sin() * r);
            let y = (h as f32 * 0.36 - (d.height(px_x, px_z) - ey) / r * w as f32 / 0.93) as i32;
            for k in y.max(0)..top {
                px[k as usize * w + x] = (light(px_x, px_z) * (240.0 - r * 0.05) + r * 0.04) as u8;
            }
            top = top.min(y.max(0));
            r *= 1.0022;
        }
    }
    let mut f = std::fs::File::create(format!("{out}-view.pgm"))?;
    write!(f, "P5 {w} {h} 255\n")?;
    f.write_all(&px)
}
