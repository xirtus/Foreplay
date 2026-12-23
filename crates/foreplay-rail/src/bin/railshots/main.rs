// SPDX-License-Identifier: MPL-2.0
//! Pictures of trains and track.
//!
//! `railshots SKY.hdr OUT VIEW[,VIEW...] [--size 1600x900] [--spp 64] [--exposure 1] [--raw]`
//!
//! With the feature `country`: `map`, `viaduct` and `run`, all with `--head METRES` along the line;
//! `--frames N` films the train passing.

#![allow(missing_debug_implementations)]

#[cfg(feature = "country")]
mod land;
mod trace;
mod views;

use bevy_math::Vec3;
use std::io::Write;
use trace::{Film, Sky};

pub struct Args(Vec<String>);

impl Args {
    pub fn get(&self, k: &str) -> Option<&str> {
        self.0.iter().position(|a| a == k).and_then(|i| self.0.get(i + 1)).map(String::as_str)
    }
    pub fn num(&self, k: &str, d: f32) -> f32 {
        self.get(k).and_then(|s| s.parse().ok()).unwrap_or(d)
    }
    pub fn has(&self, k: &str) -> bool {
        self.0.iter().any(|a| a == k)
    }
}

/// A sky from an equirectangular picture, its brightness evened out to a clear day.
pub fn sky(path: &str, turn: f32, gain: f32) -> Sky {
    let im = image::open(path).expect("the sky picture").into_rgb32f();
    let (w, h) = (im.width() as usize, im.height() as usize);
    let px: Vec<Vec3> = im.pixels().map(|p| Vec3::from(p.0) * gain).collect();
    Sky::new(w, h, px, turn)
}

/// Film-like tone curve and sRGB.
fn develop(px: &[Vec3], exposure: f32) -> Vec<u8> {
    px.iter().flat_map(|&c| {
        let x = c * exposure * 0.8;
        let y = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
        y.clamp(Vec3::ZERO, Vec3::ONE).to_array().map(|v| {
            let s = if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
            (s * 255.0 + 0.5) as u8
        })
    }).collect()
}

/// Colour, own colour and normals one after the other, for a denoiser.
fn raw(film: &Film, path: &str) {
    let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{path}.raw")).expect("a file to write to"));
    for plane in [&film.light, &film.albedo, &film.normal] {
        for p in plane {
            for c in p.to_array() {
                f.write_all(&c.to_le_bytes()).expect("room on the disk");
            }
        }
    }
}

fn main() {
    let args = Args(std::env::args().skip(1).collect());
    let [sky_path, out, names] = [0, 1, 2].map(|i| args.0.get(i).cloned().expect("SKY.hdr OUT VIEW"));
    let size: Vec<usize> = args.get("--size").unwrap_or("960x540").split('x').map(|s| s.parse().expect("WxH")).collect();
    let spp = args.num("--spp", 32.0) as u32;
    let exposure = args.num("--exposure", 1.0);
    for name in names.split(',') {
        let t = std::time::Instant::now();
        let film: Film = views::shoot(name, &sky_path, &out, &args, size[0], size[1], spp);
        let path = format!("{out}/{name}");
        if args.has("--raw") {
            raw(&film, &path);
        }
        image::save_buffer(format!("{path}.png"), &develop(&film.light, exposure), film.w as u32, film.h as u32, image::ColorType::Rgb8).expect("the picture");
        println!("{name}: {:.1} s", t.elapsed().as_secs_f32());
    }
}
