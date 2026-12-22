// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A hole dug in the forest floor, spadeful by spadeful. The soil flies as Iguazu particles and
//! is ground again where it lands, to the gram:
//! `soilthrow --shots DIR [--size WxH] [--samples N] [--sky N] [--at S,S,...] [--seconds S]`.
//! `--at` takes the seconds at which to draw a picture.
use foreplay_soil::pieces::PieceRenderer;
use foreplay_soil::render::Shot;
use foreplay_soil::throw::{Crumb, Throw, Toss, ground};
use foreplay_soil::{ALL, Horizon, Piece, Shapes, Soil, Spoil, Window, scatter};
use std::path::PathBuf;
use std::time::Instant;

const DT: f32 = 1.0 / 120.0;
/// A spadeful every this many steps.
const RHYTHM: u32 = 66;
const SPADEFULS: u32 = 8;

fn main() {
    let mut dir = PathBuf::from("soil-shots");
    let (mut size, mut samples, mut sky) = ((1280u32, 720u32), 2u32, 48u32);
    let (mut at, mut seconds) = (vec![0.0, 1.32, 5.9], 6.0f32);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--shots" => dir = PathBuf::from(val()),
            "--size" => {
                let s = val();
                let (w, h) = s.split_once('x').expect("WxH");
                size = (w.parse().expect("width"), h.parse().expect("height"));
            }
            "--samples" => samples = val().parse().expect("N"),
            "--sky" => sky = val().parse().expect("N"),
            "--at" => at = val().split(',').map(|s| s.parse().expect("seconds")).collect(),
            "--seconds" => seconds = val().parse().expect("seconds"),
            _ => {
                eprintln!("soilthrow [--shots DIR] [--size WxH] [--samples N] [--sky N] [--at S,S,...] [--seconds S]");
                std::process::exit(2);
            }
        }
    }
    std::fs::create_dir_all(&dir).expect("make shots dir");
    let (dev, queue) = device();
    let pictures = PieceRenderer::new().expect("graphics");
    let shapes = Shapes::grow(5);

    let mut soil = Soil::forest(400, 0.01, 11, false);
    let hole = (-0.42f32, 0.10f32);
    let rim = soil.height(hole.0, hole.1);
    let before = soil.mass();
    let mut throw = Throw::new(&dev, &queue, &soil, 1 << 16).expect("particles");
    let shot = Shot {
        width: size.0,
        height: size.1,
        samples,
        eye: [0.16, rim + 0.46, 1.32],
        target: [0.04, rim + 0.16, 0.05],
        fov: 44.0,
        sun: [-0.45, 0.62, -0.50],
        sun_strength: 5.2,
        sun_colour: [1.0, 0.92, 0.80],
        sky_colour: [0.80, 0.88, 0.94],
        exposure: 1.15,
        canopy: 0.55,
        ..Default::default()
    };

    let steps = (seconds / DT).round() as u32;
    let mut landed = 0;
    let mut settling = Vec::new();
    for step in 0..=steps {
        if step % RHYTHM == 0 && step / RHYTHM < SPADEFULS {
            let n = step / RHYTHM;
            let (x, z) = (hole.0 + 0.06 * ((n % 3) as f32 - 1.0), hole.1 + 0.05 * ((n / 3) as f32 - 1.0));
            let spoil = soil.dig(x, z, 0.115, 0.075);
            throw.particles.set_height_field(&dev, &queue, &ground(&soil)).expect("ground");
            let toss = Toss { from: [x + 0.06, rim + 0.10, z], velocity: [1.75, 2.35, 0.10 * (n % 3) as f32 - 0.1], spread: 0.08, crumbs: 5000 };
            throw.fling(&queue, &mut soil, &spoil, toss);
            println!("{:.2} s: {:.2} kg off the spade", step as f32 * DT, spoil.total());
        }
        for (k, _) in at.iter().enumerate().filter(|(_, t)| (*t / DT).round() as u32 == step) {
            let t = Instant::now();
            let crumbs = throw.crumbs(&dev, &queue);
            let mut floor = scatter(&soil, &shapes, Window { x: 0.05, z: 0.05, half: 1.15 }, 7);
            floor.pieces.extend(crumbs.iter().map(|c| clod(&shapes, c)));
            let px = pictures.draw(&pictures.load(&floor, &shapes), &shot, sky);
            let img = image::RgbaImage::from_raw(size.0, size.1, px).expect("size");
            let path = dir.join(format!("throw-{k:03}.png"));
            image::DynamicImage::ImageRgba8(img).to_rgb8().save(&path).expect("write picture");
            println!("wrote {} with {} crumbs in the air in {:.1} s", path.display(), crumbs.len(), t.elapsed().as_secs_f32());
        }
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        throw.step(&queue, &mut enc, DT);
        if step % 2 == 1 {
            throw.collect(&dev, &mut enc);
        }
        queue.submit([enc.finish()]);
        if step % 2 == 1 {
            let t = Instant::now();
            landed += throw.settle(&dev, &queue, &mut soil).expect("settle");
            settling.push(t.elapsed().as_secs_f32() * 1000.0);
        }
    }
    settling.sort_by(f32::total_cmp);
    println!("turning crumbs into ground: {:.2} ms a frame on the CPU at the median, {:.2} ms at worst", settling[settling.len() / 2], settling[settling.len() - 1]);
    books(&before, &soil, &throw.in_flight(), &throw.outside(), landed);
}

/// Prints where every kilogram is.
fn books(before: &[f64], soil: &Soil, air: &Spoil, outside: &Spoil, landed: usize) {
    let now = soil.mass();
    println!("{landed} crumbs landed; {:.3} kg in the air, {:.3} kg beyond the patch", air.total(), outside.total());
    for h in ALL {
        let q = h.index();
        let sum = now[q] + f64::from(air.kg[q]) + f64::from(outside.kg[q]);
        println!("{h:?}: {:.4} kg before, {sum:.4} kg now ({:+.2} g)", before[q], (sum - before[q]) * 1000.0);
    }
}

/// A flying crumb as a tumbling clod.
fn clod(shapes: &Shapes, c: &Crumb) -> Piece {
    let n = c.slot.wrapping_mul(2_654_435_761);
    let range = &shapes.clods;
    let proto = range.start + (n >> 8) % (range.end - range.start);
    let s = c.radius / shapes.all[proto as usize].reach;
    // spin about an axis of its own
    let (az, up) = ((n & 1023) as f32 * 0.006_136, ((n >> 10) & 255) as f32 / 127.5 - 1.0);
    let flat = (1.0 - up * up).max(0.0).sqrt();
    let k = [flat * az.cos(), up, flat * az.sin()];
    let (sn, cs) = (((n >> 18) & 63) as f32 * 0.1 + c.age * (6.0 + ((n >> 24) & 15) as f32)).sin_cos();
    let cross = [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]];
    let mut m = [[0.0f32; 4]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let id = if i == j { cs } else { 0.0 };
            m[i][j] = s * (id + sn * cross[i][j] + (1.0 - cs) * k[i] * k[j]);
        }
        m[i][3] = c.at[i];
    }
    let layer = (c.horizon as u8).max(Horizon::Humus as u8);
    Piece { m, proto, seed: n, a: f32::from(layer), sat: 0.45 }
}

fn device() -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("graphics adapter");
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device")
}
