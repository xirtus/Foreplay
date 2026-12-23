// SPDX-License-Identifier: MPL-2.0
//! Walk the street, go down, ride the train, get off somewhere else.

mod window;

use foreplay_metro::bake::{Care, dusk};
use foreplay_metro::draw::{Eye, Frame, Mover, Renderer, open};
use foreplay_metro::level::Which;
use foreplay_metro::pack::{Pack, ready};
use foreplay_metro::play::{Game, TICK};
use foreplay_metro::sound::{Scene, Sound};
use foreplay_metro::tour::Tour;
use bevy_math::Vec3;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let care = if args.iter().any(|a| a == "--quick") { Care::QUICK } else { Care::FULL };
    // --grand: the old station on its loop, instead of the city
    let which = if args.iter().any(|a| a == "--grand") { Which::Loop } else { Which::City };
    let t = Instant::now();
    let pack = ready(which, care, |what, share| println!("{:6.1} s  {what} {:.0} %", t.elapsed().as_secs_f32(), share * 100.0));
    println!("{:6.1} s  level ready, {} MB: {} pieces, {} shapes, {} groups, corners {} MB, triangles {} MB, floors {} MB", t.elapsed().as_secs_f32(), pack.bytes() >> 20, pack.pieces.len(), pack.shapes.len(), pack.groups.len(), pack.corners.len() >> 16, pack.index.len() >> 18, (pack.columns.len() + pack.spans.len()) >> 17);
    let size = value("--size").and_then(|s| { let (a, b) = s.split_once('x')?; Some((a.parse().ok()?, b.parse().ok()?)) }).unwrap_or((960, 540));
    if args.iter().any(|a| a == "--check") {
        return check(&pack, which);
    }
    if let Some(dir) = value("--film") {
        let number = |k: &str, or: f32| value(k).and_then(|v| v.parse().ok()).unwrap_or(or);
        return film(&pack, which, &dir, size, number("--from", 0.0), number("--to", 1e9), number("--rate", 30.0));
    }
    if value("--shots").is_none() {
        return window::play(&pack, which);
    }
    let dir = value("--shots").unwrap_or_else(|| "/tmp/shots".into());
    std::fs::create_dir_all(&dir)?;
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let (adapter, device, queue) = open(None, &instance)?;
    println!("{:6.1} s  {}", t.elapsed().as_secs_f32(), adapter.get_info().name);
    let mut r = Renderer::new(&device, &queue, &pack, wgpu::TextureFormat::Rgba8Unorm);
    let sheet = Renderer::sheet(&device, size);
    let view = sheet.create_view(&Default::default());
    let shots: [(&str, [f32; 3], [f32; 3], bool, bool); 6] = [
        ("street", [-30.0, 6.4, 3.0], [10.0, 7.5, -6.0], true, false),
        ("corner", [38.0, 6.6, 8.0], [60.0, 8.0, -20.0], true, false),
        ("shop", [6.0, 6.5, -6.0], [8.0, 6.3, -12.0], true, false),
        ("station", [-30.0, 2.7, 5.0], [10.0, 2.0, 1.0], false, true),
        ("wall", [2.0, 2.7, 4.4], [5.0, 2.6, 8.0], false, true),
        ("tunnel", [70.0, 2.0, 2.0], [110.0, 1.5, 2.0], false, true),
    ];
    let one = |k: &str| value(k).and_then(|v| <[f32; 3]>::try_from(v.split(',').filter_map(|q| q.parse().ok()).collect::<Vec<f32>>()).ok());
    // a place of one's own: --at X,Y,Z --to X,Y,Z
    let own = one("--at").zip(one("--to")).map(|(a, b)| ("own", a, b, true, true));
    for (name, at, to, street, under) in own.map_or(shots.to_vec(), |o| vec![o]) {
        if value("--only").is_some_and(|o| !o.split(',').any(|q| q == name)) {
            continue;
        }
        let at = Vec3::from(at);
        let f = Frame { eye: Eye { at, ahead: Vec3::from(to) - at, up: Vec3::Y, fov: 62.0 }, day: dusk(), street, under, movers: &[(Mover::default(), 0)], seconds: 0.0, glow: Default::default(), adapt: 1.0 };
        // the first frame finds the exposure
        r.draw(&f, &view, size);
        let _ = r.tally(0);
        let u = Instant::now();
        let n = r.draw(&f, &view, size);
        let tally = r.tally(n);
        println!("{name}: {:.2} s, {tally:?}", u.elapsed().as_secs_f32());
        image::save_buffer(format!("{dir}/{name}.png"), &r.fetch(&sheet), size.0, size.1, image::ExtendedColorType::Rgb8)?;
    }
    Ok(())
}

/// Plays the level through without drawing it.
fn check(pack: &Pack, which: Which) -> Result<(), Box<dyn std::error::Error>> {
    let mut g = Game::new(pack, which);
    let mut tour = Tour::new(&g);
    let (mut now, t) = (String::new(), Instant::now());
    while !tour.done() {
        if tour.now() != now {
            now = tour.now();
            println!("{:6.1} s at {:.2}, {:?}: {now}", g.time, g.who.pos, g.spot);
        }
        tour.step(&mut g);
        if tour.since > 200.0 || g.who.pos.y < -20.0 {
            let run = &g.town.trains.trains[0].run;
            return Err(format!("stuck at {:.2} ({:?}, {:?}), train at {:.1}, speed {:.1}, next {}, wait {:?}", g.who.pos, g.spot, g.who.mode, run.s, run.speed, run.next, run.wait).into());
        }
    }
    println!("{:6.1} s at {:.2}, {:?}: up in the street; worked out in {:.1} s", g.time, g.who.pos, g.spot, t.elapsed().as_secs_f32());
    Ok(())
}

/// Films the walk from one street to the other between two moments, with its sound.
fn film(pack: &Pack, which: Which, dir: &str, size: (u32, u32), from: f32, to: f32, rate: f32) -> Result<(), Box<dyn std::error::Error>> {
    const HEARD: u32 = 48_000;
    std::fs::create_dir_all(dir)?;
    let (_, device, queue) = open(None, &wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle()))?;
    let mut r = Renderer::new(&device, &queue, pack, wgpu::TextureFormat::Rgba8Unorm);
    let sheet = Renderer::sheet(&device, size);
    let view = sheet.create_view(&Default::default());
    let mut g = Game::new(pack, which);
    let mut tour = Tour::new(&g);
    let mut sound = Sound::new(HEARD as f32);
    let (mut heard, mut n, mut step) = (Vec::new(), 0u32, 0.0f32);
    let mut part = vec![0.0; (HEARD as f32 * TICK) as usize * 2];
    while !tour.done() && g.time < to {
        tour.step(&mut g);
        step = step.max(g.footfall.unwrap_or(0.0));
        // the ears need a moment to settle before the film begins
        if g.time > from - 3.0 {
            let mut s = Scene::of(&g);
            s.step(std::mem::take(&mut step));
            sound.hear(s);
            sound.mix(&mut part);
        }
        if g.time < from {
            continue;
        }
        heard.extend(part.iter().map(|s| (s * 32767.0) as i16));
        if g.time - from >= n as f32 / rate {
            let eye = g.eye();
            let (street, under) = g.town.sights(eye.at);
            let movers = g.movers();
            let f = Frame { eye, day: dusk(), street, under, movers: &movers, seconds: g.time, glow: g.town.trains.glow(), adapt: if n == 0 { 1.0 } else { 1.0 - (-1.0 / rate / 0.6f32).exp() } };
            // the first picture finds the exposure
            (0..if n == 0 { 3 } else { 1 }).for_each(|_| { r.draw(&f, &view, size); });
            image::save_buffer(format!("{dir}/{n:05}.jpg"), &r.fetch(&sheet), size.0, size.1, image::ExtendedColorType::Rgb8)?;
            n += 1;
        }
    }
    let bytes = heard.len() as u32 * 2;
    let mut w = Vec::with_capacity(bytes as usize + 44);
    w.extend(b"RIFF");
    w.extend((bytes + 36).to_le_bytes());
    w.extend(b"WAVEfmt ");
    w.extend(16u32.to_le_bytes());
    w.extend([1u8, 0, 2, 0]);
    w.extend(HEARD.to_le_bytes());
    w.extend((HEARD * 4).to_le_bytes());
    w.extend([4u8, 0, 16, 0]);
    w.extend(b"data");
    w.extend(bytes.to_le_bytes());
    heard.iter().for_each(|s| w.extend(s.to_le_bytes()));
    std::fs::write(format!("{dir}/sound.wav"), w)?;
    println!("{n} pictures and their sound in {dir}, {:.1} s to {:.1} s", from, g.time);
    Ok(())
}
