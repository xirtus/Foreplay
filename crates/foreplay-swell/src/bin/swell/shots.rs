// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pictures without a window.
use super::Failure;
use bevy_math::Vec3;
use foreplay_swell::look::{Eye, Look, Moment};
use crate::camera::{Camera, View};
use crate::game::Game;
use crate::hud::{Hud, Say, Words};
use crate::score::Score;
use foreplay_swell::ride::{Pilot, STEP};
use foreplay_swell::surfer::Surfer;
use foreplay_swell::wave::Wave;
use std::time::Instant;

/// Named cameras: where from the curl (along, up, to the beach), where to, field of view.
const VIEWS: [(&str, [f32; 3], [f32; 3], f32); 15] = [
    ("r-near", [4.2, 0.9, 2.6], [0.0, 0.9, 0.0], 45.0),
    ("r-wall", [3.5, 1.2, 5.5], [3.6, 1.1, -1.0], 60.0),
    ("r-rocks", [215.0, 5.0, 95.0], [300.0, 11.0, 185.0], 52.0),
    ("r-front", [7.5, 0.7, 2.2], [0.0, 1.0, 0.0], 40.0),
    ("r-side", [1.5, 1.3, 6.0], [0.0, 0.9, 0.0], 50.0),
    ("r-behind", [-6.0, 1.3, 4.2], [5.0, 1.0, -0.6], 62.0),
    ("birds", [16.0, 1.8, 14.0], [10.0, 3.6, -2.0], 46.0),
    ("sky", [2.0, 1.5, 20.0], [26.0, 7.0, 14.0], 62.0),
    ("bay", [-14.0, 3.4, -1.5], [30.0, 2.0, 3.0], 60.0),
    ("channel", [24.0, 1.7, 13.0], [-3.0, 2.3, -1.0], 38.0),
    ("tube", [-8.6, 0.75, 1.35], [12.0, 1.9, 0.5], 78.0),
    ("mouth", [9.0, 1.1, 4.4], [-9.0, 1.7, 1.4], 60.0),
    ("lip", [5.0, 1.0, 8.5], [-6.0, 2.4, 0.5], 58.0),
    ("chase", [-9.0, 3.2, 11.0], [6.0, 1.6, -0.5], 62.0),
    ("back", [-4.0, 6.5, -22.0], [2.0, 1.0, 8.0], 55.0),
];

pub fn device() -> Result<(wgpu::Device, wgpu::Queue), Failure> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
    println!("{}", adapter.get_info().name);
    Ok(pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY, required_limits: adapter.limits(), ..Default::default() }))?)
}

/// The picture maker with the bay in it, and the sun behind the wave.
pub fn look(device: wgpu::Device, queue: wgpu::Queue, out: wgpu::TextureFormat) -> Look {
    let mut look = Look::new(device, queue, out, Wave::default(), Vec3::new(0.50, 0.36, -0.86));
    if let Some((c, i)) = foreplay_swell::coast::coast() {
        look.set_coast(&c, &i);
    }
    look
}

pub fn run(dir: &str, view: Option<&str>, size: Option<&str>, time: Option<&str>, play: Option<&str>, strip: Option<&str>, fall: Option<&str>, every: Option<&str>, paddle: bool) -> Result<(), Failure> {
    std::fs::create_dir_all(dir)?;
    let (device, queue) = device()?;
    let (w, h) = size.and_then(|s| s.split_once('x')).and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).unwrap_or((960u32, 540u32));
    let t0 = Instant::now();
    let mut look = look(device, queue, wgpu::TextureFormat::Rgba8Unorm);
    println!("made ready in {:.1} s", t0.elapsed().as_secs_f32());
    let t0 = Instant::now();
    let mut surfer = Surfer::new("Luca", 9000).ok_or("no surfer")?;
    println!("the surfer took {:.1} s", t0.elapsed().as_secs_f32());
    let play: f32 = play.and_then(|p| p.parse().ok()).unwrap_or(0.0);
    let end: f32 = time.and_then(|t| t.parse().ok()).unwrap_or(20.0);
    let mut game = Game::new(look.wave.clone(), 10.0, Pilot { play: play.min(1.0), fly: play > 1.0 }, paddle);
    game.dress(&mut look, &surfer);
    // the game's own cameras follow the whole ride; `follow+hud` writes the points over it
    let mut cams: Vec<(&str, Camera)> = view.unwrap_or("").split(',').filter_map(|n| Some((n, Camera::new(View::named(n.trim_end_matches("+hud"))?)))).collect();
    let mut score = Score::default();
    let places = std::sync::Arc::clone(&surfer.places);
    let mut frame = 0;
    let every = every.and_then(|s| s.parse::<f32>().ok()).map_or(24, |s| ((s / STEP / 4.0).round() as i32).max(1) * 4);
    let strip: Option<f32> = strip.and_then(|s| s.parse().ok());
    let mut eyes = Vec::new();
    let fall: f32 = fall.and_then(|f| f.parse().ok()).unwrap_or(f32::MAX);
    while game.time < end {
        if game.time < fall && game.time + STEP >= fall {
            game.ride.fall(&mut |_| {});
        }
        game.step(None, &mut surfer);
        for e in game.events.drain(..) {
            println!("{:.2} {e:?}", game.time);
            score.hear(e, game.time);
        }
        frame += 1;
        if frame % 2 == 0 && game.time > end - 6.0 - strip.unwrap_or(0.0) {
            eyes = cams.iter_mut().map(|(n, c)| (*n, c.look(&game, &mut surfer, 2.0 * STEP))).collect();
        }
        if frame % 4 == 0 && game.time > end - 0.8 - strip.unwrap_or(0.0) {
            let (mut corners, index) = surfer.draw(4.0 * STEP);
            // the last seconds before the end as a row of pictures, five a second or one `every` so often
            if strip.is_some_and(|s| game.time > end - s) && frame % every == 0 {
                game.carries(&mut corners);
                look.set_rider(&corners, index, &places);
                let near = VIEWS.iter().filter(|v| v.0.starts_with("r-") && view.is_some_and(|n| n.split(',').any(|n| n == v.0)));
                let near: Vec<_> = near.map(|(n, at, to, fov)| (*n, Eye { at: game.ride.at + Vec3::from(*at), to: game.ride.at + Vec3::from(*to), up: Vec3::Y, fov: *fov, wet: 0.0, under: false })).collect();
                for (name, eye) in eyes.iter().chain(&near) {
                    let px = still(&mut look, (w, h), &game.moment(*eye, &mut surfer), None)?;
                    image::RgbaImage::from_raw(w, h, px).ok_or("the picture came back incomplete")?.save(format!("{dir}/{name}-{:06.2}.png", game.time))?;
                }
            }
        }
    }
    let (mut corners, index) = surfer.draw(1.0 / 120.0);
    game.carries(&mut corners);
    look.set_rider(&corners, index, &places);
    let r = &game.ride;
    println!("{:?} {:.1} m from the curl, tube {:.1} s, {} points", r.state, r.ahead(&game.wave, game.time), r.tube, score.points);
    let on = Vec3::X * look.wave.peel * game.time;
    for (name, at, to, fov) in VIEWS.iter().filter(|v| view.is_none_or(|n| n.split(',').any(|n| n == v.0))) {
        let from = if name.starts_with("r-") { r.at } else { on };
        eyes.push((*name, Eye { at: from + Vec3::from(*at), to: from + Vec3::from(*to), up: Vec3::Y, fov: *fov, wet: 0.0, under: false }));
    }
    // the surfer's face from the front, and one eye
    for (name, near, fov) in [("face", 0.62, 26.0), ("eye", 0.30, 12.0)] {
        if view.is_some_and(|v| v.split(',').any(|n| n == name)) {
            let (_, way) = surfer.eyes();
            let side = way.cross(Vec3::Y).normalize_or(Vec3::Z);
            let [l, r] = surfer.eyeballs().map(|p| p + game.gone());
            let to = if name == "eye" { if l.dot(side) > r.dot(side) { l } else { r } } else { (l + r) * 0.5 };
            eyes.push((name, Eye { at: to + (way + side * 0.35).normalize() * near, to, up: Vec3::Y, fov, wet: 0.0, under: false }));
        }
    }
    // a bird from near by: `bird-0` a flying pelican, `sits-1` a gull on the water
    for name in view.unwrap_or("").split(',') {
        let Some((how, kind)) = name.split_once('-').and_then(|(h, k)| Some((h, k.parse().ok()?))) else { continue };
        if let Some((at, _)) = game.flock.of(kind).filter(|b| b.1 == (how == "bird")).nth(1) {
            eyes.push((name, Eye { at: at + Vec3::new(2.2, 0.35, 2.4), to: at, up: Vec3::Y, fov: 38.0, wet: 0.0, under: false }));
        }
    }
    let words = Say::Surf(Words { score: &score, now: game.time, tube: r.tube, strength: game.body.strength(), breath: game.body.breath(), tired: game.body.tired(), speed: (r.vel - r.spot.flow).length(), help: true, watching: true });
    for (name, eye) in eyes {
        let t0 = Instant::now();
        let px = still(&mut look, (2 * w, 2 * h), &game.moment(eye, &mut surfer), name.ends_with("+hud").then_some(&words))?;
        let big = image::RgbaImage::from_raw(2 * w, 2 * h, px).ok_or("the picture came back incomplete")?;
        image::imageops::thumbnail(&big, w, h).save(format!("{dir}/{name}.png"))?;
        println!("{name}: {:.2} s", t0.elapsed().as_secs_f32());
    }
    Ok(())
}

pub fn still(look: &mut Look, size: (u32, u32), m: &Moment<'_>, words: Option<&Say<'_>>) -> Result<Vec<u8>, Failure> {
    shot(look, size, |look, view, size| {
        look.draw(view, size, m);
        if let Some(words) = words {
            Hud::new(&look.device, wgpu::TextureFormat::Rgba8Unorm).draw(&look.device, &look.queue, view, size, words);
        }
    })
}

/// What `draw` draws, as pixels.
pub fn shot(look: &mut Look, (w, h): (u32, u32), draw: impl FnOnce(&mut Look, &wgpu::TextureView, (u32, u32))) -> Result<Vec<u8>, Failure> {
    let tex = look.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("still"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    draw(look, &view, (w, h));
    let bpr = (w * 4).next_multiple_of(256);
    let back = look.device.create_buffer(&wgpu::BufferDescriptor { label: Some("back"), size: u64::from(bpr * h), usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut enc = look.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(tex.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &back, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) } }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
    look.queue.submit([enc.finish()]);
    back.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    look.device.poll(wgpu::PollType::wait_indefinitely())?;
    let data = back.slice(..).get_mapped_range()?;
    Ok(data.chunks(bpr as usize).flat_map(|r| r[..w as usize * 4].iter().copied()).collect())
}
