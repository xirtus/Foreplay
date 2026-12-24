// SPDX-License-Identifier: MPL-2.0
//! A sea of dunes, a camp of black tents and a dust storm.
//!
//! `cargo run --release -p foreplay-sand --features app --example dune_sea -- [--view NAME|all] [--size WxH] [--samples S] [--out DIR]`

mod camp;
mod film;
mod land;
mod shift;
mod walk;

use bevy_math::Vec3;
use camp::Res;
use foreplay_sand::dunes::render::{Desert, Eye, Mood, NEEDS, Sky, StormSpec};
use foreplay_sand::dunes::ripples::Ripples;
use foreplay_sand::dunes::{Blow, Dunes};
use foreplay_people::Motion;
use foreplay_terrain::landform::PathKind;
use land::Land;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// The fine square round the camp: cells, side of one, and the sand it starts with.
const FINE: (usize, f32) = (512, 0.1875);
const LEVEL: f32 = 0.22;

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

fn gpu() -> Res<Gpu> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
    println!("drawing on {}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: adapter.limits(), required_features: NEEDS, ..Default::default() }))?;
    Ok(Gpu { device, queue })
}

pub struct Args {
    size: (u32, u32),
    samples: u32,
    out: std::path::PathBuf,
    view: String,
    /// Which part of the film to draw instead: grow, crest, storm, after or shift.
    film: Option<String>,
    /// Pictures a second, and only every so many of them.
    rate: f32,
    every: usize,
}

fn args() -> Res<Args> {
    let mut a = Args { size: (1280, 720), samples: 1, out: "out".into(), view: "all".into(), film: None, rate: 24.0, every: 1 };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let v = it.next().ok_or("every option needs a value")?;
        match k.as_str() {
            "--size" => {
                let (w, h) = v.split_once('x').ok_or("--size WxH")?;
                a.size = (w.parse()?, h.parse()?);
            }
            "--samples" => a.samples = v.parse()?,
            "--out" => a.out = v.into(),
            "--view" => a.view = v,
            "--rate" => a.rate = v.parse()?,
            "--every" => a.every = v.parse()?,
            "--film" => a.film = Some(v),
            _ => return Err(format!("unknown option {k}").into()),
        }
    }
    std::fs::create_dir_all(&a.out)?;
    Ok(a)
}

pub fn picture(g: &Gpu, d: &mut Desert, size: (u32, u32), eye: &Eye, mood: &Mood) -> Res<image::RgbaImage> {
    let (w, h) = size;
    let tex = g.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("picture"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let bpr = (w * 4).next_multiple_of(256);
    let back = g.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(bpr * h), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = g.device.create_command_encoder(&Default::default());
    d.draw(&g.device, &g.queue, &mut enc, &tex.create_view(&Default::default()), size, eye, mood);
    enc.copy_texture_to_buffer(tex.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &back, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) } }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
    g.queue.submit([enc.finish()]);
    back.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    g.device.poll(wgpu::PollType::wait_indefinitely())?;
    let data = back.slice(..).get_mapped_range()?;
    let px = data.chunks_exact(bpr as usize).flat_map(|r| &r[..w as usize * 4]).copied().collect();
    image::RgbaImage::from_raw(w, h, px).ok_or_else(|| "picture size".into())
}

fn main() -> Res<()> {
    let a = args()?;
    let g = gpu()?;
    let land = Land::grow()?;
    let ripples = Ripples::grow(512, 3.2, 0.115, 0.0085, 4);
    if a.view.split(',').any(|v| v == "edge") {
        walk::walk(&g, &a, &land, &ripples)?;
        if a.view == "edge" {
            return Ok(());
        }
    }
    if a.film.as_deref() == Some("shift") {
        return shift::film(&g, &a, &land, &ripples);
    }
    let ground = |x: f32, z: f32| land.height(x, z);
    let mut things = camp::camp(&ground)?;
    camp::people(&mut things, &ground, &[
        camp::Traveller { name: "Kwame", at: [6.8, 2.2], yaw: 0.95, cloak: [0.022, 0.050, 0.26], scarf: [0.66, 0.62, 0.54], motion: Motion::Idle, wind: 3.0 },
        camp::Traveller { name: "Nova", at: [7.7, 3.3], yaw: -2.6, cloak: [0.36, 0.022, 0.060], scarf: [0.78, 0.36, 0.05], motion: Motion::Idle, wind: 3.0 },
    ])?;
    // the caravan keeps to the path: it does not count as an obstacle for the drifting sand
    let tents = things.clone();
    let path = land.passing(24.0);
    if path.is_empty() {
        println!("no path passes the camp");
    } else {
        camp::caravan(&mut things, &ground, &path, 5)?;
    }
    println!("path past the camp: {} points; camp: {} triangles", path.len(), things.indices.len() / 3);
    let mut desert = Desert::new(&g.device, &g.queue, FORMAT, a.samples, land.dunes.side(), FINE.0, &ripples, &things, Vec3::new(2.0, ground(0.0, 0.0), 0.0), 46.0);
    let block = camp::block(&tents, &ground, FINE.0, FINE.1);
    let mut fine = Dunes::new(FINE.0, FINE.1);
    fine.rock = block;
    for (s, r) in fine.sand.iter_mut().zip(&fine.rock) {
        *s = if *r > 0.2 { 0.0 } else { LEVEL };
    }
    let corner = [-(FINE.0 as f32) * FINE.1 * 0.5; 2];

    let wants = |v: &str| a.view == "all" || a.view.split(',').any(|q| q == v);
    let over = |x: f32, z: f32, up: f32| Vec3::new(x, ground(x, z) + up, z);
    let evening = Sky { up: 0.19, around: 2.55, dust: 1.3 };
    let wind = Blow { toward: 0.0, speed: 0.5 };
    let shoot = |d: &mut Desert, name: &str, eye: Eye, mood: Mood| -> Res<()> {
        let t = std::time::Instant::now();
        picture(&g, d, a.size, &eye, &mood)?.save(a.out.join(format!("{name}.png")))?;
        println!("{name}: {:.1} s", t.elapsed().as_secs_f32());
        Ok(())
    };
    for _ in 0..10 {
        fine.blow(wind, fine.longest_step(wind));
    }
    desert.set_drift(&g.queue, &camp::outside(&fine, LEVEL), corner, LEVEL);
    // the shade of the dunes follows from the sun, so the two go together
    let light = |d: &mut Desert, sky: &Sky| {
        d.set_sky(&g.queue, sky);
        d.set_dunes(&g.queue, &land.dunes, land.corner, wind);
    };
    if let Some(part) = &a.film {
        return film::film(&g, &a, part, &land, desert, fine, corner);
    }
    let calm = Mood { exposure: 0.95, blowing: 0.2, ..Default::default() };
    light(&mut desert, &evening);
    let c = land.brink(140.0, -200.0, 110.0);
    if wants("sea") {
        shoot(&mut desert, "sea", Eye { at: c + Vec3::new(75.0, 30.0, -150.0), to: c + Vec3::new(-10.0, -10.0, 40.0), fov: 46.0 }, Mood { blowing: 0.0, ..calm })?;
    }
    if wants("map") {
        let mid = land.corner.map(|v| v + 512.0);
        shoot(&mut desert, "map", Eye { at: Vec3::new(mid[0] - 10.0, 900.0, mid[1]), to: Vec3::new(mid[0], 0.0, mid[1]), fov: 60.0 }, Mood { haze: 0.0, ..calm })?;
    }
    if wants("erg") {
        // the great dune over the sea of small ones, the camp and the caravan between
        let t = land.top;
        light(&mut desert, &Sky { up: 0.30, around: t.z.atan2(t.x) - 1.45, dust: 1.2 });
        let away = -Vec3::new(t.x, 0.0, t.z).normalize();
        let stand = land.brink(away.x * 120.0, away.z * 120.0, 35.0);
        shoot(&mut desert, "erg", Eye { at: stand + away * 75.0 + Vec3::Y * 42.0, to: Vec3::new(t.x, t.y * 0.30 + stand.y * 0.70 - 12.0, t.z), fov: 38.0 }, Mood { blowing: 0.05, haze: 0.00030, exposure: 1.1, ..calm })?;
        light(&mut desert, &evening);
    }
    if wants("top") {
        let t = land.top;
        shoot(&mut desert, "top", Eye { at: over(t.x - 60.0, t.z + 90.0, 14.0), to: t - Vec3::Y * 25.0, fov: 40.0 }, calm)?;
    }
    if wants("caravan") && path.len() > 4 {
        light(&mut desert, &film::DAY);
        let m = path[path.len() * 3 / 5];
        let f = path[path.len() - 1];
        let ahead = Vec3::new(f[0] - m[0], 0.0, f[1] - m[1]).normalize();
        // from in front and from the sunny side
        let mut side = Vec3::Y.cross(ahead);
        if side.x * film::DAY.around.cos() + side.z * film::DAY.around.sin() < 0.0 {
            side = -side;
        }
        let e = Vec3::new(f[0], 0.0, f[1]) + ahead * 4.0 + side * 9.0;
        shoot(&mut desert, "caravan", Eye { at: over(e.x, e.z, 1.7), to: over(m[0], m[1], 1.3), fov: 46.0 }, calm)?;
        let e = Vec3::new(m[0], 0.0, m[1]) + side * 7.0;
        shoot(&mut desert, "camel", Eye { at: over(e.x, e.z, 1.6), to: over(m[0], m[1], 1.3), fov: 40.0 }, calm)?;
        light(&mut desert, &evening);
    }
    if wants("jump") {
        for (k, w) in land.ways.iter().filter(|w| w.jumps.get(w.jumps.len() / 2).is_some_and(|&j| land.lit(w.points[j][0], w.points[j][1], &evening))).take(3).enumerate() {
            let j = w.jumps[w.jumps.len() / 2];
            let p = |i: i64| w.points[(j as i64 + i).clamp(0, w.points.len() as i64 - 1) as usize];
            let (a, b) = (p(-11), p(6));
            shoot(&mut desert, &format!("jump{k}"), Eye { at: over(a[0] + 1.6, a[1] + 1.6, 2.2), to: over(b[0], b[1], 0.3), fov: 56.0 }, calm)?;
        }
    }
    if wants("path") {
        if let Some(w) = land.ways.iter().filter(|w| w.kind == PathKind::Animal).max_by_key(|w| w.points.len()) {
            let m = w.points.len() / 3;
            let (a, b) = (w.points[m], w.points[(m + 30).min(w.points.len() - 1)]);
            shoot(&mut desert, "path", Eye { at: over(a[0], a[1], 4.5), to: over(b[0], b[1], 0.0), fov: 56.0 }, calm)?;
        }
    }
    if wants("crest") {
        shoot(&mut desert, "crest", Eye { at: c + Vec3::new(-0.8, 1.7, 0.0), to: land.along(c, 50.0), fov: 54.0 }, Mood { blowing: 1.0, ..calm })?;
    }
    if wants("ripples") {
        shoot(&mut desert, "ripples", Eye { at: over(c.x - 26.0, c.z, 0.55), to: over(c.x - 28.6, c.z + 2.2, 0.0), fov: 50.0 }, Mood { blowing: 0.2, ..calm })?;
    }
    light(&mut desert, &Sky { up: 0.27, around: -0.85, dust: 1.3 });
    if wants("camp") {
        shoot(&mut desert, "camp", Eye { at: over(30.0, 17.0, 1.7), to: over(-4.0, -1.0, 1.6), fov: 46.0 }, calm)?;
    }
    if wants("people") {
        shoot(&mut desert, "people", Eye { at: over(10.6, 1.2, 1.55), to: over(7.2, 2.8, 1.05), fov: 42.0 }, calm)?;
    }
    if wants("near") {
        shoot(&mut desert, "near", Eye { at: over(12.0, 4.5, 1.6), to: over(2.0, 0.5, 1.2), fov: 50.0 }, calm)?;
    }
    if wants("wall") || wants("inside") {
        desert.set_storm(&g.device, Some(StormSpec { floor: land.lowest - 2.0, ..Default::default() }));
        for (name, at) in [("wall", 24.0f32), ("inside", 62.0)] {
            if !wants(name) {
                continue;
            }
            while desert.storm_seconds() < at {
                desert.blow_storm(&g.device, &g.queue, 2.0);
                g.device.poll(wgpu::PollType::wait_indefinitely())?;
            }
            let (eye, exposure) = if name == "wall" {
                (Eye { at: over(40.0, 24.0, 2.0), to: over(-20.0, -4.0, 17.0), fov: 62.0 }, 0.8)
            } else {
                (Eye { at: over(18.0, 9.0, 1.7), to: over(0.0, 0.0, 1.6), fov: 50.0 }, 2.0)
            };
            shoot(&mut desert, name, eye, Mood { blowing: 1.3, flap: 1.2, dusty: 0.4, time: at, sand_gone: at * 9.0, exposure, ..calm })?;
        }
        desert.set_storm(&g.device, None);
    }
    if wants("after") {
        let gale = Blow { toward: 0.0, speed: 0.7 };
        let t = std::time::Instant::now();
        for _ in 0..200 {
            fine.blow(gale, fine.longest_step(gale));
        }
        fine.slide(300);
        println!("{:.1} h of gale in {:.1} s", fine.seconds() / 3600.0, t.elapsed().as_secs_f32());
        desert.set_drift(&g.queue, &camp::outside(&fine, LEVEL), corner, LEVEL);
        light(&mut desert, &Sky { up: 0.16, around: -0.95, dust: 2.4 });
        let mood = Mood { dusty: 0.85, blowing: 0.25, exposure: 0.95, ..calm };
        shoot(&mut desert, "after", Eye { at: over(20.0, 13.0, 2.2), to: over(-4.0, -3.0, 0.8), fov: 48.0 }, mood)?;
        shoot(&mut desert, "after2", Eye { at: over(-26.0, 20.0, 5.0), to: over(-2.0, -2.0, 0.5), fov: 48.0 }, mood)?;
    }
    Ok(())
}
