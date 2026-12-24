// SPDX-License-Identifier: MPL-2.0
//! Films of blood, ink and paint in water, and how long they take to work out.
//!
//! `ombre --scene blood|paint|ink|fat|sea [--seconds S] [--fps N] [--every S] [--from S] [--cells N]
//! [--size WxH] [--shrink N] [--slabs N] [--play] [--room PARCELS] [--out DIR]` writes numbered pictures.
//! `ombre --scene blood --bench 120` draws without writing and prints the time of each part;
//! with `--from S` it starts counting after S seconds.

use foreplay_ombre::picture::Care;
use foreplay_ombre::show::{Scene, Stage};
use std::path::PathBuf;
use std::time::Instant;

struct Options {
    scene: String,
    seconds: f32,
    from: f32,
    fps: f32,
    cells: u32,
    size: (u32, u32),
    care: Care,
    out: PathBuf,
    bench: Option<u32>,
    room: Option<u32>,
}

fn options() -> Options {
    let mut o = Options { scene: "blood".into(), seconds: 4.0, from: 0.0, fps: 24.0, cells: 144, size: (1280, 720), care: Care::FILM, out: PathBuf::from("ombre"), bench: None, room: None };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--play" {
            o.care = Care::PLAY;
            continue;
        }
        let v = args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        let whole = || v.parse::<u32>().expect("whole number");
        let number = || v.parse::<f32>().expect("number");
        match a.as_str() {
            "--scene" => o.scene = v,
            "--seconds" => o.seconds = number(),
            "--from" => o.from = number(),
            "--fps" => o.fps = number(),
            "--every" => o.fps = 1.0 / number(),
            "--cells" => o.cells = whole(),
            "--slabs" => o.care.slabs = whole(),
            "--shrink" => o.care.shrink = whole(),
            "--out" => o.out = PathBuf::from(v),
            "--bench" => o.bench = Some(whole()),
            "--room" => o.room = Some(whole()),
            "--size" => {
                let (w, h) = v.split_once('x').expect("WxH");
                o.size = (w.parse().expect("width"), h.parse().expect("height"));
            }
            _ => panic!("unknown option {a}"),
        }
    }
    o
}

fn main() {
    let o = options();
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).expect("a graphics card");
    let info = adapter.get_info();
    println!("{} ({:?}, {:?})", info.name, info.device_type, info.backend);
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    let mut s = Scene::new(&dev, &queue, &o.scene, o.cells, o.room);
    let tank = s.cloud.tank();
    println!("{} cells of {:.3} mm", tank.cells, tank.cell * 1e3);
    let mut stage = Stage::new(&dev, &queue, &s, o.care, o.size, wgpu::TextureFormat::Rgba8Unorm);
    let out = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("picture"),
        size: wgpu::Extent3d { width: o.size.0, height: o.size.1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = out.create_view(&Default::default());
    std::fs::create_dir_all(&o.out).expect("folder");
    let wait = || {
        dev.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    };
    if let Some(many) = o.bench {
        let mut spent = [0.0f64; 2];
        let warm = 30.max((o.from * 60.0) as u32);
        for i in 0..many + warm {
            let t = Instant::now();
            s.step(&dev, &queue, 1.0 / 60.0);
            wait();
            let a = t.elapsed();
            let t = Instant::now();
            stage.draw(&dev, &queue, &s, &view);
            wait();
            if i >= warm {
                for (sum, v) in spent.iter_mut().zip([a.as_secs_f64(), t.elapsed().as_secs_f64()]) {
                    *sum += v * 1000.0 / f64::from(many);
                }
            }
        }
        // asking and waiting takes time of its own, twice a frame; a game does neither
        let t = Instant::now();
        for i in 0..many {
            s.step(&dev, &queue, 1.0 / 60.0);
            stage.draw(&dev, &queue, &s, &view);
            if i % 3 == 2 {
                wait();
            }
        }
        wait();
        println!("ms a frame without waiting in between: {:.2}", t.elapsed().as_secs_f64() * 1000.0 / f64::from(many));
        println!("ms a frame: water {:.2}, picture {:.2}; {} parcels", spent[0], spent[1], s.cloud.seen().parcels);
        return;
    }
    // no step longer than a sixtieth
    let steps = (60.0 / o.fps).ceil().max(1.0) as u32;
    let dt = 1.0 / (o.fps * steps as f32);
    let mut picture = 0;
    for _ in 0..(o.seconds * o.fps).round() as u32 {
        let t = Instant::now();
        for _ in 0..steps {
            s.step(&dev, &queue, dt);
            wait();
        }
        let water = t.elapsed();
        if s.cloud.time() < o.from {
            continue;
        }
        let t = Instant::now();
        stage.draw(&dev, &queue, &s, &view);
        wait();
        let path = o.out.join(format!("{picture:04}.png"));
        save(&dev, &queue, &out, &path);
        println!("{} at {:.2} s: water {water:.1?}, picture {:.1?}, {} parcels, {:.3} m/s", path.display(), s.cloud.time(), t.elapsed(), s.cloud.seen().parcels, s.cloud.seen().fastest);
        picture += 1;
    }
}

fn save(dev: &wgpu::Device, queue: &wgpu::Queue, from: &wgpu::Texture, path: &std::path::Path) {
    let (w, h) = (from.width(), from.height());
    let row = (w * 4).next_multiple_of(256);
    let to = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(row * h), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = dev.create_command_encoder(&Default::default());
    let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) };
    enc.copy_texture_to_buffer(from.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &to, layout }, from.size());
    queue.submit([enc.finish()]);
    to.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    dev.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    let data = to.slice(..).get_mapped_range().expect("mapped");
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        let line = &data[(y * row) as usize..][..(w * 4) as usize];
        rgb.extend(line.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]));
    }
    image::RgbImage::from_raw(w, h, rgb).expect("size").save(path).expect("save");
}
