// SPDX-License-Identifier: MPL-2.0
//! Films of fire, smoke and dust, and how long they take to work out.
//!
//! `flame --scene petrol|fire|breath|collapse|eiffel [--seconds S] [--fps N] [--from S] [--cells N]
//! [--size WxH] [--shrink N] [--looks N] [--out DIR]` writes numbered pictures.
//! `--iron FILE` gives the mesh of the Eiffel Tower (made by `eiffel_bake` of `foreplay-polyamour`).
//! `--whirl 1` puts a whirlwind over the scene.
//! `flame --scene petrol --bench 120` draws without writing and prints the time of each part.

use foreplay_flame::show::{HDR, Scene, Stage};
use foreplay_veil::Veil;
use std::path::PathBuf;
use std::time::Instant;

struct Options {
    scene: String,
    seconds: f32,
    from: f32,
    fps: u32,
    cells: u32,
    size: (u32, u32),
    shrink: u32,
    looks: f32,
    out: PathBuf,
    bench: Option<u32>,
    whirl: bool,
    iron: Option<PathBuf>,
}

fn options() -> Options {
    let mut o = Options { scene: "petrol".into(), seconds: 4.0, from: 0.0, fps: 24, cells: 128, size: (1280, 720), shrink: 1, looks: 2.5, out: PathBuf::from("flame"), bench: None, whirl: false, iron: None };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let v = args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        let whole = || v.parse::<u32>().expect("whole number");
        match a.as_str() {
            "--scene" => o.scene = v,
            "--seconds" => o.seconds = v.parse().expect("seconds"),
            "--from" => o.from = v.parse().expect("seconds"),
            "--fps" => o.fps = whole(),
            "--cells" => o.cells = whole(),
            "--looks" => o.looks = v.parse().expect("looks a cell"),
            "--shrink" => o.shrink = whole(),
            "--iron" => o.iron = Some(v.into()),
            "--out" => o.out = PathBuf::from(v),
            "--bench" => o.bench = Some(whole()),
            "--whirl" => o.whirl = whole() > 0,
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
    let mut s = Scene::new(&dev, &queue, &o.scene, o.cells);
    s.look.steps = o.looks;
    s.whirl(o.whirl);
    let room = s.gas.room();
    println!("{} cells of {:.2} m", room.cells, room.cell);

    let mut veil = Veil::new(&dev, &queue, HDR);
    veil.shrink = o.shrink;
    let mut drawn = veil.drawn(&dev, room.cells);
    let mut stage = Stage::new(&dev, &veil, o.size, wgpu::TextureFormat::Rgba8Unorm);
    if let Some(p) = &o.iron {
        assert!(stage.iron(&dev, &queue, &veil, &std::fs::read(p).expect("the file of --iron")), "{} is not a baked mesh", p.display());
    }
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

    let steps = 60 / o.fps.min(60);
    let dt = 1.0 / (o.fps * steps) as f32;
    let wait = |dev: &wgpu::Device| {
        dev.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    };
    if let Some(many) = o.bench {
        let mut spent = [0.0f64; 2];
        for i in 0..many + 60 {
            let t = Instant::now();
            s.step(&dev, &queue, dt);
            wait(&dev);
            let a = t.elapsed();
            let t = Instant::now();
            stage.draw(&dev, &queue, &veil, &mut drawn, &s, i, &view);
            wait(&dev);
            if i >= 60 {
                for (sum, v) in spent.iter_mut().zip([a.as_secs_f64(), t.elapsed().as_secs_f64()]) {
                    *sum += v * 1000.0 / f64::from(many);
                }
            }
        }
        println!("ms a frame: gas {:.2}, picture with its light {:.2}", spent[0], spent[1]);
        return;
    }
    let mut picture = 0;
    for frame in 0..(o.seconds * o.fps as f32) as u32 {
        let t = Instant::now();
        for _ in 0..steps {
            s.step(&dev, &queue, dt);
        }
        wait(&dev);
        let gas = t.elapsed();
        if (frame + 1) as f32 / (o.fps as f32) < o.from {
            continue;
        }
        let t = Instant::now();
        stage.draw(&dev, &queue, &veil, &mut drawn, &s, frame, &view);
        wait(&dev);
        let path = o.out.join(format!("{picture:04}.png"));
        save(&dev, &queue, &out, &path);
        println!("{} at {:.2} s: gas {gas:.1?}, picture {:.1?}", path.display(), s.gas.time(), t.elapsed());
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
