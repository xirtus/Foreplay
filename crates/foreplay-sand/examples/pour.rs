//! Dry sand poured on the upper beach, close by: every simulated clump drawn as many small grains.
//!
//! `cargo run --release -p foreplay-sand --features app --example pour -- DIR FRAMES [WIDTH HEIGHT] [clods]`
//! With `clods` after the size, three balls of sand fall instead: barely damp, damp and soaked.
//! Writes the frames asked for (60 a second, for example `40,90,150` or `0..240`) and how long each took.
use bevy_math::{Mat3, Quat, Vec3};
use foreplay_sand::Shore;
use foreplay_sand::render::{Hour, Look, Renderer, Scene};
use std::error::Error;
use std::time::Instant;

fn main() -> Result<(), Box<dyn Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = a.first().map_or("target/pour", |s| s);
    let list = a.get(1).map_or("40,90,150", |s| s);
    let frames: Vec<u32> = match list.split_once("..") {
        Some((from, to)) => (from.parse()?..to.parse()?).collect(),
        None => list.split(',').map(str::parse).collect::<Result<_, _>>()?,
    };
    let side = |i: usize, or| a.get(i).map_or(Ok(or), |s| s.parse::<u32>());
    let (w, h) = (side(2, 1280)?, side(3, 720)?);
    std::fs::create_dir_all(dir)?;

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: adapter.features() & wgpu::Features::FLOAT32_FILTERABLE,
        ..Default::default()
    }))?;
    let mut s = Shore::new();
    s.reset();
    let mut r = Renderer::new(
        dev,
        queue,
        wgpu::TextureFormat::Rgba8Unorm,
        Look::ALL[4],
        &mut s,
    );
    let t = r.dev.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = t.create_view(&Default::default());

    let clods = a.get(4).is_some_and(|s| s == "clods");
    let (x, z) = (0.0, 5.6);
    let ground = s.surf(x, z);
    let look_at = Vec3::new(x, ground + 0.13, z);
    let eye = look_at + Vec3::new(0.62, 0.16, -0.62);
    let back = (eye - look_at).normalize();
    let right = Vec3::Y.cross(back).normalize();
    let mut c = Scene::default();
    c.eye = eye;
    c.turn = Quat::from_mat3(&Mat3::from_cols(right, back.cross(right), back));
    c.fov = if clods { 0.85 } else { 0.50 };
    c.hour = Hour::Golden;
    c.clip = 0.05;
    c.ground = look_at;
    c.near = (look_at, 0.7);
    c.focus = (0.88, 0.0);
    let start = s.total();
    let mut poured = 0.0;
    for n in 0..=frames.iter().copied().max().unwrap_or(0) {
        if clods && n == 0 {
            // 10 cm across and dropped from a metre: 4.4 m/s at the ground
            for (i, wet) in [0.03, 0.35, 0.93].into_iter().enumerate() {
                let along = right * (0.34 * (i as f32 - 1.0));
                let (x, z) = (x + along.x, z + along.z);
                let y = s.surf(x, z) + 1.05;
                let kg = 4.18879 * 0.05f32.powi(3) * 1650.0;
                s.lump(x, y, z, 0.0, 0.0, 0.0, 0.05, kg, wet);
                poured += f64::from(kg);
            }
        }
        // a hand's stream for two and a half seconds
        if !clods && n < 150 {
            let b = s.mpm_wake(x, ground + 0.2, z, 0.024);
            let sway = (n as f32 * 0.09).sin() * 0.012;
            for k in 0..3 {
                let y = ground + 0.52 + 0.009 * k as f32;
                s.mpm_ball(b, x + sway, y, z, 0.015, 0.012, 0.0, -1.6, 0.0, 0.02);
            }
            poured += 0.036;
        }
        s.frame(1.0 / 60.0, 12);
        c.time = n as f32 / 60.0;
        if frames.contains(&n) {
            r.catch_up(&mut s);
            let t0 = Instant::now();
            r.render(&mut s, &mut c, &view, w, h);
            r.wait();
            let took = t0.elapsed().as_secs_f32() * 1e3;
            image::RgbaImage::from_raw(w, h, r.read(&t))
                .ok_or("the picture came back incomplete")?
                .save(format!("{dir}/pour_{n:04}.png"))?;
            println!(
                "frame {n}: {} clumps flow, {} clods, {} fly, {took:.0} ms",
                s.mp.len() / 8,
                s.d.l.len(),
                s.d.g.len()
            );
        }
    }
    println!("sand gone missing: {:.4} kg", start + poured - s.total());
    Ok(())
}
