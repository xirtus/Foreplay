// SPDX-License-Identifier: MPL-2.0
//! Pictures from the live renderer without a window:
//! `live SECONDS OUT.png [WxH] [ground,side,head,feet,above]`

use bevy_math::Vec3;
use foreplay_colossus::live::{Eye, Live};
use std::time::Instant;

/// The page's cameras: name, place, target, degrees; from the ground under the giant.
const VIEWS: [(&str, [f32; 3], [f32; 3], f32); 5] = [
    ("ground", [132.0, 1.9, 70.0], [42.0, 23.0, 0.0], 50.0),
    ("side", [10.0, 14.0, 165.0], [12.0, 21.0, 0.0], 38.0),
    ("head", [112.0, 34.0, 48.0], [62.0, 32.0, 0.0], 42.0),
    ("feet", [82.0, 11.0, 56.0], [36.0, 9.0, 2.0], 50.0),
    ("above", [-70.0, 105.0, 120.0], [45.0, 5.0, 0.0], 45.0),
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let seconds: f32 = a[0].parse()?;
    let size = a.get(2).and_then(|s| s.split_once('x')).map_or(Ok([1280, 720]), |(w, h)| Ok::<_, std::num::ParseIntError>([w.parse()?, h.parse()?]))?;
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))?;
    let t = Instant::now();
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut live = Live::new(&dev, &queue, format, 0.5);
    println!("ready in {:.1} s", t.elapsed().as_secs_f32());
    // `BREATH=4` has it breathe fire for the last four seconds
    let breath: f32 = std::env::var("BREATH").ok().and_then(|b| b.parse().ok()).unwrap_or(0.0);
    let tiny = target(&dev, [16, 16], format);
    live.gills = 0.5;
    live.mood.roar = 0.5;
    while live.time < seconds {
        let on = breath > 0.0 && live.time > seconds - breath;
        live.breath = if on { ((live.time - seconds + breath) * 2.0).min(1.0) } else { 0.0 };
        if on {
            (live.mood.roar, live.mood.rear, live.gills) = (0.8, -0.12, 1.0);
        }
        live.step(1.0 / 60.0);
        live.step(1.0 / 60.0);
        // the air is worked out as pictures are drawn; the last seconds of it are enough
        if live.time > seconds - 5.0 {
            live.draw(&dev, &queue, &tiny.create_view(&Default::default()), [16, 16], true, Eye { at: Vec3::new(0.0, 50.0, 300.0), to: Vec3::ZERO, fov: 40.0 });
            dev.poll(wgpu::PollType::wait_indefinitely())?;
        }
    }
    println!("walked there in {:.1} s", t.elapsed().as_secs_f32());
    let at = live.at();
    let format_of = |name: &str| a[1].replace(".png", &format!("_{name}.png"));
    for (name, from, to, fov) in VIEWS {
        if a.get(3).is_some_and(|v| !v.split(',').any(|v| v == name)) {
            continue;
        }
        let t = Instant::now();
        let from = at + Vec3::from(from);
        let eye = Eye { at: from + Vec3::Y * live.yard.room(from), to: at + Vec3::from(to), fov };
        shot(&mut live, &dev, &queue, size, eye)?.save(format_of(name))?;
        println!("{name} drawn in {:.2} s, {} containers moving", t.elapsed().as_secs_f32(), live.yard.moving());
    }
    Ok(())
}

fn shot(live: &mut Live, dev: &wgpu::Device, queue: &wgpu::Queue, size: [u32; 2], eye: Eye) -> Result<image::RgbaImage, Box<dyn std::error::Error>> {
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let tex = target(dev, size, format);
    live.draw(dev, queue, &tex.create_view(&Default::default()), size, true, eye);
    let row = (size[0] * 4).div_ceil(256) * 256;
    let back = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(row * size[1]), usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut enc = dev.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(tex.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &back, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } }, tex.size());
    queue.submit([enc.finish()]);
    back.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    dev.poll(wgpu::PollType::wait_indefinitely())?;
    let data = back.slice(..).get_mapped_range().map_err(|e| format!("{e:?}"))?;
    let px: Vec<u8> = data.chunks(row as usize).flat_map(|r| r[..size[0] as usize * 4].iter().copied()).collect();
    Ok(image::RgbaImage::from_raw(size[0], size[1], px).ok_or("size")?)
}

fn target(dev: &wgpu::Device, size: [u32; 2], format: wgpu::TextureFormat) -> wgpu::Texture {
    dev.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}
