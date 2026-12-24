// SPDX-License-Identifier: MPL-2.0
//! Pictures of the valley: `cargo run --release -p foreplay-giza --example giza_views -- DIR
//! OUT_DIR WxH NAME:YEAR:SEASON:HOUR:VIEW ...`. A view is one of `VIEWS`, or
//! `x,up,z,to x,to up,to z,fov` with heights above the ground.

use bevy_math::Vec3;
use foreplay_giza::drift::Drift;
use foreplay_giza::{Ages, Pack};
use foreplay_giza::valley::{Then, Valley};
use foreplay_sand::dunes::render::NEEDS;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const VIEWS: &[(&str, [f32; 7])] = &[
    ("hill", [-250.0, 9.0, 1290.0, -170.0, 60.0, 330.0, 44.0]),
    ("lion", [455.0, 3.0, 470.0, 330.0, 12.0, 430.0, 46.0]),
    ("tombs", [-520.0, 9.0, -205.0, -330.0, 2.0, -70.0, 50.0]),
    ("river", [1500.0, 14.0, 900.0, 100.0, 60.0, 250.0, 40.0]),
    ("foot", [150.0, 1.7, 190.0, 60.0, 45.0, 60.0, 60.0]),
    ("north", [-120.0, 3.0, 640.0, 0.0, 130.0, 0.0, 70.0]),
];

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [dir, out, size, shots @ ..] = a.as_slice() else { return Err("DIR OUT_DIR WxH SHOTS".into()) };
    std::fs::create_dir_all(out)?;
    let (w, h) = size.split_once('x').ok_or("WxH")?;
    let (w, h): (u32, u32) = (w.parse()?, h.parse()?);
    let file = |name: &str| std::fs::read(std::path::Path::new(dir).join(name));
    let pack = Pack::read(&file("valley.bin")?).ok_or("valley.bin is not whole")?;
    let mut drift = Drift::new(Ages::read(&file("sands.bin")?).ok_or("sands.bin is not whole")?);
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: adapter.limits(), required_features: NEEDS, ..Default::default() }))?;
    let t = std::time::Instant::now();
    let mut v = Valley::new(&device, &queue, wgpu::TextureFormat::Rgba8Unorm, 2, pack);
    println!("ready {:.1} s", t.elapsed().as_secs_f32());
    let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
    let tex = device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[] });
    let row = (w * 4).next_multiple_of(256);
    for shot in shots {
        let p: Vec<&str> = shot.split(':').collect();
        let [name, year, season, hour, view] = p[..] else { return Err(format!("NAME:YEAR:SEASON:HOUR:VIEW, not {shot}").into()) };
        let c = match VIEWS.iter().find(|q| q.0 == view) {
            Some(q) => q.1.to_vec(),
            None => view.split(',').map(str::parse).collect::<Result<Vec<f32>, _>>()?,
        };
        let [x, up, z, tx, ty, tz, fov] = c[..] else { return Err("seven numbers".into()) };
        let t = std::time::Instant::now();
        // YEAR+STEPS lets a storm blow, YEAR/STEPS one that brings nothing: 2026+40, -2500/40
        let (year, storm) = match year.split_once('+').map(|a| (a, 0.10)).or_else(|| year.split_once('/').map(|a| (a, -0.05))) {
            Some(((y, n), more)) => (y, Some((n.parse::<u32>()?, more))),
            None => (year, None),
        };
        drift.go(year.parse()?);
        if let Some((n, more)) = storm {
            for _ in 0..n {
                drift.storm(more);
            }
            println!("under sand {:.2?}", drift.under());
        }
        v.at(&queue, Then { year: year.parse()?, season: season.parse()?, hour: hour.parse()? });
        let (surface, looks) = drift.show(v.lamp_way());
        v.arrive(&queue, surface, &looks);
        v.eye.at = Vec3::new(x, v.height(x, z) + up, z);
        v.eye.to = Vec3::new(tx, v.height(tx, tz) + ty, tz);
        v.eye.fov = fov;
        v.mood.time = 7.0;
        let set = t.elapsed().as_secs_f32();
        let back = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(row * h), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = device.create_command_encoder(&Default::default());
        v.draw(&device, &queue, &mut enc, &tex.create_view(&Default::default()), (w, h), 2);
        enc.copy_texture_to_buffer(tex.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &back, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } }, size);
        queue.submit([enc.finish()]);
        back.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let px = back.slice(..).get_mapped_range()?.chunks_exact(row as usize).flat_map(|r| &r[..w as usize * 4]).copied().collect();
        image::RgbaImage::from_raw(w, h, px).ok_or("size")?.save(std::path::Path::new(out).join(format!("{name}.png")))?;
        println!("{name}: eye {:.0?}, {:?} stones and triangles, set {set:.1} s, drawn {:.1} s", v.eye.at, v.count(), t.elapsed().as_secs_f32() - set);
    }
    Ok(())
}
