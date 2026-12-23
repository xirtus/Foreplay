// SPDX-License-Identifier: MPL-2.0
//! Walk the street, go down, ride the train, get off somewhere else.

use foreplay_metro::bake::{Care, dusk};
use foreplay_metro::draw::{Eye, Frame, Mover, Renderer, open};
use foreplay_metro::pack::ready;
use bevy_math::Vec3;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let care = if args.iter().any(|a| a == "--quick") { Care::QUICK } else { Care::FULL };
    let t = Instant::now();
    let pack = ready(care, |what, share| println!("{:6.1} s  {what} {:.0} %", t.elapsed().as_secs_f32(), share * 100.0));
    println!("{:6.1} s  level ready, {} MB: {} pieces, {} shapes, {} groups, corners {} MB, triangles {} MB, floors {} MB", t.elapsed().as_secs_f32(), pack.bytes() >> 20, pack.pieces.len(), pack.shapes.len(), pack.groups.len(), pack.corners.len() >> 16, pack.index.len() >> 18, (pack.columns.len() + pack.spans.len()) >> 17);
    let dir = value("--shots").unwrap_or_else(|| "/tmp/shots".into());
    std::fs::create_dir_all(&dir)?;
    let size = value("--size").and_then(|s| { let (a, b) = s.split_once('x')?; Some((a.parse().ok()?, b.parse().ok()?)) }).unwrap_or((960, 540));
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
    for (name, at, to, street, under) in shots {
        if value("--only").is_some_and(|o| !o.split(',').any(|q| q == name)) {
            continue;
        }
        let at = Vec3::from(at);
        let f = Frame { eye: Eye { at, ahead: Vec3::from(to) - at, up: Vec3::Y, fov: 62.0 }, day: dusk(), street, under, movers: &[(Mover::default(), 0)], seconds: 0.0, adapt: 1.0 };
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
