// SPDX-License-Identifier: MPL-2.0
//! Makes the file the live game starts from, and plays it by itself for a while to look at.
//!
//! `cargo run --release -p foreplay-sand --features app,live --example sandways -- pack OUT.bin`
//! `... -- play PACK.bin OUT_DIR SECONDS EVERY WxH [FROM_FRAME [camp]]`

mod walker;

use walker::{Res, puppet};
use foreplay_sand::dunes::Sea;
use foreplay_sand::dunes::live::{Mill, Pack, Sandways, State, Wish};
use foreplay_sand::dunes::render::NEEDS;
use foreplay_sand::dunes::ripples::Ripples;

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: usize| a.get(k).map(String::as_str);
    match get(0) {
        Some("pack") => {
            let sea = Sea::default().grow(1);
            let pack = Pack { sea: sea.sand, ripples: Ripples::grow(512, 3.2, 0.115, 0.0085, 4), puppet: puppet(false)?.0 };
            let b = pack.bytes();
            println!("{} KB, {} points of skin, {} of cloak", b.len() / 1024, pack.puppet.skin.len(), pack.puppet.cloak_now.points.len());
            std::fs::write(get(1).ok_or("where to?")?, b)?;
        }
        Some("play") => {
            let pack = Pack::read(&std::fs::read(get(1).ok_or("which file?")?)?).ok_or("the file is not whole")?;
            let out = std::path::PathBuf::from(get(2).ok_or("where to?")?);
            std::fs::create_dir_all(&out)?;
            let (seconds, every): (f32, usize) = (get(3).unwrap_or("20").parse()?, get(4).unwrap_or("120").parse()?);
            let from: usize = get(6).unwrap_or("0").parse()?;
            let (w, h) = get(5).unwrap_or("960x540").split_once('x').ok_or("WxH")?;
            let (w, h): (u32, u32) = (w.parse()?, h.parse()?);
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
            let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: adapter.limits(), required_features: NEEDS, ..Default::default() }))?;
            let mut mill = Mill::new(&pack.sea);
            let mut game = Sandways::new(&device, &queue, wgpu::TextureFormat::Rgba8Unorm, 2, pack, &mill);
            if get(7) == Some("camp") {
                game.camp();
            }
            // coarse air: here a processor works it out
            game.air = ([40, 10, 24], 24.0);
            println!("on {}; flags at {:.0?}", adapter.get_info().name, game.flags);
            let tex = device.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[] });
            let bpr = (w * 4).next_multiple_of(256);
            let dt = 1.0 / 30.0;
            let mut spent = [0.0f32; 3];
            for k in 0..(seconds / dt) as usize {
                let t = std::time::Instant::now();
                if k % if k + 60 < from { 40 } else { 8 } == 0 {
                    mill.lay(game.wall.as_ref(), game.clock());
                    if let Some(t) = &game.tempest {
                        mill.scour(t.digs(), game.clock());
                    }
                    mill.turn(game.who.at[0], game.who.at[1], game.pace());
                    game.arrive(&queue, &mill.dunes.sand, mill.still(), &mill.dunes.slid, &mill.looks, 0.25);
                }
                spent[0] += t.elapsed().as_secs_f32();
                game.step(&device, &queue, &Wish { alone: true, ..Default::default() }, dt);
                spent[1] += t.elapsed().as_secs_f32();
                if let Some(t) = game.tempest.as_ref().filter(|_| k % 60 == 0) {
                    println!("{:.0} s: tornado {:.0?} strength {:.1}, ropes {:.2}, you {:.0?} wind {:.0}, flying {}, buried {}", game.clock(), t.tornado.map(|t| t.foot), t.strength(), t.holds(), game.who.at, t.wind(bevy_math::Vec3::new(game.who.at[0], game.land_height() + 1.0, game.who.at[1])).length(), game.flight.is_some(), game.buried());
                }
                if let Some(w) = game.wall.filter(|_| k % 60 == 0) {
                    let gap = w.gap_at(game.clock()).0;
                    let h = |along: f32| { let p = w.at(along); mill.dunes.height(p[0], p[1]) };
                    println!("{:.0} s: wall of {:.0} s, ground along it from the gap {:.1?}", game.clock(), game.clock() - w.born, [-24.0, -16.0, -8.0, 0.0, 8.0, 16.0, 24.0].map(|a| h(gap + a)));
                }
                if k >= from && k % every == every - 1 {
                    let t = std::time::Instant::now();
                    game.draw(&device, &queue, &tex.create_view(&Default::default()), (w, h));
                    let back = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(bpr * h), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                    let mut enc = device.create_command_encoder(&Default::default());
                    enc.copy_texture_to_buffer(tex.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &back, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) } }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
                    queue.submit([enc.finish()]);
                    back.slice(..).map_async(wgpu::MapMode::Read, |_| {});
                    device.poll(wgpu::PollType::wait_indefinitely())?;
                    let px = back.slice(..).get_mapped_range()?.chunks_exact(bpr as usize).flat_map(|r| &r[..w as usize * 4]).copied().collect();
                    image::RgbaImage::from_raw(w, h, px).ok_or("size")?.save(out.join(format!("play_{k:05}.png")))?;
                    spent[2] += t.elapsed().as_secs_f32();
                    println!("{:.0} s: {:.0?} {:.1} m/s, {:.2} m deep, flag {} in {:.0} m, {:?}, {:?} {:.1}, {:?}, wall {:.1?}; spent {spent:.1?}", game.seconds, game.who.at, game.who.speed, game.who.down, game.next, game.flag().0, game.state, game.weather, game.storm, game.burial.as_ref().map(|b| (b.stage, (b.up * 100.0) as i32, (b.air * 100.0) as i32, b.slabs.len())), game.wall.map(|w| (w.gap_at(game.clock()), w.place(game.who.at, 1024.0))));
                } else {
                    device.poll(wgpu::PollType::Poll)?;
                    queue.submit([]);
                }
                if game.state != State::Walking {
                    println!("{:?} after {:.0} s", game.state, game.seconds);
                    game.again();
                }
            }
        }
        _ => return Err("pack OUT.bin, or play PACK.bin OUT_DIR SECONDS EVERY WxH".into()),
    }
    Ok(())
}
