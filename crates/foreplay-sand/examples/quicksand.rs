// SPDX-License-Identifier: MPL-2.0
//! Makes the file of the quicksand game, and plays it by itself for a while to look at.
//!
//! `cargo run --release -p foreplay-sand --features app,live --example quicksand -- pack OUT.bin`
//! `... -- play SANDWAYS.bin CAMELS.bin QUICKSAND.bin OUT_DIR SECONDS EVERY WxH [FROM_FRAME [SCENE]]`
//! where the scene is `dry` (stones into the dry pit), `loads` (into the wet) or nothing.

mod walker;

use foreplay_persona::robe::puppet::Puppet;
use foreplay_sand::dunes::live::mire::{Quagmire, Thing, Wish, place};
use foreplay_sand::dunes::live::mount::Stable;
use foreplay_sand::dunes::live::{Mill, Pack};
use foreplay_sand::dunes::render::NEEDS;
use walker::{Res, puppet};

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: usize| a.get(k).map(String::as_str);
    match get(0) {
        Some("pack") => {
            let (p, legs) = puppet(true)?;
            let mut b = legs.to_le_bytes().to_vec();
            b.extend(p.bytes());
            println!("{} KB, legs {legs:.3}", b.len() / 1024);
            std::fs::write(get(1).ok_or("where to?")?, b)?;
        }
        Some("play") => {
            let file = |k: usize| std::fs::read(get(k).unwrap_or_default());
            let pack = Pack::read(&file(1)?).ok_or("the dunes are not whole")?;
            let stable = Stable::read(&file(2)?).ok_or("the camels are not whole")?;
            let quick = file(3)?;
            let (legs, rest) = quick.split_first_chunk::<4>().ok_or("empty")?;
            let walker = Puppet::read(rest).ok_or("the walker is not whole")?;
            let out = std::path::PathBuf::from(get(4).ok_or("where to?")?);
            std::fs::create_dir_all(&out)?;
            let (seconds, every): (f32, usize) = (get(5).unwrap_or("20").parse()?, get(6).unwrap_or("120").parse()?);
            let (w, h) = get(7).unwrap_or("960x540").split_once('x').ok_or("WxH")?;
            let (w, h): (u32, u32) = (w.parse()?, h.parse()?);
            let from: usize = get(8).unwrap_or("0").parse()?;
            let scene = get(9).unwrap_or("alone");
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
            let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: adapter.limits(), required_features: NEEDS, ..Default::default() }))?;
            let mut mill = Mill::new(&pack.sea);
            let soak = place(&mut mill);
            let mut game = Quagmire::new(&device, &queue, wgpu::TextureFormat::Rgba8Unorm, 2, &pack.ripples, walker, f32::from_le_bytes(*legs), stable, &mill, soak);
            println!("spring at {:.0?}, water at {:.2}, dry pit at {:.0?}", soak.mid, soak.level, game.pit);
            if scene == "close" {
                (game.far, game.tilt) = (3.4, 0.42);
            }
            if scene == "dry" {
                let p = game.pit.0;
                game.stand_at([p[0] - 2.8, p[1]], 0.0);
                game.turn = 1.1;
                game.far = 4.4;
            }
            let tex = device.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[] });
            let bpr = (w * 4).next_multiple_of(256);
            let dt = 1.0 / 30.0;
            let mut spent = [0.0f32; 3];
            for k in 0..(seconds / dt) as usize {
                let t = std::time::Instant::now();
                if k % 45 == 0 {
                    mill.turn(game.who.at[0], game.who.at[1], 0.05);
                    game.arrive(&queue, &mill.dunes.sand, mill.still(), &mill.dunes.slid, &mill.looks, 1.4);
                }
                spent[2] += t.elapsed().as_secs_f32();
                let t = std::time::Instant::now();
                if (scene == "dry" || scene == "loads") && k % 90 == 20 {
                    game.let_fall([Thing::Stone, Thing::Crate][k / 90 % 2]);
                }
                game.step(&queue, &Wish { alone: scene == "alone" || scene == "close", ..Default::default() }, dt);
                spent[0] += t.elapsed().as_secs_f32();
                if k % 30 == 0 {
                    println!("{k} {:.1} s: at {:.1?} {:.2} m/s, in it {:.2?}, camel {:.2?} in {:.1} m, {:?}, rope {:?} {:.0} N, loads {:.2?}, {} grains, stage {:?}, spent {spent:.1?}", game.seconds, game.who.at, game.who.speed, game.sunk(), game.camel(), game.goal().0, game.state, game.rope, game.tension(), game.loads_down(), game.grit.all.len(), game.stage());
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
                    image::RgbaImage::from_raw(w, h, px).ok_or("size")?.save(out.join(format!("q_{k:05}.png")))?;
                    spent[1] += t.elapsed().as_secs_f32();
                } else {
                    device.poll(wgpu::PollType::Poll)?;
                    queue.submit([]);
                }
            }
            println!("spent {spent:.1?}");
        }
        _ => return Err("pack OUT.bin, or play SANDWAYS.bin CAMELS.bin QUICKSAND.bin OUT_DIR SECONDS EVERY WxH".into()),
    }
    Ok(())
}
