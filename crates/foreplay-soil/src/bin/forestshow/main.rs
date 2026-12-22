// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Films the forest floor frame by frame: a glide over moss, a close look, a spade digging, the
//! cut wall, and bare hands pulling leaf mulch apart.
//!
//! `cargo run --release -p foreplay-soil --features show --bin forestshow -- --dir OUT`
//! writes OUT/00000.jpg and on; frames that exist are kept, so it can be stopped and run again.
//! `[--size WxH] [--fps N] [--sub N] [--shutter N] [--only SHOT] [--every N] [--seconds BUDGET]`
//!
//! The ground, the dig, the heap and which leaves come away are the crate's own; how the spade,
//! the hands and what falls move is scripted here, not simulated.
mod gear;
mod play;

use foreplay_soil::live::{Blend, LiveFloor};
use foreplay_soil::render::read_back;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let mut size = (1920u32, 1080u32);
    let (mut fps, mut sub, mut every) = (24u32, 2u32, 1u32);
    let mut shutter = 4u32;
    let mut only: Option<String> = None;
    let mut dir = PathBuf::from("forestshow");
    let mut budget = f32::INFINITY;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let v = args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--size" => {
                let (w, h) = v.split_once('x').expect("WxH");
                size = (w.parse().expect("width"), h.parse().expect("height"));
            }
            "--fps" => fps = v.parse().expect("N"),
            "--sub" => sub = v.parse().expect("N"),
            "--shutter" => shutter = v.parse().expect("N"),
            "--every" => every = v.parse().expect("N"),
            "--only" => only = Some(v),
            "--dir" => dir = PathBuf::from(v),
            "--seconds" => budget = v.parse().expect("seconds"),
            _ => panic!("unknown option {a}"),
        }
    }
    std::fs::create_dir_all(&dir).expect("make dir");
    let clock = Instant::now();
    let film = play::Film::new();
    eprintln!("set up in {:.1} s", clock.elapsed().as_secs_f32());

    // which frames are left
    let mut todo = Vec::new();
    let mut first = 0;
    for (k, (name, secs)) in play::SHOTS.iter().enumerate() {
        let n = (secs * fps as f32).round() as u32;
        for i in (0..n).step_by(every as usize) {
            let path = dir.join(format!("{:05}.jpg", first + i));
            if only.as_deref().is_none_or(|o| o == *name) && !path.exists() {
                todo.push((k, i, path));
            }
        }
        first += n;
    }
    eprintln!("{} of {first} frames to draw", todo.len());

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("graphics adapter");
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: LiveFloor::limits(film.most_pieces()).using_resolution(adapter.limits()),
        ..Default::default()
    }))
    .expect("device");
    // one live floor a place, made when its first shot comes
    let mut stage: Option<(usize, LiveFloor)> = None;
    let mut floor = usize::MAX;
    let mut last = None;
    for (k, i, path) in todo {
        let flows = last == Some((k, i.wrapping_sub(1)));
        // where things move, each frame stands alone and averages moments over half its time
        // (a camera's shutter); else pictures follow each other, settling first after a cut
        let moves = play::MOVES.contains(&play::SHOTS[k].0);
        let passes = match (moves, flows) {
            (true, _) => shutter,
            (false, true) => sub,
            (false, false) => sub.max(10),
        };
        for s in 0..passes {
            let within = match (moves, flows) {
                (true, _) => 0.5 * s as f32 / shutter as f32,
                (false, true) => (s + 1) as f32 / sub as f32 - 1.0,
                (false, false) => 0.0,
            };
            let t = ((i as f32 + within) / fps as f32).max(0.0);
            let now = film.at(k, t);
            if stage.as_ref().is_none_or(|(place, _)| *place != now.place) {
                let mut l = LiveFloor::new(&dev, film.floor(now.place, now.floor), &film.shapes)
                    .expect("live floor");
                l.renew_sky(1);
                stage = Some((now.place, l));
                floor = usize::MAX;
            }
            let live = &mut stage.as_mut().expect("just made").1;
            if s == 0 && (moves || !flows) {
                live.blend(Blend::Cut);
            } else if moves {
                live.blend(Blend::Add);
            }
            let fresh = now.floor != floor;
            if fresh || moves || s == 0 {
                let movers: Vec<_> = now.movers.iter().map(|(kind, m, _)| (*kind, m)).collect();
                let ground = fresh.then(|| &film.floor(now.place, now.floor).ground);
                live.reshape(&dev, ground, &movers).expect("reshape");
                let mut loose = now.loose;
                for (n, (_, _, place)) in now.movers.iter().enumerate() {
                    let mut p = *place;
                    p.proto = live.mover(n);
                    loose.push(p);
                }
                if fresh {
                    live.set_floor(&dev, &film.floor(now.place, now.floor).pieces, None)
                        .expect("floor");
                    floor = now.floor;
                }
                live.set_loose(&dev, &loose).expect("pieces");
            }
            let mut shot = now.shot;
            (shot.width, shot.height) = size;
            live.draw(&dev, &queue, &shot);
            let _ = dev.poll(wgpu::PollType::wait_indefinitely());
        }
        let px = stage
            .as_ref()
            .and_then(|(_, l)| l.picture())
            .map(|p| read_back(&dev, &queue, p))
            .expect("a frame was drawn");
        let img = image::RgbaImage::from_raw(size.0, size.1, px).expect("size");
        let part = path.with_extension("part");
        let mut out = std::io::BufWriter::new(std::fs::File::create(&part).expect("create"));
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 96)
            .encode_image(&image::DynamicImage::ImageRgba8(img).to_rgb8())
            .expect("write picture");
        drop(out);
        std::fs::rename(&part, &path).expect("name picture");
        last = Some((k, i));
        eprintln!(
            "{} at {:.0} s",
            path.display(),
            clock.elapsed().as_secs_f32()
        );
        if clock.elapsed().as_secs_f32() > budget {
            eprintln!("out of time, run again to go on");
            return;
        }
    }
    eprintln!("done");
}
