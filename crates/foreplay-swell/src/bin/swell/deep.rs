// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pictures under water without a window: `swell --shots DIR --dive ...`.
use super::Failure;
use crate::shots;
use bevy_math::{Vec2, Vec3};
use foreplay_swell::dive::figure::Figure;
use foreplay_swell::dive::garden;
use foreplay_swell::dive::site::Site;
use foreplay_swell::dive::swim::{Diver, Hands, STEP};
use foreplay_swell::look::{Eye, Under};
use std::time::Instant;

/// Still cameras: where, where to, field of view.
const VIEWS: [(&str, [f32; 3], [f32; 3], f32); 12] = [
    ("m-side", [2.6, 0.5, 0.2], [0.0, 0.0, 0.0], 50.0),
    ("m-front", [0.9, 0.2, 2.6], [0.0, 0.0, 0.3], 45.0),
    ("m-back", [-1.0, 1.1, -3.0], [0.0, 0.0, 0.5], 55.0),
    ("m-face", [0.35, 0.05, 1.75], [0.0, 0.05, 0.75], 34.0),
    ("m-under", [1.6, -1.2, 1.4], [0.0, 0.0, 0.0], 60.0),
    ("d-reef", [-18.0, -9.5, 22.0], [2.0, -9.0, -20.0], 70.0),
    ("d-sand", [16.0, -10.8, 8.0], [22.0, -11.6, -10.0], 65.0),
    ("d-up", [10.0, -11.0, 0.0], [4.0, -2.0, -8.0], 75.0),
    ("d-wall", [20.0, -20.0, -78.0], [-6.0, -17.0, -56.0], 70.0),
    ("d-top", [0.0, 2.2, 40.0], [0.0, -3.0, 20.0], 60.0),
    ("d-near", [3.2, -9.0, 5.0], [6.5, -9.6, 4.0], 50.0),
    ("d-shallow", [0.0, -3.0, 60.0], [-10.0, -4.0, 40.0], 70.0),
];

pub fn run(dir: &str, view: Option<&str>, size: Option<&str>, time: Option<&str>) -> Result<(), Failure> {
    std::fs::create_dir_all(dir)?;
    let (device, queue) = shots::device()?;
    let (w, h) = size.and_then(|s| s.split_once('x')).and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).unwrap_or((960u32, 540u32));
    let time: f32 = time.and_then(|t| t.parse().ok()).unwrap_or(20.0);
    let mut look = shots::look(device, queue, wgpu::TextureFormat::Rgba8Unorm);
    let mut site = Site::reef().ok_or("no reef")?;
    let t0 = Instant::now();
    garden::set_stones(&mut site);
    println!("{} rocks", site.stones.len());
    look.open_reef(&site);
    garden::plant(&mut look, &site);
    println!("the reef took {:.1} s", t0.elapsed().as_secs_f32());
    let mut f = Figure::new("Luca", 9000).ok_or("no diver")?;
    let aim = Vec3::new(0.35, -0.12, -1.0).normalize();
    let mut d = Diver::new(Vec3::new(-6.0, -8.6, 14.0), 2.8);
    let armed = std::env::args().any(|a| a == "--armed");
    let effort: f32 = std::env::args().skip_while(|a| a != "--effort").nth(1).and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let steps = (time * 120.0) as usize;
    let hands = Hands { go: Vec2::Y * effort.min(1.0), aim, sprint: effort > 1.0, steady: armed, ..Default::default() };
    for k in steps.saturating_sub(720)..steps {
        d.step(&site, k as f32 * STEP, &hands, 1.0, |_| {});
        if k % 2 == 0 {
            f.follow(&d, aim, armed, 2.0 * STEP);
        }
    }
    let (corners, index) = f.draw(aim);
    look.set_rider(&corners, index);
    println!("diver at {} going {}", d.at, d.vel);
    for (name, at, to, fov) in VIEWS.iter().filter(|v| view.is_none_or(|n| n.split(',').any(|n| n == v.0))) {
        let t0 = Instant::now();
        let (mut at, to) = (Vec3::from(*at), Vec3::from(*to));
        let mut to = to;
        if name.starts_with("m-") {
            // seen from the diver: right, up, ahead
            let r = bevy_math::Quat::from_rotation_y(d.ahead().x.atan2(d.ahead().z));
            (at, to) = (d.at + r * at, d.at + r * to);
        }
        if at.y < 0.0 {
            at = site.over(at, 0.7);
        }
        let m = Under {
            time,
            eye: Eye { at, to, up: Vec3::Y, fov: *fov, wet: 0.0, under: at.y < site.sea(at.x, at.z, time) },
            exposure: 1.0,
            focus: at + (to - at).normalize_or(Vec3::X) * 8.0,
            lamp: at,
            beam: to - at,
            lamp_power: 0.0,
            site: &site,
            pieces: &[],
            beasts: &[],
            bones: &[],
            motes: &[],
            push: &[],
        };
        let px = shots::shot(&mut look, (2 * w, 2 * h), |look, v, size| look.draw_under(v, size, &m))?;
        let big = image::RgbaImage::from_raw(2 * w, 2 * h, px).ok_or("the picture came back incomplete")?;
        image::imageops::thumbnail(&big, w, h).save(format!("{dir}/{name}.png"))?;
        println!("{name}: {:.2} s", t0.elapsed().as_secs_f32());
    }
    Ok(())
}
