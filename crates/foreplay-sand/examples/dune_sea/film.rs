// SPDX-License-Identifier: MPL-2.0
//! The film, in parts that can be drawn side by side: every frame is a numbered picture.

use bevy_math::Vec3;
use foreplay_sand::dunes::render::{Desert, Eye, Mood, Sky, StormSpec};
use foreplay_sand::dunes::{Blow, Dunes};

use crate::camp::{self, Res};
use crate::land::{Land, season};
use crate::{Args, Gpu, LEVEL, picture};

const RATE: f32 = 24.0;

fn ease(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix(a: &Eye, b: &Eye, t: f32) -> Eye {
    Eye { at: a.at.lerp(b.at, t), to: a.to.lerp(b.to, t), fov: a.fov + (b.fov - a.fov) * t }
}

/// Afternoon light on the camp, from the side the storm does not come from.
pub const DAY: Sky = Sky { up: 0.27, around: -0.85, dust: 1.3 };

pub fn film(g: &Gpu, a: &Args, part: &str, land: &Land, mut d: Desert, mut fine: Dunes, corner: [f32; 2]) -> Res<()> {
    let over = |x: f32, z: f32, up: f32| Vec3::new(x, land.height(x, z) + up, z);
    let wind = Blow { toward: 0.0, speed: 0.5 };
    let mut n = 0;
    let mut take = |d: &mut Desert, eye: &Eye, mood: &Mood| -> Res<()> {
        picture(g, d, a.size, eye, mood)?.save(a.out.join(format!("{part}_{n:04}.png")))?;
        n += 1;
        Ok(())
    };
    let base = Mood { exposure: 0.95, ..Default::default() };
    match part {
        "grow" => {
            // years in seconds: an even sheet of sand gathers itself into dunes
            let size = land.dunes.side();
            let mut s = Dunes::new(size / 2, 2.0);
            s.sand.fill(6.0);
            s.lumps(2.4, 60.0, 21);
            s.lumps(0.7, 24.0, 4);
            d.set_things(&g.device, &Default::default());
            d.no_drift();
            let frames = 108;
            for k in 0..frames {
                let t = k as f32 / frames as f32;
                for i in 0..(3.0 + 9.0 * t) as usize {
                    let w = season(k * 4 + i);
                    s.blow(w, s.longest_step(w));
                }
                d.set_sky(&g.queue, &Sky { up: 0.17 + 0.05 * t, around: 2.2 + 0.5 * t, dust: 1.3 });
                d.set_dunes(&g.queue, &s.finer(), [-512.0; 2], wind);
                let eye = Eye { at: Vec3::new(150.0 - 60.0 * ease(t), 62.0 - 10.0 * t, -230.0), to: Vec3::new(-20.0, 0.0, 60.0), fov: 46.0 };
                take(&mut d, &eye, &Mood { sand_gone: 0.0, ..base })?;
            }
        }
        "crest" => {
            d.set_sky(&g.queue, &Sky { up: 0.19, around: 2.55, dust: 1.3 });
            d.set_dunes(&g.queue, &land.dunes, land.corner, wind);
            let c = land.brink(140.0, -200.0, 110.0);
            let frames = 72;
            for k in 0..frames {
                let t = k as f32 / RATE;
                let at = land.along(c, 1.0 + 2.2 * t) + Vec3::new(-0.9, 1.5, 0.0);
                let eye = Eye { at, to: land.along(c, 55.0 + 2.2 * t), fov: 54.0 };
                take(&mut d, &eye, &Mood { blowing: 0.9 + 0.3 * t / 3.0, time: t, sand_gone: t * 7.0, ripples_gone: t * 0.02, ..base })?;
            }
        }
        "storm" => {
            d.set_sky(&g.queue, &DAY);
            d.set_dunes(&g.queue, &land.dunes, land.corner, wind);
            d.set_storm(&g.device, Some(StormSpec { floor: land.lowest - 2.0, ..Default::default() }));
            // the wall comes: four times as fast as it really is
            let (from, to, frames) = (12.0f32, 32.0f32, 108);
            let (a0, a1) = (Eye { at: over(62.0, 34.0, 3.2), to: over(-20.0, -2.0, 24.0), fov: 64.0 }, Eye { at: over(44.0, 24.0, 2.4), to: over(-20.0, -2.0, 21.0), fov: 64.0 });
            let mut sand = 0.0;
            for k in 0..frames {
                let t = k as f32 / frames as f32;
                let clock = from + (to - from) * t;
                blow(g, &mut d, clock)?;
                let gale = 0.25 + 0.6 * ease((t - 0.3) / 0.7);
                sand += gale * 12.0 / RATE;
                take(&mut d, &mix(&a0, &a1, ease(t)), &Mood { blowing: gale, flap: gale, dusty: 0.1, time: k as f32 / RATE, sand_gone: sand, ..base })?;
            }
            // and swallows the camp, at its own speed
            let (b0, b1) = (Eye { at: over(18.5, 9.5, 1.7), to: over(0.0, 0.0, 2.6), fov: 52.0 }, Eye { at: over(15.0, 7.4, 1.6), to: over(1.0, 0.4, 1.5), fov: 50.0 });
            let frames = 120;
            let gale = Blow { toward: 0.0, speed: 0.75 };
            for k in 0..frames {
                let t = k as f32 / frames as f32;
                blow(g, &mut d, 40.0 + 20.0 * t)?;
                sand += 11.0 / RATE;
                if k % 2 == 0 {
                    fine.blow(gale, fine.longest_step(gale));
                    d.set_drift(&g.queue, &camp::outside(&fine, LEVEL), corner, LEVEL);
                }
                let mood = Mood { exposure: 0.95 + 1.1 * ease((t - 0.25) / 0.6), blowing: 1.1 + 0.3 * t, flap: 1.0 + 0.5 * t, dusty: 0.1 + 0.4 * t, time: 4.5 + k as f32 / RATE, sand_gone: sand, ..base };
                take(&mut d, &mix(&b0, &b1, ease(t)), &mood)?;
            }
        }
        "after" => {
            let gale = Blow { toward: 0.0, speed: 0.7 };
            for _ in 0..200 {
                fine.blow(gale, fine.longest_step(gale));
            }
            fine.slide(300);
            d.set_drift(&g.queue, &camp::outside(&fine, LEVEL), corner, LEVEL);
            d.set_sky(&g.queue, &Sky { up: 0.16, around: -0.95, dust: 2.4 });
            d.set_dunes(&g.queue, &land.dunes, land.corner, wind);
            let (c0, c1) = (Eye { at: over(21.0, 15.0, 2.0), to: over(-4.0, -3.0, 0.9), fov: 48.0 }, Eye { at: over(19.0, 11.0, 2.6), to: over(-4.0, -3.0, 0.6), fov: 48.0 });
            let frames = 72;
            for k in 0..frames {
                let t = k as f32 / RATE;
                take(&mut d, &mix(&c0, &c1, ease(t / 3.0)), &Mood { dusty: 0.85, blowing: 0.25, flap: 0.15, time: t, sand_gone: t * 3.0, ..base })?;
            }
        }
        _ => return Err("parts: grow, crest, storm, after".into()),
    }
    Ok(())
}

fn blow(g: &Gpu, d: &mut Desert, until: f32) -> Res<()> {
    while d.storm_seconds() < until - 1e-3 {
        let left = until - d.storm_seconds();
        d.blow_storm(&g.device, &g.queue, left.min(2.0));
        g.device.poll(wgpu::PollType::wait_indefinitely())?;
    }
    Ok(())
}
