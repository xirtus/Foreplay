// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pictures under water without a window: `swell --shots DIR --dive ...`.
use super::Failure;
use crate::below;
use crate::hud::{Hud, Say};
use crate::shots;
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_swell::dive::finds::CHEST;
use foreplay_swell::dive::life::{Mover, Who};
use foreplay_swell::dive::swim::{Hands, STEP};
use foreplay_swell::dive::world::{Buttons, Cue, Dive};
use foreplay_swell::dive::wreck;
use foreplay_swell::look::{Clock, Eye, Look};
use std::time::Instant;

/// Still cameras: where, where to, field of view.
const VIEWS: [(&str, [f32; 3], [f32; 3], f32); 15] = [
    ("m-side", [2.6, 0.5, 0.2], [0.0, 0.0, 0.0], 50.0),
    ("m-front", [0.9, 0.2, 2.6], [0.0, 0.0, 0.3], 45.0),
    ("m-back", [-1.0, 1.1, -3.0], [0.0, 0.0, 0.5], 55.0),
    ("m-face", [0.35, 0.05, 1.75], [0.0, 0.05, 0.75], 34.0),
    ("m-eyes", [0.10, 0.10, 1.32], [0.0, 0.09, 0.75], 22.0),
    ("m-under", [1.6, -1.2, 1.4], [0.0, 0.0, 0.0], 60.0),
    ("d-reef", [-18.0, -9.5, 22.0], [2.0, -9.0, -20.0], 70.0),
    ("d-sand", [16.0, -10.8, 8.0], [22.0, -11.6, -10.0], 65.0),
    ("d-up", [10.0, -11.0, 0.0], [4.0, -2.0, -8.0], 75.0),
    ("d-wall", [20.0, -20.0, -78.0], [-6.0, -17.0, -56.0], 70.0),
    ("d-top", [0.0, 2.2, 40.0], [0.0, -3.0, 20.0], 60.0),
    ("d-near", [3.2, -9.0, 5.0], [6.5, -9.6, 4.0], 50.0),
    ("d-cove", [86.0, -7.5, 60.0], [106.0, -5.5, 36.0], 72.0),
    ("d-kelp", [104.0, -8.0, 44.0], [101.0, -1.5, 34.0], 78.0),
    ("d-shallow", [0.0, -3.0, 60.0], [-10.0, -4.0, 40.0], 70.0),
];

/// Everything the pictures of a dive can be asked for.
#[derive(Debug, Default)]
pub struct Ask<'a> {
    pub view: Option<&'a str>,
    pub size: Option<&'a str>,
    pub time: Option<&'a str>,
    /// Where the dive starts, "x,y,z", and which way it goes.
    pub at: Option<&'a str>,
    pub aim: Option<&'a str>,
    /// How hard they swim, 0 to 2.
    pub effort: Option<&'a str>,
    /// Pictures of the last so many seconds, eight in a second.
    pub strip: Option<&'a str>,
    /// How many seconds before the end the spear flies.
    pub hit: Option<&'a str>,
    /// Millilitres of oil that come up over the diver, half a second apart.
    pub oil: Option<&'a str>,
    /// Goes on for so many frames after that and says how long each one took.
    pub bench: Option<&'a str>,
    pub armed: bool,
    pub lamp: bool,
    /// Puts a shark before the diver and lets it bite.
    pub shark: bool,
    /// The display over the picture `game`.
    pub hud: bool,
}

fn number(s: Option<&str>) -> Option<f32> {
    s.and_then(|v| v.parse().ok())
}

fn point(s: Option<&str>) -> Option<Vec3> {
    let v: Vec<f32> = s?.split(',').filter_map(|v| v.parse().ok()).collect();
    (v.len() == 3).then(|| Vec3::from_slice(&v))
}

/// Beside an animal: ahead of it a little, at so many lengths. `a-otter@0.8` looks closely
/// at a place on it, from the snout (0) to the tail (1); `a-otter@0.8u` does so from below. `a-otter@eye` looks into its left eye, `@eyer` its right one, `@eye+` with the face, `@foot` at a bird's foot.
fn beside(d: &Dive, name: &str) -> Option<(Vec3, Vec3, f32)> {
    if name == "a-school" {
        // all of the sardines, from a little below
        let at = d.life.school(Who::Sardine)?;
        return Some((at + Vec3::new(3.4, -0.6, 3.4), at, 50.0));
    }
    let (name, part) = name.split_once('@').map_or((name, None), |(n, p)| (n, Some(p)));
    let who = match name {
        "a-fish" => Who::Garibaldi,
        "a-salmon" => Who::Salmon,
        "a-otter" => Who::Otter,
        "a-cormorant" => Who::Cormorant,
        "a-ray" => Who::Ray,
        "a-turtle" => Who::Turtle,
        "a-jelly" => Who::Jelly,
        "a-dolphin" => Who::Dolphin,
        "a-whale" => Who::Whale,
        "a-shark" => Who::Shark,
        "a-leopard" => Who::Leopard,
        "a-bluetang" => Who::BlueTang,
        "a-yellowtang" => Who::YellowTang,
        "a-barber" => Who::Barber,
        "a-sardine" => Who::Sardine,
        "a-jack" => Who::Jack,
        "a-lobster" => Who::Lobster,
        "a-crab" => Who::Crab,
        "a-hammer" => Who::Hammerhead,
        "a-reefshark" => Who::ReefShark,
        "a-angel" => Who::Angel,
        "a-wrasse" => Who::Wrasse,
        "a-grouper" => Who::Grouper,
        "a-bluerock" => Who::BlueRock,
        "a-wolfeel" => Who::WolfEel,
        "a-moray" => Who::Moray,
        "a-hermit" => Who::Hermit,
        _ => return None,
    };
    let a = if matches!(who, Who::Shark | Who::Hammerhead | Who::ReefShark) {
        &d.sharks.all.iter().find(|s| s.body.who == who)?.body
    } else {
        // the one with the most water round it, or the deepest bird
        d.life.all.iter().filter(|a| a.who == who).max_by(|a, b| if who == Who::Cormorant { b.at().y.total_cmp(&a.at().y) } else { d.site.room(a.at()).0.total_cmp(&d.site.room(b.at()).0) })?
    };
    let way = a.mover.way().0;
    let far = d.zoo.kind(who).long * a.size * if matches!(who, Who::Salmon | Who::Cormorant | Who::Lobster | Who::Crab | Who::Hermit | Who::Grouper) { 2.2 } else if who.is_fish() { 5.0 } else { 1.35 };
    let side = Vec3::Y.cross(way).normalize_or(Vec3::X);
    let at = a.at();
    if let Some(part) = part {
        if let Some(side) = part.strip_prefix("eye") {
            // into its left eye, or its right one; `eye+` from further off
            let (at, gaze, r) = a.eye(&d.zoo, side.contains('r'))?;
            let far = r * if side.contains('+') { 40.0 } else { 13.0 };
            let to = (gaze + way * 0.25 + Vec3::Y * 0.12).normalize();
            return Some((at + to * far, at, 22.0));
        }
        if part == "foot" && let Mover::Bird(b) = &a.mover {
            // the joint of a bird's left foot, from its own side
            let at = b.pose().joints[6].1;
            return Some((at + side * 0.36 + Vec3::Y * 0.05 - way * 0.05, at - way * 0.03, 30.0));
        }
        let below = part.ends_with('u');
        let at = a.spot(&d.zoo, part.trim_end_matches('u').parse().ok()?);
        let far = d.zoo.kind(who).long * a.size * 0.55;
        return Some((at + side * far * 0.9 + way * far * 0.35 + Vec3::Y * far * if below { -0.5 } else { 0.25 }, at, 40.0));
    }
    Some((at + side * far * 0.85 + way * far * 0.45 + Vec3::Y * far * 0.12, at, 50.0))
}

/// From the side of a dolphin that begins to leap: over the water, or under it.
fn leap_eye(d: &Dive, under: bool) -> Option<Eye> {
    let a = d.life.all.iter().filter(|a| a.leaps()).min_by(|a, b| a.at().distance(d.diver.at).total_cmp(&b.at().distance(d.diver.at)))?;
    let way = a.mover.way().0.with_y(0.0).normalize_or(Vec3::X);
    let mid = (a.at() + way * 8.0).with_y(d.site.sea(a.at().x, a.at().z, d.time));
    let at = mid + Vec3::Y.cross(way) * 7.0 + Vec3::Y * if under { -2.2 } else { 1.0 };
    Some(Eye { at, to: mid + Vec3::Y * if under { -1.0 } else { 0.5 }, up: Vec3::Y, fov: 50.0, wet: 0.0, under })
}

pub fn run(dir: &str, ask: &Ask<'_>) -> Result<(), Failure> {
    std::fs::create_dir_all(dir)?;
    let (device, queue) = shots::device()?;
    let (w, h) = ask.size.and_then(|s| s.split_once('x')).and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).unwrap_or((960u32, 540u32));
    let time = number(ask.time).unwrap_or(8.0);
    let t0 = Instant::now();
    let mut look = shots::look(device, queue, wgpu::TextureFormat::Rgba8Unorm);
    let mut d = Dive::new("Luca", 20_000, 1.0, point(ask.at).unwrap_or(Vec3::new(-6.0, -8.6, 14.0))).ok_or("no dive")?;
    println!("the dive took {:.1} s", t0.elapsed().as_secs_f32());
    d.dress(&mut look);
    println!("and the picture {:.1} s; {} rocks and corals", t0.elapsed().as_secs_f32(), d.site.stones.len());
    d.lamp = ask.lamp;
    let aim = point(ask.aim).unwrap_or(Vec3::new(0.35, -0.12, -1.0)).normalize();
    let effort = number(ask.effort).unwrap_or(1.0);
    let hands = Hands { go: Vec2::Y * effort.min(1.0), aim, sprint: effort > 1.0, ..Default::default() };
    let strip = number(ask.strip).unwrap_or(0.0);
    let hit = number(ask.hit).unwrap_or(1.4);
    let steps = (time * 120.0) as usize;
    let mut game = Eye { at: Vec3::ZERO, to: Vec3::Z, up: Vec3::Y, fov: 60.0, wet: 0.0, under: true };
    let t0 = Instant::now();
    // `--view leap` or `leap-under` waits for the first leap near the diver and shows it as a strip
    let leap = ask.view.filter(|v| v.starts_with("leap"));
    let mut seen: Option<(Eye, usize)> = None;
    for k in 0..steps {
        let left = (steps - k) as f32 * STEP;
        // it stays there until a spear has gone in; some glance off
        if ask.shark && (left > hit + 0.2 || ask.armed && d.stain().is_none()) {
            let me = d.diver.at + aim * 5.0;
            d.sharks.all[0].body.mover.put(me);
        }
        if ask.shark && !ask.armed && (left - hit).abs() < 0.5 * STEP {
            d.bitten(d.diver.at + d.diver.turn * Vec3::new(0.2, 0.1, 0.1), aim.cross(Vec3::Y), 1.0);
        }
        if let Some(ml) = number(ask.oil).filter(|_| k % 60 == 0) {
            d.spill(d.diver.at, ml * 1e-6);
        }
        d.step(&hands, &Buttons { draw: ask.armed, fire: ask.shark && ask.armed && left < hit + 0.5 * STEP && d.stain().is_none(), ..Default::default() });
        if k % 2 == 0 {
            game = d.camera(ask.armed, 2.0 * STEP);
        }
        if k % 4 == 3 {
            d.mix(&mut look, 4.0 * STEP);
        }
        for c in d.cues.drain(..) {
            if !matches!(c, Cue::Bubbles(_) | Cue::Ping(_)) {
                println!("{:.2} {c:?}", d.time);
            }
        }
        if let Some(name) = leap {
            if seen.is_none() {
                seen = leap_eye(&d, name.ends_with("under")).filter(|e| e.at.distance(d.diver.at) < 30.0).map(|e| (e, k));
            }
            if let Some((eye, from)) = seen {
                if (k - from) % 24 == 0 {
                    save(&mut look, &mut d, eye, (w, h), false, &format!("{dir}/{name}-{:03}.png", (k - from) * 100 / 120))?;
                }
                if k - from > 288 {
                    return Ok(());
                }
            }
        } else if left < strip && k % 15 == 0 {
            for name in ask.view.unwrap_or("game").split(',') {
                let eye = eye_of(&d, name, game).ok_or_else(|| format!("no view is called {name}"))?;
                save(&mut look, &mut d, eye, (w, h), ask.hud && name == "game", &format!("{dir}/{name}-{:06.2}.png", time - left))?;
            }
        }
    }
    println!("{:.2} ms a step", t0.elapsed().as_secs_f32() * 1000.0 / steps.max(1) as f32);
    println!("diver at {} going {}, said {:?}", d.diver.at, d.diver.vel, d.said);
    if strip > 0.0 {
        return Ok(());
    }
    if let Some(frames) = number(ask.bench) {
        // the size asked for, as the window would draw it
        let tex = look.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bench"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        look.clock = Some(Clock::new(&look.device, &look.queue));
        let mut all = Vec::new();
        let mut own = [0.0f32; 2];
        let mut parts: Vec<(&str, Vec<f32>)> = Vec::new();
        for _ in 0..frames as usize {
            let t0 = Instant::now();
            d.step(&hands, &Buttons::default());
            d.step(&hands, &Buttons::default());
            own[0] += t0.elapsed().as_secs_f32() * 1000.0 / frames;
            let eye = d.camera(false, 2.0 * STEP);
            d.mix(&mut look, 2.0 * STEP);
            d.draw(&mut look, &view, (w, h), eye, 2.0 * STEP);
            own[1] += t0.elapsed().as_secs_f32() * 1000.0 / frames;
            look.device.poll(wgpu::PollType::wait_indefinitely())?;
            all.push(t0.elapsed().as_secs_f32() * 1000.0);
            let mut now: Vec<(&str, f32)> = Vec::new();
            for (name, ms) in look.clock.as_ref().map_or(Vec::new(), |c| c.read(&look.device)) {
                match now.iter_mut().find(|p| p.0 == name) {
                    Some(p) => p.1 += ms,
                    None => now.push((name, ms)),
                }
            }
            for (name, ms) in now {
                match parts.iter_mut().find(|p| p.0 == name) {
                    Some(p) => p.1.push(ms),
                    None => parts.push((name, vec![ms])),
                }
            }
        }
        // the first ones still make things ready
        let mut all = all.split_off(all.len() / 4);
        all.sort_unstable_by(f32::total_cmp);
        println!("{w}x{h}, blood {}: {:.1} ms a frame in the middle, {:.1} for the slowest twentieth", d.stain().is_some(), all[all.len() / 2], all[all.len() * 19 / 20]);
        println!("  the processor: {:.1} ms to move, {:.1} to draw; the card: {}", own[0], own[1] - own[0], parts.iter_mut().map(|(n, ms)| { ms.sort_unstable_by(f32::total_cmp); format!("{n} {:.1}", ms[ms.len() / 2]) }).collect::<Vec<_>>().join(", "));
        if let Some(c) = &look.clock {
            println!("  thousands of triangles: {}", c.drawn.iter().map(|(n, k)| format!("{n} {}", k / 1000)).collect::<Vec<_>>().join(", "));
        }
        return Ok(());
    }
    for name in ask.view.unwrap_or("game").split(',') {
        let t0 = Instant::now();
        let eye = eye_of(&d, name, game).ok_or_else(|| format!("no view is called {name}"))?;
        save(&mut look, &mut d, eye, (w, h), ask.hud && name == "game", &format!("{dir}/{name}.png"))?;
        println!("{name}: {:.2} s", t0.elapsed().as_secs_f32());
    }
    Ok(())
}

fn eye_of(d: &Dive, name: &str, game: Eye) -> Option<Eye> {
    if name == "game" {
        return Some(game);
    }
    let (at, to, fov) = if let Some(far) = name.strip_prefix("b-") {
        // so many metres from the newest cloud of blood
        let (at, far) = (d.stain()?, far.parse::<f32>().ok()?);
        let side = (at - d.diver.at).cross(Vec3::Y).normalize_or(Vec3::X);
        (at + (side + Vec3::Y * 0.12) * far, at, 45.0)
    } else if let Some(far) = name.strip_prefix("o-") {
        // over the oil on the surface, or under it
        let (at, far) = (d.film()?, far.parse::<f32>().ok()?);
        (at + Vec3::new(0.75, 0.30, 0.5) * far, at, 45.0)
    } else if let Some(a) = beside(d, name) {
        a
    } else if name == "s-wreck" {
        let m = wreck::middle(&d.site);
        (m + Vec3::new(17.0, 4.5, 15.0), m + Vec3::Y * 1.5, 62.0)
    } else if name == "s-chest" {
        let c = d.finds.all.iter().find(|f| f.what == CHEST)?;
        (c.at + Vec3::new(1.6, 1.1, 1.6), c.at, 50.0)
    } else if name == "m-hand" || name == "m-nails" {
        let (h, r) = (d.figure.hand(), Quat::from_rotation_y(d.diver.ahead().x.atan2(d.diver.ahead().z)));
        let fov = if name == "m-nails" { 9.0 } else { 22.0 };
        let on = if name == "m-nails" { Vec3::new(-0.03, -0.03, -0.20) } else { Vec3::new(-0.01, -0.02, -0.145) };
        (h + r * Vec3::new(-0.34, 0.06, -0.24), h + r * on, fov)
    } else {
        let (_, at, to, fov) = VIEWS.iter().find(|v| v.0 == name)?;
        let (at, to) = (Vec3::from(*at), Vec3::from(*to));
        if name.starts_with("m-") {
            // seen from the diver: right, up, ahead
            let r = Quat::from_rotation_y(d.diver.ahead().x.atan2(d.diver.ahead().z));
            (d.diver.at + r * at, d.diver.at + r * to, *fov)
        } else {
            (at, to, *fov)
        }
    };
    let at = if at.y < 0.0 { d.site.over(at, 0.7) } else { at };
    Some(Eye { at, to, up: Vec3::Y, fov, wet: 0.0, under: at.y < d.site.sea(at.x, at.z, d.time) })
}

fn save(look: &mut Look, d: &mut Dive, eye: Eye, (w, h): (u32, u32), hud: bool, file: &str) -> Result<(), Failure> {
    let px = shots::shot(look, (2 * w, 2 * h), |look, v, size| {
        d.draw(look, v, size, eye, 0.0);
        if hud {
            let words = below::words(d, &eye, size.0 as f32 / size.1 as f32, false, true);
            Hud::new(&look.device, wgpu::TextureFormat::Rgba8Unorm).draw(&look.device, &look.queue, v, size, &Say::Dive(words));
        }
    })?;
    let big = image::RgbaImage::from_raw(2 * w, 2 * h, px).ok_or("the picture came back incomplete")?;
    image::imageops::thumbnail(&big, w, h).save(file)?;
    Ok(())
}
