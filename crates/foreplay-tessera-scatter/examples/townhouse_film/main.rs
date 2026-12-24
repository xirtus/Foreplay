// SPDX-License-Identifier: MPL-2.0
//! A time-lapse film: the townhouse street goes up brick by brick, is finished, hangs apart in
//! the air and is taken down again. The last picture runs into the first.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example townhouse_film -- [--frames A..B]
//!  [--every N] [--size WxH] [--samples S] [--sun PIXELS] [--sky PIXELS] [--out DIR]
//!  [--people 0|1] [--moves FILE] [--ending smash --smash DIR]`
//!
//! Writes `f0000.png` and so on (24 a second) and skips pictures that are there already.
//! `--moves` replaces how the main house comes apart, from second 15 on: 12 little-endian `f32`
//! for each piece and picture (rows of a 3x4 matrix), pieces in the order `house::build` lays
//! them. After its last picture the house stays as it lies.
//!
//! `--ending smash` is a film of its own that starts in the finished street: a wrecking ball
//! brings the main house down. `DIR` is what the example `townhouse_smash` of
//! `foreplay-hometown` wrote (use `--fps 48 --seconds 11`); the dust is worked out once and kept
//! in `DIR/dust`, 12 MB a picture.

#[path = "../townhouse/house.rs"]
#[allow(dead_code)]
mod house;
#[path = "../townhouse/gait.rs"]
mod gait;
#[path = "../townhouse/passers.rs"]
mod passers;
#[path = "../townhouse/render.rs"]
mod render;
mod dust;
mod smash;
mod stage;
mod timeline;

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use foreplay_tessera_scatter::{ScatterInstance, Sway, Wind, prototype_bounds};
use house::{House, Scene, Shared};
use render::{Quality, Renderer, Res, Sun, View, look};
use timeline::{DONE, ramp};

const FPS: f32 = 24.0;
const LENGTH: f32 = 24.0;
/// A moment when the whole street is finished and nothing has begun to come apart.
const STANDS: f32 = 14.5;
/// Length of the film that ends with the wrecking ball.
const SMASH: f32 = 10.75;
/// When the main house starts to come apart.
const APART: f32 = 15.0;

/// Film time, eye, x looked at, height in the middle of the picture, field of view.
const CAMERA: [(f32, [f32; 7]); 9] = [
    (0.0, [0.2, 6.6, 20.5, 3.2, 3.0, 48.0, 0.0]),
    (2.6, [0.9, 5.0, 16.5, 3.3, 2.9, 48.0, 0.0]),
    (4.9, [2.3, 3.5, 9.6, 3.4, 3.7, 48.0, 0.0]),
    (7.3, [4.6, 6.0, 14.0, 3.6, 6.2, 48.0, 0.0]),
    (10.0, [6.6, 8.6, 19.5, 3.6, 7.6, 49.0, 0.0]),
    (12.6, [5.6, 4.4, 22.0, 3.5, 6.9, 49.0, 0.0]),
    (15.0, [1.6, 3.6, 22.8, 3.4, 6.7, 49.0, 0.0]),
    (17.9, [-10.5, 6.0, 24.0, 3.6, 10.3, 53.0, 0.0]),
    (21.4, [-6.0, 7.0, 22.0, 3.1, 6.0, 49.0, 0.0]),
];

/// One smooth closed curve through the keys.
fn camera(t: f32) -> [f32; 7] {
    let n = CAMERA.len();
    let i = CAMERA.iter().rposition(|k| k.0 <= t).unwrap_or(0);
    let key = |j: isize| {
        let lap = j.div_euclid(n as isize);
        let k = CAMERA[j.rem_euclid(n as isize) as usize];
        (k.0 + lap as f32 * LENGTH, k.1)
    };
    let k = [-1, 0, 1, 2].map(|d| key(i as isize + d));
    let h = k[2].0 - k[1].0;
    let u = (t - k[1].0) / h;
    std::array::from_fn(|c| {
        let slope = |a: usize, b: usize| (k[b].1[c] - k[a].1[c]) / (k[b].0 - k[a].0);
        // no overshoot: flat where the direction turns
        let tangent = |a: usize| {
            let (p, q) = (slope(a - 1, a), slope(a, a + 1));
            if p * q <= 0.0 { 0.0 } else { 2.0 * p * q / (p + q) }
        };
        let (a, b) = (tangent(1) * h, tangent(2) * h);
        let (u2, u3) = (u * u, u * u * u);
        k[1].1[c] * (2.0 * u3 - 3.0 * u2 + 1.0) + a * (u3 - 2.0 * u2 + u) + k[2].1[c] * (3.0 * u2 - 2.0 * u3) + b * (u3 - u2)
    })
}

/// Clock of each house (main, left, right, pavement): time, pace against the film.
fn clocks(t: f32) -> [(f32, f32); 4] {
    // start, pace, start of the end, end of the end
    [(1.0, 1.0, 19.1, 22.9), (0.2, 1.0, 15.1, 18.8), (1.7, 1.04, 15.3, 19.6), (10.6, 1.0, 14.8, 16.4)].map(|(a, pace, b, c)| {
        if t < b {
            return ((t - a) * pace, pace);
        }
        let whole = if a > 9.0 { 2.6 } else { DONE };
        let back = whole / (c - b);
        (whole - (t - b) * back, back)
    })
}

/// The sun climbs from the left and passes over the street while it goes up, and goes back.
fn sun(t: f32) -> Sun {
    let s = if t < 14.0 { ramp(-3.0, 15.5, t) } else { ramp(-3.0, 15.5, 14.0) * (1.0 - ramp(15.0, 24.0, t)) + ramp(-3.0, 15.5, 0.0) * ramp(15.0, 24.0, t) };
    let mix = |a: f32, b: f32| a + (b - a) * s;
    let (turn, high) = (mix(-66.0, 50.0).to_radians(), (22.0 + 24.0 * (s * std::f32::consts::PI * 0.62).sin()).to_radians());
    Sun {
        dir: [turn.sin() * high.cos(), high.sin(), turn.cos() * high.cos()],
        color: [6.1, mix(4.2, 4.85), mix(2.65, 3.6)],
        drift: 0.9 * s,
    }
}

struct Args {
    q: Quality,
    out: PathBuf,
    frames: (usize, usize),
    every: usize,
    people: bool,
    moves: Option<PathBuf>,
    smash: Option<PathBuf>,
}

fn args() -> Res<Args> {
    let total = (LENGTH * FPS) as usize;
    let q = Quality { size: (1600, 900), samples: 2, sun_size: 4096, sky_views: 16, sky_size: 1024, sky_bias: 3.5 };
    let mut o = Args { q, out: "townhouse_film".into(), frames: (0, total), every: 1, people: true, moves: None, smash: None };
    let mut ending = String::from("apart");
    let mut last = None;
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let v = it.next().ok_or_else(|| format!("{k} needs a value"))?;
        match k.as_str() {
            "--size" => {
                let (w, h) = v.split_once('x').ok_or("--size WxH")?;
                o.q.size = (w.parse()?, h.parse()?);
            }
            "--samples" => o.q.samples = v.parse::<u32>()?.clamp(1, 4),
            "--sun" => o.q.sun_size = v.parse()?,
            "--sky" => o.q.sky_size = v.parse()?,
            "--out" => o.out = v.into(),
            "--every" => o.every = v.parse::<usize>()?.max(1),
            "--people" => o.people = v != "0",
            "--moves" => o.moves = Some(v.into()),
            "--frames" => {
                let (a, b) = v.split_once("..").ok_or("--frames A..B")?;
                o.frames.0 = a.parse()?;
                last = Some(b.parse::<usize>()?);
            }
            "--ending" => ending = v,
            "--smash" => o.smash = Some(v.into()),
            _ => return Err(format!("unknown option {k}").into()),
        }
    }
    let whole = match (ending.as_str(), &o.smash) {
        ("smash", None) => return Err("--ending smash needs --smash DIR".into()),
        ("smash", _) => (SMASH * FPS) as usize,
        ("apart", _) => {
            o.smash = None;
            total
        }
        _ => return Err("--ending apart or --ending smash".into()),
    };
    o.frames.1 = last.unwrap_or(whole).min(whole);
    std::fs::create_dir_all(&o.out)?;
    Ok(o)
}

fn main() -> Res<()> {
    let opt = args()?;
    let t0 = Instant::now();

    // ---- the street, as the still example lays it ----
    let mut s = Scene::default();
    let shared = Shared::new(&mut s);
    let main = House { x0: 0.0, modules: 21, bays: vec![1.32, 3.65, 5.98], door_bay: 1, up: 0.0, tint: 0.0, seed: 11 };
    let wide = main.width();
    let left = House { x0: -1.05 - 6.29, modules: 18, bays: vec![1.25, 3.145, 5.04], door_bay: 0, up: 0.3, tint: 1.0, seed: 500 };
    let right = House { x0: wide + 1.05, modules: 18, bays: vec![1.25, 3.145, 5.04], door_bay: 2, up: -0.45, tint: 2.0, seed: 900 };
    let houses = [main, left, right];
    let mut ranges = Vec::new();
    let mut dirt = Vec::new();
    for h in &houses {
        let (first, marks) = (s.instances.len(), s.streaks.len());
        house::build(&mut s, &shared, h)?;
        ranges.push(first..s.instances.len());
        dirt.push(marks..s.streaks.len());
    }
    let own = ranges[0].len();
    let plots: Vec<(f32, f32)> = houses.iter().map(|h| (h.x0 as f32, (h.x0 + h.width()) as f32)).collect();

    // ---- when each piece moves ----
    let (mut pieces, mut extra) = (Vec::new(), Vec::new());
    for (k, h) in houses.iter().enumerate() {
        let dy = stage::lie((plots[k].0 + plots[k].1) * 0.5);
        let (a, b) = (pieces.len(), extra.len());
        pieces.extend(timeline::house(&mut s, ranges[k].clone(), h, k, &mut extra));
        pieces[a..].iter_mut().chain(&mut extra[b..]).for_each(|p| timeline::lift(p, dy));
        s.streaks[dirt[k].clone()].iter_mut().for_each(|d| d[2] += dy);
    }
    let slices = extra.len();
    pieces.append(&mut extra);
    let mut sway = HashMap::new();
    stage::paving(&mut s, &[(-1.05, 0.0), (wide, wide + 1.05)], &mut pieces)?;
    stage::land(&mut s, &plots, &mut pieces, &mut sway)?;
    let cast = if opt.people { stage::people(&mut s, true, false)? } else { stage::Cast { people: Vec::new(), colours: "const PEOPLE = array<vec3f, 1>(vec3f(0.5));\n".into() } };
    let mut smash = opt.smash.as_ref().map(|d| smash::Smash::load(d, &mut s, own, &plots)).transpose()?;
    let crowd = if smash.is_some() && opt.people { stage::people(&mut s, true, true)?.people } else { Vec::new() };
    let still: Vec<bool> = pieces.iter().map(|p| matches!(p.how, timeline::Move::Still) && p.apart == bevy_math::Vec3::ZERO && !p.core).collect();
    let moving = still.iter().rposition(|s| !s).map_or(0, |i| i + 1);

    let picture = |t: f32, out: &mut Vec<ScatterInstance>| {
        let clock = clocks(t);
        let open = if t < 23.0 { ramp(APART, 17.6, t) } else { 0.0 };
        out.clear();
        out.extend(pieces.iter().map(|p| {
            let (now, pace) = clock[p.clock];
            p.at(now, pace, if p.clock == 0 { open } else { 0.0 }, t)
        }));
        for w in &cast.people {
            out.extend(w.at(t, &plots));
        }
    };
    let mut now = Vec::new();
    picture(0.0, &mut now);
    let mut room = vec![0u32; s.protos.len()];
    now.iter().for_each(|i| room[i.proto as usize] += 1);
    for w in &cast.people {
        w.shapes().for_each(|p| room[p as usize] = 1);
    }
    let mut more = Vec::new();
    if let Some(m) = &mut smash {
        for w in &crowd {
            w.shapes().for_each(|p| room[p as usize] = 1);
        }
        more = m.extra();
        smash::room(&mut room, &s.protos, &more);
        // out of sight until the cut
        more.iter_mut().for_each(timeline::hide);
        crowd.iter().for_each(|w| more.extend(w.at(0.0, &plots)));
        m.blow(opt.frames.1, sun(APART).dir.into())?;
    }
    let base = now.len();
    now.extend(&more);
    let moves: Option<Vec<u8>> = opt.moves.as_ref().map(std::fs::read).transpose()?;
    println!(
        "{} pieces in the houses ({own} in the main one), {slices} slices of mortar and boards, {} in all, {} shapes; ready in {:.1} s",
        ranges[2].end, now.len(), s.protos.len(), t0.elapsed().as_secs_f32()
    );

    // small pieces are left out of the coarse sky maps: what stands behind them keeps the light out
    let per_px = opt.q.size.1 as f32 / 900.0;
    for p in s.protos.iter_mut().filter(|p| matches!(p.material, house::mat::BRICK | house::mat::RUBBED | house::mat::SLATE | house::mat::SETT | stage::GRASS)) {
        let size = 2.0 * prototype_bounds(p).1;
        if let Some(l) = p.lods.last_mut() {
            l.min_px = 13.0 * size * per_px;
        }
        for k in (1..p.lods.len()).rev() {
            p.lods[k - 1].min_px = p.lods[k - 1].min_px.max(p.lods[k].min_px * 1.01);
        }
    }

    let material = format!("const SMASH = {};\n{}{}", smash.is_some(), cast.colours, include_str!("material.wgsl"));
    let mut r = Renderer::new(&s.protos, &now, &room, &material, opt.q)?;
    let sways: Vec<Sway> = (0..s.protos.len() as u32).map(|i| sway.get(&i).copied().unwrap_or_default()).collect();
    let calm = |k: f32| -> Vec<Sway> { sways.iter().map(|s| Sway { bend: s.bend * k, shake: s.shake * k }).collect() };

    let streaks = std::mem::take(&mut s.streaks);
    drop(s); // the shapes are on the GPU now

    let mut fresh = true;
    for f in (opt.frames.0..opt.frames.1).step_by(opt.every) {
        let file = opt.out.join(format!("f{f:04}.png"));
        if file.exists() {
            fresh = true;
            continue;
        }
        let clip = f as f32 / FPS;
        let fallen = smash.as_ref().filter(|_| clip >= smash::BEFORE - 1e-4);
        // the ball swings in a street where time has stopped for the builders
        let t = if smash.is_some() { smash::FROM + clip } else { clip };
        picture(if fallen.is_some() { STANDS } else { t }, &mut now);
        let mut dusty = 0.0;
        if let Some(m) = fallen {
            let at = m.when(clip);
            m.draw(at, &mut now[..own], &mut more)?;
            for (i, p) in pieces.iter().enumerate().skip(ranges[2].end).take(slices) {
                if p.clock == 0 {
                    timeline::hide(&mut now[i]);
                }
            }
            now[pieces.len()..base].iter_mut().for_each(timeline::hide);
            crowd.iter().for_each(|w| more.extend(w.at(t, &plots)));
            dusty = m.settled(clip);
            m.haze(&mut r, f)?;
        } else {
            more.iter_mut().for_each(timeline::hide);
        }
        now.extend(&more);
        if let Some(m) = moves.as_ref().filter(|_| t >= APART) {
            let size = own * 48;
            let k = (((t - APART) * FPS).round() as usize).min((m.len() / size).saturating_sub(1));
            for (i, row) in m.get(k * size..(k + 1) * size).ok_or("--moves: file is shorter than one picture")?.chunks_exact(48).enumerate() {
                let v: Vec<f32> = row.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                now[i].m = [0, 1, 2].map(|r| [v[4 * r], v[4 * r + 1], v[4 * r + 2], v[4 * r + 3]]);
            }
            for (i, p) in pieces.iter().enumerate().skip(ranges[2].end).take(slices) {
                if p.clock == 0 {
                    timeline::hide(&mut now[i]);
                }
            }
        }
        r.instances(0, &now[..moving])?;
        r.instances(pieces.len(), &now[pieces.len()..])?;
        // the wind drops where the film starts again, so that nothing jumps
        r.wind(Wind { velocity: [4.2, 1.2], time: t, gusts: 0.7, drift: [0.0; 2] }, &calm(ramp(0.0, 1.2, t).min(1.0 - ramp(22.8, 24.0, t))))?;
        let c = fallen.map_or_else(|| camera(t), |m| m.camera(clip));
        r.dusty = dusty;
        let tan = (c[5].to_radians() * 0.5).tan();
        let cam = look(opt.q.size, [c[0], c[1], c[2]], [c[3], c[1], 0.0], c[5], (c[4] - c[1]) / ((c[3] - c[0]).hypot(c[2]) * tan), 0.1, 220.0);
        let v = View { name: "film", cam, sun: ([3.8, 6.0, 1.0], 21.0), reach: 40.0, exposure: 0.70 };
        // a part of the sky's shadow maps is new in each picture
        let (img, ms) = r.frame(&v, &sun(if fallen.is_some() { STANDS } else { t }), &streaks, &now, |k| fresh || opt.every > 1 || k % (if smash.is_some() { 4 } else { 3 }) == f % (if smash.is_some() { 4 } else { 3 }) || fallen.is_some_and(|_| clip < smash::BEFORE + 1.5 / FPS))?;
        fresh = false;
        img.save(&file)?;
        println!("picture {f}: shadows {:.0} ms, picture {:.0} ms, {:.0} s so far", ms[0], ms[1], t0.elapsed().as_secs_f32());
    }
    Ok(())
}
