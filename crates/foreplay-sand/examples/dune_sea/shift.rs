// SPDX-License-Identifier: MPL-2.0
//! Someone walks a rim of sand while all the mountains round them wander. Near them the wind only
//! rubs out their trail; from some hundred metres off the dunes run like slow waves. On the way they
//! step off the rim into loose sand, go in deep and work themselves out again.

use bevy_math::Vec3;
use foreplay_sand::dunes::render::{Desert, Eye, Mood, NAMIB, Sky, Things};
use foreplay_sand::dunes::ripples::Ripples;
use foreplay_sand::dunes::{Blow, Dunes, Edge, Tread, Wader};

use crate::camp::{Moment, Res, Walker};
use crate::land::Land;
use crate::{Args, FORMAT, Gpu, picture};

const LONG: f32 = 13.5;
/// Steps of the dunes in each second of film.
const HASTE: f32 = 72.0;

/// Every second cell of the field: the film moves it all, many times over.
fn coarser(d: &Dunes) -> Dunes {
    let n = d.side() / 2;
    let mut o = Dunes::new(n, d.cell() * 2.0);
    for i in 0..n * n {
        let k = i / n * 2 * d.side() + i % n * 2;
        let four = |a: &[f32]| (a[k] + a[k + 1] + a[k + d.side()] + a[k + d.side() + 1]) * 0.25;
        (o.sand[i], o.slid[i]) = (four(&d.sand), four(&d.slid));
    }
    o
}

pub fn film(g: &Gpu, a: &Args, land: &Land, ripples: &Ripples) -> Res<()> {
    let mut sea = coarser(&land.dunes);
    let wind = Blow { toward: 0.0, speed: 0.5 };
    sea.blow(wind, sea.longest_step(wind));
    let start = land.ridge(48.0);
    let line: Vec<[f32; 2]> = land.line(start, 6.0).iter().skip(1).rev().chain(&land.line(start, -50.0)).map(|p| [p[0] - land.corner[0], p[1] - land.corner[1]]).collect();
    let (n, cell) = (1024, 0.05);
    let (lo, hi) = line.iter().fold((f32::MAX, f32::MIN), |(l, h), p| (l.min(p[0]), h.max(p[0])));
    let corner = [(lo + hi) * 0.5 - 25.6, line[line.len() - 1][1] + 2.0];
    let mut edge = Edge::sharpen(&sea, &line, corner, n, cell);
    let top = edge.along(&line);
    let lee = 2.2;
    // where the loose bed beside the rim is deepest, a few metres on
    let soft = (28..32).max_by(|&i, &j| sea.bed(top[i][0] + lee, top[i][1]).rest().total_cmp(&sea.bed(top[j][0] + lee, top[j][1]).rest())).unwrap_or(15);
    println!("soft place: {:.2} m deep at {soft} m", sea.bed(top[soft][0] + lee, top[soft][1]).rest());
    // the feet keep a hand to the windward side, where it is packed
    let rim = |k: usize| [top[k][0] - 0.18, top[k][1]];
    let mut who = Wader::new(rim(24));
    let mut walker = Walker::new("Nova", [0.035, 0.07, 0.42], [0.80, 0.30, 0.03])?;
    let here = |p: [f32; 2]| Vec3::new(p[0] + land.corner[0], 0.0, p[1] + land.corner[1]);
    let first = here(top[25]) + Vec3::Y * edge.height(top[25][0], top[25][1]);
    let mut d = Desert::new(&g.device, &g.queue, FORMAT, a.samples, sea.side(), n, ripples, &Things::default(), first, 16.0);
    d.set_sky(&g.queue, &Sky { up: 0.42, around: 2.95, dust: 0.9 });
    let (mut next, mut slipped, mut beat, mut moved) = (25, false, 0.0, 0.0);
    // the ones they made before the film begins
    let made: Vec<Tread> = (0..13).map(|k| {
        let far = 15.2 + k as f32 * 0.68;
        let (i, f) = (far as usize, far.fract());
        let u = [top[i + 1][0] - top[i][0], top[i + 1][1] - top[i][1]];
        let l = u[0].hypot(u[1]);
        let side = if k % 2 == 0 { 0.11 } else { -0.11 } + 0.14;
        Tread { at: [top[i][0] + u[0] * f - u[1] / l * side, top[i][1] + u[1] * f + u[0] / l * side], toward: [u[0] / l, u[1] / l], deep: 0.11 }
    }).collect();
    for t in made {
        edge.wear(wind, 0.5, 26.0);
        edge.tread(&[t]);
    }
    let mut look = who.at;
    let (mut halt, mut yaw) = (0.0f32, std::f32::consts::PI);
    let mut spent = [0.0f32; 4];
    let frames = (LONG * a.rate) as usize;
    let dt = 1.0 / a.rate;
    let clock = std::time::Instant::now();
    for k in 0..frames {
        let watch = std::time::Instant::now();
        // the walk
        let mut feet = Vec::new();
        for _ in 0..4 {
            let near = |p: [f32; 2]| (p[0] - who.at[0]).hypot(p[1] - who.at[1]);
            let mut goal = rim(next);
            if next == soft && !slipped {
                goal = [goal[0] + lee, goal[1]];
            }
            if near(goal) < 0.45 && next + 1 < top.len() {
                if next == soft {
                    // stands there, and goes down
                    (slipped, halt) = (true, 2.4);
                }
                next += 1;
                goal = rim(next);
            }
            let l = near(goal).max(1e-3);
            let was = who.at;
            halt -= dt * 0.25;
            let pace = if halt > 0.0 { 0.0 } else { 1.25 };
            let went = who.walk(&sea, [(goal[0] - who.at[0]) / l * pace, (goal[1] - who.at[1]) / l * pace], dt * 0.25);
            let step = (who.at[0] - was[0]).hypot(who.at[1] - was[1]);
            beat += step / 1.40 * 1.05 * if who.down > 0.3 { 1.8 } else { 1.0 };
            if who.down > 0.22 {
                edge.wade(was, who.at, who.down);
            }
            if let Some(at) = went.foot.filter(|_| who.down < 0.35) {
                feet.push(Tread { at, toward: [who.facing.cos(), who.facing.sin()], deep: 0.09 + who.down.min(0.12) });
            }
        }
        if !feet.is_empty() {
            edge.tread(&feet);
        }
        if who.down > 0.22 {
            edge.settle(8);
        }
        edge.wear(wind, dt, 26.0);
        spent[0] += watch.elapsed().as_secs_f32();
        // the mountains
        sea.steady_round(who.at[0], who.at[1], 48.0, 125.0, 0.0);
        moved += HASTE * dt;
        while moved >= 1.0 {
            moved -= 1.0;
            let w = Blow { toward: 0.35 * (k as f32 * 0.02).sin(), ..wind };
            sea.blow(w, sea.longest_step(w));
        }
        spent[1] += watch.elapsed().as_secs_f32();
        let rest = 1.0 - (-dt * 1.6f32).exp();
        look = [look[0] + (who.at[0] - look[0]) * rest, look[1] + (who.at[1] - look[1]) * rest];
        let t = k as f32 * dt;
        let gust = 1.0 + 0.35 * (t * 1.7).sin() + 0.2 * (t * 4.1).sin();
        let feet = here(who.at) + Vec3::Y * edge.height(who.at[0], who.at[1]);
        let own = Vec3::new(who.facing.cos(), 0.0, who.facing.sin()) * who.speed;
        let mut things = Things::default();
        let to = who.facing.cos().atan2(who.facing.sin());
        yaw += ((to - yaw + 9.424_778).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI) * (1.0 - (-dt * 5.0).exp());
        walker.show(&mut things, &Moment { beat, yaw, feet, down: who.down, wind: Vec3::X * 7.5 * gust - own, dt })?;
        spent[2] += watch.elapsed().as_secs_f32();
        if k % a.every != 0 {
            continue;
        }
        d.set_things(&g.device, &things);
        d.set_dunes(&g.queue, &sea, land.corner, wind);
        d.set_drift(&g.queue, &edge.dunes, [land.corner[0] + corner[0], land.corner[1] + corner[1]], Edge::LEVEL);
        // from behind and above, on the side the wind comes from
        let s = here(look) + Vec3::Y * edge.height(look[0], look[1]);
        let (back, side) = (6.2 - 0.05 * t, -2.6 - 0.10 * t);
        let eye = Eye { at: s + Vec3::new(side, 2.5, back), to: s + Vec3::new(1.5, 0.2, -9.0), fov: 52.0 };
        let mood = Mood { exposure: 0.85, blowing: 0.55 * gust, flap: 0.6, dusty: 0.05, sand: NAMIB, haze: 0.00008, time: t, sand_gone: t * 8.0, ripples_gone: t * 0.02, ..Default::default() };
        picture(g, &mut d, a.size, &eye, &mood)?.save(a.out.join(format!("shift_{k:04}.png")))?;
        spent[3] += watch.elapsed().as_secs_f32();
        println!("{spent:.1?} {k}/{frames} {:.0} s, {:.2} m deep, {:.2} m/s, at {}", clock.elapsed().as_secs_f32(), who.down, who.speed, next);
    }
    Ok(())
}
