// SPDX-License-Identifier: MPL-2.0
//! Someone walks along the knife edge of a high dune, and their feet break it.

use bevy_math::Vec3;
use foreplay_people::Motion;
use foreplay_sand::dunes::render::{Desert, Eye, Mood, NAMIB, Sky, Things};
use foreplay_sand::dunes::ripples::Ripples;
use foreplay_sand::dunes::{Blow, Edge, Tread};

use crate::camp::{self, Res, Traveller};
use crate::land::Land;
use crate::{Args, FORMAT, Gpu, picture};

const STEP: f32 = 0.66;

pub fn walk(g: &Gpu, a: &Args, land: &Land, ripples: &Ripples) -> Res<()> {
    let t = std::time::Instant::now();
    let start = land.ridge(48.0);
    let (behind, ahead) = (land.line(start, 6.0), land.line(start, -50.0));
    let line: Vec<[f32; 2]> = behind.iter().skip(1).rev().chain(&ahead).map(|p| [p[0] - land.corner[0], p[1] - land.corner[1]]).collect();
    let (n, cell) = (1024, 0.05);
    let (lo, hi) = line.iter().fold((f32::MAX, f32::MIN), |(l, h), p| (l.min(p[0]), h.max(p[0])));
    let corner = [(lo + hi) * 0.5 - 25.6, line[line.len() - 1][1] + 2.0];
    let mut edge = Edge::sharpen(&land.dunes, &line, corner, n, cell);
    let top = edge.along(&line);
    // one foot after the other, just over the edge on the steep side
    let far = 17.0;
    let mut steps = Vec::new();
    let (mut run, mut next, mut left) = (0.0, 0.3, false);
    for k in 1..top.len() {
        let (p, q) = (top[k - 1], top[k]);
        let d = [q[0] - p[0], q[1] - p[1]];
        let l = d[0].hypot(d[1]).max(1e-3);
        let u = [d[0] / l, d[1] / l];
        while next < run + l && next < far {
            let f = (next - run) / l;
            let wobble = (next * 7.3).sin();
            let side = 0.20 + 0.05 * (next * 0.9).sin() + if left { -0.12 } else { 0.12 } + 0.03 * wobble;
            // +X is the steep side; the way is towards -Z
            steps.push(Tread { at: [p[0] + d[0] * f - u[1] * side, p[1] + d[1] * f + u[0] * side], toward: u, deep: 0.115 + 0.025 * wobble });
            next += STEP * (1.0 + 0.08 * (next * 3.1).sin());
            left = !left;
        }
        run += l;
    }
    edge.tread(&steps);
    println!("{} footprints on a sharp edge in {:.1} s", steps.len(), t.elapsed().as_secs_f32());
    let here = |p: [f32; 2]| [p[0] + land.corner[0], p[1] + land.corner[1]];
    let ground = |x: f32, z: f32| edge.height(x - land.corner[0], z - land.corner[1]);
    let last = &steps[steps.len() - 1];
    let at = here(last.at);
    let mut things = Things::default();
    camp::people(&mut things, &ground, &[Traveller { name: "Nova", at, yaw: last.toward[0].atan2(last.toward[1]), cloak: [0.035, 0.07, 0.42], scarf: [0.80, 0.30, 0.03], motion: Motion::Walk, wind: 6.0 }])?;
    let mut d = Desert::new(&g.device, &g.queue, FORMAT, a.samples, land.dunes.side(), n, ripples, &things, Vec3::new(at[0], ground(at[0], at[1]), at[1]), 14.0);
    // the sun stands on the side the wind comes from: the other flank is all shade
    d.set_sky(&g.queue, &Sky { up: 0.42, around: 2.95, dust: 0.7 });
    d.set_dunes(&g.queue, &land.dunes, land.corner, Blow { toward: 0.0, speed: 0.5 });
    d.set_drift(&g.queue, &edge.dunes, here(edge.corner), Edge::LEVEL);
    let (p, q) = (here(top[3]), here(top[22]));
    let eye = Eye { at: Vec3::new(p[0] + 0.25, ground(p[0], p[1]) + 2.5, p[1]), to: Vec3::new(q[0], ground(q[0], q[1]) + 1.0, q[1]), fov: 58.0 };
    let mood = Mood { exposure: 0.85, blowing: 0.12, flap: 0.5, dusty: 0.05, sand: NAMIB, haze: 0.00006, ..Default::default() };
    picture(g, &mut d, a.size, &eye, &mood)?.save(a.out.join("edge.png"))?;
    println!("edge: {:.1} s", t.elapsed().as_secs_f32());
    Ok(())
}
