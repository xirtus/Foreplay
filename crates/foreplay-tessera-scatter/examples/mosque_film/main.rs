// SPDX-License-Identifier: MPL-2.0
//! A film of the Süleymaniye going up from its real pieces: footings, piers, arches, half domes,
//! the brick rings of the great dome, then lead, gilding, tiles and glass.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example mosque_film -- [--frames A..B] [--every N] [--size WxH]
//!  [--samples S] [--sun PIXELS] [--sky PIXELS] [--coarse 1] [--out DIR]`
//!
//! Writes `f0000.png` and so on, 24 a second, and skips pictures that are there already.

#[allow(dead_code)]
#[path = "../mosques/ground.rs"]
mod ground;
#[allow(dead_code)]
#[path = "../townhouse/house.rs"]
mod house;
#[allow(dead_code)]
#[path = "../golden_gate/land.rs"]
mod land;
mod order;
#[allow(dead_code)]
#[path = "../townhouse/render.rs"]
mod render;

use std::path::PathBuf;
use std::time::Instant;

use foreplay_polyamour::mosque_ottoman::suleymaniye_masonry;
use foreplay_polyamour::take_apart::{Blocks, cut};
use bevy_math::Vec3;
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex, prototype_bounds};
use house::Scene;
use order::{LENGTH, plan, smooth};
use render::{Quality, Renderer, Res, Sun, View, look};

const FPS: f32 = 24.0;

/// Film time, then the angle round the mosque (degrees from the court towards the west), distance and height of the
/// camera, height looked at, distance of the point looked at towards the court, field of view.
const CAMERA: [(f32, [f32; 6]); 6] = [
    (0.0, [-62.0, 78.0, 15.0, 4.0, 16.0, 46.0]),
    (6.0, [-46.0, 82.0, 24.0, 11.0, 14.0, 48.0]),
    (12.5, [-24.0, 78.0, 44.0, 29.0, 5.0, 48.0]),
    (18.5, [12.0, 80.0, 58.0, 36.0, 2.0, 47.0]),
    (24.0, [-20.0, 122.0, 58.0, 25.0, 12.0, 44.0]),
    (30.0, [-38.0, 158.0, 44.0, 23.0, 14.0, 40.0]),
];

/// A smooth curve through the keys that does not overshoot.
fn camera(t: f32) -> [f32; 6] {
    let n = CAMERA.len();
    let i = CAMERA.iter().rposition(|k| k.0 <= t).unwrap_or(0).min(n - 2);
    let h = CAMERA[i + 1].0 - CAMERA[i].0;
    let u = ((t - CAMERA[i].0) / h).clamp(0.0, 1.0);
    std::array::from_fn(|c| {
        let slope = |a: usize| (CAMERA[a + 1].1[c] - CAMERA[a].1[c]) / (CAMERA[a + 1].0 - CAMERA[a].0);
        let tangent = |a: usize| {
            if a == 0 || a == n - 1 {
                return 0.0;
            }
            let (p, q) = (slope(a - 1), slope(a));
            if p * q <= 0.0 { 0.0 } else { 2.0 * p * q / (p + q) }
        };
        let (a, b) = (tangent(i) * h, tangent(i + 1) * h);
        let (u2, u3) = (u * u, u * u * u);
        CAMERA[i].1[c] * (2.0 * u3 - 3.0 * u2 + 1.0) + a * (u3 - 2.0 * u2 + u) + CAMERA[i + 1].1[c] * (3.0 * u2 - 2.0 * u3) + b * (u3 - u2)
    })
}

/// The sun of one long day: low and golden at first, high while the domes close, warm again at the end.
fn sun(t: f32) -> Sun {
    let s = t / LENGTH;
    let turn = (-105.0 + 75.0 * s).to_radians();
    let high = 17.0 + 27.0 * (s * std::f32::consts::PI * 0.80).sin();
    let warm = 1.0 - smooth((high - 17.0) / 22.0);
    let high = high.to_radians();
    Sun { dir: [turn.sin() * high.cos(), high.sin(), turn.cos() * high.cos()], color: [5.7, 4.80 - 0.75 * warm, 3.95 - 1.75 * warm], drift: 0.8 * s }
}

struct Args {
    q: Quality,
    out: PathBuf,
    frames: (usize, usize),
    every: usize,
    coarse: bool,
}

fn args() -> Res<Args> {
    let whole = (LENGTH * FPS) as usize;
    let q = Quality { size: (1280, 720), samples: 2, sun_size: 4096, sky_views: 16, sky_size: 1024, sky_bias: 3.0 };
    let mut o = Args { q, out: "mosque_film".into(), frames: (0, whole), every: 1, coarse: false };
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
            "--coarse" => o.coarse = v != "0",
            "--frames" => {
                let (a, b) = v.split_once("..").ok_or("--frames A..B")?;
                o.frames = (a.parse()?, b.parse::<usize>()?.min(whole));
            }
            _ => return Err(format!("unknown option {k}").into()),
        }
    }
    std::fs::create_dir_all(&o.out)?;
    Ok(o)
}

/// Pixels under which a stone is drawn as a plain block.
const PLAIN: f32 = 16.0;

/// The plain blocks that stand in for stones only a few pixels large, which is most of the picture and all of the
/// soft shadows. All stones of a material share one shape, so that the card gets few orders instead of seventy
/// thousand. Returns the piece and its stand-in, whose matrix is taken from the piece.
fn far_blocks(s: &mut Scene, own: usize) -> Vec<(usize, u32, [Vec3; 2])> {
    let mut unit = ScatterLod::default();
    for a in 0..3 {
        for side in [-1.0f32, 1.0] {
            let mut axis = [Vec3::ZERO; 3];
            axis[0][a] = side;
            axis[1][(a + 1) % 3] = 1.0;
            axis[2] = axis[0].cross(axis[1]);
            let k = unit.vertices.len() as u32;
            for (x, y) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
                let q = axis[0] * 0.5 + axis[1] * x + axis[2] * y;
                unit.vertices.push(ScatterVertex { pos: q.to_array(), normal: axis[0].to_array(), uv: [x, y], aux: 0.0 });
            }
            unit.indices.extend([0, 1, 2, 0, 2, 3].map(|i| k + i));
        }
    }
    // draws nothing while the stone itself is large enough to be seen
    let speck = ScatterLod { min_px: PLAIN, vertices: unit.vertices.clone(), indices: vec![0, 0, 0] };
    let first = s.protos.len();
    let mut kinds: Vec<u32> = Vec::new();
    let mut stand: Vec<Option<(u32, [Vec3; 2])>> = Vec::with_capacity(first);
    let mut uses = vec![0u32; first];
    s.instances[..own].iter().for_each(|i| uses[i.proto as usize] += 1);
    for (p, uses) in s.protos.iter_mut().zip(uses) {
        let l = &p.lods[0];
        let at = |i: u32| Vec3::from(l.vertices[i as usize].pos);
        let (lo, hi) = l.vertices.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), v| (a.min(v.pos.into()), b.max(v.pos.into())));
        let size = hi - lo;
        let volume: f32 = l.indices.as_chunks::<3>().0.iter().map(|t| at(t[0]).dot(at(t[1]).cross(at(t[2]))) / 6.0).sum();
        let filled = volume / (size.x * size.y * size.z).max(1e-9);
        if uses > 7 && l.indices.len() <= 36 {
            // the bricks of the domes are simple enough
            stand.push(None);
            continue;
        }
        if filled < 0.90 {
            // sheets and carving: gone where they are a speck
            p.lods[0].min_px = if filled < 0.42 { 2.5 } else { 1.5 };
            stand.push(None);
            continue;
        }
        let radius = 2.0 * prototype_bounds(p).1;
        // both change places at the same distance
        let square = filled > 0.97 && l.indices.len() <= 180;
        p.lods[0].min_px = if square { 1.0e9 } else { PLAIN * radius / (size.max_element() * 3f32.sqrt()) };
        let k = kinds.iter().position(|m| *m == p.material).unwrap_or_else(|| {
            kinds.push(p.material);
            kinds.len() - 1
        });
        stand.push(Some(((first + 2 * k + usize::from(square)) as u32, [(lo + hi) * 0.5, size])));
    }
    // one kind that waits until its stone is small, one for stones that are plain blocks anyway
    s.protos.extend(kinds.iter().flat_map(|m| [vec![speck.clone(), unit.clone()], vec![unit.clone()]].map(|lods| ScatterPrototype { lods, material: *m, two_sided: false })));
    (0..own).filter_map(|i| stand[s.instances[i].proto as usize].map(|(p, b)| (i, p, b))).collect()
}

/// The plain block for a piece where that is now.
fn plain(o: &ScatterInstance, proto: u32, [mid, size]: [Vec3; 2]) -> ScatterInstance {
    let m = o.m.map(|r| [r[0] * size.x, r[1] * size.y, r[2] * size.z, r[0] * mid.x + r[1] * mid.y + r[2] * mid.z + r[3]]);
    ScatterInstance { m, proto, ..*o }
}

fn main() -> Res<()> {
    let opt = args()?;
    let t0 = Instant::now();
    // read at run time, so that a look can be changed without building again
    let shader = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/mosques/material.wgsl"))?;
    let (blocks, size) = if opt.coarse { (Blocks::coarse(), 2.0) } else { (Blocks::default(), 1.0) };
    let spec = Default::default();
    let model = cut(&suleymaniye_masonry(&spec, size)?, &blocks);
    let mut s = Scene::default();
    s.model(&model, ground::material);
    let pieces = plan(&model, &spec);
    let own = s.instances.len();
    let blocks = far_blocks(&mut s, own);
    println!("{} pieces have a plain block for far away", blocks.len());
    ground::hill(&mut s)?;
    println!("{own} pieces, {} shapes, {} in the scene; ready in {:.1} s", model.shapes.len(), s.instances.len(), t0.elapsed().as_secs_f32());
    drop(model);

    let first = s.instances.len();
    for (i, p, b) in &blocks {
        let far = plain(&s.instances[*i], *p, *b);
        s.instances.push(far);
    }
    let home = s.instances.clone();
    let mut now: Vec<ScatterInstance> = home.clone();
    let mut r = Renderer::new(&s.protos, &home, &[], &shader, opt.q)?;
    // the shader does its own haze
    r.distance_haze(0.0);
    drop(s);
    println!("on the card after {:.1} s", t0.elapsed().as_secs_f32());

    let mut fresh = true;
    for f in (opt.frames.0..opt.frames.1).step_by(opt.every) {
        let file = opt.out.join(format!("f{f:04}.png"));
        if file.exists() {
            fresh = true;
            continue;
        }
        let t = f as f32 / FPS;
        for (o, (p, h)) in now.iter_mut().zip(pieces.iter().zip(&home)) {
            *o = p.at(h, t);
        }
        for (k, (i, p, b)) in blocks.iter().enumerate() {
            now[first + k] = plain(&now[*i], *p, *b);
        }
        r.instances(0, &now[..own])?;
        r.instances(first, &now[first..])?;
        let [turn, far, eye, up, ahead, fov] = camera(t);
        let a = turn.to_radians();
        let target = [0.0, up, ahead];
        let cam = look(opt.q.size, [a.sin() * far, eye, ahead + a.cos() * far], target, fov, 0.0, 0.5, 5000.0);
        let (centre, radius) = ([0.0, 14.0, 20.0], 92.0);
        let reach = radius * 1.6;
        let lights = [[0.0, 0.0007, 0.0, 40.0], [reach, reach, radius * 1.12, 0.0]];
        let v = View { name: "film", cam, sun: (centre, radius), reach, exposure: 0.44 };
        // a part of the sky's shadow maps is new in each picture
        let (img, ms) = r.frame(&v, &sun(t), &lights, &now, |k| fresh || opt.every > 1 || k % 4 == f % 4)?;
        fresh = false;
        img.save(&file)?;
        println!("picture {f}: shadows {:.0} ms, picture {:.0} ms, {:.0} s so far", ms[0], ms[1], t0.elapsed().as_secs_f32());
    }
    Ok(())
}
