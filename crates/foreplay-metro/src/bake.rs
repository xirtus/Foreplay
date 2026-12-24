// SPDX-License-Identifier: MPL-2.0
//! Works out the light of a level with the path tracer and keeps it for the game: boxes of
//! measured light, and small all-round pictures for whatever is shiny.

use crate::level::{Gauge, Level, Scene};
use crate::render::{Day, Stage};
use bevy_math::Vec3;
use rayon::prelude::*;

/// The sky of the level.
#[must_use]
pub fn dusk() -> Day {
    Day::dusk(Vec3::new(-0.9, 0.06, 0.25))
}

/// How much work goes into the light.
#[derive(Clone, Copy, Debug)]
pub struct Care {
    pub rays: u32,
    pub mirror: u32,
    pub looks: u32,
}

impl Care {
    pub const FULL: Self = Self { rays: 64, mirror: 128, looks: 10 };
    /// For trying things out: the light is blotchy.
    pub const QUICK: Self = Self { rays: 12, mirror: 32, looks: 4 };
}

/// Light at one point: twelve half floats, then whether it was measured.
pub type Probe = [u32; 8];

#[derive(Clone, Debug, Default)]
pub struct Light {
    /// Of all gauges, one after another; X runs fastest, then Y.
    pub probes: Vec<Probe>,
    /// Where each gauge's begin.
    pub starts: Vec<u32>,
    /// Points along an edge of a mirror picture.
    pub side: u32,
    /// Mirror pictures: six faces each, +X -X +Y -Y +Z -Z, linear light.
    pub mirrors: Vec<[f32; 3]>,
}

fn half(x: f32) -> u32 {
    let b = x.clamp(-65000.0, 65000.0).to_bits();
    let (sign, exp, man) = ((b >> 16) & 0x8000, ((b >> 23) & 0xff) as i32 - 112, (b >> 13) & 0x3ff);
    if exp <= 0 { sign } else { sign | (exp.min(30) as u32) << 10 | man }
}

fn pack(c: Option<[Vec3; 4]>) -> Probe {
    let mut out = [0; 8];
    if let Some(c) = c {
        let all: Vec<f32> = c.iter().flat_map(|v| v.to_array()).collect();
        for (k, q) in all.chunks_exact(2).enumerate() {
            out[k] = half(q[0]) | half(q[1]) << 16;
        }
        out[6] = 1;
    }
    out
}

/// Direction through a point of a cube picture's face, in the usual order of the graphics card.
#[must_use]
pub fn cube_way(face: usize, u: f32, v: f32) -> Vec3 {
    let (a, b) = (2.0 * u - 1.0, 2.0 * v - 1.0);
    match face {
        0 => Vec3::new(1.0, -b, -a),
        1 => Vec3::new(-1.0, -b, a),
        2 => Vec3::new(a, 1.0, b),
        3 => Vec3::new(a, -1.0, -b),
        4 => Vec3::new(a, -b, 1.0),
        _ => Vec3::new(-a, -b, -1.0),
    }.normalize()
}

fn measure(stage: &Stage, g: &Gauge, care: Care) -> Vec<Probe> {
    let [nx, ny, nz] = g.count().map(|n| n as usize);
    let raw: Vec<Option<[Vec3; 4]>> = (0..nx * ny * nz).into_par_iter().map(|i| {
        let q = bevy_math::DVec3::new((i % nx) as f64, (i / nx % ny) as f64, (i / nx / ny) as f64) * g.step;
        stage.gauge(g.at.out(q).as_vec3(), care.rays, i as u32)
    }).collect();
    let around = |i: usize| {
        let (x, y, z) = ((i % nx) as i64, (i / nx % ny) as i64, (i / nx / ny) as i64);
        [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)].into_iter().filter_map(move |(a, b, c)| {
            let q = (x + a, y + b, z + c);
            (q.0 >= 0 && q.1 >= 0 && q.2 >= 0 && q.0 < nx as i64 && q.1 < ny as i64 && q.2 < nz as i64).then(|| (q.0 + nx as i64 * (q.1 + ny as i64 * q.2)) as usize)
        })
    };
    let mean = |from: &[Option<[Vec3; 4]>], i: usize, own: f32| {
        let mut sum = [Vec3::ZERO; 4];
        let mut n = 0.0;
        let mut add = |c: &[Vec3; 4], k: f32| {
            sum.iter_mut().zip(c).for_each(|(s, c)| *s += *c * k);
            n += k;
        };
        if let Some(c) = &from[i] {
            add(c, own);
        }
        around(i).filter_map(|j| from[j].as_ref()).for_each(|c| add(c, 1.0));
        (n > 0.0).then(|| sum.map(|s| s / n))
    };
    // a point far brighter than all round it has met a lamp by chance: no brighter than twice them
    let raw: Vec<_> = (0..raw.len()).into_par_iter().map(|i| {
        let most = around(i).filter_map(|j| raw[j].as_ref()).map(|c| c[0].max_element()).fold(0.0, f32::max);
        raw[i].map(|c| if most > 0.0 && c[0].max_element() > most * 2.0 { c.map(|v| v * (most * 2.0 / c[0].max_element())) } else { c })
    }).collect();
    // hollows behind a vault or under a stair are dark: what lies before them must not be read from there
    let raw: Vec<_> = (0..raw.len()).into_par_iter().map(|i| {
        let most = around(i).filter_map(|j| raw[j].as_ref()).map(|c| c[0].max_element()).fold(0.0, f32::max);
        raw[i].filter(|c| c[0].max_element() >= most * 0.04)
    }).collect();
    // even out the grain a little, then lend light to points that lie inside things
    let even: Vec<_> = (0..raw.len()).into_par_iter().map(|i| raw[i].and_then(|_| mean(&raw, i, 5.0))).collect();
    let mut full = even;
    for _ in 0..4 {
        full = (0..full.len()).into_par_iter().map(|i| full[i].or_else(|| mean(&full, i, 0.0))).collect();
    }
    full.into_iter().map(pack).collect()
}

/// Works out all the light. `tell` hears what is being done, and how far along it is (0 to 1).
#[must_use]
pub fn bake(level: &Level, care: Care, mut tell: impl FnMut(&str, f32)) -> Light {
    let day = dusk();
    let size = |g: &Gauge| g.count().iter().map(|n| *n as usize).product::<usize>();
    let whole: usize = level.gauges.iter().map(size).sum::<usize>() + level.mirrors.len() * (care.mirror * care.mirror) as usize;
    let mut done = 0;
    let mut out = Light { side: care.mirror, starts: vec![0; level.gauges.len()], ..Light::default() };
    let n = care.mirror as usize;
    out.mirrors = vec![[0.0; 3]; level.mirrors.len() * n * n * 6];
    for (k, Scene { works, night }) in level.scenes.iter().enumerate() {
        tell("Working out the light", done as f32 / whole as f32);
        let stage = Stage::new(works, night.then_some(day));
        for (i, g) in level.gauges.iter().enumerate().filter(|(_, g)| g.scene == k) {
            out.starts[i] = out.probes.len() as u32;
            out.probes.extend(measure(&stage, g, care));
            done += size(g);
            tell("Working out the light", done as f32 / whole as f32);
        }
        for (i, m) in level.mirrors.iter().enumerate().filter(|(_, m)| m.scene == k) {
            let at = m.axes.out(m.at).as_vec3();
            let turn = m.axes.turn.as_mat3();
            let first = i * n * n * 6;
            out.mirrors[first..first + n * n * 6].par_iter_mut().enumerate().for_each(|(q, c)| {
                let (u, v) = (((q % n) as f32 + 0.5) / n as f32, ((q / n % n) as f32 + 0.5) / n as f32);
                *c = stage.look(at, turn * cube_way(q / n / n, u, v), 2.0 / n as f32, care.looks, q as u32).to_array();
            });
            done += n * n;
            tell("Working out the reflections", done as f32 / whole as f32);
        }
    }
    out
}
