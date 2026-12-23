// SPDX-License-Identifier: MPL-2.0
//! Meshes of the lawn, the road and the grass.

use super::up;
use crate::ground::{FAR, Ground, ROAD};
use bevy_math::{Vec2, Vec3};
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};

/// Materials that are not parts, as the shader knows them.
pub const LAWN: u32 = 100;
pub const ASPHALT: u32 = 101;
pub const GRASS: u32 = 102;

/// Grid lines, close together near `lo`..`hi` and further apart away from it.
fn lines(lo: f32, hi: f32, near: f32) -> Vec<f32> {
    let mut v = Vec::new();
    let (mut x, mut step) = (hi, near);
    while x < FAR {
        v.push(x);
        x += step;
        if x > hi + 12.0 {
            step = (step * 1.12).min(9.0);
        }
    }
    v.push(FAR);
    (x, step) = (lo, near);
    while x > -FAR {
        v.push(x);
        x -= step;
        if x < lo - 12.0 {
            step = (step * 1.12).min(9.0);
        }
    }
    v.push(-FAR);
    let n = ((hi - lo) / near).ceil() as i32;
    v.extend((1..n).map(|k| lo + (hi - lo) * k as f32 / n as f32));
    v.sort_by(f32::total_cmp);
    v
}

fn sheet(g: &Ground, xs: &[f32], ys: &[f32], keep: impl Fn(f32) -> bool) -> ScatterLod {
    let mut m = ScatterLod::default();
    for &y in ys {
        for &x in xs {
            m.vertices.push(ScatterVertex { pos: up(Vec3::new(x, y, g.height(x, y))).into(), normal: up(g.normal(x, y)).into(), uv: [0.0; 2], aux: 1.0 });
        }
    }
    let w = xs.len();
    for j in 0..ys.len() - 1 {
        if !keep((ys[j] + ys[j + 1]) * 0.5) {
            continue;
        }
        for i in 0..w - 1 {
            let a = (j * w + i) as u32;
            let b = a + w as u32;
            m.indices.extend([a, a + 1, b + 1, a, b + 1, b]);
        }
    }
    m
}

/// A tuft of `blades` bent blades about 1 unit high.
fn tuft(blades: u32, joints: u32, wide: f32, seed: u32) -> ScatterLod {
    let mut m = ScatterLod::default();
    let r = |k: u32| crate::render::land::unit(seed * 977 + k);
    for b in 0..blades {
        let turn = r(b * 7) * std::f32::consts::TAU;
        let out = Vec3::new(turn.cos(), 0.0, turn.sin());
        let across = Vec3::new(-turn.sin(), 0.0, turn.cos());
        let a = r(b * 7 + 1) * std::f32::consts::TAU;
        let foot = Vec3::new(a.cos(), 0.0, a.sin()) * r(b * 7 + 2).sqrt() * 0.8;
        let (tall, lean) = (0.55 + 0.45 * r(b * 7 + 3), 0.15 + 0.7 * r(b * 7 + 4));
        let first = m.vertices.len() as u32;
        for j in 0..=joints {
            let t = j as f32 / joints as f32;
            let p = foot + out * lean * t * t * tall + Vec3::Y * tall * (t - 0.25 * lean * t * t);
            let n = (Vec3::Y * 0.8 + out * 0.5 * (1.0 - t)).normalize();
            let w = wide * (1.0 - t * 0.92);
            for side in [-1.0, 1.0] {
                m.vertices.push(ScatterVertex { pos: (p + across * w * side).into(), normal: n.into(), uv: [0.0; 2], aux: t });
            }
        }
        for j in 0..joints {
            let k = first + 2 * j;
            m.indices.extend([k, k + 1, k + 3, k, k + 3, k + 2]);
        }
    }
    m
}

/// A steady random number from 0 to 1.
pub(super) fn unit(n: u32) -> f32 {
    let mut h = n.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    ((h >> 22) ^ h) as f32 / u32::MAX as f32
}

pub fn prototypes(g: &Ground) -> Vec<ScatterPrototype> {
    let xs = lines(g.lo.x - 8.0, g.hi.x + 8.0, 0.45);
    let (near, far) = (g.lo.y - ROAD[0], g.lo.y - ROAD[1]);
    let mut ys: Vec<f32> = lines(g.lo.y - 8.0, g.hi.y + 8.0, 0.45);
    ys.retain(|y| !(far - 0.1..near + 0.1).contains(y));
    ys.extend([near, far]);
    ys.sort_by(f32::total_cmp);
    let road: Vec<f32> = (0..=16).map(|k| far + (near - far) * k as f32 / 16.0).collect();
    let mut out = vec![
        ScatterPrototype { lods: vec![sheet(g, &xs, &ys, |y| !g.is_road(y))], material: LAWN, two_sided: false },
        ScatterPrototype { lods: vec![sheet(g, &xs, &road, |_| true)], material: ASPHALT, two_sided: false },
    ];
    for k in 0..4 {
        let lods = [(18, 4, 0.045, 26.0), (11, 2, 0.075, 9.0), (6, 1, 0.14, 2.0)]
            .map(|(n, j, w, min_px)| ScatterLod { min_px, ..tuft(n, j, w, k + 1) })
            .to_vec();
        out.push(ScatterPrototype { lods, material: GRASS, two_sided: true });
    }
    out
}

/// The land itself and its grass; `seed` numbers its look.
pub fn instances(g: &Ground, seed: u32) -> Vec<ScatterInstance> {
    let own = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    let mut out: Vec<ScatterInstance> = (0..2).map(|proto| ScatterInstance { m: own, proto, seed, a: 0.0, sat: 0.0 }).collect();
    let mid = (g.lo + g.hi) * 0.5;
    let near = (g.hi - g.lo).length() * 0.5 + 9.0;
    let mut r = 1u32;
    let mut next = || {
        r = r.wrapping_add(1);
        unit(r)
    };
    // even over the lawn near the house, thinner further out
    let reach = near + 26.0;
    let n = (4.0 * reach * reach * 34.0).min(260_000.0) as u32;
    for _ in 0..n {
        let p = mid + (Vec2::new(next(), next()) * 2.0 - Vec2::ONE) * reach;
        let d = (p - mid).length();
        if next() > 1.0 - ((d - near) / 26.0).clamp(0.0, 1.0) || !g.grows(p.x, p.y) {
            continue;
        }
        let patch = unit((p.x * 1.3) as i32 as u32 ^ ((p.y * 1.3) as i32 as u32) << 9);
        let tall = (0.045 + 0.05 * next()) * (0.75 + 0.5 * patch);
        let wide = 0.055 + 0.04 * next();
        let (s, c) = (next() * std::f32::consts::TAU).sin_cos();
        let at = up(Vec3::new(p.x, p.y, g.height(p.x, p.y) - 0.006));
        out.push(ScatterInstance {
            m: [[c * wide, 0.0, s * wide, at.x], [0.0, tall, 0.0, at.y], [-s * wide, 0.0, c * wide, at.z]],
            proto: 2 + (next() * 3.99) as u32,
            seed,
            a: 0.0,
            sat: 0.0,
        });
    }
    out
}
