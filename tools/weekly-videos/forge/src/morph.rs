// SPDX-License-Identifier: MPL-2.0
//! One shot comes apart into tiles that turn over into the next shot.
use crate::math::*;
use crate::rt::*;

/// Where the pieces go: a swirl, a drop, or a wave across.
#[derive(Clone, Copy, PartialEq)]
pub enum Way { Swirl, Wave, Burst }

pub struct Grid { tiles: Vec<(V, V, [f32; 4])> }

impl Grid {
    /// Bricks in running bond over a picture 16 wide.
    pub fn new(cols: usize, asp: f32) -> Grid {
        let w = 16.0 / cols as f32;
        let hh = 16.0 / asp;
        let rows = (hh / (w * 0.5)).round() as usize;
        let h = hh / rows as f32;
        let mut tiles = vec![];
        for r in 0..rows {
            let mut x = if r % 2 == 0 { 0.0 } else { -w * 0.5 };
            while x < 16.0 - 1e-3 {
                let (a, b) = (x.max(0.0), (x + w).min(16.0));
                let (z0, z1) = (r as f32 * h, (r + 1) as f32 * h);
                tiles.push((V((a + b) * 0.5 - 8.0, 0.0, hh * 0.5 - (z0 + z1) * 0.5), V((b - a) * 0.5, 0.07, h * 0.5), [a / 16.0, z0 / hh, b / 16.0, z1 / hh]));
                x += w;
            }
        }
        Grid { tiles }
    }
}

pub fn frame(g: &Grid, way: Way, a: &Pic, b: &Pic, t0: f32, t1: f32, w: usize, h: usize, spp: u32, no: u32, pics: &[Pic]) -> Vec<u8> {
    let _ = (a, b);
    let sub = 5;
    let fov = 40.0f32;
    let dist = 8.0 / (fov.to_radians() * 0.5).tan();
    let mut trees = vec![];
    let mut eyes = vec![];
    for s in 0..sub {
        let t = mix(t0, t1, s as f32 / sub as f32 * 0.6);
        let mid = (t * std::f32::consts::PI).sin().max(0.0);
        let things = g.tiles.iter().enumerate().map(|(i, (p, half, uv))| {
            let sd = i as u32 * 13 + 7;
            let r = V(p.0, 0.0, p.2 * 1.4).len() / 11.0;
            let lag = match way {
                Way::Swirl => r * 0.30 + 0.10 * rnd(sd),
                Way::Wave => (p.0 + 8.0) / 16.0 * 0.36 + 0.06 * rnd(sd),
                Way::Burst => (1.0 - r) * 0.10 + 0.12 * rnd(sd),
            };
            let u = ((t - lag * 0.85) / (1.0 - 0.36)).clamp(0.0, 1.0);
            let k = ease(u);
            let hump = (k * std::f32::consts::PI).sin();
            let n = V(noise(V(p.0 * 0.35, 3.0, p.2 * 0.35)) - 0.5, noise(V(p.0 * 0.35, 9.0, p.2 * 0.35)) - 0.5, noise(V(p.0 * 0.35, 15.0, p.2 * 0.35)) - 0.5);
            let j = V(rnd(sd + 1) - 0.5, rnd(sd + 2) - 0.5, rnd(sd + 3) - 0.5);
            let at = match way {
                Way::Swirl => turn(*p, V(0.0, 1.0, 0.0), hump * 0.55 * (1.2 - r)) + (n * 5.0 + j * 1.6 + V(0.0, 1.6, 0.0)) * hump,
                Way::Wave => *p + (n * 2.4 + j * 0.9 + V(0.5, -1.7, 0.4)) * hump,
                Way::Burst => *p * (1.0 + 0.22 * hump) + (n * 4.2 + j * 2.2 + V(0.0, -2.2 * (1.0 - r), 0.0)) * hump,
            };
            let ax = V(j.0 * 0.5, 0.0, 1.0).norm();
            let turns = std::f32::consts::PI * k;
            // turns about an axis that ends upright, plus a wobble that dies out
            let ax = ax.lerp(V(0.0, 0.0, 1.0), k).norm();
            let q = |v: V| turn(turn(v, ax, turns), V(1.0, 0.0, 0.0), hump * (j.1 + n.2) * 1.8);
            Thing { at, ax: [q(V(1.0, 0.0, 0.0)), q(V(0.0, 1.0, 0.0)), q(V(0.0, 0.0, 1.0))], half: *half, ball: false, col: V(0.1, 0.1, 0.1), stuff: Stuff::Screen, seed: sd,
                front: Some(Face { pic: 0, uv: *uv }), back: Some(Face { pic: 1, uv: *uv }), glow: 1.0 - 0.72 * ramp(0.0, 0.35, hump) }
        }).collect();
        trees.push(Tree::new(things));
        let e = ease(mid);
        // the front of the tiles stands 0.07 before the middle, so stand back by that much
        let at = V((t - 0.5) * 3.0 * e, -(dist + 0.07) - 1.1 * e, 0.8 * e);
        eyes.push(Eye { at, to: V::default(), fov, lens: 0.0, focus: dist });
    }
    let light = Light { sun: V(-0.5, -0.75, 0.55).norm(), sunc: V(2.6, 2.3, 2.0), low: V(0.030, 0.028, 0.034), high: V(0.10, 0.11, 0.14), floor: None, shine: 0.0, expose: 1.0 };
    draw(&Shot { trees, eyes, light, pics, puffs: vec![], spp }, w, h, no)
}
