// SPDX-License-Identifier: MPL-2.0
//! Grains and drops in the air: what splashes up, what a jet throws, what bubbles out of a spring.
//! Each flies on its own, and gives its sand back where it lands.

use super::super::render::{ThingVertex, Things, kind};
use bevy_math::Vec3;
use std::f32::consts::TAU;

/// How many may fly at once.
pub const MOST: usize = 8000;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grit {
    pub at: Vec3,
    pub by: Vec3,
    /// Half its width, metres. In the picture one stands for the sand round it as well.
    pub size: f32,
    /// 0 dry, 1 dripping.
    pub wet: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Cloud {
    pub all: Vec<Grit>,
    /// Jets that still run: where, speed at the start, width, seconds gone, wet.
    jets: Vec<(Vec3, f32, f32, f32, f32)>,
    count: u32,
}

impl Cloud {
    fn chance(&mut self) -> f32 {
        self.count = self.count.wrapping_add(1);
        let mut v = self.count.wrapping_mul(0x9e37_79b9);
        v = (v ^ (v >> 15)).wrapping_mul(0x2c1b_3c6d);
        v = (v ^ (v >> 12)).wrapping_mul(0x297a_2d39);
        (v ^ (v >> 15)) as f32 / u32::MAX as f32
    }

    pub fn add(&mut self, g: Grit) {
        if self.all.len() < MOST {
            self.all.push(g);
        }
    }

    /// The crown round something `wide` metres across its middle that goes in at `speed` m/s.
    pub fn crown(&mut self, at: Vec3, wide: f32, speed: f32, wet: f32, n: usize) {
        for _ in 0..n {
            let a = self.chance() * TAU;
            // a thin sheet, higher in some places than in others
            let lobe = 0.72 + 0.28 * (a * 5.0 + at.x).sin() * (a * 3.0 + at.z).cos();
            let up = speed * lobe * (0.25 + 0.75 * self.chance().sqrt());
            let out = speed * (0.30 + 0.22 * self.chance());
            let dir = Vec3::new(a.cos(), 0.0, a.sin());
            let k = self.chance();
            let size = if wet > 0.5 { 0.004 + 0.013 * k * k * k } else { 0.003 + 0.004 * k };
            let from = at + dir * wide * (0.95 + 0.15 * self.chance());
            self.add(Grit { at: from, by: dir * out + Vec3::Y * up, size, wet });
        }
    }

    /// A jet that starts at `speed` m/s and dies away.
    pub fn jet(&mut self, at: Vec3, speed: f32, wide: f32, wet: f32) {
        self.jets.push((at, speed, wide, 0.0, wet));
    }

    /// Goes on for `dt` seconds. Whatever comes down on `top` is given to `lands`: where, and m3.
    pub fn step(&mut self, wind: Vec3, top: impl Fn([f32; 2]) -> f32, mut lands: impl FnMut([f32; 2], f32, f32), dt: f32) {
        let mut jets = std::mem::take(&mut self.jets);
        for (at, speed, wide, t, wet) in &mut jets {
            // the fastest sand leaves first, so the jet draws out into a thread that breaks up
            let lasts = 0.16 + 0.05 * *speed;
            for k in 0..(15000.0 * dt) as usize {
                let u = (*t + dt * (k as f32 / (15000.0 * dt))) / lasts;
                if u > 1.0 {
                    break;
                }
                let v = *speed * (1.0 - u).powf(0.8);
                let (a, r) = (self.chance() * TAU, *wide * (0.16 + 0.40 * u) * self.chance().sqrt());
                let side = Vec3::new(a.cos(), 0.0, a.sin());
                let q = self.chance();
                let by = Vec3::Y * v * (0.94 + 0.12 * self.chance()) + side * v * 0.05 * (0.3 + q);
                let from = *at + side * r + by * dt * self.chance();
                self.add(Grit { at: from, by, size: if *wet > 0.5 { 0.004 + 0.012 * q * q } else { 0.004 + 0.007 * q * q }, wet: *wet });
            }
            *t += dt;
        }
        jets.retain(|j| j.3 < 0.16 + 0.05 * j.1);
        self.jets = jets;
        self.all.retain_mut(|g| {
            g.by.y -= 9.81 * dt;
            // small ones feel the air more
            let v = wind - g.by;
            g.by += v * (v.length() * 0.0006 / g.size * dt).min(0.5);
            g.at += g.by * dt;
            let p = [g.at.x, g.at.z];
            if g.at.y > top(p) {
                return true;
            }
            lands(p, 60.0 * g.size.powi(3), g.wet);
            false
        });
    }

    /// Drawn out along their way, as the eye sees them.
    pub fn show(&self, t: &mut Things, eye: Vec3) {
        for (k, g) in self.all.iter().enumerate() {
            if g.at.distance_squared(eye) > 900.0 {
                continue;
            }
            let way = g.by.normalize_or(Vec3::Y);
            let side = way.cross(Vec3::new(0.31, 0.2, 0.9)).normalize_or(Vec3::X);
            let third = way.cross(side);
            let long = g.size * (1.0 + (g.by.length() * 0.30).min(2.2));
            let base = t.vertices.len() as u32;
            // a lump with six corners, none like the next
            let odd = |q: usize| 0.75 + 0.5 * ((k * 7 + q * 13) % 11) as f32 / 11.0;
            for (q, (d, l)) in [(way, long), (-way, long), (side, g.size), (-side, g.size), (third, g.size), (-third, g.size)].into_iter().enumerate() {
                t.vertices.push(ThingVertex { pos: (g.at + d * l * odd(q)).to_array(), normal: d.to_array(), uv: [0.0; 2], color: [1.0, 1.0, 1.0, 0.0], kind: [kind::SAND, 0.0, 0.0, g.wet] });
            }
            for [a, b, c] in [[0, 2, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2], [1, 4, 2], [1, 3, 4], [1, 5, 3], [1, 2, 5u32]] {
                t.indices.extend([base + a, base + b, base + c]);
            }
        }
    }
}
