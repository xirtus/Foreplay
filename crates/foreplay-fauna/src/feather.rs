//! Feathers: a shaft, and on each side of it a vane of barbs.
//!
//! A flight feather sits on its own bone and fans with the wing. A contour
//! feather is rooted in the skin and lies over the one behind it, like a tile.

use crate::coat::{noise, smooth};
use crate::flesh::{Body, Vertex, lie};
use crate::plan::{Plan, dice};
use bevy_math::Vec3;

/// Where it grows, which decides its colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tract {
    /// Hand feathers, from the wrist out.
    Primary,
    /// Forearm feathers, from the wrist in.
    Secondary,
    /// Rows over and under the roots of the flight feathers: 0 is the longest.
    Covert(u8),
    Under(u8),
    Tail,
    TailCovert,
    Body,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Feather {
    pub tract: Tract,
    /// Its place in the row.
    pub id: usize,
    pub root: Vec3,
    pub along: Vec3,
    /// The side it shows.
    pub up: Vec3,
    pub long: f32,
    /// Half the width of both vanes.
    pub half: f32,
    /// Width of the front vane against the back one: 1 the same.
    pub lead: f32,
    /// Which way the front vane lies: along × up times this.
    pub front: f32,
    /// How far the tip bends down and how far back, in lengths.
    pub bend: [f32; 2],
    /// The rounded part at the tip, in lengths.
    pub tip: f32,
    /// How much narrower it gets halfway: the slots of a soaring wing.
    pub slot: f32,
    /// Seen from below as well.
    pub both: bool,
    pub bones: [u8; 4],
    pub weights: [f32; 4],
    /// Colour and gloss at (along 0..1, across -1..1, the front above 0).
    pub dye: fn(&Self, f32, f32) -> (Vec3, f32),
    pub seed: u64,
}

impl Feather {
    /// Half width at `v` along it, for the front vane or the back one.
    fn vane(&self, v: f32, front: bool) -> f32 {
        let open = smooth(-0.02, 0.22, v).max(0.10);
        let t = ((v - 1.0 + self.tip) / self.tip).clamp(0.0, 1.0);
        let end = (1.0 - t * t).max(0.0).sqrt().max(0.03);
        let cut = 1.0 - self.slot * smooth(0.36, 0.52, v) * if front { 0.55 } else { 1.0 };
        self.half * open * end * cut * if front { self.lead } else { 2.0 - self.lead }
    }

    pub fn grow(&self, body: &mut Body, fine: f32) {
        let big = !matches!(self.tract, Tract::Body | Tract::Covert(5) | Tract::Under(4));
        // Vane edges, the shaft, and between them.
        let across: &[f32] = if big {
            &[-1.0, -0.55, -0.06, 0.06, 0.55, 1.0]
        } else {
            &[-1.0, 0.0, 1.0]
        };
        let rows = if big { (15.0 * fine) as usize + 5 } else { 4 };
        let up = lie(self.up, self.along);
        let side = self.along.cross(up) * self.front;
        let own = dice(self.seed, self.id as u64);
        let place = |u: f32, v: f32| {
            let half = self.vane(v, u > 0.0);
            let sweep = -side * self.bend[1] * v * v - up * self.bend[0] * v * v;
            // Each vane falls off from the shaft a little, and the barbs of the
            // back one lie under the next feather.
            let x = u * half;
            let roof = -up * (x.abs() * 0.05 - x * 0.09);
            // Splits in the vane.
            let torn = noise(Vec3::new(v * 9.0, u.signum() * 3.0, own * 90.0), self.seed);
            let nick = 1.0 - 0.10 * smooth(0.35, 0.6, torn) * u.abs() * smooth(0.3, 0.7, v);
            let slant = self.along * half * u.abs() * 0.30;
            self.root + (self.along * v + sweep) * self.long + side * x * nick + roof + slant
        };
        for under in [false, true] {
            if under && !self.both {
                break;
            }
            let flip = (self.front < 0.0) != under;
            Plan::sheet(body, across.len() - 1, rows, flip, |i, v| {
                let u = across[(i * (across.len() - 1) as f32).round() as usize];
                let e = 0.03;
                let dv = place(u, (v + e).min(1.0)) - place(u, (v - e).max(0.0));
                let du = place((u + e).min(1.0), v) - place((u - e).max(-1.0), v);
                let n = du.cross(dv).normalize_or(up);
                let n = if n.dot(up) < 0.0 { -n } else { n };
                // Small feathers take the light as the smooth coat they make.
                let n = if big { n } else { n.lerp(up, 0.75).normalize() };
                let (mut colour, rough) = (self.dye)(self, v, u);
                let shaft = u.abs() < 0.1 && big;
                if shaft {
                    colour = colour.lerp(Vec3::new(0.30, 0.24, 0.17), 0.30 * (1.0 - v));
                }
                let barb = (self.along + side * u.signum() * 0.9).normalize_or(self.along);
                // Grey light comes through from above.
                let (n, colour) = if under {
                    (-n, colour * 0.75 + Vec3::splat(0.02))
                } else {
                    (n, colour)
                };
                Vertex {
                    pos: place(u, v) - if under { up * 0.0006 } else { Vec3::ZERO },
                    normal: n,
                    colour: colour * (0.95 + 0.10 * own),
                    rough,
                    hair: if shaft || under {
                        0.0
                    } else {
                        0.08 * self.half.min(0.05)
                    },
                    grain: lie(barb, n),
                    loose: 0.0,
                    bones: self.bones,
                    weights: self.weights,
                }
            });
        }
    }
}
