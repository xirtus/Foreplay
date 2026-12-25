// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Small solid shapes for gear and finds: round ones turned on a lathe, long
//! ones drawn along a line.

use crate::look::Corner;
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::TAU;

/// What a surface is, as the picture knows it (`look/deep.wgsl`).
pub mod kind {
    pub const SKIN: f32 = 0.0;
    pub const GLOSS: f32 = 1.0;
    pub const HAIR: f32 = 2.0;
    pub const HIDE: f32 = 3.0;
    pub const PLAIN: f32 = 4.0;
    pub const METAL: f32 = 5.0;
    pub const RUBBER: f32 = 6.0;
    pub const GLOW: f32 = 7.0;
    pub const GOLD: f32 = 8.0;
    pub const FIN: f32 = 9.0;
    pub const GLASS: f32 = 10.0;
    pub const ROCK: f32 = 11.0;
    /// One of our own eyes: this and on, in the order of `look::EYES`; a quarter more for one whose nose is to its right.
    pub use crate::sight::EYE;
    pub const OAK: f32 = 21.0;
    pub const IRON: f32 = 22.0;
    /// The diver's body: this, and ten times the metres past the hem of the suit, 0.4 at most. Bare skin above it, the suit below.
    pub const SUIT: f32 = 24.5;
    /// A lock of fur: this, a number up to 7 that is its own luck, and nine tenths of the way along it; `grain.w` is the way across.
    pub(crate) use crate::surfer::LOCK;
    /// RockForge's corals: this and the number of the kind (10 to 19).
    pub const CORAL: f32 = 40.0;
}

#[derive(Clone, Debug, Default)]
pub struct Shape {
    pub corners: Vec<Corner>,
    pub tris: Vec<u32>,
}

impl Shape {
    /// Adds another, moved.
    pub fn add(&mut self, o: &Self, at: Vec3, turn: Quat) {
        let base = self.corners.len() as u32;
        self.corners.extend(o.corners.iter().map(|c| Corner { at: (at + turn * Vec3::from(c.at)).to_array(), normal: (turn * Vec3::from(c.normal)).to_array(), ..*c }));
        self.tris.extend(o.tris.iter().map(|t| t + base));
    }

    /// Normals from the triangles of the corners `from..`, joined where corners are shared.
    pub fn smooth(&mut self, from: usize) {
        let mut n = vec![Vec3::ZERO; self.corners.len() - from];
        for t in self.tris.chunks_exact(3).filter(|t| t.iter().all(|i| *i as usize >= from)) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| Vec3::from(self.corners[i as usize].at));
            let f = (b - a).cross(c - a);
            for i in t {
                n[*i as usize - from] += f;
            }
        }
        for (c, n) in self.corners[from..].iter_mut().zip(n) {
            c.normal = n.normalize_or(Vec3::Y).to_array();
        }
    }

    /// Turned about the y axis: `line` is (radius, height) from the bottom to the top.
    pub fn lathe(&mut self, line: &[Vec2], round: usize, kind: f32, colour: impl Fn(f32, f32) -> Vec3) {
        let from = self.corners.len();
        for p in line {
            for k in 0..=round {
                let a = k as f32 / round as f32 * TAU;
                self.corners.push(Corner { at: [p.x * a.cos(), p.y, p.x * a.sin()], normal: [0.0; 3], colour: colour(p.y, a).to_array(), kind });
            }
        }
        self.strips(from, line.len(), round + 1);
        // the seam is one line drawn twice
        let mut n = vec![Vec3::ZERO; line.len()];
        self.smooth(from);
        for (r, n) in n.iter_mut().enumerate() {
            let (a, b) = (from + r * (round + 1), from + r * (round + 1) + round);
            *n = (Vec3::from(self.corners[a].normal) + Vec3::from(self.corners[b].normal)).normalize_or(Vec3::Y);
            self.corners[a].normal = n.to_array();
            self.corners[b].normal = n.to_array();
        }
    }

    /// Rows of corners into triangles, facing out when each row runs from x to z and the rows go up.
    pub fn strips(&mut self, from: usize, rows: usize, wide: usize) {
        for r in 0..rows - 1 {
            for k in 0..wide - 1 {
                let a = (from + r * wide + k) as u32;
                let w = wide as u32;
                self.tris.extend([a, a + w, a + 1, a + 1, a + w, a + w + 1]);
            }
        }
    }

    /// An oval drawn along a line: `size(t)` gives half its width and half its height, `up(t)` where the height goes.
    pub fn sweep(&mut self, line: &[Vec3], round: usize, kind: f32, up: impl Fn(f32) -> Vec3, size: impl Fn(f32) -> Vec2, colour: impl Fn(f32, f32) -> Vec3) {
        let from = self.corners.len();
        let last = line.len() - 1;
        for (i, p) in line.iter().enumerate() {
            let t = i as f32 / last as f32;
            let along = (line[(i + 1).min(last)] - line[i.saturating_sub(1)]).normalize_or(Vec3::Z);
            let side = along.cross(up(t)).normalize_or(along.any_orthonormal_vector());
            let high = side.cross(along);
            let s = size(t);
            for k in 0..=round {
                let a = k as f32 / round as f32 * TAU;
                let q = *p + side * (s.x * a.cos()) + high * (s.y * a.sin());
                let n = side * (a.cos() / s.x.max(1e-4)) + high * (a.sin() / s.y.max(1e-4));
                self.corners.push(Corner { at: q.to_array(), normal: n.normalize_or(high).to_array(), colour: colour(t, a).to_array(), kind });
            }
        }
        self.strips(from, line.len(), round + 1);
        for (end, i) in [(false, 0), (true, last)] {
            let row = (from + i * (round + 1)) as u32;
            let along = if end { line[last] - line[last - 1] } else { line[0] - line[1] }.normalize_or(Vec3::Z);
            let m = self.corners.len() as u32;
            let c = Vec3::from(self.corners[row as usize].colour);
            self.corners.push(Corner { at: line[i].to_array(), normal: along.to_array(), colour: c.to_array(), kind });
            for k in 0..=round as u32 {
                let q = self.corners[(row + k) as usize];
                self.corners.push(Corner { normal: along.to_array(), ..q });
                if k > 0 {
                    self.tris.extend([m, m + k, m + k + 1]);
                }
            }
        }
    }

    /// A ball pressed to `half` sizes; `square` 1 is round, less is boxier.
    pub fn ball(&mut self, at: Vec3, half: Vec3, square: f32, round: usize, kind: f32, colour: impl Fn(Vec3) -> Vec3) {
        let from = self.corners.len();
        let rows = round / 2 + 1;
        let pow = |v: f32| v.signum() * v.abs().powf(square);
        for r in 0..rows {
            let b = (r as f32 / (rows - 1) as f32 - 0.5) * std::f32::consts::PI;
            for k in 0..=round {
                let a = k as f32 / round as f32 * TAU;
                let u = Vec3::new(pow(b.cos()) * pow(a.cos()), pow(b.sin()), pow(b.cos()) * pow(a.sin()));
                let n = (Vec3::new(b.cos() * a.cos(), b.sin(), b.cos() * a.sin()) / half).normalize_or(Vec3::Y);
                self.corners.push(Corner { at: (at + u * half).to_array(), normal: n.to_array(), colour: colour(u).to_array(), kind });
            }
        }
        self.strips(from, rows, round + 1);
    }
}

/// A line through points without corners.
#[must_use]
pub fn curve(p: &[Vec3], steps: usize) -> Vec<Vec3> {
    let n = p.len() as isize;
    let at = |i: isize| p[i.clamp(0, n - 1) as usize];
    (0..=steps)
        .map(|k| {
            let u = k as f32 / steps as f32 * (n - 1) as f32;
            let i = (u as isize).min(n - 2);
            let t = u - i as f32;
            let (a, b, c, d) = (at(i - 1), at(i), at(i + 1), at(i + 2));
            b + 0.5 * t * (c - a + t * (2.0 * a - 5.0 * b + 4.0 * c - d + t * (3.0 * (b - c) + d - a)))
        })
        .collect()
}
