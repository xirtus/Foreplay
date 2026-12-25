// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The place: a sea floor grown by TerrainForge (`examples/bake_reef.rs`), and
//! the water over it, which every swell pushes to and fro.

use super::garden::{Solid, Stone};
use crate::wave::ease;
use bevy_math::{Vec2, Vec3};
use std::collections::HashMap;

/// Swells that run over the reef to the beach: way (x, z), wave number, height
/// of the crest over the middle (m), and where in its beat it starts. The
/// shader sums the same ones (`look/deep.wgsl`).
pub const SWELLS: [[f32; 5]; 5] = [
    [0.10, 0.995, 0.0785, 0.46, 0.0],
    [-0.28, 0.960, 0.126, 0.20, 1.9],
    [0.45, 0.893, 0.33, 0.070, 4.0],
    [-0.62, 0.785, 0.71, 0.034, 0.7],
    [0.80, 0.600, 1.45, 0.016, 2.6],
];
/// Depth the swells feel, for their speed.
const FEEL: f32 = 11.0;

/// Beats of a swell, radians a second.
#[must_use]
pub fn beat(number: f32) -> f32 {
    (9.81 * number * (number * FEEL).tanh()).sqrt()
}

/// A hole somebody dug: where, how wide, how deep.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Hole {
    pub at: Vec2,
    pub wide: f32,
    pub deep: f32,
}

/// A round timber or gun: hard from `a` to `b`, so thick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Beam {
    pub a: Vec3,
    pub b: Vec3,
    pub r: f32,
}

#[derive(Clone, Debug)]
pub struct Site {
    pub n: usize,
    pub from: Vec2,
    pub cell: f32,
    pub height: Vec<f32>,
    /// 0 sand, 1 reef.
    pub reef: Vec<f32>,
    /// Holes in the sand, newest last.
    pub holes: Vec<Hole>,
    /// Rocks on it, and the shapes they are of (see `garden.rs`).
    pub stones: Vec<Stone>,
    pub solids: Vec<Solid>,
    pub beams: Vec<Beam>,
    /// A ball round all beams.
    hull: (Vec3, f32),
    /// Which stones reach into each square of [`TILE`] metres.
    near: HashMap<(i32, i32), Vec<u32>>,
}

const TILE: f32 = 6.0;

impl Site {
    /// The reef that ships with the game.
    #[must_use]
    pub fn reef() -> Option<Self> {
        let b = include_bytes!("../../assets/reef.swell").strip_prefix(b"REEF01\0\0")?;
        let word = |i: usize| -> Option<[u8; 4]> { b.get(i * 4..i * 4 + 4)?.try_into().ok() };
        let n = u32::from_le_bytes(word(0)?) as usize;
        let from = Vec2::new(f32::from_le_bytes(word(1)?), f32::from_le_bytes(word(2)?));
        let cell = f32::from_le_bytes(word(3)?);
        let (h, reef) = b.get(16..)?.split_at_checked(n * n * 2)?;
        (reef.len() == n * n).then(|| Self {
            n,
            from,
            cell,
            height: h.chunks_exact(2).map(|c| f32::from(u16::from_le_bytes([c[0], c[1]])) / 65535.0 * 60.0 - 50.0).collect(),
            reef: reef.iter().map(|r| f32::from(*r) / 255.0).collect(),
            holes: Vec::new(),
            stones: Vec::new(),
            solids: Vec::new(),
            beams: Vec::new(),
            hull: (Vec3::ZERO, 0.0),
            near: HashMap::new(),
        })
    }

    fn sample(&self, v: &[f32], x: f32, z: f32) -> f32 {
        let most = self.n as f32 - 1.001;
        let (u, w) = (((x - self.from.x) / self.cell).clamp(0.0, most), ((z - self.from.y) / self.cell).clamp(0.0, most));
        let (i, j) = (u as usize, w as usize);
        let (a, b) = (u - i as f32, w - j as f32);
        let g = |i: usize, j: usize| v[j * self.n + i];
        (g(i, j) * (1.0 - a) + g(i + 1, j) * a) * (1.0 - b) + (g(i, j + 1) * (1.0 - a) + g(i + 1, j + 1) * a) * b
    }

    /// Height of the floor, holes and all.
    #[must_use]
    pub fn floor(&self, x: f32, z: f32) -> f32 {
        let mut h = self.sample(&self.height, x, z);
        for o in &self.holes {
            let d = Vec2::new(x, z).distance(o.at) / o.wide;
            if d < 1.6 {
                // a bowl with the sand heaped round it
                h += o.deep * (-(1.0 - ease(0.0, 1.0, d)) + 0.28 * ease(0.7, 1.05, d) * (1.0 - ease(1.05, 1.6, d)));
            }
        }
        h
    }

    /// Height of the floor as it is drawn near the eye, sand ripples and all: `ground` and `ripples` of `look/deep.wgsl`,
    /// at the corners of its finest grid and straight between them.
    #[must_use]
    pub fn sand(&self, x: f32, z: f32) -> f32 {
        const CELL: f32 = 0.075;
        let (u, w) = (x / CELL, z / CELL);
        let (i, j) = (u.floor(), w.floor());
        let (a, b) = (u - i, w - j);
        let g = |di: f32, dj: f32| self.drawn((i + di) * CELL, (j + dj) * CELL, CELL);
        (g(0.0, 0.0) * (1.0 - a) + g(1.0, 0.0) * a) * (1.0 - b) + (g(0.0, 1.0) * (1.0 - a) + g(1.0, 1.0) * a) * b
    }

    fn drawn(&self, x: f32, z: f32, px: f32) -> f32 {
        let spline = |t: f32| {
            let (t2, t3) = (t * t, t * t * t);
            [1.0 - 3.0 * t + 3.0 * t2 - t3, 4.0 - 6.0 * t2 + 3.0 * t3, 1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3, t3].map(|v| v / 6.0)
        };
        let q = (Vec2::new(x, z) - self.from) / self.cell;
        let i = q.floor();
        let (a, b) = (spline(q.x - i.x), spline(q.y - i.y));
        let most = self.n as i32 - 1;
        let (mut h, mut reef) = (0.0, 0.0);
        for (y, b) in b.iter().enumerate() {
            for (x, a) in a.iter().enumerate() {
                let at = (i.y as i32 + y as i32 - 1).clamp(0, most) as usize * self.n + (i.x as i32 + x as i32 - 1).clamp(0, most) as usize;
                h += self.height[at] * a * b;
                reef += self.reef[at] * a * b;
            }
        }
        // holes that were dug
        let y = h + self.floor(x, z) - self.sample(&self.height, x, z);
        let v = Vec3::new;
        let q = Vec2::new(x, z) + (Vec2::new(noise(v(x * 0.45, z * 0.45, 3.0)), noise(v(x * 0.45, z * 0.45, 9.0))) - 0.5) * 0.85;
        let a = q.y * 17.0 + q.x * 2.2 + 2.6 * noise(v(x * 0.21, z * 0.21, 1.0));
        let b = q.y * 41.0 - q.x * 9.0 + 5.0 * noise(v(x * 0.8, z * 0.8, 2.0));
        let ridge = (0.5 + 0.5 * (a + 0.55 * (a + 0.8).sin()).sin()).powf(1.35);
        let live = (0.35 + 0.65 * noise(v(x * 0.09, z * 0.09, 5.0))) * (1.0 - ease(0.02, 0.30, reef)) * (1.0 - 0.65 * ease(-15.0, -30.0, y));
        y + (0.040 * (ridge - 0.5) * (1.0 - ease(0.10, 0.30, px)) + 0.006 * b.sin() * (1.0 - ease(0.03, 0.09, px))) * live
    }

    /// 0 on sand, 1 on reef.
    #[must_use]
    pub fn rock(&self, x: f32, z: f32) -> f32 {
        self.sample(&self.reef, x, z)
    }

    /// The cove in the south east where cold water wells up: 1 in its middle, 0 on the warm reef.
    /// `look/deep.wgsl` has the same sum.
    #[must_use]
    pub fn cold(x: f32, z: f32) -> f32 {
        1.0 - ease(0.72, 1.0, Vec2::new((x - Self::COVE.x) / 31.0, (z - Self::COVE.y) / 32.0).length() + 0.05 * (x * 0.31).sin() + 0.05 * (z * 0.27).sin())
    }

    pub const COVE: Vec2 = Vec2::new(103.0, 38.0);

    /// Out of the floor.
    #[must_use]
    pub fn normal(&self, x: f32, z: f32) -> Vec3 {
        let e = self.cell;
        Vec3::new(self.floor(x - e, z) - self.floor(x + e, z), 2.0 * e, self.floor(x, z - e) - self.floor(x, z + e)).normalize()
    }

    /// How far the picture's lumps stand out of the rock here, about.
    #[must_use]
    pub fn lump(&self, x: f32, z: f32) -> f32 {
        0.05 * ease(0.1, 0.55, self.rock(x, z))
    }

    /// The rocks that lie here from now on.
    pub fn set_stones(&mut self, stones: Vec<Stone>) {
        self.near.clear();
        for (k, s) in stones.iter().enumerate() {
            let r = self.solids[s.which].reach * s.size + 1.2;
            let t = |v: f32| (v / TILE).floor() as i32;
            for i in t(s.at.x - r)..=t(s.at.x + r) {
                for j in t(s.at.z - r)..=t(s.at.z + r) {
                    self.near.entry((i, j)).or_default().push(k as u32);
                }
            }
        }
        self.stones = stones;
    }

    /// The timbers that lie here from now on.
    pub fn set_beams(&mut self, beams: Vec<Beam>) {
        let n = beams.len().max(1) as f32 * 2.0;
        let mid = beams.iter().map(|b| b.a + b.b).sum::<Vec3>() / n;
        let far = beams.iter().map(|b| b.a.distance(mid).max(b.b.distance(mid)) + b.r + 1.0).fold(0.0, f32::max);
        self.hull = (mid, far);
        self.beams = beams;
    }

    /// Metres to the nearest rock's skin (negative inside it; no more than about one is told), and the way out.
    #[must_use]
    pub fn stone(&self, p: Vec3) -> (f32, Vec3) {
        let mut best = (1.0f32, Vec3::Y);
        self.stones_by(p, 1.0, |d, out| {
            best = (d, out);
            d
        });
        best
    }

    /// The push off everything hard that is nearer than `body`, all of it together: between two rocks the two
    /// pushes meet and hold, where the nearest alone would knock from one to the other.
    #[must_use]
    pub fn press(&self, p: Vec3, body: f32) -> Vec3 {
        let n = self.normal(p.x, p.z);
        let ground = (p.y - self.floor(p.x, p.z)) * n.y - self.lump(p.x, p.z);
        let mut push = n * (body - ground).max(0.0);
        self.stones_by(p, body, |d, out| {
            push += out * (body - d);
            body
        });
        push
    }

    /// Tells `see` of the rocks and timbers nearer to `p` than `far`: how near, and the way out. It answers how near
    /// the next must be.
    fn stones_by(&self, p: Vec3, mut far: f32, mut see: impl FnMut(f32, Vec3) -> f32) {
        let key = ((p.x / TILE).floor() as i32, (p.z / TILE).floor() as i32);
        for k in self.near.get(&key).into_iter().flatten() {
            let s = &self.stones[*k as usize];
            let shape = &self.solids[s.which];
            if p.distance_squared(s.at) > (shape.reach * s.size + 1.0).powi(2) {
                continue;
            }
            let q = s.turn.inverse() * (p - s.at) / s.size;
            let d = shape.far(q) * s.size;
            if d < far {
                let e = 0.12;
                let g = |v: Vec3| shape.far(q + v * e) - shape.far(q - v * e);
                far = see(d, s.turn * Vec3::new(g(Vec3::X), g(Vec3::Y), g(Vec3::Z)).normalize_or(Vec3::Y));
            }
        }
        if p.distance_squared(self.hull.0) < self.hull.1.powi(2) {
            for b in &self.beams {
                let along = b.b - b.a;
                let t = ((p - b.a).dot(along) / along.length_squared().max(1e-6)).clamp(0.0, 1.0);
                let off = p - b.a - along * t;
                let d = off.length() - b.r;
                if d < far {
                    far = see(d, off.normalize_or(Vec3::Y));
                }
            }
        }
    }

    /// Water between `p` and anything hard, up to a metre or so, and the way out of the nearest.
    #[must_use]
    pub fn room(&self, p: Vec3) -> (f32, Vec3) {
        let n = self.normal(p.x, p.z);
        let ground = ((p.y - self.floor(p.x, p.z)) * n.y - self.lump(p.x, p.z), n);
        let stone = self.stone(p);
        if stone.0 < ground.0 { stone } else { ground }
    }

    /// How far it is before a line from `p` along the unit `way` meets the floor, if it does within `reach`.
    #[must_use]
    pub fn hit(&self, p: Vec3, way: Vec3, reach: f32) -> Option<f32> {
        let mut t = 0.0;
        while t < reach {
            let q = p + way * t;
            let over = self.room(q).0;
            if over < 0.01 {
                return Some(t);
            }
            t += (over * 0.45).max(0.03);
        }
        None
    }

    /// Height of the sea's surface.
    #[must_use]
    pub fn sea(&self, x: f32, z: f32, t: f32) -> f32 {
        SWELLS.iter().map(|[wx, wz, k, a, p]| a * ((x * wx + z * wz) * k - beat(*k) * t + p).cos()).sum()
    }

    /// Speed of the water at `p`: the surge under each swell, less of it deeper
    /// for the short ones, and a slow drift along the coast.
    #[must_use]
    pub fn water(&self, p: Vec3, t: f32) -> Vec3 {
        let deep = -self.sample(&self.height, p.x, p.z);
        let mut v = Vec3::new(0.10, 0.0, 0.0);
        for [wx, wz, k, a, ph] in SWELLS {
            let (s, c) = ((p.x * wx + p.z * wz) * k - beat(k) * t + ph).sin_cos();
            let (d, y) = (deep.max(1.5) * k, (p.y + deep).clamp(0.0, deep.max(1.5)) * k);
            let push = a * beat(k) / d.sinh();
            v += Vec3::new(wx, 0.0, wz) * push * y.cosh() * c + Vec3::Y * push * y.sinh() * s;
        }
        v
    }

    /// The nearest place a body may be, kept `off` over the floor.
    #[must_use]
    pub fn over(&self, p: Vec3, off: f32) -> Vec3 {
        p.with_y(p.y.max(self.floor(p.x, p.z) + off))
    }

    /// Middle of the place, and how far out one may swim.
    pub const REACH: f32 = 132.0;
}

/// `noise3` of `look/common.wgsl`, number for number.
fn noise(p: Vec3) -> f32 {
    let i = p.floor();
    let t = p - i;
    let u = t * t * (Vec3::splat(3.0) - 2.0 * t);
    let i = i.as_ivec3();
    let at = |x: i32, y: i32, z: i32| {
        let n = ((i.x + x) as u32).wrapping_mul(0x1f12_3bb5) ^ ((i.y + y) as u32).wrapping_mul(0x5f35_6495) ^ ((i.z + z) as u32).wrapping_mul(0x6c8e_9cf5);
        let mut h = n.wrapping_mul(0x9E37_79B1);
        h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
        h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
        ((h ^ (h >> 15)) >> 8) as f32 / 16_777_216.0
    };
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let row = |y, z| mix(at(0, y, z), at(1, y, z), u.x);
    mix(mix(row(0, 0), row(1, 0), u.y), mix(row(0, 1), row(1, 1), u.y), u.z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reef_with_sand_between_and_a_wall_behind() {
        let s = Site::reef().expect("the reef");
        let (mut sand, mut rock) = (0, 0);
        for k in 0..4000 {
            let p = Vec2::new((k % 63) as f32 * 4.0 - 126.0, (k / 63) as f32 * 4.0 - 126.0);
            let h = s.floor(p.x, p.y);
            assert!((-46.0..-0.5).contains(&h), "{h} at {p}");
            if s.rock(p.x, p.y) > 0.5 { rock += 1 } else { sand += 1 }
        }
        assert!(rock > 500 && sand > 1500, "{rock} {sand}");
        assert!(s.floor(0.0, -125.0) < -28.0 && s.floor(0.0, 100.0) > -9.0);
        // the surge is strong near the surface over the shelf and weak at the foot of the wall
        let most = |p: Vec3| (0..200).map(|k| s.water(p, k as f32 * 0.1).length()).fold(0.0, f32::max);
        assert!(most(Vec3::new(0.0, -2.0, 60.0)) > 0.35 && most(Vec3::new(0.0, -32.0, -125.0)) < 0.35);
    }

    #[test]
    fn a_hole_is_dug() {
        let mut s = Site::reef().expect("the reef");
        let h = s.floor(10.0, 95.0);
        s.holes.push(Hole { at: Vec2::new(10.0, 95.0), wide: 0.5, deep: 0.3 });
        assert!((s.floor(10.0, 95.0) - h + 0.3).abs() < 1e-3 && s.floor(10.5, 95.0) > s.sample(&s.height, 10.5, 95.0));
    }
}
