// SPDX-License-Identifier: MPL-2.0
//! The ground a building stands on. Nothing in it is flat: the lawn rolls and falls away from the
//! walls so that rain runs off, the road is crowned, and paving slabs have settled each their own way.

use crate::assembly::Material;
use crate::model::Building;
use crate::parts::{BARE, Board, Part, PartKind};
use bevy_math::{Quat, Vec2, Vec3};

/// Distance from the front wall to the near and far edge of the road.
pub const ROAD: [f32; 2] = [9.8, 17.8];
/// Width of the pavement on both sides of the road.
const PAVEMENT: f32 = 2.0;
/// How far the land goes.
pub const FAR: f32 = 260.0;

/// The land around one building.
#[derive(Clone, Copy, Debug)]
pub struct Ground {
    /// Footprint of the building.
    pub lo: Vec2,
    pub hi: Vec2,
    pub seed: u32,
    /// Height of the ground at a place, for land that is laid out by someone else.
    pub shape: Option<fn(f32, f32) -> f32>,
}

impl PartialEq for Ground {
    fn eq(&self, o: &Self) -> bool {
        (self.lo, self.hi, self.seed, self.shape.map(|f| f as usize)) == (o.lo, o.hi, o.seed, o.shape.map(|f| f as usize))
    }
}

/// A steady random number from 0 to 1.
fn chance(x: i32, y: i32, s: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(73_856_093) ^ (y as u32).wrapping_mul(19_349_663) ^ s.wrapping_mul(83_492_791);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    (h ^ (h >> 15)) as f32 / u32::MAX as f32
}

/// Smooth hills, -1 to 1.
fn roll(p: Vec2, s: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let (x, y) = (i.x as i32, i.y as i32);
    let row = |y: i32| chance(x, y, s) + (chance(x + 1, y, s) - chance(x, y, s)) * u.x;
    (row(y) + (row(y + 1) - row(y)) * u.y) * 2.0 - 1.0
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Ground {
    #[must_use]
    pub fn around(b: &Building) -> Self {
        let (lo, hi, _) = b.extent();
        Self { lo: Vec2::new(lo[0] as f32, lo[1] as f32), hi: Vec2::new(hi[0] as f32, hi[1] as f32), seed: 7, shape: None }
    }

    /// Metres from the walls.
    fn away(&self, p: Vec2) -> f32 {
        (self.lo - p).max(p - self.hi).max(Vec2::ZERO).length()
    }

    /// The road rises and dips along its length.
    fn street(&self, x: f32) -> f32 {
        let far = (x - (self.lo.x + self.hi.x) * 0.5).abs();
        -0.24 + 0.05 * roll(Vec2::new(x / 9.0, 0.5), self.seed + 5) + smooth(12.0, 120.0, far) * 1.6 * roll(Vec2::new(x / 55.0, 3.5), self.seed + 6)
    }

    /// The lowest ground within a step of a place: beside a kerb or the wall of a pit it is the
    /// low side.
    #[must_use]
    pub fn lowest_near(&self, x: f32, y: f32) -> f32 {
        const STEP: f32 = 0.45;
        [(0.0, 0.0), (STEP, 0.0), (-STEP, 0.0), (0.0, STEP), (0.0, -STEP)].iter().map(|(a, b)| self.height(x + a, y + b)).fold(f32::MAX, f32::min)
    }

    /// Height of the bare ground.
    #[must_use]
    pub fn height(&self, x: f32, y: f32) -> f32 {
        if let Some(own) = self.shape {
            return own(x, y);
        }
        let p = Vec2::new(x, y);
        let d = self.away(p);
        let mut z = -0.06 - 0.14 * smooth(0.0, 6.0, d);
        z += smooth(4.0, 90.0, d) * 3.2 * roll(p / 46.0, self.seed) + smooth(1.0, 12.0, d) * 0.16 * roll(p / 9.0, self.seed + 1);
        z += (0.02 + 0.02 * smooth(0.0, 3.0, d)) * roll(p / 1.9, self.seed + 2) + 0.012 * roll(p / 0.6, self.seed + 3);
        let s = self.lo.y - y;
        let mid = (ROAD[0] + ROAD[1]) * 0.5;
        let half = (ROAD[1] - ROAD[0]) * 0.5;
        let off = (s - mid).abs() - half;
        if off < 9.0 {
            let mut road = self.street(x);
            if off < 0.0 {
                // crowned, with worn wheel tracks and a gutter
                let k = 1.0 + off / half;
                road += -0.10 + 0.09 * (1.0 - k * k) - 0.012 * ((s - mid).abs() - 1.8).abs().min(0.5) + 0.008 * roll(p / 1.3, self.seed + 4);
                return road;
            }
            z = road + (z - road) * smooth(PAVEMENT, 9.0, off);
        }
        z
    }

    #[must_use]
    pub fn normal(&self, x: f32, y: f32) -> Vec3 {
        let e = 0.25;
        let slope = |dx: f32, dy: f32| self.height(x + dx, y + dy) - self.height(x - dx, y - dy);
        Vec3::new(-slope(e, 0.0), -slope(0.0, e), 2.0 * e).normalize()
    }

    /// Whether `y` is on the road.
    #[must_use]
    pub fn is_road(&self, y: f32) -> bool {
        (ROAD[0]..ROAD[1]).contains(&(self.lo.y - y))
    }

    /// Whether grass grows here: not on the road, under slabs or below the building.
    #[must_use]
    pub fn grows(&self, x: f32, y: f32) -> bool {
        let s = self.lo.y - y;
        let mid = (self.lo.x + self.hi.x) * 0.5;
        let walk = s > ROAD[0] - PAVEMENT - 0.05 && s < ROAD[1] + PAVEMENT + 0.05;
        let path = (x - mid).abs() < 0.85 && s > -0.1 && s < ROAD[0];
        !walk && !path && self.away(Vec2::new(x, y)) > 0.04
    }

    /// Paving slabs and kerb stones, each laid on the ground below it and a little out of true.
    #[must_use]
    pub fn paving(&self) -> Vec<Part> {
        let mut out = Vec::new();
        let mid = (self.lo.x + self.hi.x) * 0.5;
        let mut lay = |x: f32, s: f32, half: Vec3, lift: f32, tilt: f32| {
            let y = self.lo.y - s;
            let (i, j) = ((x * 8.0) as i32, (s * 8.0) as i32);
            let r = |k: u32| chance(i, j, 40 + k) * 2.0 - 1.0;
            let n = (self.normal(x, y) + Vec3::new(r(0), r(1), 0.0) * tilt).normalize();
            out.push(Part {
                kind: PartKind::Foundation,
                material: Material::Concrete,
                center: Vec3::new(x, y, self.height(x, y) + lift + 0.006 * r(2)) - n * half.z,
                rotation: Quat::from_rotation_arc(Vec3::Z, n) * Quat::from_rotation_z(0.008 * r(3)),
                half,
                board: Board { seed: (i as u32) << 12 ^ j as u32, ..Default::default() },
                paint: BARE,
                ..Default::default()
            });
        };
        for k in 0..((ROAD[0] - PAVEMENT) / 0.62) as i32 {
            for side in [-0.41, 0.41] {
                lay(mid + side, 0.33 + k as f32 * 0.62, Vec3::new(0.40, 0.30, 0.03), 0.028, 0.02);
            }
        }
        let long = (self.hi.x - self.lo.x) * 0.5 + 34.0;
        for k in 0..(2.0 * long / 1.0) as i32 {
            let x = mid - long + k as f32;
            for s in [ROAD[0] - 1.5, ROAD[0] - 0.55, ROAD[1] + 0.55, ROAD[1] + 1.5] {
                lay(x, s, Vec3::new(0.492, 0.467, 0.035), 0.03, 0.012);
            }
            for s in [ROAD[0] - 0.03, ROAD[1] + 0.03] {
                lay(x, s + 0.0, Vec3::new(0.495, 0.065, 0.13), 0.035, 0.006);
            }
        }
        out
    }

    /// Heights on a grid: `n` by `n` samples `step` metres apart around the building's middle.
    #[must_use]
    pub fn grid(&self, n: usize, step: f32) -> (Vec2, Vec<f32>) {
        let from = (self.lo + self.hi) * 0.5 - Vec2::splat((n - 1) as f32 * step * 0.5);
        let z = (0..n * n).map(|k| self.height(from.x + (k % n) as f32 * step, from.y + (k / n) as f32 * step)).collect();
        (from, z)
    }
}
