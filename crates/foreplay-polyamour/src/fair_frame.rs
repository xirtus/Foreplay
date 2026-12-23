// SPDX-License-Identifier: MPL-2.0
//! The frames that stood behind the plaster of the fairs (`foreplay-polyamour::fair_frame`).
//!
//! Licensed under `MPL-2.0`.
//!
//! The halls of 1893 were frames of timber and rolled steel. Their white fronts were staff,
//! plaster and jute cast in moulds and nailed on: they carried nothing. So a recipe builds its
//! front, calls [`hang_staff`], and puts a frame behind it with [`Works`].

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::{PieceLod, PieceMesh};
use crate::building_trim::soft_box;
use crate::iron_glass::{Part, lattice_field, lattice_girder, part, put, v3};
use crate::suspension_bridge::laced;
use bevy_math::{DMat3, DVec2, DVec3};
use std::collections::HashMap;
use std::f64::consts::SQRT_2;

/// Longest post in one piece: two storeys of a house.
const POST: f64 = 8.0;

/// Everything of plaster, tin, wood trim and glass laid so far only hangs on what bears.
pub fn hang_staff(m: &mut BuildingModel) {
    for p in &mut m.pieces {
        p.bears = false;
    }
}

/// Lays the members of a frame. Members of one size share a shape.
pub struct Works<'a> {
    pub m: &'a mut BuildingModel,
    shapes: HashMap<(u8, [i64; 3]), Part>,
}

fn lods(make: impl Fn(u32) -> PieceMesh, px: [f32; 2]) -> Vec<PieceLod> {
    vec![PieceLod { mesh: make(0), min_px: px[0] }, PieceLod { mesh: make(1), min_px: px[1] }, PieceLod { mesh: make(2), min_px: 0.0 }]
}

/// Turn that lays x along `dir` with y as near to upright as it goes.
fn along(dir: DVec3) -> DMat3 {
    let side = dir.cross(DVec3::Y).normalize_or(DVec3::Z);
    DMat3::from_cols(dir, side.cross(dir), side)
}

impl<'a> Works<'a> {
    pub fn new(m: &'a mut BuildingModel) -> Self {
        m.bears = true;
        m.tint = 0.0;
        Self { m, shapes: HashMap::new() }
    }

    fn shape(&mut self, kind: u8, size: [f64; 3], stuff: Stuff, make: impl FnOnce() -> Vec<PieceLod>) -> Part {
        let key = (kind, size.map(|v| (v * 1000.0).round() as i64));
        if let Some(p) = self.shapes.get(&key) {
            return *p;
        }
        let p = part(self.m, make(), stuff);
        self.shapes.insert(key, p);
        p
    }

    /// Riveted lattice girder with its upper edge on the line from `a` to `b`.
    pub fn girder(&mut self, a: DVec3, b: DVec3, depth: f64, wide: f64) {
        let len = a.distance(b);
        if len < 0.3 {
            return;
        }
        let p = self.shape(0, [len, depth, wide], Stuff::Steel, || lods(|l| lattice_girder(len, depth, wide, l), [260.0, 90.0]));
        put(self.m, p, a, along((b - a) / len));
    }

    /// Laced steel post, `wide` square, in lengths of no more than two storeys.
    pub fn post(&mut self, foot: DVec3, top: f64, wide: f64) {
        let n = ((top - foot.y) / POST).ceil().max(1.0);
        let h = (top - foot.y) / n;
        let p = self.shape(1, [h, wide, 0.0], Stuff::Steel, || lods(|l| laced(DVec3::ZERO, DVec3::Y * h, wide, wide, DVec3::X, l.min(1)), [200.0, 90.0]));
        for i in 0..n as usize {
            put(self.m, p, foot + DVec3::Y * h * i as f64, DMat3::IDENTITY);
        }
    }

    /// Squared timber from `a` to `b`, `deep` high and `wide`, with its middle on the line.
    pub fn timber(&mut self, a: DVec3, b: DVec3, wide: f64, deep: f64) {
        let len = a.distance(b);
        if len < 0.1 {
            return;
        }
        let p = self.shape(2, [len, wide, deep], Stuff::Timber, || {
            vec![PieceLod { mesh: soft_box(v3(0.0, -deep * 0.5, -wide * 0.5), v3(len, deep * 0.5, wide * 0.5), 0.01), min_px: 0.0 }]
        });
        let d = (b - a) / len;
        let t = if d.y.abs() > 0.999 { DMat3::from_cols(DVec3::Y, DVec3::X, -DVec3::Z) } else { along(d) };
        put(self.m, p, if d.y < -0.999 { b } else { a }, t);
    }

    /// Timber post in lengths of no more than two storeys.
    pub fn timber_post(&mut self, foot: DVec3, top: f64, wide: f64) {
        let n = ((top - foot.y) / POST).ceil().max(1.0);
        let h = DVec3::Y * (top - foot.y) / n;
        for i in 0..n as usize {
            self.timber(foot + h * i as f64, foot + h * (i + 1) as f64, wide, wide);
        }
    }

    /// Floor or roof panel, its top at `at`, `size` = across x and z.
    pub fn slab(&mut self, at: DVec3, yaw: f64, size: DVec2, thick: f64, stuff: Stuff) {
        let p = self.shape(3 + stuff as u8, [size.x, size.y, thick], stuff, || {
            vec![PieceLod { mesh: soft_box(v3(-size.x * 0.5 + 0.002, -thick, -size.y * 0.5 + 0.002), v3(size.x * 0.5 - 0.002, 0.0, size.y * 0.5 - 0.002), 0.004), min_px: 0.0 }]
        });
        put(self.m, p, at, DMat3::from_rotation_y(yaw));
    }

    /// A box of timber posts and beams about `at`, turned by `yaw`: posts at every crossing of
    /// `x` and `z` that lies on the edge of the plan, beams round it at every height of `y` after
    /// the first, and braces in every other field.
    pub fn cage(&mut self, at: DVec3, yaw: f64, x: &[f64], z: &[f64], y: &[f64], wide: f64) {
        let t = DMat3::from_rotation_y(yaw);
        let p = |x: f64, y: f64, z: f64| at + t * v3(x, y, z);
        let (nx, nz) = (x.len() - 1, z.len() - 1);
        for (i, &px) in x.iter().enumerate() {
            for (j, &pz) in z.iter().enumerate() {
                if i == 0 || i == nx || j == 0 || j == nz {
                    for h in y.windows(2) {
                        self.timber_post(p(px, h[0], pz), at.y + h[1], wide);
                    }
                }
            }
        }
        for (k, h) in y.windows(2).enumerate() {
            let c = h[1] - wide * 0.6;
            let field = |w: &mut Self, a: DVec3, b: DVec3, i: usize| {
                w.timber(a + DVec3::Y * c, b + DVec3::Y * c, wide * 0.8, wide * 1.2);
                if (i + k) % 2 == 0 {
                    let up = DVec3::Y * (c - h[0]);
                    let foot = DVec3::Y * (h[0] + wide * 0.4);
                    w.timber(a + foot, b + DVec3::Y * h[0] + up, wide * 0.4, wide * 0.6);
                }
            };
            for i in 0..nx {
                for z in [z[0], z[nz]] {
                    field(self, p(x[i], 0.0, z), p(x[i + 1], 0.0, z), i);
                }
            }
            for i in 0..nz {
                for x in [x[0], x[nx]] {
                    field(self, p(x, 0.0, z[i]), p(x, 0.0, z[i + 1]), i);
                }
            }
        }
    }

    /// A riveted rib in the upright plane through `foot` along `inward`: `outer` and `inner`
    /// are its chords as (inward, up), point across from point. It ends where its outer chord
    /// is `reach` in. Every field is one piece.
    pub fn rib(&mut self, foot: DVec3, inward: DVec3, [outer, inner]: [&[DVec2]; 2], wide: f64, reach: f64) {
        let turn = DMat3::from_cols(inward, DVec3::Y, inward.cross(DVec3::Y));
        let n = outer.len();
        for i in 0..n - 1 {
            if outer[i].x > reach - 0.4 {
                break;
            }
            let k = if outer[i + 1].x > reach { (reach - outer[i].x) / (outer[i + 1].x - outer[i].x) } else { 1.0 };
            let q = [outer[i], outer[i].lerp(outer[i + 1], k), inner[i].lerp(inner[i + 1], k), inner[i]];
            // fields of all ribs that are alike share a shape
            let size = [q[0].x * 3.0 + q[0].y * 7.0, q[1].x * 3.0 + q[1].y * 7.0, q[2].x * 3.0 + q[3].y * 7.0 + wide * 100.0];
            let p = self.shape(1 + 200, size, Stuff::Steel, || lods(|l| lattice_field(q, wide, [true, i == n - 2 || k < 1.0], l), [260.0, 90.0]));
            put(self.m, p, foot, turn);
        }
    }
}

/// A rectangular house whose inside is made of rings, each `d` in from the front.
#[derive(Clone, Copy, Debug)]
pub struct Rings {
    /// Half the size along x and z.
    pub half: DVec2,
}

impl Rings {
    /// Turn, distance of the front and half the length of side `k` (0 = +z, then round to +x).
    pub fn side(&self, k: usize) -> (DMat3, f64, f64) {
        let t = DMat3::from_rotation_y(std::f64::consts::FRAC_PI_2 * k as f64);
        if k % 2 == 0 { (t, self.half.y, self.half.x) } else { (t, self.half.x, self.half.y) }
    }
    /// Point of side `k`: `u` along it, `d` in from the front, `y` up.
    pub fn at(&self, k: usize, u: f64, d: f64, y: f64) -> DVec3 {
        let (t, h, _) = self.side(k);
        t * v3(u, y, h - d)
    }
    /// Way in from side `k`, and along the hip at its +u end.
    pub fn inward(&self, k: usize) -> [DVec3; 2] {
        let t = self.side(k).0;
        [t * -DVec3::Z, t * v3(-1.0, 0.0, -1.0) / SQRT_2]
    }
}

/// Stations between the ends of a stretch: those of `at` that lie inside, and the ends.
pub fn stretch(half: f64, at: &[f64]) -> Vec<f64> {
    let mut v = vec![-half];
    v.extend(at.iter().copied().filter(|u| u.abs() < half - 1.0));
    v.push(half);
    v
}
