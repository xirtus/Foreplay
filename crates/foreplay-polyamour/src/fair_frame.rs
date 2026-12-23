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
use crate::building_trim::{join, soft_box};
use crate::fair_court_halls::sheet;
use crate::iron_glass::{Part, lattice_field, lattice_girder, part, put, v2, v3};
use crate::suspension_bridge::{laced, member};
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
    vec![
        PieceLod {
            mesh: make(0),
            min_px: px[0],
        },
        PieceLod {
            mesh: make(1),
            min_px: px[1],
        },
        PieceLod {
            mesh: make(2),
            min_px: 0.0,
        },
    ]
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
        Self {
            m,
            shapes: HashMap::new(),
        }
    }

    fn shape(
        &mut self,
        kind: u8,
        size: [f64; 3],
        stuff: Stuff,
        make: impl FnOnce() -> Vec<PieceLod>,
    ) -> Part {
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
        let p = self.shape(0, [len, depth, wide], Stuff::Steel, || {
            lods(|l| lattice_girder(len, depth, wide, l), [260.0, 90.0])
        });
        put(self.m, p, a, along((b - a) / len));
    }

    /// Laced steel post, `wide` square, in lengths of no more than two storeys.
    pub fn post(&mut self, foot: DVec3, top: f64, wide: f64) {
        let n = ((top - foot.y) / POST).ceil().max(1.0);
        let h = (top - foot.y) / n;
        let p = self.shape(1, [h, wide, 0.0], Stuff::Steel, || {
            lods(
                |l| laced(DVec3::ZERO, DVec3::Y * h, wide, wide, DVec3::X, l.min(1)),
                [200.0, 90.0],
            )
        });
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
            vec![PieceLod {
                mesh: soft_box(
                    v3(0.0, -deep * 0.5, -wide * 0.5),
                    v3(len, deep * 0.5, wide * 0.5),
                    0.01,
                ),
                min_px: 0.0,
            }]
        });
        let d = (b - a) / len;
        let t = if d.y.abs() > 0.999 {
            DMat3::from_cols(DVec3::Y, DVec3::X, -DVec3::Z)
        } else {
            along(d)
        };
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
            vec![PieceLod {
                mesh: soft_box(
                    v3(-size.x * 0.5, -thick, -size.y * 0.5),
                    v3(size.x * 0.5, 0.0, size.y * 0.5),
                    0.0,
                ),
                min_px: 0.0,
            }]
        });
        put(self.m, p, at, DMat3::from_rotation_y(yaw));
    }

    /// Floor over a bay: joists along z, `deep` high, and boards on them, the top at `y`. It lies
    /// on beams whose upper edge is `0.06 + deep` lower.
    pub(crate) fn boards(&mut self, x: [f64; 2], z: [f64; 2], y: f64, deep: f64) {
        let n = ((x[1] - x[0]) / 2.4).round().max(1.0) as i32;
        let step = (x[1] - x[0]) / f64::from(n);
        for i in 0..n {
            let a = x[0] + step * f64::from(i);
            let h = y - 0.06 - deep * 0.5;
            self.timber(v3(a, h, z[0]), v3(a, h, z[1]), 0.14, deep);
            self.m.tint = BOARDS;
            self.slab(
                v3(a + step * 0.5, y, (z[0] + z[1]) * 0.5),
                0.0,
                DVec2::new(step, z[1] - z[0]),
                0.06,
                Stuff::Timber,
            );
            self.m.tint = 0.0;
        }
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
    pub fn rib(
        &mut self,
        foot: DVec3,
        inward: DVec3,
        [outer, inner]: [&[DVec2]; 2],
        wide: f64,
        reach: f64,
    ) {
        let turn = DMat3::from_cols(inward, DVec3::Y, inward.cross(DVec3::Y));
        let n = outer.len();
        for i in 0..n - 1 {
            if outer[i].x > reach - 0.4 {
                break;
            }
            let k = if outer[i + 1].x > reach {
                (reach - outer[i].x) / (outer[i + 1].x - outer[i].x)
            } else {
                1.0
            };
            let q = [
                outer[i],
                outer[i].lerp(outer[i + 1], k),
                inner[i].lerp(inner[i + 1], k),
                inner[i],
            ];
            // fields of all ribs that are alike share a shape
            let size = [
                q[0].x * 3.0 + q[0].y * 7.0,
                q[1].x * 3.0 + q[1].y * 7.0,
                q[2].x * 3.0 + q[3].y * 7.0 + wide * 100.0,
            ];
            let p = self.shape(1 + 200, size, Stuff::Steel, || {
                lods(
                    |l| lattice_field(q, wide, [true, i == n - 2 || k < 1.0], l),
                    [260.0, 90.0],
                )
            });
            put(self.m, p, foot, turn);
        }
    }
}

/// Tone of floor boards, for the material.
pub(crate) const BOARDS: f32 = 5.0;

/// What a strip of roof is covered with.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Cover {
    Tin,
    Glass,
}

/// Purlins and ribs lie this far under the skin of a roof.
pub(crate) const UNDER: f64 = 0.32;

/// Frames, floors and roofs that run round a rectangular house.
pub(crate) struct House<'a, 'b> {
    pub w: Works<'a>,
    pub r: Rings,
    /// Places of the frames along the sides.
    pub at: &'b [Vec<f64>; 2],
}

impl House<'_, '_> {
    /// A line of girders round the house, `d` in at the height `y`.
    pub fn row(&mut self, d: f64, y: f64, depth: f64, wide: f64) {
        for k in 0..4 {
            let us = stretch(self.r.side(k).2 - d, &self.at[k % 2]);
            for u in us.windows(2) {
                self.w.girder(
                    self.r.at(k, u[0], d, y),
                    self.r.at(k, u[1], d, y),
                    depth,
                    wide,
                );
            }
        }
    }

    /// Posts under a line, with one at every corner.
    pub fn posts(&mut self, d: f64, y0: f64, y1: f64, wide: f64) {
        for k in 0..4 {
            let us = stretch(self.r.side(k).2 - d, &self.at[k % 2]);
            for u in &us[..us.len() - 1] {
                self.w.post(self.r.at(k, *u, d, y0), y1, wide);
            }
        }
    }

    /// Members across every frame from `a` to `b`, both (inward, up), and on the hips.
    pub fn across(&mut self, a: DVec2, b: DVec2, depth: f64, wide: f64) {
        for k in 0..4 {
            let half = self.r.side(k).2;
            for &u in &self.at[k % 2] {
                let most = half - u.abs();
                let (lo, hi) = (a.x.min(b.x), a.x.max(b.x));
                if most <= lo + 0.5 {
                    continue;
                }
                let end = if most < hi {
                    a.lerp(b, (most - a.x) / (b.x - a.x))
                } else {
                    b
                };
                let (p, q) = if a.x < b.x {
                    (a, end)
                } else {
                    (
                        if most < hi {
                            a.lerp(b, (a.x - most) / (a.x - b.x))
                        } else {
                            a
                        },
                        b,
                    )
                };
                self.w.girder(
                    self.r.at(k, u, p.x, p.y),
                    self.r.at(k, u, q.x, q.y),
                    depth,
                    wide,
                );
            }
            self.w.girder(
                self.r.at(k, half - a.x, a.x, a.y),
                self.r.at(k, half - b.x, b.x, b.y),
                depth,
                wide,
            );
        }
    }

    /// Roof between two lines, in panels no wider than 2.6 m for glass and 5.2 m for tin.
    pub fn cover(&mut self, a: DVec2, b: DVec2, what: Cover) {
        let m = &mut *self.w.m;
        m.bears = false;
        for k in 0..4 {
            let half = self.r.side(k).2;
            let (la, lb) = (half - a.x, half - b.x);
            let wide = if what == Cover::Glass { 2.6 } else { 5.2 };
            // even panels in the middle, one cut on the hip at each end
            let short = la.min(lb).max(0.0);
            let n = (2.0 * short / wide).round().max(1.0) as usize;
            let mut us: Vec<(f64, f64)> = (0..=n)
                .map(|i| {
                    let u = -short + 2.0 * short * i as f64 / n as f64;
                    (u, u)
                })
                .collect();
            if (la - lb).abs() > 0.05 {
                us.insert(0, (-la, -lb));
                us.push((la, lb));
            }
            for w in us.windows(2) {
                let p = [
                    self.r.at(k, w[0].0, a.x, a.y),
                    self.r.at(k, w[1].0, a.x, a.y),
                ];
                let q = [
                    self.r.at(k, w[0].1, b.x, b.y),
                    self.r.at(k, w[1].1, b.x, b.y),
                ];
                // from the low edge to the high one, so that the outside is up
                let (p, q) = if a.x < b.x {
                    (p, q)
                } else {
                    ([p[1], p[0]], [q[1], q[0]])
                };
                panel(m, p, q, what);
            }
        }
        m.bears = true;
        m.tint = 0.0;
    }
}

/// One panel of roof between a low edge `p` and a high edge `q`; glass comes with its bars.
pub(crate) fn panel(m: &mut BuildingModel, p: [DVec3; 2], q: [DVec3; 2], what: Cover) {
    if what == Cover::Tin {
        m.once(sheet(&p, &q, 0.035), Stuff::Zinc);
        return;
    }
    m.once(sheet(&p, &q, 0.008), Stuff::Glass);
    let mut bars = PieceMesh::default();
    for i in 0..4 {
        let t = f64::from(i) / 4.0;
        let (s, e) = (p[0].lerp(p[1], t), q[0].lerp(q[1], t));
        if s.distance(e) > 0.2 {
            join(
                &mut bars,
                &member(
                    s - DVec3::Y * 0.05,
                    e - DVec3::Y * 0.05,
                    0.045,
                    0.09,
                    DVec3::Y,
                ),
            );
        }
    }
    m.once(bars, Stuff::Steel);
}

/// Inner chord of a great arch across from every point of the outer one: one curve from the pin
/// at the floor to the crown, so the rib is deepest where the roof meets the wall.
/// `low` and `high` pull the curve, as parts of its run and rise.
pub(crate) fn inner_chord(outer: &[DVec2], crown: f64, [low, high]: [DVec2; 2]) -> Vec<DVec2> {
    let last = outer.len() - 1;
    let (a, d) = (outer[0] + v2(1.2, 0.0), outer[last] - DVec2::Y * crown);
    let (b, c) = (a + low * (d - a), a + high * (d - a));
    let curve: Vec<DVec2> = (0..=600)
        .map(|i| {
            let t = f64::from(i) / 600.0;
            let e = 1.0 - t;
            a * e * e * e + b * 3.0 * e * e * t + c * 3.0 * e * t * t + d * t * t * t
        })
        .collect();
    let mut from = 0;
    (0..=last)
        .map(|i| {
            if i == 0 {
                return a;
            }
            if i == last {
                return d;
            }
            let along = (outer[i + 1] - outer[i - 1]).normalize();
            let off = |p: DVec2| (p - outer[i]).dot(along).abs();
            from = (from..=600)
                .min_by(|&p, &q| off(curve[p]).total_cmp(&off(curve[q])))
                .unwrap_or(from);
            curve[from]
        })
        .collect()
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
        if k % 2 == 0 {
            (t, self.half.y, self.half.x)
        } else {
            (t, self.half.x, self.half.y)
        }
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
