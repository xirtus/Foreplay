// SPDX-License-Identifier: MPL-2.0
//! Parts shared by the historic New York buildings (`foreplay-polyamour::nyc_masonry`).
//!
//! Licensed under `MPL-2.0`.
//!
//! [`Mason`] lays a wall round any right-angled plan course by course, with the corners bonded long
//! and short, stones cut to the slope of an arch, and equal stones sharing a shape. Pointed and
//! round arches come as rings of wedge stones through the whole depth of a wall.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_trim::{lathe, plate};
use crate::roman_arch::vault_panel;
use bevy_math::{DMat3, DVec2, DVec3};
use std::collections::HashMap;

pub(crate) const FT: f64 = 0.3048;

pub(crate) fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
pub(crate) fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// Opening through one course on one edge: from and to along the edge, at the foot and at the
/// top of the course.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cut {
    pub low: [f64; 2],
    pub high: [f64; 2],
}

/// Stone sizes of a wall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bond {
    /// Length aimed at for a stone, and its depth into the wall.
    pub length: f64,
    pub depth: f64,
    /// Width of the open joints and of the dressed edge.
    pub joint: f64,
    pub edge: f64,
    pub stuff: Stuff,
}

/// Lays courses and remembers the shapes of the stones.
#[derive(Default)]
#[allow(missing_debug_implementations)]
pub struct Mason(HashMap<[i64; 8], u32>);

impl Mason {
    fn stone(
        &mut self,
        m: &mut BuildingModel,
        low: [f64; 2],
        high: [f64; 2],
        h: f64,
        b: &Bond,
    ) -> (u32, f64) {
        let mid = (low[0] + low[1]) * 0.5;
        let q = |v: f64| (v * 1000.0).round() as i64;
        let key = [
            q(low[0] - mid),
            q(low[1] - mid),
            q(high[0] - mid),
            q(high[1] - mid),
            q(h),
            q(b.depth),
            q(b.edge),
            b.stuff as i64,
        ];
        let id = *self.0.entry(key).or_insert_with(|| {
            let mut p = vec![v2(low[0] - mid, 0.0), v2(low[1] - mid, 0.0)];
            if high[1] - high[0] > 0.02 {
                p.extend([v2(high[1] - mid, h), v2(high[0] - mid, h)]);
            } else {
                p.push(v2((high[0] + high[1]) * 0.5 - mid, h));
            }
            m.shape(plate(&p, -b.depth, 0.0, b.edge), b.stuff)
        });
        (id, mid)
    }

    /// One course from `y[0]` to `y[1]` round `plan`, a closed right-angled outline as `(x, -z)`,
    /// anticlockwise. `k` counts the courses and staggers the joints. `cuts` gives the openings of
    /// an edge.
    pub fn course(
        &mut self,
        m: &mut BuildingModel,
        plan: &[DVec2],
        y: [f64; 2],
        k: usize,
        b: &Bond,
        cuts: &dyn Fn(usize) -> Vec<Cut>,
    ) {
        let n = plan.len();
        let j = b.joint * 0.5;
        let convex = |i: usize| {
            let (a, p, c) = (plan[(i + n - 1) % n], plan[i], plan[(i + 1) % n]);
            (p - a).perp_dot(c - p) > 0.0
        };
        for e in 0..n {
            let (a, c) = (plan[e], plan[(e + 1) % n]);
            let len = a.distance(c);
            if len < 0.05 {
                continue;
            }
            let d = (c - a) / len;
            let out = v3(d.y, 0.0, d.x);
            let yaw = out.x.atan2(out.z);
            // at each corner one of the two walls runs through, by turns
            let from = if convex(e) && (k + e) % 2 == 0 {
                b.depth
            } else {
                0.0
            };
            let to = if convex((e + 1) % n) && (k + e + 1) % 2 == 1 {
                len - b.depth
            } else {
                len
            };
            if to - from < 0.05 {
                continue;
            }
            let mut holes = cuts(e);
            holes.sort_by(|p, q| p.low[0].total_cmp(&q.low[0]));
            let mut runs: Vec<([f64; 2], [f64; 2])> = Vec::new();
            let mut left = [from, from];
            for h in &holes {
                runs.push((left, [h.low[0], h.high[0]]));
                left = [h.low[1], h.high[1]];
            }
            runs.push((left, [to, to]));
            for (l, r) in runs {
                let w = r[0].min(r[1]) - l[0].max(l[1]);
                if w < 0.06 {
                    continue;
                }
                let base = l[0].max(l[1]);
                let c = (w / b.length).round().max(1.0);
                let step = w / c;
                let mut at: Vec<f64> = (1..c as usize).map(|i| base + step * i as f64).collect();
                if k % 2 == 1 && w > b.length * 0.9 {
                    at = (0..c as usize)
                        .map(|i| base + step * (i as f64 + 0.5))
                        .collect();
                }
                let mut p = l;
                for s in 0..=at.len() {
                    let q = at.get(s).map_or(r, |v| [*v, *v]);
                    let (id, mid) = self.stone(
                        m,
                        [p[0] + j, q[0] - j],
                        [p[1] + j, q[1] - j],
                        y[1] - y[0] - b.joint,
                        b,
                    );
                    let g = a + d * mid;
                    m.stand(id, v3(g.x, y[0], -g.y), yaw);
                    p = q;
                }
            }
        }
    }

    /// Courses about `size` high between two levels, all with the same plan and no openings.
    pub fn wall(
        &mut self,
        m: &mut BuildingModel,
        plan: &[DVec2],
        y: [f64; 2],
        size: f64,
        b: &Bond,
    ) {
        for (k, c) in levels(y[0], y[1], size).into_iter().enumerate() {
            self.course(m, plan, c, k, b, &|_| vec![]);
        }
    }
}

/// Even courses of about `size` between two heights.
pub fn levels(a: f64, b: f64, size: f64) -> Vec<[f64; 2]> {
    let n = ((b - a) / size).round().max(1.0);
    (0..n as usize)
        .map(|i| [a + (b - a) * i as f64 / n, a + (b - a) * (i + 1) as f64 / n])
        .collect()
}

/// Rectangle as `(x, -z)`, anticlockwise.
pub fn rect_plan(lo: DVec2, hi: DVec2) -> Vec<DVec2> {
    vec![
        v2(lo.x, -hi.y),
        v2(hi.x, -hi.y),
        v2(hi.x, -lo.y),
        v2(lo.x, -lo.y),
    ]
}

/// Arch of two arcs that meet at the crown: half the opening and the rise. A round arch has
/// `rise == half`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pointed {
    pub half: f64,
    pub rise: f64,
}

impl Pointed {
    pub fn radius(&self) -> f64 {
        (self.half * self.half + self.rise * self.rise) / (2.0 * self.half)
    }
    /// Half the width at the height `h` over the springing, `ring` outside the soffit.
    pub fn half_at(&self, h: f64, ring: f64) -> f64 {
        let r = self.radius();
        (((r + ring).powi(2) - h * h).max(0.0).sqrt() - (r - self.half)).max(0.0)
    }
    /// Height of the crown, `ring` outside the soffit.
    pub fn crown(&self, ring: f64) -> f64 {
        let r = self.radius();
        ((r + ring).powi(2) - (r - self.half).powi(2))
            .max(0.0)
            .sqrt()
    }
    /// Outlines of the wedge stones of the right half from the springing up, `n` of them.
    pub fn wedges(&self, ring: f64, n: u32) -> Vec<Vec<DVec2>> {
        let r = self.radius();
        let cx = self.half - r;
        let end = (-cx / r).clamp(-1.0, 1.0).acos();
        let p = |rad: f64, a: f64| v2(cx + rad * a.cos(), rad * a.sin());
        (0..n)
            .map(|i| {
                let (a, b) = (
                    end * f64::from(i) / f64::from(n),
                    end * f64::from(i + 1) / f64::from(n),
                );
                let mut o: Vec<DVec2> = (0..=3)
                    .map(|k| p(r + ring, a + (b - a) * f64::from(k) / 3.0))
                    .collect();
                if i + 1 == n {
                    // the top stone is cut plumb at the crown
                    o.retain(|q| q.x > 1e-3);
                    o.push(v2(0.0, self.crown(ring)));
                }
                o.extend(
                    (0..=3)
                        .rev()
                        .map(|k| p(r, a + (b - a) * f64::from(k) / 3.0)),
                );
                o.dedup_by(|x, y| x.distance(*y) < 2e-3);
                o
            })
            .collect()
    }
}

/// Wedge stones of an arch through a wall, front and back alike. `at` is the middle of the
/// springing line in the middle of the wall's thickness, `yaw` turns +Z out of the front.
#[allow(clippy::too_many_arguments)]
pub fn arch_through(
    m: &mut BuildingModel,
    at: DVec3,
    yaw: f64,
    a: &Pointed,
    ring: f64,
    n: u32,
    thick: f64,
    slices: u32,
    edge: f64,
    stuff: Stuff,
) {
    let slices = slices.max(1);
    let d = thick * 0.5 / f64::from(slices);
    for w in a.wedges(ring, n) {
        let mirrored: Vec<DVec2> = w.iter().rev().map(|p| v2(-p.x, p.y)).collect();
        for o in [w, mirrored] {
            let mid = o.iter().fold(DVec2::ZERO, |s, p| s + *p) / o.len() as f64;
            let o: Vec<DVec2> = o.iter().map(|p| *p - mid).collect();
            let s = m.shape(plate(&o, -d + 0.004, 0.0, edge), stuff);
            for side in 0..2 {
                let turn = yaw + std::f64::consts::PI * f64::from(side);
                let r = DMat3::from_rotation_y(turn);
                // seen from behind the stone of the other half stands here
                for k in 0..slices {
                    m.stand(
                        s,
                        at + r * v3(mid.x, mid.y, thick * 0.5 - d * f64::from(k)),
                        turn,
                    );
                }
            }
        }
    }
}

/// Flagstaff `h` high with a gilt ball; the flag flies towards +X of `yaw`.
pub fn flagstaff(m: &mut BuildingModel, at: DVec3, h: f64, flag: DVec2, yaw: f64) {
    let r = 0.012 * h;
    let bears = m.bears;
    m.bears = false;
    m.once(
        lathe(
            &[
                v2(0.0, 0.0),
                v2(r * 1.6, 0.0),
                v2(r * 1.6, 0.25),
                v2(r, 0.3),
                v2(r * 0.5, h),
                v2(0.0, h),
            ],
            at,
            12,
        ),
        Stuff::PaintedWood,
    );
    m.once(
        lathe(
            &[
                v2(0.0, h),
                v2(r, h + r * 0.6),
                v2(r * 1.3, h + r * 1.6),
                v2(r, h + r * 2.6),
                v2(0.0, h + r * 3.2),
            ],
            at,
            12,
        ),
        Stuff::Gilt,
    );
    // the cloth in squares, each two millimetres thick
    let turn = DMat3::from_rotation_y(yaw);
    let cloth = |a: f64, b: f64, d: f64| {
        let wave = |a: f64| 0.07 * flag.x * a.sqrt() * (a * 9.0 + b * 1.3).sin();
        at + turn
            * v3(
                r + a * flag.x * 0.93,
                h * 0.985 - flag.y + b * flag.y - 0.12 * flag.x * a * a,
                wave(a) + d,
            )
    };
    let n = (flag / 0.95).ceil().max(DVec2::ONE);
    let mut share = |i: f64, j: f64| {
        let (u, v) = ([i / n.x, (i + 1.0) / n.x], [j / n.y, (j + 1.0) / n.y]);
        let mut mesh = vault_panel(&cloth, u, v, 0.002, None, 12, 0.0002);
        for p in &mut mesh.vertices {
            // place on the whole flag, for its pattern
            let q = turn.transpose() * (DVec3::from(p.pos.map(f64::from)) - at);
            let a = ((q.x - r) / (flag.x * 0.93)).clamp(0.0, 1.0);
            let b = ((q.y - h * 0.985 + flag.y + 0.12 * flag.x * a * a) / flag.y).clamp(0.0, 1.0);
            p.uv = [a as f32, b as f32];
        }
        m.once(mesh, Stuff::Cloth);
    };
    for i in 0..n.x as usize {
        for j in 0..n.y as usize {
            share(i as f64, j as f64);
        }
    }
    m.bears = bears;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pointed_arch_meets_its_rise() {
        let a = Pointed {
            half: 5.14,
            rise: 11.9,
        };
        assert!((a.half_at(0.0, 0.0) - 5.14).abs() < 1e-9);
        assert!((a.crown(0.0) - 11.9).abs() < 1e-9);
        assert!(a.half_at(11.9, 0.0) < 1e-6);
        let w = a.wedges(1.2, 14);
        assert_eq!(w.len(), 14);
        // the stones of a half fill the band between soffit and back
        let area: f64 = w
            .iter()
            .map(|o| {
                (0..o.len())
                    .map(|i| o[i].perp_dot(o[(i + 1) % o.len()]))
                    .sum::<f64>()
                    * 0.5
            })
            .sum();
        assert!(area > 10.0 && area < 25.0, "{area}");
        assert!(w.iter().all(|o| {
            (0..o.len())
                .map(|i| o[i].perp_dot(o[(i + 1) % o.len()]))
                .sum::<f64>()
                > 0.0
        }));
    }

    #[test]
    fn courses_close_round_a_plan_with_inside_corners() {
        let mut m = BuildingModel::default();
        let plan = [
            v2(0.0, 0.0),
            v2(10.0, 0.0),
            v2(10.0, 4.0),
            v2(6.0, 4.0),
            v2(6.0, 8.0),
            v2(0.0, 8.0),
        ];
        let b = Bond {
            length: 1.5,
            depth: 0.6,
            joint: 0.006,
            edge: 0.02,
            stuff: Stuff::Granite,
        };
        Mason::default().wall(&mut m, &plan, [0.0, 2.0], 0.5, &b);
        let (lo, hi) = m.bounds().unwrap();
        assert!((lo - v3(0.0, 0.0, -8.0)).length() < 0.02, "{lo}");
        assert!((hi - v3(10.0, 2.0, 0.0)).length() < 0.02, "{hi}");
    }
}
