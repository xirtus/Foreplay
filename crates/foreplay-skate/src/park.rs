// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A poured concrete skate park, grown from a seed.
//!
//! The basin's outline is a few circles and a rounded box melted together; the
//! distance to that outline shapes the walls, so every transition is a true arc
//! and corners, hips and bowls come out of the outline by themselves. A funbox,
//! a ledge, a rail and a manual pad stand on the floor between them. Everything
//! is one height function, so what is drawn is what is ridden. Nothing is flat:
//! floors fall towards a drain and carry the slight waves of hand-finished
//! concrete, the deck falls outward and runs into rolling ground.

use crate::SkateMesh;
use bevy_math::{Vec2, Vec3};
use foreplay_physics::skate_v2::{GrindRail, SkateEnvironment, SkateField};
use std::sync::Arc;

/// What to grow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParkSpec {
    pub seed: u64,
    /// Half the length and width of the basin (`m`).
    pub half: Vec2,
    /// Radius of the transitions in the street half and in the deep bowl (`m`).
    pub radius: [f32; 2],
    /// Steepness at the lip there (`°`).
    pub steep: [f32; 2],
    /// Metres of air between two kickers in place of the funbox; 0 for none.
    pub gap: f32,
}

impl ParkSpec {
    /// Twice the speed: long run-ups, a deep bowl near vertical and a gap to jump.
    #[must_use]
    pub fn big(seed: u64) -> Self {
        Self {
            seed,
            half: Vec2::new(33.0, 15.0),
            radius: [2.8, 4.0],
            steep: [68.0, 81.0],
            gap: 6.4,
        }
    }
}

impl Default for ParkSpec {
    fn default() -> Self {
        Self {
            seed: 1,
            half: Vec2::new(18.5, 10.0),
            radius: [2.0, 2.7],
            steep: [64.0, 76.0],
            gap: 0.0,
        }
    }
}

/// Something on the floor of the park, turned by `yaw` about +Y (its long side
/// is its local x).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Obstacle {
    pub kind: ObstacleKind,
    pub at: Vec2,
    pub yaw: f32,
    /// Half length and half width of the top (`m`).
    pub half: Vec2,
    pub height: f32,
    /// Length of the banks around the top (`m`), 0 for upright sides.
    pub bank: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ObstacleKind {
    Funbox,
    /// Two curved kickers face to face; `half.x` is half the way between their
    /// lips, `bank` the length of each.
    Gap,
    Ledge,
    ManualPad,
    Rail,
}

impl Obstacle {
    /// Unit vector along the long side.
    #[must_use]
    pub fn along(&self) -> Vec2 {
        Vec2::new(self.yaw.cos(), -self.yaw.sin())
    }

    fn local(&self, p: Vec2) -> Vec2 {
        let (d, a) = (p - self.at, self.along());
        Vec2::new(d.dot(a), d.dot(Vec2::new(-a.y, a.x)))
    }

    fn world(&self, l: Vec2) -> Vec2 {
        let a = self.along();
        self.at + a * l.x + Vec2::new(-a.y, a.x) * l.y
    }

    /// Height it adds to the floor.
    fn rise(&self, p: Vec2) -> f32 {
        let l = self.local(p).abs() - self.half;
        match self.kind {
            ObstacleKind::Rail => 0.0,
            ObstacleKind::Funbox => {
                if !self.height.is_finite() || self.height <= 0.0 {
                    return 0.0;
                }
                if !self.bank.is_finite() || self.bank <= 1e-6 {
                    return if l.max_element() <= 0.0 {
                        self.height
                    } else {
                        0.0
                    };
                }
                let slope = self.height / self.bank;
                let side = self.height - l.x.max(l.y) * slope;
                // The hand-floated edges are a few centimetres round.
                let top = -smax(-self.height, -side, 0.03);
                smax(top, 0.0, 0.03)
            }
            ObstacleKind::Gap => {
                // An arc up to the lip, the same arc down behind the other one.
                let (h, long) = (self.height, self.bank);
                if !h.is_finite() || !long.is_finite() || h <= 1e-6 || long <= 1e-6 {
                    return 0.0;
                }
                let r = (h * h + long * long) / (2.0 * h);
                let up = (long - l.x).clamp(0.0, long);
                let ramp = r - (r * r - up * up).max(0.0).sqrt();
                // Steep backs and sides, so that everything is one height function.
                let back = h + l.x.min(0.0) * 3.2;
                let side = ramp - l.y.max(0.0) * 3.2;
                smax(-smax(-back, -side, 0.03), 0.0, 0.02)
            }
            _ if l.max_element() <= 0.0 => self.height,
            _ => 0.0,
        }
    }
}

/// `max(a, b)`, rounded where they meet.
fn smax(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.max(b) + h * h * k * 0.25
}

/// SplitMix64, the same on every machine.
struct Dice(u64);

impl Dice {
    fn roll(&mut self, from: f32, to: f32) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        from + (to - from) * ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The park's shape.
#[derive(Clone, Debug)]
pub struct Shape {
    pub spec: ParkSpec,
    /// Middle and radius of the round parts of the outline; the first is the
    /// deep bowl.
    pub circles: Vec<(Vec2, f32)>,
    core: (Vec2, f32),
    pub obstacles: Vec<Obstacle>,
    waves: [(Vec2, f32); 5],
    hills: [(Vec2, f32); 4],
}

impl Shape {
    fn grow(spec: &ParkSpec) -> Self {
        let mut d = Dice(spec.seed.wrapping_mul(0x2545_F491_4F6C_DD1D));
        let (l, w) = (spec.half.x, spec.half.y);
        let flip = if d.roll(0.0, 1.0) < 0.5 { 1.0 } else { -1.0 };
        let deep = d.roll(0.76, 0.84) * w;
        let shallow = d.roll(0.62, 0.74) * w;
        let circles = vec![
            (Vec2::new(deep - l, flip * d.roll(0.12, 0.26) * w), deep),
            (
                Vec2::new(l - shallow, -flip * d.roll(0.10, 0.34) * w),
                shallow,
            ),
            (
                Vec2::new(d.roll(-0.16, 0.10) * l, flip * d.roll(0.36, 0.46) * w),
                d.roll(0.58, 0.66) * w,
            ),
            (
                Vec2::new(d.roll(0.16, 0.36) * l, -flip * d.roll(0.34, 0.44) * w),
                d.roll(0.56, 0.64) * w,
            ),
        ];
        let core = (
            Vec2::new(l * d.roll(0.64, 0.72), w * d.roll(0.69, 0.75)),
            w * d.roll(0.38, 0.50),
        );
        let mut wave = |long: f32, high: f32| {
            let (a, k) = (
                d.roll(0.0, std::f32::consts::TAU),
                std::f32::consts::TAU / long,
            );
            (Vec2::from_angle(a) * k, high)
        };
        let waves = [
            wave(9.0, 0.012),
            wave(6.1, 0.008),
            wave(4.3, 0.004),
            wave(2.9, 0.0018),
            wave(2.3, 0.0012),
        ];
        let hills = [
            wave(47.0, 1.0),
            wave(29.0, 0.55),
            wave(17.0, 0.28),
            wave(8.0, 0.08),
        ];
        // The street line runs down the middle; ledge and pad on one side, rail on the other.
        let yaw = d.roll(-0.05, 0.05);
        let mid = d.roll(-0.02, 0.08) * l;
        let side = w * 0.42;
        let place = |kind, x: f32, z: f32, half: [f32; 2], height, bank| Obstacle {
            kind,
            at: Vec2::new(x, z),
            yaw,
            half: Vec2::from(half),
            height,
            bank,
        };
        let mut obstacles = vec![
            place(
                ObstacleKind::Funbox,
                mid,
                0.0,
                [d.roll(1.0, 1.3), d.roll(1.1, 1.4)],
                d.roll(0.50, 0.60),
                d.roll(1.5, 1.7),
            ),
            place(
                ObstacleKind::Rail,
                mid - 0.4,
                flip * side,
                [d.roll(2.2, 2.7), 0.025],
                d.roll(0.34, 0.40),
                0.0,
            ),
            place(
                ObstacleKind::Ledge,
                mid - d.roll(0.2, 1.0),
                -flip * side,
                [d.roll(1.9, 2.3), 0.26],
                d.roll(0.36, 0.42),
                0.0,
            ),
            place(
                ObstacleKind::ManualPad,
                mid + d.roll(8.6, 9.2),
                d.roll(-0.3, 0.3),
                [d.roll(2.3, 2.6), 0.95],
                d.roll(0.15, 0.18),
                0.0,
            ),
        ];
        if spec.gap > 0.0 {
            let o = &mut obstacles[0];
            o.kind = ObstacleKind::Gap;
            o.half = Vec2::new(spec.gap * 0.5, 1.9);
            o.height = 1.25;
            o.bank = 4.2;
            // Room to land: the pad moves on.
            obstacles[3].at.x += spec.gap * 0.5 + 5.5;
        }
        Self {
            spec: *spec,
            circles,
            core,
            obstacles,
            waves,
            hills,
        }
    }

    fn outline_raw_and_grad(&self, p: Vec2) -> (f32, Vec2) {
        const K: f32 = 2.6;
        let (half, round) = self.core;
        let sx = if p.x < 0.0 { -1.0 } else { 1.0 };
        let sy = if p.y < 0.0 { -1.0 } else { 1.0 };
        let q = p.abs() - half + Vec2::splat(round);
        let (mut d, mut grad) = if q.x > 0.0 || q.y > 0.0 {
            let q_pos = q.max(Vec2::ZERO);
            let len = q_pos.length();
            (len - round, Vec2::new(sx * q_pos.x, sy * q_pos.y) / len)
        } else if q.x > q.y {
            (q.x - round, Vec2::new(sx, 0.0))
        } else {
            (q.y - round, Vec2::new(0.0, sy))
        };
        for &(c, r) in &self.circles {
            let thresh = r + d + K;
            if thresh <= 0.0 {
                continue;
            }
            let delta = p - c;
            let dist_sq = delta.length_squared();
            if dist_sq >= thresh * thresh {
                continue;
            }
            let dist = dist_sq.sqrt();
            let a = -d;
            let b = r - dist;
            let diff = a - b;
            let circle_grad = if dist > 1e-12 {
                delta / dist
            } else {
                Vec2::ZERO
            };
            if diff <= -K {
                d = -b;
                grad = circle_grad;
            } else {
                let h = (K - diff.abs()) / K;
                d = -(a.max(b) + h * h * K * 0.25);
                let t = 0.5 + diff / (2.0 * K);
                grad = grad * t + circle_grad * (1.0 - t);
            }
        }
        (d, grad)
    }

    fn lip_and_grad(&self, p: Vec2) -> (f32, Vec2) {
        let (d, grad) = self.outline_raw_and_grad(p);
        (d / grad.length().max(0.6), grad)
    }

    /// Distance to the lip: negative inside the basin (`m`).
    #[must_use]
    pub fn lip(&self, p: Vec2) -> f32 {
        self.lip_and_grad(p).0
    }

    /// Transition radius and steepness (`rad`) around `p`.
    fn wall(&self, p: Vec2) -> (f32, f32) {
        let (c, r) = self.circles[0];
        let deep = smooth(1.25 - (p.distance(c) - r * 0.4) / 9.0);
        let mix = |v: [f32; 2]| v[0] + (v[1] - v[0]) * deep;
        (mix(self.spec.radius), mix(self.spec.steep).to_radians())
    }

    fn ripple(&self, p: Vec2) -> f32 {
        self.waves
            .iter()
            .map(|(k, a)| a * (k.dot(p) + a * 900.0).sin())
            .sum()
    }

    fn base_with_lip(&self, p: Vec2, d: f32) -> f32 {
        let ground = if d < 0.0 {
            let (r, steep) = self.wall(p);
            let across = (r * steep.sin() + d).max(0.0) / r;
            let floor = -r * (1.0 - steep.cos());
            floor + r * (1.0 - (1.0 - across * across).max(0.0).sqrt())
        } else {
            let away = smooth((d - 3.0) / 16.0);
            let hills: f32 = self
                .hills
                .iter()
                .map(|(k, a)| a * (k.dot(p) + a * 7.0).sin())
                .sum();
            -0.018 * d.min(3.6) + away * (1.5 + 1.5 * hills) + (d - 3.6).clamp(0.0, 60.0) * 0.045
        };
        ground + self.ripple(p)
    }

    /// The ground without obstacles.
    #[must_use]
    pub fn base(&self, p: Vec2) -> f32 {
        self.base_with_lip(p, self.lip(p))
    }

    /// The riding surface.
    #[must_use]
    pub fn height(&self, p: Vec2) -> f32 {
        let d = self.lip(p);
        let rise = if d < 0.0 {
            self.obstacles.iter().map(|o| o.rise(p)).fold(0.0, f32::max)
        } else {
            0.0
        };
        self.base_with_lip(p, d) + rise
    }

    /// Drawn ground with a precomputed lip distance.
    fn poured_with_lip(&self, p: Vec2, d: f32) -> f32 {
        let rise = if d < 0.0 {
            self.obstacles
                .iter()
                .filter(|o| matches!(o.kind, ObstacleKind::Funbox | ObstacleKind::Gap))
                .map(|o| o.rise(p))
                .fold(0.0, f32::max)
        } else {
            0.0
        };
        self.base_with_lip(p, d) + rise
    }

    /// Drawn ground: the funbox is part of the pour, boxes are their own mesh.
    fn poured(&self, p: Vec2) -> f32 {
        self.poured_with_lip(p, self.lip(p))
    }
}

/// A grown park.
#[derive(Clone, Debug)]
pub struct Park {
    pub shape: Arc<Shape>,
    pub field: SkateField,
    /// The lip, once round (`m`).
    pub coping: Vec<Vec3>,
    pub rails: Vec<GrindRail>,
}

/// Radius of the steel pipe on the lip and of the rail (`m`).
pub const COPING_RADIUS: f32 = 0.03;

impl Park {
    #[must_use]
    pub fn grow(spec: &ParkSpec) -> Self {
        let shape = Arc::new(Shape::grow(spec));
        let mut rails = Vec::new();
        for o in &shape.obstacles {
            let line = |z: f32| {
                let n = 12;
                (0..=n)
                    .map(|i| {
                        let p = o.world(Vec2::new(o.half.x * (2.0 * i as f32 / n as f32 - 1.0), z));
                        Vec3::new(p.x, shape.base(p) + o.height, p.y)
                    })
                    .collect::<Vec<_>>()
            };
            match o.kind {
                ObstacleKind::Rail => {
                    rails.push(GrindRail::polyline(line(0.0), COPING_RADIUS, 0.35))
                }
                ObstacleKind::Ledge => {
                    for side in [-1.0, 1.0] {
                        rails.push(GrindRail::polyline(
                            line(side * (o.half.y - 0.03)),
                            0.02,
                            0.6,
                        ));
                    }
                }
                _ => {}
            }
        }
        let f = shape.clone();
        Self {
            coping: trace_lip(&shape),
            field: SkateField::new(move |x, z| f.height(Vec2::new(x, z))),
            shape,
            rails,
        }
    }

    /// Everything the rig rides on.
    #[must_use]
    pub fn environment(&self) -> SkateEnvironment {
        SkateEnvironment {
            field: Some(self.field.clone()),
            rails: self.rails.clone(),
            ..SkateEnvironment::default()
        }
    }

    #[must_use]
    pub fn obstacle(&self, kind: ObstacleKind) -> Option<Obstacle> {
        self.shape.obstacles.iter().find(|o| o.kind == kind).copied()
    }

    /// A point on the surface.
    #[must_use]
    pub fn on(&self, p: Vec2) -> Vec3 {
        Vec3::new(p.x, self.shape.height(p), p.y)
    }

    /// The poured ground from `-half` to `half`, `cell` metres apart. Points
    /// next to the lip are moved onto it, so the edge is clean.
    #[must_use]
    pub fn ground_mesh(&self, half: Vec2, cell: f32) -> SkateMesh {
        let s = &self.shape;
        let (nx, nz) = ((2.0 * half.x / cell) as u32, (2.0 * half.y / cell) as u32);
        let mut m = SkateMesh::default();
        for j in 0..=nz {
            for i in 0..=nx {
                let mut p = Vec2::new(i as f32, j as f32) * cell - half;
                let (d, g) = s.lip_and_grad(p);
                let y = if d.abs() < cell * 0.5 {
                    p -= g.normalize_or_zero() * (d + 1e-4);
                    s.poured(p)
                } else {
                    s.poured_with_lip(p, d)
                };
                m.positions.push(Vec3::new(p.x, y, p.y));
                let e = 0.02;
                let h = |x: f32, z: f32| s.poured(p + Vec2::new(x, z));
                m.normals.push(
                    Vec3::new(h(-e, 0.0) - h(e, 0.0), 2.0 * e, h(0.0, -e) - h(0.0, e)).normalize(),
                );
            }
        }
        for j in 0..nz {
            for i in 0..nx {
                let a = j * (nx + 1) + i;
                let (b, c, d) = (a + 1, a + nx + 1, a + nx + 2);
                // Split along the shorter diagonal so transitions stay smooth.
                let y = |v: u32| m.positions[v as usize].y;
                if (y(a) - y(d)).abs() < (y(b) - y(c)).abs() {
                    m.triangles.extend([[a, c, d], [a, d, b]]);
                } else {
                    m.triangles.extend([[a, c, b], [b, c, d]]);
                }
            }
        }
        m
    }

    /// Ledge or manual pad with a small chamfer; it follows the floor's fall.
    #[must_use]
    pub fn block_mesh(&self, o: &Obstacle) -> SkateMesh {
        const CHAMFER: f32 = 0.012;
        let s = &self.shape;
        let mut m = SkateMesh::default();
        let n = (o.half.x * 2.0 / 0.25).ceil() as i32;
        let ground = |l: Vec2| s.base(o.world(l));
        let at = |x: f32, z: f32, y: f32| {
            let p = o.world(Vec2::new(x, z));
            Vec3::new(p.x, ground(Vec2::new(x, z)) + y, p.y)
        };
        let dir = |x: f32, z: f32, y: f32| {
            let v = o.world(Vec2::new(x, z)) - o.at;
            Vec3::new(v.x, y, v.y).normalize()
        };
        let (hx, hz, top) = (o.half.x, o.half.y, o.height);
        let x = |i: i32| (hx - CHAMFER) * (2.0 * i as f32 / n as f32 - 1.0);
        for i in 0..n {
            let (a, b) = (x(i), x(i + 1));
            let z = hz - CHAMFER;
            m.quad(
                [at(a, -z, top), at(a, z, top), at(b, z, top), at(b, -z, top)],
                Vec3::Y,
            );
            for side in [-1.0, 1.0] {
                let (inner, outer) = (side * z, side * hz);
                m.quad(
                    [
                        at(a, inner, top),
                        at(b, inner, top),
                        at(b, outer, top - CHAMFER),
                        at(a, outer, top - CHAMFER),
                    ],
                    dir(0.0, side, 1.0),
                );
                m.quad(
                    [
                        at(a, outer, top - CHAMFER),
                        at(b, outer, top - CHAMFER),
                        at(b, outer, -0.05),
                        at(a, outer, -0.05),
                    ],
                    dir(0.0, side, 0.0),
                );
            }
        }
        for side in [-1.0, 1.0] {
            let (inner, outer, z) = (side * (hx - CHAMFER), side * hx, hz);
            m.quad(
                [
                    at(inner, -z, top),
                    at(inner, z, top),
                    at(outer, z, top - CHAMFER),
                    at(outer, -z, top - CHAMFER),
                ],
                dir(side, 0.0, 1.0),
            );
            m.quad(
                [
                    at(outer, -z, top - CHAMFER),
                    at(outer, z, top - CHAMFER),
                    at(outer, z, -0.05),
                    at(outer, -z, -0.05),
                ],
                dir(side, 0.0, 0.0),
            );
        }
        m
    }

    /// The pipe on the lip, the rail with its posts.
    #[must_use]
    pub fn steel_mesh(&self) -> SkateMesh {
        // A centimetre proud of deck and wall, as they are set.
        let pipe: Vec<Vec3> = self
            .coping
            .iter()
            .map(|p| *p - Vec3::Y * (COPING_RADIUS - 0.008))
            .collect();
        let mut m = SkateMesh::tube(&pipe, COPING_RADIUS, 14, true);
        if let Some(o) = self.obstacle(ObstacleKind::Rail) {
            if let Some(rail) = self.rails.first() {
                let line: Vec<Vec3> = rail
                    .points
                    .iter()
                    .map(|p| *p - Vec3::Y * COPING_RADIUS)
                    .collect();
                m.append(&SkateMesh::tube(&line, COPING_RADIUS, 16, false));
            }
            for x in [-0.8, 0.0, 0.8] {
                let p = o.world(Vec2::new(x * o.half.x, 0.0));
                let foot = Vec3::new(p.x, self.shape.base(p), p.y);
                m.append(&SkateMesh::tube(
                    &[foot - Vec3::Y * 0.05, foot + Vec3::Y * (o.height - 0.05)],
                    0.022,
                    12,
                    false,
                ));
                m.append(&SkateMesh::tube(
                    &[foot - Vec3::Y * 0.02, foot + Vec3::Y * 0.008],
                    0.07,
                    20,
                    false,
                ));
            }
        }
        m
    }
}

/// Walks once round the lip.
fn trace_lip(s: &Shape) -> Vec<Vec3> {
    const STEP: f32 = 0.12;
    const MAX_SEARCH: usize = 10_000;
    let slope = |p: Vec2| s.lip_and_grad(p).1.normalize_or(Vec2::X);
    let onto = |mut p: Vec2| {
        for _ in 0..4 {
            let (d, g) = s.lip_and_grad(p);
            p -= g.normalize_or(Vec2::X) * d;
        }
        p
    };
    let mut start = s.circles.first().map_or(Vec2::ZERO, |c| c.0);
    for _ in 0..MAX_SEARCH {
        let d = s.lip(start);
        if !d.is_finite() || d >= 0.0 {
            break;
        }
        start.x -= 0.1;
    }
    let start = onto(start);
    let (mut p, mut line) = (start, Vec::new());
    while line.len() < 4000 {
        let g = slope(p);
        line.push(Vec3::new(p.x, s.base(p + g * 0.004), p.y));
        p = onto(p + Vec2::new(-g.y, g.x) * STEP);
        if line.len() > 8 && p.distance(start) < STEP * 0.8 {
            break;
        }
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parks_are_rideable_and_all_different() {
        let mut seen = Vec::new();
        for seed in 1..=8 {
            let park = Park::grow(&ParkSpec {
                seed,
                ..ParkSpec::default()
            });
            assert!(
                (300..2000).contains(&park.coping.len()),
                "seed {seed}: lip of {} points",
                park.coping.len()
            );
            let first = park.coping[0];
            assert!(
                first.distance(*park.coping.last().unwrap()) < 0.3,
                "the lip closes"
            );
            for o in &park.shape.obstacles {
                for x in [-1.0, 1.0] {
                    for z in [-1.0, 1.0] {
                        let p = o.world(o.half * Vec2::new(x, z));
                        assert!(
                            park.shape.lip(p) < -1.95,
                            "seed {seed}: {:?} stands in a wall ({})",
                            o.kind,
                            park.shape.lip(p)
                        );
                    }
                }
            }
            for a in &park.shape.obstacles {
                for b in &park.shape.obstacles {
                    let gap =
                        (a.at - b.at).abs() - a.half - b.half - Vec2::splat(a.bank.max(b.bank));
                    assert!(
                        a == b || gap.max_element() > 0.3,
                        "seed {seed}: {:?} and {:?} touch",
                        a.kind,
                        b.kind
                    );
                }
            }
            let rail = park.obstacle(ObstacleKind::Rail).expect("park has a rail");
            seen.push(Vec3::new(
                park.coping.len() as f32 * 0.12,
                rail.at.x,
                park.shape.circles[0].0.y,
            ));
        }
        for (i, a) in seen.iter().enumerate() {
            assert!(seen[i + 1..].iter().all(|b| a.distance(*b) > 0.05));
        }
    }

    #[test]
    fn walls_are_arcs_and_floors_never_flat() {
        let park = Park::grow(&ParkSpec::default());
        let s = &park.shape;
        let (c, r) = s.circles[0];
        let lip = -s.base(Vec2::new(c.x, c.y)) + s.base(Vec2::new(c.x - r + 0.001, c.y));
        assert!((1.6..2.3).contains(&lip), "deep end is {lip} m");
        let n = park.field.normal(c.x - r + 0.08, c.y);
        assert!(n.y < 0.42, "steep at the lip: {n:?}");
        let mut level = 0;
        for i in 0..400 {
            let p = Vec2::new((i % 20) as f32 * 0.9 - 8.5, (i / 20) as f32 * 0.35 - 3.5);
            level += i32::from(park.field.normal(p.x, p.y).y > 0.999_999);
        }
        assert!(level < 12, "{level} of 400 places are dead level");
    }

    fn outline_raw_ref(s: &Shape, p: Vec2) -> f32 {
        let (half, round) = s.core;
        let q = p.abs() - half + Vec2::splat(round);
        let mut d = q.max(Vec2::ZERO).length() + q.max_element().min(0.0) - round;
        for (c, r) in &s.circles {
            d = -smax(-d, r - p.distance(*c), 2.6);
        }
        d
    }

    fn lip_ref(s: &Shape, p: Vec2) -> f32 {
        const E: f32 = 0.05;
        let d = outline_raw_ref(s, p);
        let gx = outline_raw_ref(s, p + Vec2::X * E) - outline_raw_ref(s, p - Vec2::X * E);
        let gz = outline_raw_ref(s, p + Vec2::Y * E) - outline_raw_ref(s, p - Vec2::Y * E);
        d / (Vec2::new(gx, gz).length() / (2.0 * E)).max(0.6)
    }

    fn height_ref(s: &Shape, p: Vec2) -> f32 {
        let rise = if lip_ref(s, p) < 0.0 {
            s.obstacles.iter().map(|o| o.rise(p)).fold(0.0, f32::max)
        } else {
            0.0
        };
        let (r, steep) = s.wall(p);
        let d = lip_ref(s, p);
        let ground = if d < 0.0 {
            let across = (r * steep.sin() + d).max(0.0) / r;
            let floor = -r * (1.0 - steep.cos());
            floor + r * (1.0 - (1.0 - across * across).max(0.0).sqrt())
        } else {
            let away = smooth((d - 3.0) / 16.0);
            let hills: f32 = s
                .hills
                .iter()
                .map(|(k, a)| a * (k.dot(p) + a * 7.0).sin())
                .sum();
            -0.018 * d.min(3.6) + away * (1.5 + 1.5 * hills) + (d - 3.6).clamp(0.0, 60.0) * 0.045
        };
        ground + s.ripple(p) + rise
    }

    #[test]
    fn big_park_obstacle_lookup_and_degenerate_rise_do_not_panic() {
        let big = Park::grow(&ParkSpec::big(1));
        assert!(big.obstacle(ObstacleKind::Funbox).is_none());
        assert!(big.obstacle(ObstacleKind::Gap).is_some());
        let def = Park::grow(&ParkSpec::default());
        assert!(def.obstacle(ObstacleKind::Funbox).is_some());
        assert!(def.obstacle(ObstacleKind::Gap).is_none());

        // Degenerate obstacles: zero bank, zero height, and equal h == bank (sqrt boundary).
        let base_obs = Obstacle {
            kind: ObstacleKind::Funbox,
            at: Vec2::ZERO,
            yaw: 0.0,
            half: Vec2::new(1.0, 1.0),
            height: 0.5,
            bank: 0.0,
        };
        assert_eq!(base_obs.rise(Vec2::ZERO), 0.5);
        assert_eq!(base_obs.rise(Vec2::new(2.0, 0.0)), 0.0);

        let gap_zero = Obstacle {
            kind: ObstacleKind::Gap,
            height: 0.0,
            bank: 4.0,
            ..base_obs
        };
        assert_eq!(gap_zero.rise(Vec2::new(1.0, 0.0)), 0.0);

        let gap_sq = Obstacle {
            kind: ObstacleKind::Gap,
            height: 2.0,
            bank: 2.0,
            ..base_obs
        };
        assert!(gap_sq.rise(Vec2::new(1.0, 0.0)).is_finite());

        // Degenerate non-finite spec must terminate trace_lip cleanly.
        let bad = Park::grow(&ParkSpec {
            half: Vec2::splat(f32::INFINITY),
            ..ParkSpec::default()
        });
        assert!(bad.coping.len() <= 4000);
    }

    #[test]
    fn analytic_height_matches_reference_across_park() {
        for spec in [ParkSpec::default(), ParkSpec::big(4)] {
            let park = Park::grow(&spec);
            let s = &park.shape;
            let mut max_err = 0.0f32;
            let mut sum_err = 0.0f64;
            let mut count = 0usize;
            for i in 0..100 {
                let x = -spec.half.x * 1.2 + i as f32 * (spec.half.x * 2.4 / 99.0);
                for j in 0..100 {
                    let z = -spec.half.y * 1.2 + j as f32 * (spec.half.y * 2.4 / 99.0);
                    let p = Vec2::new(x, z);
                    // Analytic lip gradient removes the E=0.05 finite-diff curvature bias
                    // (~1.1 mm max on an 81° 4 m bowl wall, < 0.02 mm mean).
                    let err = (s.height(p) - height_ref(s, p)).abs();
                    max_err = max_err.max(err);
                    sum_err += f64::from(err);
                    count += 1;
                    assert_eq!(s.base(p), s.base_with_lip(p, s.lip(p)));
                }
            }
            let mean_err = sum_err / count as f64;
            assert!(
                max_err < 2e-3 && mean_err < 1e-4,
                "height parity error max={max_err} mean={mean_err}"
            );
        }
    }
}
