// SPDX-License-Identifier: MPL-2.0
//! Named camera spots found in any seeded world (for captures and the
//! number keys in the viewer).

use crate::species;
use crate::world::{Forest, Life};
use bevy_math::{Vec2, Vec3};

trait Xz {
    fn xz2(&self) -> Vec2;
}
impl Xz for Vec3 {
    fn xz2(&self) -> Vec2 {
        Vec2::new(self.x, self.z)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Spot {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
}

impl Spot {
    #[must_use]
    pub fn forward(&self) -> Vec3 {
        Vec3::new(
            self.yaw.cos() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.sin() * self.pitch.cos(),
        )
    }

    fn looking(from: Vec3, at: Vec3) -> Self {
        let d = (at - from).normalize();
        Self {
            pos: from,
            yaw: d.z.atan2(d.x),
            pitch: d.y.asin(),
        }
    }
}

pub const NAMES: [&str; 15] = [
    "floor",
    "undergrowth",
    "rocks",
    "glade",
    "canopy",
    "vista",
    "zenith",
    "oak",
    "birch",
    "maple",
    "spruce",
    "fir",
    "douglas fir",
    "redwood",
    "macro",
];

/// A spot inside dense forest near the world centre.
fn dense_spot(f: &Forest, want: f32) -> Vec3 {
    let mut best = (f32::MAX, Vec3::ZERO);
    for i in 0..4000 {
        let a = i as f32 * 2.399;
        let r = (i as f32).sqrt() * 14.0;
        let (x, z) = (a.cos() * r, a.sin() * r);
        let d = f.terrain.forest_density(x, z);
        let slope = 1.0 - f.terrain.normal(x, z).y;
        let score = (d - want).abs() * 4.0 + slope * 3.0 + r / 3000.0;
        if score < best.0 {
            best = (score, Vec3::new(x, f.terrain.height(x, z), z));
        }
    }
    best.1
}

/// `at`, or a place beside the rock that covers it, with the trunks as far off as can be.
fn beside_rocks(f: &Forest, at: Vec3) -> Vec3 {
    let p = at.xz2();
    let covers = |q: Vec2| {
        f.rocks.iter().find(|r| r.pos.xz2().distance(q) < r.radius * 1.05 + 0.4)
    };
    let Some(rock) = covers(p) else { return at };
    let trunks: Vec<Vec2> = f
        .plants
        .iter()
        .filter(|t| (t.species as usize) < species::FIRST_UNDERSTORY)
        .map(|t| t.pos.xz2())
        .filter(|t| t.distance(p) < rock.radius * 2.0 + 8.0)
        .collect();
    let room = |q: Vec2| trunks.iter().map(|t| t.distance(q)).fold(5.0, f32::min) - q.distance(p) * 0.2;
    let best = (0..96)
        .map(|i| {
            let a = i as f32 * 2.399;
            rock.pos.xz2() + Vec2::new(a.cos(), a.sin()) * (rock.radius * 1.05 + 0.5 + i as f32 * 0.02)
        })
        .filter(|&q| covers(q).is_none())
        .max_by(|&a, &b| room(a).total_cmp(&room(b)))
        .unwrap_or(p);
    Vec3::new(best.x, f.terrain.height(best.x, best.y), best.y)
}

/// The point near `at` whose eye height is clearest of low conifer boughs
/// and trunks, so floor shots look between trees instead of into one.
fn clear_eye(f: &Forest, at: Vec3) -> Vec3 {
    let near: Vec<_> = f
        .plants
        .iter()
        .filter(|p| p.life == Life::Growing && p.pos.xz2().distance(at.xz2()) < 40.0)
        .map(|p| {
            let s = f.scale_of(p);
            let a = &f.archs[p.arch as usize];
            let low = species::ALL[p.species as usize].crown_base * a.height * s < 2.4;
            (
                p.pos.xz2(),
                if low {
                    a.crown_radius * s + 0.6
                } else {
                    0.8 * s.max(0.5)
                },
            )
        })
        .collect();
    let mut best = (f32::MAX, at);
    for i in 0..300 {
        let a = i as f32 * 2.399;
        let r = (i as f32).sqrt() * 1.4;
        let q = at.xz2() + Vec2::new(a.cos(), a.sin()) * r;
        let block: f32 = near
            .iter()
            .map(|(c, rad)| (rad - c.distance(q)).max(0.0))
            .sum();
        let score = block * 10.0 + r * 0.02;
        if score < best.0 {
            best = (score, Vec3::new(q.x, f.terrain.height(q.x, q.y), q.y));
        }
    }
    best.1
}

/// A grown tree of species `name` near `near`.
fn tree_of(f: &Forest, name: &str, near: Vec3) -> Option<(Vec3, f32, f32)> {
    let si = species::ALL.iter().position(|s| s.name == name)?;
    let mut best: Option<(f32, Vec3, f32, f32)> = None;
    for p in &f.plants {
        if p.species as usize != si || p.life != Life::Growing {
            continue;
        }
        let s = f.scale_of(p);
        if s < 0.6 {
            continue;
        }
        let d = p.pos.distance_squared(near);
        if best.is_none_or(|b| d < b.0) {
            let a = &f.archs[p.arch as usize];
            best = Some((d, p.pos, a.height * s, a.crown_radius * s));
        }
    }
    best.map(|b| (b.1, b.2, b.3))
}

#[must_use]
pub fn spot(f: &Forest, name: &str) -> Option<Spot> {
    let floor = dense_spot(f, 1.0);
    let t = &f.terrain;
    Some(match name {
        "solo" | "solo_top" => {
            let p = &f.plants[0];
            let a = &f.archs[p.arch as usize];
            let h = a.height * f.scale_of(p);
            let d = h * 1.25;
            let from = if name == "solo" {
                Vec3::new(d, t.height(d, 0.0) + h * 0.35, d * 0.3)
            } else {
                Vec3::new(h * 0.35, t.height(0.0, 0.0) + h * 0.5, h * 0.1)
            };
            Spot::looking(
                from,
                Vec3::new(
                    0.0,
                    t.height(0.0, 0.0) + h * if name == "solo" { 0.5 } else { 0.62 },
                    0.0,
                ),
            )
        }
        "floor" => {
            let p = clear_eye(f, floor) + Vec3::new(0.0, 1.7, 0.0);
            Spot {
                pos: p,
                yaw: 0.4,
                pitch: 0.08,
            }
        }
        "rocks" => {
            // the biggest outcrop near the forest spot, seen from beside it
            let r = f
                .rocks
                .iter()
                .filter(|r| r.pos.distance(floor) < 500.0)
                .max_by(|a, b| (a.radius * a.height).total_cmp(&(b.radius * b.height)))?;
            let d = Vec3::new(0.8, 0.0, 0.6) * (r.radius * 2.6 + 2.0);
            let from = r.pos + d;
            let from = Vec3::new(from.x, t.height(from.x, from.z) + 1.7, from.z);
            Spot::looking(from, r.pos + Vec3::new(0.0, r.height * 0.45, 0.0))
        }
        // close-ups for material relief (parallax) checks: open ground at
        // the glade looking down, and the big outcrop's face from 2 m
        "ground" => {
            let g = beside_rocks(f, dense_spot(f, 0.35));
            Spot {
                pos: g + Vec3::new(0.0, 1.2, 0.0),
                yaw: 2.2,
                pitch: -0.75,
            }
        }
        "rockface" => {
            let r = f
                .rocks
                .iter()
                .filter(|r| r.pos.distance(floor) < 500.0)
                .max_by(|a, b| (a.radius * a.height).total_cmp(&(b.radius * b.height)))?;
            let d = Vec3::new(0.8, 0.0, 0.6) * (r.radius * 0.75 + 1.5);
            let from = r.pos + d;
            let from = Vec3::new(from.x, t.height(from.x, from.z) + 1.4, from.z);
            Spot::looking(from, r.pos + Vec3::new(0.0, r.height * 0.3, 0.0))
        }
        "glade" => {
            let g = beside_rocks(f, dense_spot(f, 0.35));
            Spot {
                pos: g + Vec3::new(0.0, 1.7, 0.0),
                yaw: 2.2,
                pitch: 0.05,
            }
        }
        "undergrowth" => {
            // knee-high among the ferns, looking at the feet of the trees
            let g = beside_rocks(f, clear_eye(f, dense_spot(f, 0.55)));
            let y = t.height(g.x, g.z) + crate::floor::relief(g.x, g.z) + 0.55;
            Spot {
                pos: Vec3::new(g.x, y, g.z),
                yaw: 2.2,
                pitch: -0.12,
            }
        }
        "canopy" => {
            let p = floor + Vec3::new(0.0, 48.0, 0.0);
            Spot {
                pos: p,
                yaw: 0.7,
                pitch: -0.25,
            }
        }
        "zenith" => {
            let p = clear_eye(f, dense_spot(f, 0.95)) + Vec3::new(0.0, 1.6, 0.0);
            Spot {
                pos: p,
                yaw: 0.4,
                pitch: 1.28,
            }
        }
        "vista" => {
            // the highest point on a ring around the centre, looking back in
            let mut best = (f32::MIN, Vec3::ZERO);
            for i in 0..72 {
                let a = i as f32 / 72.0 * std::f32::consts::TAU;
                let (x, z) = (a.cos() * 900.0, a.sin() * 900.0);
                let h = t.height(x, z);
                if h > best.0 {
                    best = (h, Vec3::new(x, h, z));
                }
            }
            let from = best.1 + Vec3::new(0.0, 140.0, 0.0);
            let to = Vec3::new(0.0, t.height(0.0, 0.0), 0.0);
            let mut s = Spot::looking(from, to);
            s.pitch = s.pitch.max(-0.22);
            s
        }
        "macro" => {
            let (p, h, r) = tree_of(f, "beech", floor).or_else(|| tree_of(f, "maple", floor))?;
            let from = p + Vec3::new(r * 0.75, h * 0.42, r * 0.2);
            Spot::looking(from, p + Vec3::new(r * 0.2, h * 0.55, 0.0))
        }
        sp if species::ALL
            .iter()
            .any(|s| s.name == sp && s.height.0 > 40.0) =>
        {
            // giants: stand near the trunk and look up it
            let (p, h, _) = tree_of(f, sp, floor)?;
            let mut from = p + Vec3::new(7.0, 0.0, 4.0);
            from.y = t.height(from.x, from.z) + 1.7;
            Spot::looking(from, p + Vec3::new(0.0, h * 0.55, 0.0))
        }
        sp => {
            let (p, h, r) = tree_of(f, sp, floor)?;
            let dist = (h * 0.9).max(r * 2.2) + 4.0;
            let raw = p + Vec3::new(dist * 0.8, 0.0, dist * 0.6);
            let mut from = clear_eye(f, raw);
            from.y = t.height(from.x, from.z) + 1.7 + h * 0.12;
            Spot::looking(from, p + Vec3::new(0.0, h * 0.45, 0.0))
        }
    })
}
