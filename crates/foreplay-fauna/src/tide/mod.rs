//! The small life of the Pacific shore: urchins, stars, anemones and sea
//! slugs. None has a front that hunts or a back that flees; what they share is
//! a soft or spiny hide with hundreds of small limbs on it. A [`Kind`] grows
//! into one skinned body, and [`Creep`] lays it on the ground it is on, so
//! that a star hugs the rock under each arm.
//!
//! In millimetres while it grows; `y` is up, and one with a head looks along
//! `z`.

mod anemone;
mod slug;
mod star;
mod urchin;

use crate::coat::smooth;
use crate::flesh::Body;
use crate::gait::{Effort, Pose};
use crate::garibaldi::hash;
use crate::wing::{Clay, Held};
use bevy_math::{Quat, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

/// How its bones are laid.
#[derive(Clone, Copy, Debug)]
pub enum Frame {
    /// One in the middle and a ring of eight round it, this far out and high.
    /// What stands on it sways.
    Ring(f32, f32),
    /// One in the middle and three along each of so many arms, this long.
    Arms(usize, f32),
    /// A row from the nose back, this long.
    Row(f32),
}

/// One kind.
#[derive(Clone, Copy, Debug)]
pub struct Kind {
    pub name: &'static str,
    pub frame: Frame,
    /// Half its width, and its height.
    pub reach: f32,
    pub high: f32,
    /// Metres a second.
    pub pace: f32,
    /// How far its ring sways, in radians.
    pub sway: f32,
    pub(crate) grow: fn(&mut Heap),
}

pub static ALL: &[&Kind] = &[
    &urchin::PURPLE,
    &star::OCHRE,
    &star::PURPLE,
    &star::BAT,
    &star::SUNFLOWER,
    &anemone::GREEN,
    &slug::SHAWL,
    &slug::CLOWN,
];

#[must_use]
pub fn called(name: &str) -> Option<&'static Kind> {
    ALL.iter().find(|k| k.name == name).copied()
}

/// How far out along an arm its three joints lie.
const JOINTS: [f32; 3] = [0.30, 0.56, 0.80];
/// Joints of a row, from the nose.
const ROW: [f32; 5] = [0.10, 0.30, 0.50, 0.70, 0.90];

impl Kind {
    fn bones(&self) -> Vec<Vec3> {
        let round = |a: f32, r: f32, y: f32| vec3(a.sin() * r, y, a.cos() * r);
        let mut all = vec![Vec3::ZERO];
        match self.frame {
            Frame::Ring(r, y) => {
                all.extend((0..8).map(|i| round(i as f32 / 8.0 * TAU, r, y)));
            }
            Frame::Arms(n, long) => {
                for i in 0..n {
                    let a = i as f32 / n as f32 * TAU;
                    all.extend(JOINTS.map(|j| round(a, j * long, 0.0)));
                }
            }
            Frame::Row(long) => {
                all.clear();
                all.extend(ROW.map(|j| vec3(0.0, 0.0, (0.5 - j) * long)));
            }
        }
        all
    }

    /// Which bones hold a place.
    fn held(&self, p: Vec3) -> Held {
        let a = p.x.atan2(p.z).rem_euclid(TAU);
        match self.frame {
            Frame::Ring(..) => {
                let x = a / TAU * 8.0;
                let (i, f) = (x as usize % 8, x.fract());
                let f = smooth(0.0, 1.0, f);
                (
                    [1 + i as u8, 1 + (i as u8 + 1) % 8, 0, 0],
                    [1.0 - f, f, 0.0, 0.0],
                )
            }
            Frame::Arms(n, long) => {
                let i = (a / TAU * n as f32).round() as usize % n;
                let off = a - i as f32 / n as f32 * TAU;
                let off = if off > PI { off - TAU } else { off };
                let x = vec2(p.x, p.z).length() * off.cos() / long;
                let first = 1 + 3 * i as u8;
                // Next to the cleft half of it follows the arm beside it.
                let half = 0.5 / n as f32 * TAU;
                let share = 0.5 * smooth(0.55, 1.0, off.abs() / half);
                let beside = if off > 0.0 { i + 1 } else { i + n - 1 } % n;
                let other = 1 + 3 * beside as u8;
                let marks = [0.0, JOINTS[0], JOINTS[1], JOINTS[2]];
                let id = |first: u8, k: usize| if k == 0 { 0 } else { first + k as u8 - 1 };
                let k = (0..3).find(|k| x < marks[k + 1]).unwrap_or(3);
                let f = if k < 3 {
                    smooth(marks[k], marks[k + 1], x)
                } else {
                    0.0
                };
                let on = (k + 1).min(3);
                (
                    [id(first, k), id(first, on), id(other, k), id(other, on)],
                    [
                        (1.0 - f) * (1.0 - share),
                        f * (1.0 - share),
                        (1.0 - f) * share,
                        f * share,
                    ],
                )
            }
            Frame::Row(long) => {
                let x = 0.5 - p.z / long;
                for k in 0..4 {
                    if x < ROW[k + 1] {
                        let f = smooth(ROW[k], ROW[k + 1], x);
                        return ([k as u8, k as u8 + 1, 0, 0], [1.0 - f, f, 0.0, 0.0]);
                    }
                }
                ([4, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
            }
        }
    }

    /// Its body in metres. `fine` is 1 for one that is seen up close in a
    /// game, 0.2 for one of many, and 5 or more for a portrait.
    #[must_use]
    pub fn body(&'static self, fine: f32) -> Body {
        let mut heap = Heap {
            clay: Clay::default(),
            fine: fine.max(0.05),
            kind: self,
        };
        (self.grow)(&mut heap);
        heap.clay.done(&self.bones())
    }

    /// Its bones at a place: `at` and `yaw` in the world, `time` for what
    /// sways, `ground` the height there at `x` and `z`.
    #[must_use]
    pub fn lie(&self, at: Vec3, yaw: f32, time: f32, ground: &dyn Fn(f32, f32) -> f32) -> Pose {
        let turn = Quat::from_rotation_y(yaw);
        let rest = self.bones();
        // On the ground, with the slope under it.
        let set = |p: Vec3, wide: f32| {
            let q = at + turn * (p * 0.001);
            let y = |dx: f32, dz: f32| ground(q.x + dx, q.z + dz);
            let e = wide * 0.001;
            // Wide enough that it does not sink into pits.
            let mean = 0.2 * (y(0.0, 0.0) + y(e, 0.0) + y(-e, 0.0) + y(0.0, e) + y(0.0, -e));
            let n = vec3(y(-e, 0.0) - y(e, 0.0), 2.0 * e, y(0.0, -e) - y(0.0, e));
            (
                Quat::from_rotation_arc(Vec3::Y, n.normalize_or(Vec3::Y)),
                vec3(q.x, mean + p.y * 0.001, q.z),
            )
        };
        let mut joints = Vec::with_capacity(rest.len());
        match self.frame {
            Frame::Ring(..) => {
                let (tip, base) = set(Vec3::ZERO, 0.6 * self.reach);
                joints.push((tip * turn, base));
                for (i, p) in rest.iter().enumerate().skip(1) {
                    let k = i as f32;
                    let swell = (time * 0.9 + 0.35 * k).sin() + 0.5 * (time * 1.7 + 2.1 * k).sin();
                    let axis = vec3(p.z, 0.0, -p.x).normalize_or(Vec3::X);
                    let own = Quat::from_axis_angle(axis, self.sway * swell);
                    joints.push((tip * turn * own, base + tip * turn * *p * 0.001));
                }
            }
            Frame::Arms(n, long) => {
                let (tip, base) = set(Vec3::ZERO, 0.25 * long);
                joints.push((tip * turn, base));
                for i in 0..n {
                    let a = i as f32 / n as f32 * TAU;
                    // Many arms lie in sheaves: those next to each other
                    // bend alike.
                    let own = if n > 9 {
                        0.5 + 0.30 * (1.3 * a + self.reach).sin() + 0.20 * (3.0 * a).sin()
                    } else {
                        hash(vec2(i as f32, self.reach))
                    };
                    // It feels its way, each arm for itself, very slowly.
                    // Many arms have less room between them.
                    let room = (13.0 / n as f32).min(1.0);
                    let curl =
                        0.95 * room * (own - 0.5) * 2.0 + 0.10 * (time * 0.13 + 9.0 * own).sin();
                    let mut p = vec3(a.sin(), 0.0, a.cos()) * JOINTS[0] * long;
                    for k in 0..3 {
                        let bend = curl * [0.10, 0.45, 1.0][k];
                        let (slope, there) = set(p, 0.10 * long);
                        joints.push((slope * turn * Quat::from_rotation_y(bend), there));
                        if k < 2 {
                            let on = a + bend;
                            p += vec3(on.sin(), 0.0, on.cos()) * (JOINTS[k + 1] - JOINTS[k]) * long;
                        }
                    }
                }
            }
            Frame::Row(long) => {
                for (k, p) in rest.iter().enumerate() {
                    let late = time * 0.7 - 0.8 * k as f32;
                    let side = 0.045 * long * late.sin();
                    let (slope, there) = set(*p + Vec3::X * side, 0.12 * long);
                    let bend = Quat::from_rotation_y(0.16 * late.cos());
                    joints.push((slope * turn * bend, there));
                }
            }
        }
        Pose {
            joints,
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}

/// One that creeps about.
#[derive(Clone, Debug)]
pub struct Creep {
    pub kind: &'static Kind,
    pub at: Vec3,
    pub yaw: f32,
    time: f32,
}

impl Creep {
    #[must_use]
    pub fn new(kind: &'static Kind, at: Vec3, yaw: f32, time: f32) -> Self {
        Self {
            kind,
            at,
            yaw,
            time,
        }
    }

    /// Goes on for `dt` seconds towards `place`. A star needs no turn: it goes
    /// with whichever arm is nearest.
    pub fn step(&mut self, dt: f32, place: Vec3) {
        self.time += dt;
        let off = (place - self.at).with_y(0.0);
        let far = off.length();
        if far < 1e-5 || self.kind.pace <= 0.0 {
            return;
        }
        let mut way = off / far;
        if let Frame::Row(_) = self.kind.frame {
            let miss = (way.x.atan2(way.z) - self.yaw + PI).rem_euclid(TAU) - PI;
            self.yaw += miss.clamp(-0.4, 0.4) * dt;
            way = vec3(self.yaw.sin(), 0.0, self.yaw.cos()) * smooth(1.6, 0.2, miss.abs());
        }
        self.at += way * (self.kind.pace * dt).min(far);
    }

    #[must_use]
    pub fn pose(&self, ground: &dyn Fn(f32, f32) -> f32) -> Pose {
        self.kind.lie(self.at, self.yaw, self.time, ground)
    }
}

/// What it is made of while it grows.
pub(crate) struct Heap {
    clay: Clay,
    pub fine: f32,
    kind: &'static Kind,
}

/// Clouds that fill space, about -1 to 1.
fn cloud(p: Vec3) -> f32 {
    crate::decapod::cloud(p)
}

/// How far the nearest grain is, and a number of its own.
fn grain(p: Vec3) -> (f32, f32) {
    crate::decapod::dots(p)
}

/// The net between cells laid flat on its back: 1 on a cord, and a number of
/// each cell's own.
fn web(p: Vec3, size: f32, cord: f32) -> (f32, f32) {
    let q = vec2(p.x, p.z) / size + 0.30 * vec2(cloud(p / size * 0.7), cloud(p / size * 0.7 + 7.0));
    let base = q.floor();
    let (mut near, mut next, mut own) = (9.0f32, 9.0f32, 0.0);
    for i in -1..=1 {
        for j in -1..=1 {
            let c = base + vec2(i as f32, j as f32);
            let at = c + 0.5 + 0.8 * (vec2(hash(c + 3.0), hash(c + 57.0)) - 0.5);
            let d = at.distance(q);
            if d < near {
                (next, near) = (near, d);
                own = hash(c + 91.0);
            } else {
                next = next.min(d);
            }
        }
    }
    (smooth(cord, 0.3 * cord, next - near), own)
}

/// A soft line through all of them.
fn through(way: &[Vec3], t: f32) -> Vec3 {
    let n = way.len() - 1;
    let x = (t * n as f32).clamp(0.0, n as f32 - 1e-4);
    let (i, f) = (x as isize, x.fract());
    let g = |k: isize| way[(i + k).clamp(0, n as isize) as usize];
    let [p, q, r, s] = [g(-1), g(0), g(1), g(2)];
    0.5 * (2.0 * q
        + (r - p) * f
        + (2.0 * p - 5.0 * q + 4.0 * r - s) * f * f
        + (3.0 * q - p - 3.0 * r + s) * f * f * f)
}

impl Heap {
    /// So many faces for what has `n` in a body seen up close.
    fn many(&self, n: f32, least: usize) -> usize {
        ((n * self.fine.sqrt()) as usize).max(least)
    }

    /// A closed hide: `u` runs round it, `v` from one end to the other.
    fn hide(
        &mut self,
        [round, long]: [f32; 2],
        [rough, clear]: [f32; 2],
        at: impl Fn(f32, f32) -> (Vec3, Vec3),
        out: impl Fn(Vec3) -> Vec3,
    ) {
        let (nu, nv) = (self.many(round, 8), self.many(long, 5));
        let grid: Vec<(Vec3, Vec3)> = (0..=nv)
            .flat_map(|j| (0..=nu).map(move |i| (i, j)))
            .map(|(i, j)| at((i % nu) as f32 / nu as f32, j as f32 / nv as f32))
            .collect();
        let kind = self.kind;
        let hold = |k: usize| kind.held(grid[k].0);
        self.clay
            .sheet(nu, nv, &grid, |k| out(grid[k].0), [rough, -clear], hold);
        self.clay.close(nu, nv);
    }

    /// A small limb along `way`; `size` is how thick, `dye` its colour by the
    /// way to its tip and round it. It goes with the place it stands on.
    fn limb(
        &mut self,
        way: &[Vec3],
        [round, long]: [f32; 2],
        [rough, clear]: [f32; 2],
        size: impl Fn(f32, f32) -> f32,
        dye: impl Fn(f32, f32) -> Vec3,
    ) {
        let (nu, nv) = (self.many(round, 3), self.many(long, 2));
        let mut grid = Vec::with_capacity((nu + 1) * (nv + 1));
        let mut mids = Vec::with_capacity(nv + 1);
        for j in 0..=nv {
            // Closer together at the tip, which is round.
            let t = 1.0 - (1.0 - j as f32 / nv as f32).powf(1.5);
            let mid = through(way, t);
            let run = through(way, (t + 0.02).min(1.0)) - through(way, (t - 0.02).max(0.0));
            let x = run.cross(Vec3::Y).normalize_or(Vec3::X);
            let y = x.cross(run).normalize_or(Vec3::Y);
            mids.push(mid);
            for i in 0..=nu {
                let u = (i % nu) as f32 / nu as f32;
                let (s, c) = (u * TAU).sin_cos();
                grid.push((mid + (x * c + y * s) * size(t, u), dye(t, u)));
            }
        }
        let tip = (way[way.len() - 1] - way[way.len() - 2]).normalize_or(Vec3::Y);
        let held = self.kind.held(way[0]);
        let out = |k: usize| (grid[k].0 - mids[k / (nu + 1)]).normalize_or(tip);
        self.clay
            .sheet(nu, nv, &grid, out, [rough, -clear], |_| held);
        self.clay.close(nu, nv);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn they_are_whole_and_creep() {
        for kind in ALL {
            for fine in [1.0, 0.2] {
                let body = kind.body(fine);
                println!("{} {fine}: {} triangles", kind.name, body.indices.len() / 3);
                let n = body.vertices.len() as u32;
                assert!(body.indices.iter().all(|&i| i < n));
                for v in &body.vertices {
                    assert!(v.pos.is_finite() && v.normal.is_finite() && v.colour.is_finite());
                    assert!((v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3);
                    assert!(v.bones.iter().all(|&b| usize::from(b) < body.rest.len()));
                }
                let wide = body.vertices.iter().map(|v| v.pos.with_y(0.0).length());
                let wide = wide.fold(0.0, f32::max) * 1000.0;
                assert!((wide / kind.reach - 1.0).abs() < 0.15, "{wide} mm");
            }
            let mut it = Creep::new(kind, Vec3::ZERO, 0.4, 0.0);
            let place = vec3(0.2, 0.0, 0.1);
            let hill = |x: f32, z: f32| 0.05 * (x * 6.0).sin() + 0.03 * z;
            for _ in 0..4000 {
                it.step(0.1, place);
                let pose = it.pose(&hill);
                assert_eq!(pose.joints.len(), kind.bones().len());
                assert!(
                    pose.joints
                        .iter()
                        .all(|(q, p)| q.is_finite() && p.is_finite())
                );
            }
            let near = it.at.distance(place);
            assert!(kind.pace <= 0.0 || near < 0.02, "{} m off", near);
        }
    }
}
