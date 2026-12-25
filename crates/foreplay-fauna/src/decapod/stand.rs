//! How it stands and walks: a frame for every bone.

use super::Plan;
use crate::coat::smooth;
use crate::gait::{Effort, Pose};
use bevy_math::{Mat3, Quat, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

/// The turn that lays `z` along `way` with `y` as near to `up` as can be.
pub(super) fn along(way: Vec3, up: Vec3) -> Quat {
    let z = way.normalize_or(Vec3::Z);
    let x = up.cross(z).normalize_or(z.any_orthonormal_vector());
    Quat::from_mat3(&Mat3::from_cols(x, z.cross(x), z))
}

/// How it holds itself.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stance {
    /// Where in its step it is, how far one step goes to its left and ahead,
    /// and how high the feet are lifted.
    pub phase: f32,
    pub step: [f32; 2],
    pub lift: f32,
    /// Sways feelers and claws.
    pub time: f32,
    /// Opens the claws.
    pub threat: f32,
}

/// Bones of the kinds: shell, rings, fan, then arms with four on each side,
/// then legs with three on each, then feelers with one on each,
/// and last the house.
pub(super) struct Bones {
    pub fan: usize,
    pub arm: usize,
    pub leg: usize,
    pub feeler: usize,
    pub house: usize,
    pub all: usize,
}

impl Plan {
    pub(super) fn bones(&self) -> Bones {
        let arm = if self.tail.is_some() { 8 } else { 1 };
        let leg = arm + if self.claw.is_some() { 8 } else { 0 };
        let feeler = leg + 6 * self.legs.len();
        let house = feeler + 2 * self.feelers.len();
        Bones {
            fan: 7,
            arm,
            leg,
            feeler,
            house,
            all: house + usize::from(self.house.is_some()),
        }
    }

    /// How long the stretch on this bone of an arm or leg is.
    #[must_use]
    pub fn reach(&self, bone: usize) -> f32 {
        let ids = self.bones();
        if let Some(k) = bone.checked_sub(ids.leg) {
            let l = self.legs[k / 6].links;
            [l[0].long, l[1].long + l[2].long, l[3].long][k % 3]
        } else {
            let c = self.claw.expect("a claw");
            c.arm[((bone - ids.arm) % 4).min(2)].long
        }
    }

    /// Whether this bone is the hand of a great claw.
    #[must_use]
    pub fn is_hand(&self, bone: usize) -> bool {
        let ids = self.bones();
        self.claw.is_some() && (ids.arm..ids.leg).contains(&bone) && (bone - ids.arm) % 4 == 2
    }

    /// Every bone as it stands on `ground`, which gives the height at a place
    /// to its left and ahead of it. Millimetres.
    #[must_use]
    pub fn stand(&self, s: &Stance, ground: &dyn Fn(f32, f32) -> f32) -> Vec<(Quat, Vec3)> {
        let ids = self.bones();
        let mut all = vec![(Quat::IDENTITY, Vec3::ZERO); ids.all];
        // The shell rides on the mean of the ground under its feet.
        let feet = self
            .legs
            .iter()
            .flat_map(|l| [1.0f32, -1.0].map(|k| (k * l.foot[0], l.foot[1])));
        let n = 2.0 * self.legs.len() as f32;
        let mean = feet.map(|(x, z)| ground(x, z)).sum::<f32>() / n.max(1.0);
        let bob = 0.02 * self.high * (s.phase * TAU * 2.0).sin() * smooth(0.0, 5.0, s.lift);
        let q = Quat::from_rotation_x(-self.nose);
        let body = (q, vec3(0.0, mean + self.high + bob, 0.0));
        all[0] = body;
        let set = |v: Vec3| body.1 + body.0 * v;
        if let Some(h) = self.house {
            // It sways after the steps, about its door.
            let go = smooth(0.0, 1.0, s.lift);
            let sway = go * 0.05 * (s.phase * TAU - 0.9).sin() + 0.008 * (s.time * 0.8).sin();
            let turn = body.0 * Quat::from_rotation_z(sway) * Quat::from_rotation_x(0.5 * sway);
            let door = Vec3::from(h.door);
            all[ids.house] = (turn, set(door) - turn * door);
        }
        if let Some(tail) = self.tail {
            let back = self.shell[0];
            let root = set(vec3(0.0, back[1], back[0] + 3.0));
            // It bends as far as the ground under it allows.
            let hang = |bend: f32, all: &mut Vec<(Quat, Vec3)>| {
                let (mut at, mut turn, mut free) = (root, q, f32::MAX);
                for (i, r) in tail.rings.iter().enumerate() {
                    let sway = 0.012 * (s.time * 0.9 - 0.5 * i as f32).sin();
                    turn *= Quat::from_rotation_x(sway - tail.curl[i] * bend + 0.05 * (1.0 - bend));
                    all[1 + i] = (turn, at);
                    at += turn * vec3(0.0, 0.0, -r[0]);
                    free = free.min(at.y - ground(at.x, at.z) - r[3] - 0.10 * tail.flap);
                }
                // The fan lies flatter than the last ring.
                let flat = turn * Quat::from_rotation_x(0.12);
                all[ids.fan] = (flat, at);
                let end = at + flat * vec3(0.0, 0.0, -tail.fan[1][0]);
                let mid = at.lerp(end, 0.5);
                free.min(end.y - ground(end.x, end.z) - 1.5)
                    .min(mid.y - ground(mid.x, mid.z) - 1.5)
            };
            let mut bend = 1.0;
            while hang(bend, &mut all) < 0.0 && bend > -1.4 {
                bend -= 0.1;
            }
            // As far as it goes, to a hair: it must not hop from one tenth to
            // the next while it walks.
            if bend < 1.0 {
                let (mut free, mut under) = (bend, bend + 0.1);
                for _ in 0..7 {
                    let mid = 0.5 * (free + under);
                    if hang(mid, &mut all) < 0.0 {
                        under = mid;
                    } else {
                        free = mid;
                    }
                }
                hang(free, &mut all);
            }
        }
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let flip = vec3(side, 1.0, 1.0);
            if let Some(c) = self.claw {
                let stout = if i == 0 { 1.0 } else { c.other };
                let mut at = set(Vec3::from(c.root) * flip);
                let wave = 0.05 * (s.time * 0.7 + 1.3 * i as f32).sin();
                for k in 0..3 {
                    let way = (Vec3::from(c.ways[k])
                        + vec3(0.0, wave + 0.25 * s.threat * k as f32, 0.0))
                        * flip;
                    // A hand stands with its moving finger towards the middle.
                    let up = if k == 2 {
                        vec3(-0.75 * side, 0.75, 0.0)
                    } else {
                        Vec3::Y
                    };
                    let turn = body.0 * along(way, up);
                    let b = ids.arm + 4 * i + k;
                    all[b] = (turn, at);
                    at += turn * vec3(0.0, 0.0, c.arm[k].long * if k == 2 { stout } else { 1.0 });
                    if k == 2 {
                        let hand = c.arm[2];
                        let hinge = vec3(0.0, 0.42 * hand.high * stout, c.palm * hand.long * stout);
                        let open = c.open * (1.0 + s.threat) + 0.4 * wave;
                        all[b + 1] = (turn * Quat::from_rotation_x(-open), all[b].1 + turn * hinge);
                    }
                }
            }
            for (k, l) in self.legs.iter().enumerate() {
                let b = ids.leg + 6 * k + 3 * i;
                let root = set(Vec3::from(l.root) * flip);
                // Neighbours and both sides step in turn.
                let t = (s.phase + 0.5 * ((k + i) % 2) as f32 + 0.07 * k as f32).rem_euclid(1.0);
                let (go, up) = if t < 0.65 {
                    (0.5 - t / 0.65, 0.0)
                } else {
                    let f = (t - 0.65) / 0.35;
                    (smooth(0.0, 1.0, f) - 0.5, (f * PI).sin().powi(2))
                };
                let (x, z) = (
                    side * l.foot[0] + go * s.step[0],
                    l.foot[1] + go * s.step[1],
                );
                let foot = vec3(x, ground(x, z) + up * s.lift, z);
                let [thigh, wrist, shin, claw] = l.links.map(|l| l.long);
                // The claw comes down steeply; knee and shin follow.
                let flat =
                    vec3(foot.x - root.x, 0.0, foot.z - root.z).normalize_or(vec3(side, 0.0, 0.0));
                let tip = (flat * 0.42 - Vec3::Y).normalize();
                let end = foot - tip * claw;
                let (a, c) = (thigh, wrist + shin);
                let far = end - root;
                // A knee that is pulled straight would snap: the last bit of
                // its reach it gives up slowly.
                let (tight, most) = (0.93 * (a + c), 0.998 * (a + c));
                let d = far.length().max((a - c).abs() + 0.1);
                let d = if d > tight {
                    most - (most - tight) * ((tight - d) / (most - tight)).exp()
                } else {
                    d
                };
                let way = far.normalize_or(flat);
                let rise = (Vec3::Y - way * way.y).normalize_or(flat);
                let cos = ((a * a + d * d - c * c) / (2.0 * a * d)).clamp(-1.0, 1.0);
                let knee = root + (way * cos + rise * (1.0 - cos * cos).sqrt()) * a;
                // All of a leg bends about one axis, however steep it stands.
                let axle = Vec3::Y.cross(flat);
                let piece = |way: Vec3| along(way, way.cross(axle));
                all[b] = (piece(knee - root), root);
                all[b + 1] = (piece(end - knee), knee);
                all[b + 2] = (piece(foot - end), root + way * d);
            }
            for (k, f) in self.feelers.iter().enumerate() {
                let sway = vec3(
                    0.08 * (s.time * 0.8 + i as f32 * 2.0 + k as f32).sin(),
                    0.06 * (s.time * 1.1 + i as f32 + 2.0 * k as f32).sin(),
                    0.0,
                );
                let turn = body.0 * along((Vec3::from(f.way) + sway) * flip, Vec3::Y);
                all[ids.feeler + 2 * k + i] = (turn, set(Vec3::from(f.root) * flip));
            }
        }
        all
    }
}

/// One that walks about on the ground of a game. In metres and seconds.
#[derive(Clone, Debug)]
pub struct Crawler {
    plan: &'static Plan,
    pub at: Vec3,
    /// Which way it looks: 0 is along +z.
    pub yaw: f32,
    /// Metres a second, to its left and ahead.
    pub speed: [f32; 2],
    pub threat: f32,
    phase: f32,
    time: f32,
}

impl Crawler {
    #[must_use]
    pub fn new(plan: &'static Plan, at: Vec3, yaw: f32, time: f32) -> Self {
        Self {
            plan,
            at,
            yaw,
            speed: [0.0; 2],
            threat: 0.0,
            phase: time.fract(),
            time,
        }
    }

    /// How far one step goes, in metres.
    fn stride(&self) -> f32 {
        let leg = self.plan.legs.first().map_or(0.05, |l| {
            l.links.iter().map(|l| l.long).sum::<f32>() * 0.001
        });
        0.45 * leg
    }

    /// Goes on for `dt` seconds towards `place`, in haste or at its ease.
    pub fn step(&mut self, dt: f32, place: Vec3, hurry: bool) {
        self.time += dt;
        let to = Quat::from_rotation_y(-self.yaw) * (place - self.at);
        let to = vec2(to.x, to.z);
        let far = to.length();
        let long = self.stride();
        let top = long * if hurry { 5.0 } else { 1.1 };
        let ease = smooth(0.2 * long, 2.0 * long, far);
        let mut turn = 0.0;
        let want = if self.plan.sideways {
            // A crab goes with the side that is nearer.
            let side = if to.x < 0.0 { -1.0 } else { 1.0 };
            turn = -(to.y * side).atan2(to.x.abs());
            vec2(side * smooth(0.9, 0.2, turn.abs()), 0.0) * top * ease
        } else {
            if far > 1e-4 {
                turn = to.x.atan2(to.y);
            }
            vec2(0.0, smooth(1.2, 0.3, turn.abs())) * top * ease
        };
        self.yaw += (turn * ease).clamp(-1.2, 1.2) * dt;
        let k = (dt * 5.0).min(1.0);
        self.speed[0] += (want.x - self.speed[0]) * k;
        self.speed[1] += (want.y - self.speed[1]) * k;
        self.at += Quat::from_rotation_y(self.yaw) * vec3(self.speed[0], 0.0, self.speed[1]) * dt;
        // A foot that stands stays where it is: it covers the way that the
        // body goes while it does.
        let v = vec2(self.speed[0], self.speed[1]).length();
        self.phase = (self.phase + dt * 0.65 * v / long).fract();
    }

    /// Its bones in the world, with the height of the ground at `x` and `z`.
    #[must_use]
    pub fn pose(&self, ground: &dyn Fn(f32, f32) -> f32) -> Pose {
        let turn = Quat::from_rotation_y(self.yaw);
        let v = vec2(self.speed[0], self.speed[1]);
        let long = self.stride();
        let go = v.normalize_or_zero() * long * 1000.0;
        let quick = smooth(0.0, 0.3 * long, v.length());
        let s = Stance {
            phase: self.phase,
            step: [go.x * quick, go.y * quick],
            lift: 160.0 * long * quick,
            time: self.time,
            threat: self.threat,
        };
        let below = |x: f32, z: f32| {
            let p = self.at + turn * vec3(x, 0.0, z) * 0.001;
            (ground(p.x, p.z) - self.at.y) * 1000.0
        };
        let joints = self.plan.stand(&s, &below);
        Pose {
            joints: joints
                .into_iter()
                .map(|(q, p)| (turn * q, self.at + turn * p * 0.001))
                .collect(),
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}
