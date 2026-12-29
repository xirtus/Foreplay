//! Fat that swings and muscles that carry real weight, on an animal that moves.
//!
//! [`Body::posed`] shows a body in one moment. [`Soft`] remembers the moment
//! before, so a jowl comes after the head, a belly rolls, the fold at the flank
//! gathers when the hind leg comes forward, and a leg's muscles tense as the
//! weight comes onto it. Hair longer than a few centimetres swings by itself on
//! top of that. The shapes are the animal's own: its
//! [`Plan::muscles`] and the pads of [`Plan::soft_parts`]. Every animal is moved
//! by this one file.
//!
//! ```no_run
//! use foreplay_fauna::{Intent, Plan, Soft, Walker};
//! let plan = Plan::pig(1);
//! let body = plan.grow(0.03);
//! let mut soft = Soft::new(&plan, &body);
//! let mut sow = Walker::new(&plan, bevy_math::Vec3::ZERO, 0.0);
//! let dt = 1.0 / 60.0;
//! for _ in 0..60 {
//!     sow.step(dt, &Intent::go(0.8), |_| 0.0);
//!     let skin = soft.posed(&body, &sow.pose(), sow.standing(), dt); // draw it
//! }
//! ```

use crate::flesh::{Body, facing};
use crate::gait::Pose;
use crate::plan::{Plan, bone};
use crate::ridge::Pad;
use bevy_math::{Mat3, Quat, Vec3, vec3};

/// Seconds per tick, so that the frame rate does not matter.
const TICK: f32 = 1.0 / 240.0;
const GRAVITY: f32 = 9.81;
/// Shear stiffness of fat over its density, m^2/s^2: 7.5 kPa, measured on pigs
/// at 37 C (Geerligs 2008, doi 10.3233/BIR-2008-0517), and 920 kg/m^3.
const FAT: f32 = 7500.0 / 920.0;
/// That was measured on movements of a thousandth. How much of it is left when
/// fat swings by a good part of its thickness. GUESS.
const LARGE: f32 = 0.35;
/// Share of the damping that would stop any swing. GUESS.
const DAMPING: f32 = 0.25;
/// Fat gives less when pressed onto the bone than when it slides. GUESS.
const PRESS: f32 = 3.0;
/// No pad swings further than this share of its depth. GUESS.
const REACH: f32 = 0.7;
/// Changes of the bones' speed are evened out over this long, seconds, because
/// feet are set down from one frame to the next. GUESS.
const EVEN: f32 = 0.02;
/// Bones change speed no faster than this, m/s^2. GUESS.
const HARDEST: f32 = 60.0;
/// How much stiffer than a rope the muscles of a tail hold it. GUESS.
const TAIL: f32 = 2.5;
/// How much of the skin's gathering stands out as a bulge. GUESS.
const GATHERS: f32 = 0.7;
/// The forelegs' share of the load of a walking pig, measured (Thorup 2007,
/// doi 10.1017/S1751731107736753); other animals are near it.
const FRONT: f32 = 0.56;
/// Effort of a leg's muscles in an animal that stands on all four, the same as
/// [`crate::Walker`]'s.
const STANDS: f32 = 0.2;
/// Seconds a muscle takes to switch on and to let go: those of young people
/// (Thelen 2003, doi 10.1115/1.1531112). GUESS that animals' are the same.
const RISE: f32 = 0.015;
const FALL: f32 = 0.050;

/// One pad on one side of the animal.
#[derive(Clone, Debug)]
struct Swing {
    pad: Pad,
    /// Which vertices ride on it, and how much of its swing each one makes and
    /// how much it swells.
    skin: Vec<(u32, f32, f32)>,
    /// Triangles in the middle of it, and their area at rest.
    faces: Vec<[u32; 3]>,
    area: f32,
    /// A weight that hangs swings, but the skin round it does not press it out
    /// as it does a fold.
    hangs: bool,
    /// Spring rate over mass, 1/s^2.
    stiff: f32,
    /// Out of the body, seen from its bone.
    out: Vec3,
    at: Vec3,
    speed: Vec3,
    pace: Vec3,
    off: Vec3,
    vel: Vec3,
    swells: f32,
}

/// The soft parts of one animal, from one moment to the next.
#[derive(Clone, Debug)]
pub struct Soft {
    swings: Vec<Swing>,
    hair: sway::Sway,
    /// How far fat and hair move: 0 not at all, 1 true to life.
    pub amount: f32,
    hold: [f32; 4],
    swing: [f32; 4],
    /// Height of the trunk, how fast it rises, and how fast that changes.
    trunk: Vec3,
    left: f32,
    started: bool,
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The same bone on the other side of the animal, or itself in the middle.
fn across(plan: &Plan, bone: usize) -> usize {
    let there = plan.bones[bone].head * vec3(-1.0, 1.0, 1.0);
    let end = plan.bones[bone].tail * vec3(-1.0, 1.0, 1.0);
    let same = |b: &crate::plan::Bone| b.head.distance(there) + b.tail.distance(end) < 1e-3;
    if there.x.abs() + end.x.abs() < 1e-3 { bone } else { plan.bones.iter().position(same).unwrap_or(bone) }
}

fn tensed(was: f32, now: f32, dt: f32) -> f32 {
    let slow = 0.5 + 1.5 * was;
    let time = if now > was { RISE * slow } else { FALL / slow };
    was + (now - was) * (1.0 - (-dt / time).exp())
}

fn area(f: &[u32; 3], at: impl Fn(usize) -> Vec3) -> f32 {
    let [a, b, c] = f.map(|i| at(i as usize));
    0.5 * (b - a).cross(c - a).length()
}

impl Swing {
    fn new(pad: Pad, slack: f32, side: f32, body: &Body) -> Self {
        let turned = |v: Vec3| vec3(v.x * side, v.y, v.z);
        let mut pad = Pad { centre: turned(pad.centre), along: turned(pad.along), ..pad };
        // Its own axes: the way it runs, its height and to the side.
        let along = pad.along.normalize_or(Vec3::Z);
        let across = (Vec3::X - along * along.x).normalize_or(Vec3::Y);
        let own = Mat3::from_cols(along, across.cross(along), across).transpose();
        // Project side pads onto the skin. The udder's paired quarters hang
        // between the legs, where projecting outwards would bind them to the thighs.
        if pad.both_sides && !matches!(pad.name, "fore udder" | "hind udder") {
            let beside = |v: &Vec3| ((own * (*v - pad.centre)) / pad.half).truncate().length();
            let near = body.vertices[..body.under.len()].iter().map(|v| v.pos).filter(|v| v.x * side > 0.0);
            if let Some(skin) = near.filter(|v| beside(v) < 0.8).max_by(|a, b| (a.x * side).total_cmp(&(b.x * side))) {
                pad.centre += own.transpose() * vec3(0.0, 0.0, (own * (skin - pad.centre)).z);
            }
        }
        // A pad that runs along the body hangs from its upper edge; a fold that
        // runs up the body is held along its inner side.
        let hangs = along.y.abs() < 0.7 || slack > 0.0;
        // What hangs straight down, as a tail does, hangs by its whole length.
        let steep = slack > 0.9 && along.y.abs() > 0.7;
        let high = if steep { pad.half.x * along.y.abs() } else { pad.half.y };
        let long = if hangs { 2.0 * high } else { 2.0 * pad.deep };
        let top = pad.centre.y + high;
        let skin: Vec<_> = body
            .vertices
            .iter()
            .enumerate()
            // Locks go where the skin under them goes.
            .filter(|(i, _)| body.roots.is_empty() || body.locks.iter().all(|l| !l.contains(&(*i as u32))))
            .filter_map(|(i, v)| {
                let d = own * (v.pos - pad.centre) / pad.half;
                let rides = smooth(1.7, 0.8, d.length());
                // A tail does not take the rump along.
                let own = |b: usize| v.bones.iter().zip(v.weights).filter(|(k, _)| usize::from(**k) == b).map(|(_, w)| w).sum::<f32>();
                let rides = if steep { rides * own(pad.bones[0]) } else { rides };
                // The free edge swings, the root stays.
                let free = if hangs { smooth(-0.1, 0.8, (top - v.pos.y) / (2.0 * high)) } else { 1.0 };
                (rides > 0.0).then_some((i as u32, rides * free, rides))
            })
            .collect();
        let mut on = vec![false; body.vertices.len()];
        for s in skin.iter().filter(|s| s.2 > 0.35) {
            on[s.0 as usize] = true;
        }
        let end = body.under.len() as u32;
        let faces: Vec<[u32; 3]> = body
            .indices
            .chunks_exact(3)
            .map(|f| [f[0], f[1], f[2]])
            .filter(|f| f.iter().all(|&i| i < end && on[i as usize]))
            .collect();
        let area = faces.iter().map(|f| area(f, |i| body.vertices[i].pos)).sum();
        let out = if pad.both_sides { Vec3::X * side } else { Vec3::NEG_Y };
        let stiff = (std::f32::consts::FRAC_PI_2 / long.max(1e-4)).powi(2) * FAT * LARGE;
        // A bag of skin swings like a rod of its height.
        let rod = 1.5 * GRAVITY / long.max(1e-4);
        let stiff = if steep { TAIL * rod } else { stiff + (rod - stiff).min(0.0) * slack };
        let still = Vec3::ZERO;
        Self { pad, skin, faces, area, hangs, stiff, out, at: still, speed: still, pace: still, off: still, vel: still, swells: 0.0 }
    }

    /// Where its bones put its middle, and how they turned it.
    fn hung(&self, rest: &[Vec3], pose: &Pose) -> (Vec3, Quat) {
        let [a, b] = self.pad.bones.map(|b| {
            let (turn, start) = pose.joints[b];
            (start + turn * (self.pad.centre - rest[b]), turn)
        });
        (a.0.lerp(b.0, 0.35), a.1.slerp(b.1, 0.35))
    }

    fn tick(&mut self, goal: Vec3, pull: Vec3, out: Vec3) {
        let share = 1.0 - (-TICK / EVEN).exp();
        let pace = self.pace + ((goal - self.pace) * share).clamp_length_max(HARDEST * TICK);
        let kick = self.pace - pace;
        self.pace = pace;
        let reach = REACH * self.pad.deep;
        // Stretched fat stiffens.
        let k = self.stiff * (1.0 + 2.0 * (self.off.length() / reach).powi(2));
        let press = out * self.off.dot(out).min(0.0) * (PRESS - 1.0) * k;
        let force = pull - self.off * k - press;
        let c = 2.0 * DAMPING * self.stiff.sqrt();
        self.vel = (self.vel + kick + force * TICK) / (1.0 + c * TICK);
        let to = self.off + self.vel * TICK;
        let kept = to.clamp_length_max(reach);
        if kept != to {
            self.vel = (kept - self.off) / TICK;
        }
        self.off = kept;
    }
}

impl Soft {
    /// For a `body` that `plan` has grown, at the same size.
    #[must_use]
    pub fn new(plan: &Plan, body: &Body) -> Self {
        let mut swings = Vec::new();
        for pad in plan.soft_parts() {
            let slack = crate::loose_skin::slack(plan, &pad);
            swings.push(Swing::new(pad, slack, 1.0, body));
            if pad.both_sides {
                // Its twin hangs on the other leg.
                let pad = Pad { bones: pad.bones.map(|b| across(plan, b)), ..pad };
                swings.push(Swing::new(pad, slack, -1.0, body));
            }
        }
        // Where pads lie over each other the skin still moves only once.
        let mut sum = vec![0.0f32; body.vertices.len()];
        swings.iter().flat_map(|s| &s.skin).for_each(|v| sum[v.0 as usize] += v.2);
        for v in swings.iter_mut().flat_map(|s| &mut s.skin) {
            let share = 1.0 / sum[v.0 as usize].max(1.0);
            (v.1, v.2) = (v.1 * share, v.2 * share);
        }
        Self { swings, hair: sway::Sway::new(plan.name, body), amount: 1.0, hold: [STANDS; 4], swing: [0.0; 4], trunk: Vec3::ZERO, left: 0.0, started: false }
    }

    /// Starts over, for a cut or an animal that is put somewhere else.
    pub fn reset(&mut self) {
        self.started = false;
    }

    /// Where each pad is from where its bones hold it, metres.
    pub fn offsets(&self) -> impl Iterator<Item = (&'static str, Vec3)> + '_ {
        self.swings.iter().map(|s| (s.pad.name, s.off))
    }

    /// How far the end of the hair at every vertex is from where the skin alone
    /// would hold it, metres: for whoever draws hair by hair. Bend each by the
    /// square of how far along it you are. The locks of [`Body::furred`] are bent
    /// already.
    #[must_use]
    pub fn tips(&self, body: &Body) -> Vec<Vec3> {
        let mut all = self.hair.tips(body.vertices.len());
        all.iter_mut().for_each(|t| *t *= self.amount);
        all
    }

    /// How hard the muscles that carry each leg work, 0 to 1.
    #[must_use]
    pub fn holds(&self) -> [f32; 4] {
        self.hold
    }

    /// What the legs' muscles have to do: hold up the body, more of it when it
    /// comes down, on those feet that `stand`.
    fn carry(&mut self, pose: &Pose, stand: [bool; 4], dt: f32, fresh: bool) -> [f32; 4] {
        let height = 0.5 * (pose.joints[bone::CHEST].1.y + pose.joints[bone::PELVIS].1.y);
        if fresh {
            self.trunk = vec3(height, 0.0, 0.0);
        } else {
            let rises = (height - self.trunk.x) / dt;
            let share = 1.0 - (-dt / 0.04f32).exp();
            let faster = ((rises - self.trunk.y) / dt).clamp(-HARDEST, HARDEST);
            self.trunk = vec3(height, rises, self.trunk.z + (faster - self.trunk.z) * share);
        }
        let weighs = (1.0 + self.trunk.z / GRAVITY).clamp(0.0, 4.0);
        let pair = |a: usize| usize::from(stand[a]) + usize::from(stand[a + 1]);
        let (front, hind) = (pair(0), pair(2));
        [0, 1, 2, 3].map(|i| {
            if !stand[i] {
                return 0.0;
            }
            let (own, all, count) = if i < 2 { (FRONT, hind == 0, front) } else { (1.0 - FRONT, front == 0, hind) };
            let bears = if all { 1.0 } else { own } / count as f32;
            (STANDS * weighs * bears / (0.5 * own)).min(1.0)
        })
    }

    /// Every vertex `dt` seconds later, as [`Body::posed`] gives them. `stand`
    /// says which feet carry weight ([`crate::Walker::standing`]).
    pub fn posed(&mut self, body: &Body, pose: &Pose, stand: [bool; 4], dt: f32) -> Vec<(Vec3, Vec3, Vec3)> {
        let fresh = !self.started || !(1e-5..=0.25).contains(&dt);
        let still = self.started && dt == 0.0;
        if !still {
            let wants = self.carry(pose, stand, dt, fresh);
            for i in 0..4 {
                if fresh {
                    (self.hold[i], self.swing[i]) = (wants[i], pose.effort.swing[i]);
                } else {
                    self.hold[i] = tensed(self.hold[i], wants[i], dt);
                    self.swing[i] = tensed(self.swing[i], pose.effort.swing[i], dt);
                }
            }
        }
        let mut pose = pose.clone();
        (pose.effort.hold, pose.effort.swing) = (self.hold, self.swing);
        let mut all = body.posed(&pose);
        let mut ticks = Vec::new();
        if !still {
            let mut at = TICK - self.left;
            while !fresh && at <= dt + 1e-7 {
                ticks.push((at / dt).min(1.0));
                at += TICK;
            }
            self.left = if fresh { 0.0 } else { dt - (at - TICK) };
            for s in &mut self.swings {
                let (at, turn) = s.hung(&body.rest, &pose);
                // Its shape at rest already hangs: only what differs pulls.
                let pull = Vec3::NEG_Y * GRAVITY - turn * (Vec3::NEG_Y * GRAVITY);
                let out = turn * s.out;
                // Fat keeps its volume: where the skin gathers it stands out.
                let now: f32 = s.faces.iter().map(|f| area(f, |i| all[i].0)).sum();
                let gathers = if now > 0.0 && !s.hangs { (s.area / now - 1.0).clamp(-0.4, 0.6) } else { 0.0 };
                s.swells = GATHERS * s.pad.deep * gathers;
                if fresh || s.at.distance(at) > 60.0 * dt {
                    (s.speed, s.pace, s.vel) = (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
                    s.off = (pull / s.stiff).clamp_length_max(REACH * s.pad.deep);
                } else {
                    let speed = (at - s.at) / dt;
                    for t in &ticks {
                        s.tick(s.speed.lerp(speed, *t), pull, out);
                    }
                    s.speed = speed;
                }
                s.at = at;
            }
            self.started = true;
        }
        if !self.swings.is_empty() {
            self.lay(body, &mut all);
        }
        // Hair grows on what the fat has done.
        if !still {
            self.hair.go(body, &pose, &all, &ticks, TICK, dt, fresh);
        }
        self.hair.bend(&mut all, self.amount);
        all
    }

    /// Moves the skin with the pads under it.
    fn lay(&self, body: &Body, all: &mut [(Vec3, Vec3, Vec3)]) {
        let skin = body.under.len();
        let before: Vec<Vec3> = all[..skin].iter().map(|v| v.0).collect();
        let normals: Vec<Vec3> = all.iter().map(|v| v.1).collect();
        for s in &self.swings {
            let off = (s.off + s.vel * self.left).clamp_length_max(REACH * s.pad.deep) * self.amount;
            for &(i, rides, swells) in &s.skin {
                let i = i as usize;
                all[i].0 += off * rides + normals[i] * (s.swells * swells * self.amount);
            }
        }
        let after: Vec<Vec3> = all[..skin].iter().map(|v| v.0).collect();
        let (was, is) = (facing(&before, &body.indices), facing(&after, &body.indices));
        for (v, (was, is)) in all.iter_mut().zip(was.into_iter().zip(is)) {
            v.1 = (v.1 + is - was).normalize_or(v.1);
        }
        body.carry(&before, all);
    }
}

#[path = "sway.rs"]
mod sway;
#[cfg(test)]
mod tests;
